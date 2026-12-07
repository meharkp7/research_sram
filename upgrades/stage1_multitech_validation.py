import os
import re
import tempfile
import subprocess
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PTM_DIR = os.path.join(REPO_ROOT, "spice_model_collections", "ptm")

def build_cloned_models(pm_path, dvth_val, out_dir):
    with open(pm_path, "r") as f:
        txt = f.read()

    pattern = re.compile(r"(\.model\s+)(\S+)(\s+nmos\b)", re.I)
    if not pattern.search(txt):
        raise ValueError(f"No NMOS .model found in {pm_path}")

    param_key = "vth0" if re.search(r"\bvth0\s*=", txt, re.I) else "phig"
    vth_pat = re.compile(rf"(\b{param_key}\s*=\s*)([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)", re.I)
    m_vth = vth_pat.search(txt)
    if not m_vth:
        raise ValueError(f"Neither vth0 nor phig found in {pm_path}")

    base_val = float(m_vth.group(2))
    ref_txt = pattern.sub(r"\1nmos_ref\3", txt, count=1)
    tgt_txt = pattern.sub(r"\1nmos_target\3", txt, count=1)
    tgt_txt = vth_pat.sub(rf"\g<1>{base_val + dvth_val:.6f}", tgt_txt, count=1)

    ref_file = os.path.join(out_dir, "ref_card.pm")
    tgt_file = os.path.join(out_dir, "tgt_card.pm")
    with open(ref_file, "w") as f:
        f.write(ref_txt)
    with open(tgt_file, "w") as f:
        f.write(tgt_txt)
    return ref_file, tgt_file, base_val, param_key

def run_ngspice_node(node_cfg, dvth_val, vth_shift=0.0, temp=27.0, vdd=1.0):
    with tempfile.TemporaryDirectory() as tmpd:
        ref_f, tgt_f, base_val, param_key = build_cloned_models(node_cfg["pm"], dvth_val, tmpd)

        if vth_shift != 0.0:
            vth_pat = re.compile(rf"(\b{param_key}\s*=\s*)([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)", re.I)
            for p_file, add_dv in [(ref_f, 0.0), (tgt_f, dvth_val)]:
                with open(p_file, "r") as f:
                    c_txt = f.read()
                c_txt = vth_pat.sub(rf"\g<1>{base_val + vth_shift + add_dv:.6f}", c_txt, count=1)
                with open(p_file, "w") as f:
                    f.write(c_txt)

        inc_extra = f'.include "{os.path.join(PTM_DIR, "param.inc")}"\n' if node_cfg.get("need_param") else ""
        sp = f"""* Stage 1 Multi-Tech Validation: {node_cfg["label"]}
{inc_extra}.include "{ref_f}"
.include "{tgt_f}"
.temp {temp}

Mref    d1 0 0 0 nmos_ref    {node_cfg["geom"]}
Mtarget d2 0 0 0 nmos_target {node_cfg["geom"]}

Vref    d1 0 {vdd}
Vtarget d2 0 {vdd}

.control
op
print i(Vref) i(Vtarget)
.endc
.end
"""
        sp_path = os.path.join(tmpd, "sim.sp")
        with open(sp_path, "w") as f:
            f.write(sp)
        proc = subprocess.run(["ngspice", "-b", sp_path], capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"ngspice failed on {node_cfg['label']}:\n{proc.stderr}\n{proc.stdout}")
        out = proc.stdout
        ir = abs(float(re.search(r"i\(vref\)\s*=\s*([+-]?\d+\.\d+e[+-]?\d+)", out, re.I).group(1)))
        it = abs(float(re.search(r"i\(vtarget\)\s*=\s*([+-]?\d+\.\d+e[+-]?\d+)", out, re.I).group(1)))
        return ir, it, it / ir, base_val, param_key

if __name__ == "__main__":
    candidate_nodes = [
        {
            "label": "45nm HP Bulk/HKMG",
            "pm": os.path.join(PTM_DIR, "45nm_HP.pm"),
            "geom": "l=45n w=3.2u",
            "vdd": 1.0,
            "need_param": False,
        },
        {
            "label": "45nm LP Bulk/HKMG",
            "pm": os.path.join(PTM_DIR, "45nm_LP.pm"),
            "geom": "l=45n w=3.2u",
            "vdd": 1.1,
            "need_param": False,
        },
        {
            "label": "32nm HP Bulk/HKMG",
            "pm": os.path.join(PTM_DIR, "32nm_HP.pm"),
            "geom": "l=32n w=2.28u",
            "vdd": 0.9,
            "need_param": False,
        },
        {
            "label": "22nm HP Bulk/HKMG",
            "pm": os.path.join(PTM_DIR, "22nm_HP.pm"),
            "geom": "l=22n w=1.56u",
            "vdd": 0.8,
            "need_param": False,
        },
        {
            "label": "16nm HP Multi-Gate FinFET",
            "pm": os.path.join(PTM_DIR, "16nfet_HP.pm"),
            "geom": "l=16n nfin=40",
            "vdd": 0.85,
            "need_param": True,
        },
    ]

    print("=== 1. Cross-Technology ngspice Ratio Scaling ===")
    active_nodes = []
    node_slopes = {}
    for nd in candidate_nodes:
        try:
            ir0, _, r0, bval, pkey = run_ngspice_node(nd, 0.0, vdd=nd["vdd"])
            _, _, r20, _, _ = run_ngspice_node(nd, 0.020, vdd=nd["vdd"])
            _, _, r40, _, _ = run_ngspice_node(nd, 0.040, vdd=nd["vdd"])
            _, _, r60, _, _ = run_ngspice_node(nd, 0.060, vdd=nd["vdd"])
            v0_eff = -0.060 / np.log(r60)
            ir_77, _, _, _, _ = run_ngspice_node(nd, 0.0, temp=77.0, vdd=nd["vdd"])
            alpha_t = np.log(ir_77 / ir0) / 50.0
            node_slopes[nd["label"]] = (ir0, v0_eff, alpha_t)
            active_nodes.append(nd)
            print(f"{nd['label']:<26} | {pkey}={bval:.3f} | I_ref={ir0*1e9:7.2f}nA | R(20mV)={r20:.4f} | R(40mV)={r40:.4f} | R(60mV)={r60:.4f} | V0={v0_eff*1e3:5.2f}mV")
        except RuntimeError as e:
            print(f"[SKIPPED {nd['label']}] {str(e).splitlines()[1] if len(str(e).splitlines()) > 1 else e}")

    fin_nd = active_nodes[-1]
    print(f"\n=== 2. {fin_nd['label']} Global Process Corner Invariance (FF vs TT vs SS) ===")
    for cname, sh in [("FF (-40 mV)", -0.040), ("TT (0 mV)", 0.0), ("SS (+40 mV)", 0.040)]:
        ir_c, _, r0_c, _, _ = run_ngspice_node(fin_nd, 0.0, vth_shift=sh, vdd=fin_nd["vdd"])
        _, _, r60_c, _, _ = run_ngspice_node(fin_nd, 0.060, vth_shift=sh, vdd=fin_nd["vdd"])
        print(f"{fin_nd['label']} {cname:<12} | I_ref={ir_c*1e9:7.2f} nA | R_fresh={r0_c:.4f} | R_60mV={r60_c:.4f}")

    print("\n=== 3. Novelty 1 & 2 Verification Across All Validated Nodes (1,000 Chips/Node) ===")
    rng = np.random.default_rng(42)
    sigma_vth = 0.01186
    K = 4
    for nd in active_nodes:
        ir_cal, v0_cal, alpha_t = node_slopes[nd["label"]]
        errs_mv = []
        for _ in range(1000):
            dv_true = rng.uniform(0.0, 0.070)
            tc = rng.uniform(0.0, 100.0)
            dv_glob = rng.uniform(-0.040, 0.040)
            v0_t = v0_cal * ((tc + 273.15) / 300.15)
            i_nom = ir_cal * np.exp(-dv_glob / v0_t) * np.exp(alpha_t * (tc - 27.0))
            mr = rng.normal(0, sigma_vth, size=K)
            mt = rng.normal(0, sigma_vth, size=K)
            ir = np.mean(i_nom * np.exp(-mr / v0_t))
            it = np.mean(i_nom * np.exp(-(dv_true + mt) / v0_t))
            r_obs = it / ir
            t_hat = np.clip(27.0 + np.log(ir / ir_cal) / alpha_t, -20.0, 130.0)
            v0_hat = v0_cal * ((t_hat + 273.15) / 300.15)
            dv_hat = -v0_hat * np.log(max(r_obs, 1e-6))
            errs_mv.append(abs(dv_true - dv_hat) * 1e3)

        bits = rng.integers(0, 2, size=256)
        mr_g = rng.normal(0, sigma_vth, size=(256, K))
        mt_g = rng.normal(0, sigma_vth, size=(256, K))
        dv_p = np.where(bits == 1, 0.060, 0.0)[:, None]
        r_enr = np.mean(np.exp(-(dv_p + mt_g - mr_g) / v0_cal), axis=1)
        sig_enr = -np.log(r_enr)

        gen_nrmse = []
        for _ in range(100):
            tc = rng.uniform(0.0, 85.0)
            v0_t = v0_cal * ((tc + 273.15) / 300.15)
            r_rd = np.mean(np.exp(-(dv_p + mt_g - mr_g) / v0_t), axis=1) * rng.normal(1.0, 0.015, size=256)
            sig_rd = -np.log(np.maximum(r_rd, 1e-6))
            scale_ratio = np.median(sig_enr[bits == 1]) / np.median(sig_rd[bits == 1])
            sig_rd_norm = sig_rd * scale_ratio
            gen_nrmse.append(np.linalg.norm(sig_rd_norm - sig_enr) / np.linalg.norm(sig_enr) * 100.0)

        clone_nrmse = []
        for _ in range(100):
            mr_c = rng.normal(0, sigma_vth, size=(256, K))
            mt_c = rng.normal(0, sigma_vth, size=(256, K))
            c_dv = np.zeros((256, K))
            for idx in range(256):
                for _p in range(60):
                    r_cur = np.mean(np.exp(-(c_dv[idx] + mt_c[idx] - mr_c[idx]) / v0_cal))
                    if r_cur <= r_enr[idx]:
                        break
                    c_dv[idx] += 0.002 * rng.normal(1.0, 0.15, size=K)
            r_cf = np.mean(np.exp(-(c_dv + mt_c - mr_c) / v0_cal), axis=1)
            sig_cf = -np.log(np.maximum(r_cf, 1e-6))
            clone_nrmse.append(np.linalg.norm(sig_cf - sig_enr) / np.linalg.norm(sig_enr) * 100.0)

        print(f"{nd['label']:<26} | ΔV_th MAE={np.mean(errs_mv):4.2f} mV | Genuine NRMSE={np.mean(gen_nrmse):4.2f}% (max {np.max(gen_nrmse):4.2f}%) | Clone NRMSE={np.mean(clone_nrmse):5.2f}% (min {np.min(clone_nrmse):5.2f}%)")