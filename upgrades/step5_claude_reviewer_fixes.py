import os
import re
import tempfile
import subprocess
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NMOS_REF_PM = os.path.join(REPO_ROOT, "45nm_HP_nmos_ref_param.pm")
NMOS_TGT_PM = os.path.join(REPO_ROOT, "45nm_HP_nmos_target_param.pm")

SPICE_COMP_TEMPLATE = """* Step 5A: 45nm BSIM4 Leakage Component Breakdown (Subthreshold vs Gate/GIDL/Bulk)
.include "{nmos_ref_pm}"
.include "{nmos_tgt_pm}"

.param vth0_ref = 0.46893
.param vth0_target = {vth_tgt:.6f}
.temp 27

Mref    d1 0 0 0 nmos_ref    l=45n w=3.2u
Mtarget d2 0 0 0 nmos_target l=45n w=3.2u

Vd1 d1 0 1.0
Vg1 g1 0 0.0
Vs1 s1 0 0.0
Vb1 b1 0 0.0

M_probe d_p g1 s1 b1 nmos_target l=45n w=3.2u
Vd_p d_p 0 1.0

.control
op
print i(Vd_p) i(Vg1) i(Vs1) i(Vb1)
.endc
.end
"""

def check_bsim4_components(dvth=0.0):
    sp_code = SPICE_COMP_TEMPLATE.format(
        nmos_ref_pm=NMOS_REF_PM,
        nmos_tgt_pm=NMOS_TGT_PM,
        vth_tgt=0.46893 + dvth,
    )
    with tempfile.NamedTemporaryFile("w", suffix=".sp", delete=False) as tf:
        tf.write(sp_code)
        sp_path = tf.name
    try:
        proc = subprocess.run(["ngspice", "-b", sp_path], capture_output=True, text=True, check=True)
        out = proc.stdout
        id_val = abs(float(re.search(r"i\(vd_p\)\s*=\s*([+-]?\d+\.\d+e[+-]?\d+)", out, re.I).group(1)))
        ig_val = abs(float(re.search(r"i\(vg1\)\s*=\s*([+-]?\d+\.\d+e[+-]?\d+)", out, re.I).group(1)))
        is_val = abs(float(re.search(r"i\(vs1\)\s*=\s*([+-]?\d+\.\d+e[+-]?\d+)", out, re.I).group(1)))
        ib_val = abs(float(re.search(r"i\(vb1\)\s*=\s*([+-]?\d+\.\d+e[+-]?\d+)", out, re.I).group(1)))
        return id_val, is_val, ig_val, ib_val
    finally:
        if os.path.exists(sp_path):
            os.remove(sp_path)

def exact_roc_auc(y_true, scores):
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    wins = np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :])
    return wins / (len(pos) * len(neg))

def eval_cv_and_auc(features, y_4class, y_bin):
    rng_cv = np.random.default_rng(42)
    accs = []
    increasing = np.mean(features[y_4class == 3]) > np.mean(features[y_4class == 0])
    for _ in range(10):
        folds = [[] for _ in range(5)]
        for c in range(4):
            idx = np.where(y_4class == c)[0]
            perm = rng_cv.permutation(idx)
            for f_i, val in enumerate(perm):
                folds[f_i % 5].append(val)
        for f_i in range(5):
            te = np.array(folds[f_i])
            tr = np.setdiff1d(np.arange(len(features)), te)
            means = [np.mean(features[tr][y_4class[tr] == c]) for c in range(4)]
            ths = sorted([(means[i] + means[i + 1]) / 2.0 for i in range(3)])
            preds = np.digitize(features[te], ths)
            if not increasing:
                preds = 3 - preds
            accs.append(np.mean(preds == y_4class[te]))
    auc = exact_roc_auc(y_bin, features if increasing else -features)
    return np.mean(accs) * 100.0, np.std(accs) * 100.0, auc

if __name__ == "__main__":
    print("=== 1. BSIM4 Off-State Leakage Component Breakdown (W=3.2u, L=45n, VDS=1.0V, 27C) ===")
    for label, dv in [("Fresh (0 mV)", 0.0), ("Aged (60 mV)", 0.060)]:
        id_v, is_v, ig_v, ib_v = check_bsim4_components(dv)
        print(f"{label:<14} | I_drain={id_v*1e9:7.2f} nA | I_source(sub)={is_v*1e9:7.2f} nA ({is_v/id_v*100:5.1f}%) | I_gate={ig_v*1e9:6.2f} nA ({ig_v/id_v*100:4.1f}%) | I_bulk(GIDL/junc)={ib_v*1e9:6.2f} nA ({ib_v/id_v*100:4.1f}%)")

    rng = np.random.default_rng(42)
    sigma_vth = 0.01186
    K = 4
    TH_LOG = 0.4910
    TH_LIN = 0.6616

    # === 2. Recomputed Table 10 & Table 11 under Unified Log Threshold (0.4910) ===
    bits = rng.integers(0, 2, size=256)
    mm_r = rng.normal(0, sigma_vth, size=(256, K))
    mm_t = rng.normal(0, sigma_vth, size=(256, K))
    dvths = np.where(bits == 1, 0.060, 0.0)[:, None]

    def read_chip(t_c, v_dd, noise_sd=0.02, n_reads=1):
        v0_t = 0.03770 * ((t_c + 273.15) / 300.15)
        dibl = -0.009 * (v_dd - 1.0)
        r_pair = np.exp(-(dvths + mm_t - mm_r + dibl) / v0_t)
        r_cell = np.mean(r_pair, axis=1)
        reads = r_cell[None, :] * rng.normal(1.0, noise_sd, size=(n_reads, 256))
        return reads

    print("\n=== 2A. Recomputed Table 10 (Repeated Read Averaging with Log Threshold 0.4910) ===")
    for n_avg in [1, 2, 4, 8, 16]:
        bers = []
        for _ in range(200):
            r_avg = np.mean(read_chip(25.0, 1.0, 0.02, n_avg), axis=0)
            bers.append(np.mean((r_avg < TH_LOG) != bits) * 100.0)
        obs_err = int(np.sum((np.mean(read_chip(25.0, 1.0, 0.02, n_avg), axis=0) < TH_LOG) != bits))
        print(f"Averaged Reads = {n_avg:<2} | Mean BER = {np.mean(bers):.3f}% | Observed Errors = {obs_err}/256")

    print("\n=== 2B. Recomputed Table 11 (PVT & Compound Variation with Log Threshold 0.4910) ===")
    for cond, tc, vd in [("Nominal (1.0V, 25C)", 25.0, 1.0), ("Reduced VDD (0.9V)", 25.0, 0.9), ("Increased VDD (1.1V)", 25.0, 1.1), ("Cold (0C)", 0.0, 1.0), ("Hot (75C)", 75.0, 1.0)]:
        r_obs = read_chip(tc, vd, 0.02, 1)[0]
        err = int(np.sum((r_obs < TH_LOG) != bits))
        print(f"{cond:<22} | BER = {err/256*100:.3f}% ({err}/256)")

    # Compound variation (60 scenario chips, 2560 bits) with TH_LOG = 0.4910
    comp_errs = 0
    for sc in range(60):
        n_b = 64 if sc < 20 else 32
        b_sc = rng.integers(0, 2, size=n_b)
        mr_sc = rng.normal(0, sigma_vth, size=(n_b, K))
        mt_sc = rng.normal(0, sigma_vth, size=(n_b, K))
        sys_off = rng.normal(0, 0.00593)
        tc = rng.uniform(0.0, 85.0)
        vd = rng.uniform(0.9, 1.1)
        age_yr = rng.uniform(0.0, 10.0)
        dv1 = 0.060 * (0.58 + 0.42 / (1.0 + 0.35 * ((age_yr * 3.1536e7 / 60.55) ** 0.22)))
        dv0 = 0.00197 * (age_yr ** 0.30) if age_yr > 0 else 0.0
        dvs = np.where(b_sc == 1, dv1, dv0)[:, None]
        v0_t = 0.03770 * ((tc + 273.15) / 300.15)
        dibl = -0.009 * (vd - 1.0)
        r_c = np.mean(np.exp(-(dvs + mt_sc - mr_sc + sys_off + dibl) / v0_t), axis=1)
        r_n = r_c * rng.normal(1.0, 0.02, size=n_b)
        comp_errs += int(np.sum((r_n < TH_LOG) != b_sc))
    print(f"Compound Variation (2560 bits, TH_LOG=0.4910) -> {comp_errs}/2560 errors, BER = {comp_errs/2560*100:.3f}%")

    # === 3. Compensated Baseline + Large-Sample (4,000 Chips) Ablation ===
    print("\n=== 3. Expanded Classifier Ablation (4,000 Chips: 1,000/Class, 0-100C, K=4) ===")
    bins = [(0.0, 0.0), (0.005, 0.020), (0.020, 0.045), (0.045, 0.070)]
    f_it, f_di, f_r, f_dvhat, y4, yb = [], [], [], [], [], []
    for c_i, (lo, hi) in enumerate(bins):
        for _ in range(1000):
            dv = rng.uniform(lo, hi)
            tc = rng.uniform(0.0, 100.0)
            v0_t = 0.03770 * ((tc + 273.15) / 300.15)
            i_nom = 118.13e-9 * np.exp(0.068 * (tc - 27.0))
            mr = rng.normal(0, sigma_vth, size=K)
            mt = rng.normal(0, sigma_vth, size=K)
            ir = i_nom * np.exp(-mr / v0_t)
            it = i_nom * np.exp(-(dv + mt) / v0_t)
            r_val = np.mean(it / ir)
            # Estimate T from I_ref and compute physics-compensated ΔV_hat = -V0(T_hat)*ln(R)
            t_hat = 27.0 + np.log(np.mean(ir) / 118.13e-9) / 0.068
            v0_hat = 0.03770 * ((t_hat + 273.15) / 300.15)
            dv_hat = -v0_hat * np.log(max(r_val, 1e-6))
            f_it.append(np.mean(it))
            f_di.append(np.mean(ir - it))
            f_r.append(r_val)
            f_dvhat.append(dv_hat)
            y4.append(c_i)
            yb.append(1 if c_i >= 2 else 0)
    y4, yb = np.array(y4), np.array(yb)
    for name, arr in [
        ("Raw Target Current (I_target)", np.array(f_it)),
        ("Raw Current Diff (I_ref - I_tgt)", np.array(f_di)),
        ("Normalized Ratio (R)", np.array(f_r)),
        ("Temp-Compensated ΔV_hat (from I_ref & R)", np.array(f_dvhat)),
    ]:
        am, asd, auc = eval_cv_and_auc(arr, y4, yb)
        print(f"{name:<42} | 4-Class CV = {am:5.1f}% ± {asd:3.1f}% | Binary ROC-AUC = {auc:.3f}")

    # === 4. Full 256-Bit Physical-Possession Attack with Irreversible Pulse Granularity ===
    print("\n=== 4. Full 256-Bit Physical-Possession Cloning Attack (Irreversible BTI Pulses) ===")
    target_vec = np.mean(np.exp(-(dvths + mm_t - mm_r) / 0.03770), axis=1)
    for step_mv in [2.0, 5.0, 10.0]:
        step_v = step_mv * 1e-3
        clones_ok = 0
        mean_pulses = []
        overshoot_bits = []
        for _ in range(100):
            c_mr = rng.normal(0, sigma_vth, size=(256, K))
            c_mt = rng.normal(0, sigma_vth, size=(256, K))
            c_dv = np.zeros((256, K))
            pulses = 0
            # Attacker tunes each of 256 cells iteratively; BTI is irreversible (cannot undo overshoot)
            for idx in range(256):
                for _p in range(60):
                    r_cur = np.mean(np.exp(-(c_dv[idx] + c_mt[idx] - c_mr[idx]) / 0.03770)) * rng.normal(1.0, 0.02)
                    if r_cur <= target_vec[idx]:
                        break
                    # Pulse increments all K pairs in cell with ±15% pulse-to-pulse stochasticity
                    c_dv[idx] += step_v * rng.normal(1.0, 0.15, size=K)
                    pulses += 1
            r_final = np.mean(np.exp(-(c_dv + c_mt - c_mr) / 0.03770), axis=1)
            # Check both bit-level match (T <= 2) AND continuous vector-signature match (L_inf < 0.015)
            bit_hd = np.sum((r_final < TH_LOG) != bits)
            vec_err = np.max(np.abs(r_final - target_vec))
            overshoot_bits.append(np.sum(r_final < target_vec - 0.015))
            mean_pulses.append(pulses)
            if bit_hd <= 2 and vec_err < 0.015:
                clones_ok += 1
        print(f"Pulse step = {step_mv:4.1f} mV | Total Pulses = {np.mean(mean_pulses):6.1f} | Overshot cells = {np.mean(overshoot_bits):5.1f}/256 | Exact Vector Clone Success = {clones_ok}/100")