import os
import re
import tempfile
import subprocess
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NMOS_REF_PM = os.path.join(REPO_ROOT, "45nm_HP_nmos_ref_param.pm")
NMOS_TGT_PM = os.path.join(REPO_ROOT, "45nm_HP_nmos_target_param.pm")
HP_45NM_PM = os.path.join(REPO_ROOT, "spice_model_collections", "ptm", "45nm_HP.pm")

def extract_pmos_card(pm_path):
    txt = open(pm_path, "r", errors="ignore").read()
    m = re.search(r"(\.model\s+(\S+)\s+pmos\b[\s\S]*?)(?=\n\.model|\Z)", txt, re.I)
    if not m:
        raise ValueError(f"No PMOS model found in {pm_path}")
    return m.group(1).strip(), m.group(2).strip()

NETLIST_TEMPLATE = """* Step 1: Full 45nm BSIM4 6T SRAM Column (Virtual-Ground Standby Sensing) + Sense Comparator
.include "{nmos_ref_pm}"
.include "{nmos_tgt_pm}"
{pmos_card}

.param vth0_ref = {vth_ref:.6f}
.param vth0_target = {vth_tgt:.6f}
.temp {temp}

Vdd vdd 0 DC {vdd}
Vwl_off wl_off 0 DC 0.0
Vbl_bias bl_bias 0 DC {vdd}
Vblb_bias blb_bias 0 DC {vdd}

* Complete 6T SRAM Bitcell Subcircuits in Standby Hold State (WL=0, BL=BLB=VDD, Q=VDD, QB=0)
* With Q=VDD and QB=0, pull-down transistor Mpd1 (Drain=Q=VDD, Gate=QB=0, Source=VVSS=0)
* is in true off-state subthreshold leakage (VDS=VDD, VGS=0) inside the complete 6T cell!
.subckt sram6t_ref q qb bl blb wl vdd vvss
Mpu1 q qb vdd vdd {pmos_name} L=45n W=1.6u
Mpu2 qb q vdd vdd {pmos_name} L=45n W=1.6u
Mpd1 q qb vvss vvss nmos_ref L=45n W=3.2u
Mpd2 qb q vvss vvss nmos_ref L=45n W=3.2u
Max1 bl wl q vvss nmos_ref L=45n W=1.6u
Max2 blb wl qb vvss nmos_ref L=45n W=1.6u
.nodeset V(q)={vdd} V(qb)=0
.ends sram6t_ref

.subckt sram6t_tgt q qb bl blb wl vdd vvss
Mpu1 q qb vdd vdd {pmos_name} L=45n W=1.6u
Mpu2 qb q vdd vdd {pmos_name} L=45n W=1.6u
Mpd1 q qb vvss vvss nmos_target L=45n W=3.2u
Mpd2 qb q vvss vvss nmos_target L=45n W=3.2u
Max1 bl wl q vvss nmos_target L=45n W=1.6u
Max2 blb wl qb vvss nmos_target L=45n W=1.6u
.nodeset V(q)={vdd} V(qb)=0
.ends sram6t_tgt

* Reference Column (M fresh 6T cells sharing virtual ground VVSS_REF)
{ref_cells}

* Target Column (1 aged/stressed 6T cell + M-1 unstressed background 6T cells sharing VVSS_TGT)
{tgt_cells}

* Zero-volt virtual-ground current-sense probes measuring pure standby column leakage
Vsen_ref vvss_ref 0 DC 0
Vsen_tgt vvss_tgt 0 DC 0

* Differential Current-Mirror Sense Amplifier Stage (10x mirror gain into 500 kOhm active load)
Fmir_ref vdd n_mir Vsen_ref 10.0
Fmir_tgt vdd v_sense Vsen_tgt 10.0
Mcm1 n_mir n_mir 0 0 nmos_ref L=180n W=1.0u
Mcm2 v_sense n_mir 0 0 nmos_ref L=180n W=1.0u
Rload v_sense 0 500k

.control
op
print i(Vsen_ref) i(Vsen_tgt) v(v_sense)
.endc
.end
"""

def run_6t_column(num_rows, dvth_age, mm_ref, mm_tgt, pmos_card, pmos_name, temp=27.0, vdd=1.0):
    vth0_nom = 0.46893
    ref_cells = ["Xref0 qr0 qbr0 bl_bias blb_bias wl_off vdd vvss_ref sram6t_ref"]
    tgt_cells = ["Xtgt0 qt0 qbt0 bl_bias blb_bias wl_off vdd vvss_tgt sram6t_tgt"]
    for r in range(1, num_rows):
        ref_cells.append(f"Xref{r} qr{r} qbr{r} bl_bias blb_bias wl_off vdd vvss_ref sram6t_ref")
        tgt_cells.append(f"Xtgt{r} qt{r} qbt{r} bl_bias blb_bias wl_off vdd vvss_tgt sram6t_ref")

    sp_code = NETLIST_TEMPLATE.format(
        nmos_ref_pm=NMOS_REF_PM,
        nmos_tgt_pm=NMOS_TGT_PM,
        pmos_card=pmos_card,
        pmos_name=pmos_name,
        vth_ref=vth0_nom + mm_ref,
        vth_tgt=vth0_nom + dvth_age + mm_tgt,
        temp=temp,
        vdd=vdd,
        ref_cells="\n".join(ref_cells),
        tgt_cells="\n".join(tgt_cells),
    )

    with tempfile.NamedTemporaryFile("w", suffix=".sp", delete=False) as tf:
        tf.write(sp_code)
        sp_path = tf.name

    try:
        proc = subprocess.run(["ngspice", "-b", sp_path], capture_output=True, text=True, check=True)
        out = proc.stdout
        i_ref = abs(float(re.search(r"i\(vsen_ref\)\s*=\s*([+-]?\d+\.\d+e[+-]?\d+)", out, re.I).group(1)))
        i_tgt = abs(float(re.search(r"i\(vsen_tgt\)\s*=\s*([+-]?\d+\.\d+e[+-]?\d+)", out, re.I).group(1)))
        v_sen = float(re.search(r"v\(v_sense\)\s*=\s*([+-]?\d+\.\d+e[+-]?\d+)", out, re.I).group(1))
        return i_ref, i_tgt, v_sen
    finally:
        if os.path.exists(sp_path):
            os.remove(sp_path)

if __name__ == "__main__":
    pmos_card, pmos_name = extract_pmos_card(HP_45NM_PM)
    print(f"Loaded 45nm HP PMOS model '{pmos_name}' from 45nm_HP.pm\n")

    rng = np.random.default_rng(42)
    sigma_vth = 0.01186  # 11.86 mV Pelgrom mismatch (W=3.2um, L=45nm)

    print(f"{'Rows (M)':<9} | {'I_ref (nA)':<11} | {'R_fresh (mean±sd)':<20} | {'R_60mV (mean±sd)':<20} | {'d-prime':<8} | {'ΔV_sense (mV)'}")
    print("-" * 96)
    for M in [1, 8, 16, 32]:
        iref_vals, rf_vals, ra_vals, dv_vals = [], [], [], []
        for _ in range(50):
            mr, mt = rng.normal(0, sigma_vth), rng.normal(0, sigma_vth)
            ir_f, it_f, vs_f = run_6t_column(M, 0.0, mr, mt, pmos_card, pmos_name)
            ir_a, it_a, vs_a = run_6t_column(M, 0.060, mr, mt, pmos_card, pmos_name)
            iref_vals.append(ir_f * 1e9)
            rf_vals.append(it_f / ir_f)
            ra_vals.append(it_a / ir_a)
            dv_vals.append((vs_a - vs_f) * 1e3)

        rf_m, rf_s = np.mean(rf_vals), np.std(rf_vals, ddof=1)
        ra_m, ra_s = np.mean(ra_vals), np.std(ra_vals, ddof=1)
        d_prime = abs(rf_m - ra_m) / np.sqrt(0.5 * (rf_s**2 + ra_s**2))
        print(f"{M:<9} | {np.mean(iref_vals):<11.2f} | {rf_m:.4f} ± {rf_s:.4f}     | {ra_m:.4f} ± {ra_s:.4f}     | {d_prime:<8.2f} | {np.mean(dv_vals):+.1f}")