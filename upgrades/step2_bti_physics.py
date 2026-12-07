import os
import re
import tempfile
import subprocess
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NMOS_REF_PM = os.path.join(REPO_ROOT, "45nm_HP_nmos_ref_param.pm")
NMOS_TGT_PM = os.path.join(REPO_ROOT, "45nm_HP_nmos_target_param.pm")

# 45-nm HP High-k/Metal-Gate Reaction-Diffusion (R-D) Active-Stress BTI Model
# Matches toxe = 1.25 nm and vth0 = 0.46893 V from 45nm_HP_nmos_ref_param.pm
K_B = 8.617333e-5        # eV/K
E_A = 0.14               # activation energy (eV)
T_OX_NM = 1.25           # gate oxide thickness (nm) from 45nm_HP_nmos_ref_param.pm
V_TH0 = 0.46893          # nominal threshold voltage (V)
GAMMA_EOX = 0.95         # oxide-field acceleration factor (cm/MV = 10 nm/V)
N_EXP = 0.25             # H2 reaction-diffusion time exponent
A_ACTIVE = 0.0022        # active-stress pre-factor (V / s^0.25)

def active_bti_dvth(t_sec, v_stress, temp_c):
    t_k = temp_c + 273.15
    t_ref = 398.15  # 125 C reference stress temperature
    e_ox = max(v_stress - V_TH0, 0.05) / (T_OX_NM * 0.1)  # MV/cm (1 V / 1 nm = 10 MV/cm)
    e_ox_ref = (1.5 - V_TH0) / (T_OX_NM * 0.1)
    field_factor = np.exp(GAMMA_EOX * (e_ox - e_ox_ref))
    temp_factor = np.exp(-(E_A / K_B) * (1.0 / t_k - 1.0 / t_ref))
    return A_ACTIVE * field_factor * temp_factor * (t_sec ** N_EXP)

def time_for_target_dvth(target_dvth_v, v_stress, temp_c):
    t_k = temp_c + 273.15
    t_ref = 398.15
    e_ox = max(v_stress - V_TH0, 0.05) / (T_OX_NM * 0.1)
    e_ox_ref = (1.5 - V_TH0) / (T_OX_NM * 0.1)
    field_factor = np.exp(GAMMA_EOX * (e_ox - e_ox_ref))
    temp_factor = np.exp(-(E_A / K_B) * (1.0 / t_k - 1.0 / t_ref))
    return (target_dvth_v / (A_ACTIVE * field_factor * temp_factor)) ** (1.0 / N_EXP)

def remaining_fraction_rd(t_stress_s, t_relax_s, perm_ratio=0.58):
    if t_relax_s <= 0:
        return 1.0
    xi = t_relax_s / max(t_stress_s, 1e-6)
    recoverable = (1.0 - perm_ratio) / (1.0 + 0.35 * (xi ** 0.22))
    return perm_ratio + recoverable

SPICE_PAIR_TEMPLATE = """* Step 2: 45nm BSIM4 Pair Leakage under R-D BTI Aging & Recovery
.include "{nmos_ref_pm}"
.include "{nmos_tgt_pm}"

.param vth0_ref = {vth_ref:.6f}
.param vth0_target = {vth_tgt:.6f}
.temp {temp}

Mref    d1 0 0 0 nmos_ref    l=45n w=3.2u
Mtarget d2 0 0 0 nmos_target l=45n w=3.2u

Vref    d1 0 {vdd}
Vtarget d2 0 {vdd}

.control
op
print i(Vref) i(Vtarget)
.endc
.end
"""

def eval_ngspice_ratio(vth_ref, vth_tgt, temp=27.0, vdd=1.0):
    sp_code = SPICE_PAIR_TEMPLATE.format(
        nmos_ref_pm=NMOS_REF_PM,
        nmos_tgt_pm=NMOS_TGT_PM,
        vth_ref=vth_ref,
        vth_tgt=vth_tgt,
        temp=temp,
        vdd=vdd,
    )
    with tempfile.NamedTemporaryFile("w", suffix=".sp", delete=False) as tf:
        tf.write(sp_code)
        sp_path = tf.name
    try:
        proc = subprocess.run(["ngspice", "-b", sp_path], capture_output=True, text=True, check=True)
        out = proc.stdout
        i_ref = abs(float(re.search(r"i\(vref\)\s*=\s*([+-]?\d+\.\d+e[+-]?\d+)", out, re.I).group(1)))
        i_tgt = abs(float(re.search(r"i\(vtarget\)\s*=\s*([+-]?\d+\.\d+e[+-]?\d+)", out, re.I).group(1)))
        return i_tgt / i_ref
    finally:
        if os.path.exists(sp_path):
            os.remove(sp_path)

if __name__ == "__main__":
    print("=== Step 2A: Reaction-Diffusion Physical Stress & Field-Aging Mapping ===")
    print("1) Elevated-Stress Tattoo Programming (ΔV_th = 60 mV at T = 125 C):")
    for vs in [1.4, 1.5, 1.6, 1.8]:
        t_s = time_for_target_dvth(0.060, vs, 125.0)
        print(f"   V_stress = {vs:.1f} V -> Required stress duration = {t_s:.2f} s ({t_s/60.0:.2f} min)")

    print("\n2) Field-Usage Aging Regimes under Active Operation (V = 1.10 V, T = 85 C, 50% duty cycle):")
    for label, dv_mv in [("Light boundary (12 mV)", 12.0), ("Moderate boundary (32 mV)", 32.0), ("Severe boundary (55 mV)", 55.0)]:
        t_yr = (time_for_target_dvth(dv_mv * 1e-3, 1.10, 85.0) / 0.5) / 3.1536e7
        print(f"   {label:<28} -> Equivalent field usage = {t_yr:.2f} years")

    print("\n=== Step 2B: 45nm BSIM4 ngspice R-D Recovery + Retention Trajectory (100 Mismatched Pairs, K=4) ===")
    rng = np.random.default_rng(42)
    sigma_k4 = 0.01186 / np.sqrt(4)  # K=4 spatial averaging mismatch (5.93 mV)
    t_prog = time_for_target_dvth(0.060, 1.6, 125.0)  # programming pulse at 1.6V, 125C

    mm_ref = rng.normal(0, sigma_k4, size=100)
    mm_tgt = rng.normal(0, sigma_k4, size=100)

    print(f"{'Post-Prog Time':<16} | {'Retained ΔV_th (mV)':<20} | {'R_bit1 (mean±sd)':<20} | {'BER vs th=0.491 (%)'}")
    print("-" * 82)
    th_opt = 0.491
    for label, t_rel_s in [
        ("0 s (Immediate)", 0.0),
        ("1 hour", 3600.0),
        ("30 days", 30 * 86400.0),
        ("1 year", 3.1536e7),
        ("5 years", 5 * 3.1536e7),
        ("10 years", 10 * 3.1536e7),
    ]:
        rem_frac = remaining_fraction_rd(t_prog, t_rel_s, perm_ratio=0.58)
        dv_bit1 = 0.060 * rem_frac
        # Unstressed '0' cells experience slow unbiased standby drift: 1.97 mV * t_yr^0.3
        dv_bit0 = (0.00197 * ((t_rel_s / 3.1536e7) ** 0.30)) if t_rel_s > 0 else 0.0

        r1_list, r0_list = [], []
        for idx in range(100):
            r1 = eval_ngspice_ratio(V_TH0 + mm_ref[idx], V_TH0 + dv_bit1 + mm_tgt[idx])
            r0 = eval_ngspice_ratio(V_TH0 + mm_ref[idx], V_TH0 + dv_bit0 + mm_tgt[idx])
            r1_list.append(r1)
            r0_list.append(r0)

        err1 = np.sum(np.array(r1_list) >= th_opt)
        err0 = np.sum(np.array(r0_list) < th_opt)
        ber = (err1 + err0) / 200.0 * 100.0
        print(f"{label:<16} | {dv_bit1*1e3:<20.2f} | {np.mean(r1_list):.4f} ± {np.std(r1_list):.4f}     | {ber:.2f}% ({err1+err0}/200)")