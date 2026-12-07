import numpy as np

# Calibrated 45nm HKMG R-D BTI Model (Alam & Mahapatra 2005; Chai & Wu 2026)
# ΔV_th(t, V, T) = A0 * exp(gamma * E_ox) * exp(-Ea / (k_B * T)) * t^0.25
TOX_CM = 1.25e-7      # 1.25 nm EOT in cm
VTH0 = 0.46893        # V
GAMMA_EOX = 0.95      # cm / MV
EA_EV = 0.14          # eV
KB_EV = 8.617333e-5   # eV / K
N_TIME = 0.25         # R-D time exponent

# Anchor A0 so that V_stress = 1.8 V, T = 125 C, t = 60.55 s gives ΔV_th = 60.0 mV
def e_ox_mv_cm(v_gate):
    return max(v_gate - VTH0, 0.05) / (TOX_CM * 1e6)

T_ANCHOR = 125.0 + 273.15
A0 = 0.060 / (np.exp(GAMMA_EOX * e_ox_mv_cm(1.8)) * np.exp(-EA_EV / (KB_EV * T_ANCHOR)) * (60.55 ** N_TIME))

def dvth_rd(t_sec, v_gate, temp_c, duty=1.0):
    t_eff = max(t_sec * duty, 1e-6)
    temp_k = temp_c + 273.15
    return A0 * np.exp(GAMMA_EOX * e_ox_mv_cm(v_gate)) * np.exp(-EA_EV / (KB_EV * temp_k)) * (t_eff ** N_TIME)

def time_for_dvth(target_v, v_gate, temp_c, duty=1.0):
    temp_k = temp_c + 273.15
    rate = A0 * np.exp(GAMMA_EOX * e_ox_mv_cm(v_gate)) * np.exp(-EA_EV / (KB_EV * temp_k))
    t_eff = (target_v / rate) ** (1.0 / N_TIME)
    return t_eff / duty

if __name__ == "__main__":
    print("=== 1. Field-Use Calibration of Aging Classes (R-D BTI Model) ===")
    scenarios = [
        ("Nominal Standby (1.0V, 55C, 50% duty)", 1.0, 55.0, 0.50),
        ("Server Workload (1.1V, 85C, 80% duty)", 1.1, 85.0, 0.80),
        ("Accelerated Stress (1.25V, 105C, 90% duty)", 1.25, 105.0, 0.90),
    ]
    for label, vg, tc, duty in scenarios:
        t_5mv_hr = time_for_dvth(0.005, vg, tc, duty) / 3600.0
        t_20mv_hr = time_for_dvth(0.020, vg, tc, duty) / 3600.0
        t_45mv_hr = time_for_dvth(0.045, vg, tc, duty) / 3600.0
        dv_3yr_mv = dvth_rd(3.0 * 365.25 * 86400.0, vg, tc, duty) * 1e3
        print(f"{label:<44} | 5mV={t_5mv_hr:8.1f}h | 20mV(Suspect)={t_20mv_hr:8.1f}h ({t_20mv_hr/8760:.2f}yr) | 45mV={t_45mv_hr:9.1f}h | 3-yr ΔVth={dv_3yr_mv:5.1f}mV")

    print("\n=== 2. TDDB Safe Operating Area (SOA) & Half-Select Array Disturb (tox=1.25nm, 125C) ===")
    t_bd_nom = 3.1536e8  # 10-yr t_63% at 1.0 V, 125 C
    gamma_tddb = 16.5
    for v_prog in [1.50, 1.60, 1.70, 1.75, 1.80, 1.85]:
        t_p = time_for_dvth(0.060, v_prog, 125.0, 1.0)
        t_bd = t_bd_nom * np.exp(-gamma_tddb * (v_prog - 1.0))
        wear_pct = (t_p / t_bd) * 100.0
        # Half-select disturb on unselected array cells biased at V_half = v_prog / 2
        dv_half_mv = dvth_rd(t_p, v_prog * 0.5, 125.0, 1.0) * 1e3
        soa_status = "SAFE (<=15% wear)" if wear_pct <= 15.0 else "EXCESS OXIDE WEAR"
        print(f"V_prog={v_prog:4.2f}V | t_prog={t_p:8.2f}s | TDDB wear={wear_pct:6.2f}% | Half-select ΔVth={dv_half_mv:5.3f}mV | {soa_status}")

    print("\n=== 3. Shelf-Life Recovery Evasion vs. Pre-Deployment Lock-In Stabilization (80 Suspect Chips) ===")
    rng = np.random.default_rng(42)
    sigma_vth = 0.01186
    K = 4
    v0 = 0.03770
    # 80 suspect chips (40 moderate 20-45 mV, 40 severe 45-70 mV)
    dv_init = np.concatenate([rng.uniform(0.020, 0.045, 40), rng.uniform(0.045, 0.070, 40)])
    # Binary suspect threshold calibrated on fresh+light vs moderate+severe (R_th = 0.6194 -> ΔV_th_th = 18.06 mV)
    r_th_suspect = 0.6194

    for mode, rec_frac_mean, rec_frac_sd in [
        ("Unstabilized Shelf Storage (25% ± 8% recovery)", 0.25, 0.08),
        ("1-Year Shelf Storage (35% ± 10% recovery)", 0.35, 0.10),
        ("Post-Lock-In Thermal Stabilization (<=6% ± 2% rec.)", 0.06, 0.02),
    ]:
        evasions = 0
        for dv0 in dv_init:
            rec = np.clip(rng.normal(rec_frac_mean, rec_frac_sd), 0.0, 0.65)
            dv_rem = dv0 * (1.0 - rec)
            mr = rng.normal(0, sigma_vth, size=K)
            mt = rng.normal(0, sigma_vth, size=K)
            r_obs = np.mean(np.exp(-(dv_rem + mt - mr) / v0))
            if r_obs >= r_th_suspect:
                evasions += 1
        print(f"{mode:<52} -> Binary Suspect Evasions = {evasions:2d}/80 ({evasions/80*100:4.1f}%)")