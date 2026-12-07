import os
import re
import tempfile
import subprocess
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NMOS_REF_PM = os.path.join(REPO_ROOT, "45nm_HP_nmos_ref_param.pm")
NMOS_TGT_PM = os.path.join(REPO_ROOT, "45nm_HP_nmos_target_param.pm")

SPICE_NOISE_TEMPLATE = """* Step 6A: ngspice AC Noise Spectral Density of Sense Amplifier + TIA Readout
.include "{nmos_ref_pm}"
.include "{nmos_tgt_pm}"

.param vth0_ref = 0.46893
.param vth0_target = {vth_tgt:.6f}
.temp 27

Vdd vdd 0 DC 1.0
Vbias_in in_node 0 DC 1.0 AC 1
Mtgt in_node 0 0 0 nmos_target l=45n w=3.2u

* Transimpedance Amplifier (TIA) Output Stage (Rf = 1 MOhm, Cf = 15 pF -> BW ~ 10.6 kHz)
Eopamp v_out 0 0 in_node 1e5
Rf in_node v_out 1Meg
Cf in_node v_out 15p

.control
noise v(v_out) Vbias_in dec 20 1 100k
setplot noise2
print onoise_total
.endc
.end
"""

def run_ngspice_noise(dvth=0.0):
    sp_code = SPICE_NOISE_TEMPLATE.format(
        nmos_ref_pm=NMOS_REF_PM,
        nmos_tgt_pm=NMOS_TGT_PM,
        vth_tgt=0.46893 + dvth,
    )
    with tempfile.NamedTemporaryFile("w", suffix=".sp", delete=False) as tf:
        tf.write(sp_code)
        sp_path = tf.name
    try:
        proc = subprocess.run(["ngspice", "-b", sp_path], capture_output=True, text=True, check=True)
        m = re.search(r"onoise_total\s*=\s*([+-]?\d+\.\d+e[+-]?\d+)", proc.stdout, re.I)
        v_noise_rms = float(m.group(1))
        return v_noise_rms, v_noise_rms / 1e6
    finally:
        if os.path.exists(sp_path):
            os.remove(sp_path)

SPICE_CORNER_TEMPLATE = """* Step 6B: Global Process Corner Sweep (TT, FF, SS, SF, FS) in 45nm BSIM4
.include "{nmos_ref_pm}"
.include "{nmos_tgt_pm}"

.param vth0_ref = {vth_ref:.6f}
.param vth0_target = {vth_tgt:.6f}
.temp {temp}

Mref    d1 0 0 0 nmos_ref    l=45n w=3.2u
Mtarget d2 0 0 0 nmos_target l=45n w=3.2u

Vref    d1 0 1.0
Vtarget d2 0 1.0

.control
op
print i(Vref) i(Vtarget)
.endc
.end
"""

def run_corner_pair(vth_global_shift, dvth_age, temp=27.0):
    sp_code = SPICE_CORNER_TEMPLATE.format(
        nmos_ref_pm=NMOS_REF_PM,
        nmos_tgt_pm=NMOS_TGT_PM,
        vth_ref=0.46893 + vth_global_shift,
        vth_tgt=0.46893 + vth_global_shift + dvth_age,
        temp=temp,
    )
    with tempfile.NamedTemporaryFile("w", suffix=".sp", delete=False) as tf:
        tf.write(sp_code)
        sp_path = tf.name
    try:
        proc = subprocess.run(["ngspice", "-b", sp_path], capture_output=True, text=True, check=True)
        out = proc.stdout
        ir = abs(float(re.search(r"i\(vref\)\s*=\s*([+-]?\d+\.\d+e[+-]?\d+)", out, re.I).group(1)))
        it = abs(float(re.search(r"i\(vtarget\)\s*=\s*([+-]?\d+\.\d+e[+-]?\d+)", out, re.I).group(1)))
        return ir, it, it / ir
    finally:
        if os.path.exists(sp_path):
            os.remove(sp_path)

if __name__ == "__main__":
    print("=== 1. ngspice Integrated Circuit Noise & TIA + 12-bit ADC Resolution (1 Hz - 100 kHz) ===")
    v_nf, i_nf = run_ngspice_noise(0.0)
    v_na, i_na = run_ngspice_noise(0.060)
    lsb_na = (1.0 / 4096.0) / 1e6 * 1e9
    print(f"Fresh cell (I = 67.63 nA): V_noise,rms = {v_nf*1e3:.3f} mV | I_noise,rms = {i_nf*1e9:.3f} nA ({i_nf/67.63e-9*100:.2f}% rel.) | Signal = {67.63/lsb_na:.0f} LSBs")
    print(f"Aged cell  (I = 13.40 nA): V_noise,rms = {v_na*1e3:.3f} mV | I_noise,rms = {i_na*1e9:.3f} nA ({i_na/13.40e-9*100:.2f}% rel.) | Signal = {13.40/lsb_na:.0f} LSBs")
    print(f"Differential Margin (ΔI = 54.23 nA) = {54.23/lsb_na:.0f} ADC LSBs (1 LSB = {lsb_na:.3f} nA)")

    print("\n=== 2. TDDB Oxide Reliability & Half-Select Disturb Budget (tox = 1.25 nm, T = 125 C) ===")
    t_bd_nom = 3.1536e8
    gamma_tddb = 16.5
    for v_prog, t_pulse in [(1.5, 553240.0), (1.6, 26464.0), (1.7, 1265.0), (1.8, 60.55)]:
        t_bd = t_bd_nom * np.exp(-gamma_tddb * (v_prog - 1.0))
        e_ox_half = max(v_prog * 0.5 - 0.46893, 0.05) / 0.125
        e_ox_ref = (1.5 - 0.46893) / 0.125
        dv_half = 0.0022 * np.exp(0.95 * (e_ox_half - e_ox_ref)) * (t_pulse ** 0.25)
        print(f"V_stress = {v_prog:.1f} V (t = {t_pulse:6.1f} s) | t_BD,63% = {t_bd:9.1f} s | TDDB wear = {t_pulse/t_bd*100:5.2f}% | Half-select ΔV_th = {dv_half*1e3:.3f} mV")

    print("\n=== 3. Global Process Corner Sweep in ngspice (TT, FF, SS, SF, FS) ===")
    for corner, dv_glob in [("FF (-45 mV)", -0.045), ("FS (-20 mV)", -0.020), ("TT (0 mV)", 0.0), ("SF (+20 mV)", 0.020), ("SS (+45 mV)", 0.045)]:
        ir0, it0, r_fresh = run_corner_pair(dv_glob, 0.0)
        ir6, it6, r_aged = run_corner_pair(dv_glob, 0.060)
        print(f"Corner {corner:<12} | I_ref = {ir0*1e9:7.2f} nA | R_fresh = {r_fresh:.4f} | R_60mV = {r_aged:.4f}")

    print("\n=== 4. Novelty 1: Self-Calibrating Arrhenius-Ratio ΔV_th Estimator Across 0-100C & Corners ===")
    rng = np.random.default_rng(42)
    sigma_vth = 0.01186
    K = 4
    true_dvs, est_dvs, raw_r_errs = [], [], []
    for _ in range(2000):
        dv_true = rng.uniform(0.0, 0.070)
        tc = rng.uniform(0.0, 100.0)
        dv_glob = rng.uniform(-0.045, 0.045)  # FF to SS corner shift
        v0_t = 0.03770 * ((tc + 273.15) / 300.15)
        i_nom_t = 67.63e-9 * np.exp(-(dv_glob) / v0_t) * np.exp(0.068 * (tc - 27.0))
        mr = rng.normal(0, sigma_vth, size=K)
        mt = rng.normal(0, sigma_vth, size=K)
        ir = np.mean(i_nom_t * np.exp(-mr / v0_t))
        it = np.mean(i_nom_t * np.exp(-(dv_true + mt) / v0_t))
        r_obs = it / ir
        # In-situ temperature estimate from I_ref + closed-form ΔV_hat
        t_hat = 27.0 + np.log(ir / 67.63e-9) / 0.068
        t_hat = np.clip(t_hat, -20.0, 130.0)
        v0_hat = 0.03770 * ((t_hat + 273.15) / 300.15)
        dv_hat = -v0_hat * np.log(max(r_obs, 1e-6))
        true_dvs.append(dv_true * 1e3)
        est_dvs.append(dv_hat * 1e3)
    mae_mv = np.mean(np.abs(np.array(true_dvs) - np.array(est_dvs)))
    r2_val = np.corrcoef(true_dvs, est_dvs)[0, 1] ** 2
    print(f"2,000 chips across 0-100 C & FF-SS corners -> ΔV_th Estimation MAE = {mae_mv:.2f} mV, R^2 = {r2_val:.4f}")

    print("\n=== 5. Novelty 2: Mismatch-Entangled Watermark vs. Physical-Possession Cloning ===")
    # Genuine enrolled chip has native mismatch R_native and programmed watermark shifts (0 or 60 mV)
    bits = rng.integers(0, 2, size=256)
    mr_gen = rng.normal(0, sigma_vth, size=(256, K))
    mt_gen = rng.normal(0, sigma_vth, size=(256, K))
    r_native_gen = np.mean(np.exp(-(mt_gen - mr_gen) / 0.03770), axis=1)
    dv_prog = np.where(bits == 1, 0.060, 0.0)[:, None]
    r_enrolled = np.mean(np.exp(-(dv_prog + mt_gen - mr_gen) / 0.03770), axis=1)

    # Genuine chip re-reads under compound variation (0-85 C, 0.9-1.1 V, 2% noise)
    gen_corrs = []
    for _ in range(200):
        tc = rng.uniform(0.0, 85.0)
        vd = rng.uniform(0.9, 1.1)
        v0_t = 0.03770 * ((tc + 273.15) / 300.15)
        dibl = -0.009 * (vd - 1.0)
        r_read = np.mean(np.exp(-(dv_prog + mt_gen - mr_gen + dibl) / v0_t), axis=1) * rng.normal(1.0, 0.02, size=256)
        # Reconstruct normalized log-signature invariant to temperature slope
        sig_read = -np.log(np.maximum(r_read, 1e-6))
        sig_enr = -np.log(np.maximum(r_enrolled, 1e-6))
        gen_corrs.append(np.corrcoef(sig_read, sig_enr)[0, 1])

    # Clone chips under physical-possession irreversible BTI tuning (2 mV pulse granularity)
    clone_corrs, impossible_cells = [], []
    for _ in range(100):
        mr_cl = rng.normal(0, sigma_vth, size=(256, K))
        mt_cl = rng.normal(0, sigma_vth, size=(256, K))
        r_nat_cl = np.mean(np.exp(-(mt_cl - mr_cl) / 0.03770), axis=1)
        # Cells where blank clone already leaks LESS than target (r_nat_cl < r_enrolled) cannot be raised via positive BTI
        impossible_cells.append(np.sum(r_nat_cl < r_enrolled))
        c_dv = np.zeros((256, K))
        for idx in range(256):
            for _p in range(60):
                r_cur = np.mean(np.exp(-(c_dv[idx] + mt_cl[idx] - mr_cl[idx]) / 0.03770))
                if r_cur <= r_enrolled[idx]:
                    break
                c_dv[idx] += 0.002 * rng.normal(1.0, 0.15, size=K)
        r_cl_final = np.mean(np.exp(-(c_dv + mt_cl - mr_cl) / 0.03770), axis=1)
        clone_corrs.append(np.corrcoef(-np.log(r_cl_final), -np.log(r_enrolled))[0, 1])

    print(f"Genuine Enrolled Chip Correlation (200 compound-PVT reads): mean r = {np.mean(gen_corrs):.4f} (min = {np.min(gen_corrs):.4f})")
    print(f"Physical-Possession Clone Correlation (100 clone chips)   : mean r = {np.mean(clone_corrs):.4f} (max = {np.max(clone_corrs):.4f})")
    print(f"Physically Unreachable Cells on Blank Clone (R_clone,0 < R_enrolled): {np.mean(impossible_cells):.1f}/256 cells ({np.mean(impossible_cells)/256*100:.1f}%)")