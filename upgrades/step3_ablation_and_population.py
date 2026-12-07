import os
import re
import tempfile
import subprocess
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NMOS_REF_PM = os.path.join(REPO_ROOT, "45nm_HP_nmos_ref_param.pm")
NMOS_TGT_PM = os.path.join(REPO_ROOT, "45nm_HP_nmos_target_param.pm")

SPICE_TEMP_TEMPLATE = """* Step 3: 45nm BSIM4 Temperature Calibration Point in ngspice
.include "{nmos_ref_pm}"
.include "{nmos_tgt_pm}"

.param vth0_ref = 0.46893
.param vth0_target = 0.46893
.temp {temp}

Mref    d1 0 0 0 nmos_ref    l=45n w=3.2u
Mtarget d2 0 0 0 nmos_target l=45n w=3.2u

Vref    d1 0 1.0
Vtarget d2 0 1.0

.control
op
print i(Vref)
.endc
.end
"""

def calibrate_ngspice_temp():
    temps = np.array([0.0, 25.0, 50.0, 75.0, 100.0])
    irefs = []
    for tval in temps:
        sp_code = SPICE_TEMP_TEMPLATE.format(
            nmos_ref_pm=NMOS_REF_PM,
            nmos_tgt_pm=NMOS_TGT_PM,
            temp=tval,
        )
        with tempfile.NamedTemporaryFile("w", suffix=".sp", delete=False) as tf:
            tf.write(sp_code)
            sp_path = tf.name
        try:
            proc = subprocess.run(["ngspice", "-b", sp_path], capture_output=True, text=True, check=True)
            m = re.search(r"i\(vref\)\s*=\s*([+-]?\d+\.\d+e[+-]?\d+)", proc.stdout, re.I)
            irefs.append(abs(float(m.group(1))))
        finally:
            if os.path.exists(sp_path):
                os.remove(sp_path)
    return temps, np.array(irefs)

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

    score_for_auc = features if increasing else -features
    auc = exact_roc_auc(y_bin, score_for_auc)
    return np.mean(accs) * 100.0, np.std(accs) * 100.0, auc

if __name__ == "__main__":
    temps_cal, irefs_cal = calibrate_ngspice_temp()
    poly_log_i = np.polyfit(temps_cal, np.log(irefs_cal), 2)

    def bsim4_pair_currents(vth_ref, vth_tgt, temp_c):
        v0_t = 0.03770 * ((temp_c + 273.15) / 300.15)
        i_nom_t = np.exp(np.polyval(poly_log_i, temp_c))
        vth0 = 0.46893
        i_ref = i_nom_t * np.exp(-(vth_ref - vth0) / v0_t)
        i_tgt = i_nom_t * np.exp(-(vth_tgt - vth0) / v0_t)
        return i_ref, i_tgt

    rng = np.random.default_rng(42)
    sigma_vth = 0.01186
    K = 4

    # === Step 3A: Direct Classifier Ablation across 160 Independent Chips (0-100 C) ===
    bins = [(0.0, 0.0), (0.005, 0.020), (0.020, 0.045), (0.045, 0.070)]
    f_raw_itgt, f_diff_di, f_ratio_r = [], [], []
    y_4class, y_bin = [], []

    for cls_idx, (lo, hi) in enumerate(bins):
        for _ in range(40):
            dvth = rng.uniform(lo, hi)
            temp_chip = rng.uniform(0.0, 100.0)
            mm_r = rng.normal(0, sigma_vth, size=K)
            mm_t = rng.normal(0, sigma_vth, size=K)
            ir, it = bsim4_pair_currents(0.46893 + mm_r, 0.46893 + dvth + mm_t, temp_chip)
            f_raw_itgt.append(np.mean(it))
            f_diff_di.append(np.mean(ir - it))
            f_ratio_r.append(np.mean(it / ir))
            y_4class.append(cls_idx)
            y_bin.append(1 if cls_idx >= 2 else 0)

    f_raw_itgt = np.array(f_raw_itgt)
    f_diff_di = np.array(f_diff_di)
    f_ratio_r = np.array(f_ratio_r)
    y_4class = np.array(y_4class)
    y_bin = np.array(y_bin)

    print("=== Step 3A: Direct Classifier Ablation (160 Chips, 0-100 C Thermal Variation + Mismatch) ===")
    print(f"{'Feature Representation':<32} | {'4-Class CV Acc (%)':<20} | {'Binary Screening ROC-AUC'}")
    print("-" * 82)
    for name, feat in [
        ("Raw Target Current (I_target)", f_raw_itgt),
        ("Raw Current Diff (I_ref - I_tgt)", f_diff_di),
        ("Normalized Ratio (R = I_tgt/I_ref)", f_ratio_r),
    ]:
        acc_m, acc_s, auc = eval_cv_and_auc(feat, y_4class, y_bin)
        print(f"{name:<32} | {acc_m:5.1f}% ± {acc_s:4.1f}%       | {auc:.3f}")

    # === Step 3B: 100-Chip Digital Tattoo Population BER (25,600 bits) ===
    n_chips, n_bits = 100, 256
    th_linear = 0.6616
    th_log = 0.4910
    ber_lin_list, ber_log_list = [], []

    for _ in range(n_chips):
        bits = rng.integers(0, 2, size=n_bits)
        dvths = np.where(bits == 1, 0.060, 0.0)
        mm_r = rng.normal(0, sigma_vth, size=(n_bits, K))
        mm_t = rng.normal(0, sigma_vth, size=(n_bits, K))
        ir, it = bsim4_pair_currents(0.46893 + mm_r, 0.46893 + dvths[:, None] + mm_t, 25.0)
        r_cell = np.mean(it / ir, axis=1)
        r_read = r_cell * rng.normal(1.0, 0.02, size=n_bits)
        ber_lin_list.append(np.mean((r_read < th_linear) != bits) * 100.0)
        ber_log_list.append(np.mean((r_read < th_log) != bits) * 100.0)

    ber_lin_arr = np.array(ber_lin_list)
    ber_log_arr = np.array(ber_log_list)
    print("\n=== Step 3B: 100-Chip Digital Tattoo Population BER (25,600 Bits, 25 C, 2% Read Noise) ===")
    print(f"Linear Midpoint (th = 0.6616) -> Mean BER: {np.mean(ber_lin_arr):.3f}% (SD: {np.std(ber_lin_arr):.3f}%, 95% CI: {np.percentile(ber_lin_arr, 2.5):.3f}%-{np.percentile(ber_lin_arr, 97.5):.3f}%), Zero-Error Chips: {np.sum(ber_lin_arr == 0)}/100")
    print(f"Log Midpoint    (th = 0.4910) -> Mean BER: {np.mean(ber_log_arr):.3f}% (SD: {np.std(ber_log_arr):.3f}%, 95% CI: {np.percentile(ber_log_arr, 2.5):.3f}%-{np.percentile(ber_log_arr, 97.5):.3f}%), Zero-Error Chips: {np.sum(ber_log_arr == 0)}/100")