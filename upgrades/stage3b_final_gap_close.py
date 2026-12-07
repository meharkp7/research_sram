import numpy as np

rng = np.random.default_rng(42)
SIGMA_VTH = 0.01186
K = 4
V0_27 = 0.03770
IR_27 = 67.63e-9
ALPHA_T = 0.068

# 1. Reference-Cell Partial-Aging Sensitivity (when power-gating has finite leakage)
print("=== 1. Reference-Cell Partial-Aging Sensitivity (Binary Screening AUC across 1,000 chips) ===")
bins = [(0.0, 0.0), (0.005, 0.020), (0.020, 0.045), (0.045, 0.070)]
for dv_ref_leak in [0.0, 0.002, 0.005, 0.010]:
    scores, labels = [], []
    for c_i, (lo, hi) in enumerate(bins):
        for _ in range(250):
            dv_tgt = rng.uniform(lo, hi)
            # Reference experiences small fraction of target stress due to finite power-gate leakage
            dv_ref = min(dv_ref_leak, 0.25 * dv_tgt)
            mr = rng.normal(0, SIGMA_VTH, size=K)
            mt = rng.normal(0, SIGMA_VTH, size=K)
            r_obs = np.mean(np.exp(-((dv_tgt + mt) - (dv_ref + mr)) / V0_27))
            scores.append(-r_obs)
            labels.append(1 if c_i >= 2 else 0)
    scores, labels = np.array(scores), np.array(labels)
    pos, neg = scores[labels == 1], scores[labels == 0]
    auc = (np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :])) / (len(pos) * len(neg))
    print(f"Max Ref Drift = {dv_ref_leak*1e3:4.1f} mV -> Binary Screening ROC-AUC = {auc:.4f}")

# 2. Temperature-Compensated Decision Boundary (ΔV_hat > 22 mV) vs Fixed Thresholds under Compound PVT + 10-Yr Aging
print("\n=== 2. Compound Variation + 10-Yr Recovery BER: Fixed Thresholds vs. Self-Calibrated ΔV_hat Decoder ===")
err_lin, err_log, err_comp = 0, 0, 0
total_bits = 0
for sc in range(100):
    n_b = 256
    b_sc = rng.integers(0, 2, size=n_b)
    mr_sc = rng.normal(0, SIGMA_VTH, size=(n_b, K))
    mt_sc = rng.normal(0, SIGMA_VTH, size=(n_b, K))
    sys_off = rng.normal(0, 0.00593)
    tc = rng.uniform(0.0, 85.0)
    vd = rng.uniform(0.9, 1.1)
    age_yr = rng.uniform(0.0, 10.0)

    dv1 = 0.060 * (0.58 + 0.42 / (1.0 + 0.35 * ((age_yr * 3.1536e7 / 60.55) ** 0.22)))
    dv0 = 0.00197 * (age_yr ** 0.30) if age_yr > 0 else 0.0
    dvs = np.where(b_sc == 1, dv1, dv0)[:, None]

    v0_t = V0_27 * ((tc + 273.15) / 300.15)
    dibl = -0.009 * (vd - 1.0)
    i_nom = IR_27 * np.exp(ALPHA_T * (tc - 27.0))

    ir_cells = np.mean(i_nom * np.exp(-(mr_sc + dibl) / v0_t), axis=1)
    it_cells = np.mean(i_nom * np.exp(-(dvs[:, 0][:, None] + mt_sc + sys_off + dibl) / v0_t), axis=1)
    r_n = (it_cells / ir_cells) * rng.normal(1.0, 0.02, size=n_b)

    # Self-calibrated ΔV_hat using macro median I_ref
    t_hat = np.clip(27.0 + np.log(np.median(ir_cells) / IR_27) / ALPHA_T, -10.0, 110.0)
    v0_hat = V0_27 * ((t_hat + 273.15) / 300.15)
    dv_hat = -v0_hat * np.log(np.maximum(r_n, 1e-6))

    err_lin += int(np.sum((r_n < 0.6616) != b_sc))
    err_log += int(np.sum((r_n < 0.4910) != b_sc))
    err_comp += int(np.sum((dv_hat > 0.022) != b_sc))
    total_bits += n_b

print(f"Fixed Linear Threshold (R < 0.6616)           -> Compound BER = {err_lin/total_bits*100:.3f}% ({err_lin}/{total_bits})")
print(f"Fixed Log Threshold    (R < 0.4910)           -> Compound BER = {err_log/total_bits*100:.3f}% ({err_log}/{total_bits})")
print(f"Self-Calibrated Decoder (ΔV_hat > 22.0 mV)    -> Compound BER = {err_comp/total_bits*100:.3f}% ({err_comp}/{total_bits})")