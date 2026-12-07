"""
Phase 4 Enhancement 1: Sensitivity Analysis
Sweeps the process-mismatch noise magnitude and re-evaluates the Aging Index
classifier at each level, to show how robust (or fragile) the framework is
to the mismatch-noise assumption.

Run with: python3 sensitivity_analysis.py
Requires: numpy, matplotlib, scipy  (install with: pip3 install numpy matplotlib scipy)
"""
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)  # reproducibility

# ---- Physics parameters, matching your validated LTspice model ----
Ioff_fresh = 10e-9   # baseline leakage, nA
S_mV = 90            # subthreshold swing, mV/decade

# Category dvth ranges (mV), matching your Phase 4 category definitions
category_dvth_ranges = {
    'Fresh': (0, 0),
    'Lightly Aged': (5, 20),
    'Moderately Aged': (20, 45),
    'Severely Aged': (45, 70),
}

N_SAMPLES = 100  # per category, per noise level

def generate_dataset(mismatch_sigma_dex, dvth_ranges, n=N_SAMPLES):
    """
    mismatch_sigma_dex: std-dev of the log10 mismatch factor (dex = decades).
    Your original assumption was 0.05 dex (~ what we called ioff_mismatch sigma).
    """
    all_ratio, all_labels = [], []
    for label, (lo, hi) in dvth_ranges.items():
        dvth = np.random.uniform(lo, hi, n) / 1000  # mV -> V
        mismatch_ref = 10**(np.random.normal(0, mismatch_sigma_dex, n))
        mismatch_tgt = 10**(np.random.normal(0, mismatch_sigma_dex, n))
        iref = Ioff_fresh * mismatch_ref
        itarget = Ioff_fresh * mismatch_tgt * 10**(-1000*dvth/S_mV)
        ratio = itarget/iref
        all_ratio.extend(ratio)
        all_labels.extend([label]*n)
    return np.array(all_ratio), np.array(all_labels)

def evaluate_classifier(ratio, labels, categories):
    means = [ratio[labels==c].mean() for c in categories]
    # order categories by mean descending (Fresh highest ratio, Severe lowest)
    order = np.argsort(means)[::-1]
    ordered_cats = [categories[i] for i in order]
    ordered_means = [means[i] for i in order]
    thresholds = [(ordered_means[i]+ordered_means[i+1])/2 for i in range(len(ordered_means)-1)]

    def classify(r):
        for i, t in enumerate(thresholds):
            if r > t:
                return ordered_cats[i]
        return ordered_cats[-1]

    predictions = np.array([classify(r) for r in ratio])
    accuracy = (predictions == labels).mean()

    # simple d-prime between Fresh and Severely Aged (most extreme pair)
    fresh_r = ratio[labels=='Fresh']
    severe_r = ratio[labels=='Severely Aged']
    pooled_std = np.sqrt((fresh_r.std()**2 + severe_r.std()**2)/2)
    d_prime = abs(fresh_r.mean() - severe_r.mean())/pooled_std if pooled_std>0 else 0

    return accuracy, d_prime

# ---- Sweep mismatch magnitude ----
categories = list(category_dvth_ranges.keys())
baseline_sigma = 0.05  # your original assumption
sweep_multipliers = np.linspace(0.5, 2.0, 16)  # 50% to 200% of baseline

results = []
for mult in sweep_multipliers:
    sigma = baseline_sigma * mult
    ratio, labels = generate_dataset(sigma, category_dvth_ranges)
    acc, dprime = evaluate_classifier(ratio, labels, categories)
    results.append((mult, sigma, acc, dprime))
    print(f"Noise multiplier={mult:.2f}x (sigma={sigma:.4f})  Accuracy={acc*100:.1f}%  d'={dprime:.2f}")

results = np.array(results)

# ---- Plot ----
fig, ax1 = plt.subplots(figsize=(9,5.5))
ax1.plot(results[:,1]*100, results[:,2]*100, 'o-', color='steelblue', linewidth=2, markersize=6, label='Classification Accuracy')
ax1.axvline(baseline_sigma*100, color='gray', linestyle='--', linewidth=1, label='Current operating point (5%)')
ax1.set_xlabel('Mismatch Noise Std Dev (% of Vth, log-scale sigma)')
ax1.set_ylabel('Classification Accuracy (%)', color='steelblue')
ax1.tick_params(axis='y', labelcolor='steelblue')

ax2 = ax1.twinx()
ax2.plot(results[:,1]*100, results[:,3], 's-', color='darkorange', linewidth=2, markersize=6, label="d' (Fresh vs Severe)")
ax2.set_ylabel("Discriminability d'", color='darkorange')
ax2.tick_params(axis='y', labelcolor='darkorange')

ax1.set_title('Sensitivity of Aging Index Classifier to Process-Mismatch Assumption')
fig.legend(loc='lower left', bbox_to_anchor=(0.12,0.12))
ax1.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('sensitivity_analysis_result.png', dpi=150)
print("\nSaved plot to sensitivity_analysis_result.png")
print("\nPaste the full printed table above back into the chat once this finishes running.")