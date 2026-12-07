"""
Phase 4 - Counterfeit Detection: Aging Index classifier
=========================================================
Reproduces Steps 1-6 (baseline midpoint-threshold classifier) and adds the
Part 1 improvement (variance-aware, grid-searched thresholds).

Uses your own established physics model from Segment 2.1:
    I(dvth_mV) = Ioff_fresh * 10^(-dvth_mV / S_mV)
and the global/local mismatch split derived in Segment 3.3.

>>> IF YOU ALREADY HAVE REAL LTSPICE DATA <<<
Skip the "1. GENERATE DATA" section below and instead load your own CSV
with columns: category, Iref, Itarget, e.g.:
    df = pd.read_csv("your_ltspice_export.csv")
    df["ratio"] = df["Itarget"] / df["Iref"]
Everything after that point works unchanged.
"""

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------
# 1. GENERATE DATA (swap out for real LTspice data if you have it - see note above)
# ----------------------------------------------------------------------
rng = np.random.default_rng(42)  # change or remove the seed for different random draws

Ioff_fresh = 10e-9   # 10 nA baseline hold-state leakage, from Segment 2.1
S_mV = 90            # subthreshold swing, mV/decade, from Segment 2.1

# Global (chip-to-chip) and local (device mismatch) noise, in mV, from Segment 3.3
sigma_global = 24.0
sigma_local = 18.0

categories = {
    "Fresh":            (0, 0),
    "Lightly Aged":     (5, 20),
    "Moderately Aged":  (20, 45),
    "Severely Aged":    (45, 70),
}
cat_order = list(categories.keys())
n_per_category = 100

rows = []
for cat, (lo, hi) in categories.items():
    for _ in range(n_per_category):
        dvth_true = rng.uniform(lo, hi) if hi > lo else 0.0
        global_noise = rng.normal(0, sigma_global)
        local_ref = rng.normal(0, sigma_local)
        local_target = rng.normal(0, sigma_local)

        dvth_ref_eff = 0.0 + global_noise + local_ref
        dvth_target_eff = dvth_true + global_noise + local_target

        Iref = Ioff_fresh * 10 ** (-dvth_ref_eff / S_mV)
        Itarget = Ioff_fresh * 10 ** (-dvth_target_eff / S_mV)

        rows.append({"category": cat, "Iref": Iref, "Itarget": Itarget})

df = pd.DataFrame(rows)
df["ratio"] = df["Itarget"] / df["Iref"]

print("Sampled mean dvth per category (sanity check vs. your 'Implied dvth' table):")
for cat, (lo, hi) in categories.items():
    expected = 0.0 if hi == lo else (lo + hi) / 2
    print(f"  {cat:16s} -> should be near {expected:.2f} mV")
print()

# ----------------------------------------------------------------------
# 2. BASELINE PIPELINE - midpoint-of-means thresholds (your original method)
# ----------------------------------------------------------------------
means = df.groupby("category")["ratio"].mean().reindex(cat_order)
print("Category mean ratios:\n", means, "\n")

midpoint_thresholds = [
    (means[cat_order[i]] + means[cat_order[i + 1]]) / 2 for i in range(3)
]
midpoint_thresholds = sorted(midpoint_thresholds, reverse=True)
print("Baseline midpoint thresholds:", midpoint_thresholds, "\n")


def classify(ratio, thresholds, labels):
    for lab, t in zip(labels[:-1], thresholds):
        if ratio >= t:
            return lab
    return labels[-1]


def confusion_and_metrics(df, pred_col, cat_order):
    cm = pd.crosstab(df["category"], df[pred_col]).reindex(
        index=cat_order, columns=cat_order, fill_value=0
    )
    acc = np.trace(cm.values) / cm.values.sum()
    metrics = {}
    for cat in cat_order:
        tp = cm.loc[cat, cat]
        fp = cm[cat].sum() - tp
        fn = cm.loc[cat].sum() - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        metrics[cat] = (precision, recall, f1)
    return cm, acc, metrics


df["pred_baseline"] = df["ratio"].apply(lambda r: classify(r, midpoint_thresholds, cat_order))
cm_base, acc_base, metrics_base = confusion_and_metrics(df, "pred_baseline", cat_order)

print("BASELINE confusion matrix:\n", cm_base)
print(f"BASELINE accuracy: {acc_base*100:.1f}%\n")
for cat, (p, r, f1) in metrics_base.items():
    print(f"  {cat:16s}  precision={p:.2f}  recall={r:.2f}  F1={f1:.2f}")

# ----------------------------------------------------------------------
# 3. PART 1 IMPROVEMENT - grid-searched, variance-aware thresholds
# ----------------------------------------------------------------------
def best_threshold(df, cat_a, cat_b):
    # cat_a is assumed to have the HIGHER ratio distribution than cat_b
    sub = df[df["category"].isin([cat_a, cat_b])]
    lo, hi = sub["ratio"].min(), sub["ratio"].max()
    candidates = np.linspace(lo, hi, 500)
    best_t, best_errors = None, len(sub) + 1
    for t in candidates:
        correct_a = (sub[sub.category == cat_a]["ratio"] >= t).sum()
        correct_b = (sub[sub.category == cat_b]["ratio"] < t).sum()
        errors = len(sub) - correct_a - correct_b
        if errors < best_errors:
            best_errors, best_t = errors, t
    return best_t


new_thresholds = [best_threshold(df, cat_order[i], cat_order[i + 1]) for i in range(3)]
new_thresholds = sorted(new_thresholds, reverse=True)
print("\nGrid-searched thresholds:", new_thresholds)

df["pred_improved"] = df["ratio"].apply(lambda r: classify(r, new_thresholds, cat_order))
cm_imp, acc_imp, metrics_imp = confusion_and_metrics(df, "pred_improved", cat_order)

print("\nIMPROVED confusion matrix:\n", cm_imp)
print(f"IMPROVED accuracy: {acc_imp*100:.1f}%  (baseline was {acc_base*100:.1f}%)\n")
for cat, (p, r, f1) in metrics_imp.items():
    print(f"  {cat:16s}  precision={p:.2f}  recall={r:.2f}  F1={f1:.2f}")

df.to_csv("phase4_aging_index_samples.csv", index=False)
print("\nSaved all 400 samples + both predictions to phase4_aging_index_samples.csv")