"""
Bootstrap confidence intervals for the Phase 4 classifier, using phase4_real_samples.csv
(columns: category, Iref, Itarget, ratio, pred_baseline, pred_improved).

For each bootstrap resample, this REFITS the per-category Gaussian model and re-derives
the counterfeit score from scratch - so the CI captures uncertainty in the whole pipeline,
not just evaluation of one fixed pre-trained model.

Usage:
    python3 bootstrap_confidence_intervals.py phase4_real_samples.csv
"""

import sys
import numpy as np
import pandas as pd
from scipy.stats import norm

cat_order = ["Fresh", "Lightly Aged", "Moderately Aged", "Severely Aged"]

def fit_and_classify(df):
    """Fit per-category Gaussian model on this dataframe, classify every row, return predictions + counterfeit scores."""
    means = df.groupby("category")["ratio"].mean().reindex(cat_order)
    stds = df.groupby("category")["ratio"].std().reindex(cat_order)
    stds = stds.replace(0, 1e-6)  # guard against zero-variance edge case in small resamples

    L = pd.DataFrame({cat: norm.pdf(df["ratio"], means[cat], stds[cat]) for cat in cat_order}, index=df.index)
    row_sums = L.sum(axis=1)
    row_sums = row_sums.replace(0, 1e-300)
    post = L.div(row_sums, axis=0)

    pred = post.idxmax(axis=1)
    counterfeit_score = post["Moderately Aged"] + post["Severely Aged"]
    return pred, counterfeit_score

def accuracy_fn(df):
    pred, _ = fit_and_classify(df)
    return (pred == df["category"]).mean()

def auc_fn(df):
    pred, score = fit_and_classify(df)
    true_counterfeit = df["category"].isin(["Moderately Aged", "Severely Aged"])
    n_pos, n_neg = true_counterfeit.sum(), (~true_counterfeit).sum()
    if n_pos == 0 or n_neg == 0:
        return np.nan
    thresholds = np.linspace(0, 1, 200)
    tpr, fpr = [], []
    for t in thresholds:
        pred_pos = score >= t
        tpr.append((pred_pos & true_counterfeit).sum() / n_pos)
        fpr.append((pred_pos & ~true_counterfeit).sum() / n_neg)
    tpr, fpr = np.array(tpr), np.array(fpr)
    order = np.argsort(fpr)
    return np.trapezoid(tpr[order], fpr[order])

def precision_recall_f1(df, cat):
    pred, _ = fit_and_classify(df)
    tp = ((pred == cat) & (df["category"] == cat)).sum()
    fp = ((pred == cat) & (df["category"] != cat)).sum()
    fn_ = ((pred != cat) & (df["category"] == cat)).sum()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn_) if (tp + fn_) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    return precision, recall, f1

def bootstrap(fn, df, n_boot, seed):
    rng = np.random.default_rng(seed)
    n = len(df)
    return np.array([fn(df.sample(n=n, replace=True, random_state=rng.integers(0, 1_000_000)).reset_index(drop=True)) for _ in range(n_boot)])

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 bootstrap_confidence_intervals.py <phase4_real_samples.csv>")
        sys.exit(1)

    df = pd.read_csv(sys.argv[1])
    print(f"Loaded {len(df)} samples.\n")
    print("Bootstrapping (refitting the classifier on each resample) - this may take a bit longer than before...\n")

    acc_boot = bootstrap(accuracy_fn, df, n_boot=500, seed=42)
    print(f"Accuracy:  {acc_boot.mean()*100:.1f}%  [95% CI: {np.percentile(acc_boot,2.5)*100:.1f}% - {np.percentile(acc_boot,97.5)*100:.1f}%]")

    auc_boot = bootstrap(auc_fn, df, n_boot=300, seed=43)
    print(f"ROC AUC:   {auc_boot.mean():.3f}  [95% CI: {np.percentile(auc_boot,2.5):.3f} - {np.percentile(auc_boot,97.5):.3f}]")
    print()

    print(f"{'Category':16s} | {'Precision (95% CI)':>22s} | {'Recall (95% CI)':>22s} | {'F1 (95% CI)':>22s}")
    print("-" * 90)
    rng = np.random.default_rng(123)
    n = len(df)
    for cat in cat_order:
        p_l, r_l, f_l = [], [], []
        for _ in range(300):
            sample = df.sample(n=n, replace=True, random_state=rng.integers(0, 1_000_000)).reset_index(drop=True)
            p, r, f = precision_recall_f1(sample, cat)
            p_l.append(p); r_l.append(r); f_l.append(f)
        p_a, r_a, f_a = np.array(p_l), np.array(r_l), np.array(f_l)
        print(f"{cat:16s} | {p_a.mean():.2f} [{np.percentile(p_a,2.5):.2f}-{np.percentile(p_a,97.5):.2f}] "
              f"| {r_a.mean():.2f} [{np.percentile(r_a,2.5):.2f}-{np.percentile(r_a,97.5):.2f}] "
              f"| {f_a.mean():.2f} [{np.percentile(f_a,2.5):.2f}-{np.percentile(f_a,97.5):.2f}]")

if __name__ == "__main__":
    main()