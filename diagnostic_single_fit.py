import sys
import pandas as pd
import numpy as np
from scipy.stats import norm

cat_order = ["Fresh", "Lightly Aged", "Moderately Aged", "Severely Aged"]

df = pd.read_csv(sys.argv[1])
print(f"Loaded {len(df)} rows.")
print("Unique category values found in file:", df["category"].unique())
print("Category counts:\n", df["category"].value_counts())
print()

means = df.groupby("category")["ratio"].mean().reindex(cat_order)
stds = df.groupby("category")["ratio"].std().reindex(cat_order)
print("Per-category mean/std computed from your data:")
for cat in cat_order:
    print(f"  {cat!r:20s} mean={means[cat]}  std={stds[cat]}")
print()

L = pd.DataFrame({cat: norm.pdf(df["ratio"], means[cat], stds[cat]) for cat in cat_order}, index=df.index)
row_sums = L.sum(axis=1)
post = L.div(row_sums, axis=0)
pred = post.idxmax(axis=1)

acc = (pred == df["category"]).mean()
print(f"Single-fit accuracy (no bootstrap): {acc*100:.1f}%")

print("\nFirst 10 rows: true category vs predicted, and the row's ratio value")
for i in range(10):
    print(f"  ratio={df['ratio'].iloc[i]:.4f}  true={df['category'].iloc[i]:16s}  pred={pred.iloc[i]}")