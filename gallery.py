"""Failure gallery grouped by cause (column 'cause' in results/errors.csv, filled in by hand).

python gallery.py  ->  results/failure_gallery_by_cause.jpg
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

PER_CAUSE = 6  # how many examples to show for each cause

errors = pd.read_csv("results/errors.csv").dropna(subset=["cause"])
print(errors["cause"].value_counts())  # how many labelled errors per cause

causes = errors["cause"].value_counts().index  # most frequent cause first
fig, axes = plt.subplots(len(causes), PER_CAUSE, figsize=(PER_CAUSE * 2.5, len(causes) * 2.8))
for row, cause in enumerate(causes):
    examples = errors[errors["cause"] == cause].head(PER_CAUSE)
    for col in range(PER_CAUSE):
        ax = axes[row, col] if len(causes) > 1 else axes[col]
        ax.axis("off")
        if col < len(examples):
            e = examples.iloc[col]
            ax.imshow(Image.open("data/test_own/images/" + e["file"]))
            ax.set_title(f"{e['file']}\ntrue {e['true']} -> {e['pred']} ({e['confidence']})",
                         fontsize=7)
    first = axes[row, 0] if len(causes) > 1 else axes[0]
    first.text(-0.1, 0.5, cause, transform=first.transAxes, rotation=90,
               ha="right", va="center", fontsize=12, weight="bold")
plt.tight_layout()
plt.savefig("results/failure_gallery_by_cause.jpg", dpi=110)
print("saved results/failure_gallery_by_cause.jpg")
