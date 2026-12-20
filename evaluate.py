"""All numbers and plots for the report. Run after predict.py testset.

python evaluate.py
Writes everything into results/.
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import f1_score

from train import CLASSES

MODELS = ["scratch", "resnet18"]
SEEDS = [0, 1, 2]
B = 2000                # bootstrap iterations
TARGET_ACCURACY = 0.95  # selective prediction: accuracy we want on accepted photos
rng = np.random.default_rng(0)
os.makedirs("results", exist_ok=True)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def read(model, seed, split):
    """Returns (dataframe, true labels as ids, logits matrix)."""
    df = pd.read_csv(f"runs/{model}_seed{seed}/{split}_logits.csv")
    y = df["true"].map(CLASSES.index).to_numpy()
    logits = df[[f"logit_{c}" for c in CLASSES]].to_numpy()
    return df, y, logits


def macro_f1(y, logits, idx=None):
    if idx is not None:
        y, logits = y[idx], logits[idx]
    return f1_score(y, logits.argmax(1), average="macro", labels=range(len(CLASSES)), zero_division=0)


def group_indices(groups):
    """{group: array of row indices} -> used to resample whole cars / photo sessions."""
    return [np.flatnonzero(groups == g) for g in np.unique(groups)]


def resample(groups_idx):
    pick = rng.integers(0, len(groups_idx), len(groups_idx))
    return np.concatenate([groups_idx[i] for i in pick])


# ---------- load everything ----------
val = {(m, s): read(m, s, "val") for m in MODELS for s in SEEDS}
test = {(m, s): read(m, s, "test") for m in MODELS for s in SEEDS}

labels = pd.read_csv("data/test_own/labels.csv").set_index("file")
test_df = test[("resnet18", 0)][0]
test_info = labels.loc[test_df["file"].map(os.path.basename)]
cars = group_indices(test_info["car_id"].to_numpy())

meta = pd.read_csv("data/web/metadata.csv").set_index("path")
val_groups = group_indices(meta.loc[val[("resnet18", 0)][0]["file"], "group"].to_numpy())

# ---------- 1. every run: val and test macro-F1 ----------
rows = []
for (m, s) in val:
    rows.append([m, s, macro_f1(*val[(m, s)][1:]), macro_f1(*test[(m, s)][1:])])
runs = pd.DataFrame(rows, columns=["model", "seed", "val_macro_f1", "test_macro_f1"])
runs.to_csv("results/runs.csv", index=False)
print(runs.groupby("model")[["val_macro_f1", "test_macro_f1"]].agg(["mean", "std"]).round(3))


def mean_f1(data, model, idx):
    """Macro-F1 averaged over the 3 seeds, on the rows idx."""
    return np.mean([macro_f1(*data[(model, s)][1:], idx) for s in SEEDS])


# ---------- 2. main comparison: paired bootstrap over the same phone photos ----------
all_test = np.arange(len(test_df))
diff = mean_f1(test, "resnet18", all_test) - mean_f1(test, "scratch", all_test)
boot = []
for _ in range(B):
    idx = resample(cars)  # same resampled cars for both models = paired
    boot.append(mean_f1(test, "resnet18", idx) - mean_f1(test, "scratch", idx))
lo, hi = np.percentile(boot, [2.5, 97.5])
print(f"\nresnet18 - scratch, phone macro-F1: {diff:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")

# ---------- 3. domain drop: val minus phone, val and phone resampled independently ----------
all_val = np.arange(len(val[("resnet18", 0)][1]))
drop = mean_f1(val, "resnet18", all_val) - mean_f1(test, "resnet18", all_test)
boot_drop = [mean_f1(val, "resnet18", resample(val_groups)) - mean_f1(test, "resnet18", resample(cars))
             for _ in range(B)]
dlo, dhi = np.percentile(boot_drop, [2.5, 97.5])
print(f"domain drop (resnet18): {drop:.3f}  95% CI [{dlo:.3f}, {dhi:.3f}]")

with open("results/main_results.txt", "w") as f:
    f.write(f"resnet18_minus_scratch={diff:.4f} ci=[{lo:.4f},{hi:.4f}]\n")
    f.write(f"domain_drop_resnet18={drop:.4f} ci=[{dlo:.4f},{dhi:.4f}]\n")


# ---------- 4. calibration: ECE before/after temperature scaling ----------
def nll(y, probs):
    return -np.mean(np.log(probs[np.arange(len(y)), y] + 1e-12))


def ece(y, probs, bins=15):
    """Expected Calibration Error: weighted mean |accuracy - confidence| over bins."""
    conf, correct = probs.max(1), probs.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        in_bin = (conf > a) & (conf <= b)
        if in_bin.any():
            total += in_bin.mean() * abs(correct[in_bin].mean() - conf[in_bin].mean())
    return total


def fit_temperature(y, logits):
    """Grid search for T that minimises NLL on VALIDATION data."""
    grid = np.arange(0.5, 5.0, 0.01)
    return grid[np.argmin([nll(y, softmax(logits / t)) for t in grid])]


cal_rows = []
for s in SEEDS:
    _, yv, lv = val[("resnet18", s)]
    _, yt, lt = test[("resnet18", s)]
    T = fit_temperature(yv, lv)
    cal_rows.append([s, T, ece(yv, softmax(lv)), ece(yv, softmax(lv / T)),
                     ece(yt, softmax(lt)), ece(yt, softmax(lt / T))])
cal = pd.DataFrame(cal_rows, columns=["seed", "T", "val_ece_before", "val_ece_after",
                                      "test_ece_before", "test_ece_after"])
cal.to_csv("results/calibration.csv", index=False)
print("\n", cal.round(3))


def reliability(ax, y, probs, title, bins=10):
    conf, correct = probs.max(1), probs.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1)
    centers, accs = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        in_bin = (conf > a) & (conf <= b)
        if in_bin.any():
            centers.append(conf[in_bin].mean())
            accs.append(correct[in_bin].mean())
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.plot(centers, accs, "o-")
    ax.set(title=f"{title}\nECE={ece(y, probs):.3f}", xlabel="confidence", ylabel="accuracy")


_, yv, lv = val[("resnet18", 0)]
_, yt, lt = test[("resnet18", 0)]
T0 = cal.loc[0, "T"]
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
reliability(axes[0], yt, softmax(lt), "phone test, before")
reliability(axes[1], yt, softmax(lt / T0), f"phone test, after (T={T0:.2f})")
plt.tight_layout(); plt.savefig("results/reliability.png", dpi=150); plt.close()


# ---------- 5. selective prediction: abstain when confidence is low ----------
def coverage_accuracy(y, probs):
    conf, correct = probs.max(1), probs.argmax(1) == y
    order = np.argsort(-conf)  # most confident first
    k = np.arange(1, len(y) + 1)
    return conf[order], k / len(y), np.cumsum(correct[order]) / k


conf_v, cov_v, acc_v = coverage_accuracy(yv, softmax(lv / T0))
ok = acc_v >= TARGET_ACCURACY
threshold = conf_v[np.flatnonzero(ok)[-1]] if ok.any() else 1.0  # chosen on VAL only
probs_t = softmax(lt / T0)
accepted = probs_t.max(1) >= threshold
test_cov = accepted.mean()
test_acc = (probs_t.argmax(1) == yt)[accepted].mean() if accepted.any() else float("nan")
print(f"\nthreshold {threshold:.3f} (val accuracy >= {TARGET_ACCURACY}): "
      f"phone coverage {test_cov:.2f}, phone accuracy on accepted {test_acc:.2f}, "
      f"phone accuracy without abstaining {(probs_t.argmax(1) == yt).mean():.2f}")
with open("results/selective.txt", "w") as f:
    f.write(f"temperature={T0}\nthreshold={threshold}\n")

_, cov_t, acc_t = coverage_accuracy(yt, probs_t)
plt.figure(figsize=(5, 4))
plt.plot(cov_v, acc_v, label="validation (web)")
plt.plot(cov_t, acc_t, label="phone test")
plt.axvline(test_cov, ls="--", color="gray", label=f"threshold {threshold:.2f}")
plt.xlabel("coverage"); plt.ylabel("accuracy on accepted"); plt.legend()
plt.tight_layout(); plt.savefig("results/coverage_accuracy.png", dpi=150); plt.close()

# ---------- 6. accuracy by condition (resnet18, mean over seeds) ----------
correct = np.mean([test[("resnet18", s)][2].argmax(1) == test[("resnet18", s)][1]
                   for s in SEEDS], axis=0)
for column in ["light", "view", "badge_visible"]:
    print(pd.Series(correct, index=test_info[column].values).groupby(level=0)
          .agg(["mean", "count"]).round(2).rename(columns={"mean": "accuracy"}))

# ---------- 7. failure gallery: errors of resnet18 seed 0 ----------
wrong = np.flatnonzero(probs_t.argmax(1) != yt)
with open("results/errors.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["file", "true", "pred", "confidence", "light", "view",
                     "badge_visible", "cause"])
    for i in wrong:
        info = test_info.iloc[i]
        writer.writerow([os.path.basename(test_df["file"][i]), CLASSES[yt[i]],
                         CLASSES[probs_t[i].argmax()], f"{probs_t[i].max():.2f}",
                         info["light"], info["view"], info["badge_visible"], ""])

cols = 6
rows_n = max(1, int(np.ceil(len(wrong) / cols)))
fig, axes = plt.subplots(rows_n, cols, figsize=(cols * 2.5, rows_n * 2.8))
for ax in np.ravel(axes):
    ax.axis("off")
for ax, i in zip(np.ravel(axes), wrong):
    ax.imshow(Image.open(test_df["file"][i]))
    ax.set_title(f"{os.path.basename(test_df['file'][i])}\ntrue {CLASSES[yt[i]]}, "
                 f"pred {CLASSES[probs_t[i].argmax()]}", fontsize=8)
plt.tight_layout(); plt.savefig("results/failure_gallery.jpg", dpi=100); plt.close()
print(f"\n{len(wrong)} errors -> results/errors.csv (fill in 'cause'), results/failure_gallery.jpg")
