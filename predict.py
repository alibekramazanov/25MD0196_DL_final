"""Predictions with trained models.

python predict.py testset          # run ONCE at the end: test_logits.csv for every run
python predict.py demo photo.jpg   # inference demo on a new photo
"""
import csv
import glob
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

from train import CLASSES, DEVICE, EVAL_TF, Images, build_model, predict_logits, save_logits

DEMO_RUN = "runs/resnet18_seed0"


def load(run_dir):
    model_name = os.path.basename(run_dir).split("_seed")[0]
    model = build_model(model_name, pretrained=False)
    model.load_state_dict(torch.load(f"{run_dir}/model.pt", map_location=DEVICE))
    return model.to(DEVICE)


def testset():
    with open("data/test_own/labels.csv") as f:
        rows = list(csv.DictReader(f))
    paths = ["data/test_own/images/" + r["file"] for r in rows]
    labels = [CLASSES.index(r["brand"]) for r in rows]
    loader = DataLoader(Images(paths, labels, EVAL_TF), batch_size=32)
    for run_dir in sorted(glob.glob("runs/*_seed*")):
        logits = predict_logits(load(run_dir), loader)
        save_logits(f"{run_dir}/test_logits.csv", paths, labels, logits)
        print(run_dir, "done")


def demo(image_path):
    from PIL import Image
    # temperature and threshold come from evaluate.py (fitted on validation data)
    with open("results/selective.txt") as f:
        settings = dict(line.strip().split("=") for line in f)
    T, threshold = float(settings["temperature"]), float(settings["threshold"])

    x = EVAL_TF(Image.open(image_path).convert("RGB")).unsqueeze(0).to(DEVICE)
    model = load(DEMO_RUN).eval()
    with torch.no_grad():
        probs = torch.softmax(model(x) / T, dim=1)[0].cpu().numpy()
    for i in np.argsort(-probs):
        print(f"{CLASSES[i]:10s} {probs[i]:.3f}")
    if probs.max() < threshold:
        print(f"\nNOT SURE (confidence {probs.max():.2f} < {threshold:.2f}) -> abstain")
    else:
        print(f"\nPrediction: {CLASSES[probs.argmax()]}")


if __name__ == "__main__":
    if sys.argv[1] == "testset":
        testset()
    else:
        demo(sys.argv[2])
