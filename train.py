"""Train one model with one seed.

python train.py scratch 0     # small CNN from scratch, seed 0
python train.py resnet18 0    # ImageNet-pretrained ResNet-18, fine-tuned, seed 0

Saves runs/<model>_seed<seed>/model.pt and val_logits.csv,
and appends one row to experiments.csv.
"""
import csv
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

CLASSES = ["changan", "hyundai", "kia", "lexus", "toyota"]
EPOCHS = {"scratch": 20, "resnet18": 10}
LR = {"scratch": 1e-3, "resnet18": 3e-4}
BATCH = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NORMALIZE = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
TRAIN_TF = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3),
    transforms.ToTensor(), NORMALIZE])
EVAL_TF = transforms.Compose([
    transforms.Resize(224), transforms.CenterCrop(224),
    transforms.ToTensor(), NORMALIZE])


class Images(Dataset):
    def __init__(self, paths, labels, tf):
        self.paths, self.labels, self.tf = paths, labels, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.tf(img), self.labels[i]


def web_split(split):
    """Paths and label ids of the web images in 'train' or 'val'."""
    with open("data/web/metadata.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split
                and os.path.exists(r["path"])]  # files deleted by hand during cleaning are skipped
    return [r["path"] for r in rows], [CLASSES.index(r["brand"]) for r in rows]


def small_cnn(n_classes):
    """4 blocks of conv-batchnorm-relu-maxpool, then global average pooling."""
    layers, channels = [], [3, 32, 64, 128, 256]
    for c_in, c_out in zip(channels, channels[1:]):
        layers += [nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out),
                   nn.ReLU(), nn.MaxPool2d(2)]
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Dropout(0.3), nn.Linear(256, n_classes))


def build_model(name, pretrained=True):
    if name == "scratch":
        return small_cnn(len(CLASSES))
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))  # new head for 5 brands
    return model


@torch.no_grad()
def predict_logits(model, loader):
    model.eval()
    return torch.cat([model(x.to(DEVICE)).cpu() for x, _ in loader]).numpy()


def save_logits(path, files, labels, logits):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "true"] + [f"logit_{c}" for c in CLASSES])
        for file, y, row in zip(files, labels, logits):
            writer.writerow([file, CLASSES[y]] + [f"{v:.5f}" for v in row])


def main(model_name, seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    run_dir = f"runs/{model_name}_seed{seed}"
    os.makedirs(run_dir, exist_ok=True)

    train_paths, train_y = web_split("train")
    val_paths, val_y = web_split("val")
    train_loader = DataLoader(Images(train_paths, train_y, TRAIN_TF), BATCH,
                              shuffle=True, num_workers=2)
    val_loader = DataLoader(Images(val_paths, val_y, EVAL_TF), BATCH, num_workers=2)

    model = build_model(model_name).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR[model_name], weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    start = time.time()

    for epoch in range(EPOCHS[model_name]):
        model.train()
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            loss = loss_fn(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        val_pred = predict_logits(model, val_loader).argmax(1)
        val_f1 = f1_score(val_y, val_pred, average="macro", zero_division=0)
        print(f"epoch {epoch + 1}: last batch loss {loss.item():.3f}, val macro-F1 {val_f1:.3f}")

    torch.save(model.state_dict(), f"{run_dir}/model.pt")
    val_logits = predict_logits(model, val_loader)
    save_logits(f"{run_dir}/val_logits.csv", val_paths, val_y, val_logits)

    new_log = not os.path.exists("experiments.csv")
    with open("experiments.csv", "a", newline="") as f:
        writer = csv.writer(f)
        if new_log:
            writer.writerow(["model", "seed", "epochs", "lr", "n_train", "n_val",
                             "val_acc", "val_macro_f1", "train_minutes", "device",
                             "torch", "command"])
        val_pred = val_logits.argmax(1)
        writer.writerow([model_name, seed, EPOCHS[model_name], LR[model_name],
                         len(train_y), len(val_y),
                         f"{accuracy_score(val_y, val_pred):.4f}",
                         f"{f1_score(val_y, val_pred, average='macro', zero_division=0):.4f}",
                         f"{(time.time() - start) / 60:.1f}",
                         torch.cuda.get_device_name() if DEVICE == "cuda" else "cpu",
                         torch.__version__, f"python train.py {model_name} {seed}"])


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
