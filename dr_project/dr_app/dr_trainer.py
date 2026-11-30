"""CPU training pipeline: hybrid WOA hyper-parameter search + final SqueezeNet training."""
import os

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from django.conf import settings
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .dr_ml import (
    BATCH_SIZE, DEVICE, NUM_CLASSES, EDRDCM_SqueezeNet, apply_clahe, apply_gabor,
    build_transform, dataset_dir, model_file, reset_loaded_model,
)

FINAL_EPOCHS = 10
WOA_EPOCHS = 3
WOA_POPULATION = 5
PRINT_BATCH_EVERY = 20


class DRDataset(Dataset):
    def __init__(self, csv_path, img_dir, transform=None):
        df = pd.read_csv(csv_path)
        exists = [os.path.exists(os.path.join(img_dir, f"{i}.png")) for i in df["id_code"]]
        self.df = df[exists].reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform
        if len(self.df) == 0:
            raise FileNotFoundError(f"No images from {csv_path} were found in {img_dir}")
        print(f"✅ Loaded {len(self.df)} samples from {csv_path}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = cv2.imread(os.path.join(self.img_dir, f"{row['id_code']}.png"))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = apply_clahe(apply_gabor(img))
        if self.transform:
            img = self.transform(img)
        return img, int(row["diagnosis"])


class FocalLoss(nn.Module):
    def __init__(self, gamma=1.5):
        super().__init__()
        self.gamma = gamma
        self.ce = nn.CrossEntropyLoss(reduction="none")

    def forward(self, logits, targets):
        loss = self.ce(logits, targets)
        pt = torch.exp(-loss)
        return ((1 - pt) ** self.gamma * loss).mean()


def evaluate_fitness(hparams, train_loader):
    lr, wd, dropout, gamma = hparams
    print(f"🧪 Fitness | lr={lr:.6f}, wd={wd:.6f}, d={dropout:.3f}, g={gamma:.3f}")

    model = EDRDCM_SqueezeNet(dropout=float(dropout), pretrained=True).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=float(lr), weight_decay=float(wd))
    criterion = FocalLoss(float(gamma))

    model.train()
    loss_sum, n = 0.0, 0
    for i, (x, y) in enumerate(train_loader):
        if i >= 2:
            break
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item()
        n += 1

    avg_loss = loss_sum / max(n, 1)
    print(f"📉 Fitness Loss: {avg_loss:.4f}")
    return avg_loss


def hybrid_woa_pso(train_loader):
    lb = np.array([3e-4, 1e-6, 0.3, 1.2])
    ub = np.array([1e-3, 1e-3, 0.6, 2.0])

    pop = np.random.uniform(lb, ub, (WOA_POPULATION, 4))
    best_pos, best_score = pop[0].copy(), float("inf")

    for t in range(WOA_EPOCHS):
        print(f"\n🌊 WOA ITERATION {t + 1}/{WOA_EPOCHS}")
        for i in range(WOA_POPULATION):
            score = evaluate_fitness(pop[i], train_loader)
            if score < best_score:
                best_score, best_pos = score, pop[i].copy()
            pop[i] = np.clip(pop[i] + np.random.uniform(-0.1, 0.1, 4), lb, ub)

    print("🏆 Best Hyperparameters:", best_pos)
    return best_pos


def run_training():
    """Returns (classification_report_text, saved_model_path)."""
    print("\n🚀 TRAINING PIPELINE STARTED")
    base = dataset_dir()

    train_ds = DRDataset(
        os.path.join(base, "train_1.csv"),
        os.path.join(base, "train_images", "train_images"),
        build_transform(train=True),
    )
    val_ds = DRDataset(
        os.path.join(base, "valid.csv"),
        os.path.join(base, "val_images", "val_images"),
        build_transform(),
    )

    labels = train_ds.df["diagnosis"].astype(int).values
    counts = np.maximum(np.bincount(labels, minlength=NUM_CLASSES), 1)
    sample_weights = (1.0 / counts)[labels]
    sampler = WeightedRandomSampler(sample_weights, len(labels))

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)

    best_lr, best_wd, best_dropout, best_gamma = hybrid_woa_pso(train_loader)

    print("\n🔥 FINAL TRAINING")
    model = EDRDCM_SqueezeNet(dropout=float(best_dropout), pretrained=True).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=float(best_lr), weight_decay=float(best_wd))
    criterion = FocalLoss(float(best_gamma))
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.3, patience=2)

    for epoch in range(FINAL_EPOCHS):
        model.train()
        running = 0.0
        print(f"\n🚀 Epoch {epoch + 1}/{FINAL_EPOCHS}")
        for i, (x, y) in enumerate(train_loader):
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item()
            if (i + 1) % PRINT_BATCH_EVERY == 0:
                print(f"   Batch {i + 1} | Avg Loss {running / (i + 1):.4f}")

        avg_loss = running / len(train_loader)
        scheduler.step(avg_loss)
        print(f"✅ Epoch {epoch + 1} | Avg Loss {avg_loss:.4f} | LR {optimizer.param_groups[0]['lr']:.6f}")

    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in val_loader:
            preds = torch.argmax(model(x.to(DEVICE)), 1)
            y_true.extend(y.numpy())
            y_pred.extend(preds.numpy())

    report = classification_report(y_true, y_pred, zero_division=0)

    path = model_file()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)
    reset_loaded_model()

    print("\n🎉 TRAINING COMPLETED SUCCESSFULLY")
    return report, path
