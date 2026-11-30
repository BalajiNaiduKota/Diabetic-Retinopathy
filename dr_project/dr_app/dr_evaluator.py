"""Model evaluation: classification report, confusion matrix, ROC and precision-recall curves."""
import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
from django.conf import settings
from sklearn.metrics import (
    auc, classification_report, confusion_matrix, precision_recall_curve, roc_curve,
)
from torch.utils.data import DataLoader, Dataset

from .dr_ml import (
    BATCH_SIZE, CLASS_NAMES, NUM_CLASSES, apply_clahe, apply_gabor, build_transform,
    dataset_dir, load_trained_model,
)

# CSV used for evaluation (switch to "valid.csv" to evaluate on held-out data).
EVAL_CSV_NAME = "train_1.csv"
# The original evaluation code feeds raw images to the model (no Gabor/CLAHE).
# Set True to apply the same enhancement used in training/prediction.
PREPROCESS_LIKE_TRAINING = False


class EvalDataset(Dataset):
    EXTS = (".png", ".jpg", ".jpeg")

    def __init__(self, csv_file, image_dirs, transform, preprocess=False):
        df = pd.read_csv(csv_file)
        self.transform = transform
        self.preprocess = preprocess
        self.items = []
        for img_id, label in zip(df["id_code"], df["diagnosis"]):
            path = self._find(img_id, image_dirs)
            if path:
                self.items.append((path, int(label)))
        if not self.items:
            raise FileNotFoundError(f"No evaluation images found in: {image_dirs}")

    def _find(self, img_id, image_dirs):
        for d in image_dirs:
            for e in self.EXTS:
                p = os.path.join(d, f"{img_id}{e}")
                if os.path.exists(p):
                    return p
        return None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        if self.preprocess:
            img = apply_clahe(apply_gabor(img))
        return self.transform(img), label


def run_evaluation():
    base = dataset_dir()
    image_dirs = [
        os.path.join(base, "train_images", "train_images"),
        os.path.join(base, "val_images", "val_images"),
    ]
    out_dir = os.path.join(settings.STATICFILES_DIRS[0], "output", "evaluation")
    os.makedirs(out_dir, exist_ok=True)

    model = load_trained_model()
    dataset = EvalDataset(
        os.path.join(base, EVAL_CSV_NAME), image_dirs, build_transform(), PREPROCESS_LIKE_TRAINING
    )
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    y_true, y_pred, y_prob = [], [], []
    with torch.no_grad():
        for imgs, labels in loader:
            probs = F.softmax(model(imgs), dim=1)
            y_true.extend(labels.numpy())
            y_pred.extend(torch.argmax(probs, 1).numpy())
            y_prob.extend(probs.numpy())

    y_true, y_pred, y_prob = np.array(y_true), np.array(y_pred), np.array(y_prob)
    labels_idx = list(range(NUM_CLASSES))

    raw = classification_report(
        y_true, y_pred, labels=labels_idx, target_names=CLASS_NAMES,
        output_dict=True, zero_division=0,
    )
    report = [
        {
            "name": c,
            "precision": round(raw[c]["precision"], 4),
            "recall": round(raw[c]["recall"], 4),
            "f1": round(raw[c]["f1-score"], 4),
            "support": int(raw[c]["support"]),
        }
        for c in CLASS_NAMES
    ]
    accuracy = round(raw["accuracy"], 4)

    # confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, cmap="Blues")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion.png"))
    plt.close()

    # ROC
    plt.figure(figsize=(7, 6))
    for i in labels_idx:
        binary = (y_true == i).astype(int)
        if binary.sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(binary, y_prob[:, i])
        plt.plot(fpr, tpr, label=f"{CLASS_NAMES[i]} (AUC={auc(fpr, tpr):.3f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "roc.png"))
    plt.close()

    # precision-recall
    plt.figure(figsize=(7, 6))
    for i in labels_idx:
        binary = (y_true == i).astype(int)
        if binary.sum() == 0:
            continue
        p, r, _ = precision_recall_curve(binary, y_prob[:, i])
        plt.plot(r, p, label=CLASS_NAMES[i])
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "pr.png"))
    plt.close()

    return {
        "report": report,
        "accuracy": accuracy,
        "confusion": "/static/output/evaluation/confusion.png",
        "roc": "/static/output/evaluation/roc.png",
        "pr": "/static/output/evaluation/pr.png",
        "cached": False,
    }
