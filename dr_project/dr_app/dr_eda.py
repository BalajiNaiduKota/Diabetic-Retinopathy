"""Dataset analysis: statistics, plots and multi-stage preprocessing samples."""
import os
import random

import cv2
import matplotlib

matplotlib.use("Agg")  # no GUI backend inside Django
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from django.conf import settings

PALETTE = ["#00e5ff", "#ff9800", "#e91e63", "#8bc34a", "#9c27b0"]


# ---- preprocessing stages (visual pipeline) ----
def gabor_filter(img):
    kernel = cv2.getGaborKernel((31, 31), 8.0, np.pi / 4, 10.0, 0.5)
    return cv2.filter2D(img, -1, kernel)


def clahe_filter(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    cl = cv2.createCLAHE(2.0, (8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)


def gaussian_filter(img):
    return cv2.GaussianBlur(img, (7, 7), 0)


def median_filter(img):
    return cv2.medianBlur(img, 5)


def bilateral_filter(img):
    return cv2.bilateralFilter(img, 9, 75, 75)


def morphological_open(img):
    return cv2.morphologyEx(img, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))


def retina_segmentation(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)
    return th


def build_dataset_analysis():
    base = os.path.join(settings.MEDIA_ROOT, "dataset")
    train_img_dir = os.path.join(base, "train_images", "train_images")

    static_out = settings.STATICFILES_DIRS[0]
    plot_dir = os.path.join(static_out, "output", "plots")
    sample_dir = os.path.join(static_out, "output", "samples")
    os.makedirs(plot_dir, exist_ok=True)
    os.makedirs(sample_dir, exist_ok=True)

    train_df = pd.read_csv(os.path.join(base, "train_1.csv"))
    val_df = pd.read_csv(os.path.join(base, "valid.csv"))
    test_df = pd.read_csv(os.path.join(base, "test.csv"))

    if not os.path.isdir(train_img_dir):
        raise FileNotFoundError(train_img_dir)
    imgs = sorted(i for i in os.listdir(train_img_dir) if i.lower().endswith((".jpg", ".jpeg", ".png")))
    if not imgs:
        raise FileNotFoundError(f"No images found in {train_img_dir}")

    counts = train_df["diagnosis"].value_counts()
    stats = {
        "train": len(train_df),
        "val": len(val_df),
        "test": len(test_df),
        "classes": int(train_df["diagnosis"].nunique()),
        "imbalance_ratio": round(counts.max() / counts.min(), 2),
    }

    # 1) class distribution
    levels = sorted(train_df["diagnosis"].unique())
    color_map = {k: PALETTE[i % len(PALETTE)] for i, k in enumerate(levels)}
    plt.figure(figsize=(9, 5))
    sns.countplot(x="diagnosis", hue="diagnosis", data=train_df, palette=color_map, legend=False)
    plt.title("Class Distribution (Training Set)")
    plt.xlabel("DR Severity Level")
    plt.ylabel("Sample Count")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "class_distribution.png"))
    plt.close()

    # 2) class imbalance percentage
    percent = train_df["diagnosis"].value_counts(normalize=True).sort_index() * 100
    plt.figure(figsize=(9, 5))
    percent.plot(kind="bar", color=[PALETTE[i % len(PALETTE)] for i in range(len(percent))])
    plt.title("Class Imbalance Percentage")
    plt.ylabel("Percentage (%)")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "class_percentage.png"))
    plt.close()

    # 3) pixel intensity distribution of one sample image
    img_gray = cv2.imread(os.path.join(train_img_dir, imgs[0]), cv2.IMREAD_GRAYSCALE)
    plt.figure(figsize=(8, 5))
    plt.hist(img_gray.ravel(), bins=256, color="#00e5ff")
    plt.title("Pixel Intensity Distribution")
    plt.xlabel("Pixel Value")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "pixel_histogram.png"))
    plt.close()

    # 4) multi-stage preprocessing samples
    def save(tag, im, img_name):
        name = f"{tag}_{img_name}"
        cv2.imwrite(os.path.join(sample_dir, name), im)
        return f"/static/output/samples/{name}"

    samples = []
    for img_name in random.sample(imgs, min(2, len(imgs))):
        img = cv2.imread(os.path.join(train_img_dir, img_name))
        if img is None:
            continue
        gabor = gabor_filter(img)
        clahe = clahe_filter(gabor)
        gauss = gaussian_filter(clahe)
        median = median_filter(gauss)
        bilateral = bilateral_filter(median)
        morph = morphological_open(bilateral)
        segment = retina_segmentation(morph)
        samples.append({
            "raw": save("raw", img, img_name),
            "gabor": save("gabor", gabor, img_name),
            "clahe": save("clahe", clahe, img_name),
            "gaussian": save("gaussian", gauss, img_name),
            "median": save("median", median, img_name),
            "bilateral": save("bilateral", bilateral, img_name),
            "morph": save("morph", morph, img_name),
            "segment": save("segment", segment, img_name),
        })

    return {
        "stats": stats,
        "plots": {
            "class": "/static/output/plots/class_distribution.png",
            "percent": "/static/output/plots/class_percentage.png",
            "pixel": "/static/output/plots/pixel_histogram.png",
        },
        "samples": samples,
    }
