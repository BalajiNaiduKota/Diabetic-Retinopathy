"""Shared ML pieces: preprocessing, model definition, lazy model loading, single-image prediction."""
import os
import threading

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from django.conf import settings
from torchvision import models, transforms

DEVICE = torch.device("cpu")
NUM_CLASSES = 5
IMG_SIZE = 224
BATCH_SIZE = 8

CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]


def dataset_dir():
    return os.path.join(settings.MEDIA_ROOT, "dataset")


def model_file():
    return os.path.join(settings.MEDIA_ROOT, "model", "edrdcm_squeezenet_cpu_final.pth")


# -------------------------------------------------------------------
# Image enhancement (identical for training and prediction)
# -------------------------------------------------------------------
def apply_gabor(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    acc = np.zeros_like(gray)
    for theta in np.arange(0, np.pi, np.pi / 4):
        kernel = cv2.getGaborKernel((9, 9), 4.0, theta, 10.0, 0.5)
        acc += cv2.filter2D(gray, cv2.CV_8U, kernel)
    return cv2.cvtColor(acc, cv2.COLOR_GRAY2RGB)


def apply_clahe(img):
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    cl = cv2.createCLAHE(2.0, (8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2RGB)


def build_transform(train=False):
    steps = [transforms.ToPILImage(), transforms.Resize((IMG_SIZE, IMG_SIZE))]
    if train:
        steps += [transforms.RandomHorizontalFlip(), transforms.RandomRotation(15)]
    steps += [transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)]
    return transforms.Compose(steps)


# -------------------------------------------------------------------
# Model
# -------------------------------------------------------------------
class EDRDCM_SqueezeNet(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, dropout=0.5, pretrained=False):
        super().__init__()
        weights = models.SqueezeNet1_1_Weights.DEFAULT if pretrained else None
        self.base = models.squeezenet1_1(weights=weights)
        self.base.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Conv2d(512, num_classes, kernel_size=1),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

    def forward(self, x):
        x = self.base(x)
        return x.view(x.size(0), -1)


_model = None
_lock = threading.Lock()


def load_trained_model():
    """Load the trained weights once (lazily), so the server starts even without a model file."""
    global _model
    with _lock:
        if _model is None:
            path = model_file()
            if not os.path.exists(path):
                raise FileNotFoundError(f"Trained model not found at {path}")
            m = EDRDCM_SqueezeNet().to(DEVICE)
            m.load_state_dict(torch.load(path, map_location=DEVICE))
            m.eval()
            _model = m
        return _model


def reset_loaded_model():
    """Call after (re)training so the next prediction picks up the new weights."""
    global _model
    with _lock:
        _model = None


def predict_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("The uploaded file could not be read as an image.")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = apply_gabor(img)
    img = apply_clahe(img)
    tensor = build_transform()(img).unsqueeze(0)

    model = load_trained_model()
    with torch.no_grad():
        probs = F.softmax(model(tensor), dim=1)[0]

    idx = int(torch.argmax(probs).item())
    return CLASS_NAMES[idx], round(float(probs[idx]) * 100, 2)
