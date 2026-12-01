
# ============================================================
# Retinal Disease Detection Using Deep Learning on OCT Images
# Model Architecture and Checkpoint Loading
# ============================================================

from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models


CLASS_NAMES = ["CNV", "DME", "DRUSEN", "NORMAL"]

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_DIR / "models" / "resnet18_finetune_best.pth"

DEVICE = torch.device("cpu")


def create_model():
    """
    Recreate the fine-tuned ResNet18 architecture
    used for four-class OCT classification.
    """

    model = models.resnet18(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features,
        len(CLASS_NAMES)
    )

    return model


def load_model():
    """
    Load the saved fine-tuned ResNet18 checkpoint.
    """

    model = create_model()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    state_dict = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()

    return model
