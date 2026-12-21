from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import normalize
from torchvision.models import ResNet18_Weights, resnet18

from hsv_lbp_hog_kmeans.data_io import load_image


def extract_features(image_paths: list[Path], batch_size: int = 32) -> np.ndarray:
    """Return one L2-normalized, 512-dimensional embedding per input path."""
    weights = ResNet18_Weights.IMAGENET1K_V1
    preprocess = weights.transforms()
    model = resnet18(weights=weights)
    # Keep the pooled visual descriptor before the ImageNet classification layer.
    model.fc = nn.Identity()
    model.requires_grad_(False)
    model.eval()

    batches = []
    with torch.inference_mode():
        for start in range(0, len(image_paths), batch_size):
            paths = image_paths[start : start + batch_size]
            batch = torch.stack([preprocess(load_image(path).convert("RGB")) for path in paths])
            embeddings = normalize(model(batch), p=2, dim=1)
            batches.append(embeddings.numpy())

    return np.concatenate(batches, axis=0)
