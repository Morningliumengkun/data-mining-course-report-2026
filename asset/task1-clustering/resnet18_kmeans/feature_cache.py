import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np
import PIL
import torch
import torchvision

from . import features as resnet

CACHE_FILE = Path(__file__).resolve().parent / ".feature_cache" / "embeddings.npz"


def dataset_fingerprint(image_paths: list[Path]) -> str:
    """Identify the ordered input images and the feature extraction implementation."""
    digest = hashlib.sha256(Path(resnet.__file__).read_bytes())
    for version in (PIL.__version__, np.__version__, torch.__version__, torchvision.__version__):
        digest.update(version.encode("utf-8") + b"\0")
    for path in image_paths:
        digest.update(path.name.encode("utf-8") + b"\0")
        with path.open("rb") as image_file:
            digest.update(hashlib.file_digest(image_file, "sha256").digest())
    return digest.hexdigest()


def load_or_extract_features(image_paths: list[Path]) -> tuple[np.ndarray, bool]:
    fingerprint = dataset_fingerprint(image_paths)
    try:
        with np.load(CACHE_FILE, allow_pickle=False) as cached:
            if cached["fingerprint"].item() == fingerprint:
                features = cached["features"]
                if (
                    features.shape == (len(image_paths), 512)
                    and features.dtype == np.float32
                    and np.isfinite(features).all()
                ):
                    return features, True
    except (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile):
        # An absent or unreadable cache can be rebuilt from the original images.
        pass

    features = resnet.extract_features(image_paths)
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    # Write beside the destination and replace only after the archive is complete.
    with NamedTemporaryFile(dir=CACHE_FILE.parent, suffix=".npz", delete=False) as file:
        staged = Path(file.name)
    try:
        with staged.open("wb") as file:
            np.savez(file, fingerprint=fingerprint, features=features)
        staged.replace(CACHE_FILE)
    finally:
        staged.unlink(missing_ok=True)
    return features, False
