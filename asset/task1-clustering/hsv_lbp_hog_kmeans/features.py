import numpy as np
from PIL import Image
from skimage.color import rgb2hsv
from skimage.feature import hog, local_binary_pattern


def extract_hsv(rgb: np.ndarray) -> np.ndarray:
    hsv = rgb2hsv(rgb)
    histograms = []
    for channel in range(3):
        values = hsv[:, :, channel]
        counts, _ = np.histogram(values, bins=16, range=(0.0, 1.0))
        histograms.append(counts)
    return np.concatenate(histograms)


def extract_lbp(gray: np.ndarray) -> np.ndarray:
    codes = local_binary_pattern(
        gray,
        P=8,
        R=1,
        method="uniform",
    )
    flat_codes = codes.astype(np.intp).ravel()
    counts = np.bincount(flat_codes, minlength=10)
    return counts


def extract_hog(gray: np.ndarray) -> np.ndarray:
    descriptor = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        visualize=False,
        feature_vector=True,
        channel_axis=None,
    )
    return descriptor


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32)
    norm = np.linalg.norm(vector)
    if norm == 0:
        return vector
    return vector / norm


def extract_features(image: Image.Image) -> np.ndarray:
    """Return the concatenated 6142-dimensional descriptor for one image."""
    resized = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    rgb = np.asarray(resized)
    gray = np.asarray(resized.convert("L"))

    # Normalize each feature family before combining their Euclidean distances.
    return np.concatenate(
        (
            l2_normalize(extract_hsv(rgb)),
            l2_normalize(extract_lbp(gray)),
            l2_normalize(extract_hog(gray)),
        )
    )
