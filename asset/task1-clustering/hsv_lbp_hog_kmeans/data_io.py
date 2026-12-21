import json
from pathlib import Path

from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_DIR / "dataset"
LABELS_FILE = PROJECT_DIR / "cluster_labels.json"


def list_image_paths(dataset_dir: Path = DATASET_DIR) -> list[Path]:
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {dataset_dir}")
    image_paths = sorted(
        path for path in dataset_dir.glob("*.png") if path.is_file()
    )
    if not image_paths:
        raise ValueError(f"No PNG images found in {dataset_dir}")
    return image_paths


def load_image(image_path: Path) -> Image.Image:
    with Image.open(image_path) as image:
        return image.copy()


def load_labels(image_paths: list[Path], labels_file: Path = LABELS_FILE) -> list[str]:
    with labels_file.open("r", encoding="utf-8") as file:
        labels_by_name = json.load(file)
    labels = []
    for image_path in image_paths:
        filename = image_path.name
        labels.append(labels_by_name[filename])
    return labels

