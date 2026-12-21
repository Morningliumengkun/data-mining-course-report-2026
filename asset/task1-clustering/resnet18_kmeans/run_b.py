import argparse
from pathlib import Path

import torch

from hsv_lbp_hog_kmeans.data_io import list_image_paths
from hsv_lbp_hog_kmeans.run_a import print_summary, run_kmeans_experiment

from .feature_cache import load_or_extract_features

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def run_experiment(output_dir: Path = OUTPUT_DIR) -> dict:
    image_paths = list_image_paths()
    print(f"Loading ResNet-18 features for {len(image_paths)} images...", flush=True)
    features, cache_hit = load_or_extract_features(image_paths)
    print(f"Feature cache: {'hit' if cache_hit else 'built'}", flush=True)
    return run_kmeans_experiment(image_paths, features, output_dir, method="B")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ResNet-18 + K-Means experiment B on CPU.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    print_summary(run_experiment(args.output_dir), args.output_dir)


if __name__ == "__main__":
    main()
