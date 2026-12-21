import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from .data_io import list_image_paths, load_image, load_labels
from .evaluate import evaluate_clustering, save_representatives, save_tables
from .features import extract_features

N_CLUSTERS = 6
N_INIT = 10
SEEDS = (0, 1, 2, 3, 42)
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def run_experiment(output_dir: Path = OUTPUT_DIR) -> dict:
    image_paths = list_image_paths()
    print(f"Extracting features from {len(image_paths)} images...", flush=True)
    features = np.stack([extract_features(load_image(path)) for path in image_paths])
    return run_kmeans_experiment(image_paths, features, output_dir, method="A")


def fit_kmeans_runs(features: np.ndarray) -> list[KMeans]:
    return [
        KMeans(
            n_clusters=N_CLUSTERS, init="k-means++", n_init=N_INIT, random_state=seed
        ).fit(features)
        for seed in SEEDS
    ]


def run_kmeans_experiment(
    image_paths: list[Path], features: np.ndarray, output_dir: Path, *, method: str
) -> dict:
    """Apply the shared A/B K-Means protocol to rows aligned with image_paths."""
    if features.ndim != 2 or features.shape[0] != len(image_paths):
        raise ValueError("Expected one feature row per image path.")

    print(f"Running K-Means for {len(SEEDS)} seeds on {features.shape[1]} features...", flush=True)
    # One thread avoids oversubscribing the BLAS/OpenMP pools on this small dataset.
    with threadpool_limits(limits=1):
        models = fit_kmeans_runs(features)

        # Select the representative run by inertia before reading class labels.
        reference = min(models, key=lambda model: model.inertia_)
        true_labels = load_labels(image_paths)
        runs = [
            {
                "seed": seed,
                "inertia": float(model.inertia_),
                **evaluate_clustering(features, true_labels, model.labels_),
            }
            for seed, model in zip(SEEDS, models, strict=True)
        ]

    summary = {}
    for metric in ("ari", "nmi", "silhouette"):
        values = [run[metric] for run in runs]
        summary[metric] = {"mean": float(np.mean(values)), "std": float(np.std(values))}

    report = {
        "method": method,
        "n_samples": len(image_paths),
        "n_features": features.shape[1],
        "n_clusters": N_CLUSTERS,
        "n_init": N_INIT,
        "reference_seed": int(reference.random_state),
        "runs": runs,
        "summary": summary,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    save_tables(output_dir, image_paths, true_labels, reference.labels_)
    save_representatives(
        output_dir / "representatives.png",
        image_paths,
        true_labels,
        features,
        reference.labels_,
        reference.cluster_centers_,
        title=f"Experiment {method}: representative images by cluster",
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report


def print_summary(report: dict, output_dir: Path) -> None:
    for metric, stats in report["summary"].items():
        print(f"{metric.upper()}: {stats['mean']:.4f} +/- {stats['std']:.4f}")
    print(f"Results: {output_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run image clustering experiment A.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    print_summary(run_experiment(args.output_dir), args.output_dir)


if __name__ == "__main__":
    main()
