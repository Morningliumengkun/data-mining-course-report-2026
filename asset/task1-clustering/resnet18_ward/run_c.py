import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from hsv_lbp_hog_kmeans.data_io import list_image_paths, load_labels
from hsv_lbp_hog_kmeans.evaluate import evaluate_clustering, save_representatives, save_tables
from hsv_lbp_hog_kmeans.run_a import N_CLUSTERS, N_INIT, SEEDS, fit_kmeans_runs
from resnet18_kmeans.feature_cache import load_or_extract_features

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
TIMING_REPEATS = 5


def fit_ward(features: np.ndarray) -> np.ndarray:
    return AgglomerativeClustering(
        n_clusters=N_CLUSTERS, metric="euclidean", linkage="ward"
    ).fit_predict(features)


def compare_fits(features: np.ndarray, clusters: np.ndarray) -> dict:
    with threadpool_limits(limits=1):
        # The Ward fit already performed by the caller serves as its warm-up.
        baseline = min(fit_kmeans_runs(features), key=lambda model: model.inertia_)

        kmeans_seconds = []
        ward_seconds = []
        for _ in range(TIMING_REPEATS):
            start = perf_counter()
            fit_kmeans_runs(features)
            kmeans_seconds.append(perf_counter() - start)

            start = perf_counter()
            fit_ward(features)
            ward_seconds.append(perf_counter() - start)

    return {
        "partition_ari_vs_b": float(adjusted_rand_score(baseline.labels_, clusters)),
        "fit_timing": {
            "threads": 1,
            "repeats": TIMING_REPEATS,
            "b_seed_count": len(SEEDS),
            "b_initializations_per_seed": N_INIT,
            "b_five_seed_seconds": kmeans_seconds,
            "c_one_fit_seconds": ward_seconds,
            "b_five_seed_median_seconds": median(kmeans_seconds),
            "c_one_fit_median_seconds": median(ward_seconds),
        },
    }


def run_experiment(output_dir: Path = OUTPUT_DIR, *, benchmark: bool = False) -> dict:
    image_paths = list_image_paths()
    print(f"Loading shared ResNet-18 features for {len(image_paths)} images...", flush=True)
    start = perf_counter()
    features, cache_hit = load_or_extract_features(image_paths)
    feature_seconds = perf_counter() - start
    print(f"Feature cache: {'hit' if cache_hit else 'built'} ({feature_seconds:.2f} s)", flush=True)

    print("Fitting Ward clustering...", flush=True)
    with threadpool_limits(limits=1):
        clusters = fit_ward(features)
    comparison = None
    if benchmark:
        print("Benchmarking K-Means and Ward on the same features...", flush=True)
        comparison = compare_fits(features, clusters)
    true_labels = load_labels(image_paths)
    with threadpool_limits(limits=1):
        scores = evaluate_clustering(features, true_labels, clusters)
    centers = np.stack([features[clusters == c].mean(axis=0) for c in range(N_CLUSTERS)])
    report = {
        "method": "C",
        "algorithm": "ward_agglomerative",
        "metric": "euclidean",
        "n_samples": len(image_paths),
        "n_features": features.shape[1],
        "n_clusters": N_CLUSTERS,
        "feature_matrix_sha256": hashlib.sha256(features.tobytes()).hexdigest(),
        "feature_cache_hit": cache_hit,
        "feature_load_seconds": feature_seconds,
        "runs": [{"seed": None, **scores}],
        "summary": {name: {"mean": value, "std": 0.0} for name, value in scores.items()},
    }
    if comparison is not None:
        report["comparison_with_b"] = comparison

    output_dir.mkdir(parents=True, exist_ok=True)
    save_tables(output_dir, image_paths, true_labels, clusters)
    save_representatives(
        output_dir / "representatives.png",
        image_paths,
        true_labels,
        features,
        clusters,
        centers,
        title="Experiment C: representative images by cluster",
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ResNet-18 + Ward experiment C on CPU.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--benchmark", action="store_true", help="Time Ward and the B protocol.")
    args = parser.parse_args()

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    report = run_experiment(args.output_dir, benchmark=args.benchmark)
    for metric, stats in report["summary"].items():
        print(f"{metric.upper()}: {stats['mean']:.4f}")
    if args.benchmark:
        timing = report["comparison_with_b"]["fit_timing"]
        print(f"B: {timing['b_five_seed_median_seconds'] * 1000:.1f} ms (five seeds)")
        print(f"C: {timing['c_one_fit_median_seconds'] * 1000:.1f} ms (one Ward fit)")
    print(f"Results: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
