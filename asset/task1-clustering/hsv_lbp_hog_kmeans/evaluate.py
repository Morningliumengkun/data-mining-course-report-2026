import csv
from collections import Counter
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)

from .data_io import load_image


def evaluate_clustering(
    features: np.ndarray, true_labels: list[str], clusters: np.ndarray
) -> dict[str, float]:
    return {
        "ari": float(adjusted_rand_score(true_labels, clusters)),
        "nmi": float(normalized_mutual_info_score(true_labels, clusters)),
        "silhouette": float(silhouette_score(features, clusters, metric="euclidean")),
    }


def save_tables(
    output_dir: Path,
    image_paths: list[Path],
    true_labels: list[str],
    clusters: np.ndarray,
) -> None:
    with (output_dir / "assignments.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["filename", "cluster", "true_label"])
        for path, cluster, label in zip(image_paths, clusters, true_labels, strict=True):
            writer.writerow([path.name, cluster, label])

    counts = Counter(zip(clusters, true_labels, strict=True))
    classes = sorted(set(true_labels))
    with (output_dir / "cluster_counts.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["cluster", *classes])
        for cluster in sorted(set(clusters)):
            writer.writerow([cluster, *(counts[cluster, label] for label in classes)])


def save_representatives(
    output_path: Path,
    image_paths: list[Path],
    true_labels: list[str],
    features: np.ndarray,
    clusters: np.ndarray,
    centers: np.ndarray,
    *,
    title: str = "Experiment A: representative images by cluster",
) -> None:
    per_cluster = 4
    figure = Figure(figsize=(9, 2.1 * len(centers)), layout="constrained")
    axes = figure.subplots(len(centers), per_cluster, squeeze=False)
    figure.suptitle(title)

    for axis in axes.flat:
        axis.axis("off")

    for cluster, center in enumerate(centers):
        members = np.flatnonzero(clusters == cluster)
        distances = np.linalg.norm(features[members] - center, axis=1)
        nearest = members[np.argsort(distances, kind="stable")[:per_cluster]]

        for axis, index in zip(axes[cluster], nearest):
            path = image_paths[index]
            image = load_image(path).convert("RGB")
            image.thumbnail((224, 224))
            axis.imshow(image)
            axis.set_title(f"Cluster {cluster} | {path.name}\n{true_labels[index]}", fontsize=9)

    figure.savefig(output_path, dpi=130)
