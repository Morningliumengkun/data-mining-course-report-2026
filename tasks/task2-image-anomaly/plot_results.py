import argparse
import csv
import json
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
os.environ.setdefault(
    "MPLCONFIGDIR", str(PROJECT / ".cache" / "matplotlib")
)

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

CATEGORIES = ("hazelnut", "zipper")
NORMAL_COLOR = "#2878B5"
ANOMALY_COLOR = "#D9534F"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_predictions(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    labels = np.array([int(row["label"]) for row in rows])
    scores = np.array([
        float(row["anomaly_score"]) for row in rows
    ])

    if len(rows) == 0 or not np.isfinite(scores).all():
        raise ValueError(f"预测数据为空或含无效分数：{path}")
    return labels, scores


def save_figure(fig, directory, name):
    fig.tight_layout()
    for extension in ("png", "pdf"):
        path = directory / f"{name}.{extension}"
        fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {name}.png / .pdf")


def plot_training(data, output):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    for row, category in enumerate(CATEGORIES):
        item = data[category]
        history = item["history"]
        epochs = [record["epoch"] for record in history]
        best_epoch = item["test"]["best_epoch"]

        ax = axes[row, 0]
        ax.plot(
            epochs,
            [record["train_loss"] for record in history],
            label="Training",
            color=NORMAL_COLOR,
        )
        ax.plot(
            epochs,
            [record["val_loss"] for record in history],
            label="Validation",
            color=ANOMALY_COLOR,
        )
        ax.axvline(
            best_epoch, color="gray", linestyle="--",
            label=f"Selected epoch: {best_epoch}",
        )
        ax.set(
            title=f"{category.title()} — Loss",
            xlabel="Epoch",
            ylabel="Weighted BCE loss",
        )
        ax.legend()
        ax.grid(alpha=0.2)

        ax = axes[row, 1]
        ax.plot(
            epochs,
            [record["val_auroc"] for record in history],
            marker="o", markersize=3, color=NORMAL_COLOR,
        )
        ax.axvline(best_epoch, color="gray", linestyle="--")
        ax.set(
            title=f"{category.title()} — Validation AUROC",
            xlabel="Epoch", ylabel="AUROC", ylim=(0, 1.03),
        )
        ax.grid(alpha=0.2)

    save_figure(fig, output, "01_training_curves")


def plot_roc_pr(data, output):
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))

    for row, category in enumerate(CATEGORIES):
        labels, scores = data[category]["test_predictions"]

        fpr, tpr, _ = roc_curve(labels, scores)
        auc = roc_auc_score(labels, scores)

        ax = axes[row, 0]
        ax.plot(
            fpr, tpr, color=NORMAL_COLOR,
            label=f"AUROC = {auc:.4f}",
        )
        ax.plot([0, 1], [0, 1], "--", color="gray")
        ax.set(
            title=f"{category.title()} — Test ROC",
            xlabel="False positive rate",
            ylabel="True positive rate",
            xlim=(0, 1), ylim=(0, 1.03),
        )
        ax.legend(loc="lower right")
        ax.grid(alpha=0.2)

        precision, recall, _ = precision_recall_curve(
            labels, scores
        )
        ap = average_precision_score(labels, scores)

        ax = axes[row, 1]
        ax.step(
            recall, precision, where="post",
            color=ANOMALY_COLOR,
            label=f"Average precision = {ap:.4f}",
        )
        ax.axhline(
            labels.mean(), color="gray", linestyle="--",
            label="Positive-class prevalence",
        )
        ax.set(
            title=f"{category.title()} — Test PR",
            xlabel="Recall", ylabel="Precision",
            xlim=(0, 1), ylim=(0, 1.03),
        )
        ax.legend(loc="lower left")
        ax.grid(alpha=0.2)

    save_figure(fig, output, "02_roc_pr_curves")


def plot_confusion(data, output):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    for ax, category in zip(axes, CATEGORIES):
        result = data[category]["test"]
        matrix = np.array(result["confusion_matrix"])
        ax.imshow(matrix, cmap="Blues", vmin=0)

        names = np.array([
            ["True negative", "False positive"],
            ["False negative", "True positive"],
        ])

        for row in range(2):
            for col in range(2):
                color = (
                    "white"
                    if matrix[row, col] > matrix.max() / 2
                    else "black"
                )
                ax.text(
                    col, row,
                    f"{matrix[row, col]}\n{names[row, col]}",
                    ha="center", va="center",
                    color=color, fontsize=11,
                )

        ax.set_xticks([0, 1], ["Normal", "Anomaly"])
        ax.set_yticks([0, 1], ["Normal", "Anomaly"])
        ax.set(
            xlabel="Predicted label",
            ylabel="True label",
            title=(
                f"{category.title()} — Test\n"
                f"Threshold = {result['threshold']:.4f}"
            ),
        )

    save_figure(fig, output, "03_confusion_matrices")


def plot_distributions(data, output):
    fig, axes = plt.subplots(
        2, 2, figsize=(12, 8), sharex=True
    )
    bins = np.linspace(0, 1, 21)

    for row, category in enumerate(CATEGORIES):
        threshold = data[category]["test"]["threshold"]

        for col, part in enumerate(("val", "test")):
            labels, scores = data[category][
                f"{part}_predictions"
            ]
            ax = axes[row, col]

            for label, name, color in (
                (0, "Normal", NORMAL_COLOR),
                (1, "Anomaly", ANOMALY_COLOR),
            ):
                values = scores[labels == label]
                ax.hist(
                    values, bins=bins, alpha=0.55,
                    color=color,
                    label=f"{name} (n={len(values)})",
                )

            ax.axvline(
                threshold, color="black", linestyle="--",
                label=f"Threshold = {threshold:.4f}",
            )
            split_name = (
                "Validation" if part == "val" else "Test"
            )
            ax.set(
                title=f"{category.title()} — {split_name}",
                xlabel="Anomaly score",
                ylabel="Number of images",
                xlim=(0, 1),
            )
            ax.legend(fontsize=8)
            ax.grid(axis="y", alpha=0.2)

    save_figure(fig, output, "04_score_distributions")


def plot_metrics(data, output):
    keys = ["auroc", "accuracy", "precision", "recall", "f1"]
    names = ["AUROC", "Accuracy", "Precision", "Recall", "F1"]
    x = np.arange(len(keys))
    width = 0.36

    fig, ax = plt.subplots(figsize=(11, 5))

    for index, category in enumerate(CATEGORIES):
        values = [data[category]["test"][key] for key in keys]
        positions = x + (index - 0.5) * width
        bars = ax.bar(
            positions, values, width,
            label=category.title(),
            color=(NORMAL_COLOR, ANOMALY_COLOR)[index],
        )
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)

    ax.set_xticks(x, names)
    ax.set(
        title="Test performance — AUROC + validation-loss selection",
        ylabel="Metric value",
        ylim=(0, 1.14),
    )
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    save_figure(fig, output, "05_test_metrics")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results",
        type=Path,
        default=PROJECT / "outputs" / "resnet18_1024_auc_loss",
    )
    args = parser.parse_args()

    root = args.results.resolve()
    data = {}

    for category in CATEGORIES:
        directory = root / category
        data[category] = {
            "history": read_json(directory / "history.json"),
            "test": read_json(directory / "test_metrics.json"),
            "val_predictions": read_predictions(
                directory / "val_predictions.csv"
            ),
            "test_predictions": read_predictions(
                directory / "test_predictions.csv"
            ),
        }

        # 核对预测 CSV 与指标文件中的混淆矩阵一致。
        labels, scores = data[category]["test_predictions"]
        result = data[category]["test"]
        predictions = (scores >= result["threshold"]).astype(int)

        matrix = np.zeros((2, 2), dtype=int)
        for actual, predicted in zip(labels, predictions):
            matrix[actual, predicted] += 1

        if matrix.tolist() != result["confusion_matrix"]:
            raise ValueError(
                f"{category} 的 CSV 与指标文件不一致，"
                "请检查是否混用了不同实验结果。"
            )

    output = root / "figures"
    output.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    })

    plot_training(data, output)
    plot_roc_pr(data, output)
    plot_confusion(data, output)
    plot_distributions(data, output)
    plot_metrics(data, output)

    print(f"\nFinished. Figures saved to:\n{output}")


if __name__ == "__main__":
    main()