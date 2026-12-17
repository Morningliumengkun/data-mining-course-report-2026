"""Normal-only thyroid anomaly detection with split-conformal calibration.

No test labels are loaded until model fitting, calibration and selection are frozen.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import time
import zipfile

os.environ.setdefault("OMP_NUM_THREADS", "4")
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_recall_curve, precision_score,
    recall_score, roc_auc_score, roc_curve)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import OneClassSVM

HERE = Path(__file__).resolve().parent
FEATURES = [f"feature_{i}" for i in range(1, 7)]
PRIMARY = "KNN_multiscale"
ALPHAS = [.01, .025, .05, .10]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def load_bytes(path, name):
    if path.is_dir():
        p = path/name
        if not p.exists():
            p = path/"thyroid"/name
        return p.read_bytes()
    with zipfile.ZipFile(path) as archive:
        return archive.read("thyroid/"+name)


def load_train(path):
    data = load_bytes(path, "train-set.csv")
    frame = pd.read_csv(io.BytesIO(data))
    if list(frame.columns) != FEATURES or not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Expected six finite feature columns and no training labels")
    return frame, hashlib.sha256(data).hexdigest()


class Detector:
    """All score directions are unified: larger means more abnormal."""
    def __init__(self, name, seed=42):
        self.name, self.seed = name, seed

    def fit(self, x):
        self.scaler = RobustScaler() if self.name == "KNN_robust" else StandardScaler()
        z = self.scaler.fit_transform(x)
        if self.name.startswith("KNN"):
            self.model = NearestNeighbors(n_neighbors=50).fit(z)
        elif self.name == "LOF":
            self.model = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(z)
        elif self.name == "IsolationForest":
            self.model = IsolationForest(n_estimators=300, max_samples=256,
                contamination="auto", random_state=self.seed, n_jobs=4).fit(z)
        elif self.name == "OCSVM":
            self.model = OneClassSVM(nu=.05, gamma="scale").fit(z)
        elif self.name == "Mahalanobis":
            self.model = LedoitWolf().fit(z)
        elif self.name == "GMM":
            self.model = GaussianMixture(n_components=3, covariance_type="full",
                reg_covar=1e-5, n_init=5, random_state=self.seed).fit(z)
        elif self.name == "MarginalTail":
            self.sorted = np.sort(z, axis=0)
        else:
            raise ValueError(self.name)
        return self

    def score(self, x):
        z = self.scaler.transform(x)
        if self.name.startswith("KNN"):
            # Samples are queries outside model-fitting data; no self-neighbor leakage.
            distance = self.model.kneighbors(z, return_distance=True)[0]
            if self.name == PRIMARY:
                return np.exp(np.log(np.maximum(distance[:, [4, 19, 49]], 1e-12)).mean(axis=1))
            return distance[:, 19]
        if self.name in ["LOF", "IsolationForest", "OCSVM", "GMM"]:
            return -self.model.score_samples(z)
        if self.name == "Mahalanobis":
            return self.model.mahalanobis(z)
        if self.name == "MarginalTail":
            n = len(self.sorted)
            lo = np.column_stack([np.searchsorted(self.sorted[:, j], z[:, j], side="right") for j in range(6)])
            hi = np.column_stack([n-np.searchsorted(self.sorted[:, j], z[:, j], side="left") for j in range(6)])
            tail = np.minimum((lo+1)/(n+1), (hi+1)/(n+1))
            return -np.log(tail).sum(axis=1)
        raise ValueError(self.name)


def conformal_p(scores, calibration):
    # >= counts include ties, so the p-value is conservative.
    ordered = np.sort(calibration)
    return (1+len(ordered)-np.searchsorted(ordered, scores, side="left"))/(len(ordered)+1)


def threshold(calibration, alpha):
    rank = int(np.ceil((len(calibration)+1)*(1-alpha)))
    return float(np.sort(calibration)[rank-1]) if rank <= len(calibration) else None


def evaluate(labels, scores, pvalues, alpha=.05):
    pred = pvalues <= alpha
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    return {"ROC_AUC": float(roc_auc_score(labels, scores)),
        "AP": float(average_precision_score(labels, scores)),
        "precision": float(precision_score(labels, pred, zero_division=0)),
        "recall": float(recall_score(labels, pred)), "F1": float(f1_score(labels, pred)),
        "specificity": float(tn/(tn+fp)), "balanced_accuracy": float(balanced_accuracy_score(labels, pred)),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}


def bootstrap(labels, scores, pvalues):
    rng = np.random.default_rng(2026)
    normal, abnormal = np.flatnonzero(labels == 0), np.flatnonzero(labels == 1)
    records = []
    for _ in range(1000):
        idx = np.r_[rng.choice(normal, len(normal), replace=True), rng.choice(abnormal, len(abnormal), replace=True)]
        records.append(evaluate(labels[idx], scores[idx], pvalues[idx]))
    return {key: np.quantile([r[key] for r in records], [.025, .975]).tolist()
        for key in ["ROC_AUC", "AP", "recall", "specificity", "F1"]}


def run(args):
    out, figs = HERE/"outputs", HERE/"figures"
    out.mkdir(exist_ok=True)
    figs.mkdir(exist_ok=True)
    frame, digest = load_train(args.data)
    x = frame.to_numpy()
    fit_idx, cal_idx = train_test_split(np.arange(len(x)), test_size=.20, random_state=42)
    names = [PRIMARY, "KNN_20", "KNN_robust", "LOF", "IsolationForest", "OCSVM", "Mahalanobis", "GMM", "MarginalTail"]
    protocol = {"primary_model": PRIMARY, "selection": "Prespecified normal-only distance model; no test-based model or threshold selection",
        "primary_alpha": .05, "sensitivity_alphas": ALPHAS, "fit_seed": 42,
        "fit_samples": len(fit_idx), "calibration_samples": len(cal_idx),
        "fit_indices": fit_idx.tolist(), "calibration_indices": cal_idx.tolist(),
        "knn_k": [5, 20, 50], "knn_score": "geometric mean of kth neighbor Euclidean distances",
        "models": names, "repeat_seeds": [7, 2026], "bootstrap_repeats": 1000,
        "preprocessing": "StandardScaler fitted only on fit partition; RobustScaler in explicit ablation only",
        "label_policy": "Only load test features and labels after fitting and calibration artifacts have been saved"}
    write_json(out/"protocol.json", protocol)
    audit = {"train_sha256": digest, "train_shape": list(frame.shape),
        "missing_train": frame.isna().sum().to_dict(), "duplicate_train_rows": int(frame.duplicated().sum()),
        "constant_features": [c for c in frame if frame[c].nunique() == 1],
        "train_skewness": frame.skew().to_dict(), "max_abs_offdiagonal_correlation":
        float(np.max(np.abs(frame.corr().to_numpy()-np.eye(6)))),
        "calibration_rows_matching_fit_features": int(frame.iloc[cal_idx].merge(frame.iloc[fit_idx].drop_duplicates(), how="inner").shape[0])}
    frame.describe(percentiles=[.01,.05,.25,.5,.75,.95,.99]).to_csv(out/"train_statistics.csv")
    frame.corr().to_csv(out/"train_correlations.csv")
    models, cal_scores, timings = {}, {}, {}
    for name in names:
        start = time.perf_counter()
        models[name] = Detector(name).fit(x[fit_idx])
        cal_scores[name] = models[name].score(x[cal_idx])
        timings[name] = time.perf_counter()-start
    repeated = []
    for seed in protocol["repeat_seeds"]:
        fi, ci = train_test_split(np.arange(len(x)), test_size=.20, random_state=seed)
        model = Detector(PRIMARY, seed).fit(x[fi])
        repeated.append((seed, model, model.score(x[ci])))
    joblib.dump({"models": models, "calibration_scores": cal_scores, "primary": PRIMARY,
        "alpha": .05, "features": FEATURES, "repeats": repeated}, out/"models.joblib")
    calibration_frame = pd.DataFrame({"train_row_id": cal_idx})
    for name in names:
        calibration_frame[name] = cal_scores[name]
    calibration_frame.to_csv(out/"calibration_scores.csv", index=False)
    # The above protocol, fitting and threshold calibration do not read test-set.csv.
    test_bytes = load_bytes(args.data, "test-set.csv")
    test = pd.read_csv(io.BytesIO(test_bytes))
    if list(test.columns) != FEATURES+["label"] or not np.isfinite(test.to_numpy()).all():
        raise ValueError("Unexpected test schema or non-finite data")
    if set(test.label.unique()) != {0, 1}:
        raise ValueError("Expected binary test labels")
    xt, labels = test[FEATURES].to_numpy(), test.label.to_numpy()
    audit.update({"test_sha256": hashlib.sha256(test_bytes).hexdigest(), "test_shape": list(test.shape),
        "test_class_counts": {str(k): int(v) for k,v in test.label.value_counts().items()},
        "duplicate_test_feature_rows": int(test[FEATURES].duplicated().sum()),
        "train_test_exact_feature_overlap": int(test[FEATURES].merge(frame.drop_duplicates(), how="inner").shape[0])})
    write_json(out/"data_audit.json", audit)
    results, score_map, p_map = [], {}, {}
    predictions = pd.DataFrame({"test_row_id": np.arange(len(test)), "label": labels})
    for name in names:
        scores = models[name].score(xt)
        p = conformal_p(scores, cal_scores[name])
        score_map[name], p_map[name] = scores, p
        row = {"model": name, "alpha": .05, "score_threshold_strictly_greater": threshold(cal_scores[name], .05),
            "fit_calibration_seconds": timings[name], **evaluate(labels, scores, p)}
        results.append(row)
        predictions[name+"_score"] = scores
        predictions[name+"_p"] = p
        predictions[name+"_prediction"] = (p <= .05).astype(int)
        print(json.dumps(row), flush=True)
    pd.DataFrame(results).to_csv(out/"model_comparison.csv", index=False)
    predictions.to_csv(out/"test_predictions.csv", index=False)
    sensitivity = [{"alpha": alpha, "threshold_strictly_greater": threshold(cal_scores[PRIMARY], alpha),
        **evaluate(labels, score_map[PRIMARY], p_map[PRIMARY], alpha)} for alpha in ALPHAS]
    pd.DataFrame(sensitivity).to_csv(out/"threshold_sensitivity.csv", index=False)
    repeat_rows = [{"seed": 42, **evaluate(labels, score_map[PRIMARY], p_map[PRIMARY])}]
    for seed, model, cal in repeated:
        score = model.score(xt)
        repeat_rows.append({"seed": seed, **evaluate(labels, score, conformal_p(score, cal))})
    pd.DataFrame(repeat_rows).to_csv(out/"split_stability.csv", index=False)
    primary_result = next(row for row in results if row["model"] == PRIMARY)
    write_json(out/"metrics.json", {"primary": primary_result,
        "stratified_bootstrap_95_intervals": bootstrap(labels, score_map[PRIMARY], p_map[PRIMARY]),
        "interval_scope": "Fixed trained model, empirical test distribution; excludes model-training and calibration uncertainty",
        "positive_prevalence_AP_baseline": float(labels.mean())})
    diagnostic = test.copy()
    diagnostic["prediction"] = (p_map[PRIMARY] <= .05).astype(int)
    diagnostic["score"] = score_map[PRIMARY]
    diagnostic["p_value"] = p_map[PRIMARY]
    diagnostic.insert(0, "test_row_id", np.arange(len(test)))
    diagnostic["outcome"] = np.select([(labels==1)&(diagnostic.prediction==1),
        (labels==1)&(diagnostic.prediction==0), (labels==0)&(diagnostic.prediction==1)], ["TP","FN","FP"], default="TN")
    diagnostic.to_csv(out/"error_cases.csv", index=False)
    diagnostic.groupby("outcome")[FEATURES+["score"]].median().to_csv(out/"error_group_medians.csv")
    train_keys = set(map(tuple, frame.to_numpy()))
    overlaps = np.array([tuple(row) in train_keys for row in xt])
    write_json(out/"overlap_sensitivity.json", {
        "policy": "Post-evaluation diagnostic only; same fitted models and thresholds, no tuning",
        "overlap_rows": int(overlaps.sum()), "overlap_disease_rows": int(labels[overlaps].sum()),
        "remaining_rows": int((~overlaps).sum()),
        "remaining_disease_rows": int(labels[~overlaps].sum()),
        "primary_excluding_train_matches": evaluate(labels[~overlaps], score_map[PRIMARY][~overlaps], p_map[PRIMARY][~overlaps])})
    write_json(out/"environment.json", {"python": platform.python_version(), "numpy": np.__version__,
        "pandas": pd.__version__, "scikit_learn": sklearn.__version__, "scipy": scipy.__version__,
        "platform": platform.platform(), "seed": 42})
    plot(frame, diagnostic, labels, score_map, p_map, results, sensitivity, figs)


def plot(train, diagnostic, labels, scores, pvalues, results, sensitivity, figs):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(9, 4.5), constrained_layout=True)
    for ax, column in zip(axes.flat, FEATURES):
        ax.hist(train[column], bins=40, color="#3979a8")
        ax.set(title=column, ylabel="Normal training count")
        ax.set_yscale("log")
    fig.savefig(figs/"normal_features.png", dpi=200)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), constrained_layout=True)
    for name in scores:
        fpr,tpr,_ = roc_curve(labels, scores[name])
        precision,recall,_ = precision_recall_curve(labels, scores[name])
        axes[0].plot(fpr,tpr, label=name, lw=1.7 if name==PRIMARY else .7, alpha=1 if name==PRIMARY else .6)
        axes[1].plot(recall,precision, lw=1.7 if name==PRIMARY else .7, alpha=1 if name==PRIMARY else .6)
    axes[0].plot([0,1],[0,1],"k--",lw=.7)
    axes[0].set(xlabel="False positive rate", ylabel="Recall", title="ROC curves")
    axes[0].legend(fontsize=6)
    axes[1].axhline(labels.mean(), color="black", ls="--", lw=.7)
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curves")
    fig.savefig(figs/"ranking.png", dpi=200)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3), constrained_layout=True)
    bins = np.linspace(np.log1p(scores[PRIMARY]).min(), np.log1p(scores[PRIMARY]).max(), 35)
    for label,color,text in [(0,"#3979a8","Normal"),(1,"#d77435","Disease")]:
        axes[0].hist(np.log1p(scores[PRIMARY][labels==label]), bins=bins, density=True, alpha=.55, label=text, color=color)
    axes[0].set(xlabel="log(1 + anomaly score)", ylabel="Density")
    axes[0].legend()
    primary = next(row for row in results if row["model"] == PRIMARY)
    cm = np.array([[primary["TN"],primary["FP"]],[primary["FN"],primary["TP"]]])
    axes[1].imshow(cm,cmap="Blues")
    for (i,j),value in np.ndenumerate(cm):
        axes[1].text(j,i,str(value),ha="center",va="center",color="white" if value>cm.max()/2 else "black")
    axes[1].set(xticks=[0,1],yticks=[0,1],xticklabels=["Normal","Disease"],yticklabels=["Normal","Disease"],xlabel="Predicted",ylabel="True",title="Primary alpha = 0.05")
    for metric in ["precision","recall","specificity","F1"]:
        axes[2].plot([r["alpha"] for r in sensitivity],[r[metric] for r in sensitivity],"o-",label=metric)
    axes[2].set(xlabel="Prespecified calibration alpha",ylabel="Metric",ylim=(0,1.05))
    axes[2].legend(fontsize=7)
    fig.savefig(figs/"decisions.png",dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="thyroid.zip or extracted directory")
    run(parser.parse_args())
