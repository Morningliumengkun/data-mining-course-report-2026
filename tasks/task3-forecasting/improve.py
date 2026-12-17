"""Predeclared rolling validation and ablations; test labels never select a model.

Run after train.py. Original results stay intact under outputs/.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from train import HERE, TARGET, metrics, prepare, write_json
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor


# Fixed before new test evaluation. No candidate is added based on test scores.
CONFIGS = [
    {"name": "Persistence", "features": "none", "target": "delta"},
    {"name": "HGB_raw_delta", "features": "raw", "target": "delta", "leaves": 15},
    {"name": "HGB_raw_direct", "features": "raw", "target": "direct", "leaves": 15},
    {"name": "HGB_CO2_only", "features": "co2", "target": "delta", "leaves": 15},
    {"name": "HGB_last_only", "features": "last", "target": "delta", "leaves": 15},
    {"name": "HGB_engineered_7", "features": "engineered", "target": "delta", "leaves": 7},
    {"name": "HGB_engineered_15", "features": "engineered", "target": "delta", "leaves": 15},
    {"name": "HGB_engineered_31", "features": "engineered", "target": "delta", "leaves": 31},
    {"name": "HGB_engineered_long", "features": "engineered", "target": "delta", "leaves": 15, "iterations": 300},
    {"name": "HGB_engineered_weighted", "features": "engineered", "target": "delta", "leaves": 15, "weighted": True},
]


def design(x, scaler, feature_names, mode):
    """Derive features only from a 12 x 21 historical window."""
    ci, wi = feature_names.index(TARGET), feature_names.index("wd (deg)")
    if mode == "raw":
        return x.reshape(len(x), -1)
    if mode == "co2":
        return x[:, :, ci]
    if mode == "last":
        return x[:, -1]
    if mode != "engineered":
        raise ValueError(mode)
    centered_time = np.arange(12, dtype=np.float32)-5.5
    slope = np.sum(x*centered_time[None, :, None], axis=1)/np.sum(centered_time**2)
    angle = np.deg2rad(x[:, :, wi]*scaler.scale_[wi]+scaler.mean_[wi])
    # All original 252 inputs remain present; only within-window transforms are added.
    return np.column_stack([x.reshape(len(x), -1), x[:, -1]-x[:, -2],
        x[:, -1]-x[:, -4], x.mean(axis=1), x.std(axis=1),
        x.max(axis=1)-x.min(axis=1), slope, np.sin(angle), np.cos(angle)])


def fit_predict(config, xtr, xval, ytr, last_tr, last_val):
    if config["features"] == "none":
        return last_val.copy(), None
    target = ytr-last_tr if config["target"] == "delta" else ytr
    weights = None
    if config.get("weighted"):
        # The threshold and weights depend exclusively on this fold's training data.
        change = np.abs(ytr-last_tr)
        threshold = np.quantile(change, .9)
        weights = np.where(change >= threshold, 2., 1.)
    model = HistGradientBoostingRegressor(max_iter=config.get("iterations", 150),
        max_leaf_nodes=config["leaves"], learning_rate=.05, l2_regularization=10.,
        min_samples_leaf=30, early_stopping=False, random_state=42)
    model.fit(xtr, target, sample_weight=weights)
    pred = model.predict(xval)
    if config["target"] == "delta":
        pred = pred+last_val
    return pred, model


def daily_bootstrap(y, pred, base, dates, seed=2026, repeats=2000):
    """Paired calendar-day blocks preserve dependence inside each day."""
    day = pd.DatetimeIndex(dates).normalize()
    groups = [np.flatnonzero(day == d) for d in day.unique()]
    sums = np.array([[len(i), np.sum((pred[i]-y[i])**2),
                     np.sum((base[i]-y[i])**2)] for i in groups])
    rng = np.random.default_rng(seed)
    sampled = sums[rng.integers(0, len(groups), (repeats, len(groups)))].sum(axis=1)
    difference = np.sqrt(sampled[:, 1]/sampled[:, 0])-np.sqrt(sampled[:, 2]/sampled[:, 0])
    return {"unit": "calendar-day blocks", "days": len(groups), "replicates": repeats,
        "seed": seed, "RMSE_difference_selected_minus_baseline_ppm":
        float(np.sqrt(np.mean((pred-y)**2))-np.sqrt(np.mean((base-y)**2))),
        "percentile_95_interval_ppm": np.quantile(difference, [.025, .975]).tolist(),
        "interpretation": "Descriptive uncertainty conditional on this observed test period; not an untouched confirmation set."}


def run(args):
    out = HERE / "outputs" / "improved"
    out.mkdir(parents=True, exist_ok=True)
    x, y, last, masks, dates, scaler, audit = prepare(args.data)
    n = audit["unique_rows"]
    # Expanding origins: train 0-45%, validate 45-60%; then 0-60%/60-70%; 0-70%/70-85%.
    # Each fold refits preprocessing on its own historical training rows.
    folds = [(int(n*.45), int(n*.60)), (int(n*.60), int(n*.70)),
             (int(n*.70), int(n*.85))]
    source = pd.read_csv(args.data)
    source["date"] = pd.to_datetime(source["date"])
    timestamps = source.drop_duplicates("date").sort_values("date").date.to_numpy()
    protocol = {"candidates": CONFIGS, "fold_row_boundaries": folds,
        "selection": "minimum pooled out-of-fold RMSE; ties resolved by declared candidate order",
        "test_status": "Original test results were already inspected before this extension. New selection uses only pre-test folds; test is a follow-up comparison, not new independent confirmation.",
        "final_training": "Original first 70% rows only; no refit on validation.",
        "feature_scope": "Only original 12 x 21 window, no date features or extra history",
        "bootstrap_replicates": 2000, "bootstrap_seed": 2026}
    # Save the candidate list and decision rule before any fitting/test evaluation.
    write_json(out / "protocol.json", protocol)
    rows, fold_predictions = [], []
    started = time.perf_counter()
    for fold, (train_end, val_end) in enumerate(folds, 1):
        xf, yf, lf, _, df, sf, _ = prepare(args.data, scaler_fit_rows=train_end)
        tr = df < timestamps[train_end]
        va = (df >= timestamps[train_end]) & (df < timestamps[val_end])
        assert df[tr].max() < df[va].min()
        fold_frame = pd.DataFrame({"fold": fold, "date": df[va], "observed_CO2_ppm": yf[va]})
        designs = {}
        for config in CONFIGS:
            mode = config["features"]
            if mode not in designs:
                designs[mode] = None if mode == "none" else design(xf, sf, audit["features"], mode)
            z = designs[mode]
            start = time.perf_counter()
            pred, _ = fit_predict(config, None if z is None else z[tr],
                None if z is None else z[va], yf[tr], lf[tr], lf[va])
            row = {"fold": fold, "model": config["name"], "train_samples": int(tr.sum()),
                "val_samples": int(va.sum()), "train_last_target": str(df[tr][-1]),
                "val_first_target": str(df[va][0]), "val_last_target": str(df[va][-1]),
                "feature_count": 0 if z is None else z.shape[1],
                **metrics(yf[va], pred), "fit_seconds": time.perf_counter()-start}
            rows.append(row)
            fold_frame[config["name"]] = pred
            print(f"fold={fold} {config['name']} RMSE={row['RMSE_ppm']:.6f}", flush=True)
        fold_predictions.append(fold_frame)
    pd.DataFrame(rows).to_csv(out / "rolling_folds.csv", index=False)
    oof = pd.concat(fold_predictions, ignore_index=True)
    assert not oof.date.duplicated().any()
    oof.to_csv(out / "rolling_predictions.csv", index=False)
    summary = []
    for config in CONFIGS:
        name = config["name"]
        byfold = [r["RMSE_ppm"] for r in rows if r["model"] == name]
        summary.append({"model": name, **metrics(oof.observed_CO2_ppm, oof[name]),
            "fold_RMSE_min": min(byfold), "fold_RMSE_max": max(byfold)})
    pd.DataFrame(summary).to_csv(out / "rolling_summary.csv", index=False)
    chosen = min(summary, key=lambda r: r["RMSE_ppm"])["model"]
    config = next(c for c in CONFIGS if c["name"] == chosen)
    write_json(out / "selection.json", {"selected": config,
        "pooled_validation": next(r for r in summary if r["model"] == chosen),
        "selection_completed_before_test_metrics": True})
    print(f"FROZEN SELECTION: {chosen}", flush=True)

    # Only now expose test scores. Keep the original train/validation/test boundaries.
    z = None if config["features"] == "none" else design(x, scaler, audit["features"], config["features"])
    tr, va, te = (masks[k] for k in ["train", "val", "test"])
    evaluation = va | te
    pred, model = fit_predict(config, None if z is None else z[tr],
        None if z is None else z[evaluation], y[tr], last[tr], last[evaluation])
    full = np.full(len(y), np.nan)
    full[evaluation] = pred
    joblib.dump({"model": model, "scaler": scaler, "config": config,
        "features": audit["features"], "window": 12}, out / "model.joblib")
    report = {"selected": chosen, "validation": metrics(y[va], full[va]),
        "test": metrics(y[te], full[te]), "test_persistence": metrics(y[te], last[te]),
        "bootstrap": daily_bootstrap(y[te], full[te], last[te], dates[te]),
        "total_seconds": time.perf_counter()-started}
    threshold = float(np.quantile(np.abs(y[tr]-last[tr]), .9))
    changes = np.abs(y[te]-last[te])
    report["large_change_threshold_ppm"] = threshold
    report["test_groups"] = {name: {"samples": int(m.sum()),
        "selected": metrics(y[te][m], full[te][m]), "persistence": metrics(y[te][m], last[te][m])}
        for name, m in [("large_change", changes >= threshold), ("ordinary", changes < threshold)]}
    write_json(out / "metrics.json", report)
    for name, mask in [("val", va), ("test", te)]:
        pd.DataFrame({"date": dates[mask], "observed_CO2_ppm": y[mask],
            "Persistence": last[mask], chosen: full[mask]}).to_csv(out / f"{name}_predictions.csv", index=False)

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    short = {"Persistence": "Persistence", "HGB_raw_delta": "Raw + delta",
        "HGB_raw_direct": "Raw + direct", "HGB_CO2_only": "CO2 only",
        "HGB_last_only": "Last point", "HGB_engineered_7": "Features / 7 leaves",
        "HGB_engineered_15": "Features / 15 leaves", "HGB_engineered_31": "Features / 31 leaves",
        "HGB_engineered_long": "Features / 300 trees", "HGB_engineered_weighted": "Features / weighted"}
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    for fold in [1, 2, 3]:
        values = [next(r["RMSE_ppm"] for r in rows if r["model"] == c["name"] and r["fold"] == fold) for c in CONFIGS]
        ax.plot(range(len(CONFIGS)), values, "o-", label=f"Fold {fold}", lw=1)
    ax.set(xticks=range(len(CONFIGS)), xticklabels=[short[c["name"]] for c in CONFIGS],
        ylabel="Validation RMSE (ppm)", title="Expanding-window validation and ablations")
    ax.tick_params(axis="x", rotation=35)
    for label in ax.get_xticklabels():
        label.set_ha("right")
    ax.legend()
    fig.savefig(HERE / "figures" / "rolling_ablation.png", dpi=200)
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(8, 5), constrained_layout=True)
    for ax, sl in [(axes[0], slice(None)), (axes[1], slice(0, 288))]:
        ax.plot(dates[te][sl], y[te][sl], label="Observed", lw=.8)
        ax.plot(dates[te][sl], full[te][sl], label=chosen, lw=.8, alpha=.8)
        ax.set(ylabel="CO2 (ppm)")
        ax.legend()
    axes[0].set_title("CV-selected model: rolling one-step test predictions")
    axes[1].set_title("Fixed first 288 test targets")
    fig.savefig(HERE / "figures" / "improved_forecast.png", dpi=200)
    plt.close(fig)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    run(parser.parse_args())
