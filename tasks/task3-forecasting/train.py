"""Leakage-free, one-step weather forecasting. Run from any working directory."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

HERE = Path(__file__).resolve().parent
TARGET = "CO2 (ppm)"


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def prepare(path, scaler_fit_rows=None):
    raw = pd.read_csv(path)
    features = raw.columns.drop("date").tolist()
    assert len(features) == 21 and TARGET in features
    raw["date"] = pd.to_datetime(raw["date"], errors="raise")
    duplicates = raw[raw.date.duplicated(keep=False)]
    for _, group in duplicates.groupby("date"):
        if len(group.drop_duplicates()) != 1:
            raise ValueError("Conflicting duplicate timestamps")
    df = raw.drop_duplicates("date").sort_values("date").reset_index(drop=True)
    values = df[features].replace(-9999, np.nan)
    if not np.isfinite(values.to_numpy()[~values.isna().to_numpy()]).all():
        raise ValueError("Unexpected non-finite value")
    n = len(df)
    train_end, val_end = int(n * .70), int(n * .85)
    # Only past observations fill missing inputs. Targets always remain observed.
    filled = values.ffill()
    fit_end = train_end if scaler_fit_rows is None else scaler_fit_rows
    if not 12 < fit_end <= train_end:
        raise ValueError("Scaling must be fitted within the training period")
    scaler = StandardScaler().fit(filled.iloc[:fit_end])
    scaled = scaler.transform(filled).astype(np.float32)
    ids = np.arange(12, n)
    gaps = df.date.diff().ne(pd.Timedelta(minutes=10)).to_numpy()
    contiguous = np.array([not gaps[i-11:i+1].any() for i in ids])
    valid_target = values[TARGET].iloc[ids].notna().to_numpy()
    finite_input = np.array([np.isfinite(scaled[i-12:i]).all() for i in ids])
    keep = contiguous & valid_target & finite_input
    target_ids = ids[keep]
    x = np.stack([scaled[i-12:i] for i in target_ids])
    y = values[TARGET].iloc[target_ids].to_numpy()
    last = filled[TARGET].iloc[target_ids-1].to_numpy()
    masks = {"train": target_ids < train_end,
             "val": (target_ids >= train_end) & (target_ids < val_end),
             "test": target_ids >= val_end}
    audit = {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "raw_rows": len(raw), "unique_rows": n,
        "duplicates_removed": len(raw)-n, "features": features,
        "missing_after_sentinel_replacement": values.isna().sum().to_dict(),
        "gap_timestamps": df.loc[gaps & (df.index > 0), "date"].astype(str).tolist(),
        "window": 12, "horizon_minutes": 10,
        "split_row_boundaries": [train_end, val_end],
        "excluded_windows_noncontiguous": int((~contiguous).sum()),
        "excluded_targets_missing": int((~valid_target).sum()),
        "excluded_windows_nonfinite_input": int((~finite_input).sum()),
        "scaler_fit_rows": fit_end,
        "splits": {name: {"samples": int(mask.sum()),
                    "first_target": str(df.date.iloc[target_ids[mask][0]]),
                    "last_target": str(df.date.iloc[target_ids[mask][-1]])}
                   for name, mask in masks.items()},
    }
    assert target_ids[masks["train"]].max() < target_ids[masks["val"]].min()
    assert target_ids[masks["val"]].max() < target_ids[masks["test"]].min()
    return x, y, last, masks, df.date.iloc[target_ids].to_numpy(), scaler, audit


class ResidualGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(21, 32, batch_first=True)
        self.head = nn.Linear(32, 1)

    def forward(self, x):
        hidden, _ = self.gru(x)
        return self.head(hidden[:, -1]).squeeze(-1)


def metrics(y, pred):
    return {"MAE_ppm": float(mean_absolute_error(y, pred)),
            "RMSE_ppm": float(np.sqrt(mean_squared_error(y, pred))),
            "R2": float(r2_score(y, pred)) if len(y) >= 2 else None,
            "bias_ppm": float(np.mean(pred-y))}


def run(args):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    figs = HERE / "figures"
    figs.mkdir(exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    x, y, last, masks, dates, scaler, audit = prepare(args.data)
    write_json(out / "data_audit.json", audit)
    write_json(out / "environment.json", {"python": platform.python_version(),
        "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
        "torch": torch.__version__, "platform": platform.platform(), "seed": args.seed,
        "threads": 4, "device": "cpu"})
    tr, va, te = (masks[k] for k in ["train", "val", "test"])
    flat = x.reshape(len(x), -1)
    delta = y-last
    predictions = {"Persistence": last.copy()}
    candidates, fitted, history = [], {}, []

    def record(name, pred, config, seconds):
        predictions[name] = pred
        row = {"model": name, **config, **metrics(y[va], pred[va]), "fit_seconds": seconds}
        candidates.append(row)
        print(json.dumps(row), flush=True)

    record("Persistence", last.copy(), {}, 0.)
    for alpha in [1., 10., 100., 1000.]:
        start = time.perf_counter()
        model = Ridge(alpha=alpha).fit(flat[tr], delta[tr])
        name = f"Ridge_{alpha:g}"
        fitted[name] = model
        record(name, last + model.predict(flat), {"alpha": alpha}, time.perf_counter()-start)
    for leaves in [7, 15, 31]:
        start = time.perf_counter()
        model = HistGradientBoostingRegressor(max_iter=150, max_leaf_nodes=leaves,
            learning_rate=.05, l2_regularization=10., min_samples_leaf=30,
            early_stopping=False, random_state=args.seed).fit(flat[tr], delta[tr])
        name = f"HGB_{leaves}"
        fitted[name] = model
        record(name, last+model.predict(flat), {"max_leaf_nodes": leaves}, time.perf_counter()-start)

    # Normalize increments using training targets only; early stopping uses validation RMSE.
    scale = float(delta[tr].std())
    model = ResidualGRU()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.0001)
    loader = DataLoader(TensorDataset(torch.from_numpy(x[tr]),
        torch.tensor(delta[tr]/scale, dtype=torch.float32)), batch_size=256, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed))
    best, stale, start = float("inf"), 0, time.perf_counter()
    for epoch in range(1, args.epochs+1):
        model.train()
        loss_sum = 0.
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            loss_sum += loss.item()*len(xb)
        model.eval()
        with torch.no_grad():
            pv = last[va] + model(torch.from_numpy(x[va])).numpy()*scale
        rmse = metrics(y[va], pv)["RMSE_ppm"]
        history.append({"epoch": epoch, "train_normalized_mse": loss_sum/int(tr.sum()), "val_RMSE_ppm": rmse})
        print(f"GRU epoch {epoch}: val RMSE={rmse:.6f}", flush=True)
        if rmse < best-1e-6:
            best, stale = rmse, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
        else:
            stale += 1
        if stale >= 6:
            break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pg = np.concatenate([model(torch.from_numpy(batch)).numpy() for batch in np.array_split(x, 32)])
    record("GRU", last+pg*scale, {"best_epoch": best_epoch, "hidden_size": 32}, time.perf_counter()-start)
    # Freeze selection before computing or displaying any test metrics. Do not refit on validation.
    selected = min(candidates, key=lambda row: row["RMSE_ppm"])["model"]
    family_names = ["Persistence"] + [min([r for r in candidates if r["model"].startswith(p)],
        key=lambda r: r["RMSE_ppm"])["model"] for p in ["Ridge_", "HGB_", "GRU"]]
    results = {name: {"validation": metrics(y[va], predictions[name][va]),
                      "test": metrics(y[te], predictions[name][te])} for name in family_names}
    write_json(out / "metrics.json", {"selected_by_validation_RMSE": selected, "models": results})
    pd.DataFrame(candidates).to_csv(out / "validation_search.csv", index=False)
    pd.DataFrame(history).to_csv(out / "gru_history.csv", index=False)
    for split in ["val", "test"]:
        m = masks[split]
        frame = pd.DataFrame({"date": dates[m], "observed_CO2_ppm": y[m],
                              "last_observed_CO2_ppm": last[m]})
        for name in family_names:
            frame[name] = predictions[name][m]
        frame.to_csv(out / f"{split}_predictions.csv", index=False)
    joblib.dump({"scaler": scaler, "model": fitted.get(selected), "selected": selected,
        "features": audit["features"], "window": 12, "predicts_increment": True}, out / "model.joblib")
    torch.save({"state_dict": best_state, "delta_scale": scale, "best_epoch": best_epoch}, out / "gru.pt")

    yt, pt, dt = y[te], predictions[selected][te], dates[te]
    change = np.abs(yt-last[te])
    threshold = float(np.quantile(np.abs(delta[tr]), .9))
    groups = {}
    for label, mask in {"large_change": change >= threshold, "ordinary": change < threshold}.items():
        groups[label] = {"samples": int(mask.sum()), **metrics(yt[mask], pt[mask])}
    write_json(out / "error_analysis.json", {"large_change_threshold_ppm_train_q90": threshold,
        "groups": groups, "test_by_month": {str(month): {"samples": int(mask.sum()), **metrics(yt[mask], pt[mask])}
        for month in sorted(set(pd.DatetimeIndex(dt).month))
        for mask in [pd.DatetimeIndex(dt).month == month]}})
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.5), constrained_layout=True)
    axes[0].plot(dt, yt, lw=.7, label="Observed")
    axes[0].plot(dt, pt, lw=.7, alpha=.8, label=selected)
    axes[0].set(ylabel="CO2 (ppm)", title="Rolling one-step forecasts: entire test period")
    axes[0].legend(ncol=2)
    # A fixed first two days, chosen independently of forecast errors.
    sl = slice(0, 288)
    axes[1].plot(dt[sl], yt[sl], lw=1, label="Observed")
    axes[1].plot(dt[sl], pt[sl], lw=1, label=selected)
    axes[1].plot(dt[sl], last[te][sl], lw=.7, alpha=.6, label="Persistence")
    axes[1].set(ylabel="CO2 (ppm)", title="First 288 test targets (approximately 48 hours)")
    axes[1].legend(ncol=3)
    fig.savefig(figs / "forecast.png", dpi=200)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), constrained_layout=True)
    labels = family_names
    axes[0].bar(range(len(labels)), [results[n]["test"]["RMSE_ppm"] for n in labels])
    axes[0].set(xticks=range(len(labels)), xticklabels=labels, ylabel="Test RMSE (ppm)")
    axes[0].tick_params(axis="x", rotation=20)
    axes[1].scatter(yt, pt-yt, s=3, alpha=.25)
    axes[1].axhline(0, c="black", lw=.8)
    axes[1].set(xlabel="Observed CO2 (ppm)", ylabel="Prediction - observed (ppm)")
    fig.savefig(figs / "evaluation.png", dpi=200)
    plt.close(fig)
    print(json.dumps({"selected": selected, "results": results}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=40)
    run(parser.parse_args())
