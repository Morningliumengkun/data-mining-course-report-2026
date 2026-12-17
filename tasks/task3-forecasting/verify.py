"""Recompute deliverable metrics and check temporal preprocessing isolation."""
import argparse
import json
from pathlib import Path
import tempfile

from improve import design, daily_bootstrap
from train import HERE, metrics, prepare
import joblib
import numpy as np
import pandas as pd


def main(path):
    x, y, last, masks, dates, scaler, audit = prepare(path)
    out = HERE / "outputs" / "improved"
    saved = joblib.load(out / "model.joblib")
    config = saved["config"]
    name = config["name"]
    for split in ["val", "test"]:
        mask = masks[split]
        frame = pd.read_csv(out / f"{split}_predictions.csv")
        if config["features"] == "none":
            pred = last[mask]
        else:
            z = design(x[mask], saved["scaler"], saved["features"], config["features"])
            pred = saved["model"].predict(z)
            if config["target"] == "delta":
                pred += last[mask]
        np.testing.assert_allclose(pred, frame[name], rtol=0, atol=1e-10)
        summary = json.loads((out / "metrics.json").read_text())
        key = "validation" if split == "val" else "test"
        for metric, actual in metrics(frame.observed_CO2_ppm, frame[name]).items():
            np.testing.assert_allclose(actual, summary[key][metric], atol=1e-10)
    rolling = pd.read_csv(out / "rolling_predictions.csv")
    summary = pd.read_csv(out / "rolling_summary.csv")
    assert not rolling.date.duplicated().any()
    assert pd.to_datetime(rolling.date).max() < pd.Timestamp(dates[masks["test"]][0])
    for _, row in summary.iterrows():
        for key, value in metrics(rolling.observed_CO2_ppm, rolling[row.model]).items():
            np.testing.assert_allclose(value, row[key], atol=1e-10)
    assert summary.loc[summary.RMSE_ppm.idxmin(), "model"] == name
    folds = pd.read_csv(out / "rolling_folds.csv")
    assert (pd.to_datetime(folds.train_last_target) < pd.to_datetime(folds.val_first_target)).all()
    # Perturb data strictly after the first rolling origin. Earlier training/windows/scaling must stay identical.
    first_boundary = int(audit["unique_rows"]*.45)
    _, _, _, _, _, early_scaler, _ = prepare(path, scaler_fit_rows=first_boundary)
    raw = pd.read_csv(path)
    boundary = pd.Timestamp("2020-04-01")
    raw.loc[pd.to_datetime(raw.date) >= boundary, raw.columns.drop("date")] = 0
    with tempfile.TemporaryDirectory(prefix="task3-verify-") as tmp:
        perturbed = Path(tmp)/"weather.csv"
        raw.to_csv(perturbed, index=False)
        x2, y2, last2, masks2, dates2, scaler2, _ = prepare(perturbed, scaler_fit_rows=first_boundary)
        original_early, *_ = prepare(path, scaler_fit_rows=first_boundary)
        before = dates < boundary
        np.testing.assert_array_equal(original_early[before], x2[before])
        np.testing.assert_array_equal(early_scaler.mean_, scaler2.mean_)
        np.testing.assert_array_equal(early_scaler.scale_, scaler2.scale_)
    # Original committed results remain independently recomputable.
    original = pd.read_csv(HERE / "outputs/test_predictions.csv")
    baseline_report = json.loads((HERE / "outputs/metrics.json").read_text())
    for model, results in baseline_report["models"].items():
        for key, value in metrics(original.observed_CO2_ppm, original[model]).items():
            np.testing.assert_allclose(value, results["test"][key], atol=1e-10)
    print("PASS: saved-model inference; original/new/rolling metrics; selection; chronological splits; future-perturbation isolation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    main(parser.parse_args().data)
