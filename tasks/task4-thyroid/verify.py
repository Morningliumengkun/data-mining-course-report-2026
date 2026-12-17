"""Recompute task-four predictions and prove training/calibration independence from test labels."""
import argparse
import json
from pathlib import Path
import io

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from train import HERE, FEATURES, PRIMARY, Detector, conformal_p, evaluate, load_bytes, load_train, threshold


def main(path):
    train, _ = load_train(path)
    test = pd.read_csv(io.BytesIO(load_bytes(path, "test-set.csv")))
    saved = joblib.load(HERE/"outputs/models.joblib")
    predictions = pd.read_csv(HERE/"outputs/test_predictions.csv")
    comparison = pd.read_csv(HERE/"outputs/model_comparison.csv").set_index("model")
    protocol = json.loads((HERE/"outputs/protocol.json").read_text())
    fi, ci = np.array(protocol["fit_indices"]), np.array(protocol["calibration_indices"])
    assert not set(fi)&set(ci)
    assert sorted(np.r_[fi,ci]) == list(range(len(train)))
    for name, model in saved["models"].items():
        scores = model.score(test[FEATURES].to_numpy())
        cal = model.score(train.to_numpy()[ci])
        np.testing.assert_allclose(cal,saved["calibration_scores"][name],rtol=0,atol=1e-10)
        p = conformal_p(scores, cal)
        np.testing.assert_allclose(scores,predictions[name+"_score"],rtol=0,atol=1e-10)
        np.testing.assert_allclose(p,predictions[name+"_p"],rtol=0,atol=1e-12)
        np.testing.assert_array_equal(p <= .05,predictions[name+"_prediction"])
        np.testing.assert_array_equal(scores > threshold(cal,.05),p <= .05)
        for key,value in evaluate(test.label,scores,p).items():
            np.testing.assert_allclose(value,comparison.loc[name,key],atol=1e-10)
    # Refit primary entirely from train; mutate labels freely and verify exact same model/scaler/calibration.
    refit = Detector(PRIMARY).fit(train.to_numpy()[fi])
    np.testing.assert_array_equal(refit.scaler.mean_,train.to_numpy()[fi].mean(axis=0))
    original = saved["models"][PRIMARY].score(test[FEATURES].to_numpy())
    mutated = test.copy()
    mutated.label = 1-mutated.label
    np.testing.assert_array_equal(refit.score(mutated[FEATURES].to_numpy()),original)
    np.testing.assert_array_equal(refit.score(train.to_numpy()[ci]),saved["calibration_scores"][PRIMARY])
    # Ties must never become anti-conservative: all-equal scores yield p=1, not 0.
    np.testing.assert_array_equal(conformal_p(np.array([1.,2.]),np.ones(9)),[1.,.1])
    print("PASS: all model scores, conformal p-values, thresholds, metrics, disjoint splits, fit-only scaler, label independence, ties")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",required=True,type=Path)
    main(parser.parse_args().data)
