"""End-to-end experiment using the official PTB-XL patient-separated folds."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wfdb
import sklearn

from . import CLASSES
from .data import prepare, split_masks
from .evaluation import evaluate, paired_patient_bootstrap, select_thresholds
from .modeling import FeatureBaseline, cnn_predict, fit_cnn
from .report import create_figures
from .signal import filter_ecg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Extracted PTB-XL 1.0.3 directory")
    parser.add_argument("--cache-dir", type=Path, default=Path("cache"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--prepare", action="store_true", help="Prepare waveforms and features first")
    parser.add_argument("--limit", type=int, default=None, help="Development only: approximate record count")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    if args.prepare:
        prepare(args.data_dir, args.cache_dir, args.limit)

    records = pd.read_csv(args.cache_dir / "records.csv")
    features = pd.read_csv(args.cache_dir / "features.csv").to_numpy(dtype=np.float32)
    signals = np.load(args.cache_dir / "signals.npy", mmap_mode="r")
    labels = records[list(CLASSES)].to_numpy(dtype=np.int64)
    masks = split_masks(records)
    indices = {name: np.where(mask)[0] for name, mask in masks.items()}
    if not all(len(value) for value in indices.values()):
        raise ValueError("One or more official folds has no records")

    print("Fitting feature baseline", flush=True)
    baseline = FeatureBaseline().fit(features[indices["train"]], labels[indices["train"]])
    baseline.save(args.results_dir / "feature_baseline.joblib")
    baseline_val = baseline.predict_proba(features[indices["validation"]])
    baseline_test = baseline.predict_proba(features[indices["test"]])

    print("Fitting ECG CNN", flush=True)
    cnn, history = fit_cnn(signals, labels, indices["train"], indices["validation"], args.results_dir / "ecg_cnn.pt", args.epochs, args.batch_size)
    pd.DataFrame(history).to_csv(args.results_dir / "training_history.csv", index=False)
    device = next(cnn.parameters()).device
    cnn_val = cnn_predict(cnn, signals, labels, indices["validation"], device)
    cnn_test = cnn_predict(cnn, signals, labels, indices["test"], device)

    metrics, class_frames, thresholds = [], [], {}
    for name, val_prob, test_prob in (("Feature baseline", baseline_val, baseline_test), ("ECG CNN", cnn_val, cnn_test)):
        threshold = select_thresholds(labels[indices["validation"]], val_prob)
        thresholds[name] = dict(zip(CLASSES, threshold.tolist()))
        for split, probability in (("validation", val_prob), ("test", test_prob)):
            summary, frame = evaluate(labels[indices[split]], probability, threshold, name, split)
            metrics.append(summary)
            class_frames.append(frame)
    pd.DataFrame(metrics).to_csv(args.results_dir / "metrics.csv", index=False)
    pd.concat(class_frames).to_csv(args.results_dir / "per_class_metrics.csv", index=False)
    (args.results_dir / "thresholds.json").write_text(json.dumps(thresholds, indent=2))
    if (args.cache_dir / "data_summary.json").exists():
        shutil.copy2(args.cache_dir / "data_summary.json", args.results_dir / "data_summary.json")
    experiment = {
        "dataset": "PTB-XL 1.0.3",
        "sampling_rate_hz": 100,
        "seed": 42,
        "folds": {"train": "1-8", "validation": 9, "test": 10},
        "epochs_requested": args.epochs,
        "best_cnn_epoch": int(max(history, key=lambda item: item["val_macro_pr_auc"])["epoch"]),
        "batch_size": args.batch_size,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "scikit_learn": sklearn.__version__,
        "wfdb": wfdb.__version__,
    }
    (args.results_dir / "experiment_config.json").write_text(json.dumps(experiment, indent=2))

    test = records.iloc[indices["test"]].copy().reset_index(drop=True)
    for i, name in enumerate(CLASSES):
        test[f"baseline_{name}"] = baseline_test[:, i]
        test[f"cnn_{name}"] = cnn_test[:, i]
        test[f"cnn_pred_{name}"] = (cnn_test[:, i] >= thresholds["ECG CNN"][name]).astype(int)
    test.to_csv(args.results_dir / "test_predictions.csv", index=False)
    uncertainty = paired_patient_bootstrap(test, baseline_test, cnn_test)
    (args.results_dir / "bootstrap_intervals.json").write_text(json.dumps(uncertainty, indent=2))
    errors = []
    for i, name in enumerate(CLASSES):
        mismatch = test.loc[test[name].ne(test[f"cnn_pred_{name}"])].copy()
        mismatch["class"] = name
        mismatch["error_type"] = np.where(mismatch[name].eq(1), "false negative", "false positive")
        mismatch["distance_from_threshold"] = abs(mismatch[f"cnn_{name}"] - thresholds["ECG CNN"][name])
        errors.append(mismatch)
    pd.concat(errors).sort_values("distance_from_threshold", ascending=False).head(100).to_csv(args.results_dir / "error_examples.csv", index=False)

    # Bundle selected test records so the dashboard works without the 1.7 GB source ZIP.
    selected = set()
    for name in CLASSES:
        selected.update(test.index[test[name].eq(1)][:4].tolist())
    selected.update(test.index[np.argsort(-np.abs(cnn_test - labels[indices["test"]]).max(axis=1))[:10]].tolist())
    selected_rows = test.loc[sorted(selected)[:40]].copy().reset_index(drop=True)
    from .data import dataset_root
    root = dataset_root(args.data_dir)
    raw_list, filtered_list = [], []
    for _, row in selected_rows.iterrows():
        raw = wfdb.rdrecord(str(root / row.filename_lr)).p_signal
        raw_list.append(raw.astype(np.float32))
        filtered_list.append(filter_ecg(raw))
    np.savez_compressed(args.results_dir / "dashboard_examples.npz", raw=np.stack(raw_list), filtered=np.stack(filtered_list))
    selected_rows.to_csv(args.results_dir / "dashboard_examples.csv", index=False)
    create_figures(args.results_dir, records, selected_rows, raw_list[0], filtered_list[0])
    print(pd.DataFrame(metrics).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
