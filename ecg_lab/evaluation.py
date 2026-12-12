"""Validation threshold selection and held-out multi-label metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from . import CLASSES


def select_thresholds(y_true: np.ndarray, probability: np.ndarray) -> np.ndarray:
    thresholds = []
    for i in range(len(CLASSES)):
        grid = np.linspace(0.05, 0.95, 91)
        scores = [f1_score(y_true[:, i], probability[:, i] >= t, zero_division=0) for t in grid]
        thresholds.append(float(grid[int(np.argmax(scores))]))
    return np.array(thresholds)


def evaluate(y_true: np.ndarray, probability: np.ndarray, thresholds: np.ndarray, model_name: str, split: str) -> tuple[dict, pd.DataFrame]:
    predictions = probability >= thresholds
    per_class = []
    for i, name in enumerate(CLASSES):
        truth = y_true[:, i]
        per_class.append({
            "model": model_name,
            "split": split,
            "class": name,
            "support": int(truth.sum()),
            "threshold": float(thresholds[i]),
            "precision": float(precision_score(truth, predictions[:, i], zero_division=0)),
            "recall": float(recall_score(truth, predictions[:, i], zero_division=0)),
            "f1": float(f1_score(truth, predictions[:, i], zero_division=0)),
            "pr_auc": float(average_precision_score(truth, probability[:, i])),
            "roc_auc": float(roc_auc_score(truth, probability[:, i])) if np.unique(truth).size == 2 else None,
        })
    frame = pd.DataFrame(per_class)
    summary = {
        "model": model_name,
        "split": split,
        "records": len(y_true),
        "macro_f1": float(frame.f1.mean()),
        "macro_pr_auc": float(frame.pr_auc.mean()),
        "macro_roc_auc": float(frame.roc_auc.mean()),
        "micro_f1": float(f1_score(y_true.ravel(), predictions.ravel(), zero_division=0)),
        "exact_match_accuracy": float(np.mean(np.all(y_true == predictions, axis=1))),
    }
    return summary, frame


def paired_patient_bootstrap(records: pd.DataFrame, baseline_probability: np.ndarray, cnn_probability: np.ndarray, repeats: int = 500, seed: int = 42) -> dict:
    """Percentile intervals from paired, patient-level resampling of test records."""
    labels = records[list(CLASSES)].to_numpy(dtype=int)
    patients = records.patient_id.to_numpy()
    unique_patients = np.unique(patients)
    positions = {patient: np.flatnonzero(patients == patient) for patient in unique_patients}
    rng = np.random.default_rng(seed)
    baseline_scores, cnn_scores = [], []
    for _ in range(repeats):
        sampled_patients = rng.choice(unique_patients, size=len(unique_patients), replace=True)
        sampled = np.concatenate([positions[patient] for patient in sampled_patients])
        if any(np.unique(labels[sampled, i]).size < 2 for i in range(len(CLASSES))):
            continue
        baseline_scores.append(float(np.mean([average_precision_score(labels[sampled, i], baseline_probability[sampled, i]) for i in range(len(CLASSES))])))
        cnn_scores.append(float(np.mean([average_precision_score(labels[sampled, i], cnn_probability[sampled, i]) for i in range(len(CLASSES))])))
    base = np.array(baseline_scores)
    cnn = np.array(cnn_scores)
    if not len(base):
        raise ValueError("No bootstrap samples contained both classes for every label")
    def interval(values: np.ndarray) -> list[float]:
        return [float(x) for x in np.percentile(values, [2.5, 97.5])]
    return {
        "method": "Paired patient bootstrap on held-out test fold, 95% percentile intervals",
        "requested_repeats": repeats,
        "valid_repeats": len(base),
        "feature_baseline_macro_pr_auc_ci": interval(base),
        "ecg_cnn_macro_pr_auc_ci": interval(cnn),
        "cnn_minus_baseline_macro_pr_auc_ci": interval(cnn - base),
    }
