"""Load PTB-XL metadata and cache processed 100 Hz waveforms."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from numpy.lib.format import open_memmap
from tqdm import tqdm

from . import CLASSES
from .signal import FS, feature_vector, filter_ecg, normalize_ecg, quality_summary


def dataset_root(path: Path) -> Path:
    path = Path(path)
    if (path / "ptbxl_database.csv").exists():
        return path
    matches = list(path.glob("*/ptbxl_database.csv"))
    if len(matches) == 1:
        return matches[0].parent
    raise FileNotFoundError("Cannot find ptbxl_database.csv under " + str(path))


def label_map(root: Path) -> dict[str, str]:
    scp = pd.read_csv(root / "scp_statements.csv", index_col=0)
    diagnostic = scp.loc[scp["diagnostic"].eq(1.0) & scp["diagnostic_class"].isin(CLASSES)]
    return diagnostic["diagnostic_class"].to_dict()


def labels_for_record(value: str, mapping: dict[str, str]) -> list[int]:
    codes = ast.literal_eval(value)
    classes = {mapping[code] for code in codes if code in mapping}
    return [int(name in classes) for name in CLASSES]


def prepare(data_dir: Path, cache_dir: Path, limit: int | None = None) -> dict:
    root = dataset_root(data_dir)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(root / "ptbxl_database.csv")
    mapping = label_map(root)
    labels = meta["scp_codes"].map(lambda value: labels_for_record(value, mapping))
    meta = meta.loc[labels.map(sum).gt(0)].copy()
    meta["labels"] = labels.loc[meta.index]
    if limit:
        # Development option: retain each official fold, ordered by ECG ID.
        meta = meta.groupby("strat_fold", group_keys=False).head(max(1, limit // 10)).sort_values("ecg_id")
    meta = meta.reset_index(drop=True)

    signals = open_memmap(cache_dir / "signals.npy", mode="w+", dtype="float32", shape=(len(meta), 12, FS * 10))
    features, rows, failures = [], [], []
    for _, row in tqdm(meta.iterrows(), total=len(meta), desc="Preparing ECGs"):
        try:
            recording = wfdb.rdrecord(str(root / row["filename_lr"]))
            raw = recording.p_signal
            if int(recording.fs) != FS:
                raise ValueError("Unexpected sample rate")
            filtered = filter_ecg(raw, FS)
            vector = feature_vector(filtered)
            quality = quality_summary(raw, filtered)
        except (OSError, ValueError, KeyError) as exc:
            failures.append({"ecg_id": int(row["ecg_id"]), "reason": str(exc)})
            continue
        index = len(rows)
        signals[index] = normalize_ecg(filtered)
        features.append(vector)
        rows.append({
            "index": index,
            "ecg_id": int(row["ecg_id"]),
            "patient_id": int(row["patient_id"]),
            "strat_fold": int(row["strat_fold"]),
            "filename_lr": row["filename_lr"],
            **dict(zip(CLASSES, row["labels"])),
            **quality,
        })
    signals.flush()
    records = pd.DataFrame(rows)
    if records.empty:
        raise RuntimeError("No usable ECG records were found")
    if len(set(records.loc[records.strat_fold.le(8), "patient_id"]) & set(records.loc[records.strat_fold.eq(9), "patient_id"])):
        raise AssertionError("Patient overlap between training and validation")
    if len(set(records.loc[records.strat_fold.le(9), "patient_id"]) & set(records.loc[records.strat_fold.eq(10), "patient_id"])):
        raise AssertionError("Patient overlap with test")
    records.to_csv(cache_dir / "records.csv", index=False)
    pd.DataFrame(features).to_csv(cache_dir / "features.csv", index=False)
    summary = {
        "dataset": "PTB-XL 1.0.3",
        "sample_rate_hz": FS,
        "records": len(records),
        "failed_records": failures,
        "split_counts": {name: int(mask.sum()) for name, mask in split_masks(records).items()},
        "class_counts": {name: int(records[name].sum()) for name in CLASSES},
        "patient_overlap": False,
    }
    (cache_dir / "data_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def split_masks(records: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        "train": records.strat_fold.between(1, 8).to_numpy(),
        "validation": records.strat_fold.eq(9).to_numpy(),
        "test": records.strat_fold.eq(10).to_numpy(),
    }
