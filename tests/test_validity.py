import numpy as np
import pandas as pd

from ecg_lab.data import split_masks
from ecg_lab.evaluation import select_thresholds
from ecg_lab.signal import filter_ecg, normalize_ecg


def test_official_fold_assignment_is_disjoint():
    records = pd.DataFrame({"strat_fold": list(range(1, 11))})
    masks = split_masks(records)
    assert [int(masks[name].sum()) for name in ("train", "validation", "test")] == [8, 1, 1]
    assert np.all(np.sum(np.stack(list(masks.values())), axis=0) == 1)


def test_signal_preparation_rejects_wrong_sampling_length():
    with np.testing.assert_raises(ValueError):
        filter_ecg(np.zeros((5000, 12), dtype=np.float32))
    x = np.random.default_rng(42).normal(size=(1000, 12)).astype(np.float32)
    assert normalize_ecg(filter_ecg(x)).shape == (12, 1000)


def test_thresholds_use_validation_labels():
    labels = np.tile(np.array([0, 0, 1, 1]), (5, 1)).T
    probability = np.tile(np.array([0.1, 0.2, 0.3, 0.4]), (5, 1)).T
    chosen = select_thresholds(labels, probability)
    assert np.all(chosen > 0.2)
    assert np.all(chosen <= 0.3)
