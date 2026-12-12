"""Publication-style charts for the portfolio case study."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import welch

from . import CLASSES, CLASS_NAMES
from .signal import FS, LEADS, approximate_r_peaks


def create_figures(results_dir: Path, records: pd.DataFrame, examples: pd.DataFrame, raw: np.ndarray, filtered: np.ndarray) -> None:
    plt.rcParams.update({"figure.dpi": 150, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    fig, ax = plt.subplots(figsize=(8, 4))
    counts = [int(records[name].sum()) for name in CLASSES]
    ax.bar([CLASS_NAMES[name] for name in CLASSES], counts, color="#257985")
    ax.set_ylabel("Record count")
    ax.set_title("Diagnostic superclasses are imbalanced and can overlap")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(results_dir / "class_distribution.png")
    plt.close(fig)

    co = records[list(CLASSES)].to_numpy().T @ records[list(CLASSES)].to_numpy()
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    image = ax.imshow(co, cmap="Blues")
    ax.set_xticks(range(5), CLASSES)
    ax.set_yticks(range(5), CLASSES)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{co[i, j]:,}", ha="center", va="center", color="white" if co[i, j] > co.max() * 0.5 else "#17313b", fontsize=8)
    ax.set_title("Label co-occurrence")
    fig.colorbar(image, ax=ax, shrink=0.75)
    fig.tight_layout()
    fig.savefig(results_dir / "label_cooccurrence.png")
    plt.close(fig)

    t = np.arange(len(raw)) / FS
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    axes[0].plot(t, raw[:, 1], color="#859aa4", linewidth=0.8)
    axes[0].set_ylabel("Raw lead II (mV)")
    axes[1].plot(t, filtered[:, 1], color="#c04f48", linewidth=0.8)
    peaks = approximate_r_peaks(filtered[:, 1])
    axes[1].scatter(t[peaks], filtered[peaks, 1], s=15, color="#17313b", label="Approximate R peaks")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].set_ylabel("Filtered lead II (mV)")
    axes[1].set_xlabel("Time (seconds)")
    fig.suptitle(f"ECG {int(examples.iloc[0].ecg_id)}: filtering and exploratory peak detection")
    fig.tight_layout()
    fig.savefig(results_dir / "signal_processing.png")
    plt.close(fig)

    freq_raw, psd_raw = welch(raw[:, 1], fs=FS, nperseg=256)
    freq_filtered, psd_filtered = welch(filtered[:, 1], fs=FS, nperseg=256)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.semilogy(freq_raw, psd_raw + 1e-10, label="Raw", color="#859aa4")
    ax.semilogy(freq_filtered, psd_filtered + 1e-10, label="Filtered", color="#c04f48")
    ax.set_xlim(0, 50)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Power spectral density (mV²/Hz)")
    ax.set_title("Lead II frequency content")
    ax.legend()
    fig.tight_layout()
    fig.savefig(results_dir / "frequency_spectrum.png")
    plt.close(fig)

    metrics = pd.read_csv(results_dir / "per_class_metrics.csv")
    test = metrics.loc[metrics.split.eq("test")]
    fig, ax = plt.subplots(figsize=(8, 4))
    positions = np.arange(len(CLASSES))
    for offset, (model, group) in zip((-0.18, 0.18), test.groupby("model", sort=False)):
        by_class = group.set_index("class").loc[list(CLASSES)]
        ax.bar(positions + offset, by_class.pr_auc, width=0.35, label=model)
    ax.set_xticks(positions, CLASSES)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Test PR-AUC")
    ax.set_title("Held-out per-class precision–recall performance")
    ax.legend()
    fig.tight_layout()
    fig.savefig(results_dir / "model_comparison.png")
    plt.close(fig)

    history = pd.read_csv(results_dir / "training_history.csv")
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(history.epoch, history.val_macro_pr_auc, marker="o", color="#257985")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation macro PR-AUC")
    ax.set_title("CNN training history")
    ax.set_xticks(history.epoch)
    fig.tight_layout()
    fig.savefig(results_dir / "training_history.png")
    plt.close(fig)
