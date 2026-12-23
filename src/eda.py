from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import EDA_FIGURE, TRAIN_RATIO, VAL_RATIO


def save_eda_figure(df, splits, window_frames):
    EDA_FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=150)

    chronological = df.sort_values(["timestamp", "raw_line_id"], kind="mergesort")
    bin_count = 100
    bins = np.array_split(chronological["is_anomaly"].to_numpy(), bin_count)
    anomaly_by_bin = [float(np.mean(bin)) if len(bin) else 0.0 for bin in bins]
    axes[0, 0].plot(np.arange(1, 101), anomaly_by_bin, marker=".", markersize=2)
    axes[0, 0].axvline(TRAIN_RATIO * 100, color="red", linestyle="--", label="70%")
    axes[0, 0].axvline((TRAIN_RATIO + VAL_RATIO) * 100, color="orange", linestyle="--", label="80%")
    axes[0, 0].set(title="Anomaly rate by chronological percentile bin", xlabel="Percentile bin", ylabel="Message anomaly ratio")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.25)

    names = ["train", "val", "test"]
    message_ratios = [float(splits[name]["is_anomaly"].mean()) for name in names]
    window_ratios = [
        float(window_frames[name]["window_label"].mean()) if len(window_frames[name]) else 0.0
        for name in names
    ]
    x = np.arange(len(names))
    width = 0.35
    axes[0, 1].bar(x - width / 2, message_ratios, width, label="Message")
    axes[0, 1].bar(x + width / 2, window_ratios, width, label="Window")
    axes[0, 1].set(title="Message vs window anomaly ratio", xlabel="Split", ylabel="Anomaly ratio", xticks=x)
    axes[0, 1].set_xticklabels(names)
    axes[0, 1].legend()

    alert_counts = Counter(
        df.loc[df["is_anomaly"] == 1, "label"].astype(str).tolist()
    )
    top = alert_counts.most_common(10)
    labels = [item[0] for item in top]
    counts = [item[1] for item in top]
    axes[1, 0].barh(labels[::-1], counts[::-1])
    axes[1, 0].set_xscale("log")
    axes[1, 0].set(title="Top 10 alert labels", xlabel="Count (log scale)", ylabel="Alert label")
    axes[1, 0].grid(axis="x", alpha=0.25)

    for name in names:
        positive = window_frames[name].loc[
            window_frames[name]["window_label"] == 1,
            "anomalous_event_count",
        ]
        if len(positive):
            axes[1, 1].hist(positive, bins=range(1, 102), alpha=0.45, label=name)
    axes[1, 1].set(title="Anomalous messages in positive windows", xlabel="Anomalous messages", ylabel="Positive window count")
    axes[1, 1].legend()

    fig.tight_layout()
    fig.savefig(EDA_FIGURE, dpi=150)
    plt.close(fig)
    return EDA_FIGURE
