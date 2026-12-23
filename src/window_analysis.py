import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import ROOT, SPLITS_DIR, WINDOWS_DIR, PROCESSED_DIR, FIGURES_DIR


WINDOW_SIZES = (20, 50, 100)
OUTPUT_JSON = PROCESSED_DIR / "window_density_analysis.json"
OUTPUT_FIGURE = FIGURES_DIR / "window_density.png"


def combinations(n, k):
    if n < k:
        return 0
    return math.comb(n, k)


def analyze_split(frame, window_size, split_name):
    dropped = len(frame) % window_size
    usable = len(frame) - dropped
    rows = []

    for start in range(0, usable, window_size):
        chunk = frame.iloc[start:start + window_size]
        anomalous_count = int(chunk["is_anomaly"].sum())
        if anomalous_count > 0:
            rows.append(anomalous_count)

    positive_counts = np.asarray(rows, dtype="float64")
    fractions = positive_counts / window_size
    positive_windows = len(rows)
    total_windows = usable // window_size

    hr1 = float(fractions.mean()) if positive_windows else 0.0
    hr3_values = []
    for anomalous_count in rows:
        if anomalous_count > window_size - 3:
            hr3 = 1.0
        else:
            hr3 = 1.0 - combinations(window_size - anomalous_count, 3) / combinations(window_size, 3)
        hr3_values.append(float(hr3))

    return {
        "split": split_name,
        "window_size": window_size,
        "total_windows": total_windows,
        "positive_windows": positive_windows,
        "window_anomaly_ratio": positive_windows / total_windows if total_windows else 0.0,
        "mean_anomalous_messages_per_positive_window": (
            float(positive_counts.mean()) if positive_windows else 0.0
        ),
        "mean_anomalous_fraction_per_positive_window": hr1,
        "median_anomalous_fraction_positive_windows": (
            float(np.median(fractions)) if positive_windows else 0.0
        ),
        "p90_anomalous_fraction_positive_windows": (
            float(np.percentile(fractions, 90)) if positive_windows else 0.0
        ),
        "share_positive_windows_fraction_gt_50_percent": (
            float(np.mean(fractions > 0.50)) if positive_windows else 0.0
        ),
        "expected_random_guess_hr1_positive_windows": hr1,
        "expected_random_guess_hr3_positive_windows": (
            float(np.mean(hr3_values)) if hr3_values else 0.0
        ),
        "mixed_windows_below_50_percent": (
            int(np.sum(fractions < 0.50)) if positive_windows else 0
        ),
        "dropped_trailing_messages": dropped,
    }


def random_hr1(fractions):
    return float(np.mean(fractions)) if len(fractions) else 0.0


def random_hr3(anomalous_counts, window_size):
    values = []
    for anomalous_count in anomalous_counts:
        if anomalous_count > window_size - 3:
            hr3 = 1.0
        else:
            hr3 = 1.0 - combinations(window_size - anomalous_count, 3) / combinations(window_size, 3)
        values.append(hr3)
    return float(np.mean(values)) if values else 0.0


def contiguous_runs(mask):
    runs = 0
    in_run = False
    for value in mask:
        if value == 1 and not in_run:
            runs += 1
            in_run = True
        elif value == 0:
            in_run = False
    return runs


def localization_analysis(window_frames, split_name):
    frame = window_frames[split_name]
    positive = frame.loc[frame["window_label"] == 1].copy()
    positive["fraction"] = positive["anomalous_event_count"].astype("float64") / 100.0

    bins = [
        ("(0,0.25]", lambda fraction: 0 < fraction <= 0.25),
        ("(0.25,0.5]", lambda fraction: 0.25 < fraction <= 0.50),
        ("(0.5,0.75]", lambda fraction: 0.50 < fraction <= 0.75),
        ("(0.75,1.0]", lambda fraction: 0.75 < fraction <= 1.0),
    ]
    stratified = []
    for label, predicate in bins:
        subset = positive[positive["fraction"].map(predicate)]
        counts = subset["anomalous_event_count"].to_numpy(dtype="int64")
        fractions = subset["fraction"].to_numpy(dtype="float64")
        stratified.append({
            "bin": label,
            "windows": len(subset),
            "expected_random_hr1": random_hr1(fractions),
            "expected_random_hr3": random_hr3(counts, 100),
        })

    mixed = positive[positive["fraction"] <= 0.50].copy()
    mixed_counts = mixed["anomalous_event_count"].to_numpy(dtype="int64")
    mixed_fractions = mixed["fraction"].to_numpy(dtype="float64")

    run_counts = [
        contiguous_runs(mask)
        for mask in mixed["line_anomaly_mask"].tolist()
    ] if "line_anomaly_mask" in mixed.columns else []

    positive_masks = positive["line_anomaly_mask"].tolist()
    positive_run_counts = [contiguous_runs(mask) for mask in positive_masks]

    return {
        "split": split_name,
        "fraction_bins": stratified,
        "mixed_windows": {
            "count": len(mixed),
            "mean_anomalous_count": float(mixed_counts.mean()) if len(mixed) else 0.0,
            "expected_random_hr1": random_hr1(mixed_fractions),
            "expected_random_hr3": random_hr3(mixed_counts, 100),
        },
        "runs_positive_windows": {
            "mean": float(np.mean(positive_run_counts)) if positive_run_counts else 0.0,
            "median": float(np.median(positive_run_counts)) if positive_run_counts else 0.0,
            "p90": float(np.percentile(positive_run_counts, 90)) if positive_run_counts else 0.0,
            "share_exactly_one_run": (
                float(np.mean(np.asarray(positive_run_counts) == 1))
                if positive_run_counts else 0.0
            ),
        },
    }, mixed[["window_id"]].copy()


def main():
    splits = {}
    for split_name in ("train", "val", "test"):
        frame = pd.read_parquet(
            SPLITS_DIR / f"{split_name}_raw.parquet",
            engine="pyarrow",
            columns=["chrono_idx", "timestamp", "is_anomaly"],
        )
        splits[split_name] = frame

    results = []
    for window_size in WINDOW_SIZES:
        for split_name in ("train", "val", "test"):
            result = analyze_split(splits[split_name], window_size, split_name)
            results.append(result)

    window_frames = {}
    localization = []
    mixed_ids = {}
    for split_name in ("train", "val", "test"):
        window_frames[split_name] = pd.read_parquet(
            WINDOWS_DIR / f"{split_name}_windows.parquet",
            engine="pyarrow",
        )
        local_result, mixed_frame = localization_analysis(window_frames, split_name)
        localization.append(local_result)
        mixed_ids[split_name] = mixed_frame
        mixed_frame.to_parquet(
            WINDOWS_DIR / f"mixed_window_ids_{split_name}.parquet",
            index=False,
            engine="pyarrow",
        )

    for split_name in ("train", "val", "test"):
        frames = [splits[split_name]]
    train_end = int(splits["train"]["chrono_idx"].max())
    val_start = int(splits["val"]["chrono_idx"].min())
    val_end = int(splits["val"]["chrono_idx"].max())
    test_start = int(splits["test"]["chrono_idx"].min())
    assert train_end < val_start < val_end < test_start

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as destination:
        json.dump({
            "results": results,
            "localization": localization,
        }, destination, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=150)
    ax = axes[0]
    x = np.arange(len(("train", "val", "test")))
    width = 0.22
    for offset, window_size in enumerate(WINDOW_SIZES):
        values = [
            next(
                row["expected_random_guess_hr1_positive_windows"]
                for row in results
                if row["split"] == split_name and row["window_size"] == window_size
            )
            for split_name in ("train", "val", "test")
        ]
        ax.bar(x + (offset - 1) * width, values, width, label=f"W={window_size}")

    ax.set_xlabel("Split")
    ax.set_ylabel("Random-guess HR@1")
    ax.set_xticks(x)
    ax.set_xticklabels(["train", "val", "test"])
    ax.legend()

    mixed_hr1 = [
        next(
            item["mixed_windows"]["expected_random_hr1"]
            for item in localization
            if item["split"] == split_name
        )
        for split_name in ("train", "val", "test")
    ]
    axes[1].bar(["train", "val", "test"], mixed_hr1)
    axes[1].set_xlabel("Split")
    axes[1].set_ylabel("Mixed-window random-guess HR@1")
    axes[1].set_title("W=100 mixed windows")
    fig.tight_layout()
    fig.savefig(OUTPUT_FIGURE, dpi=150)
    plt.close(fig)

    print(json.dumps({"results": results, "localization": localization}, indent=2))
    print(f"Saved: {OUTPUT_JSON}")
    print(f"Saved: {OUTPUT_FIGURE}")


if __name__ == "__main__":
    main()
