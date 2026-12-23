import json
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import (
    SPLITS_DIR,
    WINDOWS_DIR,
    PARSED_DIR,
    FIGURES_DIR,
)
from .phase2b_diagnostics import mask_content, masked_tokens, utc_date
from .parser_drain import build_miner


def read_unseen_subset(split_name, bin_numbers):
    split = pd.read_parquet(
        SPLITS_DIR / f"{split_name}_raw.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "timestamp", "content", "is_anomaly", "component", "level"],
    ).sort_values(["chrono_idx"], kind="mergesort")
    template_ids = pd.read_parquet(
        PARSED_DIR / f"{split_name}_templates.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "template_id"],
    ).set_index("chrono_idx")["template_id"]
    merged = split.join(template_ids, on="chrono_idx")

    bin_info = []
    chunks = []
    for bin_index in range(10):
        start = bin_index * len(merged) // 10
        end = (bin_index + 1) * len(merged) // 10
        chunk = merged.iloc[start:end]
        if bin_index + 1 in bin_numbers:
            first_ts = int(chunk["timestamp"].min())
            last_ts = int(chunk["timestamp"].max())
            bin_info.append({
                "bin": bin_index + 1,
                "utc_start": utc_date(first_ts),
                "utc_end": utc_date(last_ts),
            })
            chunks.append(chunk)
    subset = pd.concat(chunks, ignore_index=True)
    unseen = subset[subset["template_id"] == -1].copy()
    return subset, unseen, bin_info


def cluster_unseen(unseen):
    miner = build_miner(0.5)
    cluster_rows = {}
    cluster_examples = {}
    cluster_anomalous = Counter()

    for row in unseen.itertuples(index=False):
        content = "" if row.content is None else str(row.content)
        if content == "":
            continue
        result = miner.add_log_message(content)
        cluster_id = int(result["cluster_id"])
        cluster_rows.setdefault(cluster_id, []).append(row)
        cluster_anomalous[cluster_id] += int(row.is_anomaly)
        cluster_examples.setdefault(cluster_id, [])
        if len(cluster_examples[cluster_id]) < 3:
            cluster_examples[cluster_id].append(repr(content))

    clusters = []
    for cluster in miner.drain.clusters:
        cluster_id = int(cluster.cluster_id)
        rows = cluster_rows.get(cluster_id, [])
        if not rows:
            continue
        timestamps = [int(row.timestamp) for row in rows]
        components = Counter(str(row.component) for row in rows)
        levels = Counter(str(row.level) for row in rows)
        count = len(rows)
        anomalous = cluster_anomalous[cluster_id]
        clusters.append({
            "template_id": cluster_id,
            "template": cluster.get_template(),
            "count": count,
            "anomalous_count": anomalous,
            "share_anomalous": anomalous / count,
            "first_timestamp": utc_date(min(timestamps)),
            "last_timestamp": utc_date(max(timestamps)),
            "top_components": [
                {"value": value, "count": component_count}
                for value, component_count in components.most_common(3)
            ],
            "top_levels": [
                {"value": value, "count": level_count}
                for value, level_count in levels.most_common(3)
            ],
            "raw_examples": cluster_examples[cluster_id],
        })
    return sorted(clusters, key=lambda item: item["count"], reverse=True)[:15]


def breakdown_seen_unseen(split_name):
    frame = pd.read_parquet(
        SPLITS_DIR / f"{split_name}_raw.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "component", "level"],
    )
    templates = pd.read_parquet(
        PARSED_DIR / f"{split_name}_templates.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "template_id"],
    )
    merged = frame.join(templates.set_index("chrono_idx"), on="chrono_idx")
    result = {}
    for status, subset in (
        ("unseen", merged[merged["template_id"] == -1]),
        ("seen", merged[merged["template_id"] != -1]),
    ):
        component_counts = Counter(str(value) for value in subset["component"].tolist())
        level_counts = Counter(str(value) for value in subset["level"].tolist())
        result[status] = {
            "component": [
                {"value": value, "count": count}
                for value, count in component_counts.most_common(10)
            ],
            "level": [
                {"value": value, "count": count}
                for value, count in level_counts.most_common(10)
            ],
        }
    return result


def nearest_template_overlap(unseen):
    with open(PARSED_DIR / "templates.json", "r", encoding="utf-8") as source:
        templates = json.load(source)
    train_template_tokens = [
        (item["template_id"], set(str(item["template"]).split()))
        for item in templates
    ]

    overlaps = []
    cache = {}
    for row in unseen.itertuples(index=False):
        content = "" if row.content is None else str(row.content)
        masked = mask_content(content)
        if masked in cache:
            overlap = cache[masked]
        else:
            tokens = set(masked.split())
            best = 0.0
            for _, template_tokens in train_template_tokens:
                union = tokens | template_tokens
                score = len(tokens & template_tokens) / len(union) if union else 0.0
                best = max(best, score)
            overlap = best
            cache[masked] = overlap
        overlaps.append(overlap)

    variants = sum(value >= 0.5 for value in overlaps)
    return {
        "messages_with_nearest_train_template": len(overlaps),
        "mean_token_overlap_jaccard": float(np.mean(overlaps)) if overlaps else 0.0,
        "median_token_overlap_jaccard": float(np.median(overlaps)) if overlaps else 0.0,
        "share_nearest_overlap_ge_0_5_variant_heuristic": (
            variants / len(overlaps) if overlaps else 0.0
        ),
        "interpretation": (
            "mostly variants" if overlaps and variants / len(overlaps) >= 0.5
            else "mostly new message types"
        ),
    }


def strata_assignment():
    train = pd.read_parquet(
        SPLITS_DIR / "train_raw.parquet",
        engine="pyarrow",
        columns=["content"],
    )
    train_vocab = set()
    for row in train.itertuples(index=False):
        train_vocab.update(masked_tokens(row.content))

    train_template_map = {}
    train_frame = pd.read_parquet(
        SPLITS_DIR / "train_raw.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "is_anomaly"],
    )
    train_template_ids = pd.read_parquet(
        PARSED_DIR / "train_templates.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "template_id"],
    ).set_index("chrono_idx")["template_id"]
    train_merged = train_frame.join(train_template_ids, on="chrono_idx")
    template_labels = {}
    for row in train_merged.itertuples(index=False):
        template_id = int(row.template_id)
        if template_id >= 0:
            template_labels.setdefault(template_id, [0, 0])
            template_labels[template_id][int(row.is_anomaly)] += 1
    train_majority = {
        template_id: 1 if counts[1] >= counts[0] else 0
        for template_id, counts in template_labels.items()
    }

    report = {}
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    stratum_names = ("A", "B", "C")
    for split_name in ("train", "val", "test"):
        split = pd.read_parquet(
            SPLITS_DIR / f"{split_name}_raw.parquet",
            engine="pyarrow",
            columns=["chrono_idx", "timestamp", "content", "is_anomaly"],
        ).sort_values(["chrono_idx"], kind="mergesort")
        split_by_idx = split.set_index("chrono_idx")
        chrono_novelty = {}
        for row in split.itertuples(index=False):
            tokens = masked_tokens(row.content)
            chrono_novelty[int(row.chrono_idx)] = int(
                any(token not in train_vocab for token in tokens)
            )

        template_ids = pd.read_parquet(
            PARSED_DIR / f"{split_name}_templates.parquet",
            engine="pyarrow",
            columns=["chrono_idx", "template_id"],
        ).set_index("chrono_idx")["template_id"]

        windows = pd.read_parquet(
            WINDOWS_DIR / f"{split_name}_windows.parquet",
            engine="pyarrow",
        )
        split_report = {}
        strata_windows = {}
        for stratum in stratum_names:
            strata_windows[stratum] = []

        for row in windows.itertuples(index=False):
            values = [
                chrono_novelty.get(chrono_idx, 0)
                for chrono_idx in range(int(row.start_chrono_idx), int(row.end_chrono_idx) + 1)
            ]
            fraction = sum(values) / len(values) if values else 0.0
            if fraction == 0:
                stratum = "A"
            elif fraction <= 0.5:
                stratum = "B"
            else:
                stratum = "C"
            strata_windows[stratum].append(row)

        for stratum in stratum_names:
            rows = strata_windows[stratum]
            if rows:
                positive = sum(int(row.window_label) == 1 for row in rows)
                anomaly_fraction = []
                mixed = 0
                tp = fp = fn = tn = 0
                for window in rows:
                    mask = list(window.line_anomaly_mask)
                    anomaly_fraction.append(sum(mask) / len(mask))
                    mixed += sum(mask) / len(mask) <= 0.5

                    for chrono_idx in range(int(window.start_chrono_idx), int(window.end_chrono_idx) + 1):
                        actual = int(split_by_idx.loc[chrono_idx, "is_anomaly"])
                        template_id = int(template_ids.loc[chrono_idx])
                        predicted = 0 if template_id < 0 else train_majority.get(template_id, 0)
                        if predicted == 1 and actual == 1:
                            tp += 1
                        elif predicted == 1:
                            fp += 1
                        elif actual == 1:
                            fn += 1
                        else:
                            tn += 1

                precision = tp / (tp + fp) if tp + fp else 0.0
                recall = tp / (tp + fn) if tp + fn else 0.0
                f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            else:
                positive = 0
                anomaly_fraction = []
                mixed = 0
                precision = recall = f1 = 0.0

            split_report[stratum] = {
                "windows": len(rows),
                "positive_windows": positive,
                "window_anomaly_ratio": positive / len(rows) if rows else 0.0,
                "anomalous_message_ratio": (
                    float(np.mean(anomaly_fraction)) if anomaly_fraction else 0.0
                ),
                "mixed_windows": mixed,
                "descriptive_lookup": {
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                },
            }
        report[split_name] = split_report

    return report


def main():
    print("===== PHASE 2B EXPLORATORY =====")
    val_subset, val_unseen, val_bins = read_unseen_subset("val", {7})
    test_subset, test_unseen, test_bins = read_unseen_subset("test", {5, 6, 7, 8, 9})

    print("UTC bin boundaries:")
    print("val", json.dumps(val_bins, indent=2))
    print("test", json.dumps(test_bins, indent=2))

    val_clusters = cluster_unseen(val_unseen)
    test_clusters = cluster_unseen(test_unseen)
    test_breakdown = breakdown_seen_unseen("test")
    val_overlap = nearest_template_overlap(val_unseen)
    test_overlap = nearest_template_overlap(test_unseen)
    stratification = strata_assignment()

    report = {
        "exploratory": True,
        "val_bin_boundaries": val_bins,
        "test_bin_boundaries": test_bins,
        "val_unseen_clusters": val_clusters,
        "test_unseen_clusters": test_clusters,
        "test_seen_unseen_breakdown": test_breakdown,
        "unseen_token_overlap": {
            "val": val_overlap,
            "test": test_overlap,
        },
        "window_stratification": stratification,
    }

    output = SPLITS_DIR.parent / "phase2b_exploratory.json"
    with open(output, "w", encoding="utf-8") as destination:
        json.dump(report, destination, indent=2, default=lambda value: value.item() if hasattr(value, "item") else str(value))
    print(json.dumps(report, indent=2, default=lambda value: value.item() if hasattr(value, "item") else str(value)))
    print(f"Saved: {output}")

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    split_names = ("train", "val", "test")
    strata = ("A", "B", "C")
    x = np.arange(len(split_names))
    width = 0.25
    for offset, stratum in enumerate(strata):
        values = [
            stratification[split_name][stratum]["windows"]
            for split_name in split_names
        ]
        ax.bar(x + (offset - 1) * width, values, width, label=stratum)
    ax.set_xlabel("Split")
    ax.set_ylabel("Window count")
    ax.set_xticks(x)
    ax.set_xticklabels(split_names)
    ax.legend()
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "phase2b_stratification.png", dpi=150)
    plt.close(fig)
    print(f"Saved: {FIGURES_DIR / 'phase2b_stratification.png'}")


if __name__ == "__main__":
    main()
