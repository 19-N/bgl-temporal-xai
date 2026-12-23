import json
import time
from importlib.metadata import version

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
drain3_version = version("drain3")

from .config import (
    DRAIN_DEPTH,
    DRAIN_SIM_TH,
    DRAIN_MAX_CHILDREN,
    DRAIN_FULL_SEARCH_STRATEGY,
    DRAIN_MASKING_RULES,
    SPLITS_DIR,
    WINDOWS_DIR,
    PARSED_DIR,
    PHASE2_METADATA,
    FIGURES_DIR,
    METADATA_FILE,
)
from .parser_drain import build_miner, train_miner, parse_frozen_split


def contiguous_runs(mask):
    runs = 0
    in_run = False
    for value in mask:
        if int(value) == 1 and not in_run:
            runs += 1
            in_run = True
        elif int(value) == 0:
            in_run = False
    return runs


def utr_events(frame, template_ids):
    total = len(frame)
    unseen_mask = frame["chrono_idx"].map(template_ids).eq(-1)
    included = int(unseen_mask.sum())
    excluded = frame[frame["chrono_idx"].map(template_ids).ne(-2)]
    excluded_unseen = int(excluded["chrono_idx"].map(template_ids).eq(-1).sum())
    return {
        "all_events": total,
        "unseen_events_including_empty": included,
        "utr_events_including_empty": float(included / total) if total else 0.0,
        "unseen_events_excluding_empty": excluded_unseen,
        "utr_events_excluding_empty": float(excluded_unseen / len(excluded)) if len(excluded) else 0.0,
    }


def unique_utr_estimate(frame, template_ids, empty_seen):
    unmatched_contents = []
    seen_template_ids = set()
    for row in frame.itertuples(index=False):
        template_id = template_ids[int(row.chrono_idx)]
        content = "" if row.content is None else str(row.content)
        if template_id == -1:
            unmatched_contents.append(content)
        elif template_id >= 0:
            seen_template_ids.add(template_id)
        elif template_id == -2 and empty_seen:
            seen_template_ids.add(-2)

    separate = build_miner(DRAIN_SIM_TH)
    distinct_unseen = set()
    for content in unmatched_contents:
        if content != "":
            result = separate.add_log_message(content)
            distinct_unseen.add(int(result["cluster_id"]))

    denominator = len(seen_template_ids) + len(distinct_unseen)
    return {
        "utr_unique_estimate": len(distinct_unseen) / denominator if denominator else 0.0,
        "distinct_seen_templates_in_split": len(seen_template_ids),
        "distinct_unseen_estimate": len(distinct_unseen),
    }


def ten_bins(frame, template_ids):
    ordered = frame.sort_values(["chrono_idx"], kind="mergesort")
    values = []
    for bin_index in range(10):
        start = bin_index * len(ordered) // 10
        end = (bin_index + 1) * len(ordered) // 10
        chunk = ordered.iloc[start:end]
        unseen = sum(
            template_ids[int(row.chrono_idx)] == -1
            for row in chunk.itertuples(index=False)
        )
        values.append({
            "bin": bin_index + 1,
            "rows": len(chunk),
            "unseen_events": int(unseen),
            "utr_events": float(unseen / len(chunk)) if len(chunk) else 0.0,
        })
    return values


def train_discovery(train_frame, train_template_ids):
    ordered = train_frame.sort_values(["chrono_idx"], kind="mergesort")
    seen = set()
    points = []
    for bin_index in range(100):
        start = bin_index * len(ordered) // 100
        end = (bin_index + 1) * len(ordered) // 100
        chunk = ordered.iloc[start:end]
        for row in chunk.itertuples(index=False):
            template_id = train_template_ids[int(row.chrono_idx)]
            if template_id >= 0:
                seen.add(template_id)
        points.append({"percent_bin": bin_index + 1, "distinct_templates": len(seen)})
    return points


def window_unseen_rates(split_name, template_ids):
    frame = pd.read_parquet(
        WINDOWS_DIR / f"{split_name}_windows.parquet",
        engine="pyarrow",
    )
    mixed = pd.read_parquet(
        WINDOWS_DIR / f"mixed_window_ids_{split_name}.parquet",
        engine="pyarrow",
        columns=["window_id"],
    )
    mixed_ids = set(mixed["window_id"].tolist())

    def share(subset):
        if len(subset) == 0:
            return 0.0
        count = 0
        for row in subset.itertuples(index=False):
            if any(
                template_ids.get(chrono_idx) == -1
                for chrono_idx in range(int(row.start_chrono_idx), int(row.end_chrono_idx) + 1)
            ):
                count += 1
        return float(count / len(subset))

    return {
        "all_windows": share(frame),
        "positive_windows": share(frame[frame["window_label"] == 1]),
        "mixed_windows": share(frame[frame["window_id"].isin(mixed_ids)]),
    }


def anomaly_novelty(frame, template_ids):
    unseen_anomalous = unseen_normal = anomalous = normal = anomalous_seen = 0
    for row in frame.itertuples(index=False):
        template_id = template_ids[int(row.chrono_idx)]
        if int(row.is_anomaly) == 1:
            anomalous += 1
            if template_id == -1:
                unseen_anomalous += 1
            elif template_id >= 0:
                anomalous_seen += 1
        else:
            normal += 1
            if template_id == -1:
                unseen_normal += 1
    return {
        "p_unseen_given_anomalous": unseen_anomalous / anomalous if anomalous else 0.0,
        "p_unseen_given_normal": unseen_normal / normal if normal else 0.0,
        "share_anomalous_template_seen_in_train": anomalous_seen / anomalous if anomalous else 0.0,
    }


def purity_and_lookup(train_frame, train_template_ids, val_frame, val_template_ids, test_frame, test_template_ids):
    template_labels = {}
    for row in train_frame.itertuples(index=False):
        template_id = train_template_ids[int(row.chrono_idx)]
        if template_id >= 0:
            template_labels.setdefault(template_id, [0, 0])
            template_labels[template_id][int(row.is_anomaly)] += 1

    mixed_count = 0
    pure_message_count = 0
    majority = {}
    for template_id, counts in template_labels.items():
        if counts[0] > 0 and counts[1] > 0:
            mixed_count += 1
        else:
            pure_message_count += sum(counts)
        majority[template_id] = 1 if counts[1] >= counts[0] else 0

    train_template_messages = sum(counts[0] + counts[1] for counts in template_labels.values())
    train_purity = {
        "number_templates": len(template_labels),
        "number_mixed_templates": mixed_count,
        "share_train_messages_in_pure_templates": (
            pure_message_count / train_template_messages if train_template_messages else 0.0
        ),
    }

    lookup = {}
    for split_name, frame, ids in (
        ("val", val_frame, val_template_ids),
        ("test", test_frame, test_template_ids),
    ):
        tp = fp = fn = tn = 0
        for row in frame.itertuples(index=False):
            actual = int(row.is_anomaly)
            template_id = ids[int(row.chrono_idx)]
            predicted = 0 if template_id < 0 else majority.get(template_id, 0)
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
        lookup[split_name] = {"precision": precision, "recall": recall, "f1": f1}
    return train_purity, lookup


def sensitivity(threshold):
    started = time.time()
    miner = build_miner(threshold)
    train = pd.read_parquet(
        SPLITS_DIR / "train_raw.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "content", "is_anomaly"],
    ).sort_values(["chrono_idx"], kind="mergesort")
    _, _, _, empty_seen = train_miner(miner, train)

    result = {
        "threshold": threshold,
        "n_templates": len(miner.drain.clusters),
        "runtime_seconds": 0.0,
    }
    for split_name in ("val", "test"):
        frame = pd.read_parquet(
            SPLITS_DIR / f"{split_name}_raw.parquet",
            engine="pyarrow",
            columns=["chrono_idx", "content", "is_anomaly"],
        ).sort_values(["chrono_idx"], kind="mergesort")
        ids, _, _ = parse_frozen_split(miner, split_name, frame, empty_seen)
        result[split_name] = utr_events(frame, ids)
    result["runtime_seconds"] = time.time() - started
    return result


def mixed_runs(split_name):
    frame = pd.read_parquet(
        WINDOWS_DIR / f"{split_name}_windows.parquet",
        engine="pyarrow",
    )
    mixed_ids = pd.read_parquet(
        WINDOWS_DIR / f"mixed_window_ids_{split_name}.parquet",
        engine="pyarrow",
        columns=["window_id"],
    )
    mixed = frame[frame["window_id"].isin(set(mixed_ids["window_id"].tolist()))]
    run_counts = [
        contiguous_runs(row.line_anomaly_mask)
        for row in mixed.itertuples(index=False)
    ]
    return {
        "count": len(mixed),
        "mean_anomalous_runs": float(np.mean(run_counts)) if run_counts else 0.0,
        "median_anomalous_runs": float(np.median(run_counts)) if run_counts else 0.0,
        "p90_anomalous_runs": float(np.percentile(run_counts, 90)) if run_counts else 0.0,
        "share_exactly_one_run": (
            float(np.mean(np.asarray(run_counts) == 1)) if run_counts else 0.0
        ),
    }


def run_utr(
    miner,
    frames,
    templates,
    empty_seen,
    n_templates,
    rematch_rate,
    elapsed_fit,
    train_template_ids,
    val_template_ids,
    test_template_ids,
):
    ids_by_split = {
        "train": train_template_ids,
        "val": val_template_ids,
        "test": test_template_ids,
    }
    report = {}
    for split_name in ("train", "val", "test"):
        frame = frames[split_name]
        report[split_name] = utr_events(frame, ids_by_split[split_name])
        report[split_name]["utr_unique"] = unique_utr_estimate(
            frame,
            ids_by_split[split_name],
            empty_seen,
        )
        report[split_name]["utr_events_by_time_bin"] = (
            ten_bins(frame, ids_by_split[split_name])
            if split_name != "train"
            else None
        )
        report[split_name]["anomaly_novelty"] = anomaly_novelty(
            frame,
            ids_by_split[split_name],
        )
        report[split_name]["window_unseen_rates"] = window_unseen_rates(
            split_name,
            ids_by_split[split_name],
        )

    report["train"]["discovery_curve"] = train_discovery(
        frames["train"],
        train_template_ids,
    )
    train_purity, lookup = purity_and_lookup(
        frames["train"],
        train_template_ids,
        frames["val"],
        val_template_ids,
        frames["test"],
        test_template_ids,
    )

    sensitivity_report = {}
    for threshold in (0.4, 0.5, 0.6):
        sensitivity_report[str(threshold)] = (
            {
                "threshold": threshold,
                "n_templates": n_templates,
                "val": {
                    "utr_events_including_empty": report["val"]["utr_events_including_empty"],
                    "utr_events_excluding_empty": report["val"]["utr_events_excluding_empty"],
                },
                "test": {
                    "utr_events_including_empty": report["test"]["utr_events_including_empty"],
                    "utr_events_excluding_empty": report["test"]["utr_events_excluding_empty"],
                },
            }
            if threshold == 0.5
            else sensitivity(threshold)
        )
    PARSED_DIR.mkdir(parents=True, exist_ok=True)
    with open(PARSED_DIR / "utr_sensitivity.json", "w", encoding="utf-8") as destination:
        json.dump(sensitivity_report, destination, indent=2)

    mixed_runs_report = {
        split_name: mixed_runs(split_name)
        for split_name in ("train", "val", "test")
    }
    with open(PARSED_DIR / "mixed_window_runs.json", "w", encoding="utf-8") as destination:
        json.dump(mixed_runs_report, destination, indent=2)

    phase2 = {
        "phase": 2,
        "parser_fitted": True,
        "model_trained": False,
        "drain3_version": drain3_version,
        "drain_config": {
            "depth": DRAIN_DEPTH,
            "sim_th": DRAIN_SIM_TH,
            "max_children": DRAIN_MAX_CHILDREN,
            "match_strategy": DRAIN_FULL_SEARCH_STRATEGY,
            "masking_rules": [
                {"regex": pattern, "mask": mask}
                for pattern, mask in DRAIN_MASKING_RULES
            ],
        },
        "n_templates": n_templates,
        "train_rematch_rate": rematch_rate,
        "train_fit_runtime_seconds": elapsed_fit,
        "empty_seen_in_train": empty_seen,
        "utr": report,
        "template_purity": train_purity,
        "descriptive_template_lookup_val_test": lookup,
        "sensitivity": sensitivity_report,
        "mixed_window_runs": mixed_runs_report,
    }
    with open(PHASE2_METADATA, "w", encoding="utf-8") as destination:
        json.dump(phase2, destination, indent=2)

    discovery = report["train"]["discovery_curve"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=150)
    axes[0].plot(
        [point["percent_bin"] for point in discovery],
        [point["distinct_templates"] for point in discovery],
    )
    axes[0].set_xlabel("1% chronological bin")
    axes[0].set_ylabel("Distinct templates")
    axes[0].set_title("TRAIN discovery curve")

    x = np.arange(10)
    for offset, split_name in enumerate(("val", "test")):
        values = [
            point["utr_events"]
            for point in report[split_name]["utr_events_by_time_bin"]
        ]
        axes[1].bar(x + (offset - 0.5) * 0.38, values, 0.38, label=split_name)
    axes[1].set_xlabel("Chronological bin")
    axes[1].set_ylabel("UTR events")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([str(i + 1) for i in range(10)])
    axes[1].legend()
    axes[1].set_title("UTR_events by time bin")

    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "phase2_utr.png", dpi=150)
    plt.close(fig)

    print(json.dumps({
        "n_templates": n_templates,
        "train_rematch_rate": rematch_rate,
        "utr": report,
        "template_purity": train_purity,
        "descriptive_template_lookup": lookup,
        "mixed_window_runs": mixed_runs_report,
    }, indent=2))
    print(f"Saved: {PHASE2_METADATA}")
    print(f"Saved: {FIGURES_DIR / 'phase2_utr.png'}")
    return phase2
