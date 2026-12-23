import json
import re
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .config import (
    DRAIN_MASKING_RULES,
    SPLITS_DIR,
    WINDOWS_DIR,
    PARSED_DIR,
)
from .parser_drain import build_miner


def mask_content(content):
    masked = "" if content is None else str(content)
    for pattern, mask in DRAIN_MASKING_RULES:
        masked = re.sub(pattern, f"<{mask}>", masked)
    return masked


def utc(timestamp):
    return datetime.fromtimestamp(int(timestamp), tz=timezone.utc).isoformat()


def train_token_vocabulary():
    frame = pd.read_parquet(
        SPLITS_DIR / "train_raw.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "content"],
    )
    vocab = set()
    for content in frame["content"].tolist():
        vocab.update(mask_content(content).split())
    return vocab


def strata_assignment(split_name, mode, train_vocab):
    split = pd.read_parquet(
        SPLITS_DIR / f"{split_name}_raw.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "timestamp", "content", "is_anomaly"],
    ).sort_values(["chrono_idx"], kind="mergesort")
    ids = pd.read_parquet(
        PARSED_DIR / f"{split_name}_templates.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "template_id"],
    ).set_index("chrono_idx")["template_id"]

    by_idx = split.set_index("chrono_idx")
    windows = pd.read_parquet(
        WINDOWS_DIR / f"{split_name}_windows.parquet",
        engine="pyarrow",
    )

    strata = {"A": [], "B": [], "C": []}
    for row in windows.itertuples(index=False):
        chrono_indices = range(int(row.start_chrono_idx), int(row.end_chrono_idx) + 1)
        if mode == "drain":
            unseen_flags = [
                int(ids.loc[chrono_idx] == -1)
                for chrono_idx in chrono_indices
            ]
        else:
            unseen_flags = []
            for chrono_idx in chrono_indices:
                content = by_idx.loc[chrono_idx, "content"]
                tokens = mask_content(content).split()
                unseen_flags.append(
                    int(any(token not in train_vocab for token in tokens))
                )
        fraction = sum(unseen_flags) / len(unseen_flags)
        if fraction == 0:
            stratum = "A"
        elif fraction <= 0.5:
            stratum = "B"
        else:
            stratum = "C"
        strata[stratum].append(row)

    output = {}
    for stratum, rows in strata.items():
        positive = sum(int(row.window_label) == 1 for row in rows)
        mixed = sum(
            int(row.window_label) == 1
            and sum(row.line_anomaly_mask) / 100 <= 0.5
            for row in rows
        )
        assert mixed <= positive
        anomaly_fraction = [
            sum(row.line_anomaly_mask) / 100
            for row in rows
        ]
        output[stratum] = {
            "windows": len(rows),
            "positive_windows": positive,
            "window_anomaly_ratio": positive / len(rows) if rows else 0.0,
            "anomalous_message_ratio": (
                float(np.mean(anomaly_fraction)) if anomaly_fraction else 0.0
            ),
            "mixed_windows": mixed,
        }
    return output


def largest_test_unseen_clusters():
    split = pd.read_parquet(
        SPLITS_DIR / "test_raw.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "timestamp", "content", "is_anomaly"],
    )
    ids = pd.read_parquet(
        PARSED_DIR / "test_templates.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "template_id"],
    ).set_index("chrono_idx")["template_id"]
    unseen = split.join(ids, on="chrono_idx")
    unseen = unseen[unseen["template_id"] == -1]

    miner = build_miner(0.5)
    cluster_rows = {}
    cluster_anomalous = Counter()
    for row in unseen.itertuples(index=False):
        content = "" if row.content is None else str(row.content)
        if content == "":
            continue
        result = miner.add_log_message(content)
        cluster_id = int(result["cluster_id"])
        cluster_rows.setdefault(cluster_id, []).append(row)
        cluster_anomalous[cluster_id] += int(row.is_anomaly)

    clusters = []
    for cluster in miner.drain.clusters:
        cluster_id = int(cluster.cluster_id)
        rows = cluster_rows.get(cluster_id, [])
        if not rows:
            continue
        indices = [int(row.chrono_idx) for row in rows]
        count = len(rows)
        anomalous = cluster_anomalous[cluster_id]
        clusters.append({
            "template": cluster.get_template(),
            "count": count,
            "anomalous_count": anomalous,
            "first_chrono_idx": min(indices),
            "last_chrono_idx": max(indices),
        })
    clusters.sort(key=lambda item: item["count"], reverse=True)
    return clusters[:15]


def tokenize_type(token):
    if re.match(r"^(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?$", token):
        return "IP/host"
    if re.match(r"^[Rr]\d+-[A-Z].*", token):
        return "node id"
    if "/" in token:
        return "path"
    if re.match(r"^[+-]?(?:0x)?[0-9A-Fa-f]+$", token):
        return "number-like"
    if re.match(r"^[A-Za-z][A-Za-z0-9._-]*$", token) and token.lower() in {
        "root", "nobody", "rfisher", "bgl", "ciod"
    }:
        return "username"
    return "other"


def val_bin_unseen_tokens(bin_number):
    split = pd.read_parquet(
        SPLITS_DIR / "val_raw.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "content"],
    ).sort_values(["chrono_idx"], kind="mergesort")
    start = (bin_number - 1) * len(split) // 10
    end = bin_number * len(split) // 10
    chunk = split.iloc[start:end]
    train_vocab = train_token_vocabulary()
    counts = Counter()
    for content in chunk["content"].tolist():
        tokens = mask_content(content).split()
        counts.update(token for token in tokens if token not in train_vocab)
    top = counts.most_common(30)
    type_counts = Counter(tokenize_type(token) for token, count in top for _ in range(count))
    total = sum(counts.values())
    shares = {
        type_name: type_counts[type_name] / total if total else 0.0
        for type_name in ("IP/host", "node id", "path", "number-like", "username", "other")
    }
    return [
        {"token": token, "count": count, "type": tokenize_type(token)}
        for token, count in top
    ], shares


def segment_table():
    report = {}
    for split_name in ("val", "test"):
        split = pd.read_parquet(
            SPLITS_DIR / f"{split_name}_raw.parquet",
            engine="pyarrow",
            columns=["chrono_idx", "timestamp", "content", "is_anomaly"],
        ).sort_values(["chrono_idx"], kind="mergesort")
        ids = pd.read_parquet(
            PARSED_DIR / f"{split_name}_templates.parquet",
            engine="pyarrow",
            columns=["chrono_idx", "template_id"],
        ).set_index("chrono_idx")["template_id"]
        windows = pd.read_parquet(
            WINDOWS_DIR / f"{split_name}_windows.parquet",
            engine="pyarrow",
        )

        bins = []
        for bin_index in range(10):
            start = bin_index * len(split) // 10
            end = (bin_index + 1) * len(split) // 10
            chunk = split.iloc[start:end]
            chrono_start = int(chunk["chrono_idx"].iloc[0])
            chrono_end = int(chunk["chrono_idx"].iloc[-1])
            unseen_count = sum(ids.loc[chrono_idx] == -1 for chrono_idx in chunk["chrono_idx"])
            drain_utr = unseen_count / len(chunk)

            bin_windows = windows[
                (windows["start_chrono_idx"] >= chrono_start)
                & (windows["end_chrono_idx"] <= chrono_end)
            ]
            positive_share = (
                float(bin_windows["window_label"].mean())
                if len(bin_windows) else 0.0
            )
            anomaly_ratio = float(chunk["is_anomaly"].mean())
            empty_ratio = float(
                (chunk["content"].fillna("").astype(str).str.len() == 0).mean()
            )
            bins.append({
                "bin": bin_index + 1,
                "utc_start": utc(chunk["timestamp"].min()),
                "utc_end": utc(chunk["timestamp"].max()),
                "rows": len(chunk),
                "drain_utr": float(drain_utr),
                "window_positive_share": positive_share,
                "anomalous_message_ratio": anomaly_ratio,
                "empty_message_share": empty_ratio,
            })
        report[split_name] = bins
    return report


def main():
    train_vocab = train_token_vocabulary()
    report = {
        "exploratory": True,
        "strata": {},
    }
    for mode in ("drain", "token"):
        report["strata"][mode] = {}
        for split_name in ("train", "val", "test"):
            report["strata"][mode][split_name] = strata_assignment(
                split_name,
                mode,
                train_vocab,
            )
            for stratum, values in report["strata"][mode][split_name].items():
                assert values["mixed_windows"] <= values["positive_windows"]

    report["test_15_largest_unseen_clusters"] = largest_test_unseen_clusters()

    report["val_bin_unseen_tokens"] = {}
    for bin_number in (1, 4):
        top, shares = val_bin_unseen_tokens(bin_number)
        report["val_bin_unseen_tokens"][str(bin_number)] = {
            "top_30": top,
            "type_shares": shares,
        }

    report["segments"] = segment_table()

    output = SPLITS_DIR.parent / "phase2c_fixes.json"
    with open(output, "w", encoding="utf-8") as destination:
        json.dump(
            report,
            destination,
            indent=2,
            default=lambda value: value.item() if hasattr(value, "item") else str(value),
        )
    print(json.dumps(
        report,
        indent=2,
        default=lambda value: value.item() if hasattr(value, "item") else str(value),
    ))
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
