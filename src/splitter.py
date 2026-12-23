from datetime import datetime, timezone

import pandas as pd

from .config import TRAIN_RATIO, VAL_RATIO, TEST_RATIO


def utc_iso(timestamp):
    return datetime.fromtimestamp(int(timestamp), tz=timezone.utc).isoformat()


def adjust_cut_forward(df, original_index):
    """Move an original row cut forward to exclude timestamp ties between splits."""
    original_index = int(original_index)
    if original_index <= 0 or original_index >= len(df):
        return original_index, False, None, 0, 0

    left_timestamp = int(df.iloc[original_index - 1]["timestamp"])
    right_timestamp = int(df.iloc[original_index]["timestamp"])
    left_count = int((df.iloc[:original_index]["timestamp"] == right_timestamp).sum())
    right_count = int((df.iloc[original_index:]["timestamp"] == right_timestamp).sum())

    tie_exists = left_count > 0 and right_count > 0
    if left_timestamp != right_timestamp:
        tie_exists = False

    adjusted_index = original_index
    if tie_exists:
        boundary_timestamp = right_timestamp
        while (
            adjusted_index < len(df)
            and int(df.iloc[adjusted_index]["timestamp"]) == boundary_timestamp
        ):
            adjusted_index += 1

    rows_moved = adjusted_index - original_index
    return adjusted_index, tie_exists, right_timestamp, left_count, right_count


def chronological_split(df):
    total = len(df)
    train_original_index = int(total * TRAIN_RATIO)
    val_original_index = int(total * (TRAIN_RATIO + VAL_RATIO))

    train_cutoff_index, train_tie, train_boundary, train_left_count, train_right_count = adjust_cut_forward(
        df, train_original_index
    )
    val_cutoff_index, val_tie, val_boundary, val_left_count, val_right_count = adjust_cut_forward(
        df, val_original_index
    )

    train_df = df.iloc[:train_cutoff_index].copy()
    val_df = df.iloc[train_cutoff_index:val_cutoff_index].copy()
    test_df = df.iloc[val_cutoff_index:].copy()

    splits = {
        "train": train_df,
        "val": val_df,
        "test": test_df,
    }

    assert sum(len(part) for part in splits.values()) == total
    assert train_df["chrono_idx"].is_unique
    assert val_df["chrono_idx"].is_unique
    assert test_df["chrono_idx"].is_unique
    assert set(train_df["chrono_idx"]).isdisjoint(set(val_df["chrono_idx"]))
    assert set(train_df["chrono_idx"]).isdisjoint(set(test_df["chrono_idx"]))
    assert set(val_df["chrono_idx"]).isdisjoint(set(test_df["chrono_idx"]))
    if len(train_df) and len(val_df):
        assert int(train_df["timestamp"].max()) < int(val_df["timestamp"].min())
    if len(val_df) and len(test_df):
        assert int(val_df["timestamp"].max()) < int(test_df["timestamp"].min())

    boundary_ties = {
        "train_val": {
            "boundary_timestamp": train_boundary,
            "rows_left_sharing_timestamp": train_left_count,
            "rows_right_sharing_timestamp": train_right_count,
            "real_tie_exists": train_tie,
        },
        "val_test": {
            "boundary_timestamp": val_boundary,
            "rows_left_sharing_timestamp": val_left_count,
            "rows_right_sharing_timestamp": val_right_count,
            "real_tie_exists": val_tie,
        },
    }

    split_stats = {}
    for split_name, part in splits.items():
        anomalous = int(part["is_anomaly"].sum())
        normal = len(part) - anomalous
        if len(part):
            timestamp_min = int(part["timestamp"].min())
            timestamp_max = int(part["timestamp"].max())
            time_range = {
                "start": utc_iso(timestamp_min),
                "end": utc_iso(timestamp_max),
            }
            anomaly_ratio = anomalous / len(part)
        else:
            timestamp_min = None
            timestamp_max = None
            time_range = {"start": None, "end": None}
            anomaly_ratio = 0.0
        split_stats[split_name] = {
            "rows": len(part),
            "fraction": len(part) / total,
            "timestamp_min": timestamp_min,
            "timestamp_max": timestamp_max,
            "time_range_utc": time_range,
            "normal_messages": normal,
            "anomalous_messages": anomalous,
            "message_anomaly_ratio": anomaly_ratio,
        }

    verification = {
        "ratios": {
            "train": TRAIN_RATIO,
            "val": VAL_RATIO,
            "test": TEST_RATIO,
        },
        "cut_adjustments": {
            "train_val": {
                "original_cut_index": train_original_index,
                "adjusted_cut_index": train_cutoff_index,
                "rows_moved": train_cutoff_index - train_original_index,
            },
            "val_test": {
                "original_cut_index": val_original_index,
                "adjusted_cut_index": val_cutoff_index,
                "rows_moved": val_cutoff_index - val_original_index,
            },
        },
        "sizes_sum_to_total": sum(len(part) for part in splits.values()) == total,
        "zero_chrono_idx_overlap": len(
            set(train_df["chrono_idx"])
            | set(val_df["chrono_idx"])
            | set(test_df["chrono_idx"])
        ) == total,
        "temporal_order_verified": True,
        "boundary_timestamp_ties": boundary_ties,
        "split_stats": split_stats,
    }
    return splits, verification
