from pathlib import Path

import pandas as pd

from .config import WINDOW_SIZE


def build_windows(splits):
    window_frames = {}
    window_statistics = {}
    window_columns = [
        "window_id", "split", "window_index", "start_chrono_idx",
        "end_chrono_idx", "start_timestamp", "end_timestamp",
        "window_label", "anomalous_event_count", "line_anomaly_mask",
    ]

    for split_name in ("train", "val", "test"):
        df = splits[split_name]
        rows = []
        dropped = len(df) % WINDOW_SIZE
        prior = None

        for window_index, start in enumerate(range(0, len(df) - dropped, WINDOW_SIZE)):
            chunk = df.iloc[start:start + WINDOW_SIZE]
            chrono = chunk["chrono_idx"].to_numpy(dtype="int64")
            timestamps = chunk["timestamp"].to_numpy(dtype="int64")
            mask = chunk["is_anomaly"].to_numpy(dtype="int8").tolist()
            anomalous_count = sum(mask)

            rows.append({
                "window_id": f"{split_name}_{window_index:06d}",
                "split": split_name,
                "window_index": window_index,
                "start_chrono_idx": int(chrono[0]),
                "end_chrono_idx": int(chrono[-1]),
                "start_timestamp": int(timestamps[0]),
                "end_timestamp": int(timestamps[-1]),
                "window_label": int(anomalous_count > 0),
                "anomalous_event_count": int(anomalous_count),
                "line_anomaly_mask": mask,
            })

            if prior is not None:
                assert int(chrono[0]) == prior + 1
            prior = int(chrono[-1])

        frame = pd.DataFrame(rows, columns=window_columns)
        if len(frame) > 1:
            assert frame["start_chrono_idx"].iloc[1:].to_numpy().tolist() == (
                frame["end_chrono_idx"].iloc[:-1].to_numpy() + 1
            ).tolist()

        window_frames[split_name] = frame
        normal_windows = int((frame["window_label"] == 0).sum())
        anomalous_windows = int((frame["window_label"] == 1).sum())
        positive = frame.loc[frame["window_label"] == 1, "anomalous_event_count"]
        window_statistics[split_name] = {
            "total_windows": len(frame),
            "normal_windows": normal_windows,
            "anomalous_windows": anomalous_windows,
            "window_anomaly_ratio": anomalous_windows / len(frame) if len(frame) else 0.0,
            "mean_anomalous_events_per_positive_window": (
                float(positive.mean()) if len(positive) else 0.0
            ),
            "dropped_trailing_messages": dropped,
        }

    train_frame = window_frames["train"]
    val_frame = window_frames["val"]
    test_frame = window_frames["test"]
    if len(train_frame) and len(val_frame):
        assert int(train_frame["end_chrono_idx"].max()) < int(val_frame["start_chrono_idx"].min())
    if len(val_frame) and len(test_frame):
        assert int(val_frame["end_chrono_idx"].max()) < int(test_frame["start_chrono_idx"].min())

    for split_name, frame in window_frames.items():
        if len(frame) > 1:
            assert frame["window_index"].is_monotonic_increasing

    return window_frames, window_statistics
