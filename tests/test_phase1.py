import pandas as pd

from src.loader import parse_bgl_line
from src.splitter import chronological_split, adjust_cut_forward
from src.windower import build_windows


def sample_frame():
    rows = []
    for i in range(10):
        rows.append({
            "raw_line_id": i + 1,
            "timestamp": 100 + (i // 2),
            "chrono_idx": i,
            "is_anomaly": i % 3 == 0,
            "label": "-" if i % 3 != 0 else "KERNTEST",
        })
    return pd.DataFrame(rows)


def test_malformed_line_does_not_crash():
    record, reason = parse_bgl_line("too short", 7)
    assert record is None
    assert "got 2" in reason


def test_nine_field_line_is_valid_empty_content():
    line = "- 1120866514 2005.07.08 R02-M1-N8-C:J13-U01 2005-07-08-16.48.34.004234 R02-M1-N8-C:J13-U01 RAS KERNEL FATAL"
    record, reason = parse_bgl_line(line, 1579029)
    assert reason is None
    assert record["timestamp"] == 1120866514
    assert record["content"] == ""
    assert record["is_anomaly"] == 0


def test_invalid_timestamp_stays_malformed():
    line = "- not-a-timestamp 2005.07.08 node time repeat RAS KERNEL FATAL message"
    record, reason = parse_bgl_line(line, 10)
    assert record is None
    assert reason == "timestamp is not an integer"


def test_empty_line_does_not_crash():
    record, reason = parse_bgl_line("\n", 1)
    assert record is None
    assert reason == "empty line"


def test_stable_sort_fixture():
    df = pd.DataFrame({
        "raw_line_id": [3, 1, 2],
        "timestamp": [100, 100, 100],
        "is_anomaly": [0, 1, 0],
    })
    result = df.sort_values(["timestamp", "raw_line_id"], kind="mergesort").reset_index(drop=True)
    assert result["raw_line_id"].tolist() == [1, 2, 3]


def test_split_sizes_no_overlap():
    df = sample_frame()
    splits, verification = chronological_split(df)
    assert sum(len(part) for part in splits.values()) == len(df)
    assert verification["zero_chrono_idx_overlap"]


def test_window_non_overlap_and_label_logic():
    df = pd.DataFrame({
        "raw_line_id": range(1, 201),
        "timestamp": range(1, 201),
        "chrono_idx": range(200),
        "is_anomaly": ([0] * 99 + [1]) * 2,
        "label": ["-"] * 200,
    })
    splits = {"train": df.iloc[:100].copy(), "val": df.iloc[100:150].copy(), "test": df.iloc[150:].copy()}
    frames, stats = build_windows(splits)
    assert len(frames["train"]) == 1
    assert frames["train"].iloc[0]["window_label"] == 1
    assert stats["train"]["dropped_trailing_messages"] == 0
    assert len(frames["val"]) == 0
    assert len(frames["test"]) == 0


def test_windows_never_cross_split_boundaries():
    df = pd.DataFrame({
        "raw_line_id": range(1, 401),
        "timestamp": range(1, 401),
        "chrono_idx": range(400),
        "is_anomaly": [0] * 400,
        "label": ["-"] * 400,
    })
    splits = {"train": df.iloc[:200].copy(), "val": df.iloc[200:300].copy(), "test": df.iloc[300:].copy()}
    frames, _ = build_windows(splits)
    assert int(frames["train"]["end_chrono_idx"].max()) < int(frames["val"]["start_chrono_idx"].min())
    assert int(frames["val"]["end_chrono_idx"].max()) < int(frames["test"]["start_chrono_idx"].min())


def test_tie_detected_and_cut_adjusted():
    df = pd.DataFrame({
        "timestamp": [1, 1, 2, 2],
        "chrono_idx": range(4),
        "is_anomaly": [0] * 4,
        "label": ["-"] * 4,
    })
    adjusted, tie, boundary, left_count, right_count = adjust_cut_forward(df, 1)
    assert tie is True
    assert boundary == 1
    assert left_count == 1
    assert right_count == 1
    assert adjusted == 2


def test_tie_moves_cut_forward():
    df = pd.DataFrame({
        "timestamp": [1, 1, 1, 1, 2, 2, 3],
        "chrono_idx": range(7),
        "is_anomaly": [0] * 7,
        "label": ["-"] * 7,
    })
    adjusted, tie, boundary, left_count, right_count = adjust_cut_forward(df, 3)
    assert tie is True
    assert boundary == 1
    assert left_count == 3
    assert right_count == 1
    assert adjusted == 4


def test_no_tie_case_cut_unchanged():
    df = pd.DataFrame({
        "timestamp": [1, 1, 2, 2, 3, 3],
        "chrono_idx": range(6),
        "is_anomaly": [0] * 6,
        "label": ["-"] * 6,
    })
    adjusted, tie, boundary, left_count, right_count = adjust_cut_forward(df, 2)
    assert tie is False
    assert adjusted == 2
    assert left_count == 0
    assert right_count == 2
