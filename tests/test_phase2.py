import pandas as pd
import pytest

from src.parser_drain import build_miner, parse_frozen_split
from src.utr import utr_events


def test_frozen_matching_never_calls_add(monkeypatch):
    miner = build_miner(0.5)
    monkeypatch.setattr(
        miner,
        "add_log_message",
        lambda *args, **kwargs: pytest.fail("add_log_message called during val/test parsing"),
    )
    frame = pd.DataFrame({
        "chrono_idx": [10, 11],
        "content": ["unknown message", ""],
        "is_anomaly": [0, 1],
    })
    ids, matched, unmatched = parse_frozen_split(
        miner,
        "val",
        frame,
        empty_seen=True,
    )
    assert ids == {10: -1, 11: -2}
    assert matched == 0
    assert unmatched == 2


def test_empty_reserved_id():
    miner = build_miner(0.5)
    frame = pd.DataFrame({
        "chrono_idx": [5],
        "content": [""],
        "is_anomaly": [0],
    })
    ids, _, _ = parse_frozen_split(miner, "val", frame, empty_seen=True)
    assert ids[5] == -2


def test_unseen_empty_message_is_unseen_when_not_seen():
    miner = build_miner(0.5)
    frame = pd.DataFrame({
        "chrono_idx": [5],
        "content": [""],
        "is_anomaly": [0],
    })
    ids, _, _ = parse_frozen_split(miner, "val", frame, empty_seen=False)
    assert ids[5] == -1


def test_train_only_assertion_on_foreign_row():
    frame = pd.DataFrame({
        "chrono_idx": [0, 1],
        "content": ["a", "b"],
        "is_anomaly": [0, 1],
    })
    train_range = (0, 0)
    with pytest.raises(AssertionError):
        for row in frame.itertuples(index=False):
            if not train_range[0] <= int(row.chrono_idx) <= train_range[1]:
                raise AssertionError("non-train chrono_idx")


def test_utr_arithmetic_including_and_excluding_empty():
    frame = pd.DataFrame({
        "chrono_idx": [1, 2, 3, 4],
        "content": ["a", "b", "", "d"],
        "is_anomaly": [0, 1, 0, 1],
    })
    ids = {1: -1, 2: -1, 3: -2, 4: 7}
    report = utr_events(frame, ids)
    assert report["utr_events_including_empty"] == 0.5
    assert report["utr_events_excluding_empty"] == 2 / 3
