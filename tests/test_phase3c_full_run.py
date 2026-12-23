import json

import numpy as np
import pandas as pd

from src.phase3c_run import (
    random_tie_localization_simulation,
    tie_share,
    unit_file_is_complete,
    _expected_random_tie_metrics,
    aggregate_all,
    accumulate_model_elapsed,
)


def test_tie_share_reports_full_and_top1_ties():
    assert tie_share([0.8, 0.8, 0.1]) == {
        "full_tie": False,
        "top1_tied": True,
    }
    assert tie_share([0.5, 0.5, 0.5]) == {
        "full_tie": True,
        "top1_tied": True,
    }


def test_random_tie_expectation_matches_simulation():
    scores = np.asarray([0.9, 0.9, 0.4, 0.4, 0.1, 0.1])
    anomalies = np.asarray([False, True, True, False, True, False])

    analytic = _expected_random_tie_metrics(scores, anomalies)
    simulated = random_tie_localization_simulation(
        scores,
        anomalies,
        draws=30000,
        seed=42,
    )

    for metric in ("HR@1", "HR@3", "HR@5", "MRR"):
        assert abs(analytic[metric] - simulated[metric]) < 0.015


def test_resumable_runner_skips_a_finished_unit(tmp_path):
    window_ids = ("val_000001", "val_000002")
    methods = ("ATT", "LOO", "RAND")
    rows = [
        {
            "window_id": window_id,
            "method": method,
            "position": position,
            "score": float(position),
        }
        for window_id in window_ids
        for method in methods
        for position in range(100)
    ]
    score_file = tmp_path / "unit.parquet"
    metrics_file = tmp_path / "unit.json"
    pd.DataFrame(
        rows,
        columns=["window_id", "method", "position", "score"],
    ).to_parquet(score_file, index=False, engine="pyarrow")
    metrics_file.write_text(
        json.dumps({
            "window_ids": list(window_ids),
            "window_results": [{}, {}],
        }),
        encoding="utf-8",
    )

    assert unit_file_is_complete(
        score_file,
        metrics_file,
        window_ids,
        methods,
    )

    metrics_file.unlink()
    assert not unit_file_is_complete(
        score_file,
        metrics_file,
        window_ids,
        methods,
    )


def test_aggregate_all_pairs_test_strata_by_seed(monkeypatch):
    row = {
        "window_id": "test_000001",
        "has_empty": False,
        "stratum": "A",
        "detected": True,
    }

    def fake_aggregate_population(_payloads, _split, _population, _variant):
        return {}, {"42": [row]}

    def fake_paired_metrics(id_records, _tok_records, positive_threshold=None):
        return {
            "id_seeds": sorted(id_records),
            "positive_threshold": positive_threshold,
        }

    monkeypatch.setattr(
        "src.phase3c_run.aggregate_population",
        fake_aggregate_population,
    )
    monkeypatch.setattr(
        "src.phase3c_run.paired_metric_summaries",
        fake_paired_metrics,
    )

    _results, paired = aggregate_all({})

    assert paired["test"]["strata"]["A"]["all_windows"] == {
        "id_seeds": ["42"],
        "positive_threshold": 30,
    }


def test_resumed_unit_does_not_replace_recorded_model_elapsed():
    elapsed = {"ID/seed42": 100.0}

    accumulate_model_elapsed(elapsed, "ID/seed42", 7.0, resumed=True)
    assert elapsed["ID/seed42"] == 100.0

    accumulate_model_elapsed(elapsed, "ID/seed42", 25.0, resumed=False)
    assert elapsed["ID/seed42"] == 125.0
