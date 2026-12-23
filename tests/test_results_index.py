import gzip
import json

from tools import build_results_index


def test_load_json_falls_back_to_compact_gzip(tmp_path, monkeypatch):
    monkeypatch.setattr(build_results_index, "ROOT", tmp_path)
    compressed_path = (
        tmp_path
        / "results_snapshot_compact"
        / "large"
        / "phase3c_metrics.json.gz"
    )
    compressed_path.parent.mkdir(parents=True)
    with gzip.open(compressed_path, "wt", encoding="utf-8") as destination:
        json.dump({"phase": "3c", "status": "completed"}, destination)

    assert build_results_index.load_json(
        "data/processed/phase3c_metrics.json"
    ) == {"phase": "3c", "status": "completed"}
