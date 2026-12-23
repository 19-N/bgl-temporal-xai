import json

import numpy as np
import pandas as pd

from .config import SPLITS_DIR, WINDOWS_DIR, PARSED_DIR, PROCESSED_DIR
from .phase3a_baselines import (
    build_template_majority_scores,
    evaluate_subset,
    no_empty_mask,
    strata_assignment,
    time_bins,
)


def all_normal_scores(length):
    return np.zeros(length, dtype="float64")


def main():
    split_frames = {}
    window_frames = {}
    y_test = None
    for split_name in ("train", "val", "test"):
        split_frames[split_name] = pd.read_parquet(
            SPLITS_DIR / f"{split_name}_raw.parquet",
            engine="pyarrow",
            columns=["chrono_idx", "timestamp", "content", "is_anomaly"],
        ).sort_values(["chrono_idx"], kind="mergesort")
        window_frames[split_name] = pd.read_parquet(
            WINDOWS_DIR / f"{split_name}_windows.parquet",
            engine="pyarrow",
        ).sort_values(["window_index"], kind="mergesort")
    y_test = window_frames["test"]["window_label"].to_numpy(dtype="int64")

    lookup_scores, _, lookup_y = build_template_majority_scores("test")
    no_empty = no_empty_mask("test")

    strata = strata_assignment("test")
    strata_output = {}
    for method_name, scores in (
        ("template_majority_lookup", lookup_scores),
        ("all_normal", all_normal_scores(len(y_test))),
    ):
        strata_output[method_name] = {}
        for stratum, indices in strata.items():
            indices = np.asarray(indices, dtype="int64")
            positive_count = int(y_test[indices].sum())
            entry = (
                evaluate_subset(y_test[indices], scores[indices], 0.5)
                if positive_count >= 30
                else {"positive_count": positive_count, "status": "too few positives"}
            )
            entry["window_count"] = len(indices)
            entry["positive_count"] = positive_count

            noempty_indices = indices[no_empty[indices]]
            positive_noempty = int(y_test[noempty_indices].sum())
            entry_noempty = (
                evaluate_subset(
                    y_test[noempty_indices],
                    scores[noempty_indices],
                    0.5,
                )
                if positive_noempty >= 30
                else {
                    "positive_count": positive_noempty,
                    "status": "too few positives",
                }
            )
            entry_noempty["window_count"] = len(noempty_indices)
            entry_noempty["positive_count"] = positive_noempty
            entry["no_empty"] = entry_noempty
            strata_output[method_name][stratum] = entry

    time_output = {}
    for method_name, scores in (
        ("template_majority_lookup", lookup_scores),
        ("all_normal", all_normal_scores(len(y_test))),
    ):
        time_output[method_name] = {}
        for bin_number, indices in time_bins("test", window_frames["test"]):
            indices = np.asarray(indices, dtype="int64")
            positive_count = int(y_test[indices].sum())
            entry = (
                evaluate_subset(y_test[indices], scores[indices], 0.5)
                if positive_count >= 30
                else {"positive_count": positive_count, "status": "too few positives"}
            )
            entry["window_count"] = len(indices)
            entry["positive_count"] = positive_count

            noempty_indices = indices[no_empty[indices]]
            positive_noempty = int(y_test[noempty_indices].sum())
            entry_noempty = (
                evaluate_subset(
                    y_test[noempty_indices],
                    scores[noempty_indices],
                    0.5,
                )
                if positive_noempty >= 30
                else {
                    "positive_count": positive_noempty,
                    "status": "too few positives",
                }
            )
            entry_noempty["window_count"] = len(noempty_indices)
            entry_noempty["positive_count"] = positive_noempty
            entry["no_empty"] = entry_noempty
            time_output[method_name][str(bin_number)] = entry

    report = {
        "exploratory_val_test": True,
        "test": {
            "strata": strata_output,
            "time_bins": time_output,
        },
    }
    output = PROCESSED_DIR / "phase3a_strata_lookup.json"
    with open(output, "w", encoding="utf-8") as destination:
        json.dump(report, destination, indent=2)
    print(json.dumps(report, indent=2))
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
