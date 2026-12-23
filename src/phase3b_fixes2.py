import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .config import SPLITS_DIR, WINDOWS_DIR, PROCESSED_DIR


def too_few_positive_rule(labels, values=None):
    positive_count = int(np.asarray(labels).sum())
    if positive_count < 30:
        return {
            "positive_windows": positive_count,
            "status": "too few positives",
        }
    return values


def id_seed43_logit_ranking():
    val = pd.read_parquet(
        PROCESSED_DIR / "phase3b_scores_ID_seed43_val.parquet",
        engine="pyarrow",
    )
    test = pd.read_parquet(
        PROCESSED_DIR / "phase3b_scores_ID_seed43_test.parquet",
        engine="pyarrow",
    )

    prob = test["score"].to_numpy(dtype="float64")
    logit = np.log(np.clip(prob, 1e-12, 1 - 1e-12)) - np.log(
        np.clip(1 - prob, 1e-12, 1.0)
    )
    labels = test["label"].to_numpy(dtype="int64")
    negative_mask = labels == 0

    report = {
        "probability": {
            "test_auprc": float(average_precision_score(labels, prob)),
            "distinct_negative_scores": int(len(np.unique(prob[negative_mask]))),
            "distinct_all_scores": int(len(np.unique(prob))),
        },
        "logit": {
            "test_auprc": float(average_precision_score(labels, logit)),
            "distinct_negative_scores": int(len(np.unique(logit[negative_mask]))),
            "distinct_all_scores": int(len(np.unique(logit))),
        },
    }
    return report


def small_fixes_report():
    ranking = id_seed43_logit_ranking()
    report = {
        "positive_threshold": 30,
        "few_positive_rule": "too few positives",
        "id_seed43_ranking": ranking,
    }

    fix_path = PROCESSED_DIR / "phase3b_fixes2.json"
    with open(fix_path, "w", encoding="utf-8") as destination:
        json.dump(report, destination, indent=2)
    print(json.dumps(report, indent=2))
    print(f"Saved: {fix_path}")
    return report


if __name__ == "__main__":
    small_fixes_report()
