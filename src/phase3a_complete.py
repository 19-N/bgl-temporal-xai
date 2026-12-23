import csv
import json

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score

from .config import (
    SPLITS_DIR,
    WINDOWS_DIR,
    PARSED_DIR,
    PROCESSED_DIR,
    RANDOM_SEED,
)


def load_metrics():
    base = json.load(open(PROCESSED_DIR / "phase3a_metrics.json", "r", encoding="utf-8"))
    extra = json.load(open(PROCESSED_DIR / "phase3a_strata_lookup.json", "r", encoding="utf-8"))
    return base, extra


def complete_table():
    base, extra = load_metrics()
    methods = {
        "R1 LR": base["results"]["R1_template_counts"],
        "R2 LR": base["results"]["R2_hashed_tfidf"],
        "template-majority lookup": base["results"]["template_majority_lookup"],
        "all-normal": base["results"]["all_normal"],
    }

    columns = ["val", "test"]
    columns += [f"test_stratum_{letter}" for letter in ("A", "B", "C")]
    columns += [f"test_bin_{number}" for number in range(1, 11)]

    table = {}
    for mode in ("all_windows", "excluding_empty"):
        table[mode] = {}
        for method_name, method in methods.items():
            rows = {}
            for column in columns:
                if column == "val":
                    row = method["val"][mode if mode == "all_windows" else "no_empty_windows"]
                elif column == "test":
                    row = method["test"][mode if mode == "all_windows" else "no_empty_windows"]
                elif column.startswith("test_stratum_"):
                    letter = column[-1]
                    if method_name in ("R1 LR", "R2 LR"):
                        row = method["test"]["strata"][letter]
                        row = row if mode == "all_windows" else row["no_empty"]
                    else:
                        extra_name = (
                            "template_majority_lookup"
                            if method_name == "template-majority lookup"
                            else "all_normal"
                        )
                        row = extra["test"]["strata"][extra_name][letter]
                        row = row if mode == "all_windows" else row["no_empty"]
                else:
                    number = column.rsplit("_", 1)[1]
                    if method_name in ("R1 LR", "R2 LR"):
                        row = method["test"]["time_bins"][number]
                        row = row
                    else:
                        extra_name = (
                            "template_majority_lookup"
                            if method_name == "template-majority lookup"
                            else "all_normal"
                        )
                        row = extra["test"]["time_bins"][extra_name][number]
                        row = row

                positive_count = row.get("positive_count", row.get("positive_count", 0))
                if positive_count < 30 and "status" in row:
                    rows[column] = {
                        "positive_windows": positive_count,
                        "status": "too few positives",
                        "precision": None,
                        "recall": None,
                        "f1": None,
                        "auprc": None,
                        "positive_rate": None,
                        "f1_ci95": None,
                        "auprc_ci95": None,
                    }
                else:
                    ci = row.get("ci95", {})
                    rows[column] = {
                        "precision": row.get("precision"),
                        "recall": row.get("recall"),
                        "f1": row.get("f1"),
                        "auprc": row.get("auprc"),
                        "positive_windows": positive_count,
                        "positive_rate": row.get("random_positive_rate"),
                        "f1_ci95": (
                            ci.get("f1", {}).get("ci95_low"),
                            ci.get("f1", {}).get("ci95_high"),
                        ) if ci else None,
                        "auprc_ci95": (
                            ci.get("auprc", {}).get("ci95_low"),
                            ci.get("auprc", {}).get("ci95_high"),
                        ) if ci else None,
                    }
            table[mode][method_name] = rows
    return table


def build_r1_and_unseen_coefficient():
    template_ids = pd.read_parquet(
        PARSED_DIR / "train_templates.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "template_id"],
    )
    train_template_set = set(template_ids["template_id"].unique().tolist())
    columns = sorted(template_id for template_id in train_template_set if template_id >= 0) + [-1, -2]

    def matrix(split_name):
        split = pd.read_parquet(
            SPLITS_DIR / f"{split_name}_raw.parquet",
            engine="pyarrow",
            columns=["chrono_idx"],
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
        rows = []
        for row in windows.itertuples(index=False):
            counts = {template_id: 0 for template_id in columns}
            for chrono_idx in range(int(row.start_chrono_idx), int(row.end_chrono_idx) + 1):
                template_id = int(ids.loc[chrono_idx])
                bucket = template_id if template_id in counts else -1
                counts[bucket] += 1
            rows.append([counts[column] for column in columns])
        matrix = sparse.csr_matrix(np.asarray(rows, dtype="float32"))
        labels = windows["window_label"].to_numpy(dtype="int64")
        return matrix, labels

    train_x, y_train = matrix("train")
    model = LogisticRegression(
        class_weight="balanced",
        C=1.0,
        max_iter=1000,
        random_state=42,
        solver="liblinear",
    )
    model.fit(train_x, y_train)
    unseen_index = columns.index(-1)
    unseen_count = int(train_x[:, unseen_index].sum())
    coefficient = float(model.coef_[0, unseen_index])
    return {
        "unseen_feature_index": unseen_index,
        "unseen_feature_coefficient": coefficient,
        "unseen_feature_train_count": unseen_count,
    }


def identical_cluster_counts():
    phase2c = json.load(open(PROCESSED_DIR / "phase2c_fixes.json", "r", encoding="utf-8"))
    clusters = phase2c["test_15_largest_unseen_clusters"]
    by_count = {}
    for cluster in clusters:
        by_count.setdefault(cluster["count"], []).append(cluster)
    pairs = [
        {
            "count": count,
            "clusters": [
                {
                    "template": item["template"],
                    "anomalous_count": item["anomalous_count"],
                    "first_chrono_idx": item["first_chrono_idx"],
                    "last_chrono_idx": item["last_chrono_idx"],
                }
                for item in items
            ],
        }
        for count, items in by_count.items()
        if len(items) > 1
    ]
    return pairs


def main():
    table = complete_table()
    r1 = build_r1_and_unseen_coefficient()
    pairs = identical_cluster_counts()

    report = {
        "table": table,
        "r1_unseen_structural": r1,
        "identical_count_pairs": pairs,
        "four_thousand_thirty_two_pair_exists": any(
            pair["count"] == 4032 for pair in pairs
        ),
    }
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with open(PROCESSED_DIR / "phase3a_complete.json", "w", encoding="utf-8") as destination:
        json.dump(report, destination, indent=2)

    csv_path = PROCESSED_DIR / "phase3a_complete.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as destination:
        writer = csv.writer(destination)
        writer.writerow([
            "mode", "method", "column", "precision", "recall", "f1",
            "auprc", "positive_windows", "positive_rate",
            "f1_ci95_low", "f1_ci95_high",
            "auprc_ci95_low", "auprc_ci95_high", "status",
        ])
        for mode, methods in table.items():
            for method, cells in methods.items():
                for column, values in cells.items():
                    f1_ci = values.get("f1_ci95")
                    auprc_ci = values.get("auprc_ci95")
                    writer.writerow([
                        mode,
                        method,
                        column,
                        values.get("precision"),
                        values.get("recall"),
                        values.get("f1"),
                        values.get("auprc"),
                        values.get("positive_windows"),
                        values.get("positive_rate"),
                        f1_ci[0] if f1_ci else None,
                        f1_ci[1] if f1_ci else None,
                        auprc_ci[0] if auprc_ci else None,
                        auprc_ci[1] if auprc_ci else None,
                        values.get("status", ""),
                    ])

    print(json.dumps(report, indent=2))
    print(f"Saved: {PROCESSED_DIR / 'phase3a_complete.json'}")
    print(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()
