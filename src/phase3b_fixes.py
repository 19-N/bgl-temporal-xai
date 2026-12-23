import json
from collections import Counter
import re

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_score, recall_score, f1_score

from .config import SPLITS_DIR, WINDOWS_DIR, PARSED_DIR, PROCESSED_DIR
from .phase3b_aggregate import choose_threshold

from .phase3b_train import TOKWindowEncoder, stable_token_hash, mask_content


def time_bin_report():
    split = pd.read_parquet(
        WINDOWS_DIR / "test_windows.parquet",
        engine="pyarrow",
    ).sort_values(["window_index"], kind="mergesort")
    message_split = pd.read_parquet(
        SPLITS_DIR / "test_raw.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "timestamp"],
    ).sort_values(["chrono_idx"], kind="mergesort")

    seed_scores = []
    for seed in (42, 43, 44):
        frame = pd.read_parquet(
            PROCESSED_DIR / f"phase3b_scores_TOK_seed{seed}_test.parquet",
            engine="pyarrow",
        ).sort_values(["window_id"], kind="mergesort")
        seed_scores.append(frame["score"].to_numpy(dtype="float64"))
    mean_scores = np.mean(np.vstack(seed_scores), axis=0)

    val_scores = []
    val_labels = []
    for seed in (42, 43, 44):
        frame = pd.read_parquet(
            PROCESSED_DIR / f"phase3b_scores_TOK_seed{seed}_val.parquet",
            engine="pyarrow",
        )
        val_scores.append(frame["score"].to_numpy(dtype="float64"))
        val_labels.append(frame["label"].to_numpy(dtype="int64"))
    val_mean_scores = np.mean(np.vstack(val_scores), axis=0)
    val_mean_labels = val_labels[0]
    frozen_threshold = choose_threshold(val_mean_labels, val_mean_scores)

    labels = pd.read_parquet(
        PROCESSED_DIR / "phase3b_scores_TOK_seed42_test.parquet",
        engine="pyarrow",
        columns=["label"],
    )["label"].to_numpy(dtype="int64")

    bins = []
    split_messages = pd.read_parquet(
        SPLITS_DIR / "test_raw.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "timestamp"],
    ).sort_values(["chrono_idx"], kind="mergesort")
    for bin_index in range(10):
        start = bin_index * len(split_messages) // 10
        end = (bin_index + 1) * len(split_messages) // 10
        chrono_start = int(split_messages.iloc[start]["chrono_idx"])
        chrono_end = int(split_messages.iloc[end - 1]["chrono_idx"])
        indices = split[
            (split["start_chrono_idx"] >= chrono_start)
            & (split["end_chrono_idx"] <= chrono_end)
        ]["window_index"].to_numpy(dtype="int64")
        if len(indices) == 0:
            bins.append({
                "bin": bin_index + 1,
                "positive_windows": 0,
                "window_positive_rate": 0.0,
                "auprc": None,
                "f1_frozen": None,
                "diagnostic_f1_rechosen": None,
                "status": "too few positives",
            })
            continue
        bin_labels = labels[indices]
        bin_scores = mean_scores[indices]
        positive_count = int(bin_labels.sum())
        if positive_count < 30:
            bins.append({
                "bin": bin_index + 1,
                "positive_windows": positive_count,
                "window_positive_rate": positive_count / len(indices),
                "auprc": (
                    float(average_precision_score(bin_labels, bin_scores))
                    if len(np.unique(bin_scores)) > 1
                    else "NOT DEFINED"
                ),
                "f1_frozen": float(f1_score(
                    bin_labels,
                    bin_scores >= frozen_threshold,
                    zero_division=0,
                )),
                "diagnostic_f1_rechosen": float(f1_score(
                    bin_labels,
                    bin_scores >= choose_threshold(bin_labels, bin_scores),
                    zero_division=0,
                )),
                "status": "too few positives",
            })
            continue
        bins.append({
            "bin": bin_index + 1,
            "positive_windows": positive_count,
            "window_positive_rate": positive_count / len(indices),
            "auprc": float(average_precision_score(bin_labels, bin_scores)),
            "f1_frozen": float(f1_score(
                bin_labels,
                bin_scores >= frozen_threshold,
                zero_division=0,
            )),
            "diagnostic_f1_rechosen": float(f1_score(
                bin_labels,
                bin_scores >= choose_threshold(bin_labels, bin_scores),
                zero_division=0,
            )),
            "status": "evaluated",
        })
    return bins


def tok_attention_seed42_true_positives():
    variant = "TOK"
    seed = 42
    val = pd.read_parquet(
        PROCESSED_DIR / f"phase3b_scores_{variant}_seed{seed}_val.parquet",
        engine="pyarrow",
    )
    threshold = choose_threshold(
        val["label"].to_numpy(dtype="int64"),
        val["score"].to_numpy(dtype="float64"),
    )

    test_scores = pd.read_parquet(
        PROCESSED_DIR / f"phase3b_scores_{variant}_seed{seed}_test.parquet",
        engine="pyarrow",
    )
    test_windows = pd.read_parquet(
        WINDOWS_DIR / "test_windows.parquet",
        engine="pyarrow",
    ).sort_values(["window_index"], kind="mergesort")
    test_split = pd.read_parquet(
        SPLITS_DIR / "test_raw.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "content", "is_anomaly"],
    ).set_index("chrono_idx")

    train_split = pd.read_parquet(
        SPLITS_DIR / "train_raw.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "content", "is_anomaly"],
    )
    anomalous_train_tokens = set()
    for content in train_split.loc[
        train_split["is_anomaly"] == 1,
        "content",
    ].tolist():
        anomalous_train_tokens.update(mask_content(content).split())

    model = TOKWindowEncoder()
    model.load_state_dict(torch.load(
        PROCESSED_DIR / "models" / "tok_seed42.pt",
        map_location="cpu",
        weights_only=True,
    ))
    model.eval()

    attention_weights = []
    for row, score_row in zip(test_windows.itertuples(index=False), test_scores.itertuples(index=False)):
        label = int(score_row.label)
        score = float(score_row.score)
        if label != 1 or score < threshold:
            continue
        message_arrays = []
        contents = []
        for chrono_idx in range(int(row.start_chrono_idx), int(row.end_chrono_idx) + 1):
            content = test_split.loc[chrono_idx, "content"]
            contents.append(content)
            masked = mask_content(content)
            tokens = masked.split()[:32]
            message_arrays.append(torch.as_tensor(
                [stable_token_hash(token) for token in tokens],
                dtype=torch.long,
            ))
        with torch.no_grad():
            _, weights = model([message_arrays])
        weight_row = weights[0].cpu().numpy()
        for message_index, content in enumerate(contents):
            for token in mask_content(content).split()[:32]:
                attention_weights.append((token, float(weight_row[message_index])))

    token_counts = Counter(token for token, _ in attention_weights)
    weighted_sum = Counter()
    for token, weight in attention_weights:
        weighted_sum[token] += weight
    top = []
    for token, count in token_counts.most_common():
        mean_weight = weighted_sum[token] / count
        top.append((token, mean_weight, count))
    top.sort(key=lambda item: (-item[1], item[0]))

    top20 = []
    top20_anomalous_share = 0.0
    if top:
        top20_anomalous = sum(
            1 for token, _, _ in top[:20]
            if token in anomalous_train_tokens
        )
        top20_anomalous_share = top20_anomalous / min(20, len(top))
        top20 = [
            {
                "token": token,
                "mean_attention_weight": mean_weight,
                "count": count,
                "appears_in_train_anomalous_messages": token in anomalous_train_tokens,
            }
            for token, mean_weight, count in top[:20]
        ]
    return {
        "val_threshold": threshold,
        "true_positive_windows": sum(
            1
            for window_label, score in zip(
                test_scores["label"].tolist(),
                test_scores["score"].tolist(),
            )
            if window_label == 1 and score >= threshold
        ),
        "top20": top20,
        "share_top20_in_train_anomalous_messages": top20_anomalous_share,
    }


def bootstrap_ci(labels, scores, threshold, resamples=1000):
    rng = np.random.RandomState(42)
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    values = {"precision": [], "recall": [], "f1": [], "auprc": []}
    for _ in range(resamples):
        indices = rng.randint(0, len(labels), len(labels))
        subset_labels = labels[indices]
        subset_scores = scores[indices]
        predicted = subset_scores >= threshold
        values["precision"].append(precision_score(subset_labels, predicted, zero_division=0))
        values["recall"].append(recall_score(subset_labels, predicted, zero_division=0))
        values["f1"].append(f1_score(subset_labels, predicted, zero_division=0))
        values["auprc"].append(average_precision_score(subset_labels, subset_scores))
    return {
        name: {
            "ci95_low": float(np.percentile(samples, 2.5)),
            "ci95_high": float(np.percentile(samples, 97.5)),
        }
        for name, samples in values.items()
    }


def no_empty_window_mask(split_name, windows):
    split = pd.read_parquet(
        SPLITS_DIR / f"{split_name}_raw.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "content"],
    ).set_index("chrono_idx")
    keep = []
    for row in windows.itertuples(index=False):
        has_empty = any(
            str(split.loc[chrono_idx, "content"]).strip() == ""
            for chrono_idx in range(int(row.start_chrono_idx), int(row.end_chrono_idx) + 1)
        )
        keep.append(not has_empty)
    return np.asarray(keep, dtype=bool)


def strata_assignment(split_name, windows):
    ids = pd.read_parquet(
        PARSED_DIR / f"{split_name}_templates.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "template_id"],
    ).set_index("chrono_idx")["template_id"]
    strata = {"A": [], "B": [], "C": []}
    for row in windows.itertuples(index=False):
        flags = [
            int(ids.loc[chrono_idx] == -1)
            for chrono_idx in range(int(row.start_chrono_idx), int(row.end_chrono_idx) + 1)
        ]
        fraction = sum(flags) / len(flags)
        stratum = "A" if fraction == 0 else ("B" if fraction <= 0.5 else "C")
        strata[stratum].append(row.window_index)
    return strata


def template_lookup_window_scores(split_name):
    train_template = pd.read_parquet(
        PARSED_DIR / "train_templates.parquet",
        engine="pyarrow",
    )
    train_split = pd.read_parquet(
        SPLITS_DIR / "train_raw.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "is_anomaly"],
    )
    train_ids = pd.read_parquet(
        PARSED_DIR / "train_templates.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "template_id"],
    ).set_index("chrono_idx")["template_id"]
    train_labels = pd.read_parquet(
        SPLITS_DIR / "train_raw.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "is_anomaly"],
    ).set_index("chrono_idx")["is_anomaly"]
    counts = {}
    for chrono_idx in train_ids.index:
        template_id = int(train_ids.loc[chrono_idx])
        if template_id >= 0:
            label = int(train_labels.loc[chrono_idx])
            counts.setdefault(template_id, [0, 0])
            counts[template_id][label] += 1
    majority = {
        template_id: 1 if values[1] >= values[0] else 0
        for template_id, values in counts.items()
    }

    split_ids = pd.read_parquet(
        PARSED_DIR / f"{split_name}_templates.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "template_id"],
    ).set_index("chrono_idx")["template_id"]
    split = pd.read_parquet(
        SPLITS_DIR / f"{split_name}_raw.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "is_anomaly"],
    )
    windows = pd.read_parquet(
        WINDOWS_DIR / f"{split_name}_windows.parquet",
        engine="pyarrow",
    ).sort_values(["window_index"], kind="mergesort")

    scores = []
    labels = []
    for row in windows.itertuples(index=False):
        predicted = 0
        for chrono_idx in range(int(row.start_chrono_idx), int(row.end_chrono_idx) + 1):
            template_id = int(split_ids.loc[chrono_idx])
            if template_id >= 0 and majority.get(template_id, 0) == 1:
                predicted = 1
                break
        scores.append(predicted)
        labels.append(int(row.window_label))
    return np.asarray(labels), np.asarray(scores, dtype="float64"), windows


def id_seed43_distribution():
    val = pd.read_parquet(
        PROCESSED_DIR / "phase3b_scores_ID_seed43_val.parquet",
        engine="pyarrow",
    )
    test = pd.read_parquet(
        PROCESSED_DIR / "phase3b_scores_ID_seed43_test.parquet",
        engine="pyarrow",
    )
    val_threshold = choose_threshold(
        val["label"].to_numpy(dtype="int64"),
        val["score"].to_numpy(dtype="float64"),
    )
    val_predicted = val["score"].to_numpy() >= val_threshold
    val_labels = val["label"].to_numpy(dtype="int64")
    positive_scores = test.loc[test["label"] == 1, "score"].to_numpy()
    negative_scores = test.loc[test["label"] == 0, "score"].to_numpy()
    quantiles = (5, 25, 50, 75, 95)
    return {
        "val_threshold": val_threshold,
        "val_precision": float(precision_score(val_labels, val_predicted, zero_division=0)),
        "val_recall": float(recall_score(val_labels, val_predicted, zero_division=0)),
        "test_positive_score_quantiles": {
            str(q): float(np.percentile(positive_scores, q))
            for q in quantiles
        },
        "test_negative_score_quantiles": {
            str(q): float(np.percentile(negative_scores, q))
            for q in quantiles
        },
        "test_positive_rate": float(test["label"].mean()),
        "test_auprc": float(average_precision_score(
            test["label"].to_numpy(dtype="int64"),
            test["score"].to_numpy(dtype="float64"),
        )),
    }


def main():
    report = {
        "id_seed43": id_seed43_distribution(),
        "tok_seed42_attention_true_positive_windows": tok_attention_seed42_true_positives(),
        "test_time_bins": time_bin_report(),
        "window_lookup": {},
        "seed_averaged_threshold_source": {
            "code": "seed_average_scores(variant, 'val') -> choose_threshold(val_labels, val_scores)",
            "uses_test": False,
            "source_file": "src/phase3b_aggregate.py",
        },
    }

    for split_name in ("val", "test"):
        labels, scores, windows = template_lookup_window_scores(split_name)
        predicted = scores >= 0.5
        entry = {
            "precision": float(precision_score(labels, predicted, zero_division=0)),
            "recall": float(recall_score(labels, predicted, zero_division=0)),
            "f1": float(f1_score(labels, predicted, zero_division=0)),
            "auprc_equivalent": (
                float(average_precision_score(labels, scores))
                if len(np.unique(scores)) > 1
                else "NOT DEFINED"
            ),
            "ci95": bootstrap_ci(labels, scores, 0.5),
        }
        noempty = no_empty_window_mask(split_name, windows)
        entry["no_empty"] = {
            "precision": float(precision_score(labels[noempty], scores[noempty], zero_division=0)),
            "recall": float(recall_score(labels[noempty], scores[noempty], zero_division=0)),
            "f1": float(f1_score(labels[noempty], scores[noempty], zero_division=0)),
            "auprc_equivalent": (
                float(average_precision_score(labels[noempty], scores[noempty]))
                if len(np.unique(scores[noempty])) > 1
                else "NOT DEFINED"
            ),
            "ci95": bootstrap_ci(labels[noempty], scores[noempty], 0.5),
        }
        report["window_lookup"][split_name] = entry

    test_labels, test_scores, test_windows = template_lookup_window_scores("test")
    test_strata = strata_assignment("test", test_windows)
    report["window_lookup"]["test_strata"] = {}
    noempty = no_empty_window_mask("test", test_windows)
    for stratum, indices in test_strata.items():
        indices = np.asarray(indices, dtype="int64")
        positive_count = int(test_labels[indices].sum())
        if positive_count < 30:
            report["window_lookup"]["test_strata"][stratum] = {
                "positive_windows": positive_count,
                "status": "too few positives",
            }
            continue
        report["window_lookup"]["test_strata"][stratum] = {
            "precision": float(precision_score(test_labels[indices], test_scores[indices], zero_division=0)),
            "recall": float(recall_score(test_labels[indices], test_scores[indices], zero_division=0)),
            "f1": float(f1_score(test_labels[indices], test_scores[indices], zero_division=0)),
            "auprc_equivalent": (
                float(average_precision_score(test_labels[indices], test_scores[indices]))
                if len(np.unique(test_scores[indices])) > 1
                else "NOT DEFINED"
            ),
            "ci95": bootstrap_ci(test_labels[indices], test_scores[indices], 0.5),
            "no_empty": {
                "window_count": int(noempty[indices].sum()),
                "precision": float(precision_score(
                    test_labels[indices][noempty[indices]],
                    test_scores[indices][noempty[indices]],
                    zero_division=0,
                )),
                "recall": float(recall_score(
                    test_labels[indices][noempty[indices]],
                    test_scores[indices][noempty[indices]],
                    zero_division=0,
                )),
                "f1": float(f1_score(
                    test_labels[indices][noempty[indices]],
                    test_scores[indices][noempty[indices]],
                    zero_division=0,
                )),
            },
        }

    output = PROCESSED_DIR / "phase3b_fixes.json"
    with open(output, "w", encoding="utf-8") as destination:
        json.dump(report, destination, indent=2)
    print(json.dumps(report, indent=2))
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
