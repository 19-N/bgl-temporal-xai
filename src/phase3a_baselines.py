import json
import re
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score, f1_score

from .config import (
    DRAIN_MASKING_RULES,
    SPLITS_DIR,
    WINDOWS_DIR,
    PARSED_DIR,
    PROCESSED_DIR,
    FIGURES_DIR,
    RANDOM_SEED,
    FEATURE_HASH_N,
    LR_C,
    LR_MAX_ITER,
    BOOTSTRAP_RESAMPLES,
)


def mask_content(content):
    masked = "" if content is None else str(content)
    for pattern, mask in DRAIN_MASKING_RULES:
        masked = re.sub(pattern, f"<{mask}>", masked)
    return masked


def load_split(split_name):
    frame = pd.read_parquet(
        SPLITS_DIR / f"{split_name}_raw.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "timestamp", "content", "is_anomaly"],
    ).sort_values(["chrono_idx"], kind="mergesort")
    ids = pd.read_parquet(
        PARSED_DIR / f"{split_name}_templates.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "template_id"],
    ).set_index("chrono_idx")["template_id"]
    windows = pd.read_parquet(
        WINDOWS_DIR / f"{split_name}_windows.parquet",
        engine="pyarrow",
    ).sort_values(["window_index"], kind="mergesort")
    return frame, ids, windows


def build_r1(split_name, template_columns):
    frame, template_ids, windows = load_split(split_name)
    frame_by_idx = frame.set_index("chrono_idx")
    rows = []
    for row in windows.itertuples(index=False):
        counts = {template_id: 0 for template_id in template_columns}
        for chrono_idx in range(int(row.start_chrono_idx), int(row.end_chrono_idx) + 1):
            template_id = int(template_ids.loc[chrono_idx])
            bucket = template_id if template_id in counts else -1
            counts[bucket] += 1
        rows.append([counts[template_id] for template_id in template_columns])
    return sparse.csr_matrix(np.asarray(rows, dtype="float32")), windows


def build_r2(split_name):
    frame, _, windows = load_split(split_name)
    frame_by_idx = frame.set_index("chrono_idx")
    cache = {}
    texts = []
    for row in windows.itertuples(index=False):
        window_tokens = []
        for chrono_idx in range(int(row.start_chrono_idx), int(row.end_chrono_idx) + 1):
            content = frame_by_idx.loc[chrono_idx, "content"]
            if content not in cache:
                cache[content] = mask_content(content)
            window_tokens.append(cache[content])
        texts.append(" ".join(window_tokens))

    vectorizer = HashingVectorizer(
        n_features=FEATURE_HASH_N,
        alternate_sign=False,
        norm=None,
        lowercase=False,
        token_pattern=r"(?u)\S+",
    )
    return vectorizer.transform(texts), windows


def no_empty_mask(split_name):
    frame, _, windows = load_split(split_name)
    frame_by_idx = frame.set_index("chrono_idx")
    mask = []
    for row in windows.itertuples(index=False):
        contains_empty = any(
            str(frame_by_idx.loc[chrono_idx, "content"]).strip() == ""
            for chrono_idx in range(int(row.start_chrono_idx), int(row.end_chrono_idx) + 1)
        )
        mask.append(not contains_empty)
    return np.asarray(mask, dtype=bool)


def choose_val_threshold(y_true, scores):
    candidates = np.unique(np.asarray(scores))
    candidates = np.concatenate((np.asarray([-np.inf]), candidates, np.asarray([np.inf])))
    best_threshold = 0.0
    best_f1 = -1.0
    for threshold in candidates:
        predicted = np.asarray(scores) >= threshold
        current = f1_score(y_true, predicted, zero_division=0)
        if current > best_f1:
            best_f1 = current
            best_threshold = float(threshold)
    return best_threshold


def metric_bundle(y_true, scores, threshold):
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    predicted = scores >= threshold
    precision = precision_score(y_true, predicted, zero_division=0)
    recall = recall_score(y_true, predicted, zero_division=0)
    f1 = f1_score(y_true, predicted, zero_division=0)
    try:
        auprc = average_precision_score(y_true, scores)
    except ValueError:
        auprc = 0.0
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "auprc": float(auprc),
        "random_positive_rate": float(y_true.mean()) if len(y_true) else 0.0,
    }


def bootstrap_ci(y_true, scores, threshold, resamples=BOOTSTRAP_RESAMPLES):
    rng = np.random.RandomState(RANDOM_SEED)
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    values = {name: [] for name in ("precision", "recall", "f1", "auprc")}
    for _ in range(resamples):
        indices = rng.randint(0, len(y_true), len(y_true))
        sample = metric_bundle(y_true[indices], scores[indices], threshold)
        for name in values:
            values[name].append(sample[name])
    output = {}
    for name, samples in values.items():
        lo, hi = np.percentile(samples, [2.5, 97.5])
        output[name] = {
            "ci95_low": float(lo),
            "ci95_high": float(hi),
        }
    return output


def add_ci(bundle, y_true, scores, threshold):
    bundle["ci95"] = bootstrap_ci(y_true, scores, threshold)
    return bundle


def evaluate_subset(y_true, scores, threshold):
    return add_ci(
        metric_bundle(y_true, scores, threshold),
        y_true,
        scores,
        threshold,
    )


def build_template_majority_scores(split_name):
    train_frame = pd.read_parquet(
        SPLITS_DIR / "train_raw.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "is_anomaly"],
    )
    train_ids = pd.read_parquet(
        PARSED_DIR / "train_templates.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "template_id"],
    ).set_index("chrono_idx")["template_id"]
    train_merged = train_frame.join(train_ids, on="chrono_idx")
    template_labels = {}
    for row in train_merged.itertuples(index=False):
        template_id = int(row.template_id)
        if template_id >= 0:
            template_labels.setdefault(template_id, [0, 0])
            template_labels[template_id][int(row.is_anomaly)] += 1
    majority = {
        template_id: 1 if counts[1] >= counts[0] else 0
        for template_id, counts in template_labels.items()
    }

    split, ids, windows = load_split(split_name)
    scores = []
    predicted_labels = []
    for row in windows.itertuples(index=False):
        predictions = [
            0 if int(ids.loc[chrono_idx]) < 0 else majority.get(int(ids.loc[chrono_idx]), 0)
            for chrono_idx in range(int(row.start_chrono_idx), int(row.end_chrono_idx) + 1)
        ]
        score = 1.0 if any(predictions) else 0.0
        scores.append(score)
        predicted_labels.append(score)
    y_true = windows["window_label"].to_numpy(dtype="int64")
    return np.asarray(scores), np.asarray(predicted_labels), y_true


def strata_assignment(split_name):
    _, template_ids, windows = load_split(split_name)
    strata = {"A": [], "B": [], "C": []}
    for row in windows.itertuples(index=False):
        unseen_flags = [
            int(template_ids.loc[chrono_idx] == -1)
            for chrono_idx in range(int(row.start_chrono_idx), int(row.end_chrono_idx) + 1)
        ]
        fraction = sum(unseen_flags) / len(unseen_flags)
        if fraction == 0:
            stratum = "A"
        elif fraction <= 0.5:
            stratum = "B"
        else:
            stratum = "C"
        strata[stratum].append(row.window_index)
    return strata


def time_bins(split_name, windows):
    split = pd.read_parquet(
        SPLITS_DIR / f"{split_name}_raw.parquet",
        engine="pyarrow",
        columns=["chrono_idx"],
    ).sort_values(["chrono_idx"], kind="mergesort")
    bins = []
    for bin_index in range(10):
        start = bin_index * len(split) // 10
        end = (bin_index + 1) * len(split) // 10
        chrono_start = int(split.iloc[start]["chrono_idx"])
        chrono_end = int(split.iloc[end - 1]["chrono_idx"])
        indices = windows[
            (windows["start_chrono_idx"] >= chrono_start)
            & (windows["end_chrono_idx"] <= chrono_end)
        ]["window_index"].tolist()
        bins.append((bin_index + 1, indices))
    return bins


def run_method(method_name, model_scores, y_true, val_threshold, split_name, windows, no_empty):
    report = {}

    def evaluate(name, indices):
        indices = np.asarray(indices, dtype="int64")
        if len(indices) == 0:
            return {"too_few_windows": True}
        positive_count = int(y_true[indices].sum())
        if name != "all_windows" and positive_count < 30:
            return {
                "positive_count": positive_count,
                "status": "too few positives",
            }
        bundle = evaluate_subset(
            y_true[indices],
            model_scores[name][indices] if isinstance(model_scores[name], np.ndarray) else model_scores[indices],
            val_threshold,
        )
        bundle["window_count"] = len(indices)
        bundle["positive_count"] = positive_count
        return bundle

    all_indices = np.arange(len(y_true))
    nonempty_indices = np.where(no_empty)[0]
    report["all_windows"] = evaluate("all_windows", all_indices)
    report["no_empty_windows"] = evaluate("all_windows", nonempty_indices)

    return report


def main():
    print("===== PHASE 3a CLASSICAL BASELINES =====")
    split_frames = {}
    window_frames = {}
    for split_name in ("train", "val", "test"):
        split_frames[split_name] = load_split(split_name)[0]
        window_frames[split_name] = load_split(split_name)[2]

    train_template_ids = pd.read_parquet(
        PARSED_DIR / "train_templates.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "template_id"],
    )
    train_template_set = set(
        train_template_ids["template_id"].unique().tolist()
    )
    template_columns = sorted(
        template_id for template_id in train_template_set if template_id >= 0
    ) + [-1, -2]

    r1 = {}
    r2_train_text = {}
    for split_name in ("train", "val", "test"):
        r1[split_name], window_frames[split_name] = build_r1(
            split_name,
            template_columns,
        )
        r2_matrix, _ = build_r2(split_name)
        r2_train_text[split_name] = r2_matrix

    r2_tfidf = TfidfTransformer()
    r2_train_tfidf = r2_tfidf.fit_transform(r2_train_text["train"])
    r2_val = r2_tfidf.transform(r2_train_text["val"])
    r2_test = r2_tfidf.transform(r2_train_text["test"])

    y_train = window_frames["train"]["window_label"].to_numpy(dtype="int64")
    y_val = window_frames["val"]["window_label"].to_numpy(dtype="int64")
    y_test = window_frames["test"]["window_label"].to_numpy(dtype="int64")

    methods = {}
    for method_name, train_features, val_features, test_features in (
        ("R1_template_counts", r1["train"], r1["val"], r1["test"]),
        ("R2_hashed_tfidf", r2_train_tfidf, r2_val, r2_test),
    ):
        print(f"Training LogisticRegression {method_name}...")
        model = LogisticRegression(
            class_weight="balanced",
            C=LR_C,
            max_iter=LR_MAX_ITER,
            random_state=RANDOM_SEED,
            solver="liblinear",
        )
        model.fit(train_features, y_train)
        val_scores = model.decision_function(val_features)
        test_scores = model.decision_function(test_features)
        threshold = choose_val_threshold(y_val, val_scores)
        print(f"{method_name}: selected val-only threshold={threshold:.12g}")
        methods[method_name] = {
            "threshold": threshold,
            "val_scores": val_scores,
            "test_scores": test_scores,
        }

    lookup_val_scores, _, lookup_val_y = build_template_majority_scores("val")
    lookup_test_scores, _, lookup_test_y = build_template_majority_scores("test")

    results = {}
    for method_name, state in methods.items():
        val_scores = state["val_scores"]
        test_scores = state["test_scores"]
        threshold = state["threshold"]
        results[method_name] = {
            "threshold": threshold,
            "val": {},
            "test": {},
        }
        for split_name, y_true, scores in (
            ("val", y_val, val_scores),
            ("test", y_test, test_scores),
        ):
            no_empty = no_empty_mask(split_name)
            all_idx = np.arange(len(y_true))
            noempty_idx = np.where(no_empty)[0]
            results[method_name][split_name]["all_windows"] = evaluate_subset(
                y_true,
                scores,
                threshold,
            )
            results[method_name][split_name]["all_windows"]["window_count"] = len(y_true)
            results[method_name][split_name]["all_windows"]["positive_count"] = int(y_true.sum())
            results[method_name][split_name]["no_empty_windows"] = evaluate_subset(
                y_true[noempty_idx],
                scores[noempty_idx],
                threshold,
            )
            results[method_name][split_name]["no_empty_windows"]["window_count"] = len(noempty_idx)
            results[method_name][split_name]["no_empty_windows"]["positive_count"] = int(y_true[noempty_idx].sum())

        if "test" in results[method_name]:
            strata = strata_assignment("test")
            results[method_name]["test"]["strata"] = {}
            no_empty = no_empty_mask("test")
            for stratum, indices in strata.items():
                indices = np.asarray(indices, dtype="int64")
                subset = indices < len(y_test)
                indices = indices[subset]
                positive_count = int(y_test[indices].sum())
                entry = (
                    evaluate_subset(y_test[indices], test_scores[indices], threshold)
                    if positive_count >= 30
                    else {
                        "positive_count": positive_count,
                        "status": "too few positives",
                    }
                )
                entry["window_count"] = len(indices)
                entry["positive_count"] = positive_count
                results[method_name]["test"]["strata"][stratum] = entry

                noempty_indices = indices[no_empty[indices]]
                positive_count_noempty = int(y_test[noempty_indices].sum())
                entry_noempty = (
                    evaluate_subset(
                        y_test[noempty_indices],
                        test_scores[noempty_indices],
                        threshold,
                    )
                    if positive_count_noempty >= 30
                    else {
                        "positive_count": positive_count_noempty,
                        "status": "too few positives",
                    }
                )
                entry_noempty["window_count"] = len(noempty_indices)
                entry_noempty["positive_count"] = positive_count_noempty
                results[method_name]["test"]["strata"][stratum]["no_empty"] = entry_noempty

            results[method_name]["test"]["time_bins"] = {}
            for bin_number, indices in time_bins("test", window_frames["test"]):
                indices = np.asarray(indices, dtype="int64")
                positive_count = int(y_test[indices].sum())
                entry = (
                    evaluate_subset(y_test[indices], test_scores[indices], threshold)
                    if positive_count >= 30
                    else {
                        "positive_count": positive_count,
                        "status": "too few positives",
                    }
                )
                entry["window_count"] = len(indices)
                entry["positive_count"] = positive_count
                results[method_name]["test"]["time_bins"][str(bin_number)] = entry

    results["template_majority_lookup"] = {
        "val": {},
        "test": {},
    }
    for split_name, y_true, scores in (
        ("val", lookup_val_y, lookup_val_scores),
        ("test", lookup_test_y, lookup_test_scores),
    ):
        no_empty = no_empty_mask(split_name)
        all_indices = np.arange(len(y_true))
        noempty_indices = np.where(no_empty)[0]
        results["template_majority_lookup"][split_name]["all_windows"] = evaluate_subset(
            y_true,
            scores,
            0.5,
        )
        results["template_majority_lookup"][split_name]["all_windows"]["window_count"] = len(y_true)
        results["template_majority_lookup"][split_name]["all_windows"]["positive_count"] = int(y_true.sum())
        results["template_majority_lookup"][split_name]["no_empty_windows"] = evaluate_subset(
            y_true[noempty_indices],
            scores[noempty_indices],
            0.5,
        )
        results["template_majority_lookup"][split_name]["no_empty_windows"]["window_count"] = len(noempty_indices)
        results["template_majority_lookup"][split_name]["no_empty_windows"]["positive_count"] = int(y_true[noempty_indices].sum())

    results["all_normal"] = {}
    for split_name, y_true in (("val", y_val), ("test", y_test)):
        scores = np.zeros(len(y_true))
        no_empty = no_empty_mask(split_name)
        noempty_indices = np.where(no_empty)[0]
        results["all_normal"][split_name] = {
            "all_windows": evaluate_subset(y_true, scores, 0.5),
            "no_empty_windows": evaluate_subset(y_true[noempty_indices], scores[noempty_indices], 0.5),
        }
        results["all_normal"][split_name]["all_windows"]["window_count"] = len(y_true)
        results["all_normal"][split_name]["all_windows"]["positive_count"] = int(y_true.sum())
        results["all_normal"][split_name]["no_empty_windows"]["window_count"] = len(noempty_indices)
        results["all_normal"][split_name]["no_empty_windows"]["positive_count"] = int(y_true[noempty_indices].sum())

    report = {
        "phase": "3a",
        "exploratory_val_test": True,
        "model_trained": True,
        "test_used_to_fit": False,
        "test_used_to_select_threshold": False,
        "classical_only": True,
        "random_seed": RANDOM_SEED,
        "lr_config": {
            "C": LR_C,
            "class_weight": "balanced",
            "max_iter": LR_MAX_ITER,
            "random_state": RANDOM_SEED,
        },
        "hash_n_features": FEATURE_HASH_N,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "results": results,
    }
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    output = PROCESSED_DIR / "phase3a_metrics.json"
    with open(output, "w", encoding="utf-8") as destination:
        json.dump(report, destination, indent=2)

    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
    names = ("R1_template_counts", "R2_hashed_tfidf", "template_majority_lookup", "all_normal")
    x = np.arange(len(names))
    width = 0.35
    val_f1 = []
    test_f1 = []
    for name in names:
        if name in methods:
            val_f1.append(results[name]["val"]["all_windows"]["f1"])
            test_f1.append(results[name]["test"]["all_windows"]["f1"])
        else:
            val_f1.append(results[name]["val"]["all_windows"]["f1"])
            test_f1.append(results[name]["test"]["all_windows"]["f1"])
    ax.bar(x - width / 2, val_f1, width, label="val F1")
    ax.bar(x + width / 2, test_f1, width, label="test F1")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("F1")
    ax.legend()
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figure = FIGURES_DIR / "phase3a_metrics.png"
    fig.savefig(figure, dpi=150)
    plt.close(fig)

    print(json.dumps(report, indent=2))
    print(f"Saved: {output}")
    print(f"Saved: {figure}")


if __name__ == "__main__":
    main()
