import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_score, recall_score, f1_score

from .config import (
    SPLITS_DIR,
    WINDOWS_DIR,
    PARSED_DIR,
    PROCESSED_DIR,
    FIGURES_DIR,
    NEURAL_SEEDS,
)


def read_seed_scores(variant, seed, split_name):
    return pd.read_parquet(
        PROCESSED_DIR / f"phase3b_scores_{variant}_seed{seed}_{split_name}.parquet",
        engine="pyarrow",
    ).sort_values(["window_id"], kind="mergesort")


def seed_average_scores(variant, split_name):
    frames = [
        read_seed_scores(variant, seed, split_name)
        for seed in NEURAL_SEEDS
    ]
    scores = np.mean(
        np.vstack([frame["score"].to_numpy(dtype="float64") for frame in frames]),
        axis=0,
    )
    return frames[0]["window_id"].tolist(), scores, frames[0]["label"].to_numpy(dtype="int64")


def choose_threshold(labels, scores):
    best_threshold = 0.0
    best_f1 = -1.0
    for threshold in np.unique(np.asarray(scores)):
        predicted = np.asarray(scores) >= threshold
        current = f1_score(labels, predicted, zero_division=0)
        if current > best_f1:
            best_f1 = current
            best_threshold = float(threshold)
    return best_threshold


def metric_bundle(labels, scores, threshold):
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    predicted = scores >= threshold
    return {
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "auprc": float(average_precision_score(labels, scores)),
        "random_positive_rate": float(labels.mean()) if len(labels) else 0.0,
        "positive_count": int(labels.sum()),
        "window_count": len(labels),
    }


def bootstrap_ci(labels, scores, threshold, resamples=1000):
    rng = np.random.RandomState(42)
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    values = {name: [] for name in ("f1", "auprc")}
    for _ in range(resamples):
        indices = rng.randint(0, len(labels), len(labels))
        bundle = metric_bundle(labels[indices], scores[indices], threshold)
        for name in values:
            values[name].append(bundle[name])
    return {
        name: {
            "ci95_low": float(np.percentile(samples, 2.5)),
            "ci95_high": float(np.percentile(samples, 97.5)),
        }
        for name, samples in values.items()
    }


def paired_bootstrap(labels, id_scores, tok_scores, id_threshold, tok_threshold, resamples=1000):
    rng = np.random.RandomState(42)
    labels = np.asarray(labels)
    id_scores = np.asarray(id_scores)
    tok_scores = np.asarray(tok_scores)
    diffs_f1 = []
    diffs_auprc = []
    for _ in range(resamples):
        indices = rng.randint(0, len(labels), len(labels))
        id_bundle = metric_bundle(labels[indices], id_scores[indices], id_threshold)
        tok_bundle = metric_bundle(labels[indices], tok_scores[indices], tok_threshold)
        diffs_f1.append(id_bundle["f1"] - tok_bundle["f1"])
        diffs_auprc.append(id_bundle["auprc"] - tok_bundle["auprc"])
    return {
        "f1_difference_ci95": {
            "ci95_low": float(np.percentile(diffs_f1, 2.5)),
            "ci95_high": float(np.percentile(diffs_f1, 97.5)),
        },
        "auprc_difference_ci95": {
            "ci95_low": float(np.percentile(diffs_auprc, 2.5)),
            "ci95_high": float(np.percentile(diffs_auprc, 97.5)),
        },
    }


def no_empty_indices(split_name, window_frame):
    split = pd.read_parquet(
        SPLITS_DIR / f"{split_name}_raw.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "content"],
    ).set_index("chrono_idx")
    keep = []
    for row in window_frame.itertuples(index=False):
        has_empty = any(
            str(split.loc[chrono_idx, "content"]).strip() == ""
            for chrono_idx in range(int(row.start_chrono_idx), int(row.end_chrono_idx) + 1)
        )
        keep.append(not has_empty)
    return np.asarray(keep, dtype=bool)


def strata_indices(split_name, window_frame):
    template_ids = pd.read_parquet(
        PARSED_DIR / f"{split_name}_templates.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "template_id"],
    ).set_index("chrono_idx")["template_id"]
    strata = {"A": [], "B": [], "C": []}
    for row in window_frame.itertuples(index=False):
        unseen = [
            int(template_ids.loc[chrono_idx] == -1)
            for chrono_idx in range(int(row.start_chrono_idx), int(row.end_chrono_idx) + 1)
        ]
        fraction = sum(unseen) / len(unseen)
        stratum = "A" if fraction == 0 else ("B" if fraction <= 0.5 else "C")
        strata[stratum].append(row.window_index)
    return strata


def time_bin_indices(split_name, window_frame):
    split = pd.read_parquet(
        SPLITS_DIR / f"{split_name}_raw.parquet",
        engine="pyarrow",
        columns=["chrono_idx"],
    ).sort_values(["chrono_idx"], kind="mergesort")
    bins = {}
    for bin_index in range(10):
        start = bin_index * len(split) // 10
        end = (bin_index + 1) * len(split) // 10
        chrono_start = int(split.iloc[start]["chrono_idx"])
        chrono_end = int(split.iloc[end - 1]["chrono_idx"])
        indices = window_frame[
            (window_frame["start_chrono_idx"] >= chrono_start)
            & (window_frame["end_chrono_idx"] <= chrono_end)
        ]["window_index"].to_numpy(dtype="int64")
        bins[str(bin_index + 1)] = indices
    return bins


def subset_metrics(labels, scores, threshold, noempty=None):
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    if noempty is not None:
        labels = labels[noempty]
        scores = scores[noempty]
    bundle = metric_bundle(labels, scores, threshold)
    bundle["ci95"] = bootstrap_ci(labels, scores, threshold)
    return bundle


def aggregate_one_variant(variant):
    val_ids, val_scores, val_labels = seed_average_scores(variant, "val")
    test_ids, test_scores, test_labels = seed_average_scores(variant, "test")
    threshold = choose_threshold(val_labels, val_scores)

    val_windows = pd.read_parquet(
        WINDOWS_DIR / "val_windows.parquet",
        engine="pyarrow",
    ).sort_values(["window_index"], kind="mergesort")
    test_windows = pd.read_parquet(
        WINDOWS_DIR / "test_windows.parquet",
        engine="pyarrow",
    ).sort_values(["window_index"], kind="mergesort")

    val_noempty = no_empty_indices("val", val_windows)
    test_noempty = no_empty_indices("test", test_windows)

    result = {
        "threshold": threshold,
        "val": {
            "all_windows": subset_metrics(val_labels, val_scores, threshold),
            "no_empty": subset_metrics(val_labels, val_scores, threshold, val_noempty),
        },
        "test": {
            "all_windows": subset_metrics(test_labels, test_scores, threshold),
            "no_empty": subset_metrics(test_labels, test_scores, threshold, test_noempty),
        },
    }

    strata = strata_indices("test", test_windows)
    result["test"]["strata"] = {}
    for stratum, indices in strata.items():
        indices = np.asarray(indices, dtype="int64")
        positive_count = int(test_labels[indices].sum())
        entry = (
            subset_metrics(test_labels[indices], test_scores[indices], threshold)
            if positive_count >= 30
            else {
                "positive_count": positive_count,
                "window_count": len(indices),
                "status": "too few positives",
            }
        )
        noempty_indices = test_noempty[indices]
        positive_noempty = int(test_labels[indices][noempty_indices].sum())
        entry["no_empty"] = (
            subset_metrics(
                test_labels[indices],
                test_scores[indices],
                threshold,
                noempty_indices,
            )
            if positive_noempty >= 30
            else {
                "positive_count": positive_noempty,
                "window_count": int(noempty_indices.sum()),
                "status": "too few positives",
            }
        )
        result["test"]["strata"][stratum] = entry

    bins = time_bin_indices("test", test_windows)
    result["test"]["time_bins"] = {}
    for bin_name, indices in bins.items():
        indices = np.asarray(indices, dtype="int64")
        positive_count = int(test_labels[indices].sum())
        entry = (
            subset_metrics(test_labels[indices], test_scores[indices], threshold)
            if positive_count >= 30
            else {
                "positive_count": positive_count,
                "window_count": len(indices),
                "status": "too few positives",
            }
        )
        noempty_indices = test_noempty[indices]
        positive_noempty = int(test_labels[indices][noempty_indices].sum())
        entry["no_empty"] = (
            subset_metrics(
                test_labels[indices],
                test_scores[indices],
                threshold,
                noempty_indices,
            )
            if positive_noempty >= 30
            else {
                "positive_count": positive_noempty,
                "window_count": int(noempty_indices.sum()),
                "status": "too few positives",
            }
        )
        result["test"]["time_bins"][bin_name] = entry
    return result


def main():
    id_result = aggregate_one_variant("ID")
    tok_result = aggregate_one_variant("TOK")

    id_ids, id_test_scores, id_test_labels = seed_average_scores("ID", "test")
    tok_ids, tok_test_scores, tok_test_labels = seed_average_scores("TOK", "test")
    assert id_ids == tok_ids
    paired = paired_bootstrap(
        id_test_labels,
        id_test_scores,
        tok_test_scores,
        id_result["threshold"],
        tok_result["threshold"],
    )

    test_windows = pd.read_parquet(
        WINDOWS_DIR / "test_windows.parquet",
        engine="pyarrow",
    ).sort_values(["window_index"], kind="mergesort")
    paired["strata"] = {}
    strata = strata_indices("test", test_windows)
    for stratum, indices in strata.items():
        indices = np.asarray(indices, dtype="int64")
        positive_count = int(id_test_labels[indices].sum())
        paired["strata"][stratum] = (
            paired_bootstrap(
                id_test_labels[indices],
                id_test_scores[indices],
                tok_test_scores[indices],
                id_result["threshold"],
                tok_result["threshold"],
            )
            if positive_count >= 30
            else {
                "positive_count": positive_count,
                "status": "too few positives",
            }
        )

    # Reconstruct per-seed metrics from the persisted val/test scores.
    per_seed = {}
    seed_summary = {}
    for variant in ("ID", "TOK"):
        per_seed[variant] = {}
        seed_values = {}
        for seed in NEURAL_SEEDS:
            val_frame = read_seed_scores(variant, seed, "val")
            test_frame = read_seed_scores(variant, seed, "test")
            val_labels = val_frame["label"].to_numpy(dtype="int64")
            val_scores = val_frame["score"].to_numpy(dtype="float64")
            test_labels = test_frame["label"].to_numpy(dtype="int64")
            test_scores = test_frame["score"].to_numpy(dtype="float64")
            threshold = choose_threshold(val_labels, val_scores)
            per_seed[variant][str(seed)] = {
                "threshold": threshold,
                "val": metric_bundle(val_labels, val_scores, threshold),
                "test": metric_bundle(test_labels, test_scores, threshold),
            }
        seed_summary[variant] = {}
        for split_name in ("val", "test"):
            metric_names = ("precision", "recall", "f1", "auprc")
            seed_summary[variant][split_name] = {}
            for name in metric_names:
                samples = [
                    per_seed[variant][str(seed)][split_name][name]
                    for seed in NEURAL_SEEDS
                ]
                seed_summary[variant][split_name][name] = {
                    "mean": float(np.mean(samples)),
                    "sd": float(np.std(samples, ddof=1)) if len(samples) > 1 else 0.0,
                }

    report = {
        "phase": "3b",
        "status": "completed",
        "per_seed": per_seed,
        "seed_summary": seed_summary,
        "seed_averaged": {
            "ID": id_result,
            "TOK": tok_result,
        },
        "paired_test_id_vs_tok": paired,
        "r1_r2_side_by_side": json.load(
            open(PROCESSED_DIR / "phase3a_metrics.json", "r", encoding="utf-8")
        )["results"],
    }
    with open(PROCESSED_DIR / "phase3b_metrics.json", "w", encoding="utf-8") as destination:
        json.dump(report, destination, indent=2)

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    names = ("R1", "R2", "ID", "TOK")
    baselines = json.load(open(PROCESSED_DIR / "phase3a_metrics.json", "r", encoding="utf-8"))["results"]
    test_f1 = [
        baselines["R1_template_counts"]["test"]["all_windows"]["f1"],
        baselines["R2_hashed_tfidf"]["test"]["all_windows"]["f1"],
        id_result["test"]["all_windows"]["f1"],
        tok_result["test"]["all_windows"]["f1"],
    ]
    test_auprc = [
        baselines["R1_template_counts"]["test"]["all_windows"]["auprc"],
        baselines["R2_hashed_tfidf"]["test"]["all_windows"]["auprc"],
        id_result["test"]["all_windows"]["auprc"],
        tok_result["test"]["all_windows"]["auprc"],
    ]
    x = np.arange(len(names))
    ax.bar(x - 0.18, test_f1, 0.36, label="test F1")
    ax.bar(x + 0.18, test_auprc, 0.36, label="test AUPRC")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.legend()
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "phase3b_metrics.png", dpi=150)
    plt.close(fig)

    print(json.dumps(report, indent=2))
    print(f"Saved: {PROCESSED_DIR / 'phase3b_metrics.json'}")
    print(f"Saved: {FIGURES_DIR / 'phase3b_metrics.png'}")


if __name__ == "__main__":
    main()
