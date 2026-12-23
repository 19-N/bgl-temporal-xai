import json
import math
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from .config import (
    EXPLANATION_BOOTSTRAP_RESAMPLES,
    EXPLANATION_K_VALUES,
    EXPLANATION_LOO_METRIC,
    EXPLANATION_RANDOM_DRAWS,
    EXPLANATION_RANDOM_SEED,
    EXPLANATION_TIE_BREAK,
    FIGURES_DIR,
    NEURAL_SEEDS,
    PARSED_DIR,
    PROCESSED_DIR,
    SPLITS_DIR,
    TORCH_CPU_THREADS,
    WINDOWS_DIR,
)
from .phase3b_aggregate import choose_threshold, read_seed_scores
from .phase3b_train import (
    IDWindowEncoder,
    TOKWindowEncoder,
    WindowDataset,
)
from .phase3c_debug import (
    cached_id_pooled_logits,
    cached_per_message_embeddings,
    cached_pooled_logits,
)


VARIANTS = ("ID", "TOK")
SPLITS = ("val", "test")
SEEDS = tuple(NEURAL_SEEDS)
METHODS = ("ATT", "LOO", "LOO_EMPTY", "RAND")
POPULATION_MIXED = "mixed_primary"
POPULATION_REFERENCE = "all_positive_reference_seed42"
ESTIMATE_PATH = PROCESSED_DIR / "phase3c_run_progress.json"
METRICS_PATH = PROCESSED_DIR / "phase3c_metrics.json"
CSV_PATH = PROCESSED_DIR / "phase3c_metrics.csv"
FIGURE_PATH = FIGURES_DIR / "phase3c_metrics.png"


def score_path(variant, seed, split_name):
    return PROCESSED_DIR / (
        f"phase3c_scores_{variant}_seed{seed}_{split_name}.parquet"
    )


def unit_metrics_path(variant, seed, split_name):
    return PROCESSED_DIR / (
        f"phase3c_unit_metrics_{variant}_seed{seed}_{split_name}.json"
    )


def metric_value(value):
    if value is None:
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def tie_share(scores):
    values = np.asarray(scores)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("Tie analysis requires a non-empty 1D score array.")
    _, counts = np.unique(values, return_counts=True)
    maximum_count = int(np.count_nonzero(values == np.max(values)))
    return {
        "full_tie": bool(len(counts) == 1),
        "top1_tied": bool(maximum_count > 1),
    }


def _tie_groups(scores):
    values = np.asarray(scores, dtype="float64")
    order = np.argsort(-values, kind="mergesort")
    groups = []
    cursor = 0
    while cursor < len(order):
        end = cursor + 1
        score = values[order[cursor]]
        while end < len(order) and values[order[end]] == score:
            end += 1
        groups.append(order[cursor:end])
        cursor = end
    return groups


def _expected_random_tie_metrics(scores, anomaly_mask):
    mask = np.asarray(anomaly_mask, dtype=bool)
    if mask.ndim != 1 or len(mask) != len(scores) or mask.size == 0:
        raise ValueError("Scores and anomaly mask must be non-empty 1D arrays of equal size.")
    total = int(mask.size)
    anomalous = int(mask.sum())
    output = {"HR@1": 0.0, "HR@3": 0.0, "HR@5": 0.0, "MRR": 0.0}
    if anomalous == 0:
        return output

    groups = _tie_groups(scores)
    for k in (1, 3, 5):
        slots_left = k
        no_hit_probability = 1.0
        for group in groups:
            if slots_left <= 0:
                break
            group_size = len(group)
            group_anomalies = int(mask[group].sum())
            examined = min(slots_left, group_size)
            if group_anomalies:
                no_hit_probability *= (
                    math.comb(group_size - group_anomalies, examined)
                    / math.comb(group_size, examined)
                    if examined <= group_size - group_anomalies
                    else 0.0
                )
            slots_left -= examined
        output[f"HR@{k}"] = 1.0 - no_hit_probability

    rank_before_group = 0
    survival = 1.0
    expected_mrr = 0.0
    for group in groups:
        group_size = len(group)
        group_anomalies = int(mask[group].sum())
        if group_anomalies:
            denominator = math.comb(group_size, group_anomalies)
            for offset in range(group_size - group_anomalies + 1):
                first_hit_probability = (
                    math.comb(group_size - offset - 1, group_anomalies - 1)
                    / denominator
                )
                expected_mrr += (
                    survival
                    * first_hit_probability
                    / (rank_before_group + offset + 1)
                )
            break
        rank_before_group += group_size
    output["MRR"] = expected_mrr
    return output


def localization_for_ranking(scores, anomaly_mask):
    scores = np.asarray(scores, dtype="float64")
    mask = np.asarray(anomaly_mask, dtype=bool)
    if len(scores) != len(mask) or not len(scores):
        raise ValueError("Scores and anomaly mask must have equal non-zero lengths.")
    order = np.lexsort((np.arange(len(scores)), -scores))
    hit_ranks = np.flatnonzero(mask[order])
    first_rank = int(hit_ranks[0]) if len(hit_ranks) else None
    earlier = {
        "HR@1": float(first_rank is not None and first_rank < 1),
        "HR@3": float(first_rank is not None and first_rank < 3),
        "HR@5": float(first_rank is not None and first_rank < 5),
        "MRR": 0.0 if first_rank is None else 1.0 / (first_rank + 1),
    }
    return {
        "earlier_position": earlier,
        "random_tie_expected": _expected_random_tie_metrics(scores, mask),
    }


def analytic_random_localization(anomaly_mask):
    mask = np.asarray(anomaly_mask, dtype=bool)
    return _expected_random_tie_metrics(np.zeros(mask.size), mask)


def random_tie_localization_simulation(scores, anomaly_mask, draws=20000, seed=42):
    groups = _tie_groups(scores)
    mask = np.asarray(anomaly_mask, dtype=bool)
    rng = np.random.RandomState(seed)
    totals = {"HR@1": 0.0, "HR@3": 0.0, "HR@5": 0.0, "MRR": 0.0}
    for _ in range(draws):
        order = np.concatenate([
            rng.permutation(group) if len(group) > 1 else group
            for group in groups
        ])
        hits = np.flatnonzero(mask[order])
        first = int(hits[0]) if len(hits) else None
        totals["HR@1"] += float(first is not None and first < 1)
        totals["HR@3"] += float(first is not None and first < 3)
        totals["HR@5"] += float(first is not None and first < 5)
        totals["MRR"] += 0.0 if first is None else 1.0 / (first + 1)
    return {key: value / draws for key, value in totals.items()}


def unit_file_is_complete(score_file, metrics_file, expected_window_ids, expected_methods):
    if not score_file.exists() or not metrics_file.exists():
        return False
    try:
        scores = pd.read_parquet(score_file, engine="pyarrow")
        if list(scores.columns) != ["window_id", "method", "position", "score"]:
            return False
        expected_ids = set(str(value) for value in expected_window_ids)
        if set(scores["window_id"].astype(str)) != expected_ids:
            return False
        if set(scores["method"].astype(str)) != set(expected_methods):
            return False
        if scores.duplicated(["window_id", "method", "position"]).any():
            return False
        if len(scores) != len(expected_ids) * len(expected_methods) * 100:
            return False
        position_sets = scores.groupby(["window_id", "method"])["position"].agg(
            lambda values: tuple(sorted(int(value) for value in values))
        )
        expected_positions = tuple(range(100))
        if any(positions != expected_positions for positions in position_sets):
            return False
        saved = json.loads(metrics_file.read_text(encoding="utf-8"))
        if set(saved.get("window_ids", [])) != expected_ids:
            return False
        return len(saved.get("window_results", [])) == len(expected_ids)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def accumulate_model_elapsed(elapsed_by_model, model_key, elapsed, resumed):
    if not resumed:
        elapsed_by_model[model_key] = (
            elapsed_by_model.get(model_key, 0.0) + elapsed
        )
    return elapsed_by_model


def choose_val_threshold_from_saved(variant, seed):
    metrics = json.loads(
        (PROCESSED_DIR / "phase3b_metrics.json").read_text(encoding="utf-8")
    )
    threshold = float(metrics["per_seed"][variant][str(seed)]["threshold"])
    val = read_seed_scores(variant, seed, "val")
    if not np.isfinite(threshold):
        raise ValueError(f"Non-finite frozen val threshold for {variant} seed {seed}.")
    recomputed = choose_threshold(
        val["label"].to_numpy(dtype="int64"),
        val["score"].to_numpy(dtype="float64"),
    )
    if threshold != recomputed:
        raise AssertionError(
            f"Saved {variant} seed {seed} threshold does not match val scores."
        )
    return threshold


def load_model(variant, seed, id_vocab_size):
    model = (
        IDWindowEncoder(id_vocab_size)
        if variant == "ID"
        else TOKWindowEncoder()
    )
    state = torch.load(
        PROCESSED_DIR / "models" / f"{variant.lower()}_seed{seed}.pt",
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(state)
    model.eval()
    if model.training or model.dropout.training:
        raise RuntimeError("Explanation inference requires eval mode and dropout off.")
    return model


def cached_window_embeddings(model, variant, messages):
    if variant == "ID":
        with torch.no_grad():
            return model.embedding(messages)
    return cached_per_message_embeddings(model, messages)[0]


def cached_logit_and_attention(model, variant, embeddings):
    if variant == "ID":
        encoded, attention_logits, weights, pooled, logits = (
            cached_id_pooled_logits(model, embeddings)
        )
    else:
        encoded, attention_logits, weights, pooled, logits = cached_pooled_logits(
            model,
            embeddings.unsqueeze(0),
        )
    return (
        float(logits[0].item()),
        weights[0].detach().cpu().numpy().astype("float64"),
    )


def cached_sequence_logit(model, variant, embeddings):
    if variant == "ID":
        return float(cached_id_pooled_logits(model, embeddings)[-1][0].item())
    return float(
        cached_pooled_logits(model, embeddings.unsqueeze(0))[-1][0].item()
    )


def empty_message_embedding(model, variant):
    if variant == "ID":
        return model.embedding(torch.tensor([1], dtype=torch.long))[0]
    return model.embedding_bag(
        torch.zeros(1, dtype=torch.long),
        torch.zeros(1, dtype=torch.long),
    )[0]


def selected_logit(model, variant, embeddings, selected_positions):
    indices = torch.as_tensor(selected_positions, dtype=torch.long)
    selected = embeddings.index_select(0, indices)
    return cached_sequence_logit(model, variant, selected)


def complement_positions(length, selected_positions):
    selected = set(int(position) for position in selected_positions)
    return [position for position in range(length) if position not in selected]


def deterministic_top_k(scores, k):
    scores = np.asarray(scores, dtype="float64")
    return np.lexsort((np.arange(len(scores)), -scores))[:k].astype(int).tolist()


def build_random_subsets(window_indices):
    rng = np.random.RandomState(EXPLANATION_RANDOM_SEED)
    result = {}
    for window_index in sorted(int(value) for value in window_indices):
        result[window_index] = {}
        for k in EXPLANATION_K_VALUES:
            result[window_index][int(k)] = [
                sorted(
                    int(position)
                    for position in rng.choice(100, size=int(k), replace=False)
                )
                for _ in range(EXPLANATION_RANDOM_DRAWS)
            ]
    return result


def compute_faithfulness(model, variant, embeddings, full_logit, attention, loo, anomaly_mask, random_sets):
    baseline_values = {}
    for k in EXPLANATION_K_VALUES:
        random_comp = []
        random_suff = []
        for random_positions in random_sets[int(k)]:
            random_deleted = selected_logit(
                model,
                variant,
                embeddings,
                complement_positions(len(embeddings), random_positions),
            )
            random_only = selected_logit(
                model,
                variant,
                embeddings,
                random_positions,
            )
            random_comp.append(full_logit - random_deleted)
            random_suff.append(full_logit - random_only)

        oracle_positions = np.flatnonzero(anomaly_mask)[: int(k)].tolist()
        oracle_deleted = selected_logit(
            model,
            variant,
            embeddings,
            complement_positions(len(embeddings), oracle_positions),
        )
        oracle_only = selected_logit(
            model,
            variant,
            embeddings,
            oracle_positions,
        )
        baseline_values[str(k)] = {
            "random_k": {
                "comprehensiveness": float(np.mean(random_comp)),
                "sufficiency": float(np.mean(random_suff)),
                "draws": len(random_comp),
            },
            "oracle_first_anomalous": {
                "comprehensiveness": full_logit - oracle_deleted,
                "sufficiency": full_logit - oracle_only,
                "selected_count": len(oracle_positions),
            },
        }

    output = {}
    for method, ranking_scores in (("ATT", attention), ("LOO", loo)):
        output[method] = {}
        for k in EXPLANATION_K_VALUES:
            top = deterministic_top_k(ranking_scores, int(k))
            deleted_logit = selected_logit(
                model,
                variant,
                embeddings,
                complement_positions(len(embeddings), top),
            )
            sufficient_logit = selected_logit(model, variant, embeddings, top)
            method_values = {
                "comprehensiveness": full_logit - deleted_logit,
                "sufficiency": full_logit - sufficient_logit,
                "selected_count": len(top),
            }
            output[method][str(k)] = {
                "method_topk": method_values,
                **baseline_values[str(k)],
            }
    return output


def flatten_window_metrics(record):
    values = {}
    for method, details in record["localization"].items():
        for mode in ("earlier_position", "random_tie_expected", "analytic_random"):
            for name, value in details[mode].items():
                values[f"localization|{method}|{mode}|{name}"] = float(value)
        for name, value in details["improvement_over_random"].items():
            values[f"localization|{method}|improvement_over_random|{name}"] = float(value)
        for name, value in details["random_tie_improvement_over_random"].items():
            values[
                f"localization|{method}|random_tie_improvement_over_random|{name}"
            ] = float(value)
        values[f"tie|{method}|full_tie"] = float(details["tie"]["full_tie"])
        values[f"tie|{method}|top1_tied"] = float(details["tie"]["top1_tied"])

    for method, k_values in record["faithfulness"].items():
        for k, categories in k_values.items():
            for category, measures in categories.items():
                for name, value in measures.items():
                    if name in ("selected_count", "draws"):
                        continue
                    values[f"faithfulness|{method}|{k}|{category}|{name}"] = float(value)
    values["agreement|spearman_rho"] = (
        record["agreement"]["spearman_rho"]
    )
    values["agreement|jaccard_top3"] = float(record["agreement"]["jaccard_top3"])
    return values


def make_window_metrics(
    window_id,
    window_label,
    anomaly_mask,
    has_empty,
    stratum,
    detected,
    attention,
    loo,
    loo_empty,
    random_sets,
    faithfulness,
):
    anomaly_mask = np.asarray(anomaly_mask, dtype=bool)
    random_scores = np.full(len(anomaly_mask), 1.0 / len(anomaly_mask))
    method_scores = {
        "ATT": np.asarray(attention, dtype="float64"),
        "LOO": np.asarray(loo, dtype="float64"),
        "RAND": random_scores,
    }
    if loo_empty is not None:
        method_scores["LOO_EMPTY"] = np.asarray(loo_empty, dtype="float64")

    analytic_random = analytic_random_localization(anomaly_mask)
    localization = {}
    for method, scores in method_scores.items():
        tie = tie_share(scores)
        ranked = localization_for_ranking(scores, anomaly_mask)
        localization[method] = {
            "earlier_position": ranked["earlier_position"],
            "random_tie_expected": ranked["random_tie_expected"],
            "analytic_random": analytic_random,
            "improvement_over_random": {
                name: ranked["earlier_position"][name] - analytic_random[name]
                for name in analytic_random
            },
            "random_tie_improvement_over_random": {
                name: ranked["random_tie_expected"][name] - analytic_random[name]
                for name in analytic_random
            },
            "tie": tie,
        }

    agreement = {
        "spearman_rho": None,
        "jaccard_top3": 0.0,
    }
    if np.ptp(method_scores["ATT"]) > 0 and np.ptp(method_scores["LOO"]) > 0:
        rho = float(spearmanr(method_scores["ATT"], method_scores["LOO"]).statistic)
        agreement["spearman_rho"] = metric_value(rho)
    att_top = set(deterministic_top_k(method_scores["ATT"], 3))
    loo_top = set(deterministic_top_k(method_scores["LOO"], 3))
    union = att_top | loo_top
    agreement["jaccard_top3"] = len(att_top & loo_top) / len(union) if union else 1.0

    record = {
        "window_id": str(window_id),
        "window_label": int(window_label),
        "anomalous_message_count": int(anomaly_mask.sum()),
        "has_empty": bool(has_empty),
        "stratum": stratum,
        "detected": bool(detected),
        "localization": localization,
        "faithfulness": faithfulness,
        "agreement": agreement,
    }
    record["flat_metrics"] = flatten_window_metrics(record)
    return record


def read_split_inputs(split_name):
    windows = pd.read_parquet(
        WINDOWS_DIR / f"{split_name}_windows.parquet",
        engine="pyarrow",
    ).sort_values("window_index", kind="mergesort").reset_index(drop=True)
    mixed = pd.read_parquet(
        WINDOWS_DIR / f"mixed_window_ids_{split_name}.parquet",
        engine="pyarrow",
        columns=["window_id"],
    )
    mixed_ids = set(mixed["window_id"].astype(str))
    all_positive_ids = set(
        windows.loc[windows["window_label"] == 1, "window_id"].astype(str)
    )
    if not mixed_ids.issubset(all_positive_ids):
        raise AssertionError(f"{split_name} mixed windows are not all positive.")
    raw = pd.read_parquet(
        SPLITS_DIR / f"{split_name}_raw.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "is_anomaly"],
    ).set_index("chrono_idx")
    anomaly_by_idx = raw["is_anomaly"]
    content = pd.read_parquet(
        SPLITS_DIR / f"{split_name}_raw.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "content"],
    ).set_index("chrono_idx")["content"]
    template_ids = pd.read_parquet(
        PARSED_DIR / f"{split_name}_templates.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "template_id"],
    ).set_index("chrono_idx")["template_id"]

    annotations = {}
    for row in windows.itertuples(index=False):
        chrono_indices = range(
            int(row.start_chrono_idx),
            int(row.end_chrono_idx) + 1,
        )
        mask = np.asarray(
            [int(anomaly_by_idx.loc[index]) == 1 for index in chrono_indices],
            dtype=bool,
        )
        has_empty = any(
            str(content.loc[index]).strip() == ""
            for index in range(
                int(row.start_chrono_idx),
                int(row.end_chrono_idx) + 1,
            )
        )
        unseen_count = sum(
            int(template_ids.loc[index]) == -1
            for index in range(
                int(row.start_chrono_idx),
                int(row.end_chrono_idx) + 1,
            )
        )
        unseen_fraction = unseen_count / len(mask)
        stratum = (
            "A" if unseen_fraction == 0
            else ("B" if unseen_fraction <= 0.5 else "C")
        )
        annotations[str(row.window_id)] = {
            "mask": mask,
            "has_empty": bool(has_empty),
            "stratum": stratum,
            "label": int(row.window_label),
            "window_index": int(row.window_index),
        }
    return windows, mixed_ids, all_positive_ids, annotations


def saved_probability_map(variant, seed, split_name):
    frame = read_seed_scores(variant, seed, split_name)
    return {
        str(row.window_id): (float(row.score), int(row.label))
        for row in frame.itertuples(index=False)
    }


def compute_one_window(
    model,
    variant,
    messages,
    anomaly_mask,
    window_id,
    window_label,
    has_empty,
    stratum,
    detected,
    random_sets,
    include_loo_empty,
):
    with torch.no_grad():
        embeddings = cached_window_embeddings(model, variant, messages)
        full_logit, attention = cached_logit_and_attention(
            model,
            variant,
            embeddings,
        )
        loo = np.empty(len(embeddings), dtype="float64")
        for position in range(len(embeddings)):
            shortened = torch.cat(
                (embeddings[:position], embeddings[position + 1 :]),
                dim=0,
            )
            loo[position] = full_logit - cached_sequence_logit(
                model,
                variant,
                shortened,
            )

        loo_empty = None
        if include_loo_empty:
            empty_embedding = empty_message_embedding(model, variant)
            loo_empty = np.empty(len(embeddings), dtype="float64")
            for position in range(len(embeddings)):
                replaced = embeddings.clone()
                replaced[position] = empty_embedding
                loo_empty[position] = full_logit - cached_sequence_logit(
                    model,
                    variant,
                    replaced,
                )

        faithfulness = compute_faithfulness(
            model,
            variant,
            embeddings,
            full_logit,
            attention,
            loo,
            anomaly_mask,
            random_sets,
        )

    result = make_window_metrics(
        window_id,
        window_label,
        anomaly_mask,
        has_empty,
        stratum,
        detected,
        attention,
        loo,
        loo_empty,
        random_sets,
        faithfulness,
    )
    score_rows = []
    method_scores = {
        "ATT": attention,
        "LOO": loo,
        "RAND": np.full(len(embeddings), 1.0 / len(embeddings)),
    }
    if loo_empty is not None:
        method_scores["LOO_EMPTY"] = loo_empty
    for method in METHODS:
        if method not in method_scores:
            continue
        score_rows.extend(
            {
                "window_id": str(window_id),
                "method": method,
                "position": int(position),
                "score": float(score),
            }
            for position, score in enumerate(method_scores[method])
        )
    return result, score_rows


def atomic_write_json(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def atomic_write_parquet(frame, path):
    path = Path(path)
    temporary = path.with_name(path.stem + ".tmp.parquet")
    frame.to_parquet(temporary, index=False, engine="pyarrow")
    os.replace(temporary, path)


def unit_expected_ids(seed, split_name, mixed_ids, positive_ids):
    return (
        positive_ids
        if int(seed) == 42
        else mixed_ids
    )


def compute_unit(
    variant,
    seed,
    split_name,
    model,
    dataset,
    window_frame,
    selected_ids,
    mixed_ids,
    annotations,
    threshold,
    saved_scores,
    random_sets,
    progress_callback=None,
):
    index_by_id = {
        str(row.window_id): index
        for index, row in enumerate(window_frame.itertuples(index=False))
    }
    ordered_ids = sorted(
        selected_ids,
        key=lambda window_id: annotations[window_id]["window_index"],
    )
    expected_methods = (
        ("ATT", "LOO", "LOO_EMPTY", "RAND")
        if int(seed) == 42
        else ("ATT", "LOO", "RAND")
    )
    score_rows = []
    window_results = []
    started = time.perf_counter()
    for local_index, window_id in enumerate(ordered_ids, start=1):
        dataset_index = index_by_id[window_id]
        messages, _, _ = dataset[dataset_index]
        annotation = annotations[window_id]
        saved_probability, saved_label = saved_scores[window_id]
        if int(saved_label) != int(annotation["label"]):
            raise AssertionError(f"Saved-score label mismatch for {window_id}.")
        detected = bool(saved_probability > threshold)
        window_random_sets = random_sets[annotation["window_index"]]
        record, rows = compute_one_window(
            model=model,
            variant=variant,
            messages=messages,
            anomaly_mask=annotation["mask"],
            window_id=window_id,
            window_label=annotation["label"],
            has_empty=annotation["has_empty"],
            stratum=annotation["stratum"],
            detected=detected,
            random_sets=window_random_sets,
            include_loo_empty=(int(seed) == 42),
        )
        record["detector_probability"] = saved_probability
        record["threshold_source"] = "saved Phase 3b val threshold"
        record["is_mixed_primary"] = window_id in mixed_ids
        window_results.append(record)
        score_rows.extend(rows)
        if progress_callback is not None:
            progress_callback(local_index, len(ordered_ids))
    elapsed = time.perf_counter() - started
    return {
        "variant": variant,
        "seed": int(seed),
        "split": split_name,
        "population": (
            POPULATION_REFERENCE if int(seed) == 42 else POPULATION_MIXED
        ),
        "threshold": float(threshold),
        "threshold_source": "phase3b_metrics.json per_seed val threshold",
        "window_ids": ordered_ids,
        "window_results": window_results,
        "elapsed_seconds": elapsed,
        "expected_methods": list(expected_methods),
        "selected_window_count": len(ordered_ids),
        "mixed_window_count_in_unit": sum(
            window_id in mixed_ids for window_id in ordered_ids
        ),
        "detected_mixed_count": sum(
            row["detected"] for row in window_results if row["is_mixed_primary"]
        ),
        "detected_mixed_share": (
            sum(row["detected"] for row in window_results if row["is_mixed_primary"])
            / max(1, sum(row["is_mixed_primary"] for row in window_results))
        ),
    }, score_rows


def commit_unit(score_file, metrics_file, metrics_payload, score_rows):
    score_frame = pd.DataFrame(
        score_rows,
        columns=["window_id", "method", "position", "score"],
    ).sort_values(
        ["window_id", "method", "position"],
        kind="mergesort",
    ).reset_index(drop=True)
    atomic_write_json(metrics_file, metrics_payload)
    atomic_write_parquet(score_frame, score_file)


def load_or_compute_unit(
    variant,
    seed,
    split_name,
    model,
    dataset,
    windows,
    mixed_ids,
    positive_ids,
    annotations,
    threshold,
    saved_scores,
    random_sets,
    progress_callback=None,
):
    expected_ids = unit_expected_ids(seed, split_name, mixed_ids, positive_ids)
    score_file = score_path(variant, seed, split_name)
    metrics_file = unit_metrics_path(variant, seed, split_name)
    expected_methods = (
        ("ATT", "LOO", "LOO_EMPTY", "RAND")
        if int(seed) == 42
        else ("ATT", "LOO", "RAND")
    )
    if unit_file_is_complete(
        score_file,
        metrics_file,
        expected_ids,
        expected_methods,
    ):
        saved = json.loads(metrics_file.read_text(encoding="utf-8"))
        print(
            f"RESUME skip complete unit {variant}/seed{seed}/{split_name}",
            flush=True,
        )
        return saved, True

    print(
        f"START unit {variant}/seed{seed}/{split_name}: "
        f"{len(expected_ids)} windows",
        flush=True,
    )
    payload, score_rows = compute_unit(
        variant,
        seed,
        split_name,
        model,
        dataset,
        windows,
        expected_ids,
        mixed_ids,
        annotations,
        threshold,
        saved_scores,
        random_sets,
        progress_callback=progress_callback,
    )
    if set(payload["window_ids"]) != set(expected_ids):
        raise AssertionError("Unit did not compute every required window.")
    commit_unit(score_file, metrics_file, payload, score_rows)
    print(
        f"FINISH unit {variant}/seed{seed}/{split_name}: "
        f"{payload['elapsed_seconds']:.2f}s",
        flush=True,
    )
    return payload, False


def recompute_runtime_estimate():
    previous = json.loads(
        (PROCESSED_DIR / "phase3c_debug3_report.json").read_text(
            encoding="utf-8"
        )
    )
    calibration = previous["task_d_calibrations"]
    counts = {}
    mixed_total = 0
    positive_total = 0
    for split_name in SPLITS:
        windows = pd.read_parquet(
            WINDOWS_DIR / f"{split_name}_windows.parquet",
            engine="pyarrow",
            columns=["window_id", "window_label"],
        )
        mixed = pd.read_parquet(
            WINDOWS_DIR / f"mixed_window_ids_{split_name}.parquet",
            engine="pyarrow",
            columns=["window_id"],
        )
        positive_ids = set(
            windows.loc[windows["window_label"] == 1, "window_id"].astype(str)
        )
        mixed_ids = set(mixed["window_id"].astype(str))
        if not mixed_ids.issubset(positive_ids):
            raise AssertionError("Mixed IDs must be a subset of positive windows.")
        counts[split_name] = {
            "mixed_windows": len(mixed_ids),
            "all_positive_windows": len(positive_ids),
            "seed42_reference_extra_windows": len(positive_ids - mixed_ids),
        }
        mixed_total += len(mixed_ids)
        positive_total += len(positive_ids)

    regular_units = 3 * mixed_total + (positive_total - mixed_total)
    loo_empty_units = positive_total
    per_variant = {}
    total_seconds = 0.0
    total_calls = 0
    for variant in VARIANTS:
        measured = calibration[variant]["measured_seconds_per_window"]
        embedding = float(measured["message_embedding_mean"])
        ordinary = float(measured["regular_workload_239_calls_mean"])
        empty = float(measured["loo_empty_100_calls_mean"])
        calls = regular_units * 239 + loo_empty_units * 100
        seconds = regular_units * (embedding + ordinary) + loo_empty_units * empty
        per_variant[variant] = {
            "mixed_window_count_per_split": {
                split: counts[split]["mixed_windows"] for split in SPLITS
            },
            "all_positive_reference_count_per_split": {
                split: counts[split]["all_positive_windows"] for split in SPLITS
            },
            "regular_window_units": regular_units,
            "loo_empty_window_units_seed42_only": loo_empty_units,
            "ordinary_calls_per_window": 239,
            "sequence_forward_calls": calls,
            "estimated_seconds": seconds,
            "estimated_minutes": seconds / 60.0,
            "calibrated_embedding_seconds_per_window": embedding,
            "calibrated_ordinary_239_calls_seconds_per_window": ordinary,
            "calibrated_loo_empty_100_calls_seconds_per_window": empty,
        }
        total_seconds += seconds
        total_calls += calls
    return {
        "fallbacks_applied": {
            "a_loo_empty_only_seed42": True,
            "b_all_positive_reference_only_seed42": True,
        },
        "counts": counts,
        "counting": {
            "regular_window_units_per_variant": regular_units,
            "formula": (
                "3 * all mixed windows + seed42-only all-positive windows "
                "not already in the mixed set"
            ),
            "loo_empty_window_units_per_variant": loo_empty_units,
            "formula_loo_empty": (
                "all-positive windows once for seed 42; their mixed subset is reused"
            ),
            "attention_and_looeval_faithfulness_calls": (
                "Uses the verified 239-call calibrated workload per window."
            ),
        },
        "per_variant": per_variant,
        "total_sequence_forward_calls": total_calls,
        "total_estimated_seconds": total_seconds,
        "total_estimated_minutes": total_seconds / 60.0,
        "guard_minutes": 240,
        "exceeds_guard": total_seconds > 240 * 60,
        "source": (
            "30-window-per-variant CPU calibration from phase3c_debug3_report.json; "
            "excludes report/bootstrap/I-O overhead."
        ),
    }


def finite_mean(values):
    finite = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return float(np.mean(finite)) if finite else None


def finite_median(values):
    finite = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return float(np.median(finite)) if finite else None


def bootstrap_mean_ci(values, seed=EXPLANATION_RANDOM_SEED):
    values = np.asarray(values, dtype="float64")
    values = values[np.isfinite(values)]
    if not len(values):
        return {"ci95_low": None, "ci95_high": None}
    rng = np.random.RandomState(seed)
    samples = np.empty(EXPLANATION_BOOTSTRAP_RESAMPLES, dtype="float64")
    for index in range(EXPLANATION_BOOTSTRAP_RESAMPLES):
        sample = rng.randint(0, len(values), size=len(values))
        samples[index] = float(np.mean(values[sample]))
    return {
        "ci95_low": float(np.percentile(samples, 2.5)),
        "ci95_high": float(np.percentile(samples, 97.5)),
    }


def summarize_records(records_by_seed, positive_count=None):
    seed_means = {}
    by_seed_id = {}
    for seed, records in records_by_seed.items():
        by_seed_id[str(seed)] = {
            row["window_id"]: row["flat_metrics"]
            for row in records
        }
        keys = set()
        for row in records:
            keys.update(row["flat_metrics"])
        seed_means[str(seed)] = {
            key: finite_mean([
                row["flat_metrics"].get(key)
                for row in records
            ])
            for key in keys
        }

    all_keys = set()
    for values in seed_means.values():
        all_keys.update(values)
    common_window_ids = (
        set.intersection(*[
            set(value.keys()) for value in by_seed_id.values()
        ])
        if by_seed_id else set()
    )
    window_means = {}
    for key in all_keys:
        per_window = {}
        candidate_ids = (
            set.union(*[
                set(value.keys()) for value in by_seed_id.values()
            ])
            if by_seed_id else set()
        )
        for window_id in candidate_ids:
            samples = [
                values[window_id].get(key)
                for values in by_seed_id.values()
                if window_id in values
            ]
            average = finite_mean(samples)
            if average is not None:
                per_window[window_id] = average
        window_means[key] = per_window

    summaries = {}
    for key in sorted(all_keys):
        values = list(window_means[key].values())
        seed_values = [
            per_seed[key]
            for per_seed in seed_means.values()
            if per_seed.get(key) is not None
        ]
        summaries[key] = {
            "per_seed_mean": {
                seed: values_by_key.get(key)
                for seed, values_by_key in seed_means.items()
            },
            "mean_across_seeds": finite_mean(seed_values),
            "sd_across_seeds": (
                float(np.std(seed_values, ddof=1))
                if len(seed_values) > 1 else None
            ),
            "seed_averaged_mean": finite_mean(values),
            "seed_averaged_median": finite_median(values),
            "window_count": len(values),
            "positive_count": positive_count,
            "ci95_seed_averaged": bootstrap_mean_ci(values),
        }
    return {
        "metric_summaries": summaries,
        "window_means": window_means,
        "per_seed_window_metrics": by_seed_id,
        "common_window_ids": sorted(common_window_ids),
        "window_count_by_seed": {
            seed: len(records) for seed, records in records_by_seed.items()
        },
    }


def make_result(
    records_by_seed,
    positive_threshold=None,
    population=None,
    include_no_full_tie=True,
):
    total_records = [row for rows in records_by_seed.values() for row in rows]
    unique_records = {
        row["window_id"]: row
        for row in total_records
    }
    positive_count = sum(
        int(row["window_label"] == 1)
        for row in unique_records.values()
    )
    window_count = len(unique_records)
    if positive_threshold is not None and positive_count < positive_threshold:
        return {
            "window_count": window_count,
            "positive_count": positive_count,
            "status": "too few positives",
        }
    if not total_records:
        return {
            "window_count": 0,
            "positive_count": 0,
            "status": "no windows",
        }

    summary = summarize_records(records_by_seed, positive_count)
    output = {
        "window_count_by_seed": summary["window_count_by_seed"],
        "total_window_observations": window_count,
        "positive_count_observations": positive_count,
        "available_seeds": sorted(records_by_seed),
        "metric_summaries": summary["metric_summaries"],
    }
    if population == POPULATION_REFERENCE:
        output["seed_aggregation_note"] = (
            "All-positive reference is intentionally computed for seed 42 only."
        )

    if include_no_full_tie:
        methods = ("ATT", "LOO", "LOO_EMPTY", "RAND")
        no_full_tie = {}
        for method in methods:
            filtered = {}
            for seed, rows in records_by_seed.items():
                filtered[seed] = [
                    row for row in rows
                    if method in row["localization"]
                    and not row["localization"][method]["tie"]["full_tie"]
                ]
            no_full_tie[method] = make_result(
                filtered,
                positive_threshold=positive_threshold,
                population=population,
                include_no_full_tie=False,
            ) if any(filtered.values()) else {
                "window_count": 0,
                "positive_count": 0,
                "status": "no windows without a full tie",
            }
        output["localization_no_full_tie"] = no_full_tie
    return output


def filter_records(records_by_seed, predicate):
    return {
        seed: [record for record in records if predicate(record)]
        for seed, records in records_by_seed.items()
    }


def aggregate_variant_scope(records_by_seed, split_name, population):
    scopes = {
        "all_windows": lambda row: True,
        "no_empty": lambda row: not row["has_empty"],
        "detected": lambda row: bool(row["detected"]),
        "no_empty_detected": lambda row: (
            not row["has_empty"] and bool(row["detected"])
        ),
    }
    output = {}
    for scope_name, predicate in scopes.items():
        scoped = filter_records(records_by_seed, predicate)
        positive_threshold = (
            30 if split_name == "test" and scope_name != "all_windows"
            else None
        )
        output[scope_name] = make_result(
            scoped,
            positive_threshold=positive_threshold,
            population=population,
        )
    if split_name == "test":
        output["strata"] = {}
        for stratum in ("A", "B", "C"):
            output["strata"][stratum] = {}
            for scope_name, predicate in scopes.items():
                scoped = filter_records(
                    records_by_seed,
                    lambda row, pred=predicate, value=stratum: (
                        row["stratum"] == value and pred(row)
                    ),
                )
                output["strata"][stratum][scope_name] = make_result(
                    scoped,
                    positive_threshold=30,
                    population=population,
                )
    return output


def aggregate_population(run_payloads, split_name, population, variant):
    records_by_seed = {}
    detected_share = {}
    for seed in SEEDS:
        payload = run_payloads.get((variant, int(seed), split_name))
        if payload is None:
            continue
        rows = payload["window_results"]
        if population == POPULATION_MIXED:
            rows = [row for row in rows if row["is_mixed_primary"]]
        elif population == POPULATION_REFERENCE:
            if int(seed) != 42:
                continue
            rows = [row for row in rows if row["window_label"] == 1]
        if rows:
            records_by_seed[str(seed)] = rows
            mixed = [row for row in rows if row["is_mixed_primary"]]
            detected_share[str(seed)] = {
                "detected": sum(row["detected"] for row in mixed),
                "mixed_windows": len(mixed),
                "share": (
                    sum(row["detected"] for row in mixed) / len(mixed)
                    if mixed else None
                ),
                "threshold": payload["threshold"],
                "threshold_source": payload["threshold_source"],
            }
    result = aggregate_variant_scope(
        records_by_seed,
        split_name,
        population,
    )
    result["detected_share_per_model_on_mixed_windows"] = detected_share
    return result, records_by_seed


def paired_metric_summaries(
    id_records,
    tok_records,
    positive_threshold=None,
):
    common_seeds = sorted(set(id_records) & set(tok_records))
    if not common_seeds:
        return {"status": "no paired seeds"}
    id_rows = [row for rows in id_records.values() for row in rows]
    tok_rows = [row for rows in tok_records.values() for row in rows]
    unique_labels = {}
    for row in id_rows:
        unique_labels[row["window_id"]] = row["window_label"]
    positive_count = sum(int(label == 1) for label in unique_labels.values())
    window_count = len(unique_labels)
    if positive_threshold is not None and positive_count < positive_threshold:
        return {
            "window_count": window_count,
            "positive_count": positive_count,
            "status": "too few positives",
        }
    id_summary = summarize_records(id_records, positive_count)
    tok_summary = summarize_records(tok_records, positive_count)
    paired = {}
    for metric_key in sorted(
        set(id_summary["window_means"]) & set(tok_summary["window_means"])
    ):
        id_values = id_summary["window_means"][metric_key]
        tok_values = tok_summary["window_means"][metric_key]
        common_ids = sorted(set(id_values) & set(tok_values))
        ids = [
            window_id for window_id in common_ids
        ]
        differences = np.asarray(
            [id_values[window_id] - tok_values[window_id] for window_id in ids],
            dtype="float64",
        )
        paired[metric_key] = {
            "difference_mean_ID_minus_TOK": finite_mean(differences),
            "window_count": int(len(differences)),
            "positive_count": positive_count,
            "ci95": bootstrap_mean_ci(differences),
            "resamples": EXPLANATION_BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": EXPLANATION_RANDOM_SEED,
        }
    return {
        "paired_seeds": common_seeds,
        "same_window_ids": True,
        "metric_differences": paired,
    }


def aggregate_all(run_payloads):
    results = {}
    paired = {}
    for split_name in SPLITS:
        results[split_name] = {}
        paired[split_name] = {}
        populations = [POPULATION_MIXED]
        if split_name in SPLITS:
            populations.append(POPULATION_REFERENCE)
        for population in populations:
            results[split_name][population] = {}
            variant_records = {}
            for variant in VARIANTS:
                summary, records_by_seed = aggregate_population(
                    run_payloads,
                    split_name,
                    population,
                    variant,
                )
                results[split_name][population][variant] = summary
                variant_records[variant] = records_by_seed
            for scope_name in (
                "all_windows",
                "no_empty",
            ):
                ids = filter_records(
                    variant_records["ID"],
                    lambda row, current=scope_name: (
                        True if current == "all_windows" else not row["has_empty"]
                    ),
                )
                toks = filter_records(
                    variant_records["TOK"],
                    lambda row, current=scope_name: (
                        True if current == "all_windows" else not row["has_empty"]
                    ),
                )
                paired[split_name].setdefault(population, {})[scope_name] = (
                    paired_metric_summaries(ids, toks)
                )
            if split_name == "test" and population == POPULATION_MIXED:
                paired[split_name]["strata"] = {}
                for stratum in ("A", "B", "C"):
                    paired[split_name]["strata"][stratum] = {}
                    for scope_name in ("all_windows", "no_empty"):
                        predicate = lambda row, s=stratum, scope=scope_name: (
                            row["stratum"] == s
                            and (scope == "all_windows" or not row["has_empty"])
                        )
                        paired[split_name]["strata"][stratum][scope_name] = (
                            paired_metric_summaries(
                                filter_records(
                                    variant_records["ID"],
                                    predicate,
                                ),
                                filter_records(
                                    variant_records["TOK"],
                                    predicate,
                                ),
                                positive_threshold=30,
                            )
                        )
            detected_common = {}
            for seed in set(variant_records["ID"]) & set(variant_records["TOK"]):
                id_by_id = {
                    row["window_id"]: row
                    for row in variant_records["ID"][seed]
                }
                tok_by_id = {
                    row["window_id"]: row
                    for row in variant_records["TOK"][seed]
                }
                shared = set(id_by_id) & set(tok_by_id)
                detected_ids = {
                    window_id for window_id in shared
                    if id_by_id[window_id]["detected"]
                    and tok_by_id[window_id]["detected"]
                }
                detected_common[seed] = {
                    "ID": [id_by_id[window_id] for window_id in detected_ids],
                    "TOK": [tok_by_id[window_id] for window_id in detected_ids],
                }
            paired_detected = {
                "ID": {
                    seed: rows["ID"]
                    for seed, rows in detected_common.items()
                },
                "TOK": {
                    seed: rows["TOK"]
                    for seed, rows in detected_common.items()
                },
            }
            paired[split_name].setdefault(population, {})["detected_common"] = (
                paired_metric_summaries(
                    paired_detected["ID"],
                    paired_detected["TOK"],
                )
            )

    return results, paired


def unit_tie_summary(payload, mixed_only=False):
    summaries = {}
    rows = [
        row for row in payload["window_results"]
        if not mixed_only or row["is_mixed_primary"]
    ]
    for method in METHODS:
        method_rows = [
            row for row in rows if method in row["localization"]
        ]
        if not method_rows:
            summaries[method] = {
                "window_count": 0,
                "all_100_tied_count": 0,
                "all_100_tied_share": None,
                "top1_tied_count": 0,
                "top1_tied_share": None,
            }
            continue
        full = sum(
            row["localization"][method]["tie"]["full_tie"]
            for row in method_rows
        )
        top = sum(
            row["localization"][method]["tie"]["top1_tied"]
            for row in method_rows
        )
        summaries[method] = {
            "window_count": len(method_rows),
            "all_100_tied_count": int(full),
            "all_100_tied_share": float(full / len(method_rows)),
            "top1_tied_count": int(top),
            "top1_tied_share": float(top / len(method_rows)),
        }
    return summaries


def add_unit_summaries(results, run_payloads):
    units = {}
    model_elapsed = {}
    for key, payload in run_payloads.items():
        variant, seed, split_name = key
        unit_key = f"{variant}/seed{seed}/{split_name}"
        units[unit_key] = {
            "population": payload["population"],
            "window_count": payload["selected_window_count"],
            "mixed_window_count": payload["mixed_window_count_in_unit"],
            "threshold": payload["threshold"],
            "threshold_source": payload["threshold_source"],
            "detected_mixed_count": payload["detected_mixed_count"],
            "detected_mixed_share": payload["detected_mixed_share"],
            "elapsed_seconds": payload["elapsed_seconds"],
            "tie_shares": {
                "mixed_primary": unit_tie_summary(payload, mixed_only=True),
                "all_positive_reference_seed42": (
                    unit_tie_summary(payload)
                    if seed == 42 else None
                ),
            },
        }
        model_elapsed.setdefault(f"{variant}/seed{seed}", 0.0)
        model_elapsed[f"{variant}/seed{seed}"] += float(payload["elapsed_seconds"])
    results["unit_summaries"] = units
    results["elapsed_seconds_per_model"] = model_elapsed
    return results


def summary_rows_for_csv(results, paired):
    rows = []

    def walk(node, path):
        if isinstance(node, dict):
            if "mean_across_seeds" in node and "seed_averaged_mean" in node:
                rows.append({
                    "path": "/".join(path),
                    "mean_across_seeds": node["mean_across_seeds"],
                    "sd_across_seeds": node["sd_across_seeds"],
                    "seed_averaged_mean": node["seed_averaged_mean"],
                    "seed_averaged_median": node["seed_averaged_median"],
                    "ci95_low": node["ci95_seed_averaged"]["ci95_low"],
                    "ci95_high": node["ci95_seed_averaged"]["ci95_high"],
                    "window_count": node["window_count"],
                    "positive_count": node["positive_count"],
                    "status": "",
                })
                return
            if "status" in node and "positive_count" in node:
                rows.append({
                    "path": "/".join(path),
                    "mean_across_seeds": None,
                    "sd_across_seeds": None,
                    "seed_averaged_mean": None,
                    "seed_averaged_median": None,
                    "ci95_low": None,
                    "ci95_high": None,
                    "window_count": node.get("window_count"),
                    "positive_count": node.get("positive_count"),
                    "status": node["status"],
                })
                return
            for name, value in node.items():
                walk(value, path + [str(name)])

    walk(results, [])
    for split, split_values in paired.items():
        def append_pair(node, path):
            if isinstance(node, dict):
                if "difference_mean_ID_minus_TOK" in node:
                    rows.append({
                        "path": "/".join(["paired", split] + path),
                        "mean_across_seeds": None,
                        "sd_across_seeds": None,
                        "seed_averaged_mean": node["difference_mean_ID_minus_TOK"],
                        "seed_averaged_median": None,
                        "ci95_low": node["ci95"]["ci95_low"],
                        "ci95_high": node["ci95"]["ci95_high"],
                        "window_count": node["window_count"],
                        "status": "",
                    })
                    return
                for key, value in node.items():
                    append_pair(value, path + [str(key)])
        append_pair(split_values, [])
    return pd.DataFrame(rows)


def plot_improvement(results):
    locations = []
    for split_name in SPLITS:
        pop = results[split_name].get(POPULATION_MIXED, {})
        for variant in VARIANTS:
            variant_result = pop.get(variant, {})
            for method in METHODS:
                for metric in ("HR@1", "HR@3"):
                    key = (
                        f"localization|{method}|improvement_over_random|{metric}"
                    )
                    val = (
                        variant_result.get("all_windows", {})
                        .get("metric_summaries", {})
                        .get(key, {})
                        .get("seed_averaged_mean")
                    )
                    if val is not None:
                        locations.append({
                            "label": f"{split_name} {variant} {method}",
                            "variant": variant,
                            "method": method,
                            "metric": metric,
                            "value": float(val),
                        })
    if "test" in results and POPULATION_MIXED in results["test"]:
        for stratum in ("A", "B", "C"):
            for variant in VARIANTS:
                variant_result = results["test"][POPULATION_MIXED].get(
                    variant,
                    {},
                )
                for method in METHODS:
                    for metric in ("HR@1", "HR@3"):
                        key = (
                            f"localization|{method}|improvement_over_random|{metric}"
                        )
                        val = (
                            variant_result.get("strata", {})
                            .get(stratum, {})
                            .get("all_windows", {})
                            .get("metric_summaries", {})
                            .get(key, {})
                            .get("seed_averaged_mean")
                        )
                        if val is not None:
                            locations.append({
                                "label": f"test {stratum} {variant} {method}",
                                "variant": variant,
                                "method": method,
                                "metric": metric,
                                "value": float(val),
                            })
    fig, axes = plt.subplots(2, 1, figsize=(18, 11), sharex=True, dpi=150)
    for axis, metric in zip(axes, ("HR@1", "HR@3")):
        selected = [row for row in locations if row["metric"] == metric]
        x = np.arange(len(selected))
        colors = [
            "#1f77b4" if row["variant"] == "ID" else "#ff7f0e"
            for row in selected
        ]
        axis.bar(x, [row["value"] for row in selected], color=colors)
        axis.axhline(0.0, color="black", linewidth=0.7)
        axis.set_ylabel(f"{metric} improvement")
        axis.set_title(f"Localization improvement over analytic random baseline: {metric}")
        axis.grid(axis="y", alpha=0.25)
        axis.set_xticks(x)
        axis.set_xticklabels([row["label"] for row in selected], rotation=75, ha="right")
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, dpi=150)
    plt.close(fig)


def run():
    torch.set_num_threads(TORCH_CPU_THREADS)
    if EXPLANATION_TIE_BREAK != "earlier_position":
        raise ValueError("Phase 3c requires the frozen earlier-position tie-break.")
    if EXPLANATION_LOO_METRIC != "logit_difference":
        raise ValueError("Phase 3c requires the frozen logit-difference LOO metric.")
    estimate = recompute_runtime_estimate()
    print("DECLARED FALLBACKS APPLIED: LOO-EMPTY seed 42 only.", flush=True)
    print(
        "DECLARED FALLBACKS APPLIED: all-positive reference seed 42 only.",
        flush=True,
    )
    print(json.dumps(estimate, indent=2), flush=True)
    previous_status = (
        json.loads(ESTIMATE_PATH.read_text(encoding="utf-8"))
        if ESTIMATE_PATH.exists()
        else {}
    )
    same_run = (
        previous_status.get("total_sequence_forward_calls")
        == estimate["total_sequence_forward_calls"]
        and previous_status.get("guard_minutes") == estimate["guard_minutes"]
    )
    previous_elapsed = (
        previous_status.get("elapsed_seconds_per_model", {})
        if same_run else {}
    )
    previous_completed = (
        previous_status.get("completed_units", [])
        if same_run else []
    )
    atomic_write_json(ESTIMATE_PATH, {
        "status": "estimate_complete",
        **estimate,
        "elapsed_seconds_per_model": previous_elapsed,
        "completed_units": previous_completed,
        "started_at": previous_status.get("started_at") if same_run else None,
    })
    if estimate["exceeds_guard"]:
        print(
            f"STOP: estimated {estimate['total_estimated_minutes']:.2f} min "
            f"exceeds the 240-minute guard.",
            flush=True,
        )
        return

    split_inputs = {
        split: read_split_inputs(split)
        for split in SPLITS
    }
    random_sets = {}
    for split, inputs in split_inputs.items():
        _, _, positive_ids, annotations = inputs
        random_sets[split] = build_random_subsets(
            annotations[window_id]["window_index"]
            for window_id in positive_ids
        )
    run_payloads = {}
    model_wall_elapsed = {
        key: float(value)
        for key, value in previous_elapsed.items()
    }
    status = json.loads(ESTIMATE_PATH.read_text(encoding="utf-8"))
    status["status"] = "running"
    status["started_at"] = status.get("started_at") or time.strftime(
        "%Y-%m-%dT%H:%M:%S%z"
    )
    atomic_write_json(ESTIMATE_PATH, status)

    for variant in VARIANTS:
        for split_name in SPLITS:
            windows, mixed_ids, positive_ids, annotations = split_inputs[split_name]
            dataset = WindowDataset(split_name, variant)
            id_vocab_size = dataset.num_id_embeddings
            for seed in SEEDS:
                model_started = time.perf_counter()
                model = None
                threshold = choose_val_threshold_from_saved(variant, seed)
                saved_scores = saved_probability_map(variant, seed, split_name)
                selected_ids = unit_expected_ids(
                    seed,
                    split_name,
                    mixed_ids,
                    positive_ids,
                )
                expected_methods = (
                    ("ATT", "LOO", "LOO_EMPTY", "RAND")
                    if seed == 42
                    else ("ATT", "LOO", "RAND")
                )
                unit_score = score_path(variant, seed, split_name)
                unit_metrics = unit_metrics_path(variant, seed, split_name)
                resumed = unit_file_is_complete(
                    unit_score,
                    unit_metrics,
                    selected_ids,
                    expected_methods,
                )
                if resumed:
                    payload = json.loads(
                        unit_metrics.read_text(encoding="utf-8")
                    )
                    print(
                        f"RESUME skip complete unit {variant}/seed{seed}/{split_name}",
                        flush=True,
                    )
                else:
                    model = load_model(variant, seed, id_vocab_size)

                    def progress(current, total):
                        if current == 1 or current % 10 == 0 or current == total:
                            print(
                                f"PROGRESS {variant}/seed{seed}/{split_name}: "
                                f"{current}/{total} windows",
                                flush=True,
                            )

                    payload, _ = load_or_compute_unit(
                        variant=variant,
                        seed=seed,
                        split_name=split_name,
                        model=model,
                        dataset=dataset,
                        windows=windows,
                        mixed_ids=mixed_ids,
                        positive_ids=positive_ids,
                        annotations=annotations,
                        threshold=threshold,
                        saved_scores=saved_scores,
                        random_sets=random_sets[split_name],
                        progress_callback=progress,
                    )
                run_payloads[(variant, int(seed), split_name)] = payload
                elapsed = time.perf_counter() - model_started
                model_key = f"{variant}/seed{seed}"
                accumulate_model_elapsed(
                    model_wall_elapsed,
                    model_key,
                    elapsed,
                    resumed,
                )
                print(
                    f"ELAPSED UNIT {variant}/seed{seed}/{split_name}: "
                    f"{elapsed:.2f}s ({elapsed / 60.0:.2f} min)",
                    flush=True,
                )
                status = json.loads(ESTIMATE_PATH.read_text(encoding="utf-8"))
                status["elapsed_seconds_per_model"] = model_wall_elapsed
                status["completed_units"] = [
                    f"{v}/seed{s}/{sp}"
                    for v, s, sp in run_payloads
                ]
                atomic_write_json(ESTIMATE_PATH, status)
                if model is not None:
                    del model
            del dataset
            for seed in SEEDS:
                model_key = f"{variant}/seed{seed}"
                elapsed = model_wall_elapsed.get(model_key, 0.0)
                print(
                    f"ELAPSED MODEL {model_key}: {elapsed:.2f}s "
                    f"({elapsed / 60.0:.2f} min)",
                    flush=True,
                )

    results, paired = aggregate_all(run_payloads)
    add_unit_summaries(results, run_payloads)
    final_report = {
        "phase": "3c",
        "status": "completed",
        "fallbacks_applied": estimate["fallbacks_applied"],
        "runtime_estimate": estimate,
        "actual_elapsed_seconds_per_model": model_wall_elapsed,
        "actual_elapsed_total_seconds": float(sum(model_wall_elapsed.values())),
        "unit_summaries": results.pop("unit_summaries"),
        "results": results,
        "paired_ID_minus_TOK": paired,
        "frozen_settings": {
            "tie_break_primary": "earlier_position",
            "tie_sensitivity": "analytic random tie-breaking expectation",
            "loo_metric": "logit difference",
            "random_k_draws": EXPLANATION_RANDOM_DRAWS,
            "analytic_random_localization": True,
            "random_seed": EXPLANATION_RANDOM_SEED,
            "bootstrap_resamples": EXPLANATION_BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": EXPLANATION_RANDOM_SEED,
            "k_values": list(EXPLANATION_K_VALUES),
            "threshold_source": "saved Phase 3b per-model validation threshold",
            "test_used_for_threshold_selection": False,
            "loo_empty_seed": 42,
            "all_positive_reference_seed": 42,
            "detected_rule": "saved probability > frozen validation threshold",
            "cached_path": "one message-embedding pass per window; cached GRU/pooling/classifier for subsets",
        },
        "all_unit_tie_shares": {
            key: value["tie_shares"]
            for key, value in final_report_unit_summaries(results, run_payloads).items()
        },
    }
    atomic_write_json(METRICS_PATH, final_report)
    summary_rows_for_csv(results, paired).to_csv(CSV_PATH, index=False)
    plot_improvement(results)
    status = json.loads(ESTIMATE_PATH.read_text(encoding="utf-8"))
    status["status"] = "completed"
    status["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    atomic_write_json(ESTIMATE_PATH, status)
    print(json.dumps({
        "status": "completed",
        "estimate_minutes": estimate["total_estimated_minutes"],
        "score_files": [
            str(score_path(variant, seed, split))
            for variant in VARIANTS
            for seed in SEEDS
            for split in SPLITS
        ],
        "metrics_json": str(METRICS_PATH),
        "metrics_csv": str(CSV_PATH),
        "figure": str(FIGURE_PATH),
    }, indent=2), flush=True)


def final_report_unit_summaries(results, run_payloads):
    summaries = {}
    for key, payload in run_payloads.items():
        variant, seed, split_name = key
        summaries[f"{variant}/seed{seed}/{split_name}"] = {
            "tie_shares": {
                "mixed_primary": unit_tie_summary(payload, mixed_only=True),
                "all_positive_reference_seed42": (
                    unit_tie_summary(payload)
                    if seed == 42 else None
                ),
            },
        }
    return summaries


if __name__ == "__main__":
    run()
