import inspect
import json
import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from .config import (
    PROCESSED_DIR,
    TORCH_CPU_THREADS,
    WINDOWS_DIR,
    NEURAL_BATCH_SIZE,
)
from .phase3b_train import (
    IDWindowEncoder,
    TOKWindowEncoder,
    WindowDataset,
    id_collate,
    tok_collate,
)
from .phase3c_debug import (
    cached_id_pooled_logits,
    cached_per_message_embeddings,
    cached_pooled_logits,
)


REPORT_PATH = PROCESSED_DIR / "phase3c_debug3_report.json"
BASELINE_PATH = PROCESSED_DIR / "phase3c_debug3_baseline.json"
BASELINE_CSV_PATH = PROCESSED_DIR / "phase3c_debug3_zero_input.csv"
EQUIVALENCE_CSV_PATH = PROCESSED_DIR / "phase3c_debug3_equivalence.csv"
LOO_SANITY_CSV_PATH = PROCESSED_DIR / "phase3c_debug3_loo_sanity.csv"
SAMPLE_SEED = 42
ZERO_INPUT_TOLERANCE = 1e-7
EQUIVALENCE_TOLERANCE = 1e-5
WINDOW_SIZE = 100


def function_source(function):
    source, first_line = inspect.getsourcelines(function)
    return [
        {"line": first_line + offset, "text": line.rstrip("\n")}
        for offset, line in enumerate(source)
    ]


def load_model(variant, seed=42, vocab_size=None):
    if variant == "ID":
        if vocab_size is None:
            vocab_size = WindowDataset("test", "ID").num_id_embeddings
        model = IDWindowEncoder(vocab_size)
    else:
        model = TOKWindowEncoder()
    model.load_state_dict(
        torch.load(
            PROCESSED_DIR / "models" / f"{variant.lower()}_seed{seed}.pt",
            map_location="cpu",
            weights_only=True,
        )
    )
    model.eval()
    return model


def direct_core_logit(model, embeddings):
    with torch.no_grad():
        encoded, _ = model.gru(embeddings)
        attention_logits = model.attention(encoded).squeeze(-1)
        weights = torch.softmax(attention_logits, dim=1)
        context = torch.sum(encoded * weights.unsqueeze(-1), dim=1)
        return model.classifier(model.dropout(context)).squeeze(-1)


def window_length_summary():
    summary = {}
    for split_name in ("train", "val", "test"):
        windows = pd.read_parquet(
            WINDOWS_DIR / f"{split_name}_windows.parquet",
            engine="pyarrow",
            columns=["start_chrono_idx", "end_chrono_idx"],
        )
        lengths = (
            windows["end_chrono_idx"].to_numpy(dtype="int64")
            - windows["start_chrono_idx"].to_numpy(dtype="int64")
            + 1
        )
        summary[split_name] = {
            "window_count": int(len(lengths)),
            "minimum_messages": int(lengths.min()),
            "maximum_messages": int(lengths.max()),
            "non_100_window_count": int(np.count_nonzero(lengths != 100)),
        }
    return summary


def zero_input_comparison(variant, indices):
    dataset = WindowDataset("test", variant)
    model = load_model(variant)
    zero_embedding_sequence = torch.zeros(1, 100, 64)
    with torch.no_grad():
        zero_logit = float(direct_core_logit(model, zero_embedding_sequence)[0])

    rows = []
    with torch.no_grad():
        for index in indices:
            messages, _, _ = dataset[int(index)]
            window_id = f"test_{int(index):06d}"
            for position in (0, 50, 99):
                if variant == "ID":
                    shortened = torch.cat(
                        (messages[:position], messages[position + 1 :])
                    ).unsqueeze(0)
                    deleted_logit = float(model(shortened)[0][0])
                else:
                    shortened = [
                        message
                        for message_index, message in enumerate(messages)
                        if message_index != position
                    ]
                    deleted_logit = float(model([shortened])[0][0])
                difference = abs(deleted_logit - zero_logit)
                rows.append(
                    {
                        "variant": variant,
                        "window_id": window_id,
                        "window_index": int(index),
                        "deleted_position": position,
                        "deleted_logit": deleted_logit,
                        "all_zero_100x64_logit": zero_logit,
                        "absolute_difference": difference,
                        "equal_within_1e-7": difference <= ZERO_INPUT_TOLERANCE,
                    }
                )
    return {
        "variant": variant,
        "all_zero_100x64_logit": zero_logit,
        "rows": rows,
        "equal_row_count": sum(row["equal_within_1e-7"] for row in rows),
        "total_rows": len(rows),
    }


def independent_reference_logit(model, variant, messages):
    if variant == "ID":
        message_ids = torch.as_tensor(messages, dtype=torch.long)
        if message_ids.ndim != 1:
            raise ValueError("Independent ID reference expects one 1D window.")
        embedded_messages = model.embedding(message_ids).unsqueeze(0)
    else:
        message_vectors = []
        for tokens in messages:
            tokens = torch.as_tensor(tokens, dtype=torch.long)
            if tokens.numel() == 0:
                tokens = torch.zeros(1, dtype=torch.long)
            message_vectors.append(
                model.embedding_bag(tokens, torch.zeros(1, dtype=torch.long))[0]
            )
        embedded_messages = torch.stack(message_vectors).unsqueeze(0)

    with torch.no_grad():
        encoded, _ = model.gru(embedded_messages)
        attention_logits = model.attention(encoded).squeeze(-1)
        attention_weights = torch.softmax(attention_logits, dim=1)
        pooled = torch.sum(
            encoded * attention_weights.unsqueeze(-1),
            dim=1,
        )
        logits = model.classifier(model.dropout(pooled)).squeeze(-1)
        return float(logits[0].item())


def forward_logit(model, variant, messages):
    with torch.no_grad():
        if variant == "ID":
            logits, _ = model(messages.unsqueeze(0))
        else:
            logits, _ = model([messages])
    return float(logits[0].item())


def cached_embeddings_for_window(model, variant, messages):
    if variant == "ID":
        with torch.no_grad():
            return model.embedding(messages)
    return cached_per_message_embeddings(model, messages)[0]


def cached_sequence_logit(model, variant, embeddings):
    if variant == "ID":
        return float(
            cached_id_pooled_logits(model, embeddings)[-1][0].item()
        )
    return float(
        cached_pooled_logits(model, embeddings.unsqueeze(0))[-1][0].item()
    )


def choose_deletion_positions(rng):
    anchors = (0, 50, 99)
    remaining = [position for position in range(WINDOW_SIZE) if position not in anchors]
    random_positions = rng.choice(remaining, size=5, replace=False)
    return [*anchors, *(int(position) for position in random_positions)]


def independent_equivalence_and_sanity(
    variant,
    model,
    dataset,
    window_frame,
    sample_count=100,
):
    rng = np.random.RandomState(SAMPLE_SEED)
    indices = rng.choice(
        len(dataset),
        size=min(sample_count, len(dataset)),
        replace=False,
    )
    position_rng = np.random.RandomState(SAMPLE_SEED)
    zero_embedding_sequence = torch.zeros(1, WINDOW_SIZE, 64)
    zero_input_logit = float(direct_core_logit(model, zero_embedding_sequence)[0])
    comparison_rows = []
    window_rows = []

    for sample_index, data_index in enumerate(indices):
        data_index = int(data_index)
        messages, _, _ = dataset[data_index]
        window_id = str(window_frame.iloc[data_index]["window_id"])
        full_embeddings = cached_embeddings_for_window(model, variant, messages)
        full_logit = forward_logit(model, variant, messages)
        delta_values = []
        for position in choose_deletion_positions(position_rng):
            if variant == "ID":
                shortened_messages = torch.cat(
                    (messages[:position], messages[position + 1 :])
                )
                shortened_embeddings = torch.cat(
                    (
                        full_embeddings[:position],
                        full_embeddings[position + 1 :],
                    ),
                    dim=0,
                )
            else:
                shortened_messages = [
                    message
                    for message_index, message in enumerate(messages)
                    if message_index != position
                ]
                shortened_embeddings = torch.cat(
                    (
                        full_embeddings[:position],
                        full_embeddings[position + 1 :],
                    ),
                    dim=0,
                )

            model_logit = forward_logit(model, variant, shortened_messages)
            cached_logit = cached_sequence_logit(
                model,
                variant,
                shortened_embeddings,
            )
            reference_logit = independent_reference_logit(
                model,
                variant,
                shortened_messages,
            )
            loo_delta = full_logit - model_logit
            delta_values.append(loo_delta)
            comparison_rows.append(
                {
                    "variant": variant,
                    "window_id": window_id,
                    "window_index": data_index,
                    "deleted_position": position,
                    "model_forward_logit": model_logit,
                    "cached_logit": cached_logit,
                    "independent_reference_logit": reference_logit,
                    "forward_vs_reference_abs_diff": abs(
                        model_logit - reference_logit
                    ),
                    "cached_vs_reference_abs_diff": abs(
                        cached_logit - reference_logit
                    ),
                    "forward_vs_cached_abs_diff": abs(
                        model_logit - cached_logit
                    ),
                    "loo_logit_delta": loo_delta,
                    "deleted_vs_all_zero_abs_diff": abs(
                        model_logit - zero_input_logit
                    ),
                }
            )

        per_window_std = float(np.std(delta_values, ddof=0))
        window_rows.append(
            {
                "variant": variant,
                "window_id": window_id,
                "window_index": data_index,
                "loo_delta_std": per_window_std,
                "loo_delta_distinct_count": int(
                    len(np.unique(np.asarray(delta_values, dtype="float64")))
                ),
                "loo_deltas": delta_values,
            }
        )

        if (sample_index + 1) % 20 == 0:
            print(
                f"Independent equivalence {variant}: "
                f"{sample_index + 1}/{len(indices)} windows"
            )

    loo_deltas = np.asarray(
        [
            row["loo_logit_delta"]
            for row in comparison_rows
        ],
        dtype="float64",
    )
    result = {
        "variant": variant,
        "sample_windows": len(indices),
        "comparisons": len(comparison_rows),
        "deletion_positions": (
            "0, 50, 99, plus five deterministic distinct random positions"
        ),
        "pairwise_max_abs_logit_differences": {
            "fixed_forward_vs_independent_reference": max(
                row["forward_vs_reference_abs_diff"]
                for row in comparison_rows
            ),
            "cached_vs_independent_reference": max(
                row["cached_vs_reference_abs_diff"]
                for row in comparison_rows
            ),
            "fixed_forward_vs_cached": max(
                row["forward_vs_cached_abs_diff"]
                for row in comparison_rows
            ),
        },
        "tolerance": EQUIVALENCE_TOLERANCE,
        "pairwise_passed": all(
            value <= EQUIVALENCE_TOLERANCE
            for value in (
                max(
                    row["forward_vs_reference_abs_diff"]
                    for row in comparison_rows
                ),
                max(
                    row["cached_vs_reference_abs_diff"]
                    for row in comparison_rows
                ),
                max(
                    row["forward_vs_cached_abs_diff"]
                    for row in comparison_rows
                ),
            )
        ),
        "all_zero_100x64_logit": zero_input_logit,
        "loo_delta_sanity": {
            "distinct_values": int(len(np.unique(loo_deltas))),
            "distinct_values_rounded_9dp": int(
                len(np.unique(np.round(loo_deltas, 9)))
            ),
            "per_window_std_min": min(
                row["loo_delta_std"] for row in window_rows
            ),
            "per_window_std_mean": float(
                np.mean([row["loo_delta_std"] for row in window_rows])
            ),
            "per_window_std_max": max(
                row["loo_delta_std"] for row in window_rows
            ),
            "zero_std_window_count": sum(
                row["loo_delta_std"] == 0.0 for row in window_rows
            ),
            "not_constant": len(np.unique(loo_deltas)) > 1,
        },
        "all_zero_sanity": {
            "deleted_inputs_equal_to_all_zero_count": sum(
                row["deleted_vs_all_zero_abs_diff"] <= ZERO_INPUT_TOLERANCE
                for row in comparison_rows
            ),
            "deleted_input_count": len(comparison_rows),
            "all_deleted_inputs_differ": all(
                row["deleted_vs_all_zero_abs_diff"] > ZERO_INPUT_TOLERANCE
                for row in comparison_rows
            ),
        },
        "comparison_rows": comparison_rows,
        "per_window_loo_sanity": window_rows,
    }
    return result


def empty_message_examples(model, dataset):
    examples = []
    for window_index, messages in enumerate(dataset.tok_rows):
        for position, tokens in enumerate(messages):
            if len(tokens) == 0:
                nonempty_positions = [
                    other_position
                    for other_position, other_tokens in enumerate(messages)
                    if other_position != position and len(other_tokens) > 0
                ]
                if nonempty_positions:
                    examples.append((window_index, position, nonempty_positions[0]))
            if len(examples) == 3:
                break
        if len(examples) == 3:
            break

    if len(examples) < 3:
        return {
            "status": "NOT VERIFIED: fewer than three empty-token examples found",
            "examples": [],
        }

    empty_placeholder = model.embedding_bag(
        torch.zeros(1, dtype=torch.long),
        torch.zeros(1, dtype=torch.long),
    )[0]
    output = []
    with torch.no_grad():
        for window_index, empty_position, nonempty_position in examples:
            messages, _, _ = dataset[window_index]
            full_logit = forward_logit(model, "TOK", messages)
            without_empty = [
                message
                for position, message in enumerate(messages)
                if position != empty_position
            ]
            without_nonempty = [
                message
                for position, message in enumerate(messages)
                if position != nonempty_position
            ]
            empty_logit = forward_logit(model, "TOK", without_empty)
            nonempty_logit = forward_logit(model, "TOK", without_nonempty)
            cached_embeddings = cached_embeddings_for_window(
                model,
                "TOK",
                messages,
            )
            empty_cached = cached_sequence_logit(
                model,
                "TOK",
                torch.cat(
                    (
                        cached_embeddings[:empty_position],
                        cached_embeddings[empty_position + 1 :],
                    ),
                    dim=0,
                ),
            )
            reference_empty = independent_reference_logit(
                model,
                "TOK",
                without_empty,
            )
            output.append(
                {
                    "window_id": f"test_{window_index:06d}",
                    "window_index": window_index,
                    "empty_token_position": empty_position,
                    "empty_token_count": 0,
                    "empty_placeholder_bucket": 0,
                    "empty_placeholder_embedding_norm": float(
                        torch.linalg.vector_norm(empty_placeholder).item()
                    ),
                    "nonempty_comparison_position": nonempty_position,
                    "full_logit": full_logit,
                    "delete_empty_logit": empty_logit,
                    "delete_empty_loo_delta": full_logit - empty_logit,
                    "delete_nonempty_logit": nonempty_logit,
                    "delete_nonempty_loo_delta": full_logit - nonempty_logit,
                    "cached_vs_forward_empty_delete_abs_diff": abs(
                        empty_cached - empty_logit
                    ),
                    "reference_vs_forward_empty_delete_abs_diff": abs(
                        reference_empty - empty_logit
                    ),
                }
            )
    return {
        "status": "verified",
        "examples": output,
    }


def saved_probability_comparison(
    variant,
    split_name,
    model,
    dataset,
    window_frame,
    selected_indices=None,
):
    score_frame = pd.read_parquet(
        PROCESSED_DIR
        / f"phase3b_scores_{variant}_seed42_{split_name}.parquet",
        engine="pyarrow",
    ).set_index("window_id")
    if selected_indices is None:
        selected_indices = list(range(len(dataset)))
        inference_dataset = dataset
    else:
        selected_indices = [int(index) for index in selected_indices]
        inference_dataset = Subset(dataset, selected_indices)

    collate = id_collate if variant == "ID" else tok_collate
    loader = DataLoader(
        inference_dataset,
        batch_size=NEURAL_BATCH_SIZE,
        shuffle=False,
        collate_fn=collate,
    )
    differences = []
    checked = 0
    with torch.no_grad():
        for batch_messages, _, _ in loader:
            logits, _ = model(batch_messages)
            probabilities = torch.sigmoid(logits).cpu().tolist()
            for probability in probabilities:
                data_index = selected_indices[checked]
                window_id = str(window_frame.iloc[data_index]["window_id"])
                saved_probability = float(score_frame.loc[window_id, "score"])
                differences.append(abs(float(probability) - saved_probability))
                checked += 1
            if checked % 2000 == 0 or checked == len(selected_indices):
                print(
                    f"Saved-score check {variant}/{split_name}: "
                    f"{checked}/{len(selected_indices)}"
                )

    return {
        "variant": variant,
        "split": split_name,
        "windows_checked": checked,
        "max_absolute_probability_difference": max(differences),
        "mean_absolute_probability_difference": float(np.mean(differences)),
        "exact_match_count": sum(difference == 0.0 for difference in differences),
        "tolerance_expected": "approximately 1e-9 or smaller",
    }


def sequence_logit_for_runtime(model, variant, embeddings):
    return cached_sequence_logit(model, variant, embeddings)


def timed_regular_workload(model, variant, full_embeddings, rng):
    calls = 0

    def run(sequence):
        nonlocal calls
        sequence_logit_for_runtime(model, variant, sequence)
        calls += 1

    run(full_embeddings)
    length = full_embeddings.shape[0]
    for position in range(length):
        run(torch.cat((full_embeddings[:position], full_embeddings[position + 1 :])))

    attention_order = list(range(length))
    loo_order = list(reversed(attention_order))
    for ranking in (attention_order, loo_order):
        for k in (1, 3, 5):
            selected = set(ranking[:k])
            kept = [position for position in range(length) if position not in selected]
            run(full_embeddings[kept])
            run(full_embeddings[ranking[:k]])

    for k in (1, 3, 5):
        for _ in range(20):
            selected = sorted(rng.choice(length, size=k, replace=False).tolist())
            selected_set = set(selected)
            kept = [position for position in range(length) if position not in selected_set]
            run(full_embeddings[kept])
            run(full_embeddings[selected])

    for k in (1, 3, 5):
        selected = list(range(k))
        selected_set = set(selected)
        kept = [position for position in range(length) if position not in selected_set]
        run(full_embeddings[kept])
        run(full_embeddings[selected])

    return calls


def timed_empty_workload(model, variant, full_embeddings, vocab_size=None):
    if variant == "ID":
        empty_embedding = model.embedding(
            torch.tensor([1], dtype=torch.long)
        )[0]
    else:
        empty_embedding = model.embedding_bag(
            torch.zeros(1, dtype=torch.long),
            torch.zeros(1, dtype=torch.long),
        )[0]
    calls = 0
    for position in range(full_embeddings.shape[0]):
        replaced = full_embeddings.clone()
        replaced[position] = empty_embedding
        sequence_logit_for_runtime(model, variant, replaced)
        calls += 1
    return calls


def runtime_window_counts():
    by_split = {}
    total_unique_positive = 0
    for split_name in ("val", "test"):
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
            windows.loc[windows["window_label"] == 1, "window_id"].tolist()
        )
        mixed_ids = set(mixed["window_id"].tolist())
        unique_ids = positive_ids | mixed_ids
        by_split[split_name] = {
            "mixed_windows": len(mixed_ids),
            "all_positive_windows": len(positive_ids),
            "mixed_subset_of_all_positive": mixed_ids.issubset(positive_ids),
            "unique_windows_if_reference_reuses_primary": len(unique_ids),
        }
        total_unique_positive += len(unique_ids)
    return by_split, total_unique_positive


def calibrate_runtime_for_variant(variant, model, val_dataset, test_dataset):
    rng = np.random.RandomState(SAMPLE_SEED)
    samples = []
    for split_name, dataset in (
        ("val", val_dataset),
        ("test", test_dataset),
    ):
        positive_indices = np.flatnonzero(dataset.labels == 1)
        selected = rng.choice(positive_indices, size=15, replace=False)
        samples.extend((split_name, int(index)) for index in selected)

    embedding_times = []
    regular_times = []
    empty_times = []
    for split_name, index in samples:
        dataset = val_dataset if split_name == "val" else test_dataset
        messages, _, _ = dataset[index]
        started = time.perf_counter()
        full_embeddings = cached_embeddings_for_window(model, variant, messages)
        embedding_times.append(time.perf_counter() - started)

        started = time.perf_counter()
        regular_calls = timed_regular_workload(
            model,
            variant,
            full_embeddings,
            np.random.RandomState(SAMPLE_SEED + index),
        )
        regular_times.append(time.perf_counter() - started)

        started = time.perf_counter()
        empty_calls = timed_empty_workload(model, variant, full_embeddings)
        empty_times.append(time.perf_counter() - started)
        if regular_calls != 239 or empty_calls != WINDOW_SIZE:
            raise AssertionError("Runtime calibration call count mismatch.")

    return {
        "variant": variant,
        "calibration_windows": len(samples),
        "sample_split_counts": {"val": 15, "test": 15},
        "measured_seconds_per_window": {
            "message_embedding_mean": float(np.mean(embedding_times)),
            "regular_workload_239_calls_mean": float(np.mean(regular_times)),
            "loo_empty_100_calls_mean": float(np.mean(empty_times)),
            "regular_workload_239_calls_median": float(np.median(regular_times)),
        },
        "forward_calls_per_calibration_window": {
            "base": 1,
            "loo_deletions": 100,
            "att_and_loo_topk_deletion_and_only": 12,
            "random_k_20_draws_both_outputs": 120,
            "oracle_topk_both_outputs": 6,
            "loo_empty_seed42": 100,
            "ordinary_total": 239,
            "seed42_total": 339,
        },
        "calibration_model_seed": 42,
        "calibration_only_model_outputs_discarded": True,
    }


def build_runtime_estimate(calibrations, window_counts, positive_windows):
    per_variant = {}
    total_seconds = 0.0
    for variant, calibration in calibrations.items():
        measured = calibration["measured_seconds_per_window"]
        embedding_seconds = measured["message_embedding_mean"]
        regular_seconds = measured["regular_workload_239_calls_mean"]
        empty_seconds = measured["loo_empty_100_calls_mean"]
        total_seconds_variant = positive_windows * (
            3 * (embedding_seconds + regular_seconds) + empty_seconds
        )
        calls_per_variant = positive_windows * (3 * 239 + 100)
        per_variant[variant] = {
            "positive_windows_val_test_unique": positive_windows,
            "mixed_windows_by_split": {
                split: item["mixed_windows"]
                for split, item in window_counts.items()
            },
            "all_positive_windows_by_split": {
                split: item["all_positive_windows"]
                for split, item in window_counts.items()
            },
            "sequence_forward_calls": calls_per_variant,
            "calls_per_window_all_seeds": 817,
            "estimated_seconds": total_seconds_variant,
            "estimated_minutes": total_seconds_variant / 60.0,
        }
        total_seconds += total_seconds_variant
    return {
        "calibration_method": (
            "30 positive real windows per variant (15 val, 15 test), measuring "
            "cached embedding plus 239 ordinary sequence evaluations and 100 "
            "seed-42 LOO-EMPTY sequence evaluations per window; no metrics saved."
        ),
        "counting_assumption": (
            "All-positive reference includes the mixed windows; exact per-window "
            "sequence work is reused for the mixed primary subset and detected "
            "subset. Bootstrap/reporting and parquet I/O are excluded."
        ),
        "window_counts": window_counts,
        "per_variant": per_variant,
        "total_sequence_forward_calls": sum(
            item["sequence_forward_calls"] for item in per_variant.values()
        ),
        "total_estimated_seconds": total_seconds,
        "total_estimated_minutes": total_seconds / 60.0,
    }


def capture_current_branch_source():
    return {
        "IDWindowEncoder.forward": function_source(IDWindowEncoder.forward),
        "TOKWindowEncoder.forward": function_source(TOKWindowEncoder.forward),
    }


def run_postfix(skip_task_b=False):
    torch.set_num_threads(TORCH_CPU_THREADS)
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    if skip_task_b:
        report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        report["baseline_task_a"] = baseline
        report["current_branch_source_after_fix"] = capture_current_branch_source()
        report["task_c"] = {"independent_reference_comparisons": []}
        report["task_d"] = {"status": "NOT RUN"}
    else:
        report = {
            "task": "Phase 3c-debug3",
            "no_explanation_metrics": True,
            "baseline_task_a": baseline,
            "current_branch_source_after_fix": capture_current_branch_source(),
            "task_b": {"saved_score_comparisons": []},
            "task_c": {"independent_reference_comparisons": []},
            "task_d": {"status": "NOT RUN"},
        }
    equivalence_rows = []
    loo_window_rows = []
    if not skip_task_b:
        report["task_b"]["all_test_and_200_val_checks_completed"] = True
        report["task_b"]["length_100_behavior_unchanged_by_design"] = (
            "For message count 100, both encoders follow their dense full-length "
            "path; the score comparisons independently verify saved probabilities."
        )

    test_windows = pd.read_parquet(
        WINDOWS_DIR / "test_windows.parquet",
        engine="pyarrow",
    ).sort_values("window_index", kind="mergesort").reset_index(drop=True)
    val_windows = pd.read_parquet(
        WINDOWS_DIR / "val_windows.parquet",
        engine="pyarrow",
    ).sort_values("window_index", kind="mergesort").reset_index(drop=True)

    if not skip_task_b:
        for variant in ("ID", "TOK"):
            print(f"Loading {variant} datasets for saved-score checks.")
            test_dataset = WindowDataset("test", variant)
            val_dataset = WindowDataset("val", variant)
            model = load_model(variant, 42, vocab_size=test_dataset.num_id_embeddings)

            report["task_b"]["saved_score_comparisons"].append(
                saved_probability_comparison(
                    variant,
                    "test",
                    model,
                    test_dataset,
                    test_windows,
                )
            )
            val_indices = np.random.RandomState(SAMPLE_SEED).choice(
                len(val_dataset),
                size=200,
                replace=False,
            )
            report["task_b"]["saved_score_comparisons"].append(
                saved_probability_comparison(
                    variant,
                    "val",
                    model,
                    val_dataset,
                    val_windows,
                    selected_indices=val_indices,
                )
            )
            del val_dataset, test_dataset, model
            gc.collect()

    def save_current_outputs():
        REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        pd.DataFrame(equivalence_rows).to_csv(EQUIVALENCE_CSV_PATH, index=False)
        pd.DataFrame(loo_window_rows).to_csv(LOO_SANITY_CSV_PATH, index=False)

    all_checks_passed = True
    for variant in ("ID", "TOK"):
        print(f"Loading {variant} test dataset for independent-reference checks.")
        test_dataset = WindowDataset("test", variant)
        model = load_model(
            variant,
            42,
            vocab_size=test_dataset.num_id_embeddings,
        )
        result = independent_equivalence_and_sanity(
            variant,
            model,
            test_dataset,
            test_windows,
            sample_count=100,
        )
        report["task_c"]["independent_reference_comparisons"].append(result)
        equivalence_rows.extend(result["comparison_rows"])
        loo_window_rows.extend(result["per_window_loo_sanity"])

        variant_passed = (
            result["pairwise_passed"]
            and result["loo_delta_sanity"]["not_constant"]
            and result["all_zero_sanity"]["all_deleted_inputs_differ"]
            and result["all_zero_sanity"]["deleted_inputs_equal_to_all_zero_count"] == 0
        )
        if variant == "TOK":
            empty_examples = empty_message_examples(model, test_dataset)
            report["task_c"]["empty_message_examples"] = empty_examples
            variant_passed &= (
                empty_examples["status"] == "verified"
                and len(empty_examples["examples"]) == 3
                and all(
                    example["cached_vs_forward_empty_delete_abs_diff"]
                    <= EQUIVALENCE_TOLERANCE
                    and example["reference_vs_forward_empty_delete_abs_diff"]
                    <= EQUIVALENCE_TOLERANCE
                    for example in empty_examples["examples"]
                )
            )
        del test_dataset, model
        gc.collect()
        all_checks_passed &= variant_passed
        if not variant_passed:
            report["task_c"]["status"] = (
                f"STOP: required equivalence/sanity check failed for {variant}"
            )
            report["task_d"] = {
                "status": (
                    "NOT RUN because a Task C check failed; the user requested STOP."
                )
            }
            save_current_outputs()
            print(report["task_c"]["status"])
            print(f"Saved: {REPORT_PATH}")
            print(f"Saved: {EQUIVALENCE_CSV_PATH}")
            print(f"Saved: {LOO_SANITY_CSV_PATH}")
            return

    runtime_calibrations = {}
    if all_checks_passed:
        for variant in ("ID", "TOK"):
            print(f"Calibrating {variant} on 30 real windows.")
            test_dataset = WindowDataset("test", variant)
            val_dataset = WindowDataset("val", variant)
            model = load_model(
                variant,
                42,
                vocab_size=test_dataset.num_id_embeddings,
            )
            runtime_calibrations[variant] = calibrate_runtime_for_variant(
                variant,
                model,
                val_dataset,
                test_dataset,
            )
            del val_dataset, test_dataset, model
            gc.collect()
        counts, positive_windows = runtime_window_counts()
        report["task_d"] = build_runtime_estimate(
            runtime_calibrations,
            counts,
            positive_windows,
        )
        report["task_c"]["status"] = "passed"
    report["task_d_calibrations"] = runtime_calibrations

    print("Saved-score comparisons:")
    print(json.dumps(report["task_b"]["saved_score_comparisons"], indent=2))
    print("Independent reference and sanity summaries:")
    for result in report["task_c"]["independent_reference_comparisons"]:
        print(
            result["variant"],
            json.dumps(
                {
                    "pairwise_max_abs_logit_differences": (
                        result["pairwise_max_abs_logit_differences"]
                    ),
                    "loo_delta_sanity": result["loo_delta_sanity"],
                    "all_zero_sanity": result["all_zero_sanity"],
                }
            ),
        )
        for row in result["per_window_loo_sanity"]:
            print(
                f"LOO_STD {row['variant']} {row['window_id']} "
                f"std={row['loo_delta_std']:.12g} "
                f"distinct={row['loo_delta_distinct_count']}"
            )
    if "empty_message_examples" in report["task_c"]:
        print("Empty-token deletion examples:")
        print(json.dumps(report["task_c"]["empty_message_examples"], indent=2))
    if report["task_c"].get("status") == "passed":
        print("Runtime estimate:")
        print(json.dumps(report["task_d"], indent=2))
    else:
        print(report["task_c"]["status"])
    save_current_outputs()
    print(f"Saved: {REPORT_PATH}")
    print(f"Saved: {EQUIVALENCE_CSV_PATH}")
    print(f"Saved: {LOO_SANITY_CSV_PATH}")


def run_baseline():
    torch.set_num_threads(TORCH_CPU_THREADS)
    sample_indices = np.random.RandomState(SAMPLE_SEED).choice(
        len(WindowDataset("test", "ID")),
        size=20,
        replace=False,
    )
    branch_evidence = {
        "IDWindowEncoder.forward": function_source(IDWindowEncoder.forward),
        "TOKWindowEncoder.forward": function_source(TOKWindowEncoder.forward),
    }
    lengths = window_length_summary()
    comparisons = [
        zero_input_comparison(variant, sample_indices)
        for variant in ("TOK", "ID")
    ]
    report = {
        "task": "Phase 3c-debug3 Task A pre-fix baseline",
        "weights_seed": 42,
        "sample_seed": SAMPLE_SEED,
        "length_summary": lengths,
        "branch_source": branch_evidence,
        "zero_input_comparisons": comparisons,
        "scope": (
            "Read-only model inference and zero-input comparisons; no explanation "
            "metrics, weights, or saved result files were modified."
        ),
    }
    BASELINE_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    baseline_rows = [
        row
        for comparison in comparisons
        for row in comparison["rows"]
    ]
    pd.DataFrame(baseline_rows).to_csv(BASELINE_CSV_PATH, index=False)
    print(json.dumps(report, indent=2))
    print(f"Saved: {BASELINE_PATH}")
    print(f"Saved: {BASELINE_CSV_PATH}")


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help="run the pre-fix Task A baseline",
    )
    parser.add_argument(
        "--continue-after-saved-checks",
        action="store_true",
        help="reuse completed Task B checks and run Task C/D only",
    )
    args = parser.parse_args()
    if args.baseline_only:
        run_baseline()
    else:
        run_postfix(skip_task_b=args.continue_after_saved_checks)


if __name__ == "__main__":
    main()
