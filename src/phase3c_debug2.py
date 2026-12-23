import argparse
import inspect
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .config import (
    PROCESSED_DIR,
    SPLITS_DIR,
    TORCH_CPU_THREADS,
    WINDOWS_DIR,
)
from .phase3b_train import (
    IDWindowEncoder,
    TOKWindowEncoder,
    WindowDataset,
    mask_content,
    tok_collate,
)
from .phase3c_debug import (
    cached_per_message_embeddings,
    cached_tok_gru_input,
    cached_pooled_logits,
    stage_diffs_for_one,
)


MODEL_DIR = PROCESSED_DIR / "models"
REPORT_PATH = PROCESSED_DIR / "phase3c_debug2_report.json"
DELETION_CSV_PATH = PROCESSED_DIR / "phase3c_debug2_deletions.csv"
SAMPLE_SEED = 42
EQUIVALENCE_TOLERANCE = 1e-5
WINDOW_SIZE = 100


def source_excerpt(path, start, end):
    source_path = Path(path)
    lines = source_path.read_text(encoding="utf-8").splitlines()
    return [
        {"line": index, "text": lines[index - 1]}
        for index in range(start, min(end, len(lines)) + 1)
    ]


def source_excerpt_around(path, needle, before=4, after=18):
    source_path = Path(path)
    lines = source_path.read_text(encoding="utf-8").splitlines()
    match_index = next(
        index for index, line in enumerate(lines) if needle in line
    )
    first = max(0, match_index - before)
    last = min(len(lines), match_index + after + 1)
    return [
        {"line": index + 1, "text": lines[index]}
        for index in range(first, last)
    ]


def function_source(function):
    lines, first_line = inspect.getsourcelines(function)
    return [
        {"line": first_line + offset, "text": line.rstrip("\n")}
        for offset, line in enumerate(lines)
    ]


def load_model(variant, seed):
    if variant == "ID":
        dataset = WindowDataset("test", "ID")
        model = IDWindowEncoder(dataset.num_id_embeddings)
    else:
        model = TOKWindowEncoder()
    model.load_state_dict(
        torch.load(
            MODEL_DIR / f"{variant.lower()}_seed{seed}.pt",
            map_location="cpu",
            weights_only=True,
        )
    )
    model.eval()
    return model


def as_tok_message_list(messages):
    return [
        torch.as_tensor(array, dtype=torch.long, device="cpu")
        for array in messages
    ]


def logit_from_probability(probability):
    probability = float(probability)
    if probability <= 0.0 or probability >= 1.0:
        return None
    return math.log(probability) - math.log1p(-probability)


def legacy_unpadded_cached_logit(model, per_message_embeddings):
    sequence = torch.stack(per_message_embeddings).unsqueeze(0)
    with torch.no_grad():
        encoded, _ = model.gru(sequence)
        attention_logits = model.attention(encoded).squeeze(-1)
        weights = torch.softmax(attention_logits, dim=1)
        pooled = torch.sum(encoded * weights.unsqueeze(-1), dim=1)
        return model.classifier(model.dropout(pooled)).squeeze(-1)


def saved_score_and_batch_evidence(dataset, windows, indices):
    score_frame = pd.read_parquet(
        PROCESSED_DIR / "phase3b_scores_TOK_seed42_test.parquet",
        engine="pyarrow",
    ).set_index("window_id")
    model = load_model("TOK", 42)

    individual_logits = {}
    repeated_logits = {}
    with torch.no_grad():
        for index in indices:
            messages, _, _ = dataset[int(index)]
            individual_logits[int(index)] = float(model([messages])[0].item())
        for index in indices:
            messages, _, _ = dataset[int(index)]
            repeated_logits[int(index)] = float(model([messages])[0].item())

    selected = set(int(index) for index in indices)
    batched_logits = {}
    base_index = 0
    loader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=False,
        collate_fn=tok_collate,
    )
    with torch.no_grad():
        for messages, _, _ in loader:
            messages = [
                as_tok_message_list(window)
                for window in messages
            ]
            logits, _ = model(messages)
            for local_index, logit in enumerate(logits.tolist()):
                data_index = base_index + local_index
                if data_index in selected:
                    batched_logits[data_index] = float(logit)
            base_index += len(messages)

    rows = []
    for index in indices:
        index = int(index)
        window_id = str(windows.iloc[index]["window_id"])
        saved_probability = float(score_frame.loc[window_id, "score"])
        saved_logit = logit_from_probability(saved_probability)
        individual_logit = individual_logits[index]
        batch_logit = batched_logits[index]
        repeated_logit = repeated_logits[index]
        individual_probability = float(
            torch.sigmoid(torch.tensor(individual_logit, dtype=torch.float32)).item()
        )
        batch_probability = float(
            torch.sigmoid(torch.tensor(batch_logit, dtype=torch.float32)).item()
        )
        arrays, _, _ = dataset[index]
        empty_token_count = sum(int(len(array) == 0) for array in arrays)
        rows.append(
            {
                "window_id": window_id,
                "window_index": index,
                "zero_token_messages_after_masking_and_truncation": empty_token_count,
                "saved_probability": saved_probability,
                "individual_probability": individual_probability,
                "batch64_probability": batch_probability,
                "individual_probability_abs_diff": abs(
                    individual_probability - saved_probability
                ),
                "batch64_probability_abs_diff": abs(
                    batch_probability - saved_probability
                ),
                "individual_logit": individual_logit,
                "batch64_logit": batch_logit,
                "saved_probability_inverse_logit": saved_logit,
                "individual_vs_inverse_logit_abs_diff": (
                    abs(individual_logit - saved_logit)
                    if saved_logit is not None
                    else None
                ),
                "individual_vs_batch64_logit_abs_diff": abs(
                    individual_logit - batch_logit
                ),
                "repeat_logit_abs_diff": abs(individual_logit - repeated_logit),
            }
        )

    nonzero_probability_diffs = [
        row
        for row in rows
        if row["individual_probability_abs_diff"] > 0.0
    ]
    nonzero_inverse_logit_diffs = [
        row
        for row in rows
        if row["individual_vs_inverse_logit_abs_diff"] is not None
        and row["individual_vs_inverse_logit_abs_diff"] > 0.0
    ]
    return {
        "probability_source": (
            "Recomputed with the original TOK forward and float32 torch.sigmoid, "
            "then compared directly with the stored parquet score."
        ),
        "saved_logit_limitation": (
            "The parquet stores probabilities, not logits. The reported saved "
            "logit comparison is therefore the inverse sigmoid of a rounded "
            "float32 probability and is lossy near saturation."
        ),
        "selected_window_rows": rows,
        "summary": {
            "max_individual_vs_batch64_logit_abs_diff": max(
                row["individual_vs_batch64_logit_abs_diff"] for row in rows
            ),
            "max_individual_vs_repeat_logit_abs_diff": max(
                row["repeat_logit_abs_diff"] for row in rows
            ),
            "max_individual_vs_saved_probability_abs_diff": max(
                row["individual_probability_abs_diff"] for row in rows
            ),
            "max_batch64_vs_saved_probability_abs_diff": max(
                row["batch64_probability_abs_diff"] for row in rows
            ),
            "max_individual_vs_inverse_saved_probability_logit_abs_diff": max(
                row["individual_vs_inverse_logit_abs_diff"]
                for row in rows
                if row["individual_vs_inverse_logit_abs_diff"] is not None
            ),
            "nonzero_probability_difference_count": len(
                nonzero_probability_diffs
            ),
            "nonzero_probability_difference_with_zero_token_count": sum(
                row["zero_token_messages_after_masking_and_truncation"] > 0
                for row in nonzero_probability_diffs
            ),
            "nonzero_probability_difference_without_zero_token_count": sum(
                row["zero_token_messages_after_masking_and_truncation"] == 0
                for row in nonzero_probability_diffs
            ),
            "nonzero_inverse_logit_difference_count": len(
                nonzero_inverse_logit_diffs
            ),
            "nonzero_inverse_logit_difference_with_zero_token_count": sum(
                row["zero_token_messages_after_masking_and_truncation"] > 0
                for row in nonzero_inverse_logit_diffs
            ),
            "nonzero_inverse_logit_difference_without_zero_token_count": sum(
                row["zero_token_messages_after_masking_and_truncation"] == 0
                for row in nonzero_inverse_logit_diffs
            ),
        },
    }


def zero_token_content_audit(indices, windows):
    raw = pd.read_parquet(
        SPLITS_DIR / "test_raw.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "content"],
    ).set_index("chrono_idx")
    dataset = WindowDataset("test", "TOK")
    rows = []
    for index in indices:
        row = windows.iloc[int(index)]
        raw_contents = [
            raw.loc[chrono_idx, "content"]
            for chrono_idx in range(
                int(row["start_chrono_idx"]),
                int(row["end_chrono_idx"]) + 1,
            )
        ]
        zero_after_transform = sum(
            len(mask_content(content).split()[:32]) == 0
            for content in raw_contents
        )
        blank_before_transform = sum(
            content is None or str(content).strip() == ""
            for content in raw_contents
        )
        dataset_messages, _, _ = dataset[int(index)]
        zero_in_dataset = sum(int(len(message) == 0) for message in dataset_messages)
        rows.append(
            {
                "window_id": str(row["window_id"]),
                "zero_token_messages_after_masking_and_32_token_truncation": (
                    zero_after_transform
                ),
                "blank_content_messages_before_masking": blank_before_transform,
                "zero_token_messages_in_window_dataset": zero_in_dataset,
            }
        )
    return rows


def deletion_positions(rng):
    anchors = [0, 50, 99]
    choices = [position for position in range(WINDOW_SIZE) if position not in anchors]
    random_positions = rng.choice(choices, size=5, replace=False).tolist()
    return anchors + [int(position) for position in random_positions]


def deletion_mismatch_rows(dataset, windows, indices):
    model = load_model("TOK", 42)
    rng = np.random.RandomState(SAMPLE_SEED)
    rows = []
    for index in indices:
        index = int(index)
        messages, _, _ = dataset[index]
        messages = as_tok_message_list(messages)
        full_embeddings = cached_per_message_embeddings(model, messages)[0]
        window_id = str(windows.iloc[index]["window_id"])
        for position in deletion_positions(rng):
            shortened_messages = [
                message
                for message_index, message in enumerate(messages)
                if message_index != position
            ]
            shortened_embeddings = torch.cat(
                (full_embeddings[:position], full_embeddings[position + 1 :]),
                dim=0,
            )
            with torch.no_grad():
                original_logit = float(model([shortened_messages])[0].item())
                old_cached_logit = float(
                    legacy_unpadded_cached_logit(
                        model,
                        list(shortened_embeddings),
                    ).item()
                )
                fixed_cached_logit = float(
                    cached_pooled_logits(
                        model,
                        shortened_embeddings.unsqueeze(0),
                    )[-1].item()
                )
            rows.append(
                {
                    "window_id": window_id,
                    "window_index": index,
                    "deleted_position": position,
                    "original_shortened_logit": original_logit,
                    "legacy_unpadded_cached_logit": old_cached_logit,
                    "legacy_abs_difference": abs(
                        original_logit - old_cached_logit
                    ),
                    "fixed_cached_logit": fixed_cached_logit,
                    "fixed_abs_difference": abs(
                        original_logit - fixed_cached_logit
                    ),
                }
            )
    return rows


def cached_id_logit(model, message_embeddings):
    with torch.no_grad():
        encoded, _ = model.gru(message_embeddings.unsqueeze(0))
        attention_logits = model.attention(encoded).squeeze(-1)
        weights = torch.softmax(attention_logits, dim=1)
        pooled = torch.sum(encoded * weights.unsqueeze(-1), dim=1)
        return model.classifier(model.dropout(pooled)).squeeze(-1)


def equivalence_run(variant, sample_count):
    dataset = WindowDataset("test", variant)
    model = load_model(variant, 42)
    rng = np.random.RandomState(SAMPLE_SEED)
    indices = rng.choice(
        len(dataset),
        size=min(sample_count, len(dataset)),
        replace=False,
    )
    position_rng = np.random.RandomState(SAMPLE_SEED)
    max_difference = 0.0
    comparisons = 0
    started = time.perf_counter()
    for index in indices:
        messages, _, _ = dataset[int(index)]
        if variant == "ID":
            with torch.no_grad():
                full_embeddings = model.embedding(messages)
            positions = deletion_positions(position_rng)
            for position in positions:
                shortened_ids = torch.cat(
                    (messages[:position], messages[position + 1 :])
                )
                shortened_embeddings = torch.cat(
                    (
                        full_embeddings[:position],
                        full_embeddings[position + 1 :],
                    ),
                    dim=0,
                )
                with torch.no_grad():
                    original_logit = float(
                        model(shortened_ids.unsqueeze(0))[0][0].item()
                    )
                    cached_logit = float(
                        cached_id_logit(model, shortened_embeddings)[0].item()
                    )
        else:
            messages = as_tok_message_list(messages)
            full_embeddings = cached_per_message_embeddings(model, messages)[0]
            positions = deletion_positions(position_rng)
            for position in positions:
                shortened_messages = [
                    message
                    for message_index, message in enumerate(messages)
                    if message_index != position
                ]
                shortened_embeddings = torch.cat(
                    (full_embeddings[:position], full_embeddings[position + 1 :]),
                    dim=0,
                )
                with torch.no_grad():
                    original_logit = float(
                        model([shortened_messages])[0][0].item()
                    )
                    cached_logit = float(
                        cached_pooled_logits(
                            model,
                            shortened_embeddings.unsqueeze(0),
                        )[-1][0].item()
                    )
        max_difference = max(
            max_difference,
            abs(original_logit - cached_logit),
        )
        comparisons += len(positions)
    elapsed = time.perf_counter() - started
    return {
        "variant": variant,
        "seed": 42,
        "sample_windows": len(indices),
        "comparisons": comparisons,
        "deletion_positions": (
            "first, middle, last, plus five deterministic random distinct positions"
        ),
        "max_absolute_logit_difference": max_difference,
        "tolerance": EQUIVALENCE_TOLERANCE,
        "passed": max_difference <= EQUIVALENCE_TOLERANCE,
        "elapsed_seconds": elapsed,
    }


def source_evidence():
    project_root = Path(__file__).resolve().parents[1]
    phase3b_source = project_root / "src" / "phase3b_train.py"
    cached_test_source = project_root / "src" / "phase3c_cached_equivalence.py"
    prior_debug_source = project_root / "src" / "phase3c_debug.py"
    return {
        "original_tok_forward": function_source(TOKWindowEncoder.forward),
        "original_flat_and_offsets": source_excerpt_around(
            phase3b_source,
            "flat = torch.cat([",
            before=2,
            after=40,
        ),
        "cached_equivalence_flat_offsets_and_gru_input": source_excerpt_around(
            cached_test_source,
            "flat = torch.cat([",
            before=5,
            after=32,
        ),
        "fixed_cached_pooling_function": function_source(cached_pooled_logits),
        "fixed_cached_input_builder": function_source(
            cached_tok_gru_input
        ),
        "legacy_unpadded_cached_logit": function_source(
            legacy_unpadded_cached_logit
        ),
        "current_stage_instrumentation": function_source(stage_diffs_for_one),
        "prior_stage_zero_explanation": [
            "The prior probe obtained original_logit from model([shortened]).",
            "It separately built original_emb from the 99 remaining messages and "
            "ran model.gru(original_emb) for its intermediate-stage comparisons.",
            "Those intermediate comparisons therefore did not inspect the zero "
            "tensor padded and consumed by the original forward branch.",
        ],
        "shortened_input_test_construction": source_excerpt_around(
            cached_test_source,
            "shortened_messages = [",
            before=3,
            after=8,
        ),
        "masking_tokenization_and_unique_content_cache": source_excerpt_around(
            phase3b_source,
            "masked = mask_content(content)",
            before=2,
            after=8,
        ),
    }


def refresh_existing_report_evidence():
    if not REPORT_PATH.exists():
        raise FileNotFoundError(
            f"Cannot refresh evidence; report does not exist: {REPORT_PATH}"
        )
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    report["task_a"]["source_evidence"] = source_evidence()

    dataset = WindowDataset("test", "TOK")
    windows = pd.read_parquet(
        WINDOWS_DIR / "test_windows.parquet",
        engine="pyarrow",
    ).sort_values("window_index", kind="mergesort").reset_index(drop=True)
    model = load_model("TOK", 42)
    stage_checks = []
    for window_id in ("test_008789", "test_009067"):
        index = int(windows.index[windows["window_id"] == window_id][0])
        for position in (0, 50, 99):
            stage_checks.append(
                {
                    "window_id": window_id,
                    "position": position,
                    **stage_diffs_for_one(model, dataset, index, position),
                }
            )
    report["task_b"]["corrected_stage_checks"] = stage_checks
    with REPORT_PATH.open("w", encoding="utf-8") as destination:
        json.dump(report, destination, indent=2)
    print(
        f"Refreshed source line evidence and stage checks in {REPORT_PATH}; "
        f"{len(stage_checks)} checks recorded."
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--refresh-evidence",
        action="store_true",
        help="refresh source excerpts and corrected stage checks in the existing report",
    )
    args = parser.parse_args()
    if args.refresh_evidence:
        refresh_existing_report_evidence()
        return

    torch.set_num_threads(TORCH_CPU_THREADS)
    dataset = WindowDataset("test", "TOK")
    windows = pd.read_parquet(
        WINDOWS_DIR / "test_windows.parquet",
        engine="pyarrow",
    ).sort_values("window_index", kind="mergesort").reset_index(drop=True)
    sample_rng = np.random.RandomState(SAMPLE_SEED)
    sample_indices = sample_rng.choice(
        len(dataset),
        size=min(20, len(dataset)),
        replace=False,
    )

    print("Phase 3c-debug2: read-only diagnosis; no explanation metrics.")
    score_evidence = saved_score_and_batch_evidence(
        dataset,
        windows,
        sample_indices,
    )
    zero_audit = zero_token_content_audit(sample_indices, windows)
    print("Saved-score/batch summary:")
    print(json.dumps(score_evidence["summary"], indent=2))
    print("Zero-token audit:")
    for row in zero_audit:
        print(
            row["window_id"],
            "zero_after_mask_truncation=",
            row["zero_token_messages_after_masking_and_32_token_truncation"],
            "blank_content=",
            row["blank_content_messages_before_masking"],
        )

    mismatch_rows = deletion_mismatch_rows(
        dataset,
        windows,
        sample_indices,
    )
    print("Per-window deletion table (original vs pre-fix unpadded cached path):")
    print(
        "window_id,position,original_logit,cached_logit,absolute_difference,"
        "fixed_cached_logit,fixed_difference"
    )
    for row in mismatch_rows:
        print(
            f"{row['window_id']},{row['deleted_position']},"
            f"{row['original_shortened_logit']:.12g},"
            f"{row['legacy_unpadded_cached_logit']:.12g},"
            f"{row['legacy_abs_difference']:.12g},"
            f"{row['fixed_cached_logit']:.12g},"
            f"{row['fixed_abs_difference']:.12g}"
        )

    equivalence = []
    for sample_count in (20, 100):
        for variant in ("ID", "TOK"):
            result = equivalence_run(variant, sample_count)
            equivalence.append(result)
            print(
                f"Equivalence {variant} n={sample_count}: "
                f"max_abs_diff={result['max_absolute_logit_difference']:.12g}, "
                f"tolerance={EQUIVALENCE_TOLERANCE:g}, passed={result['passed']}, "
                f"elapsed={result['elapsed_seconds']:.2f}s"
            )

    report = {
        "task": "Phase 3c-debug2",
        "no_explanation_compute": True,
        "seed": SAMPLE_SEED,
        "sample_window_ids": [
            str(windows.iloc[int(index)]["window_id"])
            for index in sample_indices
        ],
        "task_a": {
            "hypothesis": (
                "An empty TOK message has no placeholder and max(1, len(array)) "
                "shifts subsequent EmbeddingBag offsets."
            ),
            "hypothesis_result": (
                "REJECTED: both paths add a one-token zero placeholder for an "
                "empty array, and the original offset advances by max(1, len(array))."
            ),
            "zero_token_audit": zero_audit,
            "saved_score_and_batch_evidence": score_evidence,
            "source_evidence": source_evidence(),
        },
        "task_b": {
            "deletion_rows": mismatch_rows,
            "legacy_max_absolute_difference": max(
                row["legacy_abs_difference"] for row in mismatch_rows
            ),
            "fixed_max_absolute_difference": max(
                row["fixed_abs_difference"] for row in mismatch_rows
            ),
            "maximum_rows": [
                row
                for row in mismatch_rows
                if row["legacy_abs_difference"]
                == max(item["legacy_abs_difference"] for item in mismatch_rows)
            ],
            "root_cause": [
                (
                    "After a deletion, TOKWindowEncoder.forward sees 99 messages; "
                    "its max_messages != 100 branch allocates zeros and never "
                    "copies the 99 pooled embeddings into that tensor."
                ),
                (
                    "The original then pads that all-zero tensor to 100 and runs "
                    "GRU/attention/classifier; the old cached path instead ran "
                    "GRU on the real 99 cached embeddings."
                ),
                (
                    "The previous stage-zero check manually ran GRU on separately "
                    "constructed 99-message embeddings, not the zero-padded tensor "
                    "that produced original_logit; the Linear is the same, but its "
                    "context input differs."
                ),
            ],
        },
        "task_c": {
            "equivalence_results": equivalence,
            "runtime_estimate_if_cached_fails": (
                "Not triggered because equivalence passed."
                if all(result["passed"] for result in equivalence)
                else "NOT VERIFIED; equivalence failed and run was stopped."
            ),
        },
    }

    with REPORT_PATH.open("w", encoding="utf-8") as destination:
        json.dump(report, destination, indent=2)
    pd.DataFrame(mismatch_rows).to_csv(DELETION_CSV_PATH, index=False)
    print(f"Saved: {REPORT_PATH}")
    print(f"Saved: {DELETION_CSV_PATH}")


if __name__ == "__main__":
    main()
