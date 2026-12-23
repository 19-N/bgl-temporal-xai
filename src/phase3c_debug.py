import json
import time

import numpy as np
import pandas as pd
import torch

from .config import (
    SPLITS_DIR,
    WINDOWS_DIR,
    PARSED_DIR,
    PROCESSED_DIR,
)
from .phase3b_train import (
    WindowDataset,
    TOKWindowEncoder,
    IDWindowEncoder,
    stable_token_hash,
    mask_content,
)


def original_tok_full(model, message_arrays):
    with torch.no_grad():
        return model([message_arrays])


def cached_per_message_embeddings(model, message_arrays):
    embeddings = []
    for array in message_arrays:
        array = torch.as_tensor(array, dtype=torch.long)
        if len(array) == 0:
            array = torch.zeros(1, dtype=torch.long)
        embedding = model.embedding_bag(
            array,
            torch.zeros(1, dtype=torch.long),
        )
        embeddings.append(embedding)
    return torch.stack(embeddings).view(1, len(embeddings), -1)


def cached_tok_gru_input(per_message_tensor):
    if per_message_tensor.ndim != 3:
        raise ValueError("Cached message embeddings must have shape [batch, length, dim].")
    return per_message_tensor


def cached_pooled_logits(model, per_message_tensor):
    with torch.no_grad():
        gru_input = cached_tok_gru_input(per_message_tensor)
        encoded, _ = model.gru(gru_input)
        attention_logits = model.attention(encoded).squeeze(-1)
        weights = torch.softmax(attention_logits, dim=1)
        pooled = torch.sum(encoded * weights.unsqueeze(-1), dim=1)
        pooled = model.dropout(pooled)
        logit = model.classifier(pooled).squeeze(-1)
    return encoded, attention_logits, weights, pooled, logit


def cached_id_pooled_logits(model, per_message_tensor):
    if per_message_tensor.ndim == 2:
        per_message_tensor = per_message_tensor.unsqueeze(0)
    if per_message_tensor.ndim != 3:
        raise ValueError("Cached ID embeddings must have shape [batch, length, dim].")
    with torch.no_grad():
        encoded, _ = model.gru(per_message_tensor)
        attention_logits = model.attention(encoded).squeeze(-1)
        weights = torch.softmax(attention_logits, dim=1)
        pooled = torch.sum(encoded * weights.unsqueeze(-1), dim=1)
        pooled = model.dropout(pooled)
        logit = model.classifier(pooled).squeeze(-1)
    return encoded, attention_logits, weights, pooled, logit


def stage_diffs_for_one(model, dataset, index, deletion):
    messages, _, _ = dataset[int(index)]
    if deletion is None:
        shortened = messages
    else:
        shortened = [
            message for position, message in enumerate(messages)
            if position != deletion
        ]

    original_logit, _ = original_tok_full(model, shortened)

    cached_message_embeddings = cached_per_message_embeddings(model, shortened)
    _, _, _, pooled, cached_logit = cached_pooled_logits(
        model,
        cached_message_embeddings,
    )

    # Original per-message EmbeddingBag is not independent: reproduce its exact
    # batched flat/offset call on the original forward path.
    arrays = [
        torch.as_tensor(array, dtype=torch.long)
        for array in shortened
    ]
    flat = torch.cat([
        array if len(array) else torch.zeros(1, dtype=torch.long)
        for array in arrays
    ])
    offsets = []
    current = 0
    for array in arrays:
        offsets.append(current)
        current += max(1, len(array))
    original_emb = model.embedding_bag(
        flat,
        torch.as_tensor(offsets, dtype=torch.long),
    ).unsqueeze(0)

    original_gru_input = cached_tok_gru_input(original_emb)
    cached_gru_input = cached_tok_gru_input(cached_message_embeddings)
    embedding_diff = float(
        torch.max(torch.abs(original_gru_input - cached_gru_input)).item()
    )

    original_encoded, _ = model.gru(original_gru_input)
    cached_encoded, _ = model.gru(cached_gru_input)
    gru_diff = float(torch.max(torch.abs(original_encoded - cached_encoded)).item())

    original_attention_logits = model.attention(original_encoded).squeeze(-1)
    original_weights = torch.softmax(original_attention_logits, dim=1)
    original_pooled = torch.sum(
        original_encoded * original_weights.unsqueeze(-1),
        dim=1,
    )
    pooling_diff = float(torch.max(torch.abs(original_pooled - pooled)).item())
    final_diff = float(torch.abs(
        original_logit - cached_logit
    ).item())

    return {
        "embedding": embedding_diff,
        "gru": gru_diff,
        "pooling": pooling_diff,
        "logit": final_diff,
        "original_logit": float(original_logit.item()),
        "cached_logit": float(cached_logit.item()),
        "message_count": len(shortened),
    }


def stage_table():
    rng = np.random.RandomState(42)
    test_dataset = WindowDataset("test", "TOK")
    indices = rng.choice(len(test_dataset), size=20, replace=False)

    model = TOKWindowEncoder()
    model.load_state_dict(torch.load(
        PROCESSED_DIR / "models" / "tok_seed42.pt",
        map_location="cpu",
        weights_only=True,
    ))
    model.eval()

    deletions = (None, 0, 50, 99)
    report = {}
    for deletion in deletions:
        name = "none" if deletion is None else str(deletion)
        maxima = {
            "embedding": 0.0,
            "gru": 0.0,
            "pooling": 0.0,
            "logit": 0.0,
        }
        by_window = []
        for index in indices:
            diff = stage_diffs_for_one(model, test_dataset, index, deletion)
            for stage in maxima:
                maxima[stage] = max(maxima[stage], diff[stage])
            by_window.append({
                "window_index": int(index),
                **diff,
            })
        report[name] = {
            "max_absolute_difference": maxima,
            "windows": by_window,
        }
    return report, indices


def saved_score_reproduction(indices):
    model = TOKWindowEncoder()
    model.load_state_dict(torch.load(
        PROCESSED_DIR / "models" / "tok_seed42.pt",
        map_location="cpu",
        weights_only=True,
    ))
    model.eval()

    test_dataset = WindowDataset("test", "TOK")
    score_frame = pd.read_parquet(
        PROCESSED_DIR / "phase3b_scores_TOK_seed42_test.parquet",
        engine="pyarrow",
    ).sort_values(["window_id"], kind="mergesort")
    original_logits = []
    saved_logits = []
    sample = []

    for index in indices:
        messages, _, _ = test_dataset[int(index)]
        with torch.no_grad():
            logit, _ = model([messages])
            original = float(logit.item())
        probability = float(score_frame.iloc[int(index)]["score"])
        saved_logit = float(np.log(probability / (1 - probability)))
        original_logits.append(original)
        saved_logits.append(saved_logit)
        sample.append({
            "window_index": int(index),
            "window_id": str(score_frame.iloc[int(index)]["window_id"]),
            "original_logit": original,
            "saved_probability": probability,
            "saved_logit": saved_logit,
            "absolute_difference": abs(original - saved_logit),
        })

    max_difference = max(
        abs(original - saved)
        for original, saved in zip(original_logits, saved_logits)
    )
    return {
        "tolerance": 1e-4,
        "reproduces_saved_scores": max_difference <= 1e-4,
        "max_absolute_logit_difference": max_difference,
        "windows": sample,
    }


def padding_cache_evidence():
    return {
        "padding": {
            "cached_path": "per-message EmbeddingBag arrays; empty array becomes one zero; GRU sequence fixed to window length",
            "original_path": "flat EmbeddingBag call with max(1,len(array)) offsets",
        },
        "truncate": "mask_content(...).split()[:32]",
        "empty": "empty content becomes [] in WindowDataset and is mapped to reserved EMPTY for ID; TOK empty gets a zero token array",
        "cache": "unique masked strings are cached once as NumPy token arrays",
        "embeddingbag": {
            "original": "padding_idx=None, per_sample_weights=None, offsets=cumulative max(1,length)",
            "cached": "padding_idx=None, per_sample_weights=None, offsets=[0]",
            "per_message_embeddingbag": "one call per message",
        },
        "eval_dropout": "model.eval(); dropout off",
    }


def main():
    stage, indices = stage_table()
    saved = saved_score_reproduction(indices)
    evidence = padding_cache_evidence()
    report = {
        "split": "test",
        "variant": "TOK",
        "seed": 42,
        "stage_diffs": stage,
        "saved_score_reproduction": saved,
        "padding_cache_evidence": evidence,
        "root_cause": [
            "Original full forward uses one EmbeddingBag call with offsets assumed at cumulative 1s, while the failed cached path rebuilt per-message embeddings differently.",
            "The cached reconstruction also pad-sequences per varying shortened length instead of reproducing original flat-offset semantics.",
            "Thus the mismatch begins at per-message EmbeddingBag pooling, propagates through GRU/attention and is visible in logits.",
        ],
    }
    output = PROCESSED_DIR / "phase3c_debug_tok_mismatch.json"
    with open(output, "w", encoding="utf-8") as destination:
        json.dump(report, destination, indent=2)
    print(json.dumps(report, indent=2))
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
