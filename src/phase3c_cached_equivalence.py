import json
import time

import numpy as np
import pandas as pd
import torch

from .config import SPLITS_DIR, WINDOWS_DIR, PARSED_DIR, PROCESSED_DIR
from .phase3b_train import (
    IDWindowEncoder,
    TOKWindowEncoder,
    WindowDataset,
    mask_content,
    stable_token_hash,
)


def cached_loo_equivalence(variant, model_path, sample_count=20):
    torch.set_num_threads(12)
    dataset = WindowDataset("test", variant)
    if variant == "ID":
        model = IDWindowEncoder(dataset.num_id_embeddings)
    else:
        model = TOKWindowEncoder()
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    model.eval()

    max_difference = 0.0
    rng = np.random.RandomState(42)
    indices = rng.choice(len(dataset), size=min(sample_count, len(dataset)), replace=False)
    for data_index in indices:
        messages, _, _ = dataset[int(data_index)]
        position = rng.randint(0, 100)

        with torch.no_grad():
            if variant == "ID":
                original_full, _ = model(messages.unsqueeze(0))
                shortened = torch.cat(
                    (messages[:position], messages[position + 1:])
                ).unsqueeze(0)
                original_cached, _ = model(shortened)

                # Cached embeddings path: explicit embedding then GRU.
                embeddings = model.embedding(messages)
                cached_emb, _ = model.gru(embeddings.unsqueeze(0))
                attention_logits = model.attention(cached_emb).squeeze(-1)
                weights = torch.softmax(attention_logits, dim=1)
                pooled = torch.sum(cached_emb * weights.unsqueeze(-1), dim=1)
                cached_full = model.classifier(model.dropout(pooled)).squeeze(-1)

                shortened_embeddings = model.embedding(shortened[0])
                shortened_encoded, _ = model.gru(shortened_embeddings.unsqueeze(0))
                shortened_logits = model.attention(shortened_encoded).squeeze(-1)
                shortened_weights = torch.softmax(shortened_logits, dim=1)
                shortened_pooled = torch.sum(
                    shortened_encoded * shortened_weights.unsqueeze(-1),
                    dim=1,
                )
                cached_short = model.classifier(model.dropout(shortened_pooled)).squeeze(-1)

                difference_full = abs(
                    float(original_full[0].item()) - float(cached_full[0].item())
                )
                difference_short = abs(
                    float(original_cached[0].item()) - float(cached_short[0].item())
                )
                max_difference = max(max_difference, difference_full, difference_short)
            else:
                # Verify through separate per-message embedding bags + GRU.
                original_full, _ = model([messages])
                shortened_messages = [
                    message for index, message in enumerate(messages)
                    if index != position
                ]
                original_short, _ = model([shortened_messages])

                arrays = [
                    torch.as_tensor(array, dtype=torch.long)
                    for array in shortened_messages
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
                embedded = model.embedding_bag(
                    flat,
                    torch.as_tensor(offsets, dtype=torch.long),
                )
                cached_input = embedded.unsqueeze(0)
                if embedded.shape[0] != 100:
                    cached_input = embedded.new_zeros(
                        1,
                        embedded.shape[0],
                        embedded.shape[1],
                    )
                if cached_input.shape[1] != 100:
                    cached_input = torch.nn.functional.pad(
                        cached_input,
                        (0, 0, 0, 100 - cached_input.shape[1]),
                    )
                encoded, _ = model.gru(cached_input)
                attention_logits = model.attention(encoded).squeeze(-1)
                weights = torch.softmax(attention_logits, dim=1)
                pooled = torch.sum(encoded * weights.unsqueeze(-1), dim=1)
                cached_short = model.classifier(model.dropout(pooled)).squeeze(-1)
                difference = abs(
                    float(original_short[0].item()) - float(cached_short[0].item())
                )
                max_difference = max(max_difference, difference)

    return max_difference


def main():
    report = {}
    for variant in ("ID", "TOK"):
        max_difference = cached_loo_equivalence(
            variant,
            PROCESSED_DIR / "models" / (
                "id_seed42.pt" if variant == "ID" else "tok_seed42.pt"
            ),
        )
        report[variant] = {
            "sample_windows": 20,
            "max_absolute_logit_difference": max_difference,
            "threshold_1e5": 1e-5,
            "passed": max_difference <= 1e-5,
        }
        print(
            f"{variant} cached equivalence max_difference="
            f"{max_difference:.12g} passed={report[variant]['passed']}"
        )
        if not report[variant]["passed"]:
            report["status"] = "STOP: cached equivalence failed"
            break
    else:
        report["status"] = "passed"

    output = PROCESSED_DIR / "phase3c_equivalence.json"
    with open(output, "w", encoding="utf-8") as destination:
        json.dump(report, destination, indent=2)
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
