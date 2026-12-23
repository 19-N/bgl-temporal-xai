import json
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_score, recall_score, f1_score
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import (
    pad_sequence,
    pack_padded_sequence,
    pad_packed_sequence,
)

from .config import (
    DRAIN_MASKING_RULES,
    SPLITS_DIR,
    WINDOWS_DIR,
    PARSED_DIR,
    PROCESSED_DIR,
    FIGURES_DIR,
    TORCH_CPU_THREADS,
    EMBED_DIM,
    GRU_HIDDEN_DIM,
    ATTENTION_DIM,
    NEURAL_DROPOUT,
    NEURAL_LR,
    NEURAL_BATCH_SIZE,
    NEURAL_MAX_EPOCHS,
    EARLY_STOP_PATIENCE,
    NEURAL_SEEDS,
    TOK_HASH_BUCKETS,
    TOK_MAX_TOKENS_PER_MESSAGE,
)


def mask_content(content):
    import re
    masked = "" if content is None else str(content)
    for pattern, mask in DRAIN_MASKING_RULES:
        masked = re.sub(pattern, f"<{mask}>", masked)
    return masked


def stable_token_hash(token):
    import zlib
    return zlib.crc32(token.encode("utf-8")) % TOK_HASH_BUCKETS


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class WindowDataset(Dataset):
    def __init__(self, split_name, variant):
        split = pd.read_parquet(
            SPLITS_DIR / f"{split_name}_raw.parquet",
            engine="pyarrow",
            columns=["chrono_idx", "content", "is_anomaly"],
        ).sort_values(["chrono_idx"], kind="mergesort")
        by_idx = split.set_index("chrono_idx")
        template_ids = pd.read_parquet(
            PARSED_DIR / f"{split_name}_templates.parquet",
            engine="pyarrow",
            columns=["chrono_idx", "template_id"],
        ).set_index("chrono_idx")["template_id"]
        windows = pd.read_parquet(
            WINDOWS_DIR / f"{split_name}_windows.parquet",
            engine="pyarrow",
        ).sort_values(["window_index"], kind="mergesort")

        train_templates = set(
            pd.read_parquet(
                PARSED_DIR / "train_templates.parquet",
                engine="pyarrow",
                columns=["template_id"],
            )["template_id"].unique().tolist()
        )
        train_templates = sorted(template_id for template_id in train_templates if template_id >= 0)
        id_map = {-2: 1, -1: 0}
        id_map.update({
            template_id: index + 2
            for index, template_id in enumerate(train_templates)
        })

        cache = {}
        id_rows = []
        tok_rows = []
        labels = []
        empty_masks = []

        for row in windows.itertuples(index=False):
            ids = []
            toks = []
            empty_flags = []
            for chrono_idx in range(int(row.start_chrono_idx), int(row.end_chrono_idx) + 1):
                content = by_idx.loc[chrono_idx, "content"]
                template_id = int(template_ids.loc[chrono_idx])
                ids.append(id_map.get(template_id, 0))

                masked = mask_content(content)
                if masked not in cache:
                    tokens = masked.split()[:TOK_MAX_TOKENS_PER_MESSAGE]
                    cache[masked] = np.asarray(
                        [stable_token_hash(token) for token in tokens],
                        dtype="int64",
                    )
                toks.append(cache[masked])
                empty_flags.append(int(str(content).strip() == ""))

            id_rows.append(np.asarray(ids, dtype="int64"))
            tok_rows.append(toks)
            labels.append(int(row.window_label))
            empty_masks.append(int(any(empty_flags)))

        self.variant = variant
        self.id_rows = id_rows
        self.tok_rows = tok_rows
        self.labels = np.asarray(labels, dtype="float32")
        self.empty_masks = np.asarray(empty_masks, dtype="int64")
        self.num_id_embeddings = len(id_map)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        if self.variant == "ID":
            messages = torch.from_numpy(self.id_rows[index])
        else:
            message_arrays = []
            for tokens in self.tok_rows[index]:
                message_arrays.append(torch.from_numpy(tokens))
            messages = message_arrays
        return messages, torch.tensor(self.labels[index]), torch.tensor(self.empty_masks[index])


class IDWindowEncoder(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, EMBED_DIM)
        self.gru = nn.GRU(
            EMBED_DIM,
            GRU_HIDDEN_DIM,
            batch_first=True,
            bidirectional=True,
        )
        self.attention = nn.Linear(GRU_HIDDEN_DIM * 2, 1)
        self.dropout = nn.Dropout(NEURAL_DROPOUT)
        self.classifier = nn.Linear(GRU_HIDDEN_DIM * 2, 1)

    def forward(self, message_ids):
        if isinstance(message_ids, (list, tuple)):
            sequences = [
                torch.as_tensor(
                    sequence,
                    dtype=torch.long,
                    device=self.embedding.weight.device,
                )
                for sequence in message_ids
            ]
            if any(sequence.ndim != 1 or sequence.numel() == 0 for sequence in sequences):
                raise ValueError("ID message sequences must be non-empty 1D tensors.")
            lengths = torch.as_tensor(
                [sequence.numel() for sequence in sequences],
                dtype=torch.long,
            )
            padded_ids = pad_sequence(sequences, batch_first=True)
            embedded = self.embedding(padded_ids)
            if bool(torch.all(lengths == lengths[0])):
                encoded, _ = self.gru(embedded)
                valid_mask = None
            else:
                packed = pack_padded_sequence(
                    embedded,
                    lengths.cpu(),
                    batch_first=True,
                    enforce_sorted=False,
                )
                packed_encoded, _ = self.gru(packed)
                encoded, _ = pad_packed_sequence(
                    packed_encoded,
                    batch_first=True,
                    total_length=embedded.shape[1],
                )
                valid_mask = (
                    torch.arange(encoded.shape[1], device=encoded.device)[None, :]
                    < lengths.to(encoded.device)[:, None]
                )
        else:
            embedded = self.embedding(message_ids)
            encoded, _ = self.gru(embedded)
            valid_mask = None

        logits = self.attention(encoded).squeeze(-1)
        if valid_mask is not None:
            logits = logits.masked_fill(
                ~valid_mask,
                torch.finfo(logits.dtype).min,
            )
        weights = torch.softmax(logits, dim=1)
        pooled = torch.sum(encoded * weights.unsqueeze(-1), dim=1)
        pooled = self.dropout(pooled)
        return self.classifier(pooled).squeeze(-1), weights


class TOKWindowEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding_bag = nn.EmbeddingBag(
            TOK_HASH_BUCKETS,
            EMBED_DIM,
            mode="mean",
            sparse=False,
        )
        self.gru = nn.GRU(
            EMBED_DIM,
            GRU_HIDDEN_DIM,
            batch_first=True,
            bidirectional=True,
        )
        self.attention = nn.Linear(GRU_HIDDEN_DIM * 2, 1)
        self.dropout = nn.Dropout(NEURAL_DROPOUT)
        self.classifier = nn.Linear(GRU_HIDDEN_DIM * 2, 1)

    def forward(self, message_token_batches):
        batch_size = len(message_token_batches)
        pooled_messages = []
        for message_arrays in message_token_batches:
            arrays = [
                torch.as_tensor(array, dtype=torch.long, device=message_arrays[0].device)
                for array in message_arrays
            ]
            flat = torch.cat([
                array if len(array) else torch.zeros(1, dtype=torch.long, device=arrays[0].device)
                for array in arrays
            ])
            offsets = []
            current = 0
            for array in arrays:
                offsets.append(current)
                current += max(1, len(array))
            offset_tensor = torch.as_tensor(offsets, dtype=torch.long, device=flat.device)
            pooled = self.embedding_bag(flat, offset_tensor)
            pooled_messages.append(pooled)
        if any(message.shape[0] == 0 for message in pooled_messages):
            raise ValueError("TOK windows must contain at least one message.")
        lengths = torch.as_tensor(
            [message.shape[0] for message in pooled_messages],
            dtype=torch.long,
        )
        if bool(torch.all(lengths == lengths[0])):
            encoded, _ = self.gru(torch.stack(pooled_messages))
            valid_mask = None
        else:
            padded = pad_sequence(pooled_messages, batch_first=True)
            packed = pack_padded_sequence(
                padded,
                lengths.cpu(),
                batch_first=True,
                enforce_sorted=False,
            )
            packed_encoded, _ = self.gru(packed)
            encoded, _ = pad_packed_sequence(
                packed_encoded,
                batch_first=True,
                total_length=padded.shape[1],
            )
            valid_mask = (
                torch.arange(encoded.shape[1], device=encoded.device)[None, :]
                < lengths.to(encoded.device)[:, None]
            )
        logits = self.attention(encoded).squeeze(-1)
        if valid_mask is not None:
            logits = logits.masked_fill(
                ~valid_mask,
                torch.finfo(logits.dtype).min,
            )
        weights = torch.softmax(logits, dim=1)
        context = torch.sum(encoded * weights.unsqueeze(-1), dim=1)
        context = self.dropout(context)
        return self.classifier(context).squeeze(-1), weights


def id_collate(batch):
    messages = torch.stack([item[0] for item in batch])
    labels = torch.stack([item[1] for item in batch])
    empty = torch.stack([item[2] for item in batch])
    return messages, labels, empty


def tok_collate(batch):
    messages = [item[0] for item in batch]
    labels = torch.stack([item[1] for item in batch])
    empty = torch.stack([item[2] for item in batch])
    return messages, labels, empty


def choose_val_threshold(labels, scores):
    best_threshold = 0.0
    best_f1 = -1.0
    for threshold in np.unique(np.asarray(scores)):
        predicted = np.asarray(scores) >= threshold
        f1 = f1_score(labels, predicted, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = float(threshold)
    return best_threshold


def metrics(labels, scores, threshold):
    predicted = np.asarray(scores) >= threshold
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    return {
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "auprc": float(average_precision_score(labels, scores)),
        "random_positive_rate": float(labels.mean()) if len(labels) else 0.0,
    }


def train_one_variant_seed(variant, seed):
    set_seed(seed)
    torch.set_num_threads(TORCH_CPU_THREADS)
    train = WindowDataset("train", variant)
    val = WindowDataset("val", variant)
    test = WindowDataset("test", variant)

    pos_weight = torch.tensor(
        [
            ((1.0 - train.labels.mean()) / max(train.labels.mean(), 1e-12))
            if train.labels.mean() > 0
            else 1.0
        ],
        dtype=torch.float32,
    )

    if variant == "ID":
        model = IDWindowEncoder(train.num_id_embeddings)
        collate = id_collate
    else:
        model = TOKWindowEncoder()
        collate = tok_collate

    optimizer = torch.optim.Adam(model.parameters(), lr=NEURAL_LR)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    train_loader = DataLoader(
        train,
        batch_size=NEURAL_BATCH_SIZE,
        shuffle=True,
        collate_fn=collate,
    )
    val_loader = DataLoader(
        val,
        batch_size=NEURAL_BATCH_SIZE,
        shuffle=False,
        collate_fn=collate,
    )

    best_val_loss = float("inf")
    no_improvement = 0
    epoch_runtimes = []
    for epoch in range(1, NEURAL_MAX_EPOCHS + 1):
        started = time.time()
        model.train()
        for batch in train_loader:
            if variant == "ID":
                messages, labels, _ = batch
            else:
                messages, labels, _ = batch
                messages = [
                    [torch.as_tensor(array, dtype=torch.long) for array in window]
                    for window in messages
                ]
            optimizer.zero_grad()
            logits, _ = model(messages)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                if variant == "ID":
                    messages, labels, _ = batch
                else:
                    messages, labels, _ = batch
                    messages = [
                        [torch.as_tensor(array, dtype=torch.long) for array in window]
                        for window in messages
                    ]
                logits, _ = model(messages)
                val_losses.append(float(criterion(logits, labels)))
        val_loss = float(np.mean(val_losses))
        runtime = time.time() - started
        epoch_runtimes.append(runtime)
        print(
            f"{variant} seed={seed} epoch={epoch}: "
            f"val_loss={val_loss:.6f} runtime={runtime:.2f}s"
        )
        if epoch == 1 and runtime > 900:
            return None, {
                "stop": "first_epoch_exceeded_15_minutes",
                "runtime_seconds": runtime,
            }

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improvement = 0
            best_state = {
                key: value.detach().cpu()
                for key, value in model.state_dict().items()
            }
        else:
            no_improvement += 1
            if no_improvement >= EARLY_STOP_PATIENCE:
                print(f"{variant} seed={seed}: early stopping at epoch {epoch}")
                break

    model.load_state_dict(best_state)
    test_loader = DataLoader(
        test,
        batch_size=NEURAL_BATCH_SIZE,
        shuffle=False,
        collate_fn=collate,
    )
    val_loader = DataLoader(
        val,
        batch_size=NEURAL_BATCH_SIZE,
        shuffle=False,
        collate_fn=collate,
    )

    def predict(loader):
        model.eval()
        scores = []
        with torch.no_grad():
            for batch in loader:
                if variant == "ID":
                    messages, _, _ = batch
                else:
                    messages, _, _ = batch
                    messages = [
                        [torch.as_tensor(array, dtype=torch.long) for array in window]
                        for window in messages
                    ]
                logits, _ = model(messages)
                scores.extend(torch.sigmoid(logits).cpu().numpy().tolist())
        return np.asarray(scores)

    val_scores = predict(val_loader)
    test_scores = predict(test_loader)
    threshold = choose_val_threshold(val.labels, val_scores)

    val_metrics = metrics(val.labels, val_scores, threshold)
    test_metrics = metrics(test.labels, test_scores, threshold)

    output_dir = PROCESSED_DIR / "models"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / f"{variant.lower()}_seed{seed}.pt"
    torch.save(model.state_dict(), model_path)

    val_windows = pd.read_parquet(
        WINDOWS_DIR / "val_windows.parquet",
        engine="pyarrow",
        columns=["window_id"],
    )
    test_windows = pd.read_parquet(
        WINDOWS_DIR / "test_windows.parquet",
        engine="pyarrow",
        columns=["window_id"],
    )
    pd.DataFrame({
        "window_id": val_windows["window_id"].tolist(),
        "score": val_scores,
        "label": val.labels,
    }).to_parquet(
        PROCESSED_DIR / f"phase3b_scores_{variant}_seed{seed}_val.parquet",
        index=False,
        engine="pyarrow",
    )
    pd.DataFrame({
        "window_id": test_windows["window_id"].tolist(),
        "score": test_scores,
        "label": test.labels,
    }).to_parquet(
        PROCESSED_DIR / f"phase3b_scores_{variant}_seed{seed}_test.parquet",
        index=False,
        engine="pyarrow",
    )

    return {
        "variant": variant,
        "seed": seed,
        "threshold": threshold,
        "epoch_runtimes": epoch_runtimes,
        "val": val_metrics,
        "test": test_metrics,
        "model_path": str(model_path),
    }, None


def main():
    torch.set_num_threads(TORCH_CPU_THREADS)
    print("===== PHASE 3b NEURAL MODELS =====")
    all_results = {}
    for variant in ("ID", "TOK"):
        all_results[variant] = []
        for seed in NEURAL_SEEDS:
            print(f"Training {variant} seed={seed}")
            result, stop = train_one_variant_seed(variant, seed)
            if stop:
                print(
                    f"STOP: first epoch exceeded 15 minutes "
                    f"for {variant} seed={seed}: "
                    f"{stop['runtime_seconds']:.2f}s"
                )
                report = {
                    "phase": "3b",
                    "status": "stopped",
                    "stop_reason": stop,
                    "partial_results": all_results,
                }
                with open(PROCESSED_DIR / "phase3b_metrics.json", "w", encoding="utf-8") as destination:
                    json.dump(report, destination, indent=2)
                return
            all_results[variant].append(result)
            print(
                f"{variant} seed={seed} first_epoch_runtime="
                f"{result['epoch_runtimes'][0]:.2f}s"
            )

    report = {
        "phase": "3b",
        "status": "completed",
        "cpu_threads": TORCH_CPU_THREADS,
        "seeds": NEURAL_SEEDS,
        "results": all_results,
    }
    with open(PROCESSED_DIR / "phase3b_metrics.json", "w", encoding="utf-8") as destination:
        json.dump(report, destination, indent=2)

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    names = []
    val_f1 = []
    test_f1 = []
    for variant in ("ID", "TOK"):
        names.append(variant)
        val_f1.append(
            float(np.mean([item["val"]["f1"] for item in all_results[variant]]))
        )
        test_f1.append(
            float(np.mean([item["test"]["f1"] for item in all_results[variant]]))
        )
    x = np.arange(len(names))
    ax.bar(x - 0.18, val_f1, 0.36, label="val F1")
    ax.bar(x + 0.18, test_f1, 0.36, label="test F1")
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
