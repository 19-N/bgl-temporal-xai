import pytest
import torch

from src.phase3b_train import IDWindowEncoder, TOKWindowEncoder
from src.phase3c_debug import (
    cached_id_pooled_logits,
    cached_per_message_embeddings,
    cached_pooled_logits,
)


def independent_reference(model, variant, messages):
    if variant == "ID":
        embeddings = model.embedding(messages).unsqueeze(0)
    else:
        message_embeddings = []
        for tokens in messages:
            tokens = torch.as_tensor(tokens, dtype=torch.long)
            if tokens.numel() == 0:
                tokens = torch.zeros(1, dtype=torch.long)
            message_embeddings.append(
                model.embedding_bag(tokens, torch.zeros(1, dtype=torch.long))[0]
            )
        embeddings = torch.stack(message_embeddings).unsqueeze(0)

    encoded, _ = model.gru(embeddings)
    attention_logits = model.attention(encoded).squeeze(-1)
    attention_weights = torch.softmax(attention_logits, dim=1)
    context = torch.sum(encoded * attention_weights.unsqueeze(-1), dim=1)
    return model.classifier(model.dropout(context)).squeeze(-1)


def core_logits(model, embeddings):
    encoded, _ = model.gru(embeddings)
    attention_logits = model.attention(encoded).squeeze(-1)
    weights = torch.softmax(attention_logits, dim=1)
    context = torch.sum(encoded * weights.unsqueeze(-1), dim=1)
    return model.classifier(model.dropout(context)).squeeze(-1)


@pytest.mark.parametrize("variant", ("ID", "TOK"))
def test_variable_length_forward_uses_real_message_embeddings(variant):
    torch.manual_seed(19)
    if variant == "ID":
        model = IDWindowEncoder(vocab_size=16)
        messages = torch.tensor([2, 4, 6, 8], dtype=torch.long)
        real_embeddings = model.embedding(messages).unsqueeze(0)
    else:
        model = TOKWindowEncoder()
        messages = [
            torch.tensor([2, 4], dtype=torch.long),
            torch.tensor([6], dtype=torch.long),
            torch.tensor([], dtype=torch.long),
            torch.tensor([8, 10], dtype=torch.long),
        ]
        message_embeddings = []
        for tokens in messages:
            if tokens.numel() == 0:
                tokens = torch.zeros(1, dtype=torch.long)
            message_embeddings.append(
                model.embedding_bag(tokens, torch.zeros(1, dtype=torch.long))[0]
            )
        real_embeddings = torch.stack(message_embeddings).unsqueeze(0)

    model.eval()
    with torch.no_grad():
        if variant == "ID":
            actual, _ = model(messages.unsqueeze(0))
        else:
            actual, _ = model([messages])
        expected = core_logits(model, real_embeddings)
        zero_input = torch.zeros_like(real_embeddings)
        all_zero_logit = core_logits(model, zero_input)

    torch.testing.assert_close(actual, expected, rtol=0.0, atol=1e-6)
    assert not torch.allclose(actual, all_zero_logit, rtol=0.0, atol=1e-6)


@pytest.mark.parametrize("variant", ("ID", "TOK"))
def test_length_100_forward_matches_legacy_dense_computation(variant):
    torch.manual_seed(23)
    if variant == "ID":
        model = IDWindowEncoder(vocab_size=16)
        messages = torch.arange(100, dtype=torch.long).remainder(15)
        embeddings = model.embedding(messages).unsqueeze(0)
    else:
        model = TOKWindowEncoder()
        messages = [
            torch.tensor([position % 31, (position + 1) % 31], dtype=torch.long)
            for position in range(100)
        ]
        arrays = [
            tokens if tokens.numel() else torch.zeros(1, dtype=torch.long)
            for tokens in messages
        ]
        flat = torch.cat(arrays)
        offsets = []
        current = 0
        for tokens in arrays:
            offsets.append(current)
            current += max(1, len(tokens))
        embeddings = model.embedding_bag(
            flat,
            torch.as_tensor(offsets, dtype=torch.long),
        ).unsqueeze(0)

    model.eval()
    with torch.no_grad():
        actual, _ = model(messages.unsqueeze(0) if variant == "ID" else [messages])
        expected = core_logits(model, embeddings)

    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("variant", ("ID", "TOK"))
def test_cached_short_sequence_matches_independent_reference(variant):
    torch.manual_seed(31)
    if variant == "ID":
        model = IDWindowEncoder(vocab_size=16)
        messages = torch.tensor([1, 3, 5, 7], dtype=torch.long)
        cached_embeddings = model.embedding(messages).unsqueeze(0)
    else:
        model = TOKWindowEncoder()
        messages = [
            torch.tensor([3, 5], dtype=torch.long),
            torch.tensor([], dtype=torch.long),
            torch.tensor([7], dtype=torch.long),
            torch.tensor([9, 11], dtype=torch.long),
        ]
        cached_embeddings = cached_per_message_embeddings(model, messages)

    model.eval()
    with torch.no_grad():
        if variant == "ID":
            cached = cached_id_pooled_logits(model, cached_embeddings)[-1]
            reference = independent_reference(model, variant, messages)
        else:
            cached = cached_pooled_logits(model, cached_embeddings)[-1]
            reference = independent_reference(model, variant, messages)

    torch.testing.assert_close(cached, reference, rtol=0.0, atol=1e-6)


@pytest.mark.parametrize("variant", ("ID", "TOK"))
def test_ragged_batch_matches_individual_unpadded_sequences(variant):
    torch.manual_seed(37)
    if variant == "ID":
        model = IDWindowEncoder(vocab_size=16)
        sequences = [
            torch.tensor([1, 2, 3], dtype=torch.long),
            torch.tensor([4, 5, 6, 7, 8], dtype=torch.long),
        ]
    else:
        model = TOKWindowEncoder()
        sequences = [
            [
                torch.tensor([1], dtype=torch.long),
                torch.tensor([2, 3], dtype=torch.long),
            ],
            [
                torch.tensor([4, 5], dtype=torch.long),
                torch.tensor([6], dtype=torch.long),
                torch.tensor([7, 8], dtype=torch.long),
                torch.tensor([9], dtype=torch.long),
            ],
        ]

    model.eval()
    with torch.no_grad():
        batched_logits, batched_weights = model(sequences)
        individual_logits = []
        for sequence in sequences:
            if variant == "ID":
                individual_logits.append(model(sequence.unsqueeze(0))[0][0])
            else:
                individual_logits.append(model([sequence])[0][0])
    expected_logits = torch.stack(individual_logits)

    torch.testing.assert_close(
        batched_logits,
        expected_logits,
        rtol=0.0,
        atol=1e-6,
    )
    if variant == "TOK":
        assert torch.all(batched_weights[0, 2:] == 0)
    else:
        assert torch.all(batched_weights[0, 3:] == 0)
