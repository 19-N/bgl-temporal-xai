import torch

from src.phase3b_train import TOKWindowEncoder
from src.phase3c_debug import (
    cached_per_message_embeddings,
    cached_pooled_logits,
)


def test_cached_tok_deletion_matches_variable_length_forward():
    torch.manual_seed(42)
    model = TOKWindowEncoder()
    model.eval()
    shortened_messages = [
        torch.tensor([position % 101], dtype=torch.long)
        for position in range(99)
    ]

    with torch.no_grad():
        original_logit, _ = model([shortened_messages])
        cached_embeddings = cached_per_message_embeddings(
            model,
            shortened_messages,
        )
        cached_logit = cached_pooled_logits(model, cached_embeddings)[-1]

    torch.testing.assert_close(cached_logit, original_logit, rtol=0.0, atol=1e-5)
