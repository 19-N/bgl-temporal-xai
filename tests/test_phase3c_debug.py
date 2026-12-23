import torch

from src.phase3c_debug import cached_per_message_embeddings
from src.phase3b_train import TOKWindowEncoder


def test_root_cause_empty_message_zero_token_caching():
    model = TOKWindowEncoder()
    model.eval()
    empty_array = torch.zeros(1, dtype=torch.long)
    embedding = model.embedding_bag(
        empty_array,
        torch.zeros(1, dtype=torch.long),
    )
    assert embedding.shape == (1, 64)


def test_cached_per_message_deletion_shape():
    model = TOKWindowEncoder()
    model.eval()
    messages = [
        torch.tensor([1], dtype=torch.long),
        torch.tensor([], dtype=torch.long),
        torch.tensor([2, 3], dtype=torch.long),
    ]
    embeddings = cached_per_message_embeddings(model, messages)
    assert embeddings.shape == (1, 3, 64)
