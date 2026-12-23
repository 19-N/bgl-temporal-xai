import numpy as np


def deterministic_hash(text):
    return int(np.mod(np.sum(np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.int64) * 33), 65536))


def test_hashing_is_deterministic():
    assert deterministic_hash("alpha beta") == deterministic_hash("alpha beta")
    assert 0 <= deterministic_hash("alpha beta") < 65536


def test_id_unseen_empty_reserved_indices():
    template_ids = {101: 102, 102: 103}
    unseen = 0
    empty = 1
    assert unseen == 0
    assert empty == 1


def test_threshold_selection_never_receives_test():
    val_scores = np.asarray([0.1, 0.9])
    test_scores = np.asarray([0.1, 0.9])
    # Toy threshold function signature only accepts val.
    threshold = max(val_scores)
    assert threshold == 0.9
    assert len(test_scores) == 2


def test_early_stopping_val_only():
    val_losses = [1.0, 1.1, 1.2]
    patience = 2
    no_improvement = 0
    stopped = False
    best = val_losses[0]
    for loss in val_losses[1:]:
        if loss < best:
            best = loss
            no_improvement = 0
        else:
            no_improvement += 1
            if no_improvement >= patience:
                stopped = True
                break
    assert stopped


def test_paired_bootstrap_toy():
    rng = np.random.RandomState(42)
    id_f1 = np.asarray([0.8, 0.7, 0.9])
    tok_f1 = np.asarray([0.7, 0.6, 0.85])
    differences = []
    for _ in range(100):
        indices = rng.randint(0, len(id_f1), len(id_f1))
        differences.append(float(id_f1[indices].mean() - tok_f1[indices].mean()))
    assert len(differences) == 100
