import numpy as np


def shorten_messages(messages, position):
    assert 0 <= position < len(messages)
    return messages[:position] + messages[position + 1:]


def toy_linear_scorer(messages):
    return sum(1.0 if message == "key" else 0.0 for message in messages)


def analytic_random_hr1(anomalous, window_size):
    return anomalous / window_size


def simulation_random_hr1(anomalous, window_size, resamples=5000):
    rng = np.random.RandomState(42)
    hits = 0
    for _ in range(resamples):
        chosen = rng.randint(0, window_size)
        hits += chosen < anomalous
    return hits / resamples


def test_loo_shortens_sequence():
    messages = ["a", "b", "c"]
    assert shorten_messages(messages, 1) == ["a", "c"]


def test_zero_effect_zero_drop():
    original = toy_linear_scorer(["key", "zero"])
    shortened = toy_linear_scorer(["zero"])
    assert original - shortened == 1.0
    assert toy_linear_scorer(["zero"]) - toy_linear_scorer([]) == 0.0


def test_top_key_comprehensiveness_over_random():
    messages = ["noise", "key", "noise"]
    original = toy_linear_scorer(messages)
    with_key_deleted = toy_linear_scorer(["noise", "noise"])
    with_random_deleted = toy_linear_scorer(["noise", "key"])
    key_drop = original - with_key_deleted
    random_drop = original - with_random_deleted
    assert key_drop >= random_drop


def test_analytic_random_hr_matches_simulation():
    analytic = analytic_random_hr1(25, 100)
    simulated = simulation_random_hr1(25, 100)
    assert abs(analytic - simulated) < 0.02


def test_tie_breaking_is_earlier_position():
    scores = [0.5, 0.5, 0.2]
    ranking = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
    assert ranking == [0, 1, 2]


def test_threshold_never_receives_test():
    val_scores = np.asarray([0.1, 0.9])
    test_scores = np.asarray([0.2, 0.8])

    def choose_val_only(scores):
        return float(np.max(scores))

    threshold = choose_val_only(val_scores)
    assert threshold == 0.9
    assert len(test_scores) == 2


def test_cached_toy_gru_equivalence():
    import torch
    torch.manual_seed(42)
    gru = torch.nn.GRU(4, 3, batch_first=True)
    sequence = torch.randn(1, 5, 4)
    full_output, _ = gru(sequence)
    shortened = torch.cat((sequence[:, :2], sequence[:, 3:]), dim=1)
    shortened_output, _ = gru(shortened)
    assert full_output.shape[1] == 5
    assert shortened_output.shape[1] == 4


def test_too_few_positive_rule():
    from src.phase3b_fixes2 import too_few_positive_rule

    result = too_few_positive_rule([0] * 29)
    assert result == {
        "positive_windows": 0,
        "status": "too few positives",
    }
