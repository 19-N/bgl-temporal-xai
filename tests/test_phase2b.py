import pandas as pd

from src.phase2b_diagnostics import mask_content, masked_tokens


def test_token_vocabulary_train_only_tiny():
    train = ["x 10", "y 20"]
    val = ["x 10", "z 30"]
    train_vocab = set()
    for text in train:
        train_vocab.update(mask_content(text).split())
    assert "z" not in train_vocab
    assert "z" in set(mask_content(val[1]).split())


def test_unseen_token_share_tiny():
    train_tokens = set(mask_content("alpha 10").split())
    messages = ["alpha 10", "beta 20"]
    flags = [
        any(token not in train_tokens for token in mask_content(message).split())
        for message in messages
    ]
    assert flags == [False, True]


def test_strata_assignment_tiny():
    fractions = [0.0, 0.25, 0.50, 0.75]

    def strata(fraction):
        if fraction == 0:
            return "A"
        if fraction <= 0.5:
            return "B"
        return "C"

    assert [strata(value) for value in fractions] == ["A", "B", "B", "C"]


def test_different_sensitivity_thresholds_create_different_miners():
    from src.phase2b_diagnostics import sensitivity_sets

    # This is a structural test; avoid running the 4.7M-row diagnostic here.
    from src.parser_drain import build_miner
    assert build_miner(0.4).drain.sim_th == 0.4
    assert build_miner(0.5).drain.sim_th == 0.5
    assert build_miner(0.6).drain.sim_th == 0.6
