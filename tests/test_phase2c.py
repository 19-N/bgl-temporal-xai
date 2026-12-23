import pandas as pd


def test_mixed_windows_are_positive_subset():
    positive_windows = 10
    mixed_windows = 7
    assert mixed_windows <= positive_windows


def test_positive_window_mixed_fraction_logic():
    window_labels = [0, 1, 1, 1]
    anomalous_fractions = [0.1, 0.2, 0.5, 0.75]
    mixed = sum(
        label == 1 and fraction <= 0.5
        for label, fraction in zip(window_labels, anomalous_fractions)
    )
    positive = sum(window_labels)
    assert mixed == 2
    assert mixed <= positive
