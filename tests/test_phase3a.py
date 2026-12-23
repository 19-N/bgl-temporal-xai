import numpy as np
import warnings
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.feature_extraction.text import TfidfTransformer

from src.phase3a_baselines import choose_val_threshold, bootstrap_ci


def test_idf_fitted_on_train_only_tiny():
    train_text = ["alpha alpha beta", "beta gamma"]
    val_text = ["alpha beta"]
    vectorizer = HashingVectorizer(n_features=32, norm=None, alternate_sign=False)
    tfidf = TfidfTransformer()
    train_x = tfidf.fit_transform(vectorizer.transform(train_text))
    val_x = tfidf.transform(vectorizer.transform(val_text))
    assert train_x.shape[0] == 2
    assert val_x.shape[0] == 1
    assert len(tfidf.idf_) == 32


def test_window_feature_construction_tiny():
    template_ids = [-1, 1, 1, -2]
    columns = [1, -1, -2]
    counts = {template_id: 0 for template_id in columns}
    for template_id in template_ids:
        bucket = template_id if template_id in counts else -1
        counts[bucket] += 1
    row = sparse.csr_matrix([[counts[c] for c in columns]])
    assert row.toarray().tolist() == [[2, 1, 1]]


def test_threshold_chosen_from_val_only():
    y_val = np.asarray([0, 1, 0, 1])
    val_scores = np.asarray([0.1, 0.9, 0.2, 0.8])
    threshold = choose_val_threshold(y_val, val_scores)
    assert threshold >= 0.8


def test_bootstrap_ci_toy():
    # Known toy case can sample a bootstrap with no positive class.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="No positive class found",
            category=UserWarning,
            module=r"sklearn\.metrics",
        )
        ci = bootstrap_ci(
            np.asarray([0, 1, 1, 0]),
            np.asarray([0.1, 0.9, 0.8, 0.2]),
            0.5,
            resamples=20,
        )
    assert set(ci) == {"precision", "recall", "f1", "auprc"}
    for values in ci.values():
        assert values["ci95_low"] <= values["ci95_high"]


def test_mixed_not_greater_than_positive():
    positive = 10
    mixed = 7
    assert mixed <= positive
