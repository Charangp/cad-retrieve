import numpy as np

from cadretrieve.metrics import (average_precision, cosine_rank, mean_average_precision, precision_at_k,
                                 rank_of, recall_at_k)


def test_average_precision_perfect_and_worst():
    assert average_precision([1, 1, 0, 0]) == 1.0
    assert average_precision([0, 0, 0]) == 0.0


def test_average_precision_known_value():
    # relevant at ranks 1 and 3 -> (1/1 + 2/3) / 2
    assert np.isclose(average_precision([1, 0, 1, 0]), (1 + 2 / 3) / 2)


def test_recall_and_precision_at_k():
    ranked = np.array([["a", "b", "a"], ["b", "b", "a"]])
    q = np.array(["a", "a"])
    assert recall_at_k(ranked, q, 1) == 0.5
    assert recall_at_k(ranked, q, 3) == 1.0
    assert np.isclose(precision_at_k(ranked, q, 3), (2 / 3 + 1 / 3) / 2)
    assert np.isclose(mean_average_precision(ranked, q), (average_precision([1, 0, 1]) + average_precision([0, 0, 1])) / 2)


def test_cosine_rank_exclude_self_and_rank_of():
    X = np.array([[1, 0], [0.9, 0.1], [0, 1]], float)
    r = cosine_rank(X, X, exclude_self=True)
    assert r[0, 0] == 1 and r[2, -1] == 2  # nearest neighbour of 0 is 1; self is pushed to the end
    assert list(rank_of(cosine_rank(X, X), np.arange(3))) == [1, 1, 1]
