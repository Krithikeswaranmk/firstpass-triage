import math

from evals.metrics import bootstrap_ci, ndcg, paired_ci, prf, rr


def test_rr():
    assert rr([5, 7, 9], {7}) == 0.5
    assert rr([5], {1}) == 0.0


def test_ndcg_known_value():
    assert ndcg([1, 2, 3], {1}) == 1.0
    assert math.isclose(ndcg([9, 1], {1}), 1 / math.log2(3))
    assert math.isclose(ndcg([1, 9, 2], {1, 2}), (1 + 0.5) / (1 + 1 / math.log2(3)))


def test_prf():
    r = prf(8, 2, 8)
    assert (r["precision"], r["recall"]) == (0.8, 0.5)
    assert prf(0, 0, 0)["f1"] == 0.0


def test_intervals_contain_the_mean():
    lo, hi = bootstrap_ci([0, 1] * 50)
    assert lo < 0.5 < hi
    d, lo, hi = paired_ci([0] * 30, [1] * 30)
    assert (d, lo, hi) == (1, 1, 1)
