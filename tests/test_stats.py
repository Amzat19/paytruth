import numpy as np
import pytest

from paytruth.stats import benjamini_hochberg, blocked_mean, spearman, t_critical, t_two_sided_p


@pytest.mark.parametrize(("t", "df", "p"), [
    (12.7062, 1, 0.05), (2.2281, 10, 0.05), (3.1693, 10, 0.01), (2.0452, 29, 0.05), (1.9600, 1e6, 0.05), (0.0, 5, 1.0),
])
def test_t_matches_published_tables(t, df, p):
    assert t_two_sided_p(t, df) == pytest.approx(p, abs=2e-5)


def test_t_critical_inverts_p():
    assert t_critical(10) == pytest.approx(2.2281, abs=1e-3)
    assert t_two_sided_p(t_critical(7, 0.1), 7) == pytest.approx(0.1, abs=1e-9)


def test_equal_blocks_give_the_textbook_standard_error():
    x = np.random.default_rng(1).normal(size=12)
    e = blocked_mean(x * 5, np.full(12, 5))
    assert e["mean"][0] == pytest.approx(x.mean())
    assert e["se"][0] == pytest.approx(x.std(ddof=1) / np.sqrt(12))


def test_missing_blocks_are_ignored_not_counted_as_zero():
    a = blocked_mean([4.0, 6.0, 0.0], [2, 2, 0])
    b = blocked_mean([4.0, 6.0], [2, 2])
    assert a["mean"][0] == b["mean"][0] and a["se"][0] == pytest.approx(b["se"][0]) and a["df"][0] == 1


def test_one_block_is_never_significant():
    assert blocked_mean([100.0], [10])["p"][0] == 1.0


def test_benjamini_hochberg_on_its_own_example():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205])
    assert benjamini_hochberg(p, 0.05).tolist() == [True, True, False, False, False, False, False, False]
    assert benjamini_hochberg(np.array([]), 0.05).size == 0


def test_spearman_handles_ties_and_flat_input():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1)
    assert spearman([1, 1, 2, 3], [1, 1, 2, 3]) == pytest.approx(1)
    assert np.isnan(spearman([1, 1, 1], [1, 2, 3]))
