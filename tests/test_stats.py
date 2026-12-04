import numpy as np
from statsmodels.stats.proportion import proportions_ztest

from src import stats


def test_ztest_matches_statsmodels():
    ours = stats.two_proportion_ztest(200, 1000, 240, 1000)
    z, p = proportions_ztest([240, 200], [1000, 1000])
    assert np.isclose(ours.z, z) and np.isclose(ours.p_value, p)
    assert ours.ci_low < ours.diff < ours.ci_high


def test_srm_detects_broken_split():
    assert stats.srm_check(5000, 5000) > 0.5
    assert stats.srm_check(5000, 5600) < 1e-6


def test_sample_size_textbook_value():
    # 10% -> 12% at alpha=0.05, power=0.8 needs about 3,841 users per group
    assert abs(stats.required_sample_size(0.10, 0.02) - 3841) < 15


def test_mde_is_inverse_of_sample_size():
    n = stats.required_sample_size(0.2, 0.01)
    assert abs(stats.minimum_detectable_effect(0.2, n) - 0.01) < 1e-4


def test_bayes_prefers_clearly_better_variant():
    prob, loss = stats.bayesian_prob_b_better(100, 1000, 150, 1000)
    assert prob > 0.99 and loss < 1e-3


def test_peeking_inflates_false_positives():
    assert stats.peeking_false_positive_rate(n_per_group=5000, looks=10, sims=300) > 0.08
