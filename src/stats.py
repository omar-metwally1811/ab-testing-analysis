"""Statistical tools for analysing an A/B test with binary and skewed metrics."""
from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class ProportionTest:
    rate_a: float
    rate_b: float
    diff: float            # rate_b - rate_a (absolute)
    ci_low: float          # 95% CI of the difference
    ci_high: float
    z: float
    p_value: float


def srm_check(n_a: int, n_b: int, expected_ratio: float = 0.5) -> float:
    """Sample-ratio-mismatch chi-square test. A small p-value means the split is broken."""
    total = n_a + n_b
    expected = [total * expected_ratio, total * (1 - expected_ratio)]
    return stats.chisquare([n_a, n_b], f_exp=expected).pvalue


def two_proportion_ztest(success_a, n_a, success_b, n_b, alpha=0.05) -> ProportionTest:
    """Two-sided z-test for a difference in conversion rates, with a Wald CI for the difference."""
    p_a, p_b = success_a / n_a, success_b / n_b
    pooled = (success_a + success_b) / (n_a + n_b)
    se_pooled = np.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    z = (p_b - p_a) / se_pooled
    p_value = 2 * stats.norm.sf(abs(z))
    se_diff = np.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)
    crit = stats.norm.ppf(1 - alpha / 2)
    diff = p_b - p_a
    return ProportionTest(p_a, p_b, diff, diff - crit * se_diff, diff + crit * se_diff, z, p_value)


def bootstrap_diff(a: np.ndarray, b: np.ndarray, stat=np.mean, n_boot=5000, seed=0):
    """Bootstrap distribution of stat(b) - stat(a)."""
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for i in range(n_boot):
        out[i] = stat(rng.choice(b, b.size)) - stat(rng.choice(a, a.size))
    return out


def bayesian_prob_b_better(success_a, n_a, success_b, n_b, draws=200_000, seed=0):
    """P(rate_B > rate_A) under independent Beta(1, 1) priors, plus expected loss of picking B."""
    rng = np.random.default_rng(seed)
    a = rng.beta(1 + success_a, 1 + n_a - success_a, draws)
    b = rng.beta(1 + success_b, 1 + n_b - success_b, draws)
    return float((b > a).mean()), float(np.maximum(a - b, 0).mean())


def required_sample_size(base_rate, mde_abs, alpha=0.05, power=0.8):
    """Users needed per group to detect an absolute lift `mde_abs` with a two-sided z-test."""
    p1, p2 = base_rate, base_rate + mde_abs
    z_a, z_b = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    p_bar = (p1 + p2) / 2
    num = (z_a * np.sqrt(2 * p_bar * (1 - p_bar)) + z_b * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return int(np.ceil(num / mde_abs ** 2))


def minimum_detectable_effect(base_rate, n_per_group, alpha=0.05, power=0.8):
    """Smallest absolute lift detectable with the given sample size (binary search)."""
    lo, hi = 1e-6, 0.5
    for _ in range(60):
        mid = (lo + hi) / 2
        if required_sample_size(base_rate, mid, alpha, power) > n_per_group:
            lo = mid
        else:
            hi = mid
    return hi


def peeking_false_positive_rate(n_per_group=20_000, rate=0.19, looks=20, sims=2000, alpha=0.05, seed=0):
    """Simulate an A/A test checked `looks` times; return how often it is wrongly declared significant."""
    rng = np.random.default_rng(seed)
    checkpoints = np.linspace(n_per_group / looks, n_per_group, looks).astype(int)
    hits = 0
    for _ in range(sims):
        a = rng.random(n_per_group) < rate
        b = rng.random(n_per_group) < rate
        ca, cb = np.cumsum(a), np.cumsum(b)
        for n in checkpoints:
            if two_proportion_ztest(ca[n - 1], n, cb[n - 1], n).p_value < alpha:
                hits += 1
                break
    return hits / sims
