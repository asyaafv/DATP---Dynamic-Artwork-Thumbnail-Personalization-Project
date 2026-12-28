import numpy as np
import pytest

from datp.eval import ope

K = 5
MU = np.array([0.6, 0.1, 0.1, 0.1, 0.1])


def bandit(rng, n, user_sd=0.0, per_user=20):
    """Contextual bandit with an optional user effect shared by `per_user` impressions."""
    x = rng.normal(size=(n, K))
    user = np.arange(n) // per_user
    effect = user_sd * rng.normal(size=user.max() + 1)[user]
    p = 1 / (1 + np.exp(1.5 - 0.8 * x - effect[:, None]))
    arm = rng.choice(K, n, p=MU)
    reward = (rng.random(n) < p[np.arange(n), arm]).astype(float)
    policy = np.full((n, K), 0.05)
    policy[np.arange(n), x.argmax(axis=1)] += 0.75
    return p, arm, MU[arm], reward, policy, user


def population_value(user_sd=0.0):
    p, *_, policy, _ = bandit(np.random.default_rng(99), 1_000_000, user_sd)
    return ope.true_value(policy, p)


def test_estimators_recover_true_value():
    p, arm, mu, r, policy, _ = bandit(np.random.default_rng(0), 200_000)
    value = ope.true_value(policy, p)
    assert abs(r.mean() - value) > 0.05  # the naive logged mean is far off
    estimates = (
        ope.ips(policy, arm, mu, r),
        ope.snips(policy, arm, mu, r),
        ope.dr(policy, arm, mu, r, p),
    )
    for est in estimates:
        assert est.ci_low < value < est.ci_high
        assert est.se < 0.005
        assert 0 < est.ess < 200_000 and est.max_weight == pytest.approx(8)


def test_ci_coverage_is_near_nominal():
    truth = population_value()
    rng, reps = np.random.default_rng(1), 1000
    hits = np.zeros(3)
    for _ in range(reps):
        p, arm, mu, r, policy, _ = bandit(rng, 2000)
        q = np.clip(p + 0.1, 0, 1)
        args = (policy, arm, mu, r)
        for i, est in enumerate((ope.ips(*args), ope.snips(*args), ope.dr(*args, q))):
            hits[i] += est.ci_low < truth < est.ci_high
    # The Monte Carlo sd of the coverage is 0.7 points at 1000 repetitions.
    assert ((hits / reps > 0.925) & (hits / reps < 0.975)).all(), hits / reps


def test_clustered_intervals_cover_with_correlated_impressions():
    truth = population_value(user_sd=1.5)
    rng, reps = np.random.default_rng(2), 500
    hits = dict.fromkeys(("independent", "clustered", "bootstrap"), 0)
    for i in range(reps):
        _, arm, mu, r, policy, user = bandit(rng, 4000, user_sd=1.5)
        terms = ope.snips_terms(policy, arm, mu, r)
        boot = ope.cluster_bootstrap({"a": terms}, user, 300, seed=i)["a"]
        a, b = ope.estimate(terms), ope.estimate(terms, clusters=user)
        lo, hi = ope.percentile_ci(boot)
        hits["independent"] += a.ci_low < truth < a.ci_high
        hits["clustered"] += b.ci_low < truth < b.ci_high
        hits["bootstrap"] += lo < truth < hi
    coverage = {k: v / reps for k, v in hits.items()}
    assert 0.915 < coverage["clustered"] < 0.985, coverage
    assert 0.905 < coverage["bootstrap"] < 0.985, coverage
    assert coverage["independent"] < coverage["clustered"] - 0.03, coverage


def test_snips_follows_a_constant_reward_shift_exactly_and_ips_does_not():
    _, arm, mu, r, policy, _ = bandit(np.random.default_rng(3), 3000)
    base, shifted = (ope.snips(policy, arm, mu, r + c) for c in (0, 10))
    assert shifted.value - 10 == pytest.approx(base.value, abs=1e-9)
    assert shifted.se == pytest.approx(base.se, rel=1e-6)
    ips_shift = ope.ips(policy, arm, mu, r + 10).value - ope.ips(policy, arm, mu, r).value
    assert abs(ips_shift - 10) > 1e-3


def test_dr_is_right_if_either_model_is_right():
    n = 200_000
    p, arm, mu, r, policy, _ = bandit(np.random.default_rng(4), n)
    value = ope.true_value(policy, p)
    wrong_q, wrong_mu = np.full((n, K), 0.6), np.full(n, 0.4)
    for q, prop in ((wrong_q, mu), (p, wrong_mu)):
        est = ope.dr(policy, arm, prop, r, q)
        assert est.ci_low < value < est.ci_high
    both = ope.dr(policy, arm, wrong_mu, r, wrong_q)
    assert not both.ci_low < value < both.ci_high


def test_good_outcome_model_reduces_variance():
    p, arm, mu, r, policy, _ = bandit(np.random.default_rng(5), 50_000)
    assert ope.dr(policy, arm, mu, r, p).se < ope.ips(policy, arm, mu, r).se


def test_paired_comparison_matches_bootstrap_and_truth():
    p, arm, mu, r, policy, user = bandit(np.random.default_rng(6), 60_000, user_sd=1.0)
    other = np.full_like(policy, 1 / K)
    a, b = (ope.snips_terms(pi, arm, mu, r) for pi in (policy, other))
    out = ope.compare(a, b, clusters=user)
    boot = ope.cluster_bootstrap({"a": a, "b": b}, user, 1000)
    assert out["difference"].se == pytest.approx((boot["a"] - boot["b"]).std(), rel=0.15)
    assert out["lift"].se == pytest.approx((boot["a"] / boot["b"]).std(), rel=0.15)
    diff = ope.true_value(policy, p) - ope.true_value(other, p)
    assert out["difference"].ci_low < diff < out["difference"].ci_high
    same = ope.compare(a, a)
    assert same["difference"].se == same["lift"].value == 0


def test_clipping_caps_weights():
    _, arm, mu, r, policy, _ = bandit(np.random.default_rng(7), 5000)
    clipped, raw = ope.ips(policy, arm, mu, r, clip=2.0), ope.ips(policy, arm, mu, r)
    assert clipped.max_weight == 2.0
    assert clipped.value < raw.value and clipped.ess > raw.ess


def test_invalid_inputs_raise():
    policy = np.array([[1.0, 0.0], [1.0, 0.0]])
    arm, mu, r = np.array([1, 1]), np.array([0.5, 0.5]), np.zeros(2)
    with pytest.raises(ValueError, match="SNIPS"):
        ope.snips(policy, arm, mu, r)
    with pytest.raises(ValueError, match="positive"):
        ope.ips(policy, arm, np.zeros(2), r)
    missing = np.array([[np.nan, 0.1], [0.1, 0.1]])
    with pytest.raises(ValueError, match="NaN"):
        ope.dr(policy, arm, mu, r, missing)
    with pytest.raises(ValueError, match="exist"):
        ope.true_value(policy, missing)
