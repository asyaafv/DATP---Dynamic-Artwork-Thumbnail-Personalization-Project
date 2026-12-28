"""Off-policy evaluation of (N, K) policy matrices from logged bandit data.

Every estimator is written as a ratio of sums, sum(num) / sum(den), with one (num, den) pair per
impression. IPS and DR have den = 1 and SNIPS has den = weight. That gives one linearisation
(delta method), one cluster-robust variance and one cluster bootstrap for all of them.

Impressions of one user are correlated, so `clusters=user_idx` should be passed on real logs;
without it the intervals assume independent impressions. Intervals describe the value over the
population of users (or impressions), so they are slightly conservative for the value on this
exact set of impressions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

Z95 = 1.959963984540054


@dataclass
class Terms:
    """Per-impression numerator and denominator of an estimator, plus its weights."""

    num: np.ndarray
    den: np.ndarray
    weights: np.ndarray

    @property
    def value(self) -> float:
        return float(self.num.sum() / self.den.sum())

    @property
    def influence(self) -> np.ndarray:
        """First-order contribution of each impression to the error of `value`; mean 0."""
        return (self.num - self.value * self.den) / self.den.mean()


@dataclass
class Estimate:
    value: float
    se: float
    ci_low: float
    ci_high: float
    ess: float | None = None
    max_weight: float | None = None

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v is not None}


def importance_weights(
    policy: np.ndarray, arm: np.ndarray, propensity: np.ndarray, clip: float | None = None
) -> np.ndarray:
    """pi(a|x) / mu(a|x) of the logged arm; `clip` caps it (less variance, some bias)."""
    propensity = np.asarray(propensity, dtype=np.float64)
    if not (propensity > 0).all():
        raise ValueError("propensities must be positive")
    w = policy[np.arange(len(arm)), arm] / propensity
    return w if clip is None else np.minimum(w, clip)


def effective_sample_size(w: np.ndarray) -> float:
    """Kish's (sum w)^2 / sum w^2."""
    total = float(np.square(w).sum())
    return float(w.sum()) ** 2 / total if total > 0 else 0.0


def ips_terms(policy, arm, propensity, reward, clip=None) -> Terms:
    w = importance_weights(policy, arm, propensity, clip)
    return Terms(w * reward, np.ones(len(w)), w)


def snips_terms(policy, arm, propensity, reward, clip=None) -> Terms:
    w = importance_weights(policy, arm, propensity, clip)
    if w.sum() == 0:
        raise ValueError("the policy never agrees with the logged arms; SNIPS is undefined")
    return Terms(w * reward, w, w)


def dr_terms(policy, arm, propensity, reward, q, clip=None) -> Terms:
    """Doubly robust: model value of the policy plus the weighted residual of the logged arm.

    Consistent if either `q` (N, K) or the propensities are right. `q` must not have been
    fitted on these rewards.
    """
    w = importance_weights(policy, arm, propensity, clip)
    if np.isnan(q[policy > 0]).any():
        raise ValueError("q is NaN on an arm the policy can play")
    q = np.nan_to_num(q.astype(np.float64))
    residual = reward - q[np.arange(len(arm)), arm]
    return Terms((policy * q).sum(axis=1) + w * residual, np.ones(len(w)), w)


def _se(influence: np.ndarray, clusters: np.ndarray | None) -> float:
    """Standard error of a mean of influence values, robust to correlation within clusters."""
    n = len(influence)
    if clusters is not None:
        _, code = np.unique(clusters, return_inverse=True)
        influence = np.bincount(code, influence)
    groups = len(influence)
    if groups < 2:
        return float("nan")
    return float(np.sqrt(groups / (groups - 1) * np.square(influence).sum()) / n)


def _interval(value: float, se: float, **extra) -> Estimate:
    return Estimate(value, se, value - Z95 * se, value + Z95 * se, **extra)


def estimate(terms: Terms, clusters: np.ndarray | None = None) -> Estimate:
    return _interval(
        terms.value,
        _se(terms.influence, clusters),
        ess=effective_sample_size(terms.weights),
        max_weight=float(terms.weights.max()),
    )


def ips(policy, arm, propensity, reward, clip=None, clusters=None) -> Estimate:
    """Unbiased (without clipping), but sensitive to the realised sum of weights."""
    return estimate(ips_terms(policy, arm, propensity, reward, clip), clusters)


def snips(policy, arm, propensity, reward, clip=None, clusters=None) -> Estimate:
    """Slightly biased, usually lower variance; shifts exactly with a constant reward shift."""
    return estimate(snips_terms(policy, arm, propensity, reward, clip), clusters)


def dr(policy, arm, propensity, reward, q, clip=None, clusters=None) -> Estimate:
    return estimate(dr_terms(policy, arm, propensity, reward, q, clip), clusters)


def compare(a: Terms, b: Terms, clusters: np.ndarray | None = None) -> dict[str, Estimate]:
    """Paired difference (a - b) and relative lift (a / b - 1) on the same impressions.

    Differencing influence values keeps the covariance of the two estimates, which separate
    intervals would ignore.
    """
    va, vb, ia, ib = a.value, b.value, a.influence, b.influence
    out = {"difference": _interval(va - vb, _se(ia - ib, clusters))}
    if vb != 0:
        ratio = va / vb
        out["lift"] = _interval(ratio - 1, _se((ia - ratio * ib) / vb, clusters))
    return out


def cluster_bootstrap(
    terms: dict[str, Terms], clusters: np.ndarray, n_boot: int = 1000, seed: int = 0
) -> dict[str, np.ndarray]:
    """(n_boot,) values per estimator from resampling whole clusters.

    All entries share the same resamples, so differences and ratios of them are paired.
    """
    _, code = np.unique(clusters, return_inverse=True)
    groups = int(code.max()) + 1
    cols = [np.bincount(code, x) for t in terms.values() for x in (t.num, t.den)]
    sums = np.stack(cols, axis=1)
    rng = np.random.default_rng(seed)
    boot = np.empty((n_boot, sums.shape[1]))
    for b in range(n_boot):
        boot[b] = np.bincount(rng.integers(0, groups, groups), minlength=groups) @ sums
    with np.errstate(invalid="ignore", divide="ignore"):
        values = boot[:, 0::2] / boot[:, 1::2]
    return dict(zip(terms, values.T, strict=True))


def percentile_ci(samples: np.ndarray) -> list[float]:
    """95% percentile interval, ignoring resamples where the estimator was undefined."""
    return [float(x) for x in np.nanpercentile(samples, [2.5, 97.5])]


def true_value(policy: np.ndarray, p_click: np.ndarray) -> float:
    """Exact expected CTR of a policy on these impressions, given the oracle."""
    if np.isnan(p_click[policy > 0]).any():
        raise ValueError("the policy plays an arm that does not exist")
    return float((policy * np.nan_to_num(p_click)).sum(axis=1).mean())
