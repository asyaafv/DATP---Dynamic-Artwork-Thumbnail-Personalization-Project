"""Objectives for learning click probabilities from logged bandit feedback."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def bce_loss(logit: Tensor, click: Tensor) -> Tensor:
    """Log loss on the shown arms. Weighted towards arms the logging policy preferred."""
    return F.binary_cross_entropy_with_logits(logit, click)


def ips_weights(propensity: Tensor, clip: float) -> Tensor:
    return (1 / propensity).clamp(max=clip)


def ips_bce_loss(logit: Tensor, click: Tensor, propensity: Tensor, clip: float = 20.0) -> Tensor:
    """Log loss weighted by min(1/p, clip) and divided by the batch's total weight.

    Estimates the loss averaged over every available arm, i.e. what uniform logging would give
    (slates of k arms count k times). Self-normalising has O(1/batch) bias but bounds the weights.
    With 70% on the default and at most 5 arms, 1/p <= 13.4, so the default clip is inactive.
    """
    w = ips_weights(propensity, clip)
    return (w * F.binary_cross_entropy_with_logits(logit, click, reduction="none")).sum() / w.sum()


def dr_pseudo_outcome(
    q: Tensor, arm: Tensor, click: Tensor, propensity: Tensor, clip: float = float("inf")
) -> Tensor:
    """q(a) + 1[a = A] / p(A) * (r - q(A)) for every arm; q is (B, K), the rest (B,).

    Unbiased for the click probability of each arm if p is right (and unclipped) or q is right.
    """
    arm = arm.long()[:, None]
    correction = ips_weights(propensity, clip)[:, None] * (click[:, None] - q.gather(1, arm))
    return q.scatter_add(1, arm, correction.to(q.dtype))


def dr_loss(logit: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    """Doubly robust regression: squared error between sigmoid(logit) and the DR pseudo-outcome,
    over all available arms. logit, target and bool mask are (B, K).

    Why not cross-entropy: pseudo-outcomes leave [0, 1] (up to about 13 here), where
    softplus(f) - y*f has no minimum, so a flexible model can drive single examples to -inf.
    Squared error is bounded below for any y, and its minimiser is still E[y | x, a], the click
    probability. Why not DR policy learning (maximising sum_a pi(a) y(a)): it yields a policy but
    no click probabilities, which the scores files and Thompson sampling need.
    q must be cross-fitted: a q that has seen the click shrinks r - q and cancels the correction.
    """
    err = (torch.sigmoid(logit) - target.masked_fill(~mask, 0.0)) ** 2
    return (err * mask).sum() / mask.sum()
