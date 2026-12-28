"""Exploration over artwork slates that logs usable propensities.

Both policies build an explicit distribution over the arms and then sample the arm from exactly
that distribution, so the returned propensity is the true probability of the logged action.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor

from datp.models.bandit import ArtworkBandit


class Choice(NamedTuple):
    arm: Tensor  # (B,) int64
    propensity: Tensor  # (B,) probability with which `arm` was chosen
    probs: Tensor  # (B, K) whole distribution, 0 on missing arms


def _with_floor(probs: Tensor, mask: Tensor, floor: float) -> Tensor:
    """Mix with the uniform distribution over the available arms."""
    if not 0 <= floor <= 1:
        raise ValueError("the exploration rate must be in [0, 1]")
    if not mask.any(-1).all():
        raise ValueError("every slate needs at least one available arm")
    return (1 - floor) * probs + floor * mask / mask.sum(-1, keepdim=True)


def _sample(probs: Tensor, generator: torch.Generator | None) -> Choice:
    arm = torch.multinomial(probs, 1, generator=generator)
    return Choice(arm.squeeze(1), probs.gather(1, arm).squeeze(1), probs)


def _greedy(scores: Tensor, mask: Tensor) -> Tensor:
    """One-hot argmax over available arms (B, K); ties are not broken in any particular order."""
    best = scores.masked_fill(~mask, float("-inf")).argmax(-1)
    return torch.nn.functional.one_hot(best, mask.shape[-1]).float()


def epsilon_greedy(
    scores: Tensor, mask: Tensor, epsilon: float = 0.1, generator: torch.Generator | None = None
) -> Choice:
    """scores (logits or probabilities) and bool mask, both (B, K); True = arm available."""
    return _sample(_with_floor(_greedy(scores, mask), mask, epsilon), generator)


@torch.no_grad()
def thompson(
    model: ArtworkBandit,
    e_u: Tensor,
    e_art: Tensor,
    mask: Tensor,
    n_draws: int = 100,
    floor: float = 0.02,
    generator: torch.Generator | None = None,
) -> Choice:
    """MC-dropout Thompson sampling. e_u (B, 128), e_art (B, K, 128), mask (B, K).

    Each draw samples one dropout network per slate and votes for its best arm. The probability
    that Thompson sampling picks an arm has no closed form, so it is estimated by the vote share
    over `n_draws`, and the arm is then sampled from that share (mixed with a uniform `floor`).
    Approximation: the policy differs from exact MC-dropout Thompson sampling by Monte Carlo error
    of about sqrt(p(1-p)/n_draws). The logged propensity is nevertheless exact for the policy that
    acted, and floor > 0 gives every arm support, as IPS and DR need. Dropout uses the global
    torch RNG; `generator` only drives the final draw.
    """
    draws = model.score(  # all draws in one pass over an extra leading axis
        e_u.expand(n_draws, *e_u.shape), e_art.expand(n_draws, *e_art.shape), mc_dropout=True
    )
    votes = _greedy(draws, mask).mean(0)
    return _sample(_with_floor(votes, mask, floor), generator)
