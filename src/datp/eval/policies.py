"""Policies as (N, MAX_ARMS) probability matrices: rows sum to 1, 0 on missing arms."""

from __future__ import annotations

import numpy as np
import pandas as pd

from datp.config import DEFAULT_PROB, MAX_ARMS

# Pseudo-impressions of shrinkage for the popularity policy. Fixed, not tuned.
ART_PRIOR = 20.0
MOVIE_PRIOR = 20.0


def valid_arms(n_arms: np.ndarray) -> np.ndarray:
    return np.arange(MAX_ARMS) < np.asarray(n_arms)[:, None]


def random_policy(n_arms: np.ndarray) -> np.ndarray:
    return valid_arms(n_arms) / np.asarray(n_arms, dtype=np.float64)[:, None]


def default_policy(n_arms: np.ndarray) -> np.ndarray:
    policy = np.zeros((len(n_arms), MAX_ARMS))
    policy[:, 0] = 1.0
    return policy


def logging_policy(n_arms: np.ndarray) -> np.ndarray:
    """DEFAULT_PROB on arm 0, the rest uniform over the other arms."""
    n_arms = np.asarray(n_arms, dtype=np.float64)
    if n_arms.min() < 2:
        raise ValueError("the logging policy needs at least two arms")
    policy = valid_arms(n_arms) * ((1 - DEFAULT_PROB) / (n_arms - 1))[:, None]
    policy[:, 0] = DEFAULT_PROB
    return policy


def greedy_policy(scores: np.ndarray) -> np.ndarray:
    """All mass on the best score; exact ties share it, so ties do not favour the default arm."""
    filled = np.where(np.isnan(scores), -np.inf, scores)
    best = filled.max(axis=1, keepdims=True)
    if not np.isfinite(best).all():
        raise ValueError("every row needs at least one finite score")
    top = filled == best
    return top / top.sum(axis=1, keepdims=True)


def epsilon_greedy_policy(scores: np.ndarray, epsilon: float) -> np.ndarray:
    """Greedy with probability 1 - epsilon, otherwise uniform over the non-NaN arms."""
    valid = ~np.isnan(scores)
    uniform = valid / valid.sum(axis=1, keepdims=True)
    return (1 - epsilon) * greedy_policy(scores) + epsilon * uniform


def oracle_policy(p_click: np.ndarray) -> np.ndarray:
    return greedy_policy(p_click)


def popularity_scores(train: pd.DataFrame, movie_idx: np.ndarray, slates: np.ndarray) -> np.ndarray:
    """(N, K) smoothed CTR of each candidate artwork from TRAIN logs, NaN on missing arms.

    The logging policy ignores the user, so an artwork's propensity is constant and its
    self-normalised IPS estimate equals its plain empirical CTR. Rare artworks are shrunk to
    their movie's CTR (not the global one, which would confound arm and movie), and that in
    turn to the global CTR.
    """
    n_art = int(slates.max()) + 1
    movie, art, click = (train[c].to_numpy() for c in ("movie_idx", "art_idx", "click"))
    overall = click.mean() if len(click) else 0.0
    m_n, m_c = np.bincount(movie, minlength=len(slates)), np.bincount(movie, click, len(slates))
    movie_ctr = (m_c + MOVIE_PRIOR * overall) / (m_n + MOVIE_PRIOR)
    a_n, a_c = np.bincount(art, minlength=n_art), np.bincount(art, click, n_art)

    arts = slates[movie_idx]
    prior = movie_ctr[movie_idx][:, None]
    ctr = (a_c[arts] + ART_PRIOR * prior) / (a_n[arts] + ART_PRIOR)
    return np.where(arts >= 0, ctr, np.nan)


def popularity_policy(train: pd.DataFrame, movie_idx: np.ndarray, slates: np.ndarray) -> np.ndarray:
    return greedy_policy(popularity_scores(train, movie_idx, slates))
