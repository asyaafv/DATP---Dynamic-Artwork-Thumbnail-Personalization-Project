"""Prediction metrics on logged clicks and ranking metrics against the oracle."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score


def calibration_error(click: np.ndarray, pred: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error over equal-count bins (scores cluster far below 0.5)."""
    bins = np.array_split(np.argsort(pred, kind="stable"), min(n_bins, len(pred)))
    return float(sum(abs(click[b].mean() - pred[b].mean()) * len(b) for b in bins) / len(pred))


def click_metrics(click: np.ndarray, pred: np.ndarray) -> dict[str, float | None]:
    """`pred` is the predicted click probability of the arm that was shown."""
    click, pred = np.asarray(click, dtype=np.float64), np.asarray(pred, dtype=np.float64)
    return {
        "roc_auc": float(roc_auc_score(click, pred)) if 0 < click.mean() < 1 else None,
        "log_loss": float(log_loss(click, np.clip(pred, 1e-7, 1 - 1e-7), labels=[0, 1])),
        "calibration_error": calibration_error(click, pred),
        "mean_prediction": float(pred.mean()),
        "observed_ctr": float(click.mean()),
    }


def ndcg_at_1(policy: np.ndarray, p_click: np.ndarray) -> float:
    """Mean of p(chosen) / p(best). High even for poor choices when the arms are similar."""
    chosen = (policy * np.nan_to_num(p_click)).sum(axis=1)
    return float((chosen / np.nanmax(p_click, axis=1)).mean())


def top1_agreement(policy: np.ndarray, p_click: np.ndarray) -> float:
    """Probability that the policy plays the oracle's best arm, however small its advantage."""
    best = np.nanargmax(p_click, axis=1)
    return float(policy[np.arange(len(best)), best].mean())


def top1_chance(n_arms: np.ndarray) -> float:
    """Top-1 agreement of uniform-random play, given how many arms each impression has."""
    return float((1.0 / np.asarray(n_arms, dtype=np.float64)).mean())
