"""Ground-truth click model behind the simulated logs. EVALUATION AND SIMULATION ONLY.

    p_click(user, artwork) = sigmoid(intercept + SCALE * affinity + quality)

affinity = <user taste, artwork theme profile>, rescaled to unit variance over the offered
(impression, arm) pairs, so SCALE reads as "log-odds per standard deviation of match".

All effect sizes below were fixed for plausibility before any policy was evaluated. Only the
intercept is calibrated (to a 10% CTR under uniform-random artwork). Do not tune the others
against policy or model results: every uplift reported by this project depends on them.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from datp.config import THEME_NAMES

TARGET_RANDOM_CTR = 0.10
# One sd better match roughly doubles the odds of a click (exp(0.7) = 2.01): at a 10% base,
# +1 sd gives about 18% and -1 sd about 5%.
SCALE = 0.7
QUALITY_SD = 0.2  # user-independent appeal of an artwork: +-1 sd is about +-20% odds
GENRE_SHARE = 0.5  # share of taste variance explained by genres; the rest is idiosyncratic
THEME_FLOOR = 1e-3  # softmax scores below this are treated as equally absent
THEME_CLIP = 3.0  # standardised theme scores are limited to +-3 sd

# MovieLens genre (plus TMDB spellings) -> theme weights. Unlisted genres carry no signal.
GENRE_THEMES: dict[str, dict[str, float]] = {
    "Action": {"action": 1.0},
    "Adventure": {"action": 0.5, "ensemble": 0.5},
    "Animation": {"animation": 1.0},
    "Children": {"animation": 0.7, "ensemble": 0.3},
    "Comedy": {"ensemble": 0.7, "romance": 0.3},
    "Crime": {"dark": 0.5, "closeup": 0.5},
    "Documentary": {"minimal": 1.0},
    "Drama": {"closeup": 0.7, "romance": 0.3},
    "Fantasy": {"scifi": 0.5, "animation": 0.5},
    "Film-Noir": {"dark": 0.5, "closeup": 0.5},
    "Horror": {"dark": 1.0},
    "IMAX": {"action": 0.5, "scifi": 0.5},
    "Musical": {"romance": 0.5, "ensemble": 0.5},
    "Mystery": {"dark": 0.6, "minimal": 0.4},
    "Romance": {"romance": 0.7, "closeup": 0.3},
    "Sci-Fi": {"scifi": 1.0},
    "Thriller": {"dark": 0.6, "action": 0.4},
    "War": {"action": 0.6, "ensemble": 0.4},
    "Western": {"action": 0.5, "minimal": 0.5},
}
GENRE_THEMES |= {
    "Science Fiction": GENRE_THEMES["Sci-Fi"],
    "Family": GENRE_THEMES["Children"],
    "Music": GENRE_THEMES["Musical"],
}


def _standardise(x: np.ndarray) -> np.ndarray:
    """Zero mean, unit sd per column; constant columns become 0."""
    sd = x.std(axis=0)
    return (x - x.mean(axis=0)) / np.where(sd > 1e-8, sd, np.inf)


def standardise_themes(art_themes: np.ndarray) -> np.ndarray:
    """Per-theme z-scores of the log softmax.

    CLIP's zero-shot softmax is peaked and some prompts win far more often than others. The log
    undoes the exponential and the per-column z-score gives every theme equal influence.
    """
    logs = np.log(np.maximum(art_themes.astype(np.float64), THEME_FLOOR))
    return np.clip(_standardise(logs), -THEME_CLIP, THEME_CLIP)


def movie_genre_themes(genres: Iterable[Iterable[str]]) -> np.ndarray:
    """(M + 1, T) mean theme weights of each movie's genres; row 0 is padding."""
    table = {
        g: np.array([w.get(t, 0.0) for t in THEME_NAMES], dtype=np.float64)
        for g, w in GENRE_THEMES.items()
    }
    rows = [np.zeros(len(THEME_NAMES))]
    for gs in genres:
        known = [table[g] for g in gs if g in table]
        rows.append(np.mean(known, axis=0) if known else rows[0])
    return np.stack(rows)


def user_tastes(
    user_idx: np.ndarray, movie_themes: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """(max user + 1, T) fixed taste vectors; `movie_themes` is (N, T), one row per watched movie.

    The genre part is the user's mean genre profile relative to other users. It is a latent
    lifelong trait, so it uses the whole history; models only ever see the past part of it.
    """
    n_users = int(user_idx.max()) + 1
    counts = np.bincount(user_idx, minlength=n_users)
    sums = np.stack([np.bincount(user_idx, w, n_users) for w in movie_themes.T], axis=1)
    seen = counts > 0
    genre = np.zeros_like(sums)
    genre[seen] = _standardise(sums[seen] / counts[seen, None])
    own = rng.standard_normal(sums.shape)
    return np.sqrt(GENRE_SHARE) * genre + np.sqrt(1 - GENRE_SHARE) * own


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def random_ctr(p_click: np.ndarray) -> float:
    """True CTR when every impression shows a uniformly random available arm."""
    return float(np.nanmean(p_click, axis=1, dtype=np.float64).mean())


def calibrate_intercept(logits: np.ndarray, target: float = TARGET_RANDOM_CTR) -> float:
    """Bisection for the intercept giving `random_ctr == target` (monotone in the intercept)."""
    lo, hi = -20.0, 20.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if random_ctr(sigmoid(logits + np.float32(mid))) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


@dataclass
class OracleResult:
    p_click: np.ndarray  # (N, K) float32, NaN where no arm
    intercept: float
    affinity_sd: float  # sd before rescaling
    within_slate_share: float  # share of affinity variance between arms of the same impression


def click_probabilities(
    user_idx: np.ndarray,
    slates: np.ndarray,
    tastes: np.ndarray,
    art_themes: np.ndarray,
    rng: np.random.Generator,
) -> OracleResult:
    """`slates` is (N, K) art_idx per impression, -1 where no arm."""
    z = standardise_themes(art_themes).astype(np.float32)
    quality = (QUALITY_SD * rng.standard_normal(len(art_themes))).astype(np.float32)
    user_taste = tastes.astype(np.float32)[user_idx]
    affinity = np.stack([np.einsum("nt,nt->n", user_taste, z[arts]) for arts in slates.T], axis=1)
    affinity[slates < 0] = np.nan
    sd = float(np.nanstd(affinity, dtype=np.float64))
    within = affinity - np.nanmean(affinity, axis=1, keepdims=True)
    within_share = float(np.nanvar(within, dtype=np.float64)) / sd**2 if sd > 0 else 0.0

    logits = affinity * np.float32(SCALE / sd if sd > 0 else 0.0) + quality[slates]
    intercept = calibrate_intercept(logits)
    p = sigmoid(logits + np.float32(intercept)).astype(np.float32)
    return OracleResult(p, intercept, sd, within_share)
