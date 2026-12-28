"""Turn MovieLens interactions into logged artwork impressions with known propensities.

python -m datp.sim.simulate --root . --seed 0 [--max-impressions N]
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from datp.config import DEFAULT_PROB, HISTORY_LEN, MIN_ARMS, TEST_FRACTION, VAL_FRACTION, Paths
from datp.eval.ope import true_value
from datp.eval.policies import default_policy, logging_policy, oracle_policy, random_policy
from datp.io import load_catalog
from datp.sim import oracle


def cap_users(inter: pd.DataFrame, limit: int, rng: np.random.Generator) -> pd.DataFrame:
    """Randomly chosen whole users totalling at most `limit` rows (always at least one user)."""
    users, counts = np.unique(inter["user_idx"].to_numpy(), return_counts=True)
    perm = rng.permutation(len(users))
    n_keep = max(1, int(np.searchsorted(np.cumsum(counts[perm]), limit, side="right")))
    return inter[inter["user_idx"].isin(users[perm[:n_keep]])]


def sample_rows(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One column index per row with probability proportional to `weights` (NaN counts as 0)."""
    cum = np.cumsum(np.nan_to_num(weights).astype(np.float64), axis=1)
    u = rng.random(len(cum)) * cum[:, -1]
    # The first column whose cumulative weight exceeds u; never one of zero weight.
    return np.argmax(cum > u[:, None], axis=1)


def history_rows(user: np.ndarray, ts: np.ndarray, length: int = HISTORY_LEN) -> np.ndarray:
    """(N, length) row numbers of the latest events strictly before each row, -1 as padding.

    Input is sorted by user, then time. Counting back from the start of the row's
    (user, timestamp) group, rather than from the row itself, excludes same-time events.
    """
    n = len(user)
    rows = np.arange(n, dtype=np.int32)
    new_user = np.r_[True, user[1:] != user[:-1]]
    new_time = new_user | np.r_[True, ts[1:] != ts[:-1]]
    user_start = np.maximum.accumulate(np.where(new_user, rows, 0))
    time_start = np.maximum.accumulate(np.where(new_time, rows, 0))
    hist = time_start[:, None] + np.arange(-length, 0, dtype=np.int32)
    hist[hist < user_start[:, None]] = -1
    return hist


def assign_splits(ts: np.ndarray) -> np.ndarray:
    """Global time split of sorted timestamps. Cuts sit on timestamp boundaries, never in a tie."""
    n = len(ts)
    val_start = ts[int(n * (1 - TEST_FRACTION - VAL_FRACTION))]
    test_start = ts[int(n * (1 - TEST_FRACTION))]
    return np.where(ts >= test_start, "test", np.where(ts >= val_start, "val", "train"))


def simulate(paths: Paths, seed: int = 0, max_impressions: int | None = None) -> dict:
    # Independent streams: changing how one step draws does not disturb the others.
    streams = np.random.default_rng(seed).spawn(6)
    cap_rng, taste_rng, quality_rng, hist_rng, arm_rng, click_rng = streams

    cat = load_catalog(paths)
    inter = pd.read_parquet(paths.interactions, columns=["user_idx", "movie_idx", "timestamp"])
    if max_impressions is not None and len(inter) > max_impressions:
        inter = cap_users(inter, max_impressions, cap_rng)
    inter = inter.sort_values(["user_idx", "timestamp", "movie_idx"], kind="stable")
    user, movie, ts = (inter[c].to_numpy() for c in ("user_idx", "movie_idx", "timestamp"))
    slates = cat.slates[movie]
    n_arms = (slates >= 0).sum(axis=1)
    if n_arms.min() < MIN_ARMS:
        raise ValueError(f"interactions contain movies with fewer than {MIN_ARMS} artworks")

    genre_themes = oracle.movie_genre_themes(cat.movies["genres"])
    tastes = oracle.user_tastes(user, genre_themes[movie], taste_rng)
    truth = oracle.click_probabilities(user, slates, tastes, cat.art_themes, quality_rng)
    p = truth.p_click

    rows = np.arange(len(p))
    # The artwork "clicked" when a history movie was watched: one fixed draw per interaction,
    # independent of the arm logged for that interaction.
    seen_art = slates[rows, sample_rows(p, hist_rng)]
    policy = logging_policy(n_arms)
    arm = sample_rows(policy, arm_rng)
    click = click_rng.random(len(p)) < p[rows, arm]

    order = np.argsort(ts, kind="stable")
    impressions = pd.DataFrame(
        {
            "impression_id": np.arange(len(p), dtype=np.int64),
            "user_idx": user[order].astype(np.int32),
            "movie_idx": movie[order].astype(np.int32),
            "timestamp": ts[order],
            "arm": arm[order].astype(np.int8),
            "art_idx": slates[rows, arm][order].astype(np.int32),
            "propensity": policy[rows, arm][order].astype(np.float32),
            "click": click[order].astype(np.int8),
            "n_arms": n_arms[order].astype(np.int8),
            "split": assign_splits(ts[order]),
        }
    )
    hist = history_rows(user, ts)[order]
    pad = hist < 0
    hist_movie = np.where(pad, 0, movie[hist]).astype(np.int32)
    hist_art = np.where(pad, -1, seen_art[hist]).astype(np.int32)
    p = p[order]

    paths.processed.mkdir(parents=True, exist_ok=True)
    impressions.to_parquet(paths.impressions, index=False)
    np.savez(paths.history, hist_movie=hist_movie, hist_art=hist_art)
    np.savez(paths.oracle, p_click=p)

    report = _report(impressions, p, pad, truth, cat.movies, seed, max_impressions)
    paths.reports.mkdir(parents=True, exist_ok=True)
    (paths.reports / "simulation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _report(imp, p, pad, truth, movies, seed, max_impressions) -> dict:
    def ctrs(mask):
        k, q = imp["n_arms"].to_numpy()[mask], p[mask]
        policies = {
            "random": random_policy(k),
            "default": default_policy(k),
            "logging": logging_policy(k),
            "best_arm": oracle_policy(q),
        }
        return {name: true_value(pi, q) for name, pi in policies.items()}

    test = (imp["split"] == "test").to_numpy()
    train_users = imp.loc[imp["split"] == "train", "user_idx"].unique()
    test_users = imp.loc[test, "user_idx"].unique()
    known = movies["genres"].map(lambda gs: any(g in oracle.GENRE_THEMES for g in gs))
    return {
        "seed": seed,
        "max_impressions": max_impressions,
        "oracle": {
            "scale": oracle.SCALE,
            "quality_sd": oracle.QUALITY_SD,
            "genre_share": oracle.GENRE_SHARE,
            "theme_floor": oracle.THEME_FLOOR,
            "theme_clip": oracle.THEME_CLIP,
            "target_random_ctr": oracle.TARGET_RANDOM_CTR,
            "intercept": truth.intercept,
            "affinity_sd_before_rescaling": truth.affinity_sd,
            "affinity_variance_share_within_slate": truth.within_slate_share,
            "genre_themes": oracle.GENRE_THEMES,
        },
        "logging_default_prob": DEFAULT_PROB,
        "impressions": len(imp),
        "users": int(imp["user_idx"].nunique()),
        "split_sizes": {s: int((imp["split"] == s).sum()) for s in ("train", "val", "test")},
        "test_users_unseen_in_train": float(1 - np.isin(test_users, train_users).mean()),
        "mean_history_length": float((~pad).sum(axis=1).mean()),
        "empty_history_share": float(pad.all(axis=1).mean()),
        "movies_with_mapped_genre_share": float(known.mean()),
        "logged_ctr": float(imp["click"].mean()),
        "true_ctr_test": ctrs(test),
        "true_ctr_all": ctrs(np.ones(len(imp), dtype=bool)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-impressions", type=int, default=None)
    args = parser.parse_args()
    report = simulate(Paths(args.root), args.seed, args.max_impressions)
    report["oracle"].pop("genre_themes")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
