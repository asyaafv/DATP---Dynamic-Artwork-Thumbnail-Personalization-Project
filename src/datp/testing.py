"""Tiny random dataset obeying every contract, so stages can be tested in isolation.

The click model here is a toy, not the project's oracle (see datp.sim).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image

from datp.config import (
    CLIP_DIM,
    DEFAULT_PROB,
    HISTORY_LEN,
    MAX_ARMS,
    MIN_ARMS,
    TEST_FRACTION,
    THEME_NAMES,
    VAL_FRACTION,
    Paths,
)
from datp.io import build_slates

GENRES = ["Action", "Drama", "Romance", "Animation", "Horror", "Sci-Fi", "Comedy", "Thriller"]


def make_tiny_dataset(
    root, n_users: int = 60, n_movies: int = 40, per_user: int = 30, seed: int = 0
) -> Paths:
    rng = np.random.default_rng(seed)
    paths = Paths(root)
    for d in (paths.processed, paths.images, paths.model_dir, paths.reports):
        d.mkdir(parents=True, exist_ok=True)

    movies = pd.DataFrame(
        {
            "movie_idx": np.arange(1, n_movies + 1, dtype=np.int32),
            "movie_id": np.arange(1, n_movies + 1) * 10,
            "tmdb_id": np.arange(1, n_movies + 1) * 100,
            "title": [f"Movie {i}" for i in range(1, n_movies + 1)],
            "year": rng.integers(1980, 2019, n_movies).astype(np.int32),
            "genres": [
                list(rng.choice(GENRES, rng.integers(1, 4), replace=False)) for _ in range(n_movies)
            ],
        }
    )
    movies.to_parquet(paths.movies, index=False)

    rows = []
    for m in movies["movie_idx"]:
        for arm in range(rng.integers(MIN_ARMS, MAX_ARMS + 1)):
            rel = f"{m}/{arm}.jpg"
            (paths.images / str(m)).mkdir(exist_ok=True)
            Image.fromarray(np.full((48, 32, 3), rng.integers(0, 256, 3), dtype=np.uint8)).save(
                paths.images / rel
            )
            rows.append((len(rows), m, arm, rel, "poster", "synthetic", 5.0, arm == 0))
    artworks = pd.DataFrame(
        rows,
        columns=[
            "art_idx",
            "movie_idx",
            "arm",
            "path",
            "kind",
            "source",
            "vote_average",
            "is_default",
        ],
    ).astype({"art_idx": "int32", "movie_idx": "int32", "arm": "int8"})
    artworks.to_parquet(paths.artworks, index=False)

    n_art, n_themes = len(artworks), len(THEME_NAMES)
    themes = rng.dirichlet(np.full(n_themes, 0.3), n_art).astype(np.float32)
    emb = themes @ rng.normal(size=(n_themes, CLIP_DIM)) + 0.1 * rng.normal(size=(n_art, CLIP_DIM))
    emb = (emb / np.linalg.norm(emb, axis=1, keepdims=True)).astype(np.float32)
    np.save(paths.art_emb, emb)
    np.save(paths.art_themes, themes)

    slates = build_slates(artworks, n_movies)
    taste = rng.dirichlet(np.full(n_themes, 0.3), n_users)
    inter, imps, h_movie, h_art, p_true = [], [], [], [], []
    for u in range(n_users):
        ts = np.sort(rng.integers(1_000_000, 2_000_000, per_user))
        watched = rng.choice(np.arange(1, n_movies + 1), per_user, replace=False)
        hm, ha = [0] * HISTORY_LEN, [-1] * HISTORY_LEN
        for t, m in zip(ts, watched, strict=True):
            valid = slates[m] >= 0
            k = int(valid.sum())
            p = np.full(MAX_ARMS, np.nan, dtype=np.float32)
            p[:k] = 0.05 + 0.6 * themes[slates[m, :k]] @ taste[u]
            pi = np.full(k, (1 - DEFAULT_PROB) / (k - 1))
            pi[0] = DEFAULT_PROB
            arm = int(rng.choice(k, p=pi))
            click = int(rng.random() < p[arm])
            inter.append((u, m, 4.0, t))
            imps.append((u, m, t, arm, slates[m, arm], pi[arm], click, k))
            h_movie.append(list(hm))
            h_art.append(list(ha))
            p_true.append(p)
            hm = hm[1:] + [m]
            ha = ha[1:] + [int(slates[m, int(np.nanargmax(p))])]
    pd.DataFrame(inter, columns=["user_idx", "movie_idx", "rating", "timestamp"]).astype(
        {"user_idx": "int32", "movie_idx": "int32", "rating": "float32", "timestamp": "int64"}
    ).to_parquet(paths.interactions, index=False)

    df = pd.DataFrame(
        imps,
        columns=[
            "user_idx",
            "movie_idx",
            "timestamp",
            "arm",
            "art_idx",
            "propensity",
            "click",
            "n_arms",
        ],
    )
    order = np.argsort(df["timestamp"].to_numpy(), kind="stable")
    df = df.iloc[order].reset_index(drop=True)
    df.insert(0, "impression_id", np.arange(len(df), dtype=np.int64))
    frac = np.arange(len(df)) / len(df)
    df["split"] = np.where(
        frac >= 1 - TEST_FRACTION,
        "test",
        np.where(frac >= 1 - TEST_FRACTION - VAL_FRACTION, "val", "train"),
    )
    df = df.astype(
        {
            "user_idx": "int32",
            "movie_idx": "int32",
            "arm": "int8",
            "art_idx": "int32",
            "propensity": "float32",
            "click": "int8",
            "n_arms": "int8",
        }
    )
    df.to_parquet(paths.impressions, index=False)
    np.savez(
        paths.history,
        hist_movie=np.asarray(h_movie, dtype=np.int32)[order],
        hist_art=np.asarray(h_art, dtype=np.int32)[order],
    )
    np.savez(paths.oracle, p_click=np.stack(p_true)[order])
    return paths
