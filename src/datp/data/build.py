"""Build movies, interactions and artworks: python -m datp.data.build --artwork {tmdb,synthetic}"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import pandas as pd

from datp.config import Paths
from datp.data import movielens, synthetic_art, tmdb

log = logging.getLogger(__name__)


def _write(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def build(
    root, artwork: str, n_movies: int = 3000, n_users: int = 20000, seed: int = 0, workers: int = 1
) -> Paths:
    paths = Paths(root)
    # Checked before the long download; there is no fallback to synthetic artwork.
    credentials = tmdb.Credentials.load(paths.root) if artwork == "tmdb" else None
    for d in (paths.raw, paths.images, paths.processed):
        d.mkdir(parents=True, exist_ok=True)

    src = movielens.download(paths.raw)
    ratings = movielens.load_ratings(src)
    candidates = movielens.select_movies(src, ratings, n_movies)
    log.info("%d ratings, %d candidate movies", len(ratings), len(candidates))
    if credentials:
        art = tmdb.fetch_artwork(candidates, paths.images, credentials)
    else:
        art = synthetic_art.make_artwork(candidates, paths.images, seed, workers)

    # Users are chosen after movies are final, so every index is dense by construction.
    movies, artworks = movielens.index_catalog(candidates, art)
    interactions = movielens.build_interactions(ratings, movies, n_users, seed)
    _write(movies, paths.movies)
    _write(artworks, paths.artworks)
    _write(interactions, paths.interactions)
    log.info(
        "wrote %d movies, %d artworks (source=%s), %d interactions of %d users",
        len(movies), len(artworks), artwork, len(interactions), interactions["user_idx"].nunique(),
    )  # fmt: skip
    return paths


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".")
    p.add_argument("--artwork", choices=["tmdb", "synthetic"], required=True)
    p.add_argument("--n-movies", type=int, default=3000)
    p.add_argument("--n-users", type=int, default=20000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        build(args.root, args.artwork, args.n_movies, args.n_users, args.seed, args.workers)
    except tmdb.CredentialsError as e:
        p.exit(2, f"error: {e}\n")


if __name__ == "__main__":
    main()
