"""MovieLens 25M: download, movie selection and the movies / interactions tables.

Only ml-25m is supported: ml-1m ships no TMDB ids, so using it would need the ml-25m download
anyway.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from datp.config import MIN_ARMS

log = logging.getLogger(__name__)

URL = "https://files.grouplens.org/datasets/movielens/ml-25m.zip"
MEMBERS = ("ratings.csv", "movies.csv", "links.csv")
MIN_INTERACTIONS = 10
CHUNK = 1 << 20  # an interrupted download loses at most this much
ARTWORK_COLUMNS = [
    "art_idx", "movie_idx", "arm", "path", "kind", "source", "vote_average", "is_default",
]  # fmt: skip


def _fetch(url: str, part: Path) -> None:
    """Download url to `part`, continuing from the bytes already there."""
    start = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={start}-"} if start else {}
    with requests.get(url, headers=headers, stream=True, timeout=60) as r:
        if r.status_code == 416:  # nothing left to send; the checksum decides if it is good
            return
        r.raise_for_status()
        resumed = r.status_code == 206
        with open(part, "ab" if resumed else "wb") as f:
            for chunk in r.iter_content(CHUNK):
                f.write(chunk)
        expected = r.headers.get("Content-Length")
    got = part.stat().st_size - (start if resumed else 0)
    if expected and got < int(expected):
        raise requests.ConnectionError(f"download truncated at {got} of {expected} bytes")


def _md5(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def download(raw: Path, url: str = URL, attempts: int = 5, pause: float = 2.0) -> Path:
    """Return the directory holding the extracted CSVs, downloading them if needed."""
    out = raw / Path(url).stem
    if all((out / m).exists() for m in MEMBERS):
        return out
    out.mkdir(parents=True, exist_ok=True)
    archive = raw / Path(url).name
    if not archive.exists():
        r = requests.get(url + ".md5", timeout=60)
        r.raise_for_status()
        match = re.search(r"\b[0-9a-f]{32}\b", r.text)
        if not match:
            raise RuntimeError(f"no checksum found at {url}.md5")
        part = archive.with_name(archive.name + ".part")
        log.info("downloading %s", url)
        for attempt in range(attempts):
            try:
                _fetch(url, part)
                if _md5(part) == match[0]:
                    break
                part.unlink()
                raise requests.ConnectionError("checksum mismatch")
            except requests.RequestException as e:
                if attempt == attempts - 1:
                    raise
                log.warning("download interrupted (%s), retrying", e)
                time.sleep(pause * 2**attempt)
        os.replace(part, archive)
    extract(archive, out)
    return out


def extract(archive: Path, out: Path) -> None:
    """Copy only the expected CSVs to fixed names, so archive paths never reach the disk."""
    with zipfile.ZipFile(archive) as z:
        for member in MEMBERS:
            tmp = out / (member + ".tmp")
            with z.open(f"{archive.stem}/{member}") as src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            os.replace(tmp, out / member)


def load_ratings(src: Path) -> pd.DataFrame:
    dtypes = {"userId": "int32", "movieId": "int32", "rating": "float32", "timestamp": "int64"}
    ratings = pd.read_csv(src / "ratings.csv", dtype=dtypes)
    return ratings.rename(columns={"userId": "user_id", "movieId": "movie_id"})


def parse_title(raw: str) -> tuple[str, int]:
    """'Matrix, The (1999)' -> ('The Matrix', 1999); the year is 0 when absent."""
    m = re.fullmatch(r"(.*?)\s*\((\d{4})\)", raw.strip())
    title, year = (m[1], int(m[2])) if m else (raw.strip(), 0)
    title = re.sub(r"^(.*?), (The|An|A)(?= \(|$)", r"\2 \1", title)
    return title, year


def select_movies(src: Path, ratings: pd.DataFrame, n_movies: int) -> pd.DataFrame:
    """The n most-rated movies with a TMDB id, most popular first, not yet indexed."""
    movies = pd.read_csv(src / "movies.csv").merge(pd.read_csv(src / "links.csv"), on="movieId")
    movies = movies.rename(columns={"movieId": "movie_id", "tmdbId": "tmdb_id"})
    movies = movies.dropna(subset=["tmdb_id"]).astype({"tmdb_id": "int64"})
    movies["count"] = movies["movie_id"].map(ratings["movie_id"].value_counts()).fillna(0)
    movies = movies[movies["count"] > 0].sort_values(["count", "movie_id"], ascending=[False, True])
    # A few MovieLens entries share one TMDB id: keep the most popular.
    movies = movies.drop_duplicates("tmdb_id").head(n_movies).reset_index(drop=True)
    parsed = [parse_title(t) for t in movies["title"]]
    movies["title"] = [t for t, _ in parsed]
    movies["year"] = np.array([y for _, y in parsed], dtype=np.int32)
    movies["genres"] = [[] if g == "(no genres listed)" else g.split("|") for g in movies["genres"]]
    return movies[["movie_id", "tmdb_id", "title", "year", "genres"]]


def index_catalog(
    candidates: pd.DataFrame, artworks: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop movies with fewer than MIN_ARMS artworks, then assign movie_idx and art_idx.

    `artworks` has one row per image, keyed by movie_id.
    """
    n_arms = candidates["movie_id"].map(artworks["movie_id"].value_counts()).fillna(0)
    movies = candidates[n_arms >= MIN_ARMS].reset_index(drop=True)
    if movies.empty:
        raise RuntimeError(f"no movie has at least {MIN_ARMS} artworks; nothing to build")
    if len(movies) < len(candidates):
        log.warning("dropped %d movies without enough artwork", len(candidates) - len(movies))
    movies.insert(0, "movie_idx", np.arange(1, len(movies) + 1, dtype=np.int32))

    art = artworks.merge(movies[["movie_id", "movie_idx"]], on="movie_id")
    art = art.sort_values(["movie_idx", "arm"], ignore_index=True)
    art["art_idx"] = np.arange(len(art))
    art["is_default"] = art["arm"] == 0
    art = art[ARTWORK_COLUMNS].astype(
        {"art_idx": "int32", "movie_idx": "int32", "arm": "int8", "vote_average": "float32"}
    )
    return movies, art


def build_interactions(
    ratings: pd.DataFrame, movies: pd.DataFrame, n_users: int, seed: int
) -> pd.DataFrame:
    """All interactions with the final catalog for a fixed-seed sample of eligible users."""
    kept = ratings[ratings["movie_id"].isin(movies["movie_id"])]
    counts = kept["user_id"].value_counts()
    eligible = np.sort(counts.index[counts >= MIN_INTERACTIONS].to_numpy())
    if len(eligible) == 0:
        raise RuntimeError(f"no user has {MIN_INTERACTIONS} interactions with the catalog")
    if len(eligible) < n_users:
        log.warning("only %d eligible users, fewer than the %d asked for", len(eligible), n_users)
    rng = np.random.default_rng(seed)
    users = np.sort(rng.choice(eligible, min(n_users, len(eligible)), replace=False))
    kept = kept[kept["user_id"].isin(users)]
    movie_idx = kept["movie_id"].map(movies.set_index("movie_id")["movie_idx"])
    out = pd.DataFrame(
        {
            "user_idx": np.searchsorted(users, kept["user_id"]).astype(np.int32),
            "movie_idx": movie_idx.astype("int32"),
            "rating": kept["rating"],
            "timestamp": kept["timestamp"],
        }
    )
    return out.sort_values(["user_idx", "timestamp", "movie_idx"], ignore_index=True)
