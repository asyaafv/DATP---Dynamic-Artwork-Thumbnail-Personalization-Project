"""Loading and validation of the shared artifacts described in docs/CONTRACTS.md."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from datp.config import CLIP_DIM, HISTORY_LEN, MAX_ARMS, THEME_NAMES, Paths


def build_slates(artworks: pd.DataFrame, n_movies: int) -> np.ndarray:
    """(n_movies + 1, MAX_ARMS) int64 table of art_idx by [movie_idx, arm]; -1 where no arm."""
    slates = np.full((n_movies + 1, MAX_ARMS), -1, dtype=np.int64)
    slates[artworks["movie_idx"].to_numpy(), artworks["arm"].to_numpy()] = artworks["art_idx"]
    return slates


@dataclass
class Catalog:
    movies: pd.DataFrame
    artworks: pd.DataFrame
    art_emb: np.ndarray
    art_themes: np.ndarray
    slates: np.ndarray


@dataclass
class LoggedData:
    """What the logging system saw. Contains no oracle information."""

    impressions: pd.DataFrame
    hist_movie: np.ndarray
    hist_art: np.ndarray

    def subset(self, split: str) -> LoggedData:
        rows = np.flatnonzero(self.impressions["split"].to_numpy() == split)
        return LoggedData(
            self.impressions.iloc[rows].reset_index(drop=True),
            self.hist_movie[rows],
            self.hist_art[rows],
        )


def load_catalog(paths: Paths) -> Catalog:
    movies = pd.read_parquet(paths.movies)
    artworks = pd.read_parquet(paths.artworks)
    emb, themes = np.load(paths.art_emb), np.load(paths.art_themes)
    if not np.array_equal(artworks["art_idx"], np.arange(len(artworks))):
        raise ValueError("artworks.parquet must be sorted with art_idx == row number")
    if not np.array_equal(movies["movie_idx"], np.arange(1, len(movies) + 1)):
        raise ValueError("movies.parquet must be sorted with movie_idx == row number + 1")
    if emb.shape != (len(artworks), CLIP_DIM):
        raise ValueError(f"art_emb has shape {emb.shape}, expected {(len(artworks), CLIP_DIM)}")
    if themes.shape != (len(artworks), len(THEME_NAMES)):
        raise ValueError(f"art_themes has unexpected shape {themes.shape}")
    return Catalog(movies, artworks, emb, themes, build_slates(artworks, len(movies)))


def load_logged(paths: Paths) -> LoggedData:
    impressions = pd.read_parquet(paths.impressions)
    with np.load(paths.history) as z:
        hist_movie, hist_art = z["hist_movie"], z["hist_art"]
    if hist_movie.shape != (len(impressions), HISTORY_LEN) or hist_art.shape != hist_movie.shape:
        raise ValueError("history.npz is not aligned with impressions.parquet")
    return LoggedData(impressions, hist_movie, hist_art)


def load_oracle(paths: Paths) -> np.ndarray:
    """(N, MAX_ARMS) true click probabilities, NaN where no arm. EVALUATION ONLY."""
    with np.load(paths.oracle) as z:
        return z["p_click"]
