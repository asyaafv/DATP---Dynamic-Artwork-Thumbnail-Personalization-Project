"""Online artwork ranking.

Artwork features come precomputed from the offline vision stage; a request only runs the user
tower and the scoring head. The vision model is never imported here.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from datp.config import HISTORY_LEN, Paths
from datp.io import build_slates
from datp.models.bundle import load_bundle
from datp.models.explore import epsilon_greedy, thompson

MODES = ("greedy", "epsilon", "thompson")
History = Sequence[tuple[int, int | None]]  # (movie_id, art_idx or None), oldest first


class UnknownMovieError(LookupError):
    pass


class ArtworkMismatchError(ValueError):
    pass


@dataclass(frozen=True)
class ArtworkChoice:
    movie_id: int
    arm: int  # chosen variant
    propensity: float  # probability with which the policy picks `arm`
    art_idx: np.ndarray  # (k,) variants in arm order
    ctr: np.ndarray  # (k,) predicted click probability


class ArtworkRanker:
    def __init__(
        self,
        model,
        art_features,  # (A, 128), row = art_idx
        art_emb,  # (A, 512) CLIP vectors, the history input of the user tower
        movies: pd.DataFrame,
        artworks: pd.DataFrame,
        version: str = "unversioned",
        device: str = "cpu",
    ):
        if not len(art_features) == len(art_emb) == len(artworks):
            raise ValueError("artwork features, embeddings and table have different lengths")
        if model.cfg.n_movies != len(movies):
            raise ValueError("the model was trained on a different movie catalogue")
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.version = version
        self.movies, self.artworks = movies, artworks
        self.slates = build_slates(artworks, len(movies))
        self.art_features = torch.as_tensor(art_features).float().to(self.device)
        # The extra zero row makes art_idx -1 (padding) a valid lookup, as in training.
        emb = torch.as_tensor(art_emb).float()
        self.art_emb = torch.cat([emb, emb.new_zeros(1, emb.shape[1])]).to(self.device)
        ids = movies["movie_id"].tolist()
        self._idx = dict(zip(ids, movies["movie_idx"].tolist(), strict=True))

    @classmethod
    def load(cls, root=".", device: str = "cpu") -> ArtworkRanker:
        paths = Paths(root)
        model, art_features, _ = load_bundle(paths.model_dir, device)
        digest = hashlib.sha256()
        for name in ("model.pt", "art_features.npy"):
            digest.update((paths.model_dir / name).read_bytes())
        return cls(
            model,
            art_features,
            np.load(paths.art_emb),
            pd.read_parquet(paths.movies),
            pd.read_parquet(paths.artworks),
            digest.hexdigest()[:12],
            device,
        )

    @property
    def n_movies(self) -> int:
        return len(self.movies)

    @property
    def n_artworks(self) -> int:
        return len(self.artworks)

    def movie_idx(self, movie_ids: Sequence[int]) -> np.ndarray:
        if unknown := sorted({m for m in movie_ids if m not in self._idx}):
            raise UnknownMovieError(f"unknown movie_id: {unknown}")
        return np.array([self._idx[m] for m in movie_ids], dtype=np.int64)

    def pad_history(self, history: History) -> tuple[np.ndarray, np.ndarray]:
        """Latest HISTORY_LEN events as left-padded (movie_idx, art_idx) rows, as in history.npz."""
        hist_movie = np.zeros(HISTORY_LEN, dtype=np.int64)
        hist_art = np.full(HISTORY_LEN, -1, dtype=np.int64)
        history = history[-HISTORY_LEN:]
        if not history:
            return hist_movie, hist_art
        movies = self.movie_idx([m for m, _ in history])
        arts = []
        for m, (movie_id, art) in zip(movies, history, strict=True):
            if art is not None and (art < 0 or art not in self.slates[m]):
                raise ArtworkMismatchError(f"art_idx {art} is not an artwork of movie {movie_id}")
            arts.append(self.slates[m, 0] if art is None else art)
        hist_movie[-len(history) :], hist_art[-len(history) :] = movies, arts
        return hist_movie, hist_art

    def _encode(self, hist_movie, hist_art, return_attention: bool = False):
        movie = torch.as_tensor(hist_movie, dtype=torch.long, device=self.device)[None]
        art = torch.as_tensor(hist_art, dtype=torch.long, device=self.device)[None]
        return self.model.encode_user(movie, self.art_emb[art], return_attention)

    def _slate_scores(self, hist_movie, hist_art, movie_idx):
        """One user-tower pass, then one head pass over the slates of all M movies."""
        slate = torch.as_tensor(self.slates[movie_idx], device=self.device)  # (M, K)
        e_art = self.art_features[slate.clamp_min(0)]
        e_u = self._encode(hist_movie, hist_art).expand(len(slate), -1)
        return e_u, e_art, slate >= 0, self.model.score(e_u, e_art)

    @torch.inference_mode()
    def score(self, hist_movie, hist_art, movie_idx) -> np.ndarray:
        """(M, K) predicted CTR for one padded history; NaN where a movie has no such arm."""
        _, _, mask, logits = self._slate_scores(hist_movie, hist_art, movie_idx)
        return logits.sigmoid().masked_fill(~mask, float("nan")).cpu().numpy()

    @torch.inference_mode()
    def rank(
        self,
        history: History,
        movie_ids: Sequence[int],
        mode: str = "greedy",
        epsilon: float = 0.1,
        generator: torch.Generator | None = None,
    ) -> list[ArtworkChoice]:
        """Choose one artwork for each movie. `epsilon` is used by mode "epsilon" only."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        movie_idx = self.movie_idx(movie_ids)
        e_u, e_art, mask, logits = self._slate_scores(*self.pad_history(history), movie_idx)
        if mode == "thompson":
            choice = thompson(self.model, e_u, e_art, mask, generator=generator)
        else:
            choice = epsilon_greedy(logits, mask, epsilon if mode == "epsilon" else 0.0, generator)
        ctr = logits.sigmoid().cpu().numpy()
        arms, propensities = choice.arm.tolist(), choice.propensity.tolist()
        out = []
        for i, movie_id in enumerate(movie_ids):
            slate = self.slates[movie_idx[i]]
            k = int((slate >= 0).sum())  # arms are contiguous from 0
            out.append(ArtworkChoice(movie_id, arms[i], propensities[i], slate[:k], ctr[i, :k]))
        return out

    @torch.inference_mode()
    def attention(self, history: History) -> list[tuple[int, float]]:
        """(movie_id, weight) over the history the user tower saw, oldest first."""
        hist_movie, hist_art = self.pad_history(history)
        _, att = self._encode(hist_movie, hist_art, return_attention=True)
        weights = att[0, HISTORY_LEN - len(history[-HISTORY_LEN:]) :].tolist()
        return [(m, w) for (m, _), w in zip(history[-HISTORY_LEN:], weights, strict=True)]
