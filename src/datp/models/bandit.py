"""Two-tower click model for artworks: sequence user tower, CLIP artwork tower, MLP head."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from datp.config import CLIP_DIM, HISTORY_LEN, PROJ_DIM


@dataclass(frozen=True)
class BanditConfig:
    n_movies: int  # movie IDs run 1..n_movies, 0 is padding
    kind: str = "bandit"  # "bandit" or "baseline" (see GenreUserTower)
    n_genres: int = 0  # baseline only
    clip_dim: int = CLIP_DIM
    dim: int = PROJ_DIM
    movie_dim: int = 64
    history_len: int = HISTORY_LEN
    n_layers: int = 2
    n_heads: int = 4
    tower_dropout: float = 0.1
    head_dropout: float = 0.2

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> BanditConfig:
        return cls(**d)


class CausalBlock(nn.Module):
    """Pre-norm Transformer block. `allowed` is a bool (B, 1, L, L) mask, True = may attend."""

    def __init__(self, dim: int, n_heads: int, dropout: float):
        super().__init__()
        self.n_heads, self.p = n_heads, dropout
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.out = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.SiLU(), nn.Linear(4 * dim, dim))
        self.drop = nn.Dropout(dropout)

    def forward(
        self, x: Tensor, allowed: Tensor, need_weights: bool = False
    ) -> tuple[Tensor, Tensor | None]:
        b, n, d = x.shape
        qkv = self.qkv(self.norm1(x)).view(b, n, 3, self.n_heads, d // self.n_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        weights = None
        if need_weights:
            att = (q @ k.transpose(-1, -2)).float() / q.shape[-1] ** 0.5
            weights = att.masked_fill(~allowed, float("-inf")).softmax(-1)
        h = F.scaled_dot_product_attention(
            q, k, v, attn_mask=allowed, dropout_p=self.p if self.training else 0.0
        )
        x = x + self.drop(self.out(h.transpose(1, 2).reshape(b, n, d)))
        return x + self.drop(self.mlp(self.norm2(x))), weights


class SequenceUserTower(nn.Module):
    """Causal Transformer over [start token, history]; the state of the newest item is e_u.

    Positions count back from the newest item, so the amount of left padding is irrelevant.
    Padding is never attended to. The learned start token always is, which keeps the softmax
    defined for an empty history: e_u then depends only on the start and `empty` tokens.
    """

    def __init__(self, cfg: BanditConfig):
        super().__init__()
        self.movie = nn.Embedding(cfg.n_movies + 1, cfg.movie_dim, padding_idx=0)
        self.inp = nn.Linear(cfg.movie_dim + cfg.clip_dim, cfg.dim)
        self.start, self.empty = (nn.Parameter(torch.randn(cfg.dim) * 0.02) for _ in range(2))
        self.pos = nn.Parameter(torch.randn(cfg.history_len, cfg.dim) * 0.02)
        self.drop = nn.Dropout(cfg.tower_dropout)
        self.blocks = nn.ModuleList(
            CausalBlock(cfg.dim, cfg.n_heads, cfg.tower_dropout) for _ in range(cfg.n_layers)
        )
        self.norm = nn.LayerNorm(cfg.dim)
        # Small, so that movies never seen in training stay close to "no ID information".
        nn.init.normal_(self.movie.weight, std=0.02)
        with torch.no_grad():
            self.movie.weight[0].zero_()

    def states(
        self, hist_movie: Tensor, hist_art: Tensor, need_weights: bool = False
    ) -> tuple[Tensor, Tensor | None]:
        """States (B, L, dim) after each history slot; last-layer attention (B, H, L+1, L+1)."""
        b, n = hist_movie.shape
        real = hist_movie > 0
        x = self.inp(torch.cat([self.movie(hist_movie), hist_art], -1))
        x = torch.where(real[..., None], x, self.empty.to(x.dtype)) + self.pos[-n:]
        x = self.drop(torch.cat([self.start.expand(b, 1, -1).to(x.dtype), x], 1))
        visible = torch.cat([real.new_ones(b, 1), real], 1)
        causal = torch.ones(n + 1, n + 1, dtype=torch.bool, device=x.device).tril()
        allowed = (visible[:, None, :] & causal)[:, None]
        weights = None
        for i, block in enumerate(self.blocks):
            x, weights = block(x, allowed, need_weights and i == len(self.blocks) - 1)
        return self.norm(x[:, 1:]), weights

    def forward(self, hist_movie: Tensor, hist_art: Tensor, return_attention: bool = False):
        states, weights = self.states(hist_movie, hist_art, return_attention)
        if not return_attention:
            return states[:, -1]
        att = weights[:, :, -1, 1:].mean(1) * (hist_movie > 0)
        return states[:, -1], att / att.sum(-1, keepdim=True).clamp_min(1e-9)


class GenreUserTower(nn.Module):
    """Baseline: mean genre profile of the history, without order, movie IDs or images."""

    def __init__(self, cfg: BanditConfig):
        super().__init__()
        self.register_buffer("genres", torch.zeros(cfg.n_movies + 1, cfg.n_genres))
        self.mlp = nn.Sequential(
            nn.Linear(cfg.n_genres + 1, cfg.dim),
            nn.SiLU(),
            nn.Linear(cfg.dim, cfg.dim),
            nn.LayerNorm(cfg.dim),
        )

    def forward(self, hist_movie: Tensor, hist_art: Tensor, return_attention: bool = False):
        real = (hist_movie > 0).float()
        att = real / real.sum(-1, keepdim=True).clamp_min(1)
        profile = (self.genres[hist_movie] * att[..., None]).sum(1)
        e_u = self.mlp(torch.cat([profile, real.mean(-1, keepdim=True)], -1))
        return (e_u, att) if return_attention else e_u


class PolicyHead(nn.Module):
    """3-layer MLP on [e_u, e_art, e_u * e_art] -> logit."""

    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.p = dropout
        self.layers = nn.ModuleList([nn.Linear(3 * dim, 2 * dim), nn.Linear(2 * dim, dim)])
        self.norms = nn.ModuleList([nn.LayerNorm(2 * dim), nn.LayerNorm(dim)])
        self.out = nn.Linear(dim, 1)

    def forward(self, e_u: Tensor, e_art: Tensor, mc_dropout: bool = False) -> Tensor:
        x = torch.cat([e_u, e_art, e_u * e_art], -1)
        for layer, norm in zip(self.layers, self.norms, strict=True):
            x = F.silu(norm(layer(x)))
            if mc_dropout:  # one mask per slate: all its arms are judged by the same network
                x = x * F.dropout(torch.ones_like(x[..., :1, :]), self.p, training=True)
            else:
                x = F.dropout(x, self.p, self.training)
        return self.out(x).squeeze(-1)


class ArtworkBandit(nn.Module):
    """Click model with a serving API that never needs the vision model.

    `tail` (optional, datp.vision.tail.ClipVisionTail) is only used by `encode_prefix`, when
    fine-tuning. History artworks are always the frozen CLIP vectors of art_emb.npy.
    """

    def __init__(self, cfg: BanditConfig, tail: nn.Module | None = None):
        super().__init__()
        if cfg.kind not in ("bandit", "baseline"):
            raise ValueError(f"unknown model kind {cfg.kind!r}")
        self.cfg, self.tail = cfg, tail
        # CLIP vectors share a large common component; standardising exposes the differences.
        self.register_buffer("art_mean", torch.zeros(cfg.clip_dim))
        self.register_buffer("art_std", torch.ones(cfg.clip_dim))
        self.art_proj = nn.Sequential(
            nn.Linear(cfg.clip_dim, 2 * cfg.dim),
            nn.LayerNorm(2 * cfg.dim),
            nn.SiLU(),
            nn.Dropout(cfg.tower_dropout),
            nn.Linear(2 * cfg.dim, cfg.dim),
            nn.LayerNorm(cfg.dim),
        )
        self.user = (SequenceUserTower if cfg.kind == "bandit" else GenreUserTower)(cfg)
        self.head = PolicyHead(cfg.dim, cfg.head_dropout)

    @torch.no_grad()
    def set_art_stats(self, art_emb: Tensor) -> None:
        self.art_mean.copy_(art_emb.mean(0))
        self.art_std.copy_(art_emb.std(0).clamp_min(1e-4))

    def _standardise(self, art_emb: Tensor) -> Tensor:
        return (art_emb - self.art_mean) / self.art_std

    def encode_artwork(self, art_emb: Tensor) -> Tensor:
        """L2-normalised CLIP vectors (..., 512) -> artwork features (..., 128)."""
        return self.art_proj(self._standardise(art_emb))

    def encode_prefix(self, tokens: Tensor) -> Tensor:
        """Cached CLIP prefix tokens (A, 50, 768) -> (A, 128), through the trainable tail."""
        return self.encode_artwork(F.normalize(self.tail(tokens).float(), dim=-1))

    def encode_user(self, hist_movie: Tensor, hist_art_emb: Tensor, return_attention: bool = False):
        """History (B, L) movie IDs and (B, L, 512) CLIP vectors, oldest first, left-padded with
        movie 0 (the vectors there are ignored), L <= 20 -> e_u (B, 128).

        With return_attention also (B, L) weights: last layer, newest item's query, mean over
        heads, renormalised over real items (all zeros for an empty history).
        """
        return self.user(hist_movie.long(), self._standardise(hist_art_emb), return_attention)

    def score(self, e_u: Tensor, e_art: Tensor, mc_dropout: bool = False) -> Tensor:
        """Click logits. e_u (B, 128) with e_art (B, 128) -> (B,), or (B, K, 128) -> (B, K).

        mc_dropout keeps head dropout on in eval mode (one draw per call, K axis required).
        """
        if e_art.dim() == e_u.dim() + 1:
            e_u = e_u.unsqueeze(-2)
        elif mc_dropout:
            raise ValueError("mc_dropout needs slates: e_art of shape (B, K, dim)")
        e_u, e_art = torch.broadcast_tensors(e_u, e_art)
        return self.head(e_u, e_art, mc_dropout)

    def forward(self, hist_movie: Tensor, hist_art_emb: Tensor, art_emb: Tensor) -> Tensor:
        return self.score(self.encode_user(hist_movie, hist_art_emb), self.encode_artwork(art_emb))
