"""Saving and loading a trained model directory (artifacts/model or artifacts/model_{name})."""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from datp.models.bandit import ArtworkBandit, BanditConfig


class Bundle(NamedTuple):
    model: ArtworkBandit  # eval mode, on `device`, without the CLIP tail
    art_features: torch.Tensor  # (A, 128) float32 on `device`; row = art_idx, input to `score`
    meta: dict


def save_bundle(
    model_dir: str | Path, model: ArtworkBandit, art_features: torch.Tensor, meta: dict
) -> None:
    """A fine-tuned CLIP tail goes to vision_tail.pt, so that serving never has to load it."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    tail = {k.removeprefix("tail."): state.pop(k) for k in list(state) if k.startswith("tail.")}
    torch.save({"state_dict": state, "config": model.cfg.to_dict()}, model_dir / "model.pt")
    (model_dir / "vision_tail.pt").unlink(missing_ok=True)  # never keep one from an older run
    if tail:
        torch.save(tail, model_dir / "vision_tail.pt")
    np.save(model_dir / "art_features.npy", art_features.detach().float().cpu().numpy())
    (model_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_bundle(model_dir: str | Path, device: str | torch.device = "cpu") -> Bundle:
    """Example:
    model, art_features, meta = load_bundle(paths.model_dir)
    e_u = model.encode_user(hist_movie, hist_art_emb)       # (B, 20), (B, 20, 512) -> (B, 128)
    logits = model.score(e_u, art_features[slate])          # slate (B, K) of art_idx -> (B, K)
    hist_art_emb are rows of data/processed/art_emb.npy.
    """
    model_dir = Path(model_dir)
    saved = torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True)
    model = ArtworkBandit(BanditConfig.from_dict(saved["config"]))
    model.load_state_dict(saved["state_dict"])
    art_features = torch.from_numpy(np.load(model_dir / "art_features.npy")).to(device)
    meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
    return Bundle(model.to(device).eval().requires_grad_(False), art_features, meta)
