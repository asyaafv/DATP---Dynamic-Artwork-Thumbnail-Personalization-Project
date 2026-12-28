"""Encode every artwork with CLIP: embeddings, zero-shot themes, optional prefix tokens.

python -m datp.vision.encode --root . [--prefix-tokens]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from tqdm import tqdm

from datp.config import CLIP_DIM, CLIP_MODEL, THEME_NAMES, THEMES, Paths
from datp.vision.images import make_loader, normalise
from datp.vision.tail import ClipVisionPrefix, ClipVisionTail

TOKEN_SHAPE = (50, 768)


def pick_device(name: str | None = None) -> torch.device:
    return torch.device(name or ("cuda" if torch.cuda.is_available() else "cpu"))


def autocast(device: torch.device):
    """fp16 autocast on the GPU; full precision on CPU, where fp16 is slower."""
    if device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def load_clip(device: torch.device) -> nn.Module:
    from transformers import CLIPModel

    return CLIPModel.from_pretrained(CLIP_MODEL).float().eval().to(device)


@torch.inference_mode()
def theme_text_embeddings(clip: nn.Module) -> torch.Tensor:
    """(T, 512) L2-normalised embeddings of the THEMES prompts, in column order."""
    from transformers import AutoTokenizer

    tokens = AutoTokenizer.from_pretrained(CLIP_MODEL)(
        list(THEMES.values()), padding=True, return_tensors="pt"
    ).to(clip.logit_scale.device)
    out = clip.get_text_features(**tokens)
    return F.normalize(getattr(out, "pooler_output", out).float(), dim=-1)


def theme_probs(emb: torch.Tensor, text: torch.Tensor, logit_scale: torch.Tensor) -> torch.Tensor:
    return (logit_scale.exp() * emb @ text.T).softmax(-1)


@torch.inference_mode()
def encode_artworks(
    paths: Paths,
    clip: nn.Module,
    text: torch.Tensor,
    prefix_tokens: bool = False,
    batch_size: int = 256,
    num_workers: int = 4,
) -> dict:
    """Write the vision artifacts for all rows of artworks.parquet and return a summary."""
    artworks = pd.read_parquet(paths.artworks)
    n = len(artworks)
    if not np.array_equal(artworks["art_idx"], np.arange(n)):
        raise ValueError("artworks.parquet must be sorted with art_idx == row number")
    device = clip.logit_scale.device
    prefix, tail = ClipVisionPrefix(clip).eval(), ClipVisionTail(source=clip).eval()
    emb = np.empty((n, CLIP_DIM), dtype=np.float32)
    themes = np.empty((n, len(text)), dtype=np.float32)
    # Written beside the target and renamed at the end: readers never see a half-filled file.
    partial = paths.prefix_tokens.with_name("prefix_tokens.partial.npy")
    tokens = None
    if prefix_tokens:
        tokens = np.lib.format.open_memmap(partial, "w+", np.float16, (n, *TOKEN_SHAPE))

    start, i = time.perf_counter(), 0
    for batch in tqdm(make_loader(paths.images, artworks["path"], batch_size, num_workers)):
        with autocast(device):
            hidden = prefix(normalise(batch.to(device, non_blocking=True)))
            out = tail(hidden)
        unit = F.normalize(out.float(), dim=-1)
        rows = slice(i, i + len(batch))
        emb[rows] = unit.cpu().numpy()
        themes[rows] = theme_probs(unit, text, clip.logit_scale).cpu().numpy()
        if tokens is not None:
            block = hidden.half().cpu().numpy()
            if not np.isfinite(block).all():
                raise FloatingPointError(f"prefix tokens overflow float16 in {rows}")
            tokens[rows] = block
        i += len(batch)
    seconds = time.perf_counter() - start
    if not np.isfinite(emb).all():
        raise FloatingPointError("non-finite image embeddings")

    np.save(paths.art_emb, emb)
    np.save(paths.art_themes, themes)
    if tokens is not None:
        tokens.flush()
        del tokens  # Windows cannot rename a mapped file
        os.replace(partial, paths.prefix_tokens)
    top1 = np.bincount(themes.argmax(1), minlength=len(text)) / n
    return {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "n_images": n,
        "seconds_including_worker_startup": seconds,
        "images_per_s": n / seconds,
        "theme_mean_prob": dict(zip(THEME_NAMES, themes.mean(0).tolist(), strict=True)),
        "theme_top1_share": dict(zip(THEME_NAMES, top1.tolist(), strict=True)),
        "mean_top1_prob": float(themes.max(1).mean()),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Paths().root)
    p.add_argument("--prefix-tokens", action="store_true", help="also cache prefix_tokens.npy")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", help="default: cuda if available, else cpu")
    args = p.parse_args()
    paths = Paths(args.root)
    clip = load_clip(pick_device(args.device))
    text = theme_text_embeddings(clip)
    summary = encode_artworks(
        paths, clip, text, args.prefix_tokens, args.batch_size, args.num_workers
    )
    paths.reports.mkdir(parents=True, exist_ok=True)
    (paths.reports / "vision_encode.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
