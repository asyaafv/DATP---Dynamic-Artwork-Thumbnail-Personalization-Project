"""Artwork loading: CLIP preprocessing in worker processes, normalisation on the device.

Kept free of transformers imports because Windows spawns every DataLoader worker from scratch.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

SIZE = 224
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)


def preprocess(image: Image.Image) -> torch.Tensor:
    """CLIP's bicubic short-side resize and centre crop, as a uint8 (3, 224, 224) tensor."""
    image = image.convert("RGB")
    w, h = image.size
    short = min(w, h)
    w, h = int(SIZE * w / short), int(SIZE * h / short)
    left, top = (w - SIZE) // 2, (h - SIZE) // 2
    image = image.resize((w, h), Image.Resampling.BICUBIC)
    image = image.crop((left, top, left + SIZE, top + SIZE))
    return torch.from_numpy(np.array(image)).permute(2, 0, 1).contiguous()


def normalise(pixels: torch.Tensor) -> torch.Tensor:
    """uint8 batch -> float32 CLIP input, on whichever device the batch lives."""
    mean = torch.tensor(MEAN, device=pixels.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=pixels.device).view(1, 3, 1, 1)
    return (pixels.float() / 255 - mean) / std


class ArtworkDataset(Dataset):
    def __init__(self, image_dir: Path, rel_paths: Sequence[str]) -> None:
        self.image_dir, self.rel_paths = Path(image_dir), list(rel_paths)

    def __len__(self) -> int:
        return len(self.rel_paths)

    def __getitem__(self, i: int) -> torch.Tensor:
        path = self.image_dir / self.rel_paths[i]
        try:
            with Image.open(path) as image:
                return preprocess(image)
        except OSError as e:
            raise RuntimeError(f"cannot read artwork {i} at {path}: {e}") from e


def make_loader(
    image_dir: Path, rel_paths: Sequence[str], batch_size: int, num_workers: int
) -> DataLoader:
    """Batches in input order, so row i of the output is art_idx i."""
    return DataLoader(
        ArtworkDataset(image_dir, rel_paths),
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
