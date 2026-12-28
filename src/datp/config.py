"""Shared constants and artifact locations. Every stage reads paths from here."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

MAX_ARMS = 5  # K: most artwork variants kept per movie
MIN_ARMS = 3  # movies with fewer variants are dropped
HISTORY_LEN = 20  # N: watched movies fed to the user tower
CLIP_DIM = 512
PROJ_DIM = 128
CLIP_MODEL = "openai/clip-vit-base-patch32"
DEFAULT_PROB = 0.7  # logging policy mass on the default artwork
TEST_FRACTION = 0.2  # last 20% of interactions by time
VAL_FRACTION = 0.1  # the 10% of interactions just before the test period

# Theme name -> CLIP zero-shot prompt. Column order of art_themes.npy.
THEMES: dict[str, str] = {
    "action": "an explosive action scene",
    "closeup": "a dramatic close-up of a face",
    "romance": "a romantic couple",
    "animation": "bright colorful animation",
    "dark": "a dark and scary horror scene",
    "scifi": "a futuristic science fiction scene",
    "ensemble": "a group of people posing together",
    "minimal": "a minimalist title card with text",
}
THEME_NAMES: list[str] = list(THEMES)


@dataclass(frozen=True)
class Paths:
    """All artifact locations below one root (default: $DATP_ROOT or the current directory)."""

    root: Path = Path(os.environ.get("DATP_ROOT", "."))

    def __post_init__(self) -> None:
        object.__setattr__(self, "root", Path(self.root))

    @property
    def raw(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def images(self) -> Path:
        return self.root / "data" / "images"

    @property
    def processed(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def artifacts(self) -> Path:
        return self.root / "artifacts"

    # processed tables
    @property
    def movies(self) -> Path:
        return self.processed / "movies.parquet"

    @property
    def interactions(self) -> Path:
        return self.processed / "interactions.parquet"

    @property
    def artworks(self) -> Path:
        return self.processed / "artworks.parquet"

    @property
    def art_emb(self) -> Path:
        return self.processed / "art_emb.npy"

    @property
    def art_themes(self) -> Path:
        return self.processed / "art_themes.npy"

    @property
    def prefix_tokens(self) -> Path:
        return self.processed / "prefix_tokens.npy"

    @property
    def impressions(self) -> Path:
        return self.processed / "impressions.parquet"

    @property
    def history(self) -> Path:
        return self.processed / "history.npz"

    @property
    def oracle(self) -> Path:
        return self.processed / "oracle.npz"

    # outputs
    @property
    def model_dir(self) -> Path:
        return self.artifacts / "model"

    @property
    def reports(self) -> Path:
        return self.artifacts / "reports"
