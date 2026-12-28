"""Procedurally drawn PLACEHOLDER artwork for running the pipeline without a TMDB key.

These are not movie posters. Rows carry source="synthetic" and every JPEG a comment saying so.
Each movie gets 3 to 5 different themes, loosely weighted by genre and then shuffled, so the
default arm is no better matched than the others.
"""

from __future__ import annotations

import colorsys
import logging
import math
import os
import textwrap
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from datp.config import MAX_ARMS, MIN_ARMS, THEME_NAMES

log = logging.getLogger(__name__)

SIZES = {"poster": (300, 450), "backdrop": (480, 270)}
COMMENT = b"synthetic placeholder, not real movie artwork"
GENRE_WEIGHT = 2.0  # extra sampling weight per matching genre; every theme has weight 1
GENRE_THEMES = {
    "Action": ["action"],
    "Adventure": ["action", "scifi"],
    "Animation": ["animation"],
    "Children": ["animation"],
    "Comedy": ["ensemble", "animation"],
    "Crime": ["dark", "closeup"],
    "Documentary": ["minimal"],
    "Drama": ["closeup", "ensemble"],
    "Fantasy": ["scifi", "animation"],
    "Film-Noir": ["dark", "minimal"],
    "Horror": ["dark"],
    "Musical": ["ensemble"],
    "Mystery": ["dark", "minimal"],
    "Romance": ["romance"],
    "Sci-Fi": ["scifi"],
    "Thriller": ["dark", "action"],
    "War": ["action", "ensemble"],
    "Western": ["action", "closeup"],
}
SKINS = [(255, 219, 188), (234, 188, 147), (198, 142, 101), (141, 91, 60), (92, 58, 40)]
HAIRS = [(30, 22, 20), (84, 52, 28), (150, 92, 40), (214, 176, 96), (120, 120, 125)]


def plan_themes(genres: list[str], rng: np.random.Generator) -> list[str]:
    """Distinct themes for one movie in arm order."""
    weights = np.ones(len(THEME_NAMES))
    for g in genres:
        for theme in GENRE_THEMES.get(g, []):
            weights[THEME_NAMES.index(theme)] += GENRE_WEIGHT
    k = int(rng.integers(MIN_ARMS, MAX_ARMS + 1))
    chosen = rng.choice(len(THEME_NAMES), k, replace=False, p=weights / weights.sum())
    return [THEME_NAMES[i] for i in rng.permutation(chosen)]


# --- drawing helpers -----------------------------------------------------------------------


def _hsv(h: float, s: float, v: float) -> tuple[int, int, int]:
    return tuple(int(255 * c) for c in colorsys.hsv_to_rgb(h % 1, s, v))


def _gradient(size, top, bottom) -> Image.Image:
    w, h = size
    t = np.linspace(0, 1, h)[:, None, None]
    px = (1 - t) * np.array(top) + t * np.array(bottom)
    return Image.fromarray(np.broadcast_to(px, (h, w, 3)).astype(np.uint8))


def _disc(d: ImageDraw.ImageDraw, x, y, r, fill, ry=None, **kw) -> None:
    ry = r if ry is None else ry
    d.ellipse((x - r, y - ry, x + r, y + ry), fill=fill, **kw)


def _pick(rng, options):
    return options[int(rng.integers(len(options)))]


def _glow(im: Image.Image, x, y, r, color, strength=0.8) -> Image.Image:
    """Blend a soft light of the given colour into the image."""
    mask = Image.new("L", im.size, 0)
    _disc(ImageDraw.Draw(mask), x, y, r, int(255 * strength))
    mask = mask.filter(ImageFilter.GaussianBlur(r / 2))
    return Image.composite(Image.new("RGB", im.size, color), im, mask)


def _head(d, x, y, r, skin, hair, rng, long_hair=False) -> None:
    if long_hair:
        d.rounded_rectangle((x - 1.15 * r, y - r, x + 1.15 * r, y + 1.7 * r), 0.8 * r, fill=hair)
    _disc(d, x, y - 0.2 * r, 1.05 * r, hair, ry=1.2 * r)
    _disc(d, x, y + 0.1 * r, 0.88 * r, skin, ry=1.1 * r)
    iris = _pick(rng, HAIRS)
    for side in (-1, 1):
        ex = x + side * 0.38 * r
        _disc(d, ex, y, 0.17 * r, (250, 250, 250), ry=0.11 * r)
        _disc(d, ex, y, 0.09 * r, iris)
        brow = (ex - 0.2 * r, y - 0.24 * r, ex + 0.2 * r, y - 0.27 * r)
        d.line(brow, fill=hair, width=max(1, int(0.08 * r)))
    nose = [(x, y + 0.05 * r), (x - 0.1 * r, y + 0.4 * r), (x + 0.07 * r, y + 0.42 * r)]
    d.line(nose, fill=tuple(int(0.75 * c) for c in skin), width=max(1, int(0.05 * r)))
    d.chord((x - 0.3 * r, y + 0.5 * r, x + 0.3 * r, y + 0.85 * r), 0, 180, fill=(170, 50, 55))


def _person(d, x, base, h, rng, cloth, long_hair=False) -> None:
    """Head, torso, arms and legs of a standing person of height h with feet at base."""
    skin, r, top = _pick(rng, SKINS), 0.09 * h, base - h
    w = 0.13 * h
    legs = tuple(int(0.45 * c) for c in cloth)
    for side in (-1, 1):
        lx = x + side * 0.06 * h
        d.rectangle((lx - 0.045 * h, base - 0.48 * h, lx + 0.045 * h, base), fill=legs)
        arm = (x + side * w, top + 0.28 * h, x + side * (w + 0.05 * h), top + 0.55 * h)
        d.line(arm, fill=cloth, width=max(2, int(0.07 * h)))
    d.rounded_rectangle((x - w, top + 0.22 * h, x + w, top + 0.58 * h), 0.05 * h, fill=cloth)
    _head(d, x, top + r * 1.2, r, skin, _pick(rng, HAIRS), rng, long_hair)


# --- themes: each takes (size, rng, title) and returns an image ------------------------------


def _action(size, rng, title):
    w, h = size
    im = _gradient(size, _hsv(rng.uniform(0, 0.05), 0.9, 0.25), _hsv(rng.uniform(0.04, 0.1), 1, 1))
    x, y, big = w * rng.uniform(0.3, 0.7), h * rng.uniform(0.3, 0.5), min(w, h)
    d = ImageDraw.Draw(im)
    for _ in range(14):  # smoke
        a, dist = rng.uniform(0, 2 * math.pi), big * rng.uniform(0.25, 0.5)
        gray = (int(rng.integers(30, 80)),) * 3
        _disc(
            d, x + dist * math.cos(a), y + dist * math.sin(a), big * rng.uniform(0.08, 0.18), gray
        )
    im = _glow(im.filter(ImageFilter.GaussianBlur(5)), x, y, big * 0.45, (255, 130, 20))
    d = ImageDraw.Draw(im)
    for scale, color in ((0.55, (235, 70, 10)), (0.4, (255, 160, 20)), (0.25, (255, 245, 170))):
        n = int(rng.integers(12, 20))
        pts = []
        for i in range(2 * n):
            r = big * scale * (rng.uniform(0.8, 1.15) if i % 2 == 0 else rng.uniform(0.45, 0.6))
            a = math.pi * i / n
            pts.append((x + r * math.cos(a), y + r * math.sin(a)))
        d.polygon(pts, fill=color)
    for _ in range(40):  # debris
        a, dist = rng.uniform(0, 2 * math.pi), big * rng.uniform(0.3, 0.9)
        px, py, s = x + dist * math.cos(a), y + dist * math.sin(a), rng.uniform(2, 7)
        d.polygon([(px, py - s), (px + s, py + s), (px - s, py + s / 2)], fill=(35, 20, 15))
    ground = h * 0.88
    d.rectangle((0, ground, w, h), fill=(25, 15, 12))
    # a running figure
    s, fx, ink = h * 0.13, w * rng.uniform(0.25, 0.75), (12, 8, 8)
    hip, neck = (fx, ground - s), (fx + 0.35 * s, ground - 2 * s)
    _disc(d, neck[0] + 0.15 * s, neck[1] - 0.35 * s, 0.32 * s, ink)
    d.line([hip, neck], fill=ink, width=int(0.5 * s))
    for limb in (
        [hip, (fx + 0.7 * s, ground - 0.7 * s), (fx + 0.6 * s, ground)],
        [hip, (fx - 0.4 * s, ground - 0.5 * s), (fx - s, ground - 0.4 * s)],
        [neck, (fx + s, ground - 1.4 * s), (fx + 1.4 * s, ground - 1.9 * s)],
    ):
        d.line(limb, fill=ink, width=int(0.3 * s))
    return im


def _closeup(size, rng, title):
    w, h = size
    hue = rng.random()
    im = _gradient(size, _hsv(hue, 0.5, 0.3), _hsv(hue + 0.05, 0.6, 0.08))
    d = ImageDraw.Draw(im)
    x, y, r = w * rng.uniform(0.42, 0.58), h * rng.uniform(0.42, 0.52), 0.42 * min(w, h * 0.95)
    skin = _pick(rng, SKINS)
    d.rectangle((x - 0.4 * r, y + 0.8 * r, x + 0.4 * r, h), fill=tuple(int(0.8 * c) for c in skin))
    _disc(d, x, h + 0.3 * r, 1.6 * r, _hsv(rng.random(), 0.5, 0.35), ry=0.8 * r)
    _head(d, x, y, r, skin, _pick(rng, HAIRS), rng, rng.random() < 0.5)
    im = im.filter(ImageFilter.GaussianBlur(1.2))
    ramp = np.linspace(rng.uniform(0.15, 0.4), 1.1, w)  # light from one side
    if rng.random() < 0.5:
        ramp = ramp[::-1]
    return Image.fromarray((np.asarray(im) * ramp[None, :, None]).clip(0, 255).astype(np.uint8))


def _romance(size, rng, title):
    w, h = size
    hue = rng.uniform(0.88, 1.0)
    im = _gradient(size, _hsv(hue, 0.45, 0.95), _hsv(hue + rng.uniform(0.05, 0.12), 0.45, 1))
    im = _glow(im, w * rng.uniform(0.3, 0.7), h * 0.4, 0.3 * min(w, h), (255, 240, 200))
    d = ImageDraw.Draw(im)
    for _ in range(int(rng.integers(4, 10))):  # hearts
        x, y, s = w * rng.random(), h * rng.uniform(0, 0.45), rng.uniform(6, 16)
        color = _hsv(rng.uniform(0.94, 1.0), 0.75, 0.9)
        _disc(d, x - s / 2, y, s / 1.8, color)
        _disc(d, x + s / 2, y, s / 1.8, color)
        d.polygon([(x - s, y + s / 5), (x + s, y + s / 5), (x, y + 1.3 * s)], fill=color)
    x, r = w * rng.uniform(0.42, 0.58), 0.13 * min(w, h * 1.1)
    y, gap = h * 0.55, r * rng.uniform(0.82, 0.95)
    for side, long_hair in ((-1, False), (1, True)):
        cloth = _hsv(rng.random(), 0.5, 0.45 if side < 0 else 0.85)
        _disc(d, x + side * gap * 1.4, h * 1.02, 1.8 * r, cloth, ry=h - y - 1.0 * r)
        _head(d, x + side * gap, y, r, _pick(rng, SKINS), _pick(rng, HAIRS), rng, long_hair)
    return im


def _animation(size, rng, title):
    w, h = size
    im = _gradient(
        size, _hsv(rng.uniform(0.5, 0.6), 0.75, 1), _hsv(rng.uniform(0.45, 0.55), 0.2, 1)
    )
    d = ImageDraw.Draw(im)
    ink = (30, 25, 50)
    _disc(d, w * _pick(rng, [0.12, 0.88]), h * 0.12, 0.1 * h, (255, 220, 40), outline=ink, width=3)
    for i, color in enumerate(["#ff4040", "#ff9d2e", "#ffe640", "#4cd964", "#3f8cff", "#a55cff"]):
        r = w * 0.55 - i * 9
        d.arc((w / 2 - r, h * 0.6 - r, w / 2 + r, h * 0.6 + r), 180, 360, fill=color, width=10)
    for i in range(3):  # hills
        _disc(d, w * (0.1 + 0.4 * i), h * 1.05, 0.38 * w, _hsv(0.25 + 0.06 * i, 0.8, 0.9), 0.3 * h)
    n = int(rng.integers(1, 4))
    for i in range(n):  # round creatures with big eyes
        x, r = w * (i + 0.5) / n + rng.uniform(-8, 8), min(w / n, h) * rng.uniform(0.28, 0.36)
        y, body = h * 0.88 - r, _hsv(rng.random(), 0.85, 1)
        for side in (-1, 1):
            ear = [(x + side * 0.2 * r, y - 0.8 * r), (x + side * 0.9 * r, y - 0.4 * r)]
            d.polygon([*ear, (x + side * 0.8 * r, y - 1.4 * r)], fill=body, outline=ink)
            _disc(d, x + side * 0.45 * r, y + 0.95 * r, 0.3 * r, body, 0.15 * r, outline=ink)
        _disc(d, x, y, r, body, outline=ink, width=4)
        for side in (-1, 1):
            _disc(d, x + side * 0.35 * r, y - 0.2 * r, 0.27 * r, "white", outline=ink, width=3)
            _disc(d, x + side * 0.3 * r, y - 0.15 * r, 0.12 * r, ink)
        mouth = (x - 0.45 * r, y, x + 0.45 * r, y + 0.7 * r)
        d.chord(mouth, 0, 180, fill=(200, 30, 60), outline=ink)
    return im


def _tree(d, x, y, length, angle, width, rng) -> None:
    if length < 8:
        return
    x2, y2 = x + length * math.cos(angle), y - length * math.sin(angle)
    d.line((x, y, x2, y2), fill=(4, 4, 6), width=max(1, int(width)))
    for turn in (rng.uniform(0.25, 0.7), -rng.uniform(0.25, 0.7)):
        _tree(d, x2, y2, length * rng.uniform(0.6, 0.78), angle + turn, width * 0.65, rng)


def _dark(size, rng, title):
    w, h = size
    hue, ink = _pick(rng, [0.6, 0.7, 0.35, 0.98]), (4, 4, 6)
    im = _gradient(size, (5, 5, 10), _hsv(hue, 0.6, rng.uniform(0.18, 0.32)))
    mx, my, r = w * rng.uniform(0.25, 0.75), h * rng.uniform(0.15, 0.3), 0.1 * min(w, h) + 10
    im = _glow(im, mx, my, 1.8 * r, _hsv(hue, 0.3, 0.6), 0.6)
    d = ImageDraw.Draw(im)
    _disc(d, mx, my, r, (215, 210, 190))
    ground = h * 0.9
    d.rectangle((0, ground, w, h), fill=ink)
    for side in (0.08, 0.92):
        _tree(d, w * side, h * 0.92, h * rng.uniform(0.18, 0.26), math.pi / 2, 0.03 * h, rng)
    x, s = w * rng.uniform(0.4, 0.6), 0.2 * min(w, h)
    if rng.random() < 0.5:  # haunted house
        d.rectangle((x - s, ground - 1.3 * s, x + s, ground), fill=ink)
        for dx, top in ((-1, 2.1), (0, 2.8), (1, 2.1)):
            eaves = ground - 1.2 * s
            roof = [(x + (dx - 0.6) * s, eaves), (x + (dx + 0.6) * s, eaves)]
            d.polygon([*roof, (x + dx * s, ground - top * s)], fill=ink)
        for dx in (-0.6, 0, 0.6):
            left, y = x + (dx - 0.12) * s, ground - 0.9 * s
            d.rectangle((left, y, left + 0.24 * s, y + 0.35 * s), fill=(225, 160, 40))
    else:  # hooded ghoul with glowing eyes
        y = h * 0.52
        d.polygon([(x, y - 1.3 * s), (x - 1.5 * s, h * 0.95), (x + 1.5 * s, h * 0.95)], fill=ink)
        _disc(d, x, y - 0.3 * s, 0.75 * s, ink, ry=s)
        _disc(d, x, y - 0.2 * s, 0.48 * s, (165, 165, 150), ry=0.7 * s)
        for side in (-1, 1):
            _disc(d, x + side * 0.2 * s, y - 0.3 * s, 0.15 * s, (5, 0, 0), ry=0.2 * s)
            _disc(d, x + side * 0.2 * s, y - 0.3 * s, 0.05 * s, (255, 30, 20))
        _disc(d, x, y + 0.2 * s, 0.13 * s, (5, 0, 0), ry=0.25 * s)
    fog = Image.new("L", size, 0)
    for _ in range(6):
        _disc(ImageDraw.Draw(fog), w * rng.random(), h * 0.93, w * 0.25, 90, ry=h * 0.04)
    fog = fog.filter(ImageFilter.GaussianBlur(12))
    return Image.composite(Image.new("RGB", size, (110, 115, 125)), im, fog)


def _scifi(size, rng, title):
    w, h = size
    hue = rng.uniform(0.5, 0.85)
    im = _gradient(size, (4, 4, 18), _hsv(hue, 0.8, 0.35))
    d = ImageDraw.Draw(im)
    for _ in range(130):  # stars
        _disc(d, w * rng.random(), h * 0.75 * rng.random(), rng.uniform(0.4, 1.6), (230, 235, 255))
    x, y = w * rng.uniform(0.25, 0.75), h * rng.uniform(0.2, 0.4)
    r = min(w, h) * rng.uniform(0.15, 0.25)
    im = _glow(im, x, y, 1.3 * r, _hsv(hue + 0.1, 0.6, 0.9), 0.5)
    d = ImageDraw.Draw(im)
    planet = _hsv(rng.random(), 0.55, 0.85)
    _disc(d, x, y, r, planet)
    for i in range(3):
        band = tuple(int(c * (0.65 + 0.1 * i)) for c in planet)
        dy = (i - 1) * 0.45 * r
        half = math.sqrt(r * r - dy * dy) * 0.97
        d.line((x - half, y + dy, x + half, y + dy), fill=band, width=int(0.14 * r))
    if rng.random() < 0.6:
        ring = (x - 1.8 * r, y - 0.35 * r, x + 1.8 * r, y + 0.35 * r)
        d.arc(ring, -20, 200, fill=(225, 215, 190), width=5)
    neon, horizon = _hsv(rng.uniform(0.45, 0.9), 0.8, 1), h * 0.75
    d.rectangle((0, horizon, w, h), fill=(8, 6, 28))
    for i in range(-12, 13):
        d.line((w / 2 + i * 12, horizon, w / 2 + i * 75, h), fill=neon)
    for i in range(7):
        yy = horizon + (h - horizon) * (i / 7) ** 1.8
        d.line((0, yy, w, yy), fill=neon)
    s, sx, sy = 0.16 * min(w, h), w * rng.uniform(0.3, 0.7), h * rng.uniform(0.52, 0.64)
    if rng.random() < 0.5:  # flying saucer
        _disc(d, sx, sy - 0.25 * s, 0.6 * s, (150, 225, 255), ry=0.5 * s)
        _disc(d, sx, sy, 1.5 * s, (165, 170, 185), ry=0.35 * s, outline=(70, 75, 95), width=2)
        for i in range(-3, 4):
            _disc(d, sx + i * 0.38 * s, sy + 0.05 * s, 0.08 * s, neon)
    else:  # winged ship
        hull = [(sx - 1.6 * s, sy + 0.2 * s), (sx + 1.8 * s, sy), (sx - 1.2 * s, sy - 0.35 * s)]
        d.polygon(hull, fill=(180, 185, 200))
        wing = [(sx - 0.7 * s, sy), (sx - 1.6 * s, sy + 0.9 * s), (sx + 0.4 * s, sy + 0.05 * s)]
        d.polygon(wing, fill=(115, 120, 140))
        _disc(d, sx - 1.65 * s, sy, 0.3 * s, neon, ry=0.15 * s)
    return im


def _ensemble(size, rng, title):
    w, h = size
    hue = rng.random()
    im = _gradient(size, _hsv(hue, 0.25, 0.95), _hsv(hue + 0.05, 0.35, 0.7))
    d = ImageDraw.Draw(im)
    d.rectangle((0, h * 0.86, w, h), fill=_hsv(hue + 0.05, 0.3, 0.5))
    n = int(rng.integers(4, 7)) if w < h else int(rng.integers(5, 9))
    step = w / (n + 0.6)
    height = min(h * 0.75, step * 3.4)
    for back in (True, False):  # back row first
        for i in range(n - back):
            x, base = step * (i + 0.8 + 0.5 * back), h * (0.93 - 0.1 * back)
            cloth = _hsv(rng.random(), rng.uniform(0.4, 0.8), rng.uniform(0.5, 0.95))
            _person(d, x, base, height * rng.uniform(0.92, 1.08), rng, cloth, rng.random() < 0.5)
    return im


def _minimal(size, rng, title):
    w, h = size
    hue, light = rng.random(), rng.random() < 0.5
    back = _hsv(hue, 0.12, 0.96) if light else _hsv(hue, 0.7, 0.35)
    ink = _hsv(hue, 0.6, 0.2) if light else (245, 242, 235)
    im = Image.new("RGB", size, back)
    d = ImageDraw.Draw(im)
    lines = textwrap.wrap(title.split(" (")[0].upper(), 12 if w < h else 18)[:4] or ["UNTITLED"]
    font_size = min(0.11 * w, 0.14 * h, 1.3 * w / max(map(len, lines)))
    y = h * rng.uniform(0.35, 0.6)
    font = ImageFont.load_default(font_size)
    d.multiline_text((w / 2, y), "\n".join(lines), ink, font, anchor="mm", align="center")
    half, gap = w * rng.uniform(0.1, 0.3), font_size * (0.65 * len(lines) + 0.6)
    for side in (-1, 1) if rng.random() < 0.5 else (1,):
        d.line((w / 2 - half, y + side * gap, w / 2 + half, y + side * gap), fill=ink, width=2)
    return im


DRAW = {
    "action": _action,
    "closeup": _closeup,
    "romance": _romance,
    "animation": _animation,
    "dark": _dark,
    "scifi": _scifi,
    "ensemble": _ensemble,
    "minimal": _minimal,
}


def draw_theme(theme: str, kind: str, rng: np.random.Generator, title: str = "") -> Image.Image:
    im = np.asarray(DRAW[theme](SIZES[kind], rng, title), dtype=np.float32)
    grain = rng.normal(0, rng.uniform(1, 5), im.shape[:2])[..., None]
    return Image.fromarray((im * rng.uniform(0.9, 1.08) + grain).clip(0, 255).astype(np.uint8))


def draw_movie(movie: tuple[int, str, list[str]], images: Path, seed: int) -> list[dict]:
    """Draw all arms of (movie_id, title, genres); deterministic given the seed."""
    movie_id, title, genres = movie
    rng = np.random.default_rng([seed, movie_id])
    (images / "synthetic" / str(movie_id)).mkdir(parents=True, exist_ok=True)
    rows = []
    for arm, theme in enumerate(plan_themes(genres, rng)):
        kind = "poster" if arm % 2 == 0 else "backdrop"
        rel = f"synthetic/{movie_id}/{arm}.jpg"
        tmp = images / (rel + ".tmp")
        draw_theme(theme, kind, rng, title).save(tmp, "JPEG", quality=88, comment=COMMENT)
        os.replace(tmp, images / rel)
        rows.append(
            {
                "movie_id": movie_id,
                "arm": arm,
                "path": rel,
                "kind": kind,
                "source": "synthetic",
                "vote_average": 0.0,  # TMDB's own value for "no votes"
            }
        )
    return rows


def make_artwork(
    movies: pd.DataFrame, images: Path, seed: int = 0, workers: int = 1
) -> pd.DataFrame:
    """Artwork rows keyed by movie_id, like datp.data.tmdb.fetch_artwork."""
    log.warning("drawing SYNTHETIC PLACEHOLDER artwork for %d movies, not real art", len(movies))
    todo = [
        (int(m), t, list(g))
        for m, t, g in zip(movies["movie_id"], movies["title"], movies["genres"], strict=True)
    ]
    work = partial(draw_movie, images=images, seed=seed)
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            rows = list(pool.map(work, todo, chunksize=16))
    else:
        rows = [work(m) for m in todo]
    return pd.DataFrame([r for movie in rows for r in movie])
