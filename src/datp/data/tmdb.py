"""Async TMDB artwork fetcher: 3 to 5 visually distinct posters and backdrops per movie.

Progress is one manifest per movie (images/tmdb/<tmdb_id>/arms.json), written after its images,
so an interrupted run continues where it stopped. Request URLs may hold the API key, so exception
text from aiohttp is never logged or re-raised: only status codes and exception type names are.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import random
import ssl
from collections import Counter
from dataclasses import dataclass, field
from itertools import chain, zip_longest
from pathlib import Path

import aiohttp
import certifi
import numpy as np
import pandas as pd
from dotenv import dotenv_values
from PIL import Image

from datp.config import MAX_ARMS, MIN_ARMS

log = logging.getLogger(__name__)

API_URL = "https://api.themoviedb.org/3"
IMAGE_URL = "https://image.tmdb.org/t/p"
SIZES = {"poster": "w342", "backdrop": "w780"}
MAX_CANDIDATES = 8  # per kind and movie; bounds downloads spent on near-duplicates
MIN_HASH_DISTANCE = 10  # of 64 bits; closer images count as the same picture
MAX_WAIT = 120.0


class TMDBError(RuntimeError):
    """Base class. Messages never contain URLs or credentials."""


class CredentialsError(TMDBError):
    """Credentials are missing or were rejected; aborts the run."""


class TransientError(TMDBError):
    """Retries exhausted; the movie is tried again on the next run."""


class PermanentError(TMDBError):
    """The resource does not exist or is unusable."""


@dataclass(frozen=True)
class Credentials:
    token: str | None = field(default=None, repr=False)
    api_key: str | None = field(default=None, repr=False)

    @classmethod
    def load(cls, root: Path) -> Credentials:
        """Read from the environment first, then <root>/.env."""
        env = {**dotenv_values(Path(root) / ".env"), **os.environ}
        token = (env.get("TMDB_READ_TOKEN") or "").strip()
        api_key = (env.get("TMDB_API_KEY") or "").strip()
        if not (token or api_key):
            raise CredentialsError(
                "TMDB credentials not found. Set TMDB_READ_TOKEN or TMDB_API_KEY in the "
                "environment or .env, or use --artwork synthetic for placeholder images."
            )
        return cls(token or None, api_key or None)

    def request_args(self) -> dict:
        if self.token:
            return {"headers": {"Authorization": f"Bearer {self.token}"}}
        return {"params": {"api_key": self.api_key}}


def dhash(image: Image.Image) -> np.ndarray:
    """64-bit difference hash: the signs of horizontal gradients of a 9x8 thumbnail."""
    px = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    return (px[:, 1:] > px[:, :-1]).ravel()


def _decode_hash(data: bytes) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(data)) as im:
            return dhash(im.convert("RGB"))
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        raise PermanentError("image does not decode") from None


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def rank_candidates(images: dict) -> list[dict]:
    """Best-voted first, alternating poster, backdrop, poster, ...; starts with a poster."""

    def top(key: str, kind: str) -> list[dict]:
        usable = [
            {
                "kind": kind,
                "file": i["file_path"],
                "vote_average": float(i.get("vote_average") or 0),
                "vote_count": int(i.get("vote_count") or 0),
            }
            for i in images.get(key) or []
            if str(i.get("file_path")).lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        usable.sort(key=lambda c: (-c["vote_average"], -c["vote_count"]))
        return usable[:MAX_CANDIDATES]

    pairs = zip_longest(top("posters", "poster"), top("backdrops", "backdrop"))
    return [c for c in chain.from_iterable(pairs) if c]


class TMDBClient:
    def __init__(
        self,
        session: aiohttp.ClientSession,
        credentials: Credentials,
        images: Path,
        *,
        api_url: str = API_URL,
        image_url: str = IMAGE_URL,
        concurrency: int = 20,
        attempts: int = 5,
        backoff: float = 0.5,
    ) -> None:
        self.session, self.credentials, self.images = session, credentials, images
        self.api_url, self.image_url = api_url, image_url
        self.attempts, self.backoff = attempts, backoff
        self.slots = asyncio.Semaphore(concurrency)

    async def _get(self, url: str, **kwargs) -> bytes:
        """GET with retries. The slot is held while waiting, which slows everyone on a 429."""
        reason = ""
        async with self.slots:
            for attempt in range(self.attempts):
                wait = self.backoff * 2**attempt * random.uniform(0.5, 1.5)
                try:
                    async with self.session.get(url, allow_redirects=False, **kwargs) as r:
                        if r.status == 200:
                            return await r.read()
                        reason = f"HTTP {r.status}"
                        if r.status != 429 and r.status < 500:
                            cls = CredentialsError if r.status == 401 else PermanentError
                            raise cls(f"TMDB answered {reason}")
                        try:
                            wait = max(wait, float(r.headers.get("Retry-After", 0)))
                        except ValueError:  # the HTTP-date form; keep our own backoff
                            pass
                except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                    reason = type(e).__name__
                if attempt < self.attempts - 1:
                    await asyncio.sleep(min(wait, MAX_WAIT))
        raise TransientError(f"gave up after {self.attempts} attempts ({reason})")

    def _cached(self, tmdb_id: int) -> list[dict] | None:
        try:
            arms = json.loads((self.images / f"tmdb/{tmdb_id}/arms.json").read_text("utf-8"))
        except (OSError, ValueError):
            return None
        return arms if all((self.images / a["path"]).is_file() for a in arms) else None

    async def fetch_movie(self, tmdb_id: int) -> list[dict]:
        """Arms of one movie, from disk if already fetched. Empty if it has no usable set."""
        if (cached := self._cached(tmdb_id)) is not None:
            return cached
        folder = self.images / "tmdb" / str(tmdb_id)
        folder.mkdir(parents=True, exist_ok=True)
        args = self.credentials.request_args()
        args["params"] = {**args.get("params", {}), "include_image_language": "en,null"}
        try:
            body = await self._get(f"{self.api_url}/movie/{tmdb_id}/images", **args)
            candidates = rank_candidates(json.loads(body))
        except PermanentError:
            candidates = []
        except ValueError:
            raise TransientError("TMDB sent invalid JSON") from None

        arms: list[dict] = []
        hashes: list[np.ndarray] = []
        for c in candidates:
            if len(arms) == MAX_ARMS:
                break
            if not arms and c["kind"] != "poster":
                continue  # arm 0 must be a poster
            try:
                data = await self._get(f"{self.image_url}/{SIZES[c['kind']]}{c['file']}")
                h = await asyncio.to_thread(_decode_hash, data)
            except PermanentError:
                continue
            if any(int((h != other).sum()) < MIN_HASH_DISTANCE for other in hashes):
                continue
            rel = f"tmdb/{tmdb_id}/{len(arms)}{Path(c['file']).suffix.lower()}"
            await asyncio.to_thread(_write_atomic, self.images / rel, data)
            arms.append({"arm": len(arms), "path": rel, **c})
            hashes.append(h)
        if len(arms) < MIN_ARMS:
            arms = []
        _write_atomic(folder / "arms.json", json.dumps(arms).encode())
        return arms


async def fetch_all(
    movies: pd.DataFrame, images: Path, credentials: Credentials, **client_args
) -> tuple[pd.DataFrame, Counter]:
    """Artwork rows keyed by movie_id, plus counts of ok / too_few / failed movies."""
    context = ssl.create_default_context(cafile=certifi.where())
    timeout = aiohttp.ClientTimeout(total=60)
    counts: Counter = Counter()
    rows: list[dict] = []
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(ssl=context), timeout=timeout
    ) as session:
        client = TMDBClient(session, credentials, images, **client_args)

        async def one(movie_id: int, tmdb_id: int) -> None:
            try:
                arms = await client.fetch_movie(tmdb_id)
            except TransientError as e:
                counts["failed"] += 1
                log.warning("tmdb movie %d failed: %s", tmdb_id, e)
                return
            counts["ok" if arms else "too_few"] += 1
            rows.extend({"movie_id": movie_id, "source": "tmdb", **a} for a in arms)
            if (done := counts.total()) % 250 == 0:
                log.info("tmdb: %d / %d movies", done, len(movies))

        ids = zip(movies["movie_id"].tolist(), movies["tmdb_id"].tolist(), strict=True)
        tasks = [asyncio.create_task(one(m, t)) for m, t in ids]
        try:
            await asyncio.gather(*tasks)
        except BaseException:  # e.g. rejected credentials: stop everything
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
    log.info(
        "tmdb: %d movies ok, %d with fewer than %d distinct images, %d failed (rerun to retry)",
        counts["ok"], counts["too_few"], MIN_ARMS, counts["failed"],
    )  # fmt: skip
    columns = ["movie_id", "arm", "path", "kind", "source", "vote_average"]
    return pd.DataFrame(rows, columns=columns), counts


def fetch_artwork(movies: pd.DataFrame, images: Path, credentials: Credentials) -> pd.DataFrame:
    return asyncio.run(fetch_all(movies, images, credentials))[0]
