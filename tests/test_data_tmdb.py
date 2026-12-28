"""The TMDB client against a local mock server."""

import asyncio
import io
import logging
from collections import Counter

import numpy as np
import pandas as pd
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

from datp.data import tmdb

SECRET = "s3cret-credential"


def picture(seed: int) -> bytes:
    """Smooth random picture; different seeds have distant hashes."""
    px = np.random.default_rng(seed).integers(0, 256, (8, 9), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(px).resize((90, 80), Image.Resampling.BICUBIC).convert("RGB").save(buf, "JPEG")
    return buf.getvalue()


def entry(name, vote, count=1):
    return {"file_path": f"/{name}.jpg", "vote_average": vote, "vote_count": count}


class Mock:
    """Movies 1..n with posters and backdrops; `faults[path]` lists responses to send first."""

    def __init__(self):
        self.hits, self.faults, self.auth = Counter(), {}, []
        self.active = self.peak = 0
        self.listing = {
            "posters": [entry("p2", 5.0), entry("p1", 8.0), entry("dup1", 7.9), entry("bad", 7.0)],
            "backdrops": [entry("b1", 6.0), entry("b2", 5.0)],
        }
        same = picture(1)
        self.files = {
            "p1": same, "dup1": same, "p2": picture(2), "b1": picture(3), "b2": picture(4),
            "bad": same[: len(same) // 3],
        }  # fmt: skip

    async def handle(self, request):
        path = request.path
        self.hits[path] += 1
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            await asyncio.sleep(0.005)
            if self.faults.get(path):
                fault = self.faults[path].pop(0)
                if fault == "drop":
                    request.transport.close()
                    return web.Response()
                return web.Response(status=fault[0], headers=fault[1])
            if path.startswith("/api/"):
                self.auth.append((request.headers.get("Authorization"), dict(request.query)))
                return web.json_response(self.listing)
            assert "Authorization" not in request.headers and not request.query
            assert path.split("/")[2] == (
                "w780" if "/b" in path[8:] and "bad" not in path else "w342"
            )
            return web.Response(body=self.files[path.rsplit("/", 1)[1][:-4]])
        finally:
            self.active -= 1

    def run(self, images, n=1, creds=None, **kwargs):
        async def go():
            app = web.Application()
            app.router.add_get("/{tail:.*}", self.handle)
            async with TestServer(app) as server:
                base = str(server.make_url("")).rstrip("/")
                movies = pd.DataFrame({"movie_id": range(11, 11 + n), "tmdb_id": range(1, 1 + n)})
                options = {"backoff": 0.001, "attempts": 3, **kwargs}
                return await tmdb.fetch_all(
                    movies, images, creds or tmdb.Credentials(token=SECRET),
                    api_url=base + "/api", image_url=base + "/img", **options,
                )  # fmt: skip

        return asyncio.run(go())


def test_selects_ranked_distinct_decodable_mix(tmp_path):
    mock = Mock()
    rows, counts = mock.run(tmp_path)
    # p1 is top-voted; its duplicate and the truncated file are skipped
    assert rows["kind"].tolist() == ["poster", "backdrop", "backdrop", "poster"]
    assert rows["vote_average"].tolist() == [8.0, 6.0, 5.0, 5.0]
    assert rows["arm"].tolist() == [0, 1, 2, 3]
    assert set(rows["movie_id"]) == {11} and set(rows["source"]) == {"tmdb"}
    assert (tmp_path / rows["path"][0]).read_bytes() == mock.files["p1"]
    assert counts == {"ok": 1}
    assert not list(tmp_path.rglob("*.tmp"))
    assert mock.auth[0][0] == f"Bearer {SECRET}"


def test_resumes_without_requests(tmp_path):
    first, _ = Mock().run(tmp_path, n=3)
    mock = Mock()
    second, _ = mock.run(tmp_path, n=3)
    assert not mock.hits
    key = ["movie_id", "arm"]
    pd.testing.assert_frame_equal(
        first.sort_values(key, ignore_index=True), second.sort_values(key, ignore_index=True)
    )


def test_retries_rate_limit_server_error_and_dropped_connection(tmp_path, monkeypatch):
    waits, sleep = [], asyncio.sleep

    async def fake_sleep(seconds):
        waits.append(seconds)
        await sleep(0)

    mock = Mock()
    mock.faults = {
        "/api/movie/1/images": [(429, {"Retry-After": "7"}), (503, {})],
        "/img/w342/p1.jpg": ["drop"],
    }
    monkeypatch.setattr(tmdb.asyncio, "sleep", fake_sleep)
    _, counts = mock.run(tmp_path)
    assert counts == {"ok": 1}
    assert 7.0 in waits
    assert mock.hits["/api/movie/1/images"] == 3 and mock.hits["/img/w342/p1.jpg"] >= 2


def test_failures_are_counted_and_only_transient_ones_retried(tmp_path):
    mock = Mock()
    mock.faults = {
        "/api/movie/1/images": [(500, {})] * 3,
        "/api/movie/2/images": [(404, {})],
    }
    rows, counts = mock.run(tmp_path, n=4)
    assert counts == {"failed": 1, "too_few": 1, "ok": 2}
    assert set(rows["movie_id"]) == {13, 14}
    again = Mock()
    _, counts = again.run(tmp_path, n=4)
    assert counts == {"too_few": 1, "ok": 3}
    assert {p for p in again.hits if p.startswith("/api")} == {"/api/movie/1/images"}


def test_concurrency_is_bounded(tmp_path):
    mock = Mock()
    mock.run(tmp_path, n=12, concurrency=3)
    assert 1 < mock.peak <= 3


@pytest.mark.parametrize("creds", [{"token": SECRET}, {"api_key": SECRET}])
def test_credentials_never_leak(tmp_path, caplog, creds):
    caplog.set_level(logging.DEBUG)
    creds = tmdb.Credentials(**creds)
    mock = Mock()
    mock.faults = {"/api/movie/1/images": ["drop"] * 9}
    _, counts = mock.run(tmp_path, creds=creds)
    assert counts == {"failed": 1}
    mock.faults = {"/api/movie/1/images": [(401, {})]}
    with pytest.raises(tmdb.CredentialsError) as e:
        mock.run(tmp_path, creds=creds)
    # aiohttp's *server* access log (the mock's side) prints URLs; the client must not.
    client_logs = [r.getMessage() for r in caplog.records if r.name != "aiohttp.access"]
    chain = [e.value, e.value.__cause__, e.value.__context__]
    assert SECRET not in " ".join([*client_logs, repr(creds), *map(repr, chain)])
