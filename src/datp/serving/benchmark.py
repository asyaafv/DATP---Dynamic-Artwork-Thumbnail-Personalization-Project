"""Serving latency, in process and over HTTP: python -m datp.serving.benchmark --root . [--cuda]

Histories are real test impressions; candidate movies are drawn uniformly from the catalogue.
HTTP runs against a separate server process on localhost, one request at a time.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone

import numpy as np
import requests
import torch

from datp.config import Paths
from datp.io import load_logged
from datp.serving.ranker import MODES, ArtworkRanker

PAGE_SIZES = {"single_movie": 1, "page_40_movies": 40}


def make_requests(ranker: ArtworkRanker, paths: Paths, n: int, size: int, seed: int = 0) -> list:
    """n (history, movie_ids) pairs in the public format of the API."""
    rng = np.random.default_rng(seed)
    test = load_logged(paths).subset("test")
    ids = ranker.movies["movie_id"].to_numpy()
    out = []
    for r in rng.integers(0, len(test.impressions), n):
        seen = test.hist_movie[r] > 0
        movies = ids[test.hist_movie[r][seen] - 1].tolist()
        history = list(zip(movies, test.hist_art[r][seen].tolist(), strict=True))
        out.append((history, rng.choice(ids, size, replace=size > len(ids)).tolist()))
    return out


def measure(call, reqs: list, warmup: int) -> dict:
    """Percentiles in ms of call(history, movie_ids); the first `warmup` calls are discarded."""
    ms = []
    for req in reqs:
        start = time.perf_counter()
        call(*req)
        ms.append(1000 * (time.perf_counter() - start))
    ms = np.array(ms[warmup:])
    p50, p95, p99 = np.percentile(ms, [50, 95, 99]).round(3).tolist()
    mean = round(float(ms.mean()), 3)
    return {"n": len(ms), "p50_ms": p50, "p95_ms": p95, "p99_ms": p99, "mean_ms": mean}


@contextmanager
def http_server(root, device: str, threads: int, timeout: float = 120):
    """Runs the API in its own process and yields its base URL; always stops it."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    args = ["--root", str(root), "--device", device, "--port", str(port)]
    args += ["--threads", str(threads), "--log-level", "warning"]
    server = subprocess.Popen([sys.executable, "-m", "datp.serving.api", *args])
    try:
        deadline = time.monotonic() + timeout
        while True:
            try:
                requests.get(f"{url}/health", timeout=1).raise_for_status()
                break
            except requests.RequestException:
                if server.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("the API server did not start") from None
                time.sleep(0.2)
        yield url
    finally:
        server.terminate()
        server.wait(timeout=10)


def run_device(paths: Paths, device: str, n: int, warmup: int, modes: list[str], http: bool):
    ranker = ArtworkRanker.load(paths.root, device)
    reqs = {k: make_requests(ranker, paths, n + warmup, size) for k, size in PAGE_SIZES.items()}

    def measure_all(call) -> dict:
        return {
            mode: {
                k: measure(lambda h, m, mode=mode: call(h, m, mode), r, warmup)
                for k, r in reqs.items()
            }
            for mode in modes
        }

    out = {
        "model_version": ranker.version,
        "n_movies": ranker.n_movies,
        "n_artworks": ranker.n_artworks,
        "in_process": measure_all(lambda h, m, mode: ranker.rank(h, m, mode=mode)),
    }
    if http:
        with (
            http_server(paths.root, device, torch.get_num_threads()) as url,
            requests.Session() as session,
        ):

            def post(history, movie_ids, mode):
                items = [{"movie_id": m, "art_idx": a} for m, a in history]
                body = {"history": items, "movie_ids": movie_ids, "mode": mode}
                session.post(f"{url}/rank", json=body, timeout=30).raise_for_status()

            out["http"] = measure_all(post)
    return out


def cpu_name() -> str:
    if sys.platform == "win32":
        import winreg

        key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as k:
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    try:
        with open("/proc/cpuinfo") as f:
            return next(line.split(":")[1].strip() for line in f if line.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", default=".")
    p.add_argument("--requests", type=int, default=1000)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--threads", type=int, help="torch CPU threads (default: torch decides)")
    p.add_argument("--modes", nargs="+", choices=MODES, default=["greedy"])
    p.add_argument("--cuda", action="store_true", help="also measure on cuda")
    p.add_argument("--no-http", action="store_true")
    p.add_argument("--note", default="", help="free text stored in the report")
    a = p.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    paths = Paths(a.root)
    report = {
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": a.note,
        "hardware": {
            "cpu": cpu_name(),
            "logical_cpus": os.cpu_count(),
            "gpu": torch.cuda.get_device_name() if a.cuda else None,
        },
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "concurrency": 1,
        "warmup": a.warmup,
        "devices": {
            d: run_device(paths, d, a.requests, a.warmup, a.modes, not a.no_http)
            for d in (["cpu", "cuda"] if a.cuda else ["cpu"])
        },
    }
    paths.reports.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2)
    (paths.reports / "serving_benchmark.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
