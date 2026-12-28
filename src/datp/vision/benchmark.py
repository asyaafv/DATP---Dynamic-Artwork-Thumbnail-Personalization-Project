"""CLIP image encoder throughput: FP32 vs FP16, eager vs torch.compile.

Model-only numbers use batches already on the device; end-to-end numbers include reading and
decoding the files. Configurations are interleaved within each repeat so that clock or
thermal drift does not favour one of them.

python -m datp.vision.benchmark --root .
"""

from __future__ import annotations

import argparse
import copy
import json
import platform
import statistics
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from datp.config import CLIP_MODEL, Paths
from datp.vision.encode import autocast, load_clip, pick_device
from datp.vision.images import make_loader, normalise
from datp.vision.tail import ClipVisionPrefix, ClipVisionTail


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def rate(run: Callable[[], int], device: torch.device) -> float:
    """Images per second of `run`, which returns how many images it processed."""
    sync(device)
    start = time.perf_counter()
    n = run()
    sync(device)
    return n / (time.perf_counter() - start)


def summarise(rates: list[float]) -> dict:
    return {
        "median_images_per_s": statistics.median(rates),
        "min_images_per_s": min(rates),
        "max_images_per_s": max(rates),
        "repeats": len(rates),
    }


def forward_fns(model: nn.Module, device: torch.device) -> dict[str, Callable]:
    """name -> fn(normalised fp32 pixels). FP16 variants exist only on the GPU."""

    def with_autocast(m: Callable) -> Callable:
        def fn(x: torch.Tensor) -> torch.Tensor:
            with autocast(device):
                return m(x)

        return fn

    fns = {"fp32": model, "fp32_compile": torch.compile(model)}
    if device.type == "cuda":
        half = copy.deepcopy(model).half()
        fns["fp16_autocast"] = with_autocast(model)
        fns["fp16_autocast_compile"] = with_autocast(torch.compile(model))
        fns["fp16_weights"] = lambda x: half(x.half())
    return fns


def benchmark_model(
    fns: dict[str, Callable],
    batches: list[torch.Tensor],
    device: torch.device,
    repeats: int,
    passes: int,
    warmup: int,
) -> dict[str, dict]:
    results: dict[str, dict] = {}
    working: dict[str, Callable] = {}
    reference = None
    for name, fn in fns.items():
        try:
            for i in range(warmup):
                fn(batches[i % len(batches)])
            emb = torch.cat([F.normalize(fn(b).float(), dim=-1) for b in batches])
        except Exception as e:  # torch.compile support varies by platform: record, don't hide
            if name == "fp32":
                raise
            results[name] = {"error": f"{type(e).__name__}: {e}".splitlines()[0]}
            continue
        reference = emb if reference is None else reference
        cosine = F.cosine_similarity(emb.double(), reference.double(), dim=-1)
        results[name] = {
            "max_abs_deviation_from_fp32": (emb - reference).abs().max().item(),
            "min_cosine_to_fp32": cosine.min().item(),
            "p1_cosine_to_fp32": cosine.quantile(0.01).item(),
            "median_cosine_to_fp32": cosine.median().item(),
        }
        working[name] = fn

    def run(fn: Callable) -> int:
        for _ in range(passes):
            for b in batches:
                fn(b)
        return passes * sum(map(len, batches))

    rates: dict[str, list[float]] = {name: [] for name in working}
    for _ in range(repeats):
        for name, fn in working.items():
            rates[name].append(rate(lambda fn=fn: run(fn), device))
    for name, r in rates.items():
        results[name].update(summarise(r))
    return results


def benchmark_end_to_end(
    fns: dict[str, Callable], loader, device: torch.device, repeats: int
) -> dict[str, dict]:
    """File -> decoded -> encoded -> back on the host. Worker startup is not timed."""

    def run(fn: Callable | None) -> int:
        n = 0
        for batch in loader:
            if fn is not None:
                fn(normalise(batch.to(device, non_blocking=True))).float().cpu()
            n += len(batch)
        return n

    cases = {"loading_only": None, **fns}
    rates: dict[str, list[float]] = {name: [] for name in cases}
    for fn in cases.values():  # start workers, warm the file cache, compile GPU kernels
        run(fn)
    for _ in range(repeats):
        for name, fn in cases.items():
            rates[name].append(rate(lambda fn=fn: run(fn), device))
    return {name: summarise(r) for name, r in rates.items()}


@torch.inference_mode()
def benchmark(
    paths: Paths,
    clip: nn.Module,
    batch_size: int = 256,
    num_workers: int = 4,
    repeats: int = 7,
    passes: int = 10,
    warmup: int = 10,
    e2e_images: int = 2048,
) -> dict:
    device = clip.logit_scale.device
    rel = pd.read_parquet(paths.artworks)["path"]
    rel = rel.sample(min(e2e_images, len(rel)), random_state=0).tolist()
    model = nn.Sequential(ClipVisionPrefix(clip), ClipVisionTail(source=clip)).eval()

    # Repeat images if the dataset is smaller than the two preloaded batches.
    wanted = 2 * batch_size
    loader = make_loader(paths.images, (rel * (wanted // len(rel) + 1))[:wanted], batch_size, 0)
    batches = [normalise(b.to(device)) for b in loader]

    fns = forward_fns(model, device)
    model_only = benchmark_model(fns, batches, device, repeats, passes, warmup)
    e2e_fns = {k: fns[k] for k in ("fp32", "fp16_autocast") if k in fns}
    loader = make_loader(paths.images, rel, batch_size, num_workers)
    end_to_end = benchmark_end_to_end(e2e_fns, loader, device, repeats)

    def speedup(table: dict, name: str) -> float | None:
        fast = table[name].get("median_images_per_s")
        return fast and fast / table["fp32"]["median_images_per_s"]

    return {
        "model": CLIP_MODEL,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "platform": platform.platform(),
        "batch_size": batch_size,
        "num_workers": num_workers,
        "warmup_batches": warmup,
        "images_per_model_repeat": passes * wanted,
        "images_per_end_to_end_repeat": len(rel),
        "model_only": model_only,
        "end_to_end": end_to_end,
        "speedup_over_fp32": {
            "model_only": {k: speedup(model_only, k) for k in model_only if k != "fp32"},
            "end_to_end": {k: speedup(end_to_end, k) for k in e2e_fns if k != "fp32"},
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Paths().root)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--device", help="default: cuda if available, else cpu")
    args = p.parse_args()
    paths = Paths(args.root)
    clip = load_clip(pick_device(args.device))
    report = benchmark(paths, clip, args.batch_size, args.num_workers, args.repeats)
    paths.reports.mkdir(parents=True, exist_ok=True)
    (paths.reports / "vision_benchmark.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
