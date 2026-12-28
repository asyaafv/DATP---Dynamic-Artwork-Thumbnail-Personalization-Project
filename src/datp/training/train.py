"""Train an artwork click model from logged impressions.

python -m datp.training.train --root . --loss ips --device auto --amp bf16
"""

from __future__ import annotations

import argparse
import copy
import math
import re
import shutil
import time
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from datp.config import CLIP_DIM, Paths
from datp.io import build_slates, load_logged
from datp.models.bandit import ArtworkBandit, BanditConfig
from datp.models.bundle import save_bundle
from datp.training.losses import bce_loss, dr_loss, dr_pseudo_outcome, ips_bce_loss, ips_weights

TAIL_CHUNK = 512  # artworks per checkpointed pass through the CLIP tail


@dataclass
class DeviceData:
    """Everything a step indexes, on one device. Holds no user IDs and no oracle data."""

    hist_movie: Tensor  # (N, 20)
    hist_art: Tensor  # (N, 20), -1 = padding
    movie: Tensor
    art: Tensor
    arm: Tensor  # arm and propensity only ever enter the loss, never the model
    propensity: Tensor
    click: Tensor
    slates: Tensor  # (M + 1, K) art_idx, -1 = no arm
    art_emb: Tensor  # (A + 1, 512); the last row is zero, so index -1 is a valid "missing"
    genres: Tensor  # (M + 1, G)
    splits: dict[str, Tensor]
    prefix: Tensor | None = None  # (A, 50, 768) float16, on CPU when it does not fit

    @property
    def device(self) -> torch.device:
        return self.click.device


def load_data(paths: Paths, device: torch.device, with_prefix: bool = False) -> DeviceData:
    """Reads files directly: io.load_catalog also opens art_themes.npy, off limits in training."""
    log, movies = load_logged(paths), pd.read_parquet(paths.movies)
    artworks, emb = pd.read_parquet(paths.artworks), np.load(paths.art_emb)
    if emb.shape != (len(artworks), CLIP_DIM):
        raise ValueError(f"art_emb has shape {emb.shape}, expected {(len(artworks), CLIP_DIM)}")
    if not np.array_equal(artworks["art_idx"], np.arange(len(artworks))):
        raise ValueError("artworks.parquet must be sorted with art_idx == row number")
    imp = log.impressions
    names = sorted({g for gs in movies["genres"] for g in gs})
    genres = np.zeros((len(movies) + 1, len(names)), dtype=np.float32)
    for m, gs in zip(movies["movie_idx"], movies["genres"], strict=True):
        genres[m, [names.index(g) for g in gs]] = 1

    def put(x, dtype) -> Tensor:
        return torch.as_tensor(np.array(x, dtype=dtype)).to(device)

    split = imp["split"].to_numpy()
    splits = {s: put(np.flatnonzero(split == s), np.int64) for s in ("train", "val", "test")}
    if any(len(rows) == 0 for rows in splits.values()):
        raise ValueError("train, val and test must all be non-empty")
    return DeviceData(
        hist_movie=put(log.hist_movie, np.int32),
        hist_art=put(log.hist_art, np.int32),
        movie=put(imp["movie_idx"], np.int64),
        art=put(imp["art_idx"], np.int64),
        arm=put(imp["arm"], np.int64),
        propensity=put(imp["propensity"], np.float32),
        click=put(imp["click"], np.float32),
        slates=put(build_slates(artworks, len(movies)), np.int64),
        art_emb=put(np.vstack([emb, np.zeros((1, CLIP_DIM))]), np.float32),
        genres=put(genres, np.float32),
        splits=splits,
        prefix=_load_prefix(paths, len(artworks), device) if with_prefix else None,
    )


def _load_prefix(paths: Paths, n_art: int, device: torch.device) -> Tensor:
    if not paths.prefix_tokens.exists():
        raise FileNotFoundError(f"--vision finetune needs {paths.prefix_tokens}")
    tokens = np.load(paths.prefix_tokens, mmap_mode="r")
    if len(tokens) != n_art:
        raise ValueError(f"prefix_tokens has {len(tokens)} rows for {n_art} artworks")
    fits = device.type == "cuda" and tokens.nbytes < 0.4 * torch.cuda.mem_get_info(device)[0]
    return torch.from_numpy(np.array(tokens)).to(device if fits else "cpu")


def build_model(
    kind: str, data: DeviceData, tail: torch.nn.Module | None = None, **sizes: int
) -> ArtworkBandit:
    """`sizes` overrides BanditConfig fields such as dim."""
    cfg = BanditConfig(
        n_movies=len(data.slates) - 1, kind=kind, n_genres=data.genres.shape[1], **sizes
    )
    model = ArtworkBandit(cfg, tail)
    if kind == "baseline":
        model.user.genres.copy_(data.genres)
    model.set_art_stats(data.art_emb[:-1])
    return model.to(data.device)


def _encode_users(model: ArtworkBandit, data: DeviceData, rows: Tensor) -> Tensor:
    return model.encode_user(data.hist_movie[rows], data.art_emb[data.hist_art[rows].long()])


def _encode_arts(model: ArtworkBandit, data: DeviceData, art: Tensor) -> Tensor:
    """Features for art_idx of any shape. With a CLIP tail, each distinct artwork runs once."""
    if model.tail is None:
        return model.encode_artwork(data.art_emb[art])
    ids, inverse = art.clamp_min(0).unique(return_inverse=True)  # missing arms are masked later
    feats = []
    for chunk in ids.split(TAIL_CHUNK):
        tokens = data.prefix[chunk.to(data.prefix.device)].to(data.device).float()
        if torch.is_grad_enabled():
            feats.append(checkpoint(model.encode_prefix, tokens, use_reentrant=False))
        else:
            feats.append(model.encode_prefix(tokens))
    return torch.cat(feats)[inverse]


@torch.no_grad()
def all_art_features(model: ArtworkBandit, data: DeviceData) -> Tensor:
    model.eval()
    ids = torch.arange(len(data.art_emb) - 1, device=data.device)
    return torch.cat([_encode_arts(model, data, c) for c in ids.split(4096)]).float()


@torch.no_grad()
def predict(
    model: ArtworkBandit, data: DeviceData, rows: Tensor, art_features: Tensor, batch: int = 8192
) -> Tensor:
    """(len(rows), K) click probabilities, NaN on missing arms. Same path as serving."""
    model.eval()
    out = []
    for r in rows.split(batch):
        slate = data.slates[data.movie[r]]
        logit = model.score(_encode_users(model, data, r), art_features[slate.clamp_min(0)])
        out.append(torch.sigmoid(logit.float()).masked_fill(slate < 0, float("nan")))
    return torch.cat(out)


def logged_metrics(probs: Tensor, data: DeviceData, rows: Tensor, clip: float) -> dict[str, float]:
    """Metrics that need only logged data.

    ips_logloss: self-normalised IPS log loss, the early-stopping criterion.
    snips_ctr: SNIPS click rate of the greedy policy; much noisier, reported as a diagnostic.
    """
    arm, click, prop = data.arm[rows], data.click[rows], data.propensity[rows]
    p = probs.gather(1, arm[:, None]).squeeze(1).double().clamp(1e-7, 1 - 1e-7)
    nll = -(click * p.log() + (1 - click) * (1 - p).log())
    w = ips_weights(prop, clip).double()
    hit = (probs.nan_to_num(-1.0).argmax(1) == arm) / prop.double()
    return {
        "logloss": nll.mean().item(),
        "ips_logloss": ((w * nll).sum() / w.sum()).item(),
        "snips_ctr": ((hit * click).sum() / hit.sum().clamp_min(1e-9)).item(),
    }


@dataclass
class FitOptions:
    epochs: int = 10
    batch_size: int = 4096
    lr: float = 1e-3
    tail_lr: float = 1e-5
    weight_decay: float = 0.01
    warmup: float = 0.05  # fraction of all steps
    clip_grad: float = 1.0
    ips_clip: float = 20.0
    patience: int = 3
    amp: str = "off"
    verbose: bool = True


def _optimizer(model: ArtworkBandit, opt: FitOptions) -> torch.optim.AdamW:
    groups: dict[tuple[float, float], list] = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            lr = opt.tail_lr if name.startswith("tail.") else opt.lr
            wd = opt.weight_decay if p.dim() > 1 else 0.0
            groups.setdefault((lr, wd), []).append(p)
    return torch.optim.AdamW(
        [{"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd), ps in groups.items()]
    )


def _batch_loss(
    model: ArtworkBandit,
    data: DeviceData,
    rows: Tensor,
    loss: str,
    q: Tensor | None = None,
    amp=nullcontext,
    clip: float = 20.0,
) -> Tensor:
    click, prop = data.click[rows], data.propensity[rows]
    slate = data.slates[data.movie[rows]]
    with amp():
        art = _encode_arts(model, data, slate if loss == "dr" else data.art[rows])
        logit = model.score(_encode_users(model, data, rows), art)
    logit = logit.float()
    if loss == "bce":
        return bce_loss(logit, click)
    if loss == "ips":
        return ips_bce_loss(logit, click, prop, clip)
    return dr_loss(logit, dr_pseudo_outcome(q[rows], data.arm[rows], click, prop, clip), slate >= 0)


def _best_epoch(history: list[dict]) -> int:
    return min(history, key=lambda h: h["val_ips_logloss"])["epoch"]


def fit(
    model: ArtworkBandit,
    data: DeviceData,
    rows: Tensor,
    loss: str,
    opt: FitOptions,
    q: Tensor | None = None,
    tag: str = "",
) -> list[dict]:
    """Train on `rows`, stop early on the val split, and leave the best epoch's weights loaded.

    The criterion is the self-normalised IPS log loss for every objective. Plain log loss would
    mostly measure the default arm (70% of impressions), while the off-policy value of the greedy
    policy uses only the impressions it agrees with and is too noisy to compare epochs.
    """
    if loss not in ("bce", "ips", "dr") or (loss == "dr") != (q is not None):
        raise ValueError("loss must be bce, ips or dr, and q is given exactly for dr")
    if opt.amp == "fp16" and data.device.type != "cuda":
        raise ValueError("--amp fp16 needs a GPU; use bf16 or off on CPU")
    dtype = {"off": None, "fp16": torch.float16, "bf16": torch.bfloat16}[opt.amp]

    def amp():
        return torch.autocast(data.device.type, dtype) if dtype else nullcontext()

    scaler = torch.amp.GradScaler("cuda", enabled=opt.amp == "fp16")
    optimizer = _optimizer(model, opt)
    n_steps = max(1, round(len(rows) / opt.batch_size))
    total = n_steps * opt.epochs
    warm = max(1, int(opt.warmup * total))
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: min((s + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))),
    )
    val, history, best_state = data.splits["val"], [], None
    for epoch in range(1, opt.epochs + 1):
        model.train()
        start, running = time.perf_counter(), torch.zeros((), device=data.device)
        for batch in rows[torch.randperm(len(rows), device=data.device)].chunk(n_steps):
            value = _batch_loss(model, data, batch, loss, q, amp, opt.ips_clip)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(value).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), opt.clip_grad)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            running += value.detach()
        probs = predict(model, data, val, all_art_features(model, data))
        metrics = logged_metrics(probs, data, val, opt.ips_clip)
        record = {"epoch": epoch, "train_loss": running.item() / n_steps}
        record |= {f"val_{k}": v for k, v in metrics.items()}
        if not all(math.isfinite(v) for v in record.values()):
            raise FloatingPointError(f"training diverged: {record}")
        record["seconds"] = round(time.perf_counter() - start, 2)
        history.append(record)
        if opt.verbose:
            shown = " ".join(f"{k} {v:.5g}" for k, v in record.items())
            print(f"[{tag or loss}] {shown}", flush=True)
        best = _best_epoch(history)
        if best == epoch:
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best >= opt.patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    return history


def cross_fit_q(
    kind: str, data: DeviceData, folds: np.ndarray, opt: FitOptions
) -> tuple[Tensor, list[list[dict]]]:
    """(N, K) outcome-model predictions for the DR loss, NaN outside the training split.

    folds gives the fold of each training row. Every row is predicted by a model that was not
    trained on its fold. Folds group whole users, because a user's impressions share history.
    The outcome model is the same architecture, on frozen CLIP features, with plain log loss.
    """
    rows, fold = data.splits["train"], torch.as_tensor(folds, device=data.device)
    q = torch.full((len(data.click), data.slates.shape[1]), float("nan"), device=data.device)
    logs = []
    for f in range(int(folds.max()) + 1):
        model = build_model(kind, data)
        logs.append(fit(model, data, rows[fold != f], "bce", opt, tag=f"q fold {f}"))
        held_out = rows[fold == f]
        q[held_out] = predict(model, data, held_out, all_art_features(model, data))
    return q, logs


def user_folds(paths: Paths, n_folds: int, seed: int) -> np.ndarray:
    """Fold per training row, by user. User IDs are used for this grouping and nothing else."""
    imp = pd.read_parquet(paths.impressions, columns=["user_idx", "split"])
    users = imp.loc[imp["split"] == "train", "user_idx"].to_numpy()
    unique, inverse = np.unique(users, return_inverse=True)
    if not 2 <= n_folds <= len(unique):
        raise ValueError("--q-folds must be at least 2 and at most the number of training users")
    return (np.random.default_rng(seed).permutation(len(unique)) % n_folds)[inverse]


def train(args: argparse.Namespace) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
        raise ValueError("--name may only contain letters, digits, '-' and '_'")
    began, paths = time.perf_counter(), Paths(args.root)
    auto = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(auto if args.device == "auto" else args.device)
    torch.manual_seed(args.seed)
    finetune = args.vision == "finetune"
    data = load_data(paths, device, with_prefix=finetune)
    opt = FitOptions(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        tail_lr=args.tail_lr,
        weight_decay=args.weight_decay,
        ips_clip=args.ips_clip,
        patience=args.patience,
        amp=args.amp,
    )
    q, q_logs = None, None
    if args.loss == "dr":
        q, q_logs = cross_fit_q(args.model, data, user_folds(paths, args.q_folds, args.seed), opt)
    tail = None
    if finetune:
        from datp.vision.tail import ClipVisionTail

        tail = ClipVisionTail(pretrained=True)
    model = build_model(args.model, data, tail)
    history = fit(model, data, data.splits["train"], args.loss, opt, q)

    features = all_art_features(model, data)
    out = paths.model_dir if args.name == "main" else paths.artifacts / f"model_{args.name}"
    best = _best_epoch(history)
    meta = {
        "args": vars(args) | {"root": str(args.root)},
        "criterion": "val_ips_logloss",
        "best_epoch": best,
        "best_val": history[best - 1],
        "history": history,
        "q_history": q_logs,
        "history_art_vectors": "art_emb.npy",  # the user tower always reads frozen CLIP vectors
        "n_parameters": sum(p.numel() for p in model.parameters()),
        "n_train": len(data.splits["train"]),
        "device": str(device),
        "torch": str(torch.__version__),
        "seconds": round(time.perf_counter() - began, 1),
    }
    save_bundle(out, model, features, meta)
    paths.model_dir.mkdir(parents=True, exist_ok=True)
    for split in ("val", "test"):
        file = out / f"scores_{split}.npy"
        np.save(file, predict(model, data, data.splits[split], features).cpu().numpy())
        if args.name != "main":
            shutil.copyfile(file, paths.model_dir / f"scores_{split}_{args.name}.npy")
    print(f"saved {out}: best epoch {best}, {history[best - 1]}")
    return meta


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    d = FitOptions()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".")
    p.add_argument("--name", default="main", help="'main' writes to artifacts/model")
    p.add_argument("--model", choices=["bandit", "baseline"], default="bandit")
    p.add_argument("--loss", choices=["bce", "ips", "dr"], default="ips")
    p.add_argument("--vision", choices=["frozen", "finetune"], default="frozen")
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--tail-lr", type=float, default=d.tail_lr, help="lr of the CLIP tail")
    p.add_argument("--weight-decay", type=float, default=d.weight_decay)
    p.add_argument("--ips-clip", type=float, default=d.ips_clip, help="largest 1/p weight")
    p.add_argument("--patience", type=int, default=d.patience)
    p.add_argument("--q-folds", type=int, default=2, help="cross-fitting folds for --loss dr")
    p.add_argument("--device", default="auto")
    p.add_argument("--amp", choices=["off", "fp16", "bf16"], default="off")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
