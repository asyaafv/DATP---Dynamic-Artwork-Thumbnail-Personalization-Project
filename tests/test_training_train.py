import json
import sys
import types

import numpy as np
import pytest
import torch
from torch import nn

from datp.io import load_logged
from datp.models.bundle import load_bundle
from datp.testing import make_tiny_dataset
from datp.training import train as T

CPU = torch.device("cpu")


@pytest.fixture
def tiny(tmp_path):
    """Smaller than the shared fixture: CPU training is slow in ROCm builds of torch."""
    return make_tiny_dataset(tmp_path, n_users=24, n_movies=30, per_user=25)


def run(paths, *extra):
    argv = ["--root", str(paths.root), "--device", "cpu", "--batch-size", "210", "--epochs", "1"]
    return T.train(T.parse_args(argv + list(extra)))


class StubTail(nn.Module):
    """Offline stand-in for ClipVisionTail."""

    def __init__(self, pretrained=True):
        super().__init__()
        self.proj = nn.Linear(768, 512)

    def forward(self, x):
        return self.proj(x.mean(1))


@pytest.mark.parametrize("loss", ["bce", "ips", "dr"])
def test_outputs_are_aligned_and_served_scores_match(tiny, loss):
    tiny.oracle.unlink()
    tiny.art_themes.unlink()  # training must work without either file
    run(tiny, "--loss", loss)
    model, feats, meta = load_bundle(tiny.model_dir)
    assert meta["criterion"] == "val_ips_logloss" and len(feats) == len(np.load(tiny.art_emb))
    data = T.load_data(tiny, CPU)
    for split in ("val", "test"):
        imp = load_logged(tiny).subset(split).impressions
        scores = np.load(tiny.model_dir / f"scores_{split}.npy")
        assert scores.shape == (len(imp), 5) and scores.dtype == np.float32
        valid = data.slates.numpy()[imp["movie_idx"].to_numpy()] >= 0
        assert np.array_equal(~np.isnan(scores), valid)
        assert np.nanmin(scores) >= 0 and np.nanmax(scores) <= 1
        again = T.predict(model, data, data.splits[split], feats).numpy()
        assert np.array_equal(scores, again, equal_nan=True)


@pytest.mark.parametrize("kind", ["bandit", "baseline"])
def test_model_learns(tiny, kind):
    torch.manual_seed(0)
    data = T.load_data(tiny, CPU)
    opt = T.FitOptions(epochs=20, batch_size=105, lr=3e-3, patience=20, verbose=False)
    history = T.fit(T.build_model(kind, data, dim=32), data, data.splits["train"], "bce", opt)
    assert history[-1]["train_loss"] < 0.95 * history[0]["train_loss"]


def test_named_run_and_seed(tiny):
    run(tiny, "--name", "a", "--model", "baseline")
    run(tiny, "--name", "b", "--model", "baseline")
    a, b = (np.load(tiny.model_dir / f"scores_val_{n}.npy") for n in "ab")
    assert np.array_equal(a, b, equal_nan=True)
    assert (tiny.artifacts / "model_a" / "model.pt").exists()
    assert not (tiny.model_dir / "model.pt").exists()


def test_cross_fitting_folds_keep_users_together(tiny):
    imp = load_logged(tiny).impressions
    users = imp.loc[imp["split"] == "train", "user_idx"].to_numpy()
    folds = T.user_folds(tiny, 2, 0)
    assert set(folds) == {0, 1}
    assert all(len(set(folds[users == u])) == 1 for u in np.unique(users))


def test_cross_fitted_q_never_saw_its_own_fold(tiny, monkeypatch):
    data = T.load_data(tiny, CPU)
    folds, seen = T.user_folds(tiny, 2, 0), []
    monkeypatch.setattr(T, "fit", lambda m, d, rows, *a, **k: seen.append(set(rows.tolist())))
    q, _ = T.cross_fit_q("baseline", data, folds, T.FitOptions())
    rows = data.splits["train"]
    for f in (0, 1):
        assert seen[f] and seen[f].isdisjoint(rows[torch.as_tensor(folds == f)].tolist())
    assert torch.equal(q[rows].isnan(), data.slates[data.movie[rows]] < 0)
    assert q[data.splits["val"]].isnan().all()


def test_finetune_updates_tail_and_serves_without_it(tiny, monkeypatch):
    stub = types.SimpleNamespace(ClipVisionTail=StubTail)
    monkeypatch.setitem(sys.modules, "datp.vision.tail", stub)
    n_art = len(np.load(tiny.art_emb))
    np.save(tiny.prefix_tokens, np.random.default_rng(0).normal(size=(n_art, 50, 768)).astype("f2"))
    run(tiny, "--vision", "finetune", "--tail-lr", "1e-3")
    assert (tiny.model_dir / "vision_tail.pt").exists()
    model, feats, _ = load_bundle(tiny.model_dir)
    assert model.tail is None
    data = T.load_data(tiny, CPU)
    again = T.predict(model, data, data.splits["test"], feats).numpy()
    assert np.array_equal(np.load(tiny.model_dir / "scores_test.npy"), again, equal_nan=True)


@pytest.mark.parametrize("loss", ["ips", "dr"])
def test_tail_receives_gradients(tiny, loss):
    data = T.load_data(tiny, CPU)
    data.prefix = torch.randn(len(data.art_emb) - 1, 50, 768).half()
    model = T.build_model("bandit", data, StubTail())
    q = torch.full((len(data.click), 5), 0.3) if loss == "dr" else None
    T._batch_loss(model, data, data.splits["train"][:64], loss, q).backward()
    assert model.tail.proj.weight.grad.abs().sum() > 0


def test_meta_is_json_and_bf16_runs(tiny):
    run(tiny, "--amp", "bf16")
    assert json.loads((tiny.model_dir / "meta.json").read_text())["args"]["amp"] == "bf16"
