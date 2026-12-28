import subprocess
import sys

import numpy as np
import pytest
import torch

from datp.config import HISTORY_LEN
from datp.io import load_logged
from datp.serving.ranker import ArtworkMismatchError, ArtworkRanker, UnknownMovieError
from datp.testing import make_tiny_dataset
from datp.training.train import parse_args, train


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Tiny dataset plus a model directory written by the real training code."""
    paths = make_tiny_dataset(tmp_path_factory.mktemp("serving"))
    train(parse_args(["--root", str(paths.root), "--device", "cpu", "--epochs", "1"]))
    return paths


def as_history(ranker, hist_movie, hist_art):
    seen = hist_movie > 0
    ids = ranker.movies["movie_id"].to_numpy()[hist_movie[seen] - 1]
    return list(zip(ids.tolist(), hist_art[seen].tolist(), strict=True))


def test_online_scores_equal_offline_scores(trained):
    """No train-serve skew: rank() reproduces the test scores that training wrote to disk."""
    ranker = ArtworkRanker.load(trained.root)
    offline = np.load(trained.model_dir / "scores_test.npy")
    test = load_logged(trained).subset("test")
    rows = np.linspace(0, len(offline) - 1, 40).astype(int)
    for r in rows:
        movie = int(test.impressions["movie_idx"][r])
        movie_id = int(ranker.movies["movie_id"][movie - 1])
        history = as_history(ranker, test.hist_movie[r], test.hist_art[r])
        [choice] = ranker.rank(history, [movie_id])
        k = len(choice.ctr)
        np.testing.assert_allclose(choice.ctr, offline[r, :k], atol=1e-5)
        assert np.isnan(offline[r, k:]).all()


def test_batching_movies_does_not_change_scores(trained):
    ranker = ArtworkRanker.load(trained.root)
    ids = ranker.movies["movie_id"].tolist()
    history = [(m, None) for m in ids[:5]]
    for one, many in zip(
        [ranker.rank(history, [m])[0] for m in ids], ranker.rank(history, ids), strict=True
    ):
        assert one.arm == many.arm == int(np.argmax(one.ctr))
        assert one.propensity == many.propensity == 1
        np.testing.assert_allclose(one.ctr, many.ctr, atol=1e-5)


def test_history_is_padded_truncated_and_defaults_to_arm_zero(trained):
    ranker = ArtworkRanker.load(trained.root)
    ids = ranker.movies["movie_id"].tolist()
    movie, art = ranker.pad_history([(ids[0], None), (ids[1], int(ranker.slates[2, 1]))])
    assert movie[-3:].tolist() == [0, 1, 2]
    assert art[-3:].tolist() == [-1, ranker.slates[1, 0], ranker.slates[2, 1]]
    long = [(m, None) for m in ids[: HISTORY_LEN + 5]]
    assert ranker.pad_history(long)[0].tolist() == list(range(6, HISTORY_LEN + 6))
    assert (ranker.pad_history([])[0] == 0).all()
    assert len(ranker.rank([], ids[:2])) == 2  # cold start


def test_bad_references_are_rejected(trained):
    ranker = ArtworkRanker.load(trained.root)
    known = int(ranker.movies["movie_id"][0])
    with pytest.raises(UnknownMovieError, match="999999"):
        ranker.rank([], [known, 999999])
    with pytest.raises(ArtworkMismatchError):
        ranker.rank([(known, int(ranker.slates[2, 0]))], [known])


def test_exploration_reports_the_policy_probability(trained):
    ranker = ArtworkRanker.load(trained.root)
    movie_id = int(ranker.movies["movie_id"][0])
    g = torch.Generator().manual_seed(0)
    n = 1000
    draws = ranker.rank([], [movie_id] * n, mode="epsilon", epsilon=0.5, generator=g)
    k, best = len(draws[0].ctr), int(np.argmax(draws[0].ctr))
    for d in draws:
        assert d.propensity == pytest.approx(0.5 / k + 0.5 * (d.arm == best))
    share = np.mean([d.arm == best for d in draws])
    assert share == pytest.approx(0.5 + 0.5 / k, abs=0.06)
    for d in ranker.rank([], [movie_id] * 5, mode="thompson", generator=g):
        assert 0 < d.propensity <= 1


def test_attention_covers_the_history(trained):
    ranker = ArtworkRanker.load(trained.root)
    ids = ranker.movies["movie_id"].tolist()[:4]
    att = ranker.attention([(m, None) for m in ids])
    assert [m for m, _ in att] == ids
    assert sum(w for _, w in att) == pytest.approx(1, abs=1e-5)


def test_serving_never_imports_the_vision_stack():
    code = (
        "import sys, datp.serving.api\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in ('transformers', 'torchvision')"
        " or m.startswith('datp.vision')]\n"
        "assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
