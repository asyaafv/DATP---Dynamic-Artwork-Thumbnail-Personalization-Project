import json

import pytest
from fastapi.testclient import TestClient

from datp.serving import benchmark
from datp.serving.api import MAX_CANDIDATES, MAX_HISTORY, create_app
from datp.serving.ranker import ArtworkRanker
from datp.testing import make_tiny_dataset
from datp.training.train import parse_args, train


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Tiny dataset plus a model directory written by the real training code."""
    paths = make_tiny_dataset(tmp_path_factory.mktemp("serving"))
    train(parse_args(["--root", str(paths.root), "--device", "cpu", "--epochs", "1"]))
    return paths


@pytest.fixture(scope="module")
def client(trained):
    with TestClient(create_app(lambda: ArtworkRanker.load(trained.root))) as c:
        yield c


def test_health_and_rank(client, trained):
    ranker = ArtworkRanker.load(trained.root)
    health = client.get("/health").json()
    assert health["status"] == "ok" and health["model_version"] == ranker.version
    art = int(ranker.slates[1, 1])
    body = {"history": [{"movie_id": 10, "art_idx": art}, {"movie_id": 20}], "movie_ids": [30, 40]}
    r = client.post("/rank", json=body)
    assert r.status_code == 200, r.text
    assert r.json()["model_version"] == ranker.version
    expected = ranker.rank([(10, art), (20, None)], [30, 40])
    for got, want in zip(r.json()["results"], expected, strict=True):
        assert (got["movie_id"], got["arm"]) == (want.movie_id, want.arm)
        assert got["propensity"] == 1
        assert got["art_idx"] == want.art_idx[want.arm]
        assert [v["predicted_ctr"] for v in got["variants"]] == pytest.approx(want.ctr.tolist())
    for mode in ("epsilon", "thompson"):
        assert client.post("/rank", json=body | {"mode": mode}).status_code == 200


@pytest.mark.parametrize(
    ("change", "status"),
    [
        ({"movie_ids": [999999]}, 404),
        ({"history": [{"movie_id": 999999}]}, 404),
        ({"history": [{"movie_id": 10, "art_idx": 100000}]}, 422),
        ({"movie_ids": []}, 422),
        ({"movie_ids": [10] * (MAX_CANDIDATES + 1)}, 422),
        ({"history": [{"movie_id": 10}] * (MAX_HISTORY + 1)}, 422),
        ({"mode": "best"}, 422),
        ({"epsilon": 1.5}, 422),
        ({"user_id": 7}, 422),
    ],
)
def test_invalid_requests(client, change, status):
    r = client.post("/rank", json={"history": [], "movie_ids": [10]} | change)
    assert r.status_code == status
    assert r.json()["detail"]


def test_benchmark_writes_report(trained):
    args = ["--root", str(trained.root), "--requests", "5", "--warmup", "1", "--no-http"]
    benchmark.main(args)
    report = json.loads((trained.reports / "serving_benchmark.json").read_text())
    page = report["devices"]["cpu"]["in_process"]["greedy"]["page_40_movies"]
    assert page["n"] == 5 and 0 < page["p50_ms"] <= page["p99_ms"]
    assert report["hardware"]["cpu"] and report["torch_threads"] > 0
