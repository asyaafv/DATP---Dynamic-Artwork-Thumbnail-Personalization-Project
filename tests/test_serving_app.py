import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from datp.config import Paths
from datp.testing import make_tiny_dataset
from datp.training.train import parse_args, train

APP = Path(__file__).parents[1] / "app" / "streamlit_app.py"


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Tiny dataset plus a model directory written by the real training code."""
    paths = make_tiny_dataset(tmp_path_factory.mktemp("serving"))
    train(parse_args(["--root", str(paths.root), "--device", "cpu", "--epochs", "1"]))
    return paths


@pytest.fixture
def root(trained, tmp_path, monkeypatch):
    """A private copy per test, because tests change files."""
    shutil.copytree(trained.root, tmp_path / "root")
    monkeypatch.setenv("DATP_ROOT", str(tmp_path / "root"))
    # AppTest replaces __main__ and leaves it so, which breaks spawned workers in later tests.
    monkeypatch.setitem(sys.modules, "__main__", sys.modules["__main__"])
    return Paths(tmp_path / "root")


def run() -> AppTest:
    return AppTest.from_file(str(APP), default_timeout=60).run()


def click(app: AppTest, label: str) -> AppTest:
    next(b for b in app.button if b.label.startswith(label)).click().run()
    assert not app.exception and not app.error
    return app


def test_walkthrough_visits_every_step(root):
    app = run()
    assert not app.exception and not app.error
    assert "Placeholder images" in app.warning[0].value
    assert not any("TMDB" in c.value for c in app.caption)
    assert app.header[0].value == "Same movies, different artwork"
    app.selectbox(key="kind_B").select("Real MovieLens user").run()
    assert not app.exception

    click(app, "Next")
    assert app.header[0].value == "How one artwork gets picked"
    assert app.selectbox(key="kind_B").value == "Real MovieLens user"
    app.toggle(key="differ").set_value(False).run()
    assert not app.exception

    click(app, "Next")
    assert "No evaluation report" in app.info[0].value

    click(app, "Next")
    assert app.selectbox(key="kind_B").value == "Real MovieLens user"  # survives step 3
    click(app, "Rank artwork")
    assert "ranked in" in app.success[0].value
    click(app, "Back")


def test_results_step_reads_the_report(root):
    pol = {
        "true_value": 0.1,
        "top1_agreement": 0.3,
        "snips": {"value": 0.1, "ci_bootstrap": [0.09, 0.11]},
        "vs_default": {
            "true_lift": 0.217,
            "snips": {"lift": {"value": 0.24}, "lift_ci_bootstrap": [0.21, 0.27]},
        },
    }
    names = ["default", "popularity", "baseline", "model", "oracle_best"]
    policies = {n: pol | {"true_value": 0.1 + i / 100} for i, n in enumerate(names)}
    report = {"impressions": 10, "users": 2, "top1_chance": 0.2, "policies": policies}
    (root.reports / "evaluation.json").write_text(json.dumps(report))
    app = click(click(run(), "Next"), "Next")
    assert [m.value for m in app.metric] == ["+21.7%", "+18.2%", "30%"]


def test_tmdb_attribution(root):
    art = pd.read_parquet(root.artworks).assign(source="tmdb")
    art.to_parquet(root.artworks, index=False)
    app = run()
    assert not app.exception and not app.warning
    assert any("not endorsed or certified by TMDB" in c.value for c in app.caption)


def test_missing_artifacts_give_a_message(root):
    (root.model_dir / "model.pt").unlink()
    app = run()
    assert not app.exception
    assert "Missing artifact" in app.error[0].value
