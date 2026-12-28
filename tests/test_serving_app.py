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


def test_demo_renders_and_marks_placeholders(root):
    app = run()
    assert not app.exception and not app.error
    assert "Placeholder images" in app.warning[0].value
    assert not any("TMDB" in c.value for c in app.caption)
    assert len(app.metric) == 2

    app.sidebar.toggle[0].set_value(False).run()
    assert not app.exception
    app.sidebar.selectbox(key="kind_Viewer B").select("Real test user").run()
    assert not app.exception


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
