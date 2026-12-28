from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from datp.config import MAX_ARMS, MIN_ARMS, THEME_NAMES
from datp.data import synthetic_art as art


@pytest.mark.parametrize("theme", THEME_NAMES)
@pytest.mark.parametrize("kind", ["poster", "backdrop"])
def test_every_theme_draws_and_varies(theme, kind):
    a, b, a2 = (
        np.asarray(art.draw_theme(theme, kind, np.random.default_rng(s), "A Title"), dtype=int)
        for s in (1, 2, 1)
    )
    assert a.shape == (*art.SIZES[kind][::-1], 3)
    assert np.array_equal(a, a2)
    assert np.abs(a - b).mean() > 5


def test_plan_has_variety_and_a_neutral_default():
    rng = np.random.default_rng(0)
    plans = [art.plan_themes(["Horror"], rng) for _ in range(3000)]
    assert {len(p) for p in plans} == set(range(MIN_ARMS, MAX_ARMS + 1))
    assert all(len(set(p)) == len(p) for p in plans)
    with_dark = [p for p in plans if "dark" in p]
    assert len(with_dark) > 0.6 * len(plans)  # genre has influence ...
    expected = np.mean([1 / len(p) for p in with_dark])  # ... but no arm is favoured
    assert np.mean([p[0] == "dark" for p in with_dark]) == pytest.approx(expected, abs=0.04)


def test_make_artwork_is_labelled_and_deterministic(tmp_path, caplog):
    movies = pd.DataFrame(
        {"movie_id": [7, 9], "title": ["Seven", "Nine"], "genres": [["Drama"], []]}
    )
    rows = art.make_artwork(movies, tmp_path, seed=1)
    assert "PLACEHOLDER" in caplog.text
    assert set(rows["source"]) == {"synthetic"}
    for _, g in rows.groupby("movie_id"):
        assert g["arm"].tolist() == list(range(len(g))) and g["kind"].iloc[0] == "poster"
        assert set(g["kind"]) == {"poster", "backdrop"}
        ims = [np.asarray(Image.open(tmp_path / p).resize((32, 32)), dtype=int) for p in g["path"]]
        assert min(np.abs(a - b).mean() for a, b in combinations(ims, 2)) > 10
    first = (tmp_path / rows["path"][0]).read_bytes()
    assert art.COMMENT in first
    art.make_artwork(movies.iloc[:1], tmp_path, seed=1)
    assert (tmp_path / rows["path"][0]).read_bytes() == first
