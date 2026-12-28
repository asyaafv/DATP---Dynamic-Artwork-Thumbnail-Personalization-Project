import numpy as np
import pandas as pd
import pytest

from datp.config import HISTORY_LEN, THEME_NAMES, Paths
from datp.io import load_catalog, load_logged, load_oracle
from datp.sim import oracle
from datp.sim.simulate import assign_splits, history_rows, sample_rows, simulate
from datp.testing import make_tiny_dataset


def _add_ties(paths: Paths) -> None:
    """Coarsen timestamps so that many users have several events at the same time."""
    inter = pd.read_parquet(paths.interactions)
    inter["timestamp"] = inter["timestamp"] // 100_000 * 100_000
    inter.sort_values(["user_idx", "timestamp", "movie_idx"]).to_parquet(
        paths.interactions, index=False
    )


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    paths = make_tiny_dataset(tmp_path_factory.mktemp("sim"), n_users=300)
    _add_ties(paths)
    report = simulate(paths, seed=0)
    return paths, report, load_logged(paths), load_oracle(paths)


def test_history_rows_exclude_ties_and_other_users():
    user = np.array([0, 0, 0, 0, 1, 1])
    ts = np.array([1, 2, 2, 3, 3, 4])
    expected = [[-1, -1], [-1, 0], [-1, 0], [1, 2], [-1, -1], [-1, 4]]
    assert history_rows(user, ts, 2).tolist() == expected


def test_history_matches_brute_force(sim):
    paths, _, logged, _ = sim
    imp = logged.impressions
    slates = load_catalog(paths).slates
    assert imp.duplicated(["user_idx", "timestamp"]).any()  # ties are really exercised
    clicked = {}  # the history artwork of a (user, movie) must never change
    for i in np.random.default_rng(0).choice(len(imp), 1500, replace=False):
        row = imp.iloc[i]
        past = imp[(imp["user_idx"] == row.user_idx) & (imp["timestamp"] < row.timestamp)]
        past = past.sort_values(["timestamp", "movie_idx"])["movie_idx"].tolist()[-HISTORY_LEN:]
        assert logged.hist_movie[i].tolist() == [0] * (HISTORY_LEN - len(past)) + past
        for m, a in zip(logged.hist_movie[i], logged.hist_art[i], strict=True):
            if m == 0:
                assert a == -1
            else:
                assert a >= 0 and a in slates[m]
                assert clicked.setdefault((row.user_idx, m), a) == a


def test_logged_table_obeys_contract(sim):
    paths, _, logged, p = sim
    imp, slates = logged.impressions, load_catalog(paths).slates
    assert imp["timestamp"].is_monotonic_increasing
    assert np.array_equal(imp["impression_id"], np.arange(len(imp)))
    assert np.array_equal(imp["art_idx"], slates[imp["movie_idx"], imp["arm"]])
    assert np.array_equal(np.isfinite(p), slates[imp["movie_idx"]] >= 0)
    assert p.dtype == np.float32 and logged.hist_movie.dtype == np.int32


def test_split_fractions_and_ties():
    split = assign_splits(np.arange(1000))
    assert [(split == s).sum() for s in ("train", "val", "test")] == [700, 100, 200]
    groups = np.arange(1000) // 90
    tied = assign_splits(groups)
    assert all(len(set(tied[groups == g])) == 1 for g in range(12))


def test_propensities_match_observed_frequencies(sim):
    imp = sim[2].impressions
    for k, group in imp.groupby("n_arms"):
        for arm in range(k):
            prob = 0.7 if arm == 0 else 0.3 / (k - 1)
            shown = group["arm"] == arm
            assert np.allclose(group.loc[shown, "propensity"], prob)
            assert abs(shown.mean() - prob) < 4 * np.sqrt(prob * (1 - prob) / len(group))


def test_clicks_follow_oracle_and_intercept_is_calibrated(sim):
    _, report, logged, p = sim
    imp = logged.impressions
    shown = p[np.arange(len(p)), imp["arm"]]
    se = np.sqrt((shown * (1 - shown)).sum()) / len(p)
    assert abs(imp["click"].mean() - shown.mean()) < 4 * se
    assert oracle.random_ctr(p) == pytest.approx(0.10, abs=1e-5)
    ctr = report["true_ctr_test"]
    assert ctr["best_arm"] > max(ctr["random"], ctr["default"], ctr["logging"])


def test_deterministic_by_seed(tmp_path):
    paths = make_tiny_dataset(tmp_path)

    def run(seed):
        simulate(paths, seed=seed)
        return load_logged(paths), load_oracle(paths)

    (a, pa), (b, pb), (c, pc) = run(1), run(1), run(2)
    pd.testing.assert_frame_equal(a.impressions, b.impressions)
    assert np.array_equal(a.hist_art, b.hist_art) and np.array_equal(pa, pb, equal_nan=True)
    assert not np.array_equal(a.impressions["click"], c.impressions["click"])
    assert not np.array_equal(pa, pc, equal_nan=True)


def test_cap_keeps_whole_users(tmp_path):
    paths = make_tiny_dataset(tmp_path)
    full = pd.read_parquet(paths.interactions).groupby("user_idx").size()
    simulate(paths, max_impressions=500)
    kept = load_logged(paths).impressions.groupby("user_idx").size()
    assert kept.sum() <= 500 and (kept == full[kept.index]).all()


def test_sample_rows_is_proportional():
    weights = np.tile([1.0, 0.0, 3.0, np.nan], (40_000, 1))
    draws = np.bincount(sample_rows(weights, np.random.default_rng(0)), minlength=4) / 40_000
    assert draws[1] == draws[3] == 0
    assert draws[0] == pytest.approx(0.25, abs=0.01)


def test_theme_standardisation_balances_columns():
    rng = np.random.default_rng(0)
    raw = rng.dirichlet([5, 1, 1, 0.5, 0.5, 0.2, 0.2, 0.1], 5000)
    z = oracle.standardise_themes(raw)
    assert np.allclose(z.std(axis=0), 1, atol=0.1)
    assert np.allclose(oracle.standardise_themes(np.full((10, 8), 1 / 8)), 0)


def test_taste_has_genre_and_idiosyncratic_parts():
    genres = oracle.movie_genre_themes([["Action"], ["Romance"], ["no such genre"]])
    assert np.all(genres[[0, 3]] == 0)
    user = np.repeat(np.arange(2000), 5)
    movie = np.where(user % 2 == 0, 1, 2)
    tastes = oracle.user_tastes(user, genres[movie], np.random.default_rng(0))
    action = tastes[:, THEME_NAMES.index("action")]
    fans, others = action[::2], action[1::2]
    assert fans.mean() - others.mean() == pytest.approx(2 * np.sqrt(0.5), abs=0.1)
    assert fans.std() == pytest.approx(np.sqrt(0.5), abs=0.05)  # not revealed by genres
