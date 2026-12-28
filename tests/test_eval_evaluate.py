import json

import numpy as np
import pandas as pd
import pytest

from datp.eval import metrics, policies
from datp.eval.evaluate import evaluate
from datp.io import load_logged, load_oracle
from datp.sim.simulate import simulate
from datp.testing import make_tiny_dataset

N_ARMS = np.array([3, 4, 5, 3])
SCORES = np.array(
    [
        [0.1, 0.3, 0.2, np.nan, np.nan],
        [0.4, 0.1, 0.1, 0.1, np.nan],
        [0.1, 0.1, 0.1, 0.1, 0.5],
        [0.2, 0.2, 0.1, np.nan, np.nan],
    ]
)


def test_policies_are_valid_distributions():
    missing = ~policies.valid_arms(N_ARMS)
    for policy in (
        policies.random_policy(N_ARMS),
        policies.default_policy(N_ARMS),
        policies.logging_policy(N_ARMS),
        policies.greedy_policy(SCORES),
        policies.epsilon_greedy_policy(SCORES, 0.2),
        policies.oracle_policy(SCORES),
    ):
        assert policy.shape == (4, 5)
        assert np.allclose(policy.sum(axis=1), 1)
        assert np.all(policy[missing] == 0) and np.all(policy >= 0)


def test_greedy_and_epsilon_values():
    assert policies.greedy_policy(SCORES)[0].tolist() == [0, 1, 0, 0, 0]
    assert policies.greedy_policy(SCORES)[3].tolist() == [0.5, 0.5, 0, 0, 0]
    mixed = policies.epsilon_greedy_policy(SCORES, 0.3)[0]
    assert np.allclose(mixed, [0.1, 0.8, 0.1, 0, 0])


def test_popularity_uses_smoothed_train_ctr():
    slates = np.array([[-1] * 5, [0, 1, 2, -1, -1], [3, 4, 5, -1, -1]])
    train = pd.DataFrame(
        {"movie_idx": 1, "art_idx": [0] * 100 + [1] * 100, "click": [0] * 100 + [1] * 50 + [0] * 50}
    )
    scores = policies.popularity_scores(train, np.array([1, 2]), slates)
    assert scores[0, 1] == pytest.approx((50 + 20 * 0.25) / 120)
    assert scores[0, 2] == pytest.approx(0.25)  # never shown: its movie's CTR
    assert np.allclose(scores[1, :3], 0.25)  # unseen movie: global CTR, all tied
    assert np.isnan(scores[:, 3:]).all()
    policy = policies.popularity_policy(train, np.array([1, 2]), slates)
    assert policy[0, 1] == 1 and np.allclose(policy[1, :3], 1 / 3)


def test_ranking_metrics():
    best = policies.oracle_policy(SCORES[:3])
    assert metrics.ndcg_at_1(best, SCORES[:3]) == metrics.top1_agreement(best, SCORES[:3]) == 1
    default = policies.default_policy(N_ARMS[:3])
    assert metrics.top1_agreement(default, SCORES[:3]) == pytest.approx(1 / 3)
    assert metrics.ndcg_at_1(default, SCORES[:3]) == pytest.approx((1 / 3 + 1 + 1 / 5) / 3)
    uniform = policies.random_policy(N_ARMS[:3])
    chance = metrics.top1_chance(N_ARMS[:3])
    assert metrics.top1_agreement(uniform, SCORES[:3]) == pytest.approx(chance)


def test_click_metrics():
    rng = np.random.default_rng(0)
    p = rng.beta(2, 18, 100_000)
    click = (rng.random(len(p)) < p).astype(int)
    good, inflated = metrics.click_metrics(click, p), metrics.click_metrics(click, 2 * p)
    assert good["calibration_error"] < 0.01 < 0.08 < inflated["calibration_error"]
    assert good["roc_auc"] == pytest.approx(inflated["roc_auc"])
    assert good["log_loss"] < inflated["log_loss"]
    assert metrics.click_metrics(np.zeros(5), np.full(5, 0.1))["roc_auc"] is None


@pytest.fixture
def paths(tmp_path):
    paths = make_tiny_dataset(tmp_path, n_users=200)
    simulate(paths)
    return paths


def test_evaluate_without_scores(paths):
    report = evaluate(paths, n_boot=50)
    assert set(report["policies"]) == {"random", "default", "logging", "popularity", "oracle_best"}
    assert report["dr_outcome_model"] == "popularity"
    # The logging policy has weight 1 everywhere, so SNIPS is the logged CTR.
    assert report["policies"]["logging"]["snips"]["value"] == pytest.approx(report["logged_ctr"])
    assert json.loads((paths.reports / "evaluation.json").read_text()) == report
    assert "| oracle_best |" in (paths.reports / "evaluation.md").read_text()


def test_evaluate_with_scores(paths):
    in_test = (load_logged(paths).impressions["split"] == "test").to_numpy()
    p = load_oracle(paths)[in_test]
    np.save(paths.model_dir / "scores_test.npy", p)
    np.save(paths.model_dir / "scores_test_flat.npy", np.where(np.isnan(p), np.nan, 0.1))
    report = evaluate(paths, n_boot=50)
    table = report["policies"]
    assert set(report["models_found"]) == {"model", "flat"}
    assert report["dr_outcome_model"] == "model"
    assert table["model"]["true_value"] == table["oracle_best"]["true_value"]
    assert table["flat"]["true_value"] == pytest.approx(table["random"]["true_value"])
    assert table["model_eps0.1"]["true_value"] < table["model"]["true_value"]
    assert table["model"]["vs_default"]["true_lift"] > 0

    np.save(paths.model_dir / "scores_test.npy", p[:-1])
    with pytest.raises(ValueError, match="shape"):
        evaluate(paths, n_boot=5)
