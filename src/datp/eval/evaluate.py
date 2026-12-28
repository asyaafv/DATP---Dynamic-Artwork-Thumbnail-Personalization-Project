"""Compare artwork policies off-policy and against the simulator's ground truth.

    python -m datp.eval.evaluate --root . --split test

Writes evaluation.json and evaluation.md (evaluation_val.* for the validation split).
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from datp.config import MAX_ARMS, Paths
from datp.eval import metrics, ope, policies
from datp.io import build_slates, load_logged, load_oracle

ESTIMATORS = ("snips", "ips", "dr")
REFERENCES = ("default", "random")


def load_scores(paths: Paths, split: str, n_arms: np.ndarray) -> dict[str, np.ndarray]:
    """{name: (N, K) scores}; scores_{split}.npy is "model", scores_{split}_{name}.npy is `name`."""
    found = {}
    prefix = f"scores_{split}"
    for path in sorted(paths.model_dir.glob(f"{prefix}*.npy")):
        suffix = path.stem[len(prefix) :]
        if suffix and not suffix.startswith("_"):
            continue
        scores = np.load(path)
        if scores.shape != (len(n_arms), MAX_ARMS):
            raise ValueError(f"{path} has shape {scores.shape}, expected {(len(n_arms), MAX_ARMS)}")
        if not np.array_equal(np.isfinite(scores), policies.valid_arms(n_arms)):
            raise ValueError(f"{path} must be finite on existing arms and NaN on missing ones")
        found[suffix[1:] or "model"] = scores
    return found


def evaluate(
    paths: Paths,
    split: str = "test",
    epsilon: float = 0.1,
    clip: float | None = None,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict:
    logged = load_logged(paths)
    in_split = (logged.impressions["split"] == split).to_numpy()
    p_click = load_oracle(paths)[in_split]
    train = logged.impressions[logged.impressions["split"] == "train"]
    imp = logged.impressions[in_split]
    user, movie, arm, n_arms = (
        imp[c].to_numpy() for c in ("user_idx", "movie_idx", "arm", "n_arms")
    )
    propensity, click = (imp[c].to_numpy(dtype=np.float64) for c in ("propensity", "click"))
    slates = build_slates(pd.read_parquet(paths.artworks), len(pd.read_parquet(paths.movies)))

    scores = load_scores(paths, split, n_arms)
    popularity = policies.popularity_scores(train, movie, slates)
    # DR needs an outcome model fitted on other data; both candidates only ever saw earlier splits.
    q_name, q = ("model", scores["model"]) if "model" in scores else ("popularity", popularity)

    table = {
        "random": policies.random_policy(n_arms),
        "default": policies.default_policy(n_arms),
        "logging": policies.logging_policy(n_arms),
        "popularity": policies.greedy_policy(popularity),
    }
    for name, s in scores.items():
        if name in table:
            raise ValueError(f"score file name {name!r} clashes with a baseline policy")
        table[name] = policies.greedy_policy(s)
        table[f"{name}_eps{epsilon:g}"] = policies.epsilon_greedy_policy(s, epsilon)
    table["oracle_best"] = policies.oracle_policy(p_click)

    terms: dict[str, ope.Terms] = {}
    for name, policy in table.items():
        args = (policy, arm, propensity, click)
        terms[f"{name}/snips"] = ope.snips_terms(*args, clip=clip)
        terms[f"{name}/ips"] = ope.ips_terms(*args, clip=clip)
        terms[f"{name}/dr"] = ope.dr_terms(*args, q, clip=clip)
    boot = ope.cluster_bootstrap(terms, user, n_boot, seed)

    truths = {name: ope.true_value(policy, p_click) for name, policy in table.items()}
    results = {}
    for name, policy in table.items():
        row = {
            "true_value": truths[name],
            "ndcg_at_1": metrics.ndcg_at_1(policy, p_click),
            "top1_agreement": metrics.top1_agreement(policy, p_click),
        }
        for est in ESTIMATORS:
            key = f"{name}/{est}"
            row[est] = ope.estimate(terms[key], clusters=user).to_dict()
            row[est]["ci_bootstrap"] = ope.percentile_ci(boot[key])
        for ref in REFERENCES:
            if ref == name:
                continue
            versus = {"true_lift": truths[name] / truths[ref] - 1}
            for est in ESTIMATORS:
                a, b = f"{name}/{est}", f"{ref}/{est}"
                paired = ope.compare(terms[a], terms[b], clusters=user)
                versus[est] = {k: v.to_dict() for k, v in paired.items()}
                with np.errstate(invalid="ignore", divide="ignore"):
                    versus[est]["lift_ci_bootstrap"] = ope.percentile_ci(boot[a] / boot[b] - 1)
            row[f"vs_{ref}"] = versus
        results[name] = row

    shown = np.arange(len(arm)), arm
    predictors = {"popularity": popularity, **scores, "oracle": p_click}
    report = {
        "split": split,
        "impressions": len(imp),
        "users": int(imp["user_idx"].nunique()),
        "logged_ctr": float(click.mean()),
        "weight_clip": clip,
        "epsilon": epsilon,
        "bootstrap_resamples": n_boot,
        "dr_outcome_model": q_name,
        "models_found": list(scores),
        "top1_chance": metrics.top1_chance(n_arms),
        "policies": results,
        "click_prediction": {
            name: metrics.click_metrics(click, s[shown]) for name, s in predictors.items()
        },
    }
    stem = "evaluation" if split == "test" else f"evaluation_{split}"
    paths.reports.mkdir(parents=True, exist_ok=True)
    (paths.reports / f"{stem}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (paths.reports / f"{stem}.md").write_text(to_markdown(report), encoding="utf-8")
    return report


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = [header, ["---"] * len(header), *rows]
    return ["| " + " | ".join(cells) + " |" for cells in lines] + [""]


def to_markdown(r: dict) -> str:
    def pct(x, signed=False):
        return f"{100 * x:+.1f}%" if signed else f"{100 * x:.2f}%"

    def with_ci(value, ci, signed=False):
        return f"{pct(value, signed)} [{pct(ci[0], signed)}, {pct(ci[1], signed)}]"

    lines = [
        f"# Policy evaluation ({r['split']} split)",
        "",
        f"{r['impressions']:,} simulated impressions of {r['users']:,} users, logged CTR "
        f"{pct(r['logged_ctr'])}. Clicks come from a simulator, so these numbers compare methods "
        "and say nothing about real viewers.",
        "",
        "Brackets are 95% intervals from resampling users. The true value is computed from the "
        f"simulator. DR outcome model: {r['dr_outcome_model']}. Weight clip: "
        f"{r['weight_clip'] or 'none'}.",
        "",
        "## Click-through rate",
        "",
    ]
    rows = [
        [name, pct(p["true_value"])]
        + [with_ci(p[e]["value"], p[e]["ci_bootstrap"]) for e in ESTIMATORS]
        + [f"{p['snips']['ess']:,.0f}", f"{p['snips']['max_weight']:.1f}"]
        for name, p in r["policies"].items()
    ]
    lines += _table(["policy", "true", "SNIPS", "IPS", "DR", "ESS", "max weight"], rows)
    for ref in REFERENCES:
        lines += [f"## Relative lift over {ref}", ""]
        rows = []
        for name, p in r["policies"].items():
            if name == ref:
                continue
            v = p[f"vs_{ref}"]
            cells = [
                with_ci(v[e]["lift"]["value"], v[e]["lift_ci_bootstrap"], True)
                if "lift" in v[e]
                else "n/a"
                for e in ESTIMATORS
            ]
            rows.append([name, pct(v["true_lift"], True), *cells])
        lines += _table(["policy", "true", "SNIPS", "IPS", "DR"], rows)
    lines += [
        "## Agreement with the oracle",
        "",
        "NDCG@1 is p(chosen) / p(best), so it is high whenever arms are similar. Top-1 agreement "
        f"is how often the best arm is played; chance level here is {pct(r['top1_chance'])}.",
        "",
    ]
    rows = [
        [name, f"{p['ndcg_at_1']:.4f}", pct(p["top1_agreement"])]
        for name, p in r["policies"].items()
    ]
    lines += _table(["policy", "NDCG@1", "top-1 agreement"], rows)
    lines += [
        "## Click prediction on logged impressions",
        "",
        "The oracle row uses the true probabilities, so it is the ceiling up to sampling noise.",
        "",
    ]
    rows = [
        [
            name,
            "n/a" if m["roc_auc"] is None else f"{m['roc_auc']:.4f}",
            f"{m['log_loss']:.4f}",
            f"{m['calibration_error']:.4f}",
        ]
        for name, m in r["click_prediction"].items()
    ]
    lines += _table(["scores", "ROC-AUC", "log loss", "calibration error"], rows)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--clip", type=float, default=None, help="cap on importance weights")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    report = evaluate(
        Paths(args.root), args.split, args.epsilon, args.clip, args.bootstrap, args.seed
    )
    print(to_markdown(report))


if __name__ == "__main__":
    main()
