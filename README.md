# Dynamic Artwork & Thumbnail Personalization

Which of a movie's posters should *this* viewer see? This project chooses artwork per viewer with a
multimodal contextual bandit: CLIP image embeddings, a Transformer over watch history, and
off-policy evaluation. It is inspired by the Netflix TechBlog's work on artwork personalization.

> **The clicks are simulated.** MovieLens records what people rated, not which artwork they saw. Watch
> histories and artwork are real; clicks come from a documented simulator. The results compare
> methods. They do not predict the behaviour of real viewers.

## Results

Held-out test period: 512,396 impressions, 4,013 users, 91% of whom never appear in training.

| Policy | True CTR | Lift over default | SNIPS estimate of lift (95% CI) |
|---|---|---|---|
| Default poster | 10.33% | | |
| Random artwork | 10.48% | +1.5% | +1.9% [+0.5%, +3.3%] |
| Most popular artwork per movie | 11.51% | +11.5% | +13.7% [+11.1%, +16.7%] |
| Baseline: genre history x CLIP | 12.34% | +19.5% | +21.9% [+18.8%, +25.2%] |
| **Multimodal bandit** | **12.56%** | **+21.7%** | **+24.2% [+20.9%, +27.5%]** |
| Perfect choice (ceiling) | 16.43% | +59.1% | +59.8% [+56.3%, +63.5%] |

"True" values are read from the simulator. SNIPS sees only the logs, as a production system would.
Intervals resample whole users, because impressions of one user are correlated.

- **Personalization beats popularity** by 9.2% relative CTR.
- **The gain over the simple baseline is small but repeatable:** 12.56-12.60% over three seeds, against
  12.26-12.34%.
- **More elaborate training did not help.** On validation, plain log loss beat fine-tuning the last two
  CLIP blocks, IPS weighting and a doubly robust loss. Test CTRs were 12.54%, 12.37% and 12.26%.
- **Click prediction is hard here:** ROC-AUC is 0.591, and a perfect model reaches only 0.698.
- The best artwork is chosen 34.1% of the time (chance is 20.0%).

The model was selected on validation data using logged clicks only. Full tables:
[docs/results/evaluation.md](docs/results/evaluation.md).

### Systems

Ryzen 7 9800X3D and Radeon RX 9070 XT (PyTorch 2.9.1, ROCm), otherwise idle machine.

| CLIP ViT-B/32 throughput, images/s | FP32 | FP16 autocast | Speedup |
|---|---|---|---|
| Model only | 1,051 | 4,138 | 3.9x |
| Including image loading | 787 | 1,356 | 1.7x |

| Ranking latency (CPU, 1 thread, 1 request at a time) | p50 | p95 | p99 |
|---|---|---|---|
| HTTP, 1 movie | 4.6 ms | 10.1 ms | 24.7 ms |
| HTTP, 40 movies | 8.5 ms | 12.0 ms | 18.5 ms |
| In process, 40 movies | 4.6 ms | 6.2 ms | 7.4 ms |

These use greedy selection. Thompson sampling takes about 240 ms for 40 movies, so it is not suited to
live requests here. `torch.compile` could not be measured: it needs `triton`, which was not available
in this environment.

## How it works

```
OFFLINE  MovieLens 25M + TMDB artwork -> CLIP (FP16) -> simulated logs -> training -> artwork vectors
ONLINE   watch history -> user Transformer -> policy head x precomputed artwork vectors -> choice
```

1. **Data:** the 3,000 most-rated movies (2,993 with enough artwork), 14,954 posters and backdrops,
   20,000 users and 2.56M interactions.
2. **Simulator:** click probability depends on how well an artwork's visual themes match a hidden user
   taste. Half of that taste follows from genres; the rest shows only in past artwork choices. The
   logging policy shows the default 70% of the time and records propensities.
3. **Model:** the last 20 movies, with the artwork clicked for each, go through a 2-layer causal
   Transformer. An MLP scores the user vector, the artwork vector and their product.
4. **Evaluation:** IPS, SNIPS and doubly robust estimators, checked against the simulator's truth.
5. **Serving:** FastAPI runs only the user tower and the head. The vision model is never loaded online,
   and a test checks that online scores equal offline scores.

Stages exchange files described in [docs/CONTRACTS.md](docs/CONTRACTS.md). To read the code, start
with [`models/bandit.py`](src/datp/models/bandit.py), [`eval/ope.py`](src/datp/eval/ope.py) and
[`sim/oracle.py`](src/datp/sim/oracle.py).

## Run it

Install [PyTorch](https://pytorch.org/get-started/locally/) for your hardware first, then:

```bash
pip install -e ".[serve,dev]"
pytest                      # offline, no GPU needed

cp .env.example .env        # add a free TMDB key
python -m datp.data.build --root . --artwork tmdb      # or: --artwork synthetic (no key needed)
python -m datp.vision.encode --root . --prefix-tokens
python -m datp.sim.simulate --root . --seed 0
python -m datp.training.train --root . --loss bce --epochs 3 --amp bf16
python -m datp.eval.evaluate --root . --split test

python -m datp.serving.api --root .        # POST /rank
streamlit run app/streamlit_app.py         # guided demo in four steps
```

On Windows, keep the virtual environment at a short path: the ROCm libraries exceed the path limit in
deeply nested folders. The API's Docker image is built and
smoke-tested on every push to `main`; the commands are at the top of the `Dockerfile`.

## Limitations

- Every uplift depends on hand-set simulator effect sizes. They were fixed before any model was
  evaluated and were not tuned to improve results.
- The simulator scores artwork with CLIP themes and the model sees CLIP embeddings. That alignment
  favours the model.
- User taste does not change over time, and MovieLens timestamps are rating times, not viewing times.
- Reported intervals treat the trained model as fixed; the seed ranges above are separate.
- Latency was measured without concurrent load.

## Credits

This product uses the TMDB API but is not endorsed or certified by TMDB. Ratings come from
[MovieLens 25M](https://grouplens.org/datasets/movielens/25m/) (GroupLens, University of Minnesota).
Neither the images nor the ratings are redistributed here.
