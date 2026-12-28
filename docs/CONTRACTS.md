# Stage contracts

Stages communicate only through files. Locations are properties of `datp.config.Paths`;
loaders with validation are in `datp.io`; `datp.testing.make_tiny_dataset` writes a tiny
dataset obeying everything below.

| File | Producer | Contents |
|---|---|---|
| `movies.parquet` | data | `movie_idx` (1..M, row + 1; 0 is padding), `movie_id`, `tmdb_id`, `title`, `year`, `genres` (list of str) |
| `interactions.parquet` | data | `user_idx` (0-based), `movie_idx`, `rating`, `timestamp`; sorted by user, timestamp, movie |
| `artworks.parquet` | data | `art_idx` (0..A-1, row number), `movie_idx`, `arm` (0..k-1, contiguous), `path` (relative to `Paths.images`), `kind` (poster/backdrop), `source` (tmdb/synthetic), `vote_average`, `is_default` (true exactly for arm 0) |
| `art_emb.npy` | vision | (A, 512) float32, L2-normalised CLIP image embeddings |
| `art_themes.npy` | vision | (A, T) float32 zero-shot softmax over `config.THEMES`, rows sum to 1 |
| `prefix_tokens.npy` | vision (optional) | (A, 50, 768) float16 memmap-able hidden states entering the last 2 CLIP blocks |
| `impressions.parquet` | sim | `impression_id`, `user_idx`, `movie_idx`, `timestamp`, `arm`, `art_idx`, `propensity`, `click`, `n_arms`, `split`; sorted by timestamp |
| `history.npz` | sim | `hist_movie`, `hist_art`: (N, 20) int32 aligned with impressions, oldest to newest, left-padded with 0 / -1 |
| `oracle.npz` | sim | `p_click` (N, 5) float32 true click probability, NaN where no arm |

## Rules

- **The oracle is evaluation-only.** Nothing in `models/`, `training/` or `serving/` may read
  `oracle.npz`, `art_themes.npy` or theme names as model input.
- **No future leakage.** An impression's history holds only events strictly before it.
- **No user IDs in the model**; test-period users are mostly new, so users exist only via history.
- **Split** is global by time: last 20% test, preceding 10% val.
- **Policies are matrices**: (N, 5) float probabilities, rows sum to 1, 0 on missing arms.
- **Report measured numbers only.** Targets in the project brief are never written as results.
- Every CLI is `python -m datp.<pkg>.<module>` with `argparse` and a `--root` option.
- Reports are JSON in `Paths.reports`.
