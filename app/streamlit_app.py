"""Guided demo: the same movies, two viewers, different artwork.

Run from the repository root: streamlit run app/streamlit_app.py
Set DATP_ROOT if the data and the model live elsewhere.
"""

from __future__ import annotations

import base64
import io
import json
import os
import time
from html import escape

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from datp.config import HISTORY_LEN, Paths
from datp.io import load_logged
from datp.serving.ranker import ArtworkRanker

# Genre fan -> (genres that must appear, genres that must not)
FANS = {
    "Sci-Fi / Action fan": ({"Sci-Fi", "Action"}, {"Romance", "Children"}),
    "Character-drama fan": ({"Drama"}, {"Action", "Sci-Fi", "Horror", "Animation", "Thriller"}),
    "Romance fan": ({"Romance"}, {"Action", "Sci-Fi", "Horror"}),
    "Animation fan": ({"Animation"}, {"Horror"}),
    "Horror fan": ({"Horror"}, {"Comedy", "Romance"}),
    "Comedy fan": ({"Comedy"}, {"Horror", "Drama"}),
}
TEST_USER = "Real MovieLens user"
STEPS = ["1. Two homepages", "2. One decision", "3. Does it work?", "4. Serving it"]
TAGS = ("A", "B")
ROW_SIZE = 6
TMDB_NOTICE = "This product uses the TMDB API but is not endorsed or certified by TMDB."
COLORS = {"A": "#3987e5", "B": "#d95926"}  # validated for colour-vision deficiency
MUTED = "#7d8390"

# Translucent greys, so the page also works in Streamlit's light theme.
CSS = """<style>
.grid {display:grid; gap:14px 12px; align-items:start; overflow-x:auto; padding:4px 2px 8px}
.who {align-self:center; font-weight:600; line-height:1.3}
.who small {display:block; font-weight:400; opacity:.7; font-size:.8rem}
.dot {display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:6px}
.tile {position:relative; aspect-ratio:4/5; border-radius:8px; overflow:hidden;
  background:rgba(128,128,128,.18)}
.tile img {position:absolute; inset:0; width:100%; height:100%; object-fit:contain}
.tile img.back {object-fit:cover; filter:blur(18px) brightness(.5); transform:scale(1.2)}
.cap {font-size:.8rem; line-height:1.3; opacity:.8}
.ctr {display:grid; grid-template-columns:16px 1fr 46px; gap:6px; align-items:center;
  font-size:.85rem; margin-top:6px; font-variant-numeric:tabular-nums}
.bar {height:8px; border-radius:0 4px 4px 0}
.pick {font-size:.78rem; font-weight:600; margin-top:6px; height:1.5em; line-height:1.5}
</style>"""

paths = Paths(os.environ.get("DATP_ROOT", "."))
st.set_page_config(page_title="Artwork personalization", layout="wide")


@st.cache_resource(show_spinner="Loading model and artwork features...")
def load_ranker(root: str) -> ArtworkRanker:
    return ArtworkRanker.load(root)


@st.cache_data
def load_popularity(root: str) -> pd.Series:
    """Ratings per movie_idx, used only to put well-known movies on screen."""
    return pd.read_parquet(Paths(root).interactions, columns=["movie_idx"])[
        "movie_idx"
    ].value_counts()


@st.cache_data(show_spinner="Loading viewers...")
def load_test_users(root: str) -> dict[int, tuple[list[int], list[int]]]:
    """Latest logged history (movie_idx, art_idx) of up to 200 test users with a full history."""
    test = load_logged(Paths(root)).subset("test")
    last = test.impressions.drop_duplicates("user_idx", keep="last")
    full = [i for i in last.index if (test.hist_movie[i] > 0).all()][:200]
    return {
        int(last.at[i, "user_idx"]): (test.hist_movie[i].tolist(), test.hist_art[i].tolist())
        for i in full
    }


@st.cache_data
def load_report(root: str, name: str) -> dict | None:
    path = Paths(root).reports / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@st.cache_data(max_entries=2000)
def thumbnail(path: str) -> str:
    """Small JPEG as a data URI, for the HTML grids."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((360, 400))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def tile(path: str, alt_text: str, ring: str = "") -> str:
    """Whole image on a blurred copy of itself, so posters and backdrops share one shape."""
    src = thumbnail(str(paths.images / path))
    style = f' style="box-shadow:0 0 0 3px {ring}"' if ring else ""
    return (
        f'<div class="tile"{style}><img class="back" src="{src}" alt="">'
        f'<img src="{src}" alt="{escape(alt_text, quote=True)}"></div>'
    )


def dot(tag: str) -> str:
    return f'<span class="dot" style="background:{COLORS[tag]}"></span>'


def fan_history(ranker: ArtworkRanker, popularity: pd.Series, fan: str) -> list:
    """The most rated movies matching the fan's genres, each with its default artwork."""
    want, avoid = FANS[fan]
    movies = ranker.movies
    genres = movies["genres"].map(set)
    ok = genres.map(lambda g: want <= g and not avoid & g)
    if ok.sum() < 5:  # small catalogue: accept any overlap
        ok = genres.map(lambda g: bool(want & g))
    rated = movies["movie_idx"].map(popularity).fillna(0)
    top = movies[ok].assign(rated=rated[ok]).nlargest(HISTORY_LEN, "rated")
    return [(m, None) for m in top["movie_id"].tolist()[::-1]]


def pick_viewer(tag: str, default: int, ranker: ArtworkRanker, popularity) -> tuple[str, list]:
    options = [*FANS, TEST_USER]
    kind = st.selectbox(f"Viewer {tag}", options, index=default, key=f"kind_{tag}")
    if kind == TEST_USER:
        users = load_test_users(str(paths.root))
        if users:
            user = st.selectbox(f"Viewer {tag}: user number", list(users), key=f"user_{tag}")
            ids = ranker.movies["movie_id"].to_numpy()
            movie, art = users[user]
            history = list(zip(ids[np.array(movie) - 1].tolist(), art, strict=True))
            return f"MovieLens user {user}", history
        st.warning("No test user has a full history; using a genre fan instead.")
        kind = next(iter(FANS))
    return kind, fan_history(ranker, popularity, kind)


def rank_disagreements(ctr_a: np.ndarray, ctr_b: np.ndarray) -> np.ndarray:
    """Predicted CTR lost if both viewers were shown each other's artwork; 0 if they agree."""
    rows = np.arange(len(ctr_a))
    a, b = np.nanargmax(ctr_a, 1), np.nanargmax(ctr_b, 1)
    return (ctr_a[rows, a] - ctr_a[rows, b]) + (ctr_b[rows, b] - ctr_b[rows, a])


def bars(df: pd.DataFrame, x: str, y: str, color, height: int) -> alt.LayerChart:
    """Horizontal bars with the value written at the end of each bar."""
    base = alt.Chart(df).encode(
        x=alt.X(
            f"{x}:Q",
            axis=alt.Axis(format="%", grid=False, tickCount=4),
            scale=alt.Scale(domain=[0, 1.2 * df[x].max()]),  # room for the labels
        ),
        y=alt.Y(f"{y}:N", sort=None, title=None, axis=alt.Axis(labelLimit=260, ticks=False)),
        tooltip=[alt.Tooltip(f"{y}:N"), alt.Tooltip(f"{x}:Q", format=".2%")],
    )
    bar = base.mark_bar(cornerRadiusEnd=4, size=16).encode(color=color)
    text = base.mark_text(align="left", dx=6, color=ink).encode(
        text=alt.Text(f"{x}:Q", format=".1%")
    )
    return (bar + text).properties(height=height)


def slate(movie_idx: int) -> pd.DataFrame:
    """The artworks of one movie, default first."""
    return ranker.artworks[ranker.artworks["movie_idx"] == movie_idx].sort_values("arm")


def go(step: str) -> None:
    st.session_state["step"] = step


# --- Step 1 -------------------------------------------------------------------------------------


def show_homepages() -> None:
    st.header("Same movies, different artwork")
    st.write(
        "Each column is one movie. The top row is what everybody would see without "
        "personalization. The rows below show what the model picks for each viewer."
    )
    fresh = catalogue[~catalogue["movie_id"].isin(seen)]
    differ = fresh[fresh["gap"] > 0]
    if differ.empty:
        st.info("These two viewers get the same artwork for every movie. Try other viewers.")
        return
    row = differ.nlargest(ROW_SIZE, "rated")
    cells = ["<div></div>"]
    cells += [f'<div class="cap"><b>{escape(labels[m])}</b></div>' for m in row["movie_idx"]]
    default = '<div class="who">Everyone<small>default artwork</small></div>'
    cells += [default, *(tile(slate(m)["path"].iloc[0], labels[m]) for m in row["movie_idx"])]
    for tag, name, c in zip(TAGS, names, ctr, strict=True):
        cells.append(f'<div class="who">{dot(tag)}Viewer {tag}<small>{escape(name)}</small></div>')
        for m in row["movie_idx"]:
            best = int(np.nanargmax(c[m - 1]))
            cells.append(tile(slate(m)["path"].iloc[best], f"{labels[m]}, for viewer {tag}"))
    columns = f"grid-template-columns:130px repeat({len(row)}, minmax(110px, 1fr))"
    st.html(f'{CSS}<div class="grid" style="{columns}">{"".join(cells)}</div>')
    st.caption(
        f"These are the best-known movies where the two picks differ. Across all {len(fresh):,} "
        f"movies neither viewer has watched, the picks differ for {len(differ) / len(fresh):.0%}."
    )


# --- Step 2 -------------------------------------------------------------------------------------


def show_decision() -> None:
    st.header("How one artwork gets picked")
    fresh = catalogue[~catalogue["movie_id"].isin(seen)]
    left, right = st.columns([2, 1], vertical_alignment="bottom")
    only_differ = right.toggle("Only movies where the picks differ", value=True, key="differ")
    if only_differ:
        fresh = fresh[fresh["gap"] > 0]
    if fresh.empty:
        st.info("These two viewers get the same artwork for every movie. Try other viewers.")
        return
    options = fresh.sort_values("rated", ascending=False)["movie_idx"].tolist()
    if st.session_state.get("movie") not in options:
        st.session_state["movie"] = options[0]
    movie = left.selectbox("Movie (type to search)", options, format_func=labels.get, key="movie")

    st.subheader("What the model knows: the last movies each viewer watched")
    for col, tag, name, history in zip(
        st.columns(2, gap="large"), TAGS, names, histories, strict=True
    ):
        recent = history[::-1][:8]
        cells = []
        for m, art in recent:
            i = ranker.movie_idx([m])[0]
            path = slate(i)["path"].iloc[0] if art is None else ranker.artworks["path"].iloc[art]
            cells.append(tile(path, labels[i]))
        with col:
            st.html(
                f'{CSS}<div class="who">{dot(tag)}Viewer {tag}: {escape(name)}</div>'
                '<div class="grid" style="grid-template-columns:repeat(8, minmax(38px, 1fr));'
                f'gap:6px">{"".join(cells)}</div>'
            )
    st.caption(f"Newest first. The model reads up to {HISTORY_LEN} movies; eight are shown.")

    variants = slate(movie)
    st.subheader(f"What it can choose from: {len(variants)} artworks, scored for each viewer")
    scores = [c[movie - 1][: len(variants)] for c in ctr]
    best = [int(np.argmax(p)) for p in scores]
    top = max(float(p.max()) for p in scores)
    cells = []
    for arm, path in enumerate(variants["path"]):
        tags = [t for t, b in zip(TAGS, best, strict=True) if b == arm]
        name = f"Artwork {arm + 1}" + (" (default)" if arm == 0 else "")
        rows = "".join(
            f'<div class="ctr"><span>{t}</span><div class="bar" style="width:{p[arm] / top:.1%};'
            f'background:{COLORS[t]}"></div><span>{p[arm]:.1%}</span></div>'
            for t, p in zip(TAGS, scores, strict=True)
        )
        picked = " ".join(f"{dot(t)}Picked for {t}" for t in tags)
        ring = COLORS[tags[0]] if len(tags) == 1 else "currentColor" if tags else ""
        cells.append(
            f"<div>{tile(path, name, ring)}<div class='pick'>{picked}</div>"
            f'<div class="cap">{name}</div>{rows}</div>'
        )
    columns = f"grid-template-columns:repeat({len(variants)}, minmax(130px, 1fr))"
    st.html(f'{CSS}<div class="grid" style="{columns}">{"".join(cells)}</div>')
    st.caption("Bars show the predicted chance of a click. The highest bar for each viewer wins.")

    with st.expander("Which watched movies got the most attention?"):
        st.caption("This shows where the user Transformer looks. It does not prove cause.")
        titles = ranker.movies.set_index("movie_id")["title"]
        for col, tag, name, history in zip(
            st.columns(2, gap="large"), TAGS, names, histories, strict=True
        ):
            att = ranker.attention(history)[::-1]
            df = pd.DataFrame(
                [(f"{i}. {titles[m]}", w) for i, (m, w) in enumerate(att, 1)],
                columns=["Watched", "Attention"],
            )
            col.markdown(f"**Viewer {tag}: {name}**")
            chart = bars(df, "Attention", "Watched", alt.value(COLORS[tag]), 24 * len(df) + 40)
            col.altair_chart(chart)
    with st.expander("Scores as a table"):
        table = pd.DataFrame({f"Viewer {t}": p for t, p in zip(TAGS, scores, strict=True)})
        table.index = [f"Artwork {i + 1}" for i in range(len(table))]
        st.dataframe(table.style.format("{:.2%}"))


# --- Step 3 -------------------------------------------------------------------------------------

POLICIES = {
    "default": "Default artwork",
    "popularity": "Most popular per movie",
    "baseline": "Simple baseline (genres x CLIP)",
    "model": "This model",
    "oracle_best": "Perfect choice (ceiling)",
}
VARIANTS = {
    "model": "Log loss, frozen CLIP (chosen)",
    "finetune": "Fine-tuned CLIP",
    "ips": "IPS-weighted loss",
    "dr": "Doubly robust loss",
}


def show_results() -> None:
    st.header("Does personalizing the artwork help?")
    report = load_report(str(paths.root), "evaluation.json")
    if report is None or not set(POLICIES) <= set(report["policies"]):
        st.info("No evaluation report found. Run `python -m datp.eval.evaluate` to create it.")
        return
    pol = report["policies"]
    true = {k: v["true_value"] for k, v in pol.items()}
    model = pol["model"]
    st.write(
        f"Tested on {report['impressions']:,} later impressions from {report['users']:,} users. "
        "Clicks are simulated, so this compares methods. It does not predict real viewers."
    )
    snips = model["vs_default"]["snips"]
    lo, hi = snips["lift_ci_bootstrap"]
    a, b, c = st.columns(3)
    a.metric("Click rate vs default artwork", f"{model['vs_default']['true_lift']:+.1%}")
    b.metric("Click rate vs most popular", f"{true['model'] / true['popularity'] - 1:+.1%}")
    c.metric(
        "Best artwork chosen",
        f"{model['top1_agreement']:.0%}",
        f"chance is {report['top1_chance']:.0%}",
        delta_color="off",
        delta_arrow="off",
    )

    st.subheader("Click rate of each way of choosing artwork")
    df = pd.DataFrame(
        [(name, true[k], k == "model") for k, name in POLICIES.items()],
        columns=["Policy", "Click rate", "ours"],
    )
    color = alt.condition("datum.ours", alt.value(COLORS["A"]), alt.value(MUTED))
    st.altair_chart(bars(df, "Click rate", "Policy", color, 220))
    st.caption(
        "True rates, read from the simulator. The model recovers "
        f"{(true['model'] - true['default']) / (true['oracle_best'] - true['default']):.0%} "
        "of the gap between the default and a perfect choice. The simple baseline recovers "
        f"{(true['baseline'] - true['default']) / (true['oracle_best'] - true['default']):.0%}."
    )

    st.subheader("Could you know this from logs alone?")
    st.write(
        "A real service has no simulator to ask. Off-policy evaluation (SNIPS) estimates the "
        "click rate from logged data. Here the estimates can be checked against the truth."
    )
    est = pd.DataFrame(
        [
            (name, pol[k]["snips"]["value"], *pol[k]["snips"]["ci_bootstrap"], true[k])
            for k, name in POLICIES.items()
        ],
        columns=["Policy", "SNIPS estimate", "low", "high", "True rate"],
    )
    y = alt.Y("Policy:N", sort=None, title=None, axis=alt.Axis(labelLimit=260, ticks=False))
    base = alt.Chart(est).encode(
        y=y,
        tooltip=["Policy", *(alt.Tooltip(c, format=".2%") for c in est.columns[1:])],
    )
    axis = alt.Axis(format=".0%", tickCount=5, title="Click rate", gridOpacity=0.3)
    x_scale = alt.Scale(zero=False, padding=20)
    st.altair_chart(
        (
            base.mark_rule(strokeWidth=2, color=COLORS["A"]).encode(
                x=alt.X("low:Q", scale=x_scale, axis=axis), x2="high:Q"
            )
            + base.mark_point(size=90, filled=True, opacity=1, color=COLORS["A"]).encode(
                x="SNIPS estimate:Q"
            )
            + base.mark_tick(thickness=3, size=22, color=ink).encode(x="True rate:Q")
        ).properties(height=220)
    )
    st.caption(
        "Dot and line: SNIPS estimate with its 95% interval. Upright tick: true rate. "
        f"Estimated lift of the model over the default: {snips['lift']['value']:+.1%} "
        f"[{lo:+.1%}, {hi:+.1%}]. The axis does not start at zero."
    )

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("What did not help")
        tried = [(n, f"{true[k]:.2%}") for k, n in VARIANTS.items() if k in pol]
        table = pd.DataFrame(tried, columns=["Training choice", "Click rate"])
        st.table(table.set_index("Training choice"))
        st.caption("The model was selected on validation data, using logged clicks only.")
    with right:
        st.subheader("What to be skeptical about")
        st.markdown(
            "- The size of every lift depends on hand-set simulator effects.\n"
            "- The simulator and the model both use CLIP, which favours the model.\n"
            "- Simulated tastes never change over time.\n"
            "- The next real test would be an online A/B test."
        )


# --- Step 4 -------------------------------------------------------------------------------------


def show_serving() -> None:
    st.header("Fast enough for a live page")
    st.write("All image work happens ahead of time, so a request only runs a small model.")
    left, right = st.columns(2, gap="large")
    with left.container(border=True):
        st.markdown("**Ahead of time, on a GPU**")
        st.markdown(
            f"1. CLIP turns {ranker.n_artworks:,} artworks into vectors.\n"
            "2. The bandit trains on logged clicks.\n"
            "3. Final artwork vectors are saved to disk."
        )
    with right.container(border=True):
        st.markdown("**On each request, on a CPU**")
        st.markdown(
            "1. A Transformer turns the watch history into one vector.\n"
            "2. A small network scores it against each saved artwork vector.\n"
            "3. The best artwork is returned for each movie."
        )

    st.subheader("Try a request")
    fresh = catalogue[~catalogue["movie_id"].isin(seen)].nlargest(40, "rated")
    tag = st.radio("Viewer", TAGS, format_func=lambda t: f"Viewer {t}", horizontal=True)
    history, page = histories[TAGS.index(tag)], fresh["movie_id"].tolist()
    if st.button(f"Rank artwork for {len(page)} movies", icon=":material/bolt:"):
        for _ in range(5):  # warm-up
            ranker.rank(history, page)
        times = []
        for _ in range(30):
            start = time.perf_counter()
            choices = ranker.rank(history, page)
            times.append(1000 * (time.perf_counter() - start))
        st.success(
            f"{len(page)} movies ranked in {np.median(times):.1f} ms "
            "(median of 30 runs on this machine, no network)."
        )
        req, res = st.columns(2, gap="large")
        req.markdown("**POST /rank** (shortened)")
        req.json(
            {
                "history": [
                    {"movie_id": m} | ({} if a is None else {"art_idx": a}) for m, a in history[-2:]
                ],
                "movie_ids": page[:3],
                "mode": "greedy",
            }
        )
        res.markdown("**Response** (first movie)")
        first = choices[0]
        res.json(
            {
                "movie_id": first.movie_id,
                "art_idx": int(first.art_idx[first.arm]),
                "arm": first.arm,
                "propensity": first.propensity,
                "variants": [
                    {"art_idx": int(a), "arm": i, "predicted_ctr": round(float(p), 4)}
                    for i, (a, p) in enumerate(zip(first.art_idx, first.ctr, strict=True))
                ],
            },
            expanded=2,
        )

    report = load_report(str(paths.root), "serving_benchmark.json")
    http = ((report or {}).get("devices", {}).get("cpu") or {}).get("http")
    if http:
        st.subheader("Measured over HTTP")
        shown = {
            "Best guess, 1 movie": http["greedy"]["single_movie"],
            "Best guess, 40 movies": http["greedy"]["page_40_movies"],
            "Thompson sampling, 40 movies": http["thompson"]["page_40_movies"],
        }
        table = pd.DataFrame(
            {n: [f"{v[f'p{q}_ms']:.1f} ms" for q in (50, 95, 99)] for n, v in shown.items()},
            index=["p50", "p95", "p99"],
        ).T
        st.table(table)
        st.caption(
            f"{report['hardware']['cpu']}, {report['torch_threads']} thread, "
            f"{report['concurrency']} request at a time. Not tested under concurrent load. "
            "Thompson sampling explores uncertain artwork, but is too slow here for live pages."
        )


# --- Page ---------------------------------------------------------------------------------------

ink = "#f0f1f3" if st.context.theme.type == "dark" else "#191919"

# Streamlit forgets the value of a widget that is not on screen; writing it back keeps it.
for key in [k for k in st.session_state if k.startswith(("kind_", "user_", "movie", "differ"))]:
    st.session_state[key] = st.session_state[key]

st.title("Which artwork should this viewer see?")
st.write(
    "A recommender picks the movie. This model picks the picture, based on what the viewer has "
    "watched. It was trained on real watch histories and artwork, but **the clicks are simulated**."
)

try:
    ranker = load_ranker(str(paths.root))
except FileNotFoundError as e:
    st.error(f"Missing artifact: {e.filename}. Run the pipeline first, or set DATP_ROOT.")
    st.stop()

if (ranker.artworks["source"] == "synthetic").any():
    st.warning("Placeholder images: this artwork was generated for testing, it is not real.")

st.session_state.setdefault("step", STEPS[0])
step = st.segmented_control(
    "Walkthrough", STEPS, key="step", required=True, label_visibility="collapsed"
)

popularity = load_popularity(str(paths.root))
if step != STEPS[2]:  # the results do not depend on the viewers
    with st.container(border=True):
        columns = st.columns(2, gap="large")
        viewers = []
        for i, (tag, col) in enumerate(zip(TAGS, columns, strict=True)):
            with col:
                viewers.append(pick_viewer(tag, i, ranker, popularity))
        st.caption(
            "Genre fans are made-up viewers who watched the best-known movies of that genre. "
            "MovieLens users have real watch histories."
        )
    names = [name for name, _ in viewers]
    histories = [history for _, history in viewers]

    # Score the whole catalogue once per viewer; this makes finding disagreements cheap.
    all_movies = ranker.movies["movie_idx"].to_numpy()
    ctr = [ranker.score(*ranker.pad_history(h), all_movies) for h in histories]
    seen = {m for h in histories for m, _ in h}
    catalogue = ranker.movies.assign(
        gap=rank_disagreements(*ctr),
        rated=ranker.movies["movie_idx"].map(popularity).fillna(0),
    )
    labels = {
        m.movie_idx: f"{m.title} ({m.year})" if m.year else m.title
        for m in ranker.movies.itertuples()
    }

[show_homepages, show_decision, show_results, show_serving][STEPS.index(step)]()

st.divider()
back, _, forward = st.columns([1, 3, 1])
here = STEPS.index(step)
if here > 0:
    back.button("Back", on_click=go, args=(STEPS[here - 1],), width="stretch")
if here < len(STEPS) - 1:
    forward.button(
        f"Next: {STEPS[here + 1][3:]}",
        on_click=go,
        args=(STEPS[here + 1],),
        type="primary",
        width="stretch",
    )
st.caption(f"Model {ranker.version}. The demo always shows the best guess, without exploration.")
if (ranker.artworks["source"] == "tmdb").any():
    st.caption(TMDB_NOTICE)
