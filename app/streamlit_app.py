"""Side-by-side demo: the same movie, two viewers, two artworks.

Run with: streamlit run app/streamlit_app.py   (set DATP_ROOT if artifacts live elsewhere)
"""

from __future__ import annotations

import os
import re

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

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
TEST_USER = "Real test user"
TMDB_NOTICE = "This product uses the TMDB API but is not endorsed or certified by TMDB."

paths = Paths(os.environ.get("DATP_ROOT", "."))
st.set_page_config(page_title="Artwork personalization", layout="wide")


@st.cache_resource(show_spinner="Loading model and artwork features...")
def load_ranker(root: str) -> ArtworkRanker:
    return ArtworkRanker.load(root)


@st.cache_data
def load_popularity(root: str) -> pd.Series:
    """Ratings per movie_idx, used only to give genre fans well-known movies."""
    return pd.read_parquet(Paths(root).interactions, columns=["movie_idx"])[
        "movie_idx"
    ].value_counts()


@st.cache_data
def load_test_users(root: str) -> dict[int, tuple[list[int], list[int]]]:
    """Latest logged history (movie_idx, art_idx) of up to 200 test users with a full history."""
    test = load_logged(Paths(root)).subset("test")
    last = test.impressions.drop_duplicates("user_idx", keep="last")
    full = [i for i in last.index if (test.hist_movie[i] > 0).all()][:200]
    return {
        int(last.at[i, "user_idx"]): (test.hist_movie[i].tolist(), test.hist_art[i].tolist())
        for i in full
    }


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


def plain(text: str) -> str:
    """Escape Markdown, so that M*A*S*H stays M*A*S*H."""
    return re.sub(r"([\\`*_{}\[\]<>#$~:|])", r"\\\1", text)


def pick_profile(label: str, default: int, ranker: ArtworkRanker) -> tuple[str, list]:
    options = [*FANS, TEST_USER]
    kind = st.sidebar.selectbox(label, options, index=default, key=f"kind_{label}")
    if kind != TEST_USER:
        return kind, fan_history(ranker, load_popularity(str(paths.root)), kind)
    users = load_test_users(str(paths.root))
    if not users:
        st.sidebar.warning("No test user has a full history; using a genre fan instead.")
        return pick_fallback(ranker)
    user = st.sidebar.selectbox(f"{label}: user", list(users), key=f"user_{label}")
    ids = ranker.movies["movie_id"].to_numpy()
    movie, art = users[user]
    return f"Test user {user}", list(zip(ids[np.array(movie) - 1].tolist(), art, strict=True))


def pick_fallback(ranker: ArtworkRanker) -> tuple[str, list]:
    fan = next(iter(FANS))
    return fan, fan_history(ranker, load_popularity(str(paths.root)), fan)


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
        tooltip=[alt.Tooltip(c, format=".1%") if c == x else c for c in df.columns],
    )
    if isinstance(color, alt.Color):
        base = base.encode(color=color, yOffset=alt.YOffset(color.shorthand, sort=None))
        bar = base.mark_bar(cornerRadiusEnd=4)
    else:
        bar = base.mark_bar(cornerRadiusEnd=4, color=color)
    ink = "#efefef" if dark else "#191919"
    text = base.mark_text(align="left", dx=5).encode(
        text=alt.Text(f"{x}:Q", format=".1%"), color=alt.value(ink)
    )
    return (bar + text).properties(height=height)


dark = st.context.theme.type == "dark"
colors = ["#338ced", "#e76624"] if dark else ["#257de0", "#f47230"]

st.title("One movie, two viewers")
st.write(
    "The model picks the artwork each viewer is most likely to click, given what they watched. "
    "It was trained on simulated clicks."
)

try:
    ranker = load_ranker(str(paths.root))
except FileNotFoundError as e:
    st.error(f"Missing artifact: {e.filename}. Run the pipeline first, or set DATP_ROOT.")
    st.stop()

st.sidebar.header("Viewers")
profiles = [pick_profile("Viewer A", 0, ranker), pick_profile("Viewer B", 1, ranker)]
names = [f"{tag}: {name}" for tag, (name, _) in zip("AB", profiles, strict=True)]

# Score the whole catalogue once per viewer; this is what makes finding disagreements cheap.
all_movies = ranker.movies["movie_idx"].to_numpy()
ctr = [ranker.score(*ranker.pad_history(history), all_movies) for _, history in profiles]
gap = rank_disagreements(*ctr)
seen = {m for _, history in profiles for m, _ in history}
candidates = ranker.movies.assign(gap=gap)[~ranker.movies["movie_id"].isin(seen)]

st.sidebar.header("Movie")
only_disagree = st.sidebar.toggle(
    "Only movies where the viewers disagree",
    value=True,
    help="Sorted by how much predicted CTR both would lose with each other's artwork.",
)
if only_disagree:
    candidates = candidates[candidates["gap"] > 0].sort_values("gap", ascending=False)
    st.sidebar.caption(f"{len(candidates):,} of {len(all_movies) - len(seen):,} unseen movies")
else:
    candidates = candidates.sort_values("title")
if candidates.empty:
    st.info("These two viewers get the same artwork for every movie. Try other viewers.")
    st.stop()
labels = {
    m.movie_idx: f"{m.title} ({m.year})" if m.year else m.title for m in candidates.itertuples()
}
movie_idx = st.sidebar.selectbox("Movie", list(labels), format_func=labels.get)

row = ranker.movies.iloc[movie_idx - 1]
variants = ranker.artworks[ranker.artworks["movie_idx"] == movie_idx].sort_values("arm")
if (variants["source"] == "synthetic").any():
    st.warning("Placeholder images: this artwork was generated for testing, it is not real.")

st.header(plain(labels[movie_idx]))
st.caption(plain(", ".join(row["genres"])))

scores = [c[movie_idx - 1][: len(variants)] for c in ctr]
arm_names = [f"Artwork {a + 1}" + (" (default)" if a == 0 else "") for a in variants["arm"]]
for col, name, p in zip(st.columns(2, gap="large"), names, scores, strict=True):
    best = int(np.argmax(p))
    with col:
        st.subheader(name)
        st.image(str(paths.images / variants["path"].iloc[best]), width=300)
        st.metric(
            f"Predicted CTR of {arm_names[best]}",
            f"{p[best]:.1%}",
            f"{100 * (p[best] - p[0]):+.1f} points vs default" if best else None,
        )

st.subheader("All variants")
for col, name, path in zip(st.columns(5), arm_names, variants["path"], strict=False):
    col.image(str(paths.images / path), caption=name)
table = pd.DataFrame(
    [
        (a, n, float(v))
        for n, p in zip(names, scores, strict=True)
        for a, v in zip(arm_names, p, strict=True)
    ],
    columns=["Artwork", "Viewer", "Predicted CTR"],
)
viewer = alt.Color(
    "Viewer:N",
    scale=alt.Scale(domain=names, range=colors),
    legend=alt.Legend(orient="top", title=None, labelLimit=400),
)
st.altair_chart(bars(table, "Predicted CTR", "Artwork", viewer, 52 * len(variants) + 60))

st.subheader("Where the model looks in each history")
st.caption(
    "Attention of the user tower over the watched movies, newest first. "
    "It shows where the model looks, not a causal explanation."
)
titles = ranker.movies.set_index("movie_id")["title"]
for col, name, color, (_, history) in zip(
    st.columns(2, gap="large"), names, colors, profiles, strict=True
):
    att = ranker.attention(history)[::-1]
    df = pd.DataFrame(
        [(f"{i}. {titles[m]}", w) for i, (m, w) in enumerate(att, 1)],
        columns=["Watched", "Attention"],
    )
    with col:
        st.markdown(f"**{name}**")
        st.altair_chart(bars(df, "Attention", "Watched", color, 24 * len(df) + 40))

with st.expander("Data behind the chart"):
    st.dataframe(table.pivot(index="Artwork", columns="Viewer", values="Predicted CTR"))

st.divider()
st.caption(f"Model {ranker.version}. Greedy choice, no exploration.")
if (ranker.artworks["source"] == "tmdb").any():
    st.caption(TMDB_NOTICE)
