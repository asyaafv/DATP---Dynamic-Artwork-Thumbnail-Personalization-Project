import hashlib
import io
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pandas as pd
import pytest
import requests

from datp.data import build, movielens, tmdb


@pytest.fixture
def csv_dir(tmp_path):
    """MovieLens-like CSVs: movie m (1..8) is rated by users m.. of 40, so 1 is most popular."""
    src = tmp_path / "data" / "raw" / "ml-25m"
    src.mkdir(parents=True)
    ids = np.arange(1, 21)
    pd.DataFrame(
        {
            "movieId": ids,
            "title": [f"Film {m}, The ({1980 + m})" for m in ids],
            "genres": ["(no genres listed)" if m == 2 else "Action|Drama" for m in ids],
        }
    ).to_csv(src / "movies.csv", index=False)
    tmdb_id = (ids * 100).astype(float)
    tmdb_id[4] = np.nan  # movie 5 has no id
    tmdb_id[6] = 600  # movie 7 duplicates movie 6
    pd.DataFrame({"movieId": ids, "imdbId": ids, "tmdbId": tmdb_id}).to_csv(
        src / "links.csv", index=False
    )
    rows = [(u, m, 4.0, 1000 + (u * 7 + m * 13) % 50) for m in ids for u in range(1, 41) if u >= m]
    pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"]).to_csv(
        src / "ratings.csv", index=False
    )
    return src


def fake_artwork(movies, skip=()):
    rows = [
        (m, arm, f"x/{m}/{arm}.jpg", "poster", "synthetic", 0.0)
        for m in movies["movie_id"]
        for arm in range(2 if m in skip else 3)
    ]
    cols = ["movie_id", "arm", "path", "kind", "source", "vote_average"]
    return pd.DataFrame(rows, columns=cols)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Matrix, The (1999)", ("The Matrix", 1999)),
        (
            "City of Lost Children, The (Cité, La) (1995)",
            ("The City of Lost Children (Cité, La)", 1995),
        ),
        ("Babylon 5", ("Babylon 5", 0)),
        ("Me, Myself (2000)", ("Me, Myself", 2000)),
    ],
)
def test_parse_title(raw, expected):
    assert movielens.parse_title(raw) == expected


def test_select_movies(csv_dir):
    movies = movielens.select_movies(csv_dir, movielens.load_ratings(csv_dir), 6)
    assert movies["movie_id"].tolist() == [1, 2, 3, 4, 6, 8]
    assert movies["genres"][1] == [] and movies["genres"][0] == ["Action", "Drama"]


def test_dropped_movies_leave_dense_consistent_indices(csv_dir):
    ratings = movielens.load_ratings(csv_dir)
    cand = movielens.select_movies(csv_dir, ratings, 18)
    movies, art = movielens.index_catalog(cand, fake_artwork(cand, skip=(1, 4)))
    assert not {1, 4} & set(movies["movie_id"])
    assert movies["movie_idx"].tolist() == list(range(1, len(movies) + 1))
    assert art["art_idx"].tolist() == list(range(len(art)))
    ids = movies.set_index("movie_idx")["movie_id"]
    assert all(
        p.split("/")[1] == str(ids[m]) for p, m in zip(art["path"], art["movie_idx"], strict=True)
    )

    inter = movielens.build_interactions(ratings, movies, 15, seed=3)
    assert sorted(inter["user_idx"].unique()) == list(range(15))
    assert inter["user_idx"].value_counts().min() >= movielens.MIN_INTERACTIONS
    assert inter["movie_idx"].between(1, len(movies)).all()
    order = inter.sort_values(["user_idx", "timestamp", "movie_idx"], kind="stable")
    assert order.index.equals(inter.index)
    pd.testing.assert_frame_equal(inter, movielens.build_interactions(ratings, movies, 15, seed=3))
    # Every sampled user is one real user with exactly their ratings of the kept movies.
    real = ratings[ratings["movie_id"].isin(movies["movie_id"])]
    profiles = {
        frozenset(zip(g["movie_id"], g["timestamp"], strict=True))
        for _, g in real.groupby("user_id")
    }
    for _, g in inter.groupby("user_idx"):
        assert frozenset(zip(g["movie_idx"].map(ids), g["timestamp"], strict=True)) in profiles


def test_build_synthetic_end_to_end(csv_dir, tmp_path):
    args = ["--root", str(tmp_path), "--artwork", "synthetic", "--n-movies", "15"]
    build.main([*args, "--n-users", "12", "--workers", "1"])
    out = tmp_path / "data" / "processed"
    movies, art = pd.read_parquet(out / "movies.parquet"), pd.read_parquet(out / "artworks.parquet")
    assert len(movies) == 15 and set(art["source"]) == {"synthetic"}
    assert (art["is_default"] == (art["arm"] == 0)).all()
    assert all((tmp_path / "data" / "images" / p).is_file() for p in art["path"])
    assert pd.read_parquet(out / "interactions.parquet")["user_idx"].nunique() == 12


def test_missing_credentials_stop_the_build(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("TMDB_READ_TOKEN", raising=False)
    monkeypatch.delenv("TMDB_API_KEY", raising=False)
    monkeypatch.setattr(movielens, "download", lambda *_: pytest.fail("must stop before this"))
    with pytest.raises(SystemExit) as e:
        build.main(["--root", str(tmp_path), "--artwork", "tmdb"])
    err = capsys.readouterr().err
    assert e.value.code == 2
    assert "TMDB_READ_TOKEN" in err and "--artwork synthetic" in err
    (tmp_path / ".env").write_text("TMDB_API_KEY=from-file\n")
    assert tmdb.Credentials.load(tmp_path).api_key == "from-file"


@pytest.fixture
def server():
    """Serves /ml-25m.zip with Range support; the first response is cut short."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for m in movielens.MEMBERS:
            z.writestr(f"ml-25m/{m}", f"content of {m}\n" * 50)
        z.writestr("../evil.txt", "x")
    payload = buf.getvalue()
    ranges = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.endswith(".md5"):
                body = f"{hashlib.md5(payload).hexdigest()}  ml-25m.zip\n".encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            ranges.append(self.headers.get("Range"))
            start = int(ranges[-1][6:-1]) if ranges[-1] else 0
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(payload) - start))
            self.end_headers()
            self.wfile.write(payload[start : 100 if len(ranges) == 1 else None])

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/ml-25m.zip", ranges
    httpd.shutdown()
    httpd.server_close()


def test_download_resumes_and_extracts_only_expected_files(server, tmp_path, monkeypatch):
    monkeypatch.setattr(movielens, "CHUNK", 64)
    url, ranges = server
    raw = tmp_path / "raw"
    out = movielens.download(raw, url, pause=0)
    assert ranges == [None, "bytes=64-"]
    assert sorted(p.name for p in out.iterdir()) == sorted(movielens.MEMBERS)
    assert not list(tmp_path.rglob("evil.txt"))
    assert movielens.download(raw, url) == out and len(ranges) == 2


def test_download_rejects_bad_checksum(server, tmp_path, monkeypatch):
    monkeypatch.setattr(movielens, "_md5", lambda _: "0" * 32)
    with pytest.raises(requests.ConnectionError, match="checksum"):
        movielens.download(tmp_path, server[0], attempts=3, pause=0)
    assert not (tmp_path / "ml-25m.zip").exists()
