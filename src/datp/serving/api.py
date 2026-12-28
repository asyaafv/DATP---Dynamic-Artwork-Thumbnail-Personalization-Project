"""HTTP API around ArtworkRanker: python -m datp.serving.api --root ."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Annotated, Literal

import torch
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from datp.serving.ranker import ArtworkMismatchError, ArtworkRanker, UnknownMovieError

MAX_HISTORY = 200  # the ranker keeps only the most recent HISTORY_LEN of these
MAX_CANDIDATES = 100
MovieId = Annotated[int, Field(ge=1, lt=2**63)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class HistoryItem(_Strict):
    movie_id: MovieId
    art_idx: Annotated[int, Field(ge=0, lt=2**31)] | None = Field(
        None, description="Artwork the user saw; the movie's default artwork if omitted."
    )


class RankRequest(_Strict):
    history: list[HistoryItem] = Field(
        default_factory=list, max_length=MAX_HISTORY, description="Watched movies, oldest first."
    )
    movie_ids: list[MovieId] = Field(min_length=1, max_length=MAX_CANDIDATES)
    mode: Literal["greedy", "epsilon", "thompson"] = "greedy"
    epsilon: float = Field(0.1, ge=0, le=1, description="Used by mode 'epsilon' only.")


class Variant(BaseModel):
    art_idx: int
    arm: int
    predicted_ctr: float


class MovieArtwork(BaseModel):
    movie_id: int
    art_idx: int
    arm: int
    propensity: float = Field(description="Probability that the policy picks this artwork.")
    variants: list[Variant]


class RankResponse(BaseModel):
    model_version: str
    mode: str
    results: list[MovieArtwork]


def create_app(load: Callable[[], ArtworkRanker]) -> FastAPI:
    """`load` runs once at startup, so importing or building the app stays cheap."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.ranker = load()
        yield

    app = FastAPI(title="Artwork personalization", lifespan=lifespan)

    @app.get("/health")
    def health(request: Request) -> dict:
        ranker = request.app.state.ranker
        return {
            "status": "ok",
            "model_version": ranker.version,
            "device": str(ranker.device),
            "n_movies": ranker.n_movies,
            "n_artworks": ranker.n_artworks,
            "torch_threads": torch.get_num_threads(),
        }

    @app.post("/rank")
    def rank(body: RankRequest, request: Request) -> RankResponse:
        ranker = request.app.state.ranker
        try:
            choices = ranker.rank(
                [(h.movie_id, h.art_idx) for h in body.history],
                body.movie_ids,
                mode=body.mode,
                epsilon=body.epsilon,
            )
        except UnknownMovieError as e:
            raise HTTPException(404, detail=str(e)) from e
        except ArtworkMismatchError as e:
            raise HTTPException(422, detail=str(e)) from e
        results = [
            MovieArtwork(
                movie_id=c.movie_id,
                art_idx=int(c.art_idx[c.arm]),
                arm=c.arm,
                propensity=c.propensity,
                variants=[
                    Variant(art_idx=int(a), arm=i, predicted_ctr=float(p))
                    for i, (a, p) in enumerate(zip(c.art_idx, c.ctr, strict=True))
                ],
            )
            for c in choices
        ]
        return RankResponse(model_version=ranker.version, mode=body.mode, results=results)

    return app


def main() -> None:
    import uvicorn

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, help="torch CPU threads (default: torch decides)")
    p.add_argument("--log-level", default="info")
    a = p.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    app = create_app(lambda: ArtworkRanker.load(a.root, a.device))
    uvicorn.run(app, host=a.host, port=a.port, log_level=a.log_level)


if __name__ == "__main__":
    main()
