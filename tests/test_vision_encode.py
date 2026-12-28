import json

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from datp.config import CLIP_DIM, THEMES
from datp.io import load_catalog
from datp.vision.benchmark import benchmark
from datp.vision.encode import encode_artworks, theme_probs
from datp.vision.images import ArtworkDataset, make_loader, normalise, preprocess
from datp.vision.tail import ClipVisionPrefix, ClipVisionTail


@pytest.fixture(scope="module")
def clip():
    """Randomly initialised shallow CLIP: right shapes, no download."""
    from transformers import CLIPConfig, CLIPModel

    small = {"num_hidden_layers": 1}
    torch.manual_seed(0)
    return CLIPModel(CLIPConfig(text_config=small, vision_config={"num_hidden_layers": 3})).eval()


@pytest.fixture
def text():
    return torch.nn.functional.normalize(torch.randn(len(THEMES), CLIP_DIM), dim=-1)


@pytest.mark.parametrize("size", [(500, 750), (1280, 720), (31, 48), (224, 224)])
def test_preprocess_matches_huggingface(size):
    try:  # transformers 5: the PIL backend, whether or not torchvision is installed
        from transformers.models.clip.image_processing_pil_clip import (
            CLIPImageProcessorPil as Processor,
        )
    except ImportError:  # transformers 4: the default processor is PIL based
        from transformers import CLIPImageProcessor as Processor

    pixels = np.random.default_rng(0).integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    image = Image.fromarray(pixels)
    expected = Processor()(image, return_tensors="pt")["pixel_values"]
    torch.testing.assert_close(normalise(preprocess(image)[None]), expected, atol=1e-4, rtol=0)


def test_encode_writes_contract_files(tiny, clip, text):
    for stale in (tiny.art_emb, tiny.art_themes):
        stale.unlink()
    encode_artworks(tiny, clip, text, prefix_tokens=True, batch_size=32, num_workers=0)
    catalog = load_catalog(tiny)
    n = len(catalog.artworks)
    np.testing.assert_allclose(np.linalg.norm(catalog.art_emb, axis=1), 1, atol=1e-5)
    np.testing.assert_allclose(catalog.art_themes.sum(1), 1, atol=1e-5)
    tokens = np.load(tiny.prefix_tokens, mmap_mode="r")
    assert tokens.shape == (n, 50, 768) and tokens.dtype == np.float16
    assert not list(tiny.processed.glob("*.partial.npy"))

    # Row i belongs to art_idx i, and the cached tokens reproduce its embedding.
    i = n - 1
    image = ArtworkDataset(tiny.images, catalog.artworks["path"])[i]
    with torch.inference_mode():
        direct = ClipVisionPrefix(clip)(normalise(image[None]))
        cached = ClipVisionTail(source=clip)(torch.from_numpy(tokens[i : i + 1].astype("f4")))
    np.testing.assert_allclose(tokens[i], direct[0], atol=1e-2)
    unit = torch.nn.functional.normalize(cached, dim=-1)[0]
    np.testing.assert_allclose(catalog.art_emb[i], unit, atol=1e-3)


def test_theme_probs_pick_the_matching_prompt(text):
    probs = theme_probs(text, text, torch.tensor(np.log(100.0)))
    assert (probs.argmax(1) == torch.arange(len(text))).all()


def test_missing_image_names_the_file(tiny):
    with pytest.raises(RuntimeError, match="nope.jpg"):
        ArtworkDataset(tiny.images, ["nope.jpg"])[0]


def test_loader_with_spawned_workers_keeps_order(tiny):
    rel = pd.read_parquet(tiny.artworks)["path"][:20]
    parallel = torch.cat(list(make_loader(tiny.images, rel, 6, 2)))
    assert torch.equal(parallel, torch.cat(list(make_loader(tiny.images, rel, 20, 0))))


def test_benchmark_report_records_compile_failures(tiny, clip, monkeypatch):
    def broken(_):
        def fail(_x):
            raise RuntimeError("no compiler")

        return fail

    monkeypatch.setattr(torch, "compile", broken)
    report = benchmark(tiny, clip, 4, 0, repeats=2, passes=1, warmup=1, e2e_images=8)
    json.dumps(report)
    assert report["model_only"]["fp32"]["median_images_per_s"] > 0
    assert report["model_only"]["fp32_compile"] == {"error": "RuntimeError: no compiler"}
    assert report["end_to_end"]["loading_only"]["repeats"] == 2
