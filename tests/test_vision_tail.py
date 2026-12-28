import pytest
import torch

from datp.config import CLIP_DIM, CLIP_MODEL
from datp.vision.tail import ClipVisionPrefix, ClipVisionTail


def test_random_tail_shape_and_gradients():
    tail = ClipVisionTail(pretrained=False)
    out = tail(torch.randn(3, 50, 768))
    assert out.shape == (3, CLIP_DIM)
    out.sum().backward()
    assert all(p.grad is not None for p in tail.parameters())


def test_prefix_plus_tail_equals_full_model():
    from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection

    full = CLIPVisionModelWithProjection(CLIPVisionConfig(num_hidden_layers=4)).eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.inference_mode():
        out = full(x, output_hidden_states=True)
        prefix = ClipVisionPrefix(full)(x)
        torch.testing.assert_close(prefix, out.hidden_states[-3])
        torch.testing.assert_close(ClipVisionTail(source=full)(prefix), out.image_embeds)


@pytest.mark.network
def test_pretrained_tail_on_images_through_float16_cache(tiny):
    from transformers import CLIPVisionModelWithProjection

    from datp.vision.images import make_loader, normalise

    full = CLIPVisionModelWithProjection.from_pretrained(CLIP_MODEL).float().eval()
    rel = [f"{m}/0.jpg" for m in range(1, 9)]
    x = normalise(next(iter(make_loader(tiny.images, rel, 8, 0))))
    with torch.inference_mode():
        expected = full(x).image_embeds
        prefix = ClipVisionPrefix(full)(x)
        tail = ClipVisionTail(pretrained=True).eval()
        torch.testing.assert_close(tail(prefix), expected, rtol=1e-4, atol=1e-4)
        cached = tail(prefix.half().float())
    assert torch.cosine_similarity(cached, expected).min() > 0.9999
