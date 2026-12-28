"""CLIP's vision tower cut in two: a frozen prefix (cached) and a trainable tail."""

from __future__ import annotations

import torch
from torch import nn

from datp.config import CLIP_MODEL

TAIL_BLOCKS = 2


def _run_blocks(blocks: nn.ModuleList, x: torch.Tensor) -> torch.Tensor:
    for block in blocks:
        x = block(x, attention_mask=None)
    return x


class ClipVisionPrefix(nn.Module):
    """Normalised pixels (B, 3, 224, 224) -> hidden states (B, 50, 768) entering the tail."""

    def __init__(self, source: nn.Module) -> None:
        super().__init__()
        vision = source.vision_model
        self.embeddings, self.pre_layernorm = vision.embeddings, vision.pre_layrnorm
        self.blocks = nn.ModuleList(vision.encoder.layers[:-TAIL_BLOCKS])

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return _run_blocks(self.blocks, self.pre_layernorm(self.embeddings(pixel_values)))


class ClipVisionTail(nn.Module):
    """Prefix tokens (B, 50, 768) -> unnormalised CLIP image embeddings (B, 512).

    `source` (a CLIPModel or CLIPVisionModelWithProjection) shares its modules instead of
    loading a second copy. `pretrained=False` needs no download and gives random weights.
    """

    def __init__(self, pretrained: bool = True, source: nn.Module | None = None) -> None:
        super().__init__()
        if source is None:
            from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection

            if pretrained:
                source = CLIPVisionModelWithProjection.from_pretrained(CLIP_MODEL).float()
            else:  # the config defaults are ViT-B/32
                config = CLIPVisionConfig(num_hidden_layers=TAIL_BLOCKS)
                source = CLIPVisionModelWithProjection(config)
        self.blocks = nn.ModuleList(source.vision_model.encoder.layers[-TAIL_BLOCKS:])
        self.post_layernorm = source.vision_model.post_layernorm
        self.projection = source.visual_projection

    def forward(self, prefix_tokens: torch.Tensor) -> torch.Tensor:
        x = _run_blocks(self.blocks, prefix_tokens)
        return self.projection(self.post_layernorm(x[:, 0]))
