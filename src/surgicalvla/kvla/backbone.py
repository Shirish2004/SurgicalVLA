from __future__ import annotations

from typing import Protocol

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class Backbone(Protocol):
    width: int

    def __call__(self, images: Tensor, tokens: Tensor, token_mask: Tensor, state: Tensor) -> tuple[Tensor, Tensor]: ...


class TinyBackbone(nn.Module):
    def __init__(self, width: int = 128, vocab: int = 512, state_dim: int = 8, patch: int = 16, layers: int = 2,
                 heads: int = 4):
        super().__init__()
        self.width = width
        self.patch = nn.Conv2d(3, width, patch, patch)
        self.text = nn.Embedding(vocab, width)
        self.state = nn.Linear(state_dim, width)
        block = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)

    def forward(self, images: Tensor, tokens: Tensor, token_mask: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        b, v = images.shape[:2]
        img = self.patch(images.flatten(0, 1)).flatten(2).transpose(1, 2).reshape(b, -1, self.width)
        x = torch.cat([img, self.text(tokens), self.state(state)[:, None]], 1)
        mask = torch.cat([torch.ones(b, img.shape[1], dtype=torch.bool, device=x.device), token_mask.bool(),
                          torch.ones(b, 1, dtype=torch.bool, device=x.device)], 1)
        return self.encoder(x, src_key_padding_mask=~mask), mask


class SmolVLMBackbone(nn.Module):
    def __init__(self, model_id: str = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct", num_layers: int = 16,
                 state_dim: int = 8, image_size: int = 512):
        super().__init__()
        from transformers import AutoModelForImageTextToText

        vlm = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16)
        self.model = vlm.model
        self.model.text_model.layers = self.model.text_model.layers[:num_layers]
        self.width = self.model.text_model.config.hidden_size
        self.state = nn.Linear(state_dim, self.width)
        self.image_size = image_size

    def forward(self, images: Tensor, tokens: Tensor, token_mask: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        b, v = images.shape[:2]
        pix = F.interpolate(images.flatten(0, 1), size=(self.image_size, self.image_size), mode="bilinear",
                            align_corners=False) * 2 - 1
        vis = self.model.vision_model(pixel_values=pix.to(self.model.vision_model.dtype)).last_hidden_state
        img = self.model.connector(vis).reshape(b, -1, self.width)
        txt = self.model.text_model.get_input_embeddings()(tokens) * self.width**0.5
        st = self.state(state.float()).to(img.dtype)[:, None]
        x = torch.cat([img, txt.to(img.dtype), st], 1)
        mask = torch.cat([torch.ones(b, img.shape[1], dtype=torch.bool, device=x.device), token_mask.bool(),
                          torch.ones(b, 1, dtype=torch.bool, device=x.device)], 1)
        out = self.model.text_model(inputs_embeds=x, attention_mask=mask.long()).last_hidden_state
        return out.float(), mask


__all__ = ["Backbone", "SmolVLMBackbone", "TinyBackbone"]
