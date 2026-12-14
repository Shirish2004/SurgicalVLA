from __future__ import annotations

from typing import Protocol

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class Backbone(Protocol):
    width: int

    def __call__(self, images: Tensor, tokens: Tensor, token_mask: Tensor, state: Tensor,
                 extra: Tensor | None = None) -> tuple[Tensor, Tensor]: ...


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

    def forward(self, images: Tensor, tokens: Tensor, token_mask: Tensor, state: Tensor,
                extra: Tensor | None = None) -> tuple[Tensor, Tensor]:
        b, v = images.shape[:2]
        img = self.patch(images.flatten(0, 1)).flatten(2).transpose(1, 2).reshape(b, -1, self.width)
        extra = [] if extra is None else [extra]
        x = torch.cat([img, self.text(tokens), self.state(state)[:, None], *extra], 1)
        mask = torch.cat([torch.ones(b, img.shape[1], dtype=torch.bool, device=x.device), token_mask.bool(),
                          torch.ones(b, x.shape[1] - img.shape[1] - tokens.shape[1], dtype=torch.bool, device=x.device)], 1)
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
        self.mode = "frozen"
        self.configure("frozen")

    def get_vlm_model(self):
        return self.model

    def configure(self, mode: str, rank: int = 32, alpha: float = 32.0, parts: tuple[str, ...] = ("text", "vision"),
                  gradient_checkpointing: bool = False) -> int:
        from surgicalvla.modules.lora import apply_vlm_lora

        if mode not in ("frozen", "lora", "full"):
            raise ValueError(f"unknown VLM training mode {mode!r}")
        self.mode = mode
        for p in self.model.parameters():
            p.requires_grad_(mode == "full")
        added = apply_vlm_lora(self, rank, alpha, parts) if mode == "lora" else 0
        for p in self.model.connector.parameters():
            p.requires_grad_(mode != "frozen")
        for p in self.model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        if gradient_checkpointing and mode != "frozen":
            self.model.text_model.gradient_checkpointing_enable()
            self.model.vision_model.gradient_checkpointing_enable()
        return added

    def forward(self, images: Tensor, tokens: Tensor, token_mask: Tensor, state: Tensor,
                extra: Tensor | None = None) -> tuple[Tensor, Tensor]:
        b, v = images.shape[:2]
        pix = F.interpolate(images.flatten(0, 1), size=(self.image_size, self.image_size), mode="bilinear",
                            align_corners=False) * 2 - 1
        vis = self.model.vision_model(pixel_values=pix.to(self.model.vision_model.dtype)).last_hidden_state
        img = self.model.connector(vis).reshape(b, -1, self.width)
        txt = self.model.text_model.get_input_embeddings()(tokens) * self.width**0.5
        st = self.state(state.float()).to(img.dtype)[:, None]
        extra = [] if extra is None else [extra.to(img.dtype)]
        x = torch.cat([img, txt.to(img.dtype), st, *extra], 1)
        mask = torch.cat([torch.ones(b, img.shape[1], dtype=torch.bool, device=x.device), token_mask.bool(),
                          torch.ones(b, x.shape[1] - img.shape[1] - tokens.shape[1], dtype=torch.bool, device=x.device)], 1)
        out = self.model.text_model(inputs_embeds=x, attention_mask=mask.long()).last_hidden_state
        return out.float(), mask


__all__ = ["Backbone", "SmolVLMBackbone", "TinyBackbone"]
