# Adapted for ALCoR from PCRP and its dependencies. See NOTICE.
"""Visual-word fusion, attention centroids and bounded offsets."""

from typing import Optional

import torch
from torch import nn


class WordGuidedFusion(nn.Module):
    def __init__(
        self,
        dim: int,
        nheads: int = 8,
        dropout: float = 0.1,
        ffn_dim: Optional[int] = None,
        gate_init: float = -4.0,
    ):
        super().__init__()
        self.dim = dim
        self.nheads = nheads
        self.dropout = float(dropout)
        self.ffn_dim = int(ffn_dim) if ffn_dim is not None else int(dim * 4)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=nheads, dropout=self.dropout, batch_first=False
        )
        self.alpha = nn.Parameter(torch.tensor(float(gate_init)))
        self.norm1 = nn.LayerNorm(dim)
        self.drop1 = nn.Dropout(self.dropout)
        self.ffn = nn.Sequential(
            nn.Linear(dim, self.ffn_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout),
            nn.Linear(self.ffn_dim, dim),
        )
        self.norm2 = nn.LayerNorm(dim)
        self.drop2 = nn.Dropout(self.dropout)

    def forward(
        self,
        img_tokens: torch.Tensor,
        word_tokens: torch.Tensor,
        word_pad_mask: Optional[torch.Tensor] = None,
        img_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if word_pad_mask is not None:
            word_pad_mask = word_pad_mask.bool()
        if img_pad_mask is not None:
            img_pad_mask = img_pad_mask.bool()
        (attn_out, _) = self.cross_attn(
            query=word_tokens,
            key=img_tokens,
            value=img_tokens,
            key_padding_mask=img_pad_mask,
        )
        gate = torch.sigmoid(self.alpha)
        x = word_tokens + gate * self.drop1(attn_out)
        x = self.norm1(x)
        x = x + self.drop2(self.ffn(x))
        x = self.norm2(x)
        if word_pad_mask is not None:
            pad_q = word_pad_mask.transpose(0, 1).unsqueeze(-1)
            x = x.masked_fill(pad_q, 0.0)
        return x


class AttentionAlignHead(nn.Module):
    def __init__(
        self,
        dim: int = 256,
        temperature: float = 0.5,
        max_offset_cells: float = 1.0,
        eps: float = 1e-08,
    ):
        super().__init__()
        self.temperature = float(temperature)
        self.max_offset_cells = float(max_offset_cells)
        self.eps = float(eps)
        if self.temperature <= 0:
            raise ValueError(
                f"Attention temperature must be > 0, got {self.temperature}"
            )
        self.offset_mlp = nn.Sequential(
            nn.Linear(dim, dim), nn.ReLU(inplace=True), nn.Linear(dim, 2)
        )
        nn.init.zeros_(self.offset_mlp[-1].weight)
        nn.init.zeros_(self.offset_mlp[-1].bias)

    @staticmethod
    def cell_centers(h: int, w: int, device, dtype=torch.float32) -> torch.Tensor:
        (ys, xs) = torch.meshgrid(
            torch.arange(h, device=device, dtype=dtype),
            torch.arange(w, device=device, dtype=dtype),
            indexing="ij",
        )
        cx = (xs + 0.5) / float(w)
        cy = (ys + 0.5) / float(h)
        return torch.stack([cx, cy], dim=-1).reshape(h * w, 2)

    def attn_center(
        self, reg_attn: torch.Tensor, img_valid: torch.Tensor, h: int, w: int
    ) -> torch.Tensor:
        with torch.autocast(device_type=reg_attn.device.type, enabled=False):
            p = reg_attn.float()
            s = p.clamp_min(self.eps).log() / self.temperature
            s = s.masked_fill(~img_valid.bool(), -10000.0)
            weight = s.softmax(dim=-1)
            grid = self.cell_centers(h, w, device=p.device)
            center = weight @ grid
        return center

    def forward(
        self,
        hs: torch.Tensor,
        reg_attn: torch.Tensor,
        img_valid: torch.Tensor,
        box_raw: torch.Tensor,
        h: int,
        w: int,
    ):
        center = self.attn_center(reg_attn, img_valid, h, w)
        cell = center.new_tensor([1.0 / float(w), 1.0 / float(h)])
        offset = torch.tanh(self.offset_mlp(hs).float()) * (
            self.max_offset_cells * cell
        )
        cxcy = (center + offset).clamp(0.0, 1.0)
        wh = box_raw[:, 2:].float().sigmoid()
        box = torch.cat([cxcy, wh], dim=-1)
        return (box, center, offset)


def fuse_reg_attn(rows, valid, eps=1e-8):
    """Normalize each layer over valid image cells before averaging."""
    with torch.autocast(device_type=rows.device.type, enabled=False):
        p = rows.float().masked_fill(~valid.bool().unsqueeze(1), 0.0)
        return (p / p.sum(dim=-1, keepdim=True).clamp_min(eps)).mean(dim=1)
