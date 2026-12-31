"""Multi-step REG refinement: circle a region, gather its context, update REG, look again."""

import math

import torch
import torch.nn.functional as F
from torch import nn


@torch.no_grad()
def attention_region(prob, valid, h, w, threshold=0.5, dilation=1):
    """Cells above a fraction of the attention peak, grown outward by `dilation` cells."""
    valid = valid.bool()
    p = prob.float().masked_fill(~valid, 0.0)
    region = (p >= threshold * p.amax(dim=-1, keepdim=True)) & valid
    if dilation:
        grid = region.float().view(-1, 1, h, w)
        grid = F.max_pool2d(grid, 2 * dilation + 1, stride=1, padding=dilation)
        region = (grid.flatten(1) > 0) & valid
    return region


class TokenUpdate(nn.Module):
    """One step. Every cell of the region has equal weight, so the center is not favored."""

    def __init__(self, threshold, dilation, dim=256, gate_init=-4.0, eps=1e-8):
        super().__init__()
        self.threshold = float(threshold)
        self.dilation = int(dilation)
        self.scale = 1.0 / math.sqrt(dim)
        self.eps = eps
        self.transform = nn.Sequential(
            nn.Linear(dim, dim), nn.ReLU(inplace=True), nn.Linear(dim, dim)
        )
        self.gate = nn.Linear(2 * dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        # Start with an almost closed gate and an unchanged attention map.
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, gate_init)
        nn.init.zeros_(self.query.weight)
        nn.init.zeros_(self.query.bias)

    def forward(self, reg, prob, image, keys, valid, h, w):
        region = attention_region(prob, valid, h, w, self.threshold, self.dilation)
        weight = region.to(image.dtype)
        cells = weight.sum(dim=-1, keepdim=True)
        context = (weight.unsqueeze(1) @ image).squeeze(1) / cells.clamp_min(1.0)

        gate = torch.sigmoid(self.gate(torch.cat([reg, context], dim=-1)))
        reg = self.norm(reg + gate * self.transform(context))

        # The updated REG rescores every cell. The previous map is a fixed prior,
        # so each step learns a correction to the map it receives.
        score = (self.key(keys) @ self.query(reg).unsqueeze(-1)).squeeze(-1)
        prior = prob.detach().clamp_min(self.eps).log()
        logits = prior + score * self.scale
        prob = logits.masked_fill(~valid, -10000.0).softmax(dim=-1)
        return reg, prob, gate.mean(dim=-1), cells.squeeze(-1)


class TokenRefiner(nn.Module):
    """Apply several updates with separate weights. No ground truth enters the module."""

    def __init__(self, steps=2, threshold=0.5, dilation=1, dim=256):
        super().__init__()
        self.updates = nn.ModuleList(
            TokenUpdate(threshold, dilation, dim) for _ in range(steps)
        )

    def forward(self, reg, prob, image, position, valid, h, w):
        """Shapes: reg [B,C], prob [B,N], image [B,N,C], position [N,C], valid [B,N]."""
        history, gates, regions = [], [], []
        with torch.autocast(device_type=reg.device.type, enabled=False):
            reg, prob, image = reg.float(), prob.float(), image.float()
            keys = image + position.float()
            valid = valid.bool()
            for update in self.updates:
                reg, prob, gate, cells = update(reg, prob, image, keys, valid, h, w)
                history.append((reg, prob))
                gates.append(gate.detach())
                regions.append(cells.detach())
        return history, torch.stack(gates, dim=1), torch.stack(regions, dim=1)
