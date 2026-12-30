"""C3-only, detached four-edge refinement. All coordinates are on the normalized padded canvas."""

import torch
from torch import nn
from torchvision.ops import roi_align


def xy(b):
    c, s = b.chunk(2, -1)
    return torch.cat([c - s * 0.5, c + s * 0.5], -1)


def cs(b):
    lo, hi = b.chunk(2, -1)
    return torch.cat([(hi + lo) * 0.5, hi - lo], -1)


def box_iou(a, b, giou=False):
    lo, r = a.chunk(2, -1)
    t, u = b.chunk(2, -1)
    inter = (torch.minimum(r, u) - torch.maximum(lo, t)).clamp_min(0).prod(-1)
    union = (r - lo).clamp_min(0).prod(-1) + (u - t).clamp_min(0).prod(-1) - inter
    i = inter / union.clamp_min(1e-10)
    if not giou:
        return i
    cover = (torch.maximum(r, u) - torch.minimum(lo, t)).prod(-1)
    return i - (cover - union) / cover.clamp_min(1e-10)


def objective(pred, gt):
    return (
        5 * (pred - gt).abs().sum(1) + 2 * (1 - box_iou(xy(pred), xy(gt), True))
    ).mean()


@torch.no_grad()
def pooled(c3, padding, boxes):
    # Input boxes [N,K,4]. Preserve boundary locations even for truncated RoIs.
    n, k, _ = boxes.shape
    c, s = boxes.float().chunk(2, -1)
    corners = torch.cat([c - s, c + s], -1) * 96
    idx = torch.arange(n, device=c.device).float()[:, None, None].expand(-1, k, -1)
    regions = torch.cat((idx, corners), -1).reshape(-1, 5)
    valid = ~padding.bool()[:, None, 4::8, 4::8]
    assert c3.shape[2:] == valid.shape[2:] == (96, 96)
    f = c3.float().masked_fill(~valid, 0)
    grid = roi_align(
        f, regions, (16, 16), spatial_scale=1.0, sampling_ratio=2, aligned=True
    )
    return grid.view(n, k, c3.shape[1], 16, 16)


def correct(b, raw):
    # Shared edge scale prevents crossing. Zero shifts preserve the base exactly.
    b = b.detach().float()
    dl, dr = (0.4 * raw.float().tanh()).chunk(2, -1)
    c, s = b.chunk(2, -1)
    return torch.cat([c + s * (dl + dr) * 0.5, s * (1 + dr - dl)], -1)


class RefinementHead(nn.Module):
    def __init__(self, use_context):
        super().__init__()
        self.use_context = use_context
        keep = torch.zeros(1, 1, 16, 16, dtype=torch.bool)
        keep[:, :, 4:12, 4:12] = True
        self.register_buffer("inside", keep, persistent=False)
        self.vision = nn.Sequential(
            nn.Conv2d(512, 64, 1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1, stride=2, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 32, 3, padding=1, stride=2, bias=False),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.reg = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 64), nn.GELU())
        self.read = nn.Sequential(nn.Linear(128 + 64 + 4, 96), nn.GELU())
        self.out = nn.Linear(96, 4)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, roi, reg, b):
        x = roi.detach()
        if not self.use_context:
            x = x.masked_fill(~self.inside, 0)
        x = self.vision(x)
        z = torch.cat([x, self.reg(reg.detach().float()), b.detach().float()], 1)
        return correct(b, self.out(self.read(z)))


@torch.no_grad()
def online_boxes(base, gt, gen):
    base = base.detach().float()
    gt = gt.detach().float()
    select = (torch.rand(len(gt), device=gt.device, generator=gen) < 0.5) | (
        box_iou(xy(base), xy(gt)) < 0.4
    )
    d = (
        torch.randn(gt.shape, device=gt.device, generator=gen)
        .mul_(0.08)
        .clamp_(-0.2, 0.2)
    )
    jit = cs(xy(gt) + gt[:, 2:].repeat(1, 2) * d)
    return (torch.where(select[:, None], jit, base), select)
