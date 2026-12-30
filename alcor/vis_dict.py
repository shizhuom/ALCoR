# Adapted for ALCoR from PCRP and its dependencies. See NOTICE.
"""EMA codebook with FP32 feature sums and optional distributed synchronization."""

import torch
import torch.distributed as dist
import torch.nn as nn


@torch.no_grad()
def concat_all_gather(tensor):
    if not dist.is_initialized():
        return tensor
    tensors_gather = [
        torch.ones_like(tensor) for _ in range(torch.distributed.get_world_size())
    ]
    torch.distributed.all_gather(tensors_gather, tensor, async_op=False)
    output = torch.cat(tensors_gather, dim=0)
    return output


def sum_inplace(sum_data, new):
    sum_data.data.add_(new)


def laplace_smoothing(x, n_categories, eps=1e-05):
    return (x + eps) / (x.sum() + n_categories * eps)


def ema_tensor_inplace(moving_avg, new, decay):
    new_out = torch.mul(new, 1.0 - decay)
    moving_avg.data.mul_(decay).add_(new_out.detach())


class VisualDict(nn.Module):
    def __init__(
        self, num_tokens, token_dim, decay=0.1, max_decay=0.99, eps=1e-05
    ) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.token_dim = token_dim
        self.decay = decay
        self.cur_decay = decay
        self.max_decay = max_decay
        self.eps = eps
        embed = torch.randn(num_tokens, token_dim)
        self.register_buffer("embed", embed)
        nn.init.normal_(self.embed)
        self.register_buffer("cluster_size", torch.zeros(num_tokens))
        self.register_buffer("cluster_sum", torch.zeros(num_tokens))
        self.register_buffer("embed_avg", torch.zeros(num_tokens, token_dim))

    def set_decay_updates(self, num_update) -> None:
        self.cur_decay = min(self.cur_decay * num_update, self.max_decay)

    def forward(self, inputs_flatten: torch.Tensor):
        distances = (
            torch.sum(inputs_flatten**2, dim=1, keepdim=True)
            + torch.sum(self.embed.data**2, dim=1)
            - 2 * torch.matmul(inputs_flatten, self.embed.data.t())
        )
        encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1)
        encodings = torch.zeros(
            encoding_indices.shape[0],
            self.num_tokens,
            dtype=torch.float,
            device=inputs_flatten.device,
        )
        encodings.scatter_(1, encoding_indices, 1)
        if self.training:
            tmp_sum = torch.sum(encodings, dim=0, keepdim=True)
            encoding_sum = torch.sum(concat_all_gather(tmp_sum), dim=0)
            sum_inplace(self.cluster_sum, encoding_sum)
            ema_tensor_inplace(self.cluster_size, encoding_sum, self.cur_decay)
            with torch.autocast("cuda", enabled=False):
                embed_sum_tmp = torch.matmul(encodings.t(), inputs_flatten.float())
            embed_sum = torch.sum(
                concat_all_gather(embed_sum_tmp.unsqueeze(dim=0)), dim=0
            )
            ema_tensor_inplace(self.embed_avg, embed_sum, self.cur_decay)
            cluster_size = (
                laplace_smoothing(self.cluster_size, self.num_tokens, self.eps)
                * self.cluster_size.sum()
            )
            embed_normalized = self.embed_avg / cluster_size.unsqueeze(1)
            if dist.is_initialized():
                dist.all_reduce(embed_normalized.div_(dist.get_world_size()))
            self.embed.data.copy_(embed_normalized)
        quantize = torch.matmul(encodings, self.embed)
        quantize = (quantize - inputs_flatten).detach() + inputs_flatten
        return (quantize, encoding_indices)
