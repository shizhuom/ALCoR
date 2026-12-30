# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
# Adapted for ALCoR from PCRP and its dependencies. See NOTICE.
"""REG self-attention over language-conditioned visual tokens."""

import copy
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class VisionEncoder(nn.Module):
    def __init__(
        self,
        d_model=512,
        nhead=8,
        num_encoder_layers=6,
        num_decoder_layers=6,
        dim_feedforward=2048,
        dropout=0.1,
        activation="relu",
        normalize_before=False,
    ):
        super().__init__()
        encoder_layer = TransformerEncoderLayer(
            d_model, nhead, dim_feedforward, dropout, activation, normalize_before
        )
        encoder_norm = nn.LayerNorm(d_model) if normalize_before else None
        self.encoder = TransformerEncoder(
            encoder_layer, num_encoder_layers, encoder_norm
        )
        self._reset_parameters()
        self.d_model = d_model
        self.nhead = nhead

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src, mask, pos_embed, return_attn_layer=None):
        return self.encoder(
            src,
            src_key_padding_mask=mask,
            pos=pos_embed,
            return_attn_layer=return_attn_layer,
        )


class TransformerEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers, norm=None):
        super().__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm

    def forward(
        self,
        src,
        mask=None,
        src_key_padding_mask=None,
        pos=None,
        return_attn_layer=None,
    ):
        single = isinstance(return_attn_layer, int)
        layers = (return_attn_layer,) if single else return_attn_layer or ()
        rows = {}
        output = src
        for index, layer in enumerate(self.layers, 1):
            output = layer(
                output,
                src_mask=mask,
                src_key_padding_mask=src_key_padding_mask,
                pos=pos,
                return_attn=index in layers,
            )
            if index in layers:
                (output, attn) = output
                rows[index] = attn[:, 0, 1:]
        if self.norm is not None:
            output = self.norm(output)
        if not layers:
            return output
        return (
            output,
            rows[layers[0]]
            if single
            else torch.stack([rows[i] for i in layers], dim=1),
        )


class TransformerEncoderLayer(nn.Module):
    def __init__(
        self,
        d_model,
        nhead,
        dim_feedforward=2048,
        dropout=0.1,
        activation="relu",
        normalize_before=False,
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(
        self,
        src,
        src_mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        return_attn: bool = False,
    ):
        q = k = self.with_pos_embed(src, pos)
        (src2, attn) = self.self_attn(
            q, k, value=src, attn_mask=src_mask, key_padding_mask=src_key_padding_mask
        )
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        if return_attn:
            return (src, attn)
        return src

    def forward_pre(
        self,
        src,
        src_mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        return_attn: bool = False,
    ):
        src2 = self.norm1(src)
        q = k = self.with_pos_embed(src2, pos)
        (src2, attn) = self.self_attn(
            q, k, value=src2, attn_mask=src_mask, key_padding_mask=src_key_padding_mask
        )
        src = src + self.dropout1(src2)
        src2 = self.norm2(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src2))))
        src = src + self.dropout2(src2)
        if return_attn:
            return (src, attn)
        return src

    def forward(
        self,
        src,
        src_mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        return_attn: bool = False,
    ):
        if self.normalize_before:
            return self.forward_pre(
                src, src_mask, src_key_padding_mask, pos, return_attn=return_attn
            )
        return self.forward_post(
            src, src_mask, src_key_padding_mask, pos, return_attn=return_attn
        )


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def build_v_transformer(args):
    return VisionEncoder(
        d_model=256,
        dropout=0.0,
        nhead=8,
        dim_feedforward=2048,
        num_encoder_layers=6,
        normalize_before=False,
    )


def _get_activation_fn(activation):
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(f"activation should be relu/gelu, not {activation}.")
