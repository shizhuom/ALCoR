# Adapted for ALCoR from PCRP and its dependencies. See NOTICE.
"""Cross-modal fusion followed by the REG decoder."""

import copy
import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.parameter import Parameter

from .neck import PrototypeLearner
from .v_transformer import build_v_transformer


class BboxRegression(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        args = cfg.copy()
        layer_type = args.pop("type")
        self.layer = _MODULES[layer_type](**args)
        self.norm = nn.LayerNorm(256)
        self.num_visu_token = 576
        num_total = self.num_visu_token + 1
        self.v_transformer = build_v_transformer(args)
        self.v_pos_embed = nn.Embedding(num_total, 256)
        self.reg_token = nn.Embedding(1, 256)
        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(
        self,
        img_feat,
        img_key_padding_mask,
        pos_embed,
        word_feat,
        word_mask,
        projected_disentangled_lang,
        h,
        w,
        reg_attn_layer=None,
        return_tokens=False,
    ):
        bs = img_feat.shape[1]
        tokens = self.layer(
            img_feat,
            img_key_padding_mask,
            pos_embed,
            word_feat,
            word_mask,
            projected_disentangled_lang,
            h,
            w,
        )
        reg = self.reg_token.weight.unsqueeze(1).repeat(1, bs, 1)
        src = torch.cat([reg, tokens], dim=0)
        reg_pad = torch.zeros((bs, 1), device=src.device, dtype=torch.bool)
        mask = torch.cat([reg_pad, img_key_padding_mask], dim=1)
        pos = self.v_pos_embed.weight.unsqueeze(1).repeat(1, bs, 1)
        result = self.v_transformer(src, mask, pos, return_attn_layer=reg_attn_layer)
        if reg_attn_layer is None:
            return self.norm(result)[0]
        (hidden, rows) = result
        hidden = self.norm(hidden)
        if return_tokens:
            return (hidden[0], rows, hidden[1:])
        return (hidden[0], rows)


class VisualDenstanglingPrototype(nn.Module):
    def __init__(
        self,
        num_queries,
        query_dim,
        return_intermediate=False,
        extra_layer=None,
        num_extra_layers=1,
    ):
        super().__init__()
        args = extra_layer.copy()
        layer_type = args.pop("type")
        extra_encoder_layer = _MODULES[layer_type](**args)
        self.extra_encoder_layers = _get_clones(extra_encoder_layer, num_extra_layers)
        self.return_intermediate = return_intermediate
        self.vis_query_embed = nn.Embedding(num_queries, query_dim)
        self.text_query_embed = nn.Embedding(num_queries, query_dim)
        self.prototypelearner = PrototypeLearner(num_tokens=2048, decay=0.4)

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward(
        self,
        img_feat,
        img_key_padding_mask=None,
        pos=None,
        word_feat=None,
        word_key_padding_mask=None,
        projected_disentangled_lang=None,
        h=20,
        w=20,
    ):
        (hw, bs, c) = img_feat.shape
        for layer in self.extra_encoder_layers:
            img_feat = layer(
                img_feat,
                img_key_padding_mask,
                pos,
                word_feat,
                word_key_padding_mask,
                None,
            )
        img_feat_srcs = img_feat.chunk(2, dim=-1)
        dis_img = img_feat_srcs[1]
        prototype_out = self.prototypelearner(dis_img, h, w)
        dis_img_vd = prototype_out["embedded_pt"]
        if dis_img_vd.dim() == 4:
            if dis_img_vd.shape[0] == bs:
                dis_img_vd = dis_img_vd.flatten(2).permute(2, 0, 1).contiguous()
            elif dis_img_vd.shape[1] == bs:
                if dis_img_vd.shape[-1] == 1:
                    dis_img_vd = dis_img_vd[..., 0].contiguous()
                else:
                    dis_img_vd = dis_img_vd.mean(dim=-1).contiguous()
            else:
                raise RuntimeError(
                    f"[embedded_pt] unexpected shape: {tuple(dis_img_vd.shape)}"
                )
        elif dis_img_vd.dim() != 3:
            raise RuntimeError(
                f"[embedded_pt] unexpected dim: {dis_img_vd.dim()} shape={tuple(dis_img_vd.shape)}"
            )
        (hw2, bs2, c2) = dis_img_vd.shape
        if hw2 != hw:
            hw = hw2
        if bs2 != bs:
            raise RuntimeError(f"[embedded_pt] batch mismatch: {bs2} vs {bs}")
        if h * w != hw:
            side = int(round(math.sqrt(hw)))
            if side * side == hw:
                (h, w) = (side, side)
            else:
                raise RuntimeError(
                    f"[VisualDenstanglingPrototype] hw={hw} but h*w={h * w} not match and not square."
                )
        lang = projected_disentangled_lang
        if lang is None:
            lang = dis_img_vd.new_ones((bs, c2, 1, 1))
        elif lang.dim() == 2:
            lang = lang[:, :, None, None]
        elif lang.dim() == 3:
            lang = lang[:, :, :, None]
        elif lang.dim() == 4:
            pass
        else:
            lang = lang.view(bs, -1, 1, 1)
        dis_map = dis_img_vd.permute(1, 2, 0).contiguous().view(bs, c2, h, w)
        x_map = torch.tanh(dis_map) * torch.tanh(lang)
        x_multi_modal = x_map.flatten(2).permute(2, 0, 1).contiguous()
        return x_multi_modal


class DiscriminativeFeatEncLayer(nn.Module):
    def __init__(
        self,
        d_model,
        img2text_attn_args=None,
        img_query_with_pos=True,
        discrimination_coef_settings=None,
    ):
        super().__init__()
        args = img2text_attn_args.copy()
        self.img2text_attn = MULTIHEAD_ATTNS[args.pop("type")](**args)
        self.img_query_with_pos = img_query_with_pos
        self.text_proj = MLP(**discrimination_coef_settings["text_proj"])
        self.img_proj = MLP(**discrimination_coef_settings["img_proj"])
        self.tf_pow = discrimination_coef_settings.get("pow")
        self.tf_scale = Parameter(
            torch.Tensor([discrimination_coef_settings.get("scale")])
        )
        self.tf_sigma = Parameter(
            torch.Tensor([discrimination_coef_settings.get("sigma")])
        )
        self.norm_img = nn.LayerNorm(d_model)

    def with_pos_embed(self, tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward(
        self,
        img_feat,
        img_key_padding_mask,
        img_pos,
        word_feat,
        word_key_padding_mask,
        word_pos=None,
    ):
        orig_img_feat = img_feat
        img_query = img_feat + img_pos if self.img_query_with_pos else img_feat
        F_s = self.img2text_attn(
            query=img_query,
            key=self.with_pos_embed(word_feat, word_pos),
            value=word_feat,
            key_padding_mask=word_key_padding_mask,
        )[0]
        text_embed = self.text_proj(F_s)
        img_embed = self.img_proj(img_feat)
        dis_coef = (
            F.normalize(img_embed, p=2, dim=-1) * F.normalize(text_embed, p=2, dim=-1)
        ).sum(dim=-1, keepdim=True)
        dis_coef = self.tf_scale * torch.exp(
            -(1 - dis_coef).pow(self.tf_pow) / (2 * self.tf_sigma**2)
        )
        fuse_img_feat = self.norm_img(img_feat) * dis_coef
        return torch.cat([orig_img_feat, fuse_img_feat], dim=-1)


_MODULES = {
    "VisualDenstanglingPrototype": VisualDenstanglingPrototype,
    "DiscriminativeFeatEncLayer": DiscriminativeFeatEncLayer,
}


def build_bbox_regression(args):
    return BboxRegression(args.model_config["decoder"])


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


MULTIHEAD_ATTNS = {"MultiheadAttention": nn.MultiheadAttention}


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        if num_layers > 0:
            h = [hidden_dim] * (num_layers - 1)
            self.layers = nn.ModuleList(
                (nn.Linear(n, k) for (n, k) in zip([input_dim] + h, h + [output_dim]))
            )
        else:
            self.layers = nn.ModuleList([])

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


def position_embedding_sine(
    num_pos_feats=64,
    temperature=10000,
    normalize=False,
    scale=None,
    x_range=[-24, 24],
    y_range=[-24, 24],
    device=None,
):
    if scale is not None and normalize is False:
        raise ValueError("normalize should be True if scale is passed")
    if scale is None:
        scale = 2 * math.pi
    x_embed = torch.arange(x_range[0], x_range[1] + 1, device=device)
    y_embed = torch.arange(y_range[0], y_range[1] + 1, device=device)
    if normalize:
        eps = 1e-06
        y_embed = y_embed / (y_embed[-1] + eps) * scale
        x_embed = x_embed / (x_embed[-1] + eps) * scale
    dim_t = torch.arange(num_pos_feats, dtype=torch.float32, device=device)
    dim_t = temperature ** (2 * (dim_t // 2) / num_pos_feats)
    pos_x = x_embed[:, None] / dim_t
    pos_y = y_embed[:, None] / dim_t
    pos_x = torch.stack((pos_x[:, 0::2].sin(), pos_x[:, 1::2].cos()), dim=-1).flatten(1)
    pos_y = torch.stack((pos_y[:, 0::2].sin(), pos_y[:, 1::2].cos()), dim=-1).flatten(1)
    return (pos_x, pos_y)
