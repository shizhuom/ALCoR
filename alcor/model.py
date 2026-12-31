"""ALCoR localization, training-only auxiliary decoder and context refinement."""

from types import SimpleNamespace

import torch
import torch.nn.functional as F
from pytorch_pretrained_bert.modeling import BertConfig, BertModel
from torch import nn

from ._decoder_config import MODEL_CONFIG
from .attention import AttentionAlignHead, WordGuidedFusion, fuse_reg_attn
from .backbone import build_backbone
from .box_ops import box_cxcywh_to_xyxy, box_pair_giou
from .common import NestedTensor
from .config import Config
from .refinement import RefinementHead, objective, online_boxes, pooled
from .token_update import TokenRefiner
from .transcp_text import build_LSTMBert
from .transcp_visual import MLP, build_bbox_regression
from .transformer import build_visual_encoder


class Localizer(nn.Module):
    """Independent REG decoders read the shared image and language features."""

    def __init__(self, config):
        super().__init__()
        args = SimpleNamespace(
            hidden_dim=256,
            dropout=0.1,
            nheads=8,
            dim_feedforward=2048,
            enc_layers=6,
            pre_norm=False,
            lr_bert=1e-5,
            bert_output_layers=12,
            model_config=MODEL_CONFIG,
        )
        self.readout = config.readout
        self.expose_tokens = config.refinement == "token"
        self.backbone = build_backbone(args)
        self.trans_encoder = build_visual_encoder(args)
        self.input_proj = nn.Conv2d(2048, 256, 1)
        self.bert = BertModel(BertConfig(30522))
        self.bert_proj = nn.Linear(768, 256)
        self.textmodel = build_LSTMBert(args, bert_model=self.bert)
        self.auxiliary_decoder = build_bbox_regression(args)
        self.main_decoder = build_bbox_regression(args)
        self.bbox_embed = MLP(256, 256, 4, 3)
        self.lstm_proj = nn.Linear(self.textmodel.num_channels, 256)
        fusion = WordGuidedFusion(
            dim=256, nheads=8, dropout=0.1, ffn_dim=None, gate_init=-4.0
        )
        self.fusion = fusion if config.vwf else None
        self.aah_head = (
            AttentionAlignHead(dim=256, temperature=0.5, max_offset_cells=1.0)
            if self.readout
            else None
        )

    def initialize(self, detr, bert):
        """Load all pretrained encoder tensors locally before training."""
        state = torch.load(bert, map_location="cpu", weights_only=True)
        keys = {
            name.removeprefix("bert.")
            .replace(".gamma", ".weight")
            .replace(".beta", ".bias"): v
            for name, v in state.items()
            if not name.startswith("cls.")
        }
        self.bert.load_state_dict(keys, strict=True)
        state = torch.load(detr, map_location="cpu", weights_only=True)["model"]
        for prefix, module in [
            ("backbone", self.backbone),
            ("transformer", self.trans_encoder),
            ("input_proj", self.input_proj),
        ]:
            module.load_state_dict(
                {k: state[f"{prefix}.{k}"] for k in module.state_dict()}, strict=True
            )

    def forward(self, image, mask, ids, pads, r0, p0, r1, p1, r2, p2):
        features = self.backbone[0](NestedTensor(image, mask))
        c3, c5 = features["c3"].tensors, features["c5"]
        src, padding = c5.decompose()
        position = self.backbone[1](c5).to(src.dtype)
        img, spatial_mask, pos = self.trans_encoder(
            self.input_proj(src), padding, position
        )
        grid_mask = spatial_mask if spatial_mask is not None else padding
        h, w = (grid_mask if grid_mask.ndim == 3 else src).shape[-2:]
        pad = grid_mask.flatten(1)
        tokens = torch.cat((ids, r0, r1, r2), dim=1)
        text_pad = torch.cat((pads, p0, p1, p2), dim=1)
        phrase, text = self.textmodel(NestedTensor(tokens, text_pad))
        words, word_pad = text.decompose()
        words = self.bert_proj(words).permute(1, 0, 2)
        word_pad = word_pad.flatten(1)
        language = self.lstm_proj(phrase)[:, :, None, None]
        main_words = words
        if self.fusion is not None:
            main_words = self.fusion(
                img_tokens=img,
                word_tokens=words,
                word_pad_mask=word_pad,
                img_pad_mask=pad,
            )

        # Preserve decoder dropout order. Only the main branch reads VWF features.
        def decode(decoder, text, **options):
            decoded = decoder(
                img,
                pad,
                pos,
                text,
                word_pad,
                language,
                h,
                w,
                reg_attn_layer=self.readout,
                **options,
            )
            return self.read_box(decoded, pad, h, w)

        auxiliary = None
        if self.training:
            auxiliary, *_ = decode(self.auxiliary_decoder, words)
        if self.expose_tokens:
            box, reg, prob, image = decode(
                self.main_decoder, main_words, return_tokens=True
            )
            state = dict(
                reg=reg,
                prob=prob,
                image=image.transpose(0, 1),
                position=self.main_decoder.v_pos_embed.weight[1:],
                valid=~pad.bool(),
                h=h,
                w=w,
            )
            return box, reg, c3, auxiliary, state
        box, reg = decode(self.main_decoder, main_words)
        return box, reg, c3, auxiliary

    def read_box(self, decoded, pad, h, w):
        if self.readout is None:
            reg = decoded
            return self.bbox_embed(reg).sigmoid(), reg
        reg, prob, *image = decoded
        valid = ~pad.bool()
        if isinstance(self.readout, tuple):
            prob = fuse_reg_attn(prob, valid, self.aah_head.eps)
        box = self.box_from_map(reg, prob, valid, h, w)
        return (box, reg, prob, *image) if image else (box, reg)

    def box_from_map(self, reg, prob, valid, h, w):
        """Center from the attention map and offset, width and height from REG."""
        box, _, _ = self.aah_head(reg, prob, valid, self.bbox_embed(reg), h, w)
        return box


class ALCoR(nn.Module):
    def __init__(self, config=Config(), seed=3407):
        super().__init__()
        self.config = config
        self.stage1 = Localizer(config)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            if config.refinement == "none":
                self.stage2 = None
            elif config.refinement == "token":
                self.stage2 = TokenRefiner(
                    config.steps, config.region_threshold, config.region_dilation
                )
            else:
                self.stage2 = RefinementHead(config.refinement == "context")

    def forward(self, image, mask, *text, gt=None, generator=None, diagnostics=False):
        """Return normalized cxcywh predictions. Evaluation accepts image and text only."""
        if gt is not None and not self.training:
            raise ValueError("Evaluation accepts predictions only")
        box, reg, c3, auxiliary, *state = self.stage1(image, mask, *text)
        result = {"pred_boxes_stage1": box[:, None]}
        if self.training:
            result["pred_boxes_auxiliary"] = auxiliary[:, None]
        if self.config.refinement == "token":
            # Every step reuses the box head of stage 1. Ground truth is not an input.
            (state,) = state
            grid = (state["valid"], state["h"], state["w"])
            history, gate, region = self.stage2(**state)
            steps = [self.stage1.box_from_map(r, p, *grid) for r, p in history]
            result["pred_boxes_steps"] = torch.stack(steps, dim=1)
            result["pred_boxes_stage2"] = steps[-1][:, None]
            result["gate"] = gate
            result["region"] = region
        elif self.stage2 is not None and (
            self.config.final == "stage2" or self.training or diagnostics
        ):
            proposal = box.detach().float()
            if gt is not None:
                if generator is None:
                    raise ValueError("Training jitter needs a dedicated generator")
                proposal, jitter = online_boxes(proposal, gt, generator)
                result["jitter"] = jitter
            roi = pooled(c3.detach(), mask, proposal[:, None])[:, 0]
            if roi.is_cuda:
                roi = roi.half().contiguous(memory_format=torch.channels_last)
            with torch.autocast(
                device_type=roi.device.type, dtype=torch.bfloat16, enabled=roi.is_cuda
            ):
                refined = self.stage2(roi, reg.detach(), proposal)
            result["pred_boxes_stage2"] = refined[:, None]
        result["pred_boxes"] = result["pred_boxes_" + self.config.final]
        return result


def losses(outputs, gt):
    """Preserve the per-term reduction order of the localization objective."""
    terms = {}
    weighted = []
    for name in ("stage1", "auxiliary"):
        box = outputs["pred_boxes_" + name][:, 0]
        l1 = F.l1_loss(box, gt, reduction="none").sum() / len(gt)
        giou = (
            1 - box_pair_giou(box_cxcywh_to_xyxy(box), box_cxcywh_to_xyxy(gt))
        ).sum() / len(gt)
        weighted.extend((5 * l1, 2 * giou))
        terms[name] = weighted[-2] + weighted[-1]
    if "pred_boxes_steps" in outputs:
        # Average over steps, so the total loss weight matches the other settings.
        steps = outputs["pred_boxes_steps"]
        with torch.autocast(device_type=gt.device.type, enabled=False):
            terms["stage2"] = objective(
                steps.flatten(0, 1).float(),
                gt.float().repeat_interleave(steps.shape[1], dim=0),
            )
        weighted.append(terms["stage2"])
    elif "pred_boxes_stage2" in outputs:
        with torch.autocast(device_type=gt.device.type, enabled=False):
            terms["stage2"] = objective(
                outputs["pred_boxes_stage2"][:, 0].float(), gt.float()
            )
        weighted.append(terms["stage2"])
    return terms, sum(weighted)
