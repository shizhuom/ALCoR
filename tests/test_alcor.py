"""Offline regression tests. No external images or pretrained weights required."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image
from torch import nn

from alcor.__main__ import architecture, parser
from alcor.attention import AttentionAlignHead, fuse_reg_attn
from alcor.checkpoint import load, save
from alcor.config import Config, parse_layers
from alcor.data import pixels
from alcor.engine import metrics
from alcor.model import ALCoR, losses
from alcor.refinement import RefinementHead, correct, online_boxes
from alcor.token_update import TokenRefiner, attention_region
from alcor.transforms import RandomHorizontalFlip


class Settings(unittest.TestCase):
    def parse(self, *args):
        return parser().parse_args(
            [
                "train",
                "--images",
                "i",
                "--splits",
                "s",
                "--vocab",
                "v",
                "--output",
                "o",
                *args,
            ]
        )

    def test_default_and_ablations(self):
        self.assertEqual(architecture(self.parse()), Config((4, 5, 6), True, "context"))
        self.assertEqual(Config().final, "stage2")
        for layer in range(1, 7):
            opt = architecture(
                self.parse("--attention-layers", str(layer), "--refinement", "inside")
            )
            self.assertEqual(opt.readout, layer)
            self.assertEqual(opt.final, "stage1")
        for vwf in (True, False):
            opt = architecture(
                self.parse(
                    "--attention-layers",
                    "none",
                    "--refinement",
                    "inside",
                    "--vwf" if vwf else "--no-vwf",
                )
            )
            self.assertEqual(opt, Config((), vwf, "inside"))
            self.assertIsNone(opt.readout)
        self.assertEqual(
            architecture(self.parse("--refinement", "inside")).readout, (4, 5, 6)
        )

    def test_invalid_layers(self):
        for value in ("", "0", "-1", "7", "4,4", "2,", "none,3", "abc"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_layers(value)

    def test_checkpoint_binds_readout(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pt"
            model = nn.Linear(1, 1)
            model.config = Config((4,), True, "inside")
            save(path, model, 12)
            config, state = load(path)
            self.assertEqual(state["epoch"], 12)
            self.assertEqual(architecture(self.parse(), config), model.config)
            with self.assertRaises(ValueError):
                architecture(self.parse("--attention-layers", "5"), config)
            torch.save(model.state_dict(), path)
            with self.assertRaises(ValueError):
                load(path)

    def test_checkpoint_without_token_settings(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "old.pt"
            config = dict(attention_layers=(4, 5, 6), vwf=True, refinement="context")
            torch.save(dict(format="alcor-v1", config=config, epoch=143), path)
            self.assertEqual(load(path)[0], Config())
            del config["vwf"]
            torch.save(dict(format="alcor-v1", config=config, epoch=143), path)
            with self.assertRaises(ValueError):
                load(path)

    def test_token_settings(self):
        opt = architecture(self.parse("--refinement", "token"))
        self.assertEqual(
            (opt.steps, opt.region_threshold, opt.region_dilation), (2, 0.5, 1)
        )
        self.assertEqual(opt.final, "stage2")
        opt = architecture(
            self.parse(
                *"--refinement token --steps 3 --region-threshold 0.3 --region-dilation 0".split()
            )
        )
        self.assertEqual(
            (opt.steps, opt.region_threshold, opt.region_dilation), (3, 0.3, 0)
        )
        for bad in (
            dict(refinement="token", attention_layers=()),
            dict(steps=0),
            dict(region_threshold=0.0),
            dict(region_dilation=-1),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Config(**bad)


class Readout(unittest.TestCase):
    def test_per_layer_normalization_and_mask(self):
        rows = torch.tensor([[[2.0, 0.0, 40.0], [0.0, 4.0, 20.0]]], requires_grad=True)
        valid = torch.tensor([[True, True, False]])
        prob = fuse_reg_attn(rows, valid)
        torch.testing.assert_close(prob, torch.tensor([[0.5, 0.5, 0.0]]))
        center = AttentionAlignHead().attn_center(prob, valid, 1, 3)
        torch.testing.assert_close(center, torch.tensor([[1 / 3, 0.5]]))
        center.sum().backward()
        self.assertGreater(rows.grad.abs().sum().item(), 0)
        self.assertEqual(rows.grad[..., 2].abs().sum().item(), 0)

    def test_detached_refinement_and_bounds(self):
        head = RefinementHead(True)
        box = torch.tensor([[0.5, 0.5, 0.2, 0.3]], requires_grad=True)
        roi = torch.randn(1, 512, 16, 16, requires_grad=True)
        reg = torch.randn(1, 256, requires_grad=True)
        pred = head(roi, reg, box)
        torch.testing.assert_close(pred, box, rtol=0, atol=0)
        pred.sum().backward()
        self.assertTrue(all(t.grad is None for t in [box, roi, reg]))
        self.assertGreater(head.out.weight.grad.abs().sum().item(), 0)
        narrow = correct(box, torch.tensor([[100.0, 100.0, -100.0, -100.0]]))
        torch.testing.assert_close(narrow[:, 2:], 0.2 * box[:, 2:])
        _, jitter = online_boxes(
            box, box.detach() + 1, torch.Generator().manual_seed(1)
        )
        self.assertTrue(jitter.item())

    def test_inside_mask(self):
        head = RefinementHead(False)
        nn.init.normal_(head.out.weight)
        roi = torch.randn(1, 512, 16, 16)
        reg = torch.randn(1, 256)
        box = torch.tensor([[0.2, 0.6, 0.2, 0.3]])
        masked = roi.masked_fill(~head.inside, 30.0)
        torch.testing.assert_close(head(roi, reg, box), head(masked, reg, box))

    def test_disable_refinement(self):
        box = torch.tensor([[0.5, 0.5, 0.2, 0.3]])
        with patch("alcor.model.Localizer") as localizer:
            localizer.return_value.return_value = (box, None, None, box)
            model = ALCoR(Config(refinement="none"))
            self.assertIsNone(model.stage2)
            output = model(None, None, gt=box)
            terms, total = losses(output, box)
            self.assertEqual(set(terms), {"stage1", "auxiliary"})
            self.assertEqual(total.item(), 0.0)
            model.eval()
            with self.assertRaises(ValueError):
                model(None, None, gt=box)

    def test_attention_region(self):
        prob = torch.zeros(1, 25)
        prob[0, 12], prob[0, 13], prob[0, 0], prob[0, 24] = 0.4, 0.2, 0.1, 5.0
        valid = torch.ones(1, 25, dtype=torch.bool)
        valid[0, 24] = False  # The padded cell must neither set the peak nor enter.
        valid[0, 8] = False
        core = attention_region(prob, valid, 5, 5, 0.5, 0)
        self.assertEqual(core.nonzero()[:, 1].tolist(), [12, 13])
        wide = attention_region(prob, valid, 5, 5, 0.5, 1)
        self.assertEqual(
            wide.nonzero()[:, 1].tolist(), [6, 7, 9, 11, 12, 13, 14, 16, 17, 18, 19]
        )

    def token_inputs(self):
        torch.manual_seed(0)
        valid = torch.ones(2, 36, dtype=torch.bool)
        valid[1, 30:] = False
        prob = torch.rand(2, 36).masked_fill(~valid, 0)
        return dict(
            reg=torch.randn(2, 256, requires_grad=True),
            prob=(prob / prob.sum(-1, keepdim=True)).requires_grad_(),
            image=torch.randn(2, 36, 256, requires_grad=True),
            position=torch.randn(36, 256, requires_grad=True),
            valid=valid,
            h=6,
            w=6,
        )

    def test_token_update_starts_from_previous_map(self):
        state = self.token_inputs()
        history, gate, region = TokenRefiner(steps=2)(**state)
        self.assertEqual((len(history), gate.shape, region.shape), (2, (2, 2), (2, 2)))
        for _, prob in history:
            torch.testing.assert_close(prob, state["prob"].detach())
        torch.testing.assert_close(gate, torch.full((2, 2), 0.0179862))

    def test_token_update_learns_and_moves_the_map(self):
        state = self.token_inputs()
        head = TokenRefiner(steps=2)
        for update in head.updates:
            nn.init.normal_(update.query.weight, std=0.1)
        history, _, _ = head(**state)
        prob = history[-1][1]
        torch.testing.assert_close(prob.sum(-1), torch.ones(2))
        self.assertEqual(prob[1, 30:].abs().sum().item(), 0)
        self.assertGreater((prob - state["prob"]).abs().max().item(), 1e-4)
        # Each map is a fixed prior for the next step, so every step needs its own loss.
        sum(
            (p * torch.randn(2, 36)).sum() + (r * torch.randn(2, 256)).sum()
            for r, p in history
        ).backward()
        for name in ("reg", "image", "position"):
            self.assertGreater(state[name].grad.abs().sum().item(), 0)
        self.assertIsNone(state["prob"].grad)
        for name, param in head.named_parameters():
            with self.subTest(name=name):
                self.assertGreater(param.grad.abs().sum().item(), 0)

    def test_token_loss_averages_steps(self):
        gt = torch.tensor([[0.5, 0.5, 0.2, 0.3], [0.4, 0.4, 0.2, 0.2]])
        off = gt + torch.tensor([0.1, 0.0, 0.0, 0.0])
        single = dict(pred_boxes_stage1=gt[:, None], pred_boxes_auxiliary=gt[:, None])
        single["pred_boxes_stage2"] = off[:, None]
        steps = dict(single, pred_boxes_steps=torch.stack([gt, off], 1))
        half, _ = losses(steps, gt)
        full, _ = losses(single, gt)
        torch.testing.assert_close(half["stage2"], full["stage2"] / 2)

    def test_full_model_with_token_updates(self):
        model = ALCoR(Config(refinement="token"))
        n = 2
        mask = torch.zeros(n, 768, 768, dtype=torch.bool)
        mask[1, 600:] = True
        text = []
        for _ in range(4):
            keep = (torch.arange(128) < 20).long().expand(n, -1)
            text += [torch.randint(1, 1000, (n, 128)) * keep, keep]
        gt = torch.tensor([[0.5, 0.5, 0.2, 0.3], [0.4, 0.4, 0.2, 0.2]])
        image = torch.randn(n, 3, 768, 768)
        out = model(image, mask, *text, gt=gt)
        self.assertEqual(out["pred_boxes_steps"].shape, (n, 2, 4))
        terms, total = losses(out, gt)
        self.assertEqual(set(terms), {"stage1", "auxiliary", "stage2"})
        total.backward()
        for name, param in model.stage2.named_parameters():
            self.assertIsNotNone(param.grad, name)
        model.eval()
        with torch.no_grad():
            out = model(image, mask, *text)
        torch.testing.assert_close(out["pred_boxes"], out["pred_boxes_stage2"])

    def test_flip_knowledge_and_expression(self):
        target = dict(
            bbox=torch.tensor([0.0, 0.0, 3.0, 4.0]),
            phrase="left lesion",
            knowledge=["right", "upper left", "center"],
        )
        _, target = RandomHorizontalFlip(p=1)(Image.new("RGB", (10, 10)), target)
        self.assertEqual(target["phrase"], "right lesion")
        self.assertEqual(target["knowledge"], ["left", "upper right", "center"])
        self.assertEqual(target["bbox"].tolist(), [7.0, 0.0, 10.0, 4.0])

    def test_geometry_and_strict_threshold(self):
        target = dict(
            size=torch.tensor([[768.0, 768.0]]),
            orig_size=torch.tensor([[384.0, 768.0]]),
            dxdy=torch.tensor([[0.0, 192.0]]),
            ratio=torch.ones(1, 2),
        )
        gt = pixels(torch.tensor([[0.5, 0.5, 1.0, 0.5]]), target)
        self.assertEqual(gt.tolist(), [[0.0, 0.0, 768.0, 384.0]])
        half = gt.clone()
        half[:, 2] /= 2
        values = metrics({"gt": gt, "stage1": half, "stage2": gt}, 0.5)
        self.assertEqual(values["stage1"]["hits"], 0)
        self.assertEqual(values["stage2"]["hits"], 1)


if __name__ == "__main__":
    unittest.main()
