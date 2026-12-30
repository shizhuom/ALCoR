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
