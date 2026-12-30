"""PathVG data and reversible 768-pixel preprocessing."""

from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from transformers import BertTokenizer

from .refinement import xy
from .transforms import TEST, TRAIN, Compose


def pixels(boxes, target):
    """Map normalized padded cxcywh to clipped xyxy on the original image."""
    x = xy(boxes.float()) * target["size"].flip(1).repeat(1, 2)
    y = (x - target["dxdy"].repeat(1, 2)).clamp_min(0) / target["ratio"].flip(1).repeat(
        1, 2
    )
    return torch.minimum(y, target["orig_size"].flip(1).repeat(1, 2)).double()


class Prepare:
    def __init__(self, vocab, train=False):
        self.tokenizer = BertTokenizer(vocab_file=str(vocab), do_lower_case=True)
        self.transform = Compose(TRAIN if train else TEST)

    def tokenize(self, text):
        tokens = self.tokenizer.tokenize(text.strip())[:126]
        ids = self.tokenizer.convert_tokens_to_ids(["[CLS]", *tokens, "[SEP]"])
        padded = torch.tensor(ids + [0] * (128 - len(ids)), dtype=torch.long)
        return padded, torch.arange(128) < len(ids)

    def __call__(self, path, expression, knowledge, box=None):
        if (
            not isinstance(expression, str)
            or not isinstance(knowledge, (list, tuple))
            or len(knowledge) != 3
            or not all(isinstance(t, str) for t in knowledge)
        ):
            raise ValueError(
                "Each example requires an expression and three knowledge strings"
            )
        with Image.open(path) as image:
            image = image.convert("RGB")
        # An unlabeled image only needs the geometry metadata of the resize.
        bbox = (
            torch.zeros(4) if box is None else torch.as_tensor(box, dtype=torch.float32)
        )
        target = dict(
            phrase=expression.lower(),
            knowledge=[t.lower() for t in knowledge],
            bbox=bbox,
            orig_bbox=bbox.clone(),
        )
        image, target = self.transform(image, target)
        text = [target.pop("phrase"), *target.pop("knowledge")]
        inputs = [image, target.pop("mask")]
        for sentence in text:
            inputs.extend(self.tokenize(sentence))
        if box is None:
            target.pop("orig_bbox")
            target.pop("bbox")
        return inputs, target


class PathVG(Dataset):
    def __init__(self, images, splits, vocab, split):
        self.images = Path(images)
        self.prepare = Prepare(vocab, split == "train")
        self.records = torch.load(
            Path(splits) / f"refpath_{split}.pth", map_location="cpu", weights_only=True
        )
        if not self.records:
            raise ValueError(f"Empty split {split}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        path, _, box, expression, _, knowledge = self.records[index]
        bbox = torch.tensor(box, dtype=torch.float32)
        bbox[2:] += bbox[:2]
        return self.prepare(self.images / Path(path).name, expression, knowledge, bbox)


def loader(args, split, rank, world):
    data = PathVG(args.images, args.splits, args.vocab, split)
    train = split == "train"
    sampler = DistributedSampler(
        data, num_replicas=world, rank=rank, shuffle=train, drop_last=train
    )
    dl = DataLoader(
        data,
        batch_size=args.batch_size,
        sampler=sampler,
        drop_last=train,
        num_workers=args.workers,
        pin_memory=args.device == "cuda",
        generator=None if train else torch.Generator().manual_seed(123),
    )
    if not len(dl):
        raise ValueError("Reduce the batch size or use a larger training split")
    return dl


def to_device(batch, device):
    inputs, target = batch
    return (
        [t.to(device, non_blocking=True) for t in inputs],
        {k: v.to(device, non_blocking=True) for k, v in target.items()},
    )
