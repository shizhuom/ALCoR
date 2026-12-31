"""One command-line interface for training and applying ALCoR."""

import argparse
import json
import os
import random
import sys
from contextlib import redirect_stdout
from pathlib import Path

from .config import Config, parse_layers


def parser():
    root = argparse.ArgumentParser(
        prog="python -m alcor",
        description="Attention Locates, Context Refines in Pathology Visual Grounding",
    )
    cmds = root.add_subparsers(dest="command", required=True)
    train = cmds.add_parser(
        "train", help="Train the localizer and refinement head together"
    )
    evaluate = cmds.add_parser("evaluate", help="Evaluate both PathVG splits")
    predict = cmds.add_parser(
        "predict", help="Ground one expression and three knowledge sentences"
    )
    for cmd in (train, evaluate, predict):
        cmd.add_argument(
            "--vocab", type=Path, required=True, help="BERT-base-uncased vocab.txt"
        )
        cmd.add_argument(
            "--device",
            choices=("cpu", "cuda"),
            default=None,
            help="Defaults to CUDA when available",
        )
    for cmd in (train, evaluate):
        cmd.add_argument(
            "--images",
            type=Path,
            required=True,
            help="Directory of original image files",
        )
        cmd.add_argument(
            "--splits",
            type=Path,
            required=True,
            help="Directory of refpath_*.pth annotations",
        )
        cmd.add_argument("--workers", type=int, default=16)
        cmd.add_argument(
            "--batch-size", type=int, default=16, help="Examples per process"
        )
        cmd.add_argument(
            "--output",
            type=Path,
            required=cmd is train,
            help="Run folder for logs and checkpoints or evaluation output",
        )
    train.add_argument(
        "--detr", type=Path, help="DETR-R50 checkpoint for initialization"
    )
    train.add_argument(
        "--bert",
        type=Path,
        help="BERT-base-uncased pytorch_model.bin for initialization",
    )
    train.add_argument(
        "--epochs", type=int, default=150, help="Total epochs including resumed epochs"
    )
    train.add_argument("--seed", type=int, default=3407)
    train.add_argument(
        "--save-epochs",
        type=int,
        nargs="+",
        default=[143],
        help="Additional model checkpoints to retain",
    )
    train.add_argument("--resume", type=Path, help="Training state from latest.pt")
    opts = train.add_argument_group(
        "ALCoR architecture (read from checkpoint when resuming)"
    )
    opts.add_argument(
        "--vwf",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Visual-word fusion (default on)",
    )
    opts.add_argument(
        "--attention-layers",
        type=parse_layers,
        metavar="LAYERS",
        help="One-based layer, comma-separated list (default 4,5,6) or none",
    )
    opts.add_argument(
        "--refinement",
        choices=("token", "context", "inside", "none"),
        help="Gated REG updates, expanded RoI (default), inside-only auxiliary head, or no head",
    )
    opts.add_argument(
        "--steps", type=int, help="REG updates for --refinement token (default 2)"
    )
    opts.add_argument(
        "--region-threshold",
        type=float,
        help="Fraction of the attention peak that enters the region (default 0.5)",
    )
    opts.add_argument(
        "--region-dilation",
        type=int,
        help="Cells added around the region (default 1), 0 keeps the target only",
    )
    for cmd in (evaluate, predict):
        cmd.add_argument(
            "--weights",
            required=True,
            type=Path,
            help="ALCoR checkpoint with model configuration",
        )
    predict.add_argument("--image", type=Path, required=True)
    predict.add_argument("--expression", required=True)
    predict.add_argument("--knowledge", nargs=3, required=True)
    return root


def architecture(args, saved=None):
    kwargs = {
        k: v
        for k, v in vars(args).items()
        if k in Config.__dataclass_fields__ and v is not None
    }
    if saved is None:
        return Config(**kwargs)
    for k, v in kwargs.items():
        if v != getattr(saved, k):
            raise ValueError(f"Option {k} conflicts with the saved model configuration")
    return saved


def main():
    cli = parser()
    args = cli.parse_args()
    train = args.command == "train"
    if train:
        if args.resume and (args.detr or args.bert):
            cli.error(
                "Resume already includes pretrained parameters. Omit --detr and --bert"
            )
        if not args.resume and not (args.detr and args.bert):
            cli.error("Fresh training needs --detr and --bert")
        if args.epochs < 1:
            cli.error("--epochs must be positive")
        if not args.resume and args.output.exists() and any(args.output.iterdir()):
            cli.error("Choose an empty --output directory for a new training run")
    if args.command != "predict" and (args.batch_size < 1 or args.workers < 0):
        cli.error("Batch size must be positive and workers nonnegative")

    import numpy as np
    import torch
    import torch.distributed as dist

    from .checkpoint import load

    # Keep third-party import messages out of prediction JSON.
    with redirect_stdout(sys.stderr):
        from .model import ALCoR

    rank = int(os.getenv("RANK", "0"))
    world = int(os.getenv("WORLD_SIZE", "1"))
    if args.command == "predict" and world != 1:
        cli.error("Use one process for predict")
    args.device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device("cpu")
    if args.device == "cuda":
        device = torch.device("cuda", int(os.getenv("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
    seed = args.seed if train else 3407
    torch.manual_seed(seed + rank)
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    checkpoint = args.resume if train else args.weights
    saved, payload = load(checkpoint) if checkpoint else (None, None)
    config = architecture(args, saved)
    model = ALCoR(config, seed=seed)
    if payload is None:
        model.stage1.initialize(args.detr, args.bert)
    else:
        model.load_state_dict(payload.pop("model"), strict=True)
    model.to(device)
    if hasattr(model.stage2, "vision") and args.device == "cuda":
        model.stage2.vision.to(memory_format=torch.channels_last)
    if args.command == "predict":
        from .data import Prepare, pixels, to_device

        sample = Prepare(args.vocab)(args.image, args.expression, args.knowledge)
        batch = torch.utils.data.default_collate([sample])
        inputs, meta = to_device(batch, device)
        model.eval()
        with (
            torch.no_grad(),
            torch.autocast(device.type, enabled=args.device == "cuda"),
        ):
            pred = model(*inputs)["pred_boxes"]
        print(
            json.dumps(
                dict(stage=config.final, box_xyxy=pixels(pred[:, 0], meta)[0].tolist()),
                allow_nan=False,
            )
        )
        return
    from .engine import run

    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        run(args, model, device, rank, world, payload)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
