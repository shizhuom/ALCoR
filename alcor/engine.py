"""Shared training and evaluation routines for single-process and torchrun jobs."""

import json
import random
from dataclasses import asdict

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from .checkpoint import save
from .data import loader, pixels, to_device
from .model import losses
from .refinement import box_iou

THRESHOLDS = {"testA": 0.70, "testB": 0.50}


def log(text, path=None):
    print(text, flush=True)
    if path is not None:
        with path.open("a", encoding="utf-8") as stream:
            print(text, file=stream)


def optimizers(model):
    slow, fast = [], []
    for name, param in model.stage1.named_parameters():
        if not param.requires_grad:
            continue
        text = any(
            part in name
            for part in ("bert", "textmodel", "lstm", "language", "transcp_text")
        )
        visual = name.startswith(("backbone.", "trans_encoder.", "input_proj."))
        (slow if text or visual else fast).append(param)
    groups = [dict(params=slow, lr=1e-5), dict(params=fast, lr=1e-4)]
    opts = [torch.optim.AdamW(groups, lr=1e-4, weight_decay=1e-4)]
    if model.stage2 is not None:
        opts.append(
            torch.optim.AdamW(model.stage2.parameters(), lr=1e-4, weight_decay=0.01)
        )
    return opts


def train_epoch(net, model, dl, opts, device, gen, epoch, rank, world, path):
    net.train()
    dl.sampler.set_epoch(epoch - 1)
    amp = device.type == "cuda"
    token = model.config.refinement == "token"
    extra = "gate" if token else "jitter_fraction"
    # The reference schedule starts a fresh scaler each epoch.
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    totals = torch.zeros(4, dtype=torch.float64, device=device)
    skipped = [0] * len(opts)
    for step, batch in enumerate(dl, 1):
        inputs, t = to_device(batch, device)
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=amp):
            out = net(*inputs, gt=t["bbox"], generator=gen)
            terms, loss = losses(out, t["bbox"])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at epoch {epoch}, batch {step}")
        scaler.scale(loss).backward()
        # The refinement objective must never rescale localization gradients.
        for i, (opt, module, limit) in enumerate(
            zip(opts, (model.stage1, model.stage2), (0.1, 1.0))
        ):
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(module.parameters(), limit)
            if not torch.isfinite(norm):
                if not amp:
                    raise FloatingPointError(f"Non-finite gradient in stage {i + 1}")
                skipped[i] += 1
            scaler.step(opt)
        scaler.update()
        totals[0] += terms["auxiliary"].detach()
        totals[1] += terms["stage1"].detach()
        if model.stage2 is not None:
            totals[2] += terms["stage2"].detach()
            totals[3] += out["gate" if token else "jitter"].float().mean()
        if rank == 0 and (step == 1 or step % 10 == 0 or step == len(dl)):
            log(
                f"epoch {epoch} batch {step}/{len(dl)} loss {loss.item():.6f} lr {opts[0].param_groups[-1]['lr']:.2g} skipped {skipped}",
                path,
            )
    if rank == 0 and any(count == len(dl) for count in skipped):
        log(
            "Warning: AMP skipped an entire optimizer for this epoch. Check gradient scaling.",
            path,
        )
    if world > 1:
        dist.all_reduce(totals)
    values = (totals / (world * len(dl))).tolist()
    keys = (
        ["auxiliary", "stage1", "stage2", extra]
        if model.stage2 is not None
        else ["auxiliary", "stage1"]
    )
    return dict(zip(keys, values))


def gather_rows(local, count, world):
    if world == 1:
        return local
    # DistributedSampler strides by rank and pads the final partial group.
    copies = [torch.empty_like(local) for _ in range(world)]
    dist.all_gather(copies, local)
    return torch.stack(copies, dim=1).flatten(0, 1)[:count]


def metrics(samples, threshold):
    """Per-split accuracy uses a strict IoU threshold. All reported rates are percentages."""
    result = {}
    for key, box in samples.items():
        if key == "gt":
            continue
        iou = box_iou(box, samples["gt"])
        hits = iou > threshold
        result[key] = dict(
            n=len(iou),
            hits=hits.sum().item(),
            acc=100 * hits.double().mean().item(),
            miou=100 * iou.mean().item(),
            threshold=threshold,
        )
    return result


@torch.no_grad()
def evaluate(model, tests, device, world):
    model.eval()
    stages = ["stage1"] if model.stage2 is None else ["stage1", "stage2"]
    token = model.config.refinement == "token"
    report = {name: {} for name in stages}
    samples = {}
    for split, dl in tests.items():
        chunks, traces = [], []
        for batch in dl:
            inputs, t = to_device(batch, device)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                out = model(*inputs, diagnostics=True)
            coords = [t["orig_bbox"].double()]
            coords.extend(pixels(out["pred_boxes_" + name][:, 0], t) for name in stages)
            chunks.append(torch.stack(coords, 1))
            if token:
                traces.append(torch.cat([out["gate"], out["region"]], 1).double())
        rows = gather_rows(torch.cat(chunks), len(dl.dataset), world)
        if not torch.isfinite(rows).all():
            raise FloatingPointError(f"Non-finite predictions on {split}")
        samples[split] = {
            k: rows[:, i].contiguous().cpu() for i, k in enumerate(["gt", *stages])
        }
        for stage, values in metrics(samples[split], THRESHOLDS[split]).items():
            report[stage][split] = values
        if token:
            # Mean gate value and number of region cells at each update step.
            trace = gather_rows(torch.cat(traces), len(dl.dataset), world).mean(0)
            gate, cells = trace.chunk(2)
            report["stage2"][split].update(
                gate=gate.tolist(), region_cells=cells.tolist()
            )
    for row in report.values():
        row["joint"] = (row["testA"]["acc"] + row["testB"]["acc"]) / 2
        row["mean_iou"] = (row["testA"]["miou"] + row["testB"]["miou"]) / 2
    return report, samples


def snapshot(device, gen, world):
    # Store NumPy's state as plain Python values for weights_only loading.
    kind, keys, *extra = np.random.get_state()
    local = dict(
        cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        gen=gen.get_state(),
        random=random.getstate(),
        numpy=(kind, keys.tolist(), *extra),
    )
    if world == 1:
        return [local]
    states = [None] * world
    dist.all_gather_object(states, local)
    return states


def restore(state, device, gen):
    torch.set_rng_state(state["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)
    gen.set_state(state["gen"])
    random.setstate(state["random"])
    kind, keys, *rest = state["numpy"]
    np.random.set_state((kind, np.array(keys, dtype=np.uint32), *rest))


def run(args, model, device, rank, world, payload):
    folder = args.output
    if rank == 0 and folder:
        folder.mkdir(parents=True, exist_ok=True)
    tests = {split: loader(args, split, rank, world) for split in THRESHOLDS}
    final = model.config.final
    if args.command == "evaluate":
        report, samples = evaluate(model, tests, device, world)
        if rank == 0:
            result = dict(
                epoch=payload["epoch"],
                final=final,
                config=asdict(model.config),
                results=report,
            )
            log(json.dumps(result, indent=2))
            if folder:
                (folder / "metrics.json").write_text(
                    json.dumps(result, indent=2) + "\n"
                )
                torch.save(samples, folder / "predictions.pt")
        return

    training = loader(args, "train", rank, world)
    net = model
    if world > 1:
        net = DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=True,
        )
    opts = optimizers(model)
    schedulers = [
        torch.optim.lr_scheduler.MultiStepLR(opt, [90], gamma=0.1) for opt in opts
    ]
    gen = torch.Generator(device=device).manual_seed(31081 + rank)
    setup = dict(
        world=world,
        device=device.type,
        seed=args.seed,
        batch_size=args.batch_size,
        workers=args.workers,
    )
    start, best = 0, -1.0
    if payload is not None:
        if payload.get("setup") != setup or "optimizers" not in payload:
            raise ValueError(
                "Resume requires latest.pt and matching device, ranks, seed, workers and batch size"
            )
        for opt, scheduler, state, schedule in zip(
            opts, schedulers, payload["optimizers"], payload["schedulers"], strict=True
        ):
            opt.load_state_dict(state)
            scheduler.load_state_dict(schedule)
        start, best = payload["epoch"], payload["best"]
        restore(payload["rng"][rank], device, gen)
        payload.clear()
    if start >= args.epochs:
        raise ValueError("--epochs must exceed the saved epoch")
    if rank == 0:
        log(
            json.dumps(dict(config=asdict(model.config), final=final, **setup)),
            folder / "train.log",
        )
    for epoch in range(start + 1, args.epochs + 1):
        stats = train_epoch(
            net,
            model,
            training,
            opts,
            device,
            gen,
            epoch,
            rank,
            world,
            folder / "train.log",
        )
        for scheduler in schedulers:
            scheduler.step()
        report, _ = evaluate(model, tests, device, world)
        rng = snapshot(device, gen, world)
        if rank == 0:
            score = report[final]["joint"]
            if score > best:
                best = score
                save(folder / "best.pt", model, epoch)
            if epoch == args.epochs or epoch % 10 == 0 or epoch in args.save_epochs:
                save(folder / f"epoch_{epoch:04d}.pt", model, epoch)
            save(
                folder / "latest.pt",
                model,
                epoch,
                setup=setup,
                rng=rng,
                best=best,
                optimizers=[o.state_dict() for o in opts],
                schedulers=[s.state_dict() for s in schedulers],
            )
            record = dict(
                epoch=epoch, train=stats, final=final, results=report, best_joint=best
            )
            log(json.dumps(record), folder / "epoch.log")
        if world > 1:
            dist.barrier()
