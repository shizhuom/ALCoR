"""The state dict alone cannot distinguish readout layers or context policies."""

from dataclasses import asdict
from pathlib import Path

import torch

from .config import Config

# Checkpoints written before token refinement store only these settings.
REQUIRED = {"attention_layers", "vwf", "refinement"}


def save(path, model, epoch, **extra):
    path = Path(path)
    payload = dict(
        format="alcor-v1",
        config=asdict(model.config),
        epoch=epoch,
        model=model.state_dict(),
        **extra,
    )
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def load(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != "alcor-v1":
        raise ValueError("Expected an ALCoR checkpoint containing model settings")
    names = set(payload["config"])
    if not REQUIRED <= names <= set(Config.__dataclass_fields__):
        raise ValueError("Incomplete or unsupported ALCoR configuration")
    return Config(**payload["config"]), payload
