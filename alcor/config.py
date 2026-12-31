"""Public model options. Layer numbers are one-based."""

from dataclasses import dataclass


def parse_layers(value: str) -> tuple[int, ...]:
    if value.strip().lower() == "none":
        return ()
    try:
        layers = tuple(int(item) for item in value.split(","))
    except ValueError as exc:
        raise ValueError("Use 'none' or comma-separated layers in 1..6") from exc
    if len(set(layers)) != len(layers) or any(i < 1 or i > 6 for i in layers):
        raise ValueError("Use distinct attention layers in 1..6")
    return layers


@dataclass(frozen=True)
class Config:
    attention_layers: tuple[int, ...] = (4, 5, 6)
    vwf: bool = True
    refinement: str = "context"
    # The next three settings are read only by refinement="token".
    steps: int = 2
    region_threshold: float = 0.5
    region_dilation: int = 1

    def __post_init__(self):
        if type(self.vwf) is not bool or self.refinement not in (
            "token",
            "context",
            "inside",
            "none",
        ):
            raise ValueError("Invalid VWF or refinement setting")
        if type(self.steps) is not int or self.steps < 1:
            raise ValueError("Use at least one token update step")
        if not 0 < self.region_threshold <= 1:
            raise ValueError("Use a region threshold in (0, 1]")
        if type(self.region_dilation) is not int or self.region_dilation < 0:
            raise ValueError("Use a nonnegative region dilation in cells")
        layers = tuple(self.attention_layers)
        if any(type(i) is not int or not 1 <= i <= 6 for i in layers) or len(
            set(layers)
        ) != len(layers):
            raise ValueError("Use distinct attention layers in 1..6")
        object.__setattr__(self, "attention_layers", layers)
        if self.refinement == "token" and not layers:
            raise ValueError("Token refinement needs at least one attention layer")

    @property
    def final(self):
        return "stage2" if self.refinement in ("token", "context") else "stage1"

    @property
    def readout(self):
        if len(self.attention_layers) == 1:
            return self.attention_layers[0]
        return self.attention_layers or None
