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

    def __post_init__(self):
        if type(self.vwf) is not bool or self.refinement not in (
            "context",
            "inside",
            "none",
        ):
            raise ValueError("Invalid VWF or refinement setting")
        layers = tuple(self.attention_layers)
        if any(type(i) is not int or not 1 <= i <= 6 for i in layers) or len(
            set(layers)
        ) != len(layers):
            raise ValueError("Use distinct attention layers in 1..6")
        object.__setattr__(self, "attention_layers", layers)

    @property
    def final(self):
        return "stage2" if self.refinement == "context" else "stage1"

    @property
    def readout(self):
        if len(self.attention_layers) == 1:
            return self.attention_layers[0]
        return self.attention_layers or None
