# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
# Adapted for ALCoR from PCRP and its dependencies. See NOTICE.
"""Feature grids and their masks."""

from typing import NamedTuple

from torch import Tensor


class NestedTensor(NamedTuple):
    tensors: Tensor
    mask: Tensor

    def decompose(self):
        return self.tensors, self.mask
