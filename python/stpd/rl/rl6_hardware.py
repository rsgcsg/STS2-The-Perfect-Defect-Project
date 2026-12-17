"""Dense device specifications. Measured bandwidth is optional, never inferred."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Hardware:
    name: str
    bf16_tflops: float
    hbm_peak: float
    hbm_copy: float | None
    nominal_gib: int

    def check(self, label: str, total_bytes: int) -> None:
        if (
            self.name.upper() not in label.upper().replace("-", " ").split()
            or "MIG" in label.upper()
            or not self.nominal_gib - 2 <= total_bytes / 2**30 <= self.nominal_gib + 1
        ):
            raise ValueError(
                f"Expected full {self.name} {self.nominal_gib} GiB, got {label} {total_bytes}"
            )


DEVICES = {
    "a100": Hardware("a100", 312, 1.5552e12, 1.377e12, 40),
    "a30": Hardware("a30", 165, 933e9, None, 24),
}


def current() -> Hardware:
    return DEVICES[os.environ.get("FC_RL6_HARDWARE", "a100")]


if __name__ == "__main__":
    import json

    import torch

    spec = current()
    if torch.cuda.device_count() != 3:
        raise ValueError("Expected three visible GPUs")
    evidence = []
    for index in range(3):
        gpu = torch.cuda.get_device_properties(index)
        spec.check(gpu.name, gpu.total_memory)
        evidence.append(dict(index=index, name=gpu.name, total_bytes=gpu.total_memory))
    print(json.dumps(evidence))
