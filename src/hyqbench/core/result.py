# SPDX-FileCopyrightText: 2025 Battelle Memorial Institute
# SPDX-License-Identifier: BSD-2-Clause
r"""The record one benchmark run produces.

A result carries the score, the raw measured values, the closed-form
reference, whichever metrics were computed, and the execution settings needed
to reproduce it. It also carries a validity verdict: a run whose Fock
truncation was too tight for the state it prepared is marked invalid, so a
cutoff-limited number cannot be mistaken for a physical one.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .benchmark import BenchmarkSpec


def _jsonable(value: Any) -> Any:
    """Convert numpy scalars, arrays and nested containers into plain Python."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag}
    if isinstance(value, np.ndarray):
        return [_jsonable(v) for v in value.tolist()]
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, str | bytes):
        return value.decode() if isinstance(value, bytes) else value
    if isinstance(value, Sequence):
        return [_jsonable(v) for v in value]
    return value


@dataclass
class BenchmarkResult:
    """One benchmark execution and everything needed to interpret it.

    Attributes:
        spec: Which benchmark instance was run.
        score: The benchmark's score in :math:`[0, 1]`, 1 being perfect.
        measured: Raw values of the benchmark's observables.
        ideal: Closed-form reference values, empty if none exists.
        metrics: Computed metric values, keyed by metric name.
        device: The PennyLane device the run executed on.
        cutoff: The Fock truncation used.
        shots: Shot count, or ``None`` for an analytic run.
        runtime_s: Wall-clock execution time in seconds.
        valid: False when a warning casts doubt on the numbers, e.g. the Fock
            truncation was too tight. Reports must not treat an invalid run as
            a measurement of the physics.
        warnings: Human-readable reasons the run may be untrustworthy.
    """

    spec: BenchmarkSpec
    score: float
    measured: dict[str, Any] = field(default_factory=dict)
    ideal: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    device: str = ""
    cutoff: int | None = None
    shots: int | None = None
    runtime_s: float = 0.0
    valid: bool = True
    warnings: tuple[str, ...] = ()

    def warn(self, message: str, *, invalidates: bool = False) -> None:
        """Attach a warning, optionally marking the whole run invalid."""
        self.warnings = (*self.warnings, message)
        if invalidates:
            self.valid = False

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable view of this result."""
        return {
            "spec": self.spec.as_dict(),
            "score": self.score,
            "measured": _jsonable(self.measured),
            "ideal": _jsonable(self.ideal),
            "metrics": _jsonable(self.metrics),
            "device": self.device,
            "cutoff": self.cutoff,
            "shots": self.shots,
            "runtime_s": self.runtime_s,
            "valid": self.valid,
            "warnings": list(self.warnings),
        }

    def to_json(self, **kwargs: Any) -> str:
        """Serialize this result as a JSON string."""
        kwargs.setdefault("indent", 2)
        return json.dumps(self.as_dict(), **kwargs)

    def __str__(self) -> str:
        """One-line summary with the score and validity verdict."""
        flag = "" if self.valid else "  [INVALID]"
        return f"{self.spec.instance_id}: score={self.score:.4f}{flag}"
