# SPDX-FileCopyrightText: 2025 Battelle Memorial Institute
# SPDX-License-Identifier: BSD-2-Clause
"""The runner's suite-wide rules: the score convention and staged execution."""

from __future__ import annotations

import math

import hybridlane as hqml
import numpy as np
import pytest

from hyqbench.core import Benchmark, Family
from hyqbench.core.runner import run_benchmark

STEP = 0.25
"""Displacement applied per stage by the toy benchmarks."""


class _Displaced(Benchmark):
    """One qumode displaced ``size`` times; scores whatever it is told to."""

    name = "toy_displaced"
    family = Family.STATE_PREP
    default_cutoff = 16

    def __init__(self, size: int = 1, *, fixed_score: float = 0.5) -> None:
        super().__init__(size, fixed_score=fixed_score)

    def prepare(self) -> None:
        for _ in range(self.size):
            hqml.Displacement(STEP, 0.0, wires="m")

    def observables(self):
        return {"x": lambda: hqml.expval(hqml.QuadX("m"))}

    def score(self, measured) -> float:  # noqa: ARG002
        return self.params["fixed_score"]


class _Staged(_Displaced):
    """Measures ``<x>`` after every displacement, one stage per step."""

    name = "toy_staged"

    def observables(self):
        obs = {"x": lambda: hqml.expval(hqml.QuadX("m"))}
        for s in range(self.size):
            obs[f"x@{s}"] = lambda: hqml.expval(hqml.QuadX("m"))
        return obs

    def stage_of(self, key: str):
        return int(key.split("@")[1]) if "@" in key else None

    def prepare_stage(self, stage) -> None:
        if stage is None:
            self.prepare()
            return
        hqml.Rotation(0.0, wires="m")  # register the qumode at stage 0
        for _ in range(stage):
            hqml.Displacement(STEP, 0.0, wires="m")


class TestScoreConvention:
    """Every score is a finite number in [0, 1], 0 worst and 1 best."""

    @pytest.mark.parametrize("value", [0.0, 0.37, 1.0])
    def test_in_range_scores_pass_through(self, value):
        assert run_benchmark(_Displaced(fixed_score=value), metrics=[]).score == value

    @pytest.mark.parametrize("value", [-0.01, 1.01, 2.0, math.nan, math.inf])
    def test_out_of_range_scores_raise(self, value):
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            run_benchmark(_Displaced(fixed_score=value), metrics=[])


class TestStages:
    def test_default_stage_is_the_prepared_circuit(self):
        bench = _Displaced(3)
        assert bench.stage_of("x") is None
        result = run_benchmark(bench, metrics=[])
        assert float(np.real(result.measured["x"])) == pytest.approx(np.sqrt(2) * 3 * STEP)

    def test_unknown_stage_is_rejected_by_default(self):
        with pytest.raises(ValueError, match="no stage"):
            _Displaced(1).prepare_stage(0)

    def test_each_stage_runs_its_own_circuit(self):
        """``<x>`` after s displacements of ``STEP`` is ``sqrt(2) s STEP``."""
        result = run_benchmark(_Staged(4), metrics=[])
        for s in range(4):
            got = float(np.real(result.measured[f"x@{s}"]))
            assert got == pytest.approx(np.sqrt(2) * s * STEP, abs=1e-9)
        assert float(np.real(result.measured["x"])) == pytest.approx(np.sqrt(2) * 4 * STEP)

    def test_structural_metrics_describe_the_full_circuit(self):
        """Stages change what is measured, not the circuit the metrics describe."""
        bench = _Staged(4)
        assert len(bench.circuit().operations) == 4
