# SPDX-FileCopyrightText: 2025 Battelle Memorial Institute
# SPDX-License-Identifier: BSD-2-Clause
r"""Helpers for turning measurements into a score in :math:`[0, 1]`.

Every benchmark's :meth:`~hyqbench.core.benchmark.Benchmark.score` returns a
number on the same scale, which is what lets a state-preparation benchmark and
a variational one sit in the same table. These are the conversions the suite's
benchmarks reach for; a new benchmark should prefer one of these over
inventing its own normalization.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

ArrayLike = Sequence[float] | np.ndarray
"""Anything numpy can read as a 1-D float array."""


def clamp01(value: float) -> float:
    """Clip ``value`` into :math:`[0, 1]`.

    Scores are allowed to come out a hair outside the interval through
    floating-point noise or shot noise; they are not allowed to leave it.
    """
    return float(min(max(value, 0.0), 1.0))


def real(value: Any) -> float:
    r"""Cast an expectation value to a plain float.

    Expectation values of Hermitian observables come back as numpy complex
    with a zero imaginary part, and ``float(complex(x, 0.0))`` raises
    :class:`TypeError` in Python regardless of how zero the imaginary part is.
    """
    return float(np.real(value))


def classical_fidelity(p: ArrayLike, q: ArrayLike) -> float:
    r"""Return the Bhattacharyya overlap :math:`\left(\sum_i \sqrt{p_i q_i}\right)^2`.

    The classical analogue of state fidelity, for comparing a sampled
    distribution against a closed-form one.
    """
    p_arr = np.asarray(p, dtype=float)
    q_arr = np.asarray(q, dtype=float)
    return clamp01(float(np.sum(np.sqrt(np.clip(p_arr * q_arr, 0.0, None))) ** 2))


def hellinger_distance(p: ArrayLike, q: ArrayLike) -> float:
    r"""Return the Hellinger distance between two distributions."""
    p_arr = np.asarray(p, dtype=float)
    q_arr = np.asarray(q, dtype=float)
    diff = np.sqrt(np.clip(p_arr, 0.0, None)) - np.sqrt(np.clip(q_arr, 0.0, None))
    return clamp01(float(np.sqrt(0.5 * np.sum(diff**2))))


def normalize_counts(counts: Mapping[Any, int], order: Sequence[Any]) -> np.ndarray:
    """Turn a counts mapping into a probability vector ordered by ``order``."""
    total = sum(counts.values())
    if total == 0:
        return np.zeros(len(order), dtype=float)
    return np.array([counts.get(k, 0) / total for k in order], dtype=float)


def approximation_ratio(energy: float, optimum: float, worst: float | None = None) -> float:
    r"""Score a minimization against its known optimum.

    Args:
        energy: The energy actually reached.
        optimum: The global minimum, scoring 1.
        worst: The energy scoring 0. Defaults to twice the gap above the
            optimum, so a run that misses by the gap's width scores 0.5.

    Returns:
        1 at the optimum, falling linearly to 0 at ``worst``.
    """
    if worst is None:
        worst = optimum + 2.0 * abs(optimum) if optimum else 1.0
    span = worst - optimum
    if span == 0:
        return 1.0 if energy <= optimum else 0.0
    return clamp01(1.0 - (energy - optimum) / span)


def expectation_score(measured: float, ideal: float, floor: float = -1.0) -> float:
    r"""Score an expectation value against its ideal, rescaled onto :math:`[0, 1]`.

    Args:
        measured: The measured expectation value.
        ideal: The value a perfect run gives.
        floor: The value scoring 0, by default the opposite extreme of a Pauli
            expectation.

    Returns:
        1 when ``measured`` equals ``ideal``, 0 at ``floor``.
    """
    span = ideal - floor
    if span == 0:
        return 1.0
    return clamp01((measured - floor) / span)


def stabilizer_score(value: float) -> float:
    r"""Score a stabilizer expectation value, clipping at 0.

    Deliberately *not* the :math:`(1 + x)/2` rescaling used for a fidelity
    read off an ancilla. A stabilizer expectation is already 1 for a perfect
    code state and 0 for one carrying no stabilizer information at all, so
    clipping preserves that reading. Rescaling would hand a state with zero
    stabilizer expectation a score of 0.5, implying half credit for nothing.
    """
    return clamp01(real(value))
