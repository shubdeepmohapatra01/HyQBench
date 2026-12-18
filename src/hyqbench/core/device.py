# SPDX-FileCopyrightText: 2025 Battelle Memorial Institute
# SPDX-License-Identifier: BSD-2-Clause
r"""Device construction, normalized across hybridlane's backends.

The suite talks about a single ``cutoff`` and lets this module translate it,
because the backends disagree on the spelling: ``default.hybrid`` takes
``fock_level`` while ``bosonicqiskit.hybrid`` takes ``max_fock_level``, and
only the latter insists the truncation be a power of two.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pennylane as qml

DEFAULT_DEVICE = "default.hybrid"
"""The backend benchmarks run on unless the caller names another.

``default.hybrid`` is hybridlane's newer pure-Python device. It is analytic,
supports backpropagation, and places no power-of-two constraint on the Fock
truncation, which makes it both the better default and cheap enough to use
throughout the test suite.
"""

BQ_DEVICE = "bosonicqiskit.hybrid"
"""The Bosonic Qiskit backend, for cross-checking against an independent simulator."""

_CUTOFF_KWARG: dict[str, str] = {
    "default.hybrid": "fock_level",
    "bosonicqiskit.hybrid": "max_fock_level",
}

_POWER_OF_TWO_ONLY = frozenset({"bosonicqiskit.hybrid"})


def cutoff_kwarg(device: str) -> str:
    """Return the keyword ``device`` spells its Fock truncation with."""
    try:
        return _CUTOFF_KWARG[device]
    except KeyError:
        known = ", ".join(sorted(_CUTOFF_KWARG))
        raise KeyError(f"Unknown device {device!r}. Known devices: {known}") from None


def validate_cutoff(device: str, cutoff: int) -> None:
    """Check ``cutoff`` is usable on ``device``.

    Raises:
        ValueError: If the cutoff is non-positive, or is not a power of two on
            a backend that only supports those.
    """
    if cutoff <= 0:
        raise ValueError(f"cutoff must be positive, got {cutoff}")
    if device in _POWER_OF_TWO_ONLY and cutoff & (cutoff - 1):
        raise ValueError(
            f"{device} only supports Fock truncations that are powers of two, "
            f"got {cutoff}. Pick one of 2, 4, 8, 16, 32, 64, 128, 256, ..."
        )


def make_device(device: str = DEFAULT_DEVICE, cutoff: int = 256, **kwargs: Any) -> Any:
    """Build a hybridlane device with a normalized Fock truncation.

    Args:
        device: A hybridlane device name, e.g. ``"bosonicqiskit.hybrid"``.
        cutoff: The Fock truncation, passed under whichever keyword the
            backend expects.
        **kwargs: Further device keyword arguments, passed through untouched.

    Returns:
        The constructed PennyLane device.
    """
    validate_cutoff(device, cutoff)
    kwargs[cutoff_kwarg(device)] = cutoff
    return qml.device(device, **kwargs)


@contextmanager
def graph_decomposition(enabled: bool = True) -> Iterator[None]:
    """Run a block with PennyLane's graph-based decomposition toggled.

    Benchmarks define custom gates whose decompositions are registered with
    :func:`pennylane.add_decomps`, and those are only expanded into native
    bosonic gates when graph-based decomposition is on. Without it, execution
    fails with ``DeviceError: Unsupported hybrid operation ...``. The previous
    setting is restored on exit, so importing this suite does not quietly
    change how the rest of a session decomposes circuits.
    """
    with qml.decomposition.toggle_graph_ctx(enabled):
        yield


def decompose_tape(tape: Any, device: str = DEFAULT_DEVICE, cutoff: int = 256) -> Any:
    """Expand ``tape`` into the gates ``device`` will really execute.

    Runs the device's own preprocessing, so the result is the native gate set
    rather than a guess at one. Graph-based decomposition is enabled for the
    expansion, since that is how a benchmark's registered decompositions get
    applied.

    Args:
        tape: The logical tape to expand.
        device: The backend whose native gate set to target.
        cutoff: Fock truncation for the device.

    Returns:
        The decomposed tape.
    """
    with graph_decomposition():
        dev = make_device(device, cutoff=cutoff)
        program, _config = dev.preprocess()
        tapes, _postprocess = program([tape])
    return tapes[0]
