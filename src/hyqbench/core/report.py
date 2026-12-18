# SPDX-FileCopyrightText: 2025 Battelle Memorial Institute
# SPDX-License-Identifier: BSD-2-Clause
r"""Turning results into machine-readable files, tables and plots.

Reports flag invalid runs rather than dropping them, since a run that hit its
Fock truncation is itself a finding. Anything derived from the numbers, such as
a radar plot, leaves invalid runs out by default.
"""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .result import BenchmarkResult

# Phase-space coordinates for `wigner_plot`: (axis scale relative to the
# quadratures, x label, y label, colorbar label). alpha = (x + ip)/sqrt(2).
WIGNER_AXES: dict[str, tuple[float, str, str, str]] = {
    "quadrature": (1.0, "x", "p", "W(x, p)"),
    "alpha": (2**-0.5, r"Re $\alpha$", r"Im $\alpha$", r"W(Re $\alpha$, Im $\alpha$)"),
}

RADAR_KEYS = (
    "num_qubits",
    "num_qumodes",
    "depth",
    "total_gates",
    "hybrid_gates",
    "stellar_rank",
)
"""Default radar axes: the structural shape of a circuit, plus non-Gaussianity."""


def to_json(results: Iterable[BenchmarkResult], path: str | Path | None = None) -> str:
    """Serialize results as JSON, optionally writing them to ``path``."""
    payload = json.dumps([r.as_dict() for r in results], indent=2)
    if path is not None:
        Path(path).write_text(payload)
    return payload


def _flatten(value: Any, prefix: str) -> dict[str, Any]:
    """Flatten nested metric values into ``prefix.key`` columns."""
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            out |= _flatten(v, f"{prefix}.{k}")
        return out
    if isinstance(value, list | tuple):
        return {prefix: ";".join(str(v) for v in value)}
    return {prefix: value}


def to_csv(results: Iterable[BenchmarkResult], path: str | Path | None = None) -> str:
    """Serialize results as CSV, one row per run, optionally writing to ``path``.

    Nested metric values are flattened into dotted column names, and the union
    of every row's columns forms the header.
    """
    rows: list[dict[str, Any]] = []
    for r in results:
        row: dict[str, Any] = {
            "benchmark": r.spec.name,
            "instance": r.spec.instance_id,
            "family": str(r.spec.family),
            "size": r.spec.size,
            "size_label": r.spec.size_label,
            "score": r.score,
            "device": r.device,
            "cutoff": r.cutoff,
            "shots": r.shots,
            "runtime_s": r.runtime_s,
            "valid": r.valid,
            "warnings": " | ".join(r.warnings),
        }
        for name, value in r.metrics.items():
            row |= _flatten(value, name)
        rows.append(row)

    header: list[str] = []
    for row in rows:
        header.extend(k for k in row if k not in header)

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=header, restval="")
    writer.writeheader()
    writer.writerows(rows)
    payload = buf.getvalue()
    if path is not None:
        Path(path).write_text(payload)
    return payload


def summary_table(results: Sequence[BenchmarkResult]) -> str:
    """Render results as a fixed-width table for the terminal."""
    if not results:
        return "No results."

    headers = ("benchmark", "size", "score", "device", "cutoff", "valid")
    rows = [
        (
            r.spec.name,
            f"{r.spec.size_label}={r.spec.size}",
            f"{r.score:.4f}",
            r.device,
            str(r.cutoff),
            "yes" if r.valid else "NO",
        )
        for r in results
    ]
    widths = [max(len(headers[i]), *(len(row[i]) for row in rows)) for i in range(len(headers))]
    line = "  ".join(h.ljust(w) for h, w in zip(headers, widths, strict=True))
    out: list[str] = [line, "  ".join("-" * w for w in widths)]
    out += ["  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)) for row in rows]

    invalid = [r for r in results if not r.valid]
    if invalid:
        out.append("")
        out.append(f"{len(invalid)} run(s) flagged invalid:")
        out += [f"  {r.spec.instance_id}: {w}" for r in invalid for w in r.warnings]
    return "\n".join(out)


def radar_plot(
    results: Sequence[BenchmarkResult],
    keys: Sequence[str] = RADAR_KEYS,
    *,
    include_invalid: bool = False,
    title: str = "HyQBench circuit characterization",
    ax: Any = None,
) -> Any:
    """Plot results as a radar chart, each axis normalized to its own maximum.

    Args:
        results: The runs to plot.
        keys: Which metrics to use as axes. Missing metrics count as 0.
        include_invalid: Whether to plot runs flagged invalid.
        title: Plot title.
        ax: An existing polar axes to draw on; one is created otherwise.

    Returns:
        The matplotlib axes drawn on.

    Raises:
        ImportError: If matplotlib is not installed.
        ValueError: If no plottable results remain.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "Radar plots need matplotlib. Install it with `pip install 'hyqbench[plots]'`."
        ) from exc
    import numpy as np

    shown = [r for r in results if include_invalid or r.valid]
    if not shown:
        raise ValueError("No valid results to plot; pass include_invalid=True to override.")

    values = np.array([[float(_scalar(r.metrics.get(k, 0.0))) for k in keys] for r in shown])
    peaks = np.where(values.max(axis=0) == 0, 1.0, values.max(axis=0))
    normalized = values / peaks

    angles = np.linspace(0, 2 * np.pi, len(keys), endpoint=False)
    closed_angles = np.concatenate([angles, angles[:1]])

    if ax is None:
        _fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"polar": True})
    for row, result in zip(normalized, shown, strict=True):
        closed = np.concatenate([row, row[:1]])
        ax.plot(closed_angles, closed, label=result.spec.instance_id)
        ax.fill(closed_angles, closed, alpha=0.15)

    ax.set_xticks(angles)
    ax.set_xticklabels(list(keys))
    ax.set_yticklabels([])
    ax.set_title(title)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1))
    return ax


def _scalar(value: Any) -> float:
    """Reduce a possibly-nested metric value to one number for plotting."""
    if isinstance(value, Mapping):
        numbers = [_scalar(v) for v in value.values()]
        return max(numbers) if numbers else 0.0
    if isinstance(value, list | tuple):
        return float(max(value)) if value else 0.0
    if isinstance(value, bool):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def wigner_plot(
    benchmark: Any,
    wire: Any = None,
    *,
    device: str | None = None,
    cutoff: int | None = None,
    points: int = 200,
    title: str | None = None,
    colorbar: bool = True,
    ax: Any = None,
    axes: str = "quadrature",
) -> Any:
    r"""Plot a qumode's Wigner function.

    The Wigner function is *signed*, and its negative regions are the whole
    point — they are what no classical phase-space distribution can have. So it
    is drawn on a **diverging** colormap with limits set symmetrically about
    zero, which puts :math:`W = 0` exactly on the neutral midpoint. Asymmetric
    limits would shift the neutral colour off zero and make a merely small
    positive region read as negative.

    Two coordinate systems are offered:

    * ``"quadrature"`` (default): :math:`(x, p)` in hybridlane's standard units,
      :math:`\hat{x} = (a + a^\dagger)/\sqrt{2}`, :math:`\hbar = 1`. These are
      the units every ``QuadX``/``QuadP`` measurement in the suite reports, so a
      coherent state :math:`|\alpha\rangle` sits at :math:`x = \sqrt{2}\,\mathrm{Re}\,\alpha`.
    * ``"alpha"``: :math:`(\mathrm{Re}\,\alpha, \mathrm{Im}\,\alpha)`, with
      :math:`\alpha = (x + ip)/\sqrt{2}`, so :math:`|\alpha\rangle` sits at
      :math:`\alpha` itself. Both axes are divided by :math:`\sqrt{2}` and
      :math:`W` is multiplied by the Jacobian 2, so it still integrates to 1.
      This matches QuTiP's ``wigner(..., g=2)``.

    Args:
        benchmark: The benchmark whose output state to plot.
        wire: Which qumode. Defaults to the benchmark's first.
        device: Backend to simulate on. Defaults to the suite's default.
        cutoff: Fock truncation. Defaults to the benchmark's.
        points: Grid resolution per axis.
        title: Plot title. A sensible one is derived when omitted.
        colorbar: Whether to draw the colorbar, which is this plot's legend.
        ax: An existing axes to draw on; one is created otherwise.
        axes: ``"quadrature"`` for :math:`(x, p)` or ``"alpha"`` for
            :math:`(\mathrm{Re}\,\alpha, \mathrm{Im}\,\alpha)`.

    Returns:
        The matplotlib axes drawn on.

    Raises:
        ImportError: If matplotlib is not installed.
        ValueError: If the benchmark has no qumodes, or ``axes`` is unknown.
    """
    if axes not in WIGNER_AXES:
        raise ValueError(f"axes must be one of {sorted(WIGNER_AXES)}, got {axes!r}")
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "Wigner plots need matplotlib. Install it with `pip install 'hyqbench[plots]'`."
        ) from exc
    import numpy as np

    from .context import MetricContext
    from .device import DEFAULT_DEVICE
    from .metrics.cv import wigner_grid

    ctx = MetricContext(benchmark, device=device or DEFAULT_DEVICE, cutoff=cutoff)
    qumodes = list(ctx.qumode_wires)
    if not qumodes:
        raise ValueError(f"{benchmark!r} has no qumodes to plot")
    target = qumodes[0] if wire is None else wire

    axis, w, _cell = wigner_grid(ctx, target, points)
    scale, xlabel, ylabel, wlabel = WIGNER_AXES[axes]
    # alpha = (x + ip)/sqrt(2): shrink both axes, and scale W by the Jacobian
    # (1/scale^2) so the plotted density still integrates to 1.
    axis = axis * scale
    w = w / scale**2

    # Symmetric limits put W = 0 on the colormap's neutral midpoint.
    extent = float(np.max(np.abs(w)))
    if ax is None:
        _fig, ax = plt.subplots(figsize=(5.0, 4.2))

    mesh = ax.pcolormesh(
        axis,
        axis,
        w,
        cmap="RdBu_r",
        vmin=-extent,
        vmax=extent,
        shading="auto",
        rasterized=True,
    )
    ax.set_aspect("equal")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(
        title
        if title is not None
        else f"{benchmark.spec.instance_id}  —  {wlabel} on qumode {target!r}"
    )
    for spine in ax.spines.values():
        spine.set_alpha(0.3)
    ax.tick_params(length=3, labelsize=9)

    if colorbar:
        cbar = ax.figure.colorbar(mesh, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(wlabel, fontsize=9)
        cbar.ax.tick_params(labelsize=8)
    return ax
