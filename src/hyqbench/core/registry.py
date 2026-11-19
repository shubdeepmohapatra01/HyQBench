# SPDX-FileCopyrightText: 2025 Battelle Memorial Institute
# SPDX-License-Identifier: BSD-2-Clause
r"""The benchmark registry.

Benchmarks announce themselves with the :func:`register` decorator, which
gives the suite one place to enumerate what exists::

    >>> from hyqbench import list_benchmarks, get_benchmark
    >>> "cat_state" in list_benchmarks()
    True
    >>> bench = get_benchmark("cat_state", size=4)

``size`` is required rather than defaulted, because a benchmark's size is the
axis every scaling plot is drawn against and silently picking one for the
caller makes two runs look comparable when they are not. Use
:func:`default_sizes` to get the sizes a benchmark is known to behave well at.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from types import MappingProxyType
from typing import Any, TypeVar

from .benchmark import Benchmark, Family

_B = TypeVar("_B", bound=Benchmark)

_REGISTRY: dict[str, type[Benchmark]] = {}
_SIZES: dict[str, tuple[int, ...]] = {}


def register(name: str, *, sizes: tuple[int, ...] = ()) -> Callable[[type[_B]], type[_B]]:
    """Register a benchmark class under ``name``.

    Args:
        name: The registry key, conventionally the module's own name.
        sizes: Sizes this benchmark is known to behave well at, used by
            :func:`default_sizes` and by ``hyqbench run --all``.

    Returns:
        A class decorator that records the class and sets its ``name``.

    Raises:
        ValueError: If ``name`` is already taken.
    """

    def decorator(cls: type[_B]) -> type[_B]:
        if name in _REGISTRY and _REGISTRY[name] is not cls:
            raise ValueError(
                f"Benchmark name {name!r} is already registered to {_REGISTRY[name].__qualname__}"
            )
        cls.name = name
        _REGISTRY[name] = cls
        _SIZES[name] = tuple(sizes)
        return cls

    return decorator


def get_benchmark_class(name: str) -> type[Benchmark]:
    """Look up a registered benchmark class by name.

    Raises:
        KeyError: If no benchmark is registered under ``name``.
    """
    try:
        return _REGISTRY[name]
    except KeyError:
        known = ", ".join(sorted(_REGISTRY)) or "none"
        raise KeyError(f"Unknown benchmark {name!r}. Registered: {known}") from None


def get_benchmark(name: str, size: int, **params: Any) -> Benchmark:
    """Build a registered benchmark instance.

    Args:
        name: The registry key.
        size: The scalability knob; see the class's ``size_label``.
        **params: Further benchmark-specific knobs.
    """
    return get_benchmark_class(name)(size, **params)


def list_benchmarks(family: Family | str | None = None) -> tuple[str, ...]:
    """Return the registered benchmark names, optionally filtered by family."""
    if family is None:
        return tuple(sorted(_REGISTRY))
    wanted = Family(family)
    return tuple(sorted(n for n, c in _REGISTRY.items() if c.family == wanted))


def default_sizes(name: str) -> tuple[int, ...]:
    """Return the sizes ``name`` is known to behave well at."""
    get_benchmark_class(name)
    return _SIZES[name]


def registry() -> Mapping[str, type[Benchmark]]:
    """Return a read-only view of the whole registry."""
    return MappingProxyType(_REGISTRY)


def iter_instances(names: tuple[str, ...] | None = None) -> Iterator[Benchmark]:
    """Yield every benchmark at each of its :func:`default_sizes`."""
    for name in names or list_benchmarks():
        for size in default_sizes(name):
            yield get_benchmark(name, size)
