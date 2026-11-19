r"""The benchmarks themselves.

Importing this package registers every benchmark, which is what makes
:func:`~hyqbench.core.registry.list_benchmarks` complete. Benchmarks are added
one module at a time; each new module is imported here.
"""

__all__: list[str] = []
