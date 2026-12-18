# HyQBench

A benchmark suite for hybrid continuous-variable / discrete-variable (CV-DV)
quantum computing, built on [hybridlane](https://github.com/pnnl/hybridlane).

> **Branch `v2-hybridlane` is under active reconstruction.** The suite is being
> rebuilt on hybridlane one benchmark at a time. The Bosonic Qiskit version
> described in [arXiv:2603.04398](https://arxiv.org/abs/2603.04398) is on `main`.

## Install (development)

```bash
uv sync --all-extras            # or: pip install -e ".[all]"
uv run pytest
```

## Layout

| Path | Contents |
|---|---|
| `src/hyqbench/core/` | `Benchmark` base class, registry, runner, metrics, reports |
| `src/hyqbench/benchmarks/` | the benchmarks, one module each |
| `src/hyqbench/templates/` | CV-DV templates not yet in hybridlane (state transfer, ECD layer) |
| `tests/` | mirrors `src/` |
| `studies/` | CV-DV advantage case studies (not part of the installed package) |
| `paper/` | scripts that regenerate the paper's tables and figures |
