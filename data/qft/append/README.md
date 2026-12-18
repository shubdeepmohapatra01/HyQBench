<!--
SPDX-FileCopyrightText: 2025 Battelle Memorial Institute
SPDX-License-Identifier: BSD-2-Clause
-->

> **Provenance.** Copied from the hybridlane fork's `examples/benchmarks/data/` (branch
> `dev/benchmarks`). These numbers were produced by the earlier `HybridQFT` benchmark,
> now `hyqbench.benchmarks.qft.QFTAppend`. That code was written in Liu's spacing
> `Delta = 2 * lambda` (so `Delta = 2` here is `lmbda = 1` in `QFTAppend`) and ran the
> inverse QFT (`hl.Fourier`) scored against the inverse target; `QFTAppend` runs the
> forward QFT against the forward target, which gives the same fidelities. Notebook
> paths below refer to the original repository.

# QFT fidelity audit — stored results

`qft_fidelity_audit.json` holds every number behind
[`../qft_fidelity_audit.ipynb`](../qft_fidelity_audit.ipynb). The notebook opens
with `RECOMPUTE = False` and redraws all of its figures from this file in about
five seconds; nothing is simulated unless you ask for it.

**Why the file exists:** the sweeps behind it take several hours, and the two
largest points take ~45 min each. Re-running them to redraw a figure is not
reasonable, and the notebook is meant to be read and shared by people who will
not run it at all.

## Why this was done

A collaborator (Xingxin) reported that the hybrid CV-DV QFT (Protocol 2 of
Liu *et al.*, [arXiv:2408.14729](https://arxiv.org/abs/2408.14729), Sec. V-B2)
saturates near 65 % for one data qubit, that a second ancilla makes that number
slightly *worse*, and asked whether the bosonic cutoff was the limit. Every
number reported reproduces. The answers, in short:

- **Not the cutoff.** a = 1 and a = 2 are identical from cutoff 512/2048 up to
  8192, the largest this machine supports.
- **Not the squeezing.** r = 1 → 2.5 moves the data fidelity 0.8013 → 0.8119.
- **The two configurations that "both saturate at 65.06 %" are the same
  circuit.** With `|+>` on every non-appended wire, 1 ancilla + 2 data and
  2 ancillas + 1 data prepare the same five-qubit state and have the same ideal
  output; the density matrices agree to 1e-16.
- **The full-register overlap is not a QFT fidelity.** It bundles the transform
  (0.80) with the appended pair returning to `|++>` (0.95) and every ancilla
  returning to `|0>` (0.73). Only the first is the Fourier transform, and only
  the last depends on `a` — which is why the data-block and full-register
  figures of merit move in opposite directions as ancillas are added.

## Headline table — a = 1, 2, 3 at Delta = 2, all at cutoff 8192

| a | N | F_data | F_register | F_pop | append -> \|++> | ancilla -> \|0> |
|---|---|--------|-----------|-------|----------------|----------------|
| 1 | 4 | 0.8013 | 0.6355    | 0.6663 | 0.9508        | 0.7300         |
| 2 | 5 | 0.8175 | 0.6206    | 0.6506 | 0.9508        | 0.6663         |
| 3 | 6 | 0.8214 | 0.6169    | 0.6467 | 0.9508         | 0.6506         |

**a = 3 is NOT converged even at 8192** — it read 0.7644 / 0.7958 / 0.8214 at
cutoffs 2048 / 4096 / 8192 and is still climbing, so its true values are higher
than shown. Treat the a = 3 row as a lower bound and do not plot it on a trend.
a = 1 and a = 2 are verified converged.

Unexplained observation, noted for whoever picks this up: `ancilla -> |0>` at
`a` equals `F_pop` at `a - 1` to four digits, twice over (0.6663, then 0.6506).
Possibly structural, possibly coincidence — it wants a third converged point
before anyone claims a mechanism.

## The three figures of merit

| key | meaning |
|-----|---------|
| `f_data` | trace out ancillas + appended pair, keep the n data wires, state fidelity against `U_QFT\|psi>`. **This is the transform's accuracy.** |
| `f_register` | state fidelity of the whole register against `\|++> (x) U\|psi> (x) \|0>^a`. Demands the transform *and* both spectator blocks returning. |
| `f_pop_register` | Xingxin's metric: squared Bhattacharyya coefficient `(sum_i sqrt(p_i q_i))**2` of the register populations — the classical/Hellinger fidelity. Phase-blind, hence always `>= f_register`. |

It is scored on the **whole** register, which the lambda -> 0 limit confirms:
it tends to `2**-(N-2)` (0.2490 at N = 4, 0.1282 at N = 5), matching the 25 %
and 12.5 % plateaus in her figures. The data-block-only limit would be 0.50.

**On the data block, Hellinger and state fidelity coincide here** — with `|+>`
data the target `U|+> = |0>` is a computational basis state, so `q` is one-hot
and `BC**2 = p_0 = <0|rho|0>`. That is a property of this target, not a general
one: on `|i>` input the population metric reports 0.9956 where the true state
fidelity is 0.7999.

## File schema

| key | contents |
|-----|----------|
| `meta` | description, device, paper reference |
| `lambda_sweep` | 28 lambda points 0.04-1.12 for `a1_n1`, `a2_n1`, `a1_n2`, plus the cutoff used at each |
| `cutoff_scan` | a = 1 at 128-1024, a = 2 at 512-4096, at lambda = 1 |
| `squeeze_scan` | r = 1.0-2.5 at a = 1 and a = 2 |
| `ancilla_trend` | every (Delta, a, cutoff) point, including the unconverged ones — the notebook filters them |
| `uniform_8192` | a = 1, 2, 3 at Delta = 2 all at cutoff 8192 (the headline table) |
| `stage_photons` | mean photon number + qumode purity at each of the 7 pipeline stages, at two cutoffs per configuration |
| `bit_reversal` | the wire-ordering check on asymmetric inputs |
| `input_dependence` | `\|0>`, `\|1>`, `\|+>`, `\|i>` data inputs with output populations |
| `cost_model` | wall time and peak RSS for one `Displacement.fock_matrix()` at F = 512-8192 |

Every fidelity row uses the five keys of the table above plus `f_plus_block`
and `f_ancilla_return`.

## Regenerating

In the notebook, set `RECOMPUTE = True` to rebuild everything (hours), or
delete a single key from the JSON and re-run — `cached()` recomputes only what
is missing. The simulation code for each section is in the notebook itself, not
hidden in a script.

## Machine limits (measured, not estimated)

Every conditional displacement builds a dense `expm` of an F x F Fock matrix
(`hybridlane/ops/qumode/parametric_ops_single_qumode.py`), and the circuit has
`2N + 2` of them. Time goes as F**3, memory as F**2:

| F | one `expm` | peak RSS |
|---|-----------|----------|
| 2048 | 2.5 s | 0.86 GiB |
| 4096 | 18.3 s | 2.64 GiB |
| 8192 | 139.9 s | 5.53 GiB |

**8192 is the ceiling on a 25.7 GB machine**; 16384 would be ~19 min per `expm`
and ~22 GiB, i.e. ~5 h per data point. Whole circuits: ~26 min at N = 4, ~36 min
at N = 5, ~42 min at N = 6, all at F = 8192.

A cheap convergence proxy, from `stage_photons`: **a converged run peaks at
~17-18 % of its cutoff**, and its `<n>` does not move when the cutoff doubles.
A run at 29 % of cutoff was truncated (a = 2 at 1024: `<n>` rose 295.8 -> 348.7
when the cutoff doubled, which is itself proof of clipping).

## Open items

1. **a = 3 at Delta = 2 is unconverged** and needs cutoff ~9000 (peak `<n>`
   scales as `4**N`), which this machine cannot reach. Use Delta = 1 for the
   ancilla trend instead — the lattice is 4x lighter there and a = 3 fits
   inside 2048.
2. **a = 4** was run at Delta = 1 and is also unconverged at 4096
   (0.7545 -> 0.7675 going 2048 -> 4096); it needs 8192, ~50 min, not yet done.
3. Whether the full-register overlap really keeps falling past a = 2 is
   **unresolved** — the a = 3 value is still rising with cutoff and could
   plausibly land above a = 1's 0.6663, which would complicate the "degrades
   with every ancilla" reading. The a = 1 vs a = 2 comparison is solid.
4. The `ancilla_return(a) == f_pop(a-1)` coincidence above.

## Related changes made alongside this

`hyqbench.benchmarks.qft.required_fock_level` had a real bug: it covered the
position lattice and the `W_j` conditional displacements but not the `V_j` ones,
`a_j = pi / (2**(j+1) * lmbda * sqrt(2))`, which **diverge as lambda -> 0**. It
returned a cutoff of 16 at `Delta = 0.08` where ~1024 is needed. Fixed, with
tests, in the same branch; every value at `Delta = 2` is unchanged, and the
corrected rule independently returns 8192 for N = 6 at Delta = 2 — the
truncation that point turned out to need.
