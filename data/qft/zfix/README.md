<!--
SPDX-FileCopyrightText: 2025 Battelle Memorial Institute
SPDX-License-Identifier: BSD-2-Clause
-->

> **Provenance.** Copied from the hybridlane fork's `examples/benchmarks/qft_new/`
> (branch `dev/benchmarks`), where the pipeline lived in `hybrid_qft.py`; it is now
> `hyqbench.benchmarks.qft.QFTZFix`, which reproduces `validate.py`'s reference values
> to 8 digits. `reference/` holds the per-input `metrics.json` of Xingxin's QuTiP
> notebook (`qft_minus_plus_Z_results/`); its stage states and plots are not copied.
> File links below refer to the original repository.

# Hybrid CV-DV QFT — the append-free version

A second implementation of QFT Protocol 2 (hybrid non-Abelian QSP) of Liu *et al.*,
[arXiv:2408.14729](https://arxiv.org/abs/2408.14729), Sec. V-B2, Fig. 7, in which
the half-cell grid phase is removed by **one Z gate instead of two appended
qubits**.

**The existing pipeline is untouched.** [`../qft_protocol2.ipynb`](../qft_protocol2.ipynb)
and [`../qft_fidelity_audit.ipynb`](../qft_fidelity_audit.ipynb) still work and
still produce the numbers in [`../data/README.md`](../data/README.md). This
folder is self-contained so the two can be compared before anything is replaced.

|  | old (`qft_protocol2.ipynb`) | new (this folder) |
|---|---|---|
| appended qubits | 2 | **0** |
| phase fix | the appended `\|00>` | **one Z on the LSB transfer wire** |
| input displacement | 0 | `-lambda` |
| output displacement | `+lambda'` | `+lambda'` |
| register size | `N = a + n + 2` | `N = a + n` |

Everything is parameterised by `lambda`, the transfer templates' own spacing
parameter: the position grid is `q_s = lambda(2s - (2^N - 1))`, so the grid spacing
is `2*lambda` (the paper's `Delta`).

Credit: the single-Z rule and the corrected displacement order are due to our
collaborator Xingxin, who derived them independently and supplied the qutip
notebook that every number here is checked against.

---

## The finding

### The realised kernel is exactly `Z F Z`

The transfer templates realise the centred position grid and its reciprocal

```
q_s  = 2 L (s - c),    q'_u = 2 L' (u - c),    c = (2^N - 1)/2,
4 L L' = 2 pi / 2^N          (L = lambda, L' = lambda')
```

Since `D(d)|q> = |q+d>` and `<p|F|q> ∝ exp(i q p)`, the kernel the circuit realises
between the input and output grids is

```
K_{u,s}  ∝  exp[ i (q'_u - d_out) (q_s + d_in) ].
```

`d_in` displaces the **state**; `d_out` displaces the **readout grid**. A single
common recentring of both grids therefore carries opposite signs in code — which
is the whole of the "opposite to the supplementary" observation. Writing
`m = 2^(N-1)` and using `c + 1/2 = m`, the choice

```
d_in  = -L    =>   q_s + d_in   = 2 L  (s - m)
d_out = +L'   =>   q'_u - d_out = 2 L' (u - m)
```

gives, with `w = exp(2 pi i / 2^N)`,

```
K ∝ w^((u-m)(s-m)) = w^(us) · w^(-mu) · w^(-ms) · w^(m^2)
```

and since `w^(-ms) = exp(-i pi s) = (-1)^s` (likewise for `u`) and `w^(m^2) = 1`
for `N >= 2`:

> **`K = Z_LSB · F_{2^N} · Z_LSB`, exactly.**

`(-1)^s = (-1)^(s_0)` is the parity of the least significant bit — **one Z gate**
on the wire of weight `2^0`, applied before `T` and after `T†`. No appended qubits
appear anywhere in the derivation.

### Three corollaries

1. **The shifts are not optional, and their signs are forced.** With
   `d_in = d_out = 0`, `c = m - 1/2` is a half-integer and
   `w^(-cs) = (-1)^s exp(i pi s / 2^N)` — still diagonal, but a graded phase across
   all `N` bits rather than a Z. The paper's literal pair `(+L, -L')`
   gives `q_s + d_in = 2L(s - m + 1)`, leaving `w^((1-m)s) = (-1)^s exp(2 pi i s / 2^N)`,
   twice the leftover. `(-L, +L')` is the **unique** pair that collapses
   the correction to a single Z.
2. **The output Z is identity whenever `a >= 1`.** The ancillas return to `|0>^a`,
   so the output is supported on `u = 0 mod 2^a`; for `a >= 1`, `u` is even and
   `(-1)^u = +1`. (It is applied anyway here, to match the reference circuit gate
   for gate.)
3. **Appending `|0>` is provably the same fix.** With `p >= 1` appended `|0>` in the
   low positions, `s = 2^p x`, so `(-1)^s = +1`. That is why the old pipeline needs
   no Z, and the paper's `exp(-i pi x / 2)` phase is this same factor in its
   convention.

### Checked against the algebra

Overlap `|<Z F Z, K>| / 2^N` for the three displacement choices (1.0 = equal up to
a global phase):

| N | `(-lambda, +lambda')` | `(0, 0)` | `(+lambda, -lambda')` — paper |
|---|---|---|---|
| 2 | 1.000000000000 | 0.4268 | 0.000000 |
| 4 | 1.000000000000 | 0.4066 | 0.000000 |
| 10 | 1.000000000000 | 0.4053 | 0.000000 |

The paper's literal signs give a kernel **orthogonal** to the right one. In
simulation that reads as a data fidelity of 0.0400 on a `|0>` input — a mirrored
output index, not a small phase slip.

### What the appended qubits were *also* doing

The Z removes the phase completely, but it is not a drop-in replacement for the
appended pair. Measured at `a = 1`, `n = 1`, `r = 1`, `lambda = 1`:

| configuration | `\|0>` | `\|+>` | `\|i>` | Haar avg | purity of the data block |
|---|---|---|---|---|---|
| no append, no correction | 0.9600 | 0.1985 | 0.2212 | 0.4068 | — |
| no append, one Z | 0.9600 | 0.8012 | 0.7788 | 0.8318 | **0.9231** |
| no append, *best possible* diagonal fix | 0.9600 | 0.8083 | 0.7852 | 0.8373 | — |
| 1 appended `\|0>` | 0.9897 | 0.8013 | 0.7955 | 0.8478 | 0.9796 |
| 2 appended `\|00>` (old pipeline) | 0.9974 | 0.8013 | 0.7999 | 0.8517 | 0.9948 |

Extracting the realised data-block kernel by Choi decomposition confirms
`M = D_out · QFT · D_in` to **5.2e-4 rad** of residual phase, so the phase error
really is a pure two-sided diagonal and the Z captures nearly all of it — an
*optimal* diagonal correction buys only `+0.006` more.

The remaining gap is **not** a phase. The data block comes out **mixed**: purity
0.9231 with no appends against 0.9948 with two, and `0.9231 = (1 + c^2)/2` for
`c = 2F - 1`, exactly the decoherence model. The data qubit stays entangled with
the ancilla and the oscillator, and no unitary on the data register can undo that.
Extra *ancillas* do not substitute either — `|0>` sits at exactly 0.9600 for
`a = 1, 2, 3`.

**Practical reading:** one Z buys the same phase correctness as two appended
qubits at 1 gate instead of 2 qubits and a 4x Fock cutoff, which is a large
simulation saving. It costs ~0.02 in average fidelity and ~0.07 in output purity.
Keeping both is free and strictly best: with appends present the Z is
automatically identity (corollary 3).

---

## Implementation

**No template change was needed.** `hl.StateTransferCVtoDV` already provides the
centred grid `q_s = lambda(2s - (2^n - 1))` with `q0` the MSB, and its adjoint the
D/A direction. The new pipeline is a different *assembly* of existing operations,
so it lives entirely in [`hybrid_qft.py`](hybrid_qft.py) and nothing in `src/` is
touched.

Two conventions were fixed empirically against the reference implementation and
are worth recording, because neither is guessable:

- **`d_in = -lambda`, not 0.** The old notebook's `d_in = 0` is right *for the old
  pipeline* but wrong here: with no appended qubits it gives `F_data = 0.4999` on a
  `|0>` input where `-lambda` gives 0.9600. Note that `d_in` is invisible on
  `|+...+>` inputs — it becomes a momentum shift after `F`, hence a diagonal phase
  on the output, and the ideal output of `|+...+>` is a single basis state, so the
  phase is global. Calibrate on `|0>`, never on `|+>`.
- **The Fourier gate is `qp.adjoint(hl.Fourier)`.** `hl.Fourier` is
  `diag(exp(-i pi n / 2))` and realises the conjugate kernel; with the adjoint the
  output density matrices match the reference to 8e-15 on complex inputs. With
  `hl.Fourier` they come out exact complex conjugates — invisible on real inputs,
  which is why this has to be calibrated on something like `|i>`.

---

## Results

### Replication — one ancilla, `lambda = 1`, `r = 1`, cutoff 1024

Reference values are the printed output of the collaborator's qutip notebook.
This is a cross-implementation reproduction: different code base, different
simulator, same circuit.

| state | N | `F_register` | reference | `F_data` | reference | max diff |
|---|---|---|---|---|---|---|
| `\|+>` | 2 | 0.66608207 | 0.66608207 | 0.80119406 | 0.80119406 | 4.7e-09 |
| `\|++>` | 3 | 0.65039536 | 0.65039536 | 0.76705658 | 0.76705658 | 2.3e-09 |
| `\|+++>` | 4 | 0.64648685 | 0.64648685 | 0.75907808 | 0.75907808 | 3.5e-09 |

All three are converged: 1024 and 2048 agree to the digits shown.
`validate.py` asserts these.

### Ancilla sweep on `|++>` — new, beyond the reference

The reference notebook only ran `a = 1`. The paper claims `1 - O(1/2^a)`.

`|++>`, `r = 1`. **`lambda = 0.5`** (the trend; `a = 4` is only reachable here):

| a | N | cutoff | `F_data` | `1 - F_data` | `F_register` | ancilla -> `\|0>` |
|---|---|---|---|---|---|---|
| 1 | 3 | 512 | 0.703829 | 0.296171 | 0.546642 | 0.642147 |
| 2 | 4 | 1024 | 0.743414 | 0.256586 | 0.543067 | 0.565981 |
| 3 | 5 | 2048 | 0.758372 | 0.241628 | 0.542177 | 0.547850 |
| 4 | 6 | 4096 | 0.764926 | 0.235074 | 0.541954 | 0.543369 |

`lambda = 1`, as far as it converges:

| a | N | cutoff | `F_data` | `1 - F_data` | `F_register` |
|---|---|---|---|---|---|
| 1 | 3 | 1024 | 0.767057 | 0.232943 | 0.650395 |
| 2 | 4 | 2048 | 0.799110 | 0.200890 | 0.646487 |
| 3 | 5 | 4096 | 0.811786 | 0.188214 | 0.645511 |

**The paper's trend reproduces, on the data block.** `F_data` rises monotonically with
every ancilla: 0.7038 -> 0.7434 -> 0.7584 -> 0.7649. The successive gains are
0.03958, 0.01496, 0.00655, shrinking by factors of
2.65, 2.28 — close to the 2.0 that a clean `1/2^a` law
would give, and approaching it from above.

**It does not continue to zero.** The infidelity flattens away from a pure `1/2^a`
line, because a second, ancilla-independent error floor is present: the finite
squeezing standing in for the paper's infinite-energy sinc state. The
`1 - O(1/2^a)` claim covers the Dirichlet-kernel term only. **Tested, not assumed:** raising `r` from 1 to 2 at `lambda = 0.5` lifts the whole
curve (`F_data` at `a = 3`: 0.7584 -> 0.8167) while leaving the ancilla
gains almost unchanged (`a = 1 -> 2`: 0.0396 at `r = 1` against 0.0317 at `r = 2`;
`a = 2 -> 3`: 0.0150 against 0.0126). The two terms separate cleanly — the
ancilla term is what the paper bounds, the floor underneath it is the squeezing, and
neither is reachable by adding more of the other. Section 4 of the notebook plots this.

**The full register moves the other way** (0.5466 -> 0.5420),
for the reason [`../qft_fidelity_audit.ipynb`](../qft_fidelity_audit.ipynb) established:
it multiplies the transform's accuracy by the requirement that all `a` ancillas return
to `|0>`, and that second factor gets strictly harder with each ancilla. The
`ancilla -> |0>` column is that factor on its own. Both curves are correct; only the
data-block one is the Fourier transform's fidelity.

### The `lambda` sweep — where the spacing stops paying

`|++>`, `r = 1`, `a = 1..3`, `lambda` from 0.25 to 4. Each point is given the cutoff
`required_fock_level` asks for, rounded up to a power of two.

**That rounding is itself a trap, and it produced a fake result.** Neighbouring
`lambda` values can land on the same power of two, so the larger one silently runs
under-resolved. The first pass came out visibly non-monotonic — `lambda = 1.25`
and `2.5` both dipped — and every dip sat exactly on a shared cutoff. Re-running
those points at twice the cutoff moved every one of them *up* onto the curve:

| a | `lambda` | cutoff | `F_data` | at 2x cutoff | shift |
|---|---|---|---|---|---|
| 1 | 1.25 | 128 | 0.755328 | 0.771164 | 1.6e-02 |
| 1 | 2.5 | 512 | 0.764461 | 0.776671 | 1.2e-02 |
| 1 | 4.0 | 1024 | 0.702660 | 0.777824 | 7.5e-02 |
| 2 | 1.25 | 512 | 0.773525 | 0.802973 | 2.9e-02 |
| 2 | 2.5 | 2048 | 0.777326 | 0.808152 | 3.1e-02 |
| 3 | 1.25 | 2048 | 0.789168 | 0.815621 | 2.6e-02 |

The dips were truncation, not physics. Converged values:

| `lambda` | a=1 | a=2 | a=3 |
|---|---|---|---|
| 0.25 | 0.541836 | 0.614607 | 0.632842 |
| 0.5 | 0.699067 | 0.743386 | 0.758371 |
| 0.75 | 0.754359 | 0.787649 | 0.799982 |
| 1.0 | 0.767044 | 0.799110 | 0.811786 |
| 1.25 | 0.771164 | 0.802973 | 0.815621 |
| 1.5 | 0.773375 | 0.804833 | 0.817051 |
| 2.0 | 0.775618 | 0.807163 | **0.819789** |
| 2.5 | 0.776671 | 0.808152 | 0.797704 (not converged) |
| 3.0 | 0.777248 | 0.808673 | needs 16384 |
| 4.0 | 0.777824 | 0.809233 | needs 32768 |

**The curve rises monotonically and then flattens.** Past `lambda = 2` the remaining
gain is under 0.003 at every ancilla count, while the cutoff keeps growing as
`lambda**2`. So `lambda = 2` is where the spacing stops paying for itself — and it is
also, by coincidence, the value the reference notebook used.

The `lambda = 2.5, a = 3` point is the one cell left under-resolved: its re-run needs
16384. It is reported with its flag rather than dropped, and the notebook draws it as
an open marker outside the line.

### The ancilla-by-`lambda` grid — which axis to spend the cutoff on

The cutoff scales as `lambda**2 * 4**N` with `N = a + n`, so `a` and `lambda` compete
for the same budget. `|++>`, `r = 1`, data-block fidelity (cutoff in parentheses):

| | a=1 | a=2 | a=3 | a=4 |
|---|---|---|---|---|
| `lambda = 0.5` | 0.699067 (32) | 0.743386 (128) | 0.758371 (512) | 0.764926 (2048) |
| `lambda = 1` | 0.767044 (128) | 0.799110 (512) | 0.811786 (2048) | 0.817408 (8192) |
| `lambda = 2` | 0.775618 (512) | 0.807163 (2048) | **0.819789 (8192)** | needs 32768 |

**Spend it on `lambda`, not on `a`.** `lambda = 2` at `a = 3` (0.819789) beats
`lambda = 1` at `a = 4` (0.817408) at the same 8192 cutoff, with one fewer ancilla.
Dropping to `lambda = 0.5` to buy an ancilla is strictly worse at every column.

The ancilla gains shrink by a consistent factor at every spacing, which is the
`1/2^a` term showing through a `lambda`-dependent floor:

| | a1 -> a2 | a2 -> a3 | a3 -> a4 |
|---|---|---|---|
| `lambda = 0.5` | +0.0443 | +0.0150 | +0.0066 |
| `lambda = 1` | +0.0321 | +0.0127 | +0.0056 |
| `lambda = 2` | +0.0315 | +0.0126 | — |

Extrapolating, `lambda = 2, a = 4` would land near 0.825 — worth about 0.005, for
four times the memory this machine has. `a = 5` is reachable only at `lambda = 0.5`,
where it would come in near 0.767, well below what `a = 3` at `lambda = 2` already
gives. **The useful operating point is `lambda = 2, a = 3`,** and the ancilla axis is
not worth pushing further on this hardware.

Full-register fidelity moves the other way across the grid, as always: at
`lambda = 1` it runs 0.650392 -> 0.646487 -> 0.645511 -> 0.645267 for `a = 1..4`.

---

---

## Files

| file | what it is |
|---|---|
| [`hybrid_qft.py`](hybrid_qft.py) | the pipeline — `QftConfig`, `qft_qfunc`, `simulate`, `metrics` |
| [`validate.py`](validate.py) | asserts the three replication cases against the reference values |
| [`run_benchmarks.py`](run_benchmarks.py) | produces and caches every number, incrementally |
| [`qft_new.ipynb`](qft_new.ipynb) | the plots; reads the cache, simulates nothing |
| [`data/qft_new_results.json`](data/qft_new_results.json) | the cached results |

```bash
python examples/benchmarks/qft_new/validate.py          # ~20 s
python examples/benchmarks/qft_new/run_benchmarks.py    # fills the cache
```

`run_benchmarks.py` writes after every point and skips what is already stored, so
an interrupted run resumes. Delete a key from the JSON to recompute just that one.

---

## Caveats and open items

1. **The finite-squeezing floor is not the ancilla term.** The `1 - O(1/2^a)` claim
   is about the Dirichlet-kernel error only. The squeezed vacuum standing in for
   the paper's infinite-energy sinc state contributes an ancilla-independent floor,
   which is what the sweep flattens onto. Raising `r` moves it; raising `a` does not.
2. **`required_fock_level` rounds to a power of two, and that silently truncates.**
   Two neighbouring `lambda` values can be handed the same cutoff even though the
   larger needs more photons. This produced a non-monotonic `lambda` curve that was
   entirely an artefact — see the sweep above. Any sweep over `lambda` must re-run
   each point at twice its cutoff, or the dips will be read as physics. This is the
   same hazard as open item 1 of [`../data/README.md`](../data/README.md).
3. **One cell is left under-resolved.** `lambda = 2.5, a = 3` needs 16384 to confirm;
   it is flagged in the table and drawn outside the line in the notebook. It does not
   affect the conclusion, which rests on `lambda = 2`.
4. **`F_register` is not a QFT fidelity.** It bundles the transform with the
   requirement that every ancilla return to `|0>`, which is why it moves *against*
   `F_data` as `a` grows. See [`../qft_fidelity_audit.ipynb`](../qft_fidelity_audit.ipynb),
   which established this for the old pipeline; it holds here unchanged.
5. **Not yet done:** this version has not been run on `|i>`/complex inputs, the one
   battery the old pipeline has in the audit notebook that is still missing here, and
   `hyqbench.benchmarks.qft.HybridQFT` still implements the old pipeline. Replacing
   it is the decision this folder exists to inform.
