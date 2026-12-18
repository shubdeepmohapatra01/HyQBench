# CV-DV Shor: runs on `default.hybrid`

`default_hybrid_runs.jsonl` holds every run of the full hybridlane circuit
`ModularTranslate(a, N, m)` (Brenner, Caha, Coiteux-Roy, König,
arXiv:2412.13164) executed on hybridlane's `default.hybrid` device, one JSON
object per line. Produced by `run_default_hybrid.py`, unedited.

- **Instance:** N = 15, m = 2 (four register values), full U (mode B holds an
  N-spaced GKP comb), qubit starting in |0>.
- **Initial states:** loaded with `qml.FockStateVector` on modes A, B and C.
  - `kind = "ideal"`: GKP comb with Delta_A = 0.3, kappa_A = 0.5, windowed to
    [-0.5, 3.5]; mode B comb spacing 15, peak width 0.3, kappa_B = 1;
    mode C squeezed vacuum Delta_C = Delta_A / 2^m.
  - `kind = "prep2"`: the dominant eigencomponent (weight 0.99999) of our 2-round
    (11 dB) GKP preparation (`HybridGKPState`, Singh et al.), rescaled to
    integer spacing in A and spacing 15 in B.
- **Readout:** mode A's reduced density matrix from the device, turned into the
  homodyne P density (`shor.fock_momentum_density`) and integrated over the
  outcomes `shor.post_process` turns into a factor.
- **Fields:** `p` = per-shot factoring probability; `p_rand` = success of a
  uniformly random outcome under the same post-processing; `score` =
  max(0, (p - p_rand)/(1 - p_rand)); `captured_*` = weight of each initial state
  inside its Fock cutoff; `dims` = cutoffs.

**Convergence.** The `ideal` runs are converged: a = 4 reads 0.3508, 0.3497,
0.3495, 0.3495 from cutoffs (48, 240, 48) to (96, 480, 320), and raising mode B
from 480 to 720 moves a = 2 and a = 7 by 0.0002 and 0.0009. The `prep2` runs are
**not** converged (P moves 0.3601 -> 0.3522 between the two cutoffs tried, with
only ~92% of mode A and ~52% of mode C captured) and must not be reported as results.
