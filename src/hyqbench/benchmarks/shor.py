# SPDX-FileCopyrightText: 2025 Battelle Memorial Institute
# SPDX-License-Identifier: BSD-2-Clause
# ruff: noqa: D107, D102
r"""Factoring with three oscillators and a qubit (CV-DV Shor).

Implements the quantum subroutine :math:`Q_{a,N}` of Brenner, Caha,
Coiteux-Roy and König, *Factoring an integer with three oscillators and a
qubit* (`arXiv:2412.13164 <https://arxiv.org/abs/2412.13164>`_), on three
qumodes :math:`A, B, C` and one qubit :math:`Q`:

.. code-block:: text

    A: |GKP_{kA,dA}>  --[ e^{-iRP} ]--+-----------+-- homodyne P --> w
    B: |GKP_{kB,dB}>  --[   M_N    ]--|           |
    C: |vac>          --[ M_{dC}   ]--| U_{a,N,m} |
    Q: |0>            ----------------+-----------+

Unlike a CV implementation of Shor's algorithm, nothing here encodes a qubit
into an oscillator. The gates perform *real* arithmetic on position
eigenvalues; the mod-:math:`N` reduction comes from the translation invariance
of the :math:`N`-spaced comb in mode B (a GKP syndrome-style modular
measurement); and the Fourier transform is not implemented at all --- a
homodyne :math:`P` measurement on mode A *is* the Fourier transform on
:math:`L^2(\mathbb{R})`.

**It is the momentum quadrature that gets measured, not the position one.**
That is the step that replaces the QFT, and a position measurement of mode A
carries no period information.

Gate stack, bottom up (Fig. 2 and Fig. 3 of the paper):

=========================  ====================================================
:class:`Multiply`          :math:`M_\alpha = S(-\log\alpha)`, so
                           :math:`\ket{x} \mapsto \ket{\alpha x}`
:class:`Translate`         :math:`e^{-iRP} = M_R\, e^{-iP} M_{1/R}`
:class:`ControlledMultiply` :math:`\ket{b}\ket{x} \mapsto \ket{b}\ket{\alpha^b x}`
:class:`ExtractLSB`        :math:`\ket{x}\ket{b} \mapsto \ket{x}\ket{x_0 \oplus b}`
:class:`VAlpha`            one bit of a controlled multiplication
:class:`ModularMultiply`   :math:`V_{a,N,m}`: :math:`y \mapsto f_{a,N,m}(x)\,y`
:class:`ModularTranslate`  :math:`U_{a,N,m}`: :math:`y \mapsto y + f_{a,N,m}(x)`
=========================  ====================================================

where :math:`f_{a,N,m}` is the *pseudomodular power* :func:`pseudomodular_power`.

Conventions
-----------

hybridlane's :math:`\hat x = (a + a^\dagger)/\sqrt 2`,
:math:`\hat p = -i(a - a^\dagger)/\sqrt 2` is exactly the paper's, so the
translation comes out as :math:`e^{-iRP} = D(R/\sqrt 2, 0)` and the paper's
:math:`e^{i\pi Q} = D(\pi/\sqrt 2, \pi/2)`.

The paper's qubit-controlled gates are *projector*-controlled,
:math:`\ket{0}\bra{0} \otimes I + \ket{1}\bra{1} \otimes U`, while
hybridlane's conditional gates are :math:`\sigma_z`-controlled,
:math:`e^{-i\theta G \otimes Z}`. The two are related by

.. math::

    \ket{0}\bra{0} \otimes I + \ket{1}\bra{1} \otimes e^{-i\theta G}
        = (I \otimes e^{-i(\theta/2) G})\, (e^{-i(\theta/2) G \otimes Z})^\dagger ,

i.e. one conditional gate at half strength plus one unconditional partner,
which is what :func:`_qctrl_displacement`, :func:`_qctrl_rotation` and
:func:`_qctrl_squeezing` queue. Both halves commute, so their order is free.

Parameters, and why the paper's are not the ones used here
----------------------------------------------------------

Table I of the paper sets :math:`m = 17n`, :math:`R = 2^{17n-1}`,
:math:`\kappa_A = \Delta_A = 2^{-16n}`, :math:`\kappa_B = \Delta_B =
2^{-18n^2}` and :math:`\Delta_C = 2^{-50n}`. For :math:`N = 15` that is
:math:`m = 68`, :math:`R = 2^{67}` and :math:`\Delta_B = 2^{-288}`: those
constants buy an asymptotic guarantee, not a simulable circuit. What is
simulable is fixed by three things, all reported by :func:`instance_cost`:

1. Mode A spans :math:`x \in [0, 2^m - 1]`, and a peak at :math:`x` costs
   :math:`\langle n \rangle \approx x^2/2` photons.
2. Inside :math:`V_{a,N,m}` mode A's peaks are **halved** :math:`m` times
   (and mode C's doubled), and a peak of width :math:`\Delta` costs
   :math:`\langle n \rangle \approx (\Delta^{-2} - 2)/4`.
3. Mode B is displaced by :math:`f_{a,N,m}(x)`, which is a product of
   :math:`m` residues and so is *not* reduced mod :math:`N` --- it can reach
   :math:`N^{m}`. Only instances whose :math:`f` stays small are reachable,
   which is a constraint on :math:`(a, N, m)`, not on the cutoff.

Point 3 is what makes small instances work at all. For :math:`N = 15, a = 4`
the residues are :math:`4, 1, 1, \ldots`, so :math:`f \in \{1, 4\}` and mode B
never wraps; with :math:`m = 2` the register covers two full periods of
:math:`r(4) = 2`, which is enough to read the period off the momentum comb.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, ClassVar

import hybridlane as hqml
import numpy as np
import pennylane as qml
from hybridlane.ops import Hybrid
from pennylane.decomposition.resources import adjoint_resource_rep
from pennylane.operation import CVOperation, Operation
from pennylane.typing import TensorLike
from pennylane.wires import Wires, WiresLike

# ---------------------------------------------------------------------------
# Classical reference arithmetic
# ---------------------------------------------------------------------------


def pseudomodular_power(a: int, N: int, m: int, x: int) -> int:
    r"""Return the pseudomodular power :math:`f_{a,N,m}(x)`.

    .. math::

        f_{a,N,m}(x) = \prod_{i=0}^{m-1} \left(a^{2^i} \bmod N\right)^{x_i}

    where :math:`x = \sum_j x_j 2^j`. This agrees with :math:`a^x \bmod N` up
    to a multiple of :math:`N` for every :math:`x \in \{0, \ldots, 2^m - 1\}`
    (Eq. 18), which is all the circuit needs: the comb in mode B is invariant
    under translation by :math:`N`.

    The value itself is **not** reduced mod :math:`N`. It is a product of
    :math:`m` residues, so it can be as large as :math:`N^m`, and since mode B
    is physically displaced by it, that size is what sets the Fock cutoff.

    Args:
        a: Base, coprime to ``N``.
        N: Modulus.
        m: Number of bits of ``x`` the unitary consumes.
        x: Exponent.

    Returns:
        The pseudomodular power, an integer.
    """
    out = 1
    for i in range(m):
        if (x >> i) & 1:
            out *= pow(a, 2**i, N)
    return out


def multiplicative_order(a: int, N: int) -> int:
    r"""Return the order :math:`r(a)` of ``a`` in :math:`\mathbb{Z}_N^*`.

    Args:
        a: Base, coprime to ``N``.
        N: Modulus.

    Returns:
        The smallest ``r > 0`` with ``a**r % N == 1``.

    Raises:
        ValueError: If ``a`` is not coprime to ``N``.
    """
    if math.gcd(a, N) != 1:
        raise ValueError(f"a={a} is not coprime to N={N}")
    r, value = 1, a % N
    while value != 1:
        value = (value * a) % N
        r += 1
    return r


def shor_modulus(N: int) -> int:
    """Return ``q``, the smallest power of two greater than ``N**2``.

    This is the denominator Shor's post-processing rounds to, carried over
    unchanged from the qubit algorithm (Definition 3.1).

    Args:
        N: The integer being factored.

    Returns:
        ``q = 2**k`` with ``q > N**2``.
    """
    return 1 << (N * N).bit_length()


# ---------------------------------------------------------------------------
# Projector-controlled gates, from hybridlane's sigma_z-conditioned ones
# ---------------------------------------------------------------------------


def _qctrl_displacement(a: TensorLike, phi: TensorLike, wires: Wires) -> None:
    r"""Queue :math:`\ket{0}\bra{0} \otimes I + \ket{1}\bra{1} \otimes D(ae^{i\phi})`."""
    hqml.CD(a / 2, phi + np.pi, wires)
    hqml.D(a / 2, phi, wires[1])


def _qctrl_rotation(theta: TensorLike, wires: Wires) -> None:
    r"""Queue :math:`\ket{0}\bra{0} \otimes I + \ket{1}\bra{1} \otimes R(\theta)`."""
    hqml.CR(-theta, wires)
    hqml.R(theta / 2, wires[1])


def _qctrl_squeezing(r: TensorLike, theta: TensorLike, wires: Wires) -> None:
    r"""Queue :math:`\ket{0}\bra{0} \otimes I + \ket{1}\bra{1} \otimes S(r, \theta)`."""
    hqml.CS(-r / 2, theta, wires)
    hqml.S(r / 2, theta, wires[1])


def _squeeze_steps(alpha: float) -> int:
    r"""Return :math:`\ell = \lceil |\log \alpha| \rceil`, at least one.

    This is the paper's decomposition of :math:`M_\alpha` into :math:`\ell`
    squeezing operations of strength at most 1 (Eq. 9), which is what keeps
    every elementary operation constant-strength.
    """
    return max(1, math.ceil(abs(math.log(alpha))))


# ---------------------------------------------------------------------------
# Arithmetic gates
# ---------------------------------------------------------------------------


class Multiply(CVOperation):
    r"""Scalar multiplication of a position eigenvalue, :math:`M_\alpha`.

    .. math::

        M_\alpha = S(-\log \alpha), \qquad
        M_\alpha \ket{x} \propto \ket{\alpha \cdot x}

    Decomposed as :math:`\ell = \lceil |\log\alpha| \rceil` squeezing
    operations of strength :math:`|\log\alpha| / \ell \le 1` (Fig. 3a and
    Eq. 9), so that every elementary operation has constant strength.

    Args:
        alpha (TensorLike): The factor :math:`\alpha > 0`.
        wires (WiresLike): The qumode.
        id (str | None): Optional label.

    Raises:
        ValueError: If ``alpha`` is not positive.
    """

    num_wires = 1
    num_params = 1
    grad_method = None
    resource_keys: ClassVar = {"steps"}

    def __init__(self, alpha: TensorLike, wires: WiresLike = None, id: str | None = None):
        if alpha <= 0:
            raise ValueError(f"M_alpha is defined for alpha > 0, got {alpha}")
        super().__init__(alpha, wires=wires, id=id)

    @staticmethod
    def compute_decomposition(
        alpha: TensorLike, wires: Wires = None, **_: dict[str, Any]
    ) -> Sequence[Operation]:
        steps = _squeeze_steps(float(alpha))
        return [hqml.Squeezing(-np.log(alpha) / steps, 0, wires[0]) for _ in range(steps)]

    @property
    def resource_params(self) -> dict[str, Any]:
        return {"steps": _squeeze_steps(float(self.parameters[0]))}

    def label(self, decimals=None, base_label=None, cache=None):
        return super().label(decimals=decimals, base_label=base_label or "M", cache=cache)


class Translate(CVOperation):
    r"""Translation of a position eigenvalue, :math:`e^{-iRP} \ket{x} = \ket{x+R}`.

    Two decompositions, selected by ``native``:

    * ``native=True`` is the paper's (Fig. 3b, Eq. 11),

      .. math:: e^{-iRP} = M_R\, e^{-iP}\, M_{1/R},

      in which the only displacement is the unit one and the rest is
      :math:`O(\log R)` constant-strength squeezings. That is what makes a
      translation by :math:`R = 2^{\Theta(n)}` realizable from the paper's
      gate set.
    * ``native=False`` (the default) is the single displacement
      :math:`D(R/\sqrt 2)`.

    The two are the same unitary, but **not the same simulation cost**, and
    the difference is severe enough to matter here. The native form passes
    through :math:`M_{1/R}`, which squeezes a peak of width :math:`\Delta`
    down to :math:`\Delta/R`, so by :func:`squeezed_cutoff` it needs
    :math:`\sim 1.7 R^2/\Delta^2` Fock levels: for :math:`R = 8,
    \Delta = 0.5` it takes a cutoff of 1024 to get 4 digits of
    :math:`\langle x \rangle`, where the direct displacement is exact at 96.
    Hardware-friendly, simulator-hostile; the default therefore buys back the
    cutoff, and ``native=True`` stays available (and tested) for counting the
    operations the paper actually charges for.

    Args:
        R (TensorLike): The shift :math:`R > 0`.
        wires (WiresLike): The qumode.
        native (bool): Use the paper's squeeze-displace-squeeze form.
        id (str | None): Optional label.

    Raises:
        ValueError: If ``R`` is not positive.
    """

    num_wires = 1
    num_params = 1
    grad_method = None
    resource_keys: ClassVar = {"steps", "native"}

    def __init__(
        self,
        R: TensorLike,
        wires: WiresLike = None,
        native: bool = False,
        id: str | None = None,
    ):
        if R <= 0:
            raise ValueError(f"Translate is defined for R > 0, got {R}")
        super().__init__(R, wires=wires, id=id)
        self.hyperparameters["native"] = native

    @staticmethod
    def compute_decomposition(
        R: TensorLike, wires: Wires = None, native: bool = False, **_: dict[str, Any]
    ) -> Sequence[Operation]:
        if not native:
            return [hqml.Displacement(R / np.sqrt(2), 0, wires[0])]
        return [
            Multiply(1 / R, wires[0]),
            hqml.Displacement(1 / np.sqrt(2), 0, wires[0]),
            Multiply(R, wires[0]),
        ]

    @property
    def resource_params(self) -> dict[str, Any]:
        return {
            "steps": _squeeze_steps(float(self.parameters[0])),
            "native": self.hyperparameters["native"],
        }

    def label(self, decimals=None, base_label=None, cache=None):
        return super().label(decimals=decimals, base_label=base_label or "T", cache=cache)


class ControlledMultiply(Operation, Hybrid):
    r"""Qubit-controlled scalar multiplication, :math:`\mathrm{ctrl}M_\alpha`.

    .. math::

        \mathrm{ctrl}M_\alpha (\ket{b} \otimes \ket{x})
            \propto \ket{b} \otimes \ket{\alpha^b \cdot x}

    Decomposed as in Fig. 3c,

    .. math::

        \mathrm{ctrl}M_\alpha = M_{\sqrt\alpha}\,
            \mathrm{ctrl}\,e^{-i\pi \hat n/2}\, M_{1/\sqrt\alpha}\,
            \mathrm{ctrl}\,e^{+i\pi \hat n/2},

    which uses *controlled rotations only* --- no controlled squeezing --- on
    the strength of :math:`e^{-i\pi\hat n/2} M^\dagger_{\sqrt\alpha}
    e^{i\pi\hat n/2} = M_{\sqrt\alpha}`. hybridlane does have a conditional
    squeezing gate, and ``ctrl-S(-log alpha)`` is the same unitary; the rotation
    form is kept because it is the one the paper's gate set provides, and the
    tests assert the two agree.

    **Wire convention**: ``wires = (qubit, qumode)``.

    Args:
        alpha (TensorLike): The factor :math:`\alpha > 0`.
        wires (WiresLike): ``(qubit, qumode)``.
        id (str | None): Optional label.

    Raises:
        ValueError: If ``alpha`` is not positive.
    """

    num_wires = 2
    num_params = 1
    grad_method = None
    resource_keys: ClassVar = {"steps"}
    type_signature = (hqml.wires.Qubit(), hqml.wires.Qumode())

    def __init__(self, alpha: TensorLike, wires: WiresLike = None, id: str | None = None):
        if alpha <= 0:
            raise ValueError(f"ctrl-M_alpha is defined for alpha > 0, got {alpha}")
        super().__init__(alpha, wires=wires, id=id)

    @staticmethod
    def compute_decomposition(
        alpha: TensorLike, wires: Wires = None, **_: dict[str, Any]
    ) -> Sequence[Operation]:
        q, mode = wires[0], wires[1]
        root = np.sqrt(alpha)
        return [
            Multiply(root, mode),
            # ctrl e^{-i pi n / 2} = ctrl R(pi/2)
            hqml.CR(-np.pi / 2, [q, mode]),
            hqml.R(np.pi / 4, mode),
            Multiply(1 / root, mode),
            # ctrl e^{+i pi n / 2} = ctrl R(-pi/2)
            hqml.CR(np.pi / 2, [q, mode]),
            hqml.R(-np.pi / 4, mode),
        ]

    @property
    def resource_params(self) -> dict[str, Any]:
        return {"steps": _squeeze_steps(float(np.sqrt(self.parameters[0])))}

    def label(self, decimals=None, base_label=None, cache=None):
        return super().label(decimals=decimals, base_label=base_label or "cM", cache=cache)


class ExtractLSB(Operation, Hybrid):
    r"""Coherent extraction of the least significant bit into the qubit.

    .. math::

        U^{\mathrm{LSB}}_{A \to Q} (\ket{x}_A \otimes \ket{b}_Q)
            = \ket{x}_A \otimes \ket{x_0 \oplus b}_Q
        \qquad x \in \mathbb{Z}

    Built as :math:`H\, (\mathrm{ctrl}\,e^{i\pi Q})\, H` (Fig. 3d). It is
    *exact* on integer positions, on the strength of
    :math:`e^{i\pi x} = (-1)^{x_0}`, and only there: the phase kicked back by
    a peak centred at non-integer :math:`x` is not :math:`\pm 1`, which is
    the whole reason the circuit needs tightly squeezed peaks sitting on
    integers.

    **Wire convention**: ``wires = (qubit, qumode)``.

    Args:
        wires (WiresLike): ``(qubit, qumode)``.
        id (str | None): Optional label.
    """

    num_wires = 2
    num_params = 0
    grad_method = None
    resource_keys: ClassVar = set()
    type_signature = (hqml.wires.Qubit(), hqml.wires.Qumode())

    def __init__(self, wires: WiresLike = None, id: str | None = None):
        super().__init__(wires=wires, id=id)

    @staticmethod
    def compute_decomposition(wires: Wires = None, **_: dict[str, Any]) -> Sequence[Operation]:
        q, mode = wires[0], wires[1]
        amp = np.pi / np.sqrt(2)
        return [
            qml.H(q),
            # ctrl e^{i pi Q}, a momentum displacement by pi
            hqml.CD(amp / 2, 3 * np.pi / 2, [q, mode]),
            hqml.D(amp / 2, np.pi / 2, mode),
            qml.H(q),
        ]

    @property
    def resource_params(self) -> dict[str, Any]:
        return {}

    def label(self, decimals=None, base_label=None, cache=None):
        return super().label(decimals=decimals, base_label=base_label or "LSB", cache=cache)


# ---------------------------------------------------------------------------
# Decomposition registration
# ---------------------------------------------------------------------------


def _multiply_resources(steps: int) -> dict[Any, int]:
    return {hqml.Squeezing: steps}


@qml.register_resources(_multiply_resources)
def _shor_multiply_decomp(alpha, wires, **_):
    steps = _squeeze_steps(float(alpha))
    for _ in range(steps):
        hqml.Squeezing(-np.log(alpha) / steps, 0, wires[0])


def _translate_resources(steps: int, native: bool) -> dict[Any, int]:
    if not native:
        return {hqml.Displacement: 1}
    return {qml.resource_rep(Multiply, steps=steps): 2, hqml.Displacement: 1}


@qml.register_resources(_translate_resources)
def _shor_translate_decomp(R, wires, native=False, **_):
    if not native:
        hqml.Displacement(R / np.sqrt(2), 0, wires[0])
        return

    Multiply(1 / R, wires[0])
    hqml.Displacement(1 / np.sqrt(2), 0, wires[0])
    Multiply(R, wires[0])


def _controlled_multiply_resources(steps: int) -> dict[Any, int]:
    return {
        qml.resource_rep(Multiply, steps=steps): 2,
        hqml.ConditionalRotation: 2,
        hqml.Rotation: 2,
    }


@qml.register_resources(_controlled_multiply_resources)
def _shor_controlled_multiply_decomp(alpha, wires, **_):
    q, mode = wires[0], wires[1]
    root = np.sqrt(alpha)
    Multiply(root, mode)
    hqml.CR(-np.pi / 2, [q, mode])
    hqml.R(np.pi / 4, mode)
    Multiply(1 / root, mode)
    hqml.CR(np.pi / 2, [q, mode])
    hqml.R(-np.pi / 4, mode)


@qml.register_resources(
    {qml.H: 2, hqml.ConditionalDisplacement: 1, hqml.Displacement: 1}
)
def _shor_extract_lsb_decomp(wires, **_):
    q, mode = wires[0], wires[1]
    amp = np.pi / np.sqrt(2)
    qml.H(q)
    hqml.CD(amp / 2, 3 * np.pi / 2, [q, mode])
    hqml.D(amp / 2, np.pi / 2, mode)
    qml.H(q)


qml.add_decomps(Multiply, _shor_multiply_decomp)
qml.add_decomps(Translate, _shor_translate_decomp)
qml.add_decomps(ControlledMultiply, _shor_controlled_multiply_decomp)
qml.add_decomps(ExtractLSB, _shor_extract_lsb_decomp)


# ---------------------------------------------------------------------------
# What a given instance costs in Fock space
# ---------------------------------------------------------------------------


def squeezed_cutoff(delta: float, eps: float = 1e-4) -> int:
    r"""Return the Fock truncation a peak of width ``delta`` needs.

    The number of Fock levels required to hold a squeezed vacuum
    :math:`M_\Delta \ket{\mathrm{vac}}` to within tail weight ``eps`` is
    computed exactly from its amplitudes,

    .. math::

        |c_{2k}|^2 = \frac{(2k)!}{4^k (k!)^2}
            \frac{\tanh^{2k} r}{\cosh r}, \qquad r = -\log\Delta ,

    rather than from :math:`\langle n \rangle`, which badly understates it:
    the tails fall off like :math:`\tanh^{2k} r` and :math:`\tanh r \to 1` as
    the state is squeezed. The result is close to :math:`c(\epsilon)/\Delta^2`
    with :math:`c \approx 1.7, 3.8, 6.0` for
    :math:`\epsilon = 10^{-2}, 10^{-4}, 10^{-6}`, so **halving a peak's width
    quadruples the cutoff**. That is the single fact that decides which
    instances of this algorithm can be simulated.

    Args:
        delta: Peak width :math:`\Delta > 0` (the vacuum is ``delta = 1``).
        eps: Tolerated weight outside the truncation.

    Returns:
        The smallest Fock dimension whose tail weight is below ``eps``.
    """
    from scipy.special import gammaln

    r = abs(np.log(delta))
    if r == 0:
        return 1
    t = np.tanh(r)
    k = np.arange(200_000)
    log_p = (
        gammaln(2 * k + 1)
        - k * np.log(4)
        - 2 * gammaln(k + 1)
        + 2 * k * np.log(t)
        - np.log(np.cosh(r))
    )
    cumulative = np.cumsum(np.exp(log_p))
    return 2 * int(np.searchsorted(cumulative, 1 - eps)) + 1


def mode_cutoff(delta: float, x_max: float = 0.0, eps: float = 1e-4) -> int:
    r"""Return the cutoff a mode needs for width ``delta`` at position ``x_max``.

    Adds the cost of displacing the peak, :math:`\langle n \rangle = x^2/2`,
    plus a few standard deviations of the resulting Poissonian spread, to
    :func:`squeezed_cutoff`.

    Args:
        delta: The narrowest peak width the mode ever holds.
        x_max: The largest position the mode ever holds.
        eps: Tolerated tail weight.

    Returns:
        A Fock dimension.
    """
    n_disp = x_max**2 / 2
    return int(np.ceil(squeezed_cutoff(delta, eps) + n_disp + 4 * np.sqrt(n_disp + 1)))


def lsb_kickback(delta: float) -> float:
    r"""Return the fidelity of one LSB extraction at peak width ``delta``.

    :class:`ExtractLSB` kicks back the phase :math:`\langle e^{i\pi(x-z)}
    \rangle` of a peak centred on the integer :math:`z`. For a Gaussian of
    width :math:`\Delta` that expectation is

    .. math::

        \langle e^{i \pi u} \rangle = e^{-\pi^2 \Delta^2 / 4},
        \qquad u \sim \mathcal{N}(0, \Delta^2/2),

    so the qubit ends up in the right state with probability
    :math:`(1 + e^{-\pi^2\Delta^2/4})/2`. This is the exact sense in which
    the extraction is only as good as the squeezing: 0.80 at
    :math:`\Delta = 0.3`, 0.98 at :math:`\Delta = 0.1`, and it is why the
    paper's Table I asks for :math:`\Delta_A = 2^{-16n}`.

    Args:
        delta: Peak width at the moment of extraction.

    Returns:
        The kickback magnitude, in :math:`(0, 1]`.
    """
    return float(np.exp(-(np.pi**2) * delta**2 / 4))


def instance_cost(
    a: int,
    N: int,
    m: int,
    delta_a: float,
    delta_b: float,
    delta_c: float,
    eps: float = 1e-2,
) -> dict[str, Any]:
    r"""Report what simulating :math:`Q_{a,N}` with these parameters costs.

    Three facts drive the numbers (see the module docstring):

    * Mode A's peaks are **halved** :math:`m` times inside
      :math:`V_{a,N,m}`, so its narrowest width is :math:`\Delta_A / 2^m`.
    * Mode C's are **doubled** :math:`m` times, so its widest is
      :math:`2^m \Delta_C` --- and since C's LSB is read at every step, that
      width is what limits it.
    * Mode B is displaced by :math:`f_{a,N,m}(x)`, which is a product of
      residues and is *not* reduced mod :math:`N`. ``f_max`` below is the
      honest position range, and instances where it stays small (such as
      :math:`N = 15, a = 4`) are the ones that fit.

    Args:
        a: Base.
        N: Modulus.
        m: Bits of the exponent register.
        delta_a: Initial peak width in mode A.
        delta_b: Initial peak width in mode B.
        delta_c: Initial peak width in mode C.
        eps: Tolerated tail weight per mode.

    Returns:
        A dict with the per-mode cutoffs (``cutoff_a``, ``cutoff_b``,
        ``cutoff_c``), the widths that set them, ``f_max``, the LSB fidelity
        of the widest extraction in each of modes A and C, the number of
        extractions in :math:`U_{a,N,m}`, and the resulting state-vector size
        in bytes.
    """
    f_max = max(pseudomodular_power(a, N, m, x) for x in range(2**m))
    x_max_a = float(2**m - 1)
    narrowest_a = delta_a / 2**m
    widest_c = delta_c * 2**m

    cutoff_a = mode_cutoff(narrowest_a, x_max_a, eps)
    cutoff_b = mode_cutoff(delta_b, float(f_max), eps)
    cutoff_c = mode_cutoff(delta_c, x_max_a, eps)

    # U = V^dagger (e^{-iP}) V, and each V_{a,N,m} is 2m copies of V_alpha,
    # each of which extracts an LSB from A and one from C.
    extractions = 2 * (2 * m) * 2

    return {
        "f_max": f_max,
        "narrowest_a": narrowest_a,
        "widest_c": widest_c,
        "cutoff_a": cutoff_a,
        "cutoff_b": cutoff_b,
        "cutoff_c": cutoff_c,
        "lsb_fidelity_a": (1 + lsb_kickback(delta_a)) / 2,
        "lsb_fidelity_c": (1 + lsb_kickback(widest_c)) / 2,
        "lsb_extractions": extractions,
        "state_bytes": 2 * cutoff_a * cutoff_b * cutoff_c * 16,
    }


# ---------------------------------------------------------------------------
# Classical post-processing (Proposition 1, Section 3)
# ---------------------------------------------------------------------------


def discretize(w: float, N: int) -> int:
    r"""Map a homodyne outcome to Shor's register value :math:`c \in \mathbb{Z}_q`.

    The paper's ``discret`` function (Section 3): round the *fractional part*
    of ``w`` to the nearest multiple of :math:`1/q`,

    .. math::

        \mathrm{discret}(w) = \mathrm{round}(q \cdot \mathrm{frac}(w)) \bmod q .

    Only the fractional part carries information --- the comb of peaks sits
    at :math:`w \equiv d/r \pmod 1`, so ``discret`` is translation-invariant
    by construction, and the integer part of ``w`` is discarded.

    Args:
        w: Homodyne outcome in the paper's units, :math:`w = p/2\pi`.
        N: The integer being factored.

    Returns:
        ``c`` in ``range(q)``, with ``q = shor_modulus(N)``.
    """
    q = shor_modulus(N)
    return round(q * float(w - np.floor(w))) % q


def post_process(w: float, a: int, N: int) -> int | None:
    r"""Recover a factor of ``N`` from one homodyne outcome, or return ``None``.

    This is Shor's own post-processing, reached through
    :func:`discretize` (Proposition 1 and Lemma 3.1): the outcome becomes a
    register value :math:`c`, the continued-fraction expansion of :math:`c/q`
    gives a candidate order :math:`r`, and an even :math:`r` with
    :math:`a^{r/2} \not\equiv \pm 1` yields a factor.

    The three candidates :math:`c-1, c, c+1` are all tried, which is the
    relaxation in Eq. 33: a good :math:`c` need only be *within one* of the
    rounded value, since the interval :math:`\Gamma_d(a)` has diameter
    :math:`1/q` and need not sit inside a single rounding cell.

    Args:
        w: Homodyne outcome in units of :math:`p/2\pi`.
        a: The base used in the circuit.
        N: The integer being factored.

    Returns:
        A non-trivial factor of ``N``, or ``None`` on failure.
    """
    from fractions import Fraction

    q = shor_modulus(N)
    c0 = discretize(w, N)
    for offset in (0, -1, 1):
        c = (c0 + offset) % q
        if c == 0:
            continue
        r = Fraction(c, q).limit_denominator(N - 1).denominator
        if r < 2 or r % 2:
            continue
        root = pow(a, r // 2, N)
        if root in (1, N - 1):
            continue
        for candidate in (math.gcd(root - 1, N), math.gcd(root + 1, N)):
            if 1 < candidate < N:
                return candidate
    return None


def gamma_intervals(d: int, r: int, N: int, reach: int = 1) -> list[tuple[float, float]]:
    r"""Return the intervals :math:`\Gamma_d(a)` of Definition 2.1.

    .. math::

        \Gamma_d(a) = \bigcup_{j \in \mathbb{Z}}
            \left[ j + \frac{d}{r} - \frac{1}{2q},\;
                   j + \frac{d}{r} + \frac{1}{2q} \right]

    A family of output distributions is *suitable* for factoring when each
    one puts weight :math:`\Omega(1/r)` in the best of these sets, which is
    what :func:`suitability` measures.

    Args:
        d: Which residue class, in ``range(r)``.
        r: The order of ``a``.
        N: The integer being factored, which fixes ``q``.
        reach: How many periods :math:`j` either side of zero to include.

    Returns:
        A list of ``(low, high)`` pairs.
    """
    q = shor_modulus(N)
    half = 1 / (2 * q)
    return [(j + d / r - half, j + d / r + half) for j in range(-reach, reach + 1)]


# ---------------------------------------------------------------------------
# The paper's closed-form output distribution (Proposition 3, Section 6)
# ---------------------------------------------------------------------------


def ideal_momentum_density(
    w: TensorLike,
    a: int,
    N: int,
    kappa_a: float,
    delta_a: float,
    r: int | None = None,
) -> np.ndarray:
    r"""Return the output density :math:`p_{\Phi_a}(w)` of the circuit.

    This is the paper's own closed form for the homodyne distribution, with
    the sum over residues carried out. Lemma 6.2 gives

    .. math::

        \hat\Theta_k(w) \propto \hat\Psi_{\Delta_A}(w) \frac{1}{r}
            \sum_{z \in \mathbb{Z}} e^{2\pi i (R - \mathrm{ind}_a(k)) z/r}
            \hat\eta_{\kappa_A}(w + z/r)

    and :math:`p_{\Phi_a} = \sum_k |\hat\Theta_k|^2` (Eq. 94). Summing over
    the :math:`r` residues collapses the cross terms, since
    :math:`\sum_{\mathrm{ind} \in \mathbb{Z}_r} e^{-2\pi i\,\mathrm{ind}(z-z')/r}
    = r\,\delta_{z \equiv z'}`, leaving

    .. math::

        p(w) \propto e^{-4\pi^2\Delta_A^2 w^2} \sum_{s=0}^{r-1}
            \Bigl[ \sum_{t \in \mathbb{Z}}
                e^{-2\pi^2 (w + s/r + t)^2/\kappa_A^2} \Bigr]^2 ,

    which is a comb of peaks at :math:`w \equiv d/r \pmod 1` of width
    :math:`\kappa_A/2\pi`, under a Gaussian envelope of width
    :math:`1/(2\pi\Delta_A)`. Note what each parameter does, because it is
    the whole design trade-off: :math:`\kappa_A` (the *envelope* of the GKP
    comb, i.e. how many values of :math:`x` are superposed) sets how *sharp*
    the peaks are, and :math:`\Delta_A` (the width of each GKP peak) sets how
    many of them are visible. :math:`R` drops out entirely --- the output
    distribution is independent of where the register is centred, which is
    Lemma 6.1's point.

    Resolving :math:`d/r` by continued fractions needs peaks narrower than
    :math:`1/2r^2`, i.e. :math:`\kappa_A \lesssim \pi/r^2`, and since the
    envelope must fit inside :math:`\{0, \ldots, 2^m-1\}` that means
    :math:`2^m \gtrsim r^2/\pi`. **That**, rather than the paper's
    :math:`m = 17n`, is the exponent register a given order actually needs:
    :math:`m = 2` for :math:`r = 2` and :math:`m = 3` for :math:`r = 4`.

    Args:
        w: Outcome(s) in units of :math:`p/2\pi`.
        a: Base.
        N: Modulus.
        kappa_a: Envelope parameter of mode A's GKP state.
        delta_a: Peak width of mode A's GKP state.
        r: The order of ``a``, computed if omitted.

    Returns:
        The density at ``w``, normalized to integrate to 1 over the real line.
    """
    w = np.atleast_1d(np.asarray(w, dtype=float))
    order = r if r is not None else multiplicative_order(a, N)

    envelope = np.exp(-4 * np.pi**2 * delta_a**2 * w**2)

    # Only the few integers t nearest -v contribute: the summand has width
    # kappa/(2 pi) in (v + t), which is small wherever this is interesting.
    reach = int(np.ceil(3 * kappa_a / (2 * np.pi))) + 2
    total = np.zeros_like(w)
    for s in range(order):
        v = w + s / order
        nearest = np.round(-v)
        inner = np.zeros_like(w)
        for offset in range(-reach, reach + 1):
            u = v + nearest + offset
            inner += np.exp(-2 * np.pi**2 * u**2 / kappa_a**2)
        total += inner**2

    density = envelope * total
    area = np.trapezoid(density, w) if w.size > 1 else 1.0
    return density / area if area > 0 else density


def factoring_success_probability(
    a: int,
    N: int,
    kappa_a: float,
    delta_a: float,
    points: int = 200_001,
    reach: float | None = None,
) -> dict[str, Any]:
    r"""Integrate the output density against post-processing success.

    Evaluates :func:`ideal_momentum_density` on a fine grid and integrates
    the weight on outcomes that :func:`post_process` turns into a factor.
    This is the per-shot success probability of the quantum subroutine
    *assuming ideal arithmetic* --- the gates' own infidelity, dominated by
    LSB extraction at finite squeezing, is not included and is what the
    circuit simulations measure on top of this.

    Args:
        a: Base, which must be coprime to ``N``.
        N: The integer to factor.
        kappa_a: Envelope parameter of mode A's GKP state.
        delta_a: Peak width of mode A's GKP state.
        points: Grid resolution for the quadrature.
        reach: Half-width of the ``w`` window; defaults to four envelope
            standard deviations, which captures essentially all the weight.

    Returns:
        A dict with ``success`` (the probability), ``order``, the ``m``
        implied by ``kappa_a``, and the per-shot ``factors`` found.
    """
    order = multiplicative_order(a, N)
    if reach is None:
        reach = max(4 / (2 * np.pi * delta_a), 2.0)

    w = np.linspace(-reach, reach, points)
    density = ideal_momentum_density(w, a, N, kappa_a, delta_a, r=order)

    factors: dict[int, float] = {}
    hit = np.zeros_like(w, dtype=bool)
    for i, value in enumerate(w):
        factor = post_process(float(value), a, N)
        if factor is not None:
            hit[i] = True
            factors[factor] = factors.get(factor, 0.0) + float(density[i])

    success = float(np.trapezoid(np.where(hit, density, 0.0), w))
    return {
        "success": success,
        "order": order,
        "implied_m": int(np.ceil(np.log2(max(1 / kappa_a, 2)))),
        "factors": sorted(factors),
    }


# ---------------------------------------------------------------------------
# Matched-register comparison against textbook (DV) Shor
# ---------------------------------------------------------------------------


def dv_shor_success_probability(a: int, N: int, t: int) -> dict[str, Any]:
    r"""Return textbook Shor's per-shot success probability with ``t`` counting qubits.

    Computed exactly, not sampled: the state after modular exponentiation is
    :math:`2^{-t/2}\sum_{x=0}^{2^t-1} \ket{x} \ket{a^x \bmod N}`, so the
    counting register's distribution after the QFT is

    .. math::

        P(c) = \frac{1}{2^{2t}} \sum_{k \in \mathrm{Rem}_{a,N}}
            \Bigl| \sum_{x:\, a^x \equiv k} e^{2\pi i x c/2^t} \Bigr|^2 ,

    which is a dense :math:`2^t \times 2^t` DFT --- trivial for the register
    sizes that are simulable on the CV-DV side. Outcomes are then fed through
    the *same* :func:`post_process` as the CV-DV ones, so the two numbers
    differ only in the physics that produced the distribution.

    The register comparison this supports: at :math:`t = m`, DV Shor needs
    :math:`t + \lceil \log_2 N \rceil` qubits and grows with :math:`N`, while
    the CV-DV circuit needs three oscillators and one qubit *for every*
    :math:`N`. That is the paper's claim, and ``qubits`` below is the
    quantity it is about.

    Args:
        a: Base, coprime to ``N``.
        N: The integer to factor.
        t: Number of counting qubits, i.e. the exponent register size.

    Returns:
        A dict with ``success``, ``order``, ``qubits``, and the ``factors``
        recovered.
    """
    order = multiplicative_order(a, N)
    size = 2**t

    residues = np.array([pow(a, x, N) for x in range(size)])
    phases = np.exp(-2j * np.pi * np.outer(np.arange(size), np.arange(size)) / size)

    probabilities = np.zeros(size)
    for k in np.unique(residues):
        amplitude = phases[:, residues == k].sum(axis=1)
        probabilities += np.abs(amplitude) ** 2
    probabilities /= probabilities.sum()

    factors: dict[int, float] = {}
    success = 0.0
    for c, weight in enumerate(probabilities):
        factor = post_process(c / size, a, N)
        if factor is not None:
            success += float(weight)
            factors[factor] = factors.get(factor, 0.0) + float(weight)

    return {
        "success": success,
        "order": order,
        "qubits": t + int(np.ceil(np.log2(N))),
        "factors": sorted(factors),
    }


# ---------------------------------------------------------------------------
# Composite gates: V_alpha, V_{a,N,m}, U_{a,N,m}
# ---------------------------------------------------------------------------
#
# Each composite has exactly one definition, a ``_queue_*`` function that
# *queues* its gates. ``compute_decomposition`` captures that into a list with
# ``make_qscript``, and the graph-decomposition rule calls it directly.
#
# Do not write a rule that loops over ``compute_decomposition`` applying each
# op: constructing an ``Operation`` inside a queuing context already queues
# it, so ``qml.apply`` on top of that queues every gate **twice**. That bug is
# invisible in ``compute_decomposition`` (which is built outside any queue)
# and invisible in the gate counts; it shows up only as wrong physics on the
# device, and here it silently displaced mode C by 2 instead of 1.


def _queue_v_alpha(alpha: TensorLike, wires: Wires) -> None:
    r"""Queue the seven steps of :math:`V_\alpha` (Eq. 14)."""
    q, mode_a, mode_b, mode_c = wires
    unit = 1 / np.sqrt(2)

    Multiply(2.0, mode_c)
    ExtractLSB([q, mode_a])
    # ctrl e^{+iP} on A: x -> x - x_0
    hqml.CD(unit / 2, 0.0, [q, mode_a])
    hqml.D(unit / 2, np.pi, mode_a)
    if not np.isclose(float(alpha), 1.0):
        ControlledMultiply(alpha, [q, mode_b])
    # ctrl e^{-iP} on C: z -> 2z + x_0
    hqml.CD(unit / 2, np.pi, [q, mode_c])
    hqml.D(unit / 2, 0.0, mode_c)
    ExtractLSB([q, mode_c])
    Multiply(0.5, mode_a)


def _queue_modular_multiply(wires: Wires, a: int, N: int, m: int) -> None:
    r"""Queue :math:`V_{a,N,m}` (Eq. 16)."""
    for i in range(m):
        VAlpha(float(pow(a, 2**i, N)), wires)
    for _ in range(m):
        qml.adjoint(VAlpha(1.0, wires))


def _queue_modular_translate(wires: Wires, a: int, N: int, m: int) -> None:
    r"""Queue :math:`U_{a,N,m}` (Eq. 22)."""
    qml.adjoint(ModularMultiply(a, N, m, wires))
    hqml.Displacement(1 / np.sqrt(2), 0, wires[2])
    ModularMultiply(a, N, m, wires)


class VAlpha(Operation, Hybrid):
    r"""One bit of a controlled multiplication, :math:`V_\alpha` (Eq. 14).

    .. math::

        V_\alpha \bigl(\ket{x}\ket{y}\ket{z}\ket{0}\bigr) \propto
            \ket{(x - x_0)/2} \otimes \ket{\alpha^{x_0} y}
            \otimes \ket{2z + x_0} \otimes \ket{0}

    for :math:`x, z \in \mathbb{Z}` and :math:`y \in \mathbb{R}`, where
    :math:`x_0 = x \bmod 2`. In words: take mode A's least significant bit,
    use it to multiply mode B by :math:`\alpha`, push it onto mode C, and
    shift mode A down by one bit. The qubit is borrowed and returned.

    The seven steps are :math:`M_2` on C, LSB from A, a controlled
    :math:`e^{+iP}` on A, :math:`\mathrm{ctrl}M_\alpha` on B, a controlled
    :math:`e^{-iP}` on C, LSB from C (which resets the qubit, since
    :math:`2z + x_0` has least significant bit :math:`x_0`), and
    :math:`M_{1/2}` on A.

    Note the cost this imposes on any simulation: mode A's peaks are
    **halved** here and mode C's **doubled**, so :math:`m` of these in
    sequence span a factor :math:`2^m` in width, and the Fock cutoff goes as
    the inverse square of the narrowest (see :func:`squeezed_cutoff`).

    **Wire convention**: ``wires = (qubit, A, B, C)``.

    Args:
        alpha (TensorLike): The multiplier :math:`\alpha > 0`. At
            ``alpha == 1`` the controlled multiplication is skipped, which is
            exactly the :math:`V_1^\dagger` used to rewind mode C.
        wires (WiresLike): ``(qubit, A, B, C)``.
        id (str | None): Optional label.

    Raises:
        ValueError: If ``alpha`` is not positive.
    """

    num_wires = 4
    num_params = 1
    grad_method = None
    resource_keys: ClassVar = {"ctrl_steps"}
    type_signature = (
        hqml.wires.Qubit(),
        hqml.wires.Qumode(),
        hqml.wires.Qumode(),
        hqml.wires.Qumode(),
    )

    def __init__(self, alpha: TensorLike, wires: WiresLike = None, id: str | None = None):
        if alpha <= 0:
            raise ValueError(f"V_alpha is defined for alpha > 0, got {alpha}")
        super().__init__(alpha, wires=wires, id=id)

    @staticmethod
    def compute_decomposition(
        alpha: TensorLike, wires: Wires = None, **_: dict[str, Any]
    ) -> Sequence[Operation]:
        return qml.tape.make_qscript(_queue_v_alpha)(alpha, wires).operations

    @property
    def resource_params(self) -> dict[str, Any]:
        alpha = float(self.parameters[0])
        steps = 0 if np.isclose(alpha, 1.0) else _squeeze_steps(np.sqrt(alpha))
        return {"ctrl_steps": steps}

    def label(self, decimals=None, base_label=None, cache=None):
        return super().label(decimals=decimals, base_label=base_label or "V", cache=cache)


class ModularMultiply(Operation, Hybrid):
    r"""Multiply mode B by a pseudomodular power, :math:`V_{a,N,m}` (Eq. 16).

    .. math::

        V_{a,N,m}\bigl(\ket{x}\ket{y}\ket{z}\ket{0}\bigr)
            \propto \ket{x} \otimes \ket{f_{a,N,m}(x)\, y}
            \otimes \ket{z} \otimes \ket{0}

    built as :math:`V_{a^{2^0}} V_{a^{2^1}} \cdots V_{a^{2^{m-1}}}
    (V_1^\dagger)^m`. The first :math:`m` factors do the multiplication, one
    bit of :math:`x` at a time, and leave :math:`x`'s bits stacked in mode C
    in reverse; the :math:`(V_1^\dagger)^m` tail is what puts them back and
    restores modes A and C. Leaving that tail off would be a perfectly good
    multiplier but would entangle C with the answer.

    **Wire convention**: ``wires = (qubit, A, B, C)``.

    Args:
        a (int): Base, coprime to ``N``.
        N (int): Modulus.
        m (int): Bits of the exponent register consumed.
        wires (WiresLike): ``(qubit, A, B, C)``.
        id (str | None): Optional label.
    """

    num_wires = 4
    num_params = 0
    grad_method = None
    resource_keys: ClassVar = {"a", "N", "m"}
    type_signature = (
        hqml.wires.Qubit(),
        hqml.wires.Qumode(),
        hqml.wires.Qumode(),
        hqml.wires.Qumode(),
    )

    def __init__(
        self, a: int, N: int, m: int, wires: WiresLike = None, id: str | None = None
    ):
        if math.gcd(a, N) != 1:
            raise ValueError(f"a={a} must be coprime to N={N}")
        if m < 1:
            raise ValueError(f"m must be at least 1, got {m}")
        super().__init__(wires=wires, id=id)
        self.hyperparameters["a"] = int(a)
        self.hyperparameters["N"] = int(N)
        self.hyperparameters["m"] = int(m)

    @staticmethod
    def compute_decomposition(
        wires: Wires = None, a: int = 2, N: int = 15, m: int = 1, **_: dict[str, Any]
    ) -> Sequence[Operation]:
        return qml.tape.make_qscript(_queue_modular_multiply)(wires, a, N, m).operations

    @property
    def resource_params(self) -> dict[str, Any]:
        return {
            "a": self.hyperparameters["a"],
            "N": self.hyperparameters["N"],
            "m": self.hyperparameters["m"],
        }

    def label(self, decimals=None, base_label=None, cache=None):
        return super().label(decimals=decimals, base_label=base_label or "V(a,N,m)", cache=cache)


class ModularTranslate(Operation, Hybrid):
    r"""Translate mode B by a pseudomodular power, :math:`U_{a,N,m}` (Eq. 22).

    .. math::

        U_{a,N,m} = V_{a,N,m}^\dagger\,
            \bigl(I \otimes e^{-iP} \otimes I \otimes I\bigr)\, V_{a,N,m},
        \qquad \ket{y} \mapsto \ket{y + f_{a,N,m}(x)}

    The conjugation turns a multiplication into an addition, which is what
    the algorithm needs: mode B starts as the :math:`N`-spaced comb
    :math:`M_N\ket{\mathrm{GKP}}`, and *adding* :math:`f_{a,N,m}(x)` to a
    comb of spacing :math:`N` is what makes the subsequent measurement a
    measurement mod :math:`N`. Multiplying it would not.

    One consequence worth knowing when choosing an instance to simulate: if
    mode B starts at :math:`y = 1` instead of the comb, then
    :math:`V_{a,N,m}` alone leaves :math:`\ket{f_{a,N,m}(x)}` --- the same
    state :math:`U_{a,N,m}` reaches from :math:`y = 0` --- at *half* the gate
    count. That shortcut is exact whenever :math:`f_{a,N,m} < N`, so no
    wrap-around is needed, which holds for the small-order bases that are
    simulable anyway.

    **Wire convention**: ``wires = (qubit, A, B, C)``.

    Args:
        a (int): Base, coprime to ``N``.
        N (int): Modulus.
        m (int): Bits of the exponent register consumed.
        wires (WiresLike): ``(qubit, A, B, C)``.
        id (str | None): Optional label.
    """

    num_wires = 4
    num_params = 0
    grad_method = None
    resource_keys: ClassVar = {"a", "N", "m"}
    type_signature = (
        hqml.wires.Qubit(),
        hqml.wires.Qumode(),
        hqml.wires.Qumode(),
        hqml.wires.Qumode(),
    )

    def __init__(
        self, a: int, N: int, m: int, wires: WiresLike = None, id: str | None = None
    ):
        if math.gcd(a, N) != 1:
            raise ValueError(f"a={a} must be coprime to N={N}")
        super().__init__(wires=wires, id=id)
        self.hyperparameters["a"] = int(a)
        self.hyperparameters["N"] = int(N)
        self.hyperparameters["m"] = int(m)

    @staticmethod
    def compute_decomposition(
        wires: Wires = None, a: int = 2, N: int = 15, m: int = 1, **_: dict[str, Any]
    ) -> Sequence[Operation]:
        return qml.tape.make_qscript(_queue_modular_translate)(wires, a, N, m).operations

    @property
    def resource_params(self) -> dict[str, Any]:
        return {
            "a": self.hyperparameters["a"],
            "N": self.hyperparameters["N"],
            "m": self.hyperparameters["m"],
        }

    def label(self, decimals=None, base_label=None, cache=None):
        return super().label(decimals=decimals, base_label=base_label or "U(a,N,m)", cache=cache)


def _v_alpha_resources(ctrl_steps: int) -> dict[Any, int]:
    resources: dict[Any, int] = {
        qml.resource_rep(Multiply, steps=1): 2,
        ExtractLSB: 2,
        hqml.ConditionalDisplacement: 2,
        hqml.Displacement: 2,
    }
    if ctrl_steps:
        resources[qml.resource_rep(ControlledMultiply, steps=ctrl_steps)] = 1
    return resources


@qml.register_resources(_v_alpha_resources)
def _shor_v_alpha_decomp(alpha, wires, **_):
    _queue_v_alpha(alpha, wires)


def _modular_multiply_resources(a: int, N: int, m: int) -> dict[Any, int]:
    resources: dict[Any, int] = {}
    for i in range(m):
        alpha = float(pow(a, 2**i, N))
        steps = 0 if np.isclose(alpha, 1.0) else _squeeze_steps(np.sqrt(alpha))
        key = qml.resource_rep(VAlpha, ctrl_steps=steps)
        resources[key] = resources.get(key, 0) + 1
    resources[adjoint_resource_rep(VAlpha, {"ctrl_steps": 0})] = m
    return resources


@qml.register_resources(_modular_multiply_resources)
def _shor_modular_multiply_decomp(wires, a=2, N=15, m=1, **_):
    _queue_modular_multiply(wires, a, N, m)


def _modular_translate_resources(a: int, N: int, m: int) -> dict[Any, int]:
    base = {"a": a, "N": N, "m": m}
    return {
        qml.resource_rep(ModularMultiply, **base): 1,
        adjoint_resource_rep(ModularMultiply, base): 1,
        hqml.Displacement: 1,
    }


@qml.register_resources(_modular_translate_resources)
def _shor_modular_translate_decomp(wires, a=2, N=15, m=1, **_):
    _queue_modular_translate(wires, a, N, m)


qml.add_decomps(VAlpha, _shor_v_alpha_decomp)
qml.add_decomps(ModularMultiply, _shor_modular_multiply_decomp)
qml.add_decomps(ModularTranslate, _shor_modular_translate_decomp)


# ---------------------------------------------------------------------------
# Homodyne readout from a Fock-space state
# ---------------------------------------------------------------------------


def _oscillator_basis(p: np.ndarray, cutoff: int) -> np.ndarray:
    r"""Return the matrix :math:`\varphi_n(p)` for ``n < cutoff``.

    Built from the stable three-term recurrence

    .. math::

        \varphi_n(p) = \sqrt{2/n}\, p\, \varphi_{n-1}(p)
            - \sqrt{(n-1)/n}\, \varphi_{n-2}(p),

    rather than from :func:`scipy.special.eval_hermite`, whose
    :math:`H_n` overflows well before the cutoffs this algorithm needs
    (:math:`n \sim 300`) even though the normalized product is of order one.
    """
    basis = np.empty((cutoff, p.size))
    basis[0] = np.pi**-0.25 * np.exp(-(p**2) / 2)
    if cutoff > 1:
        basis[1] = np.sqrt(2.0) * p * basis[0]
    for n in range(2, cutoff):
        basis[n] = np.sqrt(2.0 / n) * p * basis[n - 1] - np.sqrt((n - 1) / n) * basis[n - 2]
    return basis


def fock_momentum_density(rho: np.ndarray, w: np.ndarray) -> np.ndarray:
    r"""Return the homodyne :math:`P` density of a Fock-space density matrix.

    .. math::

        p(w) = 2\pi \bra{p} \rho \ket{p}, \qquad p = 2\pi w,
        \qquad \braket{p | n} = (-i)^n \varphi_n(p)

    The outcome is returned in the paper's units :math:`w = p/2\pi`, matching
    :func:`ideal_momentum_density` and :func:`post_process`, so a Fock
    simulation and the closed form can be compared directly.

    Note:
        The :math:`(-i)^n` is the only thing that distinguishes this from a
        position-quadrature readout, and it matters: it is what turns the
        comb of position peaks into the comb of momentum peaks at
        :math:`w \equiv d/r`. Dropping it would silently give the
        :math:`Q`-quadrature answer, which carries no period information.

    Args:
        rho: Reduced density matrix of the measured mode, shape
            ``(cutoff, cutoff)``.
        w: Outcomes at which to evaluate, in units of :math:`p/2\pi`.

    Returns:
        The density at each ``w``, normalized to unit area over ``w``.
    """
    w = np.atleast_1d(np.asarray(w, dtype=float))
    cutoff = rho.shape[0]
    basis = _oscillator_basis(2 * np.pi * w, cutoff)
    phases = (-1j) ** np.arange(cutoff)
    amplitudes = basis * phases[:, None]
    density = np.einsum("nw,nm,mw->w", amplitudes.conj(), rho, amplitudes).real
    area = np.trapezoid(density, w)
    return density / area if area > 0 else density


def fock_amplitudes(x: np.ndarray, psi: np.ndarray, cutoff: int) -> np.ndarray:
    r"""Project a position wavefunction onto the Fock basis.

    .. math:: c_n = \int \varphi_n(x)\, \psi(x)\, dx

    The bridge between this benchmark's two simulators: it turns a GKP comb
    built on a position grid (:func:`.shor_reference.comb_wavefunction`) into
    the Fock amplitudes a truncated simulation needs. There is no general
    qumode state preparation in hybridlane --- ``FockState`` makes a definite
    :math:`\ket n`, and PennyLane's ``StatePrep`` insists on a power-of-two
    length --- so a comb has to arrive this way rather than as a gate
    sequence.

    The returned norm is itself a truncation diagnostic: a comb whose
    amplitudes do not sum to 1 does not fit under ``cutoff``, and the shortfall
    is exactly the weight the simulation would silently discard.

    Args:
        x: Position grid, uniformly spaced.
        psi: Wavefunction sampled on ``x``, normalized as
            :math:`\sum |\psi|^2 = 1` (the convention of
            :mod:`.shor_reference`).
        cutoff: Number of Fock levels to project onto.

    Returns:
        Complex amplitudes of shape ``(cutoff,)``, not renormalized.
    """
    dx = float(x[1] - x[0])
    basis = _oscillator_basis(np.asarray(x, dtype=float), cutoff)
    return (basis @ np.asarray(psi)) * np.sqrt(dx)
