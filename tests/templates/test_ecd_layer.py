# SPDX-FileCopyrightText: 2025 Battelle Memorial Institute
# SPDX-License-Identifier: BSD-2-Clause

"""Tests for ECDLayer and random_ecd_params.

ECDLayer is a single-layer ECD VQE ansatz block operating on 1 qubit and
2 qumodes.  Each layer applies:

    L = R(θ₁, φ₁) → ECD(β₁) on qumode 0
        R(θ₂, φ₂) → ECD(β₂) on qumode 1

where R(θ, φ) = RZ(-φ) RX(θ) RZ(φ) and ECD(β) is the Echoed Conditional
Displacement with complex amplitude β = |β| exp(iφ).

random_ecd_params is a helper that generates random initial parameters for
a circuit of ndepth ECDLayer layers.
"""

import hybridlane as hqml
import numpy as np
import pytest

from hyqbench.templates import ECDLayer, random_ecd_params

# Fixed parameter set used across structural tests
_PARAMS = [0.5, 0.1, 0.3, 0.2, 0.4, 0.6, 0.7, 0.8]
_WIRES = ["q", "m0", "m1"]


@pytest.mark.usefixtures("enable_graph_decomp")
class TestECDLayer:
    # -----------------------------------------------------------------------
    # Structural tests
    # -----------------------------------------------------------------------

    @pytest.mark.unit
    def test_resource_params(self):
        """resource_params returns {}.

        The layer has a fixed structure (always 2 ECDs, 4 RZs, 2 RXs)
        regardless of parameter values, so there are no tunable resource keys.
        An incorrect return would silently break PennyLane's resource
        estimation framework.
        """
        op = ECDLayer(*_PARAMS, wires=_WIRES)
        assert op.resource_params == {}

    @pytest.mark.unit
    def test_type_signature(self):
        """type_signature is (Qubit, Qumode, Qumode).

        Unlike StateTransferCVtoDV, this is a fixed 3-wire signature
        independent of depth or parameter values.  hybridlane enforces
        wire types at circuit build time, so this must be correct.
        """
        op = ECDLayer(*_PARAMS, wires=_WIRES)
        sig = op.type_signature
        assert len(sig) == 3
        assert isinstance(sig[0], hqml.wires.Qubit)
        assert isinstance(sig[1], hqml.wires.Qumode)
        assert isinstance(sig[2], hqml.wires.Qumode)

    @pytest.mark.unit
    def test_label(self):
        """label() returns 'ECD-L'."""
        op = ECDLayer(*_PARAMS, wires=_WIRES)
        assert op.label() == "ECD-L"

    @pytest.mark.unit
    def test_ecd_gate_count(self):
        """Decomposition contains exactly 2 ECD gates, one per qumode.

        Each layer entangles the qubit with the primary qumode via ECD(β₁)
        and with the auxiliary qumode via ECD(β₂).  ECDs are the expensive
        hybrid operations on hardware, so 2 per layer is the key resource
        metric.
        """
        ops = ECDLayer.compute_decomposition(*_PARAMS, wires=_WIRES)
        ecd_ops = [o for o in ops if type(o).__name__ == "EchoedConditionalDisplacement"]
        assert len(ecd_ops) == 2

    @pytest.mark.unit
    def test_ecd_gate_targets(self):
        """The two ECD gates target the primary qumode first, then auxiliary.

        Wire order matches the constructor: (qubit, qumode_primary,
        qumode_auxiliary).  Swapping them would silently entangle the wrong
        qumode at each layer.
        """
        ops = ECDLayer.compute_decomposition(*_PARAMS, wires=_WIRES)
        ecd_ops = [o for o in ops if type(o).__name__ == "EchoedConditionalDisplacement"]
        assert ecd_ops[0].wires[1] == "m0", "First ECD should target the primary qumode"
        assert ecd_ops[1].wires[1] == "m1", "Second ECD should target the auxiliary qumode"

    @pytest.mark.unit
    def test_ecd_parameters(self):
        """ECD gates receive the correct (magnitude, argument) from the layer params.

        Layer params are ordered: beta1_mag, beta1_arg, ..., beta2_mag, beta2_arg, ...
        Swapped magnitude/argument would produce a valid but incorrect displacement.
        """
        beta1_mag, beta1_arg = _PARAMS[0], _PARAMS[1]
        beta2_mag, beta2_arg = _PARAMS[4], _PARAMS[5]

        ops = ECDLayer.compute_decomposition(*_PARAMS, wires=_WIRES)
        ecd_ops = [o for o in ops if type(o).__name__ == "EchoedConditionalDisplacement"]

        assert float(ecd_ops[0].parameters[0]) == pytest.approx(beta1_mag)
        assert float(ecd_ops[0].parameters[1]) == pytest.approx(beta1_arg)
        assert float(ecd_ops[1].parameters[0]) == pytest.approx(beta2_mag)
        assert float(ecd_ops[1].parameters[1]) == pytest.approx(beta2_arg)


class TestRandomECDParams:
    @pytest.mark.unit
    @pytest.mark.parametrize("ndepth", [1, 3, 5, 10])
    def test_shape(self, ndepth):
        """Returns a flat array of shape (8 * ndepth,).

        8 parameters per layer: beta1_mag, beta1_arg, theta1, phi1,
        beta2_mag, beta2_arg, theta2, phi2.
        """
        p = random_ecd_params(ndepth)
        assert p.shape == (8 * ndepth,)

    @pytest.mark.unit
    def test_reproducible_with_same_seed(self):
        """Same RNG seed produces identical parameter arrays."""
        p_a = random_ecd_params(5, rng=np.random.default_rng(42))
        p_b = random_ecd_params(5, rng=np.random.default_rng(42))
        assert np.array_equal(p_a, p_b)

    @pytest.mark.unit
    def test_different_seeds_differ(self):
        """Different RNG seeds produce different parameter arrays."""
        p_a = random_ecd_params(5, rng=np.random.default_rng(42))
        p_b = random_ecd_params(5, rng=np.random.default_rng(99))
        assert not np.array_equal(p_a, p_b)

    @pytest.mark.unit
    def test_parameter_ranges(self):
        """All parameters fall within their expected sampling ranges.

        Uses ndepth=1000 to get sufficient statistics without being
        a stochastic test — the bounds are hard (uniform distribution),
        so the min/max should be within machine precision of [0, limit).
        """
        p = random_ecd_params(1000, rng=np.random.default_rng(0)).reshape(-1, 8)
        # Column layout: beta1_mag, beta1_arg, theta1, phi1,
        #                beta2_mag, beta2_arg, theta2, phi2
        beta_mag = np.concatenate([p[:, 0], p[:, 4]])
        beta_arg = np.concatenate([p[:, 1], p[:, 5]])
        theta = np.concatenate([p[:, 2], p[:, 6]])
        phi = np.concatenate([p[:, 3], p[:, 7]])

        assert beta_mag.min() >= 0.0
        assert beta_mag.max() < 3.0
        assert beta_arg.min() >= 0.0
        assert beta_arg.max() < 2 * np.pi
        assert theta.min() >= 0.0
        assert theta.max() < np.pi
        assert phi.min() >= 0.0
        assert phi.max() < 2 * np.pi
