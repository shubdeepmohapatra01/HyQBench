# SPDX-FileCopyrightText: 2025 Battelle Memorial Institute
# SPDX-License-Identifier: BSD-2-Clause
"""Shared fixtures for the HyQBench suite's tests."""

import pennylane as qml
import pytest


@pytest.fixture(autouse=True)
def enable_graph_decomp():
    """Enable graph-based decomposition for every test.

    Benchmarks register their custom gates' decompositions with
    ``qml.add_decomps``, which only take effect under graph-based
    decomposition. Without it, execution fails with
    ``DeviceError: Unsupported hybrid operation ...``.
    """
    qml.decomposition.enable_graph()
    yield
    qml.decomposition.disable_graph()
