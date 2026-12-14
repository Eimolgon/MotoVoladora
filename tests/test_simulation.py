"""Nonlinear checks of Phase 1 (needs eom/: python eom.py --print export)."""
from pathlib import Path

import numpy as np
import pytest

import parameters as P

pytestmark = pytest.mark.skipif(not Path('eom/eom_numeric.py').exists(),
                                reason='run: python eom.py --print export')


@pytest.fixture(scope='module')
def sim():
    from simulate import Simulation
    return Simulation(P.benchmark_to_model())


@pytest.mark.parametrize('v', [3.0, 5.0, 8.0])
def test_energy_is_conserved(sim, v):
    """No inputs, no dissipation: total energy stays constant, also while
    the bicycle falls (until 60 deg roll)."""
    x0 = sim.initial_state(v, u_phi=0.5)
    sol, _ = sim.run(x0, t_end=4.0)
    E = np.array([sim.energy(x) for x in sol.y.T])
    assert np.abs(E - E[0]).max() / abs(E[0]) < 1e-8


def test_constraints_hold(sim):
    x0 = sim.initial_state(5.0, u_phi=0.5)
    _, drift = sim.run(x0, t_end=4.0)
    assert drift[0] < 1e-9 and drift[1] < 1e-7


def test_small_perturbation_matches_linear_model(sim):
    """Nonlinear and linear responses converge quadratically."""
    import linear
    from eigen_plots import state_matrix_from_MCK
    from simulate import linear_response
    n = linear.evaluate(linear.kane_matrices(), P.benchmark_to_model())
    A = state_matrix_from_MCK(n['M'], n['C1'], n['K0'], n['K2'], 9.81)(5.0)
    i = sim.idx('varphi(t)')
    rel = []
    for a in (0.05, 0.005):
        sol, _ = sim.run(sim.initial_state(5.0, u_phi=a), t_end=2.0)
        lin = linear_response(A, np.array([0, 0, a, 0]), sol.t)
        rel.append(np.abs(sol.y[i] - lin[:, 0]).max() / np.abs(lin[:, 0]).max())
    assert rel[1] < rel[0] / 50          # 10x smaller input -> ~100x smaller error
