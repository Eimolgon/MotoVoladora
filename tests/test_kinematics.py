"""Kinematics checks with the benchmark geometry. Run with:  pytest -v"""
import numpy as np
import pytest
import sympy as sp
import sympy.physics.mechanics as me

import model as m
from parameters import benchmark_to_model, meijaard2007, subs_dict

P = benchmark_to_model()
B = meijaard2007
ZERO = {m.psi: 0, m.phi: 0, m.mu: 0, m.delta: 0, m.x_1: 0, m.y_1: 0}


def num(vec, frame, extra=None):
    """Evaluate a sympy vector numerically in `frame` as a numpy array."""
    vals = {**ZERO, **(extra or {})}
    expr = vec.to_matrix(frame).subs(vals)
    expr = expr.subs(subs_dict(P, expr.free_symbols))
    return np.array(expr.evalf(), dtype=float).ravel()


def test_rear_axle_height():
    assert np.allclose(num(m.O_R.pos_from(m.O_1), m.J_0), [0, 0, -B['r_R']])


def test_front_axle_position():
    # front axle at x = w, z = -r_F in the reference configuration
    assert np.allclose(num(m.O_F.pos_from(m.O_1), m.J_0), [B['w'], 0, -B['r_F']])


def test_front_contact_reference():
    # front contact on the ground at x = w: pitch mu = 0 is consistent
    assert np.allclose(num(m.O_2.pos_from(m.O_1), m.J_0), [B['w'], 0, 0], atol=1e-12)


def test_trail():
    # steering axis meets the ground c ahead of the front contact
    p_D = num(m.O_D.pos_from(m.O_1), m.J_0)
    s = num(m.J_C.z, m.J_0)               # steering axis, pointing down
    ground = p_D + (-p_D[2] / s[2]) * s   # intersection with z = 0
    assert np.isclose(ground[0] - B['w'], B['c'])


def test_steer_axis_tilt():
    s = num(m.J_C.z, m.J_0)
    assert np.isclose(np.arccos(s[2]), B['lam'])


def test_rear_contact_stays_below_axle_when_rolled():
    # the rear wheel centre lies straight up the wheel plane from O_1
    r = num(m.O_R.pos_from(m.O_1), m.J_0, {m.phi: 0.4, m.psi: 0.7})
    assert np.isclose(np.linalg.norm(r), B['r_R'])
    assert np.isclose(r[2], -B['r_R'] * np.cos(0.4))


@pytest.mark.parametrize("phi, delta", [(0.0, 0.0), (0.2, 0.3), (-0.5, 0.8)])
def test_pitch_solves_front_contact(phi, delta):
    f = m.f_hol.subs({m.phi: phi, m.delta: delta, m.psi: 0.0})
    f = f.subs(subs_dict(P, f.free_symbols))
    mu_ = sp.Symbol('mu_')                # nsolve needs a plain symbol, not mu(t)
    f = f.subs(m.mu, mu_)
    mu_sol = sp.nsolve(f, mu_, 0.0)
    assert abs(float(f.subs(mu_, mu_sol))) < 1e-12
    if phi == 0 and delta == 0:
        assert abs(float(mu_sol)) < 1e-12
