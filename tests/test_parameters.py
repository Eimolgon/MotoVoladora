"""Parameter sets and conversions."""
import numpy as np

import forms
import parameters as P


def test_round_trip_model_benchmark():
    B = P.model_to_benchmark(P.benchmark_to_model())
    for k, v in P.meijaard2007.items():
        assert np.isclose(B[k], v, atol=1e-12), k
    assert abs(B['front_contact_z']) < 1e-12


def test_dof_definitions_match_lumped_quantities():
    """The printed chain (eom.py --print definitions --form dof) evaluates to
    parameters.lumped_from_benchmark."""
    B = P.meijaard2007
    vals = {forms.S('lambda' if k == 'lam' else k): v for k, v in B.items()}
    ref = P.lumped_from_benchmark(B)
    for sym, expr in forms.dof_definitions():
        vals[sym] = float(expr.xreplace(vals))
        key = forms.G_NAMES.get(sym)
        if key:
            assert np.isclose(vals[sym], ref[key], atol=1e-12), key


def test_gonzalez2024_aero_values():
    # paper: L = 0.1225 V^2 for C_L = 2, i.e. 1225 N at 100 m/s
    _, L = P.gonzalez2024_aero(100.0, 2.0)
    assert np.isclose(L, 1225.0)
    N_r, N_f = P.gonzalez2024_normal_loads(0.0, 0.0, 0.0)
    assert np.isclose(N_r + N_f, P.gonzalez2024['m'] * P.gonzalez2024['g'])
