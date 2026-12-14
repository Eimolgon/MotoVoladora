"""Phase 1 acceptance: the model reproduces Meijaard et al. (2007).

Fast tests use the cached symbolic matrices (.cache/); the first run after a
change to model.py, dynamics.py or linear.py forms them again (about 20 s).
"""
import numpy as np
import pytest
from scipy.optimize import brentq

import forms
import linear
import parameters as P
from eigen_plots import stability_boundaries, state_matrix_from_MCK

ref = P.benchmark_reference
G = P.meijaard2007['g']


def kane_numeric():
    return linear.evaluate(linear.kane_matrices(), P.benchmark_to_model())


# --- the reference values themselves ------------------------------------

def test_reference_values_are_consistent():
    """The typed reference matrices give the published critical speeds."""
    A = state_matrix_from_MCK(ref['M'], ref['C1'], ref['K0'], ref['K2'], G)
    f = lambda v: np.max(np.linalg.eigvals(A(v)).real)
    assert np.isclose(brentq(f, 3, 5, xtol=1e-14), ref['v_weave'], atol=1e-9)
    assert np.isclose(brentq(f, 5.5, 7, xtol=1e-14), ref['v_capsize'], atol=1e-9)


# --- the model ---------------------------------------------------------

@pytest.mark.parametrize('name', linear.MATRICES)
def test_kane_matrix_matches_benchmark(name):
    np.testing.assert_allclose(kane_numeric()[name], ref[name], rtol=1e-12, atol=1e-12)


def test_kane_critical_speeds():
    n = kane_numeric()
    A = state_matrix_from_MCK(n['M'], n['C1'], n['K0'], n['K2'], G)
    vb = stability_boundaries(A, 0.1, 10)
    np.testing.assert_allclose(vb, [ref['v_weave'], ref['v_capsize']], atol=1e-9)


@pytest.mark.parametrize('v', [0.0, 1.0, 2.5, 4.0, 5.0, 6.0, 8.0, 10.0])
def test_kane_eigenvalues_match_published_matrices(v):
    """Eigenvalues of the model and of the published M, C1, K0, K2."""
    n = kane_numeric()
    lam = np.sort_complex(np.linalg.eigvals(
        state_matrix_from_MCK(n['M'], n['C1'], n['K0'], n['K2'], G)(v)))
    lam_ref = np.sort_complex(np.linalg.eigvals(
        state_matrix_from_MCK(ref['M'], ref['C1'], ref['K0'], ref['K2'], G)(v)))
    np.testing.assert_allclose(lam, lam_ref, atol=1e-10)


# --- the printed forms -------------------------------------------------

@pytest.mark.parametrize('form', ['appendix', 'dof', 'kane-form'])
def test_printed_form_matches_benchmark(form):
    num = {'appendix': lambda: forms.appendix_numeric()[0],
           'dof': forms.dof_numeric,
           'kane-form': forms.kane_form_numeric}[form]()
    for k in linear.MATRICES:
        np.testing.assert_allclose(num[k], ref[k], atol=1e-12, err_msg=k)


def test_handwritten_forms_equal_kane_at_random_parameters():
    _, worst = forms.verify(n_random=3, kane_form_check=False, out=lambda *_: None)
    assert worst['appendix'] < 1e-12
    assert worst['dof'] < 1e-12
