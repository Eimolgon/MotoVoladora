"""Linearisation about upright straight running, symbolic in the parameters
and the speed v. Gives the benchmark form

    M q'' + v C1 q' + (g K0 + v^2 K2) q = f,   q = [phi, delta],  f = [T_phi, T_delta]

Kane's equations are  MM(q) u' = F(q, u, r):  3 dynamic rows (one per
independent speed) and 5 rows of differentiated constraints. Only the dynamic
rows are needed here; the dependent coordinate and speeds are eliminated with
the constraints, linearised at the same point.
"""
import hashlib
from pathlib import Path

import numpy as np
import sympy as sp
import sympy.physics.mechanics as me

import model as m

CACHE = Path('.cache')
MATRICES = ('M', 'C1', 'K0', 'K2')

v = sp.Symbol('v', positive=True)


def operating_point():
    """Upright, straight, constant speed v (z down: forward roll = negative spin)."""
    q0 = {q: 0 for q in m.q_all}
    u0 = {u: 0 for u in m.u_all}
    u0.update({m.u_x1: v, m.u_R: -v / m.r_R, m.u_F: -v / m.r_F})
    r0 = {m.T_phi: 0, m.T_delta: 0}
    return q0, u0, r0


def _jac_at(expr, wrt, q0, u0, r0, kind):
    """Jacobian at the operating point. Substitute what is not differentiated
    first: this keeps the expressions small."""
    if kind == 'q':                       # d/dq: fix speeds and other coordinates
        keep = set(wrt)
        pre = {**u0, **r0, **{q: 0 for q in q0 if q not in keep}}
        post = {q: 0 for q in wrt}
    elif kind == 'u':
        pre = {**q0, **r0}
        post = u0
    else:                                  # inputs
        pre = {**q0, **u0}
        post = r0
    e = sp.Matrix(expr).xreplace(pre)
    return e.jacobian(wrt).xreplace(post)


def linear_matrices(kane, simplify=True):
    """Return symbolic M, C1, K0, K2 (2x2) and the input matrix H (f = H r)."""
    q0, u0, r0 = operating_point()
    u_order = list(kane.u)
    q_var = [m.phi, m.delta, m.mu]
    i_ind = [u_order.index(u) for u in m.u_ind]
    i_dep = [u_order.index(u) for u in m.u_dep]

    # Holonomic constraint: dmu = T_q[2] [dphi, ddelta]
    h = _jac_at([m.f_hol], q_var, q0, u0, r0, 'q')
    T_q = sp.zeros(3, 2)
    T_q[0, 0] = T_q[1, 1] = 1
    T_q[2, :] = -h[0, :2] / h[0, 2]

    # Velocity constraints: du = T_qu q + T_uu q'   (q = [phi, delta])
    fv = m.velocity_constraints
    G_u = _jac_at(fv, u_order, q0, u0, r0, 'u')
    G_q = _jac_at(fv, q_var, q0, u0, r0, 'q')
    S = sp.zeros(8, 2)                     # du from q' (independent speeds)
    S[u_order.index(m.u_phi), 0] = 1
    S[u_order.index(m.u_delta), 1] = 1
    Gd = G_u.extract(list(range(5)), i_dep)
    Gi = G_u.extract(list(range(5)), i_ind)
    T_uu, T_qu = S.copy(), sp.zeros(8, 2)
    dep_from_qd = -Gd.LUsolve(Gi * S.extract(i_ind, [0, 1]))
    dep_from_q = -Gd.LUsolve(G_q * T_q)
    for k, i in enumerate(i_dep):
        T_uu[i, :] = dep_from_qd[k, :]
        T_qu[i, :] = dep_from_q[k, :]

    # Linearised Kane equations, all 8 rows:  MM du' = F_q dq + F_u du + H_r r
    # (rows 3..7 are the differentiated velocity constraints; they must be used
    #  as such: they carry yaw-rate terms that the linearised constraints lose)
    MM = sp.Matrix(kane.mass_matrix).xreplace(q0)
    F = sp.Matrix(kane.forcing)
    F_q = _jac_at(F, q_var, q0, u0, r0, 'q')
    F_u = _jac_at(F, u_order, q0, u0, r0, 'u')
    F_r = _jac_at(F, [m.T_phi, m.T_delta], q0, u0, r0, 'r')

    # Right-hand side as  R_q q + R_qd q' + R_r r
    R_q = F_q * T_q + F_u * T_qu
    R_qd = F_u * T_uu
    R_r = F_r

    # Eliminate the dependent accelerations with the constraint rows (3..7)
    i_dyn, i_con = [0, 1, 2], [3, 4, 5, 6, 7]
    MMdi = MM.extract(i_dyn, i_ind)
    MMdd = MM.extract(i_dyn, i_dep)
    Gd = MM.extract(i_con, i_dep)
    Gi = MM.extract(i_con, i_ind)
    X = MMdd * Gd.inv()
    M3 = MMdi - X * Gi                      # acts on [u_phi', u_delta', u_R']
    def red(R):
        return R.extract(i_dyn, list(range(R.shape[1]))) - X * R.extract(i_con, list(range(R.shape[1])))
    R3_q, R3_qd, R3_r = red(R_q), red(R_qd), red(R_r)

    # Kane's order of u_ind is [u_phi, u_delta, u_R]. Eliminate u_R' (Schur).
    a_, b_ = [0, 1], [2]
    Maa, Mab = M3.extract(a_, a_), M3.extract(a_, b_)
    Mba, Mbb = M3.extract(b_, a_), M3.extract(b_, b_)
    Y = Mab * Mbb.inv()
    M_ = Maa - Y * Mba
    def red2(R):
        return R.extract(a_, list(range(R.shape[1]))) - Y * R.extract(b_, list(range(R.shape[1])))
    C_ = -red2(R3_qd)
    K_ = -red2(R3_q)
    H = red2(R3_r)

    Hinv = H.inv()                         # normalise to f = [T_phi, T_delta]
    M_, C_, K_ = Hinv * M_, Hinv * C_, Hinv * K_

    # Split by powers: C = v C1, K = g K0 + v^2 K2
    C1 = (C_ / v).applyfunc(sp.expand)
    K0 = K_.applyfunc(lambda e: sp.expand(e).coeff(m.g))
    K2 = K_.applyfunc(lambda e: sp.expand(e).coeff(v, 2))
    mats = dict(M=M_, C1=C1, K0=K0, K2=K2)
    if simplify:
        mats = {k: M.applyfunc(_simp) for k, M in mats.items()}
    return mats


def _source_hash():
    h = hashlib.sha1()
    for f in ('model.py', 'dynamics.py', 'linear.py'):
        h.update(Path(f).read_bytes())
    return h.hexdigest()[:12]


def kane_matrices(use_cache=True):
    """Symbolic M, C1, K0, K2 from Kane's equations, in model.py symbols.
    Cached on disk; the cache is rebuilt when model.py, dynamics.py or
    linear.py change."""
    import pickle
    path = CACHE / f'linear_{_source_hash()}.pkl'
    if use_cache and path.exists():
        return pickle.loads(path.read_bytes())
    import dynamics
    mats = linear_matrices(dynamics.form_eom(), simplify=False)
    mats = {k: mats[k] for k in MATRICES}
    CACHE.mkdir(exist_ok=True)
    path.write_bytes(pickle.dumps(mats))
    return mats


def evaluate(mats, values):
    """Numeric 2x2 arrays from symbolic matrices; `values` keyed by symbol name."""
    from parameters import subs_dict
    out = {}
    for k, A in mats.items():
        out[k] = np.array(A.xreplace(subs_dict(values, A.free_symbols)).evalf(),
                          dtype=float)
    return out


def _simp(e):
    e = sp.trigsimp(sp.together(sp.expand(e)))
    return sp.factor_terms(sp.simplify(e))
