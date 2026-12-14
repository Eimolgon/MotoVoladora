"""Printed forms of the linearised equations
    M q'' + v C1 q' + (g K0 + v^2 K2) q = f,   q = [phi, delta],  f = [T_phi, T_delta]

Three forms of the SAME equations, each can be evaluated numerically, so each
can be checked against the benchmark on its own:

  appendix  Meijaard et al. (2007), Appendix A: composite quantities
            (m_T, x_T, z_T, I_Txx, ..., I_All, S_A, ...) and the matrix entries
            written with them.
  dof       Gonzalez, Hernandez & Vasquez (2024): one equation per degree of
            freedom (roll, steer) in lumped quantities (m, b, h, I_xx, ...,
            m_f, e_f, h_f, I_fzz, ...).
  kane      Derived here from Kane's equations (linear.py), in the symbols of
            model.py; each entry written as a sum over the masses and inertias
            with simplified geometric coefficients.

The appendix and dof forms are written by hand from the literature; the kane
form is derived. verify() shows that all three agree.
"""
import pickle

import numpy as np
import sympy as sp
import sympy.physics.mechanics as me

import linear
import model as m
import parameters as P

Q = ('phi', 'delta')
Q_TEXT = {'phi': 'φ', 'delta': 'δ'}
Q_LATEX = {'phi': r'\varphi', 'delta': r'\delta'}
MAT_LATEX = {'M': 'M', 'C1': 'C_1', 'K0': 'K_0', 'K2': 'K_2'}
S = sp.Symbol


# =========================================================================
# 1. Appendix form (Meijaard et al. 2007)
# =========================================================================

class A:
    """Symbols of the benchmark, Meijaard et al. (2007) names."""
    w, c, lam, g = S('w'), S('c'), S('lambda'), S('g')
    r_R, m_R, I_Rxx, I_Ryy = S('r_R'), S('m_R'), S('I_Rxx'), S('I_Ryy')
    x_B, z_B, m_B = S('x_B'), S('z_B'), S('m_B')
    I_Bxx, I_Byy, I_Bzz, I_Bxz = S('I_Bxx'), S('I_Byy'), S('I_Bzz'), S('I_Bxz')
    x_H, z_H, m_H = S('x_H'), S('z_H'), S('m_H')
    I_Hxx, I_Hyy, I_Hzz, I_Hxz = S('I_Hxx'), S('I_Hyy'), S('I_Hzz'), S('I_Hxz')
    r_F, m_F, I_Fxx, I_Fyy = S('r_F'), S('m_F'), S('I_Fxx'), S('I_Fyy')
    # composite quantities
    m_T, x_T, z_T = S('m_T'), S('x_T'), S('z_T')
    I_Txx, I_Txz, I_Tzz = S('I_Txx'), S('I_Txz'), S('I_Tzz')
    m_A, x_A, z_A = S('m_A'), S('x_A'), S('z_A')
    I_Axx, I_Axz, I_Azz = S('I_Axx'), S('I_Axz'), S('I_Azz')
    u_A, I_All, I_Alx, I_Alz = S('u_A'), S('I_Alambdalambda'), S('I_Alambdax'), S('I_Alambdaz')
    mu, S_R, S_F, S_T, S_A = S('mu'), S('S_R'), S('S_F'), S('S_T'), S('S_A')


def appendix_definitions():
    """Composite quantities, in order (Meijaard et al. 2007, Appendix A)."""
    a = A
    sl, cl = sp.sin(a.lam), sp.cos(a.lam)
    return [
        (a.m_T, a.m_R + a.m_B + a.m_H + a.m_F),
        (a.x_T, (a.x_B * a.m_B + a.x_H * a.m_H + a.w * a.m_F) / a.m_T),
        (a.z_T, (-a.r_R * a.m_R + a.z_B * a.m_B + a.z_H * a.m_H - a.r_F * a.m_F) / a.m_T),
        (a.I_Txx, a.I_Rxx + a.I_Bxx + a.I_Hxx + a.I_Fxx + a.m_R * a.r_R**2
         + a.m_B * a.z_B**2 + a.m_H * a.z_H**2 + a.m_F * a.r_F**2),
        (a.I_Txz, a.I_Bxz + a.I_Hxz - a.m_B * a.x_B * a.z_B - a.m_H * a.x_H * a.z_H
         + a.m_F * a.w * a.r_F),
        (a.I_Tzz, a.I_Rxx + a.I_Bzz + a.I_Hzz + a.I_Fxx + a.m_B * a.x_B**2
         + a.m_H * a.x_H**2 + a.m_F * a.w**2),
        (a.m_A, a.m_H + a.m_F),
        (a.x_A, (a.x_H * a.m_H + a.w * a.m_F) / a.m_A),
        (a.z_A, (a.z_H * a.m_H - a.r_F * a.m_F) / a.m_A),
        (a.I_Axx, a.I_Hxx + a.I_Fxx + a.m_H * (a.z_H - a.z_A)**2
         + a.m_F * (a.r_F + a.z_A)**2),
        (a.I_Axz, a.I_Hxz - a.m_H * (a.x_H - a.x_A) * (a.z_H - a.z_A)
         + a.m_F * (a.w - a.x_A) * (a.r_F + a.z_A)),
        (a.I_Azz, a.I_Hzz + a.I_Fxx + a.m_H * (a.x_H - a.x_A)**2
         + a.m_F * (a.w - a.x_A)**2),
        (a.u_A, (a.x_A - a.w - a.c) * cl - a.z_A * sl),
        (a.I_All, a.m_A * a.u_A**2 + a.I_Axx * sl**2 + 2 * a.I_Axz * sl * cl
         + a.I_Azz * cl**2),
        (a.I_Alx, -a.m_A * a.u_A * a.z_A + a.I_Axx * sl + a.I_Axz * cl),
        (a.I_Alz, a.m_A * a.u_A * a.x_A + a.I_Axz * sl + a.I_Azz * cl),
        (a.mu, a.c / a.w * cl),
        (a.S_R, a.I_Ryy / a.r_R),
        (a.S_F, a.I_Fyy / a.r_F),
        (a.S_T, a.S_R + a.S_F),
        (a.S_A, a.m_A * a.u_A + a.mu * a.m_T * a.x_T),
    ]


def appendix_matrices():
    """Matrix entries in composite quantities (Meijaard et al. 2007, Eqs. A23-A27)."""
    a = A
    sl, cl = sp.sin(a.lam), sp.cos(a.lam)
    return {
        'M': sp.Matrix([[a.I_Txx, a.I_Alx + a.mu * a.I_Txz],
                        [a.I_Alx + a.mu * a.I_Txz,
                         a.I_All + 2 * a.mu * a.I_Alz + a.mu**2 * a.I_Tzz]]),
        'K0': sp.Matrix([[a.m_T * a.z_T, -a.S_A],
                         [-a.S_A, -a.S_A * sl]]),
        'K2': sp.Matrix([[0, (a.S_T - a.m_T * a.z_T) / a.w * cl],
                         [0, (a.S_A + a.S_F * sl) / a.w * cl]]),
        'C1': sp.Matrix([[0, a.mu * a.S_T + a.S_F * cl + a.I_Txz / a.w * cl
                          - a.mu * a.m_T * a.z_T],
                         [-(a.mu * a.S_T + a.S_F * cl),
                          a.I_Alz / a.w * cl + a.mu * (a.S_A + a.I_Tzz / a.w * cl)]]),
    }


def appendix_numeric(B=P.meijaard2007):
    """Evaluate the appendix form for per-body parameters B (benchmark names)."""
    vals = {S('lambda' if k == 'lam' else k): v for k, v in B.items()
            if isinstance(v, (int, float))}
    for sym, expr in appendix_definitions():
        vals[sym] = float(expr.xreplace(vals))
    out = {}
    for k, Mx in appendix_matrices().items():
        out[k] = np.array(Mx.xreplace(vals).evalf(), dtype=float)
    return out, vals


# =========================================================================
# 2. Degree-of-freedom form (Gonzalez, Hernandez & Vasquez 2024)
# =========================================================================

class G:
    """Lumped quantities, notation of Gonzalez et al. (2024)."""
    m, b, h = S('m'), S('b'), S('h')
    I_xx, I_xz, I_zz = S('I_xx'), S('I_xz'), S('I_zz')
    m_f, e_f, h_f, b_f = S('m_f'), S('e_f'), S('h_f'), S('b_f')
    I_fzz, I_fxz = S('I_fzz'), S('I_fxz')
    I_wr, I_wf, R_r, R_f = S('I_omegar'), S('I_omegaf'), S('R_r'), S('R_f')
    w, a_n, eps, g, V = S('w'), S('a_n'), S('varepsilon'), S('g'), S('V_x')
    mu, S_r, S_f, S_T, S_A = S('mu'), S('S_r'), S('S_f'), S('S_T'), S('S_A')
    I_fdx, I_fdz = S('I_fdeltax'), S('I_fdeltaz')


# symbol -> key in parameters.lumped_from_*()
G_NAMES = {G.m: 'm', G.b: 'b', G.h: 'h', G.I_xx: 'I_xx', G.I_xz: 'I_xz',
           G.I_zz: 'I_zz', G.m_f: 'm_f', G.e_f: 'e_f', G.h_f: 'h_f', G.b_f: 'b_f',
           G.I_fzz: 'I_fzz', G.I_fxz: 'I_fxz', G.I_wr: 'I_wr', G.I_wf: 'I_wf',
           G.R_r: 'R_r', G.R_f: 'R_f', G.w: 'w', G.a_n: 'a_n', G.eps: 'eps',
           G.g: 'g'}


def dof_aux():
    """Auxiliary quantities used in the dof equations, in order."""
    g_ = G
    return [
        (g_.mu, g_.a_n / g_.w),
        (g_.S_r, g_.I_wr / g_.R_r),
        (g_.S_f, g_.I_wf / g_.R_f),
        (g_.S_T, g_.S_r + g_.S_f),
        (g_.S_A, g_.m_f * g_.e_f + g_.mu * g_.m * g_.b),
        # front assembly about the steering axis; I_fxz = 0 is the core model
        (g_.I_fdx, g_.I_fzz * sp.sin(g_.eps) + g_.I_fxz * sp.cos(g_.eps)),
        (g_.I_fdz, g_.I_fzz * sp.cos(g_.eps) - g_.I_fxz * sp.sin(g_.eps)),
    ]


def dof_coefficients():
    """Coefficient of each term, per equation. Keys: (equation, term) with
    equation in {'phi', 'delta'} (roll, steer) and term like 'delta_dd'."""
    g_ = G
    c, s = sp.cos(g_.eps), sp.sin(g_.eps)
    I_Txz = g_.I_xz + g_.m * g_.b * g_.h
    I_Tzz = g_.I_zz + g_.m * g_.b**2
    cpl = g_.m_f * g_.e_f * g_.h_f + g_.I_fdx + g_.mu * I_Txz
    return {
        ('phi', 'phi_dd'): g_.I_xx + g_.m * g_.h**2,
        ('phi', 'delta_dd'): cpl,
        ('phi', 'phi_d'): sp.S.Zero,
        ('phi', 'delta_d'): g_.V * (g_.mu * g_.S_T + g_.S_f * c + I_Txz * c / g_.w
                                    + g_.mu * g_.m * g_.h),
        ('phi', 'phi'): -g_.m * g_.g * g_.h,
        ('phi', 'delta'): -g_.g * g_.S_A + g_.V**2 * (g_.S_T + g_.m * g_.h) * c / g_.w,
        ('delta', 'phi_dd'): cpl,
        ('delta', 'delta_dd'): (g_.m_f * g_.e_f**2 + g_.I_fzz
                                + 2 * g_.mu * (g_.m_f * g_.e_f * g_.b_f + g_.I_fdz)
                                + g_.mu**2 * I_Tzz),
        ('delta', 'phi_d'): -g_.V * (g_.mu * g_.S_T + g_.S_f * c),
        ('delta', 'delta_d'): g_.V * ((g_.m_f * g_.e_f * g_.b_f + g_.I_fdz) * c / g_.w
                                      + g_.mu * (g_.S_A + I_Tzz * c / g_.w)),
        ('delta', 'phi'): -g_.g * g_.S_A,
        ('delta', 'delta'): (-g_.g * g_.S_A * s
                             + g_.V**2 * (g_.S_A + g_.S_f * s) * c / g_.w),
    }


def dof_definitions():
    """Lumped quantities from the four bodies (benchmark names)."""
    a, g_ = A, G
    sl, cl = sp.sin(a.lam), sp.cos(a.lam)
    IAxx, IAxz, IAzz = S('I_Axx'), S('I_Axz'), S('I_Azz')
    return [
        (g_.m, a.m_R + a.m_B + a.m_H + a.m_F),
        (g_.b, (a.x_B * a.m_B + a.x_H * a.m_H + a.w * a.m_F) / g_.m),
        (g_.h, (a.r_R * a.m_R - a.z_B * a.m_B - a.z_H * a.m_H + a.r_F * a.m_F) / g_.m),
        (g_.I_xx, a.I_Rxx + a.I_Bxx + a.I_Hxx + a.I_Fxx + a.m_R * a.r_R**2
         + a.m_B * a.z_B**2 + a.m_H * a.z_H**2 + a.m_F * a.r_F**2 - g_.m * g_.h**2),
        (g_.I_xz, a.I_Bxz + a.I_Hxz - a.m_B * a.x_B * a.z_B - a.m_H * a.x_H * a.z_H
         + a.m_F * a.w * a.r_F - g_.m * g_.b * g_.h),
        (g_.I_zz, a.I_Rxx + a.I_Bzz + a.I_Hzz + a.I_Fxx + a.m_B * a.x_B**2
         + a.m_H * a.x_H**2 + a.m_F * a.w**2 - g_.m * g_.b**2),
        (g_.m_f, a.m_H + a.m_F),
        (g_.b_f, (a.x_H * a.m_H + a.w * a.m_F) / g_.m_f),
        (g_.h_f, (a.r_F * a.m_F - a.z_H * a.m_H) / g_.m_f),
        (g_.e_f, (g_.b_f - a.w - a.c) * cl + g_.h_f * sl),
        (IAxx, a.I_Hxx + a.I_Fxx + a.m_H * (a.z_H + g_.h_f)**2
         + a.m_F * (a.r_F - g_.h_f)**2),
        (IAxz, a.I_Hxz - a.m_H * (a.x_H - g_.b_f) * (a.z_H + g_.h_f)
         + a.m_F * (a.w - g_.b_f) * (a.r_F - g_.h_f)),
        (IAzz, a.I_Hzz + a.I_Fxx + a.m_H * (a.x_H - g_.b_f)**2
         + a.m_F * (a.w - g_.b_f)**2),
        (g_.I_fzz, IAxx * sl**2 + 2 * IAxz * sl * cl + IAzz * cl**2),
        (g_.I_fxz, (IAxx - IAzz) * sl * cl + IAxz * (cl**2 - sl**2)),
        (g_.a_n, a.c * cl),
        (g_.R_r, a.r_R), (g_.R_f, a.r_F), (g_.I_wr, a.I_Ryy), (g_.I_wf, a.I_Fyy),
        (g_.eps, a.lam),
    ]


def dof_matrices():
    """M, C1, K0, K2 collected from the dof coefficients (lumped symbols)."""
    coef = dof_coefficients()
    aux = dof_aux()

    def full(e):
        for sym, val in reversed(aux):
            e = e.subs(sym, val)
        return e

    def mat(kind):
        return sp.Matrix(2, 2, lambda i, j: full(coef[(Q[i], Q[j] + kind)]))
    C = mat('_d')
    K = mat('')
    return {'M': mat('_dd'),
            'C1': (C / G.V).applyfunc(sp.expand),
            'K0': K.applyfunc(lambda e: sp.expand(e).coeff(G.g)),
            'K2': K.applyfunc(lambda e: sp.expand(e).coeff(G.V, 2))}


def dof_numeric(lumped=None):
    """Evaluate the dof form for lumped quantities (parameters.lumped_from_*)."""
    lumped = lumped or P.lumped_from_benchmark()
    sub = {sym: lumped[key] for sym, key in G_NAMES.items()}
    return {k: np.array(Mx.xreplace(sub).evalf(), dtype=float)
            for k, Mx in dof_matrices().items()}


# =========================================================================
# 3. Kane form (derived in linear.py, model.py symbols)
# =========================================================================

INERTIAL = [m.m_C, m.m_D, m.m_R, m.m_F,
            m.I_Cxx, m.I_Cyy, m.I_Czz, m.I_Cxz,
            m.I_Dxx, m.I_Dyy, m.I_Dzz, m.I_Dxz,
            m.I_Rxx, m.I_Ryy, m.I_Fxx, m.I_Fyy]
_SE, _CE = sp.symbols('s_epsilon c_epsilon')
WHEELBASE = S('w')
WHEELBASE_DEF = (m.l_C + m.l_D) * sp.cos(m.eps) + m.l_o * sp.sin(m.eps)


def _simplify_geometric(expr):
    e = sp.cancel(expr.subs({sp.sin(m.eps): _SE, sp.cos(m.eps): _CE}))
    cands = [sp.factor(e)]
    for rule in ({_SE**2: 1 - _CE**2}, {_CE**2: 1 - _SE**2}):
        cands.append(sp.factor(sp.cancel(sp.expand(e).subs(rule))))
    back = {_SE: sp.sin(m.eps), _CE: sp.cos(m.eps)}
    cands = [c.subs(back) for c in cands]
    cands.append(sp.factor_terms(sp.trigsimp(cands[0])))
    return min(cands, key=sp.count_ops)


def _split_inertial(expr):
    """expr is linear in the masses and inertias: {parameter: coefficient}."""
    out = {}
    for p in INERTIAL:
        c = sp.diff(expr, p)
        if c != 0:
            c = _simplify_geometric(c)
            if c != 0:
                out[p] = c
    rest = expr.xreplace({p: 0 for p in INERTIAL})
    if rest != 0:
        rest = _simplify_geometric(rest)
        if rest != 0:
            out[sp.S.One] = rest
    return out


def _compact_cse(exprs, min_ops=8):
    tmp = sp.numbered_symbols('tmp_')
    subexprs, reduced = sp.cse(exprs, symbols=tmp, optimizations='basic')
    uses = {s: sum(e.has(s) for e in reduced) + sum(v.has(s) for _, v in subexprs)
            for s, _ in subexprs}
    keep, back = [], {}
    for s, v in subexprs:
        v = v.xreplace(back)
        if sp.count_ops(v) < min_ops or uses[s] < 2:
            back[s] = v
        else:
            keep.append((s, v))
    reduced = [e.xreplace(back) for e in reduced]
    new = {s: S(f'a_{i + 1}') for i, (s, _) in enumerate(keep)}
    keep = [(new[s], v.xreplace(new)) for s, v in keep]
    reduced = [e.xreplace(new) for e in reduced]
    return keep, reduced


def kane_form(use_cache=True):
    """{(matrix, i, j): {parameter: coefficient}}, auxiliary [(a_k, expr)].
    About one minute the first time; cached with the linear matrices."""
    path = linear.CACHE / f'kaneform_{linear._source_hash()}.pkl'
    if use_cache and path.exists():
        return pickle.loads(path.read_bytes())
    mats = linear.kane_matrices()
    split = {(k, i, j): _split_inertial(mats[k][i, j])
             for k in linear.MATRICES for i in range(2) for j in range(2)}
    flat = [(key, p, c) for key, d in split.items() for p, c in d.items()]
    aux, reduced = _compact_cse([c for _, _, c in flat])
    for (key, p, _), r in zip(flat, reduced):
        split[key][p] = r
    ren = {}                                  # the wheelbase by name
    for s_, val in aux:
        if sp.simplify(val.xreplace(ren) - WHEELBASE_DEF) == 0:
            ren[s_] = WHEELBASE
    aux = [(s_, v.xreplace(ren)) for s_, v in aux if s_ not in ren]
    aux = [(WHEELBASE, WHEELBASE_DEF)] + aux
    split = {k: {p: c.xreplace(ren) for p, c in d.items()} for k, d in split.items()}
    result = (split, aux)
    linear.CACHE.mkdir(exist_ok=True)
    path.write_bytes(pickle.dumps(result))
    return result


def kane_entry(split, key):
    return sum((p * c for p, c in split[key].items()), sp.S.Zero)


def kane_form_numeric(values=None):
    """Evaluate the printed kane form (with its a_k) for model.py parameters."""
    values = values or P.benchmark_to_model()
    split, aux = kane_form()
    vals = {S(k): v for k, v in values.items()}
    vals.update({getattr(m, n): v for n, v in [('eps', values['epsilon'])]})
    for k_, v in values.items():
        for sym in (getattr(m, k_, None),):
            if isinstance(sym, sp.Symbol):
                vals[sym] = v
    for sym, expr in aux:
        vals[sym] = float(expr.xreplace(vals))
    out = {}
    for k in linear.MATRICES:
        out[k] = np.array([[float(kane_entry(split, (k, i, j)).xreplace(vals))
                            for j in range(2)] for i in range(2)])
    return out


# =========================================================================
# Verification
# =========================================================================

def _max_err(mats, ref):
    return max(np.abs(mats[k] - ref[k]).max() for k in linear.MATRICES)


def verify(n_random=5, seed=1, kane_form_check=True, out=print):
    """Each form against the benchmark, then the hand-written forms against
    the Kane derivation at random (consistent) parameter sets."""
    ref = P.benchmark_reference
    q0 = P.benchmark_to_model()
    kane_sym = linear.kane_matrices()
    rows = [
        ('kane (derived, model.py symbols)', _max_err(linear.evaluate(kane_sym, q0), ref)),
        ('appendix (Meijaard et al. 2007)', _max_err(appendix_numeric()[0], ref)),
        ('dof (Gonzalez et al. 2024)', _max_err(dof_numeric(), ref)),
    ]
    if kane_form_check:
        rows.append(('kane, printed form with a_k', _max_err(kane_form_numeric(), ref)))
    out('Against the benchmark (published values, Meijaard et al. 2007), max abs error:')
    for name, e in rows:
        out(f'  {name:36s} {e:.1e}')

    rng = np.random.default_rng(seed)
    worst = {'appendix': 0.0, 'dof': 0.0}
    for _ in range(n_random):
        q = {k: v * rng.uniform(0.7, 1.3) for k, v in q0.items()}
        q['epsilon'] = rng.uniform(0.2, 0.5)
        q['I_Cxz'] = rng.uniform(-2, 4)
        q['I_Dxz'] = rng.uniform(-0.02, 0.02)
        q['l_o'] = P.consistent_l_o(q)
        kn = linear.evaluate(kane_sym, q)
        B = P.model_to_benchmark(q)
        scale = max(1.0, max(np.abs(kn[k]).max() for k in kn))
        worst['appendix'] = max(worst['appendix'], _max_err(appendix_numeric(B)[0], kn) / scale)
        worst['dof'] = max(worst['dof'], _max_err(dof_numeric(P.lumped_from_benchmark(B)), kn) / scale)
    out(f'Against the Kane derivation at {n_random} random parameter sets, max relative error:')
    for name, e in worst.items():
        out(f'  {name:36s} {e:.1e}')
    return rows, worst
