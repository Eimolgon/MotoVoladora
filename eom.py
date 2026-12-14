"""Print, compare and export the equations of motion.

Symbolic (three forms of the same linearised equations, see forms.py):
  python eom.py --print symbolic --form appendix --matrix M
  python eom.py --print symbolic --form appendix --matrix C1 --entry delta,phi
  python eom.py --print symbolic --form dof                  # roll and steer equations
  python eom.py --print symbolic --form dof --dof steer --format latex
  python eom.py --print symbolic --form kane --matrix K2     # derived, model.py symbols
  python eom.py --print definitions --form appendix          # m_T, x_T, ..., S_A
  python eom.py --print definitions --form dof               # m, b, h, ..., I_fzz

Numeric (compare with the benchmark yourself):
  python eom.py --print numeric                     # Kane model vs benchmark, entry by entry
  python eom.py --print numeric --source appendix   # or dof, kane-form
  python eom.py --print numeric --plot              # figure: values and errors
  python eom.py --print numeric --save matrices.csv # or .json
  python eom.py --print numeric --params gonzalez2024 --source dof
  python eom.py --print eigen --speeds 0:10:1       # eigenvalue table vs speed
  python eom.py --print eigen --speeds 0:10:0.01 --plot

Checks and export:
  python eom.py --print verify      # all forms vs benchmark and vs each other
  python eom.py --print export      # nonlinear equations -> eom/ (sympy + numpy)

Formats: --format text (default, one line per entry), pretty (2D), latex,
python (copy-paste sympy).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import sympy as sp

import forms
import linear
import model as m
import parameters as P

# -------------------------------------------------------------------------
# names for printing
# -------------------------------------------------------------------------
TEXT = {
    'I_Alambdalambda': 'I_Aλλ', 'I_Alambdax': 'I_Aλx', 'I_Alambdaz': 'I_Aλz',
    'I_omegar': 'I_ωr', 'I_omegaf': 'I_ωf', 'I_fdeltax': 'I_fδx',
    'I_fdeltaz': 'I_fδz', 'varepsilon': 'ε', 'epsilon': 'ε', 'varphi': 'φ',
}
LATEX = {
    'I_Alambdalambda': r'I_{A\lambda\lambda}', 'I_Alambdax': r'I_{A\lambda x}',
    'I_Alambdaz': r'I_{A\lambda z}', 'I_omegar': r'I_{\omega_r}',
    'I_omegaf': r'I_{\omega_f}', 'I_fdeltax': r'I_{f\delta x}',
    'I_fdeltaz': r'I_{f\delta z}', 'varepsilon': r'\varepsilon',
}
ENTRIES = [(i, j) for i in range(2) for j in range(2)]


GREEK = {'lambda': 'λ', 'mu': 'μ', 'epsilon': 'ε', 'varepsilon': 'ε', 'varphi': 'φ',
         'delta': 'δ', 'psi': 'ψ'}


def fmt(expr, style):
    """text: one line, readable. pretty: 2D. latex. python: sympy syntax."""
    expr = sp.sympify(expr)
    if style == 'latex':
        names = {s: LATEX[s.name] for s in expr.free_symbols if s.name in LATEX}
        return sp.latex(expr, symbol_names=names)
    if style == 'python':
        return sp.sstr(expr)
    rep = {s: sp.Symbol(TEXT.get(s.name, GREEK.get(s.name, s.name)))
           for s in expr.free_symbols}
    if style == 'pretty':
        return sp.pretty(expr.xreplace(rep), use_unicode=True, wrap_line=False)
    out = sp.sstr(expr.xreplace(rep))
    for a, b in (('**', '^'), ('*', '·')):
        out = out.replace(a, b)
    return out


def entry_label(mat, i, j, style):
    qi, qj = forms.Q[i], forms.Q[j]
    if style == 'latex':
        base, idx = {'M': ('M', ''), 'C1': ('C', '1,'), 'K0': ('K', '0,'),
                     'K2': ('K', '2,')}[mat]
        return f'{base}_{{{idx}{forms.Q_LATEX[qi]}{forms.Q_LATEX[qj]}}}'
    return f'{mat}[{forms.Q_TEXT[qi]},{forms.Q_TEXT[qj]}]'


def show(label, expr, style):
    body = fmt(expr, style)
    if style == 'latex':
        print(f'{label} &= {body} \\\\')
    elif '\n' in body:
        print(f'{label} =\n{body}\n')
    else:
        print(f'{label} = {body}')


def selected_entries(args):
    if not args.entry:
        return ENTRIES
    a, b = args.entry.split(',')
    return [(forms.Q.index(a.strip()), forms.Q.index(b.strip()))]


# -------------------------------------------------------------------------
# symbolic
# -------------------------------------------------------------------------
def print_symbolic(args):
    style = args.format
    mats = args.matrix or list(linear.MATRICES)
    if args.form == 'appendix':
        A = forms.appendix_matrices()
        print('# Meijaard et al. (2007), Appendix A. Composite quantities: '
              '--print definitions --form appendix\n')
        for k in mats:
            for i, j in selected_entries(args):
                show(entry_label(k, i, j, style), A[k][i, j], style)
            print()
    elif args.form == 'dof' and not args.matrix:
        print_dof_equations(args)
    elif args.form == 'dof':
        coef = forms.dof_coefficients()
        print('# Gonzalez et al. (2024) notation. Auxiliary quantities: '
              '--print definitions --form dof\n')
        kind = {'M': '_dd', 'C1': '_d', 'K0': '', 'K2': ''}
        for k in mats:
            for i, j in selected_entries(args):
                e = coef[(forms.Q[i], forms.Q[j] + kind[k])]
                if k == 'C1':
                    e = sp.factor_terms(e / forms.G.V)
                elif k == 'K0':
                    e = sp.expand(e).coeff(forms.G.g)
                elif k == 'K2':
                    e = sp.factor_terms(sp.expand(e).coeff(forms.G.V, 2))
                show(entry_label(k, i, j, style), e, style)
            print()
    else:                                                    # kane
        split, aux = forms.kane_form()
        print('# Derived from Kane\'s equations (model.py symbols), each entry as a '
              'sum over masses and inertias.\n')
        used = set()
        for k in mats:
            for i, j in selected_entries(args):
                e = forms.kane_entry(split, (k, i, j))
                used |= e.free_symbols
                show(entry_label(k, i, j, style), e, style)
            print()
        names = {s for s, _ in aux}
        need = [s for s in names if s in used]
        while True:                                          # nested a_k
            more = {s for s2, v in aux if s2 in need for s in v.free_symbols
                    if s in names and s not in need}
            if not more:
                break
            need += list(more)
        if need:
            print('# where')
            for s, v in aux:
                if s in need:
                    show(fmt(s, style), v, style)


def print_dof_equations(args):
    style = args.format
    coef = forms.dof_coefficients()
    term = {'text': {'phi_dd': 'φ̈', 'delta_dd': 'δ̈', 'phi_d': 'φ̇', 'delta_d': 'δ̇',
                     'phi': 'φ', 'delta': 'δ'},
            'latex': {'phi_dd': r'\ddot{\varphi}', 'delta_dd': r'\ddot{\delta}',
                      'phi_d': r'\dot{\varphi}', 'delta_d': r'\dot{\delta}',
                      'phi': r'\varphi', 'delta': r'\delta'}}
    term['python'] = {k: k for k in term['text']}
    term['pretty'] = term['text']
    names = {'roll': 'phi', 'steer': 'delta'}
    rhs_name = {'phi': ('T_φ', r'T_\varphi', 'T_phi'),
                'delta': ('T_δ', r'T_\delta', 'T_delta')}
    which = args.dof or ['roll', 'steer']
    print('# Gonzalez et al. (2024) layout. Knife-edge tyres: the lateral and yaw '
          'equations are the rolling constraints')
    print('#   V_y = 0,   dψ/dt = (V_x cos(ε) δ + a_n dδ/dt) / w')
    print('# Left: inertial, gyroscopic, centrifugal terms. Right: gravity, torque.\n')
    for dof in which:
        eq = names[dof]
        print(f'## {dof} equation' + (' (moments about x)' if dof == 'roll'
                                      else ' (moments about the steering axis)'))
        lhs, rhs = [], []
        for t in ('phi_dd', 'delta_dd', 'phi_d', 'delta_d', 'phi', 'delta'):
            cf = coef[(eq, t)]
            if cf == 0:
                continue
            rest = cf.subs(forms.G.g, 0)
            grav = sp.factor_terms(sp.expand(cf - rest))
            if rest != 0:
                lhs.append((t, rest))
            if grav != 0:
                rhs.append((t, -grav))
        idx = {'text': 0, 'pretty': 0, 'latex': 1, 'python': 2}[style]
        if style == 'latex':
            left = r' \\ &\quad + '.join(rf'\left({fmt(c, style)}\right){term[style][t]}'
                                         for t, c in lhs)
            right = ' + '.join([rhs_name[eq][1]] + [rf'\left({fmt(c, style)}\right)'
                                                    rf'{term[style][t]}' for t, c in rhs])
            print(r'\begin{equation}\begin{split}' + '\n&' + left + r' \\ &= '
                  + right + '\n' + r'\end{split}\end{equation}')
        else:
            for n, (t, c) in enumerate(lhs):
                lead = '   ' if n == 0 else ' + '
                print(f'{lead}({fmt(c, style)})·{term[style][t]}')
            print(f' = {rhs_name[eq][idx]}')
            for t, c in rhs:
                print(f' + ({fmt(c, style)})·{term[style][t]}')
        print()


def print_definitions(args):
    style = args.format
    if args.form == 'appendix':
        print('# Composite quantities, Meijaard et al. (2007), Appendix A '
              '(per-body names, z down, origin at the rear contact)\n')
        rows = forms.appendix_definitions()
    elif args.form == 'dof':
        print('# Auxiliary quantities of the dof equations\n')
        for s, v in forms.dof_aux():
            show(fmt(s, style), v, style)
        print('\n# Lumped quantities from the four bodies (benchmark names; '
              'I_xz is the inertia-tensor entry)\n')
        rows = forms.dof_definitions()
    else:
        print('# Auxiliary quantities of the kane form\n')
        rows = forms.kane_form()[1]
    for s, v in rows:
        show(fmt(s, style), v, style)


# -------------------------------------------------------------------------
# numeric
# -------------------------------------------------------------------------
def numeric_matrices(args):
    if args.params == 'gonzalez2024':
        if args.source != 'dof':
            sys.exit('gonzalez2024 gives lumped quantities only: use --source dof')
        return forms.dof_numeric(P.lumped_from_gonzalez2024()), None
    ref = P.benchmark_reference
    src = args.source
    if src == 'kane':
        return linear.evaluate(linear.kane_matrices(), P.benchmark_to_model()), ref
    if src == 'appendix':
        return forms.appendix_numeric()[0], ref
    if src == 'dof':
        return forms.dof_numeric(), ref
    return forms.kane_form_numeric(), ref                    # kane-form


def print_numeric(args):
    mats, ref = numeric_matrices(args)
    want = args.matrix or list(linear.MATRICES)
    print(f'# source: {args.source}, parameters: {args.params}')
    if ref is None:
        print(f'{"entry":12s} {"value":>22s}')
    else:
        print(f'{"entry":12s} {"model":>22s} {"benchmark":>22s} {"abs error":>10s} '
              f'{"rel error":>10s}')
    rows = []
    for k in want:
        for i, j in selected_entries(args):
            val = mats[k][i, j]
            lab = entry_label(k, i, j, 'text')
            if ref is None:
                print(f'{lab:12s} {val:22.14f}')
                rows.append((k, i, j, val, None))
            else:
                r = ref[k][i, j]
                err = abs(val - r)
                rel = f'{err / abs(r):10.1e}' if r != 0 else f'{"-":>10s}'
                print(f'{lab:12s} {val:22.14f} {r:22.14f} {err:10.1e} {rel}')
                rows.append((k, i, j, val, r))
    if args.save:
        save_numeric(rows, Path(args.save))
    if args.plot:
        plot_numeric(rows, args)


def save_numeric(rows, path):
    if path.suffix == '.json':
        out = {}
        for k, i, j, val, r in rows:
            out.setdefault(k, [[None, None], [None, None]])[i][j] = float(val)
        path.write_text(json.dumps(out, indent=2))
    else:
        lines = ['matrix,row,col,model,benchmark']
        for k, i, j, val, r in rows:
            lines.append(f'{k},{forms.Q[i]},{forms.Q[j]},{float(val)!r},'
                         f'{"" if r is None else repr(float(r))}')
        path.write_text('\n'.join(lines) + '\n')
    print(f'saved {path}')


def plot_numeric(rows, args):
    import matplotlib.pyplot as plt

    import eigen_plots as ep
    labels = [f'{k}\n{forms.Q_TEXT[forms.Q[i]]}{forms.Q_TEXT[forms.Q[j]]}'
              for k, i, j, _, _ in rows]
    x = np.arange(len(rows))
    vals = np.array([r[3] for r in rows])
    has_ref = rows[0][4] is not None
    fig, axes = plt.subplots(2 if has_ref else 1, 1, figsize=(8, 5.5 if has_ref else 3),
                             sharex=True, squeeze=False)
    ax = axes[0, 0]
    if has_ref:
        refs = np.array([r[4] for r in rows])
        ax.scatter(x, refs, s=70, marker='s', facecolors='none', edgecolors='0.1',
                   label='benchmark (Meijaard et al. 2007)', zorder=3)
    ax.scatter(x, vals, s=30, marker='x', color='0.1', label=f'model ({args.source})',
               zorder=4)
    ax.set_yscale('symlog', linthresh=1)
    ax.set_ylabel('entry value')
    ax.legend(fontsize=8, loc='lower left')
    for xv in np.arange(4, len(rows), 4):
        ax.axvline(xv - 0.5, color='0.8', lw=0.8)
    if has_ref:
        err = np.abs(vals - refs)
        a2 = axes[1, 0]
        a2.bar(x, np.maximum(err, 1e-17), color='0.35', width=0.6)
        a2.set_yscale('log')
        a2.set_ylim(1e-17, 1e-8)
        a2.set_ylabel('|model − benchmark|')
        for xv in np.arange(4, len(rows), 4):
            a2.axvline(xv - 0.5, color='0.8', lw=0.8)
    axes[-1, 0].set_xticks(x, labels, fontsize=8)
    axes[0, 0].set_title(f'Linearised matrices, source: {args.source}', fontsize=10,
                         loc='left')
    name = f'numeric_{args.source}_{args.params}'
    ep.save(fig, name)
    print(f'figure: figures/{name}.png')


def parse_speeds(s):
    a, b, step = (float(x) for x in s.split(':'))
    return np.round(np.arange(a, b + step / 2, step), 10)


def print_eigen(args):
    import eigen_plots as ep
    mats, ref = numeric_matrices(args)
    g = P.gonzalez2024['g'] if args.params == 'gonzalez2024' else P.meijaard2007['g']
    A = ep.state_matrix_from_MCK(mats['M'], mats['C1'], mats['K0'], mats['K2'], g)
    speeds = parse_speeds(args.speeds)
    lam = ep.eigen_vs_speed(A, speeds)
    names = ep.name_bicycle_modes(lam, speeds)
    order = sorted(range(lam.shape[1]), key=lambda c: (names[c], c))
    hdr = '   '.join(f'{names[c]:>22s}' for c in order)
    print(f'# eigenvalues [1/s], source: {args.source}, parameters: {args.params}')
    print(f'{"v [m/s]":>8s}   {hdr}')
    for k, v in enumerate(speeds):
        cells = '   '.join(f'{lam[k, c].real:+10.6f}{lam[k, c].imag:+10.6f}j' for c in order)
        print(f'{v:8.3f}   {cells}')
    vb = ep.stability_boundaries(A, max(speeds.min(), 1e-3), speeds.max())
    print('stability boundaries [m/s]:', ', '.join(f'{v:.10f}' for v in vb))
    if ref is not None:
        Ar = ep.state_matrix_from_MCK(ref['M'], ref['C1'], ref['K0'], ref['K2'], g)
        lr = ep.eigen_vs_speed(Ar, speeds)
        err = max(np.abs(np.sort_complex(lam[k]) - np.sort_complex(lr[k])).max()
                  for k in range(len(speeds)))
        print(f'max |eigenvalue - eigenvalue of the published matrices| = {err:.1e}')
        print(f'benchmark: weave speed {P.benchmark_reference["v_weave"]:.10f}, '
              f'capsize speed {P.benchmark_reference["v_capsize"]:.10f}')
    if args.save:
        lines = ['v,' + ','.join(f'{names[c]}_re,{names[c]}_im' for c in order)]
        for k, v in enumerate(speeds):
            lines.append(f'{v},' + ','.join(f'{float(lam[k, c].real)!r},{float(lam[k, c].imag)!r}'
                                            for c in order))
        Path(args.save).write_text('\n'.join(lines) + '\n')
        print(f'saved {args.save}')
    if args.plot:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.0, 4.0))
        ep.plot_eig_vs_speed(A, speeds, ax=ax)
        if ref is not None:
            sel = np.linspace(0, len(speeds) - 1, min(len(speeds), 21)).astype(int)
            z = lr[sel]
            vv = np.repeat(speeds[sel], z.shape[1])
            ax.plot(vv, z.real.ravel(), 'o', mfc='none', mec='0.1', ms=5,
                    label='published matrices')
            im = np.abs(z.imag.ravel())
            ax.plot(vv[im > 1e-9], im[im > 1e-9], 'o', mfc='none', mec='0.5', ms=5)
            ax.legend(fontsize=8, loc='upper right')
        name = f'eigen_{args.source}_{args.params}'
        ep.save(fig, name)
        print(f'figure: figures/{name}.png')


# -------------------------------------------------------------------------
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--print', dest='what', default='numeric',
                   choices=['symbolic', 'definitions', 'numeric', 'eigen', 'verify',
                            'export'])
    p.add_argument('--form', default='appendix', choices=['appendix', 'dof', 'kane'],
                   help='symbolic form (default appendix)')
    p.add_argument('--matrix', nargs='+', choices=list(linear.MATRICES),
                   help='one or more of M C1 K0 K2 (default all)')
    p.add_argument('--entry', help='one entry, e.g. phi,delta')
    p.add_argument('--dof', nargs='+', choices=['roll', 'steer'],
                   help='with --form dof: which equations')
    p.add_argument('--format', default='text', choices=['text', 'pretty', 'latex', 'python'])
    p.add_argument('--source', default='kane',
                   choices=['kane', 'appendix', 'dof', 'kane-form'],
                   help='numeric source (default: the Kane derivation)')
    p.add_argument('--params', default='benchmark', choices=['benchmark', 'gonzalez2024'])
    p.add_argument('--speeds', default='0:10:1', help='start:stop:step for --print eigen')
    p.add_argument('--plot', action='store_true')
    p.add_argument('--save', help='file for numeric output (.csv or .json)')
    args = p.parse_args(argv)

    if args.what == 'symbolic':
        print_symbolic(args)
    elif args.what == 'definitions':
        print_definitions(args)
    elif args.what == 'numeric':
        print_numeric(args)
    elif args.what == 'eigen':
        print_eigen(args)
    elif args.what == 'verify':
        forms.verify()
    elif args.what == 'export':
        import dynamics
        import export
        export.export_eom(dynamics.form_eom())


if __name__ == '__main__':
    main()
