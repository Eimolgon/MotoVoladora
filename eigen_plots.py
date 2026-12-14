"""Eigenvalue analysis and plots (paper style, grayscale).

    python eigen_plots.py      -> figures/ eig_vs_speed, root_locus (pdf + png)

Works for any model that gives a state matrix A(v): pass a function.
For the benchmark form  M q'' + v C1 q' + (g K0 + v^2 K2) q = 0  use
state_matrix_from_MCK.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment

OUT = Path('figures')

mpl.rcParams.update({
    'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 10,
    'axes.grid': True, 'grid.color': '0.85', 'grid.linewidth': 0.6,
    'axes.edgecolor': '0.2', 'axes.linewidth': 0.8,
    'legend.frameon': True, 'legend.edgecolor': '0.8', 'legend.fancybox': False,
    'savefig.bbox': 'tight', 'savefig.dpi': 300,
})
UNSTABLE = dict(color='0.92', zorder=0)


# %% Eigenvalues

def state_matrix_from_MCK(M, C1, K0, K2, g=9.81):
    Minv = np.linalg.inv(M)
    n = M.shape[0]

    def A(v):
        return np.block([[np.zeros((n, n)), np.eye(n)],
                         [-Minv @ (g * K0 + v**2 * K2), -Minv @ (v * C1)]])
    return A


def eigen_vs_speed(A, speeds):
    """Eigenvalues at each speed, columns tracked by continuity (each column
    is one mode). Tracking runs from the highest speed down, where modes are
    best separated."""
    speeds = np.asarray(speeds)
    order = np.argsort(speeds)[::-1]
    lam = np.zeros((len(speeds), A(speeds[0]).shape[0]), dtype=complex)
    prev = None
    for k in order:
        ev = np.linalg.eigvals(A(speeds[k]))
        if prev is not None:
            cost = np.abs(prev[:, None] - ev[None, :])
            _, col = linear_sum_assignment(cost)
            ev = ev[col]
        lam[k] = ev
        prev = ev
    return lam


def name_bicycle_modes(lam, speeds):
    """Weave, capsize, castor names from the highest speed (benchmark-like)."""
    top = lam[np.argmax(speeds)]
    names = [''] * len(top)
    complex_idx = [i for i, z in enumerate(top) if abs(z.imag) > 1e-9]
    real_idx = [i for i in range(len(top)) if i not in complex_idx]
    for i in complex_idx:
        names[i] = 'weave'
    if real_idx:
        castor = min(real_idx, key=lambda i: top[i].real)
        for i in real_idx:
            names[i] = 'castor' if i == castor else 'capsize'
    return names


def stability_boundaries(A, v_lo, v_hi, n=4001):
    """Speeds where the largest real part crosses zero (bisection refined)."""
    from scipy.optimize import brentq
    vs = np.linspace(v_lo, v_hi, n)
    f = lambda v: np.max(np.linalg.eigvals(A(v)).real)
    s = np.array([f(v) for v in vs])
    idx = np.where(np.sign(s[:-1]) != np.sign(s[1:]))[0]
    return [brentq(f, vs[i], vs[i + 1], xtol=1e-12) for i in idx]


# %% Plots

def plot_eig_vs_speed(A, speeds, ylim=(-10, 10), names=None, ax=None,
                      title=None):
    """Real parts (solid) and imaginary parts (dashed) against speed,
    with the stable speed range marked. Benchmark-style figure."""
    lam = eigen_vs_speed(A, speeds)
    names = names or name_bicycle_modes(lam, speeds)
    if ax is None:
        _, ax = plt.subplots(figsize=(6.0, 4.0))

    styles = {'weave': '0.0', 'capsize': '0.45', 'castor': '0.65'}
    done = set()
    for i in range(lam.shape[1]):
        c = styles.get(names[i], '0.3')
        lab = names[i] if names[i] not in done else None
        done.add(names[i])
        ax.plot(speeds, lam[:, i].real, '-', color=c, lw=1.4, label=lab)
        if np.any(np.abs(lam[:, i].imag) > 1e-9):
            ax.plot(speeds, np.abs(lam[:, i].imag), '--', color=c, lw=1.0)

    v_b = stability_boundaries(A, speeds.min() + 1e-6, speeds.max())
    ax.axhline(0, color='0.2', lw=0.8)
    if len(v_b) >= 2:
        ax.axvspan(v_b[0], v_b[1], color='0.9', zorder=0)
        ax.text(0.5 * (v_b[0] + v_b[1]), ylim[0] * 0.9, 'stable', ha='center',
                va='bottom', fontsize=9)
    for vb in v_b:
        ax.annotate(f'{vb:.3f} m/s', (vb, 0), (vb, ylim[1] * 0.15), fontsize=8,
                    ha='center', arrowprops=dict(arrowstyle='-', color='0.4', lw=0.6))
    ax.plot([], [], 'k-', lw=1.4, label=r'Re$(\lambda)$')
    ax.plot([], [], 'k--', lw=1.0, label=r'$|$Im$(\lambda)|$')
    ax.set_xlim(speeds.min(), speeds.max())
    ax.set_ylim(*ylim)
    ax.set_xlabel('Forward speed $v$ [m/s]')
    ax.set_ylabel(r'Eigenvalue $\lambda$ [1/s]')
    if title:
        ax.set_title(title)
    ax.legend(loc='upper right', fontsize=8)
    return ax, lam, v_b


def plot_root_locus(cases, speeds, zetas=(0.1, 0.2, 0.3, 0.4, 0.5),
                    xlim=None, ylim=None, ax=None, mode_labels=None):
    """Root locus in the complex plane, marker size growing with speed.

    cases: list of (label, marker, A_function). One marker per case, as in a
    parameter study (for example lift coefficient C_L = 0, 1, 2)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7.0, 4.5))
    sizes = np.linspace(4, 60, len(speeds))
    all_lam = []
    for label, marker, A in cases:
        lam = eigen_vs_speed(A, speeds)
        all_lam.append(lam)
        z = lam.ravel()
        s = np.repeat(sizes, lam.shape[1])
        keep = z.imag >= 0                       # upper half plane only
        ax.scatter(z.real[keep], z.imag[keep], s=s[keep], marker=marker,
                   facecolors='none', edgecolors='0.1', linewidths=0.6)
        ax.scatter([], [], s=30, marker=marker, facecolors='none',
                   edgecolors='0.1', linewidths=0.6, label=label)

    allz = np.concatenate([l.ravel() for l in all_lam])
    xlim = xlim or (1.1 * min(allz.real.min(), -1), max(2, 1.1 * allz.real.max()))
    ylim = ylim or (-0.5, 1.1 * max(allz.imag.max(), 1))
    ax.axvspan(0, xlim[1], **UNSTABLE)
    ax.axvline(0, color='0.1', lw=0.9)
    r = np.hypot(xlim[0], ylim[1]) * 1.5
    for zeta in zetas:                            # lines of constant damping ratio
        th = np.arccos(zeta)
        ax.plot([0, -r * zeta], [0, r * np.sin(th)], '--', color='0.55', lw=0.6,
                zorder=1)
        yt = 0.97 * ylim[1]                       # label where the line meets the top
        xt = -yt * zeta / np.sin(th)
        if xt > xlim[0]:
            lab = rf'$\zeta={zeta:g}$' if zeta == max(zetas) else f'{zeta:g}'
            ax.text(xt, yt, lab, fontsize=7.5, color='0.3', ha='right', va='top',
                    bbox=dict(facecolor='white', edgecolor='none', pad=0.5))
    if mode_labels:
        for text, (x, y) in mode_labels.items():
            ax.text(x, y, text, style='italic', fontsize=9)
    ax.text(0.03, 0.5, 'Stable', transform=ax.transAxes, fontweight='bold')
    ax.text(xlim[1] * 0.5, ylim[1] * 0.55, 'Unstable', ha='center', fontweight='bold')
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel('Real part [1/s]')
    ax.set_ylabel('Imaginary part [1/s]')
    ax.legend(loc='upper left', fontsize=8, title='marker size grows with speed',
              title_fontsize=7)
    return ax


def plot_mode_real_vs_speed(cases, speeds, mode, names_fn=name_bicycle_modes,
                            ax=None, ylim=None):
    """Real part of one named mode against speed for several cases
    (as in a downforce study: one line style or marker per case)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 4.0))
    marks = np.linspace(0, len(speeds) - 1, 4).astype(int)[1:]
    for label, style, marker, A in cases:
        lam = eigen_vs_speed(A, speeds)
        names = names_fn(lam, speeds)
        i = names.index(mode)
        ax.plot(speeds, lam[:, i].real, style, color='0.1', lw=1.1)
        ax.plot(speeds[marks], lam[marks, i].real, marker, mfc='none', mec='0.1',
                ms=7, ls='none')
        ax.plot([], [], style + marker, color='0.1', mfc='none', label=label)
    ax.axhspan(0, 1e3, **UNSTABLE)
    ax.axhline(0, color='0.1', lw=0.9)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlim(speeds.min(), speeds.max())
    ax.set_xlabel('Forward speed [m/s]')
    ax.set_ylabel(f'Real part of {mode} [1/s]')
    ax.legend(loc='lower right', fontsize=8)
    return ax


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(OUT / f'{name}.{ext}')


# %% Run

if __name__ == '__main__':
    import linear
    from parameters import benchmark_to_model

    p = benchmark_to_model()
    num = linear.evaluate(linear.kane_matrices(), p)
    A = state_matrix_from_MCK(num['M'], num['C1'], num['K0'], num['K2'], p['g'])

    speeds = np.linspace(0, 10, 1001)
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    _, lam, v_b = plot_eig_vs_speed(A, speeds, ax=ax)
    save(fig, 'eig_vs_speed')
    print('stability boundaries [m/s]:', [f'{v:.10f}' for v in v_b])

    # Root locus example: benchmark and a parameter variation (heavier rider)
    num2 = linear.evaluate(linear.kane_matrices(), dict(p, m_C=1.2 * p['m_C']))
    A2 = state_matrix_from_MCK(num2['M'], num2['C1'], num2['K0'], num2['K2'], p['g'])
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    plot_root_locus([('benchmark', 's', A), (r'$m_C \times 1.2$', 'o', A2)],
                    np.linspace(0.5, 10, 40), xlim=(-16, 6), ylim=(-0.3, 10), ax=ax)
    save(fig, 'root_locus')
    print(f'figures written to {OUT}/')
