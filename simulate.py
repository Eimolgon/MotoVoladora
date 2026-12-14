"""Nonlinear time simulation of the benchmark model.

    python eom.py --print export   (once: writes eom/eom_numeric.py)
    python simulate.py      -> figures/sim_vs_linear.(pdf|png)

State x = [q; u] in Kane's order (eom.Q_NAMES, eom.U_NAMES):
    MM(q) x' = FF(q, u, r)
MM includes the differentiated velocity constraints, so a consistent start
stays consistent up to integration error. The dependent coordinate mu and the
dependent speeds are solved at the start; constraint drift is reported.

Inputs r = [T_phi, T_delta] come from a function torque(t, x, sim) - the hook
for a rider controller.
"""
import importlib.util
from pathlib import Path

import numpy as np
import sympy as sp
import sympy.physics.mechanics as me
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

import model as m
from parameters import subs_dict


def load_numeric_eom(path='eom/eom_numeric.py'):
    spec = importlib.util.spec_from_file_location('eom_numeric', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Simulation:
    def __init__(self, p, eom=None):
        self.p = p
        self.eom = eom or load_numeric_eom()
        self.qn = self.eom.Q_NAMES
        self.un = self.eom.U_NAMES
        self.nq = len(self.qn)
        sym_q = {str(q): q for q in m.q_all}
        sym_u = {str(u): u for u in m.u_all}
        self.q_sym = [sym_q[n] for n in self.qn]
        self.u_sym = [sym_u[n] for n in self.un]

        # Constraint functions with the parameters substituted
        c = subs_dict(p, m.f_hol.free_symbols | set().union(
            *(e.free_symbols for e in m.velocity_constraints)))
        Qs = sp.symbols(f'q0:{self.nq}')
        Us = sp.symbols(f'u0:{len(self.un)}')
        plain = dict(zip(self.q_sym, Qs)) | dict(zip(self.u_sym, Us))
        fh = m.f_hol.xreplace(c).xreplace(plain)
        fv = sp.Matrix(m.velocity_constraints).xreplace(c).xreplace(plain)
        i_dep = [self.u_sym.index(u) for u in m.u_dep]
        Gd = fv.jacobian([Us[i] for i in i_dep])
        self._fh = sp.lambdify([Qs], fh, 'numpy', cse=True)
        self._fv = sp.lambdify([Qs, Us], fv, 'numpy', cse=True)
        self._Gd = sp.lambdify([Qs, Us], Gd, 'numpy', cse=True)
        self.i_dep = i_dep
        self.i_mu = self.q_sym.index(m.mu)

        # Total mechanical energy (kinetic + gravity; z down), for checks
        import dynamics
        bodies, _ = dynamics.bodies_and_loads()
        E = sum(b.kinetic_energy(m.J_0) for b in bodies)
        E += sum(-b.mass * m.g * me.dot(b.masscenter.pos_from(m.O_0), m.J_0.z)
                 for b in bodies)
        E = E.xreplace(subs_dict(p, E.free_symbols)).xreplace(plain)
        self._E = sp.lambdify([Qs, Us], E, 'numpy', cse=True)

    # -- helpers -----------------------------------------------------------
    def idx(self, name):
        """Index in the state vector of a coordinate or speed by name."""
        names = self.qn + self.un
        return names.index(name)

    def consistent(self, q, u):
        """Solve pitch mu (holonomic) and the dependent speeds (nonholonomic)."""
        q, u = np.array(q, float), np.array(u, float)
        f = lambda mu: self._fh(np.r_[q[:self.i_mu], mu, q[self.i_mu + 1:]])
        q[self.i_mu] = brentq(f, q[self.i_mu] - 0.5, q[self.i_mu] + 0.5, xtol=1e-14)
        for _ in range(3):                        # linear in u: one step is exact
            r = np.array(self._fv(q, u), float).ravel()
            G = np.array(self._Gd(q, u), float)
            u[self.i_dep] -= np.linalg.solve(G, r)
        return q, u

    def initial_state(self, v, phi=0.0, delta=0.0, u_phi=0.0, u_delta=0.0):
        """Straight running at speed v with a roll/steer perturbation."""
        q = np.zeros(self.nq)
        u = np.zeros(len(self.un))
        q[self.qn.index('varphi(t)')] = phi
        q[self.qn.index('delta(t)')] = delta
        u[self.un.index('u_phi(t)')] = u_phi
        u[self.un.index('u_delta(t)')] = u_delta
        u[self.un.index('u_R(t)')] = -v / self.p['r_R']
        return np.r_[self.consistent(q, u)]

    def energy(self, x):
        """Kinetic + potential energy [J]. Conserved without inputs: rolling
        contacts do no work."""
        return float(self._E(x[:self.nq], x[self.nq:]))

    def constraint_error(self, x):
        q, u = x[:self.nq], x[self.nq:]
        return abs(self._fh(q)), np.abs(np.array(self._fv(q, u), float)).max()

    # -- integration ---------------------------------------------------------
    def rhs(self, t, x, torque):
        q, u = x[:self.nq], x[self.nq:]
        r = torque(t, x, self)
        MM, FF = self.eom.eom(q, u, self.p, r)
        return np.linalg.solve(MM, FF)

    def run(self, x0, t_end, torque=None, dt_out=0.01, max_roll_deg=60.0, **kw):
        """Integrate. Stops early when |roll| > max_roll_deg (the bike is down)."""
        torque = torque or (lambda t, x, s: (0.0, 0.0))
        t_eval = np.arange(0, t_end + 1e-12, dt_out)
        i_phi = self.idx('varphi(t)')

        def fallen(t, x, torque):
            return np.radians(max_roll_deg) - abs(x[i_phi])
        fallen.terminal = True

        opts = dict(method='DOP853', rtol=1e-9, atol=1e-11) | kw
        sol = solve_ivp(self.rhs, (0, t_end), x0, t_eval=t_eval,
                        args=(torque,), events=fallen, **opts)
        sol.fallen = len(sol.t_events[0]) > 0
        drift = np.max([self.constraint_error(x) for x in sol.y.T], axis=0)
        return sol, drift


# %% Linear model response, for validation

def linear_response(A, x0, t):
    from scipy.linalg import expm
    return np.array([expm(A * tk) @ x0 for tk in t])


if __name__ == '__main__':
    import matplotlib.pyplot as plt

    import eigen_plots as ep
    import linear
    from parameters import benchmark_to_model

    p = benchmark_to_model()
    sim = Simulation(p)
    num = linear.evaluate(linear.kane_matrices(), p)
    A_of_v = ep.state_matrix_from_MCK(num['M'], num['C1'], num['K0'], num['K2'], p['g'])

    i_phi, i_del = sim.idx('varphi(t)'), sim.idx('delta(t)')
    fig, axes = plt.subplots(3, 1, figsize=(6.5, 7.0), sharex=True)
    for ax, v, note in zip(axes, (3.0, 5.0, 8.0),
                           ('weave unstable', 'stable', 'capsize, slowly unstable')):
        x0 = sim.initial_state(v, u_phi=0.5)
        sol, drift = sim.run(x0, t_end=5.0)
        lin = linear_response(A_of_v(v), np.array([0, 0, 0.5, 0]), sol.t)
        ax.plot(sol.t, np.degrees(sol.y[i_phi]), '-', color='0.0', lw=1.3,
                label=r'roll $\varphi$, nonlinear')
        ax.plot(sol.t, np.degrees(sol.y[i_del]), '-', color='0.55', lw=1.3,
                label=r'steer $\delta$, nonlinear')
        ax.plot(sol.t, np.degrees(lin[:, 0]), ':', color='0.0', lw=1.3,
                label='linear')
        ax.plot(sol.t, np.degrees(lin[:, 1]), ':', color='0.55', lw=1.3)
        if sol.fallen:
            ax.axvline(sol.t[-1], color='0.3', lw=0.8, ls='--')
            ax.text(sol.t[-1], 0, '  roll > 60 deg:\n  simulation stopped',
                    fontsize=8, va='center')
        ax.set_xlim(0, 5)
        ax.set_ylabel('angle [deg]')
        ax.set_title(f'$v$ = {v:g} m/s ({note})', fontsize=10, loc='left')
        print(f'v = {v}: fallen={sol.fallen}, constraint drift holonomic {drift[0]:.1e} m, '
              f'nonholonomic {drift[1]:.1e} m/s; '
              f'max |nonlinear - linear| (first 1 s) '
              f'{np.degrees(np.abs(sol.y[i_phi] - lin[:, 0])[sol.t <= 1]).max():.3f} deg')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, fontsize=8,
               bbox_to_anchor=(0.5, -0.02))
    axes[-1].set_xlabel('time [s]')
    ep.save(fig, 'sim_vs_linear')
    print('figure written to figures/sim_vs_linear')
