# Multibody motorcycle / bicycle model (sympy)

Phase 1 (knife-edge benchmark, M1) is complete: the model reproduces
Meijaard et al. (2007) to machine precision.

Conventions: z down, yaw -> roll -> pitch, caster in `J_C`, steer about `J_C.z`.
Contact points `O_1` (rear) and `O_2` (front); `P` / `p` reserved for aerodynamics.

## Files: one job each

| File | Job |
|---|---|
| `model.py` | Kinematics: symbols, frames, points, coordinates and speeds, constraints |
| `dynamics.py` | Dynamics: rigid bodies, gravity, torques, Kane's equations (`form_eom()`) |
| `linear.py` | Linearisation: symbolic M, C1, K0, K2 from Kane's equations (cached in `.cache/`) |
| `forms.py` | Printed forms of those matrices: `appendix` (Meijaard), `dof` (Gonzalez et al. 2024), `kane` (derived); verification |
| `parameters.py` | Numbers only: benchmark, Gonzalez et al. (2024) Table A1, conversions, reference values |
| `eom.py` | **Command line**: print, compare, plot, save, export |
| `export.py` | Nonlinear equations to `eom/` (sympy and numpy) |
| `simulate.py` | Nonlinear time simulation (uses `eom/eom_numeric.py`) |
| `eigen_plots.py` | Eigenvalue tracking and paper-style plots |
| `tests/` | `pytest`: kinematics, benchmark, parameters (about 30 s) |

The old `benchmark.py` did four jobs at once (bodies, linearisation, comparison,
export). Those are now `dynamics.py`, `linear.py`, `eom.py --print numeric`
and `export.py`.

## Command line

```bash
# symbolic: one matrix, one entry, or one equation
python eom.py --print symbolic --form appendix --matrix M
python eom.py --print symbolic --form appendix --matrix C1 --entry delta,phi
python eom.py --print symbolic --form dof                      # roll and steer equations
python eom.py --print symbolic --form dof --dof steer --format latex
python eom.py --print symbolic --form kane --matrix K2         # derived, model.py symbols
python eom.py --print definitions --form appendix              # m_T, x_T, ..., S_A
python eom.py --print definitions --form dof                   # m, b, h, ..., I_fzz

# numeric: compare with the benchmark yourself
python eom.py --print numeric                                  # entry by entry, with errors
python eom.py --print numeric --source appendix                # or dof, kane-form
python eom.py --print numeric --plot --save matrices.csv
python eom.py --print eigen --speeds 0:10:1                    # eigenvalue table
python eom.py --print eigen --speeds 0:10:0.01 --plot
python eom.py --print eigen --params gonzalez2024 --source dof --speeds 0:30:0.05 --plot

# checks and export
python eom.py --print verify
python eom.py --print export
```

Formats: `--format text` (one line per entry, default), `pretty` (2D),
`latex`, `python` (sympy syntax, copy-paste).

`--source` picks where the numbers come from: `kane` (the derivation,
default), `appendix` or `dof` (hand-written literature forms evaluated
numerically), `kane-form` (the printed kane form with its auxiliary a_k).
Each is compared with the benchmark on its own.

## Notes

- The first symbolic call after changing `model.py`, `dynamics.py` or
  `linear.py` re-forms the matrices (about 20 s); later calls take about 2 s.
- `--form kane` takes about a minute the first time (simplification), then is cached.
- Exported nonlinear equations: `MM(q, u, p) d/dt[q; u] = FF(q, u, p, r)`,
  state order is Kane's (independent first): see `Q_NAMES`, `U_NAMES` in
  `eom/eom_numeric.py`.
