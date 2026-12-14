"""Numerical parameter sets, kept separate from the symbolic model.

Nothing here imports sympy. Values are keyed by the *name* of the sympy
symbol in model.py (sp.Symbol.name), so the model never contains numbers and
a new vehicle is just a new dictionary.

Axis convention everywhere: z down, x forward, origin at the rear contact
point in the upright reference configuration (same as Meijaard et al. 2007).
"""
import numpy as np


# --- Meijaard, Papadopoulos, Ruina & Schwab (2007), Table 1 ---------------
# Names as in the paper: B = rear frame (incl. rider), H = front frame,
# R = rear wheel, F = front wheel. Inertias about the body CoM, global axes.
meijaard2007 = dict(
    w=1.02, c=0.08, lam=np.pi / 10, g=9.81,
    r_R=0.3, m_R=2.0, I_Rxx=0.0603, I_Ryy=0.12,
    x_B=0.3, z_B=-0.9, m_B=85.0,
    I_Bxx=9.2, I_Byy=11.0, I_Bzz=2.8, I_Bxz=2.4,
    x_H=0.9, z_H=-0.7, m_H=4.0,
    I_Hxx=0.05892, I_Hyy=0.06, I_Hzz=0.00708, I_Hxz=-0.00756,
    r_F=0.35, m_F=3.0, I_Fxx=0.1405, I_Fyy=0.28,
)


def _rot_y(angle):
    """Rows are the J_C unit vectors (x, y, z) in benchmark axes at mu = 0."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, -s],
                     [0.0, 1.0, 0.0],
                     [s, 0.0, c]])


def benchmark_to_model(p=meijaard2007):
    """Convert benchmark parameters to the symbol names used in model.py.

    Frames at the reference configuration (all angles zero, mu = 0):
      J_C = benchmark axes rotated by epsilon = https://github.com/Eimolgon/3dBikelambda about y, so J_C.z is
            the steering axis pointing down and J_C.x is normal to it.
      O_C = O_R = rear axle (simplified model: swingarm locked)
      O_D = foot of the perpendicular from O_C on the steering axis
    """
    w, c, lam, rR, rF = p['w'], p['c'], p['lam'], p['r_R'], p['r_F']
    R = _rot_y(lam)                       # rows: J_C unit vectors in benchmark axes
    O_C = np.array([0.0, 0.0, -rR])

    # Perpendicular distance from the rear axle to the steering axis
    l_C = np.cos(lam) * (w + c - rR * np.tan(lam))
    O_D = O_C + l_C * R[0]

    # Front axle at (w, 0, -r_F), in J_D (= J_C at delta = 0) relative to O_D
    d_F = R @ (np.array([w, 0.0, -rF]) - O_D)
    l_D, l_o = d_F[0], d_F[2]

    # Rear frame CoM relative to O_C, front frame CoM relative to O_D, both in J_C
    d_B = R @ (np.array([p['x_B'], 0.0, p['z_B']]) - O_C)
    d_H = R @ (np.array([p['x_H'], 0.0, p['z_H']]) - O_D)

    def rotate(I_xx, I_yy, I_zz, I_xz):
        I = np.array([[I_xx, 0.0, I_xz], [0.0, I_yy, 0.0], [I_xz, 0.0, I_zz]])
        return R @ I @ R.T

    I_C = rotate(p['I_Bxx'], p['I_Byy'], p['I_Bzz'], p['I_Bxz'])
    I_D = rotate(p['I_Hxx'], p['I_Hyy'], p['I_Hzz'], p['I_Hxz'])

    return dict(
        g=p['g'], r_R=rR, r_F=rF, epsilon=lam,
        l_C=l_C, l_D=l_D, l_o=l_o,
        # rear wheel (inertia is the same in any frame sharing its spin axis)
        m_R=p['m_R'], I_Rxx=p['I_Rxx'], I_Ryy=p['I_Ryy'],
        # chassis (rear frame + rider), CoM and inertia in J_C
        m_C=p['m_B'], x_GC=d_B[0], y_GC=0.0, z_GC=d_B[2],
        I_Cxx=I_C[0, 0], I_Cyy=I_C[1, 1], I_Czz=I_C[2, 2], I_Cxz=I_C[0, 2],
        # steer / front frame, CoM relative to O_D and inertia in J_D
        m_D=p['m_H'], x_GD=d_H[0], y_GD=0.0, z_GD=d_H[2],
        I_Dxx=I_D[0, 0], I_Dyy=I_D[1, 1], I_Dzz=I_D[2, 2], I_Dxz=I_D[0, 2],
        # front wheel
        m_F=p['m_F'], I_Fxx=p['I_Fxx'], I_Fyy=p['I_Fyy'],
    )


def subs_dict(values, symbols):
    """{symbol: value} for every symbol whose name is in `values`."""
    return {s: values[s.name] for s in symbols if s.name in values}


# --- Reference results: published numerical values, Meijaard et al. (2007) ---
# M qdd + v C1 qd + (g K0 + v^2 K2) q = f,  q = [roll, steer]
benchmark_reference = dict(
    M=np.array([[80.81722, 2.31941332208709],
                [2.31941332208709, 0.29784188199686]]),
    C1=np.array([[0.0, 33.86641391492494],
                 [-0.85035641456978, 1.68540397397560]]),
    K0=np.array([[-80.95, -2.59951685249872],
                 [-2.59951685249872, -0.80329488458618]]),
    K2=np.array([[0.0, 76.59734589573222],
                 [0.0, 2.65431523794604]]),
    v_weave=4.29238253634111,
    v_capsize=6.02426201538837,
)


# =========================================================================
# Inverse conversion: model.py symbols -> benchmark (per-body, road axes)
# =========================================================================

def model_to_benchmark(q):
    """Inverse of benchmark_to_model. `q` uses model.py names.

    The reference configuration (all angles zero, mu = 0) must have the front
    contact on the ground:  -r_R - (l_C + l_D) sin(eps) + l_o cos(eps) = -r_F.
    Use consistent_l_o() to enforce it.
    """
    e, rR, rF = q['epsilon'], q['r_R'], q['r_F']
    R = _rot_y(e)                            # rows: J_C axes in road axes
    O_C = np.array([0.0, 0.0, -rR])
    O_D = O_C + q['l_C'] * R[0]
    O_F = O_D + q['l_D'] * R[0] + q['l_o'] * R[2]
    w = O_F[0]
    s = -O_D[2] / R[2, 2]                    # steering axis down to the ground
    c = O_D[0] + s * R[2, 0] - w
    G_B = O_C + q['x_GC'] * R[0] + q['z_GC'] * R[2]
    G_H = O_D + q['x_GD'] * R[0] + q['z_GD'] * R[2]

    def back(xx, yy, zz, xz):
        I = np.array([[xx, 0.0, xz], [0.0, yy, 0.0], [xz, 0.0, zz]])
        return R.T @ I @ R

    I_B = back(q['I_Cxx'], q['I_Cyy'], q['I_Czz'], q['I_Cxz'])
    I_H = back(q['I_Dxx'], q['I_Dyy'], q['I_Dzz'], q['I_Dxz'])
    return dict(
        w=w, c=c, lam=e, g=q['g'], r_R=rR, r_F=rF,
        m_R=q['m_R'], I_Rxx=q['I_Rxx'], I_Ryy=q['I_Ryy'],
        x_B=G_B[0], z_B=G_B[2], m_B=q['m_C'],
        I_Bxx=I_B[0, 0], I_Byy=I_B[1, 1], I_Bzz=I_B[2, 2], I_Bxz=I_B[0, 2],
        x_H=G_H[0], z_H=G_H[2], m_H=q['m_D'],
        I_Hxx=I_H[0, 0], I_Hyy=I_H[1, 1], I_Hzz=I_H[2, 2], I_Hxz=I_H[0, 2],
        m_F=q['m_F'], I_Fxx=q['I_Fxx'], I_Fyy=q['I_Fyy'],
        front_contact_z=O_F[2] + rF,          # must be 0
    )


def consistent_l_o(q):
    """l_o that puts the front contact on the ground at mu = 0."""
    e = q['epsilon']
    return (q['r_R'] - q['r_F'] + (q['l_C'] + q['l_D']) * np.sin(e)) / np.cos(e)


# =========================================================================
# Lumped quantities in the notation of Gonzalez, Hernandez & Vasquez (2024)
# =========================================================================
# Names (all road axes, z down, origin at the rear contact C_r):
#   m, b, h        overall mass, CoM ahead of C_r, CoM height (h > 0)
#   I_xx, I_xz, I_zz  overall inertia about the overall CoM. I_xz is the
#                  inertia-TENSOR entry (Meijaard convention). In Eq. (11) of
#                  the paper the coupling reads (m b h - I_xz), i.e. the paper
#                  uses the product of inertia  +int(x z dm) = -I_xz here.
#   m_f            front assembly mass (front frame + front wheel)
#   e_f            front CoM offset normal to the steering axis (ahead > 0)
#   h_f, b_f       front CoM height and longitudinal position
#   I_fll, I_flx, I_flz  front assembly inertia about its CoM, about the
#                  steering axis (ll) and its couplings with x and z.
#                  The paper's core model uses I_fll = I_fzz,
#                  I_flx ~ I_fzz sin(eps), I_flz ~ I_fzz cos(eps) (no products).
#   I_wr, I_wf     wheel spin inertias; R_r, R_f rolling radii
#   w, a_n, eps    wheelbase, normal (mechanical) trail, caster.
#                  Ground trail c = a_n / cos(eps);  mu = a_n / w.

def lumped_from_benchmark(B=meijaard2007, sin=np.sin, cos=np.cos):
    """Lumped quantities from per-body benchmark parameters (exact).
    Pass sin=sympy.sin, cos=sympy.cos and symbols in B for symbolic output."""
    w, c, lam, rR, rF = B['w'], B['c'], B['lam'], B['r_R'], B['r_F']
    sl, cl = sin(lam), cos(lam)
    mT = B['m_R'] + B['m_B'] + B['m_H'] + B['m_F']
    xT = (B['x_B'] * B['m_B'] + B['x_H'] * B['m_H'] + w * B['m_F']) / mT
    zT = (-rR * B['m_R'] + B['z_B'] * B['m_B'] + B['z_H'] * B['m_H']
          - rF * B['m_F']) / mT
    ITxx = (B['I_Rxx'] + B['I_Bxx'] + B['I_Hxx'] + B['I_Fxx'] + B['m_R'] * rR**2
            + B['m_B'] * B['z_B']**2 + B['m_H'] * B['z_H']**2 + B['m_F'] * rF**2)
    ITxz = (B['I_Bxz'] + B['I_Hxz'] - B['m_B'] * B['x_B'] * B['z_B']
            - B['m_H'] * B['x_H'] * B['z_H'] + B['m_F'] * w * rF)
    ITzz = (B['I_Rxx'] + B['I_Bzz'] + B['I_Hzz'] + B['I_Fxx']
            + B['m_B'] * B['x_B']**2 + B['m_H'] * B['x_H']**2 + B['m_F'] * w**2)
    mA = B['m_H'] + B['m_F']
    xA = (B['x_H'] * B['m_H'] + w * B['m_F']) / mA
    zA = (B['z_H'] * B['m_H'] - rF * B['m_F']) / mA
    IAxx = (B['I_Hxx'] + B['I_Fxx'] + B['m_H'] * (B['z_H'] - zA)**2
            + B['m_F'] * (rF + zA)**2)
    IAxz = (B['I_Hxz'] - B['m_H'] * (B['x_H'] - xA) * (B['z_H'] - zA)
            + B['m_F'] * (w - xA) * (rF + zA))
    IAzz = (B['I_Hzz'] + B['I_Fxx'] + B['m_H'] * (B['x_H'] - xA)**2
            + B['m_F'] * (w - xA)**2)
    uA = (xA - w - c) * cl - zA * sl
    return dict(
        g=B['g'], w=w, a_n=c * cl, eps=lam, R_r=rR, R_f=rF,
        m=mT, b=xT, h=-zT,
        I_xx=ITxx - mT * zT**2, I_xz=ITxz + mT * xT * zT, I_zz=ITzz - mT * xT**2,
        m_f=mA, e_f=uA, h_f=-zA, b_f=xA,
        I_fll=IAxx * sl**2 + 2 * IAxz * sl * cl + IAzz * cl**2,
        I_flx=IAxx * sl + IAxz * cl,
        I_flz=IAxz * sl + IAzz * cl,
        # the same front inertia in the front frame (z_f = steering axis):
        # I_flx = I_fzz sin(eps) + I_fxz cos(eps), I_flz = I_fzz cos(eps) - I_fxz sin(eps)
        I_fzz=IAxx * sl**2 + 2 * IAxz * sl * cl + IAzz * cl**2,
        I_fxz=(IAxx - IAzz) * sl * cl + IAxz * (cl**2 - sl**2),
        I_wr=B['I_Ryy'], I_wf=B['I_Fyy'],
    )


# =========================================================================
# Gonzalez, Hernandez & Vasquez (2024), Table A1: sport-touring motorcycle
# =========================================================================
# Taken from the paper as written. Notes:
#  - the table lists "rho_f, rho_f = 0.064, 0.078": read as rho_f, rho_r.
#  - "Wingspan, Chord = 0.2, 0,1": read as 0.2 m and 0.1 m.
#  - a_n is the NORMAL (mechanical) trail, consistent with Appendix B.
#  - Cd_0 (zero-lift drag of the airfoil) and C_L are not in the table:
#    C_L in {0, 1, 2} is the study variable; Cd_0 must be chosen.
gonzalez2024 = dict(
    # geometry
    w=1.448,                     # m      wheelbase
    eps=np.radians(26.8),        # rad    caster angle
    a_n=0.105,                   # m      mechanical (normal) trail
    # vehicle without rider
    m0=195.0,                    # kg
    b0=0.722, h0=0.482,          # m      CoM position
    I0xx=13.5, I0xz=3.0, I0zz=55.0,     # kg m^2
    # vehicle with 75 kg rider (used in the model)
    m=270.0,                     # kg     overall mass
    b=0.688, h=0.64,             # m      overall CoM position
    Ixx=35.5, Ixz=-1.7, Izz=59.3,       # kg m^2 (paper sign convention)
    # front assembly
    m_f=34.0,                    # kg
    e_f=0.025, h_f=0.6,          # m      front CoM coordinates
    I_fzz=0.83,                  # kg m^2 about the steering axis
    I_wf=0.6, I_wr=0.8,          # kg m^2 wheel spin inertias
    c_delta=1.0,                 # N m s/rad steering damper
    R_f=0.294, R_r=0.299,        # m      rolling radii
    rho_f=0.064, rho_r=0.078,    # m      tyre cross-section radii
    # tyres (normalised by the normal load)
    k_alpha_f=16.0, k_alpha_r=14.5,     # 1/rad cornering stiffness
    k_gamma_f=0.85, k_gamma_r=0.95,     # 1/rad camber stiffness
    k_a_f=-0.2, k_a_r=-0.2,             # m/rad self-aligning stiffness
    k_t_f=0.015, k_t_r=0.018,           # m/rad twist stiffness
    k_l_f=160000.0, k_l_r=140000.0,     # N/m transverse structural stiffness
    # fork bending
    l_b=0.67,                    # m      bending axis distance from C_f
    k_beta=38000.0,              # N m/rad bending stiffness
    m_b=18.0,                    # kg     bending mass
    e_b=0.0, h_b=0.35,           # m      bending mass CoM coordinates
    I_bxx=0.8, I_bzz=0.8,        # kg m^2
    # aerodynamics
    CDA=0.467,                   # m^2    drag factor C_D A
    h_A=0.35,                    # m      CoP height
    wing_span=0.2, wing_chord=0.1,      # m
    n_wings=5,                   # 4 front + 1 tail -> S = 0.1 m^2
    w_A=1.448,                   # m      aerobase (front to rear wing)
    e_oswald=0.8,
    rho_air=1.225,               # kg/m^3
    Cd0=0.0,                     # NOT GIVEN in the paper: set before use
    g=9.81,
)


def gonzalez2024_derived(p=gonzalez2024):
    """Appendix B relations and aerodynamic constants."""
    e = p['eps']
    S = p['n_wings'] * p['wing_span'] * p['wing_chord']
    return dict(
        b_f=p['w'] + (p['e_f'] + p['a_n'] - p['h_f'] * np.sin(e)) / np.cos(e),
        b_b=p['w'] + (p['e_b'] + p['a_n'] - p['h_b'] * np.sin(e)) / np.cos(e),
        z_b=p['l_b'] + ((p['a_n'] + p['e_b']) * np.sin(e) - p['h_b']) / np.cos(e),
        S=S,
        aspect_ratio=p['wing_span'] / p['wing_chord'],
        c_ground=p['a_n'] / np.cos(e),          # ground trail
    )


def gonzalez2024_aero(V, C_L, p=gonzalez2024):
    """Drag D and downforce L, Eqs. (6)-(8)."""
    d = gonzalez2024_derived(p)
    Cd = p['Cd0'] + C_L**2 / (np.pi * d['aspect_ratio'] * p['e_oswald'])
    D = 0.5 * p['rho_air'] * (p['CDA'] + Cd * d['S']) * V**2
    L = 0.5 * p['rho_air'] * C_L * d['S'] * V**2
    return D, L


def gonzalez2024_normal_loads(V, C_L, b_A, a_x=0.0, phi=0.0, p=gonzalez2024):
    """Static + aero normal loads, Eq. (9), with F_D = D and w_A from Table A1."""
    D, L = gonzalez2024_aero(V, C_L, p)
    m, b, h, w = p['m'], p['b'], p['h'], p['w']
    inert = m * h + p['I_wr'] / p['R_r'] + p['I_wf'] / p['R_f']
    N_r = (1 - b / w) * m * p['g'] + p['h_A'] / w * D + inert / w * a_x \
        + (1 - b_A / p['w_A']) * L * np.cos(phi)
    N_f = b / w * m * p['g'] - p['h_A'] / w * D - inert / w * a_x \
        + b_A / p['w_A'] * L * np.cos(phi)
    return N_r, N_f


def lumped_from_gonzalez2024(p=gonzalez2024, paper_Ixz_sign=-1.0):
    """Lumped quantities for the knife-edge (benchmark-form) equations.

    Uses the paper's core-model simplification for the front assembly
    (no products of inertia). paper_Ixz_sign converts the paper's I_xz to the
    tensor convention used here (see the note above): -1 if the paper uses
    +int(x z dm). Check this against your derivation.
    """
    d = gonzalez2024_derived(p)
    e = p['eps']
    return dict(
        g=p['g'], w=p['w'], a_n=p['a_n'], eps=e, R_r=p['R_r'], R_f=p['R_f'],
        m=p['m'], b=p['b'], h=p['h'],
        I_xx=p['Ixx'], I_xz=paper_Ixz_sign * p['Ixz'], I_zz=p['Izz'],
        m_f=p['m_f'], e_f=p['e_f'], h_f=p['h_f'], b_f=d['b_f'],
        I_fll=p['I_fzz'], I_flx=p['I_fzz'] * np.sin(e), I_flz=p['I_fzz'] * np.cos(e),
        I_fzz=p['I_fzz'], I_fxz=0.0,          # core model: no front products
        I_wr=p['I_wr'], I_wf=p['I_wf'],
    )
