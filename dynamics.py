"""Dynamics of the knife-edge model (M1): rigid bodies, loads and Kane's
equations. Kinematics (frames, points, constraints) are in model.py.

    import dynamics
    kane = dynamics.form_eom()      # sympy KanesMethod, about 2 s
    kane.mass_matrix_full, kane.forcing_full
"""
from functools import lru_cache

import sympy.physics.mechanics as me

import model as m


# %% Bodies and loads

def bodies_and_loads():
    chassis = me.RigidBody(
        'C', m.G_C, m.J_C, m.m_C,
        (me.inertia(m.J_C, m.I_Cxx, m.I_Cyy, m.I_Czz, 0, 0, m.I_Cxz), m.G_C))
    steer = me.RigidBody(
        'D', m.G_D, m.J_D, m.m_D,
        (me.inertia(m.J_D, m.I_Dxx, m.I_Dyy, m.I_Dzz, 0, 0, m.I_Dxz), m.G_D))
    # Wheels are axisymmetric: inertia written in the frame that holds the axle
    rear = me.RigidBody(
        'R', m.O_R, m.J_R, m.m_R,
        (me.inertia(m.J_C, m.I_Rxx, m.I_Ryy, m.I_Rxx), m.O_R))
    front = me.RigidBody(
        'F', m.O_F, m.J_F, m.m_F,
        (me.inertia(m.J_D, m.I_Fxx, m.I_Fyy, m.I_Fxx), m.O_F))
    bodies = [chassis, steer, rear, front]

    loads = [(b.masscenter, b.mass * m.g * m.J_0.z) for b in bodies]   # z down
    loads += [
        (m.J_C, m.T_phi * m.J_1.x - m.T_delta * m.J_C.z),   # roll torque; steer reaction
        (m.J_D, m.T_delta * m.J_C.z),                       # steer torque
    ]
    return bodies, loads


# %% Equations of motion

@lru_cache(maxsize=1)
def form_eom():
    """Kane's equations: MM(q) u' = F(q, u, r), formed once per session."""
    bodies, loads = bodies_and_loads()
    kane = me.KanesMethod(
        m.J_0,
        q_ind=m.q_ind, u_ind=m.u_ind, kd_eqs=m.kd_eqs,
        q_dependent=m.q_dep, configuration_constraints=[m.f_hol],
        u_dependent=m.u_dep, velocity_constraints=m.velocity_constraints,
        constraint_solver='CRAMER')
    kane.kanes_equations(bodies, loads)
    return kane
