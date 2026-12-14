import sympy as sp
import sympy.physics.mechanics as me

# %% Definitions

# 0 = world
# 1 = auxiliary rear
# 2 = auxiliary front
# 3 = auxiliary caster
# A = swingarm 
# B = swingarm bending
# C = chassis
# D = steer
# E = fork bending
# F = front wheel
# R = rear wheel

# A = swingArm
# B = swingarm Bending
# C = Chassis
# D = fork up (direccion)
# E = fork bending
# F = Front wheel
# G = CoM
# H = Handlebar
# I = Inertia
# J = reference frame
# K = stiffness
# L = Legs
# M = Mass
# N = Normal
# O = Origin
# P = 
# Q = generalized forces
# R = Rear wheel
# S = Suspension
# T = Torque
# U = generalized speeds
# V = velocity
# W = wheelbase
# X = coordinates
# Y = coordinates
# Z = coordinates

# a = 
# b = 
# c = 
# d = 
# e = 
# f = 
# g = 
# h = 
# i = 
# j = 
# k = 
# l = length
# m = 
# n = 
# o = 
# p = 
# q = 
# r = radius
# s = 
# t = 
# u = 
# v = 
# w = 
# x = coordinate
# y = coordinate
# z = coordinate
# 
# alpha = slip
# beta = bending
# gamma = 
# delta = steering
# epsilon = caster
# zeta = 
# eta = 
# theta = swingarm angle 
# iota = 
# kappa = 
# lambda = eigenvalues
# mu = pitch
# nu = 
# xi = 
# omicron = 
# pi = pi
# rho = 
# sigma = 
# tau = 
# upsilon = 
# phi = roll
# chi = 
# psi = yaw
# omega = angle



# Conventions: z axis DOWN, yaw -> roll -> pitch (as Meijaard et al. 2007)
# Simplified model (benchmark): swingarm locked, so O_C = O_R
# Contact points: O_1 = rear, O_2 = front. P / p are kept for aerodynamics.

#-----
# Create symbols

t = me.dynamicsymbols._t

# Coordinates
x_1, y_1 = me.dynamicsymbols('x_1, y_1')                 # rear contact point
psi, phi, mu, delta = me.dynamicsymbols('psi, varphi, mu, delta')
omega_R, omega_F = me.dynamicsymbols('omega_R, omega_F')  # wheel rotation angles

# Generalized speeds (u_i = dq_i/dt)
u_x1, u_y1, u_psi, u_phi, u_mu, u_delta, u_R, u_F = me.dynamicsymbols(
    'u_x1, u_y1, u_psi, u_phi, u_mu, u_delta, u_R, u_F')

# Inputs: roll torque on the chassis, steer torque between chassis and steer
T_phi, T_delta = me.dynamicsymbols('T_phi, T_delta')

# Parameters
g = sp.symbols('g')
eps = sp.symbols('epsilon')                     # caster
r_R, r_F = sp.symbols('r_R, r_F')               # wheel radii
l_C, l_D, l_o = sp.symbols('l_C, l_D, l_o')     # steer axis and fork geometry

# Masses, CoM positions, inertias
m_C, m_D, m_R, m_F = sp.symbols('m_C, m_D, m_R, m_F')
x_GC, z_GC = sp.symbols('x_GC, z_GC')           # chassis CoM from O_C, in J_C
x_GD, z_GD = sp.symbols('x_GD, z_GD')           # steer CoM from O_D, in J_D
I_Cxx, I_Cyy, I_Czz, I_Cxz = sp.symbols('I_Cxx, I_Cyy, I_Czz, I_Cxz')
I_Dxx, I_Dyy, I_Dzz, I_Dxz = sp.symbols('I_Dxx, I_Dyy, I_Dzz, I_Dxz')
I_Rxx, I_Ryy = sp.symbols('I_Rxx, I_Ryy')
I_Fxx, I_Fyy = sp.symbols('I_Fxx, I_Fyy')

# Frames
J_0 = me.ReferenceFrame('J_0', latexs=[r'\hat{\mathbf{x}}_{0}', r'\hat{\mathbf{y}}_{0}', r'\hat{\mathbf{z}}_{0}'])   # world
J_1 = me.ReferenceFrame('J_1', latexs=[r'\hat{\mathbf{x}}_{1}', r'\hat{\mathbf{y}}_{1}', r'\hat{\mathbf{z}}_{1}'])   # auxiliary rear: yaw only
J_C = me.ReferenceFrame('J_C', latexs=[r'\hat{\mathbf{x}}_{C}', r'\hat{\mathbf{y}}_{C}', r'\hat{\mathbf{z}}_{C}'])   # chassis (includes caster: J_C.z = steering axis)
J_D = me.ReferenceFrame('J_D', latexs=[r'\hat{\mathbf{x}}_{D}', r'\hat{\mathbf{y}}_{D}', r'\hat{\mathbf{z}}_{D}'])   # steer
J_R = me.ReferenceFrame('J_R', latexs=[r'\hat{\mathbf{x}}_{R}', r'\hat{\mathbf{y}}_{R}', r'\hat{\mathbf{z}}_{R}'])   # rear wheel
J_F = me.ReferenceFrame('J_F', latexs=[r'\hat{\mathbf{x}}_{F}', r'\hat{\mathbf{y}}_{F}', r'\hat{\mathbf{z}}_{F}'])   # front wheel

# Points
O_0 = me.Point('O_0')            # world origin
O_1 = me.Point('O_1')            # rear contact point
O_2 = me.Point('O_2')            # front contact point
O_R = me.Point('O_R')            # rear wheel origin (centre)
O_C = me.Point('O_C')            # chassis origin
O_D = me.Point('O_D')            # steer origin, on the steering axis
O_F = me.Point('O_F')            # front wheel origin (centre)
G_C = me.Point('G_C')            # chassis CoM (incl. rider)
G_D = me.Point('G_D')            # steer CoM


# %% Orientations

J_1.orient_axis(J_0, psi, J_0.z)
J_C.orient_body_fixed(J_1, (phi, mu + eps, 0), 'XYZ')
J_D.orient_axis(J_C, delta, J_C.z)
J_R.orient_axis(J_C, omega_R, J_C.y)
J_F.orient_axis(J_D, omega_F, J_D.y)


# %% Positions

def down_in_wheel_plane(axis):
    """Unit vector in the wheel plane pointing to the ground (z down).
    Double cross product: projection of J_0.z on the plane normal to `axis`.
    `axis` is a unit vector, so |k| = sqrt(1 - (axis . z)^2) exactly. Writing the
    norm this way (not sqrt(k . k)) avoids 0/0 terms in the derivatives at the
    upright configuration, which make the linearisation return NaN."""
    k = me.cross(axis, me.cross(J_0.z, axis))
    return k / sp.sqrt(1 - me.dot(axis, J_0.z)**2)


O_1.set_pos(O_0, x_1*J_0.x + y_1*J_0.y)              # ground: z = 0
k_R = down_in_wheel_plane(J_C.y)                      # rear: centre -> contact
k_F = down_in_wheel_plane(J_D.y)                      # front: centre -> contact

O_R.set_pos(O_1, -r_R*k_R)                            # rear wheel centre
O_C.set_pos(O_R, 0)                                   # simplified model
O_D.set_pos(O_C, l_C*J_C.x)                           # foot of perpendicular on steer axis
O_F.set_pos(O_D, l_D*J_D.x + l_o*J_D.z)               # front wheel centre
O_2.set_pos(O_F, r_F*k_F)                             # front contact point

G_C.set_pos(O_C, x_GC*J_C.x + z_GC*J_C.z)
G_D.set_pos(O_D, x_GD*J_D.x + z_GD*J_D.z)

# Holonomic constraint: front contact on the ground. Fixes pitch mu.
f_hol = me.dot(O_2.pos_from(O_1), J_0.z)


# %% Kinematic differential equations and velocities

q_ind = [x_1, y_1, psi, phi, omega_R, delta, omega_F]
q_dep = [mu]
u_ind = [u_phi, u_delta, u_R]
u_dep = [u_x1, u_y1, u_psi, u_mu, u_F]

q_all = [x_1, y_1, psi, phi, mu, omega_R, delta, omega_F]
u_all = [u_x1, u_y1, u_psi, u_phi, u_mu, u_R, u_delta, u_F]
kd_eqs = [q.diff(t) - u for q, u in zip(q_all, u_all)]
qd_to_u = {q.diff(t): u for q, u in zip(q_all, u_all)}

O_0.set_vel(J_0, 0)
for P in (O_1, O_R, O_C, O_D, O_F, O_2, G_C, G_D):
    P.set_vel(J_0, P.pos_from(O_0).dt(J_0).subs(qd_to_u))
for J in (J_1, J_C, J_D, J_R, J_F):
    J.set_ang_vel(J_0, J.ang_vel_in(J_0).subs(qd_to_u))


# %% Constraints

# Rolling without slip: velocity of the wheel material point at the contact = 0
v_1 = O_R.vel(J_0) + me.cross(J_R.ang_vel_in(J_0), O_1.pos_from(O_R))
v_2 = O_F.vel(J_0) + me.cross(J_F.ang_vel_in(J_0), O_2.pos_from(O_F))

velocity_constraints = [
    me.dot(v_1, J_1.x), me.dot(v_1, J_1.y),        # rear: longitudinal, lateral
    me.dot(v_2, J_0.x), me.dot(v_2, J_0.y),        # front
    f_hol.diff(t).subs(qd_to_u),                   # holonomic, differentiated
]
