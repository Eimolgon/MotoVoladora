import sympy as sp
import sympy.physics.mechanics as me
from Ipython.diplay import Image
import numpy as np
import matplotlib.pyplot as plt

#-----
# Create symbols

phi, psi, delta, beta, mu = sp.symbols('varphi, psi, Delta, delta, beta, mu')
Delta, omega_r, omega_f = sp.symbols('Delta, omega_r, omega_f')

alpha_r, alpha_r_prima = sp.symbols('alpha_r, alpha_r_prima')
alpha_f, alpha_f_prima = sp.symbols('alpha_f, alpha_f_prima')

