import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# Physical parameters (SI units)
g = 9.81      # m/s^2
l = 1.0       # m
k = 20.0      # N/m
h = 0.5       # m
m = 1.0       # kg

w0_sq = g / l
alpha = (k * h**2) / (2.0 * m * l**2)

def accel(theta):
    return -w0_sq * np.sin(theta) - alpha * np.sin(2.0 * theta)

def total_energy(theta, omega):
    # Specific mechanical energy E / (m * l^2)
    return 0.5 * omega**2 - w0_sq * np.cos(theta) - 0.5 * alpha * np.cos(2.0 * theta)

# Initial conditions: large angle release from rest (theta_0 = 2.5 rad ≈ 143°)
theta0 = 2.5
omega0 = 0.0
E0 = total_energy(theta0, omega0)

t_max = 30.0
dt = 0.005
t_eval = np.arange(0, t_max, dt)

# --- Method 1: Adaptive 8th-order Runge-Kutta (DOP853) ---
def rhs(t, y):
    return [y[1], accel(y[0])]

sol = solve_ivp(rhs, (0, t_max), [theta0, omega0], method="DOP853",
                t_eval=t_eval, rtol=1e-11, atol=1e-13)
theta_rk, omega_rk = sol.y
E_rk = total_energy(theta_rk, omega_rk)

# --- Method 2: Direct Second-Order Velocity Verlet ---
N = len(t_eval)
theta_vv = np.zeros(N)
omega_vv = np.zeros(N)
theta_vv[0], omega_vv[0] = theta0, omega0

a_curr = accel(theta0)
for i in range(N - 1):
    theta_vv[i + 1] = theta_vv[i] + omega_vv[i] * dt + 0.5 * a_curr * dt**2
    a_next = accel(theta_vv[i + 1])
    omega_vv[i + 1] = omega_vv[i] + 0.5 * (a_curr + a_next) * dt
    a_curr = a_next

E_vv = total_energy(theta_vv, omega_vv)

# --- Diagnostic Plots ---
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

axes[0].plot(t_eval, theta_vv, label="Velocity Verlet", lw=1.5)
axes[0].plot(t_eval, theta_rk, "--", label="DOP853", lw=1.2)
axes[0].set_xlabel("Time $t$ (s)")
axes[0].set_ylabel(r"Angle $\theta$ (rad)")
axes[0].set_title("Time Evolution")
axes[0].legend()

axes[1].plot(theta_vv, omega_vv, color="tab:purple", lw=1.2)
axes[1].set_xlabel(r"$\theta$ (rad)")
axes[1].set_ylabel(r"$\dot{\theta}$ (rad/s)")
axes[1].set_title("Phase Portrait")

axes[2].semilogy(t_eval, np.abs((E_vv - E0) / E0) + 1e-16, label="Velocity Verlet")
axes[2].semilogy(t_eval, np.abs((E_rk - E0) / E0) + 1e-16, label="DOP853")
axes[2].set_xlabel("Time $t$ (s)")
axes[2].set_ylabel(r"$|\Delta E / E_0|$")
axes[2].set_title("Relative Energy Error")
axes[2].legend()

plt.tight_layout()
plt.show()