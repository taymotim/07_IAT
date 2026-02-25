import numpy as np
import matplotlib

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

# Moments of inertia
I1 = 8.626e-3
I2 = 8.424e-2
I3 = 9.286e-2

# Initial conditions
w1_0 = 0.01
w2_0 = 2*np.pi
w3_0 = 0.01

# Time
dots = 1000
distance = 20
t = np.linspace(0, distance, dots)
ranges = 15


def phys_constants(w1, w2, w3, I1, I2, I3):
    ang_momentum_sq = (I1 * w1) ** 2 + (I2 * w2) ** 2 + (I3 * w3) ** 2
    ang_momentum = np.sqrt(ang_momentum_sq)
    energy = 0.5 * (I1 * w1 ** 2 + I2 * w2 ** 2 + I3 * w3 ** 2)
    return ang_momentum, energy


# Euler equations
def euler_eq(w, t, I1, I2, I3):
    w1, w2, w3 = w
    dw1 = ((I2 - I3) / I1) * w2 * w3
    dw2 = ((I3 - I1) / I2) * w3 * w1
    dw3 = ((I1 - I2) / I3) * w1 * w2
    return [dw1, dw2, dw3]


# FIXED: Use RK4 instead of forward Euler for stability
def integrate(I1, I2, I3, w1_0, w2_0, w3_0):
    dt = t[1] - t[0]

    w1 = np.zeros(dots)
    w2 = np.zeros(dots)
    w3 = np.zeros(dots)

    w1[0] = w1_0
    w2[0] = w2_0
    w3[0] = w3_0

    L_vals = np.zeros(dots)
    E_vals = np.zeros(dots)
    L_vals[0], E_vals[0] = phys_constants(w1[0], w2[0], w3[0], I1, I2, I3)

    for i in range(dots - 1):
        # RK4 integration
        w_curr = [w1[i], w2[i], w3[i]]

        k1 = euler_eq(w_curr, t[i], I1, I2, I3)

        w_k2 = [w_curr[j] + 0.5 * dt * k1[j] for j in range(3)]
        k2 = euler_eq(w_k2, t[i] + 0.5 * dt, I1, I2, I3)

        w_k3 = [w_curr[j] + 0.5 * dt * k2[j] for j in range(3)]
        k3 = euler_eq(w_k3, t[i] + 0.5 * dt, I1, I2, I3)

        w_k4 = [w_curr[j] + dt * k3[j] for j in range(3)]
        k4 = euler_eq(w_k4, t[i] + dt, I1, I2, I3)

        w1[i + 1] = w1[i] + (dt / 6) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        w2[i + 1] = w2[i] + (dt / 6) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        w3[i + 1] = w3[i] + (dt / 6) * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])

        L_vals[i + 1], E_vals[i + 1] = phys_constants(w1[i + 1], w2[i + 1], w3[i + 1], I1, I2, I3)
    # Print conservation check
    L_drift = (L_vals[-1] - L_vals[0]) / L_vals[0] * 100
    E_drift = (E_vals[-1] - E_vals[0]) / E_vals[0] * 100
    print(f"Angular momentum drift: {L_drift:.4f}%")
    print(f"Energy drift: {E_drift:.4f}%")

    return t, w1, w2, w3


# Prepare figure with two subplots
fig = plt.figure(figsize=(12, 8))
ax1 = plt.subplot(2, 1, 1)
ax2 = plt.subplot(2, 1, 2)
plt.subplots_adjust(left=0.1, bottom=0.35, top=0.95)

t, w1, w2, w3 = integrate(I1, I2, I3, w1_0, w2_0, w3_0)

# Top plot: angular velocities
l1, = ax1.plot(t, w1, label='ω1')
l2, = ax1.plot(t, w2, label='ω2')
l3, = ax1.plot(t, w3, label='ω3')
ax1.set_ylim(-ranges, ranges)
ax1.set_ylabel('ω')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Bottom plot: conserved quantities
L_vals = np.zeros(dots)
E_vals = np.zeros(dots)
for i in range(dots):
    L_vals[i], E_vals[i] = phys_constants(w1[i], w2[i], w3[i], I1, I2, I3)

l_L, = ax2.plot(t, L_vals, label='Angular Momentum', color='purple')
l_E, = ax2.plot(t, E_vals, label='Energy', color='orange')
ax2.set_xlabel('time')
ax2.set_ylabel('Conserved Quantities')
ax2.legend()
ax2.grid(True, alpha=0.3)

# Slider axes
ax_I1 = plt.axes([0.1, 0.25, 0.8, 0.03])
ax_I2 = plt.axes([0.1, 0.20, 0.8, 0.03])
ax_I3 = plt.axes([0.1, 0.15, 0.8, 0.03])
ax_w20 = plt.axes([0.1, 0.10, 0.8, 0.03])
ax_w10 = plt.axes([0.1, 0.05, 0.8, 0.03])
ax_w30 = plt.axes([0.1, 0.0, 0.8, 0.03])

# Sliders
s_I1 = Slider(ax_I1, 'I1', 40, 500, valinit=I1)
s_I2 = Slider(ax_I2, 'I2', 40, 500, valinit=I2)
s_I3 = Slider(ax_I3, 'I3', 40, 500, valinit=I3)
s_w20 = Slider(ax_w20, 'w2_0', 0, 20, valinit=w2_0)
s_w10 = Slider(ax_w10, 'w1_0', -1, 1, valinit=w1_0)
s_w30 = Slider(ax_w30, 'w3_0', -1, 1, valinit=w3_0)


def update(val):
    I1 = s_I1.val
    I2 = s_I2.val
    I3 = s_I3.val
    w2_0_new = s_w20.val
    w1_0_new = s_w10.val
    w3_0_new = s_w30.val

    t, w1, w2, w3 = integrate(I1, I2, I3, w1_0_new, w2_0_new, w3_0_new)

    l1.set_ydata(w1)
    l2.set_ydata(w2)
    l3.set_ydata(w3)

    # Update conserved quantities
    L_vals = np.zeros(dots)
    E_vals = np.zeros(dots)
    for i in range(dots):
        L_vals[i], E_vals[i] = phys_constants(w1[i], w2[i], w3[i], I1, I2, I3)

    l_L.set_ydata(L_vals)
    l_E.set_ydata(E_vals)

    # Auto-scale conserved quantities plot
    ax2.relim()
    ax2.autoscale_view()
    fig.canvas.draw_idle()


s_I1.on_changed(update)
s_I2.on_changed(update)
s_I3.on_changed(update)
s_w20.on_changed(update)
s_w10.on_changed(update)
s_w30.on_changed(update)

plt.show()