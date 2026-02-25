import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
import matplotlib

matplotlib.use('TkAgg')

"""
Torsional Rope Unwinding Model

Physics:
- A rope of length L and radius r is twisted n times and released
- The rope acts as a torsional spring with restoring torque: τ = -κ·θ
- Torsional stiffness: κ = (G·J)/L where J = π·r⁴/2 (polar moment)
- Equation of motion: I·θ'' + c·θ' + κ·θ = 0 (damped harmonic oscillator)
- Angular velocity: ω(t) = θ'(t)

For damped oscillation:
ω(t) = ω₀ · exp(-γ·t) · cos(ωd·t + φ)

where:
- ω₀ = initial angular velocity amplitude
- γ = damping coefficient = c/(2I)
- ωd = damped angular frequency = sqrt(κ/I - γ²)
- φ = phase (typically π for starting from rest at maximum displacement)
"""

# Physical constants and default parameters
G_rope = 1e9  # Shear modulus for typical rope (Pa) - can vary widely
rho_rope = 1000  # Density of rope material (kg/m³)

# Initial parameters
L_init = 0.2  # Length (m)
r_init = 0.002  # Radius (m)
n_init = 20  # Number of turns
I_object = 0.001  # Moment of inertia of attached object (kg·m²)
damping_ratio = 0.05  # Damping ratio (ζ = γ/ω₀)


def calculate_parameters(L, r, n, I, zeta):
    """
    Calculate the physical parameters for the torsional system
    """
    # Polar moment of inertia of rope cross-section
    J = np.pi * r ** 4 / 2

    # Torsional stiffness
    kappa = (G_rope * J) / L

    # Natural angular frequency (undamped)
    omega_n = np.sqrt(kappa / I)

    # Damping coefficient
    gamma = zeta * omega_n

    # Damped angular frequency
    omega_d = omega_n * np.sqrt(1 - zeta ** 2)

    # Initial angular displacement (radians)
    theta_0 = 2 * np.pi * n

    # Initial angular velocity amplitude (starting from rest)
    # For underdamped system starting from rest: ω₀ = θ₀·ωd
    omega_0 = theta_0 * omega_d

    # Phase (π because starting from maximum displacement with zero velocity)
    phi = np.pi

    return omega_0, gamma, omega_d, phi, omega_n, kappa


def angular_velocity(t, omega_0, gamma, omega_d, phi):
    """
    Calculate angular velocity at time t for damped torsional oscillation
    """
    return omega_0 * np.exp(-gamma * t) * np.cos(omega_d * t + phi)


def angular_displacement(t, theta_0, gamma, omega_d):
    """
    Calculate angular displacement (for reference)
    """
    return theta_0 * np.exp(-gamma * t) * np.cos(omega_d * t)


# Create time array
t_max = 10.0
t = np.linspace(0, t_max, 2000)

# Initial calculation
omega_0, gamma, omega_d, phi, omega_n, kappa = calculate_parameters(
    L_init, r_init, n_init, I_object, damping_ratio
)
omega = angular_velocity(t, omega_0, gamma, omega_d, phi)

# Create figure and axis
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
plt.subplots_adjust(left=0.1, bottom=0.35, right=0.7)

# Plot angular velocity
line_omega, = ax1.plot(t, omega, 'b-', linewidth=2, label='ω(t)')
ax1.axhline(y=0, color='k', linestyle='--', alpha=0.3)
ax1.set_xlabel('Time (s)', fontsize=12)
ax1.set_ylabel('Angular Velocity (rad/s)', fontsize=12)
ax1.set_title('Torsional Rope Unwinding - Angular Velocity', fontsize=14, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.legend()

# Plot angular displacement
theta_0 = 2 * np.pi * n_init
theta = angular_displacement(t, theta_0, gamma, omega_d)
line_theta, = ax2.plot(t, theta, 'r-', linewidth=2, label='θ(t)')
ax2.axhline(y=0, color='k', linestyle='--', alpha=0.3)
ax2.set_xlabel('Time (s)', fontsize=12)
ax2.set_ylabel('Angular Displacement (rad)', fontsize=12)
ax2.set_title('Angular Displacement', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.legend()

# Create sliders
ax_length = plt.axes([0.15, 0.25, 0.4, 0.02])
ax_radius = plt.axes([0.15, 0.21, 0.4, 0.02])
ax_turns = plt.axes([0.15, 0.17, 0.4, 0.02])
ax_inertia = plt.axes([0.15, 0.13, 0.4, 0.02])
ax_damping = plt.axes([0.15, 0.09, 0.4, 0.02])
ax_time = plt.axes([0.15, 0.05, 0.4, 0.02])

slider_length = Slider(ax_length, 'Length L (m)', 0.1, 3.0, valinit=L_init)
slider_radius = Slider(ax_radius, 'Radius r (mm)', 0.5, 10.0, valinit=r_init * 1000)
slider_turns = Slider(ax_turns, 'Turns n', 1, 50, valinit=n_init, valstep=1)
slider_inertia = Slider(ax_inertia, 'Inertia I (kg·m²)', 0.0001, 0.01, valinit=I_object)
slider_damping = Slider(ax_damping, 'Damping ζ', 0.0, 0.5, valinit=damping_ratio)
slider_time = Slider(ax_time, 'Time range (s)', 1.0, 30.0, valinit=t_max)

# Info text box
info_text = fig.text(0.73, 0.5, '', fontsize=9, family='monospace',
                     verticalalignment='top',
                     bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))


def update_info_text(L, r, n, I, zeta, omega_0, gamma, omega_d, omega_n, kappa):
    """Update the information text display"""
    T = 2 * np.pi / omega_d
    f = omega_d / (2 * np.pi)
    tau = 1 / gamma if gamma > 0 else np.inf
    Q = omega_d / (2 * gamma) if gamma > 0 else np.inf

    text = "SYSTEM PARAMETERS\n"
    text += "=" * 30 + "\n\n"
    text += "Rope Properties:\n"
    text += f"  Length: {L:.3f} m\n"
    text += f"  Radius: {r * 1000:.2f} mm\n"
    text += f"  Turns: {n:.0f}\n"
    text += f"  Initial angle: {2 * np.pi * n:.2f} rad\n"
    text += f"                 ({n * 360:.0f}°)\n\n"
    text += "Object:\n"
    text += f"  Inertia: {I:.6f} kg·m²\n"
    text += f"  Damping ratio: {zeta:.3f}\n\n"
    text += "Calculated Values:\n"
    text += f"  Torsional stiffness κ:\n"
    text += f"    {kappa:.3e} N·m/rad\n"
    text += f"  Natural freq ωₙ:\n"
    text += f"    {omega_n:.3f} rad/s\n"
    text += f"  Damped freq ωd:\n"
    text += f"    {omega_d:.3f} rad/s\n"
    text += f"  Initial amplitude ω₀:\n"
    text += f"    {omega_0:.3f} rad/s\n"
    text += f"  Damping coeff γ:\n"
    text += f"    {gamma:.4f} s⁻¹\n\n"
    text += "Dynamics:\n"
    text += f"  Period: {T:.3f} s\n"
    text += f"  Frequency: {f:.3f} Hz\n"
    text += f"  Decay time τ: {tau:.2f} s\n"
    text += f"  Quality factor Q: {Q:.2f}\n"

    info_text.set_text(text)


# Initial info display
update_info_text(L_init, r_init, n_init, I_object, damping_ratio,
                 omega_0, gamma, omega_d, omega_n, kappa)


def update(val):
    """Update function when sliders change"""
    L = slider_length.val
    r = slider_radius.val / 1000  # Convert mm to m
    n = slider_turns.val
    I = slider_inertia.val
    zeta = slider_damping.val
    t_max_new = slider_time.val

    # Recalculate parameters
    omega_0, gamma, omega_d, phi, omega_n, kappa = calculate_parameters(L, r, n, I, zeta)

    # Update time array if needed
    t_new = np.linspace(0, t_max_new, 2000)

    # Calculate new angular velocity and displacement
    omega_new = angular_velocity(t_new, omega_0, gamma, omega_d, phi)
    theta_0 = 2 * np.pi * n
    theta_new = angular_displacement(t_new, theta_0, gamma, omega_d)

    # Update plots
    line_omega.set_data(t_new, omega_new)
    line_theta.set_data(t_new, theta_new)

    # Update axis limits
    ax1.set_xlim(0, t_max_new)
    ax1.set_ylim(np.min(omega_new) * 1.1, np.max(omega_new) * 1.1)

    ax2.set_xlim(0, t_max_new)
    ax2.set_ylim(np.min(theta_new) * 1.1, np.max(theta_new) * 1.1)

    # Update info text
    update_info_text(L, r, n, I, zeta, omega_0, gamma, omega_d, omega_n, kappa)

    fig.canvas.draw_idle()


# Connect sliders
slider_length.on_changed(update)
slider_radius.on_changed(update)
slider_turns.on_changed(update)
slider_inertia.on_changed(update)
slider_damping.on_changed(update)
slider_time.on_changed(update)

plt.show()