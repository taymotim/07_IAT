import numpy as np
import matplotlib.pyplot as plt
from scipy.special import ellipk
from scipy.optimize import curve_fit
from matplotlib.widgets import Slider


def calculate_period(I1, I2, I3, omega2_init):
    """
    Calculate the period for rotation around intermediate axis.

    From Euler equations, we derive:
    (da/dt)² = K·a·(a-b₁)·(a-b₂)

    where a = ω₂² and the period is:
    T = 4/√[K(r₃-r₁)] · K(m)

    with m = (r₃-r₂)/(r₃-r₁) and r₁ < r₂ < r₃ are the sorted roots {0, b₁, b₂}
    """

    epsilon = 0.1  # perturbation parameter

    # Initial angular velocities
    omega1_0 = epsilon * omega2_init
    omega2_0 = omega2_init
    omega3_0 = epsilon * omega2_init

    # Conserved quantities
    E = 0.5 * (I1 * omega1_0 ** 2 + I2 * omega2_0 ** 2 + I3 * omega3_0 ** 2)
    L_sq = I1 ** 2 * omega1_0 ** 2 + I2 ** 2 * omega2_0 ** 2 + I3 ** 2 * omega3_0 ** 2

    # From conservation laws, express ω₁² and ω₃² as linear functions of a = ω₂²:
    # ω₁² = A₁ + B₁·a
    # ω₃² = A₃ + B₃·a

    A1 = (2 * E * I3 - L_sq) / (I1 * (I3 - I1))
    B1 = I2 * (I2 - I3) / (I1 * (I3 - I1))

    A3 = (L_sq - 2 * E * I1) / (I3 * (I3 - I1))
    B3 = I2 * (I1 - I2) / (I3 * (I3 - I1))

    # The roots b₁ and b₂ come from when ω₁² = 0 and ω₃² = 0:
    # b₁ = -A₁/B₁ (where ω₁² = 0)
    # b₂ = -A₃/B₃ (where ω₃² = 0)

    if abs(B1) < 1e-12 or abs(B3) < 1e-12:
        return np.nan

    b1 = -A1 / B1
    b2 = -A3 / B3

    # The three roots of a(a-b₁)(a-b₂) are: 0, b₁, b₂
    # Sort them: r₁ < r₂ < r₃
    roots = sorted([0.0, b1, b2])
    r1, r2, r3 = roots

    # Check that roots are real and properly ordered
    if r3 <= r2 or r2 <= r1:
        return np.nan

    # The motion oscillates between r₂ and r₃
    # Check that initial a is in this range (approximately)
    a_init = omega2_0 ** 2
    if a_init < r2 * 0.5 or a_init > r3 * 2.0:
        # Initial condition not in the physical range
        return np.nan

    # Coefficient K from the equation (da/dt)² = K·a·(a-b₁)·(a-b₂)
    K = 4 * (I3 - I1) ** 2 / I2 ** 2

    # Modulus for the elliptic integral
    m = (r3 - r2) / (r3 - r1)

    if m < 0 or m > 1:
        return np.nan

    # Complete elliptic integral of first kind
    K_elliptic = ellipk(m)

    # Period formula: T = 4/√[K(r₃-r₁)] · K(m)
    denominator = np.sqrt(K * (r3 - r1))

    if denominator <= 0:
        return np.nan

    T = 4 * K_elliptic / denominator

    return T


def hyperbola(omega, a, b):
    return a / omega + b


def compute_and_plot(I1, I2, I3):
    """Compute periods and fit hyperbola for given moments of inertia."""
    omega2_values = np.linspace(0.5, 10.0, 500)
    periods_omega = []

    for omega2 in omega2_values:
        T = calculate_period(I1, I2, I3, omega2)
        periods_omega.append(T)

    # Remove NaN values
    periods_array = np.array(periods_omega)
    valid_indices = ~np.isnan(periods_array)
    omega2_valid = omega2_values[valid_indices]
    periods_valid = periods_array[valid_indices]

    if len(periods_valid) == 0:
        return None, None, None, None, None, None

    # Fit hyperbola
    try:
        popt, _ = curve_fit(hyperbola, omega2_valid, periods_valid, maxfev=10000)
        a_fit, b_fit = popt
        periods_fit = hyperbola(omega2_valid, a_fit, b_fit)

        # Calculate R-squared
        residuals = periods_valid - periods_fit
        ss_res = np.sum(residuals ** 2)
        ss_tot = np.sum((periods_valid - np.mean(periods_valid)) ** 2)
        r_squared = 1 - (ss_res / ss_tot)
    except:
        a_fit, b_fit, r_squared = 0, 0, 0
        periods_fit = np.zeros_like(omega2_valid)

    return omega2_valid, periods_valid, periods_fit, a_fit, b_fit, r_squared


# Initial values
I1_init = 1.0
I2_init = 2.0
I3_init = 3.0

# Create the figure and axis
fig, ax = plt.subplots(figsize=(12, 8))
plt.subplots_adjust(left=0.1, bottom=0.3, right=0.9, top=0.92)

# Initial computation
result = compute_and_plot(I1_init, I2_init, I3_init)

if result[0] is not None:
    omega2_valid, periods_valid, periods_fit, a_fit, b_fit, r_squared = result

    # Plot initial data
    line_exact, = ax.plot(omega2_valid, periods_valid, 'b-', linewidth=1.5, label='Elliptic Integral Solution')
    line_fit, = ax.plot(omega2_valid, periods_fit, 'r--', linewidth=2,
                        label=f'Hyperbola Fit: T = {a_fit:.3f}/ω₂ + {b_fit:.3f}')
else:
    # Plot empty lines
    line_exact, = ax.plot([], [], 'b-', linewidth=1.5, label='Elliptic Integral Solution')
    line_fit, = ax.plot([], [], 'r--', linewidth=2, label='Hyperbola Fit')

ax.set_xlabel('ω₂ (Angular Velocity Around Intermediate Axis)', fontsize=14, fontweight='bold')
ax.set_ylabel('Period T', fontsize=14, fontweight='bold')
ax.set_title(
    f'Period vs Angular Velocity for Intermediate Axis Rotation\n(I₁={I1_init:.2f}, I₂={I2_init:.2f}, I₃={I3_init:.2f})',
    fontsize=15, fontweight='bold')
ax.grid(True, alpha=0.3, linestyle='--', linewidth=1)
ax.legend(fontsize=11, loc='best')

# Text box for coefficients
if result[0] is not None:
    textstr = f'Hyperbola: T = a/ω₂ + b\na = {a_fit:.4f}\nb = {b_fit:.4f}\nR² = {r_squared:.6f}'
else:
    textstr = 'No valid data'

props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
text_box = ax.text(0.98, 0.97, textstr, transform=ax.transAxes, fontsize=11,
                   verticalalignment='top', horizontalalignment='right', bbox=props)

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(1.5)
ax.spines['bottom'].set_linewidth(1.5)
ax.tick_params(labelsize=11, width=1.5, length=6)
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)

# Create sliders
ax_I1 = plt.axes([0.15, 0.18, 0.7, 0.03])
ax_I2 = plt.axes([0.15, 0.13, 0.7, 0.03])
ax_I3 = plt.axes([0.15, 0.08, 0.7, 0.03])

slider_I1 = Slider(ax_I1, 'I₁ (smallest)', 0.1, 2.9, valinit=I1_init, valstep=0.05)
slider_I2 = Slider(ax_I2, 'I₂ (intermediate)', 0.2, 4.9, valinit=I2_init, valstep=0.05)
slider_I3 = Slider(ax_I3, 'I₃ (largest)', 0.3, 6.0, valinit=I3_init, valstep=0.05)


def update(val):
    I1 = slider_I1.val
    I2 = slider_I2.val
    I3 = slider_I3.val

    # Enforce I1 < I2 < I3
    if I1 >= I2:
        I1 = I2 - 0.1
        slider_I1.set_val(I1)
    if I2 >= I3:
        I2 = I3 - 0.1
        slider_I2.set_val(I2)
    if I2 <= I1:
        I2 = I1 + 0.1
        slider_I2.set_val(I2)

    # Recompute
    result = compute_and_plot(I1, I2, I3)

    if result[0] is not None:
        omega2_valid, periods_valid, periods_fit, a_fit, b_fit, r_squared = result

        # Update lines
        line_exact.set_data(omega2_valid, periods_valid)
        line_fit.set_data(omega2_valid, periods_fit)

        # Update legend
        line_fit.set_label(f'Hyperbola Fit: T = {a_fit:.3f}/ω₂ + {b_fit:.3f}')
        ax.legend(fontsize=11, loc='best')

        # Update text box
        textstr = f'Hyperbola: T = a/ω₂ + b\na = {a_fit:.4f}\nb = {b_fit:.4f}\nR² = {r_squared:.6f}'
        text_box.set_text(textstr)

        # Update title
        ax.set_title(
            f'Period vs Angular Velocity for Intermediate Axis Rotation\n(I₁={I1:.2f}, I₂={I2:.2f}, I₃={I3:.2f})',
            fontsize=15, fontweight='bold')

        # Rescale axes
        #ax.relim()
        #ax.autoscale_view()
        #ax.set_xlim(omega2_valid[0], omega2_valid[-1])
        #ax.set_ylim(0, np.max(periods_valid) * 1.1)
    else:
        # Clear plot if no valid data
        line_exact.set_data([], [])
        line_fit.set_data([], [])
        text_box.set_text('No valid data for these parameters')

    fig.canvas.draw_idle()


slider_I1.on_changed(update)
slider_I2.on_changed(update)
slider_I3.on_changed(update)

plt.show()

print("\n" + "=" * 70)
print("INTERMEDIATE AXIS THEOREM - EXACT FORMULATION")
print("=" * 70)
print("From Euler equations: (da/dt)² = K·a·(a-b₁)·(a-b₂)")
print("where a = ω₂², and roots are {0, b₁, b₂}")
print("")
print("Period: T = 4/√[K(r₃-r₁)] · K(m)")
print("where m = (r₃-r₂)/(r₃-r₁) and r₁ < r₂ < r₃ are sorted roots")
print("=" * 70)