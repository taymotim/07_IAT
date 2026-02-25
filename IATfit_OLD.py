import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from scipy.optimize import differential_evolution
from scipy.integrate import odeint


# Euler's equations for rigid body rotation
def euler_equations(omega, t, I1, I2, I3):
    """
    Euler's equations of motion:
    I1 * dω1/dt = (I2 - I3) * ω2 * ω3
    I2 * dω2/dt = (I3 - I1) * ω3 * ω1
    I3 * dω3/dt = (I1 - I2) * ω1 * ω2
    """
    omega1, omega2, omega3 = omega

    domega1_dt = ((I2 - I3) / I1) * omega2 * omega3
    domega2_dt = ((I3 - I1) / I2) * omega3 * omega1
    domega3_dt = ((I1 - I2) / I3) * omega1 * omega2

    return [domega1_dt, domega2_dt, domega3_dt]


if __name__ == '__main__':
    # Load data
    df = pd.read_csv('filtered/raw_data_filtered.csv')
    t_data = df['Time (s)'].values
    t_data = t_data - t_data[0]
    omega_x_data = df['Gyroscope y (rad/s)'].values
    omega_y_data = df['Gyroscope x (rad/s)'].values
    omega_z_data = df['Gyroscope z (rad/s)'].values * (-1)

    # Moments of inertia
    #1st racket:
    I1 = 9.432e-3
    I2 = 9.212e-2
    I3 = 10.154e-2

    print(f"\nUsing inertias: I1={I1}, I2={I2}, I3={I3}")
    print(f"Initial conditions from data:")
    print(f"  ω1(0) = {omega_x_data[0]:.4f} rad/s")
    print(f"  ω2(0) = {omega_y_data[0]:.4f} rad/s")
    print(f"  ω3(0) = {omega_z_data[0]:.4f} rad/s")

    # Initial conditions from data
    omega0 = [omega_x_data[0], omega_y_data[0], omega_z_data[0]]

    # Generate longer time array for model (to allow shifting)
    t_model_extended = np.linspace(-t_data.max(), 2 * t_data.max(), 3000)

    # Simulate Euler equations
    omega_model = odeint(euler_equations, omega0, t_model_extended, args=(I1, I2, I3))

    # Create figure with subplots
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    plt.subplots_adjust(bottom=0.15)

    # Plot data (fixed)
    axes[0].plot(t_data, omega_x_data, 'b-', label='Measured ω1', linewidth=2)
    line_x_model, = axes[0].plot(t_model_extended, omega_model[:, 0], 'r--', label='Euler model', linewidth=2,
                                 alpha=0.7)
    axes[0].set_ylabel('ω1 (rad/s)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t_data, omega_y_data, 'g-', label='Measured ω2', linewidth=2)
    line_y_model, = axes[1].plot(t_model_extended, omega_model[:, 1], 'r--', label='Euler model', linewidth=2,
                                 alpha=0.7)
    axes[1].set_ylabel('ω2 (rad/s)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(t_data, omega_z_data, 'm-', label='Measured ω3', linewidth=2)
    line_z_model, = axes[2].plot(t_model_extended, omega_model[:, 2], 'r--', label='Euler model', linewidth=2,
                                 alpha=0.7)
    axes[2].set_ylabel('ω3 (rad/s)')
    axes[2].set_xlabel('Time (s)')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    # Set initial x-axis limits
    for ax in axes:
        ax.set_xlim(t_data.min() - 0.5, t_data.max() + 0.5)

    # Create slider
    ax_slider = plt.axes([0.15, 0.05, 0.7, 0.03])
    slider_time = Slider(ax_slider, 'Model Time Shift (s)', -t_data.max(), t_data.max(), valinit=0.0, valstep=0.01)


    # Update function
    def update(val):
        time_shift = slider_time.val

        # Shift only the model time axis
        t_model_shifted = t_model_extended + time_shift

        # Update model lines (data stays fixed)
        line_x_model.set_data(t_model_shifted, omega_model[:, 0])
        line_y_model.set_data(t_model_shifted, omega_model[:, 1])
        line_z_model.set_data(t_model_shifted, omega_model[:, 2])

        fig.canvas.draw_idle()


    slider_time.on_changed(update)

    axes[0].set_title(f'ω1 component - Initial: ω1(0) = {omega_x_data[0]:.4f}')
    axes[1].set_title(f'ω2 component - Initial: ω2(0) = {omega_y_data[0]:.4f}')
    axes[2].set_title(f'ω3 component - Initial: ω3(0) = {omega_z_data[0]:.4f}')

    plt.show()

    # Print summary
    print(f"\n{'=' * 70}")
    print(f"EULER EQUATIONS SIMULATION")
    print(f"{'=' * 70}")
    print(f"Principal moments of inertia:")
    print(f"  I1 = {I1} kg·m²")
    print(f"  I2 = {I2} kg·m²")
    print(f"  I3 = {I3} kg·m²")
    print(f"\nInitial conditions (from data):")
    print(f"  ω1(0) = {omega0[0]:.6f} rad/s")
    print(f"  ω2(0) = {omega0[1]:.6f} rad/s")
    print(f"  ω3(0) = {omega0[2]:.6f} rad/s")
    print(f"{'=' * 70}")

    inertias_sorted = sorted([(I1, 'I1'), (I2, 'I2'), (I3, 'I3')])
    print(f"\nInertia ordering: {inertias_sorted[0][1]} < {inertias_sorted[1][1]} < {inertias_sorted[2][1]}")
    print(f"Intermediate axis: {inertias_sorted[1][1]}")