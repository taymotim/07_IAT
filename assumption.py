import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# Load data
calledFile = 'i3tors_filtered'
imported_file = f'filtered/{calledFile}.csv'
df = pd.read_csv(imported_file)
t = df['Time (s)'].values - df['Time (s)'].values[0]
omega_z = df['Gyroscope z (rad/s)'].values

# Input only experimental setup
L = 0.2
n = 20.0

theta_0 = 2 * np.pi * n

# Damped harmonic model
model = lambda t, A, gamma, omega_d, phi: A * np.exp(-gamma * t) * np.cos(omega_d * t + phi)

# Fit to extract dynamics
params, _ = curve_fit(model, t, omega_z, p0=[np.max(np.abs(omega_z)), 0.1, 2*np.pi, 0])
A, gamma, omega_d, phi = params

# Calculate natural frequency
omega_n = np.sqrt(omega_d**2 + gamma**2)

# For torsional pendulum: ωn² = κ/I where κ = GJ/L
# From initial conditions: θ(0) = θ₀, θ'(0) = 0
# This gives: A ≈ θ₀·ωd (for starting from rest)
# So: I can be estimated if we assume κ from rope properties OR
# We can report I·L/GJ as a dimensionless parameter

# Estimate inertia (assuming typical rope: G≈1e9 Pa, r≈2mm)
G_typical = 1e9  # Pa
r_typical = 0.002  # m
J_typical = np.pi * r_typical**4 / 2
kappa_typical = (G_typical * J_typical) / L
I_estimated = kappa_typical / omega_n**2

# Plot
plt.figure(figsize=(12, 6))
plt.plot(t, omega_z, 'b-', label='Measured ωz', linewidth=1.5)
plt.plot(t, model(t, *params), 'r--', label='Model fit', linewidth=2)
plt.xlabel('Time (s)')
plt.ylabel('Angular Velocity (rad/s)')
plt.title(f'Damped Torsional Oscillation')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print(f"\nExperimental setup: L={L}m, n={n} turns, θ₀={theta_0:.2f} rad")
print(f"\nFitted parameters:")
print(f"  A = {A:.3f} rad/s")
print(f"  γ = {gamma:.4f} s⁻¹ (damping)")
print(f"  ωd = {omega_d:.3f} rad/s (damped freq)")
print(f"  φ = {phi:.3f} rad (phase)")
print(f"\nDerived:")
print(f"  ωn = {omega_n:.3f} rad/s (natural freq)")
print(f"  Period T = {2*np.pi/omega_d:.3f} s")
print(f"  Decay time τ = {1/gamma:.2f} s")
print(f"  Damping ratio ζ = {gamma/omega_n:.4f}")
print(f"\n** ESTIMATED INERTIA (assuming G=1e9 Pa, r=2mm): **")
print(f"  I ≈ {I_estimated:.6f} kg·m²")
print(f"\nNote: For exact I, need rope radius r and shear modulus G")
print(f"      I = (G·π·r⁴)/(2·L·ωn²)")