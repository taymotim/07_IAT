import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit, differential_evolution

# Load data
calledFile = 'i3tors_filtered'
imported_file = f'filtered/{calledFile}.csv'
df = pd.read_csv(imported_file)
t = df['Time (s)'].values - df['Time (s)'].values[0]
omega_z = df['Gyroscope z (rad/s)'].values

# Input only experimental setup
L = 0.2
n = 20

# Try multiple models
models = {
    'Damped harmonic': lambda t, A, gamma, omega_d, phi: A * np.exp(-gamma * t) * np.cos(omega_d * t + phi),
    'Damped + offset': lambda t, A, gamma, omega_d, phi, C: A * np.exp(-gamma * t) * np.cos(omega_d * t + phi) + C,
    'Time-varying freq': lambda t, A, gamma, omega_0, alpha, phi: A * np.exp(-gamma * t) * np.cos(
        (omega_0 + alpha * t) * t + phi),
}

results = {}
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for i, (name, model_func) in enumerate(models.items()):
    try:
        # Use global optimization for better initial guess
        if name == 'Damped harmonic':
            bounds = [(0, np.max(np.abs(omega_z)) * 2), (0, 0.5), (1, 10), (-np.pi, np.pi)]
        elif name == 'Damped + offset':
            bounds = [(0, np.max(np.abs(omega_z)) * 2), (0, 0.5), (1, 10), (-np.pi, np.pi), (-0.5, 0.5)]
        elif name == 'Time-varying freq':
            bounds = [(0, np.max(np.abs(omega_z)) * 2), (0, 0.5), (1, 10), (-0.1, 0.1), (-np.pi, np.pi)]

        result = differential_evolution(lambda p: np.sum((omega_z - model_func(t, *p)) ** 2),
                                        bounds, seed=42, maxiter=1000, atol=1e-10, tol=1e-10)
        p0 = result.x

        # Refine with curve_fit
        params, _ = curve_fit(model_func, t, omega_z, p0=p0, maxfev=10000)
        omega_fit = model_func(t, *params)

        # Calculate R² and RMSE
        residuals = omega_z - omega_fit
        ss_res = np.sum(residuals ** 2)
        ss_tot = np.sum((omega_z - np.mean(omega_z)) ** 2)
        r2 = 1 - (ss_res / ss_tot)
        rmse = np.sqrt(np.mean(residuals ** 2))

        results[name] = {'params': params, 'r2': r2, 'rmse': rmse}

        # Plot
        axes[i].plot(t, omega_z, 'b-', label='Measured', linewidth=1.5, alpha=0.7)
        axes[i].plot(t, omega_fit, 'r--', label='Model', linewidth=2)
        axes[i].set_xlabel('Time (s)')
        axes[i].set_ylabel('Angular Velocity (rad/s)')
        axes[i].set_title(f'{name}\nR² = {r2:.6f}, RMSE = {rmse:.4f}')
        axes[i].legend()
        axes[i].grid(True, alpha=0.3)

    except Exception as e:
        axes[i].text(0.5, 0.5, f'Fit failed:\n{str(e)}', ha='center', va='center', transform=axes[i].transAxes)
        print(f"Error in {name}: {e}")

plt.tight_layout()
plt.show()

# Print comparison
print(f"\n{'=' * 60}")
print(f"MODEL COMPARISON (L={L}m, n={n} turns)")
print(f"{'=' * 60}")
for name, res in sorted(results.items(), key=lambda x: x[1]['r2'], reverse=True):
    print(f"{name:20s}: R²={res['r2']:.6f}, RMSE={res['rmse']:.4f}")
    print(f"  Params: {res['params']}")
print(f"{'=' * 60}")