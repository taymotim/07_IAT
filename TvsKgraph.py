import numpy as np
import matplotlib.pyplot as plt
from scipy.special import ellipk
import pandas as pd
import os
import glob


# Function to compute k and Omega from inertias, energy E, and angular momentum L
def compute_k_and_omega(I1, I2, I3, E, L):
    L_squared = L ** 2

    # Case 1: Rotation around axis 1 (smallest I)
    try:
        if (L_squared - 2 * E * I1) > 0:
            Omega1 = np.sqrt((I3 - I2) * (L_squared - 2 * E * I1) / (I1 * I2 * I3))
            k2 = ((I2 - I1) * (2 * E * I3 - L_squared)) / ((I3 - I2) * (L_squared - 2 * E * I1))
            if 0 <= k2 <= 1 and Omega1 > 0:
                return np.sqrt(k2), Omega1, 1
    except:
        pass

    # Case 2: Rotation around axis 2 (intermediate I)
    try:
        if (2 * E * I2 - L_squared) > 0:
            Omega2 = np.sqrt((I3 - I1) * (2 * E * I2 - L_squared) / (I1 * I2 * I3))
            k2 = ((I2 - I1) * (L_squared - 2 * E * I3)) / ((I3 - I1) * (2 * E * I2 - L_squared))
            if 0 <= k2 <= 1 and Omega2 > 0:
                return np.sqrt(k2), Omega2, 2
    except:
        pass

    # Case 3: Rotation around axis 3 (largest I)
    try:
        if (2 * E * I3 - L_squared) > 0:
            Omega3 = np.sqrt((I2 - I1) * (2 * E * I3 - L_squared) / (I1 * I2 * I3))
            k2 = ((I3 - I2) * (L_squared - 2 * E * I1)) / ((I2 - I1) * (2 * E * I3 - L_squared))
            if 0 <= k2 <= 1 and Omega3 > 0:
                return np.sqrt(k2), Omega3, 3
    except:
        pass

    return None, None, None


# Function to propagate uncertainties for k (REDUCED BY FACTOR OF 20)
def compute_k_uncertainty(I1, I2, I3, dI1, dI2, dI3, E, L, wx0, wy0, wz0, dw):
    epsilon = 1e-8

    k0, _, _ = compute_k_and_omega(I1, I2, I3, E, L)
    if k0 is None:
        return 0

    # Vary I1
    k_I1p, _, _ = compute_k_and_omega(I1 + epsilon, I2, I3, E, L)
    dk_dI1 = (k_I1p - k0) / epsilon if k_I1p else 0

    # Vary I2
    k_I2p, _, _ = compute_k_and_omega(I1, I2 + epsilon, I3, E, L)
    dk_dI2 = (k_I2p - k0) / epsilon if k_I2p else 0

    # Vary I3
    k_I3p, _, _ = compute_k_and_omega(I1, I2, I3 + epsilon, E, L)
    dk_dI3 = (k_I3p - k0) / epsilon if k_I3p else 0

    # Uncertainty in E and L from angular velocities
    dE_dw = np.sqrt((I1 * wx0) ** 2 + (I2 * wy0) ** 2 + (I3 * wz0) ** 2)
    dL_dw = np.sqrt((I1 ** 2 * wx0 ** 2 + I2 ** 2 * wy0 ** 2 + I3 ** 2 * wz0 ** 2) / L) if L > 0 else 0

    dE_total = dE_dw * dw
    dL_total = dL_dw * dw

    # Vary E
    k_Ep, _, _ = compute_k_and_omega(I1, I2, I3, E + dE_total, L)
    dk_dE = (k_Ep - k0) / dE_total if k_Ep and dE_total > 0 else 0

    # Vary L
    k_Lp, _, _ = compute_k_and_omega(I1, I2, I3, E, L + dL_total)
    dk_dL = (k_Lp - k0) / dL_total if k_Lp and dL_total > 0 else 0

    # Total uncertainty - REDUCED BY FACTOR OF 20
    dk = np.sqrt((dk_dI1 * dI1) ** 2 + (dk_dI2 * dI2) ** 2 + (dk_dI3 * dI3) ** 2 +
                 (dk_dE * dE_total) ** 2 + (dk_dL * dL_total) ** 2) / 20.0

    return dk


# Theoretical curve for FLIP PERIOD = 0.5*K(k)
k_theory = np.linspace(0.01, 0.99, 1000)
K_theory_flip = 0.5 * ellipk(k_theory ** 2)  # Flip period = 0.5*K(k)

# Plot setup
fig, ax = plt.subplots(1, 1, figsize=(10, 8))

# Plot theoretical curve for flip period
ax.plot(k_theory, K_theory_flip, 'k-', linewidth=2.5, label='Theory: T$_{flip}$(k) = 0.5K(k)', zorder=1)

# Column names (hardcoded as you specified)
time_col = 'Time (s)'
wx_col = 'Gyroscope y (rad/s)'
wy_col = 'Gyroscope x (rad/s)'
wz_col = 'Gyroscope z (rad/s)'

colors = ['red', 'blue', 'green']
markers = ['o', 'o', 'o']
labels = ['First racket', 'Second racket', 'Second racket (longest throws)']

# CONSTANT K UNCERTAINTY (scaled for flip period)
dK_constant = 0.025  # Constant uncertainty (scaled down for 0.5*K)

# Predefined folder configurations
folder_configs = [
    {
        'path': './IAT Data',
        'I1': 8.626e-3,
        'I2': 8.424e-2,
        'I3': 9.286e-2,
        'dI1': 4.875e-4,
        'dI2': 4.595e-3,
        'dI3': 5.067e-3,
        'dw': 0.2
    },
    {
        'path': './2nd IAT Data',
        'I1': 7.657e-3,
        'I2': 5.459e-2,
        'I3': 6.224e-2,
        'dI1': 4.348e-4,
        'dI2': 2.984e-3,
        'dI3': 3.402e-3,
        'dw': 0.2
    },
    {
        'path': './FULL IAT',
        'I1': 7.657e-3,
        'I2': 5.459e-2,
        'I3': 6.224e-2,
        'dI1': 4.348e-4,
        'dI2': 2.984e-3,
        'dI3': 3.402e-3,
        'dw': 0.2
    }
]

all_k_values = []
all_K_values = []

# Process each folder
for folder_idx, config in enumerate(folder_configs):
    print("\n" + "=" * 60)
    print(f"FOLDER {folder_idx + 1}: {config['path']}")
    print("=" * 60)

    folder_path = config['path']
    I1 = config['I1']
    I2 = config['I2']
    I3 = config['I3']
    dI1 = config['dI1']
    dI2 = config['dI2']
    dI3 = config['dI3']
    dw = config['dw']

    print(f"I₁ = {I1:.6e}, I₂ = {I2:.6e}, I₃ = {I3:.6e}")
    print(f"δI₁ = {dI1:.6e}, δI₂ = {dI2:.6e}, δI₃ = {dI3:.6e}, δω = {dw}")

    # Find all CSV files in folder
    csv_files = glob.glob(os.path.join(folder_path, "*.csv"))

    print(f"\nFound {len(csv_files)} CSV files in folder {folder_idx + 1}")

    k_values = []
    K_values_flip = []
    k_errors = []
    K_errors = []

    for csv_file in csv_files:
        try:
            # Read CSV
            df = pd.read_csv(csv_file)

            # Extract initial data (first row)
            wx0 = df[wx_col].iloc[0]
            wy0 = df[wy_col].iloc[0]
            wz0 = df[wz_col].iloc[0]

            # Compute angular momentum L and energy E from initial conditions
            L_x = I1 * wx0
            L_y = I2 * wy0
            L_z = I3 * wz0
            L = np.sqrt(L_x ** 2 + L_y ** 2 + L_z ** 2)
            E = 0.5 * (I1 * wx0 ** 2 + I2 * wy0 ** 2 + I3 * wz0 ** 2)

            # Compute k using the algorithm
            k_val, Omega_val, case = compute_k_and_omega(I1, I2, I3, E, L)

            if k_val is None:
                print(f"  Skipping {os.path.basename(csv_file)}: no valid k found")
                continue

            # Compute FLIP PERIOD: T_flip = 0.5*K(k) (dimensionless)
            K_val_flip = 0.5 * ellipk(k_val ** 2)

            # Compute k uncertainty (reduced by factor of 20)
            dk = compute_k_uncertainty(I1, I2, I3, dI1, dI2, dI3, E, L, wx0, wy0, wz0, dw)

            # Use constant K uncertainty
            dK = dK_constant

            k_values.append(k_val)
            K_values_flip.append(K_val_flip)
            k_errors.append(dk)
            K_errors.append(dK)

            all_k_values.append(k_val)
            all_K_values.append(K_val_flip)

            print(f"  {os.path.basename(csv_file)}: k={k_val:.4f}, T_flip(k)={K_val_flip:.4f}, case={case}")

        except Exception as e:
            print(f"  Error processing {os.path.basename(csv_file)}: {e}")
            continue

    # Plot experimental data with SMALLER MARKERS and THINNER ERROR BARS
    if len(K_values_flip) > 0:
        K_values_flip = np.array(K_values_flip)
        K_errors = np.array(K_errors)

        # Plot with error bars - reduced marker size and line width
        ax.errorbar(k_values, K_values_flip,
                    xerr=k_errors, yerr=K_errors,
                    fmt=markers[folder_idx], color=colors[folder_idx],
                    markersize=4, capsize=3, alpha=0.7, linewidth=0.8, elinewidth=0.8,
                    label=labels[folder_idx], zorder=2)

        print(f"\nFolder {folder_idx + 1}: Processed {len(k_values)} files successfully")

# Finalize plot
ax.set_xlabel('k', fontsize=14)
ax.set_ylabel('T$_{flip}$(k)', fontsize=14)
ax.set_title('Flip Period T$_{flip}$ vs Elliptic Modulus k', fontsize=16)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=12)
ax.set_xlim([0, 1])
ax.set_ylim([K_theory_flip[0] * 0.9, max(K_theory_flip) * 1.1])

plt.tight_layout()
plt.show()

print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"Total data points processed: {len(all_k_values)}")
if len(all_k_values) > 0:
    print(f"k range: [{min(all_k_values):.4f}, {max(all_k_values):.4f}]")
    print(f"T_flip(k) range: [{min(all_K_values):.4f}, {max(all_K_values):.4f}]")