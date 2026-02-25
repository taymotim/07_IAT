import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import ellipk

# Moments of inertia - CHANGE THESE TO YOUR VALUES
#I1 = 8.626e-3
#I2 = 8.424e-2
#I3 = 9.286e-2

# for the second racket:
I1, I2, I3 = 7.657e-3, 5.459e-2, 6.224e-2



# Folder containing CSV files
folder_path = './FULL IAT'  # Change this to your folder path

# Lists to store results
initial_conditions = []
periods = []
filenames = []
rotation_axes = []


def calculate_period_case1(w1, w2, w3, I1, I2, I3):
    """Rotation around axis 1 (smallest I)"""
    E = 0.5 * (I1 * w1 ** 2 + I2 * w2 ** 2 + I3 * w3 ** 2)
    L_squared = (I1 * w1) ** 2 + (I2 * w2) ** 2 + (I3 * w3) ** 2

    try:
        if (L_squared - 2 * E * I1) <= 0:
            return None
        Omega = np.sqrt((I3 - I2) * (L_squared - 2 * E * I1) / (I1 * I2 * I3))
        k2 = ((I2 - I1) * (2 * E * I3 - L_squared)) / ((I3 - I2) * (L_squared - 2 * E * I1))
        if 0 <= k2 <= 1 and Omega > 0:
            return 4 / Omega * ellipk(k2)
    except:
        pass
    return None


def calculate_period_case2(w1, w2, w3, I1, I2, I3):
    """Rotation around axis 2 (intermediate I)"""
    E = 0.5 * (I1 * w1 ** 2 + I2 * w2 ** 2 + I3 * w3 ** 2)
    L_squared = (I1 * w1) ** 2 + (I2 * w2) ** 2 + (I3 * w3) ** 2

    try:
        if (2 * E * I2 - L_squared) <= 0:
            return None
        Omega = np.sqrt((I3 - I1) * (2 * E * I2 - L_squared) / (I1 * I2 * I3))
        k2 = ((I2 - I1) * (L_squared - 2 * E * I3)) / ((I3 - I1) * (2 * E * I2 - L_squared))
        if 0 <= k2 <= 1 and Omega > 0:
            return 4 / Omega * ellipk(k2)
    except:
        pass
    return None


def calculate_period_case3(w1, w2, w3, I1, I2, I3):
    """Rotation around axis 3 (largest I)"""
    E = 0.5 * (I1 * w1 ** 2 + I2 * w2 ** 2 + I3 * w3 ** 2)
    L_squared = (I1 * w1) ** 2 + (I2 * w2) ** 2 + (I3 * w3) ** 2

    try:
        if (2 * E * I3 - L_squared) <= 0:
            return None
        Omega = np.sqrt((I2 - I1) * (2 * E * I3 - L_squared) / (I1 * I2 * I3))
        k2 = ((I3 - I2) * (L_squared - 2 * E * I1)) / ((I2 - I1) * (2 * E * I3 - L_squared))
        if 0 <= k2 <= 1 and Omega > 0:
            return 4 / Omega * ellipk(k2)
    except:
        pass
    return None


def calculate_period_smart(w1, w2, w3, I1, I2, I3):
    """Try all cases and return the valid one, prioritizing by dominant rotation"""

    # Try all three cases
    T1 = calculate_period_case1(w1, w2, w3, I1, I2, I3)
    T2 = calculate_period_case2(w1, w2, w3, I1, I2, I3)
    T3 = calculate_period_case3(w1, w2, w3, I1, I2, I3)

    # Determine which axis is dominant based on angular momentum components
    L1 = abs(I1 * w1)
    L2 = abs(I2 * w2)
    L3 = abs(I3 * w3)

    # Return period based on dominant axis, if valid
    if L1 >= L2 and L1 >= L3 and T1 is not None:
        return T1, 1
    elif L3 >= L1 and L3 >= L2 and T3 is not None:
        return T3, 3
    elif T2 is not None:
        return T2, 2

    # Fallback: return first valid period
    if T1 is not None:
        return T1, 1
    elif T2 is not None:
        return T2, 2
    elif T3 is not None:
        return T3, 3

    return None, None


# Process each CSV file
for filename in os.listdir(folder_path):
    if filename.endswith('.csv'):
        filepath = os.path.join(folder_path, filename)

        # Read the CSV file
        df = pd.read_csv(filepath)

        # Get initial values
        w1_init = np.float64(df['Gyroscope y (rad/s)'].iloc[0])
        w2_init = np.float64(df['Gyroscope x (rad/s)'].iloc[0])
        w3_init = np.float64(df['Gyroscope z (rad/s)'].iloc[0] * (-1))

        # Calculate period
        period, axis = calculate_period_smart(w1_init, w2_init, w3_init, I1, I2, I3)

        if period is not None:
            initial_conditions.append((w1_init, w2_init, w3_init))
            periods.append(period)
            filenames.append(filename)
            rotation_axes.append(axis)

            print(f"{filename}: w1={w1_init:.3f}, w2={w2_init:.3f}, w3={w3_init:.3f}, Period={period:.3f}, Axis={axis}")
        else:
            print(f"{filename}: No valid period calculated")

# Create three separate visualizations with theoretical curves
if periods:
    # Calculate average omega values
    w1_vals = np.array([ic[0] for ic in initial_conditions])
    w2_vals = np.array([ic[1] for ic in initial_conditions])
    w3_vals = np.array([ic[2] for ic in initial_conditions])

    w1_avg = np.mean(w1_vals)
    w2_avg = np.mean(w2_vals)
    w3_avg = np.mean(w3_vals)

    # Find the most common rotation axis
    most_common_axis = max(set(rotation_axes), key=rotation_axes.count)

    print(f"\nAverage values: w1={w1_avg:.3f}, w2={w2_avg:.3f}, w3={w3_avg:.3f}")
    print(f"Most common rotation axis: {most_common_axis}")
    print(
        f"Axis distribution: Axis1={rotation_axes.count(1)}, Axis2={rotation_axes.count(2)}, Axis3={rotation_axes.count(3)}")

    # Select the appropriate period calculation function based on most common axis
    if most_common_axis == 1:
        calc_func = calculate_period_case1
    elif most_common_axis == 2:
        calc_func = calculate_period_case2
    else:
        calc_func = calculate_period_case3

    # Uncertainty in omega measurements
    omega_uncertainty = 0.1  # rad/s

    # Plot 1: Period vs w1
    plt.figure(figsize=(10, 6))
    plt.errorbar(w1_vals, periods, xerr=omega_uncertainty, fmt='o',
                 color='blue', alpha=0.6, markersize=8, capsize=4,
                 label='Experimental data')

    # Theoretical curve: vary w1, keep w2=w2_avg, w3=w3_avg
    w1_theory = np.linspace(min(w1_vals) - omega_uncertainty,
                            max(w1_vals) + omega_uncertainty, 200)
    periods_theory = []
    for w1_t in w1_theory:
        p = calc_func(w1_t, w2_avg, w3_avg, I1, I2, I3)
        periods_theory.append(p if p is not None else np.nan)

    plt.plot(w1_theory, periods_theory, 'r-', linewidth=2, label='Theoretical curve')

    plt.xlabel('Initial ω₁ (rad/s)', fontsize=12)
    plt.ylabel('Period T (s)', fontsize=12)
    plt.title('Period vs Initial ω₁', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.show()

    # Plot 2: Period vs w2
    plt.figure(figsize=(10, 6))
    plt.errorbar(w2_vals, periods, xerr=omega_uncertainty, fmt='o',
                 color='red', alpha=0.6, markersize=8, capsize=4,
                 label='Experimental data')

    # Theoretical curve: vary w2, keep w1=w1_avg, w3=w3_avg
    w2_theory = np.linspace(min(w2_vals) - omega_uncertainty,
                            max(w2_vals) + omega_uncertainty, 200)
    periods_theory = []
    for w2_t in w2_theory:
        p = calc_func(w1_avg, w2_t, w3_avg, I1, I2, I3)
        periods_theory.append(p if p is not None else np.nan)

    plt.plot(w2_theory, periods_theory, 'b-', linewidth=2, label='Theoretical curve')

    plt.xlabel('Initial ω₂ (rad/s)', fontsize=12)
    plt.ylabel('Period T (s)', fontsize=12)
    plt.title('Period vs Initial ω₂', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.show()

    # Plot 3: Period vs w3
    plt.figure(figsize=(10, 6))
    plt.errorbar(w3_vals, periods, xerr=omega_uncertainty, fmt='o',
                 color='green', alpha=0.6, markersize=8, capsize=4,
                 label='Experimental data')

    # Theoretical curve: vary w3, keep w1=w1_avg, w2=w2_avg
    w3_theory = np.linspace(min(w3_vals) - omega_uncertainty,
                            max(w3_vals) + omega_uncertainty, 200)
    periods_theory = []
    for w3_t in w3_theory:
        p = calc_func(w1_avg, w2_avg, w3_t, I1, I2, I3)
        periods_theory.append(p if p is not None else np.nan)

    plt.plot(w3_theory, periods_theory, 'r-', linewidth=2, label='Theoretical curve')

    plt.xlabel('Initial ω₃ (rad/s)', fontsize=12)
    plt.ylabel('Period T (s)', fontsize=12)
    plt.title('Period vs Initial ω₃', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.show()

    print(f"\nProcessed {len(periods)} files successfully.")
    print(f"Period range: [{min(periods):.3f}, {max(periods):.3f}]")
else:
    print("No valid periods calculated. Check your CSV files and I1, I2, I3 parameters.")