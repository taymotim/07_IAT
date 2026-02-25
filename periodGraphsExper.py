import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import ellipk

# Moments of inertia - CHANGE THESE TO YOUR VALUES
#I1 = 8.626e-3
#I2 = 8.424e-2
#I3 = 9.286e-2

I = [7.657e-3, 5.459e-2, 6.224e-2]
I1 = 7.657e-3
I2 = 5.459e-2
I3 = 6.224e-2

# Uncertainty in angular velocity (rad/s)
OMEGA_UNCERTAINTY = 0.2

# Folder containing CSV files
folder_path = './FULL IAT'  # Change this to your folder path

# Lists to store results
initial_conditions = []
periods = []
filenames = []
rotation_types = []


def calculate_period_all_cases(w1, w2, w3, I1, I2, I3):
    """Calculate period for all three rotation regimes"""

    # Calculate energy E and angular momentum L
    E = 0.5 * (I1 * w1 ** 2 + I2 * w2 ** 2 + I3 * w3 ** 2)
    L_squared = (I1 * w1) ** 2 + (I2 * w2) ** 2 + (I3 * w3) ** 2

    # Determine which axis has dominant rotation
    # by checking which regime gives valid k2

    periods = []
    types = []

    # Case 1: Rotation around axis 1 (smallest I)
    try:
        if (L_squared - 2 * E * I1) > 0:
            Omega1 = np.sqrt((I3 - I2) * (L_squared - 2 * E * I1) / (I1 * I2 * I3))
            k2_1 = ((I2 - I1) * (2 * E * I3 - L_squared)) / ((I3 - I2) * (L_squared - 2 * E * I1))
            if 0 <= k2_1 <= 1 and Omega1 > 0:
                T1 = 4 / Omega1 * ellipk(k2_1)
                periods.append(T1)
                types.append(f"axis1(k2={k2_1:.3f})")
    except:
        pass

    # Case 2: Rotation around axis 2 (intermediate I)
    try:
        if (2 * E * I2 - L_squared) > 0:
            Omega2 = np.sqrt((I3 - I1) * (2 * E * I2 - L_squared) / (I1 * I2 * I3))
            k2_2 = ((I2 - I1) * (L_squared - 2 * E * I3)) / ((I3 - I1) * (2 * E * I2 - L_squared))
            if 0 <= k2_2 <= 1 and Omega2 > 0:
                T2 = 4 / Omega2 * ellipk(k2_2)
                periods.append(T2)
                types.append(f"axis2(k2={k2_2:.3f})")
    except:
        pass

    # Case 3: Rotation around axis 3 (largest I)
    try:
        if (2 * E * I3 - L_squared) > 0:
            Omega3 = np.sqrt((I2 - I1) * (2 * E * I3 - L_squared) / (I1 * I2 * I3))
            k2_3 = ((I3 - I2) * (L_squared - 2 * E * I1)) / ((I2 - I1) * (2 * E * I3 - L_squared))
            if 0 <= k2_3 <= 1 and Omega3 > 0:
                T3 = 4 / Omega3 * ellipk(k2_3)
                periods.append(T3)
                types.append(f"axis3(k2={k2_3:.3f})")
    except:
        pass

    if len(periods) > 0:
        # Return the first valid period found
        return periods[0], types[0]
    else:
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

        # Calculate period for all cases
        period, rotation_type = calculate_period_all_cases(w1_init, w2_init, w3_init, I1, I2, I3)

        if period is not None:
            initial_conditions.append((w1_init, w2_init, w3_init))
            periods.append(period)
            filenames.append(filename)
            rotation_types.append(rotation_type)

            print(f"{filename}: w1={w1_init:.3f}, w2={w2_init:.3f}, w3={w3_init:.3f}, "
                  f"Period={period:.3f}, Type={rotation_type}")
        else:
            print(f"{filename}: No valid period found for any rotation case")

# Create visualizations
if periods:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Plot 1: Period vs w1 with error bars on omega
    ax1 = axes[0, 0]
    w1_vals = [ic[0] for ic in initial_conditions]
    ax1.errorbar(w1_vals, periods, xerr=OMEGA_UNCERTAINTY, fmt='o',
                 color='blue', alpha=0.6, capsize=3, capthick=1, elinewidth=1, markersize=6)
    ax1.set_xlabel('Initial ω₁ (rad/s)')
    ax1.set_ylabel('Period T (s)')
    ax1.set_title(f'Period vs Initial ω₁ (±{OMEGA_UNCERTAINTY} rad/s)')
    ax1.grid(True, alpha=0.3)

    # Plot 2: Period vs w2 with error bars on omega
    ax2 = axes[0, 1]
    w2_vals = [ic[1] for ic in initial_conditions]
    ax2.errorbar(w2_vals, periods, xerr=OMEGA_UNCERTAINTY, fmt='o',
                 color='red', alpha=0.6, capsize=3, capthick=1, elinewidth=1, markersize=6)
    ax2.set_xlabel('Initial ω₂ (rad/s)')
    ax2.set_ylabel('Period T (s)')
    ax2.set_title(f'Period vs Initial ω₂ (±{OMEGA_UNCERTAINTY} rad/s)')
    ax2.grid(True, alpha=0.3)

    # Plot 3: Period vs w3 with error bars on omega
    ax3 = axes[1, 0]
    w3_vals = [ic[2] for ic in initial_conditions]
    ax3.errorbar(w3_vals, periods, xerr=OMEGA_UNCERTAINTY, fmt='o',
                 color='green', alpha=0.6, capsize=3, capthick=1, elinewidth=1, markersize=6)
    ax3.set_xlabel('Initial ω₃ (rad/s)')
    ax3.set_ylabel('Period T (s)')
    ax3.set_title(f'Period vs Initial ω₃ ({OMEGA_UNCERTAINTY} rad/s)')
    ax3.grid(True, alpha=0.3)

    # Plot 4: Period vs file index (no error bars)
    ax4 = axes[1, 1]
    ax4.plot(range(len(periods)), periods, 'o-', markersize=6)
    ax4.set_xlabel('File Index')
    ax4.set_ylabel('Period T (s)')
    ax4.set_title('Period for Each CSV File')
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    #plt.savefig('period_analysis_with_omega_uncertainty.png', dpi=300, bbox_inches='tight')
    plt.show()

    print(f"\nProcessed {len(periods)} files successfully.")
    print(f"Period range: [{min(periods):.3f}, {max(periods):.3f}]")
    print(f"Angular velocity uncertainty: ±{OMEGA_UNCERTAINTY} rad/s")
    print(f"Rotation types: {set(rotation_types)}")
else:
    print("No valid periods calculated. Check your CSV files and I1, I2, I3 parameters.")