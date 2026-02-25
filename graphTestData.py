import pandas as pd
import matplotlib
from pandas.io.formats.xml import LxmlXMLFormatter
import scipy.linalg

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import numpy as np

# Read the CSV file
calledFile = 'Raw2ndRacket_filtered_036'
imported_file = f'2nd IAT Data/{calledFile}.csv'
df = pd.read_csv(imported_file)

"""
I1 corresponds to omega y on the graph
I2 corresponds to omega x on the graph
I3 corresponds to omega z on the graph
"""
# inertias
I1 = 8.626e-3
I2 = 8.424e-2
I3 = 9.286e-2

# Error magnitude (±0.1 rad/s)
error_magnitude = 0.2

# Create the plot
plt.figure(figsize=(10, 6))

# Sample every N points to avoid cluttering with error bars
sample_interval = 1

# Get sampled data
time_sampled = df['Time (s)'][::sample_interval]
omega_x_sampled = df['Gyroscope y (rad/s)'][::sample_interval] * (-1)
omega_y_sampled = df['Gyroscope x (rad/s)'][::sample_interval]
omega_z_sampled = df['Gyroscope z (rad/s)'][::sample_interval] * (-1)

# Angular momentum
dt = np.mean(np.diff(df['Time (s)']))

# rotation matrix
R = np.eye(3)

L_body_mag = []

for i in range(len(df)):
    wx = df['Gyroscope y (rad/s)'].iloc[i]
    wy = df['Gyroscope x (rad/s)'].iloc[i]
    wz = df['Gyroscope z (rad/s)'].iloc[i] * (-1)

    omega = np.array([wx, wy, wz])

    # skew matrix
    Omega = np.array([
        [0, -wz, wy],
        [wz, 0, -wx],
        [-wy, wx, 0]
    ])

    # integrate orientation
    R = R @ scipy.linalg.expm(Omega * dt)

    # body-frame omega
    omega_body = R.T @ omega

    # angular momentum in body frame
    L_body = np.array([
        I2 * omega_body[0],
        I1 * omega_body[1],
        I3 * omega_body[2]
    ])

    L_body_mag.append(np.linalg.norm(L_body))

"""
omega_x = df['Gyroscope y (rad/s)']
omega_y = df['Gyroscope x (rad/s)']
omega_z = df['Gyroscope z (rad/s)'] * (-1)
omega_sq = omega_x ** 2 + omega_y ** 2 + omega_z ** 2

plt.figure(figsize=(10, 5))
#plt.plot(df['Time (s)'], L_body_mag, linewidth=1.5)
#plt.plot(df['Time (s)'], omega_sq, label='|ω|²', linewidth=1.2, alpha=0.8)

#plt.xlabel('Time (s)')
#plt.ylabel('|L| (kg·m²/s)')
#plt.title('Angular Momentum Magnitude vs Angular velocity over time')
#plt.legend()
#plt.grid(alpha=0.3)

#plt.tight_layout()
#plt.show() # uncomment it to get the angular momentum too
"""



# Plot with error bars (sampled points)
plt.errorbar(time_sampled, omega_x_sampled,
             yerr=error_magnitude, fmt='o', markersize=3,
             label='ωx', color='blue', alpha=0.7,
             capsize=2, capthick=0.5, elinewidth=0.5)

plt.errorbar(time_sampled, omega_y_sampled,
             yerr=error_magnitude, fmt='o', markersize=3,
             label='ωy', color='red', alpha=0.7,
             capsize=2, capthick=0.5, elinewidth=0.5)

plt.errorbar(time_sampled, omega_z_sampled,
             yerr=error_magnitude, fmt='o', markersize=3,
             label='ωz', color='green', alpha=0.7,
             capsize=2, capthick=0.5, elinewidth=0.5)

# Overlay continuous lines (all data points, no error bars)
plt.plot(df['Time (s)'], df['Gyroscope y (rad/s)'] * (-1),
         color='blue', linewidth=1, alpha=0.3)
plt.plot(df['Time (s)'], df['Gyroscope x (rad/s)'],
         color='red', linewidth=1, alpha=0.3)
plt.plot(df['Time (s)'], df['Gyroscope z (rad/s)'] * (-1),
         color='green', linewidth=1, alpha=0.3)

# Add labels and title
plt.xlabel('Time (s)', fontsize=12)
plt.ylabel('Angular Velocity (rad/s)', fontsize=12)
plt.title('Angular Velocities Over Time (±0.2 rad/s uncertainty)',
          fontsize=14, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)

# Show the plot
plt.tight_layout()
plt.show()

# Print some statistics
print(f"\nData Statistics:")
print(f"Time range: {df['Time (s)'].min():.2f} - {df['Time (s)'].max():.2f} s")
print(f"ωx range: {df['Gyroscope y (rad/s)'].min():.3f} - {df['Gyroscope y (rad/s)'].max():.3f} rad/s")
print(f"ωy range: {df['Gyroscope x (rad/s)'].min():.3f} - {df['Gyroscope x (rad/s)'].max():.3f} rad/s")
print(f"ωz range: {df['Gyroscope z (rad/s)'].min():.3f} - {df['Gyroscope z (rad/s)'].max():.3f} rad/s")
print(f"Uncertainty: ±{error_magnitude} rad/s on all measurements")