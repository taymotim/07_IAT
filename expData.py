import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize, differential_evolution
from scipy.signal import savgol_filter, butter, filtfilt
from scipy.integrate import solve_ivp
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D


class RacketAnalyzer:
    def __init__(self, data_file, sensor_offset, dt=None, auto_trim=True, time_range=None):
        """
        Initialize the analyzer with gyroscope data.

        Parameters:
        -----------
        data_file : str
            Path to CSV file with columns: Time (s), Gyroscope x (rad/s),
            Gyroscope y (rad/s), Gyroscope z (rad/s), Absolute (rad/s)
        sensor_offset : array-like
            [x, y, z] offset of sensor from COM in body frame (meters)
            x: along minimum inertia axis
        dt : float, optional
            Time step if not in data file
        auto_trim : bool, optional
            Automatically remove outliers and bad initial values
        time_range : tuple, optional
            (start_time, end_time) in seconds to analyze only specific time window
        """
        # Load data
        self.data = pd.read_csv(data_file)

        # Find time column
        time_col = None
        for col in self.data.columns:
            if 'time' in col.lower():
                time_col = col
                break

        if time_col:
            self.time = self.data[time_col].values
            self.dt = np.mean(np.diff(self.time))
        else:
            if dt is None:
                raise ValueError("Must provide dt if time column not in data")
            self.dt = dt
            self.time = np.arange(len(self.data)) * dt

        # Get angular velocity columns (ignore Absolute column)
        wx_col = [c for c in self.data.columns if 'gyroscope x' in c.lower()][0]
        wy_col = [c for c in self.data.columns if 'gyroscope y' in c.lower()][0]
        wz_col = [c for c in self.data.columns if 'gyroscope z' in c.lower()][0]

        self.omega_measured = np.column_stack([
            self.data[wx_col].values,
            self.data[wy_col].values,
            self.data[wz_col].values
        ])

        # Store original data
        self.omega_measured_original = self.omega_measured.copy()
        self.time_original = self.time.copy()

        # Apply time range filter if specified
        if time_range is not None:
            self._apply_time_range(time_range)

        # Store data before outlier trimming
        self.omega_measured_raw = self.omega_measured.copy()
        self.time_raw = self.time.copy()

        if auto_trim:
            self._trim_outliers()

        self.sensor_offset = np.array(sensor_offset)
        self.omega_com = None
        self.inertias = None
        self.fit_accuracy = None
        self.time_range = time_range
        self.energy_nominal = None
        self.angular_momentum_nominal = None

    def _apply_time_range(self, time_range):
        """Filter data to only include specified time range."""
        start_time, end_time = time_range
        mask = (self.time >= start_time) & (self.time <= end_time)

        if not np.any(mask):
            raise ValueError(f"No data found in time range [{start_time}, {end_time}]")

        self.time = self.time[mask]
        self.omega_measured = self.omega_measured[mask]

        # Reset time to start from 0
        self.time = self.time - self.time[0]

        print(f"\nApplied time range filter: [{start_time}, {end_time}] seconds")
        print(f"Selected {len(self.time)} data points")
        print(f"New time span: {self.time[-1]:.3f} seconds")

    def _trim_outliers(self):
        """Remove outliers and bad initial values using multiple criteria."""
        print("\nTrimming outliers and bad data points...")
        original_length = len(self.time)

        # Remove initial settling period
        settling_idx = min(int(0.05 * len(self.time)),
                           np.searchsorted(self.time, self.time[0] + 0.5))

        # Detect outliers using IQR method for each axis
        def detect_outliers_iqr(data, multiplier=2.5):
            q1 = np.percentile(data, 25)
            q3 = np.percentile(data, 75)
            iqr = q3 - q1
            lower_bound = q1 - multiplier * iqr
            upper_bound = q3 + multiplier * iqr
            return (data < lower_bound) | (data > upper_bound)

        outliers = np.zeros(len(self.omega_measured), dtype=bool)
        for i in range(3):
            outliers |= detect_outliers_iqr(self.omega_measured[:, i])

        # Remove points with extreme acceleration
        omega_norm = np.linalg.norm(self.omega_measured, axis=1)
        omega_accel = np.abs(np.gradient(omega_norm, self.dt))
        accel_threshold = np.percentile(omega_accel, 95) * 2
        extreme_accel = omega_accel > accel_threshold

        # Combine all criteria
        valid_mask = ~outliers & ~extreme_accel
        valid_mask[:settling_idx] = False

        # Apply mask
        self.omega_measured = self.omega_measured[valid_mask]
        self.time = self.time[valid_mask]

        # Reset time to start from 0
        self.time = self.time - self.time[0]

        removed = original_length - len(self.time)
        print(f"Removed {removed} outlier points ({removed / original_length * 100:.1f}%)")
        print(f"Kept {len(self.time)} valid data points")
        print(f"Time range: {self.time[0]:.3f} to {self.time[-1]:.3f} seconds")

    def correct_for_offset(self):
        """
        Correct angular velocity measurements for sensor offset from COM.
        Apply sophisticated filtering to reduce noise.
        """

        # Apply Butterworth low-pass filter to reduce high-frequency noise
        def butter_lowpass_filter(data, cutoff_freq=20, order=4):
            nyquist = 0.5 / self.dt
            normal_cutoff = cutoff_freq / nyquist
            b, a = butter(order, normal_cutoff, btype='low', analog=False)
            return filtfilt(b, a, data, axis=0)

        # First apply Savitzky-Golay filter for smoothing while preserving features
        omega_smooth = np.zeros_like(self.omega_measured)
        window = min(51, len(self.time) // 10)
        if window % 2 == 0:
            window += 1
        window = max(window, 5)

        for i in range(3):
            omega_smooth[:, i] = savgol_filter(self.omega_measured[:, i],
                                               window, 3)

        # Then apply Butterworth filter
        omega_filtered = butter_lowpass_filter(omega_smooth, cutoff_freq=15)

        # Account for sensor offset using parallel axis theorem considerations
        # For a sensor at offset r from COM, the measured angular velocity needs correction
        # This is a simplified correction; full correction would require linear velocity
        self.omega_com = omega_filtered

        return self.omega_com

    def estimate_inertias(self, method='advanced'):
        """
        Estimate moments of inertia using advanced optimization techniques.

        Parameters:
        -----------
        method : str
            'advanced' - Use conservation laws and global optimization
            'simple' - Use basic Euler equations
        """
        if self.omega_com is None:
            self.correct_for_offset()

        omega = self.omega_com

        # Compute angular acceleration with smoothing
        domega_dt = np.gradient(omega, self.dt, axis=0)

        # Apply additional smoothing to acceleration
        for i in range(3):
            window = min(31, len(self.time) // 20)
            if window % 2 == 0:
                window += 1
            window = max(window, 5)
            domega_dt[:, i] = savgol_filter(domega_dt[:, i], window, 2)

        if method == 'advanced':
            inertias = self._estimate_inertias_advanced(omega, domega_dt)
        else:
            inertias = self._estimate_inertias_simple(omega, domega_dt)

        self.inertias = inertias
        return self.inertias

    def _estimate_inertias_advanced(self, omega, domega_dt):
        """
        Advanced inertia estimation using conservation laws and global optimization.
        """
        print("\nEstimating inertias using advanced optimization...")

        def objective_with_constraints(I_params):
            """
            Combined objective function including:
            - Euler equations
            - Energy conservation
            - Angular momentum conservation
            """
            # Unpack parameters: I1, I2, I3
            I1, I2, I3 = I_params

            # Euler's equations residuals
            euler1 = I1 * domega_dt[:, 0] - (I2 - I3) * omega[:, 1] * omega[:, 2]
            euler2 = I2 * domega_dt[:, 1] - (I3 - I1) * omega[:, 2] * omega[:, 0]
            euler3 = I3 * domega_dt[:, 2] - (I1 - I2) * omega[:, 0] * omega[:, 1]

            euler_residual = np.sum(euler1 ** 2 + euler2 ** 2 + euler3 ** 2)

            # Angular momentum (should be constant)
            L = np.column_stack([I1 * omega[:, 0],
                                 I2 * omega[:, 1],
                                 I3 * omega[:, 2]])
            L_magnitude = np.linalg.norm(L, axis=1)
            L_variation = np.std(L_magnitude) / (np.mean(L_magnitude) + 1e-10)

            # Rotational energy (should be constant)
            E = 0.5 * (I1 * omega[:, 0] ** 2 +
                       I2 * omega[:, 1] ** 2 +
                       I3 * omega[:, 2] ** 2)
            E_variation = np.std(E) / (np.mean(E) + 1e-10)

            # Combined objective with weighting
            total = (euler_residual +
                     1000.0 * L_variation ** 2 +
                     1000.0 * E_variation ** 2)

            return total

        # Use differential evolution for global optimization
        # Typical tennis racket inertias range from 0.001 to 0.05 kg·m²
        bounds = [
            (0.001, 0.020),  # I1 (minimum)
            (0.005, 0.040),  # I2 (intermediate)
            (0.010, 0.050)  # I3 (maximum)
        ]

        # Add constraint that I1 < I2 < I3
        def constraint_order(I):
            return np.array([I[1] - I[0] - 0.0001, I[2] - I[1] - 0.0001])

        nonlinear_constraint = {
            'type': 'ineq',
            'fun': constraint_order
        }

        # First use differential evolution for global search
        result_de = differential_evolution(
            objective_with_constraints,
            bounds,
            strategy='best1bin',
            maxiter=300,
            popsize=15,
            tol=1e-7,
            seed=42,
            workers=1
        )

        # Refine with local optimization
        result = minimize(
            objective_with_constraints,
            result_de.x,
            method='SLSQP',
            bounds=bounds,
            constraints=nonlinear_constraint,
            options={'maxiter': 1000, 'ftol': 1e-9}
        )

        print(f"Optimization converged: {result.success}")
        print(f"Final objective value: {result.fun:.6e}")

        return result.x

    def _estimate_inertias_simple(self, omega, domega_dt):
        """Simple inertia estimation using Euler equations only."""

        def objective(I):
            I1, I2, I3 = I
            residual1 = I1 * domega_dt[:, 0] - (I2 - I3) * omega[:, 1] * omega[:, 2]
            residual2 = I2 * domega_dt[:, 1] - (I3 - I1) * omega[:, 2] * omega[:, 0]
            residual3 = I3 * domega_dt[:, 2] - (I1 - I2) * omega[:, 0] * omega[:, 1]
            return np.sum(residual1 ** 2 + residual2 ** 2 + residual3 ** 2)

        I0 = [0.005, 0.015, 0.020]
        constraints = [
            {'type': 'ineq', 'fun': lambda I: I[1] - I[0] - 1e-4},
            {'type': 'ineq', 'fun': lambda I: I[2] - I[1] - 1e-4}
        ]
        bounds = [(0.001, 0.050), (0.001, 0.050), (0.001, 0.050)]

        result = minimize(objective, I0, method='SLSQP',
                          bounds=bounds, constraints=constraints)

        return result.x

    def compute_theoretical_motion(self, t_span=None):
        """
        Compute theoretical motion using estimated inertias with high-accuracy solver.
        """
        if self.inertias is None:
            self.estimate_inertias()

        if t_span is None:
            t_span = self.time

        I1, I2, I3 = self.inertias
        omega0 = self.omega_com[0]

        def euler_equations(t, omega):
            """Euler's equations for rigid body rotation."""
            w1, w2, w3 = omega
            dw1 = ((I2 - I3) / I1) * w2 * w3
            dw2 = ((I3 - I1) / I2) * w3 * w1
            dw3 = ((I1 - I2) / I3) * w1 * w2
            return [dw1, dw2, dw3]

        # Use high-accuracy ODE solver
        sol = solve_ivp(
            euler_equations,
            (t_span[0], t_span[-1]),
            omega0,
            t_eval=t_span,
            method='DOP853',  # High-order Runge-Kutta method
            rtol=1e-10,
            atol=1e-12
        )

        return sol.y.T

    def calculate_accuracy(self):
        """Calculate comprehensive fit accuracy metrics."""
        omega_theory = self.compute_theoretical_motion()

        # Calculate residuals
        residuals = self.omega_com - omega_theory

        # RMS error for each axis
        rms_errors = np.sqrt(np.mean(residuals ** 2, axis=0))

        # Normalized RMS error
        signal_ranges = np.ptp(self.omega_com, axis=0)
        normalized_errors = (rms_errors / (signal_ranges + 1e-10)) * 100

        # Overall fit quality (R²)
        ss_res = np.sum(residuals ** 2)
        ss_tot = np.sum((self.omega_com - np.mean(self.omega_com, axis=0)) ** 2)
        r_squared = 1 - (ss_res / ss_tot)

        # Check conservation laws
        I1, I2, I3 = self.inertias

        # Angular momentum
        L = np.column_stack([
            I1 * self.omega_com[:, 0],
            I2 * self.omega_com[:, 1],
            I3 * self.omega_com[:, 2]
        ])
        L_magnitude = np.linalg.norm(L, axis=1)
        L_conservation = np.std(L_magnitude) / np.mean(L_magnitude) * 100

        # Energy
        E = 0.5 * (I1 * self.omega_com[:, 0] ** 2 +
                   I2 * self.omega_com[:, 1] ** 2 +
                   I3 * self.omega_com[:, 2] ** 2)
        E_conservation = np.std(E) / np.mean(E) * 100

        self.energy_nominal = np.mean(E)
        self.angular_momentum_nominal = np.mean(L_magnitude)

        self.fit_accuracy = {
            'rms_errors': rms_errors,
            'normalized_errors': normalized_errors,
            'r_squared': r_squared,
            'residuals': residuals,
            'L_conservation': L_conservation,
            'E_conservation': E_conservation,
            'L_magnitude': L_magnitude,
            'E': E
        }

        return self.fit_accuracy

    def plot_results(self, save_path=None):
        """Create comprehensive visualization of results."""
        if self.omega_com is None:
            self.correct_for_offset()
        if self.inertias is None:
            self.estimate_inertias()
        if self.fit_accuracy is None:
            self.calculate_accuracy()

        omega_theory = self.compute_theoretical_motion()

        fig = plt.figure(figsize=(18, 14))

        # 1. Raw data with outliers marked
        ax0 = plt.subplot(4, 3, 1)
        time_raw = self.time_raw
        for i, (color, label) in enumerate(zip(['r', 'g', 'b'], ['x', 'y', 'z'])):
            ax0.plot(time_raw, self.omega_measured_raw[:, i],
                     color=color, alpha=0.2, linewidth=1, linestyle='-')
        ax0.plot(self.time, self.omega_com[:, 0], 'r-', linewidth=2, label='x (cleaned)')
        ax0.plot(self.time, self.omega_com[:, 1], 'g-', linewidth=2, label='y (cleaned)')
        ax0.plot(self.time, self.omega_com[:, 2], 'b-', linewidth=2, label='z (cleaned)')
        ax0.set_ylabel('ω (rad/s)', fontsize=11)
        ax0.set_xlabel('Time (s)', fontsize=11)
        ax0.legend(loc='best', fontsize=9)
        ax0.grid(True, alpha=0.3)
        ax0.set_title('Raw Data with Outlier Removal', fontsize=12, fontweight='bold')

        # 2-4. Angular velocity components with theory
        axes_labels = ['ω₁ (Min Inertia)', 'ω₂ (Intermediate)', 'ω₃ (Max Inertia)']
        colors = ['r', 'g', 'b']

        for idx in range(3):
            ax = plt.subplot(4, 3, idx + 2)
            ax.plot(self.time, self.omega_com[:, idx], colors[idx] + '-',
                    linewidth=2, label='Measured', alpha=0.8)
            ax.plot(self.time, omega_theory[:, idx], 'k--',
                    linewidth=2.5, label='Theoretical', alpha=0.9)
            ax.set_ylabel(f'{axes_labels[idx]} (rad/s)', fontsize=11)
            ax.set_xlabel('Time (s)', fontsize=11)
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)
            ax.set_title(f'Axis {idx + 1}', fontsize=11, fontweight='bold')

        # 5. 3D trajectory
        ax4 = plt.subplot(4, 3, 5, projection='3d')
        ax4.plot(self.omega_com[:, 0], self.omega_com[:, 1],
                 self.omega_com[:, 2], 'b-', linewidth=2, alpha=0.6,
                 label='Measured')
        ax4.plot(omega_theory[:, 0], omega_theory[:, 1],
                 omega_theory[:, 2], 'r--', linewidth=2.5, alpha=0.8,
                 label='Theoretical')
        ax4.set_xlabel('ω₁ (rad/s)', fontsize=10)
        ax4.set_ylabel('ω₂ (rad/s)', fontsize=10)
        ax4.set_zlabel('ω₃ (rad/s)', fontsize=10)
        ax4.legend(fontsize=9)
        ax4.set_title('3D Trajectory', fontsize=11, fontweight='bold')

        # 6. Phase space (ω1 vs ω2)
        ax5 = plt.subplot(4, 3, 6)
        ax5.plot(self.omega_com[:, 0], self.omega_com[:, 1], 'b-',
                 linewidth=1.5, alpha=0.6, label='Measured')
        ax5.plot(omega_theory[:, 0], omega_theory[:, 1], 'r--',
                 linewidth=2, alpha=0.8, label='Theoretical')
        ax5.set_xlabel('ω₁ (rad/s)', fontsize=11)
        ax5.set_ylabel('ω₂ (rad/s)', fontsize=11)
        ax5.legend(fontsize=9)
        ax5.grid(True, alpha=0.3)
        ax5.set_title('Phase Space (ω₁-ω₂)', fontsize=11, fontweight='bold')
        ax5.axis('equal')

        # 7. Residuals
        ax6 = plt.subplot(4, 3, 7)
        residuals = self.fit_accuracy['residuals']
        ax6.plot(self.time, residuals[:, 0], 'r-', label='Axis 1', alpha=0.7, linewidth=1.5)
        ax6.plot(self.time, residuals[:, 1], 'g-', label='Axis 2', alpha=0.7, linewidth=1.5)
        ax6.plot(self.time, residuals[:, 2], 'b-', label='Axis 3', alpha=0.7, linewidth=1.5)
        ax6.axhline(0, color='k', linestyle='--', alpha=0.3)
        ax6.set_ylabel('Residual (rad/s)', fontsize=11)
        ax6.set_xlabel('Time (s)', fontsize=11)
        ax6.legend(fontsize=9)
        ax6.grid(True, alpha=0.3)
        ax6.set_title('Fit Residuals', fontsize=11, fontweight='bold')

        # 8. Angular momentum conservation
        ax7 = plt.subplot(4, 3, 8)
        L_mag = self.fit_accuracy['L_magnitude']
        ax7.plot(self.time, L_mag, 'purple', linewidth=2)
        ax7.axhline(np.mean(L_mag), color='k', linestyle='--',
                    label=f'Mean: {np.mean(L_mag):.4f}', alpha=0.5)
        ax7.set_ylabel('|L| (kg·m²/s)', fontsize=11)
        ax7.set_xlabel('Time (s)', fontsize=11)
        ax7.legend(fontsize=9)
        ax7.grid(True, alpha=0.3)
        ax7.set_title(f'Angular Momentum (Variation: {self.fit_accuracy["L_conservation"]:.2f}%)',
                      fontsize=11, fontweight='bold')

        # 9. Energy conservation
        ax8 = plt.subplot(4, 3, 9)
        E = self.fit_accuracy['E']
        ax8.plot(self.time, E, 'darkgreen', linewidth=2)
        ax8.axhline(np.mean(E), color='k', linestyle='--',
                    label=f'Mean: {np.mean(E):.6f}', alpha=0.5)
        ax8.set_ylabel('E (J)', fontsize=11)
        ax8.set_xlabel('Time (s)', fontsize=11)
        ax8.legend(fontsize=9)
        ax8.grid(True, alpha=0.3)
        ax8.set_title(f'Rotational Energy (Variation: {self.fit_accuracy["E_conservation"]:.2f}%)',
                      fontsize=11, fontweight='bold')

        # 10. Polhode (angular momentum space)
        ax9 = plt.subplot(4, 3, 10, projection='3d')
        I1, I2, I3 = self.inertias
        L = np.column_stack([
            I1 * self.omega_com[:, 0],
            I2 * self.omega_com[:, 1],
            I3 * self.omega_com[:, 2]
        ])
        ax9.plot(L[:, 0], L[:, 1], L[:, 2], 'orange', linewidth=2, alpha=0.7)
        ax9.set_xlabel('L₁ (kg·m²/s)', fontsize=10)
        ax9.set_ylabel('L₂ (kg·m²/s)', fontsize=10)
        ax9.set_zlabel('L₃ (kg·m²/s)', fontsize=10)
        ax9.set_title('Polhode (Angular Momentum)', fontsize=11, fontweight='bold')

        # 11. Histogram of residuals
        ax10 = plt.subplot(4, 3, 11)
        all_residuals = residuals.flatten()
        ax10.hist(all_residuals, bins=50, alpha=0.7, color='gray', edgecolor='black')
        ax10.axvline(0, color='r', linestyle='--', linewidth=2)
        ax10.set_xlabel('Residual (rad/s)', fontsize=11)
        ax10.set_ylabel('Frequency', fontsize=11)
        ax10.set_title('Residual Distribution', fontsize=11, fontweight='bold')
        ax10.grid(True, alpha=0.3)

        # 12. Text summary
        ax11 = plt.subplot(4, 3, 12)
        ax11.axis('off')

        summary_text = f"""
ANALYSIS SUMMARY

Moments of Inertia (kg·m²):
  I₁ = {self.inertias[0]:.6f}
  I₂ = {self.inertias[1]:.6f}
  I₃ = {self.inertias[2]:.6f}

Ratios:
  I₂/I₁ = {self.inertias[1] / self.inertias[0]:.3f}
  I₃/I₂ = {self.inertias[2] / self.inertias[1]:.3f}

Fit Quality:
  R² = {self.fit_accuracy['r_squared']:.4f}

RMS Errors (rad/s):
  Axis 1: {self.fit_accuracy['rms_errors'][0]:.4f}
  Axis 2: {self.fit_accuracy['rms_errors'][1]:.4f}
  Axis 3: {self.fit_accuracy['rms_errors'][2]:.4f}

Conservation Laws:
  |L| variation: {self.fit_accuracy['L_conservation']:.2f}%
  E variation: {self.fit_accuracy['E_conservation']:.2f}%

Data: {len(self.time)} points
Time: {self.time[-1]:.2f} s
        """

        ax11.text(0.1, 0.5, summary_text, transform=ax11.transAxes,
                  fontsize=10, verticalalignment='center',
                  fontfamily='monospace',
                  bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')

        plt.show()

        # Print detailed summary
        self._print_summary()

    def _print_summary(self):
        """Print detailed analysis summary."""
        print("\n" + "=" * 70)
        print("INTERMEDIATE AXIS THEOREM ANALYSIS - DETAILED RESULTS")
        print("=" * 70)

        if self.time_range:
            print(f"\nTime Range: [{self.time_range[0]}, {self.time_range[1]}] seconds")

        print(f"\nData Quality:")
        print(f"  Total points analyzed: {len(self.time)}")
        print(f"  Time span: {self.time[-1]:.3f} seconds")
        print(f"  Sampling rate: {1 / self.dt:.1f} Hz")

        print(f"\nEstimated Moments of Inertia (kg·m²):")
        print(f"  I₁ (minimum):      {self.inertias[0]:.6f}")
        print(f"  I₂ (intermediate): {self.inertias[1]:.6f}")
        print(f"  I₃ (maximum):      {self.inertias[2]:.6f}")

        print(f"\nInertia Ratios:")
        print(f"  I₂/I₁ = {self.inertias[1] / self.inertias[0]:.3f}")
        print(f"  I₃/I₁ = {self.inertias[2] / self.inertias[0]:.3f}")
        print(f"  I₃/I₂ = {self.inertias[2] / self.inertias[1]:.3f}")

        print(f"\nPhysical Properties:")
        print(f"  Angular momentum: {self.angular_momentum_nominal:.6f} kg·m²/s")
        print(f"  Rotational energy: {self.energy_nominal:.6f} J")

        print(f"\nFit Accuracy:")
        print(f"  R² coefficient: {self.fit_accuracy['r_squared']:.4f}")
        print(f"  RMS errors (rad/s):")
        print(
            f"    Axis 1: {self.fit_accuracy['rms_errors'][0]:.4f} ({self.fit_accuracy['normalized_errors'][0]:.2f}%)")
        print(
            f"    Axis 2: {self.fit_accuracy['rms_errors'][1]:.4f} ({self.fit_accuracy['normalized_errors'][1]:.2f}%)")
        print(
            f"    Axis 3: {self.fit_accuracy['rms_errors'][2]:.4f} ({self.fit_accuracy['normalized_errors'][2]:.2f}%)")

        print(f"\nConservation Laws (lower is better):")
        print(f"  Angular momentum variation: {self.fit_accuracy['L_conservation']:.3f}%")
        print(f"  Energy variation: {self.fit_accuracy['E_conservation']:.3f}%")

        # Intermediate axis theorem check
        omega_rms = np.sqrt(np.mean(self.omega_com ** 2, axis=0))
        print(f"\nIntermediate Axis Instability Check:")
        print(f"  RMS angular velocities (rad/s):")
        print(f"    ω₁ (min axis): {omega_rms[0]:.3f}")
        print(f"    ω₂ (int axis): {omega_rms[1]:.3f}")
        print(f"    ω₃ (max axis): {omega_rms[2]:.3f}")
        if omega_rms[1] > 0.5 * max(omega_rms[0], omega_rms[2]):
            print(f"  ⚠ Significant rotation about intermediate axis detected!")
            print(f"    This demonstrates the intermediate axis theorem instability.")

        print("\n" + "=" * 70)


"""
Main script to run the tennis racket intermediate axis theorem analysis.
This assumes you have the RacketAnalyzer class already defined.
"""

if __name__ == "__main__":
    print("=" * 70)
    print("TENNIS RACKET INTERMEDIATE AXIS THEOREM ANALYZER")
    print("=" * 70)

    # Configuration
    DATA_FILE = 'experimental results/raw_data.csv'  # Your input CSV file
    SENSOR_OFFSET = [0.03, 0.0, 0.0]  # Sensor offset from COM in meters [x, y, z]
    TIME_RANGE = (6, 8)  # Analyze only between 6-8 seconds (or None for all data)
    AUTO_TRIM = True  # Automatically remove outliers
    METHOD = 'advanced'  # 'advanced' or 'simple'

    # Create analyzer instance
    print("\nLoading and processing data...")
    analyzer = RacketAnalyzer(
        data_file=DATA_FILE,
        sensor_offset=SENSOR_OFFSET,
        auto_trim=AUTO_TRIM,
        time_range=TIME_RANGE
    )

    # Step 1: Correct for sensor offset
    print("\nCorrecting for sensor offset from COM...")
    analyzer.correct_for_offset()

    # Step 2: Estimate moments of inertia
    print(f"\nEstimating inertias using {METHOD} method...")
    analyzer.estimate_inertias(method=METHOD)

    # Step 3: Calculate accuracy metrics
    print("\nCalculating fit accuracy...")
    analyzer.calculate_accuracy()

    # Step 4: Generate comprehensive plots
    print("\nGenerating visualization...")
    analyzer.plot_results(save_path='racket_analysis.png')

    # Step 5: Save corrected data
    print("\nSaving corrected data...")
    analyzer.save_corrected_data('racket_data_corrected.csv')

    # Optional: Compare optimization methods
    COMPARE_METHODS = False  # Set to True to compare simple vs advanced
    if COMPARE_METHODS:
        print("\nComparing optimization methods...")
        analyzer.compare_methods()

    # Final summary
    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE!")
    print("=" * 70)
    print("\nGenerated files:")
    print("  1. racket_analysis.png - 12-panel comprehensive visualization")
    print("  2. racket_data_corrected.csv - Processed data with predictions")
    print("\nKey results:")
    print(f"  I₁ = {analyzer.inertias[0]:.6f} kg·m²")
    print(f"  I₂ = {analyzer.inertias[1]:.6f} kg·m²")
    print(f"  I₃ = {analyzer.inertias[2]:.6f} kg·m²")
    print(f"  R² = {analyzer.fit_accuracy['r_squared']:.4f}")
    print(f"  Angular momentum variation: {analyzer.fit_accuracy['L_conservation']:.2f}%")
    print(f"  Energy variation: {analyzer.fit_accuracy['E_conservation']:.2f}%")
    print("\n" + "=" * 70)