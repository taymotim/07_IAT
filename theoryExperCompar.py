import numpy as np
import pandas as pd
from pathlib import Path
from scipy.integrate import odeint
import matplotlib.pyplot as plt


class IntermediateAxisProcessor:
    def __init__(self, folder_path):
        """
        Initialize processor for a folder of CSV files.

        Args:
            folder_path: Path to folder containing CSV files
        """
        self.folder_path = Path(folder_path)
        self.results = []

    def euler_equations(self, omega, t, I):
        """
        Euler's equations for rigid body rotation.

        Args:
            omega: Angular velocity vector [ωx, ωy, ωz]
            t: Time
            I: Moment of inertia tensor [Ixx, Iyy, Izz]

        Returns:
            Time derivatives of angular velocities
        """
        wx, wy, wz = omega
        Ixx, Iyy, Izz = I

        dwx_dt = ((Iyy - Izz) / Ixx) * wy * wz
        dwy_dt = ((Izz - Ixx) / Iyy) * wz * wx
        dwz_dt = ((Ixx - Iyy) / Izz) * wx * wy

        return [dwx_dt, dwy_dt, dwz_dt]

    def simulate_rotation(self, omega0, I, t_span, num_points=1000):
        """
        Simulate rigid body rotation using Euler's equations.

        Args:
            omega0: Initial angular velocity [ωx0, ωy0, ωz0]
            I: Moments of inertia [Ixx, Iyy, Izz]
            t_span: Time span [t_start, t_end]
            num_points: Number of time points

        Returns:
            t: Time array
            omega: Angular velocity evolution
        """
        t = np.linspace(t_span[0], t_span[1], num_points)
        omega = odeint(self.euler_equations, omega0, t, args=(I,))
        return t, omega

    def calculate_alignment(self, measured_omega, simulated_omega):
        """
        Calculate percentage alignment between measured and simulated data.

        Args:
            measured_omega: Measured angular velocities (N x 3)
            simulated_omega: Simulated angular velocities (N x 3)

        Returns:
            Alignment percentage and errors
        """
        # Calculate RMS error for each component
        errors = np.sqrt(np.mean((measured_omega - simulated_omega) ** 2, axis=0))

        # Calculate alignment based on actual error magnitude
        # Use normalized RMSE: how much error relative to signal range
        total_error = np.sqrt(np.mean((measured_omega - simulated_omega) ** 2))
        signal_range = np.std(measured_omega)  # typical variation in signal

        # Percentage: 100% - (error as percentage of signal)
        # Cap at 100% and floor at 0%
        if signal_range > 0:
            normalized_error = total_error / signal_range
            alignment = max(0, min(100, 100 * (1 - normalized_error)))
        else:
            alignment = 0.0

        return alignment, errors

    def find_best_alignment_with_shift(self, measured_omega, simulated_omega, max_shift=50):
        """
        Calculate alignment without shifting (deprecated but kept for compatibility).

        Args:
            measured_omega: Measured angular velocities
            simulated_omega: Simulated angular velocities
            max_shift: Ignored

        Returns:
            Alignment, errors, and zero shift
        """
        alignment, errors = self.calculate_alignment(measured_omega, simulated_omega)
        return alignment, errors, 0

    def process_csv(self, csv_path, I):
        """
        Process a single CSV file.

        Args:
            csv_path: Path to CSV file
            I: Moments of inertia [Ixx, Iyy, Izz]

        Returns:
            Dictionary with results
        """
        try:
            # Read CSV - format: time, omega_y, omega_x, omega_z
            # BUT omega_x in file is actually omega_y and vice versa
            df = pd.read_csv(csv_path)

            # Extract columns with correction:
            # Column 1 (omega_y in file) is actually omega_x
            # Column 2 (omega_x in file) is actually omega_y
            measured_omega = np.column_stack([
                df.iloc[:, 2].values,  # omega_x (from file's omega_y column)
                df.iloc[:, 1].values,  # omega_y (from file's omega_x column)
                df.iloc[:, 3].values * (-1)  # omega_z
            ])

            time_data = df.iloc[:, 0].values

            # Calculate average derivative over first 100 points for stability
            n_points = min(50, len(measured_omega))

            # Use linear regression over first n_points for best derivative estimate
            time_fit = time_data[:n_points]
            omega_fit = measured_omega[:n_points]

            # Calculate derivative for each axis using linear fit
            domega_dt = np.zeros(3)
            for axis in range(3):
                # Linear fit: omega = a*t + b, derivative is slope 'a'
                coeffs = np.polyfit(time_fit, omega_fit[:, axis], 1)
                domega_dt[axis] = coeffs[0]  # Slope is the derivative

            # Use initial omega (at t=0 or first measurement)
            omega0 = measured_omega[0]
            wx, wy, wz = omega0
            Ixx, Iyy, Izz = I

            # Theoretical derivatives from Euler's equations at t=0
            theoretical_domega = np.array([
                ((Iyy - Izz) / Ixx) * wy * wz,
                ((Izz - Ixx) / Iyy) * wz * wx,
                ((Ixx - Iyy) / Izz) * wx * wy
            ])

            # Calculate initial condition match
            derivative_error = np.linalg.norm(domega_dt - theoretical_domega)
            relative_error = derivative_error / (np.linalg.norm(theoretical_domega) + 1e-10)

            # Time span - use actual measured time points
            t_span = [time_data[0], time_data[-1]]

            # Simulate using same number of points as measurements
            t_sim = time_data.copy()
            omega_sim = odeint(self.euler_equations, omega0, t_sim, args=(I,))

            # Calculate alignment (no shift needed)
            alignment, errors = self.calculate_alignment(measured_omega, omega_sim)

            result = {
                'filename': csv_path.name,
                'alignment_percentage': round(alignment, 2),
                'rms_errors': {
                    'omega_x': round(errors[0], 4),
                    'omega_y': round(errors[1], 4),
                    'omega_z': round(errors[2], 4)
                },
                'initial_omega': omega0.tolist(),
                'measured_domega': domega_dt.tolist(),
                'theoretical_domega': theoretical_domega.tolist(),
                'derivative_error': round(derivative_error, 6),
                'derivative_relative_error': round(relative_error, 6),
                'num_samples': len(measured_omega),
                'time_data': time_data,
                'measured_omega': measured_omega,
                'simulated_omega': omega_sim,
                'status': 'success'
            }

            return result

        except Exception as e:
            return {
                'filename': csv_path.name,
                'status': 'error',
                'error_message': str(e)
            }

    def process_folder(self, I):
        """
        Process all CSV files in the folder.

        Args:
            I: Moments of inertia [Ixx, Iyy, Izz]

        Returns:
            List of result dictionaries
        """
        csv_files = list(self.folder_path.glob('*.csv'))

        if not csv_files:
            return []

        for csv_file in csv_files:
            result = self.process_csv(csv_file, I)
            self.results.append(result)

        return self.results

    def process_csv_with_optimization(self, csv_path, I):
        """
        Process CSV with inertia optimization using grid search.

        Args:
            csv_path: Path to CSV file
            I: Initial inertia values [Ixx, Iyy, Izz]

        Returns:
            Dictionary with results including optimized inertia
        """
        # Standard processing
        result_standard = self.process_csv(csv_path, I)

        if result_standard['status'] == 'error':
            return result_standard

        # Grid search optimization
        # Read CSV data once
        df = pd.read_csv(csv_path)
        measured_omega = np.column_stack([
            df.iloc[:, 2].values,
            df.iloc[:, 1].values,
            df.iloc[:, 3].values * (-1)
        ])
        time_data = df.iloc[:, 0].values
        omega0 = measured_omega[0]

        # Use coarser grid (5% steps) and downsample data for speed
        I_array = np.array(I)
        variations = np.arange(-0.15, 0.16, 0.05)  # -15% to +15% in 5% steps (7 values each)

        # Downsample time data to 1/10th for faster simulation
        downsample_factor = 10
        time_downsampled = time_data[::downsample_factor]
        measured_downsampled = measured_omega[::downsample_factor]

        best_alignment = result_standard['alignment_percentage']
        best_I = I_array.copy()

        # Grid search over all combinations (7^3 = 343 combinations)
        for I_x_var in variations:
            I_x = I_array[0] * (1 + I_x_var)
            for I_y_var in variations:
                I_y = I_array[1] * (1 + I_y_var)
                for I_z_var in variations:
                    I_z = I_array[2] * (1 + I_z_var)

                    I_test = [I_x, I_y, I_z]

                    # Simulate with downsampled data
                    omega_sim = odeint(self.euler_equations, omega0, time_downsampled, args=(I_test,))

                    # Calculate alignment
                    alignment, _ = self.calculate_alignment(measured_downsampled, omega_sim)

                    # Update best if better
                    if alignment > best_alignment:
                        best_alignment = alignment
                        best_I = np.array(I_test)

        # Combine results
        result_standard['optimized_inertia'] = best_I.tolist()
        result_standard['optimized_alignment'] = round(best_alignment, 2)
        result_standard['inertia_improvement'] = round(
            best_alignment - result_standard['alignment_percentage'], 2
        )

        return result_standard

    def process_folder_with_optimization(self, I):
        """
        Process all CSV files with inertia optimization.

        Args:
            I: Initial moments of inertia [Ixx, Iyy, Izz]

        Returns:
            List of result dictionaries
        """
        csv_files = list(self.folder_path.glob('*.csv'))

        if not csv_files:
            return []

        for csv_file in csv_files:
            result = self.process_csv_with_optimization(csv_file, I)
            self.results.append(result)

        return self.results

    def plot_top_4(self, output_path='top_4_alignment.png', show_error_bars=False):
        """Plot top 4 alignments and save as PNG."""
        successful = [r for r in self.results if r['status'] == 'success']
        sorted_results = sorted(successful,
                                key=lambda x: x['alignment_percentage'],
                                reverse=True)[:4]

        if not sorted_results:
            return

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()

        for idx, result in enumerate(sorted_results):
            ax = axes[idx]

            # Get data
            time = result['time_data']
            measured = result['measured_omega']
            simulated = result['simulated_omega']

            # Error bars (±0.1 rad/s)
            error_magnitude = 0.2

            if show_error_bars:
                # Plot with error bars (sample every 10th point to avoid clutter)
                step = max(1, len(time) // 50)
                ax.errorbar(time[::step], measured[::step, 0], yerr=error_magnitude,
                            fmt='r.', alpha=0.3, label='Measured ωx', markersize=3, capsize=2)
                ax.errorbar(time[::step], measured[::step, 1], yerr=error_magnitude,
                            fmt='g.', alpha=0.3, label='Measured ωy', markersize=3, capsize=2)
                ax.errorbar(time[::step], measured[::step, 2], yerr=error_magnitude,
                            fmt='b.', alpha=0.3, label='Measured ωz', markersize=3, capsize=2)
            else:
                # Plot without error bars
                ax.plot(time, measured[:, 0], 'r-', label='Measured ωx', alpha=0.7, linewidth=1.5)
                ax.plot(time, measured[:, 1], 'g-', label='Measured ωy', alpha=0.7, linewidth=1.5)
                ax.plot(time, measured[:, 2], 'b-', label='Measured ωz', alpha=0.7, linewidth=1.5)

            # Plot simulation
            ax.plot(time, simulated[:, 0], 'r--', label='Sim ωx', alpha=0.5, linewidth=1)
            ax.plot(time, simulated[:, 1], 'g--', label='Sim ωy', alpha=0.5, linewidth=1)
            ax.plot(time, simulated[:, 2], 'b--', label='Sim ωz', alpha=0.5, linewidth=1)

            ax.set_xlabel('Time (s)')
            ax.set_ylabel('Angular Velocity (rad/s)')
            ax.set_title(f"Alignment: {result['alignment_percentage']}%",
                         fontsize=10)
            ax.legend(loc='best', fontsize=8, ncol=2)
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        #plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.show()

    def print_summary(self):
        """Print summary statistics."""
        successful = [r for r in self.results if r['status'] == 'success']

        if successful:
            alignments = [r['alignment_percentage'] for r in successful]
            deriv_errors = [r['derivative_error'] for r in successful]
            rel_errors = [r['derivative_relative_error'] for r in successful]
            sorted_results = sorted(successful,
                                    key=lambda x: x['alignment_percentage'],
                                    reverse=True)

            print(f"Processed: {len(self.results)} files")
            print(f"Mean alignment: {np.mean(alignments):.2f}%")
            print(f"Mean derivative error: {np.mean(deriv_errors):.6f}")
            print(f"Mean relative derivative error: {np.mean(rel_errors):.2%}")

            # Check if optimization was performed
            if 'optimized_alignment' in successful[0]:
                opt_alignments = [r['optimized_alignment'] for r in successful]
                improvements = [r['inertia_improvement'] for r in successful]
                print(f"Mean optimized alignment: {np.mean(opt_alignments):.2f}%")
                print(f"Mean improvement: {np.mean(improvements):.2f}%")

            print(f"\nTop 5:")
            for i, r in enumerate(sorted_results[:5], 1):
                if 'optimized_alignment' in r:
                    print(
                        f"  {r['filename']}: {r['alignment_percentage']}% → {r['optimized_alignment']}% (+{r['inertia_improvement']:.2f}%)")
                else:
                    print(
                        f"  {r['filename']}: {r['alignment_percentage']}% (rel_err: {r['derivative_relative_error']:.2%})")


# Main execution
if __name__ == "__main__":
    folder_path = "./FULL IAT"
    #I = [8.626e-3, 8.424e-2, 9.286e-2]  # for the first racket - IAT Data
    I = [7.657e-3, 5.459e-2, 6.224e-2] # for the second racket - filtered

    processor = IntermediateAxisProcessor(folder_path)
    results = processor.process_folder(I)

    # OPTION 2: With inertia optimization (±15%)
    # results = processor.process_folder_with_optimization(I)

    processor.print_summary()
    processor.plot_top_4('top_4_alignment_with_errors.png', show_error_bars=True)