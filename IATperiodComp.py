import numpy as np
import pandas as pd
from pathlib import Path
from scipy.special import ellipk
import matplotlib.pyplot as plt


class PeriodComparator:
    def __init__(self, folder_path):
        self.folder_path = Path(folder_path)
        self.results = []

    def theoretical_period(self, omega0, I):
        """Calculate theoretical period using elliptic integral."""
        wx0, wy0, wz0 = omega0
        Ixx, Iyy, Izz = I

        # Energy and angular momentum
        E = 0.5 * (Ixx * wx0 ** 2 + Iyy * wy0 ** 2 + Izz * wz0 ** 2)
        L2 = (Ixx * wx0) ** 2 + (Iyy * wy0) ** 2 + (Izz * wz0) ** 2

        # Standard intermediate axis formula
        # k^2 for elliptic integral
        num = (Iyy - Ixx) * (2 * E * Izz - L2)
        den = (Izz - Iyy) * (L2 - 2 * E * Ixx)

        print(f"  E={E:.6f}, L2={L2:.6f}")
        print(f"  num={num:.6f}, den={den:.6f}")

        if abs(den) < 1e-10:
            print(f"  Denominator too small!")
            return None

        k2 = num / den
        print(f"  k2={k2:.6f}")

        if k2 < 0 or k2 > 1:
            print(f"  k2 out of bounds [0,1]!")
            return None

        K = ellipk(k2)
        print(f"  K(k2)={K:.6f}")

        # Period
        denom = np.sqrt((Izz - Iyy) * (L2 - 2 * E * Ixx) / (Ixx * Iyy * Izz))
        print(f"  denom={denom:.6f}")

        T = 4 * K / denom
        print(f"  T_theory={T:.6f}")

        return T

    def experimental_period(self, time_data, omega_data, I):
        """Calculate experimental period from quarter period (start to zero crossing)."""
        wy = omega_data[:, 1]

        print(f"  wy[0] = {wy[0]:.6f}")
        print(f"  wy range: [{wy.min():.6f}, {wy.max():.6f}]")

        t0 = time_data[0]

        # Find first zero crossing
        for i in range(1, len(wy)):
            if wy[i - 1] * wy[i] <= 0:
                # Linear interpolation for exact zero crossing
                t_zero = time_data[i - 1] + (time_data[i] - time_data[i - 1]) * (-wy[i - 1]) / (wy[i] - wy[i - 1])
                quarter_period = t_zero - t0
                T_exp = 4 * quarter_period
                print(f"  Zero crossing at t = {t_zero:.6f} s")
                print(f"  Quarter period = {quarter_period:.6f} s")
                print(f"  T_exp = {T_exp:.6f} s")
                return T_exp

        print(f"  No zero crossing found!")
        return None

    def process_csv(self, csv_path, I):
        """Process single CSV file."""
        print(f"\nProcessing {csv_path.name}:")

        df = pd.read_csv(csv_path)

        omega = np.column_stack([
            df.iloc[:, 2].values,
            df.iloc[:, 1].values,
            df.iloc[:, 3].values * (-1)
        ])
        time = df.iloc[:, 0].values
        omega0 = omega[0]

        print(f"  omega0 = [{omega0[0]:.6f}, {omega0[1]:.6f}, {omega0[2]:.6f}]")
        print(f"  I = [{I[0]}, {I[1]}, {I[2]}]")

        T_theory = self.theoretical_period(omega0, I)
        T_exp = self.experimental_period(time, omega, I)

        if T_exp is None or T_theory is None:
            return None

        error = abs(T_theory - T_exp) / T_theory * 100

        return {
            'filename': csv_path.name,
            'T_theory': round(T_theory, 4),
            'T_exp': round(T_exp, 4),
            'error_percent': round(error, 2)
        }

    def process_folder(self, I):
        """Process all CSV files."""
        csv_files = list(self.folder_path.glob('*.csv'))

        for csv_file in csv_files:
            result = self.process_csv(csv_file, I)
            if result:
                self.results.append(result)

        return self.results

    def plot_comparison(self, output_path='period_comparison.png'):
        """Plot theory vs experiment."""
        if not self.results:
            print("No results to plot!")
            return

        T_theory = [r['T_theory'] for r in self.results]
        T_exp = [r['T_exp'] for r in self.results]

        plt.figure(figsize=(8, 8))
        plt.scatter(T_theory, T_exp, alpha=0.5, s=20, edgecolors='black', linewidth=0.5)

        # Perfect agreement line
        min_val = min(min(T_theory), min(T_exp))
        max_val = max(max(T_theory), max(T_exp))
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect agreement', linewidth=2)

        plt.xlabel('Theoretical Period (s)', fontsize=12)
        plt.ylabel('Experimental Period (s)', fontsize=12)
        plt.title('Period Comparison: Theory vs Experiment', fontsize=14)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.axis('equal')

        #plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"\nPlot saved to {output_path}")

    def print_summary(self):
        """Print summary."""
        if self.results:
            errors = [r['error_percent'] for r in self.results]
            print(f"\n\nSUMMARY:")
            print(f"Successful: {len(self.results)}")
            print(f"Mean error: {np.mean(errors):.2f}%")
            for r in self.results:
                print(f"  {r['filename']}: Theory={r['T_theory']}s, Exp={r['T_exp']}s, Error={r['error_percent']}%")


if __name__ == "__main__":
    folder_path = "./IAT Data"
    I = [8.626e-3, 8.424e-2, 9.286e-2]

    comparator = PeriodComparator(folder_path)
    results = comparator.process_folder(I)
    comparator.print_summary()
    comparator.plot_comparison('period_comparison.png')