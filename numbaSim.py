import numpy as np
import numba as nb
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.animation import FuncAnimation
import sys
import time


# ============================================================================
# OPTIMIZED OBJ LOADER
# ============================================================================

def load_obj_file(filename):
    """
    Fast OBJ file loader - loads only vertices and faces

    Args:
        filename: path to .obj file

    Returns:
        vertices: Nx3 numpy array
        faces: list of face vertex indices
    """
    vertices = []
    faces = []

    print(f"Loading {filename}...")

    with open(filename, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue

            parts = line.split()

            if parts[0] == 'v':
                # Vertex: v x y z
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])

            elif parts[0] == 'f':
                # Face: f v1/vt1/vn1 v2/vt2/vn2 v3/vt3/vn3
                face = []
                for part in parts[1:]:
                    # Handle formats: v, v/vt, v/vt/vn, v//vn
                    vertex_idx = int(part.split('/')[0]) - 1  # OBJ is 1-indexed
                    face.append(vertex_idx)
                faces.append(face)

    vertices = np.array(vertices, dtype=np.float64)

    # Center the object at origin
    center = vertices.mean(axis=0)
    vertices -= center

    # Normalize to fit in unit sphere
    max_dist = np.max(np.linalg.norm(vertices, axis=1))
    if max_dist > 0:
        vertices /= max_dist

    print(f"Loaded: {len(vertices)} vertices, {len(faces)} faces")

    return vertices, faces


# ============================================================================
# EULER'S EQUATIONS - MAXIMUM OPTIMIZATION
# ============================================================================

@nb.njit(fastmath=True, cache=True, inline='always')
def euler_equations(w, I1, I2, I3):
    """Euler's equations - inlined for speed"""
    w1, w2, w3 = w
    return np.array([
        ((I2 - I3) / I1) * w2 * w3,
        ((I3 - I1) / I2) * w3 * w1,
        ((I1 - I2) / I3) * w1 * w2
    ])


@nb.njit(fastmath=True, cache=True, inline='always')
def rk4_step(w, dt, I1, I2, I3):
    """Optimized RK4 with inlining"""
    k1 = euler_equations(w, I1, I2, I3)
    k2 = euler_equations(w + 0.5 * dt * k1, I1, I2, I3)
    k3 = euler_equations(w + 0.5 * dt * k2, I1, I2, I3)
    k4 = euler_equations(w + dt * k3, I1, I2, I3)
    return w + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


@nb.njit(fastmath=True, cache=True, inline='always')
def quaternion_update(q, w, dt):
    """Fast quaternion integration"""
    q0, q1, q2, q3 = q
    w1, w2, w3 = w

    # Quaternion derivative
    dq0 = -0.5 * (q1 * w1 + q2 * w2 + q3 * w3)
    dq1 = 0.5 * (q0 * w1 + q2 * w3 - q3 * w2)
    dq2 = 0.5 * (q0 * w2 + q3 * w1 - q1 * w3)
    dq3 = 0.5 * (q0 * w3 + q1 * w2 - q2 * w1)

    # Update and normalize
    q_new = q + dt * np.array([dq0, dq1, dq2, dq3])
    norm = np.sqrt(q_new[0] ** 2 + q_new[1] ** 2 + q_new[2] ** 2 + q_new[3] ** 2)
    return q_new / norm


@nb.njit(fastmath=True, cache=True)
def simulate(w0, q0, n_steps, dt, I1, I2, I3):
    """
    Ultra-fast simulation loop
    Pre-allocates all arrays for maximum speed
    """
    angular_velocities = np.empty((n_steps, 3), dtype=np.float64)
    quaternions = np.empty((n_steps, 4), dtype=np.float64)

    angular_velocities[0] = w0
    quaternions[0] = q0

    w = w0.copy()
    q = q0.copy()

    for i in range(1, n_steps):
        w = rk4_step(w, dt, I1, I2, I3)
        q = quaternion_update(q, w, dt)

        angular_velocities[i] = w
        quaternions[i] = q

    return angular_velocities, quaternions


# ============================================================================
# OPTIMIZED RENDERING
# ============================================================================

@nb.njit(fastmath=True, cache=True)
def quaternion_to_matrix(q):
    """Fast quaternion to rotation matrix conversion"""
    q0, q1, q2, q3 = q

    return np.array([
        [1 - 2 * (q2 * q2 + q3 * q3), 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)],
        [2 * (q1 * q2 + q0 * q3), 1 - 2 * (q1 * q1 + q3 * q3), 2 * (q2 * q3 - q0 * q1)],
        [2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), 1 - 2 * (q1 * q1 + q2 * q2)]
    ])


@nb.njit(fastmath=True, cache=True, parallel=True)
def transform_vertices(vertices, R):
    """Parallel vertex transformation"""
    n = len(vertices)
    transformed = np.empty((n, 3), dtype=np.float64)

    for i in nb.prange(n):
        transformed[i] = R @ vertices[i]

    return transformed


# ============================================================================
# SIMULATOR CLASS
# ============================================================================

class EulerSimulator:
    def __init__(self, obj_file, w0, I1, I2, I3, dt=0.005, t_end=20):
        # Load object
        self.vertices, self.face_indices = load_obj_file(obj_file)

        # Parameters
        self.w0 = w0
        self.I1, self.I2, self.I3 = I1, I2, I3
        self.dt = dt
        self.t_end = t_end

        # Initial quaternion (identity)
        q0 = np.array([1.0, 0.0, 0.0, 0.0])

        # Run simulation
        print(f"\nSimulating Euler's equations...")
        print(f"  I = [{I1}, {I2}, {I3}]")
        print(f"  w0 = [{w0[0]:.2f}, {w0[1]:.2f}, {w0[2]:.2f}] rad/s")
        print(f"  dt = {dt}s, duration = {t_end}s")

        n_steps = int(t_end / dt)

        start_time = time.time()
        self.angular_velocities, self.quaternions = simulate(
            w0, q0, n_steps, dt, I1, I2, I3
        )
        elapsed = time.time() - start_time

        print(f"\n✓ Simulation complete!")
        print(f"  Steps: {n_steps:,}")
        print(f"  Time: {elapsed:.3f}s")
        print(f"  Speed: {n_steps / elapsed:,.0f} steps/second")

        # Pre-compute rotation matrices for animation (major speedup)
        print("\nPre-computing rotation matrices...")
        start_time = time.time()
        self.rotation_matrices = np.array([
            quaternion_to_matrix(q) for q in self.quaternions
        ])
        print(f"Done in {time.time() - start_time:.3f}s")

        # Setup dual plot
        self.fig = plt.figure(figsize=(16, 7))
        self.ax3d = self.fig.add_subplot(121, projection='3d')
        self.ax_graph = self.fig.add_subplot(122)

        # Graph setup
        self.graph_history = 200  # Show last N frames
        self.ax_graph.set_xlim(0, self.graph_history * dt)

        max_w = np.max(np.abs(self.angular_velocities)) * 2.0
        self.ax_graph.set_ylim(-max_w, max_w)
        self.ax_graph.set_xlabel('Time (s)', fontsize=10)
        self.ax_graph.set_ylabel('Angular Velocity (rad/s)', fontsize=10)
        self.ax_graph.set_title('Angular Velocity vs Time', fontsize=12, fontweight='bold')
        self.ax_graph.grid(True, alpha=0.3)

        self.line_w1, = self.ax_graph.plot([], [], 'r-', linewidth=2, label='ω₁')
        self.line_w2, = self.ax_graph.plot([], [], 'g-', linewidth=2, label='ω₂')
        self.line_w3, = self.ax_graph.plot([], [], 'b-', linewidth=2, label='ω₃')
        self.line_mag, = self.ax_graph.plot([], [], 'k--', linewidth=1.5, label='|ω|', alpha=0.7)
        self.ax_graph.legend(loc='upper right', fontsize=9)

        # Current time marker
        self.time_line = self.ax_graph.axvline(x=0, color='orange', linewidth=2, alpha=0.5)

    def update(self, frame):
        """Optimized animation update"""
        # === 3D Object ===
        self.ax3d.clear()

        # Transform vertices (using pre-computed matrix)
        R = self.rotation_matrices[frame]
        transformed = transform_vertices(self.vertices, R)

        # Create faces
        faces_3d = []
        for face_idx in self.face_indices:
            face_vertices = [transformed[i] for i in face_idx]
            faces_3d.append(face_vertices)

        # Render object
        poly = Poly3DCollection(faces_3d, alpha=0.8,
                                facecolors='cyan', edgecolors='navy', linewidths=0.5)
        self.ax3d.add_collection3d(poly)

        w = self.angular_velocities[frame]
        w_norm = np.linalg.norm(w)

        # Axis setup
        limit = 1.0
        self.ax3d.set_xlim([-limit, limit])
        self.ax3d.set_ylim([-limit, limit])
        self.ax3d.set_zlim([-limit, limit])
        self.ax3d.set_xlabel('X', fontsize=9)
        self.ax3d.set_ylabel('Y', fontsize=9)
        self.ax3d.set_zlabel('Z', fontsize=9)
        self.ax3d.set_title(f"Euler's Equations\nt = {frame * self.dt:.2f}s | |ω| = {w_norm:.2f} rad/s",
                            fontsize=12, fontweight='bold')

        # === Real-time Graph ===
        start_idx = max(0, frame - self.graph_history)
        end_idx = frame + 1

        time_window = np.arange(start_idx, end_idx) * self.dt
        w_window = self.angular_velocities[start_idx:end_idx]

        # Shift time to show "moving window"
        if frame > self.graph_history:
            time_shifted = time_window - time_window[0]
        else:
            time_shifted = time_window

        self.line_w1.set_data(time_shifted, w_window[:, 0])
        self.line_w2.set_data(time_shifted, w_window[:, 1])
        self.line_w3.set_data(time_shifted, w_window[:, 2])

        w_magnitude = np.linalg.norm(w_window, axis=1)
        self.line_mag.set_data(time_shifted, w_magnitude)

        # Update time marker
        if frame > self.graph_history:
            self.time_line.set_xdata([self.graph_history * self.dt])
        else:
            self.time_line.set_xdata([frame * self.dt])

        return poly, self.line_w1, self.line_w2, self.line_w3, self.line_mag

    def animate(self, skip_frames=1):
        """Create animation with frame skipping for smoothness"""
        frames = range(0, len(self.quaternions), skip_frames)

        anim = FuncAnimation(self.fig, self.update,
                             frames=frames,
                             interval=20,
                             blit=False,
                             repeat=True)

        plt.tight_layout()
        plt.show()

        return anim


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("ULTRA-OPTIMIZED EULER'S EQUATIONS SIMULATOR")
    print("=" * 70)

    # ========== CONFIGURATION ==========

    # OBJ file path
    if len(sys.argv) > 1:
        obj_file = sys.argv[1]
    else:
        obj_file = "tennis_racket.obj"  # Default file
        print(f"\nUsage: python {sys.argv[0]} <tennis_racket.obj>")
        print(f"Using default: {obj_file}\n")

    # Initial angular velocity [w1, w2, w3] in rad/s
    w0 = np.array([0.1, 5.0, 0.3])

    # Principal moments of inertia
    I1, I2, I3 = 1.0, 2.0, 3.0

    # Time parameters
    dt = 0.005  # Small timestep for accuracy
    t_end = 20  # Simulation duration

    # ========== RUN SIMULATION ==========

    try:
        sim = EulerSimulator(obj_file, w0, I1, I2, I3, dt=dt, t_end=t_end)
        sim.animate(skip_frames=2)  # Skip frames for smoother animation

    except FileNotFoundError:
        print(f"\n❌ Error: Could not find '{obj_file}'")
        print("\nPlease provide a valid .obj file:")
        print(f"  python {sys.argv[0]} your_model.obj")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)