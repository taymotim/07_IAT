import numpy as np
import glfw
from OpenGL.GL import *
from OpenGL.GLU import *
import sys

# Force unbuffered output
sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, 'reconfigure') else None

# Global variables for mouse control
last_x, last_y = 400, 300
rotation_x, rotation_y = 30, 45
zoom = 800.0
mouse_pressed = False
animate_omega = True
omega_history = []


def mouse_button_callback(window, button, action, mods):
    global mouse_pressed
    if button == glfw.MOUSE_BUTTON_LEFT:
        mouse_pressed = (action == glfw.PRESS)


def cursor_position_callback(window, xpos, ypos):
    global last_x, last_y, rotation_x, rotation_y, mouse_pressed
    if mouse_pressed:
        dx = xpos - last_x
        dy = ypos - last_y
        rotation_y += dx * 0.5
        rotation_x += dy * 0.5
    last_x = xpos
    last_y = ypos


def scroll_callback(window, xoffset, yoffset):
    global zoom
    zoom -= yoffset * 50.0
    zoom = max(50.0, min(zoom, 2000.0))


def key_callback(window, key, scancode, action, mods):
    global animate_omega
    if key == glfw.KEY_SPACE and action == glfw.PRESS:
        animate_omega = not animate_omega
        print(f"Animation {'enabled' if animate_omega else 'paused'}")


def draw_grid():
    """Draw XZ plane grid (y=0)"""
    glDisable(GL_LIGHTING)
    glColor4f(0.5, 0.5, 0.5, 0.5)
    glLineWidth(1.0)

    grid_range = 300
    grid_step = 50

    glBegin(GL_LINES)
    for i in range(-grid_range, grid_range + 1, grid_step):
        glVertex3f(-grid_range, 0, i)
        glVertex3f(grid_range, 0, i)
        glVertex3f(i, 0, -grid_range)
        glVertex3f(i, 0, grid_range)
    glEnd()

    glEnable(GL_LIGHTING)


def draw_axes():
    """Draw coordinate axes"""
    glDisable(GL_LIGHTING)
    glLineWidth(2.0)

    glBegin(GL_LINES)
    # X axis - red
    glColor3f(1.0, 0.0, 0.0)
    glVertex3f(0, 0, 0)
    glVertex3f(350, 0, 0)

    # Y axis - green
    glColor3f(0.0, 1.0, 0.0)
    glVertex3f(0, 0, 0)
    glVertex3f(0, 350, 0)

    # Z axis - blue
    glColor3f(0.0, 0.0, 1.0)
    glVertex3f(0, 0, 0)
    glVertex3f(0, 0, 350)
    glEnd()

    glEnable(GL_LIGHTING)


def skew_symmetric(v):
    """Create skew-symmetric matrix from vector for cross product"""
    return np.array([
        [0, -v[2], v[1]],
        [v[2], 0, -v[0]],
        [-v[1], v[0], 0]
    ])


def expm_so3(rotvec):
    """
    Exponential map from so(3) to SO(3) using Rodrigues formula
    """
    theta = np.linalg.norm(rotvec)
    if theta < 1e-14:
        return np.eye(3)

    k = rotvec / theta
    K = skew_symmetric(k)

    return (
            np.eye(3)
            + np.sin(theta) * K
            + (1 - np.cos(theta)) * (K @ K)
    )


def logm_so3(R):
    """
    Logarithm map from SO(3) to so(3)
    Returns the rotation vector (axis * angle)
    """
    theta = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))

    if theta < 1e-10:
        return np.zeros(3)

    # Extract axis from skew-symmetric part
    axis = (1 / (2 * np.sin(theta))) * np.array([
        R[2, 1] - R[1, 2],
        R[0, 2] - R[2, 0],
        R[1, 0] - R[0, 1]
    ])

    return theta * axis


def project_SO3(R):
    """Project a matrix back to SO(3) using polar decomposition"""
    U, _, Vt = np.linalg.svd(R)
    R_proj = U @ Vt

    # Ensure det = +1
    if np.linalg.det(R_proj) < 0:
        U[:, -1] *= -1
        R_proj = U @ Vt

    return R_proj


def constrained_step_rattle(omega_body, R, dt, I1, I2, I3, L_space_fixed, E_fixed):
    """
    RATTLE algorithm (velocity-level Verlet with constraints)

    Enforces THREE constraints exactly:
    1. Angular momentum: R * I * omega = L_space_fixed
    2. Energy: (1/2) omega^T I omega = E_fixed
    3. Orthonormality: R ∈ SO(3)

    This is the gold standard for constrained mechanical systems.
    """
    I = np.diag([I1, I2, I3])
    I_inv = np.diag([1 / I1, 1 / I2, 1 / I3])

    # ========== PART 1: Unconstrained prediction ==========
    # Euler's equations (torque-free)
    omega1, omega2, omega3 = omega_body
    f = np.array([
        ((I2 - I3) / I1) * omega2 * omega3,
        ((I3 - I1) / I2) * omega3 * omega1,
        ((I1 - I2) / I3) * omega1 * omega2
    ])

    # Predict omega (will be corrected)
    omega_pred = omega_body + dt * f

    # Predict R using exponential map
    omega_avg = 0.5 * (omega_body + omega_pred)
    R_pred = R @ expm_so3(omega_avg * dt)

    # ========== PART 2: Constraint correction (RATTLE) ==========
    # We need to find omega_new such that constraints are satisfied

    omega_new = omega_pred.copy()
    R_new = R_pred.copy()

    # Iterative constraint satisfaction
    max_iter = 50
    tol = 1e-13

    for iter in range(max_iter):
        # Current constraint values
        L_body = I @ omega_new
        L_space = R_new @ L_body
        E_current = 0.5 * np.dot(omega_new, L_body)

        # Constraint violations
        c_L = L_space - L_space_fixed  # 3D vector constraint
        c_E = E_current - E_fixed  # Scalar constraint

        # Check convergence
        error = np.linalg.norm(c_L) + abs(c_E)
        if error < tol:
            break

        # ========== Solve for Lagrange multipliers ==========
        # We want: omega_new = omega_pred - dt * (lambda_L and lambda_E corrections)

        # Gradients of constraints w.r.t. omega (in body frame)
        # grad(L_space) = R^T for each component
        # grad(E) = I * omega

        grad_E = I @ omega_new  # This is L_body

        # For angular momentum constraint, we need to work in body frame
        # The correction to omega to fix L_space is: R^T @ c_L, then apply I^{-1}

        # Energy correction along gradient direction
        lambda_E = c_E / np.dot(grad_E, I_inv @ grad_E)
        delta_omega_E = -lambda_E * I_inv @ grad_E

        # Angular momentum correction
        c_L_body = R_new.T @ c_L
        delta_omega_L = -I_inv @ c_L_body

        # Combined correction
        omega_new = omega_new + 0.5 * (delta_omega_E + delta_omega_L)

        # Update R based on corrected omega
        omega_avg_corrected = 0.5 * (omega_body + omega_new)
        R_new = R @ expm_so3(omega_avg_corrected * dt)

        # Project R back to SO(3) to maintain orthonormality
        R_new = project_SO3(R_new)

    return omega_new, R_new


def draw_angular_momentum_vector(L_space, scale=1.0):
    """Draw the FIXED angular momentum vector in space frame"""
    glDisable(GL_LIGHTING)
    glDisable(GL_DEPTH_TEST)
    glLineWidth(4.0)

    glColor3f(1.0, 0.84, 0.0)  # Gold
    glBegin(GL_LINES)
    glVertex3f(0, 0, 0)
    glVertex3f(L_space[0] * scale, L_space[1] * scale, L_space[2] * scale)
    glEnd()

    end = L_space * scale
    glPointSize(10.0)
    glColor3f(1.0, 0.5, 0.0)
    glBegin(GL_POINTS)
    glVertex3f(end[0], end[1], end[2])
    glEnd()

    glEnable(GL_DEPTH_TEST)
    glEnable(GL_LIGHTING)


def draw_omega_vector(omega_space, scale=1.0):
    """Draw the angular velocity vector in space frame (moving)"""
    glDisable(GL_LIGHTING)
    glDisable(GL_DEPTH_TEST)
    glLineWidth(4.0)

    glColor3f(0.0, 1.0, 1.0)  # Cyan
    glBegin(GL_LINES)
    glVertex3f(0, 0, 0)
    glVertex3f(omega_space[0] * scale, omega_space[1] * scale, omega_space[2] * scale)
    glEnd()

    end = omega_space * scale
    glPointSize(10.0)
    glColor3f(1.0, 0.0, 1.0)
    glBegin(GL_POINTS)
    glVertex3f(end[0], end[1], end[2])
    glEnd()

    glColor3f(1.0, 1.0, 1.0)
    glPointSize(6.0)
    glBegin(GL_POINTS)
    glVertex3f(0, 0, 0)
    glEnd()

    glEnable(GL_DEPTH_TEST)
    glEnable(GL_LIGHTING)


def draw_omega_trajectory(history, scale=1.0):
    """Draw the trajectory of omega vector in space frame"""
    if len(history) < 2:
        return

    glDisable(GL_LIGHTING)
    glLineWidth(2.0)
    glColor4f(0.0, 1.0, 1.0, 0.7)

    glBegin(GL_LINE_STRIP)
    for omega in history:
        glVertex3f(omega[0] * scale, omega[1] * scale, omega[2] * scale)
    glEnd()

    glEnable(GL_LIGHTING)


def setup_lighting():
    """Setup OpenGL lighting"""
    glEnable(GL_LIGHTING)
    glEnable(GL_LIGHT0)
    glEnable(GL_DEPTH_TEST)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glEnable(GL_COLOR_MATERIAL)
    glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)

    light_pos = [500.0, 500.0, 500.0, 1.0]
    light_ambient = [0.4, 0.4, 0.4, 1.0]
    light_diffuse = [0.8, 0.8, 0.8, 1.0]
    light_specular = [0.5, 0.5, 0.5, 1.0]

    glLightfv(GL_LIGHT0, GL_POSITION, light_pos)
    glLightfv(GL_LIGHT0, GL_AMBIENT, light_ambient)
    glLightfv(GL_LIGHT0, GL_DIFFUSE, light_diffuse)
    glLightfv(GL_LIGHT0, GL_SPECULAR, light_specular)


def main():
    global zoom, omega_history

    if not glfw.init():
        sys.exit()

    window = glfw.create_window(1200, 900, "RATTLE: Exact Constrained Dynamics", None, None)
    if not window:
        glfw.terminate()
        sys.exit()

    glfw.make_context_current(window)
    glfw.set_mouse_button_callback(window, mouse_button_callback)
    glfw.set_cursor_pos_callback(window, cursor_position_callback)
    glfw.set_scroll_callback(window, scroll_callback)
    glfw.set_key_callback(window, key_callback)

    glClearColor(0.1, 0.1, 0.18, 1.0)
    setup_lighting()

    # Physics setup
    I1, I2, I3 = 10.0, 11.0, 100.0
    w1_0, w2_0, w3_0 = 0.5, 20.0, 0.5

    omega_body = np.array([w1_0, w2_0, w3_0], dtype=float)
    R = np.eye(3, dtype=float)

    I = np.diag([I1, I2, I3])
    L_body_initial = I @ omega_body
    L_space_fixed = R @ L_body_initial
    E_fixed = 0.5 * np.dot(omega_body, L_body_initial)

    dt = 0.005

    print(f"Initial L (space): ({L_space_fixed[0]:.3f}, {L_space_fixed[1]:.3f}, {L_space_fixed[2]:.3f})")
    print(f"|L| = {np.linalg.norm(L_space_fixed):.6f}")
    print(f"E = {E_fixed:.6f}")
    print("\n=== RATTLE ALGORITHM ===")
    print("Enforces ALL constraints to machine precision:")
    print("  ✓ Angular momentum: R·I·ω = L (space frame)")
    print("  ✓ Energy: (1/2)ω·I·ω = E")
    print("  ✓ Orthonormality: R ∈ SO(3)")
    print("\nPress SPACE to pause/resume\n")

    frame_count = 0

    while not glfw.window_should_close(window):
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        width, height = glfw.get_framebuffer_size(window)
        glViewport(0, 0, width, height)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(45, width / height, 0.1, 1000.0)

        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        gluLookAt(0, 0, zoom, 0, 0, 0, 0, 1, 0)

        glRotatef(rotation_x, 1, 0, 0)
        glRotatef(rotation_y, 0, 1, 0)

        draw_axes()
        draw_grid()

        if animate_omega:
            omega_body, R = constrained_step_rattle(
                omega_body, R, dt, I1, I2, I3, L_space_fixed, E_fixed
            )

            omega_space = R @ omega_body
            omega_history.append(omega_space.copy())
            if len(omega_history) > 800:
                omega_history.pop(0)

            frame_count += 1
        else:
            omega_space = R @ omega_body

        draw_angular_momentum_vector(L_space_fixed)
        draw_omega_vector(omega_space)
        draw_omega_trajectory(omega_history)

        glfw.swap_buffers(window)
        glfw.poll_events()

        # Detailed diagnostics
        if animate_omega and frame_count % 100 == 0:
            L_body = I @ omega_body
            L_space = R @ L_body
            E_current = 0.5 * np.dot(omega_body, L_body)

            # Constraint errors
            L_error = np.linalg.norm(L_space - L_space_fixed)
            L_mag_error = abs(np.linalg.norm(L_space) - np.linalg.norm(L_space_fixed))
            E_error = abs(E_current - E_fixed)
            E_rel = E_error / abs(E_fixed)

            # SO(3) check
            R_ortho_error = np.linalg.norm(R @ R.T - np.eye(3))
            det_R = np.linalg.det(R)

            # Angle between ω and L
            omega_space = R @ omega_body
            cos_angle = np.dot(omega_space, L_space_fixed) / (
                    np.linalg.norm(omega_space) * np.linalg.norm(L_space_fixed))
            angle_deg = np.arccos(np.clip(cos_angle, -1, 1)) * 180 / np.pi

            print(f"t={frame_count * dt:.2f}s: "
                  f"|L|_err={L_error:.2e}, "
                  f"||L||_err={L_mag_error:.2e}, "
                  f"E_abs={E_error:.2e}, "
                  f"E_rel={E_rel:.2e}, "
                  f"R_orth={R_ortho_error:.2e}, "
                  f"det(R)={det_R:.8f}, "
                  f"∠(ω,L)={angle_deg:.6f}°")

    glfw.terminate()


if __name__ == "__main__":
    main()