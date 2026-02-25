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

# For the 2D projection graphs
projection_history = []  # List of (time, distance, angle) tuples
angular_velocity_history = []  # List of (time, angular_velocity) tuples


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
    """
    I = np.diag([I1, I2, I3])
    I_inv = np.diag([1 / I1, 1 / I2, 1 / I3])

    # Unconstrained prediction
    omega1, omega2, omega3 = omega_body
    f = np.array([
        ((I2 - I3) / I1) * omega2 * omega3,
        ((I3 - I1) / I2) * omega3 * omega1,
        ((I1 - I2) / I3) * omega1 * omega2
    ])

    omega_pred = omega_body + dt * f
    omega_avg = 0.5 * (omega_body + omega_pred)
    R_pred = R @ expm_so3(omega_avg * dt)

    # Constraint correction
    omega_new = omega_pred.copy()
    R_new = R_pred.copy()

    max_iter = 50
    tol = 1e-13

    for iter in range(max_iter):
        L_body = I @ omega_new
        L_space = R_new @ L_body
        E_current = 0.5 * np.dot(omega_new, L_body)

        c_L = L_space - L_space_fixed
        c_E = E_current - E_fixed

        error = np.linalg.norm(c_L) + abs(c_E)
        if error < tol:
            break

        grad_E = I @ omega_new
        lambda_E = c_E / np.dot(grad_E, I_inv @ grad_E)
        delta_omega_E = -lambda_E * I_inv @ grad_E

        c_L_body = R_new.T @ c_L
        delta_omega_L = -I_inv @ c_L_body

        omega_new = omega_new + 0.5 * (delta_omega_E + delta_omega_L)

        omega_avg_corrected = 0.5 * (omega_body + omega_new)
        R_new = R @ expm_so3(omega_avg_corrected * dt)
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


def draw_angular_velocity_graph(width, height, history, current_time):
    """
    Draw 2D graph showing the angular velocity (dθ/dt) of ω around L-axis.
    This measures how fast the precession is happening.
    """
    # CRITICAL: Set viewport and disable all 3D features
    glViewport(0, 0, width, height)
    glDisable(GL_LIGHTING)
    glDisable(GL_DEPTH_TEST)

    # Setup pure 2D orthographic projection
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    glOrtho(0, width, 0, height, -1, 1)

    glMatrixMode(GL_MODELVIEW)
    glLoadIdentity()

    # Draw background
    glClearColor(0.05, 0.05, 0.1, 1.0)

    # Time window: show last 10 seconds
    time_window = 10.0
    time_start = max(0, current_time - time_window)

    # Find max angular velocity for scaling
    if len(history) > 0:
        ang_vels = [abs(av) for t, av in history if t >= time_start]
        if ang_vels:
            max_ang_vel = max(ang_vels) * 1.2
            if max_ang_vel < 0.1:
                max_ang_vel = 1.0
        else:
            max_ang_vel = 1.0
    else:
        max_ang_vel = 1.0

    margin_left = 60
    margin_right = 20
    margin_bottom = 40
    margin_top = 40

    graph_width = width - margin_left - margin_right
    graph_height = height - margin_bottom - margin_top

    # Draw background grid
    glColor3f(0.2, 0.2, 0.25)
    glLineWidth(1.0)

    glBegin(GL_LINES)
    # Horizontal grid lines
    for i in range(6):
        y = margin_bottom + graph_height * (i / 5.0)
        glVertex2f(margin_left, y)
        glVertex2f(width - margin_right, y)

    # Vertical grid lines
    for i in range(11):
        x = margin_left + graph_width * (i / 10.0)
        glVertex2f(x, margin_bottom)
        glVertex2f(x, height - margin_top)
    glEnd()

    # Draw axes
    glColor3f(0.8, 0.8, 0.8)
    glLineWidth(3.0)
    glBegin(GL_LINES)
    # Y-axis
    glVertex2f(margin_left, margin_bottom)
    glVertex2f(margin_left, height - margin_top)
    # X-axis
    glVertex2f(margin_left, margin_bottom)
    glVertex2f(width - margin_right, margin_bottom)
    glEnd()

    # Draw zero line (reference)
    glColor3f(0.4, 0.4, 0.4)
    glLineWidth(1.0)
    y_zero = margin_bottom + graph_height * 0.5
    glBegin(GL_LINES)
    glVertex2f(margin_left, y_zero)
    glVertex2f(width - margin_right, y_zero)
    glEnd()

    # Draw the angular velocity curve if we have data
    if len(history) > 1:
        glColor3f(1.0, 0.5, 0.0)  # Orange
        glLineWidth(3.0)

        glBegin(GL_LINE_STRIP)
        for t, ang_vel in history:
            if t >= time_start:
                # Map time to x position
                x_norm = (t - time_start) / time_window
                x = margin_left + x_norm * graph_width

                # Map angular velocity to y position (centered)
                y_norm = (ang_vel / max_ang_vel) * 0.5 + 0.5
                y = margin_bottom + y_norm * graph_height

                glVertex2f(x, y)
        glEnd()

        # Draw current position marker
        if history:
            t_last, av_last = history[-1]
            if t_last >= time_start:
                x_norm = (t_last - time_start) / time_window
                x = margin_left + x_norm * graph_width
                y_norm = (av_last / max_ang_vel) * 0.5 + 0.5
                y = margin_bottom + y_norm * graph_height

                glColor3f(1.0, 0.0, 0.0)  # Red
                glPointSize(10.0)
                glBegin(GL_POINTS)
                glVertex2f(x, y)
                glEnd()

    # Draw title bar
    glColor4f(0.1, 0.1, 0.15, 1.0)
    glBegin(GL_QUADS)
    glVertex2f(0, height - 35)
    glVertex2f(width, height - 35)
    glVertex2f(width, height)
    glVertex2f(0, height)
    glEnd()

    # Title decoration
    glColor3f(1.0, 0.5, 0.0)
    glLineWidth(3.0)
    glBegin(GL_LINES)
    glVertex2f(10, height - 17)
    glVertex2f(width - 10, height - 17)
    glEnd()

    # Re-enable for next frame
    glEnable(GL_DEPTH_TEST)


def draw_2d_projection_graph(width, height, history, current_time):
    """
    Draw 2D graph showing distance from ω to L-axis over time.
    """
    # CRITICAL: Set viewport and disable all 3D features
    glViewport(0, 0, width, height)
    glDisable(GL_LIGHTING)
    glDisable(GL_DEPTH_TEST)

    # Setup pure 2D orthographic projection
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    glOrtho(0, width, 0, height, -1, 1)

    glMatrixMode(GL_MODELVIEW)
    glLoadIdentity()

    # Draw background
    glClearColor(0.05, 0.05, 0.1, 1.0)

    # Time window: show last 10 seconds
    time_window = 10.0
    time_start = max(0, current_time - time_window)

    # Find max distance for scaling
    if len(history) > 0:
        distances = [d for t, d, a in history if t >= time_start]
        if distances:
            max_dist = max(distances) * 1.2
            if max_dist < 0.1:
                max_dist = 1.0
        else:
            max_dist = 1.0
    else:
        max_dist = 1.0

    margin_left = 60
    margin_right = 20
    margin_bottom = 40
    margin_top = 40

    graph_width = width - margin_left - margin_right
    graph_height = height - margin_bottom - margin_top

    # Draw background grid
    glColor3f(0.2, 0.2, 0.25)
    glLineWidth(1.0)

    glBegin(GL_LINES)
    # Horizontal grid lines
    for i in range(6):
        y = margin_bottom + graph_height * (i / 5.0)
        glVertex2f(margin_left, y)
        glVertex2f(width - margin_right, y)

    # Vertical grid lines
    for i in range(11):
        x = margin_left + graph_width * (i / 10.0)
        glVertex2f(x, margin_bottom)
        glVertex2f(x, height - margin_top)
    glEnd()

    # Draw axes
    glColor3f(0.8, 0.8, 0.8)
    glLineWidth(3.0)
    glBegin(GL_LINES)
    # Y-axis
    glVertex2f(margin_left, margin_bottom)
    glVertex2f(margin_left, height - margin_top)
    # X-axis
    glVertex2f(margin_left, margin_bottom)
    glVertex2f(width - margin_right, margin_bottom)
    glEnd()

    # Draw the wave if we have data
    if len(history) > 1:
        glColor3f(0.0, 1.0, 1.0)  # Cyan
        glLineWidth(3.0)

        glBegin(GL_LINE_STRIP)
        for t, distance, angle in history:
            if t >= time_start:
                # Map time to x position
                x_norm = (t - time_start) / time_window
                x = margin_left + x_norm * graph_width

                # Map distance to y position
                y_norm = distance / max_dist
                y = margin_bottom + y_norm * graph_height

                glVertex2f(x, y)
        glEnd()

        # Draw current position marker
        if history:
            t_last, d_last, a_last = history[-1]
            if t_last >= time_start:
                x_norm = (t_last - time_start) / time_window
                x = margin_left + x_norm * graph_width
                y_norm = d_last / max_dist
                y = margin_bottom + y_norm * graph_height

                glColor3f(1.0, 0.0, 1.0)  # Magenta
                glPointSize(10.0)
                glBegin(GL_POINTS)
                glVertex2f(x, y)
                glEnd()

    # Draw title bar
    glColor4f(0.1, 0.1, 0.15, 1.0)
    glBegin(GL_QUADS)
    glVertex2f(0, height - 35)
    glVertex2f(width, height - 35)
    glVertex2f(width, height)
    glVertex2f(0, height)
    glEnd()

    # Title decoration
    glColor3f(0.0, 1.0, 1.0)
    glLineWidth(3.0)
    glBegin(GL_LINES)
    glVertex2f(10, height - 17)
    glVertex2f(width - 10, height - 17)
    glEnd()

    # Re-enable for next frame
    glEnable(GL_DEPTH_TEST)
    """
    Draw 2D graph showing distance from ω to L-axis over time.
    """
    # CRITICAL: Set viewport and disable all 3D features
    glViewport(0, 0, width, height)
    glDisable(GL_LIGHTING)
    glDisable(GL_DEPTH_TEST)

    # Setup pure 2D orthographic projection
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    glOrtho(0, width, 0, height, -1, 1)

    glMatrixMode(GL_MODELVIEW)
    glLoadIdentity()

    # Draw background
    glClearColor(0.05, 0.05, 0.1, 1.0)

    # Time window: show last 10 seconds
    time_window = 10.0
    time_start = max(0, current_time - time_window)

    # Find max distance for scaling
    if len(history) > 0:
        distances = [d for t, d, a in history if t >= time_start]
        if distances:
            max_dist = max(distances) * 1.2
            if max_dist < 0.1:
                max_dist = 1.0
        else:
            max_dist = 1.0
    else:
        max_dist = 1.0

    margin_left = 60
    margin_right = 20
    margin_bottom = 40
    margin_top = 40

    graph_width = width - margin_left - margin_right
    graph_height = height - margin_bottom - margin_top

    # Draw background grid
    glColor3f(0.2, 0.2, 0.25)
    glLineWidth(1.0)

    glBegin(GL_LINES)
    # Horizontal grid lines
    for i in range(6):
        y = margin_bottom + graph_height * (i / 5.0)
        glVertex2f(margin_left, y)
        glVertex2f(width - margin_right, y)

    # Vertical grid lines
    for i in range(11):
        x = margin_left + graph_width * (i / 10.0)
        glVertex2f(x, margin_bottom)
        glVertex2f(x, height - margin_top)
    glEnd()

    # Draw axes
    glColor3f(0.8, 0.8, 0.8)
    glLineWidth(3.0)
    glBegin(GL_LINES)
    # Y-axis
    glVertex2f(margin_left, margin_bottom)
    glVertex2f(margin_left, height - margin_top)
    # X-axis
    glVertex2f(margin_left, margin_bottom)
    glVertex2f(width - margin_right, margin_bottom)
    glEnd()

    # Draw the wave if we have data
    if len(history) > 1:
        glColor3f(0.0, 1.0, 1.0)  # Cyan
        glLineWidth(3.0)

        glBegin(GL_LINE_STRIP)
        for t, distance, angle in history:
            if t >= time_start:
                # Map time to x position
                x_norm = (t - time_start) / time_window
                x = margin_left + x_norm * graph_width

                # Map distance to y position
                y_norm = distance / max_dist
                y = margin_bottom + y_norm * graph_height

                glVertex2f(x, y)
        glEnd()

        # Draw current position marker
        if history:
            t_last, d_last, a_last = history[-1]
            if t_last >= time_start:
                x_norm = (t_last - time_start) / time_window
                x = margin_left + x_norm * graph_width
                y_norm = d_last / max_dist
                y = margin_bottom + y_norm * graph_height

                glColor3f(1.0, 0.0, 1.0)  # Magenta
                glPointSize(10.0)
                glBegin(GL_POINTS)
                glVertex2f(x, y)
                glEnd()

    # Draw title bar
    glColor4f(0.1, 0.1, 0.15, 1.0)
    glBegin(GL_QUADS)
    glVertex2f(0, height - 35)
    glVertex2f(width, height - 35)
    glVertex2f(width, height)
    glVertex2f(0, height)
    glEnd()

    # Title decoration
    glColor3f(0.0, 1.0, 1.0)
    glLineWidth(3.0)
    glBegin(GL_LINES)
    glVertex2f(10, height - 17)
    glVertex2f(width - 10, height - 17)
    glEnd()

    # Re-enable for next frame
    glEnable(GL_DEPTH_TEST)


def main():
    global zoom, omega_history, projection_history, angular_velocity_history

    if not glfw.init():
        sys.exit()

    # Create three windows
    window_3d = glfw.create_window(900, 900, "3D View: Angular Momentum & Velocity", None, None)
    if not window_3d:
        glfw.terminate()
        sys.exit()

    glfw.set_window_pos(window_3d, 100, 100)

    window_2d_distance = glfw.create_window(800, 350, "Distance from L-axis vs Time", None, None)
    if not window_2d_distance:
        glfw.destroy_window(window_3d)
        glfw.terminate()
        sys.exit()

    glfw.set_window_pos(window_2d_distance, 100, 1050)

    window_2d_angular_vel = glfw.create_window(800, 350, "Angular Velocity (dθ/dt) around L-axis", None, None)
    if not window_2d_angular_vel:
        glfw.destroy_window(window_3d)
        glfw.destroy_window(window_2d_distance)
        glfw.terminate()
        sys.exit()

    glfw.set_window_pos(window_2d_angular_vel, 950, 1050)

    # Setup callbacks for 3D window
    glfw.make_context_current(window_3d)
    glfw.set_mouse_button_callback(window_3d, mouse_button_callback)
    glfw.set_cursor_pos_callback(window_3d, cursor_position_callback)
    glfw.set_scroll_callback(window_3d, scroll_callback)
    glfw.set_key_callback(window_3d, key_callback)

    glClearColor(0.1, 0.1, 0.18, 1.0)
    setup_lighting()

    # Physics setup
    I1, I2, I3 = 100.0, 200.0, 300.0
    w1_0, w2_0, w3_0 = 0.3, 20.0, 0.3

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
    print("\nPress SPACE to pause/resume")
    print("Window 1 (top): 3D visualization")
    print("Window 2 (bottom-left): Distance from L-axis (cyan)")
    print("Window 3 (bottom-right): Angular velocity around L (orange)\n")

    frame_count = 0
    current_time = 0.0
    last_angle = None

    while not glfw.window_should_close(window_3d) and \
            not glfw.window_should_close(window_2d_distance) and \
            not glfw.window_should_close(window_2d_angular_vel):

        # ========== Update Physics ==========
        if animate_omega:
            omega_body, R = constrained_step_rattle(
                omega_body, R, dt, I1, I2, I3, L_space_fixed, E_fixed
            )

            omega_space = R @ omega_body
            omega_history.append(omega_space.copy())
            if len(omega_history) > 3000:
                omega_history.pop(0)

            # Calculate perpendicular distance
            L_norm = L_space_fixed / np.linalg.norm(L_space_fixed)
            omega_parallel = np.dot(omega_space, L_norm) * L_norm
            omega_perp = omega_space - omega_parallel
            distance = np.linalg.norm(omega_perp)

            # Calculate angle in plane perpendicular to L
            if abs(L_norm[0]) < 0.9:
                basis1 = np.cross(L_norm, np.array([1, 0, 0]))
            else:
                basis1 = np.cross(L_norm, np.array([0, 1, 0]))
            basis1 = basis1 / np.linalg.norm(basis1)
            basis2 = np.cross(L_norm, basis1)

            x_coord = np.dot(omega_perp, basis1)
            y_coord = np.dot(omega_perp, basis2)
            angle = np.arctan2(y_coord, x_coord)

            # Calculate angular velocity (dθ/dt)
            if last_angle is not None:
                # Handle angle wrapping
                delta_angle = angle - last_angle
                # Unwrap: if jump is > π, we crossed the boundary
                if delta_angle > np.pi:
                    delta_angle -= 2 * np.pi
                elif delta_angle < -np.pi:
                    delta_angle += 2 * np.pi

                angular_velocity = delta_angle / dt  # radians per second
                angular_velocity_history.append((current_time, angular_velocity))
                if len(angular_velocity_history) > 2000:
                    angular_velocity_history.pop(0)

            last_angle = angle

            projection_history.append((current_time, distance, angle))
            if len(projection_history) > 2000:
                projection_history.pop(0)

            frame_count += 1
            current_time += dt
        else:
            omega_space = R @ omega_body

        # ========== Render 3D Window ==========
        glfw.make_context_current(window_3d)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        width, height = glfw.get_framebuffer_size(window_3d)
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
        draw_angular_momentum_vector(L_space_fixed)
        draw_omega_vector(omega_space)
        draw_omega_trajectory(omega_history)

        glfw.swap_buffers(window_3d)

        # ========== Render Distance Graph ==========
        glfw.make_context_current(window_2d_distance)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        width_2d, height_2d = glfw.get_framebuffer_size(window_2d_distance)
        draw_2d_projection_graph(width_2d, height_2d, projection_history, current_time)

        glfw.swap_buffers(window_2d_distance)

        # ========== Render Angular Velocity Graph ==========
        glfw.make_context_current(window_2d_angular_vel)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        width_ang, height_ang = glfw.get_framebuffer_size(window_2d_angular_vel)
        draw_angular_velocity_graph(width_ang, height_ang, angular_velocity_history, current_time)

        glfw.swap_buffers(window_2d_angular_vel)

        # Poll events for all windows
        glfw.poll_events()

        # Diagnostics
        if animate_omega and frame_count % 100 == 0:
            I_check = np.diag([I1, I2, I3])
            L_body = I_check @ omega_body
            L_space = R @ L_body
            E_current = 0.5 * np.dot(omega_body, L_body)

            L_error = np.linalg.norm(L_space - L_space_fixed)
            E_error = abs(E_current - E_fixed)

            if angular_velocity_history:
                avg_ang_vel = np.mean([av for t, av in angular_velocity_history[-100:]])
                print(f"t={current_time:.2f}s: |L|_err={L_error:.2e}, E_err={E_error:.2e}, "
                      f"avg_ω_prec={avg_ang_vel:.3f} rad/s")
            else:
                print(f"t={current_time:.2f}s: |L|_err={L_error:.2e}, E_err={E_error:.2e}")

    glfw.destroy_window(window_3d)
    glfw.destroy_window(window_2d_distance)
    glfw.destroy_window(window_2d_angular_vel)
    glfw.terminate()


if __name__ == "__main__":
    main()