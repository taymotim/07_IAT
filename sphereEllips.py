import numpy as np
import glfw
from OpenGL.GL import *
from OpenGL.GLU import *
import sys

# Force unbuffered output
sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, 'reconfigure') else None

# Global variables for mouse control
last_x, last_y = 600,450
rotation_x, rotation_y = 30, 45
zoom = 800.0
mouse_pressed = False
animate_omega = True
L_history = []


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


def create_sphere(radius, u_res=50, v_res=50):
    """Generate vertices for a sphere"""
    u = np.linspace(0, 2 * np.pi, u_res)
    v = np.linspace(0, np.pi, v_res)

    vertices = []
    normals = []

    for i in range(len(v)):
        for j in range(len(u)):
            x = radius * np.sin(v[i]) * np.cos(u[j])
            y = radius * np.sin(v[i]) * np.sin(u[j])
            z = radius * np.cos(v[i])
            vertices.append([x, y, z])

            # Normal vector (for sphere, it's just the normalized position)
            nx = np.sin(v[i]) * np.cos(u[j])
            ny = np.sin(v[i]) * np.sin(u[j])
            nz = np.cos(v[i])
            normals.append([nx, ny, nz])

    return np.array(vertices, dtype=np.float32), np.array(normals, dtype=np.float32), u_res, v_res


def create_ellipsoid(a, b, c, u_res=50, v_res=50):
    """Generate vertices and normals for ellipsoid"""
    u = np.linspace(0, 2 * np.pi, u_res)
    v = np.linspace(0, np.pi, v_res)

    vertices = []
    normals = []

    for i in range(len(v)):
        for j in range(len(u)):
            x = a * np.sin(v[i]) * np.cos(u[j])
            y = b * np.sin(v[i]) * np.sin(u[j])
            z = c * np.cos(v[i])
            vertices.append([x, y, z])

            # Normal vector for lighting
            nx = np.sin(v[i]) * np.cos(u[j]) / a
            ny = np.sin(v[i]) * np.sin(u[j]) / b
            nz = np.cos(v[i]) / c
            norm = np.sqrt(nx ** 2 + ny ** 2 + nz ** 2)
            normals.append([nx / norm, ny / norm, nz / norm])

    return np.array(vertices, dtype=np.float32), np.array(normals, dtype=np.float32), u_res, v_res


def find_intersection_sphere_ellipsoid(radius, a, b, c, epsilon=0.001):
    """
    Find intersection curve between sphere and ellipsoid in L-space.
    Sample points on the sphere and check if they satisfy the energy constraint.
    """
    # Use high resolution sampling on sphere
    u = np.linspace(0, 2 * np.pi, 1000)
    v = np.linspace(0, np.pi, 500)
    U, V = np.meshgrid(u, v)

    # Points on angular momentum sphere
    L1 = radius * np.sin(V) * np.cos(U)
    L2 = radius * np.sin(V) * np.sin(U)
    L3 = radius * np.cos(V)

    # Check energy ellipsoid constraint: L1²/a² + L2²/b² + L3²/c² = 1
    ellipsoid_val = (L1 / a) ** 2 + (L2 / b) ** 2 + (L3 / c) ** 2
    on_both = np.abs(ellipsoid_val - 1.0) < epsilon

    intersection_L1 = L1[on_both]
    intersection_L2 = L2[on_both]
    intersection_L3 = L3[on_both]

    points = np.column_stack([intersection_L1, intersection_L2, intersection_L3])
    return points.astype(np.float32)


def draw_surface(vertices, normals, u_res, v_res, color, alpha):
    """Draw surface using triangle strips"""
    if alpha < 1.0:
        glDepthMask(GL_FALSE)

    glDisable(GL_LIGHTING)
    glColor4f(color[0], color[1], color[2], alpha)

    for i in range(v_res - 1):
        glBegin(GL_TRIANGLE_STRIP)
        for j in range(u_res):
            idx1 = i * u_res + j
            idx2 = (i + 1) * u_res + j
            glVertex3fv(vertices[idx1])
            glVertex3fv(vertices[idx2])
        glEnd()

    glEnable(GL_LIGHTING)

    if alpha < 1.0:
        glDepthMask(GL_TRUE)


def draw_intersection_curve(points, color=(1.0, 0.0, 0.0), width=4.0):
    """Draw intersection curve as thick line"""
    if len(points) == 0:
        return

    glDisable(GL_LIGHTING)
    glLineWidth(width)
    glColor4f(color[0], color[1], color[2], 1.0)

    # Sort points to form a continuous curve
    if len(points) > 2:
        centroid = np.mean(points, axis=0)
        centered = points - centroid
        angles = np.arctan2(centered[:, 1], centered[:, 0])
        sorted_indices = np.argsort(angles)
        sorted_points = points[sorted_indices]

        glBegin(GL_LINE_LOOP)
        for point in sorted_points:
            glVertex3fv(point)
        glEnd()
    else:
        glPointSize(4.0)
        glBegin(GL_POINTS)
        for point in points:
            glVertex3fv(point)
        glEnd()

    glEnable(GL_LIGHTING)


def draw_intersection_points(points):
    """Draw intersection points only (no lines)"""
    if len(points) == 0:
        return

    glDisable(GL_LIGHTING)
    glPointSize(2.0)
    glColor4f(1.0, 0.0, 0.0, 1.0)

    glBegin(GL_POINTS)
    for point in points:
        glVertex3fv(point)
    glEnd()

    glEnable(GL_LIGHTING)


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
    """Draw coordinate axes (angular momentum components L1, L2, L3)"""
    glDisable(GL_LIGHTING)
    glLineWidth(2.0)

    glBegin(GL_LINES)
    # L1 axis - red
    glColor3f(1.0, 0.0, 0.0)
    glVertex3f(0, 0, 0)
    glVertex3f(450, 0, 0)

    # L2 axis - green
    glColor3f(0.0, 1.0, 0.0)
    glVertex3f(0, 0, 0)
    glVertex3f(0, 450, 0)

    # L3 axis - blue
    glColor3f(0.0, 0.0, 1.0)
    glVertex3f(0, 0, 0)
    glVertex3f(0, 0, 450)
    glEnd()

    glEnable(GL_LIGHTING)


def rk4_step(omega, dt, I1, I2, I3):
    """RK4 integration for Euler's equations"""
    k1 = euler_equations(omega, I1, I2, I3)
    k2 = euler_equations(omega + 0.5 * dt * k1, I1, I2, I3)
    k3 = euler_equations(omega + 0.5 * dt * k2, I1, I2, I3)
    k4 = euler_equations(omega + dt * k3, I1, I2, I3)
    return omega + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def euler_equations(omega, I1, I2, I3):
    """Euler's equations for torque-free rigid body rotation"""
    w1, w2, w3 = omega
    return np.array([
        ((I2 - I3) / I1) * w2 * w3,
        ((I3 - I1) / I2) * w3 * w1,
        ((I1 - I2) / I3) * w1 * w2
    ])


def draw_L_vector(L, scale=1.0):
    """Draw the angular momentum vector"""
    glDisable(GL_LIGHTING)
    glDisable(GL_DEPTH_TEST)
    glLineWidth(4.0)

    # Angular momentum vector - bright yellow/gold
    glColor3f(1.0, 0.84, 0.0)
    glBegin(GL_LINES)
    glVertex3f(0, 0, 0)
    glVertex3f(L[0] * scale, L[1] * scale, L[2] * scale)
    glEnd()

    # Arrow head
    end = L * scale
    glPointSize(10.0)
    glColor3f(1.0, 0.5, 0.0)  # Orange
    glBegin(GL_POINTS)
    glVertex3f(end[0], end[1], end[2])
    glEnd()

    glEnable(GL_DEPTH_TEST)
    glEnable(GL_LIGHTING)


def draw_L_trajectory(history, scale=1.0):
    """Draw the trajectory of L vector (polhode in body frame)"""
    if len(history) < 2:
        return

    glDisable(GL_LIGHTING)
    glLineWidth(3.0)
    glColor4f(1.0, 0.84, 0.0, 0.8)  # Gold trail

    glBegin(GL_LINE_STRIP)
    for L in history:
        glVertex3f(L[0] * scale, L[1] * scale, L[2] * scale)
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
    global zoom, L_history

    # Initialize GLFW
    if not glfw.init():
        sys.exit()

    window = glfw.create_window(1200, 900, "L-Space: Sphere ∩ Energy Ellipsoid (Body Frame)", None, None)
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

    # Physics parameters
    I1, I2, I3 = 15.0, 20.0, 25.0
    w1_0, w2_0, w3_0 = 0.5, 20.0, 0.5
    omega = np.array([w1_0, w2_0, w3_0], dtype=float) * 0.1
    dt = 0.01

    # Calculate conserved quantities
    L_magnitude = np.sqrt((I1 * w1_0) ** 2 + (I2 * w2_0) ** 2 + (I3 * w3_0) ** 2)
    E = 0.5 * (I1 * w1_0 ** 2 + I2 * w2_0 ** 2 + I3 * w3_0 ** 2)

    # Angular momentum sphere in L-space: L1² + L2² + L3² = |L|²
    scale = 0.1
    sphere_radius = L_magnitude * scale

    # Energy ellipsoid in L-space: 2E = L1²/(2I1) + L2²/(2I2) + L3²/(2I3)
    # Rearranging: L1²/(2I1*2E) + L2²/(2I2*2E) + L3²/(2I3*2E) = 1
    # Semi-axes: a = sqrt(2*I1*E), b = sqrt(2*I2*E), c = sqrt(2*I3*E)
    a_energy = np.sqrt(2 * I1 * E) * scale
    b_energy = np.sqrt(2 * I2 * E) * scale
    c_energy = np.sqrt(2 * I3 * E) * scale



    print(f"Angular Momentum Sphere (cyan): R = {sphere_radius:.2f}")
    print(f"Energy Ellipsoid (green): a={a_energy:.2f}, b={b_energy:.2f}, c={c_energy:.2f}")
    print(f"|L| = {L_magnitude:.2f}, E = {E:.2f}")
    print("Press SPACE to pause/resume animation")

    # Create geometry
    print("Generating angular momentum sphere...")
    verts_sphere, norms_sphere, u_res_s, v_res_s = create_sphere(sphere_radius)

    print("Generating energy ellipsoid...")
    verts_energy, norms_energy, u_res_e, v_res_e = create_ellipsoid(a_energy, b_energy, c_energy)

    print("Computing intersection (polhode curve in L-space)...")
    intersection_points = find_intersection_sphere_ellipsoid(
        sphere_radius,
        a_energy, b_energy, c_energy,
        epsilon=0.001
    )
    print(f"Found {len(intersection_points)} polhode points")

    # Main loop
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

        # Draw scene
        draw_axes()
        draw_grid()

        # Draw both surfaces with transparency (back faces first)
        glCullFace(GL_FRONT)
        glEnable(GL_CULL_FACE)
        draw_surface(verts_sphere, norms_sphere, u_res_s, v_res_s, (0.0, 0.8, 1.0), 0.3)  # Cyan sphere
        draw_surface(verts_energy, norms_energy, u_res_e, v_res_e, (0.3, 1.0, 0.3), 0.3)  # Green ellipsoid

        glCullFace(GL_BACK)
        draw_surface(verts_sphere, norms_sphere, u_res_s, v_res_s, (0.0, 0.8, 1.0), 0.3)
        draw_surface(verts_energy, norms_energy, u_res_e, v_res_e, (0.3, 1.0, 0.3), 0.3)
        glDisable(GL_CULL_FACE)

        # Draw intersection curve (polhode in L-space)
        #draw_intersection_curve(intersection_points, color=(1.0, 0.0, 0.0), width=4.0)
        draw_intersection_points(intersection_points)

        # Update omega and calculate L
        if animate_omega:
            omega = rk4_step(omega, dt, I1, I2, I3)

        # Calculate current angular momentum vector in body frame
        L = np.array([I1 * omega[0], I2 * omega[1], I3 * omega[2]], dtype=float)

        if animate_omega:
            L_history.append(L.copy())
            if len(L_history) > 3000:
                L_history.pop(0)

        # Draw L vector and its trajectory
        draw_L_vector(L)
        draw_L_trajectory(L_history)

        glfw.swap_buffers(window)
        glfw.poll_events()

    glfw.terminate()


if __name__ == "__main__":
    main()