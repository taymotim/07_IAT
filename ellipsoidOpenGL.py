import numpy as np
import glfw
from OpenGL.GL import *
from OpenGL.GLU import *
import sys
from openGLrecorder import GLFrameRecorder
import cv2
import time

# Force unbuffered output
sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, 'reconfigure') else None

# Global variables for mouse control
last_x, last_y = 400, 300
rotation_x, rotation_y = 30, 45
zoom = 800.0
mouse_pressed = False
animate_omega = True  # Start with animation ON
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


def key_callback(window, key, scancode, action, mods, recorder):
    global animate_omega
    if key == glfw.KEY_SPACE and action == glfw.PRESS:
        animate_omega = not animate_omega
        print(f"Animation {'enabled' if animate_omega else 'paused'}")
    elif key == glfw.KEY_S and action == glfw.PRESS:
        recorder.toggle()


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


def f2(x, y, z, a, b, c, center):
    """Implicit function for ellipsoid"""
    return ((x - center[0]) ** 2 / a ** 2 +
            (y - center[1]) ** 2 / b ** 2 +
            (z - center[2]) ** 2 / c ** 2)


def intersection(a, b, c, a2, b2, c2, epsilon=0.001):
    """Find intersection curve with high resolution sampling"""
    # Use very high resolution sampling on first ellipsoid
    u = np.linspace(0, 2 * np.pi, 800)
    v = np.linspace(0, np.pi, 400)
    U, V = np.meshgrid(u, v)
    x = a * np.sin(V) * np.cos(U)
    y = b * np.sin(V) * np.sin(U)
    z = c * np.cos(V)

    # Find points very close to second surface
    dist_to_surface2 = f2(x, y, z, a2, b2, c2, (0, 0, 0))
    on_both = np.abs(dist_to_surface2 - 1) < epsilon

    intersection_x = x[on_both]
    intersection_y = y[on_both]
    intersection_z = z[on_both]

    points = np.column_stack([intersection_x, intersection_y, intersection_z])
    return points.astype(np.float32)


def draw_ellipsoid(vertices, normals, u_res, v_res, color, alpha):
    """Draw ellipsoid using triangle strips"""
    # Disable depth writing for transparent objects
    if alpha < 1.0:
        glDepthMask(GL_FALSE)

    # Disable lighting temporarily and use direct color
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

    # Re-enable depth writing
    if alpha < 1.0:
        glDepthMask(GL_TRUE)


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
    glColor4f(0.5, 0.5, 0.5, 0.5)  # Brighter gray
    glLineWidth(1.0)

    grid_range = 300
    grid_step = 50

    glBegin(GL_LINES)
    for i in range(-grid_range, grid_range + 1, grid_step):
        # Lines parallel to X axis (varying x, fixed y=0)
        glVertex3f(-grid_range, 0, i)
        glVertex3f(grid_range, 0, i)
        # Lines parallel to Z axis (varying z, fixed y=0)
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

def rk4_step(omega, dt, I1, I2, I3):
    """RK4 integration"""
    k1 = euler_equations(omega, I1, I2, I3)
    k2 = euler_equations(omega + 0.5 * dt * k1, I1, I2, I3)
    k3 = euler_equations(omega + 0.5 * dt * k2, I1, I2, I3)
    k4 = euler_equations(omega + dt * k3, I1, I2, I3)
    return omega + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

def euler_equations(omega, I1, I2, I3):
    w1, w2, w3 = omega
    # Euler's equations (torque-free)
    return np.array([
        ((I2 - I3) / I1) * w2 * w3,
        ((I3 - I1) / I2) * w3 * w1,
        ((I1 - I2) / I3) * w1 * w2
    ])


def draw_omega_vector(omega, scale=1.0):
    """Draw the angular velocity vector as an arrow"""
    glDisable(GL_LIGHTING)
    glDisable(GL_DEPTH_TEST)  # Draw on top
    glLineWidth(2.0)

    # Vector from origin - BRIGHT CYAN to stand out
    glColor3f(0.0, 1.0, 1.0)  # Cyan
    glBegin(GL_LINES)
    glVertex3f(0, 0, 0)
    glVertex3f(omega[0] * scale, omega[1] * scale, omega[2] * scale)
    glEnd()

    # Arrow head (very large sphere-like point)
    end = omega * scale
    glPointSize(5.0)
    glColor3f(1.0, 0.0, 1.0)  # Magenta for arrow head
    glBegin(GL_POINTS)
    glVertex3f(end[0], end[1], end[2])
    glEnd()

    # Also draw a small sphere at origin for reference
    glColor3f(1.0, 1.0, 1.0)  # White
    glPointSize(1.0)
    glBegin(GL_POINTS)
    glVertex3f(0, 0, 0)
    glEnd()

    glEnable(GL_DEPTH_TEST)
    glEnable(GL_LIGHTING)


def draw_omega_trajectory(history, scale=1.0):
    """Draw the trajectory of omega vector"""
    if len(history) < 2:
        return

    glDisable(GL_LIGHTING)
    glLineWidth(4.0)
    glColor4f(0.0, 1.0, 1.0, 0.9)  # Cyan trail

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

    # Light properties
    light_pos = [500.0, 500.0, 500.0, 1.0]
    light_ambient = [0.4, 0.4, 0.4, 1.0]
    light_diffuse = [0.8, 0.8, 0.8, 1.0]
    light_specular = [0.5, 0.5, 0.5, 1.0]

    glLightfv(GL_LIGHT0, GL_POSITION, light_pos)
    glLightfv(GL_LIGHT0, GL_AMBIENT, light_ambient)
    glLightfv(GL_LIGHT0, GL_DIFFUSE, light_diffuse)
    glLightfv(GL_LIGHT0, GL_SPECULAR, light_specular)


def main():
    global zoom

    # Initialize GLFW
    if not glfw.init():
        sys.exit()

    # Create window
    window = glfw.create_window(1200, 900, "Ellipsoid Intersection - OpenGL", None, None)
    if not window:
        glfw.terminate()
        sys.exit()

    glfw.make_context_current(window)
    glfw.set_mouse_button_callback(window, mouse_button_callback)
    glfw.set_cursor_pos_callback(window, cursor_position_callback)
    glfw.set_scroll_callback(window, scroll_callback)

    # Initialize recorder
    recorder = GLFrameRecorder()
    glfw.set_key_callback(window, lambda w, k, s, a, m: key_callback(w, k, s, a, m, recorder))

    # Setup OpenGL
    glClearColor(0.1, 0.1, 0.18, 1.0)
    setup_lighting()

    # Calculate ellipsoid parameters (your physics setup)
    I1, I2, I3 = 15.0, 20.0, 25.0
    w1_0, w2_0, w3_0 = 1, 10, 1
    omega = np.array([w1_0, w2_0, w3_0], dtype=float)
    dt = 0.01

    L_sqr = (I1 * w1_0) ** 2 + (I2 * w2_0) ** 2 + (I3 * w3_0) ** 2
    E = 0.5*(I1 * w1_0 ** 2 + I2 * w2_0 ** 2 + I3 * w3_0 ** 2)

    # Use your original formulation - these are already the correct semi-axes
    a1, a2, a3 = np.sqrt(L_sqr / I1 ** 2), np.sqrt(L_sqr / I2 ** 2), np.sqrt(L_sqr / I3 ** 2)
    b1, b2, b3 = np.sqrt(2 * E / I1), np.sqrt(2 * E / I2), np.sqrt(2 * E / I3)

    print(f"Ellipsoid 1 (blue): a={a1:.2f}, b={a2:.2f}, c={a3:.2f}")
    print(f"Ellipsoid 2 (green): a={b1:.2f}, b={b2:.2f}, c={b3:.2f}")

    # Create geometry
    print("Generating ellipsoid 1...")
    verts1, norms1, u_res1, v_res1 = create_ellipsoid(a1, a2, a3)
    print("Generating ellipsoid 2...")
    verts2, norms2, u_res2, v_res2 = create_ellipsoid(b1, b2, b3)
    print("Computing intersection...")
    intersection_points = intersection(a1, a2, a3, b1, b2, b3)
    print(f"Found {len(intersection_points)} intersection points")

    print("\nControls:")
    print("  - Left mouse drag: Rotate camera")
    print("  - Scroll wheel: Zoom in/out")
    print("  - SPACE: Toggle animation")
    print("  - S: Start/Stop recording")
    print("  - ESC: Exit")

    # For video recording
    start_time = time.time()
    true_frame_count = 0

    # Main loop
    while not glfw.window_should_close(window):
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        # Setup projection
        width, height = glfw.get_framebuffer_size(window)
        glViewport(0, 0, width, height)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(45, width / height, 0.1, 1000.0)

        # Setup camera
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        gluLookAt(0, 0, zoom, 0, 0, 0, 0, 1, 0)

        # Apply rotations
        glRotatef(rotation_x, 1, 0, 0)
        glRotatef(rotation_y, 0, 1, 0)

        # Draw scene
        draw_axes()
        draw_grid()

        # Draw both ellipsoids twice - back faces first, then front faces
        # This creates proper transparency
        glCullFace(GL_FRONT)
        glEnable(GL_CULL_FACE)
        draw_ellipsoid(verts1, norms1, u_res1, v_res1, (0.4, 0.6, 1.0), 0.5)
        draw_ellipsoid(verts2, norms2, u_res2, v_res2, (0.3, 1.0, 0.5), 0.5)

        glCullFace(GL_BACK)
        draw_ellipsoid(verts1, norms1, u_res1, v_res1, (0.4, 0.6, 1.0), 0.5)
        draw_ellipsoid(verts2, norms2, u_res2, v_res2, (0.3, 1.0, 0.5), 0.5)
        glDisable(GL_CULL_FACE)

        draw_intersection_points(intersection_points)

        if animate_omega:
            omega = rk4_step(omega, dt, I1, I2, I3)
            omega_history.append(omega.copy())
            if len(omega_history) > 2000:
                omega_history.pop(0)
        draw_omega_vector(omega)
        draw_omega_trajectory(omega_history)

        # Capture frame for recording
        recorder.capture(width, height)
        true_frame_count += 1

        glfw.swap_buffers(window)
        glfw.poll_events()

    # Calculate actual FPS for video export
    total_time = time.time() - start_time
    fps_actual = true_frame_count / total_time

    # Export video if frames were recorded
    frames = recorder.get_frames()
    if len(frames) > 0:
        h, w, _ = frames[0].shape
        print(f"\nThe video was recorded! ({len(frames)} frames)")

        writer = cv2.VideoWriter(
            "ellipsoid_intersection.mp4",
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps_actual,
            (w, h)
        )
        for frame in frames:
            writer.write(frame[:, :, ::-1])

        writer.release()
        print(f"Video saved as 'ellipsoid_intersection.mp4' at {fps_actual:.1f} FPS")

    glfw.terminate()


if __name__ == "__main__":
    main()