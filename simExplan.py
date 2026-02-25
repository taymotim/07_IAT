import numpy as np
import glfw
from OpenGL.GL import *
from OpenGL.GLU import *
import sys

# Mouse control
last_x, last_y = 400, 300
rotation_x, rotation_y = 20, 30
mouse_pressed = False
zoom = 20.0
paused = False

# Cuboid dimensions - clearly different sizes
WIDTH = 6.0  # X-axis - LONGEST (stable)
HEIGHT = 3.0  # Y-axis - MIDDLE (UNSTABLE!)
DEPTH = 1.5  # Z-axis - SHORTEST (stable)

# Moments of inertia
Ix = (HEIGHT ** 2 + DEPTH ** 2) / 12  # Smallest I (stable)
Iy = (WIDTH ** 2 + DEPTH ** 2) / 12  # Middle I (UNSTABLE!)
Iz = (WIDTH ** 2 + HEIGHT ** 2) / 12  # Largest I (stable)

# Initial conditions - spinning around middle axis with tiny wobble
omega = np.array([0.2, 5.0, 0.2], dtype=float)
R = np.eye(3)
dt = 0.008
time = 0.0

# Calculate initial angular momentum (CONSTANT in space frame!)
L_initial = np.array([Ix * omega[0], Iy * omega[1], Iz * omega[2]])


def mouse_button_callback(window, button, action, mods):
    global mouse_pressed
    if button == glfw.MOUSE_BUTTON_LEFT:
        mouse_pressed = (action == glfw.PRESS)


def cursor_position_callback(window, xpos, ypos):
    global last_x, last_y, rotation_x, rotation_y, mouse_pressed
    if mouse_pressed:
        dx = xpos - last_x
        dy = ypos - last_y
        rotation_y += dx * 0.3
        rotation_x += dy * 0.3
    last_x = xpos
    last_y = ypos


def scroll_callback(window, xoffset, yoffset):
    global zoom
    zoom -= yoffset * 1.0
    zoom = max(10.0, min(zoom, 50.0))


def key_callback(window, key, scancode, action, mods):
    global paused
    if key == glfw.KEY_SPACE and action == glfw.PRESS:
        paused = not paused


def draw_box():
    """Draw a rectangular box (book/phone shape)"""
    w, h, d = WIDTH / 2, HEIGHT / 2, DEPTH / 2

    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

    # Define faces with colors
    faces = [
        # Front and back (largest faces - RED)
        ([(w, -h, d), (w, h, d), (-w, h, d), (-w, -h, d)], (1.0, 0.2, 0.2)),
        ([(w, -h, -d), (-w, -h, -d), (-w, h, -d), (w, h, -d)], (0.8, 0.1, 0.1)),
        # Top and bottom (GREEN - middle axis)
        ([(-w, h, -d), (-w, h, d), (w, h, d), (w, h, -d)], (0.2, 1.0, 0.2)),
        ([(-w, -h, -d), (w, -h, -d), (w, -h, d), (-w, -h, d)], (0.1, 0.8, 0.1)),
        # Sides (BLUE - smallest faces)
        ([(w, -h, -d), (w, h, -d), (w, h, d), (w, -h, d)], (0.2, 0.4, 1.0)),
        ([(-w, -h, -d), (-w, -h, d), (-w, h, d), (-w, h, -d)], (0.1, 0.3, 0.8)),
    ]

    glDisable(GL_LIGHTING)
    for vertices, color in faces:
        glColor4f(color[0], color[1], color[2], 0.85)
        glBegin(GL_QUADS)
        for v in vertices:
            glVertex3f(*v)
        glEnd()

    # Draw edges
    glColor3f(0.0, 0.0, 0.0)
    glLineWidth(3)
    glBegin(GL_LINES)
    edges = [
        # Bottom rectangle
        (-w, -h, -d), (w, -h, -d), (w, -h, -d), (w, -h, d),
        (w, -h, d), (-w, -h, d), (-w, -h, d), (-w, -h, -d),
        # Top rectangle
        (-w, h, -d), (w, h, -d), (w, h, -d), (w, h, d),
        (w, h, d), (-w, h, d), (-w, h, d), (-w, h, -d),
        # Vertical edges
        (-w, -h, -d), (-w, h, -d), (w, -h, -d), (w, h, -d),
        (w, -h, d), (w, h, d), (-w, -h, d), (-w, h, d),
    ]
    for i in range(0, len(edges), 2):
        glVertex3f(*edges[i])
        glVertex3f(*edges[i + 1])
    glEnd()
    glEnable(GL_LIGHTING)


def draw_axis_arrow(length, color, label):
    """Draw a colored arrow for an axis"""
    glDisable(GL_LIGHTING)
    glColor3f(*color)
    glLineWidth(4)

    # Arrow shaft
    glBegin(GL_LINES)
    glVertex3f(0, 0, 0)
    glVertex3f(length, 0, 0)
    glEnd()

    # Arrow head (cone)
    glPushMatrix()
    glTranslatef(length, 0, 0)
    glRotatef(90, 0, 1, 0)

    glBegin(GL_TRIANGLE_FAN)
    glVertex3f(0, 0, 0.5)
    for i in range(21):
        angle = i * 2 * np.pi / 20
        glVertex3f(np.cos(angle) * 0.3, np.sin(angle) * 0.3, 0)
    glEnd()

    glPopMatrix()
    glEnable(GL_LIGHTING)


def draw_vector_arrow(start, end, color, thickness=4):
    """Draw a 3D arrow"""
    glDisable(GL_LIGHTING)
    glColor3f(*color)
    glLineWidth(thickness)

    direction = end - start
    length = np.linalg.norm(direction)

    if length < 0.01:
        return

    glBegin(GL_LINES)
    glVertex3f(*start)
    glVertex3f(*end)
    glEnd()

    # Arrow head
    direction = direction / length
    if abs(direction[0]) < 0.9:
        perp = np.cross(direction, [1, 0, 0])
    else:
        perp = np.cross(direction, [0, 1, 0])
    perp = perp / np.linalg.norm(perp)
    perp2 = np.cross(direction, perp)

    head_length = 0.5
    head_width = 0.25

    glBegin(GL_TRIANGLES)
    for i in range(8):
        angle = i * 2 * np.pi / 8
        p = head_width * (np.cos(angle) * perp + np.sin(angle) * perp2)
        angle2 = (i + 1) * 2 * np.pi / 8
        p2 = head_width * (np.cos(angle2) * perp + np.sin(angle2) * perp2)

        glVertex3f(*end)
        glVertex3f(*(end - head_length * direction + p))
        glVertex3f(*(end - head_length * direction + p2))
    glEnd()

    glEnable(GL_LIGHTING)


def draw_axes():
    """Draw the three principal axes with labels"""

    # X-axis (LONGEST - STABLE) - Red
    glPushMatrix()
    draw_axis_arrow(WIDTH / 2 + 2, (1, 0, 0), "STABLE")
    glPopMatrix()

    # Y-axis (MIDDLE - UNSTABLE!) - Green
    glPushMatrix()
    glRotatef(90, 0, 0, 1)
    draw_axis_arrow(HEIGHT / 2 + 2, (0, 1, 0), "UNSTABLE")
    glPopMatrix()

    # Z-axis (SHORTEST - STABLE) - Blue
    glPushMatrix()
    glRotatef(-90, 0, 1, 0)
    draw_axis_arrow(DEPTH / 2 + 2, (0, 0, 1), "STABLE")
    glPopMatrix()


def rk4_step(omega, dt):
    """RK4 integration for Euler's equations"""

    def deriv(w):
        wx, wy, wz = w
        return np.array([
            ((Iy - Iz) / Ix) * wy * wz,
            ((Iz - Ix) / Iy) * wz * wx,
            ((Ix - Iy) / Iz) * wx * wy
        ])

    k1 = deriv(omega)
    k2 = deriv(omega + 0.5 * dt * k1)
    k3 = deriv(omega + 0.5 * dt * k2)
    k4 = deriv(omega + dt * k3)
    return omega + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def rotation_matrix_from_omega(omega, dt):
    """Create rotation matrix from angular velocity"""
    angle = np.linalg.norm(omega) * dt
    if angle < 1e-10:
        return np.eye(3)

    axis = omega / np.linalg.norm(omega)
    K = np.array([
        [0, -axis[2], axis[1]],
        [axis[2], 0, -axis[0]],
        [-axis[1], axis[0], 0]
    ])

    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def main():
    global omega, R, paused, time

    if not glfw.init():
        sys.exit()

    window = glfw.create_window(1400, 900, "WHY the Intermediate Axis is Unstable", None, None)
    if not window:
        glfw.terminate()
        sys.exit()

    glfw.make_context_current(window)
    glfw.set_mouse_button_callback(window, mouse_button_callback)
    glfw.set_cursor_pos_callback(window, cursor_position_callback)
    glfw.set_scroll_callback(window, scroll_callback)
    glfw.set_key_callback(window, key_callback)

    glClearColor(0.05, 0.05, 0.1, 1.0)
    glEnable(GL_DEPTH_TEST)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

    # Enable lighting
    glEnable(GL_LIGHTING)
    glEnable(GL_LIGHT0)
    glEnable(GL_COLOR_MATERIAL)
    glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)

    glLightfv(GL_LIGHT0, GL_POSITION, [10, 10, 10, 1])
    glLightfv(GL_LIGHT0, GL_AMBIENT, [0.5, 0.5, 0.5, 1])
    glLightfv(GL_LIGHT0, GL_DIFFUSE, [1, 1, 1, 1])

    # Store omega trail
    omega_trail = []

    print("\n" + "=" * 70)
    print("WHY THE INTERMEDIATE AXIS IS UNSTABLE")
    print("=" * 70)
    print("\nKEY INSIGHT:")
    print("  🔴 YELLOW ARROW = Angular Momentum (L) - MUST STAY FIXED in space!")
    print("  🔵 CYAN ARROW = Spin axis (ω) - Can move around in the object")
    print("\nTHE PROBLEM:")
    print("  When spinning around the MIDDLE axis (green):")
    print("  • L and ω point in different directions (because I is different)")
    print("  • L stays fixed in space (conservation law)")
    print("  • But ω is attached to the rotating object")
    print("  • So ω MUST move around to keep L fixed!")
    print("  • This makes the object flip unpredictably!")
    print("\n  For the STABLE axes (red/blue), ω and L are closer together,")
    print("  so ω doesn't need to move as much.")
    print("=" * 70 + "\n")

    while not glfw.window_should_close(window):
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        width, height = glfw.get_framebuffer_size(window)
        glViewport(0, 0, width, height)

        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(45, width / height, 0.1, 100.0)

        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        gluLookAt(0, 0, zoom, 0, 0, 0, 0, 1, 0)

        glRotatef(rotation_x, 1, 0, 0)
        glRotatef(rotation_y, 0, 1, 0)

        # Update physics
        if not paused:
            omega = rk4_step(omega, dt)
            dR = rotation_matrix_from_omega(omega, dt)
            R = dR @ R
            time += dt

            # Store trail
            omega_trail.append(omega.copy())
            if len(omega_trail) > 500:
                omega_trail.pop(0)

        # Calculate L in body frame and space frame
        L_body = np.array([Ix * omega[0], Iy * omega[1], Iz * omega[2]])
        L_space = R @ L_body  # Transform to space frame

        # Draw L in SPACE frame (FIXED - conservation of angular momentum!)
        L_normalized = L_initial / np.linalg.norm(L_initial) * 8.0
        draw_vector_arrow(np.array([0.0, 0.0, 0.0]), L_normalized, (1.0, 1.0, 0.0), thickness=6)

        # Add pulsing effect to emphasize L is special
        pulse = 1.0 + 0.2 * np.sin(time * 3)
        glDisable(GL_LIGHTING)
        glPointSize(15 * pulse)
        glColor3f(1, 1, 0)
        glBegin(GL_POINTS)
        glVertex3f(*L_normalized)
        glEnd()
        glEnable(GL_LIGHTING)

        # Draw omega trajectory trail in body frame
        if len(omega_trail) > 1:
            glDisable(GL_LIGHTING)
            glLineWidth(2)
            glBegin(GL_LINE_STRIP)
            for i, w in enumerate(omega_trail):
                alpha = i / len(omega_trail)
                glColor4f(0, 1, 1, alpha * 0.5)
                glVertex3f(w[0] * 1.2, w[1] * 1.2, w[2] * 1.2)
            glEnd()
            glEnable(GL_LIGHTING)

        # Apply rotation and draw box
        glPushMatrix()
        rot_4x4 = np.eye(4)
        rot_4x4[:3, :3] = R.T
        glMultMatrixf(rot_4x4.T.flatten())

        draw_box()
        draw_axes()

        # Draw omega in BODY frame (moves with object)
        omega_scaled = omega * 1.2
        draw_vector_arrow(np.array([0.0, 0.0, 0.0]), omega_scaled, (0.0, 1.0, 1.0), thickness=5)

        # Draw L in BODY frame (this one rotates and shows the mismatch!)
        L_body_scaled = L_body / np.linalg.norm(L_body) * 6.0
        draw_vector_arrow(np.array([0.0, 0.0, 0.0]), L_body_scaled, (1.0, 0.8, 0.0), thickness=4)

        glPopMatrix()

        # Draw reference grid
        glDisable(GL_LIGHTING)
        glLineWidth(1)
        glColor4f(0.3, 0.3, 0.3, 0.3)
        glBegin(GL_LINES)
        for i in range(-10, 11, 2):
            glVertex3f(i, 0, -10)
            glVertex3f(i, 0, 10)
            glVertex3f(-10, 0, i)
            glVertex3f(10, 0, i)
        glEnd()
        glEnable(GL_LIGHTING)

        glfw.swap_buffers(window)
        glfw.poll_events()

    glfw.terminate()


if __name__ == "__main__":
    main()