import numpy as np
import numba as nb
import pandas as pd
from OpenGL.GL import *
from OpenGL.GL.shaders import compileProgram, compileShader
import glfw
import sys
import time
from threading import Thread
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from openGLrecorder import GLFrameRecorder
import cv2

# FAST OBJ LOADER
def load_obj_file(filename):
    """Fast OBJ loader optimized for large files"""
    vertices = []
    faces = []

    print(f"Loading {filename}...")
    start = time.time()

    with open(filename, 'r') as f:
        for line in f:
            if line.startswith('v '):
                parts = line.split()
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith('f '):
                parts = line.split()
                face = [int(p.split('/')[0]) - 1 for p in parts[1:]]
                # Triangulate if needed
                if len(face) == 3:
                    faces.append(face)
                elif len(face) == 4:
                    faces.append([face[0], face[1], face[2]])
                    faces.append([face[0], face[2], face[3]])
                else:
                    # General polygon triangulation
                    for i in range(1, len(face) - 1):
                        faces.append([face[0], face[i], face[i + 1]])

    vertices = np.array(vertices, dtype=np.float32)
    faces = np.array(faces, dtype=np.uint32).flatten()

    # Center and normalize
    center = vertices.mean(axis=0)
    vertices -= center
    max_dist = np.max(np.linalg.norm(vertices, axis=1))
    if max_dist > 0:
        vertices /= max_dist

    elapsed = time.time() - start
    print(f"✓ Loaded in {elapsed:.2f}s: {len(vertices):,} vertices, {len(faces) // 3:,} triangles")

    return vertices, faces

# ============================================================================
# EULER'S EQUATIONS - NUMBA OPTIMIZED
# ============================================================================

@nb.njit(fastmath=True, cache=True, inline='always')
def euler_equations(w, I1, I2, I3):
    """Euler's equations"""
    w1, w2, w3 = w
    return np.array([
        ((I2 - I3) / I1) * w2 * w3,
        ((I3 - I1) / I2) * w3 * w1,
        ((I1 - I2) / I3) * w1 * w2
    ])


@nb.njit(fastmath=True, cache=True)
def rk4_step(w, dt, I1, I2, I3):
    """RK4 integration"""
    k1 = euler_equations(w, I1, I2, I3)
    k2 = euler_equations(w + 0.5 * dt * k1, I1, I2, I3)
    k3 = euler_equations(w + 0.5 * dt * k2, I1, I2, I3)
    k4 = euler_equations(w + dt * k3, I1, I2, I3)
    return w + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


@nb.njit(fastmath=True, cache=True)
def quaternion_update(q, w, dt):
    """Fast quaternion integration"""
    q0, q1, q2, q3 = q
    w1, w2, w3 = w

    dq = np.array([
        -0.5 * (q1 * w1 + q2 * w2 + q3 * w3),
        0.5 * (q0 * w1 + q2 * w3 - q3 * w2),
        0.5 * (q0 * w2 + q3 * w1 - q1 * w3),
        0.5 * (q0 * w3 + q1 * w2 - q2 * w1)
    ])

    q_new = q + dt * dq
    norm = np.sqrt(q_new[0] ** 2 + q_new[1] ** 2 + q_new[2] ** 2 + q_new[3] ** 2)
    return q_new / norm


def quaternion_to_matrix(q):
    """Quaternion to 4x4 matrix for OpenGL - no Numba to avoid type issues"""
    q0, q1, q2, q3 = q

    matrix = np.array([
        [1 - 2 * (q2 * q2 + q3 * q3), 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2), 0],
        [2 * (q1 * q2 + q0 * q3), 1 - 2 * (q1 * q1 + q3 * q3), 2 * (q2 * q3 - q0 * q1), 0],
        [2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), 1 - 2 * (q1 * q1 + q2 * q2), 0],
        [0, 0, 0, 1]
    ], dtype=np.float32)

    return matrix

def rotate_vector_by_quaternion(v, q):
    """Rotate vector v by quaternion q"""
    q0, q1, q2, q3 = q
    x, y, z = v

    # Quaternion multiplication: q * v * q^-1
    # Using optimized formula
    ix = q0 * x + q2 * z - q3 * y
    iy = q0 * y + q3 * x - q1 * z
    iz = q0 * z + q1 * y - q2 * x
    iw = -q1 * x - q2 * y - q3 * z

    return np.array([
        ix * q0 + iw * (-q1) + iy * (-q3) - iz * (-q2),
        iy * q0 + iw * (-q2) + iz * (-q1) - ix * (-q3),
        iz * q0 + iw * (-q3) + ix * (-q2) - iy * (-q1)
    ], dtype=np.float32)


def get_data_folder(csv_path):
    # Read CSV data once
    df = pd.read_csv(csv_path)
    measured_omega = np.column_stack([
        df.iloc[:, 1].values,
        df.iloc[:, 2].values,
        df.iloc[:, 3].values * (-1)
    ])
    time_data = df.iloc[:, 0].values
    omega0 = measured_omega[0]

    return omega0


# ============================================================================
# OPENGL SHADERS
# ============================================================================

VERTEX_SHADER = """
#version 330 core
layout (location = 0) in vec3 aPos;

uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;

out vec3 FragPos;
out vec3 Normal;

void main()
{
    FragPos = vec3(model * vec4(aPos, 1.0));
    Normal = aPos; // Simple normal approximation
    gl_Position = projection * view * model * vec4(aPos, 1.0);
}
"""

FRAGMENT_SHADER = """
#version 330 core
in vec3 FragPos;
in vec3 Normal;

out vec4 FragColor;

uniform vec3 lightPos;
uniform vec3 viewPos;
uniform vec3 objectColor;

void main()
{
    // Ambient
    float ambientStrength = 0.3;
    vec3 ambient = ambientStrength * vec3(1.0);

    // Diffuse
    vec3 norm = normalize(Normal);
    vec3 lightDir = normalize(lightPos - FragPos);
    float diff = max(dot(norm, lightDir), 0.0);
    vec3 diffuse = diff * vec3(1.0);

    // Specular
    float specularStrength = 0.5;
    vec3 viewDir = normalize(viewPos - FragPos);
    vec3 reflectDir = reflect(-lightDir, norm);
    float spec = pow(max(dot(viewDir, reflectDir), 0.0), 32);
    vec3 specular = specularStrength * spec * vec3(1.0);

    vec3 result = (ambient + diffuse + specular) * objectColor;
    FragColor = vec4(result, 1.0);
}
"""

# Shader for axes (simple, no lighting)
AXIS_VERTEX_SHADER = """
#version 330 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aColor;

uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;

out vec3 Color;

void main()
{
    Color = aColor;
    gl_Position = projection * view * model * vec4(aPos, 1.0);
}
"""

AXIS_FRAGMENT_SHADER = """
#version 330 core
in vec3 Color;
out vec4 FragColor;

void main()
{
    FragColor = vec4(Color, 1.0);
}
"""


# ============================================================================
# GPU-ACCELERATED SIMULATOR
# ============================================================================

class GPUEulerSimulator:
    def __init__(self, obj_file, w0, I1, I2, I3, dt=0.005):
        self.w0 = np.array(w0, dtype=np.float64)
        self.I1, self.I2, self.I3 = I1, I2, I3
        self.dt = dt

        # Physics state
        self.w = self.w0.copy()
        self.q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.t = 0.0

        # History for graph
        self.max_history = 10000
        self.w_history = [self.w.copy()]
        self.t_history = [0.0]

        # Angular momentum trail
        self.max_trail_points = 500
        self.L_trail = []  # Store angular momentum vectors in space frame

        # Load model
        self.vertices, self.indices = load_obj_file(obj_file)

        # Initialize GLFW
        if not glfw.init():
            raise Exception("GLFW initialization failed")

        # Create window with OpenGL 3.3 core
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.SAMPLES, 4)  # 4x MSAA

        self.window = glfw.create_window(1600, 900, "GPU Euler Simulator", None, None)
        if not self.window:
            glfw.terminate()
            raise Exception("Window creation failed")

        glfw.make_context_current(self.window)
        glfw.swap_interval(1)  # VSync

        # Camera controls
        self.camera_distance = 3.0
        self.camera_yaw = 0.0
        self.camera_pitch = 0.3
        self.last_x, self.last_y = 800, 450
        self.first_mouse = True
        self.mouse_pressed = False

        glfw.set_cursor_pos_callback(self.window, self.mouse_callback)
        glfw.set_mouse_button_callback(self.window, self.mouse_button_callback)
        glfw.set_scroll_callback(self.window, self.scroll_callback)

        # OpenGL setup
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_MULTISAMPLE)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glClearColor(0.05, 0.05, 0.1, 1.0)

        # Compile shaders
        self.shader = compileProgram(
            compileShader(VERTEX_SHADER, GL_VERTEX_SHADER),
            compileShader(FRAGMENT_SHADER, GL_FRAGMENT_SHADER)
        )

        self.axis_shader = compileProgram(
            compileShader(AXIS_VERTEX_SHADER, GL_VERTEX_SHADER),
            compileShader(AXIS_FRAGMENT_SHADER, GL_FRAGMENT_SHADER)
        )

        # Create VAO and VBO for main object
        self.vao = glGenVertexArrays(1)
        self.vbo = glGenBuffers(1)
        self.ebo = glGenBuffers(1)

        glBindVertexArray(self.vao)

        # Upload vertices to GPU
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBufferData(GL_ARRAY_BUFFER, self.vertices.nbytes, self.vertices, GL_STATIC_DRAW)

        # Upload indices to GPU
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, self.indices.nbytes, self.indices, GL_STATIC_DRAW)

        # Vertex attributes
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 12, ctypes.c_void_p(0))
        glEnableVertexAttribArray(0)

        glBindVertexArray(0)

        # Create axes (principal axes of the object)
        axis_length = 1.5
        axes_data = np.array([
            # X-axis (red) - axis 1
            [0, 0, 0, 1, 0, 0],
            [axis_length, 0, 0, 1, 0, 0],
            # Y-axis (green) - axis 2
            [0, 0, 0, 0, 1, 0],
            [0, axis_length, 0, 0, 1, 0],
            # Z-axis (blue) - axis 3
            [0, 0, 0, 0, 0, 1],
            [0, 0, axis_length, 0, 0, 1]
        ], dtype=np.float32)

        self.axis_vao = glGenVertexArrays(1)
        self.axis_vbo = glGenBuffers(1)

        glBindVertexArray(self.axis_vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.axis_vbo)
        glBufferData(GL_ARRAY_BUFFER, axes_data.nbytes, axes_data, GL_STATIC_DRAW)

        # Position attribute
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 24, ctypes.c_void_p(0))
        glEnableVertexAttribArray(0)
        # Color attribute
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 24, ctypes.c_void_p(12))
        glEnableVertexAttribArray(1)

        glBindVertexArray(0)

        # Create VAO/VBO for angular momentum vector
        self.L_vao = glGenVertexArrays(1)
        self.L_vbo = glGenBuffers(1)

        # Create VAO/VBO for angular momentum trail
        self.trail_vao = glGenVertexArrays(1)
        self.trail_vbo = glGenBuffers(1)

        print(f"\n✓ GPU setup complete")
        print(f"  OpenGL Version: {glGetString(GL_VERSION).decode()}")
        print(f"  GPU: {glGetString(GL_RENDERER).decode()}")
        print(f"  Vertices on GPU: {len(self.vertices):,}")

        # Setup matplotlib graph (rendered to texture)
        self.setup_graph()

        # Recording
        self.recorder = GLFrameRecorder()
        glfw.set_key_callback(self.window, self.key_callback)


    def key_callback(self, window, key, scancode, action, mods):
        if action == glfw.PRESS and key == glfw.KEY_S:
            self.recorder.toggle()

    def setup_graph(self):
        """Setup matplotlib in separate external window"""
        import matplotlib
        matplotlib.use('TkAgg')  # Force external window (not PyCharm)

        plt.ion()  # Interactive mode
        self.fig, self.ax = plt.subplots(figsize=(8, 5))
        self.fig.canvas.manager.set_window_title('Angular Velocity Graph')

        self.line_w1, = self.ax.plot([], [], 'r-', linewidth=2, label='ω₁')
        self.line_w2, = self.ax.plot([], [], 'g-', linewidth=2, label='ω₂')
        self.line_w3, = self.ax.plot([], [], 'b-', linewidth=2, label='ω₃')

        self.ax.set_xlabel('Time (s)')
        self.ax.set_ylabel('Angular Velocity (rad/s)')
        self.ax.set_title('Angular Velocity', fontweight='bold')
        self.ax.legend(loc='upper right')
        self.ax.grid(True, alpha=0.3)

        max_w = np.max(np.abs(self.w0)) * 1.8
        self.ax.set_ylim(-max_w, max_w)

        plt.show(block=False)
        plt.pause(0.001)

    def update_graph(self):
        """Update graph with current data"""
        if len(self.t_history) < 2:
            return

        t_array = np.array(self.t_history)
        w_array = np.array(self.w_history)

        self.line_w1.set_data(t_array, w_array[:, 0])
        self.line_w2.set_data(t_array, w_array[:, 1])
        self.line_w3.set_data(t_array, w_array[:, 2])

        self.ax.set_xlim(max(0, t_array[-1] - 10), t_array[-1] + 0.5)

        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

    def mouse_callback(self, window, xpos, ypos):
        if self.first_mouse:
            self.last_x, self.last_y = xpos, ypos
            self.first_mouse = False

        if self.mouse_pressed:
            xoffset = xpos - self.last_x
            yoffset = self.last_y - ypos

            sensitivity = 0.005
            self.camera_yaw += xoffset * sensitivity
            self.camera_pitch += yoffset * sensitivity

            self.camera_pitch = max(-1.5, min(1.5, self.camera_pitch))

        self.last_x, self.last_y = xpos, ypos

    def mouse_button_callback(self, window, button, action, mods):
        if button == glfw.MOUSE_BUTTON_LEFT:
            self.mouse_pressed = (action == glfw.PRESS)

    def scroll_callback(self, window, xoffset, yoffset):
        self.camera_distance -= yoffset * 0.3
        self.camera_distance = max(1.0, min(10.0, self.camera_distance))

    def get_view_matrix(self):
        """Calculate view matrix from camera position"""
        cam_x = self.camera_distance * np.cos(self.camera_pitch) * np.cos(self.camera_yaw)
        cam_y = self.camera_distance * np.sin(self.camera_pitch)
        cam_z = self.camera_distance * np.cos(self.camera_pitch) * np.sin(self.camera_yaw)

        # Simple lookAt matrix
        pos = np.array([cam_x, cam_y, cam_z], dtype=np.float32)
        target = np.array([0, 0, 0], dtype=np.float32)
        up = np.array([0, 1, 0], dtype=np.float32)

        z = pos - target
        z = z / np.linalg.norm(z)
        x = np.cross(up, z)
        x = x / np.linalg.norm(x)
        y = np.cross(z, x)

        view = np.eye(4, dtype=np.float32)
        view[0, :3] = x
        view[1, :3] = y
        view[2, :3] = z
        view[:3, 3] = -np.array([np.dot(x, pos), np.dot(y, pos), np.dot(z, pos)])

        return view

    def get_projection_matrix(self, width, height):
        """Perspective projection matrix"""
        fov = 45.0 * np.pi / 180.0
        aspect = width / height
        near, far = 0.1, 100.0

        f = 1.0 / np.tan(fov / 2.0)
        proj = np.zeros((4, 4), dtype=np.float32)
        proj[0, 0] = f / aspect
        proj[1, 1] = f
        proj[2, 2] = (far + near) / (near - far)
        proj[2, 3] = (2.0 * far * near) / (near - far)
        proj[3, 2] = -1.0

        return proj

    def compute_angular_momentum(self):
        """Compute angular momentum vector L = I * ω in body frame, then rotate to space frame"""
        # Angular momentum in body frame
        L_body = np.array([
            self.I1 * self.w[0],
            self.I2 * self.w[1],
            self.I3 * self.w[2]
        ], dtype=np.float64)

        # Rotate to space frame
        L_space = rotate_vector_by_quaternion(L_body, self.q)

        return L_space

    def physics_step(self):
        """Update physics (CPU)"""
        self.w = rk4_step(self.w, self.dt, self.I1, self.I2, self.I3)
        self.q = quaternion_update(self.q, self.w, self.dt)
        self.t += self.dt

        # Update history
        self.w_history.append(self.w.copy())
        self.t_history.append(self.t)

        if len(self.w_history) > self.max_history:
            self.w_history.pop(0)
            self.t_history.pop(0)

        # Update angular momentum trail (every few steps to avoid clutter)
        #if len(self.L_trail) == 0 or len(self.L_trail) % 3 == 0:
        #    L_space = self.compute_angular_momentum()
        #    self.L_trail.append(L_space.copy())

        #    if len(self.L_trail) > self.max_trail_points:
        #        self.L_trail.pop(0)

    def render(self):
        """Render frame (GPU)"""
        width, height = glfw.get_framebuffer_size(self.window)
        glViewport(0, 0, width, height)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        # Get matrices
        view = self.get_view_matrix()
        projection = self.get_projection_matrix(width, height)
        identity = np.eye(4, dtype=np.float32)

        # ===== Draw main object =====
        glUseProgram(self.shader)
        model = quaternion_to_matrix(self.q)

        glUniformMatrix4fv(glGetUniformLocation(self.shader, "model"), 1, GL_TRUE, model)
        glUniformMatrix4fv(glGetUniformLocation(self.shader, "view"), 1, GL_TRUE, view)
        glUniformMatrix4fv(glGetUniformLocation(self.shader, "projection"), 1, GL_TRUE, projection)

        # Set lighting
        glUniform3f(glGetUniformLocation(self.shader, "lightPos"), 5.0, 5.0, 5.0)
        glUniform3f(glGetUniformLocation(self.shader, "viewPos"),
                    self.camera_distance * np.cos(self.camera_pitch) * np.cos(self.camera_yaw),
                    self.camera_distance * np.sin(self.camera_pitch),
                    self.camera_distance * np.cos(self.camera_pitch) * np.sin(self.camera_yaw))
        glUniform3f(glGetUniformLocation(self.shader, "objectColor"), 0.2, 0.8, 0.9)

        glBindVertexArray(self.vao)
        glDrawElements(GL_TRIANGLES, len(self.indices), GL_UNSIGNED_INT, None)
        glBindVertexArray(0)

        # ===== Draw axes on the object =====
        glUseProgram(self.axis_shader)
        glUniformMatrix4fv(glGetUniformLocation(self.axis_shader, "model"), 1, GL_TRUE, model)
        glUniformMatrix4fv(glGetUniformLocation(self.axis_shader, "view"), 1, GL_TRUE, view)
        glUniformMatrix4fv(glGetUniformLocation(self.axis_shader, "projection"), 1, GL_TRUE, projection)

        glLineWidth(4.0)
        glBindVertexArray(self.axis_vao)
        glDrawArrays(GL_LINES, 0, 6)
        glBindVertexArray(0)

        # ===== Draw angular momentum vector =====
        L_space = self.compute_angular_momentum()
        L_normalized = L_space / np.linalg.norm(L_space) if np.linalg.norm(L_space) > 0 else L_space
        L_scale = 1.5  # Scale for visibility

        # Create arrow for angular momentum (yellow/gold color)
        L_arrow = np.array([
            [0, 0, 0, 1.0, 1.0, 0.0],  # Origin, gold color
            [L_normalized[0] * L_scale, L_normalized[1] * L_scale, L_normalized[2] * L_scale, 1.0, 0.8, 0.0]
        ], dtype=np.float32)

        #glBindVertexArray(self.L_vao)
        #glBindBuffer(GL_ARRAY_BUFFER, self.L_vbo)
        #glBufferData(GL_ARRAY_BUFFER, L_arrow.nbytes, L_arrow, GL_DYNAMIC_DRAW)

        #glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 24, ctypes.c_void_p(0))
        #glEnableVertexAttribArray(0)
        #glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 24, ctypes.c_void_p(12))
        #glEnableVertexAttribArray(1)

        #glUniformMatrix4fv(glGetUniformLocation(self.axis_shader, "model"), 1, GL_TRUE, identity)

        #glLineWidth(6.0)  # Thick line for angular momentum
        #glDrawArrays(GL_LINES, 0, 2)
        #glBindVertexArray(0)

        # ===== Draw angular momentum trail =====
        if len(self.L_trail) > 1:
            # Create trail vertices with fading alpha
            trail_data = []
            for i, L in enumerate(self.L_trail):
                L_norm = L / np.linalg.norm(L) if np.linalg.norm(L) > 0 else L
                alpha = i / len(self.L_trail)  # Fade from old to new
                # Color: cyan to yellow gradient with alpha
                r = 0.5 + 0.5 * alpha
                g = 0.8
                b = 0.5 - 0.5 * alpha
                trail_data.append([
                    L_norm[0] * L_scale * 0.95,  # Slightly shorter than main vector
                    L_norm[1] * L_scale * 0.95,
                    L_norm[2] * L_scale * 0.95,
                    r, g, b
                ])

            trail_array = np.array(trail_data, dtype=np.float32)

            #glBindVertexArray(self.trail_vao)
            #glBindBuffer(GL_ARRAY_BUFFER, self.trail_vbo)
            #glBufferData(GL_ARRAY_BUFFER, trail_array.nbytes, trail_array, GL_DYNAMIC_DRAW)

            glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 24, ctypes.c_void_p(0))
            glEnableVertexAttribArray(0)
            glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 24, ctypes.c_void_p(12))
            glEnableVertexAttribArray(1)

            glLineWidth(2.0)
            #glDrawArrays(GL_LINE_STRIP, 0, len(trail_data))
            glBindVertexArray(0)

        # Graph is updated in separate window (no overlay to avoid OpenGL compatibility issues)

    def run(self):
        """Main loop"""
        print("Controls:")
        print("  - Left mouse drag: Rotate camera")
        print("  - Scroll wheel: Zoom in/out")
        print("  - ESC: Exit")
        print("=" * 70 + "\n")

        frame_count = 0
        last_time = time.time()

        # for video recording
        start_time = time.time()
        true_frame_count = 0

        while not glfw.window_should_close(self.window):
            # Physics update
            self.physics_step()

            # Render
            self.render()

            # Update graph every 20 frames
            if frame_count % 20 == 0:
                self.update_graph()

            # Display FPS
            frame_count += 1
            current_time = time.time()
            t0 = current_time
            if current_time - last_time >= 1.0:
                fps = frame_count / (current_time - last_time)
                glfw.set_window_title(self.window,
                                      f"GPU Euler Simulator | t={self.t:.1f}s | FPS: {fps:.0f} | "
                                      f"|ω|={np.linalg.norm(self.w):.2f} rad/s")
                frame_count = 0
                last_time = current_time

            #for recording
            width, height = glfw.get_framebuffer_size(self.window)
            self.recorder.capture(width, height)
            true_frame_count += 1

            glfw.swap_buffers(self.window)
            glfw.poll_events()
            if glfw.get_key(self.window, glfw.KEY_ESCAPE) == glfw.PRESS:
                break

        total_time = time.time() - start_time
        fps_actual = true_frame_count / total_time

        frames = self.recorder.get_frames()

        if len(frames) > 0:
            h, w, _ = frames[0].shape

            print("The video was recorded!")

            writer = cv2.VideoWriter(
                "openGL3d.mp4",
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps_actual,
                (w, h)
            )
            for frame in frames:
                writer.write(frame[:, :, ::-1])

            writer.release()
        glfw.terminate()


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":

    if len(sys.argv) > 1:
        obj_file = sys.argv[1]
    else:
        obj_file = "tennis_racket.obj"
        print(f"\nUsage: python {sys.argv[0]} <tennis_racket.obj>")
        print(f"Using default: {obj_file}\n")

    csv_file = 'IAT Data/rawlong_filtered_004.csv'

    # Physics parameters
    #w0 = get_data_folder(csv_file)  # Initial angular velocity
    w0 = [5,0.1,0.1]

    #Moments
    I2 = 8.626e-3
    I1 = 8.424e-2
    I3 = 9.286e-2

    try:
        sim = GPUEulerSimulator(obj_file, w0, I1, I2, I3, dt=0.005)
        sim.run()
    except FileNotFoundError:
        print(f"\n❌ Error: Could not find '{obj_file}'")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)