import numpy as np
from OpenGL.GL import *
from OpenGL.GL.shaders import compileProgram, compileShader
import glfw
import sys
import time
import numba as nb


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


@nb.njit(fastmath=True, cache=True)
def ray_triangle_intersection_numba(ray_origin, ray_direction, v0, v1, v2):
    """Numba-optimized Möller-Trumbore ray-triangle intersection"""
    epsilon = 1e-8

    edge1 = v1 - v0
    edge2 = v2 - v0

    # Cross product
    h0 = ray_direction[1] * edge2[2] - ray_direction[2] * edge2[1]
    h1 = ray_direction[2] * edge2[0] - ray_direction[0] * edge2[2]
    h2 = ray_direction[0] * edge2[1] - ray_direction[1] * edge2[0]

    a = edge1[0] * h0 + edge1[1] * h1 + edge1[2] * h2

    if abs(a) < epsilon:
        return -1.0

    f = 1.0 / a
    s = ray_origin - v0
    u = f * (s[0] * h0 + s[1] * h1 + s[2] * h2)

    if u < 0.0 or u > 1.0:
        return -1.0

    # Cross product s × edge1
    q0 = s[1] * edge1[2] - s[2] * edge1[1]
    q1 = s[2] * edge1[0] - s[0] * edge1[2]
    q2 = s[0] * edge1[1] - s[1] * edge1[0]

    v = f * (ray_direction[0] * q0 + ray_direction[1] * q1 + ray_direction[2] * q2)

    if v < 0.0 or u + v > 1.0:
        return -1.0

    t = f * (edge2[0] * q0 + edge2[1] * q1 + edge2[2] * q2)

    if t > epsilon:
        return t

    return -1.0


@nb.njit(fastmath=True, parallel=True, cache=True)
def raycast_batch(origins, directions, vertices, faces):
    """Batch raycast all vectors at once using Numba parallelization"""
    n_rays = len(origins)
    n_triangles = len(faces) // 3
    distances = np.zeros(n_rays, dtype=np.float32)

    for ray_idx in nb.prange(n_rays):
        origin = origins[ray_idx]
        direction = directions[ray_idx]
        max_dist = 0.0

        for tri_idx in range(n_triangles):
            i0 = faces[tri_idx * 3]
            i1 = faces[tri_idx * 3 + 1]
            i2 = faces[tri_idx * 3 + 2]

            v0 = vertices[i0]
            v1 = vertices[i1]
            v2 = vertices[i2]

            t = ray_triangle_intersection_numba(origin, direction, v0, v1, v2)
            if t > 0:
                max_dist = max(max_dist, t)

        distances[ray_idx] = max_dist

    return distances


def create_perpendicular_vectors(vertices, faces, axis_choice, spacing):
    """Create vectors perpendicular to the chosen axis using fast batch raycasting"""

    print(f"Creating perpendicular vectors with spacing {spacing}...")
    start_time = time.time()

    # Define axis directions
    axis_dirs = np.array([
        [1.0, 0.0, 0.0],  # X-axis
        [0.0, 1.0, 0.0],  # Y-axis
        [0.0, 0.0, 1.0]  # Z-axis
    ], dtype=np.float32)

    axis_dir = axis_dirs[axis_choice]

    # Find two perpendicular vectors
    if abs(axis_dir[0]) < 0.9:
        temp = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        temp = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    perp1 = np.cross(axis_dir, temp)
    perp1 = perp1 / np.linalg.norm(perp1)

    perp2 = np.cross(axis_dir, perp1)
    perp2 = perp2 / np.linalg.norm(perp2)

    # Find the extent of the model along the chosen axis
    axis_coords = np.dot(vertices, axis_dir)
    min_coord = np.min(axis_coords)
    max_coord = np.max(axis_coords)

    print(f"  Axis range: {min_coord:.3f} to {max_coord:.3f}")

    # Generate all positions and directions at once
    positions = np.arange(min_coord, max_coord + spacing, spacing)
    num_radial = 12  # Number of radial directions per position

    # Pre-allocate arrays for batch processing
    all_origins = []
    all_directions = []
    position_indices = []

    for idx, pos in enumerate(positions):
        origin = axis_dir * pos

        for i in range(num_radial):
            angle = 2 * np.pi * i / num_radial
            direction = perp1 * np.cos(angle) + perp2 * np.sin(angle)
            direction = direction / np.linalg.norm(direction)

            all_origins.append(origin)
            all_directions.append(direction)
            position_indices.append(idx)

    all_origins = np.array(all_origins, dtype=np.float32)
    all_directions = np.array(all_directions, dtype=np.float32)

    print(f"  Raycasting {len(all_origins)} rays...")

    # Batch raycast all at once (FAST!)
    distances = raycast_batch(all_origins, all_directions, vertices, faces)

    # Filter and check which positions have valid mesh
    position_has_mesh = np.zeros(len(positions), dtype=bool)
    for i, dist in enumerate(distances):
        if dist > 0.01:
            pos_idx = position_indices[i]
            position_has_mesh[pos_idx] = True

    # Build vector data only for valid rays
    vector_data = []
    vectors_created = 0

    for i, (origin, direction, dist) in enumerate(zip(all_origins, all_directions, distances)):
        pos_idx = position_indices[i]

        # Only create vector if this position has mesh and distance is valid
        if position_has_mesh[pos_idx] and dist > 0.01:
            end_point = origin + direction * dist
            vectors_created += 1

            # Add line (origin to end_point) with color gradient
            vector_data.append([origin[0], origin[1], origin[2], 1.0, 1.0, 0.0])  # Yellow
            vector_data.append([end_point[0], end_point[1], end_point[2], 1.0, 0.5, 0.0])  # Orange

    result = np.array(vector_data, dtype=np.float32)
    elapsed = time.time() - start_time
    print(f"  ✓ Created {vectors_created} perpendicular vectors in {elapsed:.2f}s")
    return result


# ============================================================================
# VIEWER CLASS
# ============================================================================

class RacketAxisViewer:
    def __init__(self, obj_file):
        # CONFIGURABLE PARAMETERS
        self.vector_spacing = 0.1  # Spacing between vectors along axis
        self.axis_choice = 2  # Default to Z-axis (0=X, 1=Y, 2=Z)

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

        self.window = glfw.create_window(1600, 900, "Racket Axis Viewer", None, None)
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
        glfw.set_key_callback(self.window, self.key_callback)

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

        # Create VAO/VBO for axis and vectors (will be updated dynamically)
        self.axis_vao = glGenVertexArrays(1)
        self.axis_vbo = glGenBuffers(1)

        self.vector_vao = glGenVertexArrays(1)
        self.vector_vbo = glGenBuffers(1)

        # Initialize with default axis
        self.update_axis_and_vectors()

        print(f"\n✓ GPU setup complete")
        print(f"  OpenGL Version: {glGetString(GL_VERSION).decode()}")
        print(f"  GPU: {glGetString(GL_RENDERER).decode()}")

    def update_axis_and_vectors(self):
        """Update the axis line and perpendicular vectors based on current axis choice"""
        axis_names = ['X', 'Y', 'Z']
        axis_colors = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]

        print(
            f"\n=== Switching to {axis_names[self.axis_choice]}-axis (color: {['Red', 'Green', 'Blue'][self.axis_choice]}) ===")

        # Create principal axis line
        axis_length = 2.0  # Extended beyond the model
        axis_line = np.zeros((2, 6), dtype=np.float32)

        # Line from -axis_length to +axis_length
        axis_line[0, self.axis_choice] = -axis_length
        axis_line[1, self.axis_choice] = axis_length
        axis_line[0, 3:6] = axis_colors[self.axis_choice]
        axis_line[1, 3:6] = axis_colors[self.axis_choice]

        # Update axis VBO
        glBindVertexArray(self.axis_vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.axis_vbo)
        glBufferData(GL_ARRAY_BUFFER, axis_line.nbytes, axis_line, GL_DYNAMIC_DRAW)

        # Position attribute
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 24, ctypes.c_void_p(0))
        glEnableVertexAttribArray(0)
        # Color attribute
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 24, ctypes.c_void_p(12))
        glEnableVertexAttribArray(1)

        glBindVertexArray(0)

        # Create perpendicular vectors
        vector_data = create_perpendicular_vectors(
            self.vertices, self.indices, self.axis_choice, self.vector_spacing
        )

        self.num_vector_lines = len(vector_data) // 2

        # Update vector VBO
        glBindVertexArray(self.vector_vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.vector_vbo)
        glBufferData(GL_ARRAY_BUFFER, vector_data.nbytes, vector_data, GL_DYNAMIC_DRAW)

        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 24, ctypes.c_void_p(0))
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 24, ctypes.c_void_p(12))
        glEnableVertexAttribArray(1)

        glBindVertexArray(0)

    def key_callback(self, window, key, scancode, action, mods):
        if action == glfw.PRESS:
            if key == glfw.KEY_1:
                self.axis_choice = 0
                self.update_axis_and_vectors()
            elif key == glfw.KEY_2:
                self.axis_choice = 1
                self.update_axis_and_vectors()
            elif key == glfw.KEY_3:
                self.axis_choice = 2
                self.update_axis_and_vectors()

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

        glUniformMatrix4fv(glGetUniformLocation(self.shader, "model"), 1, GL_TRUE, identity)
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

        # ===== Draw principal axis =====
        glUseProgram(self.axis_shader)
        glUniformMatrix4fv(glGetUniformLocation(self.axis_shader, "model"), 1, GL_TRUE, identity)
        glUniformMatrix4fv(glGetUniformLocation(self.axis_shader, "view"), 1, GL_TRUE, view)
        glUniformMatrix4fv(glGetUniformLocation(self.axis_shader, "projection"), 1, GL_TRUE, projection)

        glLineWidth(4.0)
        glBindVertexArray(self.axis_vao)
        glDrawArrays(GL_LINES, 0, 2)
        glBindVertexArray(0)

        # ===== Draw perpendicular vectors =====
        glLineWidth(2.0)
        glBindVertexArray(self.vector_vao)
        glDrawArrays(GL_LINES, 0, self.num_vector_lines * 2)
        glBindVertexArray(0)

    def run(self):
        """Main loop"""
        axis_names = ['X-axis (Red)', 'Y-axis (Green)', 'Z-axis (Blue)']
        print("\nControls:")
        print("  - Left mouse drag: Rotate camera")
        print("  - Scroll wheel: Zoom in/out")
        print("  - Keys 1, 2, 3: Switch between X, Y, Z axes")
        print("  - ESC: Exit")
        print(f"\nCurrent axis: {axis_names[self.axis_choice]}")
        print(f"Vector spacing: {self.vector_spacing}")
        print("=" * 70 + "\n")

        frame_count = 0
        last_time = time.time()

        while not glfw.window_should_close(self.window):
            # Render
            self.render()

            # Display FPS
            frame_count += 1
            current_time = time.time()
            if current_time - last_time >= 1.0:
                fps = frame_count / (current_time - last_time)
                glfw.set_window_title(self.window,
                                      f"Racket Axis Viewer | Axis: {axis_names[self.axis_choice]} | FPS: {fps:.0f}")
                frame_count = 0
                last_time = current_time

            glfw.swap_buffers(self.window)
            glfw.poll_events()
            if glfw.get_key(self.window, glfw.KEY_ESCAPE) == glfw.PRESS:
                break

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

    try:
        viewer = RacketAxisViewer(obj_file)
        viewer.run()
    except FileNotFoundError:
        print(f"\n❌ Error: Could not find '{obj_file}'")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)