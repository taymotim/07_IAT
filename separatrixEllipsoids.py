import numpy as np
from OpenGL.GL import *
from OpenGL.GLU import *
from OpenGL.GLUT import *
import sys

# Physical parameters
I1, I2, I3 = 10.0, 20.0, 30.0  # Principal moments of inertia
omega1, omega2, omega3 = 0.5, 5, 0.5  # Initial angular velocities

# Compute conserved quantities
E = 0.5 * (I1 * omega1 ** 2 + I2 * omega2 ** 2 + I3 * omega3 ** 2)  # Energy
L = np.sqrt((I1 * omega1) ** 2 + (I2 * omega2) ** 2 + (I3 * omega3) ** 2)  # Angular momentum magnitude

# Global variables
rotation_x = 20
rotation_y = 30
last_x = 0
last_y = 0
is_dragging = False
display_mode = 0  # 0: ellipsoid 1, 1: both ellipsoids, 2: all with separatrix

# Vertex and fragment shader sources
vertex_shader_source = """
#version 120
varying vec3 normal;
varying vec3 position;

void main() {
    normal = normalize(gl_NormalMatrix * gl_Normal);
    position = vec3(gl_ModelViewMatrix * gl_Vertex);
    gl_Position = gl_ProjectionMatrix * gl_ModelViewMatrix * gl_Vertex;
}
"""

fragment_shader_source = """
#version 120
varying vec3 normal;
varying vec3 position;
uniform vec4 color;

void main() {
    vec3 lightDir = normalize(vec3(5.0, 5.0, 5.0) - position);
    vec3 norm = normalize(normal);

    float diff = max(dot(norm, lightDir), 0.0);
    float ambient = 0.3;
    float lighting = ambient + diff * 0.7;

    gl_FragColor = vec4(color.rgb * lighting, color.a);
}
"""


def compile_shader(source, shader_type):
    """Compile a shader"""
    shader = glCreateShader(shader_type)
    glShaderSource(shader, source)
    glCompileShader(shader)

    if not glGetShaderiv(shader, GL_COMPILE_STATUS):
        error = glGetShaderInfoLog(shader).decode()
        print(f"Shader compilation error: {error}")
        return None

    return shader


def create_shader_program():
    """Create and link shader program"""
    vertex_shader = compile_shader(vertex_shader_source, GL_VERTEX_SHADER)
    fragment_shader = compile_shader(fragment_shader_source, GL_FRAGMENT_SHADER)

    program = glCreateProgram()
    glAttachShader(program, vertex_shader)
    glAttachShader(program, fragment_shader)
    glLinkProgram(program)

    if not glGetProgramiv(program, GL_LINK_STATUS):
        error = glGetProgramInfoLog(program).decode()
        print(f"Program linking error: {error}")
        return None

    return program


def create_ellipsoid(a, b, c, segments=40):
    """Create vertices, normals, and indices for an ellipsoid"""
    vertices = []
    normals = []
    indices = []

    for lat in range(segments + 1):
        theta = lat * np.pi / segments
        sin_theta = np.sin(theta)
        cos_theta = np.cos(theta)

        for lon in range(segments + 1):
            phi = lon * 2 * np.pi / segments
            sin_phi = np.sin(phi)
            cos_phi = np.cos(phi)

            x = a * cos_phi * sin_theta
            y = b * sin_phi * sin_theta
            z = c * cos_theta

            vertices.extend([x, y, z])

            # Normal (gradient of ellipsoid equation)
            nx = x / (a * a)
            ny = y / (b * b)
            nz = z / (c * c)
            length = np.sqrt(nx * nx + ny * ny + nz * nz)
            normals.extend([nx / length, ny / length, nz / length])

    # Create indices
    for lat in range(segments):
        for lon in range(segments):
            first = lat * (segments + 1) + lon
            second = first + segments + 1

            indices.extend([first, second, first + 1])
            indices.extend([second, second + 1, first + 1])

    return np.array(vertices, dtype=np.float32), np.array(normals, dtype=np.float32), np.array(indices, dtype=np.uint32)


def create_separatrix(segments=60):
    """Create separatrix surface based on the saddle point energy"""
    vertices = []
    normals = []
    indices = []

    # Separatrix energy (saddle point between I2 and I3)
    E_sep = L ** 2 / (2 * I2)

    # Create surface for omega1 = 0 (separatrix condition)
    u_range = np.sqrt(2 * E_sep / I2) * 1.2
    v_range = np.sqrt(2 * E_sep / I3) * 1.2

    for i in range(segments + 1):
        u = -u_range + 2 * u_range * i / segments
        for j in range(segments + 1):
            v = -v_range + 2 * v_range * j / segments

            # For the separatrix: E = (I2*omega2^2 + I3*omega3^2)/2
            # L^2 = (I2*omega2)^2 + (I3*omega3)^2
            # omega1 = 0 at separatrix

            omega2_val = u
            omega3_val = v

            # Constraint from angular momentum conservation
            L_component_sq = (I2 * omega2_val) ** 2 + (I3 * omega3_val) ** 2

            if L_component_sq <= L ** 2:
                omega1_val = np.sqrt(max(0, (L ** 2 - L_component_sq) / I1 ** 2))
            else:
                omega1_val = 0

            # Scale for visualization
            x = omega1_val
            y = omega2_val
            z = omega3_val

            vertices.extend([x, y, z])

            # Approximate normal
            eps = 0.01
            if i < segments and j < segments:
                u_next = -u_range + 2 * u_range * (i + 1) / segments
                v_next = -v_range + 2 * v_range * (j + 1) / segments

                dx_du = eps
                dy_du = u_next - u
                dz_du = 0

                dx_dv = 0
                dy_dv = 0
                dz_dv = v_next - v

                nx = dy_du * dz_dv - dz_du * dy_dv
                ny = dz_du * dx_dv - dx_du * dz_dv
                nz = dx_du * dy_dv - dy_du * dx_dv

                length = np.sqrt(nx * nx + ny * ny + nz * nz)
                if length > 0:
                    normals.extend([nx / length, ny / length, nz / length])
                else:
                    normals.extend([0, 0, 1])
            else:
                normals.extend([0, 0, 1])

    # Create indices
    for i in range(segments):
        for j in range(segments):
            first = i * (segments + 1) + j
            second = first + segments + 1

            indices.extend([first, second, first + 1])
            indices.extend([second, second + 1, first + 1])

    return np.array(vertices, dtype=np.float32), np.array(normals, dtype=np.float32), np.array(indices, dtype=np.uint32)


def init_gl():
    """Initialize OpenGL settings"""
    global shader_program

    glEnable(GL_DEPTH_TEST)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glClearColor(0.05, 0.05, 0.08, 1.0)

    # Create shader program
    shader_program = create_shader_program()


def draw_mesh(vertices, normals, indices, color):
    """Draw a mesh with vertices, normals, and indices using shaders"""
    glUseProgram(shader_program)

    color_loc = glGetUniformLocation(shader_program, "color")
    glUniform4f(color_loc, *color)

    glEnableClientState(GL_VERTEX_ARRAY)
    glEnableClientState(GL_NORMAL_ARRAY)

    glVertexPointer(3, GL_FLOAT, 0, vertices)
    glNormalPointer(GL_FLOAT, 0, normals)

    glDrawElements(GL_TRIANGLES, len(indices), GL_UNSIGNED_INT, indices)

    glDisableClientState(GL_VERTEX_ARRAY)
    glDisableClientState(GL_NORMAL_ARRAY)

    glUseProgram(0)


def display():
    """Display callback function"""
    global display_mode

    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
    glLoadIdentity()

    # Camera setup
    gluLookAt(0, 0, 8, 0, 0, 0, 0, 1, 0)

    # Apply rotation
    glRotatef(rotation_x, 1, 0, 0)
    glRotatef(rotation_y, 0, 1, 0)

    # Energy ellipsoid: (I1*omega1^2)/2E + (I2*omega2^2)/2E + (I3*omega3^2)/2E = 1
    # Semi-axes: sqrt(2E/I1), sqrt(2E/I2), sqrt(2E/I3)
    a_energy = np.sqrt(2 * E / I1)
    b_energy = np.sqrt(2 * E / I2)
    c_energy = np.sqrt(2 * E / I3)

    if display_mode >= 0:
        # Draw energy ellipsoid
        vertices1, normals1, indices1 = create_ellipsoid(a_energy, b_energy, c_energy)
        draw_mesh(vertices1, normals1, indices1, (0.2, 0.5, 0.9, 0.4))

    if display_mode >= 1:
        # Angular momentum ellipsoid: (I1*omega1)^2/L^2 + (I2*omega2)^2/L^2 + (I3*omega3)^2/L^2 = 1
        # Semi-axes: L/I1, L/I2, L/I3
        a_momentum = L / I1
        b_momentum = L / I2
        c_momentum = L / I3

        vertices2, normals2, indices2 = create_ellipsoid(a_momentum, b_momentum, c_momentum)
        draw_mesh(vertices2, normals2, indices2, (0.9, 0.3, 0.2, 0.4))

    if display_mode >= 2:
        # Draw separatrix
        vertices3, normals3, indices3 = create_separatrix()
        draw_mesh(vertices3, normals3, indices3, (0.2, 0.8, 0.3, 0.35))

    glutSwapBuffers()


def reshape(width, height):
    """Reshape callback function"""
    if height == 0:
        height = 1

    glViewport(0, 0, width, height)
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    gluPerspective(45.0, width / height, 0.1, 100.0)
    glMatrixMode(GL_MODELVIEW)


def mouse(button, state, x, y):
    """Mouse click callback"""
    global is_dragging, last_x, last_y

    if button == GLUT_LEFT_BUTTON:
        if state == GLUT_DOWN:
            is_dragging = True
            last_x = x
            last_y = y
        else:
            is_dragging = False


def motion(x, y):
    """Mouse motion callback"""
    global rotation_x, rotation_y, last_x, last_y

    if is_dragging:
        dx = x - last_x
        dy = y - last_y

        rotation_y += dx * 0.5
        rotation_x += dy * 0.5

        last_x = x
        last_y = y

        glutPostRedisplay()


def keyboard(key, x, y):
    """Keyboard callback"""
    global display_mode

    if key == b'\x1b':  # ESC key
        sys.exit()
    elif key == b' ':  # SPACE key
        display_mode = (display_mode + 1) % 3
        glutPostRedisplay()


def main():
    """Main function"""
    glutInit(sys.argv)
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB | GLUT_DEPTH)
    glutInitWindowSize(900, 700)
    glutCreateWindow(b"Rigid Body Dynamics: Energy, Angular Momentum, and Separatrix")

    init_gl()

    glutDisplayFunc(display)
    glutReshapeFunc(reshape)
    glutMouseFunc(mouse)
    glutMotionFunc(motion)
    glutKeyboardFunc(keyboard)

    print("Physical Parameters:")
    print(f"Moments of Inertia: I1={I1}, I2={I2}, I3={I3}")
    print(f"Initial Angular Velocities: ω1={omega1}, ω2={omega2}, ω3={omega3}")
    print(f"Energy E = {E:.3f}")
    print(f"Angular Momentum |L| = {L:.3f}")
    print("\nControls:")
    print("- SPACE: Toggle display modes")
    print("  Mode 0: Energy ellipsoid (blue)")
    print("  Mode 1: Energy + Angular momentum ellipsoids (blue + red)")
    print("  Mode 2: All surfaces + Separatrix (+ green)")
    print("- Left mouse drag: Rotate view")
    print("- ESC: Exit")

    glutMainLoop()


if __name__ == "__main__":
    main()