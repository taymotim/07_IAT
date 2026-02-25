from pybricks.hubs import PrimeHub
from pybricks.pupdevices import Motor, ColorSensor
from pybricks.parameters import Port, Color
from pybricks.robotics import DriveBase
from pybricks.tools import wait
import math

hub = PrimeHub()
left_motor = Motor(Port.A)
right_motor = Motor(Port.B)
color_sensor = ColorSensor(Port.C)
robot = DriveBase(left_motor, right_motor, wheel_diameter=56, axle_track=114)

# --- Variables ---
x, y = 0.0, 0.0
heading_offset = hub.imu.heading()  # initial heading baseline
last_distance = 0.0

#Update x, y based on  distance and direction
def update_position():
    global x, y, last_distance
    distance = robot.distance()
    delta = distance - last_distance
    last_distance = distance

    heading = math.radians(hub.imu.heading() - heading_offset)
    x += delta * math.cos(heading)
    y += delta * math.sin(heading)
    return x, y

#Move forward until we see white and return pos (x, y)
def get_white_point():
    while color_sensor.color() != Color.WHITE:
        robot.drive(50, 0)
        update_position()
        wait(10)
    robot.stop()
    update_position()
    return (x, y)

#  Find two white points
p1 = get_white_point()
robot.straight(100)
p2 = get_white_point()

# Compute line equation y = a*x + b
x1, y1 = p1
x2, y2 = p2
if abs(x2 - x1) < 1e-6:
    vertical_line = True
    x_line = x1
else:
    vertical_line = False
    a = (y2 - y1) / (x2 - x1)
    b = y1 - a * x1

# Follow the line
def distance_to_line(px, py):
    if vertical_line:
        return px - x_line
    else:
        return (a * px - py + b) / math.sqrt(a**2 + 1)

# Control parameters
kp_pos = 3.0
kp_gyro = 2.0
base_speed = 100

while True:
    update_position()
    d = distance_to_line(x, y)

    line_angle = math.atan2(y2 - y1, x2 - x1)
    heading_error = math.radians(hub.imu.heading() - heading_offset) - line_angle
    heading_error = (heading_error + math.pi) % (2 * math.pi) - math.pi

    turn_rate = -kp_pos * d - kp_gyro * math.degrees(heading_error)
    robot.drive(base_speed, turn_rate)

    if color_sensor.color() != Color.WHITE:
        # Here you could just set some correction, so i won't do it
        pass

    wait(20)