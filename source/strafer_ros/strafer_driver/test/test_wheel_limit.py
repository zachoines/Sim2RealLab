"""A twist that asks a wheel for more than its rated speed is slowed as a whole.

Cutting the fastest wheel alone would send the robot along another curve than the one asked
for. The serial layer is test_port_fence's fake.
"""

import struct

import numpy as np
import pytest
from geometry_msgs.msg import Twist

from strafer_shared.constants import MAX_LINEAR_VEL
from strafer_shared.mecanum_kinematics import K, encoder_ticks_to_body_velocity

# test/ has no __init__.py, so pytest puts it on sys.path; the imported autouse fixtures apply.
from test_port_fence import _shutdown_rclpy, build_node, patched, robot  # noqa: F401

DRIVE_M1M2_SPEED = 37  # the manual's number, written out as in test_port_fence


@pytest.mark.parametrize(
    "asked, slowed",
    [
        # driving, strafing and turning at once, each within its own limit
        ((0.784, 0.3, 2.093), True),
        ((-0.784, 0.3, -2.093), True),
        ((1.5, 0.0, 3.0), True),
        # within the wheels' rated speed: driven as asked
        ((0.784, 0.0, 2.093), False),
        ((0.3, -0.2, 2.5), False),
    ],
)
def test_the_driven_curve_is_the_asked_one(patched, asked, slowed):  # noqa: F811
    bus = patched(robot(front_tty="/dev/ttyACM2", rear_tty="/dev/ttyACM1"))
    node, refusal = build_node(auto_detect="true")
    assert refusal is None, repr(refusal)
    twist = Twist()
    twist.linear.x, twist.linear.y, twist.angular.z = asked
    node._cmd_vel_callback(twist)
    node._timer_callback()
    drives = {
        port: struct.unpack(">ii", data[2:10])
        for port, data in bus.packets()
        if data[1] == DRIVE_M1M2_SPEED
    }
    front, rear = drives["/dev/roboclaw2"], drives["/dev/roboclaw1"]
    node.destroy_node()

    share = MAX_LINEAR_VEL / (abs(asked[0]) + abs(asked[1]) + K * abs(asked[2]))
    assert (share < 1.0) == slowed
    driven = encoder_ticks_to_body_velocity(np.array([*front, *rear], dtype=float))
    # The controllers take whole ticks per second, about 0.6 mm/s of a wheel's rim.
    np.testing.assert_allclose(driven, np.array(asked) * min(1.0, share), atol=2e-3)
