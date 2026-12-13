"""Tests for the encoder counts as the driver and the bench tool report them.

A count runs from its controller's power-up. A wheel that turns backward past that count must
read a small negative count, continuous through zero, not one that jumped by 2**32 ticks:
- the wheel joint positions the driver publishes on /strafer/joint_states, in radians;
- the counts diagnose_roboclaw.py prints.

The serial layer is test_port_fence's fake.
"""

import struct
from types import SimpleNamespace

import pytest
from strafer_shared.constants import ENCODER_TICKS_TO_RADIANS, WHEEL_JOINT_NAMES

from strafer_driver.roboclaw_interface import _crc16

# test/ has no __init__.py, so pytest puts it on sys.path; the imported autouse fixtures apply here.
from test_port_fence import (  # noqa: F401
    FRONT,
    REAR,
    FakeRoboClaw,
    _shutdown_rclpy,
    build_node,
    patched,
    robot,
    run_diagnose,
)

# The manual's numbers, written out as in test_port_fence.
READ_ENCODER = {16: 1, 17: 2}  # command: motor
FL, FR, RL, RR = range(4)  # the node's wheel order: front M1, front M2, rear M1, rear M2


class CountingRoboClaw(FakeRoboClaw):
    """Answers the encoder count reads (commands 16 and 17) with each motor's count.

    The controller keeps the count in a 32-bit register, so a count below zero goes on the
    wire as its two's complement: -1 is 0xFFFFFFFF.
    """

    def __init__(self, address):
        super().__init__(address)
        self.counts = {1: 0, 2: 0}

    def respond(self, packet):
        reply = super().respond(packet)
        if not reply or packet[1] not in READ_ENCODER:
            return reply
        register = self.counts[READ_ENCODER[packet[1]]] % 2**32
        payload = struct.pack(">I", register) + b"\x00"
        return payload + struct.pack(">H", _crc16(packet[:2] + payload))


def bus_with(front, rear=None):
    """The camera at ttyACM0, *front* at ttyACM2 (roboclaw2) and *rear* at ttyACM1 (roboclaw1)."""
    bus = robot()
    bus.devices["/dev/ttyACM2"] = bus.devices["/dev/roboclaw2"] = front
    if rear is not None:
        bus.devices["/dev/ttyACM1"] = bus.devices["/dev/roboclaw1"] = rear
    return bus


@pytest.fixture
def driver(patched, monkeypatch):
    """The driver on two counting controllers, its joint states caught as it publishes them.

    Its ticks also publish odometry and TF: keep them on this host, off the stack's domain.
    """
    monkeypatch.setenv("ROS_LOCALHOST_ONLY", "1")
    monkeypatch.setenv("ROS_DOMAIN_ID", "77")
    front, rear = CountingRoboClaw(FRONT), CountingRoboClaw(REAR)
    patched(bus_with(front, rear))
    node, refusal = build_node(auto_detect="true")
    assert refusal is None, repr(refusal)
    published = []
    node._joint_pub = SimpleNamespace(publish=published.append)
    yield node, front, rear, published
    node.destroy_node()


def test_positions_stay_continuous_through_zero_on_every_motor(driver):
    """FL and RL (M1) step from 3 down through 0 to -5, as a backward spin from a small count
    does; FR and RR (M2) step from -3 up through 0 to 5, so each motor's read crosses zero."""
    node, front, rear, published = driver
    m1_steps = list(range(3, -6, -1))
    m2_steps = list(range(-3, 6))
    for m1, m2 in zip(m1_steps, m2_steps):
        front.counts[1] = rear.counts[1] = m1
        front.counts[2] = rear.counts[2] = m2
        node._timer_callback()

    assert len(published) == len(m1_steps)
    assert all(list(js.name) == list(WHEEL_JOINT_NAMES) for js in published)
    for wheel, steps, tick in (
        (FL, m1_steps, -1), (RL, m1_steps, -1), (FR, m2_steps, 1), (RR, m2_steps, 1),
    ):
        positions = [js.position[wheel] for js in published]
        assert positions == pytest.approx([c * ENCODER_TICKS_TO_RADIANS for c in steps]), wheel
        moves = [b - a for a, b in zip(positions, positions[1:])]
        assert moves == pytest.approx([tick * ENCODER_TICKS_TO_RADIANS] * len(moves)), wheel
    assert published[-1].position[FL] < 0.0 and published[-1].position[RL] < 0.0
    assert published[0].position[FR] < 0.0 and published[0].position[RR] < 0.0


def test_diagnose_prints_the_signed_count(patched, capsys):
    """Its duty test prints each motor's count as read: below zero, negative."""
    front = CountingRoboClaw(FRONT)
    front.counts = {1: -5, 2: -3}
    patched(bus_with(front))

    run_diagnose("--front", "/dev/roboclaw2", "--front-only", "--drive")

    out = capsys.readouterr().out
    assert "Encoder: -5" in out and "Encoder: -3" in out, out
    assert "4294967291" not in out and "4294967293" not in out, out
