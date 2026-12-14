"""The sim bridge publishes its depth as the D555's driver does: ``16UC1`` millimetres, 0 for no return.

``depth_to_z16`` turns the renderer's float metres into Z16. Over the renderer's whole range, near clip to far clip, a
depth decodes (millimetres × ``D555_Z16_M_PER_UNIT``, as the node and the goal projection decode it) to within half a
millimetre. A pixel with no return (non-finite, or not positive) is 0. Depth past the policy's 6 m clamp keeps its
millimetres. ``_publish_depth`` puts that on the wire with its encoding, its step and half ``32FC1``'s bytes; it runs
here against stand-in ROS message modules, since rclpy is not importable without Kit.
"""

from __future__ import annotations

import contextlib
import importlib
import sys
import types

import numpy as np
import pytest

from strafer_shared.constants import (
    D555_RENDER_FAR_CLIP_M,
    D555_Z16_M_PER_UNIT,
    DEPTH_CLIP_FAR,
    DEPTH_SIM_CLIP_NEAR,
    PERCEPTION_HEIGHT,
    PERCEPTION_WIDTH,
)

import strafer_lab.bridge as bridge_pkg
from strafer_lab.bridge.depth_encoding import depth_to_z16

PUBLISHER = "strafer_lab.bridge.async_camera_publisher"


def test_every_rendered_depth_decodes_to_within_half_a_millimetre():
    depth = np.linspace(DEPTH_SIM_CLIP_NEAR, D555_RENDER_FAR_CLIP_M, 2_000_003, dtype=np.float32)
    decoded = depth_to_z16(depth).astype(np.float64) * D555_Z16_M_PER_UNIT
    assert np.abs(decoded - depth.astype(np.float64)).max() <= 0.5 * D555_Z16_M_PER_UNIT + 1e-9


def test_a_pixel_with_no_return_is_zero_and_a_hit_never_is():
    depth = np.array([np.nan, np.inf, -np.inf, 0.0, -0.0, -1.0, 1e-5], dtype=np.float32)
    assert depth_to_z16(depth).tolist() == [0, 0, 0, 0, 0, 0, 1]


def test_depth_past_the_policys_clamp_keeps_its_millimetres_and_the_format_saturates():
    depth = np.array([DEPTH_CLIP_FAR + 1.5, D555_RENDER_FAR_CLIP_M, 65.0, 65.5354, 65.5356, 70.0], dtype=np.float32)
    ceiling = int(np.iinfo(np.uint16).max)  # the format's 65.535 m, not the renderer's far clip
    expected = [int(round((DEPTH_CLIP_FAR + 1.5) * 1000)), 50_000, 65_000, 65_535, ceiling, ceiling]
    assert depth_to_z16(depth).tolist() == expected


def test_the_shape_is_kept_and_the_frame_is_half_the_float_frame():
    depth = np.full((PERCEPTION_HEIGHT, PERCEPTION_WIDTH), 2.0, dtype=np.float32)
    z16 = depth_to_z16(depth)
    assert z16.dtype == np.uint16 and z16.shape == depth.shape
    assert z16.nbytes == depth.nbytes // 2 == PERCEPTION_WIDTH * PERCEPTION_HEIGHT * 2


@contextlib.contextmanager
def _stand_in_publisher(monkeypatch):
    """async_camera_publisher, imported afresh over stand-in rclpy and sensor_msgs modules. Afterwards, once the
    monkeypatch is undone, neither sys.modules nor the bridge package holds it, and any earlier module comes back."""
    def module(name, **attrs):
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    class _Msg:
        def __init__(self):
            self.header = types.SimpleNamespace(stamp=None, frame_id="")

    class _Any:
        """Stands in for a ROS type: any call, any attribute."""

        def __init__(self, *args, **kwargs):
            pass

        def __getattr__(self, name):
            return name

    module("rclpy")
    module("rclpy.executors", SingleThreadedExecutor=_Any)
    module("rclpy.node", Node=_Any)
    module("rclpy.qos", QoSDurabilityPolicy=_Any(), QoSHistoryPolicy=_Any(), QoSProfile=_Any,
           QoSReliabilityPolicy=_Any())
    module("rclpy.time", Time=_Any)
    module("sensor_msgs")
    module("sensor_msgs.msg", CameraInfo=_Msg, Image=_Msg)
    monkeypatch.delitem(sys.modules, PUBLISHER, raising=False)
    monkeypatch.delattr(bridge_pkg, "async_camera_publisher", raising=False)
    try:
        yield importlib.import_module(PUBLISHER)  # not "from package import": that reads the package attribute first
    finally:
        sys.modules.pop(PUBLISHER, None)  # before the monkeypatch puts back any earlier module and attribute
        vars(bridge_pkg).pop("async_camera_publisher", None)


@pytest.fixture
def publisher_module(monkeypatch):
    with _stand_in_publisher(monkeypatch) as module:
        yield module


@pytest.mark.parametrize("earlier", [False, True])
def test_the_stand_in_publisher_is_fresh_and_leaves_nothing_behind(earlier):
    with pytest.MonkeyPatch.context() as mp:
        sentinel = types.ModuleType(PUBLISHER)
        if earlier:  # a publisher already imported, as in a session with ROS: it is not reused, and it comes back
            mp.setitem(sys.modules, PUBLISHER, sentinel)
            mp.setattr(bridge_pkg, "async_camera_publisher", sentinel, raising=False)
        before = (sys.modules.get(PUBLISHER), vars(bridge_pkg).get("async_camera_publisher"))
        with pytest.MonkeyPatch.context() as inner, _stand_in_publisher(inner) as module:
            assert module.Image.__module__ == __name__ and module is not before[0]
        assert (sys.modules.get(PUBLISHER), vars(bridge_pkg).get("async_camera_publisher")) == before
        assert before == ((sentinel, sentinel) if earlier else (None, None))


def test_the_published_depth_message_is_16uc1_millimetres(publisher_module):
    published = []
    info = types.SimpleNamespace(header=types.SimpleNamespace(stamp=None))
    node = types.SimpleNamespace(
        _depth_stream=types.SimpleNamespace(frame_id="d555_depth_optical_frame"), _depth_info_template=info,
        _depth_image_pub=types.SimpleNamespace(publish=published.append),
        _depth_info_pub=types.SimpleNamespace(publish=published.append),
    )
    depth = np.full((PERCEPTION_HEIGHT, PERCEPTION_WIDTH, 1), 1.2344, dtype=np.float32)  # 1234.4 mm: 1234
    depth[0, 0, 0] = np.inf
    publisher_module.StraferCameraAsyncPublisher._publish_depth(node, depth, stamp="t")
    img = published[0]
    assert (img.encoding, img.is_bigendian, img.height, img.width) == ("16UC1", 0, PERCEPTION_HEIGHT, PERCEPTION_WIDTH)
    assert img.step == PERCEPTION_WIDTH * 2 and len(img.data) == PERCEPTION_WIDTH * PERCEPTION_HEIGHT * 2
    pixels = np.frombuffer(bytes(img.data), dtype="<u2").reshape(PERCEPTION_HEIGHT, PERCEPTION_WIDTH)
    assert pixels[0, 0] == 0 and pixels[0, 1] == 1234 and pixels[-1, -1] == 1234
    assert img.header.stamp == "t" and img.header.frame_id == "d555_depth_optical_frame"
    assert published[1] is info and info.header.stamp == "t"
