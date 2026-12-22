"""Pins the RealSense filter and AE values perception.launch.py passes to
rs_launch.py, and checks the installed wrapper still declares each name.
Also pins the gyro scale relay's wiring: the wrapper's IMU remapped inside
the RealSense include's scope, one relay outside it, and the IMU filter's
remaps. No camera needed.
"""

import importlib.util
import os

import pytest
from ament_index_python.packages import get_package_share_directory

PKG_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAUNCH_PATH = os.path.join(PKG_SRC, "launch", "perception.launch.py")

# Exactly what the deploy depth path requires of the camera node.
PINNED = {
    "decimation_filter.enable": "false",
    "spatial_filter.enable": "false",
    "temporal_filter.enable": "false",
    "hole_filling_filter.enable": "false",
    "depth_module.enable_auto_exposure": "true",
}


class _CaptureInclude:
    """Stand-in for IncludeLaunchDescription that records the raw
    ``launch_arguments`` the launch file passes, without resolving the
    included rs_launch.py.
    """

    last = None

    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        _CaptureInclude.last = self


def _load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def rs_launch_args(monkeypatch):
    # Loaded from the source tree, not share/: the test runner does not
    # rebuild strafer_perception, so the installed copy can be stale.
    mod = _load_module(LAUNCH_PATH, "perception_launch")
    monkeypatch.setattr(mod, "IncludeLaunchDescription", _CaptureInclude)
    mod.generate_launch_description()
    return dict(_CaptureInclude.last.kwargs["launch_arguments"])


class TestRealsenseFilterContract:

    @pytest.mark.parametrize("name,value", sorted(PINNED.items()))
    def test_launch_requests_pinned_value(self, rs_launch_args, name, value):
        assert rs_launch_args.get(name) == value, (
            f"perception.launch.py must pass {name}={value!r} to rs_launch.py "
            f"explicitly; got {rs_launch_args.get(name)!r}"
        )

    def test_no_params_file_or_config_file_override(self, rs_launch_args):
        # rs_launch.py applies a config_file after the launch arguments, so
        # it would override the pins above. Adopting one means replacing this
        # with a check that the file sets no PINNED key.
        assert "config_file" not in rs_launch_args
        assert "params_file" not in rs_launch_args

    @pytest.mark.parametrize("name", sorted(PINNED))
    def test_installed_wrapper_declares_pinned_name(self, name):
        # rs_launch.py builds the node's parameters from its own
        # configurable_parameters list; a name missing from it is warned
        # about ("Parameter ... is not supported") and never reaches the
        # node, so a wrapper bump that renamed one would make the pin inert.
        rs_dir = get_package_share_directory("realsense2_camera")
        rs = _load_module(
            os.path.join(rs_dir, "launch", "rs_launch.py"), "rs_launch"
        )
        declared = {p["name"] for p in rs.configurable_parameters}
        assert name in declared, (
            f"installed rs_launch.py no longer declares {name!r}; the value "
            "perception.launch.py pins for it would be silently dropped"
        )

    def test_no_dropped_global_time_arguments(self, rs_launch_args):
        # rs_launch.py does not declare these, so a value would be dropped and
        # read as if it applied.
        for name in ("depth_module.global_time_enabled",
                     "rgb_camera.global_time_enabled",
                     "motion_module.global_time_enabled"):
            assert name not in rs_launch_args


def _text(value):
    """A launch value as text, whether a string or a list of substitutions."""
    from launch import LaunchContext
    from launch.utilities import perform_substitutions

    if isinstance(value, str):
        return value
    return perform_substitutions(LaunchContext(), list(value))


def _top_level_and_grouped(entities):
    """(entity, inside_group) for each entity, one GroupAction level deep."""
    from launch.actions import GroupAction

    for entity in entities:
        if isinstance(entity, GroupAction):
            for sub in entity.get_sub_entities():
                yield sub, True
        else:
            yield entity, False


@pytest.fixture
def launch_entities(monkeypatch):
    mod = _load_module(LAUNCH_PATH, "perception_launch_gyro")
    monkeypatch.setattr(mod, "IncludeLaunchDescription", _CaptureInclude)
    return list(_top_level_and_grouped(mod.generate_launch_description().entities))


@pytest.fixture
def launch_groups(monkeypatch):
    """The sub-entities of each top-level GroupAction, one list per group."""
    from launch.actions import GroupAction

    mod = _load_module(LAUNCH_PATH, "perception_launch_gyro_groups")
    monkeypatch.setattr(mod, "IncludeLaunchDescription", _CaptureInclude)
    return [
        list(entity.get_sub_entities())
        for entity in mod.generate_launch_description().entities
        if isinstance(entity, GroupAction)
    ]


def _nodes(entities, executable):
    from launch_ros.actions import Node

    return [
        (entity, grouped) for entity, grouped in entities
        if isinstance(entity, Node) and _text(entity.node_executable) == executable
    ]


class TestGyroScaleRelayWiring:
    """The wrapper's united IMU reaches /d555/imu only through the gyro scale relay."""

    def test_wrapper_imu_remapped_to_the_unscaled_topic(self, launch_entities):
        from launch_ros.actions import SetRemap

        grouped = [entity for entity, inside in launch_entities if inside]
        remaps = [
            (_text(e.src), _text(e.dst))
            for e in grouped if isinstance(e, SetRemap)
        ]
        assert remaps == [("/d555/imu", "/d555/imu/unscaled")]
        assert any(isinstance(e, _CaptureInclude) for e in grouped), (
            "the remap must be scoped with the RealSense include"
        )
        assert not any(
            isinstance(e, SetRemap) for e, inside in launch_entities if not inside
        ), "a remap outside the group would reach the relay and the filter"

    def test_remap_set_before_the_include_in_its_own_scope(self, launch_groups):
        from launch.actions import PopLaunchConfigurations, PushLaunchConfigurations
        from launch_ros.actions import SetRemap

        # A Node takes the remaps of its scope when it runs, so the remap must come
        # first in the include's own group, with no pop between the two.
        groups = [g for g in launch_groups if any(isinstance(e, _CaptureInclude) for e in g)]
        assert len(groups) == 1
        kinds = [type(e) for e in groups[0]]
        assert SetRemap in kinds
        remap_at, include_at = kinds.index(SetRemap), kinds.index(_CaptureInclude)
        assert remap_at < include_at
        assert PopLaunchConfigurations not in kinds[remap_at:include_at]
        # The group must open a scope, or the remap stays set for the relay too.
        assert PushLaunchConfigurations in kinds[:remap_at]
        assert PopLaunchConfigurations in kinds[include_at:]

    def test_one_relay_outside_the_remap(self, launch_entities):
        relays = _nodes(launch_entities, "gyro_scale_relay")
        assert len(relays) == 1
        node, grouped = relays[0]
        assert _text(node.node_package) == "strafer_perception"
        # Inside the group its own /d555/imu output would be remapped too.
        assert not grouped

    def test_filter_remaps_unchanged(self, launch_entities):
        filters = _nodes(launch_entities, "imu_filter_madgwick_node")
        assert len(filters) == 1
        node, grouped = filters[0]
        assert not grouped
        remaps = [(_text(src), _text(dst)) for src, dst in node._Node__remappings]
        assert remaps == [
            ("imu/data_raw", "/d555/imu"),
            ("imu/data", "/d555/imu/filtered"),
        ]

    def test_console_script_declared(self):
        with open(os.path.join(PKG_SRC, "setup.py")) as f:
            setup_py = f.read()
        assert '"gyro_scale_relay = strafer_perception.gyro_scale_relay:main"' in setup_py
