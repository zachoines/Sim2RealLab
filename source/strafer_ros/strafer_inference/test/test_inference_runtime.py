"""Node-integration tests for the runtime: model-load failure
modes, reset-trigger wiring, and the recurrent two-pronged determinism
assertion at the policy-stub seam.

These tests spin up rclpy long enough to construct the node; they do
NOT subscribe / publish across the wire. The action server's blocking
``execute_callback`` is driven through a mocked goal handle.
"""

from __future__ import annotations

import array
import json
import math
import os
import re
import threading
import time
import unittest
from types import SimpleNamespace
from typing import Optional
from unittest.mock import MagicMock

import numpy as np
import pytest
import rclpy
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.parameter import Parameter
from rclpy.qos import ReliabilityPolicy
from sensor_msgs.msg import Image

from strafer_shared.constants import (
    GOAL_ARRIVAL_RADIUS_M, PERCEPTION_HEIGHT, PERCEPTION_WIDTH,
    POLICY_MISSION_TIMEOUT_S,
)
from strafer_shared.policy_interface import interpret_action

from strafer_inference.inference_node import (
    _DEPTH_AGE_WINDOW,
    InferenceNode,
    _default_infer_period,
    _hz,
)
from strafer_inference.obs_pipeline import l1_clamp_velocity


@pytest.fixture(scope="module", autouse=True)
def _rclpy_session():
    rclpy.init()
    yield
    rclpy.shutdown()


def _make_overrides(**values) -> list[Parameter]:
    type_map = {
        str: Parameter.Type.STRING,
        bool: Parameter.Type.BOOL,
        int: Parameter.Type.INTEGER,
        float: Parameter.Type.DOUBLE,
    }
    overrides = []
    for name, value in values.items():
        if isinstance(value, list):
            ptype = Parameter.Type.STRING_ARRAY
        else:
            ptype = type_map[type(value)]
        overrides.append(Parameter(name, ptype, value))
    return overrides


class _FakeRecurrentPolicy:
    """Stand-in recurrent policy whose hidden state evolves on call and
    zeros on reset. Mirrors the contract that ``test_recurrent_contract_e2e``
    pins at the cross-format level; the inference node's job is to call
    reset() at the right boundaries, and this stub makes those boundaries
    observable through ``reset_calls`` and through the action stream.
    """

    is_recurrent = True

    def __init__(self) -> None:
        self.call_count = 0
        self.reset_calls = 0
        self._h = 0.0

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        self.call_count += 1
        self._h += float(np.asarray(obs).sum()) * 0.001
        return np.array(
            [
                math.tanh(float(obs[0]) + self._h),
                math.tanh(float(obs[1]) - self._h),
                math.tanh(self._h),
            ],
            dtype=np.float32,
        )

    def reset(self) -> None:
        self.reset_calls += 1
        self._h = 0.0


class _WrongShapePolicy:
    """Recurrent stub whose output is NOT (3,) — drives the node's action-
    shape error branch. Tracks call_count to pin frame-consume ordering."""

    is_recurrent = True

    def __init__(self) -> None:
        self.call_count = 0

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        self.call_count += 1
        return np.zeros(2, dtype=np.float32)

    def reset(self) -> None:
        pass


class _ConstantPolicy:
    """Recurrent stub with a fixed non-zero action, so a published policy
    twist cannot be mistaken for a stop. ``on_call`` runs inside the policy
    call, between the tick's watchdog check and its publish."""

    is_recurrent = True
    ACTION = np.full(3, 0.5, dtype=np.float32)

    def __init__(self) -> None:
        self.on_call = None

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        if self.on_call is not None:
            self.on_call()
        return self.ACTION.copy()

    def reset(self) -> None:
        pass


def _make_pose(x: float, y: float) -> PoseStamped:
    msg = PoseStamped()
    msg.header.frame_id = "map"
    msg.pose.position.x = x
    msg.pose.position.y = y
    msg.pose.orientation.w = 1.0
    return msg


def _image_data(arr: np.ndarray) -> array.array:
    # rclpy validates a bytes payload element by element; an array.array
    # is taken as is, which keeps full-resolution frames cheap to build.
    return array.array("B", arr.tobytes())


def _depth_msg(
    h: int = PERCEPTION_HEIGHT, w: int = PERCEPTION_WIDTH, fill: float = 0.0
) -> Image:
    """A valid 32FC1 depth frame at the policy's resolution; ``_on_depth``
    drops any other shape."""
    msg = Image()
    msg.encoding = "32FC1"
    msg.height = h
    msg.width = w
    msg.data = _image_data(np.full((h, w), fill, dtype=np.float32))
    return msg


def _node(**overrides) -> InferenceNode:
    return InferenceNode(
        parameter_overrides=_make_overrides(model_path="", **overrides)
    )


def _ready_depth_node(**overrides) -> InferenceNode:
    """A DEPTH_SUBGOAL node whose watchdog is clean and whose obs assembly
    succeeds, so a tick reaches the policy call.

    Assembly is stubbed to a fixed vector: these tests are about the tick
    scheduler and the counters, not about obs content, and the real depth
    path needs a full 640x360 frame per tick. ``policy_variant`` is
    overridable, so the same ready state serves a camera-free variant.
    """
    overrides.setdefault("policy_variant", "DEPTH_SUBGOAL")
    node = _node(**overrides)
    node._policy = _FakeRecurrentPolicy()
    node._active_goal_count = 1
    node._last_subgoal_map = _make_pose(1.0, 0.0)
    now = time.monotonic()
    for attr in (
        "_last_imu_rx_t", "_last_joint_states_rx_t",
        "_last_odom_rx_t", "_last_subgoal_rx_t",
    ):
        setattr(node, attr, now)
    node._tf_age_s = lambda: 0.0            # type: ignore[method-assign]
    node._assemble_observation_or_none = (  # type: ignore[method-assign]
        lambda: np.zeros(node._variant.obs_dim, dtype=np.float32)
    )
    node._cmd_vel_pub = MagicMock()
    return node


def _full_depth_msg(fill: float) -> Image:
    """A full-resolution 32FC1 frame, so the real downsample runs."""
    return _depth_msg(PERCEPTION_HEIGHT, PERCEPTION_WIDTH, fill=fill)


def _real_assembly_depth_node(**overrides) -> InferenceNode:
    """A DEPTH_SUBGOAL node that assembles obs for real, so the downsample
    (and the depth-content signature taken on its output) actually runs."""
    from geometry_msgs.msg import TransformStamped
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Imu, JointState

    from strafer_shared.constants import WHEEL_JOINT_NAMES

    # Marshalling a full-resolution Image through rclpy is slow enough to age
    # the once-set receipt times past the real-robot watchdog budget.
    overrides.setdefault("obs_timeout_s", 30.0)
    overrides.setdefault("depth_timeout_s", 30.0)
    node = _node(policy_variant="DEPTH_SUBGOAL", **overrides)
    node._policy = _FakeRecurrentPolicy()
    node._active_goal_count = 1
    now = time.monotonic()
    imu = Imu()
    imu.linear_acceleration.z = 9.81
    node._last_imu = imu
    node._last_imu_rx_t = now
    js = JointState()
    js.name = list(WHEEL_JOINT_NAMES)
    js.velocity = [1.0, -1.0, 1.0, -1.0]
    node._last_joint_states = js
    node._last_joint_states_rx_t = now
    node._last_odom = Odometry()
    node._last_odom_rx_t = now
    node._last_subgoal_map = _make_pose(1.0, 0.0)
    node._last_subgoal_rx_t = now
    tf = TransformStamped()
    tf.transform.rotation.w = 1.0
    node._tf_buffer.lookup_transform = MagicMock(return_value=tf)
    node._tf_age_s = lambda: 0.0            # type: ignore[method-assign]
    node._cmd_vel_pub = MagicMock()
    return node


# =============================================================================
# Sim-only obs-timeout env override
# =============================================================================


class TestObsTimeoutEnvOverride(unittest.TestCase):
    """STRAFER_OBS_TIMEOUT_S loosens the imu/joint_states/odom freshness
    budget for the render-bound sim bridge; unset keeps the real-robot
    yaml default. Same pattern as the executor's OBSERVATION_MAX_AGE_S."""

    def test_env_overrides_obs_sources_only(self) -> None:
        os.environ["STRAFER_OBS_TIMEOUT_S"] = "1.5"
        try:
            node = InferenceNode(
                parameter_overrides=_make_overrides(model_path="")
            )
        finally:
            del os.environ["STRAFER_OBS_TIMEOUT_S"]
        try:
            self.assertEqual(node._timeouts.imu, 1.5)
            self.assertEqual(node._timeouts.joint_states, 1.5)
            self.assertEqual(node._timeouts.odom, 1.5)
            self.assertEqual(node._timeouts.depth, 0.5)  # untouched
            self.assertEqual(node._timeouts.tf, 0.5)     # untouched
        finally:
            node.destroy_node()

    def test_unset_keeps_param_default(self) -> None:
        os.environ.pop("STRAFER_OBS_TIMEOUT_S", None)
        node = InferenceNode(parameter_overrides=_make_overrides(model_path=""))
        try:
            self.assertEqual(node._timeouts.imu, 0.2)
        finally:
            node.destroy_node()


class TestDepthTimeoutEnvOverride(unittest.TestCase):
    """STRAFER_DEPTH_TIMEOUT_S loosens ONLY the depth freshness budget for the
    sim bridge's slow (~3 Hz) depth feed; unset keeps the real-robot yaml
    default. Independent of STRAFER_OBS_TIMEOUT_S (imu/joint_states/odom)."""

    def test_env_overrides_depth_source_only(self) -> None:
        os.environ["STRAFER_DEPTH_TIMEOUT_S"] = "2.0"
        try:
            node = InferenceNode(
                parameter_overrides=_make_overrides(model_path="")
            )
        finally:
            del os.environ["STRAFER_DEPTH_TIMEOUT_S"]
        try:
            self.assertEqual(node._timeouts.depth, 2.0)
            self.assertEqual(node._timeouts.imu, 0.2)          # untouched
            self.assertEqual(node._timeouts.joint_states, 0.2)  # untouched
            self.assertEqual(node._timeouts.odom, 0.2)          # untouched
            self.assertEqual(node._timeouts.tf, 0.5)            # untouched
        finally:
            node.destroy_node()

    def test_unset_keeps_param_default(self) -> None:
        os.environ.pop("STRAFER_DEPTH_TIMEOUT_S", None)
        node = InferenceNode(parameter_overrides=_make_overrides(model_path=""))
        try:
            self.assertEqual(node._timeouts.depth, 0.5)
        finally:
            node.destroy_node()

    def test_obs_and_depth_overrides_are_independent(self) -> None:
        os.environ["STRAFER_OBS_TIMEOUT_S"] = "1.0"
        os.environ["STRAFER_DEPTH_TIMEOUT_S"] = "2.0"
        try:
            node = InferenceNode(
                parameter_overrides=_make_overrides(model_path="")
            )
        finally:
            del os.environ["STRAFER_OBS_TIMEOUT_S"]
            del os.environ["STRAFER_DEPTH_TIMEOUT_S"]
        try:
            self.assertEqual(node._timeouts.imu, 1.0)
            self.assertEqual(node._timeouts.depth, 2.0)
        finally:
            node.destroy_node()


# =============================================================================
# Provider resolution — TRT engine-cache options wired onto the TRT entry
# =============================================================================


class TestResolveOnnxProviders(unittest.TestCase):
    """`_resolve_onnx_providers` keeps the plain string list working and, when
    the TRT engine cache is configured, upgrades only the
    TensorrtExecutionProvider entry to a (name, options) tuple. load_policy
    forwards the mixed list to ORT verbatim."""

    _PREF = [
        "TensorrtExecutionProvider",
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]

    def _node(self, **overrides):
        node = InferenceNode(
            parameter_overrides=_make_overrides(model_path="", **overrides)
        )
        self.addCleanup(node.destroy_node)
        return node

    def test_cache_disabled_returns_plain_string_list(self) -> None:
        node = self._node(onnx_providers=self._PREF, trt_engine_cache_enable=False)
        self.assertEqual(node._resolve_onnx_providers(), self._PREF)

    def test_cache_enabled_no_path_returns_plain_list(self) -> None:
        node = self._node(
            onnx_providers=self._PREF,
            trt_engine_cache_enable=True,
            trt_engine_cache_path="",
        )
        self.assertEqual(node._resolve_onnx_providers(), self._PREF)

    def test_cache_enabled_upgrades_only_trt_entry(self) -> None:
        import shutil
        import tempfile

        cache = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, cache, ignore_errors=True)
        node = self._node(
            onnx_providers=self._PREF,
            trt_engine_cache_enable=True,
            trt_engine_cache_path=cache,
        )
        resolved = node._resolve_onnx_providers()
        trt, cuda, cpu = resolved
        self.assertEqual(cuda, "CUDAExecutionProvider")
        self.assertEqual(cpu, "CPUExecutionProvider")
        self.assertEqual(trt[0], "TensorrtExecutionProvider")
        self.assertTrue(trt[1]["trt_engine_cache_enable"])
        self.assertEqual(trt[1]["trt_engine_cache_path"], cache)
        self.assertTrue(os.path.isdir(cache))

    def test_cpu_only_list_with_cache_enabled_stays_plain(self) -> None:
        # No TRT entry to augment -> plain list even with the cache configured.
        node = self._node(
            onnx_providers=["CPUExecutionProvider"],
            trt_engine_cache_enable=True,
            trt_engine_cache_path="/tmp/does-not-matter",
        )
        self.assertEqual(
            node._resolve_onnx_providers(), ["CPUExecutionProvider"]
        )


# =============================================================================
# ONNX thread pinning — keep a tiny MLP from spinning every core
# =============================================================================


class TestOnnxThreadPinning(unittest.TestCase):
    """load_policy must pin the ONNX intra-op thread count (default 1) so
    a ~50 us MLP does not spin all 6 Jetson cores under the ORT default
    (0 = one spin-waiting thread per core), starving RTAB-Map / Nav2.
    Exercises the real deployed model; skips where it is not present.
    """

    def _model_path(self) -> str:
        repo = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")
        )
        return os.path.join(repo, "models", "strafer_nocam_subgoal_v0.onnx")

    def test_default_pins_to_one_thread(self) -> None:
        from strafer_shared.policy_interface import load_policy, PolicyVariant

        model = self._model_path()
        if not os.path.isfile(model):
            self.skipTest("deployed NOCAM_SUBGOAL model not present")
        policy = load_policy(
            model, PolicyVariant.NOCAM_SUBGOAL,
            onnx_providers=["CPUExecutionProvider"],
        )
        self.assertEqual(
            policy._sess.get_session_options().intra_op_num_threads, 1
        )

    def test_explicit_thread_count_is_applied(self) -> None:
        from strafer_shared.policy_interface import load_policy, PolicyVariant

        model = self._model_path()
        if not os.path.isfile(model):
            self.skipTest("deployed NOCAM_SUBGOAL model not present")
        policy = load_policy(
            model, PolicyVariant.NOCAM_SUBGOAL,
            onnx_providers=["CPUExecutionProvider"], onnx_intra_op_threads=2,
        )
        self.assertEqual(
            policy._sess.get_session_options().intra_op_num_threads, 2
        )


class TestDepthSubgoalArtifactLoads(unittest.TestCase):
    """The deployed DEPTH_SUBGOAL artifact loads as a recurrent policy and
    runs a DEPTH_SUBGOAL-dim (3619 at 80×45) observation to a 3-vector
    action. Exercises the real artifact; skips where it is not present.
    """

    def _model_path(self) -> str:
        repo = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")
        )
        return os.path.join(repo, "models", "strafer_depth_subgoal_v0.onnx")

    def test_loads_recurrent_and_infers(self) -> None:
        from strafer_shared.policy_interface import load_policy, PolicyVariant

        model = self._model_path()
        if not os.path.isfile(model):
            self.skipTest("deployed DEPTH_SUBGOAL model not present")
        policy = load_policy(
            model, PolicyVariant.DEPTH_SUBGOAL,
            onnx_providers=["CPUExecutionProvider"],
        )
        self.assertTrue(policy.is_recurrent)

        obs = np.zeros(PolicyVariant.DEPTH_SUBGOAL.obs_dim, dtype=np.float32)
        action = np.asarray(policy(obs)).reshape(-1)
        self.assertEqual(action.shape, (3,))
        # reset() zeros hidden state, so two same-obs calls each preceded by a
        # reset match: the recurrence contract the node relies on at goal accept.
        probe = np.ones_like(obs)
        policy.reset()
        first = np.asarray(policy(probe)).reshape(-1)
        policy.reset()
        again = np.asarray(policy(probe)).reshape(-1)
        np.testing.assert_allclose(first, again, atol=1e-6)


# =============================================================================
# Sidecar obs_dim guard — reject a stale-resolution artifact at load
# =============================================================================


class TestSidecarObsDimGuard(unittest.TestCase):
    """A model whose ``<stem>.json`` sidecar records an obs_dim that disagrees
    with the loaded variant (a pre-80x45 depth artifact — 4819 dims — against
    the current 3619-dim DEPTH_SUBGOAL enum) is refused at load: the action
    server stays unadvertised so the dispatcher falls back to nav2, rather than
    the mismatch surfacing only at the first inference. A matching or absent
    sidecar does not trip the guard. The guard fires before load_policy, so the
    model file's bytes are never parsed.
    """

    def _artifact(self, tmpdir, *, obs_dim=None, variant_name="DEPTH_SUBGOAL"):
        from pathlib import Path

        model = Path(tmpdir) / "policy.onnx"
        model.write_bytes(b"not-a-real-onnx")
        if obs_dim is not None:
            model.with_suffix(".json").write_text(
                json.dumps({"policy_variant": variant_name, "obs_dim": obs_dim})
            )
        return model

    def test_stale_obs_dim_refuses_to_advertise(self) -> None:
        import tempfile

        from strafer_shared.policy_interface import PolicyVariant

        with tempfile.TemporaryDirectory() as tmp:
            # A sidecar obs_dim that differs from the loaded variant's — a
            # stale-resolution artifact (the pre-80x45 depth grid was +1200
            # dims). Derived from the variant so the mismatch holds regardless
            # of the ambient strafer_shared resolution.
            stale = PolicyVariant.DEPTH_SUBGOAL.obs_dim + 1200
            model = self._artifact(tmp, obs_dim=stale)
            node = InferenceNode(parameter_overrides=_make_overrides(
                model_path=str(model), policy_variant="DEPTH_SUBGOAL",
            ))
            try:
                self.assertIsNone(node._policy)
                self.assertIsNone(node._action_server)
                self.assertIn("obs_dim", node._policy_load_error)
                self.assertIn(str(stale), node._policy_load_error)
            finally:
                node.destroy_node()

    def test_matching_obs_dim_passes_guard(self) -> None:
        import tempfile

        from strafer_shared.policy_interface import PolicyVariant

        with tempfile.TemporaryDirectory() as tmp:
            model = self._artifact(
                tmp, obs_dim=PolicyVariant.DEPTH_SUBGOAL.obs_dim
            )
            node = InferenceNode(parameter_overrides=_make_overrides(
                model_path="", policy_variant="DEPTH_SUBGOAL",
            ))
            try:
                self.assertIsNone(node._sidecar_obs_dim_mismatch(model))
            finally:
                node.destroy_node()

    def test_absent_sidecar_does_not_trip_guard(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            model = self._artifact(tmp)  # no sidecar written
            node = InferenceNode(parameter_overrides=_make_overrides(
                model_path="", policy_variant="DEPTH_SUBGOAL",
            ))
            try:
                self.assertIsNone(node._sidecar_obs_dim_mismatch(model))
            finally:
                node.destroy_node()

    def test_sidecar_without_obs_dim_key_does_not_trip(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "policy.onnx"
            model.write_bytes(b"not-a-real-onnx")
            model.with_suffix(".json").write_text(
                json.dumps({"policy_variant": "DEPTH_SUBGOAL"})  # no obs_dim
            )
            node = InferenceNode(parameter_overrides=_make_overrides(
                model_path="", policy_variant="DEPTH_SUBGOAL",
            ))
            try:
                self.assertIsNone(node._sidecar_obs_dim_mismatch(model))
            finally:
                node.destroy_node()

    def test_malformed_sidecar_degrades_gracefully(self) -> None:
        # A malformed sidecar (invalid JSON, non-object, or non-numeric
        # obs_dim) must return an "unreadable" string — never raise, since
        # this runs during node construction.
        import tempfile
        from pathlib import Path

        for body in ("{not valid json",
                     json.dumps([1, 2, 3]),
                     json.dumps({"obs_dim": "n/a"})):
            with tempfile.TemporaryDirectory() as tmp:
                model = Path(tmp) / "policy.onnx"
                model.write_bytes(b"not-a-real-onnx")
                model.with_suffix(".json").write_text(body)
                node = InferenceNode(parameter_overrides=_make_overrides(
                    model_path="", policy_variant="DEPTH_SUBGOAL",
                ))
                try:
                    err = node._sidecar_obs_dim_mismatch(model)
                    self.assertIsNotNone(err, f"expected error for {body!r}")
                    self.assertIn("unreadable", err)
                finally:
                    node.destroy_node()


# =============================================================================
# Trained step period — the artifact's cadence beats the deploy constant
# =============================================================================


class TestTrainedPeriodPreference(unittest.TestCase):
    """A recurrent policy's dynamics are indexed by step count, so the cadence
    it trained at is a property of the artifact, not of the host it is deployed
    on. The node ticks at the period the artifact records, names both values
    when they disagree, and falls back to the shared constant — silently — for
    the artifacts that predate the field.
    """

    def _node(self, tmpdir, trained_period_s):
        from pathlib import Path
        from unittest.mock import patch

        from strafer_inference import inference_node as node_mod

        model = Path(tmpdir) / "policy.onnx"
        model.write_bytes(b"not-a-real-onnx")
        policy = _FakeRecurrentPolicy()
        policy.trained_period_s = trained_period_s
        with patch.object(node_mod, "load_policy", return_value=policy):
            return InferenceNode(parameter_overrides=_make_overrides(
                model_path=str(model), policy_variant="DEPTH_SUBGOAL",
            ))

    # A period the constant cannot equal, derived from it rather than written
    # as a literal so these cases still describe a disagreement after a
    # setpoint move. Any factor outside _PERIOD_MATCH_REL_TOL works; 1.5 is
    # chosen because it maps today's 30 Hz onto 20 Hz.
    OFF_CADENCE = 1.5

    def test_artifact_period_drives_the_timer(self) -> None:
        import tempfile

        trained = _default_infer_period() * self.OFF_CADENCE
        with tempfile.TemporaryDirectory() as tmp:
            node = self._node(tmp, trained)
            try:
                self.assertAlmostEqual(node._infer_period_s, trained, places=7)
                self.assertAlmostEqual(
                    node._timer.timer_period_ns / 1e9, trained, places=7
                )
            finally:
                node.destroy_node()

    def test_disagreement_names_both_values_and_the_winner(self) -> None:
        import tempfile

        configured = _default_infer_period()
        trained = configured * self.OFF_CADENCE
        with tempfile.TemporaryDirectory() as tmp:
            node = self._node(tmp, trained)
            try:
                logger = MagicMock()
                node.get_logger = lambda: logger  # type: ignore
                self.assertAlmostEqual(
                    node._resolve_infer_period(), trained, places=7
                )
                logger.warning.assert_called_once()
                msg = logger.warning.call_args[0][0]
                self.assertIn(f"{trained:.6f}", msg)
                self.assertIn(f"{configured:.6f}", msg)
                self.assertIn(_hz(trained), msg)
                self.assertIn(_hz(configured), msg)
            finally:
                node.destroy_node()

    def test_absent_period_keeps_the_constant_silently(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            node = self._node(tmp, None)
            try:
                self.assertAlmostEqual(
                    node._infer_period_s, _default_infer_period(), places=7
                )
                logger = MagicMock()
                node.get_logger = lambda: logger  # type: ignore
                node._resolve_infer_period()
                logger.warning.assert_not_called()
            finally:
                node.destroy_node()

    def test_agreeing_period_is_not_a_disagreement(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            node = self._node(tmp, _default_infer_period())
            try:
                logger = MagicMock()
                node.get_logger = lambda: logger  # type: ignore
                node._resolve_infer_period()
                logger.warning.assert_not_called()
            finally:
                node.destroy_node()

    def test_no_policy_falls_back_to_the_parameter(self) -> None:
        node = InferenceNode(parameter_overrides=_make_overrides(model_path=""))
        try:
            self.assertAlmostEqual(
                node._infer_period_s, _default_infer_period(), places=7
            )
        finally:
            node.destroy_node()

    def test_cadence_line_target_follows_the_artifact(self) -> None:
        # The achieved-vs-target figure and the sub-90% shortfall warning are
        # only meaningful if target is what the node actually ticks at.
        import tempfile

        trained = _default_infer_period() * self.OFF_CADENCE
        span_sim = 10.0
        with tempfile.TemporaryDirectory() as tmp:
            node = self._node(tmp, trained)
            try:
                node._cadence_log_period_s = 0.0001
                node._last_cadence_log_t = 0.0
                clock = SimpleNamespace(
                    now=lambda: SimpleNamespace(nanoseconds=int(110.0 * 1e9))
                )
                node.get_clock = lambda: clock  # type: ignore[method-assign]
                # Exactly the artifact's rate over a window spent in missions,
                # so achieved == target and the sub-90% shortfall warning must
                # stay quiet.
                node._cadence_line_t_sim = 100.0
                node._cadence_window_mission_s = span_sim
                node._cadence_window["inferences"] = round(span_sim / trained)
                logger = MagicMock()
                node.get_logger = lambda: logger  # type: ignore

                node._maybe_log_cadence()

                line = logger.info.call_args[0][0]
                rate = f"{1.0 / trained:.2f}"
                self.assertIn(f"cadence: {rate} Hz sim (target {rate})", line)
                logger.warning.assert_not_called()
            finally:
                node.destroy_node()


# =============================================================================
# Model-load failure → action server unadvertised
# =============================================================================


class TestModelLoadFailure(unittest.TestCase):
    """Brief: model-load failure is fatal — the action server must NOT
    advertise, so JetsonRosClient's wait_for_server times out and the
    backend dispatcher falls back to nav2.
    """

    def test_empty_model_path_skips_action_server(self) -> None:
        node = InferenceNode(parameter_overrides=_make_overrides(model_path=""))
        try:
            self.assertIsNone(node._action_server)
            self.assertEqual(node._policy_load_error, "model_path is empty")
        finally:
            node.destroy_node()

    def test_nonexistent_model_path_skips_action_server(self) -> None:
        node = InferenceNode(
            parameter_overrides=_make_overrides(
                model_path="/nonexistent/path/to/policy.onnx",
            )
        )
        try:
            self.assertIsNone(node._action_server)
            self.assertIn(
                "not found", node._policy_load_error,
                f"Expected 'not found' in error, got: {node._policy_load_error}",
            )
        finally:
            node.destroy_node()

    def test_unloaded_node_still_runs_tick_path(self) -> None:
        """Tick should noop gracefully when no policy is loaded — the
        watchdog stale-source path still runs and a None policy short-
        circuits before any inference call."""
        node = InferenceNode(parameter_overrides=_make_overrides(model_path=""))
        try:
            # Watchdog will report all sources stale; the early-return
            # publishes zero twist. Just verify no exception.
            node._on_tick()
        finally:
            node.destroy_node()

    def test_idle_watchdog_publishes_nothing_and_stays_quiet(self) -> None:
        """Idle (no active goal): the watchdog trips on goal/tf/subgoal
        every tick, but that is the resting state between missions. The
        node must publish NOTHING — cmd_vel lands on the shared /cmd_vel
        (launch remap), owned by Nav2 / rotate / teleop between missions
        — and stay quiet (no WARN spam at the tick rate)."""
        node = InferenceNode(parameter_overrides=_make_overrides(model_path=""))
        try:
            node._cmd_vel_pub = MagicMock()
            logger = MagicMock()
            node.get_logger = lambda: logger  # type: ignore

            node._on_tick()  # no active goal

            logger.warning.assert_not_called()
            node._cmd_vel_pub.publish.assert_not_called()
        finally:
            node.destroy_node()

    def test_mission_active_watchdog_warns_on_stale_source(self) -> None:
        """A stale source WHILE a goal executes is a real fault (e.g. the
        subgoal stream stalled) — that still warns."""
        node = InferenceNode(parameter_overrides=_make_overrides(model_path=""))
        try:
            node._cmd_vel_pub = MagicMock()
            logger = MagicMock()
            node.get_logger = lambda: logger  # type: ignore
            node._active_goal_count = 1  # a mission is executing

            node._on_tick()  # streams stale -> mid-mission fault

            logger.warning.assert_called()
            node._cmd_vel_pub.publish.assert_called_once()
        finally:
            node.destroy_node()


# =============================================================================
# Reset triggers (Recurrent contract point 4)
# =============================================================================


class TestResetTriggers(unittest.TestCase):

    def _make_node_with_policy(self, **param_overrides) -> tuple[InferenceNode, _FakeRecurrentPolicy]:
        node = InferenceNode(
            parameter_overrides=_make_overrides(model_path="", **param_overrides)
        )
        fake = _FakeRecurrentPolicy()
        node._policy = fake
        return node, fake

    def test_goal_reached_distance_defaults_to_shared_arrival_radius(self) -> None:
        """Deploy's success radius defaults to the shared GOAL_ARRIVAL_RADIUS_M
        so it cannot drift from the radius the policy is trained to park at."""
        node, _fake = self._make_node_with_policy()
        try:
            self.assertEqual(
                node._goal_reached_distance_m, GOAL_ARRIVAL_RADIUS_M
            )
        finally:
            node.destroy_node()

    def test_mission_timeout_defaults_to_shared_policy_bound(self) -> None:
        """The node's completion bound defaults to the shared
        POLICY_MISSION_TIMEOUT_S, which the executor sizes its
        policy-backend navigate budget from."""
        node, _fake = self._make_node_with_policy()
        try:
            self.assertEqual(node._mission_timeout_s, POLICY_MISSION_TIMEOUT_S)
        finally:
            node.destroy_node()

    def test_handle_accepted_takes_ownership_and_executes(self) -> None:
        node, _fake = self._make_node_with_policy()
        try:
            goal_handle = MagicMock()
            node._handle_accepted(goal_handle)
            self.assertIs(node._current_goal_handle, goal_handle)
            goal_handle.execute.assert_called_once()
        finally:
            node.destroy_node()

    def test_superseded_at_entry_aborts_without_stomping(self) -> None:
        """An execute task that starts after a newer goal was accepted
        must abort before touching the live mission's goal pose or
        hidden state."""
        node, fake = self._make_node_with_policy()
        try:
            goal_handle = MagicMock()
            goal_handle.request.pose = _make_pose(2.0, 0.0)
            goal_handle.is_cancel_requested = False
            node._current_goal_handle = MagicMock()  # a newer goal owns

            node._execute_callback(goal_handle)

            goal_handle.abort.assert_called_once()
            goal_handle.succeed.assert_not_called()
            self.assertEqual(fake.reset_calls, 0)
            self.assertIsNone(node._last_goal_map)
        finally:
            node.destroy_node()

    def test_execute_aborts_when_preempted_mid_loop(self) -> None:
        """Ownership moving to a newer goal mid-mission makes the running
        loop abort. The goal's own mission start already reset hidden
        state — a preempting goal update IS a new mission boundary
        (this replaces the retired /strafer/goal topic path).
        """
        node, fake = self._make_node_with_policy()
        try:
            goal_handle = MagicMock()
            goal_handle.request.pose = _make_pose(2.0, 0.0)
            goal_handle.is_cancel_requested = False
            node._current_goal_handle = goal_handle  # self-owned at entry

            def _distance_then_preempt(goal_pose):
                node._current_goal_handle = MagicMock()  # newer goal lands
                return 1.0

            node._current_goal_distance = _distance_then_preempt  # type: ignore

            node._execute_callback(goal_handle)

            goal_handle.abort.assert_called_once()
            goal_handle.succeed.assert_not_called()
            self.assertEqual(fake.reset_calls, 1)
        finally:
            node.destroy_node()

    def test_finished_successor_still_supersedes(self) -> None:
        """Ownership is never cleared, only replaced: a preempting goal
        that already finished must still kill its predecessor — no
        zombie mission resumes when the successor exits within the old
        loop's sleep window."""
        node, _fake = self._make_node_with_policy()
        try:
            node._current_goal_distance = lambda goal_pose: None  # type: ignore
            handle_a = MagicMock()
            handle_a.request.pose = _make_pose(2.0, 0.0)
            handle_a.is_cancel_requested = False
            handle_b = MagicMock()
            handle_b.request.pose = _make_pose(-3.0, 0.0)
            handle_b.is_cancel_requested = True  # finishes on first tick

            node._handle_accepted(handle_a)
            thread_a = threading.Thread(
                target=node._execute_callback, args=(handle_a,))
            thread_a.start()
            _wait_until(lambda: node._active_goal_count == 1)

            node._handle_accepted(handle_b)
            node._execute_callback(handle_b)  # runs and exits immediately
            handle_b.canceled.assert_called_once()

            thread_a.join(timeout=2.0)  # A must still die
            self.assertFalse(thread_a.is_alive())
            handle_a.abort.assert_called_once()
            self.assertIs(node._current_goal_handle, handle_b)
            self.assertFalse(node._goal_active)
        finally:
            node.destroy_node()

    def test_distance_uses_passed_goal_not_shared_map(self) -> None:
        """The succeed check evaluates the caller's own captured goal, not
        the shared _last_goal_map a successor may have overwritten during
        the <=50 ms drain window."""
        node = InferenceNode(parameter_overrides=_make_overrides(model_path=""))
        try:
            node._last_goal_map = _make_pose(100.0, 100.0)  # a successor's pose
            tf = MagicMock()
            tf.transform.translation.x = 0.0
            tf.transform.translation.y = 0.0
            node._tf_buffer.lookup_transform = MagicMock(  # type: ignore
                return_value=tf
            )

            distance = node._current_goal_distance(_make_pose(3.0, 4.0))
            self.assertAlmostEqual(distance, 5.0)
        finally:
            node.destroy_node()

    def test_action_server_execute_resets_then_polls_to_succeed(self) -> None:
        """The execute_callback must reset hidden state on goal accept
        (contract trigger 4.1) and then poll the goal-distance until
        the goal is reached."""
        node, fake = self._make_node_with_policy(
            goal_reached_distance_m=0.25,
            mission_timeout_s=5.0,
        )
        try:
            goal_handle = MagicMock()
            goal_handle.request.pose = _make_pose(2.0, 0.0)
            goal_handle.is_cancel_requested = False

            distances = iter([1.0, 0.5, 0.2])  # third tick crosses threshold

            def _fake_distance(goal_pose):
                try:
                    return next(distances)
                except StopIteration:
                    return 0.0

            node._current_goal_distance = _fake_distance  # type: ignore

            node._execute_callback(goal_handle)

            self.assertEqual(fake.reset_calls, 1)
            goal_handle.succeed.assert_called_once()
            goal_handle.abort.assert_not_called()
        finally:
            node.destroy_node()

    def test_action_server_aborts_with_no_policy(self) -> None:
        """If somehow execute_callback is reached without a loaded
        policy, abort fast rather than NPE."""
        node = InferenceNode(parameter_overrides=_make_overrides(model_path=""))
        try:
            node._policy = None
            goal_handle = MagicMock()
            goal_handle.request.pose = _make_pose(1.0, 0.0)
            node._execute_callback(goal_handle)
            goal_handle.abort.assert_called_once()
        finally:
            node.destroy_node()

    def test_action_server_honors_cancel(self) -> None:
        node, _fake = self._make_node_with_policy()
        try:
            goal_handle = MagicMock()
            goal_handle.request.pose = _make_pose(2.0, 0.0)
            goal_handle.is_cancel_requested = True
            node._current_goal_distance = lambda goal_pose: 1.0  # type: ignore

            node._execute_callback(goal_handle)
            goal_handle.canceled.assert_called_once()
            goal_handle.succeed.assert_not_called()
        finally:
            node.destroy_node()


# =============================================================================
# Goal-active flag — watchdog freshness for the latched action goal
# =============================================================================


def _wait_until(cond, timeout_s: float = 2.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not cond():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached in time")
        time.sleep(0.01)


class TestGoalActiveFlag(unittest.TestCase):
    """``_goal_active`` models active-goal presence for the watchdog:
    ``True`` for the whole blocking mission loop, ``False`` on every exit
    path (succeed / cancel / timeout-abort / exception), and robust to
    briefly overlapping goals via the underlying counter.
    """

    def _make_node_with_policy(self, **overrides) -> InferenceNode:
        params = dict(
            model_path="",
            goal_reached_distance_m=0.25,
            mission_timeout_s=5.0,
        )
        params.update(overrides)
        node = InferenceNode(parameter_overrides=_make_overrides(**params))
        node._policy = _FakeRecurrentPolicy()
        return node

    def _make_goal_handle(self) -> MagicMock:
        goal_handle = MagicMock()
        goal_handle.request.pose = _make_pose(2.0, 0.0)
        goal_handle.is_cancel_requested = False
        return goal_handle

    def test_flag_true_across_mission_then_cleared_on_success(self) -> None:
        node = self._make_node_with_policy()
        try:
            self.assertFalse(node._goal_active)
            goal_handle = self._make_goal_handle()

            distances = iter([1.0, 0.5, 0.2])
            observed: list[bool] = []

            def _fake_distance(goal_pose):
                # Runs inside the mission loop: the flag must already be up.
                observed.append(node._goal_active)
                try:
                    return next(distances)
                except StopIteration:
                    return 0.0

            node._current_goal_distance = _fake_distance  # type: ignore

            node._execute_callback(goal_handle)

            goal_handle.succeed.assert_called_once()
            self.assertEqual(len(observed), 3)
            self.assertTrue(all(observed))
            self.assertFalse(node._goal_active)
        finally:
            node.destroy_node()

    def test_flag_cleared_on_cancel(self) -> None:
        node = self._make_node_with_policy()
        try:
            goal_handle = self._make_goal_handle()
            goal_handle.is_cancel_requested = True
            node._current_goal_distance = lambda goal_pose: 1.0  # type: ignore

            node._execute_callback(goal_handle)

            goal_handle.canceled.assert_called_once()
            self.assertFalse(node._goal_active)
        finally:
            node.destroy_node()

    def test_flag_cleared_when_mission_loop_raises(self) -> None:
        node = self._make_node_with_policy()
        try:
            goal_handle = self._make_goal_handle()
            node._current_goal_distance = MagicMock(  # type: ignore
                side_effect=RuntimeError("tf buffer died")
            )

            with self.assertRaises(RuntimeError):
                node._execute_callback(goal_handle)

            self.assertFalse(node._goal_active)
        finally:
            node.destroy_node()

    def test_mission_end_publishes_final_stop(self) -> None:
        """On mission end (succeed / cancel / timeout) the loop publishes a
        final zero Twist — the base driver and the sim bridge hold the last
        /cmd_vel until their own watchdogs fire, so without this the robot
        coasts at the last policy velocity past the goal."""
        node = self._make_node_with_policy(mission_timeout_s=5.0)
        try:
            node._cmd_vel_pub = MagicMock()
            goal_handle = self._make_goal_handle()
            node._current_goal_distance = lambda goal_pose: 0.1  # type: ignore

            node._execute_callback(goal_handle)  # succeeds immediately

            goal_handle.succeed.assert_called_once()
            self.assertEqual(node._cmd_vel_pub.publish.call_count, 1)
            last = node._cmd_vel_pub.publish.call_args[0][0]
            self.assertEqual((last.linear.x, last.linear.y, last.angular.z),
                             (0.0, 0.0, 0.0))
        finally:
            node.destroy_node()

    def test_preempt_exit_does_not_stop_the_successor(self) -> None:
        """A preempted goal must NOT publish a stop in its finally — the
        successor owns /cmd_vel and a zero here would fight its commands."""
        node = self._make_node_with_policy()
        try:
            node._cmd_vel_pub = MagicMock()
            goal_handle = self._make_goal_handle()
            node._current_goal_handle = goal_handle

            def _preempt():
                node._current_goal_handle = MagicMock()  # newer goal owns
                return None
            node._current_goal_distance = lambda goal_pose: _preempt()  # type: ignore

            node._execute_callback(goal_handle)  # exits via preempt

            goal_handle.abort.assert_called_once()
            node._cmd_vel_pub.publish.assert_not_called()
        finally:
            node.destroy_node()

    def test_a_goal_whose_client_is_gone_ends_with_a_stop(self) -> None:
        """A client that goes away without canceling, as on a crash or a SIGKILL,
        ends its goal with a stop well inside the mission bound."""
        node = self._make_node_with_policy(mission_timeout_s=POLICY_MISSION_TIMEOUT_S)
        client_node = rclpy.create_node("goal_client", namespace=node.get_namespace())
        goal_handle = self._make_goal_handle()
        loop = threading.Thread(target=node._execute_callback, args=(goal_handle,))
        try:
            client = ActionClient(client_node, NavigateToPose, "navigate_to_pose")
            _wait_until(
                lambda: node.count_subscribers("navigate_to_pose/_action/feedback") == 1
            )
            node._cmd_vel_pub = MagicMock()
            node._current_goal_distance = lambda goal_pose: 1.0  # type: ignore

            loop.start()
            time.sleep(0.3)
            goal_handle.abort.assert_not_called()

            client.destroy()
            gone = time.monotonic()
            loop.join(timeout=5.0)

            self.assertFalse(loop.is_alive(), "the goal kept driving after its client went away")
            self.assertLess(time.monotonic() - gone, 1.0)
            goal_handle.abort.assert_called_once()
            last = node._cmd_vel_pub.publish.call_args[0][0]
            self.assertEqual((last.linear.x, last.linear.y, last.angular.z), (0.0, 0.0, 0.0))
        finally:
            goal_handle.is_cancel_requested = True
            if loop.is_alive():
                loop.join(timeout=2.0)
            client_node.destroy_node()
            node.destroy_node()

    def test_no_policy_abort_leaves_flag_false(self) -> None:
        node = InferenceNode(parameter_overrides=_make_overrides(model_path=""))
        try:
            node._policy = None
            goal_handle = self._make_goal_handle()

            node._execute_callback(goal_handle)

            goal_handle.abort.assert_called_once()
            self.assertFalse(node._goal_active)
        finally:
            node.destroy_node()

    def test_flag_cleared_on_mission_timeout_abort(self) -> None:
        node = self._make_node_with_policy(mission_timeout_s=0.01)
        try:
            goal_handle = self._make_goal_handle()
            node._current_goal_distance = lambda goal_pose: None  # type: ignore

            node._execute_callback(goal_handle)

            goal_handle.abort.assert_called_once()
            self.assertFalse(node._goal_active)
        finally:
            node.destroy_node()

    def test_overlapping_goal_exit_does_not_clear_survivor(self) -> None:
        """A goal exiting while another still executes (a client cancel
        is fire-and-forget, so the next goal's accept can overlap the
        old loop's drain) must not clear goal freshness under the
        survivor.
        """
        node = self._make_node_with_policy()
        try:
            node._current_goal_distance = lambda goal_pose: None  # type: ignore
            handle_a = self._make_goal_handle()
            handle_b = self._make_goal_handle()

            thread_a = threading.Thread(
                target=node._execute_callback, args=(handle_a,))
            thread_b = threading.Thread(
                target=node._execute_callback, args=(handle_b,))
            thread_a.start()
            thread_b.start()
            _wait_until(lambda: node._active_goal_count == 2)

            handle_b.is_cancel_requested = True
            thread_b.join(timeout=2.0)
            self.assertFalse(thread_b.is_alive())
            handle_b.canceled.assert_called_once()
            self.assertTrue(node._goal_active)

            handle_a.is_cancel_requested = True
            thread_a.join(timeout=2.0)
            self.assertFalse(thread_a.is_alive())
            self.assertFalse(node._goal_active)
        finally:
            node.destroy_node()

    def test_preemption_keeps_goal_fresh_across_boundary(self) -> None:
        """Newest-goal-wins: while goal B replaces goal A, the watchdog
        goal source never goes absent — the preempted goal's exit must
        not clear freshness under its successor.
        """
        node = self._make_node_with_policy()
        try:
            node._current_goal_distance = lambda goal_pose: None  # type: ignore
            handle_a = self._make_goal_handle()
            handle_b = self._make_goal_handle()

            node._handle_accepted(handle_a)
            thread_a = threading.Thread(
                target=node._execute_callback, args=(handle_a,))
            thread_a.start()
            _wait_until(lambda: node._active_goal_count == 1)

            node._handle_accepted(handle_b)
            thread_b = threading.Thread(
                target=node._execute_callback, args=(handle_b,))
            thread_b.start()

            thread_a.join(timeout=2.0)  # A exits via the preempt check
            self.assertFalse(thread_a.is_alive())
            handle_a.abort.assert_called_once()

            _wait_until(lambda: node._active_goal_count == 1)  # B is up
            self.assertTrue(node._goal_active)

            handle_b.is_cancel_requested = True
            thread_b.join(timeout=2.0)
            self.assertFalse(thread_b.is_alive())
            handle_b.canceled.assert_called_once()
            self.assertFalse(node._goal_active)
            self.assertIs(node._current_goal_handle, handle_b)
        finally:
            node.destroy_node()

    def test_tick_treats_active_goal_as_fresh(self) -> None:
        """Pins the _on_tick → stale_sources(goal_active=...) wiring:
        with every streamed source fresh, an active goal gives a clean
        watchdog (no policy → holds the channel, no publish); dropping
        the goal_active kwarg would make the goal source stale and
        zero-twist mid-mission instead.
        """
        node = InferenceNode(parameter_overrides=_make_overrides(model_path=""))
        try:
            now = time.monotonic()
            node._last_imu_rx_t = now
            node._last_joint_states_rx_t = now
            node._last_odom_rx_t = now
            node._last_depth_rx_t = now
            node._tf_age_s = lambda: 0.0  # type: ignore
            node._cmd_vel_pub = MagicMock()

            node._active_goal_count = 1
            node._on_tick()  # clean watchdog: holds (no zero-twist)
            node._cmd_vel_pub.publish.assert_not_called()

            node._last_imu_rx_t = now - 60.0  # mid-mission stale source
            node._on_tick()
            node._cmd_vel_pub.publish.assert_called_once()  # zero-twist
        finally:
            node.destroy_node()


# =============================================================================
# Mission-end stop ordering — the stop stays the goal's last command
# =============================================================================


def _is_stop(twist) -> bool:
    return (twist.linear.x, twist.linear.y, twist.angular.z) == (0.0, 0.0, 0.0)


def _restamp(node: InferenceNode) -> None:
    now = time.monotonic()
    for attr in (
        "_last_imu_rx_t", "_last_joint_states_rx_t",
        "_last_odom_rx_t", "_last_subgoal_rx_t",
    ):
        setattr(node, attr, now)


class TestMissionEndStopIsLast(unittest.TestCase):
    """The stop a goal publishes when it ends must be the last /cmd_vel the
    node sends for it: the base driver and the sim bridge hold the last
    command until their own watchdogs fire. The tick and the goal's execute
    loop run on different executor threads, so a goal can end while a tick
    is between its watchdog check and its publish.
    """

    def _node(self) -> InferenceNode:
        node = _ready_depth_node(policy_variant="NOCAM_SUBGOAL")
        node._policy = _ConstantPolicy()
        node._active_goal_count = 0
        node._active_goal_pub = MagicMock()
        return node

    def _start_goal(self, node: InferenceNode, pose: PoseStamped):
        """Accept a goal and run its execute loop on its own thread, as the
        action server's reentrant group does."""
        goal_handle = MagicMock()
        goal_handle.request.pose = pose
        goal_handle.is_cancel_requested = False
        accepts = node._active_goal_pub.publish.call_count
        node._handle_accepted(goal_handle)
        thread = threading.Thread(
            target=node._execute_callback, args=(goal_handle,))
        thread.start()
        # The accept publish follows the hidden-state reset, so a tick
        # holding the policy lock after it cannot stall the preamble.
        _wait_until(
            lambda: node._active_goal_pub.publish.call_count > accepts)
        return goal_handle, thread

    def _published(self, node: InferenceNode) -> list:
        return [c[0][0] for c in node._cmd_vel_pub.publish.call_args_list]

    def _expected_twist(self, node: InferenceNode):
        return l1_clamp_velocity(
            *interpret_action(_ConstantPolicy.ACTION),
            vel_cap_linear_m_s=node._vel_cap_linear,
            vel_cap_angular_rad_s=node._vel_cap_angular,
        )

    def test_goal_ending_mid_tick_publishes_nothing_after_the_stop(self) -> None:
        node = self._node()
        distance = [1.0]
        node._current_goal_distance = lambda goal_pose: distance[0]  # type: ignore
        thread = None
        try:
            goal_handle, thread = self._start_goal(node, _make_pose(2.0, 0.0))
            last_action = node._last_action.copy()

            def _goal_ends_inside_the_policy_call() -> None:
                distance[0] = 0.0
                thread.join(timeout=2.0)  # succeed() and its stop have run
            node._policy.on_call = _goal_ends_inside_the_policy_call

            _restamp(node)
            node._on_tick()

            self.assertFalse(thread.is_alive())
            goal_handle.succeed.assert_called_once()
            published = self._published(node)
            self.assertEqual(len(published), 1)
            self.assertTrue(_is_stop(published[0]))
            self.assertEqual(node._counts["skip_goal_ended"], 1)
            np.testing.assert_array_equal(node._last_action, last_action)
        finally:
            distance[0] = 0.0
            if thread is not None:
                thread.join(timeout=2.0)
            node.destroy_node()

    def test_mission_end_stop_goes_out_inside_the_goal_lock(self) -> None:
        """The stop and the epoch's advance share one hold of the goal lock,
        which the tick also holds at its publish. ``Lock.locked()`` has no
        owner, so the hold's atomicity is pinned by review, not here."""
        node = self._node()
        distance = [1.0]
        node._current_goal_distance = lambda goal_pose: distance[0]  # type: ignore
        records = []
        node._cmd_vel_pub.publish = MagicMock(side_effect=lambda twist: (
            records.append((
                node._goal_count_lock.locked(),
                node._active_goal_count,
                getattr(node, "_stop_epoch", None),
            ))))
        thread = None
        try:
            goal_handle, thread = self._start_goal(node, _make_pose(2.0, 0.0))

            def _goal_ends_inside_the_policy_call() -> None:
                distance[0] = 0.0
                thread.join(timeout=2.0)
            node._policy.on_call = _goal_ends_inside_the_policy_call

            _restamp(node)
            node._on_tick()

            self.assertFalse(thread.is_alive())
            self.assertEqual(records, [(True, 0, 1)])
        finally:
            distance[0] = 0.0
            if thread is not None:
                thread.join(timeout=2.0)
            node.destroy_node()

    def test_goal_ending_before_the_watchdog_check_still_skips(self) -> None:
        """Goal presence and the epoch are read in one hold before the TF age
        read and the watchdog check, and that presence is what the watchdog
        sees; a goal ending after the read must still keep this tick's
        action off the channel."""
        node = self._node()
        distance = [1.0]
        node._current_goal_distance = lambda goal_pose: distance[0]  # type: ignore
        thread = None
        try:
            goal_handle, thread = self._start_goal(node, _make_pose(2.0, 0.0))

            def _goal_ends_inside_the_tf_read() -> float:
                distance[0] = 0.0
                thread.join(timeout=2.0)
                _restamp(node)
                return 0.0
            node._tf_age_s = _goal_ends_inside_the_tf_read  # type: ignore

            _restamp(node)
            node._on_tick()

            self.assertFalse(thread.is_alive())
            goal_handle.succeed.assert_called_once()
            published = self._published(node)
            self.assertEqual(len(published), 1)
            self.assertTrue(_is_stop(published[0]))
            self.assertEqual(node._counts.get("skip_goal_ended", 0), 1)
        finally:
            distance[0] = 0.0
            if thread is not None:
                thread.join(timeout=2.0)
            node.destroy_node()

    def test_goal_ending_before_a_stale_watchdog_check_stays_idle(self) -> None:
        """The stale-source branch reads goal presence live: a goal that ended
        after the tick's read, with another source stale, takes the idle
        branch rather than publishing a mid-mission zero after the stop."""
        node = self._node()
        distance = [1.0]
        node._current_goal_distance = lambda goal_pose: distance[0]  # type: ignore
        thread = None
        try:
            goal_handle, thread = self._start_goal(node, _make_pose(2.0, 0.0))

            def _goal_ends_with_a_stale_source() -> float:
                distance[0] = 0.0
                thread.join(timeout=2.0)
                _restamp(node)
                node._last_imu_rx_t = time.monotonic() - 60.0
                return 0.0
            node._tf_age_s = _goal_ends_with_a_stale_source  # type: ignore

            _restamp(node)
            node._on_tick()

            self.assertFalse(thread.is_alive())
            goal_handle.succeed.assert_called_once()
            published = self._published(node)
            self.assertEqual(len(published), 1)
            self.assertTrue(_is_stop(published[0]))
            self.assertEqual(node._counts["skip_watchdog"], 1)
        finally:
            distance[0] = 0.0
            if thread is not None:
                thread.join(timeout=2.0)
            node.destroy_node()

    def test_tick_spanning_a_preemption_publishes_its_action(self) -> None:
        """A preempted goal publishes no stop, because its successor owns
        /cmd_vel; a tick in flight across the preemption publishes its action
        and no stop either."""
        node = self._node()
        pose_a, pose_b = _make_pose(2.0, 0.0), _make_pose(-1.0, 0.0)
        a_entered, a_release = threading.Event(), threading.Event()
        distance_a, distance_b = [1.0], [1.0]

        def _distance(goal_pose):
            if goal_pose is pose_b:
                return distance_b[0]
            a_entered.set()
            a_release.wait()  # A cannot see its supersession while held here
            return distance_a[0]

        node._current_goal_distance = _distance  # type: ignore
        thread_a = thread_b = None
        try:
            handle_a, thread_a = self._start_goal(node, pose_a)
            handle_b = MagicMock()
            handle_b.request.pose = pose_b
            handle_b.is_cancel_requested = False
            thread_b = threading.Thread(
                target=node._execute_callback, args=(handle_b,))

            def _preempted_inside_the_policy_call() -> None:
                self.assertTrue(a_entered.wait(timeout=2.0))
                node._handle_accepted(handle_b)
                thread_b.start()  # gates, then waits on the policy lock
                _wait_until(lambda: node._active_goal_count == 2)
                a_release.set()
                thread_a.join(timeout=2.0)  # A aborts as superseded
            node._policy.on_call = _preempted_inside_the_policy_call

            _restamp(node)
            node._on_tick()

            self.assertFalse(thread_a.is_alive())
            handle_a.abort.assert_called_once()
            published = self._published(node)
            self.assertEqual(len(published), 1)
            twist = published[0]
            self.assertEqual(
                (twist.linear.x, twist.linear.y, twist.angular.z),
                self._expected_twist(node),
            )
            self.assertEqual(sum(_is_stop(t) for t in published), 0)
            self.assertEqual(node._counts.get("skip_goal_ended", 0), 0)
        finally:
            distance_a[0] = distance_b[0] = 0.0
            a_release.set()
            for thread in (thread_a, thread_b):
                if thread is not None and thread.ident is not None:
                    thread.join(timeout=2.0)
            node.destroy_node()

    @pytest.mark.xfail(
        strict=True,
        reason="known defect, pinned by this test: the fix removes this marker",
    )
    def test_goal_ending_before_its_preempted_predecessor_leaves(self) -> None:
        """A goal can end while the goal it preempted is still in its execute
        loop. The predecessor leaves without a stop, so the newest goal's stop
        must still be the last command: no policy action may follow it."""
        node = self._node()
        pose_a, pose_b = _make_pose(2.0, 0.0), _make_pose(-1.0, 0.0)
        a_polling, release_a = threading.Event(), threading.Event()

        def _distance(goal_pose):
            if goal_pose is pose_b:
                return 0.0  # B starts inside its arrival radius
            a_polling.set()
            release_a.wait()  # A cannot see its supersession while held here
            return 1.0

        node._current_goal_distance = _distance  # type: ignore
        handle_a = thread_a = None
        try:
            handle_a, thread_a = self._start_goal(node, pose_a)
            self.assertTrue(a_polling.wait(timeout=2.0))
            handle_b = MagicMock()
            handle_b.request.pose = pose_b
            handle_b.is_cancel_requested = False
            node._handle_accepted(handle_b)
            node._execute_callback(handle_b)  # succeeds on its first poll
            handle_b.succeed.assert_called_once()

            _restamp(node)
            node._on_tick()  # A is still counted

            release_a.set()
            thread_a.join(timeout=2.0)
            self.assertFalse(thread_a.is_alive())
            handle_a.abort.assert_called_once()
            published = self._published(node)
            self.assertTrue(any(_is_stop(t) for t in published))
            self.assertTrue(
                _is_stop(published[-1]),
                f"a policy action follows the final stop: {published}",
            )
        finally:
            if handle_a is not None:
                # Had the test failed before B was accepted, A would see no
                # supersession and loop to its 60 s bound; a client cancel ends it.
                handle_a.is_cancel_requested = True
            release_a.set()
            if thread_a is not None:
                thread_a.join(timeout=2.0)
            node.destroy_node()


class _RecordingLock:
    """A policy lock that records, for each hold, the node's last action at
    acquire and at release, and whether ``policy.reset()`` ran inside it."""

    def __init__(self, node: InferenceNode) -> None:
        self._lock = threading.Lock()
        self._node = node
        self._hold: Optional[dict] = None
        self.holds: list[dict] = []

    def __enter__(self) -> "_RecordingLock":
        self._lock.acquire()
        self._hold = {
            "at_acquire": np.array(self._node._last_action, copy=True),
            "reset": False,
        }
        return self

    def __exit__(self, *exc) -> bool:
        self._hold["at_release"] = np.array(self._node._last_action, copy=True)
        self.holds.append(self._hold)
        self._hold = None
        self._lock.release()
        return False

    def note_reset(self) -> None:
        assert self._hold is not None, "policy.reset() ran outside the policy lock"
        self._hold["reset"] = True


class TestLastActionAtMissionStart(unittest.TestCase):
    """Training's action manager zeroes the action at every episode reset, so
    an episode's first observation carries a zero last_action. A goal's first
    observation must too, not the previous goal's final command. The zero
    sits in the hidden-state reset's hold of the policy lock: a recording
    lock sees the previous command at that hold's acquire and zeros at its
    release."""

    def test_the_next_goal_first_observation_carries_a_zero_last_action(self) -> None:
        from unittest.mock import patch

        from strafer_inference import inference_node as node_mod

        node = _real_assembly_depth_node()
        node._policy = _ConstantPolicy()
        node._active_goal_count = 0
        node._active_goal_pub = MagicMock()
        lock = _RecordingLock(node)
        node._policy_lock = lock
        real_reset = node._policy.reset

        def recording_reset() -> None:
            lock.note_reset()
            real_reset()
        node._policy.reset = recording_reset  # type: ignore[method-assign]
        distance = [1.0]
        node._current_goal_distance = lambda goal_pose: distance[0]  # type: ignore
        threads = []

        def start_goal(pose: PoseStamped):
            goal_handle = MagicMock()
            goal_handle.request.pose = pose
            goal_handle.is_cancel_requested = False
            accepts = node._active_goal_pub.publish.call_count
            node._handle_accepted(goal_handle)
            thread = threading.Thread(
                target=node._execute_callback, args=(goal_handle,))
            thread.start()
            threads.append(thread)
            # The accept publish follows the mission-start reset.
            _wait_until(
                lambda: node._active_goal_pub.publish.call_count > accepts)
            return goal_handle, thread

        seen = []
        real_build = node_mod.build_raw_obs_dict

        def recording_build(*args, **kwargs):
            seen.append(np.array(kwargs["last_action"], dtype=np.float32))
            return real_build(*args, **kwargs)

        try:
            node._on_depth(_full_depth_msg(fill=2.0))
            with patch.object(node_mod, "build_raw_obs_dict", recording_build):
                goal_a, thread_a = start_goal(_make_pose(2.0, 0.0))
                _restamp(node)
                node._on_tick()
                np.testing.assert_array_equal(
                    node._last_action, _ConstantPolicy.ACTION)

                distance[0] = 0.0  # A arrives and publishes its stop
                thread_a.join(timeout=2.0)
                self.assertFalse(thread_a.is_alive())
                goal_a.succeed.assert_called_once()

                distance[0] = 1.0
                lock.holds.clear()
                start_goal(_make_pose(-2.0, 0.0))
                b_holds = list(lock.holds)
                seen.clear()
                _restamp(node)
                node._on_tick()

            self.assertEqual(len(seen), 1)
            np.testing.assert_array_equal(seen[0], np.zeros(3, dtype=np.float32))
            np.testing.assert_array_equal(
                node._last_action, _ConstantPolicy.ACTION)  # B's own, published
            # B's preamble: one hold, the reset's, which took the lock with
            # A's final command and released it with zeros.
            self.assertEqual([h["reset"] for h in b_holds], [True])
            np.testing.assert_array_equal(
                b_holds[0]["at_acquire"], _ConstantPolicy.ACTION)
            np.testing.assert_array_equal(
                b_holds[0]["at_release"], np.zeros(3, dtype=np.float32))
        finally:
            distance[0] = 0.0
            for thread in threads:
                thread.join(timeout=2.0)
            node.destroy_node()


# =============================================================================
# Mission deadline clock domain
# =============================================================================


class TestMissionDeadlineClockDomain(unittest.TestCase):
    """The mission deadline ticks on the NODE clock (sim time under
    use_sim_time, where mission progress also runs) — a wall deadline
    shrinks the budget by the sim RTF (60 s at RTF 0.1 is 6 sim s).
    Pinned with a frozen fake clock: wall time passes far beyond the
    budget with no timeout; advancing the fake clock times out."""

    def test_deadline_follows_node_clock_not_wall(self) -> None:
        from types import SimpleNamespace
        from rclpy.time import Time as RclpyTime

        node = InferenceNode(parameter_overrides=_make_overrides(
            model_path="", mission_timeout_s=0.05,
        ))
        node._policy = _FakeRecurrentPolicy()
        node._active_goal_pub = MagicMock()
        real_get_clock = node.get_clock
        try:
            fake = {"now": RclpyTime(seconds=100)}
            node.get_clock = (  # type: ignore
                lambda: SimpleNamespace(now=lambda: fake["now"])
            )
            goal_handle = MagicMock()
            goal_handle.request.pose = _make_pose(2.0, 0.0)
            goal_handle.is_cancel_requested = False
            node._current_goal_distance = lambda goal_pose: None  # type: ignore

            thread = threading.Thread(
                target=node._execute_callback, args=(goal_handle,))
            thread.start()
            time.sleep(0.4)  # wall time far past the 0.05 s budget
            self.assertTrue(thread.is_alive())  # frozen clock: no timeout
            goal_handle.abort.assert_not_called()

            fake["now"] = RclpyTime(seconds=100.2)  # past the budget
            thread.join(timeout=2.0)
            self.assertFalse(thread.is_alive())
            goal_handle.abort.assert_called_once()
        finally:
            node.get_clock = real_get_clock  # type: ignore
            node.destroy_node()


# =============================================================================
# Active-goal telemetry — status feed for the subgoal generator
# =============================================================================


class TestActiveGoalTelemetry(unittest.TestCase):
    """The mission loop publishes its accepted goal at accept and as a
    keep-alive while executing — status telemetry for the subgoal
    generator's replan ownership, never a command channel.
    """

    def _make_node(self, **overrides) -> InferenceNode:
        params = dict(
            model_path="",
            mission_timeout_s=5.0,
            active_goal_keepalive_period_s=0.05,
        )
        params.update(overrides)
        node = InferenceNode(parameter_overrides=_make_overrides(**params))
        node._policy = _FakeRecurrentPolicy()
        node._active_goal_pub = MagicMock()
        return node

    def test_publishes_at_accept_and_keeps_alive(self) -> None:
        node = self._make_node()
        try:
            goal_handle = MagicMock()
            goal_handle.request.pose = _make_pose(2.0, 0.0)
            goal_handle.is_cancel_requested = False
            node._current_goal_distance = lambda goal_pose: None  # type: ignore

            thread = threading.Thread(
                target=node._execute_callback, args=(goal_handle,))
            thread.start()
            # 1 at accept + keep-alives every 0.05 s.
            _wait_until(
                lambda: node._active_goal_pub.publish.call_count >= 3
            )
            goal_handle.is_cancel_requested = True
            thread.join(timeout=2.0)
            self.assertFalse(thread.is_alive())

            for call in node._active_goal_pub.publish.call_args_list:
                self.assertIs(call[0][0], goal_handle.request.pose)
        finally:
            node.destroy_node()

    def test_no_telemetry_when_superseded_at_entry(self) -> None:
        node = self._make_node()
        try:
            goal_handle = MagicMock()
            goal_handle.request.pose = _make_pose(2.0, 0.0)
            goal_handle.is_cancel_requested = False
            node._current_goal_handle = MagicMock()  # a newer goal owns

            node._execute_callback(goal_handle)

            node._active_goal_pub.publish.assert_not_called()
        finally:
            node.destroy_node()

    def test_no_telemetry_without_policy(self) -> None:
        node = InferenceNode(parameter_overrides=_make_overrides(model_path=""))
        try:
            node._policy = None
            node._active_goal_pub = MagicMock()
            goal_handle = MagicMock()
            goal_handle.request.pose = _make_pose(2.0, 0.0)

            node._execute_callback(goal_handle)

            node._active_goal_pub.publish.assert_not_called()
        finally:
            node.destroy_node()


# =============================================================================
# Determinism contract — the two-pronged recurrent assertion
# =============================================================================


class TestDeterminismTwoProng(unittest.TestCase):
    """Recurrent-contract point 5: two same-obs calls produce byte-
    identical actions IFF reset() is called between them. Without an
    intervening reset, the actions differ by construction. Asserted
    here at the policy stub the inference node holds — the cross-
    format version is in test_recurrent_contract_e2e.py.
    """

    def test_reset_between_yields_byte_identical(self) -> None:
        policy = _FakeRecurrentPolicy()
        obs = np.array([0.1, -0.2, 0.3], dtype=np.float32)
        policy.reset()
        a = policy(obs)
        policy.reset()
        b = policy(obs)
        np.testing.assert_array_equal(a, b)

    def test_no_reset_between_evolves_action(self) -> None:
        policy = _FakeRecurrentPolicy()
        obs = np.array([0.1, -0.2, 0.3], dtype=np.float32)
        policy.reset()
        a = policy(obs)
        b = policy(obs)
        self.assertFalse(
            np.array_equal(a, b),
            "recurrent policy stub must thread hidden state across "
            "calls; got byte-identical actions, suggesting the stub "
            "is broken and the inference-node tests built on it are vacuous",
        )

    def test_initial_state_is_zero_on_construction(self) -> None:
        """Contract point 2: hidden state is zero on construction.
        Verified by checking the first call after construction matches
        the first call after explicit reset."""
        obs = np.array([0.1, -0.2, 0.3], dtype=np.float32)
        a_fresh = _FakeRecurrentPolicy()(obs)
        p = _FakeRecurrentPolicy()
        p.reset()
        a_reset = p(obs)
        np.testing.assert_array_equal(a_fresh, a_reset)


# =============================================================================
# Subscriber rx-time bookkeeping (watchdog input)
# =============================================================================


class TestRxTimeBookkeeping(unittest.TestCase):
    """The watchdog reads these monotonic rx-time fields; verify each
    subscriber callback populates the right one.
    """

    def test_imu_callback_records_rx_time(self) -> None:
        node = InferenceNode(parameter_overrides=_make_overrides(model_path=""))
        try:
            self.assertIsNone(node._last_imu_rx_t)
            from sensor_msgs.msg import Imu
            t0 = time.monotonic()
            node._on_imu(Imu())
            self.assertIsNotNone(node._last_imu_rx_t)
            self.assertGreaterEqual(node._last_imu_rx_t, t0)
        finally:
            node.destroy_node()

    def test_odom_callback_records_rx_time(self) -> None:
        node = InferenceNode(parameter_overrides=_make_overrides(model_path=""))
        try:
            from nav_msgs.msg import Odometry
            node._on_odom(Odometry())
            self.assertIsNotNone(node._last_odom_rx_t)
        finally:
            node.destroy_node()

    def test_joint_states_callback_records_rx_time(self) -> None:
        node = InferenceNode(parameter_overrides=_make_overrides(model_path=""))
        try:
            from sensor_msgs.msg import JointState
            node._on_joint_states(JointState())
            self.assertIsNotNone(node._last_joint_states_rx_t)
        finally:
            node.destroy_node()


# =============================================================================
# Variant-aware wiring (Option A: depth + subgoal subscribers, watchdog, obs
# are gated on what the loaded variant's fields contain)
# =============================================================================


class TestVariantAwareWiring(unittest.TestCase):

    def _node(self, variant: str) -> InferenceNode:
        return InferenceNode(
            parameter_overrides=_make_overrides(
                model_path="", policy_variant=variant
            )
        )

    def test_depth_variant_subscribes_depth_not_subgoal(self) -> None:
        node = self._node("DEPTH")
        try:
            self.assertTrue(node._has_depth)
            self.assertFalse(node._uses_subgoal)
            self.assertIsNotNone(node._depth_sub)
            self.assertIsNone(node._subgoal_sub)
        finally:
            node.destroy_node()

    def test_nocam_subgoal_subscribes_subgoal_not_depth(self) -> None:
        node = self._node("NOCAM_SUBGOAL")
        try:
            self.assertFalse(node._has_depth)
            self.assertTrue(node._uses_subgoal)
            self.assertIsNone(node._depth_sub)
            self.assertIsNotNone(node._subgoal_sub)
        finally:
            node.destroy_node()

    def test_nocam_subscribes_neither_depth_nor_subgoal(self) -> None:
        """Regression anchor: the no-camera, goal-referent variant wires
        neither the depth nor the subgoal subscriber.
        """
        node = self._node("NOCAM")
        try:
            self.assertFalse(node._has_depth)
            self.assertFalse(node._uses_subgoal)
            self.assertIsNone(node._depth_sub)
            self.assertIsNone(node._subgoal_sub)
        finally:
            node.destroy_node()

    def test_subgoal_callback_caches_without_resetting(self) -> None:
        """The rolling subgoal advances every tick; caching it must record
        the rx time but must NOT fire the mid-mission hidden-state reset.
        """
        node = self._node("NOCAM_SUBGOAL")
        fake = _FakeRecurrentPolicy()
        node._policy = fake
        try:
            node._on_subgoal(_make_pose(1.0, 0.0))
            self.assertIsNotNone(node._last_subgoal_rx_t)
            self.assertEqual(node._last_subgoal_map.pose.position.x, 1.0)
            node._on_subgoal(_make_pose(2.0, 0.0))  # subgoal advances
            self.assertEqual(fake.reset_calls, 0)
        finally:
            node.destroy_node()

    def test_nocam_subgoal_tick_zero_twists_when_watchdog_stale(self) -> None:
        """A NOCAM_SUBGOAL node never receives depth; with no sensors fed
        and a mission executing, the watchdog is stale and the tick must
        publish a single zero Twist (the safety stop) -- not merely avoid
        crashing on the disabled depth source. (Idle publishes nothing:
        the shared /cmd_vel belongs to Nav2/teleop between missions.)
        """
        from geometry_msgs.msg import Twist

        node = self._node("NOCAM_SUBGOAL")
        node._cmd_vel_pub = MagicMock()
        node._active_goal_count = 1  # mission executing
        try:
            node._on_tick()
            node._cmd_vel_pub.publish.assert_called_once()
            published = node._cmd_vel_pub.publish.call_args[0][0]
            self.assertIsInstance(published, Twist)
            self.assertEqual(published.linear.x, 0.0)
            self.assertEqual(published.linear.y, 0.0)
            self.assertEqual(published.angular.z, 0.0)
        finally:
            node.destroy_node()

    def test_nocam_subgoal_watchdog_swaps_depth_for_subgoal(self) -> None:
        """The hybrid freshness guard: a NOCAM_SUBGOAL node drops the depth
        source and adds a subgoal source (path_timeout_s budget), wired from
        the node's own gating flags and timeouts.
        """
        from strafer_inference.watchdog import stale_sources

        node = self._node("NOCAM_SUBGOAL")
        try:
            self.assertEqual(node._timeouts.path, 1.0)
            now = 1000.0
            stale = stale_sources(
                now_monotonic_s=now,
                last_imu_rx_t=now,
                last_joint_states_rx_t=now, last_odom_rx_t=now,
                last_depth_rx_t=None, tf_age_s=0.0,
                timeouts=node._timeouts,
                depth_enabled=node._has_depth,
                last_subgoal_rx_t=None,
                subgoal_enabled=node._uses_subgoal,
            )
            self.assertNotIn("depth", stale)   # no camera on this variant
            self.assertIn("subgoal", stale)    # but the rolling subgoal is gated
        finally:
            node.destroy_node()

    def test_depth_direct_watchdog_has_no_subgoal_source(self) -> None:
        """Regression: the DEPTH strafer_direct node keeps the depth source
        and adds no subgoal source.
        """
        from strafer_inference.watchdog import stale_sources

        node = self._node("DEPTH")
        try:
            now = 1000.0
            stale = stale_sources(
                now_monotonic_s=now,
                last_imu_rx_t=now,
                last_joint_states_rx_t=now, last_odom_rx_t=now,
                last_depth_rx_t=None, tf_age_s=0.0,
                timeouts=node._timeouts,
                depth_enabled=node._has_depth,
                last_subgoal_rx_t=None,
                subgoal_enabled=node._uses_subgoal,
            )
            self.assertIn("depth", stale)        # camera variant
            self.assertNotIn("subgoal", stale)   # not a subgoal variant
        finally:
            node.destroy_node()

    # DEPTH_SUBGOAL is the only variant that enables both the depth and the
    # subgoal path; these pin that the field-driven wiring composes them
    # without a per-variant branch.

    def test_depth_subgoal_subscribes_both_depth_and_subgoal(self) -> None:
        node = self._node("DEPTH_SUBGOAL")
        try:
            self.assertTrue(node._has_depth)
            self.assertTrue(node._uses_subgoal)
            self.assertIsNotNone(node._depth_sub)
            self.assertIsNotNone(node._subgoal_sub)
        finally:
            node.destroy_node()

    def test_depth_subgoal_watchdog_has_both_depth_and_subgoal(self) -> None:
        """DEPTH_SUBGOAL keeps the depth source (camera restored vs
        NOCAM_SUBGOAL) AND adds the rolling-subgoal source: both trip
        independently, and both-fresh with an active goal is clean.
        """
        from strafer_inference.watchdog import stale_sources

        node = self._node("DEPTH_SUBGOAL")
        try:
            now = 1000.0

            def _stale(*, depth_rx, subgoal_rx):
                return stale_sources(
                    now_monotonic_s=now,
                    last_imu_rx_t=now,
                    last_joint_states_rx_t=now, last_odom_rx_t=now,
                    last_depth_rx_t=depth_rx, tf_age_s=0.0,
                    timeouts=node._timeouts,
                    depth_enabled=node._has_depth,
                    last_subgoal_rx_t=subgoal_rx,
                    subgoal_enabled=node._uses_subgoal,
                    goal_active=True,
                )

            # Both fresh + goal active -> clean.
            self.assertEqual(_stale(depth_rx=now, subgoal_rx=now), [])
            # Stale depth trips (subgoal not implicated).
            stale = _stale(depth_rx=None, subgoal_rx=now)
            self.assertIn("depth", stale)
            self.assertNotIn("subgoal", stale)
            # Stale subgoal trips (depth not implicated).
            stale = _stale(depth_rx=now, subgoal_rx=None)
            self.assertIn("subgoal", stale)
            self.assertNotIn("depth", stale)
        finally:
            node.destroy_node()


# =============================================================================
# Depth-freshness gate — one inference per fresh depth frame
# =============================================================================


class TestDepthFreshnessGate(unittest.TestCase):
    """Under `depth_tick_semantics: gated` a depth variant runs at most one
    inference per fresh depth frame: catch-up ticks under a slow depth feed
    must not replay a stale frame into the recurrent GRU. The gate sits after
    the watchdog (a stale-source zero-twist still preempts) and holds the
    channel on a skip (idle semantics — no publish). No-camera variants never
    gate. Every node here names the mode, because it is not the shipped one.
    """

    def _depth_node(self, variant: str = "DEPTH") -> InferenceNode:
        node = InferenceNode(
            parameter_overrides=_make_overrides(
                model_path="", policy_variant=variant,
                depth_tick_semantics="gated",
            )
        )
        node._policy = _FakeRecurrentPolicy()
        node._cmd_vel_pub = MagicMock()
        node._active_goal_count = 1  # mission executing: watchdog goal-fresh
        node._tf_age_s = lambda: 0.0  # type: ignore
        # Isolate the gate from obs assembly: a fixed non-None obs so every
        # ungated tick reaches (and counts) an inference.
        node._assemble_observation_or_none = (  # type: ignore
            lambda: np.zeros(4, dtype=np.float32)
        )
        return node

    def _stamp_streams_fresh(self, node: InferenceNode) -> None:
        now = time.monotonic()
        node._last_imu_rx_t = now
        node._last_joint_states_rx_t = now
        node._last_odom_rx_t = now
        node._last_subgoal_rx_t = now
        node._last_depth_rx_t = now  # within the depth timeout window

    def _tick(self, node: InferenceNode) -> None:
        # Re-stamp before each tick so a slow test host can't false-trip the
        # watchdog. The gate keys on the depth *frame counter*, not the rx
        # time, so re-stamping alone never advances a frame.
        self._stamp_streams_fresh(node)
        node._on_tick()

    def test_on_depth_increments_frame_counter(self) -> None:
        node = self._depth_node("DEPTH")
        try:
            self.assertEqual(node._depth_seq, 0)
            node._on_depth(_depth_msg())
            self.assertEqual(node._depth_seq, 1)
            node._on_depth(_depth_msg())
            self.assertEqual(node._depth_seq, 2)
        finally:
            node.destroy_node()

    def test_dropped_depth_frame_does_not_advance_counter(self) -> None:
        """A frame the callback rejects (wrong encoding) must not bump the
        counter — else the gate would treat a non-frame as fresh."""
        node = self._depth_node("DEPTH")
        try:
            bad = _depth_msg()
            bad.encoding = "mono8"
            node._on_depth(bad)
            self.assertEqual(node._depth_seq, 0)
        finally:
            node.destroy_node()

    def test_burst_one_frame_yields_one_inference(self) -> None:
        """Brief scenario: 3 catch-up ticks over 1 depth frame -> exactly 1
        inference/publish; the next frame -> the next inference."""
        node = self._depth_node("DEPTH")
        try:
            node._on_depth(_depth_msg())   # one fresh frame
            for _ in range(3):             # three catch-up ticks
                self._tick(node)
            self.assertEqual(node._policy.call_count, 1)
            self.assertEqual(node._cmd_vel_pub.publish.call_count, 1)

            node._on_depth(_depth_msg())   # next frame
            self._tick(node)
            self.assertEqual(node._policy.call_count, 2)
            self.assertEqual(node._cmd_vel_pub.publish.call_count, 2)
        finally:
            node.destroy_node()

    def test_gate_skip_holds_channel_without_publishing(self) -> None:
        """A skip is a hold, not a stop: no publish on a skipped tick (the
        downstream cmd watchdogs are the stop floors)."""
        node = self._depth_node("DEPTH")
        try:
            node._on_depth(_depth_msg())
            self._tick(node)  # inference + publish
            baseline = node._cmd_vel_pub.publish.call_count
            self._tick(node)  # no new frame -> skip
            self._tick(node)
            self.assertEqual(node._policy.call_count, 1)
            self.assertEqual(node._cmd_vel_pub.publish.call_count, baseline)
        finally:
            node.destroy_node()

    def test_fresh_frame_every_tick_never_skips(self) -> None:
        """Real-robot cadence: a new frame before each tick advances the
        counter every time, so the gate never skips."""
        node = self._depth_node("DEPTH")
        try:
            for _ in range(5):
                node._on_depth(_depth_msg())  # fresh frame each tick
                self._tick(node)
            self.assertEqual(node._policy.call_count, 5)
            self.assertEqual(node._cmd_vel_pub.publish.call_count, 5)
        finally:
            node.destroy_node()

    def test_watchdog_zero_twists_even_when_gate_would_skip(self) -> None:
        """Ordering pin: with the frame already consumed (gate would skip),
        a stale source mid-mission still zero-twists FIRST — safety before
        the freshness gate."""
        node = self._depth_node("DEPTH")
        try:
            node._on_depth(_depth_msg())
            self._tick(node)  # consumes the frame
            self.assertEqual(node._policy.call_count, 1)
            self.assertEqual(node._cmd_vel_pub.publish.call_count, 1)

            # No new frame (gate would skip) AND imu goes stale mid-mission.
            self._stamp_streams_fresh(node)
            node._last_imu_rx_t = time.monotonic() - 60.0
            node._on_tick()

            self.assertEqual(node._policy.call_count, 1)  # no inference ran
            self.assertEqual(node._cmd_vel_pub.publish.call_count, 2)
            published = node._cmd_vel_pub.publish.call_args[0][0]
            self.assertEqual(
                (published.linear.x, published.linear.y, published.angular.z),
                (0.0, 0.0, 0.0),
            )
        finally:
            node.destroy_node()

    def test_depth_subgoal_burst_gates_on_depth_frame(self) -> None:
        """The deployed hybrid variant (depth + subgoal) gates on the depth
        frame exactly as DEPTH; the subgoal source stays fresh throughout."""
        node = self._depth_node("DEPTH_SUBGOAL")
        try:
            self.assertTrue(node._has_depth)
            self.assertTrue(node._uses_subgoal)
            node._on_depth(_depth_msg())
            for _ in range(3):
                self._tick(node)
            self.assertEqual(node._policy.call_count, 1)
            node._on_depth(_depth_msg())
            self._tick(node)
            self.assertEqual(node._policy.call_count, 2)
        finally:
            node.destroy_node()

    def test_shape_error_tick_still_consumes_frame(self) -> None:
        """The consume sits BEFORE the action-shape check: a malformed policy
        output has already advanced the recurrent state, so the frame is
        consumed. The next frameless tick must gate-skip (not re-run the
        policy on the same frame and double-advance the GRU)."""
        node = self._depth_node("DEPTH")
        node._policy = _WrongShapePolicy()
        try:
            node._on_depth(_depth_msg())
            self._tick(node)  # shape-error path: zero-twist, frame consumed
            self.assertEqual(node._policy.call_count, 1)
            published = node._cmd_vel_pub.publish.call_args[0][0]
            self.assertEqual(
                (published.linear.x, published.linear.y, published.angular.z),
                (0.0, 0.0, 0.0),
            )
            self._tick(node)  # no new frame -> skip despite the earlier error
            self.assertEqual(node._policy.call_count, 1)  # NOT re-run
        finally:
            node.destroy_node()

    def test_transient_obs_none_does_not_consume_pending_frame(self) -> None:
        """The consume sits AFTER the obs-None early-return: a fresh frame
        that fails obs assembly (e.g. a malformed JointState) is NOT consumed,
        so it is still inferred once obs recovers — no permanently lost frame."""
        node = self._depth_node("DEPTH")
        try:
            obs_stream = iter([None, np.zeros(4, dtype=np.float32)])
            node._assemble_observation_or_none = (  # type: ignore
                lambda: next(obs_stream)
            )
            node._on_depth(_depth_msg())  # one fresh frame pending
            self._tick(node)  # obs None -> zero-twist, frame NOT consumed
            self.assertEqual(node._policy.call_count, 0)
            published = node._cmd_vel_pub.publish.call_args[0][0]
            self.assertEqual(
                (published.linear.x, published.linear.y, published.angular.z),
                (0.0, 0.0, 0.0),
            )
            self._tick(node)  # obs recovers, SAME frame -> inference runs
            self.assertEqual(node._policy.call_count, 1)
        finally:
            node.destroy_node()

    def test_nocam_variant_never_gates(self) -> None:
        """No-camera variant has no depth field: the gate is unreachable, so
        every clean tick infers though no frame counter ever advances, and
        the consume path (guarded on _has_depth) leaves the sentinel alone."""
        node = self._depth_node("NOCAM")
        try:
            self.assertFalse(node._has_depth)
            for _ in range(3):
                self._tick(node)
            self.assertEqual(node._policy.call_count, 3)
            self.assertEqual(node._cmd_vel_pub.publish.call_count, 3)
            self.assertEqual(node._last_inferred_depth_seq, -1)
        finally:
            node.destroy_node()

    def test_nocam_subgoal_variant_never_gates(self) -> None:
        node = self._depth_node("NOCAM_SUBGOAL")
        try:
            self.assertFalse(node._has_depth)
            self.assertTrue(node._uses_subgoal)
            for _ in range(3):
                self._tick(node)
            self.assertEqual(node._policy.call_count, 3)
            self.assertEqual(node._last_inferred_depth_seq, -1)
        finally:
            node.destroy_node()


# =============================================================================
# Depth QoS + callback group + snapshot thread-safety
# =============================================================================


def _seq_depth_msg(
    seq: int, h: int = PERCEPTION_HEIGHT, w: int = PERCEPTION_WIDTH
) -> Image:
    """A valid 32FC1 frame whose every pixel encodes ``seq`` — lets a test read
    back which frame the tick's locked snapshot actually fed to obs assembly."""
    msg = Image()
    msg.encoding = "32FC1"
    msg.height = h
    msg.width = w
    msg.data = _image_data(np.full((h, w), float(seq), dtype=np.float32))
    return msg


class TestDepthQoSProfile(unittest.TestCase):
    """The depth subscription is KEEP_LAST depth 1 on either reliability, so the
    reader holds only the newest frame and reliability cannot buy a rate back by
    serving a backlog. Reliability itself is a per-lane lever; the yaml default
    is BEST_EFFORT, which receives from a publisher of either kind.
    """

    def test_depth_sub_defaults_to_best_effort(self) -> None:
        from rclpy.qos import ReliabilityPolicy

        os.environ.pop("STRAFER_DEPTH_RELIABILITY", None)
        node = InferenceNode(parameter_overrides=_make_overrides(
            model_path="", policy_variant="DEPTH"))
        try:
            self.assertEqual(
                node._depth_sub.qos_profile.reliability,
                ReliabilityPolicy.BEST_EFFORT,
            )
        finally:
            node.destroy_node()

    def test_history_is_keep_last_one_on_either_reliability(self) -> None:
        """The staleness bound: a reliable subscription recovers a lost
        fragment but still cannot queue an older frame ahead of a newer one."""
        from rclpy.qos import HistoryPolicy

        os.environ.pop("STRAFER_DEPTH_RELIABILITY", None)
        for reliability in ("best_effort", "reliable"):
            node = InferenceNode(parameter_overrides=_make_overrides(
                model_path="", policy_variant="DEPTH",
                depth_reliability=reliability))
            try:
                qos = node._depth_sub.qos_profile
                self.assertEqual(qos.history, HistoryPolicy.KEEP_LAST)
                self.assertEqual(qos.depth, 1)
            finally:
                node.destroy_node()

    def test_depth_sub_uses_dedicated_callback_group(self) -> None:
        """Depth sits on its own callback group (not the tick's default group)
        so its heavy deserialize/take runs on a separate executor thread; the
        small subs stay on the default group with the tick."""
        node = InferenceNode(parameter_overrides=_make_overrides(
            model_path="", policy_variant="DEPTH"))
        try:
            self.assertIs(node._depth_sub.callback_group, node._depth_cb_group)
            self.assertIsNot(
                node._depth_sub.callback_group, node._default_cb_group)
            self.assertIs(node._imu_sub.callback_group, node._default_cb_group)
        finally:
            node.destroy_node()


class TestDepthSnapshotThreadSafety(unittest.TestCase):
    """_on_depth runs concurrently with the tick (own callback group). The tick
    takes ONE locked snapshot of the (array, rx_t, seq) triple, so the frame obs
    assembly consumes always matches the seq the gate records. A bumped seq
    paired with the previous array would silently infer on the wrong frame and
    re-open the stale-frame hole the depth-freshness gate closed.
    """

    def _depth_node(self) -> InferenceNode:
        node = InferenceNode(parameter_overrides=_make_overrides(
            model_path="", policy_variant="DEPTH"))
        node._policy = _FakeRecurrentPolicy()
        node._cmd_vel_pub = MagicMock()
        node._active_goal_count = 1  # mission executing: watchdog goal-fresh
        node._tf_age_s = lambda: 0.0  # type: ignore
        return node

    def _stamp_fresh(self, node: InferenceNode) -> None:
        # Everything but depth; the depth frame is driven per-test via _on_depth.
        now = time.monotonic()
        node._last_imu_rx_t = now
        node._last_joint_states_rx_t = now
        node._last_odom_rx_t = now
        node._last_subgoal_rx_t = now
        node._last_depth_rx_t = now

    def test_frame_landing_mid_tick_does_not_tear(self) -> None:
        """Deterministic anti-tear: a newer frame arrives AFTER the tick took its
        snapshot. Assembly must still see the snapshotted (old) frame, and the
        consume must record that same old seq — not the newer live counter."""
        node = self._depth_node()
        try:
            node._on_depth(_seq_depth_msg(1))  # frame 1 pending; _depth_seq=1
            seen = {}

            def _assemble_with_midtick_arrival():
                node._on_depth(_seq_depth_msg(2))  # frame 2 lands; _depth_seq=2
                seen["used"] = float(node._tick_depth_meters.flat[0])
                return np.zeros(4, dtype=np.float32)

            node._assemble_observation_or_none = (  # type: ignore
                _assemble_with_midtick_arrival)
            self._stamp_fresh(node)
            node._on_tick()

            self.assertEqual(seen["used"], 1.0)             # obs saw frame 1
            self.assertEqual(node._last_inferred_depth_seq, 1)  # recorded frame 1
            self.assertEqual(node._depth_seq, 2)            # live counter moved on

            # Frame 2 is now freshest + un-consumed: the next tick runs it.
            node._assemble_observation_or_none = (  # type: ignore
                lambda: np.zeros(4, dtype=np.float32))
            self._stamp_fresh(node)
            node._on_tick()
            self.assertEqual(node._last_inferred_depth_seq, 2)
        finally:
            node.destroy_node()

    def test_concurrent_writer_never_tears_snapshot(self) -> None:
        """A writer thread hammers _on_depth with frames whose content encodes
        their seq while the tick loop runs. On every inferring tick the frame
        fed to assembly must equal the seq recorded as consumed — the snapshot
        never pairs a fresh seq with a stale array."""
        node = self._depth_node()
        try:
            used_vals: list = []

            def _assemble_records():
                arr = node._tick_depth_meters
                used_vals.append(None if arr is None else float(arr.flat[0]))
                return np.zeros(4, dtype=np.float32)

            node._assemble_observation_or_none = _assemble_records  # type: ignore

            stop = threading.Event()

            def _writer() -> None:
                s = 0
                while not stop.is_set():
                    s += 1
                    node._on_depth(_seq_depth_msg(s))

            writer = threading.Thread(target=_writer)
            writer.start()
            mismatches = []
            try:
                for _ in range(300):
                    before = len(used_vals)
                    self._stamp_fresh(node)
                    node._on_tick()
                    if len(used_vals) > before and used_vals[-1] is not None:
                        if used_vals[-1] != node._last_inferred_depth_seq:
                            mismatches.append(
                                (used_vals[-1], node._last_inferred_depth_seq))
            finally:
                stop.set()
                writer.join(timeout=2.0)

            self.assertFalse(writer.is_alive())
            self.assertEqual(mismatches, [], f"snapshot tore: {mismatches[:5]}")
            self.assertLessEqual(
                node._last_inferred_depth_seq, node._depth_seq)
            self.assertGreater(node._policy.call_count, 0)  # inferences did run
        finally:
            node.destroy_node()

    def test_real_assembly_reads_snapshot_not_live_depth(self) -> None:
        """The REAL _assemble_observation_or_none must build obs from the tick's
        snapshot (_tick_depth_meters), never the live _last_depth_meters a
        concurrent _on_depth is replacing — the leg every gate test bypasses by
        monkeypatching assembly. Pinned two ways: (1) a valid snapshot with a
        None live field still assembles (the None-guard reads the snapshot);
        (2) with snapshot and live set to different frames, obs follows the
        snapshot's depth, not the live one's."""
        from geometry_msgs.msg import TransformStamped
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import Imu, JointState

        from strafer_shared.constants import (
            PERCEPTION_HEIGHT,
            PERCEPTION_WIDTH,
            WHEEL_JOINT_NAMES,
        )

        node = InferenceNode(parameter_overrides=_make_overrides(
            model_path="", policy_variant="DEPTH"))
        try:
            now = time.monotonic()
            imu = Imu()
            imu.linear_acceleration.z = 9.81
            node._last_imu = imu
            node._last_imu_rx_t = now
            js = JointState()
            js.name = list(WHEEL_JOINT_NAMES)
            js.velocity = [1.0, -1.0, 1.0, -1.0]
            node._last_joint_states = js
            node._last_joint_states_rx_t = now
            odom = Odometry()
            odom.twist.twist.linear.x = 0.2
            node._last_odom = odom
            node._last_odom_rx_t = now
            node._last_goal_map = _make_pose(2.0, 0.0)  # DEPTH referent
            tf = TransformStamped()
            tf.transform.rotation.w = 1.0
            node._tf_buffer.lookup_transform = MagicMock(return_value=tf)

            snap = np.full(
                (PERCEPTION_HEIGHT, PERCEPTION_WIDTH), 1.5, dtype=np.float32)
            live = np.full(
                (PERCEPTION_HEIGHT, PERCEPTION_WIDTH), 3.0, dtype=np.float32)

            # (1) the None-guard reads the snapshot: valid snapshot + None live
            # field must still assemble (a live-field guard would return None).
            node._tick_depth_meters = snap
            node._last_depth_meters = None
            self.assertIsNotNone(node._assemble_observation_or_none())

            # Reference obs for each frame (snapshot == live, no ambiguity).
            node._tick_depth_meters = snap
            node._last_depth_meters = snap
            obs_snap = node._assemble_observation_or_none()
            node._tick_depth_meters = live
            node._last_depth_meters = live
            obs_live = node._assemble_observation_or_none()
            self.assertFalse(np.array_equal(obs_snap, obs_live))  # distinguishable

            # (2) snapshot and live disagree -> obs must follow the snapshot.
            node._tick_depth_meters = snap
            node._last_depth_meters = live
            np.testing.assert_array_equal(
                node._assemble_observation_or_none(), obs_snap)
        finally:
            node.destroy_node()


# =============================================================================
# Diagnostic obs dump (--dump-obs-to-jsonl / obs_dump_path)
# =============================================================================


class TestObsDump(unittest.TestCase):
    """obs_dump_path appends one JSONL line per assembled obs, after the
    cmd_vel publish, carrying the full variant vector + the referent used.
    Empty (default) leaves the dump disabled with no per-tick work."""

    def test_disabled_by_default(self) -> None:
        node = InferenceNode(parameter_overrides=_make_overrides(model_path=""))
        try:
            self.assertFalse(node._obs_dump_enabled)
            self.assertIsNone(node._obs_dump_fh)
        finally:
            node.destroy_node()

    def test_dump_writes_full_obs_line_after_publish(self) -> None:
        import json
        import tempfile

        from geometry_msgs.msg import TransformStamped
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import Imu, JointState

        from strafer_shared.constants import WHEEL_JOINT_NAMES
        from strafer_shared.policy_interface import PolicyVariant

        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "dump.jsonl")
            node = InferenceNode(
                parameter_overrides=_make_overrides(
                    model_path="",
                    policy_variant="NOCAM_SUBGOAL",
                    obs_dump_path=path,
                )
            )
            try:
                self.assertTrue(node._obs_dump_enabled)
                node._policy = _FakeRecurrentPolicy()
                node._active_goal_count = 1  # mission executing → goal fresh
                node._tf_age_s = lambda: 0.0  # type: ignore

                now = time.monotonic()
                imu = Imu()
                imu.linear_acceleration.x = 0.1
                imu.linear_acceleration.y = 0.2
                imu.linear_acceleration.z = 9.81
                imu.angular_velocity.z = 0.05
                node._last_imu = imu
                node._last_imu_rx_t = now

                js = JointState()
                js.name = list(WHEEL_JOINT_NAMES)
                js.velocity = [1.0, -1.0, 1.0, -1.0]
                node._last_joint_states = js
                node._last_joint_states_rx_t = now

                odom = Odometry()
                odom.twist.twist.linear.x = 0.3
                node._last_odom = odom
                node._last_odom_rx_t = now

                node._last_subgoal_map = _make_pose(2.0, -0.5)
                node._last_subgoal_rx_t = now

                tf = TransformStamped()
                tf.transform.rotation.w = 1.0  # identity orientation
                node._tf_buffer.lookup_transform = MagicMock(return_value=tf)

                # Pin the ordering: the dump must run strictly AFTER the cmd_vel
                # publish (never in the control path). Snapshot how many dump
                # lines exist the moment publish fires — must be 0.
                lines_at_publish = []

                def _snapshot_dump(*_a, **_k):
                    with open(path) as fh:
                        lines_at_publish.append(len(fh.read().splitlines()))

                node._cmd_vel_pub = MagicMock()
                node._cmd_vel_pub.publish.side_effect = _snapshot_dump

                node._on_tick()

                # Exactly one publish (the twist), dump still empty at that point.
                self.assertEqual(lines_at_publish, [0])

                with open(path) as fh:
                    lines = [ln for ln in fh.read().splitlines() if ln.strip()]
                self.assertEqual(len(lines), 1)
                rec = json.loads(lines[0])
                self.assertEqual(rec["variant"], "NOCAM_SUBGOAL")
                self.assertEqual(
                    len(rec["obs"]), PolicyVariant.NOCAM_SUBGOAL.obs_dim
                )
                self.assertEqual(rec["referent"]["x"], 2.0)
                self.assertEqual(rec["referent"]["y"], -0.5)
                self.assertIsInstance(rec["t_sim"], float)
            finally:
                node.destroy_node()


# =============================================================================
# Tick scheduling + cadence counters
# =============================================================================


class TestDepthDrivenTick(unittest.TestCase):
    """Under `depth_tick_semantics: gated` the tick is driven by depth arrival
    as well as by the timer.

    The freshness gate is the rate limiter there, so arrival scheduling changes
    the tick's phase, not its cap. Every node names the mode: without a gate an
    arrival-driven tick would add an inference above the trained cadence, so
    the shipped `timer_reuse` builds no wake at all.
    """

    @staticmethod
    def _gated(**overrides) -> InferenceNode:
        return _node(depth_tick_semantics="gated", **overrides)

    def test_depth_variant_creates_a_wake_handle(self) -> None:
        node = self._gated(policy_variant="DEPTH_SUBGOAL")
        try:
            self.assertIsNotNone(node._depth_wake)
        finally:
            node.destroy_node()

    def test_camera_free_variant_has_no_wake_handle(self) -> None:
        node = self._gated(policy_variant="NOCAM_SUBGOAL")
        try:
            self.assertIsNone(node._depth_wake)
        finally:
            node.destroy_node()

    def test_tick_on_depth_false_restores_timer_only(self) -> None:
        node = self._gated(policy_variant="DEPTH_SUBGOAL", tick_on_depth=False)
        try:
            self.assertIsNone(node._depth_wake)
        finally:
            node.destroy_node()

    def test_a_frame_triggers_the_wake(self) -> None:
        node = self._gated(policy_variant="DEPTH_SUBGOAL")
        try:
            wake = MagicMock()
            node._depth_wake = wake
            node._on_depth(_depth_msg())
            wake.trigger.assert_called_once()
        finally:
            node.destroy_node()

    def test_a_rejected_frame_does_not_trigger_the_wake(self) -> None:
        node = self._gated(policy_variant="DEPTH_SUBGOAL")
        try:
            wake = MagicMock()
            node._depth_wake = wake
            bad = _depth_msg()
            bad.encoding = "rgb8"
            node._on_depth(bad)
            wake.trigger.assert_not_called()
            self.assertEqual(node._counts["depth_bad_encoding"], 1)
            self.assertEqual(node._counts["depth_rx"], 0)
        finally:
            node.destroy_node()

    def test_timer_still_exists_as_the_heartbeat(self) -> None:
        """The watchdog rides the timer, so it must survive depth stopping."""
        node = _node(policy_variant="DEPTH_SUBGOAL")
        try:
            self.assertIsNotNone(node._timer)
            self.assertFalse(node._timer.is_canceled())
        finally:
            node.destroy_node()

    def test_the_gate_still_caps_at_one_inference_per_frame(self) -> None:
        """Both schedulers feed the same gate: two ticks, one frame, one
        inference."""
        node = _ready_depth_node(depth_tick_semantics="gated")
        try:
            node._on_depth(_depth_msg(fill=1.0))
            node._on_tick(source="depth")
            node._on_tick(source="timer")
            node._on_tick(source="depth")
            self.assertEqual(node._counts["inferences"], 1)
            self.assertEqual(node._counts["skip_gate"], 2)
        finally:
            node.destroy_node()

    def test_each_fresh_frame_yields_exactly_one_inference(self) -> None:
        node = _ready_depth_node(depth_tick_semantics="gated")
        try:
            for k in range(5):
                node._on_depth(_depth_msg(fill=1.0 + k))
                node._on_tick(source="depth")
            self.assertEqual(node._counts["inferences"], 5)
            self.assertEqual(node._counts["depth_rx"], 5)
            self.assertEqual(node._counts["skip_gate"], 0)
        finally:
            node.destroy_node()


class TestDepthTickSemantics(unittest.TestCase):
    """`timer_reuse` (shipped) infers on every timer tick, consuming the newest
    cached frame whether or not its seq advanced, so the recurrent state
    advances at the trained cadence however slowly depth arrives. `gated` is
    the named fallback that skips such a tick instead. The depth watchdog runs
    first in both modes, so it — not a separate budget — is what bounds how
    stale a reused frame may get.
    """

    @staticmethod
    def _at_sim(node: InferenceNode, t_s: float) -> None:
        node.get_clock = MagicMock(  # type: ignore[method-assign]
            return_value=SimpleNamespace(
                now=lambda: SimpleNamespace(nanoseconds=int(t_s * 1e9))
            )
        )

    @staticmethod
    def _stamped(fill: float, stamp_s: float) -> Image:
        msg = _depth_msg(fill=fill)
        msg.header.stamp.sec = int(stamp_s)
        msg.header.stamp.nanosec = int(round((stamp_s % 1.0) * 1e9))
        return msg

    @staticmethod
    def _restamp_non_depth(node: InferenceNode) -> None:
        now = time.monotonic()
        for attr in (
            "_last_imu_rx_t", "_last_joint_states_rx_t",
            "_last_odom_rx_t", "_last_subgoal_rx_t",
        ):
            setattr(node, attr, now)

    # -- mode selection ------------------------------------------------

    def test_shipped_default_is_timer_reuse(self) -> None:
        node = _node(policy_variant="DEPTH_SUBGOAL")
        try:
            self.assertEqual(
                node.get_parameter("depth_tick_semantics").value, "timer_reuse"
            )
            self.assertTrue(node._reuse_stale_depth)
        finally:
            node.destroy_node()

    def test_gated_is_selectable_as_the_named_fallback(self) -> None:
        node = _node(policy_variant="DEPTH_SUBGOAL", depth_tick_semantics="gated")
        try:
            self.assertFalse(node._reuse_stale_depth)
        finally:
            node.destroy_node()

    def test_unknown_semantics_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="depth_tick_semantics"):
            _node(
                policy_variant="DEPTH_SUBGOAL",
                depth_tick_semantics="sometimes",
            )

    # -- scheduler ownership -------------------------------------------

    def test_reuse_leaves_the_timer_as_the_sole_scheduler(self) -> None:
        """Without a gate an arrival-driven tick would add an inference above
        the trained cadence, so no wake handle exists to raise one."""
        node = _node(policy_variant="DEPTH_SUBGOAL", tick_on_depth=True)
        try:
            self.assertIsNone(node._depth_wake)
            self.assertIsNotNone(node._timer)
            self.assertFalse(node._timer.is_canceled())
        finally:
            node.destroy_node()

    # -- the two modes' semantics --------------------------------------

    def test_reuse_infers_on_a_tick_with_no_new_frame(self) -> None:
        node = _ready_depth_node()
        try:
            node._on_depth(_depth_msg(fill=1.0))
            for _ in range(3):
                self._restamp_non_depth(node)
                node._on_tick(source="timer")
            self.assertEqual(node._counts["inferences"], 3)
            self.assertEqual(node._counts["skip_gate"], 0)
            self.assertEqual(node._cmd_vel_pub.publish.call_count, 3)
        finally:
            node.destroy_node()

    def test_gated_skips_a_tick_with_no_new_frame(self) -> None:
        node = _ready_depth_node(depth_tick_semantics="gated")
        try:
            node._on_depth(_depth_msg(fill=1.0))
            for _ in range(3):
                self._restamp_non_depth(node)
                node._on_tick(source="timer")
            self.assertEqual(node._counts["inferences"], 1)
            self.assertEqual(node._counts["skip_gate"], 2)
        finally:
            node.destroy_node()

    def test_hidden_state_advances_on_every_inferring_tick(self) -> None:
        """The reuse is worth having only because the GRU steps on it: the
        action stream must keep evolving with no new depth frame."""
        node = _ready_depth_node()
        try:
            # Sum-normalised so the stub's hidden state integrates by a
            # readable step: a zero obs leaves its action constant and a
            # vector of ones drives tanh into float32 saturation, either of
            # which would collide the actions this asserts are distinct.
            obs_dim = node._variant.obs_dim
            node._assemble_observation_or_none = (  # type: ignore
                lambda: np.full(obs_dim, 100.0 / obs_dim, dtype=np.float32)
            )
            node._on_depth(_depth_msg(fill=1.0))
            actions = []
            for _ in range(4):
                self._restamp_non_depth(node)
                node._on_tick(source="timer")
                actions.append(tuple(node._last_action.tolist()))
            self.assertEqual(node._policy.call_count, 4)
            self.assertEqual(node._counts["infer_reuse"], 3)
            self.assertEqual(len(set(actions)), 4)
        finally:
            node.destroy_node()

    def test_an_inferring_tick_takes_the_newest_cached_frame(self) -> None:
        """Two frames land between ticks: the tick consumes the newer one and
        the older is never inferred."""
        node = _ready_depth_node()
        try:
            node._on_depth(_depth_msg(fill=1.0))
            node._on_depth(_depth_msg(fill=2.0))
            self._restamp_non_depth(node)
            node._on_tick(source="timer")
            self.assertEqual(float(node._tick_depth_meters.flat[0]), 2.0)
            self.assertEqual(node._last_inferred_depth_seq, 2)
            self.assertEqual(node._counts["inferences"], 1)
        finally:
            node.destroy_node()

    def test_a_fresh_frame_ends_the_reuse_run(self) -> None:
        node = _ready_depth_node()
        try:
            node._on_depth(_depth_msg(fill=1.0))
            for _ in range(2):
                self._restamp_non_depth(node)
                node._on_tick(source="timer")
            node._on_depth(_depth_msg(fill=2.0))
            self._restamp_non_depth(node)
            node._on_tick(source="timer")
            self.assertEqual(node._counts["infer_fresh"], 2)
            self.assertEqual(node._counts["infer_reuse"], 1)
        finally:
            node.destroy_node()

    # -- the bound ------------------------------------------------------

    def test_reuse_is_bounded_by_the_depth_watchdog(self) -> None:
        """Past `depth_timeout_s` the watchdog holds the tick, so the reuse
        has no budget of its own."""
        node = _ready_depth_node()
        try:
            node._on_depth(_depth_msg(fill=1.0))
            self._restamp_non_depth(node)
            node._on_tick(source="timer")
            self.assertEqual(node._counts["inferences"], 1)

            # Age the cached frame past the watchdog's depth budget.
            node._last_depth_rx_t = (
                time.monotonic() - 10.0 * node._timeouts.depth
            )
            self._restamp_non_depth(node)
            node._on_tick(source="timer")

            self.assertEqual(node._counts["inferences"], 1)  # no reuse ran
            self.assertEqual(node._counts["skip_watchdog"], 1)
            self.assertEqual(node._stale_counts.get("depth"), 1)
            published = node._cmd_vel_pub.publish.call_args[0][0]
            self.assertEqual(
                (published.linear.x, published.linear.y, published.angular.z),
                (0.0, 0.0, 0.0),
            )
        finally:
            node.destroy_node()

    def test_reuse_resumes_once_depth_returns(self) -> None:
        node = _ready_depth_node()
        try:
            node._on_depth(_depth_msg(fill=1.0))
            node._last_depth_rx_t = (
                time.monotonic() - 10.0 * node._timeouts.depth
            )
            self._restamp_non_depth(node)
            node._on_tick(source="timer")
            self.assertEqual(node._counts["inferences"], 0)

            node._on_depth(_depth_msg(fill=2.0))
            self._restamp_non_depth(node)
            node._on_tick(source="timer")
            self.assertEqual(node._counts["inferences"], 1)
        finally:
            node.destroy_node()

    # -- counters -------------------------------------------------------

    def test_reuse_ticks_are_counted_apart_from_fresh_ticks(self) -> None:
        node = _ready_depth_node()
        try:
            node._on_depth(_depth_msg(fill=1.0))
            for _ in range(3):
                self._restamp_non_depth(node)
                node._on_tick(source="timer")
            self.assertEqual(node._counts["infer_fresh"], 1)
            self.assertEqual(node._counts["infer_reuse"], 2)
            self.assertEqual(node._counts["inferences"], 3)
        finally:
            node.destroy_node()

    def test_gated_counts_every_inference_fresh(self) -> None:
        node = _ready_depth_node(depth_tick_semantics="gated")
        try:
            for k in range(3):
                node._on_depth(_depth_msg(fill=1.0 + k))
                self._restamp_non_depth(node)
                node._on_tick(source="timer")
            self.assertEqual(node._counts["infer_fresh"], 3)
            self.assertEqual(node._counts["infer_reuse"], 0)
        finally:
            node.destroy_node()

    def test_reuse_records_the_growing_age_of_the_reused_frame(self) -> None:
        """`depth_age` is what the reuse costs, so a reuse tick must report
        it — the instrument is the reason the semantics are affordable."""
        node = _ready_depth_node()
        try:
            self._at_sim(node, 1.0)
            node._on_depth(self._stamped(1.0, stamp_s=1.0))
            for t_sim in (1.0, 1.2, 1.4):
                self._at_sim(node, t_sim)
                self._restamp_non_depth(node)
                node._on_tick(source="timer")
            self.assertEqual(len(node._depth_age_s), 3)
            for got, want in zip(node._depth_age_s, (0.0, 0.2, 0.4)):
                self.assertAlmostEqual(got, want, places=6)
        finally:
            node.destroy_node()

    def test_reuse_does_not_inflate_the_repeat_content_counter(self) -> None:
        """`depth_repeat_content` measures a publisher stamping faster than it
        renders. Reused frames repeat by construction, so counting them would
        read as publisher duplication."""
        node = _real_assembly_depth_node()
        try:
            node._on_depth(_full_depth_msg(fill=2.0))
            for _ in range(3):
                node._on_tick(source="timer")
            self.assertEqual(node._counts["inferences"], 3)
            self.assertEqual(node._counts["infer_reuse"], 2)
            self.assertEqual(node._counts["depth_repeat_content"], 0)
        finally:
            node.destroy_node()

    def test_publisher_duplication_is_still_counted_under_reuse(self) -> None:
        """The other half of the same pin: distinct arrivals carrying identical
        pixels still register, so the instrument survives the semantics."""
        node = _real_assembly_depth_node()
        try:
            for _ in range(3):
                node._on_depth(_full_depth_msg(fill=2.0))
                node._on_tick(source="timer")
            self.assertEqual(node._counts["infer_fresh"], 3)
            self.assertEqual(node._counts["depth_repeat_content"], 2)
        finally:
            node.destroy_node()

    # -- the cadence line ------------------------------------------------

    def test_cadence_line_reports_the_fresh_reuse_split(self) -> None:
        node = _ready_depth_node(cadence_log_period_s=0.001)
        try:
            node._on_depth(_depth_msg(fill=1.0))
            for _ in range(3):
                self._restamp_non_depth(node)
                node._on_tick(source="timer")
            info = MagicMock()
            node.get_logger().info = info
            node._last_cadence_log_t = 0.0
            node._maybe_log_cadence()
            self.assertIn(
                "inferences=3 (fresh=1 reuse=2)", info.call_args[0][0]
            )
        finally:
            node.destroy_node()

    def test_unconsumed_counts_frames_no_tick_ever_took(self) -> None:
        """Reuse can put the inference count above `depth_rx`, so `unconsumed`
        is read against the fresh count or it goes negative."""
        node = _ready_depth_node(cadence_log_period_s=0.001)
        try:
            for k in range(3):
                node._on_depth(_depth_msg(fill=1.0 + k))
            self._restamp_non_depth(node)
            node._on_tick(source="timer")
            node._on_tick(source="timer")
            info = MagicMock()
            node.get_logger().info = info
            node._last_cadence_log_t = 0.0
            node._maybe_log_cadence()
            line = info.call_args[0][0]
            self.assertEqual(node._counts["inferences"], 2)
            self.assertIn("depth rx=3 unconsumed=2", line)
        finally:
            node.destroy_node()

    def test_camera_free_variant_ignores_the_semantics(self) -> None:
        node = _ready_depth_node(
            policy_variant="NOCAM_SUBGOAL", cadence_log_period_s=0.001
        )
        try:
            for _ in range(3):
                self._restamp_non_depth(node)
                node._on_tick(source="timer")
            self.assertEqual(node._counts["inferences"], 3)
            self.assertEqual(node._counts["infer_fresh"], 0)
            self.assertEqual(node._counts["infer_reuse"], 0)
            info = MagicMock()
            node.get_logger().info = info
            node._last_cadence_log_t = 0.0
            node._maybe_log_cadence()
            self.assertIn("inferences=3 |", info.call_args[0][0])
        finally:
            node.destroy_node()


class TestCadenceCounters(unittest.TestCase):
    def test_tick_source_is_counted_separately(self) -> None:
        node = _ready_depth_node()
        try:
            node._on_tick(source="timer")
            node._on_tick(source="depth")
            node._on_tick()  # default is the timer
            self.assertEqual(node._counts["ticks_timer"], 2)
            self.assertEqual(node._counts["ticks_depth"], 1)
        finally:
            node.destroy_node()

    def test_watchdog_skip_is_counted_by_source(self) -> None:
        node = _node(policy_variant="DEPTH_SUBGOAL")
        try:
            node._on_tick()   # nothing cached: every source stale
            self.assertEqual(node._counts["skip_watchdog"], 1)
            self.assertGreater(len(node._stale_counts), 0)
        finally:
            node.destroy_node()

    def test_repeat_depth_content_is_counted(self) -> None:
        """A publisher that stamps faster than it renders satisfies the
        seq-keyed gate with duplicate pixels.

        Drives the real obs-assembly path: the count is taken on the
        downsampled block, not on the raw message.
        """
        node = _real_assembly_depth_node()
        try:
            for _ in range(3):
                node._on_depth(_full_depth_msg(fill=2.0))   # identical content
                node._on_tick(source="depth")
            self.assertEqual(node._counts["inferences"], 3)
            self.assertEqual(node._counts["depth_repeat_content"], 2)
        finally:
            node.destroy_node()

    def test_distinct_depth_content_is_not_counted_as_repeat(self) -> None:
        node = _real_assembly_depth_node()
        try:
            for k in range(3):
                node._on_depth(_full_depth_msg(fill=2.0 + k))
                node._on_tick(source="depth")
            self.assertEqual(node._counts["inferences"], 3)
            self.assertEqual(node._counts["depth_repeat_content"], 0)
        finally:
            node.destroy_node()

    def test_missed_timer_deadlines_are_counted(self) -> None:
        node = _node(policy_variant="DEPTH_SUBGOAL")
        try:
            node._last_timer_fire_sim = 0.0
            node.get_clock = MagicMock(  # type: ignore[method-assign]
                return_value=SimpleNamespace(
                    now=lambda: SimpleNamespace(nanoseconds=int(3 * (1 / 30) * 1e9))
                )
            )
            node._on_tick(source="timer")
            # Three periods in one fire -> two ticks lost; rcl re-anchors
            # forward rather than catching up.
            self.assertEqual(node._counts["timer_deadline_missed"], 2)
        finally:
            node.destroy_node()

    def test_consecutive_fires_miss_no_deadline(self) -> None:
        node = _node(policy_variant="DEPTH_SUBGOAL")
        try:
            node._last_timer_fire_sim = 0.0
            node.get_clock = MagicMock(  # type: ignore[method-assign]
                return_value=SimpleNamespace(
                    now=lambda: SimpleNamespace(nanoseconds=int((1 / 30) * 1e9))
                )
            )
            node._on_tick(source="timer")
            self.assertEqual(node._counts["timer_deadline_missed"], 0)
        finally:
            node.destroy_node()

    def test_periodic_log_reports_every_cause(self) -> None:
        node = _ready_depth_node(cadence_log_period_s=0.001)
        try:
            node._on_depth(_depth_msg(fill=1.0))
            node._on_tick(source="depth")
            info = MagicMock()
            node.get_logger().info = info
            node._last_cadence_log_t = 0.0
            node._maybe_log_cadence()
            line = info.call_args[0][0]
            for token in (
                "cadence:", "Hz sim", "ticks timer=", "depth=", "inferences=",
                "skips watchdog=", "gate=", "obs_none=", "no_policy=",
                "action_shape=", "goal_ended=", "depth rx=", "unconsumed=",
                "repeat_content=", "timer_deadline_missed=", "stale_sources[",
            ):
                self.assertIn(token, line)
        finally:
            node.destroy_node()

    def test_zero_period_disables_the_cadence_log(self) -> None:
        node = _ready_depth_node(cadence_log_period_s=0.0)
        try:
            info = MagicMock()
            node.get_logger().info = info
            node._last_cadence_log_t = 0.0
            node._maybe_log_cadence()
            info.assert_not_called()
        finally:
            node.destroy_node()


class TestCadenceWindow(unittest.TestCase):
    """The cadence line's rate describes that line's own window, credited per
    tick: a tick that sees an active goal adds the sim time since the previous
    tick to the window's mission time and its outcome to the window's
    in-mission counts; an idle tick adds neither. Between missions the node
    holds at the watchdog by design, so a session of several missions must not
    latch a CADENCE SHORTFALL, while a mission held at the watchdog is mission
    time like any other. The counters on the line stay totals since start."""

    # The patterns an external reader of the line parses it with, copied
    # verbatim: a timing analysis that differences consecutive lines' totals.
    READER_CADENCE = re.compile(
        r"\[(\d+\.\d+)\].*cadence: .*inferences=(\d+)"
        r"(?: \(fresh=(\d+) reuse=(\d+)\))? \| skips watchdog=(\d+)"
        r".*?timer_deadline_missed=(\d+).*?stale_sources\[([^\]]*)\]"
        r".*?majority_invalid_cells=(\S+)"
    )
    READER_DEPTH_AGE = re.compile(r"depth_age ([^|]*)\|")
    # A console prefix as rclpy prints it, which the reader's pattern expects.
    PREFIX = "[INFO] [1765650000.123456789] [strafer_inference]: "
    # Format-free, so it reads main's line too: a test that fails there fails
    # on its own assertion, not on parsing.
    HEAD = re.compile(r"^cadence: (\S+) Hz sim \(target (\S+)\)")
    MISSION = re.compile(r" over (\S+) s sim in missions since the last line \| ")

    def setUp(self) -> None:
        self.t = 0.0
        self.period = _default_infer_period()
        self._make("NOCAM_SUBGOAL")

    def _make(self, variant: str, **overrides) -> InferenceNode:
        """A ready node on a mocked clock that starts clean: no mission, about
        1 s idle, then a line, so each test's windows start at a line."""
        node = _ready_depth_node(
            policy_variant=variant, cadence_log_period_s=3600.0, **overrides
        )
        self.addCleanup(node.destroy_node)
        node.get_clock = MagicMock(  # type: ignore[method-assign]
            return_value=SimpleNamespace(
                now=lambda: SimpleNamespace(nanoseconds=int(round(self.t * 1e9)))
            )
        )
        self.info, self.warning = MagicMock(), MagicMock()
        logger = node.get_logger()
        logger.info = self.info
        logger.warning = self.warning
        self.node = node
        self._end_mission()
        self._ticks(30)
        self._line()
        return node

    def _ticks(
        self,
        n: int,
        *,
        infer_every: int = 1,
        hold: Optional[str] = None,
        depth_every: Optional[int] = None,
        periods: int = 1,
    ) -> None:
        """*n* timer ticks, *periods* periods apart.

        *infer_every* > 1: only every such tick has an observation; the others
        skip as obs_none. *hold*: "subgoal" or "depth" is stale, so a mission
        tick holds at the watchdog. *depth_every*: a depth frame arrives before
        every such tick; once a frame has arrived, its receipt is kept fresh
        for the watchdog unless depth is held.
        """
        node = self.node
        assemble = node._assemble_observation_or_none
        for k in range(n):
            self.t += self.period * periods
            TestDepthTickSemantics._restamp_non_depth(node)
            if depth_every and k % depth_every == 0:
                node._on_depth(_depth_msg(fill=1.0))
            if hold == "depth":
                node._last_depth_rx_t = time.monotonic() - 1e3
            elif node._last_depth_rx_t is not None:
                node._last_depth_rx_t = time.monotonic()
            if hold == "subgoal":
                node._last_subgoal_rx_t = time.monotonic() - 1e3
            node._assemble_observation_or_none = (  # type: ignore[method-assign]
                assemble if k % infer_every == 0 else (lambda: None)
            )
            node._on_tick(source="timer")
        node._assemble_observation_or_none = assemble  # type: ignore[method-assign]

    def _end_mission(self) -> None:
        # As the execute callback's exit does it: the goal count drops and
        # the stop epoch advances.
        with self.node._goal_count_lock:
            self.node._active_goal_count -= 1
            self.node._stop_epoch += 1

    def _start_mission(self) -> None:
        with self.node._goal_count_lock:
            self.node._active_goal_count += 1

    def _line(self) -> tuple[str, list[str]]:
        """Log one cadence line now; return it and the shortfall warnings."""
        self.info.reset_mock()
        self.warning.reset_mock()
        self.node._last_cadence_log_t = float("-inf")
        self.node._maybe_log_cadence()
        lines = [
            c.args[0] for c in self.info.call_args_list
            if c.args[0].startswith("cadence:")
        ]
        self.assertEqual(len(lines), 1)
        shortfalls = [
            c.args[0] for c in self.warning.call_args_list
            if "CADENCE SHORTFALL" in c.args[0]
        ]
        return lines[0], shortfalls

    def _rate(self, line: str) -> tuple[float, float]:
        """(rate, target) from the line's head."""
        m = self.HEAD.match(line)
        self.assertIsNotNone(m, line)
        return float(m.group(1)), float(m.group(2))

    def _mission_s(self, line: str) -> float:
        m = self.MISSION.search(line)
        self.assertIsNotNone(m, line)
        return float(m.group(1))

    # -- the window holds missions only ----------------------------------

    def test_two_missions_with_an_idle_gap_raise_no_shortfall(self) -> None:
        self._start_mission()
        self._ticks(150)        # mission 1, at target
        self._end_mission()
        self._ticks(300)        # idle, held at the watchdog
        self._start_mission()
        self._ticks(150)        # mission 2, at target
        line, shortfalls = self._line()

        self.assertEqual(shortfalls, [])
        rate, target = self._rate(line)
        self.assertAlmostEqual(rate, target, delta=0.01)
        # Each mission tick credits the period since the tick before it.
        self.assertAlmostEqual(self._mission_s(line), 300 * self.period, delta=0.05)
        self.assertIn("inferences=300 |", line)

    def test_a_line_in_the_idle_gap_does_not_latch_the_next(self) -> None:
        self._start_mission()
        self._ticks(150)
        line, shortfalls = self._line()
        self.assertEqual(shortfalls, [])
        rate, target = self._rate(line)
        self.assertAlmostEqual(rate, target, delta=0.01)

        self._end_mission()
        self._ticks(300)
        line, shortfalls = self._line()
        self.assertEqual(shortfalls, [])
        rate, _ = self._rate(line)
        self.assertTrue(math.isnan(rate), line)
        self.assertEqual(self._mission_s(line), 0.0)

        self._start_mission()
        self._ticks(300)
        line, shortfalls = self._line()
        self.assertEqual(shortfalls, [])
        rate, target = self._rate(line)
        self.assertAlmostEqual(rate, target, delta=0.01)
        self.assertIn("inferences=450 |", line)  # still a total since start

    def test_a_mixed_window_is_judged_on_its_mission_time(self) -> None:
        """3 s at half rate, 10 s idle, 2 s at target: 105 inferences over
        5 s of missions, attributed to the missions' own skips. The idle
        gap's fires are late, and its missed deadlines stay out too."""
        self._start_mission()
        self._ticks(90, infer_every=2)
        self._end_mission()
        self._ticks(100, periods=3)         # idle; each fire misses two deadlines
        self._start_mission()
        self._ticks(60)
        line, shortfalls = self._line()

        self.assertEqual(len(shortfalls), 1, line)
        self.assertIn(
            "gate=0 watchdog=0 obs_none=45 timer_deadline_missed=0,", shortfalls[0]
        )
        self.assertIn("timer_deadline_missed=200 |", line)  # the total
        rate, _ = self._rate(line)
        self.assertAlmostEqual(rate, 105 / (150 * self.period), delta=0.01)
        self.assertAlmostEqual(self._mission_s(line), 150 * self.period, delta=0.05)

    def test_a_short_mission_at_half_rate_in_a_long_window_raises_none(self) -> None:
        self._ticks(600)                    # 20 s idle
        self._start_mission()
        self._ticks(45, infer_every=2)      # 1.5 s at half rate
        line, shortfalls = self._line()

        self.assertEqual(shortfalls, [])
        rate, target = self._rate(line)
        self.assertLess(rate, 0.6 * target)
        self.assertAlmostEqual(self._mission_s(line), 45 * self.period, delta=0.05)

    # -- a held mission is mission time ----------------------------------

    def test_a_mission_held_at_the_watchdog_is_mission_time(self) -> None:
        self._start_mission()
        self._ticks(150, hold="subgoal")    # held throughout: no inference
        line, shortfalls = self._line()
        self.assertEqual(len(shortfalls), 1, line)
        self.assertIn("watchdog=150 ", shortfalls[0])
        rate, _ = self._rate(line)
        self.assertEqual(rate, 0.0, line)

        self._ticks(60)                     # at target, then held to the line
        self._ticks(90, hold="subgoal")
        line, shortfalls = self._line()
        self.assertEqual(len(shortfalls), 1, line)
        self.assertIn("watchdog=90 ", shortfalls[0])
        rate, _ = self._rate(line)
        self.assertAlmostEqual(rate, 60 / (150 * self.period), delta=0.01)

    def test_a_hold_across_lines_is_each_lines_mission_time(self) -> None:
        self._start_mission()
        last = self.t
        for _ in range(3):
            self._ticks(90, hold="subgoal")
            line, shortfalls = self._line()
            self.assertEqual(len(shortfalls), 1, line)
            rate, _ = self._rate(line)
            self.assertEqual(rate, 0.0, line)   # not nan while the mission runs
            self.assertAlmostEqual(self._mission_s(line), self.t - last, delta=0.05)
            last = self.t

    def test_a_shortfall_inside_a_mission_fires_on_its_own_window(self) -> None:
        self._start_mission()
        self._ticks(150)
        self._line()
        for _ in range(2):  # two windows with every other observation missing
            self._ticks(150, infer_every=2)
            line, shortfalls = self._line()
            self.assertEqual(len(shortfalls), 1, line)
            # The window's skips, not the session's.
            self.assertIn("obs_none=75 ", shortfalls[0])
            rate, target = self._rate(line)
            self.assertLess(rate, 0.6 * target)
            self.assertIn("in missions since the last line", shortfalls[0])
        self._ticks(150)
        line, shortfalls = self._line()
        self.assertEqual(shortfalls, [])
        rate, target = self._rate(line)
        self.assertAlmostEqual(rate, target, delta=0.01)
        self.assertAlmostEqual(self._mission_s(line), 150 * self.period, delta=0.05)

    def test_a_second_windows_shortfall_counts_only_its_own_holds_and_misses(
        self,
    ) -> None:
        self._ticks(60, periods=3)          # idle; each fire misses two deadlines
        self._start_mission()
        self._ticks(150)
        line, shortfalls = self._line()
        self.assertEqual(shortfalls, [])

        self._ticks(60)
        self._ticks(2, periods=3)           # two late fires in the mission
        self._ticks(88, hold="subgoal")
        line, shortfalls = self._line()
        self.assertEqual(len(shortfalls), 1, line)
        self.assertIn(
            "watchdog=88 obs_none=0 timer_deadline_missed=4,", shortfalls[0]
        )
        self.assertIn("timer_deadline_missed=124 |", line)  # the total

    # -- depth's ownership reads the window ------------------------------

    def test_under_reuse_depth_owns_only_its_windows_mission_stale_ticks(
        self,
    ) -> None:
        self._make("DEPTH_SUBGOAL")
        self.node._on_depth(_depth_msg(fill=1.0))
        self._start_mission()
        self._ticks(90)
        self._ticks(60, hold="depth")
        line, shortfalls = self._line()
        self.assertEqual(len(shortfalls), 1, line)
        self.assertIn("the depth transport", shortfalls[0])
        self.assertIn("stale_depth_ticks=60 in missions", shortfalls[0])

        # The next window: an idle depth outage, then a mission short of
        # observations with depth healthy. The outage is not the mission's.
        self._end_mission()
        self._ticks(300, hold="depth")
        self._start_mission()
        self._ticks(150, infer_every=2)
        line, shortfalls = self._line()
        self.assertEqual(len(shortfalls), 1, line)
        self.assertIn("this node", shortfalls[0])
        self.assertIn("watchdog=0 obs_none=75 ", shortfalls[0])

        # A third: held for the subgoal with depth fresh. A watchdog hold is
        # depth's only when depth is among the stale sources.
        self._ticks(150, hold="subgoal")
        line, shortfalls = self._line()
        self.assertEqual(len(shortfalls), 1, line)
        self.assertIn("this node", shortfalls[0])
        self.assertIn("watchdog=150 obs_none=0 ", shortfalls[0])

    def test_when_gated_depth_owns_on_the_whole_windows_arrivals(self) -> None:
        self._make("DEPTH_SUBGOAL", depth_tick_semantics="gated")
        self._start_mission()
        self._ticks(300, depth_every=1)     # a frame before every tick
        line, shortfalls = self._line()
        self.assertEqual(shortfalls, [])
        rate, target = self._rate(line)
        self.assertAlmostEqual(rate, target, delta=0.01)

        # 20 s at half the frame rate, 5 s of it in a mission.
        self._end_mission()
        self._ticks(450, depth_every=2)
        self._start_mission()
        self._ticks(150, depth_every=2)
        line, shortfalls = self._line()
        self.assertEqual(len(shortfalls), 1, line)
        self.assertIn("the depth transport: 300 of ~600 published frames", shortfalls[0])

    # -- the window's opening, and the line's readers ---------------------

    def test_the_first_window_opens_only_on_a_clock(self) -> None:
        node = _ready_depth_node(
            policy_variant="NOCAM_SUBGOAL", cadence_log_period_s=3600.0
        )
        self.addCleanup(node.destroy_node)
        clock = {"t": 0.0}
        node.get_clock = MagicMock(  # type: ignore[method-assign]
            return_value=SimpleNamespace(
                now=lambda: SimpleNamespace(nanoseconds=int(round(clock["t"] * 1e9)))
            )
        )
        TestDepthTickSemantics._restamp_non_depth(node)
        node._on_tick(source="timer")       # before /clock: sim time 0
        self.assertIsNone(node._cadence_line_t_sim)
        self.assertIsNone(node._cadence_prev_tick_sim)
        self.assertEqual(node._cadence_window_mission_s, 0.0)
        clock["t"] = 5.0
        node._on_tick(source="timer")
        self.assertEqual(node._cadence_line_t_sim, 5.0)

    def test_a_tick_that_credits_no_time_adds_no_outcome(self) -> None:
        """A mission active from the node's first tick. The tick before
        /clock and the first tick with a clock credit no time, so their
        inferences stay out of the window: 150 of the 152 over 150 periods
        read the target, not 30.40 Hz. A fire before /clock is not the
        deadline count's previous fire."""
        node = _ready_depth_node(
            policy_variant="NOCAM_SUBGOAL", cadence_log_period_s=3600.0
        )
        self.addCleanup(node.destroy_node)
        node.get_clock = MagicMock(  # type: ignore[method-assign]
            return_value=SimpleNamespace(
                now=lambda: SimpleNamespace(nanoseconds=int(round(self.t * 1e9)))
            )
        )
        self.info, self.warning = MagicMock(), MagicMock()
        node.get_logger().info = self.info
        node.get_logger().warning = self.warning
        self.node = node
        self.t = 0.0
        TestDepthTickSemantics._restamp_non_depth(node)
        node._on_tick(source="timer")       # before /clock, in a mission
        self.t = 5.0
        self._ticks(151)                    # the first is the first with a clock
        line, shortfalls = self._line()

        self.assertEqual(shortfalls, [])
        rate, target = self._rate(line)
        self.assertAlmostEqual(rate, target, delta=0.005)
        self.assertAlmostEqual(self._mission_s(line), 150 * self.period, delta=0.05)
        self.assertIn("inferences=152 |", line)  # the total: both uncredited ticks inferred
        self.assertIn("timer_deadline_missed=0 |", line)

    def test_every_line_kind_still_parses_as_totals_since_start(self) -> None:
        """Mission lines, an idle window's line (nan) and a held mission's
        line (0.00) all match the reader's patterns. The reader's depth_age
        capture is the bytes the summary prints: the "latest" label sits
        outside it."""
        self._make("DEPTH_SUBGOAL")
        node = self.node
        node._on_depth(_depth_msg(fill=1.0))
        self._start_mission()
        parsed, heads, lines = [], [], []
        for kind, n in (("mission", 3), ("mission", 2), ("idle", 30), ("held", 30)):
            if kind == "idle":
                self._end_mission()
            elif kind == "held":
                self._start_mission()
            self._ticks(n, hold="subgoal" if kind == "held" else None)
            line, _ = self._line()
            m = self.READER_CADENCE.search(self.PREFIX + line)
            self.assertIsNotNone(m, line)
            d = self.READER_DEPTH_AGE.search(line)
            self.assertIsNotNone(d, line)
            self.assertEqual(d.group(1), node._depth_age_summary() + " ")
            parsed.append(m.groups())
            heads.append(self._rate(line)[0])
            lines.append(line)
        # inferences, fresh, reuse, skips watchdog: totals, not windows.
        self.assertEqual(parsed[0][1:5], ("3", "1", "2", "30"))
        self.assertEqual(parsed[1][1:5], ("5", "1", "4", "30"))
        self.assertEqual(parsed[2][4], "60")
        self.assertEqual(parsed[3][4], "90")
        self.assertEqual(parsed[3][5], "0")      # timer_deadline_missed
        self.assertEqual(parsed[3][6], "depth=30 goal=60 subgoal=30")
        self.assertTrue(math.isnan(heads[2]))
        self.assertEqual(heads[3], 0.0)
        for line in lines:
            self.assertIn("| latest depth_age ", line)


class TestDepthReliabilityLever(unittest.TestCase):
    """The depth subscription's reliability is a named lever, settable by
    parameter or by the per-lane STRAFER_DEPTH_RELIABILITY env override."""

    def setUp(self) -> None:
        os.environ.pop("STRAFER_DEPTH_RELIABILITY", None)

    def test_default_is_best_effort(self) -> None:
        node = _node(policy_variant="DEPTH_SUBGOAL")
        try:
            self.assertEqual(
                node.get_parameter("depth_reliability").value, "best_effort"
            )
            profile = node._depth_sub.qos_profile
            self.assertEqual(profile.reliability, ReliabilityPolicy.BEST_EFFORT)
            self.assertEqual(profile.depth, 1)
        finally:
            node.destroy_node()

    def test_reliable_is_selectable(self) -> None:
        node = _node(policy_variant="DEPTH_SUBGOAL", depth_reliability="reliable")
        try:
            self.assertEqual(
                node._depth_sub.qos_profile.reliability,
                ReliabilityPolicy.RELIABLE,
            )
        finally:
            node.destroy_node()

    def test_unknown_reliability_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="depth_reliability"):
            _node(policy_variant="DEPTH_SUBGOAL", depth_reliability="maybe")

    def test_env_override_wins_over_the_param(self) -> None:
        os.environ["STRAFER_DEPTH_RELIABILITY"] = "reliable"
        try:
            node = _node(
                policy_variant="DEPTH_SUBGOAL", depth_reliability="best_effort"
            )
        finally:
            del os.environ["STRAFER_DEPTH_RELIABILITY"]
        try:
            self.assertEqual(
                node._depth_sub.qos_profile.reliability,
                ReliabilityPolicy.RELIABLE,
            )
        finally:
            node.destroy_node()

    def test_unset_env_keeps_the_param_value(self) -> None:
        node = _node(policy_variant="DEPTH_SUBGOAL", depth_reliability="reliable")
        try:
            self.assertEqual(
                node._depth_sub.qos_profile.reliability,
                ReliabilityPolicy.RELIABLE,
            )
        finally:
            node.destroy_node()

    def test_unknown_env_override_is_rejected(self) -> None:
        os.environ["STRAFER_DEPTH_RELIABILITY"] = "sometimes"
        try:
            with pytest.raises(ValueError, match="depth_reliability"):
                _node(policy_variant="DEPTH_SUBGOAL")
        finally:
            del os.environ["STRAFER_DEPTH_RELIABILITY"]


class TestDepthAgeInstrument(unittest.TestCase):
    """Consumed-frame age — publisher stamp to inference — is what says whether
    a recovered arrival rate was paid for in staleness."""

    @staticmethod
    def _at_sim(node: InferenceNode, t_s: float) -> None:
        node.get_clock = MagicMock(  # type: ignore[method-assign]
            return_value=SimpleNamespace(
                now=lambda: SimpleNamespace(nanoseconds=int(t_s * 1e9))
            )
        )

    @staticmethod
    def _stamped(fill: float, stamp_s: float) -> Image:
        msg = _depth_msg(fill=fill)
        msg.header.stamp.sec = int(stamp_s)
        msg.header.stamp.nanosec = int(round((stamp_s % 1.0) * 1e9))
        return msg

    def test_age_spans_publisher_stamp_to_inference(self) -> None:
        node = _ready_depth_node()
        try:
            self._at_sim(node, 1.25)
            node._on_depth(self._stamped(1.0, stamp_s=1.0))
            node._on_tick(source="depth")
            self.assertEqual(node._counts["inferences"], 1)
            self.assertEqual(len(node._depth_age_s), 1)
            self.assertAlmostEqual(node._depth_age_s[0], 0.25, places=6)
        finally:
            node.destroy_node()

    def test_gate_skipped_tick_records_no_age(self) -> None:
        """Only a frame the policy actually consumed has an age at inference."""
        node = _ready_depth_node(depth_tick_semantics="gated")
        try:
            self._at_sim(node, 1.25)
            node._on_depth(self._stamped(1.0, stamp_s=1.0))
            node._on_tick(source="depth")
            node._on_tick(source="timer")   # no fresher frame: the gate skips
            self.assertEqual(node._counts["skip_gate"], 1)
            self.assertEqual(len(node._depth_age_s), 1)
        finally:
            node.destroy_node()

    def test_unstamped_publisher_reports_no_age(self) -> None:
        node = _ready_depth_node()
        try:
            self._at_sim(node, 1.25)
            node._on_depth(_depth_msg(fill=1.0))   # stamp left at zero
            node._on_tick(source="depth")
            self.assertEqual(node._counts["inferences"], 1)
            self.assertEqual(len(node._depth_age_s), 0)
            self.assertEqual(node._depth_age_summary(), "n/a")
        finally:
            node.destroy_node()

    def test_summary_reports_the_spread(self) -> None:
        node = _ready_depth_node()
        try:
            for k in range(4):
                self._at_sim(node, 10.0 + k)
                node._on_depth(self._stamped(float(k), stamp_s=10.0 + k - 0.1))
                node._on_tick(source="depth")
            summary = node._depth_age_summary()
            for token in ("p50=", "p95=", "max=", "s sim", "n=4"):
                self.assertIn(token, summary)
        finally:
            node.destroy_node()

    def test_window_is_bounded(self) -> None:
        node = _ready_depth_node()
        try:
            self.assertEqual(node._depth_age_s.maxlen, _DEPTH_AGE_WINDOW)
        finally:
            node.destroy_node()

    def test_age_appears_in_the_cadence_line(self) -> None:
        node = _ready_depth_node(cadence_log_period_s=0.001)
        try:
            self._at_sim(node, 1.25)
            node._on_depth(self._stamped(1.0, stamp_s=1.0))
            node._on_tick(source="depth")
            info = MagicMock()
            node.get_logger().info = info
            node._last_cadence_log_t = 0.0
            node._maybe_log_cadence()
            self.assertIn("depth_age p50=", info.call_args[0][0])
        finally:
            node.destroy_node()


# =============================================================================
# Z16 (16UC1) decode: the real D555's encoding, with its validity mask
# =============================================================================


def _z16_msg(raw_mm: np.ndarray, encoding: str = "16UC1") -> Image:
    msg = Image()
    msg.encoding = encoding
    msg.height, msg.width = raw_mm.shape
    msg.step = raw_mm.shape[1] * 2
    msg.is_bigendian = 0
    msg.data = _image_data(raw_mm.astype("<u2"))
    return msg


def _z16_test_frame() -> np.ndarray:
    """2.5 m everywhere, with four pinned blocks along policy row 0:
    (0,0) all invalid, (0,1) majority invalid, (0,2) a genuine 0.3 m return,
    (0,3) exactly half invalid next to 2.0 m."""
    raw = np.full((PERCEPTION_HEIGHT, PERCEPTION_WIDTH), 2500, dtype=np.uint16)
    blocks = (
        [0] * 64,
        [0] * 40 + [1500] * 24,
        [300] * 64,
        [0] * 32 + [2000] * 32,
    )
    for col, values in enumerate(blocks):
        raw[0:8, col * 8:(col + 1) * 8] = np.array(
            values, dtype=np.uint16
        ).reshape(8, 8)
    return raw


class TestZ16Decode(unittest.TestCase):
    """The node decodes the RealSense driver's 16UC1 alongside the Isaac
    bridge's 32FC1, and carries Z16's validity mask into the reduction."""

    def _captured_downsample(self, node: InferenceNode, ticks: int):
        """Run ``ticks`` timer ticks; return each downsample call's
        ``(valid_mask, output)``."""
        from unittest.mock import patch

        from strafer_inference import inference_node as mod

        real = mod.downsample_depth
        calls: list = []

        def spy(depth, **kwargs):
            out = real(depth, **kwargs)
            calls.append((kwargs.get("valid_mask"), out))
            return out

        with patch.object(mod, "downsample_depth", side_effect=spy):
            for _ in range(ticks):
                node._on_tick(source="timer")
        return calls

    def test_16uc1_frame_is_decoded_not_dropped(self) -> None:
        node = _node(policy_variant="DEPTH_SUBGOAL")
        try:
            node._on_depth(_z16_msg(np.full((PERCEPTION_HEIGHT, PERCEPTION_WIDTH), 1000, dtype=np.uint16)))
            self.assertEqual(node._counts["depth_bad_encoding"], 0)
            self.assertEqual(node._counts["depth_bad_shape"], 0)
            self.assertEqual(node._counts["depth_rx"], 1)
            self.assertEqual(node._counts["depth_z16_rx"], 1)
            np.testing.assert_allclose(node._last_depth_meters, 1.0, rtol=1e-6)
            self.assertTrue(node._last_depth_valid.all())
        finally:
            node.destroy_node()

    def test_mono16_is_decoded_too(self) -> None:
        node = _node(policy_variant="DEPTH_SUBGOAL")
        try:
            node._on_depth(
                _z16_msg(np.zeros((PERCEPTION_HEIGHT, PERCEPTION_WIDTH), dtype=np.uint16), encoding="mono16")
            )
            self.assertEqual(node._counts["depth_bad_encoding"], 0)
            self.assertEqual(node._counts["depth_z16_rx"], 1)
            self.assertFalse(node._last_depth_valid.any())
        finally:
            node.destroy_node()

    def test_unknown_encoding_still_counts_bad_encoding(self) -> None:
        node = _node(policy_variant="DEPTH_SUBGOAL")
        try:
            for encoding in ("rgb8", "8UC1", "32FC3"):
                bad = _depth_msg()
                bad.encoding = encoding
                node._on_depth(bad)
            self.assertEqual(node._counts["depth_bad_encoding"], 3)
            self.assertEqual(node._counts["depth_rx"], 0)
            self.assertIsNone(node._last_depth_meters)
        finally:
            node.destroy_node()

    def test_truncated_16uc1_counts_bad_shape(self) -> None:
        node = _node(policy_variant="DEPTH_SUBGOAL")
        try:
            msg = _z16_msg(np.full((PERCEPTION_HEIGHT, PERCEPTION_WIDTH), 1000, dtype=np.uint16))
            msg.data = bytes(msg.data)[:-2]
            node._on_depth(msg)
            self.assertEqual(node._counts["depth_bad_shape"], 1)
            self.assertEqual(node._counts["depth_bad_encoding"], 0)
            self.assertEqual(node._counts["depth_rx"], 0)
        finally:
            node.destroy_node()

    def test_off_resolution_16uc1_is_dropped_as_bad_shape(self) -> None:
        """A well-formed Z16 frame at the driver's fallback profile decodes
        cleanly but has no policy cells: it is dropped at the gate, and the
        tick keeps running on the last full-resolution frame."""
        node = _real_assembly_depth_node()
        try:
            node._on_depth(_z16_msg(_z16_test_frame()))
            for h, w in ((480, 848), (720, 1280)):
                node._on_depth(
                    _z16_msg(np.full((h, w), 1000, dtype=np.uint16))
                )
            self.assertEqual(node._counts["depth_bad_shape"], 2)
            self.assertEqual(node._counts["depth_bad_encoding"], 0)
            self.assertEqual(node._counts["depth_rx"], 1)
            self.assertEqual(node._counts["depth_z16_rx"], 1)
            self.assertEqual(
                node._last_depth_meters.shape,
                (PERCEPTION_HEIGHT, PERCEPTION_WIDTH),
            )
            node._on_tick(source="timer")
            self.assertEqual(node._counts["inferences"], 1)
        finally:
            node.destroy_node()

    def test_off_resolution_frame_alone_never_reaches_the_tick(self) -> None:
        node = _real_assembly_depth_node()
        try:
            node._on_depth(_z16_msg(np.full((480, 848), 1000, dtype=np.uint16)))
            node._on_depth(_depth_msg(480, 848, fill=1.0))
            self.assertEqual(node._counts["depth_bad_shape"], 2)
            self.assertEqual(node._counts["depth_rx"], 0)
            self.assertIsNone(node._last_depth_meters)
            node._on_tick(source="timer")
            self.assertEqual(node._counts["inferences"], 0)
        finally:
            node.destroy_node()

    def test_32fc1_carries_no_mask(self) -> None:
        node = _node(policy_variant="DEPTH_SUBGOAL")
        try:
            node._on_depth(_depth_msg(fill=1.0))
            self.assertIsNone(node._last_depth_valid)
            self.assertEqual(node._counts["depth_z16_rx"], 0)
        finally:
            node.destroy_node()

    def test_16uc1_frame_downsamples_to_the_training_convention(self) -> None:
        """Real obs assembly on a full-resolution Z16 frame: invalid reads
        6.0 m (never the 0.2 m fill), a genuine 0.3 m return keeps the fill,
        an exactly-half block takes numpy's even median, valid is metres."""
        from strafer_shared.constants import (
            DEPTH_HEIGHT, DEPTH_MAX, DEPTH_NEARFIELD_FILL, DEPTH_WIDTH,
        )

        node = _real_assembly_depth_node()
        try:
            node._on_depth(_z16_msg(_z16_test_frame()))
            calls = self._captured_downsample(node, ticks=1)
            self.assertEqual(node._counts["inferences"], 1)
            self.assertEqual(node._counts["depth_bad_encoding"], 0)
            self.assertEqual(len(calls), 1)
            mask, out = calls[0]
            self.assertIsNotNone(mask)
            out = out.reshape(DEPTH_HEIGHT, DEPTH_WIDTH)
            self.assertEqual(out[0, 0], np.float32(DEPTH_MAX))
            self.assertEqual(out[0, 1], np.float32(DEPTH_MAX))
            self.assertEqual(out[0, 2], np.float32(DEPTH_NEARFIELD_FILL))
            self.assertAlmostEqual(
                float(out[0, 3]), (2.0 + DEPTH_MAX) / 2.0, places=5
            )
            np.testing.assert_allclose(out[1:], 2.5, atol=1e-6)
            np.testing.assert_allclose(out[0, 4:], 2.5, atol=1e-6)
            self.assertEqual(node._counts["depth_z16_cells"], 3600)
            self.assertEqual(
                node._counts["depth_z16_cells_majority_invalid"], 2
            )
        finally:
            node.destroy_node()

    def test_the_mask_travels_with_a_reused_frame(self) -> None:
        """Under timer_reuse a later tick consumes the cached frame again; it
        must see that frame's own mask, or its invalid blocks turn into the
        nearfield fill on every reuse."""
        from strafer_shared.constants import DEPTH_MAX

        node = _real_assembly_depth_node()
        try:
            node._on_depth(_z16_msg(_z16_test_frame()))
            calls = self._captured_downsample(node, ticks=3)
            self.assertEqual(node._counts["infer_reuse"], 2)
            self.assertEqual(len(calls), 3)
            for mask, out in calls:
                self.assertIsNotNone(mask)
                self.assertIs(mask, calls[0][0])
                self.assertEqual(out[0], np.float32(DEPTH_MAX))
        finally:
            node.destroy_node()

    def test_32fc1_frame_after_z16_drops_the_mask(self) -> None:
        node = _node(policy_variant="DEPTH_SUBGOAL")
        try:
            node._on_depth(_z16_msg(np.zeros((PERCEPTION_HEIGHT, PERCEPTION_WIDTH), dtype=np.uint16)))
            node._on_depth(_depth_msg(fill=1.0))
            self.assertIsNone(node._last_depth_valid)
        finally:
            node.destroy_node()

    def test_cadence_line_appends_the_z16_counters_last(self) -> None:
        node = _ready_depth_node(cadence_log_period_s=0.001)
        try:
            # No tick: a tick logs the line itself at this period and would
            # consume the window before the assertion reads it. The first call
            # only opens the line's window, as a first tick would.
            node._maybe_log_cadence()
            node._on_depth(_z16_msg(_z16_test_frame()))
            info = MagicMock()
            node.get_logger().info = info
            node._last_cadence_log_t = 0.0
            node._maybe_log_cadence()
            line = info.call_args[0][0]
            self.assertIn("stale_sources[", line)
            self.assertTrue(
                line.endswith(
                    "| z16 frames=1 majority_invalid_cells=0.1% over 1 frames "
                    "since the last line"
                ),
                line,
            )
            # The share is per window: nothing new since, so n/a.
            node._last_cadence_log_t = 0.0
            node._maybe_log_cadence()
            self.assertTrue(
                info.call_args[0][0].endswith(
                    "| z16 frames=1 majority_invalid_cells=n/a"
                )
            )
        finally:
            node.destroy_node()

    def test_cadence_line_on_the_sim_lane_reads_no_z16(self) -> None:
        node = _ready_depth_node(cadence_log_period_s=0.001)
        try:
            node._on_depth(_depth_msg(fill=1.0))
            node._on_tick(source="timer")
            info = MagicMock()
            node.get_logger().info = info
            node._last_cadence_log_t = 0.0
            node._maybe_log_cadence()
            self.assertTrue(
                info.call_args[0][0].endswith(
                    "| z16 frames=0 majority_invalid_cells=n/a"
                )
            )
        finally:
            node.destroy_node()


class TestCadenceShortfallAcrossRtf(unittest.TestCase):
    """REPRO (local branch, not a fix): is a sustained, real cadence shortfall
    judged at every real-time factor?

    The line is gated on wall time (``time.monotonic()`` against
    ``cadence_log_period_s``, 10 s as shipped), but its window is credited in
    sim time and judged only at ``mission_s >= 2.0`` s sim. At an RTF r a 10 s
    wall line holds ceil(300 r) / 30 s of sim (timer ticks every 1/30 s sim),
    so at r <= 59/300 no line can be judged. Unlike TestCadenceWindow, which
    forces each line, this drives the real gate: one patched wall clock moves
    the line gate, the watchdog and the receipts together; the sim clock moves
    one period per tick, the wall clock period / r. Each RTF runs the same
    41 s of sim time of one sustained mission that infers on every other tick
    (15 Hz sim against 30 Hz): a 50 % shortfall in every window, and 41 s is
    far above the 2.0 s floor, so a correct node judges it at least once at
    every RTF, however it spaces its lines.

    "Judged" means the condition at the SHORTFALL check passed and the warning
    was called; the logger is replaced here, so rclpy's 30 s wall-time
    throttle on that warning is not exercised.
    """

    LINE_PERIOD_S = 10.0     # cadence_log_period_s as shipped (inference.yaml)
    SIM_S = 41.0             # the same sim span at every RTF
    MISSION = re.compile(r" over (\S+) s sim in missions since the last line \| ")
    HEAD = re.compile(r"^cadence: (\S+) Hz sim \(target (\S+)\)")

    def _run(self, rtf: float) -> list[dict]:
        from unittest.mock import patch

        self.t, self.wall = 0.0, 1000.0
        period = _default_infer_period()
        with patch.object(time, "monotonic", lambda: self.wall):
            node = _ready_depth_node(
                policy_variant="NOCAM_SUBGOAL",
                cadence_log_period_s=self.LINE_PERIOD_S,
            )
            try:
                node.get_clock = MagicMock(  # type: ignore[method-assign]
                    return_value=SimpleNamespace(
                        now=lambda: SimpleNamespace(
                            nanoseconds=int(round(self.t * 1e9))
                        )
                    )
                )
                events: list[tuple[str, str]] = []
                logger = node.get_logger()
                logger.info = lambda m, **k: events.append(("info", m))
                logger.warning = lambda m, **k: events.append(("warning", m))
                assemble = node._assemble_observation_or_none
                lines: list[dict] = []
                k = 0
                while self.t < self.SIM_S:
                    self.t += period
                    self.wall += period / rtf
                    TestDepthTickSemantics._restamp_non_depth(node)
                    node._assemble_observation_or_none = (  # type: ignore[method-assign]
                        assemble if k % 2 == 0 else (lambda: None)
                    )
                    # A line fires at the head of a tick, before the tick's own
                    # credit, so this is the exact window total it judges (the
                    # line prints it to one decimal).
                    window_mission_s = node._cadence_window_mission_s
                    n = len(events)
                    node._on_tick(source="timer")
                    for kind, msg in events[n:]:
                        if kind == "info" and msg.startswith("cadence:"):
                            rate, target = map(float, self.HEAD.match(msg).groups())
                            lines.append({
                                "rate": rate, "target": target, "judged": False,
                                "mission_s": window_mission_s,
                                "printed_mission_s": float(
                                    self.MISSION.search(msg).group(1)
                                ),
                            })
                        elif kind == "warning" and "CADENCE SHORTFALL" in msg:
                            lines[-1]["judged"] = True
                    k += 1
                node._assemble_observation_or_none = assemble  # type: ignore[method-assign]
            finally:
                node.destroy_node()
        return lines

    def test_a_sustained_shortfall_is_judged_at_every_rtf(self) -> None:
        table = {rtf: self._run(rtf) for rtf in (0.1, 0.2, 0.5, 1.0)}

        def fmt(l: dict) -> str:
            near_floor = abs(l["mission_s"] - 2.0) < 1e-6
            v = repr(l["mission_s"]) if near_floor else f"{l['mission_s']:.4f}"
            return v + ("*" if l["judged"] else "")

        report = "\n".join(
            f"RTF {rtf}: {sum(l['judged'] for l in lines)} of {len(lines)} "
            f"lines judged over {self.SIM_S:.0f} s sim "
            f"(~{self.SIM_S / rtf:.0f} s wall); window mission_s per line "
            "(* = judged): " + ", ".join(fmt(l) for l in lines)
            for rtf, lines in table.items()
        )
        # The shortfall is real in every window that holds mission time ...
        real = all(
            l["rate"] < 0.9 * l["target"]
            for lines in table.values() for l in lines if l["mission_s"] > 0.0
        )
        self.assertTrue(real, report)
        # ... and 41 s of it must be judged at least once, at every RTF.
        self.assertEqual(
            {rtf: any(l["judged"] for l in lines) for rtf, lines in table.items()},
            {rtf: True for rtf in table},
            "a sustained real shortfall went unjudged:\n" + report,
        )
