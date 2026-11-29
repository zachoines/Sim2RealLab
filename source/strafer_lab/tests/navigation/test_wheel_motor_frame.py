# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""The wheel observations in the motor frame: training reads a drive as the robot does.

The robot commands ``KINEMATIC_MATRIX @ twist`` with no sign correction and reports its wheel speeds the same way,
positive forward on every wheel; its odom is their inverse kinematics. Training drives the USD's joints through
``WHEEL_AXIS_SIGNS``, because the left drive axes point -Y. For one policy action, the two stacks must give the
policy the same encoder field and body velocity:
- **training:** the action term's targets, held by a stand-in robot as its joint rates (perfect tracking), through
  the encoder and body-velocity terms and their policy-group scales;
- **the robot:** the node's action interpretation, the driver's kinematics and odom, then the node's own
  ``obs_pipeline`` and ``assemble_observation``.

No Kit / GPU. Run with the pure-Python lab tests.
"""

from __future__ import annotations

import importlib.util
import math
import re
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from strafer_shared.constants import MAX_WHEEL_ANGULAR_VEL, POLICY_PERIOD_S, WHEEL_AXIS_SIGNS, WHEEL_JOINT_NAMES
from strafer_shared.mecanum_kinematics import (
    encoder_ticks_to_body_velocity,
    twist_to_wheel_velocities,
    wheel_vels_to_ticks_per_sec,
)
from strafer_shared.policy_interface import PolicyVariant, assemble_observation, interpret_action

ENC, BODY = "wheel_encoder_velocities", "body_velocity_xy"
ACTIONS = {
    "forward": (0.4, 0.0, 0.0),
    "strafe left": (0.0, 0.4, 0.0),
    "turn in place, counter-clockwise": (0.0, 0.0, 0.4),
    "forward, left and turning": (0.2, 0.1, -0.15),
}
_REPO = Path(__file__).resolve().parents[4]


def _obs_pipeline():
    """The node's own module, loaded from its file: it imports only numpy and strafer_shared."""
    path = _REPO / "source/strafer_ros/strafer_inference/strafer_inference/obs_pipeline.py"
    spec = importlib.util.spec_from_file_location("_node_obs_pipeline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _composed(name="StraferNavCfg_RLDepthSubgoal_Real"):
    from strafer_lab.tasks.navigation import composed_env_cfg as composed

    return getattr(composed, name)()


class _Asset:
    def find_joints(self, names, preserve_order=False):
        return [0, 1, 2, 3], list(WHEEL_JOINT_NAMES)

    def set_joint_velocity_target(self, *a, **k):
        pass


def _training(action):
    """The policy group's encoder field and body velocity for one action, through the real action and obs terms, and
    the action term's top wheel speed over the robot's."""
    import warp as wp

    from strafer_lab.tasks.navigation.mdp import observations as o

    cfg = _composed()
    t = cfg.actions.wheel_velocities.copy()
    t.delay_range_s, t.hold_fraction_range, t.speed_scale_range = (0.0, 0.0), (0.0, 0.0), None
    t.enable_motor_dynamics, t.max_acceleration_rad_s2, t.max_acceleration_range = False, math.inf, (math.inf, math.inf)
    env = types.SimpleNamespace(scene={t.asset_name: _Asset()}, device="cpu", num_envs=1, physics_dt=cfg.sim.dt,
                                step_dt=POLICY_PERIOD_S)
    term = t.class_type(t, env)
    term.process_actions(torch.tensor([action], dtype=torch.float32))
    targets = term.processed_actions[0]  # the USD joints' rates, in the asset's joint order [FL, FR, RL, RR]

    # a stand-in robot holding those rates, its joints shuffled among rollers
    names = ["roller_a", "wheel_3_drive", "wheel_1_drive", "roller_b", "wheel_4_drive", "wheel_2_drive"]
    joint_vel = torch.full((1, len(names)), 7.0)
    for i, wheel in enumerate(WHEEL_JOINT_NAMES):
        joint_vel[0, names.index(wheel)] = targets[i]
    robot = types.SimpleNamespace(joint_names=names, data=types.SimpleNamespace(joint_vel=wp.from_torch(joint_vel)))
    obs_env = types.SimpleNamespace(scene={"robot": robot}, step_dt=POLICY_PERIOD_S)
    policy = cfg.observations.policy
    enc = o.wheel_encoder_velocities(obs_env)[0] * getattr(policy, ENC).scale
    body = o.body_velocity_xy(obs_env)[0] * getattr(policy, BODY).scale
    return enc.numpy(), body.numpy(), t.max_wheel_angular_vel / MAX_WHEEL_ANGULAR_VEL


def _robot(action):
    """The same action on the robot: the node's interpretation, the driver's command and odom, the node's assembly."""
    pipeline = _obs_pipeline()
    vx, vy, omega = interpret_action(np.asarray(action))
    rates = twist_to_wheel_velocities(vx, vy, omega)  # the driver's command; the motors track it
    names = ["wheel_2_drive", "wheel_4_drive", "wheel_1_drive", "wheel_3_drive"]  # joint_states in another order
    velocities = [float(rates[list(WHEEL_JOINT_NAMES).index(n)]) for n in names]
    wheels = pipeline.joint_state_to_wheel_vels(names, velocities)
    odom_vx, odom_vy, _ = encoder_ticks_to_body_velocity(wheel_vels_to_ticks_per_sec(np.asarray(velocities)[
        [names.index(n) for n in WHEEL_JOINT_NAMES]]))
    variant = PolicyVariant.DEPTH_SUBGOAL
    depth_field = next((f for f in variant.fields if f.key == "depth_image"), None)
    depth = None if depth_field is None else np.full(depth_field.dims, 2.0, dtype=np.float32)
    raw = pipeline.build_raw_obs_dict(variant=variant, imu_accel=(0.0, 0.0, 9.81), imu_gyro=(0.0, 0.0, 0.0),
                                      wheel_vels_rad_s=wheels, goal_relative_xy=np.zeros(2), goal_distance=0.0,
                                      goal_heading_to_goal=0.0, body_velocity_xy=(odom_vx, odom_vy),
                                      last_action=np.asarray(action), depth_flat_meters=depth)
    obs = assemble_observation(raw, variant)
    offsets, start = {}, 0
    for field in variant.fields:
        offsets[field.key] = slice(start, start + field.dims)
        start += field.dims
    return obs[offsets["encoder_vels_ticks"]], obs[offsets["body_velocity_xy"]]


@pytest.mark.parametrize("motion", sorted(ACTIONS))
def test_one_action_gives_the_policy_the_same_wheel_fields_in_training_and_on_the_robot(motion):
    action = ACTIONS[motion]
    t_enc, t_body, ratio = _training(action)
    r_enc, r_body = _robot(action)
    # The action term scales an action by its own top wheel speed, the robot by the motor's rated one; the frame and
    # signs must agree exactly, so the robot's fields are taken at the term's scale.
    assert abs(ratio - 1.0) < 1e-4
    assert np.allclose(t_enc, r_enc * ratio, rtol=0, atol=1e-6), (motion, t_enc, r_enc)
    assert np.allclose(t_body, r_body * ratio, rtol=0, atol=1e-6), (motion, t_body, r_body)
    if motion == "forward":  # every wheel rolls forward, and the body velocity is forward
        assert (t_enc > 0).all() and t_body[0] > 0 and abs(t_body[1]) < 1e-6


def test_the_action_terms_read_the_shared_axis_signs_and_nothing_else_sets_them():
    from strafer_lab.tasks.navigation import strafer_env_cfg as e

    for cls in (e.ActionsCfg_Ideal, e.ActionsCfg_Realistic, e.ActionsCfg_Robust):
        assert tuple(cls().wheel_velocities.wheel_axis_signs) == tuple(WHEEL_AXIS_SIGNS), cls.__name__
    package = Path(e.__file__).resolve().parents[2]
    sets = [(path.name, line.strip()) for path in package.rglob("*.py") for line in path.read_text().splitlines()
            if re.search(r"\bwheel_axis_signs\s*=(?!=)", line)]  # a cfg's value, or an override of it
    assert len(sets) == 3, sets
    assert all(re.search(r"\bwheel_axis_signs\s*=\s*WHEEL_AXIS_SIGNS\b", line) for _, line in sets), sets


# The policy group as the observation manager composes it: the encoder and body-velocity terms keep their real
# functions over a stand-in robot; every other term returns a constant of its width.
_STUBBED_WIDTHS = {"imu_linear_acceleration": 3, "imu_angular_velocity": 3, "goal_position": 2, "goal_distance": 1,
                   "goal_heading_to_goal": 1, "last_action": 3, "depth_image": 3600}


@pytest.mark.parametrize("tier", ["Real", "Robust"])
def test_through_the_observation_manager_a_forward_drive_reads_forward_in_both_groups(tier):
    """The encoder model, the body-velocity model it hands its reading to, and the critic's clean terms."""
    import warp as wp
    from isaaclab.managers import ObservationManager

    from strafer_shared.mecanum_kinematics import KINEMATIC_MATRIX

    cfg = _composed(f"StraferNavCfg_RLDepthSubgoal_{tier}")
    for group in ("policy", "critic"):
        for term_name, term in list(vars(getattr(cfg.observations, group)).items()):
            if hasattr(term, "func") and term_name in _STUBBED_WIDTHS:
                width = _STUBBED_WIDTHS[term_name]
                term.func = (lambda w: (lambda env: torch.full((env.num_envs, w), 0.1)))(width)
                term.params = {}
    for group in list(vars(cfg.observations)):
        if group not in ("policy", "critic"):
            setattr(cfg.observations, group, None)
    n, vx = 16, 0.3
    usd = torch.tensor(KINEMATIC_MATRIX @ np.array([vx, 0.0, 0.0]), dtype=torch.float32)
    usd = usd * torch.tensor(WHEEL_AXIS_SIGNS)
    joint_vel = torch.zeros(n, 5)
    joint_vel[:, :4] = usd
    robot = types.SimpleNamespace(joint_names=[*WHEEL_JOINT_NAMES, "other"],
                                  data=types.SimpleNamespace(joint_vel=wp.from_torch(joint_vel.contiguous())))
    env = types.SimpleNamespace(num_envs=n, device="cpu", scene={"robot": robot},
                                sim=types.SimpleNamespace(is_playing=lambda: True))
    with torch.random.fork_rng():
        torch.manual_seed(5)
        manager = ObservationManager(cfg.observations, env)
        manager.reset()
        for _ in range(3):
            out = manager.compute()

    def span(group, term, width):
        names = manager._group_obs_term_names[group]
        widths = [d[-1] for d in manager._group_obs_term_dim[group]]
        start = sum(widths[:names.index(term)])
        return slice(start, start + width)

    scale = getattr(cfg.observations.policy, BODY).scale
    critic = out["critic"][:, span("critic", BODY, 2)] / getattr(cfg.observations.critic, BODY).scale
    assert torch.allclose(critic, torch.tensor([vx, 0.0]).expand(n, 2), atol=1e-5), critic[0]
    policy = out["policy"][:, span("policy", BODY, 2)] / scale
    assert bool((policy[:, 0] > 0.5 * vx).all()), policy[:, 0]  # the tier's noise leaves it forward
    enc = out["policy"][:, span("policy", ENC, 4)]
    assert bool((enc > 0).all()), enc[0]
    assert bool((out["critic"][:, span("critic", ENC, 4)] > 0).all())


def test_the_encoder_positions_and_deltas_read_the_motor_frame_too():
    """The two exported encoder terms no group composes take the wheels through the same signs."""
    import warp as wp

    from strafer_lab.tasks.navigation.mdp import observations as o
    from strafer_shared.mecanum_kinematics import KINEMATIC_MATRIX

    usd = torch.tensor(KINEMATIC_MATRIX @ np.array([0.3, 0.0, 0.0]), dtype=torch.float32)
    usd = usd * torch.tensor(WHEEL_AXIS_SIGNS)
    joints = torch.zeros(1, 5)
    joints[0, :4] = usd  # a forward roll's joint rates, and its joint angles after 1 s
    robot = types.SimpleNamespace(joint_names=[*WHEEL_JOINT_NAMES, "other"],
                                  data=types.SimpleNamespace(joint_vel=wp.from_torch(joints.clone()),
                                                             joint_pos=wp.from_torch(joints.clone())))
    env = types.SimpleNamespace(scene={"robot": robot}, step_dt=POLICY_PERIOD_S)
    assert bool((o.wheel_encoder_positions(env) > 0).all())
    deltas = o.wheel_encoder_deltas(env, normalize=False)
    assert bool((deltas > 0).all())
    assert torch.allclose(deltas, o.wheel_encoder_velocities(env) * POLICY_PERIOD_S)
