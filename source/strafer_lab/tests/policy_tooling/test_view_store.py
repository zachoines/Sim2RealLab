# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""The memory of past camera views: where its views lie after a drive, which it keeps, what a question finds in it, and
that an update reads what the drive read. Random weights and views. No Kit, no GPU needed."""

import math

import pytest
import torch
from isaaclab.utils.math import quat_apply
from rsl_rl.utils import split_and_pad_trajectories, unpad_trajectories
from tensordict import TensorDict

from strafer_lab.tasks.navigation.agents.view_store import (
    FREE, MAPS, POINTS, STRIPS, TAG, WIDTH, ViewStore, moved, tag,
)
from strafer_lab.tasks.navigation.d555_cfg import D555_CAMERA_OFFSET, D555_CAMERA_ROT_ROS
from strafer_lab.tasks.navigation.mdp.d555_sensor import at_the_units_centre
from strafer_shared.constants import D555_MEASURED_FX_PX, PERCEPTION_HEIGHT, PERCEPTION_WIDTH, POLICY_PERIOD_S

STATE = 20


def _store():
    torch.manual_seed(0)
    return ViewStore(STATE).requires_grad_(False)


def _at(x, y, degrees):
    turn = math.radians(degrees)
    return torch.tensor([[x, y, math.sin(turn), math.cos(turn)]])


HERE = _at(0.0, 0.0, 0.0)


def _maps():
    return {name: torch.zeros(1, channels, side, side) for name, (channels, side, _) in MAPS.items()}


def test_a_view_lies_where_the_drive_left_it():
    """By hand: a view has a corner 1.1 m ahead and 0.3 m to the left. The robot drives 0.5 m. In the next step it
    drives 0.5 m more, slides 0.1 m to the left and turns left by 90 degrees. Now the corner is 0.2 m ahead and 0.1 m
    to the right."""
    tags = moved(moved(tag(HERE), torch.tensor([0.5, 0.0, 0.0])), torch.tensor([0.5, 0.1, math.pi / 2]))
    torch.testing.assert_close(tags, torch.tensor([[-0.1, 1.0, -1.0, 0.0, 2.0, 1.0]]))

    store, told = _store(), []
    store.labels.register_forward_pre_hook(lambda _, inputs: told.append(inputs[0]))
    view = torch.tensor([1.1] * POINTS + [0.3] * POINTS + [0.0] * FREE).repeat(STRIPS)[None]
    store.read(torch.zeros(1, STATE), view, HERE, view[None], tags[None])
    far, bearing = math.hypot(0.2, 0.1), math.atan2(-0.1, 0.2)
    corner = [0.2 / 2, -0.1 / 2, 1 / (far + 0.3), math.log(far + 0.1)]
    corner += [wave(times * bearing) for times in (1, 2, 4) for wave in (math.cos, math.sin)]
    taken = [-0.1 / 2, 1.0 / 2, math.log1p(2 * POLICY_PERIOD_S)]
    want = torch.tensor([number for number in corner for _ in range(POINTS)] + [0.0] * FREE + taken).expand(STRIPS, -1)
    torch.testing.assert_close(told[0][0, 0], want, atol=5e-3, rtol=0.0)  # the 1e-4 under polar's root


def test_a_strip_looks_where_the_simulators_camera_looks():
    """Every strip writes points 2 m from the lens, straight along itself. There the simulator's camera has to see what
    the picture that the policy gets shows in the strip's middle."""
    store = _store()
    last = store.strips.write[-1]
    last.weight.zero_(), last.bias.zero_()
    last.bias[:POINTS] = 2.0
    x, y = store.strips(_maps()).view(STRIPS, -1)[:, [0, POINTS]].unbind(-1)

    to_the_right = (torch.arange(PERCEPTION_WIDTH) + 0.5 - PERCEPTION_WIDTH / 2) / D555_MEASURED_FX_PX  # as rendered
    picture = at_the_units_centre(to_the_right.expand(1, PERCEPTION_HEIGHT, -1)[..., None])
    to_the_right = torch.nn.functional.interpolate(picture[:, :1, :, 0], size=STRIPS, mode="linear")[0, 0]
    ray = torch.stack([to_the_right, torch.zeros(STRIPS), torch.ones(STRIPS)], -1)
    ray = quat_apply(torch.tensor(D555_CAMERA_ROT_ROS).expand(STRIPS, 4), ray)[:, :2]
    want = torch.tensor(D555_CAMERA_OFFSET[:2]) + 2.0 * ray / ray.norm(dim=-1, keepdim=True)
    torch.testing.assert_close(torch.stack([x, y], -1), want, atol=1e-3, rtol=0.0)


def test_a_strip_reads_the_map_columns_that_lie_over_it():
    store, dark = _store(), _maps()
    for name, (_, side, _) in MAPS.items():
        for column in range(side):
            maps = dark | {name: dark[name].clone()}
            maps[name][..., column] = 1.0
            changed = (store.strips(maps) != store.strips(dark)).view(STRIPS, -1).any(-1)
            # Strip k covers the picture's width from k / STRIPS to (k + 1) / STRIPS, a column by the map's side.
            over = [k for k in range(STRIPS) if k * side < (column + 1) * STRIPS and column * STRIPS < (k + 1) * side]
            assert changed.nonzero().flatten().tolist() == over


def test_a_question_finds_the_view_that_fits_it_or_the_blank():
    """Simple layers: every question is the same, a strip's first free number says whether its label fits, and its
    second one is its content."""
    store, free = _store(), 10 * POINTS
    store.questions.weight.zero_(), store.questions.bias.fill_(1.0)
    store.labels = torch.nn.Linear(store.labels[0].in_features, 2 * WIDTH, bias=False).requires_grad_(False)
    store.labels.weight.zero_()
    store.labels.weight[:WIDTH, free] = 1.0
    store.labels.weight[WIDTH:, free + 1] = 1.0
    for fitting in range(4):  # three kept views, and the newest
        views = torch.zeros(4, STRIPS, 2 * POINTS + FREE)
        views[..., 2 * POINTS] = -50.0
        views[fitting, :, 2 * POINTS] = 50.0
        views[..., 2 * POINTS + 1] = torch.arange(1.0, 5.0)[:, None]
        views, tags = views.flatten(1), tag(HERE.expand(3, 4))
        answer, share = store.read(torch.zeros(1, STATE), views[3:], HERE, views[None, :3], tags[None])
        torch.testing.assert_close(answer, torch.full_like(answer, fitting + 1.0))
        torch.testing.assert_close(share[0], torch.eye(4)[fitting, :3])
        if fitting < 3:
            tags[fitting] = 0.0  # what was left in an empty place is not read
            answer, share = store.read(torch.zeros(1, STATE), views[3:], HERE, views[None, :3], tags[None])
            assert not answer.any() and share.max() < 1e-6


@pytest.mark.parametrize("x, y, degrees, kept", [
    (0.19, 0.0, 0, False), (0.21, 0.0, 0, True), (0.0, 0.21, 0, True), (0.0, 0.0, -14, False), (0.0, 0.0, 16, True),
])
def test_a_view_is_kept_once_the_robot_has_gone_or_turned_far_enough(x, y, degrees, kept):
    """The last kept view was taken 1 m behind the robot, with the camera turned by 40 degrees, and the newest one
    ``x``, ``y`` and ``degrees`` from there."""
    store, newest = _store(), tag(_at(x - 1.0, y + 0.5, degrees + 40))
    tags = torch.cat([newest, tag(_at(-1.0, 0.5, 40)), torch.zeros(1, TAG)])
    tags[:, 4] = torch.tensor([9.0, 4.0, 0.0])  # the second is the last one kept: where the older one is does not count
    memory = torch.cat([torch.zeros(3, store.size), tags], -1)[None]
    _, after = store.step(torch.zeros(1, STATE), torch.ones(1, store.size), newest[:, :4], torch.zeros(1, 3), memory)
    tags[:, 4] += 1
    if kept:
        tags[2] = newest
    torch.testing.assert_close(after[0, :, store.size :], tags)


def _step(store, memory, motion):
    """One step with random inputs: what it was given, with its answer, and the memory after it."""
    robots = len(memory)
    given = {"state": torch.randn(robots, STATE), "view": torch.randn(robots, store.size),
             "taken_from": HERE.expand(robots, 4), "motion": motion, "memory": memory}
    answer, after = store.step(**given)
    return given | {"answer": answer}, after


def test_a_robot_that_stands_still_keeps_one_view():
    store, memory = _store(), torch.zeros(1, 8, ViewStore.size + TAG)
    for _ in range(40):
        _, memory = _step(store, memory, torch.zeros(1, 3))
    assert memory[..., -1].sum() == 1


def test_the_empty_places_fill_first_and_then_the_view_looked_at_least_leaves():
    store, robots, places = _store(), 8, 6
    memory, left = torch.zeros(robots, places, store.size + TAG), []
    for k in range(places + 10):  # every step goes far enough for its view to be kept
        given, after = _step(store, memory, torch.tensor([0.3, 0.0, 0.0]).expand(robots, 3))
        views, tags = memory[..., : store.size], moved(memory[..., store.size :], given["motion"])
        share = store.read(given["state"], given["view"], given["taken_from"], views, tags)[1]
        place = share.argmin(-1) if k >= places else torch.full((robots,), k)
        changed = (after[..., : store.size] != views).any(-1)
        assert torch.equal(changed, torch.nn.functional.one_hot(place, places).bool())
        left.append(place)
        memory = after
    assert torch.stack(left[places:]).unique().numel() > 1


def _drive(store, steps=48, robots=3, places=6):
    """``steps`` steps that begin with full memories, with two resets among them."""
    memory, rows = torch.zeros(robots, places, store.size + TAG), []
    way = torch.tensor([0.10, 0.05, 0.10])
    for _ in range(40):
        _, memory = _step(store, memory, way * torch.randn(robots, 3))
    dones = torch.zeros(steps, robots, 1)
    dones[20, 0] = dones[33, 2] = 1
    for t in range(steps):
        given, memory = _step(store, memory, way * torch.randn(robots, 3))
        memory[dones[t, :, 0] == 1] = 0.0
        rows.append(given)
    return TensorDict({k: torch.stack([row[k] for row in rows]) for k in rows[0]}, batch_size=[steps, robots]), dones


def _update(store, drive, dones):
    """The answers of ``window`` over the pieces that an update cuts the drive into, put back in the drive's order."""
    pieces, masks = split_and_pad_trajectories(drive, dones)
    given = [pieces[name] for name in ("state", "view", "taken_from", "motion")]
    answer = store.window(*given, pieces["memory"][0], pieces["memory"][..., store.size :])
    return unpad_trajectories(answer, masks)


def test_an_update_reads_what_the_drive_read():
    store = _store()
    drive, dones = _drive(store)
    age, used = drive["memory"][..., -2:].unbind(-1)
    left = (age[1:] < age[:-1]) & (used[:-1] == 1) & (dones[:-1] == 0)
    assert used[0].all() and left.sum() > 10  # the memories begin full, and views leave during these steps
    torch.testing.assert_close(_update(store, drive, dones), drive["answer"], atol=1e-5, rtol=0.0)


def test_an_update_teaches_the_views_that_a_later_step_reads():
    """The last step's answer teaches its own view and those of these steps that the memory still holds."""
    store = _store()
    drive, dones = _drive(store)
    drive["view"] = drive["view"].requires_grad_()
    gradient = torch.autograd.grad(_update(store, drive, dones)[-1].sum(), drive["view"])[0]
    age, used = drive["memory"][-1, ..., -2:].unbind(-1)
    for robot in range(3):
        kept_at = 46 - age[robot][used[robot] == 1].long()  # the last step, 47, was given the memory after step 46
        taught = gradient[:, robot].any(-1).nonzero().flatten().tolist()
        assert taught == sorted([*kept_at[kept_at >= 0].tolist(), 47])
