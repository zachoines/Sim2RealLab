# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""The deploy nodes' parameters that training mirrors hold the shared constants, in the node's default and its yaml.

The sim's cfg imports the constant directly. A node's ``declare_parameter`` default imports it too, and the yaml the
launch loads, which cannot import, is pinned here, so a value changed on one side fails on the other.

Pure Python: reads the node sources and their yaml, imports no ROS.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from strafer_shared import constants

INFERENCE = Path(__file__).resolve().parents[3] / "strafer_ros" / "strafer_inference"

# (node module, its yaml, the parameter, the shared constant's name)
MIRRORS = [
    ("inference_node.py", "inference.yaml", "obs_timeout_s", "OBS_TIMEOUT_S"),
    ("inference_node.py", "inference.yaml", "depth_timeout_s", "DEPTH_TIMEOUT_S"),
    ("subgoal_generator_node.py", "subgoal_generator.yaml", "replan_period_s", "SUBGOAL_REPLAN_PERIOD_S"),
]


def _yaml_value(path: Path, key: str):
    found = []

    def walk(node):
        if isinstance(node, dict):
            for k, v in node.items():
                found.append(v) if k == key else walk(v)

    walk(yaml.safe_load(path.read_text()))
    assert len(found) == 1, (path.name, key, found)
    return found[0]


@pytest.mark.parametrize("node, config, param, const", MIRRORS, ids=[m[2] for m in MIRRORS])
def test_the_node_default_and_its_yaml_hold_the_shared_constant(node, config, param, const):
    source = (INFERENCE / "strafer_inference" / node).read_text()
    assert re.search(rf'declare_parameter\(\s*"{param}",\s*{const}\s*\)', source), f"{node}: {param}'s default"
    assert _yaml_value(INFERENCE / "config" / config, param) == getattr(constants, const), f"{config}: {param}"
