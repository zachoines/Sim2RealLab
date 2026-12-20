---
paths:
  - "source/strafer_ros/**"
  - "source/strafer_shared/**"
---
# strafer_ros: the robot stack

Read `docs/context/deploy-env-config.md` (how a value reaches a node in the containers: one key, one home),
`docs/context/nav2-config-parity.md` (Nav2's configuration is the same in sim and on the robot) and, for
what the bridge promises the stack, `docs/context/bridge-runtime-invariants.md`.

Gates: `make test-ros` and `make test-driver` (native ROS 2 when the host has it, otherwise the
`strafer-cpu:humble` image); `make env-check` after any env-file edit, with `make env-sync` to regenerate
the mirrors.

- `ros2 param set` exits 0 when the node refuses the value: read every set back with `ros2 param get`.
- In `source/strafer_ros/deploy/docker-compose.yml`, `base` (the RoboClaw motor driver) and `perception`
  (the D555) have no compose profile, so they start under any profile. A run against the bridge names its
  services on the `up` line and never starts those two
  (`source/strafer_ros/deploy/docker-compose.override.sim-bridge.yml` changes only `inference`, `slam` and
  `navigation`).
- The robot host is driven through its Make targets (`make up`, `make down`, `make kill`) by the session
  that holds it, never from another host over ssh; no container starts during another session's hold
  (persona `jetson-operator`).
- Robot values come from `source/strafer_shared/strafer_shared/constants.py`, never literals.
- Source names no conda env and no machine; `Jetson`, the D555 and the RoboClaw are fine
  (`docs/context/conventions.md`).
