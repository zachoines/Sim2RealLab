# Topology: which machine fills each host role

Copy this file to `.claude/topology.local.md` on each host and fill it in; that copy is git-ignored. Committed
files name the roles, never a machine: the sim host, the services host and the robot host. One machine may
fill several roles.

| role | runs | machine | address | checkout |
|------|------|---------|---------|----------|
| sim host | Isaac Sim and the Kit suites, training, the sim-in-the-loop bridge | `<machine>` | `<address>` | `<path>` |
| services host | the planner and VLM services (`make serve-planner`, `make serve-vlm`) | `<machine>` | `<address>` | `<path>` |
| robot host | the Jetson: the ROS 2 stack in containers, with the RoboClaw and D555 drivers | `<machine>` | `<address>` | `<path>` |

This host: `<machine>`.

The runtime's own settings stay in `.env` (`.env.example` lists them); this file is for the agents. Host
notes that are not a role's (interpreter paths, unit names, where long logs go) belong in this host's
`CLAUDE.local.md`.
