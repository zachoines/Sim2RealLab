---
paths:
  - "source/strafer_autonomy/**"
  - "source/strafer_vlm/**"
---
# strafer_autonomy and strafer_vlm

The planner and VLM area, and the executor that runs their plans on the robot. Read
`docs/context/path-planning-architecture.md` before planning a path, and `docs/context/repo-topology.md`
for where the services run.

Gates: `make test-autonomy` (strafer_autonomy and pytest in the chosen interpreter; the sim umbrella pins
the services environment) and `make test-vlm`. Tests whose optional dependencies are absent skip
themselves: report how many skipped, beside the passes.

- A convention a small model misapplies is fixed in its output schema, never by a heuristic on its text.
- The executor runs on the robot host; the planner and VLM services run on the services host, which the
  executor reaches at `VLM_URL` and `PLANNER_URL`.
- The console entry points are `strafer-autonomy-cli` and `strafer-executor`.
- Source names no venv, no machine and no address (`docs/context/conventions.md`).
