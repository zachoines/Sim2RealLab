# Tools and scripts

A map of the project's importable **tools** and runnable **scripts** so a
fresh agent knows what already exists before writing a new one, and knows
which modules a behavior change must revisit. This is an **index**: the
authoritative per-tool detail (signatures, args, flags) lives in each
package's README inventory — linked below. The one-line purposes here are
the durable part; when they disagree with the code, the code wins.

For *where a new file belongs* (tool vs script, `scripts/` vs
`tools/`, the `retired/` holding area), see
[`conventions.md`'s Script and tool placement](conventions.md#script-and-tool-placement).
For the entry-point scripts at a glance, [`repo-topology.md`'s Key
entry-point scripts](repo-topology.md#key-entry-point-scripts).

## Authoritative inventories (source of truth)

| Package | Inventory |
|---|---|
| `strafer_lab` | [README → Scripts and tools](../../source/strafer_lab/README.md) |
| `strafer_autonomy` | [README → Skill registry / Client protocols / CLI](../../source/strafer_autonomy/README.md) |
| `strafer_vlm` | [README → HTTP endpoints / Operator CLI tools](../../source/strafer_vlm/README.md) |
| `strafer_ros` | [README → launch / hardware-validation scripts](../../source/strafer_ros/README.md) |
| `strafer_shared` | no README: [`constants.py`](../../source/strafer_shared/strafer_shared/constants.py) and the module docstrings; see [Other packages](#other-packages) |

## `strafer_lab/strafer_lab/tools/` (imported)

**Scene metadata & geometry**
- `scene_metadata_reader` — the single `pxr` touch-point that reads a scene's metadata from USD `customData` (hard-fails when absent); `write_custom_data`, `metadata_hash`.
- `scene_classes` — the shared structural-class set (`floor/ceiling/wall/exterior/staircase`) + room-struct regex; consumed by the label denylist and the spawn-point sampler.
- `scene_labels` — typed accessors over a scene's metadata dict (pure-data `iter_rooms`/`iter_objects`/`get_*_from_data`, plus `pxr`-bound `get_scene_metadata`).
- `scene_paths` — derive which scene USD to read from a `--scene` name / `--scene-usd` override.
- `infinigen_label_parser` — Infinigen factory prim-name → object label / instance id.
- `spatial_description` — Stage-1 factual spatial relations (room, distance, bearing) from a frame + metadata dict.
- `grounding_injection` — hard-negative goal perturbation (`--inject-bad-grounding`) over a scene's `objects[]`.

**LeRobot dataset I/O**
- `lerobot_writer` — the LeRobot v3 dataset writer + per-episode strafer extension parquet; `hash_scene_metadata`.
- `lerobot_depth` — 16UC1 depth PNG sidecar read/write at deterministic paths.
- `lerobot_detections` — the padded `observation.detections.*` columns + `meta/detection_labels.json` vocab (`pack_detections`, `read_detection_labels`).
- `detections_overlay` — render a capture's recorded detections as an annotated MP4 (pure read-side viz; works on any detections-bearing run).
- `command_overlay` — draw the navigation command (goal, rolling subgoal, path) and, unless turned off, the robot's footprint onto recorded play/train video frames. The command terms create no scene geometry, so no camera renders them.

**Path geometry**
- `path_statistics` — corridor-curvature (turn density, tortuosity, bending fraction) and aperture-threading (clearance below a threshold) over paths from the shared `plan_path`, with the resolution / inflation-radius / arc-length corrections that make a procedural grid and a scanned-scene grid comparable; group-resampled intervals. Numpy-only.

**Perception**
- `bbox_extractor` — wraps the Replicator `bounding_box_2d_tight` annotator → typed `DetectedBbox`; `parse_bbox_data` is pure (no Isaac Sim).

**Teleop & missions**
- `teleop_mission_picker` — scene `objects[]` → filtered/sorted `MissionCandidate` list + console picker.
- `teleop_buttons` — gamepad button state → episode outcome.
- `gamepad_reader` — gamepad input abstraction.
- `mission_queue` — load/validate `mission_queue.yaml`.

**Profiling**
- `phase_profiler` — per-phase timing for the training/capture loops.

**Run provenance**
- `train_manifest` — the training run's `train_manifest.json`, written at run start (task ID, git SHA and dirty flag, seed, env count, iterations, the wheel frame the weights trained in over the resume chain, command line, resume chain, and the depth encoder each network built, filled in once the runner has built them); `export_policy` reads it into the sidecar's `training_env_id` and `wheel_frame`, and records its file name as `training_manifest`.
- `drive_record` — an env wrapper that records every robot's drives of a ProcRoom rollout (places, commands, paths, rooms, how each ended), and their reader.

An export sidecar's `env_id` is the export env, not the training task. Read `training_env_id`, or the run's manifest.

`tools/retired/` holds deprecated-but-mined code (e.g. `dataset_export`): not imported by any live entry point; emptied by the owning brief on ship.

## `strafer_lab/scripts/` (run directly via `$ISAACLAB -p` / `python -m` / a `make` target)

- **Training / eval / export:** `train_strafer_navigation`, `play_strafer_navigation`, `film_drives` (redraws the drives that `play --record` wrote as an MP4, no Kit), `eval_cadence_emulation` (closed-loop rollout under an emulated inference cadence — held ticks skip inference and re-issue the previous action; duplicate-depth ticks re-show the cached block), `export_policy`, `benchmark_policy`, `test_strafer_env`, `collect_demos`.
- **Scene generation:** `prep_room_usds` (generate/ingest; chains the next two), `postprocess_scene_usd` (colliders + lights), `extract_scene_metadata` (embed metadata + `UsdSemantics` labels into the USD), `generate_scenes_metadata` (combined spawn-point manifest).
- **Capture / harness:** `capture` (the `--driver` × `--mission-source` entry point), `teleop_capture`, `run_sim_in_the_loop` (bridge + harness modes), `bridge_harness_smoke` (Jetson-free Kit smoke).
- **Diagnostics:** `roller_bounce_probe`, `ceiling_sidedness_probe` (is the ProcRoom ceiling still opaque from below and absent from above — build-specific, re-run on a renderer upgrade), `measure_path_statistics` (baseline the path statistics over both occupancy sources; `--arm` compares generator arms).
- `scripts/asset_authoring/` — run-by-hand robot/asset USD utilities: `collapse_redundant_xforms`, `inspect_robot_prim_layout`, `run_empty_lab`, `setup_physics`.
- `scripts/retired/` — deprecated data-prep: `finetune_clip`, `generate_descriptions`, `prepare_vlm_finetune_data`.

## Repo-root `tools/` (run directly)

- `check_transient_refs.py` — fails when a tracked file names the former
  in-tree home of a brief or a record, the board's or the deferred-work
  list's file, or a dated directory name; with `--tasks <clone>` and
  `--records <clone>`, also a brief's or a record's name. `make docs-check`
  runs it (`TASKS_CLONE=` and `ARTIFACTS_CLONE=` pass the clones); `--list`
  prints every hit by file class.
- `run_ros_tests.sh` — robot-stack suites, natively or in `strafer-cpu:humble`.
- `kit_boot_watchdog.sh` — wraps one Kit-booting command and relaunches it if
  the boot stops early and stays stopped; prints one accounting line per attempt. Used by the `sim-bridge*` / `sim-harness` / `harness-smoke` Make
  targets and by `run_tests.py` around each Kit suite.

## `.claude/` (the Claude Code package)

- `hooks/guard_bash.py` — the PreToolUse guard on Bash commands; the hook in
  `.claude/settings.json` runs it, and each host's user settings run a fixed
  copy that `make claude-guard-install` puts in place.
- `tests/` — the guard's test, the package limits and the component map;
  `make test-claude`, which both test umbrellas call, runs them.

## Other packages

- `strafer_autonomy` — the executor's skills, planner/VLM/ROS client protocols, and the `strafer-autonomy-cli` / `strafer-executor` console entry points; see its README.
- `strafer_vlm` — the grounding/description/detection HTTP service + operator CLI tools; see its README.
- `strafer_ros` — ROS 2 launch surface + hardware-validation scripts, the `strafer_inference` trained-policy nodes (`inference_node`, `subgoal_generator_node`), and the diagnostic obs/subgoal **parity CLIs** (`strafer_inference/scripts/obs_parity.py`, `subgoal_parity.py`) backed by the rclpy-free `strafer_inference.parity` library (+ `bag_io` rosbag/TF glue); see its README.
- `strafer_shared` — `constants.py` (chassis/sensor/topic specs; append-only across areas) + `mecanum_kinematics` (the wheel kinematics matrix both lanes import) + `policy_interface` + `rolling_subgoal` (the numpy-only rolling-subgoal rule that `strafer_inference`'s subgoal generator runs: arc-length cursor, end-clamped lookahead, anchor admission; training's `PathCursor` is its torch counterpart) + `depth_texture` (the per-pixel texture statistic of a policy-resolution depth frame, shared by both lanes).

## Maintenance rule

When you change a tool/script's **public API** (a function signature,
a CLI flag, an output schema):

1. Update its row in the owning package's README inventory (the source
   of truth) in the same PR.
2. Re-check every consumer — `rg` the symbol/flag across `source/` and
   `docs/` — and migrate them in the same PR (the clean-break convention).
3. If the change adds/removes/renames a tool or script, update the
   relevant one-liner here.

This map carries only names + purposes; it does not need a row-edit for
an arg-only change (that's the README's job) — but a *new* or *removed*
tool belongs here so the next agent sees it.
