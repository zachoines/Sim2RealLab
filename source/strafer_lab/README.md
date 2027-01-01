# strafer_lab

Isaac Lab extension for the Strafer mecanum robot: RL navigation policy training, synthetic-data generation pipeline, and the Isaac Sim ROS 2 bridge / sim-in-the-loop harness.

`strafer_lab` is the simulation side of the sim-to-real pipeline. It
registers a family of Gym environments for PPO navigation training,
drives Infinigen for procedural indoor scene generation, embeds each
scene's labeled metadata into the USD's `customData` and applies the
`UsdSemantics` labels Replicator's bbox annotator boxes on, runs a 4-stage
description pipeline over teleop frames for VLM / CLIP fine-tune data
prep, and (in sim-in-the-loop mode) bridges simulated sensor streams
onto real robot ROS topics so the Jetson autonomy stack can drive the
sim unchanged. It runs on Linux, aarch64 or x86_64, or on Windows, with an
NVIDIA GPU.

## Role in the system

| Surface | Host | Consumes | Produces |
|---|---|---|---|
| RL training environments | Linux (aarch64 or x86_64) or Windows, with an NVIDIA GPU | Gym reset → step loop | PPO checkpoints under `logs/rsl_rl/strafer_navigation/` |
| Synthetic-data pipeline | Linux aarch64, with an NVIDIA GPU | Infinigen + teleop frames | Perception frames, scene metadata, VLM / CLIP SFT datasets |
| Isaac Sim ROS 2 bridge | Linux (aarch64 or x86_64), with an NVIDIA GPU | `/cmd_vel` from LAN (Nav2 / rqt) | Simulated D555 + `/strafer/odom` + TF on the wire |
| Sim-in-the-loop harness | Linux aarch64, with an NVIDIA GPU | Jetson executor via `execute_mission` + mission metadata | LeRobot v3 datasets (one episode per mission, outcome-labelled) |

Sibling packages it interacts with:

- **`strafer_shared`** — physical constants, mecanum kinematics, policy I/O contract. `strafer_lab` and `strafer_ros` agree here so trained policies transfer unchanged.
- **`strafer_autonomy`** — sim-in-the-loop harness submits missions to the Jetson executor's `execute_mission` action. Some synthetic-data tools (`scene_labels`, `spatial_description`, `dataset_export`) have unit tests under `source/strafer_autonomy/tests/` — the `strafer_autonomy` conftest installs a namespace stub so those tests can import `strafer_lab.tools.*` without loading the Isaac Sim-dependent `strafer_lab/__init__.py`.
- **`strafer_vlm`** — future fine-tune briefs load the harness's LeRobot v3 datasets directly (frames + detections columns + per-episode labels). Any description/paraphrase pass uses Qwen2.5-VL-7B loaded standalone (NOT the 3B model `strafer_vlm` serves), so the fine-tune target is never fed its own outputs.
- **`strafer_ros`** — the sim-in-the-loop bridge publishes on the same topic names the real robot's Jetson stack publishes (`/d555/color/image_raw`, `/d555/depth/image_rect_raw`, `/strafer/odom`, TF), so the Jetson autonomy stack consumes sim sensors without code changes.

## What ships today

- **Composed Gym environments** over three orthogonal axes — sensor stack × scene source × realism — registered as a small set of named variants (RL training: depth / no-cam, realistic / robust; capture: teleop / bridge / coverage). Capture variants take an operator-selectable sensor stack via `capture.py --sensors`. See Contracts below.
- **Sim-to-real contract presets** (`tasks/navigation/sim_real_cfg.py`) — `IDEAL_SIM_CONTRACT`, `REAL_ROBOT_CONTRACT`, `ROBUST_TRAINING_CONTRACT` covering motor time constant, command delay, slew rate, IMU / encoder / depth noise, the temporal texture of the depth and command streams (holds and per-env observation age), and the drift of the SLAM frame the goal-shaped observations are read through.
- **Mecanum motor model** (`assets/strafer.py`) — an `ImplicitActuatorCfg` velocity drive (damping 1000, effort capped flat at the stall torque; no torque-speed curve), paired with the action pipeline in `tasks/navigation/mdp/actions.py` (the twist and wheel-speed clamps, then command delay → command hold → slew rate limit → first-order motor lag).
- **Synthetic-data pipeline** — Infinigen scene generation orchestrator, scene metadata extractor, and the harness capture drivers writing the canonical LeRobot v3 training corpus (the legacy description / SFT-prep / CLIP-CSV scripts are retired under `scripts/retired/`).
- **Isaac Sim ROS 2 bridge** (`bridge/`) — config + OmniGraph builder that wires simulated sensors onto the real robot's ROS topic names. Runs inside Kit via `isaacsim.ros2.bridge`.
- **Sim-in-the-loop harness** (`sim_in_the_loop/`) — pure-Python orchestrator with injectable env / mission-API / recorder adapters. Submits Jetson missions and records one LeRobot v3 episode per mission (RGB video, depth sidecars, normalized `/cmd_vel` actions, Replicator detections columns, outcome + hard-negative metadata) via `BridgeLeRobotRecorder` → `StraferLeRobotWriter`.
- **Graceful Isaac-Sim fallback** (`__init__.py`) — subpackages that need Kit (`tasks`, `assets`) fail quietly with `ModuleNotFoundError`, so `strafer_lab.tools.*` stays importable from plain Python envs without `AppLauncher`.

## Contracts

### Gym environment registry (`strafer_lab.tasks.navigation`)

Registration happens in `tasks/navigation/__init__.py` via `gym.register`. Each
variant is composed over four orthogonal axes — sensor stack × scene source ×
realism × objective — in `tasks/navigation/composed_env_cfg.py`. RL variants have a fixed
sensor stack (the obs contract a trained policy was fit against); capture
variants take an operator-selectable stack via `capture.py --sensors`.

| Family | Gym ID | sensors | scene | realism | objective | Obs dims |
|---|---|---|---|---|---|---|
| RL | `Isaac-Strafer-Nav-RLDepth-Real-v0` | depth policy | ProcRoom | Realistic | goal | 3,619 |
| RL | `Isaac-Strafer-Nav-RLDepth-Robust-v0` | depth policy | ProcRoom | Robust | goal | 3,619 |
| RL | `Isaac-Strafer-Nav-RLDepth-Subgoal-Real-v0` | depth policy | ProcRoom | Realistic | subgoal | 3,619 |
| RL | `Isaac-Strafer-Nav-RLDepth-Subgoal-Robust-v0` | depth policy | ProcRoom | Robust | subgoal | 3,619 |
| RL | `Isaac-Strafer-Nav-RLNoCam-v0` | none | ProcRoom | Realistic | goal | 19 |
| RL | `Isaac-Strafer-Nav-RLNoCam-Subgoal-Real-v0` | none | ProcRoom | Realistic | subgoal | 19 |
| RL | `Isaac-Strafer-Nav-RLNoCam-Subgoal-Robust-v0` | none | ProcRoom | Robust | subgoal | 19 |
| RL | `Isaac-Strafer-Nav-RLNoCam-Subgoal-Robust-GRU-v0` | none (recurrent runner) | ProcRoom | Robust | subgoal | 19 |
| Capture | `Isaac-Strafer-Nav-Capture-Teleop-v0` | rgb_full (default) | Infinigen | Realistic | goal | — |
| Capture | `Isaac-Strafer-Nav-Capture-Bridge-v0` | rgb_full+depth_full+depth_policy (default) | Infinigen | Realistic | goal | — |
| Capture | `Isaac-Strafer-Nav-Capture-Bridge-ProcRoom-v0` | rgb_full+depth_full+depth_policy (default) | ProcRoom | Realistic | goal | — |
| Capture | `Isaac-Strafer-Nav-Capture-Coverage-v0` | rgb_full+depth_full (default) | Infinigen | Realistic | goal | — |

Each RL ID but the GRU one has a `-Play-v0` twin for evaluation (fewer envs),
e.g. `Isaac-Strafer-Nav-RLDepth-Subgoal-Robust-Play-v0`; the GRU arm's is
`Isaac-Strafer-Nav-RLNoCam-Subgoal-Real-Play-GRU-v0`. 20 IDs in all.

Every ProcRoom task builds the same room: 2.9 m walls, a ceiling on most
episodes, and furniture and clutter by a level drawn at each reset. The sensor
stack only adds cameras.

### Observation vector (15-19D proprioceptive base, optionally + depth + RGB)

| Component | Dims | Source |
|---|---|---|
| IMU linear acceleration | 3 | D555 BMI055 accelerometer |
| IMU angular velocity | 3 | D555 BMI055 gyroscope |
| Wheel encoder velocities | 4 | GoBilda 5203 (537.7 PPR) |
| Goal position (relative) | 2 | `(x, y)` in robot frame |
| Goal distance | 1 | Euclidean to goal |
| Goal heading | 1 | Angular error |
| Body velocity | 2 | `(vx, vy)` |
| Last action | 3 | Previous `[vx, vy, omega]` |
| Depth image (optional) | 3,600 | D555 depth, reduced to the 80×45 policy grid, normalized |
| RGB image (optional) | 691,200 | the policy camera's 640×360×3 render, unreduced, in [0, 1]; no registered ID observes it |

### Sim-to-real contract presets

The realism tier, `ideal` (nothing), `real` (the realistic tier) or `robust`, sets every perturbation training applies to
the actuation, the sensors and the world. The action term, the sensor noise and the subgoal-frame drift come from the
contracts in `tasks/navigation/sim_real_cfg.py`; the world's draws, the motor strength, the mount angle and the
lookahead bands are per-tier values in `tasks/navigation/strafer_env_cfg.py`. What each
perturbation models on the deployed robot, its value per tier and its basis are in
[`docs/context/training-realism.md`](../../docs/context/training-realism.md).

The interim actuator and sensor tuning guide is [`docs/guides/SIM_TO_REAL_TUNING_GUIDE.md`](../../docs/guides/SIM_TO_REAL_TUNING_GUIDE.md).

### Policy I/O contract

Lives in `strafer_shared.policy_interface` — the single source of truth for how observations are assembled and actions are interpreted on both the sim and real sides.

```python
PolicyVariant.NOCAM   # 19 dims, proprioceptive only
PolicyVariant.DEPTH   # 3,619 dims, + depth (19 + 80×45)
# NOCAM_SUBGOAL (19) and DEPTH_SUBGOAL (3,619) share these layouts; no variant carries RGB.

assemble_observation(raw, variant)    # normalize + concatenate raw sensor values
interpret_action(action)               # [-1, 1] → physical (vx, vy, omega)
load_policy(path, variant)             # .pt / .onnx → callable
```

If the Isaac-side observation layout changes, `strafer_shared.policy_interface` is the file that changes — never local one-off logic in the Jetson runtime.

### Scripts and tools inventory

Grouped by the placement rule (see
[`conventions.md` → Script and tool placement](../../docs/context/conventions.md#script-and-tool-placement)):
runnable scripts under `scripts/`, importable modules under
`strafer_lab.tools.*`, deprecated code under a sibling `retired/`.

**Runnable entry points** (`source/strafer_lab/scripts/`, launched via `$ISAACLAB -p <path>`):

| Path | Purpose | Runtime |
|---|---|---|
| `scripts/train_strafer_navigation.py` | PPO training wrapper with video capture, resume, headless. Writes `train_manifest.json` into the run directory at its start: the task ID, the git SHA and a dirty flag, the seed, env count and iterations, the wheel frame the weights trained in (none where any earlier leg records none), the command line, and the resume chain back to the first leg. A warm start keeps the wheel frame only if `--resume` names the checkpoint inside the source's run directory, beside its manifest; a copied checkpoint leaves it unknown, and the policy's export then carries no `wheel_frame` | IsaacLab |
| `scripts/play_strafer_navigation.py` | Inference rollout from a checkpoint *or* an exported `.pt` (via `--policy`) — headed in the Kit viewport or headless with MP4 capture. `--record` writes a ProcRoom rollout's drives for `film_drives.py` | IsaacLab |
| `scripts/film_drives.py` | Redraw recorded drives as an MP4: the room from behind the robot, a map, the state and the policy's depth picture, for the drives chosen by turning, by how they ended or by number | Isaac Lab's Python (no Kit) |
| `scripts/eval_cadence_emulation.py` | Closed-loop evaluation of a checkpoint under an emulated inference cadence — per-env schedules of held ticks (no inference, previous action re-issued, recurrent state frozen) and duplicate-depth ticks, scored on completion, along-track progress, and signed direction offset. Several profiles per session; `--profile measured` replays a temporal profile out of an inference-node observation dump | IsaacLab |
| `scripts/test_strafer_env.py` | Motion-pattern smoke test (forward / strafe / rotate / circle / figure8) | IsaacLab |
| `scripts/export_policy.py` | Convert an rsl_rl checkpoint to a deployable TorchScript `.pt` + (where supported) ONNX `.onnx`. Round-trips the artifact through `strafer_shared.policy_interface.load_policy()` and refuses to write if the deterministic-mean head wasn't frozen. Emits a JSON sidecar with variant, dimensions, source checkpoint, repo SHA, ONNX opset and the ONNX file's sha256 (`model_sha256`), `is_recurrent`, `trained_period_s`, the export env (`env_id`) and, from the checkpoint run's manifest, the training env (`training_env_id`) and the manifest's file name (`training_manifest`), both `null` where the run wrote none, and the wheel frame the weights trained in (`wheel_frame`), left out where the manifest vouches for none | IsaacLab |
| `scripts/benchmark_policy.py` | Median / p95 / p99 inference-latency stats on an exported artifact. Accepts an ONNX execution-provider preference list so the Jetson lane can record TRT-EP latency after rsync | pure-Python |
| `scripts/capture.py` | Unified harness data-capture entry point (`--driver × --mission-source` cross-product). Wires `(teleop, scene-metadata)` via `scripts/teleop_capture.py`, `(bridge, scene-metadata)` / `(bridge, queue)` via `scripts/run_sim_in_the_loop.py --mode harness`, and `(scripted, coverage)` via `scripts/coverage_capture.py`; the scripted `queue` / `captioner` cells raise `NotImplementedError` until those mission sources ship | Isaac Sim (drivers); pure-Python for argv validation |
| `scripts/teleop_capture.py` | In-process Isaac Lab teleop driver. Boots `AppLauncher`, loads `Isaac-Strafer-Nav-Capture-Teleop-v0`, reads gamepad, drives `env.step()`, and writes a LeRobot v3 dataset via `StraferLeRobotWriter` | Isaac Sim, pygame, lerobot |
| `scripts/coverage_capture.py` | In-process scripted coverage driver — the bulk-capture default. Boots `AppLauncher`, runs the trained RL subgoal-follower (`policy_interface.load_policy`) along a deterministic geometric coverage plan (`tools/coverage_plan.py`: every room visited from spread approach headings), and records a LeRobot v3 dataset with detections + the realized-mount-quat column + the embedded `scene_metadata` sidecar. The diverse same-place / different-heading views are the training signal, not goal-reaching demos | Isaac Sim, lerobot, torch |
| `scripts/run_sim_in_the_loop.py` | Launch Isaac Sim with the ROS 2 bridge in `--mode bridge` (manual Nav2 drive) or `--mode harness` (walks scene-metadata targets or a `mission_queue.yaml` through the Jetson autonomy stack and records a LeRobot v3 dataset with detections + optional `--inject-bad-grounding` hard negatives) | Isaac Sim, `isaacsim.ros2.bridge`, lerobot, Jetson on LAN |
| `scripts/bridge_harness_smoke.py` | Jetson-free Kit smoke of the bridge harness capture path: scripted-`/cmd_vel` sweep through the real harness + recorder + `StraferLeRobotWriter` (detections on), then asserts the round-tripped dataset (episodes/frames, depth sidecars, detections vocab, discard path). `make harness-smoke`. Does **not** exercise the ROS publishers or the live executor | Isaac Sim, lerobot |
| `scripts/collect_demos.py` | Gamepad teleop recorder — writes one HDF5 group per episode (`obs` / `actions` / `rewards`). No training entry point reads this format today; demo-driven training consumes the teleop driver's LeRobot datasets instead. Shares the family-aware reader at `strafer_lab.tools.gamepad_reader` with the harness teleop driver | Isaac Sim |
| `scripts/roller_bounce_probe.py` | Headless mecanum-roller contact diagnostic: spins in place across wheel speeds and logs chassis-z to quantify the high-yaw bounce. Exposes `--sim-hz` + PhysX solver knobs | IsaacLab |
| `scripts/ceiling_sidedness_probe.py` | Headless one-way-ceiling check on the procedural rooms: records the policy camera's depth and RGB from inside the room plus an overhead camera's ceiling pixel share, with `--ceiling` / `--face-culling` arms for the geometry and the RTX culling switch separately. `--compare` reads two recordings back with no Kit boot. The answer is renderer-build-specific — re-run it on an RTX / Isaac Sim upgrade | IsaacLab |
| `scripts/prep_room_usds.py` | Orchestrate Infinigen scene generation (`generate`, `ingest`, `presets` subcommands) | IsaacLab + `INFINIGEN_ROOT`, `STRAFER_INFINIGEN_PYTHON` |
| `scripts/postprocess_scene_usd.py` | Bake colliders + ceiling-light emitters into an Infinigen-exported USDC (called by `prep_room_usds.py`, or run manually) | IsaacLab (`pxr`) |
| `scripts/generate_scenes_metadata.py` | Walk `Assets/generated/scenes/` and author the combined `scenes_metadata.json` with per-scene spawn points + floor top Z | IsaacLab (`pxr`) |
| `scripts/extract_scene_metadata.py` | Build per-scene metadata (rooms, polygons, semantic tags, relations) and embed it in the scene USD's root-prim `customData`; apply `UsdSemantics` detection labels (non-structural classes) + `semanticLabel` provenance attrs. `--from-usd` (prim-name parse) runs under `$ISAACLAB -p` (Kit, for the semantics schema); `--blend` builds the dict in Blender | `pxr` + Kit (`$ISAACLAB`); `--blend` path: `bpy` |
| `scripts/validate_scene_connectivity.py` | Generate the scene's occupancy grid (occupancy-map extension → cached `<scene>/occupancy.npy`), verify room-to-room reachability with the shared grid planner, force doors open, and merge the verified `connectivity[]` graph + `multi_story` flag into the USD `customData` (called by `prep_room_usds.py`, or run manually). `--rasterize-fallback` if the omap extension is unavailable | Kit (`$ISAACLAB`, `isaacsim.asset.gen.omap`) |
| `scripts/measure_path_statistics.py` | Baseline `tools/path_statistics.py` over procedural rooms and the scanned-scene corpus in one run: turn density / tortuosity / bending fraction, aperture-threading fraction with the threshold derived from the reference distribution's body, group-resampled intervals. `--arm` re-ranges a generator kwarg to compare arms | numpy + torch (no Kit) |
| `scripts/build_mission_corpus.py` | Run the offline mission generator across scenes + seeds into a `mission_queue.yaml` corpus: per-scene `data/mission_queues/<scene>/queue.yaml` + unioned `corpus.yaml`, cached + round-trip-checked. `--mode {endpoint,path-shape,mixed}`; the LLM waypoint / paraphrase / VLM start-frame-grounding passes are opt-in (`--use-planner-llm` / `--use-paraphrase-llm` / `--ground-start-frame`), model-free otherwise | `pxr` + numpy (no Kit) |

**One-shot asset authoring** (`source/strafer_lab/scripts/asset_authoring/`, run by hand to (re)build or inspect the robot/asset USD):

| Path | Purpose |
|---|---|
| `scripts/asset_authoring/setup_physics.py` | Author PhysX collision + articulation roots + masses onto the robot USD |
| `scripts/asset_authoring/collapse_redundant_xforms.py` | Collapse redundant single-child Xform/Scope prims while preserving world transforms |
| `scripts/asset_authoring/inspect_robot_prim_layout.py` | Dump a tree view of the robot prim hierarchy + basic physics flags |
| `scripts/asset_authoring/run_empty_lab.py` | Launch an empty Isaac Lab world (asset staging / smoke) |

**Runtime helpers** (`strafer_lab.tools.*`, plain Python, no Isaac Sim):

| Module | Exports |
|---|---|
| `scene_metadata_reader` | `load(scene_usd)` — the single `pxr` touch-point that reads a scene's embedded `customData` metadata (hard-fails when absent); `write_custom_data`, `metadata_hash` |
| `scene_labels` | `iter_rooms`, `iter_objects`, `get_scene_label_set_from_data`, `get_room_at_position`, `get_objects_in_room` (pure-data) + `get_scene_metadata`/`get_scene_label_set` (read a scene USD) — typed accessors over a scene's embedded metadata |
| `scene_connectivity` | `occupancy_to_free_space` (the shared cached-occupancy → planner adapter: invert + robot-radius disc inflation), `compute_connectivity` (verified room graph via `plan_path`), `load_occupancy`/`save_occupancy`, `is_multi_story`, `is_multi_room_incompatible` — numpy-only, consumed by `validate_scene_connectivity.py` and the other Infinigen path-planning consumers |
| `path_statistics` | `turn_density`, `waypoint_clearance`, `arc_fraction_below`, `path_statistics`, `sample_endpoint_pairs`, `plan_over_pairs`, `summarize`, `bootstrap_gates`, `threshold_from_body` — corridor-curvature and aperture-threading statistics over planned paths, with the resolution / inflation-radius / arc-length corrections that make two occupancy sources comparable. Numpy-only, consumes `plan_path` unmodified. Run via `scripts/measure_path_statistics.py` |
| `spatial_description` | `SpatialDescriptionBuilder`, `quat_to_yaw`, `classify_region`, `classify_bearing` — Stage-1 factual spatial relations |
| `bbox_extractor` | `ReplicatorBboxExtractor`, `parse_bbox_data`, `DetectedBbox` — wraps Replicator's `bounding_box_2d_tight` annotator |
| `mission_queue` | `load_mission_queue`, `QueueMissionRow`, `queue_row_to_mission_spec` — `mission_queue.yaml` parser for the `queue` mission source |
| `build_mission_queue` | `build_mission_queue`, `load_scene_inputs`, `GeneratorConfig`, `SceneInputs` — the canonical `mission_queue.yaml` producer: connectivity-gated free-text missions with oracle waypoints (via the shared `plan_path`), pluggable LLM/VLM passes, cache keys. Run via `scripts/build_mission_corpus.py` |
| `grounding_injection` | `plan_injection`, `InjectionPlan`, `resolve_target_room_idx` — hard-negative goal perturbation for `--inject-bad-grounding` |
| `infinigen_label_parser` | Infinigen-specific semantic label normalization |
| `train_manifest` | `build_train_manifest`, `write_train_manifest`, `read_manifest_for_checkpoint`, `resume_chain`, `code_revision` — the training run's `train_manifest.json` (Kit-free) |
| `drive_record` | `DriveRecorder`, `read_drives`, `Drive` — the record of a ProcRoom rollout's drives, one `.npz` whose columns the module documents |
| `command_overlay` | `CommandOverlay`, `draw_command`, `draw_robot`, `project` — draws the goal, rolling subgoal and planned path, and the robot's footprint, onto recorded video frames from the command state and the robot pose. The command terms create no scene geometry, so no camera renders them; `play`, `train` and `test_strafer_env` wrap `RecordVideo` with it |

**Deprecated** (`scripts/retired/`, `tools/retired/`) — retained for reference / mining, **not imported or invoked by any live entry point**; each is deleted when its successor ships:

| Path | Superseded by |
|---|---|
| `scripts/retired/generate_descriptions.py` | the captioner mission source of `scripts/capture.py` (not built) |
| `scripts/retired/prepare_vlm_finetune_data.py` | direct LeRobot v3 loading |
| `scripts/retired/finetune_clip.py` | a co-trained, retrieval-augmented multi-task recipe (not built) |
| `tools/retired/dataset_export.py` | direct LeRobot v3 loading |

**Isaac Sim subpackages** (require Kit runtime):

| Subpackage | Purpose |
|---|---|
| `strafer_lab.assets` | `ArticulationCfg` for the Strafer robot + D555 camera configs |
| `strafer_lab.tasks.navigation` | Environment configs, MDP components (actions, observations, rewards, terminations, events, curriculums, commands), agent configs |
| `strafer_lab.bridge` | ROS 2 bridge config + OmniGraph builder |
| `strafer_lab.sim_in_the_loop` | Harness + runtime adapters + mission generator |

## Install

### Linux (aarch64 or x86_64)

`strafer_lab` runs in a conda env carrying Isaac Sim 6 and Isaac Lab
`v3.0.0-beta2.patch1`, paired with a clone of Isaac Lab at that tag. `.env` names
the pair (`CONDA_ENV`, `ISAACLAB`); everything below refers to it by role.

The order of the steps is part of the recipe, and each step's comment names the
hazard it avoids. Run them in order.

**Prereqs**, as audited on each architecture:

| Architecture | OS | NVIDIA driver | CUDA |
|---|---|---|---|
| aarch64 | DGX OS 7.5.0 with the 7.6.0 update: Ubuntu 24.04.5 LTS | 580.196.07 | 13.0.3 at `/usr/local/cuda-13.0` |
| x86_64 | Ubuntu 24.04.5 LTS | 580.196.07 | no system toolkit; the env's pip packages carry the CUDA 13 runtime |

Both build the env on Python 3.12 (Isaac Sim 6 requires `==3.12.*`), with
conda from Miniforge (conda-forge, so no Anaconda terms of service to accept) at
`~/miniconda3`, the Makefile's default `CONDA_ROOT`.

```bash
# nlopt, quadprog and imgui-bundle build from source on aarch64. isaaclab.sh
# installs most of this itself via apt; doing it first keeps the build
# non-interactive. ffmpeg: torchcodec, LeRobotDataset's video decoder, loads a
# system FFmpeg (4 to 9).
sudo apt-get install -y cmake swig build-essential python3.12-dev \
  libx11-dev libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev \
  libxkbcommon-dev libgl1-mesa-dev libopengl-dev libglx-dev ffmpeg
```

**x86_64.** The recipe needs three changes on x86_64, none of which aarch64
needs:

- Steps 3 and 11 add `--extra-index-url https://pypi.org/simple`. Under the
  constraint file (`PIP_CONSTRAINT`, below) the cu130 index alone cannot satisfy
  every pin on x86_64: step 3 needs `Jinja2` 3.1.5, and that index carries only
  3.1.6 there. The `+cu130` wheels still come from the cu130 index, the only one
  that has them.
- `PIP_CONSTRAINT` names a copy of the constraint file without its
  `nlopt==2.6.2` line, so rule 2's convergence reads the copy too. That pin is
  Isaac Lab's aarch64 workaround; PyPI has 2.6.2 only as source, whose build
  fails on x86_64, so the 2.11.0 wheel that step 6 installs stays. Nothing in
  this repository imports nlopt.
- After step 12, the CUDA 12 libraries that step 6 leaves behind are removed.
  Its transient torch 2.10.0 brings 15 `nvidia-*-cu12` packages; four share
  library files with their CUDA 13 counterparts, and NCCL's copy of
  `nvidia/nccl/lib/libnccl.so.2` stops torch importing
  (`undefined symbol: ncclDevCommDestroy`). Uninstall the 15, then
  force-reinstall `nvidia-cudnn-cu13`, `nvidia-cusparselt-cu13`,
  `nvidia-nccl-cu13` and `nvidia-nvshmem-cu13` with `--no-deps` at their pinned
  versions. `pip list | grep -- -cu12` then prints nothing, as on aarch64.

The x86_64 environment also holds eight distributions that the aarch64 one
lacks and the constraint file does not list: Isaac Lab requires `usd-core`,
`pytetwild`, `isaacteleop` and `dex-retargeting` on x86_64 only, and step 6
installs them with four of their dependencies. All eight stay.

**Build.** `$ENV` is the name you gave `CONDA_ENV`; `$CLONE` the path in
`ISAACLAB`.

```bash
# 1. Isaac Lab at the tag. Detached HEAD is expected.
git clone git@github.com:isaac-sim/IsaacLab.git "$CLONE"
git -C "$CLONE" checkout v3.0.0-beta2.patch1

# 2. The env.
conda create -n "$ENV" python=3.12 -y
conda activate "$ENV"

# 3. CUDA torch first, so the Isaac Sim install resolves against it.
pip install --index-url https://download.pytorch.org/whl/cu130 \
  torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0

# 4. Isaac Sim, pinned. Not via `isaaclab.sh --install isaacsim`, which asks for
#    `isaacsim[all]>=6.0.0` and pins neither the version nor `extscache`.
pip install "isaacsim[all,extscache]==6.0.1.0" --extra-index-url https://pypi.nvidia.com

# 5. Isaac Sim's resolver may move torch; force the CUDA build back.
#    --no-deps, or pip re-resolves the whole closure off the cu130 index.
pip install --force-reinstall --no-deps \
  --index-url https://download.pytorch.org/whl/cu130 \
  torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0

# 6. Isaac Lab's editables and extras. `--install rsl_rl` no longer exists: an
#    unknown token only warns, so a stale command installs nothing and looks
#    fine. The `rl` extra is skipped deliberately — it pins rsl-rl-lib==5.0.1.
cd "$CLONE" && ./isaaclab.sh --install mimic,newton,visualizer

# 7. rsl-rl at the version this stack needs, and the onnxscript floor that
#    matters (0.6.2 is an export hazard on aarch64).
pip install rsl-rl-lib==5.4.2 "onnxscript>=0.7.1"

# 8. The strafer packages. strafer_lab needs --no-build-isolation: a transitive
#    (flatdict) uses legacy pkg_resources.
cd ~/Workspace/Sim2RealLab
source env_setup.sh          # exports the libgomp LD_PRELOAD Isaac Lab needs
pip install -e source/strafer_shared
pip install --no-build-isolation -e source/strafer_lab

# 9. lerobot for the harness writer, --no-deps so its bounds cannot drag the
#    pinned stack backwards, then only the runtime deps the writer uses.
pip install --no-deps lerobot==0.5.1
pip install "datasets>=4.0.0,<5.0.0" "av>=15.0.0,<16.0.0" "jsonlines>=4.0.0,<5.0.0"

# 10. THE TORCH PIN GOES LAST. Step 6 downgrades torch to 2.10 and uninstalls
#     torchaudio without putting it back — see the hazard note below.
pip install --no-deps --index-url https://download.pytorch.org/whl/cu130 \
  torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0

# 11. The torch 2.10 leg pulled cuDNN back; --no-deps above does not lift it.
pip install --index-url https://download.pytorch.org/whl/cu130 \
  nvidia-cudnn-cu13==9.19.0.56

# 12. Remaining pins.
pip install onnxruntime==1.25.1   # without it 15 tests skip silently
pip install packaging==26.0       # step 6 pins it down to 23.2
# torchcodec from PyPI, forced: the cu130 index carries a +cu130 build that also
# satisfies ==0.16.0, so an earlier step may already have left that one in place
# and a plain install would consider the requirement met.
pip install --force-reinstall --no-deps --index-url https://pypi.org/simple \
  torchcodec==0.16.0
pip install py-spy==0.4.2
```

**`isaaclab.sh --install` is not idempotent.** It re-pins torch to 2.10 and
uninstalls `torchaudio` without reinstalling it, on *every* invocation — twice
per run, so the second pass logs "already installed" and the log looks clean.
Re-run steps 10–11 after any later `--install`, or do not invoke it again.

**EULA.** The marker is
`$CONDA_PREFIX/lib/python3.12/site-packages/isaacsim/kit/EULA_ACCEPTED`, written
by an interactive first boot. Accept it that way; do not set
`OMNI_KIT_ACCEPT_EULA`.

**Kit-app modification.** Remove the telemetry extension from the clone — a
pristine boot leaves an `omni.telemetry.transmitter` process resident with
`enableAnonymousData=true`. This is a privacy decision, not a fix; it is
machine-local, and the clone is not tracked by this repository.

```bash
cd "$CLONE" && sed -i '/^"omni\.kit\.telemetry" = {}$/d' \
  apps/isaaclab.python.kit apps/isaaclab.python.headless.kit
```

The `omni.kit.pip_archive` shim that the earlier clone carried is obsolete — a
pristine clone boots. Do not reapply it.

**Verify.**

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# 2.11.0+cu130 True
python -c "import torch, lerobot; print(lerobot.__version__)"        # 0.5.1
python -c "import isaaclab, strafer_lab; print(isaaclab.__file__, strafer_lab.__file__)"

# No duplicate dist-info — two versions of one package is how an earlier env
# ended up reporting the wrong isaaclab version. Expect no output.
ls $CONDA_PREFIX/lib/python3.12/site-packages | grep dist-info \
  | sed 's/-[0-9].*//' | sort | uniq -d
```

`pip check` is not a usable gate here — it reports findings that are the ordinary
consequence of the `--no-deps` and pinned steps above. `packaging` in particular
is an unsatisfiable three-way (`isaacsim-core` wants `==26.0`, `isaaclab_rl`
`<24`, `lerobot` `>=24.2,<26.0`); 26.0 is the deliberate choice and pip will keep
printing the other two. Do not "fix" it.

**Reproducing this exact set.** The commands above pin about fifteen packages;
the rest are whatever the resolver returns on the day.
[`constraints-isaac-lab.txt`](constraints-isaac-lab.txt) holds
the resolved versions of the environment this stack was validated in. Three
rules make it work, and none of them is optional:

```bash
export PIP_CONSTRAINT=$PWD/source/strafer_lab/constraints-isaac-lab.txt
```

1. **Every step needs the cu130 index reachable**, not just the torch steps. The
   torch pin carries a local version label (`+cu130`) that exists on no other
   index, so any step that resolves torch — which is most of them, directly or
   transitively — fails with "no matching distributions" without
   `--extra-index-url https://download.pytorch.org/whl/cu130`.
2. **Step 6 runs unconstrained**, then converges `--no-deps`. It installs
   `torch==2.10.0`, which the constraint forbids; and the convergence must not
   re-resolve, or it fails on the same inconsistency described in rule 3:

   ```bash
   env -u PIP_CONSTRAINT ./isaaclab.sh --install mimic,newton,visualizer
   pip install --no-deps --index-url https://pypi.org/simple \
       --extra-index-url https://download.pytorch.org/whl/cu130 \
       -r <(grep -E '^[A-Za-z0-9._-]+==' "$PIP_CONSTRAINT")
   ```

   `--no-deps` is what makes this work: it sets each package to its pinned
   version without asking whether the set resolves jointly, which is the same
   thing the recipe's own ordering does one step at a time.
3. **Four packages are not in the file and must not be added.** `coverage`,
   `packaging`, `psutil` and `websockets` end up at versions that a package
   installed earlier pins against — `isaacsim-kernel` requires `coverage==7.4.4`,
   `psutil==5.9.8`, `websockets==12.0`, and `isaaclab_rl` requires
   `packaging<24`. The recipe reaches the final versions because a later
   `pip install` may override an already-installed package's pin; a constrained
   resolve may not, and refuses outright. This is the same inconsistency that
   makes `pip check` unusable as a gate here, seen from the other side. Their
   final versions come from the recipe's own ordering, which is why they need no
   constraint.

This was run on aarch64: the recipe above, with these three rules, built from an
empty conda env into **300 distributions with all 282 pinned versions
identical** to the environment the constraints came from — the only difference
being the two editable lines, which carry the working-tree revision rather than
an environment fact.

**aarch64 limitations** (Isaac Sim's aarch64 build): no SkillGen, no OpenXR, no
JAX-GPU, no Livestream — none affect `strafer_lab`. `nvidia-smi` reports VRAM as
`[N/A]` because the GPU shares unified memory with the CPU; watch `free -h` for
memory pressure at high `--num_envs` instead.

For the Infinigen-only conda env (`env_infinigen`, aarch64 source-built
`bpy==4.2.0`), see the `README.md` in the sibling `~/Workspace/blender-build/`
directory — those artifacts are machine-specific and live outside this repo.


### Windows workstation

```powershell
# From the workspace root, with the Isaac Lab venv active
& C:\Workspace\venv_isaac\Scripts\Activate.ps1
cd C:\Workspace
python -m pip install -e source/strafer_lab source/strafer_shared
```

Three environments partition the off-robot stack — the Isaac Sim / Isaac Lab
conda env (this package), `.venv_vlm` (the VLM + planner services), and
`env_infinigen` (scene-gen, Python 3.11). `isaacsim-core` pins torch to an exact
version, so the Isaac Lab env's torch is not free to move at all; `.venv_vlm`
tracks its own. The two currently share a torch minor and differ only in the
CUDA build.
The full table, the hosts that carry each, the why-separate rationale, and each
recreate recipe live in
[`repo-topology.md` → Python environments](../../docs/context/repo-topology.md#python-environments).

## Run

### List registered environments

```bash
python -c "import strafer_lab; import gymnasium as gym; \
  print([e for e in gym.envs.registry if 'Strafer' in e])"
```

### Train a PPO policy (sim host, Linux)

```bash
cd ~/Workspace/Sim2RealLab

# NoCam Realistic (19 obs dims, fastest; recommended first run)
../IsaacLab/isaaclab.sh -p source/strafer_lab/scripts/train_strafer_navigation.py \
    --env Isaac-Strafer-Nav-RLNoCam-v0 --num_envs 512 --headless

# Depth Realistic (3,619 obs dims; cameras auto-enabled)
../IsaacLab/isaaclab.sh -p source/strafer_lab/scripts/train_strafer_navigation.py \
    --env Isaac-Strafer-Nav-RLDepth-Real-v0 --num_envs 32 --headless

# Full Realistic
../IsaacLab/isaaclab.sh -p source/strafer_lab/scripts/train_strafer_navigation.py \
    --env Isaac-Strafer-Nav-RLDepth-Real-v0 --num_envs 32 --headless

# With video capture (overhead MP4 every 500 env steps)
../IsaacLab/isaaclab.sh -p source/strafer_lab/scripts/train_strafer_navigation.py \
    --env Isaac-Strafer-Nav-RLDepth-Real-v0 \
    --num_envs 64 --max_iterations 3000 \
    --video --video_length 200 --video_interval 500 --headless

# Resume from checkpoint
../IsaacLab/isaaclab.sh -p source/strafer_lab/scripts/train_strafer_navigation.py \
    --env Isaac-Strafer-Nav-RLNoCam-v0 \
    --resume logs/rsl_rl/strafer_navigation/run_XXXXX/model_500.pt

# Release the depth policy's memory: go on from a checkpoint, and let the policy use it
../IsaacLab/isaaclab.sh -p source/strafer_lab/scripts/train_strafer_navigation.py \
    --env Isaac-Strafer-Nav-RLDepth-Subgoal-Robust-v0 --num_envs 96 --headless \
    --resume logs/rsl_rl/strafer_navigation/run_XXXXX/model_2000.pt --release_store
```

The depth policy has a memory of past camera views (`view_store.py`). Training holds it at first: the memory learns from a lesson of its own, which asks it what stands around the robot, and the policy drives as one without a memory. `--release_store` goes on from a checkpoint and lets the policy use the memory's answer. The first commands stay the same. From the first update on the reward teaches the policy how much of the answer to use, and the memory learns at a tenth of the policy's rate. A released run needs the option again at every resume, and without it the script refuses to train.

In the log, `Loss/store` is the memory's lesson and `Loss/store_surface` its second part alone. `Loss/store_older_skill` tells how well the memory knows what the camera showed before the steps of the update: 1 is exact, 0 is no better than always saying the average. `Loss/store_gradient` and `Loss/store_gradient_policy` are how hard the lesson and the reward pull on the memory. `Loss/length_store` is how much the answer adds to the policy's last layers, beside `Loss/length_unit` for the recurrent unit. It is 0 while the memory is held. Above 0 it shows that the memory has been released, not that it helps: chance alone opens it a part of the way.

Windows equivalents use `.\IsaacLab\isaaclab.bat` and the `C:\Workspace` paths. Checkpoints land in `logs/rsl_rl/strafer_navigation/run_<timestamp>/`, beside the run's `train_manifest.json`. TensorBoard:

```bash
tensorboard --logdir logs/rsl_rl/strafer_navigation
```

### Evaluate a policy

```bash
../IsaacLab/isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
    --task Isaac-Strafer-Nav-RLNoCam-Play-v0 --num_envs 50
```

Fast-path gym evaluation (no ROS overhead):

```python
from strafer_shared.policy_interface import load_policy, PolicyVariant
import gymnasium as gym, strafer_lab

env = gym.make("Isaac-Strafer-Nav-RLNoCam-v0", num_envs=1)
policy = load_policy("logs/best_model.pt", PolicyVariant.NOCAM)
obs, info = env.reset()
done = False
while not done:
    action = policy(obs)
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
env.close()
```

### Synthetic-data pipeline

```bash
# 1. Generate Infinigen scenes — embeds metadata + UsdSemantics labels into
#    each USD (so the scene is capture-ready); needs $ISAACLAB set
python scripts/prep_room_usds.py generate --quality high \
    --num-scenes 1 --output Assets/generated/scenes

# 2. (only for a pre-existing/bare USD) re-author the embedded metadata
$ISAACLAB -p scripts/extract_scene_metadata.py \
    --from-usd --usd Assets/generated/scenes/<scene>.usdc

# 3. Collect teleop perception data via the harness entry point (requires Isaac Sim)
isaaclab -p source/strafer_lab/scripts/capture.py \
    --driver teleop --mission-source scene-metadata \
    --scene scene_001 \
    --output data/sim_in_the_loop/scene_001 \
    --fps 8

# 4. Capture through the autonomy stack as a side effect of
#    integration testing (requires the Jetson stack on the LAN)
isaaclab -p source/strafer_lab/scripts/capture.py \
    --driver bridge --mission-source scene-metadata \
    --scene scene_001 \
    --output data/sim_in_the_loop/scene_001 \
    --headless --enable_cameras

# 5. THE BULK-CAPTURE DEFAULT — diverse-perspective coverage sweep driven by
#    the trained RL subgoal-follower (every room visited from spread headings).
#    Teleop (step 3, annotator) and bridge (step 4, Jetson-in-loop) are the
#    non-bulk paths. Checkpoint is an exported artifact from export_policy.py.
isaaclab -p source/strafer_lab/scripts/capture.py \
    --driver scripted --mission-source coverage \
    --scene scene_001 \
    --output data/sim_in_the_loop/scene_001 \
    --policy-variant nocam_subgoal \
    --checkpoint models/strafer_nocam_subgoal.pt \
    --headless --enable_cameras
```

Downstream fine-tunes load the captured LeRobot v3 dataset directly
(HF `LeRobotDataset` + the `lerobot_depth` / `lerobot_detections` /
`read_strafer_episodes` helpers). The legacy description → CSV → SFT
prep chain lives under `scripts/retired/` for reference only.

### Sim-in-the-loop bridge / harness

```bash
source env_setup.sh

# Manual / Nav2 mode: the sim host publishes simulated sensors, the Jetson drives via Nav2
isaaclab -p source/strafer_lab/scripts/run_sim_in_the_loop.py

# LeRobot v3 dataset capture (harness submits missions to the Jetson;
# preferred front door is capture.py --driver bridge, which dispatches here)
isaaclab -p source/strafer_lab/scripts/run_sim_in_the_loop.py \
    --mode harness --headless --enable_cameras \
    --scene-name kitchen_01 \
    --output data/sim_in_the_loop/kitchen_01
```

Jetson side (either mode) launches `bringup_sim_in_the_loop.launch.py` from [`strafer_ros`](../strafer_ros/README.md).

## Design

**Simulation is the source of truth for physics, noise, and observation layout.** Every constant the real robot uses (wheel radius, PID, encoder PPR, velocity limits) lives in `strafer_shared.constants` and is imported by both sides. The sim-to-real "envelope" is the `Realistic` / `Robust` preset — if the real hardware falls within that envelope, the policy transfers.

**Four-layer actuator pipeline models real-world imperfections.** Command delay (USB serial latency) → command hold (a control step that publishes nothing, so the chassis re-executes its last command) → slew rate limiting (motor + gearbox inertia) → first-order motor dynamics filter (combined electrical + mechanical τ). The motor lag is the single most important sim-to-real parameter; its trained value per tier is in [`docs/context/training-realism.md`](../../docs/context/training-realism.md). Delay and hold are different failure modes: a delay shifts a command in time, a hold repeats it.

**The policy contract is hermetic.** `strafer_shared.policy_interface.assemble_observation()` and `interpret_action()` are the only places observations and actions cross the boundary between Python / NumPy and the policy's `[-1, 1]` tensor space. The gym environment and the ROS inference node both go through them, never around them.

**Fine-tune data stays separate from fine-tune target.** The 4-stage description pipeline uses Qwen2.5-VL-7B loaded standalone via `transformers.AutoModelForVision2Seq` — it does NOT call the 3B `strafer_vlm` service. Feeding the fine-tune target's own outputs back as training data causes collapse.

**ProcRoom scenes are RL-only, never perception training.** Primitive-shape rooms (solid-color boxes, cylinders) do not transfer to real indoor environments for VLM / CLIP training. Every perception export excludes `scene_type == "procroom"`.

**`strafer_lab.tools.*` stays importable without Isaac Sim.** `__init__.py` swallows `ModuleNotFoundError` from `omni` / `pxr` when the Kit runtime is absent. This is why the synthetic-data pipeline runs from plain Python envs and why some tool tests live under `source/strafer_autonomy/tests/` (using a conftest stub).

**Isaac Sim ROS 2 bridge publishes on the real robot's topic names.** Sim-in-the-loop runs the Jetson autonomy stack against simulated sensors without any code changes in `strafer_ros` or `strafer_autonomy`. That only works because the bridge preserves topic names, frame IDs, and sensor-msg shapes.

**`AppLauncher` must boot before `import strafer_lab.tasks`.** Importing the task package transitively pulls `isaaclab.managers`, which imports `omni.timeline`, which only exists after Kit boots. Scripts enforce this ordering; new scripts must follow the same rule.

## Testing

Both test trees run in the Isaac Lab conda env; the split is whether they boot Kit:

- **`test_sim/`** — env / sensor / reward / observation suites that need Isaac Sim. The root `test_sim/conftest.py` boots Kit headlessly once per session; use `run_tests.py` for clean output (direct pytest is drowned by Kit startup noise). The root conftest shuts Kit down after pytest has printed its summary, and a session that runs exits with pytest's status; one that never starts (a usage error, a failed session start) still exits 0, through Isaac Sim's own exit handler. A failing session ends before Kit releases its carb shared memory: `tools/kit_boot_watchdog.sh`, in front of every `run_tests.py` suite, clears dead owners' segments after a non-zero exit, and a raw pytest run outside it leaves one segment pair in `/dev/shm` per failing process.
- **`tests/`** — suites that run without booting Kit, foldered by intent:
  - **`tests/harness/`** — capture / writer / mission-picker / profiler tooling (lerobot + USD/`pxr`).
  - **`tests/policy_tooling/`** — `test_export_policy.py`, `test_load_policy.py`: the `.pt`/`.onnx` export and `strafer_shared.policy_interface` loader round-trips.
  - **`tests/contracts/`** — `test_action_clamp.py`, `test_obs_contract_parity.py`, `test_recurrent_contract_e2e.py`: the sim↔real boundary guards (action clamp, encoder-FK observation parity, recurrent hidden-state contract).

`tests/` imports `lerobot` / `pxr` / `warp` / `isaaclab_tasks` / `onnx`, all of which the Isaac Lab env already carries — so the whole pure-Python tree runs there (no separate `.venv_harness`).

```bash
# Everything strafer_lab (Kit suites + pure-Python), from the repo root
make test-lab

# Fast iteration — pure-Python tests/ only, no Kit boot (~seconds)
make test-lab-pure

# Kit suites directly, or a subset for fast iteration
$ISAACLAB -p source/strafer_lab/run_tests.py all
$ISAACLAB -p source/strafer_lab/run_tests.py noise_models depth_noise imu sensors
```

Available suites: `terminations`, `events`, `commands`, `observations`, `curriculums`, `rewards`, `sensors`, `actions`, `env`, `noise_models`, `depth_noise`, `imu`, `obs_dump`, `camera_jitter`, `camera_clock`, `command_markers`.

Full run takes ~30-45 min on an aarch64 sim host (noise_models alone is ~15 min). The wrapper runs suites that need process isolation (`depth_noise`, `rewards`, `imu`) in separate subprocesses because Isaac Sim's `SimulationContext` is a singleton.

Plain-Python tool tests run from `.venv_vlm` via the namespace stub:

```bash
python -m pytest source/strafer_autonomy/tests/test_scene_labels.py \
                 source/strafer_autonomy/tests/test_spatial_description.py \
                 source/strafer_autonomy/tests/test_dataset_export.py -v
```

## Deferred / known limitations

Open and deferred items are tracked in the task repository's deferred-work list
([`tasks-and-evidence.md`](../../docs/context/tasks-and-evidence.md)).

## References

- [`source/strafer_shared/`](../strafer_shared/) — authoritative physical constants, mecanum kinematics, policy I/O contract.
- [`source/strafer_ros/README.md`](../strafer_ros/README.md) — real-robot counterpart; consumes the same policy interface.
- [`source/strafer_autonomy/README.md`](../strafer_autonomy/README.md) — Jetson executor that sim-in-the-loop drives.
- [`source/strafer_vlm/README.md`](../strafer_vlm/README.md) — grounding service + LoRA fine-tuning tooling consuming datasets from this pipeline.
- [`docs/guides/SIM_TO_REAL_TUNING_GUIDE.md`](../../docs/guides/SIM_TO_REAL_TUNING_GUIDE.md) — deep-dive actuator / sensor alignment procedure pairing sim presets with hardware measurements.
- [`docs/archived/INTEGRATION_SIM_IN_THE_LOOP.md`](../../docs/archived/INTEGRATION_SIM_IN_THE_LOOP.md) — cross-host bridge runbook (archived, not maintained; Stage 2 covers the `make sim-bridge` smoke test).
