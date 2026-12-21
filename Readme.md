# Sim2RealLab — Strafer robot

Sim-to-real research platform for a GoBilda Strafer mecanum-drive robot: Isaac Lab training, Jetson ROS 2 runtime, off-robot VLM + LLM services, and a synthetic-data pipeline that turns procedurally-generated indoor scenes into fine-tune datasets.

Sim2RealLab is a multi-package monorepo. The same robot runs in
simulation and on real hardware because the two sides share one set of
physical constants, one mecanum kinematics implementation, and one
policy I/O contract (in `strafer_shared`). Natural-language commands
enter through a Jetson-local ROS action; an off-robot LLM planner
turns them into bounded skill sequences; the Jetson executor runs
those skills while a VLM grounds semantic targets and Nav2 handles
local motion. A sim-in-the-loop harness can replace the real robot with
Isaac Sim without changing any Jetson-side code.

<!-- TODO: Replace with the end-to-end demo (sim + real) once recorded.
     GitHub strips <video> in READMEs, so commit an animated GIF preview
     (docs/media/strafer_end_to_end_demo.gif) — make it from the mp4 with
     ffmpeg palettegen/paletteuse — then uncomment this block and remove this TODO.

     <p align="center">
       <img src="docs/media/strafer_end_to_end_demo.gif" alt="End-to-end: go to the X in sim and on real hardware" width="66%"/>
       <br/>
       <em>End-to-end: "go to the X" running in sim and on real hardware.</em>
     </p>
-->

<p align="center">
  <img src="docs/media/strafer_top.jpeg" alt="Strafer robot, top view" width="31%"/>
  <img src="docs/media/strafer_side.jpeg" alt="Strafer robot, side view" width="55%"/>
</p>

## What ships today

- **Autonomy pipeline operational end-to-end on real hardware** — natural-language missions run from the CLI through LLM planning, VLM grounding, goal projection, Nav2 navigation, and semantic-map arrival verification.
- **Ten mission intent types** compiled into bounded plans: `go_to_target`, `wait_by_target`, `go_to_targets`, `patrol`, `rotate`, `translate`, `describe`, `query`, `cancel`, `status`.
- **Fourteen executor skills** including the composite `scan_for_target` (rotate + ground loop), `explore_until_visible` (frontier-driven cross-room target discovery), `verify_arrival` (CLIP top-k ranking), `describe_scene`, and `query_environment`.
- **Agentic `POST /plan_with_grounding`** endpoint — planner pre-grounds targets via a co-located VLM call, saving one LAN image round-trip per mission.
- **Full Jetson ROS stack** — RoboClaw driver, RealSense D555 with relayed `*_sync` topics, RTAB-Map SLAM, Nav2 MPPI holonomic controller, goal projection service.
- **9 registered Isaac Lab environments** — three RL families (depth-real, depth-robust, no-cam), each with a `-Play` evaluation variant, plus three capture variants (teleop, bridge, coverage). Composed over sensor stack × scene source × realism; see [`strafer_lab` README](source/strafer_lab/README.md#contracts).
- **Synthetic-data pipeline** — Infinigen procedural scene generation, per-scene metadata embedded in the USD's `customData` with `UsdSemantics` detection labels, 4-stage description pipeline (programmatic spatial → Qwen2.5-VL-7B → ground-truth filter → human spot-check), OpenCLIP contrastive fine-tune with ONNX export, comprehensive VLM LoRA SFT data prep.
- **Isaac Sim ROS 2 bridge + sim-in-the-loop harness** — drive the Jetson autonomy stack against simulated sensors on the sim host without changing any Jetson code; capture reachability-labelled datasets from Jetson-driven missions.
- **Databricks Model Serving deployment path** — alternative to LAN HTTP for the planner + VLM services; executor swaps transport via env vars.

<p align="center">
  <img src="docs/media/detections_overlay_hero.gif" alt="Harness detection ground truth — labeled bounding boxes over Infinigen furniture during a 360-degree camera spin" width="66%"/>
  <br/>
  <em>Synthetic-data ground truth: the sim-in-the-loop harness boxing Infinigen furniture (chair, sofa, table, tv, microwave, …) via Replicator + USD semantics on a 360° camera spin. Structural surfaces (wall / floor / ceiling) are deliberately excluded so furniture isn't evicted from the truncated detections column.</em>
</p>

<p align="center">
  <img src="docs/media/strafer_isaac_lab_test_drive.gif" alt="Isaac Lab test drive on the Strafer USD" width="42%"/>
  &nbsp;
  <img src="docs/media/NOCAM_GOAL_FOLLOW.gif" alt="Trained NOCAM_SUBGOAL policy following a sim-planned path through a procedural room" width="42%"/>
  <br/>
  <em>Left: Isaac Lab test drive on the Strafer USD. Right: a trained <code>NOCAM_SUBGOAL</code> RL policy tracking a sim-planned path, proprioception only (no camera). Looping previews; full clips in <code>docs/media/</code>.</em>
</p>

<p align="center">
  <img src="docs/media/strafer_infinitygen_thumbnail.png" alt="Overhead view of a procedurally generated Infinigen apartment" width="55%"/>
  <br/>
  <em>A procedurally generated Infinigen apartment — one of the synthetic scenes the pipeline turns into labeled training data.</em>
</p>

## Role in the system

The repository is five packages plus shared interfaces, spread across the robot and the off-robot hosts:

| Package | Host | Responsibility | Deep dive |
|---|---|---|---|
| `strafer_lab` | Linux (aarch64 or x86_64) or Windows, with an NVIDIA GPU | Isaac Lab environments, PPO training, Infinigen scene generation, synthetic-data pipeline, Isaac Sim ROS 2 bridge, sim-in-the-loop harness | [README](source/strafer_lab/README.md) · [Install](source/strafer_lab/README.md#install) · [Run](source/strafer_lab/README.md#run) |
| `strafer_shared` | every host | Physical constants, mecanum kinematics, policy I/O contract (the sim-to-real boundary) | — (library; no install of its own) |
| `strafer_ros` | Jetson Orin NX | ROS 2 driver, perception, SLAM, Nav2, URDF, bringup launches, shared ROS interface types | [README](source/strafer_ros/README.md) · [Install](source/strafer_ros/README.md#install) · [Run](source/strafer_ros/README.md#run) |
| `strafer_autonomy` | Jetson (executor + CLI) + Linux aarch64 with an NVIDIA GPU and a system CUDA 13 (planner service) | Mission planning, mission execution, shared schemas, service clients, semantic spatial map | [README](source/strafer_autonomy/README.md) · [Install](source/strafer_autonomy/README.md#install) · [Run](source/strafer_autonomy/README.md#run) |
| `strafer_vlm` | Linux aarch64 with an NVIDIA GPU and a system CUDA 13 (service); Linux aarch64 or Windows, with an NVIDIA GPU (fine-tuning) | Qwen2.5-VL grounding / description / multi-object detection service + LoRA fine-tuning tooling | [README](source/strafer_vlm/README.md) · [Install](source/strafer_vlm/README.md#install) · [Run](source/strafer_vlm/README.md#run) |

Each package README is the source of truth for that package's features,
contracts, setup, commands, design, and testing. This top-level document
covers cross-package framing, the host architecture, and the bootstrap
paths for each host.

## Architecture

```text
Jetson Orin NX (robot)                     Off-robot hosts
──────────────────────────                 ──────────────────────────
strafer_ros                                strafer_vlm (:8100)
  ├─ strafer_driver    (RoboClaws)          ├─ POST /ground
  ├─ strafer_perception                     ├─ POST /describe
  │   └─ goal_projection_node               └─ POST /detect_objects
  ├─ strafer_slam      (RTAB-Map)
  ├─ strafer_navigation (Nav2 MPPI)        strafer_autonomy.planner (:8200)
  ├─ strafer_description (URDF + TF)        ├─ POST /plan
  └─ strafer_msgs                           └─ POST /plan_with_grounding
strafer_autonomy.executor                  strafer_lab
  ├─ AutonomyCommandServer                   ├─ Isaac Lab envs (9 registered)
  │   (ExecuteMission.action)                ├─ Synthetic-data pipeline
  ├─ MissionRunner                           ├─ Isaac Sim ROS 2 bridge
  │   (13 skills, verify_arrival)            └─ Sim-in-the-loop harness
  ├─ HttpPlannerClient → services host:8200
  ├─ HttpGroundingClient → services host:8100
  └─ SemanticMapManager (CLIP + ChromaDB)

            ←───  LAN HTTP (planner + VLM calls)  ───→
            ←───  ROS 2 DDS (sim-in-the-loop topics) ───→
```

Cross-host transport uses `rmw_cyclonedds_cpp` with `ROS_DOMAIN_ID=42`
over LAN. HTTP goes over the same LAN. The LAN hop is a real capacity
limit for the bridged camera streams, not a free channel — see
[`repo-topology.md`](docs/context/repo-topology.md#hosts).

<p align="center">
  <img src="docs/media/hallway_grounding_example.png" alt="Hallway scene with a yucca plant at the end" width="35%"/>
  <img src="docs/media/hallway_grounding_example_postman.png" alt="Postman grounding request showing bbox output" width="44%"/>
  <br/>
  <em>VLM grounding in practice: "green yucca plant end of hall" — original scene (left) and the Postman <code>POST /ground</code> response with bbox overlay (right)</em>
</p>

## Hardware

| Component | Model or platform | Purpose |
|---|---|---|
| Simulation and training | Linux, aarch64 or x86_64, with an NVIDIA GPU | Isaac Lab / Sim; on aarch64, the synthetic-data pipeline |
| Services | Linux aarch64 with an NVIDIA GPU and a system CUDA 13 (the `.venv_vlm` recipe), reachable from the robot over the LAN | VLM + planner services |
| Robot compute | Jetson Orin NX 16 GB (L4T R36.4.3) | ROS 2 runtime, executor, Nav2, SLAM |
| Camera | Intel RealSense D555 | RGB 640×360 + aligned depth + BMI055 IMU |
| Motors | 4× GoBilda 5203 Yellow Jacket (19.2:1, 537.7 PPR) | Mecanum drive |
| Motor controllers | 2× RoboClaw ST 2x45A | USB serial, dual-controller addressing (0x80 / 0x81) |
| Chassis | GoBilda Strafer v4 | 4-wheel mecanum platform |

Isaac Lab also runs on Windows with an NVIDIA GPU, and so does the VLM fine-tuning. Isaac Sim on aarch64 only officially supports DGX Spark.

## Repository structure

```text
Sim2RealLab/
├── Readme.md                         # this file
├── CLAUDE.md                         # Claude Code: the hard rules and the index, loaded at every launch
├── .claude/                          # Claude Code: settings, the Bash guard and its tests, rules, skills, personas
├── .env.example / env_setup.sh       # per-machine configuration loader
├── Makefile                          # colcon build, ROS launches, service and bridge targets
├── source/
│   ├── strafer_lab/                  # Isaac Lab extension + synthetic-data pipeline
│   ├── strafer_shared/               # Physical constants, kinematics, policy I/O
│   ├── strafer_ros/                  # ROS 2 packages (driver / perception / SLAM / nav / msgs / bringup)
│   ├── strafer_autonomy/             # Executor + planner service + clients + schemas + semantic map
│   ├── strafer_vlm/                  # VLM service + inference runtime + training tooling
│   └── SImToRealLab.postman_collection.json
└── docs/
    ├── guides/
    │   ├── SYSTEM_FLOW_DIAGRAMS.md          # cross-package runtime flow reference
    │   ├── SIM_TO_REAL_TUNING_GUIDE.md      # deep-dive actuator + sensor alignment
    │   ├── WIRING_GUIDE.md                  # motor + encoder + RoboClaw + Jetson wiring
    │   ├── D555_IMU_KERNEL_FIX.md           # Tegra kernel modules for the D555: IMU and per-frame metadata
    │   └── example_commands_cheatsheet.md   # one-liners operators copy-paste during ops
    ├── context/                         # stable facts about the system, read before working on it
    ├── archived/                        # frozen documents kept for reference, not maintained
    └── media/, reference/               # images, videos, product inserts
```

This repository holds code and user-facing documentation. The work queue —
briefs, the board and the deferred-work list — lives in `Sim2RealLab-Tasks`, and
measurement records live beside their evidence in `Sim2RealLab-Artifacts`.
Outside the documents under an INTERIM banner, which are frozen, nothing in this
tree names a brief or a record; a pull request's `## References` block is the only
cross-reference ([`docs/context/tasks-and-evidence.md`](docs/context/tasks-and-evidence.md)).
`make docs-check` fails on a line naming the former in-tree homes of briefs and
records, the board's or the deferred-work list's file, or a dated directory name;
given clones of the two other repositories
(`make docs-check TASKS_CLONE=<path> ARTIFACTS_CLONE=<path>`) it checks brief and
record names too.

## Contracts

Every stable boundary in the system is documented in exactly one place:

| Contract | Location |
|---|---|
| Physical constants (wheel radius, velocity limits, PID, depth clip) | [`source/strafer_shared/strafer_shared/constants.py`](source/strafer_shared/strafer_shared/constants.py) |
| Mecanum forward / inverse kinematics | [`source/strafer_shared/strafer_shared/mecanum_kinematics.py`](source/strafer_shared/strafer_shared/mecanum_kinematics.py) |
| Policy I/O contract (observation assembly + action interpretation) | [`source/strafer_shared/strafer_shared/policy_interface.py`](source/strafer_shared/strafer_shared/policy_interface.py) |
| Autonomy-layer schemas (`MissionPlan`, `GroundingRequest`, `Pose3D`, ...) | [`source/strafer_autonomy/strafer_autonomy/schemas/`](source/strafer_autonomy/strafer_autonomy/schemas/) |
| Planner HTTP API (`POST /plan`, `POST /plan_with_grounding`, `GET /health`) | [`source/strafer_autonomy/strafer_autonomy/planner/`](source/strafer_autonomy/strafer_autonomy/planner/) |
| VLM HTTP API (`POST /ground`, `/describe`, `/detect_objects`, `GET /health`) | [`source/strafer_vlm/strafer_vlm/service/app.py`](source/strafer_vlm/strafer_vlm/service/app.py) |
| ROS interfaces (`ExecuteMission.action`, `GetMissionStatus.srv`, `ProjectDetectionToGoalPose.srv`) | [`source/strafer_ros/strafer_msgs/`](source/strafer_ros/strafer_msgs/) |
| Streaming ROS topics (D555 sync topics, odom, TF, `/cmd_vel`) | `strafer_ros` — see [README](source/strafer_ros/README.md) |

If any of these contracts changes, the change must land in the listed
file — never duplicated in consumer code.

## Install

Every host uses the same two-file configuration mechanism:

```bash
cp .env.example .env
$EDITOR .env                 # fill in absolute paths for this machine
source env_setup.sh          # loads .env into the current shell
```

`env_setup.sh` is idempotent: it loads `.env`, prepends `LD_PRELOAD` on aarch64 hosts (so Isaac Sim's bundled torch finds libgomp), and creates the `<INFINIGEN_ROOT>/blender` symlink when both `INFINIGEN_ROOT` and `STRAFER_BLENDER_BIN` are set. `.env` is machine-specific and gitignored.

### DGX Spark (Grace + Blackwell, aarch64 Ubuntu)

Three conda / venv environments partition the stack:

| Env | Purpose | Key contents |
|---|---|---|
| the Isaac Lab env (`$CONDA_ENV`) | Isaac Sim + Isaac Lab + `strafer_lab` editable | Python 3.12, Isaac Sim 6, `pxr`, CUDA torch 2.11 (`+cu130`) |
| `env_infinigen` | Infinigen procedural scene generation | Python 3.11, source-built `bpy==4.2.0` wheel, Infinigen 1.19.x editable `--no-deps` |
| `.venv_vlm` | VLM + planner services, batch scripts, test suite | Python 3.12, PyTorch cu128, transformers, `strafer_vlm`, `strafer_autonomy` |

`.venv_vlm` bootstrap (all services-host work starts here):

```bash
python3.12 -m venv .venv_vlm
source .venv_vlm/bin/activate
pip install --upgrade pip setuptools wheel
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e source/strafer_shared \
            -e "source/strafer_vlm[qwen,service,dev]" \
            -e "source/strafer_autonomy[planner]"
```

**Critical: NVRTC fix for Blackwell `sm_121`.** PyTorch cu128 bundles NVRTC from CUDA 12.8 which does not support Blackwell. Replace with the system CUDA 13.0 NVRTC:

```bash
NVRTC_DIR=".venv_vlm/lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib"
mv "$NVRTC_DIR/libnvrtc.so.12" "$NVRTC_DIR/libnvrtc.so.12.bak"
mv "$NVRTC_DIR/libnvrtc-builtins.so.12.8" "$NVRTC_DIR/libnvrtc-builtins.so.12.8.bak"
ln -s /usr/local/cuda-13.0/lib64/libnvrtc.so.13.0.88 "$NVRTC_DIR/libnvrtc.so.12"
ln -s /usr/local/cuda-13.0/lib64/libnvrtc-builtins.so.13.0.88 "$NVRTC_DIR/libnvrtc-builtins.so.12.8"
make check-nvrtc
```

Must be redone if `nvidia-cuda-nvrtc` is upgraded or the venv is recreated. `make serve-vlm` and `make serve-planner` run this check first.

The Isaac Lab env recipe lives in [`source/strafer_lab/README.md` → Install](source/strafer_lab/README.md#install). For the aarch64 `bpy` wheel (`env_infinigen`), see the `README.md` inside the sibling `~/Workspace/blender-build/` directory.

### Windows workstation (fallback for Isaac Lab)

```powershell
& C:\Workspace\venv_isaac\Scripts\Activate.ps1
cd C:\Workspace
python -m pip install -e source/strafer_lab source/strafer_shared
python -m pip install -e "source/strafer_vlm[qwen,live,service]"
```

Windows does not run the planner / VLM services or Isaac Sim on ARM, but it works for PPO training and live VLM evaluation.

### Jetson Orin NX

The Jetson checks the repo out at `~/workspaces/Sim2RealLab` — note the
lowercase, plural `workspaces`, distinct from the off-robot hosts' `~/Workspace`.

```bash
# ROS 2 packages via colcon
mkdir -p ~/strafer_ws/src
ln -s ~/workspaces/Sim2RealLab/source/strafer_ros/* ~/strafer_ws/src/
cd ~/strafer_ws
source /opt/ros/humble/setup.bash        # required before colcon build
colcon build --symlink-install
source install/setup.bash

# Autonomy Python package into the same environment. --no-build-isolation
# uses the system setuptools: PEP 660 editable installs need setuptools
# >= 64, but the build-isolation default pulls an older one on stock pip.
pip install --no-build-isolation \
            -e ~/workspaces/Sim2RealLab/source/strafer_shared \
            -e ~/workspaces/Sim2RealLab/source/strafer_autonomy

# udev rules: the RoboClaw names the driver requires + D555 IMU permissions
sudo cp ~/workspaces/Sim2RealLab/source/strafer_ros/99-strafer.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules && sudo udevadm trigger
```

From the repo root, `make build` runs the colcon build and `make udev` installs rules.

**D555 on Tegra:** Jetson's Tegra kernel ships without `CONFIG_HID_SENSOR_HUB` and without a D555 entry in `uvcvideo`, so the D555's IMU is invisible and its per-frame metadata never reaches librealsense (frozen stamps, doubled depth, no aligned depth) until six modules are built out-of-tree: the five HID-sensor modules and a `uvcvideo` carrying librealsense's metadata patch. The recipe is in [`docs/guides/D555_IMU_KERNEL_FIX.md`](docs/guides/D555_IMU_KERNEL_FIX.md) — redo it on every kernel upgrade, and remove the old modules before one.

## Run

### Services host: start the services

```bash
source .venv_vlm/bin/activate

# Terminal 1 — VLM grounding (model downloads ~7 GB on first run)
make serve-vlm

# Terminal 2 — LLM planner (model downloads ~8 GB on first run)
make serve-planner

# Terminal 3 — health checks
curl http://localhost:8100/health
curl http://localhost:8200/health
```

### Jetson: launch the robot stack

```bash
source ~/strafer_ws/install/setup.bash

# Navigation only (driver + perception + SLAM + Nav2)
make launch

# Full autonomy (navigation + goal projection + executor → planner + VLM services)
VLM_URL=http://<services-ip>:8100 PLANNER_URL=http://<services-ip>:8200 \
    make launch-autonomy
```

### Jetson: submit missions

```bash
strafer-autonomy-cli submit "go to the chair"              # follow feedback until done
strafer-autonomy-cli submit "wait by the couch" --detach   # return after accept
strafer-autonomy-cli status
strafer-autonomy-cli cancel
```

### Sim host: Isaac Lab training

```bash
cd ~/Workspace/Sim2RealLab
../IsaacLab/isaaclab.sh -p source/strafer_lab/scripts/train_strafer_navigation.py \
    --env Isaac-Strafer-Nav-RLNoCam-v0 --num_envs 512 --headless

tensorboard --logdir logs/rsl_rl/strafer_navigation
```

Full training / evaluation / synthetic-data / sim-in-the-loop recipes are in [`source/strafer_lab/README.md`](source/strafer_lab/README.md).

### Jetson: hardware validation

```bash
# Motor PID + step response
python3 source/strafer_ros/tune_pid.py --read
python3 source/strafer_ros/tune_pid.py --tune

# D555 camera + IMU standalone
python3 source/strafer_ros/test_d555_camera.py

# SLAM + motion verification
python3 source/strafer_ros/ros_test_slam.py --drive forward --duration 3
```

### Sim-in-the-loop (replace the real robot with Isaac Sim)

```bash
# Sim host — manual / Nav2 mode (headless, daily-driver):
source env_setup.sh
make sim-bridge
# Pin a specific scene (else the env default loads); sim-bridge-gui too:
#   SCENE_USD=Assets/generated/scenes/<scene>.usdc make sim-bridge
#   SCENE_NAME=<scene> make sim-bridge   # by discoverable name

# Jetson — full autonomy stack against the sim host's bridge topics:
make launch-sim

# Operator workstation — Foxglove Studio over SSH for live
# camera / depth / TF / map debug visualization:
ssh -L 8765:localhost:8765 <user>@<robot-ip>
# then connect Foxglove Studio (https://app.foxglove.dev/ or the desktop
# app) to ws://localhost:8765 and import strafer_layout.json.

# Sim host — reachability-labelled dataset capture (alternative to bridge mode).
# The scene's mission targets come from its USD customData (no sidecar):
isaaclab -p source/strafer_lab/scripts/run_sim_in_the_loop.py \
    --mode harness \
    --scene-name kitchen_01 \
    --output data/sim_in_the_loop/kitchen_01
```

End-to-end runbook + troubleshooting, as written for the bridge bring-up (archived, not maintained):
[`docs/archived/INTEGRATION_SIM_IN_THE_LOOP.md`](docs/archived/INTEGRATION_SIM_IN_THE_LOOP.md).
Operator one-liners (full sim-in-the-loop recipe with shell-by-shell
commands across the sim host, the services host, the Jetson and the operator workstation):
[`docs/guides/example_commands_cheatsheet.md`](docs/guides/example_commands_cheatsheet.md).

## Design

**Monorepo with shared contracts.** Sim, ROS, autonomy, and VLM code stay in one repository so the core contracts (physical constants, kinematics, policy I/O, schemas, ROS interfaces) do not drift. Every stable boundary has exactly one file that owns it.

**`strafer_shared` is the sim-to-real boundary.** The real robot and Isaac Lab must agree on physical constants, mecanum kinematics, and policy observation / action contract. Every other package imports these values; none hardcode them.

**Execution stays on the robot.** Mission state, cancel, retry, timeout, and safety-critical behavior live on the Jetson. Planner and VLM services may move between workstation and Databricks cloud without changing the robot-side execution boundary. The robot is safe even if both services are unreachable — missions fail cleanly rather than stalling or misbehaving.

**Planner and executor stay separate.** The LLM is a text-to-plan service: it never emits raw skill sequences or ROS messages. A deterministic compiler is the sole source of skill structure. The executor owns every robot-side control decision. This split is what makes the mission space bounded and testable.

**The VLM stays narrow.** `strafer_vlm` does image-space grounding, description, and detection — nothing else. Depth projection, TF transforms, reachability, and motion execution remain robot-local. If any of those start accumulating inside `strafer_vlm`, the boundary has slipped.

**Every navigation ends with a `verify_arrival` step in the compiled plan.** The skill executes a CLIP top-k ranking against the semantic map, ranking-based (are 3 of 5 top neighbors within the goal radius?) rather than threshold-based, so it survives model changes and environment shifts. The semantic-map kwargs that back this skill are not wired into the production executor's `main.py` today — `verify_arrival` returns `semantic_map_disabled` until that wiring lands. See [`docs/guides/MISSION_VALIDATION_ARCHITECTURE.md`](docs/guides/MISSION_VALIDATION_ARCHITECTURE.md) for the audit and the staged plan.

**Sim-in-the-loop preserves topic names.** The Isaac Sim ROS 2 bridge publishes on the same topic names the real robot's Jetson stack publishes. Nav2, RTAB-Map, and the executor run unchanged against the simulator. Testing the Jetson side against sim costs zero code changes.

**Durable work areas.** The work splits by what the code does, not by the machine it runs on. `strafer_lab` is mostly the `sim` area and the ROS 2 packages in `strafer_ros` are the `robot stack`; `strafer_vlm`, the planner service + deployment tooling, the executor / CLI / ROS client, and the semantic map are `planner and VLM`. The component map in [`docs/context/ownership-boundaries.md`](docs/context/ownership-boundaries.md) places every path. `strafer_shared/constants.py` is append-only across areas — new constants are safe; edits to existing ones could desync the sim and the robot.

## Testing

One command per host — `make test` auto-dispatches (Isaac Lab found → `test-sim`, colcon found → `test-jetson`); each suite runs in its own env:

```bash
make test            # auto-dispatch by host
make test-sim        # sim host: env-check, docs-check, test-claude, autonomy, vlm, lab  (SKIP_KIT=1 skips the ~40-min Kit suite)
make test-jetson     # Jetson: env-check, docs-check, test-claude, autonomy, ros, driver
```

Individual suites: `make test-autonomy` (planner/executor, host-agnostic), `make test-vlm` (VLM, `.venv_vlm`), `make test-lab` / `make test-lab-pure` (strafer_lab Kit + pure-Python, the Isaac Lab env), `make test-ros` / `make test-driver` (Jetson ROS packages / driver — run natively or in `strafer-cpu:humble`). Full list: [`docs/guides/example_commands_cheatsheet.md`](docs/guides/example_commands_cheatsheet.md#run-test-cases).

The autonomy + VLM suites run 800+ tests without any service running; planner endpoint tests use an `autouse` fixture that points `PLANNER_MODEL` / `GROUNDING_MODEL` at `/nonexistent` to prevent model download during tests.

End-to-end validation: [`docs/archived/INTEGRATION_SIM_IN_THE_LOOP.md`](docs/archived/INTEGRATION_SIM_IN_THE_LOOP.md) is the cross-host runbook the bridge was brought up with (archived, not maintained); the commands in use are in [`docs/guides/example_commands_cheatsheet.md`](docs/guides/example_commands_cheatsheet.md).

## Deferred / known limitations

Open and deferred items are tracked in the task repository's deferred-work list
([`docs/context/tasks-and-evidence.md`](docs/context/tasks-and-evidence.md)).

## References

Package deep dives:

- [`source/strafer_lab/README.md`](source/strafer_lab/README.md)
- [`source/strafer_ros/README.md`](source/strafer_ros/README.md)
- [`source/strafer_autonomy/README.md`](source/strafer_autonomy/README.md)
- [`source/strafer_vlm/README.md`](source/strafer_vlm/README.md)

Cross-package docs:

- [`docs/archived/STRAFER_AUTONOMY_NEXT.md`](docs/archived/STRAFER_AUTONOMY_NEXT.md) — the design plan of an earlier round (archived, not maintained)
- [`docs/guides/SYSTEM_FLOW_DIAGRAMS.md`](docs/guides/SYSTEM_FLOW_DIAGRAMS.md) — end-to-end runtime flows with file-level hyperlinks
- [`docs/archived/INTEGRATION_SIM_IN_THE_LOOP.md`](docs/archived/INTEGRATION_SIM_IN_THE_LOOP.md) — cross-host bridge runbook (archived, not maintained)
- [`docs/context/`](docs/context/) — context modules: stable facts about the system, conventions, branching and PRs
- [`docs/guides/SIM_TO_REAL_TUNING_GUIDE.md`](docs/guides/SIM_TO_REAL_TUNING_GUIDE.md) — actuator / sensor alignment
- [`docs/guides/WIRING_GUIDE.md`](docs/guides/WIRING_GUIDE.md) — hardware wiring reference
- [`docs/guides/D555_IMU_KERNEL_FIX.md`](docs/guides/D555_IMU_KERNEL_FIX.md) — Tegra kernel module build for the D555: HID-sensor modules (IMU) and a `uvcvideo` with the D555 metadata entry

External references:

- [GoBilda Strafer Chassis v4](https://www.gobilda.com/strafer-chassis-kit-v4/)
- [GoBilda 5203 Yellow Jacket Motor (19.2:1)](https://www.gobilda.com/5203-series-yellow-jacket-planetary-gear-motor-19-2-1-ratio-24mm-length-8mm-rex-shaft-312-rpm-3-3-5v-encoder/)
- [RoboClaw ST 2x45A](https://www.gobilda.com/roboclaw-st-2x45a-motor-controller/)
- [Isaac Lab documentation](https://isaac-sim.github.io/IsaacLab/)
- [ROS 2 Humble documentation](https://docs.ros.org/en/humble/)

## License

MIT
