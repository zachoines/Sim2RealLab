# strafer_ros

ROS 2 runtime for the Strafer robot on the Jetson Orin NX — motor driver, perception, SLAM, navigation, URDF, shared ROS interfaces, and bringup launches.

`strafer_ros` is the robot-local execution layer. It owns every
safety-critical and real-time concern: wheel commands, odometry,
synchronized sensor streams, SLAM localization, Nav2 navigation, TF, and
the custom ROS interfaces the autonomy layer drives. It is a collection
of seven runtime ROS 2 packages plus one interface package, built with
`colcon` on the Jetson. The autonomy executor in
[`strafer_autonomy`](../strafer_autonomy/README.md) is the primary
caller; it runs in a separate Python environment on the same Jetson and
talks to these packages through ROS topics, services, and actions.

## Role in the system

| Package | Language | Role |
|---|---|---|
| `strafer_msgs` | Interface (action/srv) | Shared ROS interface types: `ExecuteMission.action`, `GetMissionStatus.srv`, `ProjectDetectionToGoalPose.srv` |
| `strafer_driver` | Python | RoboClaw motor control, odometry, joint states, watchdog |
| `strafer_perception` | Python | RealSense D555 `*_sync` relay (stamps passed through), gyro scale relay, depth downsampling, IMU filter, goal projection service |
| `strafer_description` | URDF + Python | Robot URDF, `robot_state_publisher`, TF frames |
| `strafer_slam` | Launch / config | RTAB-Map SLAM + `depth_to_pointcloud` → `pointcloud_to_laserscan` (no custom nodes) |
| `strafer_navigation` | Launch / config + Python | Nav2 with MPPI holonomic controller; `start_cell_planner_selector` names the planner for the navigate-to-pose BT from the robot's own costmap cell |
| `strafer_inference` | Python | Trained-policy execution: `inference_node` (obs assembly, ONNX/TorchScript load, `navigate_to_pose` action server, six-source watchdog, L1 velocity clamp) + `subgoal_generator_node` (mission-anchored path + rolling subgoal cursor over Nav2-planned paths) for the `strafer_direct` / `hybrid_nav2_strafer` backends; diagnostic parity CLIs under `scripts/` |
| `strafer_bringup` | Launch-only | Layered composition: `base` → `perception` → `slam` → `navigation` → `autonomy` |

Sibling packages it interacts with:

- **`strafer_autonomy`** — executor calls `execute_mission` action + `get_mission_status` service + `project_detection_to_goal_pose` service. Executor also consumes streaming topics (`/d555/color/image_sync`, aligned depth, `/strafer/odom`, TF).
- **`strafer_shared`** — all robot constants (wheel radius, velocity limits, PID values, depth clip range) are imported from `strafer_shared.constants` by `strafer_driver` and `strafer_perception`. Mecanum inverse kinematics use `strafer_shared.mecanum_kinematics`. `strafer_perception`'s `gyro_scale_relay` takes the D555 gyro's scale and the combinations it is listed for from `strafer_shared.d555_gyro_scale`.
- **`strafer_vlm`** — not a direct consumer. The executor retrieves grounding results from the VLM service and hands bboxes to `goal_projection_node` via the `ProjectDetectionToGoalPose` service.

`strafer_ros` does **not** own mission state, intent parsing, or HTTP transports. Those live in `strafer_autonomy`.

## What ships today

- **RoboClaw driver** (`strafer_driver/roboclaw_node.py`) — single-threaded executor, 50 Hz timer for all serial I/O, auto-writes PID/QPPS from `strafer_shared.constants` at startup, dual-controller addressing (0x80 front, 0x81 rear), `/cmd_vel` → per-wheel mecanum IK, 500 ms watchdog. The first `cmd_vel` taken within 500 ms after an executor stall longer than the watchdog window is dropped, as the message that waited through the stall; a stall after which nothing is taken for 500 ms drops nothing. Ten consecutive serial failures, or a failure more than 500 ms after the last good exchange, stop both controllers and enter the error state; a single failure that follows an executor delay of about 0.3 s counts. The driver reads its gains back at startup, and until both controllers hold them it stays in the error state. From there it reopens the ports it opened at start every 2 s, probes each at its controller's address, re-writes the gains and reads them back before driving again. When a reopened port does not answer, the driver closes both ports and detects the controllers again by address on `/dev/roboclaw*`, as at startup, and reopens each on the path its address answers on. So a swap in the controllers' enumeration order recovers without a restart of `base`, and the scan also finds a controller replugged under a new `ttyACM` number. A re-detection that finds an address missing, or both addresses on one device, adopts nothing, and the driver stays in the error state until the next attempt. With `auto_detect` false it reopens only the configured ports. `make teleop` publishes once per key read, with no repeat of its own, so the watchdog stops the motors 500 ms after a released key's last repeat.
- **RealSense D555 stack** (`strafer_perception/`) — launch wiring for the RealSense ROS 2 node (stream profiles, depth alignment, and the four post-processing filters off plus depth auto-exposure on, pinned as `rs_launch.py` arguments and asserted by `test_perception_launch.py`), `timestamp_fixer` (relays colour and aligned depth as the `*_sync` topics, stamps unchanged), `gyro_scale_relay` (republishes the wrapper's united IMU on `/d555/imu` with the gyro at its true rate, for a librealsense version, camera firmware and connection that `strafer_shared.d555_gyro_scale` lists; on any other it publishes nothing and logs what it found), `depth_downsampler` (640×360 depth → 80×45 float32 meters; diagnostic, not the policy input), `imu_filter_madgwick` for filtered `/d555/imu/filtered`.
- **Goal projection service** (`strafer_perception/goal_projection_node.py`) — implements `ProjectDetectionToGoalPose.srv`: VLM bbox (Qwen normalized `[0, 1000]`) → pixel → depth lookup (5×5 median) → 3D camera frame → TF to map → standoff offset → reachability check.
- **URDF + TF tree** (`strafer_description/`) — URDF with chassis, 4 wheels, `d555_link` and `d555_color_optical_frame`, its xacro arguments set from `strafer_shared.constants` by `strafer_description.xacro_args`; `robot_state_publisher` broadcasts `base_link → {chassis, wheels, d555_link}` and `d555_link → d555_color_optical_frame` from joint states and URDF.
- **RTAB-Map SLAM** (`strafer_slam/`) — launch composition for `depth_to_pointcloud` (point cloud from aligned depth) + `pointcloud_to_laserscan` (virtual 2D `/scan`, height-filtered in `base_link`) + `rtabmap` (RGB-D SLAM with odom + IMU fusion, 2 Hz detection rate, 5 cm grid).
- **Nav2 navigation** (`strafer_navigation/`) — launch composition for the full Nav2 stack with MPPI holonomic controller, `Omni` motion model (produces `vx, vy, wz` for mecanum), costmaps patched from `strafer_shared` constants. `start_cell_planner_selector` publishes `planner_selector` from the cost of the robot's own global-costmap cell, so the navigate-to-pose BT admits the inflated-start escape-hatch planner only when the primary planner refuses the start — and logs, rate-limited, whenever it does.
- **Bringup layers** (`strafer_bringup/launch/`) — 6 launch files that compose progressively: `base` (driver + URDF), `perception` (+ RealSense), `slam` (+ RTAB-Map), `navigation` (+ Nav2), `autonomy` (+ goal projection + executor), and `bringup_sim_in_the_loop` (no real hardware — consumes topics published by the sim host's Isaac Sim ROS 2 bridge).
- **Diagnostic / tuning scripts** (top-level in `source/strafer_ros/`) — RoboClaw PID tuning, RoboClaw direct-drive diagnostics, D555 camera + IMU verification, perception-stack recording, SLAM + motion verification with map-building video output.
- **Trained-policy execution** (`strafer_inference/`) — `inference_node` loads an exported policy (ONNX/TorchScript) and drives `/strafer/cmd_vel` from a `navigate_to_pose` goal: variant-aware obs assembly (NOCAM/DEPTH ±SUBGOAL), a six-source freshness watchdog, recurrent hidden-state resets at mission boundaries (the last-action observation term is zeroed with them, as at a training episode's reset), and an L1 velocity clamp. A depth variant ticks on the timer, and an inferring tick consumes the newest cached depth frame whether or not it advanced (`depth_tick_semantics: timer_reuse`, the shipped default), so the recurrent state, the proprioceptive terms and the command all move at the trained cadence however slowly depth arrives; the depth watchdog (`depth_timeout_s`) is what bounds the reuse. `depth_tick_semantics: gated` is the named fallback that runs one inference per fresh depth frame instead and schedules the tick off frame *arrival* (`tick_on_depth`). The timer is the watchdog heartbeat either way; the tick period is the step period the loaded artifact's sidecar records, falling back to the shared training constant for an artifact that records none, and a disagreement between the two is logged with both values; a periodic `cadence:` line reports the achieved Hz against that target over the line's own window — its inferences over the sim time since the previous line spent in missions, credited tick by tick to each tick that saw an active goal, so the idle gaps between missions, held at the watchdog by design, are left out while a mission held at the watchdog counts in full — then totals since start (which readers difference between lines) of inferring ticks split fresh vs reuse and every skip by cause, and the age of each of the latest consumed depth frames from publisher stamp to inference — the instrument that says what the reuse cost. Below 90% of target over at least 2 s sim of mission time in that window, it escalates to a warning that names the owner (transport vs node) from the same window's in-mission counts; depth arrivals, which do not stop between missions, are judged over the whole window. Depth is decoded by its detected encoding: `16UC1`/`mono16` (Z16 millimetres, from the RealSense driver and the Isaac bridge alike) and `32FC1` (metres); anything else counts `bad_encoding`, and a frame at any resolution other than the policy's 640×360 counts `bad_shape` and is dropped (its warning throttled to once per 5 s). Z16's "no return" is `0`, so that decode carries an explicit validity mask with the cached frame and invalid pixels enter the block median as `DEPTH_MAX` (6.0 m), the training observation term's non-finite rescue, while genuine sub-0.4 m returns keep the 0.2 m nearfield fill (a surface inside the sensor's ~0.24 m minimum range also returns `0`, so it reads 6.0 m, as the realistic and robust training tiers' stereo validity writes it; the ideal tier shows 0.2 m); the `cadence:` line ends with the Z16 frame count and the share of policy cells a majority-invalid block forced to the far clamp since the previous line. The depth subscription's reliability is a per-lane lever (`depth_reliability`, overridden by `STRAFER_DEPTH_RELIABILITY`) at a fixed history depth of 1 — best-effort where the publisher's QoS is not pinned, reliable on the sim-bridge lanes, whose publisher is RELIABLE and whose recovered fragments are inferences the recurrent policy would otherwise skip. `subgoal_generator_node` follows the inference node's active-goal telemetry, replans via Nav2's `ComputePathToPose`, and rolls a subgoal along the planned path for the hybrid backend. It anchors **one** path per mission (`subgoal_anchoring: mission`, the shipped default) and advances a monotonic arc-length cursor along it, matching training's one-path-per-goal contract; a fresh plan counts as planner liveness and replaces the anchored path only under the admission rules (goal changed, the remaining path is blocked on the global costmap, or cross-track exceeds `admission_cross_track_m`). `subgoal_anchoring: rolling` is the named legacy fallback that re-roots on every plan. The action server is advertised only when a policy loads (else the autonomy dispatcher falls back to Nav2).
- **Trained-policy parity tooling** (`strafer_inference/scripts/`) — `obs_parity.py` / `subgoal_parity.py` and the rclpy-free `strafer_inference.parity` library compare the deployed inference node's assembled observations and rolling-subgoal picks against the training env (or a rosbag self-check) on the sim-time axis; the node's `obs_dump_path` parameter emits the per-tick obs JSONL they consume. Diagnostic only — JSONL contract in `strafer_inference/scripts/PARITY_SCHEMA.md`.

## Contracts

### ROS interfaces (defined in `strafer_msgs`)

| Interface | Type | Purpose |
|---|---|---|
| `strafer_msgs/action/ExecuteMission` | Action | Submit a mission, stream feedback, cancel mid-flight. Implemented by the autonomy executor. |
| `strafer_msgs/srv/GetMissionStatus` | Service | Query current-or-last mission snapshot. Implemented by the autonomy executor. |
| `strafer_msgs/srv/ProjectDetectionToGoalPose` | Service | Project a 2D VLM bbox into a map-frame goal pose. Implemented by `strafer_perception/goal_projection_node`. |

`ExecuteMission.action`:

```text
# Goal: string request_id, string raw_command, string source, bool replace_active_mission
# Result: bool accepted, string mission_id, string final_state, string error_code, string message
# Feedback: string mission_id, string state, string current_step_id, string current_skill, string message, float32 elapsed_s
```

`ProjectDetectionToGoalPose.srv`:

```text
# Request:  float32[4] bbox_normalized_1000, float64 image_stamp_sec, float32 standoff_m, string target_label
# Response: bool found, bool depth_valid, geometry_msgs/PoseStamped goal_pose, geometry_msgs/PoseStamped target_pose,
#           string[] quality_flags, string message
```

`bbox_normalized_1000` is in Qwen normalized `[0, 1000]` coordinates. The service converts to pixels using the synced `camera_info` topic.

### Topics published / consumed

Streaming inputs the autonomy layer and RL runtime consume:

| Topic | Type | Purpose |
|---|---|---|
| `/d555/color/image_raw` | `sensor_msgs/Image` | Raw RGB (librealsense global time) |
| `/d555/color/image_sync` | `sensor_msgs/Image` | RGB relayed by `timestamp_fixer`, stamps unchanged |
| `/d555/color/camera_info_sync` | `sensor_msgs/CameraInfo` | RGB intrinsics matching `image_sync` |
| `/d555/aligned_depth_to_color/image_sync` | `sensor_msgs/Image` | Aligned depth in the RGB frame, relayed by `timestamp_fixer` |
| `/d555/aligned_depth_to_color/camera_info_sync` | `sensor_msgs/CameraInfo` | Aligned-depth camera info |
| `/d555/depth/downsampled` | `sensor_msgs/Image` (32FC1, meters) | 80×45 (diagnostic, not the policy input) |
| `/d555/imu/unscaled` | `sensor_msgs/Imu` | The wrapper's united IMU, the gyro as librealsense reads it |
| `/d555/imu` | `sensor_msgs/Imu` | Accel + gyro at 200 Hz, the gyro at its true rate (`gyro_scale_relay`); no orientation |
| `/d555/imu/filtered` | `sensor_msgs/Imu` | Madgwick-filtered IMU with orientation quaternion |
| `/strafer/odom` | `nav_msgs/Odometry` | Wheel odometry at 50 Hz |
| `/strafer/joint_states` | `sensor_msgs/JointState` | Wheel states at 50 Hz: velocity in rad/s; position in rad, from each controller's signed encoder count since its power-up |
| `/scan` | `sensor_msgs/LaserScan` | Virtual 2D scan from depth (SLAM input) |
| `/tf`, `/tf_static` | TF streams | `map ← odom ← base_link ← {chassis, wheels, d555_link}` |

Commanded / driven:

| Topic | Type | Purpose |
|---|---|---|
| `/cmd_vel` | `geometry_msgs/Twist` | Nav2 / executor output → driver input |
| `/strafer/cmd_vel` | `geometry_msgs/Twist` | The driver node's own name for its input. `driver.launch.py` remaps it to `/cmd_vel`, so the driver subscribes on `/cmd_vel` and nothing listens here |
| `/diagnostics` | `diagnostic_msgs/DiagnosticArray` | Driver connection state + error counts |
| `/d555/color/detections` | `vision_msgs/Detection2DArray` | Executor-published VLM grounding bbox (pixel coords, source-image stamp) — Foxglove RGB panel uses it as an annotation overlay. Empty array clears the previous overlay. **Latched (`TRANSIENT_LOCAL`)** so late subscribers (Foxglove attaching mid-mission, `ros2 topic echo` opened after the scan finished) get the most recent overlay state. To inspect from the CLI: `ros2 topic echo /d555/color/detections --qos-durability transient_local`. |
| `/d555/color/grounding_frame` | `sensor_msgs/Image` (`bgr8`) | The exact RGB frame the VLM grounded against, republished alongside `/d555/color/detections` so Foxglove can render a stable image+bbox overlay (the bbox is in pixel-space for *this* frame; the live camera has moved on by the time Foxglove draws). Refreshed only on accepted detections — empty / rejected grounding leaves the last-grounded view in place. **Latched (`TRANSIENT_LOCAL`)** for the same late-subscriber reason as the detections topic. |
| `/d555/color/detections_fg` | `foxglove_msgs/ImageAnnotations` | Same bbox data as `/d555/color/detections`, encoded as Foxglove's native image-annotation schema (one LINE_LOOP per bbox + a label TextAnnotation). Exists only because Foxglove Studio 2.x lists `Detection2DArray` topics on the graph but does not render them as image overlays. Use `/d555/color/detections` (`Detection2DArray`) for any non-Foxglove consumer (RViz, bag replay, downstream analytics). **Latched (`TRANSIENT_LOCAL`)**. |

### Default interface names (match `strafer_autonomy` CLI defaults)

| Interface | Default name |
|---|---|
| `ExecuteMission` action | `execute_mission` |
| `GetMissionStatus` service | `get_mission_status` |
| `ProjectDetectionToGoalPose` service | `/strafer/project_detection_to_goal_pose` |

### TF tree

```text
map ← odom ← base_link ← {chassis, wheel_*, d555_link}
d555_link ← d555_color_optical_frame
```

`map → odom` published by RTAB-Map. `odom → base_link` published by `strafer_driver` at 50 Hz. `base_link → d555_link` comes from the URDF via `robot_state_publisher`, with the mount at `CAMERA_OFFSET_X/Y/Z` from `strafer_shared.constants`; `robot_state_publisher` also publishes `d555_link → d555_color_optical_frame`; on the robot the RealSense driver publishes `d555_color_optical_frame` too, under its own `d555_color_frame`, and a TF listener keeps whichever static transform for it arrives last.

### Hardware / addressing

- Dual RoboClaw ST 2x45A over USB serial, at `/dev/roboclaw<N>` via udev (the kernel names them `/dev/ttyACM<N>`). Addresses `0x80` (front) + `0x81` (rear). Baud 115200, Packet Serial mode.
- 4× GoBilda 5203 motors at 19.2:1. Encoder resolution 537.7 PPR at output shaft.
- `wheel_axis_signs = [-1, 1, -1, 1]` for `[FL, FR, RL, RR]` is applied inside `strafer_shared.mecanum_kinematics`. **Do not** re-apply sign inversion inside this package.
- RoboClaw PID values (`P=15000`, `I=750`, `D=0`, `QPPS=2657`) live in `strafer_shared.constants` and are auto-written to RAM, and read back, on every `roboclaw_node` startup and after every reconnect; `diagnose_roboclaw.py --set-gains --write-nvm` saves the same values to each controller's flash.
- udev rules in [`99-strafer.rules`](99-strafer.rules) create a `/dev/roboclaw<N>` symlink for each RoboClaw (`<N>` is its ttyACM number, so with the camera at `ttyACM0` the pair may be 1 and 2) and grant IIO permissions for the D555 IMU stack.
- **Before powering the robot**:
  - **Plug the D555 in after the Jetson has booted.** Attached at power-on, it enumerates without a
    driver (no `/dev/video*`) until it is unplugged and plugged back in.
  - **The driver needs both RoboClaws at `/dev/roboclaw*` (`make udev`).** Detection probes only
    those names, so by default nothing reaches the D555's serial interface, a `/dev/ttyACM*` port.
    With either controller missing it logs the count and the missing addresses and exits 1, having
    sent only the address probe. That ends `base`'s launch with exit 1, and compose's restart runs
    detection again, so `base`'s restart count climbs until both are connected and its log
    carries the refusal. A fenced driver logs
    `Auto-detecting RoboClaw ports on /dev/roboclaw*...`; an image built before the fence still falls back.
  - **The Jetson's RTC does not hold time across power-off.** After a cold boot, check that the clock
    has synced (`timedatectl`) before recording anything.

## Containerized deployment (recommended)

The Jetson runs the stack in **containers** (the primary path) -- two images over
CycloneDDS, driven from the repo-root Makefile:

```bash
make images            # build strafer-cpu + strafer-gpu
make launch-sim        # sim-in-the-loop (consumes the sim host's bridge; foxglove :8765)
make up                # full robot deploy (base+perception+slam+navigation+autonomy)
make launch-autonomy   # + GPU policy inference (--profile policy)
make submit CMD="go to the chair"   # submit a mission to the running stack
make down              # stop the containers
```

Full reference -- lanes, `policy`/`remote` profiles, host provisioning, the
policy fail-loud contract, the dev bind-mount overlay -- lives in
[`deploy/README.md`](deploy/README.md). New-Jetson provisioning: flash JP6.2 ->
`sudo apt install docker.io` -> `sudo bash deploy/host-setup/install-host-prereqs.sh`
-> `make images`. The container images bake everything the bare-metal sections below
describe (colcon build, the pip-editable + `onnxruntime-gpu` install, the
setuptools>=64 PEP-660 fix, the udev rules).

## Install (bare-metal -- advanced; direct single-node debug)

```bash
# Symlink packages into the colcon workspace
mkdir -p ~/strafer_ws/src
ln -s ~/workspaces/Sim2RealLab/source/strafer_ros/* ~/strafer_ws/src/

# Build (source the ROS environment first — it is not auto-sourced under
# `bash --noprofile`, CI, sudo, or cron)
cd ~/strafer_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
```

Prerequisites:

- Jetson Orin NX 16 GB (L4T R36.4.3) with ROS 2 Humble.
- RealSense D555 on USB 3 with the host kernel modules for its IMU and per-frame metadata (see [`docs/guides/D555_IMU_KERNEL_FIX.md`](../../docs/guides/D555_IMU_KERNEL_FIX.md) for the out-of-tree build required on Tegra kernels).
- Two RoboClaw ST 2x45A controllers wired per [`docs/guides/WIRING_GUIDE.md`](../../docs/guides/WIRING_GUIDE.md).
- `strafer_shared` and `strafer_autonomy` pip-installed into the ROS Python environment: `pip install -e source/strafer_shared -e source/strafer_autonomy --no-build-isolation`. One `-e` per package (a lone `-e` makes only the first editable); `--no-build-isolation` reuses the host `setuptools`, since the stock Jetson pip 22.0.2 otherwise build-isolates a `setuptools` too old for PEP 660 and the editable install fails with a missing `build_editable` hook.
- `onnxruntime-gpu` for the `strafer_inference` node's TensorRT/CUDA execution providers — the stock CPU `onnxruntime` silently runs DEPTH inference on CPU (~84 ms, over the 33 ms budget). The CPU and GPU wheels share one install dir, so uninstall the CPU build first: `pip uninstall -y onnxruntime && pip install --index-url https://pypi.jetson-ai-lab.io/jp6/cu126 onnxruntime-gpu==1.23.0` (JetPack 6.2 / CUDA 12.6 → `jp6/cu126`). Verify with `python3 -c "import onnxruntime; print(onnxruntime.get_available_providers())"` (lists `TensorrtExecutionProvider`). Do **not** `pip install` the `nvidia-*-cu12` / `tensorrt` wheels — the Jetson build links the JetPack system CUDA/cuDNN/TensorRT and pip copies conflict.
- udev rules: `sudo cp source/strafer_ros/99-strafer.rules /etc/udev/rules.d/ && sudo udevadm control --reload-rules`.
- `ros-humble-foxglove-bridge` for the headless visualizer in `bringup_sim_in_the_loop.launch.py`: `sudo apt install ros-humble-foxglove-bridge`. Skip if you always launch with `viewer:=false`.
- `ros-humble-vision-msgs` for the executor's `Detection2DArray` overlay publisher: `sudo apt install ros-humble-vision-msgs`. Required by `strafer_autonomy.clients.ros_client.JetsonRosClient.publish_detections()`.
- `ros-humble-foxglove-msgs` for the Foxglove-native `ImageAnnotations` companion publisher (renders the bbox overlay in Foxglove Studio's Image panel): `sudo apt install ros-humble-foxglove-msgs`. Optional — if missing, the executor logs a warning at startup and the canonical `/d555/color/detections` topic still publishes; only the Foxglove overlay is disabled.

From the repo root, `make build` runs the colcon build and `make udev` installs the rules.

## Run (bare-metal -- advanced; direct single-node debug)

> The `make launch*` / `make submit` targets now drive the **containers** (see
> *Containerized deployment* above). The `ros2 launch ...` commands below are the
> bare-metal equivalents, kept for direct single-node debugging.

### Full stacks via `strafer_bringup`

| Launch file | Starts |
|---|---|
| `base.launch.py` | driver + description |
| `perception.launch.py` | base + RealSense + timestamp fixer + gyro scale relay + depth downsampler + IMU filter |
| `slam.launch.py` | perception + `depth_to_pointcloud` → `pointcloud_to_laserscan` + RTAB-Map |
| `navigation.launch.py` | slam + Nav2 (MPPI holonomic) |
| `autonomy.launch.py` | navigation + `goal_projection_node` + `strafer-executor` (needs `VLM_URL` + `PLANNER_URL`) |
| `bringup_sim_in_the_loop.launch.py` | perception + SLAM + Nav2 + executor + `foxglove_bridge` (default :8765) consuming topics from the sim host's Isaac Sim ROS 2 bridge (no real hardware) |

Typical operator sequences:

```bash
# Navigation only (driver + perception + SLAM + Nav2):
ros2 launch strafer_bringup navigation.launch.py
# or from the repo root Makefile:
make launch

# Full autonomy (navigation + goal projection + executor → planner + VLM services):
VLM_URL=http://<services-ip>:8100 PLANNER_URL=http://<services-ip>:8200 \
    ros2 launch strafer_bringup autonomy.launch.py
# or:
VLM_URL=http://<services-ip>:8100 PLANNER_URL=http://<services-ip>:8200 \
    make launch-autonomy

# Sim-in-the-loop (Jetson side; the sim host must be running `make sim-bridge`):
make launch-sim
# foxglove_bridge comes up on :8765 by default; SSH-tunnel from the
# operator's workstation and connect Foxglove Studio to ws://localhost:8765
# (full walkthrough: docs/archived/INTEGRATION_SIM_IN_THE_LOOP.md Stage 3.5).
# Disable the visualizer with `viewer:=false` if the dep isn't installed.
```

### Hardware validation scripts

These live at the top of `source/strafer_ros/` and are direct-hardware tools. Run outside the ROS launch graph (no SLAM / Nav2 running; they drive the motors directly).

```bash
# RoboClaw PID tuning and step-response test (wheels lifted). --tune writes the gains (the
# driver's, from strafer_shared.constants, unless --p/--i/--d/--qpps) and steps each controller
# with command 37, as the driver does: by default 535 ticks/s (0.3 m/s; --speed, 200 to 1045
# ticks/s either way) for 6 s (--hold), the encoder counts (commands 16 and 17) read at 50 Hz,
# after a typed confirmation that the wheels are lifted (--no-confirm skips it): each turns
# about 1.8 m. The step is timed from its first command 37's return, each count from its read's
# return: a pause after the controller heard the first command 37 shortens the dead time and
# the 63 % point by about its length, unflagged until the dead time reads 0, and an
# unacknowledged first command 37 flags the fit. On that step a motor passes when its mean
# speed from the count, from 0.6 s after the first command to the last, is within ±5 % of the
# target, the box the driver's gains passed; at another --speed or --hold the tracking is
# printed with no verdict. The dead time and time constant fitted to the count before 0.6 s,
# the rise, are reported as measurements: nothing passes or fails on them. --step-response
# steps without the write. A step needs each controller's serial timeout armed (0.1 to 1.0 s),
# its stop acknowledged and, --settle (0.2 s) later, both wheels at rest. A wheel turning
# against its target, running away or stalling, two failed reads or two unacknowledged command
# 37s in a row, a cycle that starts, or whose command 37 ends, more than the serial timeout
# after the last cycle started (for the first, the rest check's last read), a count read longer
# than the interface's tries can wait, or an unconfirmed gains write stops the run; a wheel
# turning 0.2 s after the stop fails it. A count read longer than a cycle (20 ms) times neither
# the tracking nor the fit, and the report gives how many were read within a cycle and how many
# left out; a motor whose tracking window has an end more than a cycle and a read's tries
# (0.225 s) inside the box's, from samples left out or a pause, fails for too few samples. Exit
# status of --tune and --step-response: 0 if every motor passed; 1 if a motor fails tracking, a
# step is aborted or errs, a selected controller is missing, the step is not confirmed or
# (--tune) the gains are not confirmed; 3 if the step was not the default one and nothing
# failed; 2 on a usage error. --stop sends every detected controller its stop before it checks
# any, and exits 1 if a controller is missing, a stop is not acknowledged or errs, a read
# fails, or a wheel's count moves more than 2 ticks over 0.2 s from 0.2 s after the stop.
# Ctrl-C, Ctrl-Z, SIGTERM and SIGHUP stop the motors (--stop: once every detected controller
# has its stop; a second signal in detection ends the run with nothing stopped, one in a port's
# open or in the stop the first came in abandons that open or stop, and one in a later stop is
# held to that stop's end) and exit 130. --help gives each default's reason; the box and the
# safety limits are fixed.
python3 source/strafer_ros/tune_pid.py --read         # current PID
python3 source/strafer_ros/tune_pid.py --tune         # set + measure

# RoboClaw diagnostics. --front/--rear take /dev/roboclaw* names; any other path needs
# --allow-unverified-ports (bench only). A port that does not answer the battery read gets
# nothing more, and the run exits 1. By default it only reads: battery, temperature, velocity
# PID and the packet-serial timeout (command 15, the active value), then the settings: firmware
# (21), status (90, read once; the read clears its warning bits and the E-Stop bit, so with
# base stopped it is their only reader), S-pin modes (75, with the reply's length: 5 bytes, or
# 3 on older firmware, then shown unnamed), main battery min, max and auto offset (59), default
# duty acceleration (81), standard config (99), current limits (135, 136), PWM mode (149) and
# idle modes (161). --drive adds the direct
# duty-cycle test (skips PID; wheels lifted). --set-serial-timeout 0.5 sets the timeout and
# reads it back; with --write-nvm it first reloads the saved settings (command 95), then sets
# and saves them all to flash (command 94), which resets the controller. --set-gains writes the
# driver's velocity gains (strafer_shared.constants) to both motors and reads them back; with
# --write-nvm it saves them the same way, then finds the controller again by its address and
# reads the saved gains back. Run either save with base stopped.
python3 source/strafer_ros/diagnose_roboclaw.py
python3 source/strafer_ros/diagnose_roboclaw.py --set-gains --write-nvm --front-only

# D555 camera + IMU standalone check. It reads librealsense directly, so where the
# gyro scale relay applies its factor, these gyro figures read low by it (see Design)
python3 source/strafer_ros/test_d555_camera.py

# SLAM + motion verification (requires navigation.launch.py running)
python3 source/strafer_ros/ros_test_slam.py                              # verify topics only
python3 source/strafer_ros/ros_test_slam.py --drive forward --duration 3  # drive + record
python3 source/strafer_ros/ros_test_slam.py --drive all --duration 3      # all patterns

# Perception stack record (requires perception.launch.py running)
python3 source/strafer_ros/ros_test_perception.py --record
```

### Cross-host config

The executor and SLAM topics use `rmw_cyclonedds_cpp` with `ROS_DOMAIN_ID=42` for LAN-wide visibility between the Jetson and the sim host (used when running against the Isaac Sim ROS 2 bridge or for cross-host topic echo).

```bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_DOMAIN_ID=42
```

The perception depth stream is large (fragmented ~461 KB frames). Under load the kernel-default receive socket buffer overflows and whole frames are dropped at the receiver, so the deployment raises it: `strafer_bringup/config/cyclonedds.xml` requests a 16 MB receive buffer plus fragment-reassembly headroom, exported via `CYCLONEDDS_URI` from the bringup env files. That request is capped by `net.core.rmem_max` (default ~208 KB on the Jetson), so raise the kernel cap once per host — both the sim-in-the-loop and real-robot lanes — or the tuning is inert:

```bash
sudo cp source/strafer_ros/strafer_bringup/config/99-cyclonedds-rmem.conf /etc/sysctl.d/
sudo sysctl --system
cat /proc/sys/net/core/rmem_max   # expect 16777216
```

## Design

**Safety-critical execution stays local.** Wheel commands, watchdog, odometry, TF, and the SLAM / Nav2 loop all run on the Jetson. The workstation-hosted planner / VLM services are advisory: the executor can continue to refuse and cancel missions regardless of network state.

**All constants live in `strafer_shared`, not in ROS code.** Wheel radius, track width, velocity limits, depth clip range, PID values, RoboClaw addresses — every number that must stay consistent between sim and real is imported from `strafer_shared.constants`. Do not hardcode values in nodes, launch files, or config YAML.

**Motor sign inversion is applied exactly once, inside `strafer_shared.mecanum_kinematics`.** If a wheel spins backwards, fix the wiring per `docs/guides/WIRING_GUIDE.md` — do not add a second sign flip in the driver, inference runtime, or autonomy code.

**The autonomy layer is not a ROS package.** `strafer_autonomy` is a pip-installed Python package that uses `rclpy` at runtime for the command server and ROS client. This keeps the mission runner, schemas, and HTTP clients testable in plain Python environments while still running inside the ROS 2 graph on the Jetson.

**The `*_sync` topics are authoritative for grounding and projection.** `timestamp_fixer` relays the four camera topics as `*_sync` with their stamps unchanged: with the host modules in [`docs/guides/D555_IMU_KERNEL_FIX.md`](../../docs/guides/D555_IMU_KERNEL_FIX.md) the D555 stamps on librealsense's global time, about 25 ms behind receive time, and a frame's image and camera_info share one stamp, which `depth_to_pointcloud`'s exact sync needs. Consumers (RTAB-Map, `depth_to_pointcloud`, `goal_projection_node`, the executor's ROS client) subscribe to the `*_sync` versions, never to the raw topics; the Foxglove layout's colour panels do too.

**The D555 gyro is scaled once, by `gyro_scale_relay`.** With librealsense 2.58.4 on Linux the gyro reads low by `strafer_shared.d555_gyro_scale.D555_GYRO_SCALE`, about 38: on the HID path that release converts the counts of every D500 firmware at 1e-4 °/s each, a factor that expects the host backend to have multiplied them by 10000 first, and its Linux backend leaves them unscaled. From 2.59.1, librealsense applies that factor only to firmware 7.58.40672.12546 and later. `perception.launch.py` remaps the wrapper's united IMU to `/d555/imu/unscaled`; the relay multiplies `angular_velocity` by the factor and republishes it on `/d555/imu` with every other field unchanged, so `/d555/imu/filtered` and every consumer read the true rate and none applies a factor of its own. The factor holds only for the librealsense version, camera firmware and connection in `D555_GYRO_SCALE_COMBINATIONS`, since a librealsense or firmware that scales the gyro itself would otherwise be corrected twice. On anything else the relay logs an error naming what it found and what is listed, and publishes nothing on `/d555/imu`; at start the perception log names the factor and the combination. The list holds librealsense by its upstream version, so a rebuild under a new Debian revision reads as the same version. To list a combination, take the median per-axis standard deviation of `/d555/imu/unscaled` over 20 s at rest, the first 2 s dropped: below 2.5e-4 rad/s it is listed with the factor, from 5e-4 to 6e-3 rad/s with factor 1, and anything else stays unlisted until understood. Bags from a build without the relay hold the low gyro, and so, on a combination listed with the factor, do `/d555/imu/unscaled` and direct librealsense reads such as `test_d555_camera.py`: their noise and bias read about 38 times below the IMU's own.

**URDF is the single source of truth for `base_link → d555_link`.** `robot_state_publisher` publishes it, and the URDF places the mount at `CAMERA_OFFSET_X/Y/Z` from `strafer_shared.constants`.

**`navigate_to_pose` stays backend-agnostic at the autonomy boundary.** Three backends dispatch: `nav2` (default), `strafer_direct` (pure-RL local control via `strafer_inference`), and `hybrid_nav2_strafer` (Nav2 global plan + RL local control following the subgoal generator). The inference node advertises its `navigate_to_pose` action server only when a policy loads; otherwise the dispatcher falls back to `nav2`.

## Testing

`colcon` drives package-level tests; run after build.

```bash
cd ~/strafer_ws
# NOTE: `colcon test` invokes `python -m unittest` for these ament_python
# packages, with no discovery arguments — it collects nothing and still reports
# OK. Use pytest (or `make test-ros`, which does) to actually run the suites.
python3 -m pytest test/ -q     # from a package dir, one package at a time
```

From the repo root:

```bash
make test-ros     # every package's pytest suite
make test-driver  # strafer_driver only

# Both use the host's ROS toolchain when it has one and strafer-cpu:humble
# otherwise, so they work on a container-primary robot host with no bare-metal
# ROS. Filter with: make test-ros PYTEST_ARGS="-k Watchdog"
make test         # Jetson host: auto-dispatches to the test-jetson umbrella
                  # (test-autonomy + test-ros + test-driver)
```

End-to-end smoke checks with real hardware run through the validation scripts in `source/strafer_ros/` (see Run section).

## Deferred / known limitations

Open and deferred items are tracked in the task repository's deferred-work list
([`tasks-and-evidence.md`](../../docs/context/tasks-and-evidence.md)).

## References

- [`source/strafer_autonomy/README.md`](../strafer_autonomy/README.md) — executor, mission runner, CLI; consumes these ROS interfaces.
- [`source/strafer_shared/`](../strafer_shared/) — constants, mecanum kinematics, policy I/O contract. Authoritative for every shared value.
- [`source/strafer_lab/README.md`](../strafer_lab/README.md) — sim-side counterpart; uses the same shared contract so trained policies transfer unchanged.
- [`docs/guides/WIRING_GUIDE.md`](../../docs/guides/WIRING_GUIDE.md) — motor + encoder + RoboClaw + Jetson wiring, pinouts, address configuration.
- [`docs/guides/D555_IMU_KERNEL_FIX.md`](../../docs/guides/D555_IMU_KERNEL_FIX.md) — Tegra-kernel module build for the D555: HID-sensor modules (IMU) and a `uvcvideo` with the D555 metadata entry (advancing stamps, raw-depth repeats down from 50 % to 0.17 %, aligned depth).
- [`docs/guides/SIM_TO_REAL_TUNING_GUIDE.md`](../../docs/guides/SIM_TO_REAL_TUNING_GUIDE.md) — actuator / sensor alignment procedure pairing this package with `strafer_lab`.
- [`docs/archived/INTEGRATION_SIM_IN_THE_LOOP.md`](../../docs/archived/INTEGRATION_SIM_IN_THE_LOOP.md) — cross-host bringup runbook (archived, not maintained; Stage 3 covers `bringup_sim_in_the_loop.launch.py` consuming the sim host's bridge).
