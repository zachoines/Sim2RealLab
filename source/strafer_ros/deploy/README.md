# strafer_ros — containerized deployment

DDS-native containerization of the Strafer stack for the Jetson Orin NX
(JetPack 6.2 / L4T r36.4.3). Two images decomposed over CycloneDDS.

## Images (decomposition by rebuild-frequency + GPU coupling)

| Image | Runs | Base | GPU |
|---|---|---|---|
| `strafer-cpu` | base · perception · slam · navigation · autonomy (separate containers, same image) | `ros:humble-ros-base` | no |
| `strafer-gpu` | inference (policy) only | `nvcr.io/nvidia/l4t-jetpack:r36.4.0` | yes |

DDS: **CycloneDDS**, `ROS_DOMAIN_ID=42`, the canonical tuned `cyclonedds.xml`
(bind-mounted straight from `strafer_bringup/config`, not copied). `autonomy`
mounts its sibling `cyclonedds.autonomy.xml` at the same path instead: the same
tuning plus a 3 s participant lease. Every service
is `network_mode: host` (Cyclone uses UDP loopback between same-host containers —
no shared `/dev/shm`).

## Layout
```
deploy/
├── docker/{Dockerfile.cpu, Dockerfile.gpu}   # entrypoint inlined in each
├── docker-compose.sim.yml     # sim-in-the-loop (nav2 backend, no GPU/hardware)
├── docker-compose.yml         # full deploy (5 services + policy/remote/viewer/teleop/sim-bridge profiles)
├── docker-compose.dev.yml     # live ./source bind-mount overlay
├── docker-compose.override.sim-bridge.yml    # sim-bridge provisioning (explicit -f only)
├── .env.example               # per-host compose interpolation — `cp .env.example .env`
├── models/                    # default /models bind source (ships empty; artifacts not committed)
├── compose/{sim.env, autonomy.env, sim_bridge.env}   # env_file mirrors — GENERATED from canon; do not hand-edit
├── obs_dumps/                 # bind target for the diagnostic obs dump (captures gitignored)
├── host-setup/install-host-prereqs.sh        # rmem sysctl, nvidia runtime, netfilter, compose, udev
└── tests/{gen_env.py, check_env_sync.py}     # gen_env writes the mirrors from canon; check_env_sync (make env-check) fails on drift
```

The sim-bridge lane's operator runbook is
[`docs/guides/sim_bridge_autonomy_cheatsheet.md`](../../../docs/guides/sim_bridge_autonomy_cheatsheet.md).

## Applying a config change — `restart` does NOT do it

> **`docker compose restart` reuses the OLD container environment.** It restarts
> the process inside the existing container; it does not re-render the service
> config. Measured: an overlay edited to roll a policy back to v1, then
> `restart inference`, silently **reloaded v2** while the config on disk said v1.
> Nothing warned.

Any change to an env var, an `env_file`, a compose file, `deploy/.env`, or a
canonical `env_*.env` + `make env-sync` needs the container **recreated**:

```bash
docker compose <the same -f / --profile flags you brought it up with> \
  up -d --force-recreate <service>
```

Then verify what the container actually got, rather than what you intended:

```bash
docker compose <same flags> config | sed -n '/inference:/,/^  [a-z]/p'   # rendered config
docker exec strafer_inference printenv STRAFER_INFERENCE_MODEL_PATH      # what it really has
```

`restart` is still the right tool where the container env is unchanged: crash
recovery (e.g. `docker restart strafer_slam` after a `/clock` hitch, or once after
an rtabmap `addLink()` load abort; a fresh scene token only if it aborts again
within ~1 s of subscribing), and reloading **bind-mounted source** under
`docker-compose.dev.yml`, where only the files behind it moved.

### One key, one home

The agent-facing statement of this rule — the lane table, the compose behaviours
it rests on, and the full invariant list — is
[`docs/context/deploy-env-config.md`](../../../docs/context/deploy-env-config.md).
What follows is the operator's half.

> **Every key lives in exactly one home.** Either a generated `env_file`
> (canon-owned, reviewed, not host-overridable), or a service `environment:`
> entry as `${VAR:-default}` (host-overridable, and absent from every
> `env_file`). Never both.

`make env-check` fails if a key appears in both, so the shadowing is structurally
impossible. To find where a value comes from, ask which home it is in — there is
no precedence to memorise.

Three measured compose behaviours are why the rule is a partition rather than a
precedence: an overlay's `env_file` **appends** to the base list, the **last
file wins** for a duplicate key (so a lane mirror layers over canon), but a
service `environment:` key **beats `env_file:`** — and a bare
`environment: - VAR` with no value *deletes* the `env_file` value when the host
does not set it. That last one forecloses the obvious alternative: no key can be
both `env_file`-defaulted and host-overridable, so it has to pick a side.

The host levers today are `STRAFER_INFERENCE_MODEL_PATH` (per-run artifact
swap), `STRAFER_SLAM_TASK_ID` / `STRAFER_SLAM_SCENE_TOKEN` (per-sim-run keying),
and `STRAFER_OBS_DUMP_PATH` (diagnostic, normally empty). Set them in your shell
or `deploy/.env` — **not** by editing a tracked compose file. Everything else is
node config: edit canon under `strafer_bringup/config/` and `make env-sync`.

`make env-check` cannot see an untracked `docker-compose.override.*.yml`: one
applied later in the `-f` chain can hard-pin a lever and shadow the host value,
so confirm a swap with `docker exec <container> printenv <KEY>`.

The DDS keys (`RMW_IMPLEMENTATION` / `CYCLONEDDS_URI` / `ROS_DOMAIN_ID`) are
deliberately NOT indirected: they come from the `x-dds-env` anchor by design and
appear in no mirror, so the partition holds for them without an exemption, and
`make env-check` pins them to literals.

There is one route the partition does not cover, and it is checked in the same
place: a var a launch file reads from `os.environ` **inside** the container
needs an explicit `environment:` mapping, because compose interpolation happens
in a different process. `check_env_sync` asserts each such key is mapped by its
service, so the knob cannot be silently inert.

## Image provenance — is the running stack the code you think it is?

Both images stamp the commit they were built from into
`org.opencontainers.image.revision`, and every container announces it on the
first line of its log:

```bash
make images                                        # stamps `git rev-parse` (+ `-dirty`)
docker logs strafer_inference 2>&1 | head -1       # [strafer] image=strafer-gpu revision=69014c6f1a2b
docker inspect -f '{{index .Config.Labels "org.opencontainers.image.revision"}}' strafer-gpu:humble
```

`revision=unknown` means the image was built by a bare `docker compose build`
with no stamp — treat its contents as unverified.

> **Stale-build hazards — two of them, both silent.**
>
> 1. **A bare `docker compose build` skips `strafer-gpu` entirely.** Compose does
>    not build services whose profile is inactive, and `inference` lives in the
>    `policy` profile — so the build exits **0** having rebuilt only the CPU
>    image. Measured: `strafer-gpu:humble` kept an empty revision label
>    straight through a "successful" build, which is the most likely way a
>    deployed GPU image comes to lag `main` across a behaviour-significant fix.
>    Use `make images` (it passes `--profile policy`) or add the flag yourself.
> 2. **A *failed* build commits no layer**, so the tag stays resolvable and
>    byte-identical to the previous image — the build errors out but the stack
>    still comes up, on the old code.
>
> Both fail the same way: a build you believe succeeded and a tag that resolves
> are two different claims. **Check the revision labels after every rebuild** —
> `make images` prints them for you.

### Config — single source of truth
Node config for every lane lives in the canonical `strafer_bringup/config/env_*.env`
(shell, hand-edited, with the rationale comments). The compose `env_file` mirrors
under `compose/` are **generated** from them by `tests/gen_env.py` — edit canon,
then `make env-sync`. There is one canon file per lane, and a lane file layers
over a base one rather than replacing it: the sim-bridge overlay loads
`[autonomy.env, sim_bridge.env]` into `inference` only, which gets the sim-rate
values on top of the canonical ones; the executor keeps `autonomy.env` alone.
DDS vars (RMW / CYCLONEDDS_URI / ROS_DOMAIN_ID) come from the compose
`x-dds-env` anchor, not the mirror, so the self-locating `$(...)` URI never
enters a container. Deploy-only keys with no canonical home (VLM_URL / PLANNER_URL)
are a declared overlay in the generator. `make env-check` (run inside `make test`)
regenerates + byte-diffs and fails on any drift, and additionally enforces the
one-key-one-home partition, the container-env passthrough, and that the sim-only
mirror is loaded by no always-on lane.

## Build / deploy / policy / remote
```bash
cd Sim2RealLab/source/strafer_ros/deploy
sudo bash host-setup/install-host-prereqs.sh    # once per host
make images                                     # builds BOTH images + stamps the build commit
docker compose up                               # base perception slam navigation autonomy  (base/perception need hardware)
docker compose --profile policy up              # + GPU inference  (see "Policy backend")
docker compose --profile remote up              # + Zenoh bridge   (see "Zenoh / remote")

# live-edit iteration — bind-mounted SOURCE only, where the container env is
# unchanged. A config/env change still needs `up -d --force-recreate` (see
# "Applying a config change" below):
docker compose -f docker-compose.yml -f docker-compose.dev.yml up
```

### Viewer (Foxglove)
`foxglove_bridge` on `:8765` for live inspection of the domain-42 graph (TF,
costmaps, depth, `cmd_vel`, subgoals, the policy's `navigate_to_pose` feedback).
Opt-in and agnostic to which stack is up — use it for the real-robot deploy or
the sim-bridge e2e (it launches no robot nodes, just attaches to DDS):
```bash
docker compose --profile viewer up viewer      # or: make viewer
```
Connect Foxglove Studio to `ws://<robot-ip>:8765` (the bridge binds `0.0.0.0`),
or tunnel it: `ssh -L 8765:localhost:8765 <user>@<robot-ip>`. Bare-metal:
`ros2 launch strafer_bringup viewer.launch.py` (args: `viewer_port`, `use_sim_time`).

### Keyboard teleop
`teleop_twist_keyboard` on the running stack's `/cmd_vel`, the topic the driver reads, for driving
the robot by hand: mapping a room, or returning it to a start. It needs a terminal, so it runs
with `docker compose run`, which gives it a TTY:
```bash
make teleop                                    # docker compose --profile teleop run --rm teleop
```
- **Keys.** `i`/`,` drive forward and back, `j`/`l` turn, `u`/`o`/`m`/`.` combine the two, Shift
  with the same keys strafes, and any other key stops. Ctrl-C publishes a zero and exits.
- **Pace.** It starts at walking pace, 0.3 m/s and 0.6 rad/s. `q`/`w`/`e` raise the speeds 10 % per
  press with no bound in the node; the driver zeros the motors only above 1.88 m/s or 5.03 rad/s.
- **Stopping.** It publishes once per key read, with no repeat of its own. A held key repeats at
  the terminal's autorepeat, and the driver's 0.5 s watchdog stops the motors once the key is
  released.
- **Sharing the topic.** Nothing arbitrates `/cmd_vel`, so teleop and a running mission or Nav2
  interleave. Drive with no mission running.

### Policy backend (GPU inference)
The `inference` service runs `inference_policy.launch.py`, which reproduces the
canonical backend coupling and **fails loud** rather than silently degrading:
1. set `STRAFER_NAV_BACKEND=hybrid_nav2_strafer` (the depth policy's backend) or
   `strafer_direct` in canonical `strafer_bringup/config/env_autonomy.env`, then
   `make env-sync` — it is node config, so canon is its only home;
2. put the exported policy under `deploy/models/` (or point `STRAFER_MODELS_DIR`
   elsewhere — see `deploy/models/README.md`) and set
   `STRAFER_INFERENCE_MODEL_PATH=/models/<model>.onnx` in your shell or
   `deploy/.env` — it is a per-run host lever, so it is in no canon file;
3. `docker compose --profile policy up`.

An empty/missing model under a policy backend — or a non-policy backend — aborts
the inference container at launch (no silent nav2 fallback). `hybrid_nav2_strafer`
also auto-starts the rolling-subgoal generator.

> **On a lane that applies an overlay** (e.g. the sim-bridge lane), step 1's
> canon edit reaches the container through that lane's own generated mirror —
> see "One key, one home" below. Confirm with `docker compose ... config` before
> trusting a swap, and recreate rather than restart.

### Diagnostics: train↔deploy obs parity

The inference node can dump each assembled observation as JSONL for
`scripts/obs_parity.py` (contract: `strafer_inference/scripts/PARITY_SCHEMA.md`).
It reads `obs_dump_path` **once at init**, so it can only be armed at launch —
never `ros2 param set`. On the compose lane:

```bash
STRAFER_OBS_DUMP_PATH=/obs_dumps/node_obs.jsonl \
  docker compose <same flags> up -d --force-recreate inference
docker logs strafer_inference 2>&1 | grep 'obs dump ENABLED'
```

The `./obs_dumps` bind is always mounted, so arming the dump is purely this env
lever — no tracked compose file to edit.

> **Not for normal missions.** A `DEPTH`/`DEPTH_SUBGOAL` variant writes a full
> depth vector per tick at 30 Hz (~2–3 MB/s). Unset it and force-recreate when
> the capture is done. Empty/unset is the default and costs nothing per tick.

There is no separate dump-variant knob: the node stamps each record with its
loaded `policy_variant`, so a dump cannot disagree with the artifact running.

### SLAM: the map is keyed to the scene and the camera mount

RTAB-Map persists its database and **reloads it on start**. On the sim lane the
scene is procedurally regenerated, so a restarted sim is a new layout — and
reloading the previous run's map silently corrupts `/rtabmap/map` and every Nav2
`/plan` measured against it. Set a token per sim run:

```bash
STRAFER_SLAM_SCENE_TOKEN=run4        # -> ~/.ros/rtabmap_run4@<mount>.db
```

The camera mount is part of the key: `<mount>` is `CAMERA_OFFSET_X/Y/Z` in
millimetres to 0.1 mm and `CAMERA_ROLL/PITCH/YAW` in degrees to 0.01, joined by
`_`. With neither a task id nor a token (the real robot) the database is
`~/.ros/rtabmap_@<mount>.db`. It reloads on every boot of the same image. An
image built with other mount constants derives that mount's name, so it maps
fresh unless that mount was mapped before. The launch prints what it chose:
`[strafer_slam] database=<path> key=<key>`, and
`ros2 run strafer_slam database_path` prints the database a launch with the same
environment uses.

Whatever path is used, a `<db>.scene.json` sidecar records the key, and a launch
that finds a database recorded under another key, or under none, aborts with the
ways out rather than loading it; a launch that cannot write the sidecar (a full
or read-only `~/.ros`) stops before RTAB-Map starts. `database_path:=<path>`
chooses the file (its default spelling and an empty value derive it) but not
that check. `rtabmap_args:=-d` wipes and remaps: the launch removes the database
and its sidecar before it claims, so a launch that stops early leaves no map to
adopt. The launch deletes or renames no other database: the others stay in the
volume. Recreate the services on a rebuilt image together, so the TF and the key
carry the same mount. The sim bridge renders from the mount of its own commit
while the TF is these images', so run it from a commit with the images' mount, for
an older policy too; `ros2 run strafer_slam database_path` prints that mount.

### Zenoh / remote workstation
`--profile remote` starts a Zenoh bridge exposing the ROS graph on
`tcp/0.0.0.0:7447`; the workstation runs a **version-matched** bridge:
`zenoh-bridge-ros2dds -d 42 -e tcp/<robot-ip>:7447` (set `ZENOH_TAG` to match).

> **Security:** the bridge is **unauthenticated** and exposes the whole ROS graph
> on `0.0.0.0:7447`. It uses `restart: "no"` deliberately so it does not
> auto-resurrect that exposure across reboots — start it only when you need
> remote access. **Zenoh is a remote-workstation convenience, NOT the
> sim host↔robot host transport**: the A/B experiments run wired-LAN CycloneDDS; nobody
> bridges 461 KB depth over WiFi TCP mid-experiment.

## Sim-in-the-loop (no hardware, no GPU)
```bash
docker compose -f docker-compose.sim.yml up
```
Runs `bringup_sim_in_the_loop.launch.py` (description → timestamp_fixer → SLAM →
Nav2 → goal_projection → executor → foxglove) in one `strafer-cpu` container,
consuming the Isaac Sim bridge over CycloneDDS. Backend is `nav2`, so no GPU.
The sim lane's `sim.env` names the GPU image only as a pointer — there is **no
sim GPU service** (a DEPTH policy on the CPU image would run ~84 ms vs the 33 ms
budget); the sim host↔robot host A/B sessions don't need it.

## Notes
- `nvidia-ctk --set-as-default` changes the host's **default** docker runtime
  (fine on a dedicated robot host; the host-setup script only does it when the
  runtime isn't already nvidia, and only then restarts docker).
- `restart: unless-stopped` on the robot stack auto-resurrects crashed nodes on
  reboot — the node watchdogs mitigate, but be aware of the semantics.
- A stop or restart (`docker compose stop|restart`, `docker stop|restart`) sends
  SIGINT, the services' `stop_signal`: `ros2 launch` is PID 1 and catches no
  SIGTERM. Launch passes SIGINT to each node, then sends any node still running
  SIGTERM at 5 s and SIGKILL at 10 s, whatever `stop_grace_period` says.
  On that SIGINT the executor in `autonomy` cancels its active mission and
  publishes a zero `/cmd_vel` before it exits. A policy goal whose client is
  gone without a cancel, as after a crash or a SIGKILL, is aborted with a stop
  by the inference node once DDS drops the client. For the executor that is
  about 3 s after it dies: every process in `autonomy` carries the 3 s
  participant lease in `cyclonedds.autonomy.xml`, and the other containers keep
  Cyclone's 10 s default.
- **New-Jetson provisioning:** flash JP6.2 → `sudo apt install docker.io` →
  `sudo bash host-setup/install-host-prereqs.sh` → `docker compose build` → mount
  the model. Everything except the host kernel/udev/sysctl and the per-device
  TensorRT engine cache lives in images.
