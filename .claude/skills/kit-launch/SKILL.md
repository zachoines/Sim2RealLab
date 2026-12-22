---
name: kit-launch
description: Run Isaac Sim work on a sim host — a Kit suite through run_tests.py with the result read from its JUnit XML, a training, evaluation or capture script under the boot watchdog, or the bridge; as a user unit with its log on durable disk, stopped by PID or process group, with the GPU read before and after.
when_to_use: Whenever the work boots Kit — a Kit suite under source/strafer_lab/test_sim/, a training, evaluation, export or capture run, a video recording, or the sim-in-the-loop bridge.
---
# Kit launch

**Area:** `sim`. **Component:** none (the whole area). **Relevance trigger:** condition: the work ran Kit (a
Kit suite, a training, evaluation or capture run, or the bridge), as its PR bodies or record show.

One Kit launch, start to finish. Per-host practice (interpreter paths, unit names, where long logs go) lives
in the host's `.claude/topology.local.md` or `CLAUDE.local.md`, not here.

## 1. Before: the host and the GPU

- This must be a sim host (`.claude/topology.local.md` says which machine that is). Kit is never started on
  the robot host.
- Read the GPU first. Another session's Kit process on it means stop and ask, not share.

```bash
nvidia-smi                       # processes and memory; on aarch64 the GPU memory reads [N/A]
free -h                          # on aarch64 the GPU shares host memory: watch this instead
ls /dev/shm | grep -ci carb      # carb shared-memory files already present, before your run
```

## 2. Long runs are user units with durable logs

A reboot wipes `/tmp`, and a session can end mid-run. Anything longer than a few minutes runs as a user
unit, its log in the checkout's `logs/` folder (git-ignored) or an evidence folder, never `/tmp`. A user unit
does not inherit the calling shell's environment, so it sets up its own, as the Make targets do: `env_setup.sh`
loads `ISAACLAB`, `CONDA_ROOT` and `CONDA_ENV` from the host's `.env`, and the Isaac Sim conda env is activated:

```bash
mkdir -p logs
systemd-run --user --unit=kit-noise-models --same-dir --collect bash -c \
  'source env_setup.sh && source "$CONDA_ROOT/etc/profile.d/conda.sh" && conda activate "$CONDA_ENV" &&
   "$ISAACLAB" -p source/strafer_lab/run_tests.py noise_models > logs/kit-noise-models.log 2>&1'
systemctl --user status kit-noise-models --no-pager      # the main PID
journalctl --user -u kit-noise-models --no-pager | tail -20
```

**From a clone or worktree.** There `env_setup.sh` finds no `.env`, and the editable installs can import the main
checkout's code instead of the worktree's. Set both up as `kit-free-suite` does (its clone-or-worktree note in
step 1, and its step 3), inside the unit's command: load the main checkout's `.env`
(`set -a; . <main>/.env; set +a`) before `env_setup.sh`, and export `PYTHONPATH` naming the worktree's packages.
Then, in the same command and before the run, print the `__file__` paths with `kit-free-suite`'s step 3 print
under `$ISAACLAB -p`, without its `PYTHONPATH=` prefix so it shows what the exported `PYTHONPATH` imports, into a
log of its own (`> logs/<unit>-imports.log 2>&1`: the run's redirect truncates its log), and read the paths before
any result.

Record the unit name and the main PID when it starts; they are how the run is stopped (step 5).

## 3. Kit suites

In a shell set up the same way (`env_setup.sh` sourced, the Isaac Sim conda env active):

```bash
$ISAACLAB -p source/strafer_lab/run_tests.py noise_models        # one suite; several may be named; all runs all
```

- The suites are the keys of `SUITES` in `source/strafer_lab/run_tests.py`: terminations, events, commands,
  observations, curriculums, rewards, sensors, actions, env, noise_models, depth_noise, imu, obs_dump,
  camera_jitter, command_markers.
- `run_tests.py` puts each suite under `tools/kit_boot_watchdog.sh`, which relaunches a boot that stalls, and
  passes `--junit-xml`.
- **The result is the JUnit XML, not the exit code.** A session that never finishes still exits 0. The XML is
  `source/strafer_lab/test_results_<suite>.xml`, or one `test_results_<suite>_<file>.xml` per file for the
  suites that run each file in its own process (depth_noise, rewards, imu). A failing suite's XML is also
  copied aside as `test_results_<suite>-FAILRUN-<stamp>.xml`.

```bash
python3 - source/strafer_lab/test_results_noise_models.xml <<'EOF'
import sys, xml.etree.ElementTree as ET
s = ET.parse(sys.argv[1]).getroot().find(".//testsuite")
print({k: s.get(k) for k in ("tests", "failures", "errors", "skipped", "time")})
EOF
```

- A raw `pytest` over `test_sim/` is refused by the Bash guard: outside the watchdog nothing relaunches a
  stalled boot, and a failing raw run leaves a carb shared-memory pair in `/dev/shm`. One file alone runs
  under the watchdog with a JUnit flag:

```bash
tools/kit_boot_watchdog.sh --log logs/one-file.log -- $ISAACLAB -p -m pytest \
  source/strafer_lab/test_sim/env/test_obs_contract.py --junit-xml=logs/one-file.xml
```

## 4. Scripts and the bridge

```bash
tools/kit_boot_watchdog.sh --log logs/train.log -- \
  $ISAACLAB -p source/strafer_lab/scripts/train_strafer_navigation.py --headless --num_envs 64
$ISAACLAB -p source/strafer_lab/scripts/play_strafer_navigation.py --env <env-id> \
  --checkpoint <model.pt> --headless --video --video_length 600
make sim-bridge          # Isaac Sim + the ROS 2 bridge, headless; make sim-bridge-gui opens the viewport
```

- `make sim-bridge`, `make sim-harness` and `make harness-smoke` already run under the watchdog.
- The bridge serves a robot stack running elsewhere. Nothing is started on the robot host from here: the
  robot host's own session starts its side, under its motor-safety gates, and says when it is up.
- Any figure the run prints (counts, timings, rates) is quoted from the output, with the command that made it.

## 5. Stop and clean up

```bash
systemctl --user stop kit-noise-models                 # a unit
ps -o pid=,pgid=,args= --ppid <watchdog-pid>           # the watchdog runs Kit in its own process group
kill -INT -- -<pgid>                                   # signal that group by number
kill -INT <pid>                                        # or a PID recorded at launch
```

- Never `pkill -f` or `pgrep -f`: the pattern also matches the shell that runs it. A pattern built at run
  time and matched with `awk index()` is the fallback.
- After the run: `nvidia-smi` shows no process of yours, and `ls /dev/shm` shows no carb pair your run added.
  Remove only your own files, by exact name.
