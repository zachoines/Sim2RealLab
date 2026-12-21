# Sim2RealLab workspace Makefile
# Wraps colcon build/test workflows and Python lint/format tools.

SHELL := /bin/bash
VENV_VLM := .venv_vlm

# Host-specific paths. Override per-host by setting these in .env (see
# .env.example for the documented list); `source env_setup.sh` exports
# them into the shell environment that `make` inherits. The defaults
# below exist only so `make` still runs if .env has not been sourced.
COLCON_WS ?= $(HOME)/strafer_ws
ISAACLAB ?= $(HOME)/Documents/repos/IsaacLab/isaaclab.sh
CONDA_ROOT ?= $(HOME)/miniconda3
CONDA_ENV ?= env_isaaclab3

.PHONY: build test test-unit test-driver test-ros test-autonomy test-vlm test-sim test-dgx test-jetson test-lab test-lab-pure \
        test-claude claude-guard-install lint lint-fix format format-check clean kill \
        launch launch-nav launch-autonomy launch-sim images up teleop submit submit-deploy down clean-map \
        env-sync env-check docs-check \
        install-tools udev serve-vlm serve-planner check-nvrtc help \
        sim-bridge sim-bridge-gui sim-harness harness-smoke

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

# ---------- Build ----------

build: ## Build all ROS2 packages with colcon
	cd $(COLCON_WS) && source /opt/ros/humble/setup.bash && \
		colcon build --symlink-install

# ---------- Test ----------
# Per-suite building blocks, then per-host umbrellas. Run the umbrella for
# your host — `make test` auto-dispatches (Isaac Lab found -> test-sim,
# colcon found -> test-jetson); each suite runs in its own env. The
# strafer_lab Kit + pure-Python suites are `test-lab` / `test-lab-pure`,
# defined further down.

# Interpreter for the autonomy tests. Host-agnostic default (`python`); the
# test-sim umbrella overrides it to .venv_vlm, which carries strafer_autonomy.
AUTONOMY_PY ?= python

test-autonomy: ## Planner/executor unit tests — host-agnostic (needs strafer_autonomy + pytest in the chosen interpreter)
	@# Host-agnostic: runs in $(AUTONOMY_PY) (the active `python` by default;
	@# the test-sim umbrella pins it to .venv_vlm). A plain conda `base` has
	@# neither pytest nor strafer_autonomy, so fail with guidance rather than
	@# a cryptic "No module named pytest". PYTHONPATH cleared so the vendored
	@# ROS 2 (3.11) site-packages env_setup.sh adds can't leak launch_testing
	@# into pytest's plugin autoload.
	@# Tests whose cross-lane deps (fastapi / chromadb / networkx / shapely /
	@# strafer_vlm) are absent skip themselves, so this suite is green on either
	@# lane — the robot just covers less. A host with no pytest at all falls back
	@# to the container, loudly, because that covers less still.
	@if PYTHONPATH= $(AUTONOMY_PY) -c "import pytest" >/dev/null 2>&1; then \
		PYTHONPATH= $(AUTONOMY_PY) -m pytest source/strafer_autonomy/tests/ \
			-m "not requires_ros" -v $(PYTEST_ARGS); \
	else \
		echo "[test-autonomy] '$(AUTONOMY_PY)' has no pytest — falling back to the container."; \
		echo "[test-autonomy] The image carries no workstation deps, so the cross-lane"; \
		echo "[test-autonomy] tests SKIP there. Run this on the workstation for full coverage:"; \
		echo "[test-autonomy]   make test-sim, or make test-autonomy AUTONOMY_PY=$(VENV_VLM)/bin/python"; \
		tools/run_ros_tests.sh autonomy $(PYTEST_ARGS); \
	fi

test-vlm: ## VLM service tests — needs .venv_vlm, the services host's env
	@if [ ! -x "$(VENV_VLM)/bin/python" ]; then \
		echo "ERROR: $(VENV_VLM) not found — bootstrap it first (see source/strafer_vlm/README.md)."; \
		exit 1; \
	fi
	PYTHONPATH= $(VENV_VLM)/bin/python -m pytest source/strafer_vlm/tests/ -v

# Extra pytest arguments for the robot-stack suites:
#   make test-ros PYTEST_ARGS="-k Starvation -v"
PYTEST_ARGS ?=

# Both suites go through tools/run_ros_tests.sh, which uses the host's ROS
# toolchain when there is one and strafer-cpu:humble otherwise — the robot host
# is container-primary and carries no bare-metal ROS, colcon or pytest.
#
# It drives pytest rather than `colcon test`: colcon's ament_python task invokes
# `python3 -m unittest -v` with no discovery arguments, which collects nothing
# and still reports OK, so a colcon-driven gate passes without running a test.
test-ros: ## ROS 2 package tests — native ROS if present, else in strafer-cpu:humble
	@tools/run_ros_tests.sh ros $(PYTEST_ARGS)

test-driver: ## strafer_driver unit tests — native ROS if present, else in strafer-cpu:humble
	@tools/run_ros_tests.sh driver $(PYTEST_ARGS)

test-claude: ## The Claude Code package's tests: the Bash guard, the package limits and the component map (stdlib only, no Kit)
	@python3 -m unittest discover -s .claude/tests -p 'test_*.py'

# The copy of the Bash guard that a host's user settings call, for sessions that start outside a checkout.
# It is taken from GUARD_REF, checked as the hook runs it, and renamed into place, so a running session
# never reads a partial or unchecked file. User settings are not touched.
GUARD_REF ?= origin/main

claude-guard-install: ## Install the Bash guard at GUARD_REF (default origin/main) as ~/.claude/hooks/guard_bash.py: checked first, then renamed into place; edits no settings
	@dest="$(HOME)/.claude/hooks/guard_bash.py"; \
	mkdir -p "$$(dirname "$$dest")" || exit 1; \
	tmp="$$(mktemp "$$dest.XXXXXX")" || exit 1; \
	trap 'rm -f "$$tmp"' EXIT; \
	git show "$(GUARD_REF):.claude/hooks/guard_bash.py" > "$$tmp" || { \
		echo "[claude-guard-install] cannot read .claude/hooks/guard_bash.py at $(GUARD_REF)"; exit 1; }; \
	hook() { printf '{"tool_name":"Bash","tool_input":{"command":"%s"}}' "$$2" | \
		sh -c 'python3 "$$1" || exit 2' sh "$$1" >/dev/null 2>&1; echo $$?; }; \
	[ "$$(hook "$$tmp" true)" = 0 ] || { echo "[claude-guard-install] the guard does not let 'true' run"; exit 1; }; \
	[ "$$(hook "$$tmp" 'gh pr comment 1 --body x')" = 2 ] || { \
		echo "[claude-guard-install] the guard does not refuse gh pr comment"; exit 1; }; \
	[ "$$(hook "$$tmp.missing" true)" = 2 ] || { \
		echo "[claude-guard-install] the hook command does not block when the script is missing"; exit 1; }; \
	chmod 644 "$$tmp" && mv -f "$$tmp" "$$dest" || exit 1; \
	trap - EXIT; \
	echo "[claude-guard-install] checked: true -> 0, gh pr comment -> 2, missing script -> 2"; \
	echo "[claude-guard-install] installed from $(GUARD_REF) at $$(git rev-parse --short "$(GUARD_REF)")"; \
	sha256sum "$$dest"

test-sim: ## Sim-area umbrella — env-check + docs-check + test-claude + autonomy + vlm + lab, each in its env; more than the Kit suites under test_sim/. SKIP_KIT=1 swaps the heavy Kit suite for the fast pure-Python lab half.
	@rc=0; \
	$(MAKE) --no-print-directory env-check || rc=1; \
	$(MAKE) --no-print-directory docs-check || rc=1; \
	$(MAKE) --no-print-directory test-claude || rc=1; \
	$(MAKE) --no-print-directory test-autonomy AUTONOMY_PY=$(VENV_VLM)/bin/python || rc=1; \
	$(MAKE) --no-print-directory test-vlm || rc=1; \
	if [ "$$SKIP_KIT" = "1" ]; then \
		echo "[test-sim] SKIP_KIT=1 — running test-lab-pure (no Kit boot) instead of test-lab"; \
		$(MAKE) --no-print-directory test-lab-pure || rc=1; \
	else \
		$(MAKE) --no-print-directory test-lab || rc=1; \
	fi; \
	exit $$rc

test-dgx: ## (deprecated) alias for test-sim
	@echo "note: 'make test-dgx' was renamed — use 'make test-sim'."
	@$(MAKE) --no-print-directory test-sim

test-jetson: ## Jetson e2e umbrella — env-check + docs-check + test-claude + autonomy + ros + driver
	@# Every step runs; the summary names each one so a partial run cannot be
	@# mistaken for a full one, and any failure fails the umbrella.
	@rc=0; summary=""; \
	for step in env-check docs-check test-claude test-autonomy test-ros test-driver; do \
		echo "=== $$step ==="; \
		if $(MAKE) --no-print-directory $$step; then \
			summary="$$summary\n  ok      $$step"; \
		else \
			summary="$$summary\n  FAILED  $$step"; rc=1; \
		fi; \
	done; \
	echo; echo "=== test-jetson summary ==="; printf "%b\n" "$$summary"; \
	[ $$rc -eq 0 ] && echo "  -> GREEN" || echo "  -> FAILURES above"; \
	exit $$rc

test: ## Auto-dispatch to the per-host umbrella (Isaac Lab found -> test-sim, colcon found -> test-jetson)
	@if [ -x "$(ISAACLAB)" ]; then \
		echo "[test] Isaac Sim found ($(ISAACLAB)) — running test-sim"; \
		$(MAKE) --no-print-directory test-sim; \
	elif command -v colcon >/dev/null 2>&1; then \
		echo "[test] colcon found — running test-jetson"; \
		$(MAKE) --no-print-directory test-jetson; \
	else \
		echo "[test] Host not detected. Run 'make test-sim' or 'make test-jetson' explicitly."; \
		exit 1; \
	fi

test-unit: ## (deprecated) alias for test-driver
	@echo "note: 'make test-unit' was renamed — use 'make test-driver'."
	@$(MAKE) --no-print-directory test-driver

# ---------- Lint / Format ----------

lint: ## Run flake8 on all Python source
	python3 -m flake8 source/strafer_ros/ source/strafer_shared/ source/strafer_lab/scripts/ \
		--max-line-length 100 --extend-ignore=E203,W503

lint-fix: ## Auto-fix lint issues with autopep8
	python3 -m autopep8 --in-place --recursive --max-line-length 100 \
		source/strafer_ros/ source/strafer_shared/ source/strafer_lab/scripts/

format: ## Run black on all Python source
	python3 -m black source/strafer_ros/ source/strafer_shared/ source/strafer_lab/scripts/

format-check: ## Check formatting without modifying files
	python3 -m black --check source/strafer_ros/ source/strafer_shared/ source/strafer_lab/scripts/

# ---------- Launch (containerized; container-primary — see source/strafer_ros/deploy/README.md) ----------
# `make build` above stays colcon (the test targets need a bare-metal workspace).
# Container images are `make images`. Bare-metal `ros2 launch` remains available for
# direct single-node debugging (source the ws + env and launch by hand).

DEPLOY_DIR   := source/strafer_ros/deploy
SIM_COMPOSE  := docker compose -f $(DEPLOY_DIR)/docker-compose.sim.yml
FULL_COMPOSE := docker compose -f $(DEPLOY_DIR)/docker-compose.yml

# The compose env_file mirrors (deploy/compose/*.env) are GENERATED from the
# canonical strafer_bringup/config/env_*.env — single source of truth. Edit canon,
# then `make env-sync`. `make env-check` (run inside `make test`) fails on drift.
env-sync: ## Regenerate the compose env mirrors from canonical strafer_bringup/config/env_*.env
	python3 $(DEPLOY_DIR)/tests/gen_env.py --write

env-check: ## Verify the compose env mirrors + DDS anchors match canon (fails on drift; run by `make test`)
	@python3 $(DEPLOY_DIR)/tests/check_env_sync.py

docs-check: ## Check tracked files for the former in-tree homes of briefs and records, the board's and the deferred-work list's file names, and dated directory names; TASKS_CLONE=<path> ARTIFACTS_CLONE=<path> add brief and record names (run by `make test`)
	@python3 tools/check_transient_refs.py $(if $(TASKS_CLONE),--tasks "$(TASKS_CLONE)") $(if $(ARTIFACTS_CLONE),--records "$(ARTIFACTS_CLONE)")

# Stamped into org.opencontainers.image.revision on both images and echoed by
# every container's entrypoint, so a deploy running old code says so. The
# `-dirty` suffix marks uncommitted tracked changes.
GIT_REVISION := $(shell git rev-parse --short=12 HEAD 2>/dev/null || echo unknown)$(shell git diff --quiet HEAD 2>/dev/null || echo -dirty)

images: ## Build the strafer-cpu + strafer-gpu container images (stamps the build commit into both)
	@# --profile policy is load-bearing: compose skips services whose profile is
	@# inactive, so a bare build leaves strafer-gpu (the `inference` service)
	@# untouched and still exits 0.
	@echo "[images] stamping org.opencontainers.image.revision=$(GIT_REVISION)"
	STRAFER_GIT_REVISION=$(GIT_REVISION) $(FULL_COMPOSE) --profile policy build
	@echo "[images] built revisions:"
	@for t in strafer-cpu:humble strafer-gpu:humble; do \
		printf "  %-20s %s\n" "$$t" "$$(docker inspect -f '{{index .Config.Labels "org.opencontainers.image.revision"}}' $$t 2>/dev/null || echo '<missing>')"; \
	done
	@echo "[images] Both must read $(GIT_REVISION). A failed build commits no layer, so the"
	@echo "[images] old tag stays resolvable and a stale stack runs unannounced — check the"
	@echo "[images] labels above before trusting a rebuild."

launch-sim: ## Sim-in-the-loop in a container (consumes the sim host's bridge; foxglove :8765). Config: deploy/compose/sim.env.
	$(SIM_COMPOSE) up

viewer: ## Foxglove viewer (foxglove_bridge :8765) on the running deploy stack (real-robot OR sim-bridge). Connect ws://<robot-ip>:8765.
	$(FULL_COMPOSE) --profile viewer up viewer

teleop: ## Keyboard drive on the running deploy stack's /cmd_vel, starting at walking pace (needs a terminal; Ctrl-C stops and exits)
	$(FULL_COMPOSE) --profile teleop run --rm teleop

up: ## Full robot deploy: base+perception+slam+navigation+autonomy containers (needs hardware). Config: edit canonical strafer_bringup/config/env_autonomy.env, then make env-sync.
	$(FULL_COMPOSE) up

launch: up ## Alias for `up` (containerized full deploy)
launch-nav: up ## Alias for `up`

launch-autonomy: ## Full deploy + GPU policy inference (--profile policy; set STRAFER_NAV_BACKEND + model in canonical strafer_bringup/config/env_autonomy.env, then make env-sync)
	$(FULL_COMPOSE) --profile policy up

submit: ## Submit a mission to the running SIM container:  make submit CMD="go to the chair"
	@if [ -z "$(CMD)" ]; then echo 'Usage: make submit CMD="<natural-language command>"  (docker-compose.yml deploy configuration: make submit-deploy)'; exit 1; fi
	$(SIM_COMPOSE) exec -e STRAFER_MISSION_CMD="$(CMD)" strafer-sim bash -lc 'source /opt/ros/humble/setup.bash && source /ws/install/setup.bash && exec strafer-autonomy-cli submit "$$STRAFER_MISSION_CMD"'

submit-deploy: ## Submit a mission to the running DEPLOY autonomy container:  make submit-deploy CMD="..."
	@if [ -z "$(CMD)" ]; then echo 'Usage: make submit-deploy CMD="<natural-language command>"'; exit 1; fi
	$(FULL_COMPOSE) exec -e STRAFER_MISSION_CMD="$(CMD)" autonomy bash -lc 'source /opt/ros/humble/setup.bash && source /ws/install/setup.bash && exec strafer-autonomy-cli submit "$$STRAFER_MISSION_CMD"'

down: ## Stop + remove the strafer containers (the docker-compose.sim.yml and docker-compose.yml deploy configurations)
	-$(SIM_COMPOSE) down
	-$(FULL_COMPOSE) down

# ---------- Clean ----------

clean: ## Remove colcon build artifacts
	cd $(COLCON_WS) && rm -rf build/ install/ log/

clean-map: ## Delete the RTAB-Map databases (container volumes + any bare-metal copy); run make down first
	@for v in strafer_strafer_ros_home strafer-sim_strafer_ros_home; do \
		docker volume inspect $$v >/dev/null 2>&1 || continue; \
		docker volume rm $$v >/dev/null || { echo "clean-map: could not remove $$v; if a container still holds it, run make down first." >&2; exit 1; }; \
		echo "removed volume $$v"; \
	done
	-rm -f $(HOME)/.ros/rtabmap*.db $(HOME)/.ros/rtabmap*.db.scene.json $(HOME)/.ros/rtabmap*.db.scene.json.tmp
	@echo "RTAB-Map databases removed; SLAM starts fresh on next launch."

# ---------- Kill ----------

kill: ## Kill all running ROS2 / strafer processes
	@# Bracket each token's first char (e.g. [r]os2) so the regex matches
	@# real cmdlines but not pkill's own shell (which carries this literal
	@# pattern); otherwise pkill -9 SIGKILLs its own recipe shell mid-scan.
	@pkill -9 -f "[r]os2|[r]tabmap|[n]av2_|[r]ealsense2_camera_node|[t]imestamp_fixer|[i]mu_filter_madgwick|[d]epth_downsampler|[r]oboclaw|[d]epthimage|[v]alidate_drive|[f]oxglove_bridge|[s]trafer-executor|[g]oal_projection|[s]trafer_inference|[s]trafer_subgoal_generator" 2>/dev/null || true
	@sleep 0.5
	@echo "All ROS processes killed."

# ---------- Setup ----------

install-tools: ## Install black, autopep8 (flake8 is already available via ROS)
	pip install black 'autopep8>=2,<3' --no-deps

udev: ## Install udev rules for RoboClaw symlinks (requires sudo)
	sudo cp source/strafer_ros/99-strafer.rules /etc/udev/rules.d/
	sudo udevadm control --reload-rules
	sudo udevadm trigger
	@echo "Verify with: ls -la /dev/roboclaw*"

# ---------- Services host: planner and VLM ----------

serve-vlm: check-nvrtc ## Start VLM grounding service on port 8100
	$(VENV_VLM)/bin/uvicorn strafer_vlm.service.app:create_app \
		--factory --host 0.0.0.0 --port $${GROUNDING_PORT:-8100}

serve-planner: check-nvrtc ## Start LLM planner service on port 8200
	$(VENV_VLM)/bin/uvicorn strafer_autonomy.planner.app:create_app \
		--factory --host 0.0.0.0 --port $${PLANNER_PORT:-8200}

# The editable bindings, read from setuptools' finder shims rather than by
# importing. An inherited PYTHONPATH satisfies an import from any clone, so a
# resolve-by-import check passes while the editables still name a stale tree —
# which is exactly the split the guard below exists to catch. The shims carry an
# absolute path per package and no rename or move rewrites them.
define EDITABLE_CLONES
import glob, os, re, sys, sysconfig
sp = sysconfig.get_paths()["purelib"]
roots = set()
for f in glob.glob(os.path.join(sp, "__editable___isaaclab*_finder.py")):
    for pkg, path in re.findall(r"'([A-Za-z_][\w.]*)':\s*'([^']+)'", open(f).read()):
        top = pkg.split(".")[0]
        m = re.match(r"(.*)/source/" + re.escape(top) + r"(?:/|$$)", path)
        if m:
            roots.add(os.path.realpath(m.group(1)))
if not roots:
    sys.exit("no isaaclab_* editable finders under " + sp)
print("\n".join(sorted(roots)))
endef
export EDITABLE_CLONES

define EDITABLE_CLONES_VERBOSE
import glob, os, re, sysconfig
sp = sysconfig.get_paths()["purelib"]
seen = {}
for f in glob.glob(os.path.join(sp, "__editable___isaaclab*_finder.py")):
    for pkg, path in re.findall(r"'([A-Za-z_][\w.]*)':\s*'([^']+)'", open(f).read()):
        top = pkg.split(".")[0]
        m = re.match(r"(.*)/source/" + re.escape(top) + r"(?:/|$$)", path)
        if m:
            seen.setdefault(os.path.realpath(m.group(1)), set()).add(top)
for root in sorted(seen):
    print(root + "  <- " + ", ".join(sorted(seen[root])))
endef
export EDITABLE_CLONES_VERBOSE

test-lab: ## Run ALL strafer_lab tests in env_isaaclab3 — Kit suites (run_tests.py) + pure-Python (tests/). The canonical strafer_lab gate.
	@# Both halves live in env_isaaclab3: the Kit suites need the bespoke
	@# run_tests.py wrapper (it reads each suite's JUnit XML through Kit's noise),
	@# while tests/ runs as plain pytest with no Kit boot. lerobot coexists
	@# with the env's CUDA torch, so the harness suite folded in here (and
	@# gained pxr) — no separate venv. Both halves always run; the target
	@# exits non-zero if either failed. env_setup.sh supplies LD_PRELOAD and
	@# scrubs the vendored-ROS2 path off PYTHONPATH so pytest autoload stays
	@# clean. isaaclab.sh picks its interpreter from VIRTUAL_ENV first and
	@# CONDA_PREFIX second, so the Kit half runs in whatever env is active —
	@# hence the activate, and the checks that nothing else is selected and that
	@# the pure half's interpreter is the same one. A third check pairs the
	@# clone: isaaclab.sh exports its own clone's source/isaaclab on PYTHONPATH,
	@# so an env whose editables point elsewhere splits the two halves silently.
	@source env_setup.sh && \
		source $(CONDA_ROOT)/etc/profile.d/conda.sh && \
		conda activate $(CONDA_ENV) || exit 1; \
		[ -z "$$VIRTUAL_ENV" ] || { \
			echo "[test-lab] VIRTUAL_ENV=$$VIRTUAL_ENV is set; isaaclab.sh prefers it over the"; \
			echo "[test-lab] conda env, so the Kit half would run somewhere else. Deactivate it first."; \
			exit 1; }; \
		[ -n "$$STRAFER_ISAACLAB_PYTHON" ] || { \
			echo "[test-lab] STRAFER_ISAACLAB_PYTHON is unset — source env_setup.sh first."; \
			exit 1; }; \
		[ "$$(dirname "$$(dirname "$$STRAFER_ISAACLAB_PYTHON")")" = "$$CONDA_PREFIX" ] || { \
			echo "[test-lab] the two halves would not test the same environment:"; \
			echo "[test-lab]   Kit half   -> CONDA_ENV=$(CONDA_ENV) (from $(origin CONDA_ENV)), active prefix $$CONDA_PREFIX"; \
			echo "[test-lab]   pure half  -> STRAFER_ISAACLAB_PYTHON=$$STRAFER_ISAACLAB_PYTHON"; \
			echo "[test-lab] origin 'environment' means env_setup.sh exported it from .env; 'file' means the Makefile default."; \
			exit 1; }; \
		lab_clone="$$(cd "$$(dirname "$(ISAACLAB)")" 2>/dev/null && pwd -P)"; \
		[ -n "$$lab_clone" ] || { \
			echo "[test-lab] ISAACLAB=$(ISAACLAB) (from $(origin ISAACLAB)) is not inside a directory that exists."; \
			exit 1; }; \
		env_clones="$$("$$STRAFER_ISAACLAB_PYTHON" -c "$$EDITABLE_CLONES" 2>&1)" || { \
			echo "[test-lab] cannot read $(CONDA_ENV)'s isaaclab_* editable bindings:"; \
			echo "[test-lab]   $$env_clones"; \
			exit 1; }; \
		[ "$$env_clones" = "$$lab_clone" ] || { \
			echo "[test-lab] the two halves would not test the same Isaac Lab clone:"; \
			echo "[test-lab]   Kit half   -> ISAACLAB=$(ISAACLAB) (from $(origin ISAACLAB)), clone $$lab_clone"; \
			echo "[test-lab]   pure half  -> $(CONDA_ENV)'s isaaclab_* editables ->"; \
			"$$STRAFER_ISAACLAB_PYTHON" -c "$$EDITABLE_CLONES_VERBOSE" | sed 's/^/[test-lab]     /'; \
			echo "[test-lab] isaaclab.sh puts only its own clone's source/isaaclab on PYTHONPATH, so a split pair"; \
			echo "[test-lab] imports isaaclab from one clone and isaaclab_tasks/_assets/_rl from the other, silently."; \
			exit 1; }; \
		rc=0; \
		$(ISAACLAB) -p source/strafer_lab/run_tests.py all || rc=1; \
		$$STRAFER_ISAACLAB_PYTHON -m pytest source/strafer_lab/tests/ || rc=1; \
		exit $$rc

test-lab-pure: ## Fast strafer_lab iteration — the pure-Python tests/ only (no Kit boot, ~seconds) in env_isaaclab3
	@source env_setup.sh && \
		$$STRAFER_ISAACLAB_PYTHON -m pytest source/strafer_lab/tests/ -v

check-nvrtc: ## Verify NVRTC symlinks point to system CUDA 13.0
	@NVRTC_DIR="$(VENV_VLM)/lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib"; \
	if [ ! -L "$$NVRTC_DIR/libnvrtc.so.12" ]; then \
		echo "ERROR: $$NVRTC_DIR/libnvrtc.so.12 is not a symlink."; \
		echo "Run the NVRTC fix from source/strafer_vlm/README.md (Install)"; \
		exit 1; \
	fi; \
	TARGET=$$(readlink -f "$$NVRTC_DIR/libnvrtc.so.12"); \
	if echo "$$TARGET" | grep -q "cuda-13"; then \
		echo "NVRTC: OK ($$TARGET)"; \
	else \
		echo "ERROR: NVRTC symlink points to $$TARGET (expected cuda-13.x)"; \
		echo "Run the NVRTC fix from source/strafer_vlm/README.md (Install)"; \
		exit 1; \
	fi

# ---------- Sim host: sim-in-the-loop bridge ----------

sim-bridge: ## Launch Isaac Sim + ROS 2 bridge (headless)
	@source env_setup.sh && \
		source $(CONDA_ROOT)/etc/profile.d/conda.sh && \
		conda activate $(CONDA_ENV) && \
		echo "[sim-bridge] ROS_DISTRO=$$ROS_DISTRO, LD_LIBRARY_PATH head: $$(echo $$LD_LIBRARY_PATH | cut -d: -f1)" && \
		tools/kit_boot_watchdog.sh --label sim-bridge -- \
			$(ISAACLAB) -p source/strafer_lab/scripts/run_sim_in_the_loop.py \
			--mode bridge --headless --enable_cameras \
			$${SCENE_NAME:+--scene-name $$SCENE_NAME} \
			$${SCENE_USD:+--scene-usd $$SCENE_USD}

sim-bridge-gui: ## Launch Isaac Sim + ROS 2 bridge with the viewport open
	@source env_setup.sh && \
		source $(CONDA_ROOT)/etc/profile.d/conda.sh && \
		conda activate $(CONDA_ENV) && \
		echo "[sim-bridge-gui] ROS_DISTRO=$$ROS_DISTRO, LD_LIBRARY_PATH head: $$(echo $$LD_LIBRARY_PATH | cut -d: -f1)" && \
		tools/kit_boot_watchdog.sh --label sim-bridge-gui -- \
			$(ISAACLAB) -p source/strafer_lab/scripts/run_sim_in_the_loop.py \
			--mode bridge --enable_cameras --viz kit \
			$${SCENE_NAME:+--scene-name $$SCENE_NAME} \
			$${SCENE_USD:+--scene-usd $$SCENE_USD}

sim-harness: ## Run sim-in-the-loop autonomous mission sweep (metadata travels in the scene USD)
	@if { [ -z "$$SCENE_NAME" ] && [ -z "$$SCENE_USD" ]; } || [ -z "$$OUTPUT_DIR" ]; then \
		echo "Usage: { SCENE_NAME=<name> | SCENE_USD=<path> } OUTPUT_DIR=<path> [MAX_MISSIONS=N] make sim-harness"; \
		exit 1; \
	fi
	@source env_setup.sh && \
		source $(CONDA_ROOT)/etc/profile.d/conda.sh && \
		conda activate $(CONDA_ENV) && \
		tools/kit_boot_watchdog.sh --label sim-harness -- \
			$(ISAACLAB) -p source/strafer_lab/scripts/run_sim_in_the_loop.py \
			--mode harness \
			$${SCENE_NAME:+--scene-name $$SCENE_NAME} \
			$${SCENE_USD:+--scene-usd $$SCENE_USD} \
			--output $$OUTPUT_DIR \
			$${MAX_MISSIONS:+--max-missions $$MAX_MISSIONS} \
			--headless --enable_cameras

harness-smoke: ## Jetson-free Kit smoke of the bridge harness capture path (scripted /cmd_vel)
	@source env_setup.sh && \
		source $(CONDA_ROOT)/etc/profile.d/conda.sh && \
		conda activate $(CONDA_ENV) && \
		tools/kit_boot_watchdog.sh --label harness-smoke -- \
			$(ISAACLAB) -p source/strafer_lab/scripts/bridge_harness_smoke.py \
			$${SCENE:+--scene $$SCENE} \
			$${OUTPUT_DIR:+--output $$OUTPUT_DIR} \
			$${SMOKE_STEPS:+--steps $$SMOKE_STEPS} \
			$${REQUIRE_DETECTIONS:+--require-detections}
