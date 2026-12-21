---
name: kit-free-suite
description: Run strafer_lab's Kit-free tests and report the counts they print; check a composed env cfg in plain Python; import a worktree's code instead of the checkout the editable installs point at. No Isaac Sim boot.
when_to_use: First, before any Kit run, after a change under source/strafer_lab or source/strafer_shared; when asked to run the lab tests that need no Kit, or to check an env cfg, a golden's input or a shared constant without booting Isaac Sim.
---
# Kit-free suite

**Area:** `sim`. **Component:** none (the whole area). **Relevance trigger:** paths: area `sim`.

The pure-Python half of strafer_lab runs in seconds and boots no Kit, so it runs first; a Kit suite runs
only for what it cannot show. The module that says what each part does is in `docs/context/`; the
inventory of tools and scripts is `docs/context/tools-and-scripts.md`.

## 1. Run the suite

```bash
make test-lab-pure                         # source env_setup.sh, then pytest over source/strafer_lab/tests/ -v
CUDA_VISIBLE_DEVICES= make test-lab-pure   # the same with the GPU hidden
```

- `make test-lab-pure` runs `source/strafer_lab/tests/` with the Isaac Sim env's interpreter
  (`STRAFER_ISAACLAB_PYTHON`, set by `env_setup.sh` from the host's `.env`).
- In a clone or worktree there is no `.env`: export `STRAFER_ISAACLAB_PYTHON` (the interpreter the main
  checkout's `.env` names) and `PYTHONPATH` as in step 3 before `make test-lab-pure`, or the run imports and
  tests the main checkout's code.
- Some contract tests add CUDA cases when a GPU is visible, so the counts differ between a GPU-visible and
  a GPU-hidden run. Hide the GPU unless the work needs it, and say which it was.
- Report the counts the run printed: passed, failed, skipped, errors, and the wall time. Quote the summary
  line; never a count of your own.
- A narrower run is plain pytest over a path under `source/strafer_lab/tests/`:

```bash
source env_setup.sh && $STRAFER_ISAACLAB_PYTHON -m pytest source/strafer_lab/tests/navigation -q
```

Nothing under `source/strafer_lab/test_sim/` belongs here: its conftest starts Isaac Sim at import, so a
pytest that collects it is a Kit run. That includes a bare `pytest` from the repository root or from
`source/strafer_lab/`, which collects `test_sim/` too.

## 2. A composed env cfg in plain Python

The navigation env cfgs build without Kit in a few seconds once `env_setup.sh` has set `LD_PRELOAD`:

```bash
source env_setup.sh && $STRAFER_ISAACLAB_PYTHON - <<'EOF'
import strafer_lab.tasks.navigation.composed_env_cfg as composed
print(composed.__file__)
EOF
```

Print `__file__` for every module you import, so the output shows which tree it came from. The cfg
classes and the composition axes are in `docs/context/env-composition-contract.md`.

## 3. A worktree's code

The editable installs point at the main checkout. To import a worktree's code instead:

```bash
PYTHONPATH=<worktree>/source/strafer_lab:<worktree>/source/strafer_shared \
  $STRAFER_ISAACLAB_PYTHON -P -c 'import strafer_lab, strafer_shared; print(strafer_lab.__file__, strafer_shared.__file__)'
```

- `-P` keeps the current folder off `sys.path`; never `-I`, which also ignores `PYTHONPATH`.
- Run pytest the same way, with the worktree's test path: `-P -m pytest <worktree>/source/strafer_lab/tests/...`.
- Check the printed `__file__` paths before reading any result.
