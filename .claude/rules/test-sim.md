---
paths:
  - "source/strafer_lab/test_sim/**"
---
# test_sim: the Kit suites

- `source/strafer_lab/test_sim/conftest.py` starts Isaac Sim when pytest imports it, so any pytest that
  collects this folder boots Kit, a bare `pytest` from the repository root or `source/strafer_lab/` included.
- A suite runs through `$ISAACLAB -p source/strafer_lab/run_tests.py <suite>`. The suites are the keys of
  `SUITES` in `source/strafer_lab/run_tests.py`; the runner puts each under `tools/kit_boot_watchdog.sh`
  and passes `--junit-xml`.
- The result is the JUnit XML, never the exit code: a session that never finishes still exits 0.
- Outside the watchdog nothing relaunches a stalled boot, and a failing raw run leaves a carb shared-memory
  pair in `/dev/shm`. The Bash guard refuses a raw pytest here; one file alone runs as
  `tools/kit_boot_watchdog.sh --log <log> -- <python> -m pytest <file> --junit-xml=<xml>`.
- A new test file joins a suite in `SUITES`, or a folder a suite already runs: a file no suite reaches never
  runs. Suites that need one simulation context per file (`MULTI_PROCESS_SUITES`) run each file in its own
  process.
- Kit-free checks belong in `source/strafer_lab/tests/` (`make test-lab-pure`), not here.
- Launching, reading and stopping a run: skill `kit-launch`.
