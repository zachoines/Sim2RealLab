"""The Kit boot watchdog clears dead owners' carb shared memory after its command exits non-zero, and exits with the
command's status.

A Kit test session that fails ends its process before Kit releases its carb shared-memory segment and named semaphore,
so that the session's exit status survives Kit's fast shutdown. ``tools/kit_boot_watchdog.sh``, which ``run_tests.py``
puts in front of every suite, then removes every pair whose owning pid is gone, as it already does after a stalled boot
or a signal. These tests run the real script on a stand-in command, with its shared-memory directory moved to a
temporary one (``KIT_BOOT_WATCHDOG_SHM_DIR``), so the host's ``/dev/shm`` is never touched.
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import pytest

WATCHDOG = pathlib.Path(__file__).resolve().parents[4] / "tools" / "kit_boot_watchdog.sh"
DEAD_PID = 2**31 - 2  # above any pid_max, so no process owns it


def _pair(shm: pathlib.Path, pid: int) -> list[pathlib.Path]:
    """A carb segment and its named semaphore, as Kit leaves them in /dev/shm, owned by ``pid``."""
    name = f"carb-RStringInternals-{pid}"
    files = [shm / name, shm / f"sem.{name}"]
    for f in files:
        f.write_bytes(b"\0" * 16)
    return files


def _run(tmp_path: pathlib.Path, code: int):
    shm = tmp_path / "shm"
    shm.mkdir()
    dead, live = _pair(shm, DEAD_PID), _pair(shm, os.getpid())
    env = dict(os.environ, KIT_BOOT_WATCHDOG_SHM_DIR=str(shm))
    cmd = ["bash", str(WATCHDOG), "--attempts", "1", "--label", "sweep-test", "--log", str(tmp_path / "run.log"),
           "--", sys.executable, "-c", f"import sys; sys.exit({code})"]
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
    return result, dead, live


@pytest.mark.parametrize("code", [1, 3])
def test_a_nonzero_exit_clears_dead_owners_pairs_keeps_live_ones_and_keeps_its_status(tmp_path, code):
    result, dead, live = _run(tmp_path, code)
    assert result.returncode == code, "the watchdog must exit with its command's status"
    assert not any(f.exists() for f in dead), "a dead owner's segment and semaphore are removed"
    assert all(f.exists() for f in live), "a live owner's pair survives"


def test_a_zero_exit_clears_nothing(tmp_path):
    result, dead, live = _run(tmp_path, 0)
    assert result.returncode == 0
    assert all(f.exists() for f in dead + live), "no sweep runs after a zero exit"
