# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""Root pytest configuration for Strafer Lab tests.

This file launches Isaac Sim once for all tests in the test_sim/ folder.
Subfolder conftest.py files provide folder-specific fixtures but should NOT
launch their own AppLauncher.
"""

import os
import sys
import threading
import traceback

import pytest

# Isaac Sim must be launched before importing Isaac Lab modules
from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True, enable_cameras=True)  # TODO: replace with --viz none in 3.0 stable
simulation_app = app_launcher.app

# The session, kept for the shutdown in pytest_unconfigure, which reads its final exit status
_SESSION = pytest.StashKey[pytest.Session]()


@pytest.hookimpl(tryfirst=True)
def pytest_sessionfinish(session, exitstatus):
    """Keep the session for the shutdown.

    pytest writes the JUnit XML in its own session finish, and prints its terminal summary (the failures and the count)
    after every plain ``pytest_sessionfinish`` hook, so the shutdown waits for ``pytest_unconfigure``. This runs first,
    so a subfolder's session finish that raises cannot skip it.
    """
    session.config.stash[_SESSION] = session


def _exit(status):
    """End the process with ``status``, flushing what pytest printed first."""
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(status)


def pytest_unconfigure(config):
    """Shut Isaac Sim down after pytest has reported, ending the process with the session's exit status.

    ``simulation_app.close()`` shuts down the Omniverse runtime. With fast shutdown, which Isaac Lab enables, Kit ends
    the process inside ``close`` with the status it is given, so a failing session exits non-zero; the exit below runs
    only if ``close`` returns or raises. On Windows the PhysX / CUDA teardown can hang indefinitely, so a timer exits
    if close does not return in 30 s. The status is the session's final one, read here, after pytest's terminal
    summary may have changed it. A session that never finished (a usage error, a failed session start) leaves no
    session here, and Isaac Sim's own exit handler shuts Kit down, with status 0.

    A failing session ends before Kit releases its carb shared-memory segment and named semaphore. The Kit boot
    watchdog that run_tests.py puts in front of every suite clears dead owners' pairs after a non-zero exit; a raw
    pytest run outside it leaves one pair in /dev/shm per failing process.
    """
    if _SESSION not in config.stash:
        return
    exitstatus = int(config.stash[_SESSION].exitstatus)

    def _watchdog():
        """Force-kill the process if close() hangs longer than 30 s."""
        _exit(exitstatus)

    timer = threading.Timer(30.0, _watchdog)
    timer.daemon = True
    timer.start()

    try:
        simulation_app.close(exit_code=exitstatus)
    except BaseException:
        traceback.print_exc()
    finally:
        timer.cancel()
        # Even after close() returns, the process sometimes stalls on
        # atexit handlers or daemon threads.  Force-exit to guarantee
        # the CI pipeline / terminal gets released immediately.
        _exit(exitstatus)
