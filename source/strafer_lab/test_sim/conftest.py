# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""Root pytest configuration for Strafer Lab tests.

This file launches Isaac Sim once for all tests in the test_sim/ folder.
Subfolder conftest.py files provide folder-specific fixtures but should NOT
launch their own AppLauncher.
"""

import os
import threading

import pytest

# Isaac Sim must be launched before importing Isaac Lab modules
from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True, enable_cameras=True)  # TODO: replace with --viz none in 3.0 stable
simulation_app = app_launcher.app

# The session's exit status, kept for the shutdown in pytest_unconfigure
_EXIT_STATUS = pytest.StashKey[int]()


def pytest_sessionfinish(session, exitstatus):
    """Keep the session's exit status for the shutdown.

    pytest writes the JUnit XML in its own session finish, and prints its terminal summary (the failures and the count)
    after every plain ``pytest_sessionfinish`` hook, so the shutdown waits for ``pytest_unconfigure``.
    """
    session.config.stash[_EXIT_STATUS] = int(exitstatus)


def pytest_unconfigure(config):
    """Shut Isaac Sim down after pytest has reported, ending the process with the session's exit status.

    ``simulation_app.close()`` shuts down the Omniverse runtime. With fast shutdown, which Isaac Lab enables, Kit ends
    the process inside ``close`` with the status it is given, so a failing session exits non-zero; the ``os._exit``
    below never runs on that path. On Windows the PhysX / CUDA teardown can hang indefinitely, so a timer calls
    ``os._exit()`` if close does not return in 30 s. A session that never ran leaves no status and nothing to shut
    down here.
    """
    if _EXIT_STATUS not in config.stash:
        return
    exitstatus = config.stash[_EXIT_STATUS]

    def _watchdog():
        """Force-kill the process if close() hangs longer than 30 s."""
        os._exit(exitstatus)

    timer = threading.Timer(30.0, _watchdog)
    timer.daemon = True
    timer.start()

    try:
        simulation_app.close(exit_code=exitstatus)
    finally:
        timer.cancel()
        # Even after close() returns, the process sometimes stalls on
        # atexit handlers or daemon threads.  Force-exit to guarantee
        # the CI pipeline / terminal gets released immediately.
        os._exit(exitstatus)
