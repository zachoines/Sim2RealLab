# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""Root pytest configuration for Strafer Lab tests.

This file launches Isaac Sim once for all tests in the test_sim/ folder.
Subfolder conftest.py files provide folder-specific fixtures but should NOT
launch their own AppLauncher.
"""

import os
import threading

# Isaac Sim must be launched before importing Isaac Lab modules
from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True, enable_cameras=True)  # TODO: replace with --viz none in 3.0 stable
simulation_app = app_launcher.app


def pytest_sessionfinish(session, exitstatus):
    """Clean up Isaac Sim after all tests complete.

    ``simulation_app.close()`` shuts down the Omniverse runtime. With fast
    shutdown, which Isaac Lab enables, Kit ends the process inside ``close``
    with the status it is given, so the session's status is passed in; the
    ``os._exit`` below never runs on that path. On Windows the PhysX / CUDA
    teardown can hang indefinitely, so a watchdog timer calls ``os._exit()``
    if close does not return in time.
    """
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
