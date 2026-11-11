"""Guard: the Kit test session must hand pytest's exit status to Kit's shutdown.

``test_sim/conftest.py`` ends every Kit test session in ``pytest_sessionfinish``. With fast shutdown, which Isaac Lab
enables, ``SimulationApp.close`` ends the process itself, and with the default ``exit_code=0`` a failing suite exits 0.
The ``os._exit(exitstatus)`` after it never runs on that path. So the session's status has to be passed into
``close``.

The failure this guards against is invisible to the suites themselves: a dropped keyword still passes every test and
only changes the process's exit code. A static check catches it without booting Kit, so this test reads the
conftest's syntax tree instead of running it.
"""

from __future__ import annotations

import ast
import pathlib

CONFTEST = pathlib.Path(__file__).resolve().parents[2] / "test_sim" / "conftest.py"


def _sessionfinish() -> ast.FunctionDef:
    tree = ast.parse(CONFTEST.read_text(), filename=str(CONFTEST))
    hooks = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "pytest_sessionfinish"]
    assert len(hooks) == 1, "test_sim/conftest.py must define pytest_sessionfinish exactly once"
    return hooks[0]


def _close_calls(fn: ast.FunctionDef) -> list[ast.Call]:
    return [
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "close"
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "simulation_app"
    ]


def test_the_session_status_reaches_kits_shutdown():
    fn = _sessionfinish()
    status = fn.args.args[1].arg  # pytest_sessionfinish(session, exitstatus)
    calls = _close_calls(fn)
    assert calls, "pytest_sessionfinish no longer calls simulation_app.close"
    for call in calls:
        passed = [k for k in call.keywords if k.arg == "exit_code"]
        assert passed and isinstance(passed[0].value, ast.Name) and passed[0].value.id == status, (
            f"simulation_app.close must receive exit_code={status}: with fast shutdown Kit ends the process inside "
            "close, so without it a failing Kit suite exits 0"
        )
