"""Guard: the Kit test session hands pytest's exit status to Kit's shutdown, after pytest has reported.

``test_sim/conftest.py`` ends every Kit test session. With fast shutdown, which Isaac Lab enables,
``SimulationApp.close`` ends the process itself, and with its default ``exit_code=0`` a failing suite exits 0; the
``os._exit(exitstatus)`` after it never runs on that path. So the session's status is passed into ``close``. pytest
prints its terminal summary after every plain ``pytest_sessionfinish`` hook, so the shutdown runs in
``pytest_unconfigure``, and the session finish only keeps the status.

These tests run the conftest's own hook functions, read from its file, against a stand-in app and a stand-in
``os._exit``. The module's top level, which launches Kit, is not run. They pin the conftest's side of the contract; a
change in how Isaac Sim's ``close`` treats ``exit_code`` is caught at run time by ``run_tests.py``, which reports a
suite whose JUnit XML records failures while its process exited 0.
"""

from __future__ import annotations

import ast
import pathlib
import types

import pytest

CONFTEST = pathlib.Path(__file__).resolve().parents[2] / "test_sim" / "conftest.py"
STATUSES = [pytest.ExitCode.OK, pytest.ExitCode.TESTS_FAILED, pytest.ExitCode.INTERRUPTED,
            pytest.ExitCode.NO_TESTS_COLLECTED]


class _Exited(Exception):
    def __init__(self, status):
        super().__init__(status)
        self.status = status


class _App:
    """Records each close() call's keyword arguments."""

    def __init__(self):
        self.closes = []

    def close(self, **kwargs):
        self.closes.append(kwargs)


def _exit(status):
    raise _Exited(status)


def _hooks(app: _App) -> dict:
    """The conftest's definitions, without its Kit launch, bound to the stand-in app and a raising ``os._exit``."""
    tree = ast.parse(CONFTEST.read_text(), filename=str(CONFTEST))
    skipped, kept = [], []
    for node in tree.body:
        launches = any(isinstance(n, ast.Name) and n.id in ("AppLauncher", "app_launcher") for n in ast.walk(node))
        is_lab_import = isinstance(node, ast.ImportFrom) and (node.module or "").startswith("isaaclab")
        (skipped if launches or is_lab_import else kept).append(node)
    assert len(skipped) == 3, "expected to skip only the AppLauncher import and the two launch lines"
    namespace = {"__name__": "test_sim_conftest_hooks"}
    exec(compile(ast.Module(body=kept, type_ignores=[]), str(CONFTEST), "exec"), namespace)  # noqa: S102
    namespace["simulation_app"] = app
    namespace["os"] = types.SimpleNamespace(_exit=_exit)
    return namespace


def _config():
    config = types.SimpleNamespace(stash=pytest.Stash())
    return config, types.SimpleNamespace(config=config)


@pytest.mark.parametrize("status", STATUSES, ids=lambda s: s.name)
def test_the_session_status_reaches_kits_shutdown_after_pytest_reports(status):
    app = _App()
    hooks = _hooks(app)
    config, session = _config()
    hooks["pytest_sessionfinish"](session, status)
    assert app.closes == [], "Kit must not shut down in the session finish: pytest's summary prints after it"
    with pytest.raises(_Exited) as exited:
        hooks["pytest_unconfigure"](config)
    assert app.closes == [{"exit_code": int(status)}], (
        "simulation_app.close must receive the session's status: with fast shutdown Kit ends the process inside close"
    )
    assert exited.value.status == int(status)


def test_a_session_that_never_ran_shuts_nothing_down():
    app = _App()
    hooks = _hooks(app)
    config, _ = _config()
    hooks["pytest_unconfigure"](config)
    assert app.closes == []


# -- run_tests.py: a suite whose exit code does not track its JUnit XML is reported ------------------------------------

RUN_TESTS = pathlib.Path(__file__).resolve().parents[2] / "run_tests.py"
MISMATCH = "the process's exit code does not track the result"


def _run_tests():
    import importlib.util

    spec = importlib.util.spec_from_file_location("strafer_lab_run_tests", RUN_TESTS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _child(xml_path: pathlib.Path, failures: int, code: int) -> list[str]:
    """A stand-in suite process: writes a JUnit XML with ``failures`` failed cases of 2, then exits ``code``."""
    import sys

    cases = "".join(
        f'<testcase classname="t" name="c{i}">' + ('<failure message="m"/>' if i < failures else "") + "</testcase>"
        for i in range(2)
    )
    suite = f'<testsuite name="s" tests="2" failures="{failures}" errors="0" skipped="0">{cases}</testsuite>'
    xml = f"<testsuites>{suite}</testsuites>"
    script = f"import pathlib, sys; pathlib.Path({str(xml_path)!r}).write_text({xml!r}); sys.exit({code})"
    return [sys.executable, "-c", script]


@pytest.mark.parametrize(("failures", "code", "reported"), [(1, 0, True), (1, 1, False), (0, 0, False)],
                         ids=["failed_exit_0", "failed_exit_1", "passed_exit_0"])
def test_run_tests_reports_an_exit_code_that_does_not_track_the_xml(tmp_path, failures, code, reported):
    run_tests = _run_tests()
    xml_path = tmp_path / "results.xml"
    result = run_tests._run_subprocess(_child(xml_path, failures, code), 60, xml_path)
    assert result["failed"] == failures and result["errors"] == 0, "the verdict still comes from the XML alone"
    assert any(MISMATCH in line for line in result["details"]) == reported
