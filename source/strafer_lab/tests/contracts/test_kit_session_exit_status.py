"""Guard: the Kit test session hands pytest's exit status to Kit's shutdown, after pytest has reported.

``test_sim/conftest.py`` ends every Kit test session. With fast shutdown, which Isaac Lab enables,
``SimulationApp.close`` ends the process itself, and with its default ``exit_code=0`` a failing suite exits 0; an
``os._exit(exitstatus)`` after it never runs on that path. So the session's status is passed into ``close``. pytest
prints its terminal summary after every plain ``pytest_sessionfinish`` hook, and may change the status there, so the
shutdown runs in ``pytest_unconfigure`` and reads the session's final status; the session finish only keeps the
session.

These tests run the conftest's hook functions, read from its file, against a stand-in app, a stand-in ``os._exit``
and, where a test fires the hang timer, a stand-in ``threading``. Of the conftest's top level they run only its
imports (but Isaac Lab's), its functions and its stash key; any other top-level statement fails the loader, so the
Kit launch never runs here. They pin the conftest's side of the contract. A change in how Isaac Sim's ``close``
treats ``exit_code`` is caught at run time by ``run_tests.py``, which reports a suite whose JUnit XML records
failures or errors while its process exited 0.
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
    """Records each close() call's keyword arguments; raises ``raises`` from close if given."""

    def __init__(self, raises=None):
        self.closes = []
        self.raises = raises

    def close(self, **kwargs):
        self.closes.append(kwargs)
        if self.raises is not None:
            raise self.raises


def _exit(status):
    raise _Exited(status)


class _FiringTimer:
    """A stand-in ``threading.Timer`` whose function runs at ``start()``: the hang timer firing."""

    def __init__(self, interval, function):
        self.function = function
        self.daemon = False

    def start(self):
        self.function()

    def cancel(self):
        pass


def _launches_kit(node: ast.stmt) -> bool:
    if isinstance(node, ast.ImportFrom):
        return (node.module or "").startswith("isaaclab")
    return any(isinstance(n, ast.Name) and n.id in ("AppLauncher", "app_launcher") for n in ast.walk(node))


def _is_stash_key(node: ast.stmt) -> bool:
    return isinstance(node, ast.Assign) and any(
        isinstance(n, ast.Attribute) and n.attr == "StashKey" for n in ast.walk(node.value))


def _hooks(app: _App, threading=None) -> dict:
    """The conftest's imports, functions and stash key, bound to the stand-ins; never its Kit launch."""
    tree = ast.parse(CONFTEST.read_text(), filename=str(CONFTEST))
    body = tree.body[1:] if isinstance(tree.body[0], ast.Expr) else tree.body  # the module docstring
    kept, launch, other = [], [], []
    for node in body:
        if _launches_kit(node):
            launch.append(node)
        elif isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef)) or _is_stash_key(node):
            kept.append(node)
        else:
            other.append(node)
    assert len(launch) == 3, "expected the AppLauncher import and the two launch lines"
    assert not other, f"the guard runs only imports, functions and stash keys; found line {other[0].lineno}"
    namespace = {"__name__": "test_sim_conftest_hooks"}
    exec(compile(ast.Module(body=kept, type_ignores=[]), str(CONFTEST), "exec"), namespace)  # noqa: S102
    namespace["simulation_app"] = app
    namespace["os"] = types.SimpleNamespace(_exit=_exit)
    if threading is not None:
        namespace["threading"] = threading
    return namespace


def _session(status):
    config = types.SimpleNamespace(stash=pytest.Stash())
    return config, types.SimpleNamespace(config=config, exitstatus=status)


@pytest.mark.parametrize("status", STATUSES, ids=lambda s: s.name)
def test_the_session_status_reaches_kits_shutdown_after_pytest_reports(status):
    app = _App()
    hooks = _hooks(app)
    config, session = _session(status)
    hooks["pytest_sessionfinish"](session, status)
    assert app.closes == [], "Kit must not shut down in the session finish: pytest's summary prints after it"
    with pytest.raises(_Exited) as exited:
        hooks["pytest_unconfigure"](config)
    assert app.closes == [{"exit_code": int(status)}], (
        "simulation_app.close must receive the session's status: with fast shutdown Kit ends the process inside close"
    )
    assert exited.value.status == int(status)


def test_the_status_is_the_sessions_final_one():
    """pytest's terminal summary can change the status after the plain session-finish hooks (max warnings)."""
    app = _App()
    hooks = _hooks(app)
    config, session = _session(pytest.ExitCode.OK)
    hooks["pytest_sessionfinish"](session, pytest.ExitCode.OK)
    session.exitstatus = pytest.ExitCode.MAX_WARNINGS_ERROR
    with pytest.raises(_Exited) as exited:
        hooks["pytest_unconfigure"](config)
    assert app.closes == [{"exit_code": int(pytest.ExitCode.MAX_WARNINGS_ERROR)}]
    assert exited.value.status == int(pytest.ExitCode.MAX_WARNINGS_ERROR)


def test_the_session_is_kept_before_any_other_session_finish():
    hooks = _hooks(_App())
    assert hooks["pytest_sessionfinish"].pytest_impl.get("tryfirst") is True


def test_the_hang_timer_exits_with_the_status():
    app = _App()
    hooks = _hooks(app, threading=types.SimpleNamespace(Timer=_FiringTimer))
    config, session = _session(pytest.ExitCode.TESTS_FAILED)
    hooks["pytest_sessionfinish"](session, pytest.ExitCode.TESTS_FAILED)
    with pytest.raises(_Exited) as exited:
        hooks["pytest_unconfigure"](config)
    assert exited.value.status == int(pytest.ExitCode.TESTS_FAILED)


def test_a_close_that_raises_still_exits_with_the_status_and_reports_why(capsys):
    app = _App(raises=TypeError("close() got an unexpected keyword argument 'exit_code'"))
    hooks = _hooks(app)
    config, session = _session(pytest.ExitCode.TESTS_FAILED)
    hooks["pytest_sessionfinish"](session, pytest.ExitCode.TESTS_FAILED)
    with pytest.raises(_Exited) as exited:
        hooks["pytest_unconfigure"](config)
    assert exited.value.status == int(pytest.ExitCode.TESTS_FAILED)
    assert "unexpected keyword argument 'exit_code'" in capsys.readouterr().err


def test_a_session_that_never_finished_is_left_to_isaac_sims_exit_handler():
    """With no session kept (a usage error, a failed session start), nothing here closes Kit or exits."""
    app = _App()
    hooks = _hooks(app)
    config, _ = _session(pytest.ExitCode.INTERNAL_ERROR)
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


def _child(xml_path: pathlib.Path, failures: int, errors: int, code: int) -> list[str]:
    """A stand-in suite process: writes a JUnit XML of 2 cases, ``failures`` failed and ``errors`` in error, then exits
    ``code``."""
    import sys

    def case(i):
        inner = '<failure message="m"/>' if i < failures else '<error message="m"/>' if i < failures + errors else ""
        return f'<testcase classname="t" name="c{i}">{inner}</testcase>'

    cases = "".join(case(i) for i in range(2))
    suite = f'<testsuite name="s" tests="2" failures="{failures}" errors="{errors}" skipped="0">{cases}</testsuite>'
    xml = f"<testsuites>{suite}</testsuites>"
    script = f"import pathlib, sys; pathlib.Path({str(xml_path)!r}).write_text({xml!r}); sys.exit({code})"
    return [sys.executable, "-c", script]


@pytest.mark.parametrize(("failures", "errors", "code", "reported"),
                         [(1, 0, 0, True), (0, 1, 0, True), (1, 0, 1, False), (0, 1, 2, False), (0, 0, 0, False)],
                         ids=["failed_exit_0", "error_exit_0", "failed_exit_1", "error_exit_2", "passed_exit_0"])
def test_run_tests_reports_an_exit_code_that_does_not_track_the_xml(tmp_path, failures, errors, code, reported):
    run_tests = _run_tests()
    xml_path = tmp_path / "results.xml"
    result = run_tests._run_subprocess(_child(xml_path, failures, errors, code), 60, xml_path)
    assert (result["failed"], result["errors"]) == (failures, errors), "the verdict still comes from the XML alone"
    assert any(MISMATCH in line for line in result["details"]) == reported
