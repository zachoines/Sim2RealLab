# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""The training run's manifest: what it records, the resume chain back to a run's first leg, and the export reading it.

No Kit / GPU.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from strafer_shared.constants import POLICY_PERIOD_S, POLICY_WHEEL_FRAME
from strafer_lab.tools.train_manifest import (
    MANIFEST_NAME,
    build_train_manifest,
    code_revision,
    manifest_wheel_frame,
    read_manifest_for_checkpoint,
    unknown_wheel_frame_reason,
    warn_if_wheel_frame_unknown,
    write_train_manifest,
)

ROBUST = "Isaac-Strafer-Nav-RLDepth-Subgoal-Robust-v0"


def _git_repo(path):
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    subprocess.run(["git", "-C", str(path), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q",
                    "--allow-empty", "-m", "start"], check=True)
    (path / "tracked.txt").write_text("a\n")
    subprocess.run(["git", "-C", str(path), "add", "tracked.txt"], check=True)
    subprocess.run(["git", "-C", str(path), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "file"],
                   check=True)
    return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()


def _leg(tmp_path, name, task, resume=None):
    run = tmp_path / name
    manifest = build_train_manifest(task_id=task, seed=7, num_envs=52, max_iterations=1000, num_steps_per_env=48,
                                    resume=resume, argv=["train_strafer_navigation.py", "--env", task])
    write_train_manifest(run, manifest)
    (run / "model_999.pt").write_bytes(b"")
    return run / "model_999.pt"


def test_the_manifest_records_the_run_at_its_start(tmp_path):
    ckpt = _leg(tmp_path, "run_a", "Isaac-Strafer-Nav-RLDepth-Subgoal-Robust-v0")
    m = json.loads((ckpt.parent / MANIFEST_NAME).read_text())
    assert m["task_id"] == "Isaac-Strafer-Nav-RLDepth-Subgoal-Robust-v0"
    assert (m["seed"], m["num_envs"], m["max_iterations"], m["num_steps_per_env"]) == (7, 52, 1000, 48)
    assert m["resume"] is None and m["resume_chain"] == []
    assert m["argv"][-1] == "Isaac-Strafer-Nav-RLDepth-Subgoal-Robust-v0" and m["schema_version"] == 1
    assert {"git_sha", "git_dirty", "started_at"} <= set(m)
    assert m["wheel_frame"] == POLICY_WHEEL_FRAME == "motor"  # the frame this run's wheel observations are in
    assert m["depth_encoders"] is None  # set once the runner has built the networks


def test_the_resume_chain_names_every_leg_back_to_the_first(tmp_path):
    first = _leg(tmp_path, "run_a", "Isaac-Strafer-Nav-RLDepth-Subgoal-Robust-v0")
    second = _leg(tmp_path, "run_b", "Isaac-Strafer-Nav-RLDepth-Subgoal-Robust-v0", resume=first)
    third = _leg(tmp_path, "run_c", "Isaac-Strafer-Nav-RLDepth-Subgoal-Real-v0", resume=second)
    chain = read_manifest_for_checkpoint(third)["resume_chain"]
    assert [leg["run_dir"] for leg in chain] == [str(second.parent.resolve()), str(first.parent.resolve())]
    assert [leg["task_id"] for leg in chain] == ["Isaac-Strafer-Nav-RLDepth-Subgoal-Robust-v0"] * 2


def test_a_leg_without_a_manifest_ends_the_chain_with_its_task_unrecorded(tmp_path):
    (tmp_path / "run_old").mkdir()
    old = tmp_path / "run_old" / "model_500.pt"
    old.write_bytes(b"")
    leg = _leg(tmp_path, "run_new", "Isaac-Strafer-Nav-RLDepth-Subgoal-Robust-v0", resume=old)
    chain = read_manifest_for_checkpoint(leg)["resume_chain"]
    assert chain == [{"checkpoint": str(old.resolve()), "run_dir": str(old.parent.resolve()), "task_id": None,
                      "wheel_frame": None}]
    assert read_manifest_for_checkpoint(old) is None


def test_the_revision_is_the_trees_head_and_dirty_only_on_tracked_changes(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    head = _git_repo(repo)
    assert code_revision(repo) == (head, False)
    (repo / "untracked.txt").write_text("x\n")
    assert code_revision(repo) == (head, False)
    (repo / "tracked.txt").write_text("b\n")
    assert code_revision(repo) == (head, True)
    outside = tmp_path / "outside"
    outside.mkdir()
    assert code_revision(outside) == (None, None)


def test_the_export_sidecar_carries_the_training_env_beside_the_export_env(tmp_path):
    export_policy = pytest.importorskip("export_policy")
    ckpt = _leg(tmp_path, "run_a", "Isaac-Strafer-Nav-RLDepth-Subgoal-Robust-v0")
    common = dict(policy_variant="DEPTH_SUBGOAL", obs_dim=3619, action_dim=3,
                  env_id="Isaac-Strafer-Nav-RLDepth-Subgoal-Real-Play-v0", training_preset="P", source_checkpoint=ckpt,
                  formats=["pt"], is_recurrent=True, trained_period_s=POLICY_PERIOD_S, git_commit="x",
                  export_timestamp="t")
    sidecar = export_policy.write_metadata_sidecar(tmp_path / "out" / "policy",
                                                   training_env_id="Isaac-Strafer-Nav-RLDepth-Subgoal-Robust-v0",
                                                   training_manifest=ckpt.parent / MANIFEST_NAME, **common)
    payload = json.loads(sidecar.read_text())
    assert payload["env_id"] == "Isaac-Strafer-Nav-RLDepth-Subgoal-Real-Play-v0"
    assert payload["training_env_id"] == "Isaac-Strafer-Nav-RLDepth-Subgoal-Robust-v0"
    assert payload["training_manifest"] == MANIFEST_NAME  # the file beside the checkpoint, no host path
    bare = json.loads(export_policy.write_metadata_sidecar(tmp_path / "out" / "bare", **common).read_text())
    assert bare["training_env_id"] is None and bare["training_manifest"] is None  # absent, and said so


def test_the_export_takes_the_wheel_frame_from_the_training_run_and_omits_it_when_unrecorded(tmp_path, capsys):
    """A sidecar's wheel frame is the training run's, never the exporting tree's: a run whose manifest records none
    (every run before it was recorded) exports with no wheel_frame, and the export says so."""
    export_policy = pytest.importorskip("export_policy")
    ckpt = _leg(tmp_path, "run_a", "Isaac-Strafer-Nav-RLDepth-Subgoal-Robust-v0")
    legacy = tmp_path / "run_legacy"
    old = json.loads((ckpt.parent / MANIFEST_NAME).read_text())
    del old["wheel_frame"]
    write_train_manifest(legacy, old)
    (legacy / "model_999.pt").write_bytes(b"")
    common = dict(policy_variant="DEPTH_SUBGOAL", obs_dim=3619, action_dim=3, env_id="E", training_preset="P",
                  formats=["pt"], is_recurrent=True, trained_period_s=POLICY_PERIOD_S, git_commit="x",
                  export_timestamp="t")

    frame = export_policy.training_wheel_frame(read_manifest_for_checkpoint(ckpt))
    assert frame == POLICY_WHEEL_FRAME and "Wheel frame: motor" in capsys.readouterr().out
    recorded = json.loads(export_policy.write_metadata_sidecar(tmp_path / "out" / "recorded", source_checkpoint=ckpt,
                                                               wheel_frame=frame, **common).read_text())
    assert recorded["wheel_frame"] == "motor"

    frame = export_policy.training_wheel_frame(read_manifest_for_checkpoint(legacy / "model_999.pt"))
    assert frame is None and "Wheel frame: unknown" in capsys.readouterr().out
    unknown = json.loads(export_policy.write_metadata_sidecar(tmp_path / "out" / "unknown",
                                                              source_checkpoint=legacy / "model_999.pt",
                                                              wheel_frame=frame, **common).read_text())
    assert "wheel_frame" not in unknown
    assert export_policy.training_wheel_frame(None) is None  # a run with no manifest at all


def _pre_record_leg(tmp_path, name):
    """A run from before the manifest recorded the wheel frame: its manifest has no ``wheel_frame``."""
    ckpt = _leg(tmp_path, name, ROBUST)
    manifest = json.loads((ckpt.parent / MANIFEST_NAME).read_text())
    del manifest["wheel_frame"]
    write_train_manifest(ckpt.parent, manifest)
    return ckpt


def _frame(ckpt):
    return read_manifest_for_checkpoint(ckpt)["wheel_frame"]


def test_a_run_resumed_from_a_run_without_a_manifest_has_no_wheel_frame(tmp_path):
    (tmp_path / "run_bare").mkdir()
    bare = tmp_path / "run_bare" / "model_50.pt"
    bare.write_bytes(b"")
    assert _frame(_leg(tmp_path, "run_new", ROBUST, resume=bare)) is None


def test_a_run_resumed_from_a_run_that_records_no_frame_has_none(tmp_path):
    old = _pre_record_leg(tmp_path, "run_old")
    leg = _leg(tmp_path, "run_new", ROBUST, resume=old)
    assert _frame(leg) is None
    assert read_manifest_for_checkpoint(leg)["resume_chain"][0]["wheel_frame"] is None  # the leg records its own


def test_a_chain_trained_in_the_motor_frame_on_every_leg_keeps_it(tmp_path):
    first = _leg(tmp_path, "run_a", ROBUST)
    second = _leg(tmp_path, "run_b", ROBUST, resume=first)
    third = _leg(tmp_path, "run_c", ROBUST, resume=second)
    assert [_frame(c) for c in (first, second, third)] == [POLICY_WHEEL_FRAME] * 3 == ["motor"] * 3
    assert [leg["wheel_frame"] for leg in read_manifest_for_checkpoint(third)["resume_chain"]] == ["motor"] * 2


def test_a_leg_in_an_unknown_frame_two_levels_up_leaves_every_later_leg_without_one(tmp_path):
    """Fine-tuning on this tree does not make a policy whose early legs trained in another frame a motor-frame one."""
    old = _pre_record_leg(tmp_path, "run_old")
    mid = _leg(tmp_path, "run_mid", ROBUST, resume=old)
    top = _leg(tmp_path, "run_top", ROBUST, resume=mid)
    assert (_frame(mid), _frame(top)) == (None, None)
    reason = unknown_wheel_frame_reason(read_manifest_for_checkpoint(top))  # where the gap began, not the newest leg
    assert str(old.resolve()) in reason and str(mid.resolve()) not in reason


def test_a_run_whose_frame_is_unknown_warns_at_its_start(tmp_path, capsys):
    old = _pre_record_leg(tmp_path, "run_old")
    note = warn_if_wheel_frame_unknown(read_manifest_for_checkpoint(_leg(tmp_path, "run_new", ROBUST, resume=old)))
    out = capsys.readouterr().out
    assert note and note in out and "Wheel frame: unknown" in note and str(old.resolve()) in note
    assert "whose run records no wheel frame" in note and "carries no wheel_frame" in note
    assert warn_if_wheel_frame_unknown(read_manifest_for_checkpoint(_leg(tmp_path, "run_a", ROBUST))) is None
    assert capsys.readouterr().out == ""
    train = Path(__file__).resolve().parents[2] / "scripts" / "train_strafer_navigation.py"
    assert "warn_if_wheel_frame_unknown(manifest)" in train.read_text()  # the training script prints it


def test_the_export_says_why_a_frame_is_unknown(tmp_path, capsys):
    export_policy = pytest.importorskip("export_policy")
    old = _pre_record_leg(tmp_path, "run_old")
    resumed = _leg(tmp_path, "run_new", ROBUST, resume=old)
    (tmp_path / "run_bare").mkdir()
    bare = tmp_path / "run_bare" / "model_50.pt"
    bare.write_bytes(b"")
    for manifest, reason in ((read_manifest_for_checkpoint(resumed), f"its resume chain reaches {old.resolve()}, "
                                                                      "whose run records no wheel frame"),
                             (read_manifest_for_checkpoint(_leg(tmp_path, "run_from_bare", ROBUST, resume=bare)),
                              "whose run wrote no manifest"),
                             (read_manifest_for_checkpoint(old), "the run's manifest predates the wheel-frame record"),
                             (None, "the run wrote no manifest")):
        assert export_policy.training_wheel_frame(manifest) is None
        out = capsys.readouterr().out
        assert "Wheel frame: unknown" in out and reason in out and "the sidecar carries no wheel_frame" in out


def test_a_manifest_vouches_for_its_frame_only_where_every_leg_records_it(tmp_path, capsys):
    """A resumed run's manifest that records "motor" while its legs record no frame (as the manifest's first form did)
    vouches for none, and neither does a run resumed from it."""
    export_policy = pytest.importorskip("export_policy")
    (tmp_path / "run_bare").mkdir()
    bare = tmp_path / "run_bare" / "model_50.pt"
    bare.write_bytes(b"")
    first_form = _leg(tmp_path, "run_first_form", ROBUST, resume=bare)
    manifest = json.loads((first_form.parent / MANIFEST_NAME).read_text())
    manifest["wheel_frame"] = POLICY_WHEEL_FRAME
    for leg in manifest["resume_chain"]:
        del leg["wheel_frame"]
    write_train_manifest(first_form.parent, manifest)

    assert manifest_wheel_frame(read_manifest_for_checkpoint(first_form)) is None
    assert export_policy.training_wheel_frame(read_manifest_for_checkpoint(first_form)) is None
    assert f"its resume chain reaches {bare.resolve()}, whose run wrote no manifest" in capsys.readouterr().out
    later = read_manifest_for_checkpoint(_leg(tmp_path, "run_later", ROBUST, resume=first_form))
    assert later["wheel_frame"] is None and later["resume_chain"][0]["wheel_frame"] is None
    assert manifest_wheel_frame(later) is None
    # a fresh run's manifest, with no chain, vouches for its frame; one leg in another frame anywhere does not
    fresh = read_manifest_for_checkpoint(_leg(tmp_path, "run_fresh", ROBUST))
    assert manifest_wheel_frame(fresh) == POLICY_WHEEL_FRAME
    other = dict(fresh, resume_chain=[{"checkpoint": "c", "run_dir": "d", "task_id": ROBUST, "wheel_frame": "usd"}])
    assert manifest_wheel_frame(other) is None

