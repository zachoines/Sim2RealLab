---
name: refreeze-goldens
description: Re-freeze the env-composition golden hashes in the same commit as the cfg change that moves them, with the preimage diffed by field name; keep the policy-layout goldens fixed unless the layout change is deliberate; re-anchor training-realism.md's line links after any line shift.
when_to_use: When a change to the navigation env cfgs, their MDP terms or training-realism.md moves a composition golden, a layout golden or a line that training-realism.md links.
---
# Re-freeze goldens

**Area:** `sim`. **Component:** none (the whole area). **Relevance trigger:** paths:
`source/strafer_lab/test_sim/env/test_composition_contract.py`,
`source/strafer_lab/strafer_lab/tasks/navigation/{strafer_env_cfg,composed_env_cfg}.py`,
`docs/context/training-realism.md`.

The goldens are the contract a trained policy and the deployed inference package depend on. The rules are
in `docs/context/env-composition-contract.md`; the literals live in
`source/strafer_lab/test_sim/env/test_composition_contract.py`.

## 1. What moved, and why

- `_CONTRACT_GOLDENS`: one hash per composed variant, over its observations, actions, events, commands,
  rewards, terminations and curriculum. A randomization change moves every one of them; that is expected.
- `_POLICY_OBS_LAYOUT_GOLDENS` and `_DEPTH_OBS_GOLDEN`: the layout a deployed checkpoint reads. They move
  only with a deliberate layout change, which the PR states as one.
- `_PALETTE_GOLDEN`: the scene palette.

## 2. Compute the new values without Kit

The module's `_contract(cfg)` and `_hash(obj)` are plain Python over a built cfg, and the module binds a
stand-in scene corpus (`source/strafer_lab/test_sim/common/scenes.py`) so nothing reads the machine's scenes.
Build the variant in plain Python (skill `kit-free-suite`, step 2), apply the same two functions, and keep
the preimage (`_contract(cfg)`, as JSON) for both the old and the new tree, each in its own worktree (skill
`worktree-measure`).

## 3. Diff the preimage by field name

- Diff the two preimages field by field, never as two hash strings. Every changed field must be one the
  change meant to move.
- A new field: show that removing it by name (the module's `_canon(..., drop=...)`) gives back the old hash,
  so the movement is that field's presence alone and not a reorder or a rescale.
- A layout golden that moves without a deliberate layout change is a bug in the change, not a re-freeze.

## 4. Re-freeze in the same commit

- Edit the literals in the test module in the commit that moves them, and say in the commit body which
  fields moved and why.
- Kit verification: `$ISAACLAB -p source/strafer_lab/run_tests.py env`, read from
  `source/strafer_lab/test_results_env.xml` (skill `kit-launch`).

## 5. Re-anchor training-realism.md

`docs/context/training-realism.md` links source lines as `#L<n>`, and
`source/strafer_lab/tests/navigation/test_training_realism_doc.py` pins each link to a symbol through its
`ANCHORS` table. After any change that shifts a linked line:

```bash
CUDA_VISIBLE_DEVICES= make test-lab-pure    # the doc test names each link whose line no longer holds its symbol
grep -n '<symbol>' <linked-file>            # the symbol's new line, from grep -n, never by counting
```

Update the `#L` link and, if the symbol itself changed, its `ANCHORS` entry, in the same commit.
