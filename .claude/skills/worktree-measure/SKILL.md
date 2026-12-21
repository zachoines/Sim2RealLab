---
name: worktree-measure
description: Measure a before/after or an A/B in separate git worktrees or local clones, never by swapping files in the live tree; run the same command on each arm and record it with the head it ran on; remove the workspace once the verdict is written.
when_to_use: When a result compares two revisions, two configurations or two arms (a speed, a count, a metric, a golden, a Kit run), or when the work needs a scratch clone or a throwaway branch.
---
# Worktree measure

**Area:** `any`. **Component:** none. **Relevance trigger:** condition: the work's Evidence or record holds a
before/after measurement.

Swapping files in the live tree to measure two states corrupts the tree, the editable installs that point
at it, and the measurement. Each arm gets its own workspace.

## 1. One workspace per arm

```bash
git fetch origin
git worktree add ../wt/<topic>-before <base-commit>     # detached at the base
git worktree add ../wt/<topic>-after <head-commit>      # detached at the head
git -C ../wt/<topic>-before rev-parse HEAD              # record each arm's head
```

- A scratch repository comes from the local clone, never a fresh GitHub fetch, and cannot push:

```bash
git clone --local <checkout> <scratch-dir>
git -C <scratch-dir> remote set-url --push origin /nonexistent
```

- Python imports the arm's code with `-P` and `PYTHONPATH` set to the arm's `source/<package>` folders, and
  prints `__file__` (skill `kit-free-suite`, step 3). The editable installs point at the main checkout.

## 2. The same command on each arm

- Write the command once, run it unchanged on each arm, and record it beside each result, with the arm's head.
- Repeat a noisy measurement and report the spread, not one pair of numbers. Two Kit runs with the same seed
  are two samples, not a replay: a relaunch resamples.
- A statistic compared across the two arms must be observable on both, under each arm's own stopping rule.
- Quote each number from the output that computed it.
- Each arm's output, the script and the results go in a durable folder outside both arms: the main
  checkout's `logs/` folder (git-ignored) or an evidence folder, never `/tmp`, which a reboot wipes.

## 3. Remove the workspace once the verdict is written

Only after the result is written where it belongs (a record, the PR body) and the evidence files are moved
out of the workspace:

```bash
git -C ../wt/<topic>-after status --porcelain           # empty: nothing uncommitted
git -C ../wt/<topic>-after log --oneline -1             # the head, as recorded
git worktree remove ../wt/<topic>-after
git worktree prune
```

- A worktree with uncommitted changes or a branch with unpushed commits is not removed; it is named in the
  session's summary instead.
- Delete by exact name, in your own folder; never a wildcard over a shared one.
