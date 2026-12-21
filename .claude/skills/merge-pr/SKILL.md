---
name: merge-pr
description: Merge a main-repository pull request on the maintainer's go — comments resolved, base on main, main taken by merge and never by rebase, the gates rerun, a check that the merge brought only main's changes, an explicit push, and gh pr merge --merge.
when_to_use: Only when invoked as /merge-pr <n> by the maintainer, or by a launch prompt that starts with /merge-pr <n>, after the maintainer's go for that pull request.
disable-model-invocation: true
---
# Merge a PR

**Area:** `any`. **Component:** none. **Relevance trigger:** condition: the work has a main-repository PR.

Runs only as a typed `/merge-pr <n>`, or a launch prompt that starts with it, and counts as used only when
invoked. Task-repository PRs are merged by the maintainer unless the go names them.

## 0. Preconditions (stop if one is missing)

1. The maintainer's go names this PR.
2. Every inline comment is read and answered in the body or the code (read only; never a reply):

```bash
gh pr view <n> --json state,baseRefName,headRefName,headRefOid,mergeable
gh pr view <n> --comments
gh api --method GET repos/{owner}/{repo}/pulls/<n>/comments --paginate
```

3. The task-repository PR that ships the brief is open, and each body names the other.
4. An independent code review of the final head ran, and its findings are fixed or answered in the body.

## 1. Base on main, main by merge

```bash
git -C <worktree> fetch origin
git -C <worktree> merge-base --is-ancestor origin/<old-base> origin/main   # only if the base is not main
gh api -X PATCH repos/{owner}/{repo}/pulls/<n> -f base=main      # only after that check exits 0
git -C <worktree> diff $(git -C <worktree> merge-base origin/main HEAD) HEAD > <before.diff>
git -C <worktree> merge origin/main                               # never a rebase of a task/ branch
git -C <worktree> diff origin/main HEAD > <after.diff>
cmp <before.diff> <after.diff>                                    # the PR's own change is unchanged
```

The base changes to main only once the old base has merged into main (the check exits 0, or the old base's
own PR reads `MERGED`). Otherwise stop: the new base would bring the old base's unmerged commits into this PR.

`cmp` differs whenever main changed a file this PR also changes, conflict or not: the blob hashes on the
`index` lines and the hunk offsets move with main. When it differs, list those files (`ORIG_HEAD` is the
head before the merge):

```bash
old=$(git -C <worktree> merge-base origin/main ORIG_HEAD)
comm -12 <(git -C <worktree> diff --name-only "$old" ORIG_HEAD | sort) \
  <(git -C <worktree> diff --name-only "$old" origin/main | sort)
```

For each file listed, compare its hunks in the two diffs, and name in the body each hunk whose lines
changed (a conflict resolved, or main's edit inside the PR's lines) before going on.

## 2. The gates again, on the merged head

- The suites and checks the PR's Evidence names, rerun: at least `make test-claude`, `CUDA_VISIBLE_DEVICES=
  make test-lab-pure` for sim-area work, and `make docs-check TASKS_CLONE=<path> ARTIFACTS_CLONE=<path>`.
- In the worktree, the lab suite runs with `STRAFER_ISAACLAB_PYTHON` and `PYTHONPATH` set as skill
  `kit-free-suite` gives them (step 1, and step 3 for the path), or it tests the main checkout.
- Composition goldens, contracts and shared values the PR touched still hold.
- Quote each count from the run's output.
- The diffs and the gates' logs go in the checkout's `logs/` folder (git-ignored) or an evidence folder,
  never `/tmp`, which a reboot wipes.

## 3. Push, read back, merge

```bash
git -C <worktree> push origin task/<slug>
gh pr view <n> --json baseRefName,headRefOid,mergeable          # base main, head = the pushed commit
gh pr merge <n> --merge                                          # a merge commit; never squash or rebase
gh pr view <n> --json state,mergeCommit
```

No body or subject flags on the merge: the default merge message carries no attribution.
