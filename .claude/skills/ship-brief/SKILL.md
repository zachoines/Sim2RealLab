---
name: ship-brief
description: Ship a brief in the task repository by its README's order of operations — on a branch of the same name, one commit that stamps the brief with the main-repository work commit, moves it to completed/<year>/, and updates the board; boxes ticked only for work that exists; opened before the main-repository PR merges.
when_to_use: When a main-repository PR that ships a brief is open or about to open, or when a brief is otherwise completed, parked or filed in the task repository.
---
# Ship a brief

**Area:** `cross-area`. **Component:** the task repository. **Relevance trigger:** condition: a
task-repository PR that ships a brief to `completed/`.

The canonical sequence is the task repository's `Sim2RealLab-Tasks: README.md`, "Shipping a brief: order of
operations"; the summary is `docs/context/conventions.md` (Closed task brief lifecycle).

## 1. Branch and stamp

```bash
# in Sim2RealLab-Tasks
git fetch origin
git switch -c task/<slug> origin/main                    # the same branch name as the main-repository PR
```

- Stamp the brief at the top with the README's fields: the ship date, the main-repository **work commit**
  (the commit that lands the substantive change, never the merge commit), and the PR link.
- Tick an acceptance box only for work that exists at that commit. Each ticked box cites the evidence that
  supports that exact line: the suite and its count, the record, the file.

## 2. Move and board, in the same commit

```bash
# in Sim2RealLab-Tasks
git mv active/<epic>/<slug>.md completed/<YYYY>/<slug>.md
tools/check_brief_links.sh --fix                         # retarget links other briefs hold
tools/board_oneline.py --check                           # every board row is one line
tools/check_brief_links.sh
```

- The board: the brief's rows leave In flight and Ready to pick up, its epic row says what shipped, and
  follow-ups filed by this work are listed.
- An item of the deferred-work list that this work ships is deleted in the same commit.
- `git diff --cached --stat` before the commit: only the brief, the board and the lists it should touch.

## 3. Open it before the main-repository PR merges

- The body carries the main-repository PR in GitHub's cross-repository form, and the main-repository PR's
  References line carries this PR the same way; each names the other.
- A `Skills used:` line on its own after the body's evidence, as in the main repository.
- Open it with `gh pr create --body-file <file>` and edit it with `gh api -X PATCH` (skill `pr-body`); the
  maintainer merges the main-repository PR first, then this one.
