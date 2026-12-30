# Skill catalogue

The package's registered skills and tools, each with its area, component and relevance trigger, and the
candidates that may become one. The state (each one's bypass mark, its last-verified date, the uses and the
bypass reads) is kept in the task repository's skill ledger, not here.

## Lifecycle

- **Candidate:** a procedure done by hand twice, or a slip a written step would have caught. It is listed
  below with both instances, each stated as what was done and what it cost; an instance names no brief,
  record, PR, date or machine.
- **Draft:** on its own branch; never live before its merge.
- **Vetting:** general in scope, citing the rule or module it implements; an independent review by persona
  `code-reviewer` against its checklist; a trial by a fresh agent on a real or a dry-run task; a Kit-free
  test for any new script.
- **Registration:** the maintainer's merge, which adds its row below.
- **Retirement:** for a functional reason only: stale (the staleness check in `make test-claude` finds a
  path, command, Make target, module or tool it or its trigger names missing), wrong, or replaced. Time in
  disuse never retires anything.

A relevance trigger decides which tasks the skill ledger's bypass read counts for the skill. It is either
`paths:`, globs or areas and components of the map in `docs/context/ownership-boundaries.md`, matched
against a task's main-repository paths; or `condition:`, a stated condition matching the skill's
`when_to_use`, judged from the task's PR bodies or record. A component of `—` means the whole area.

## Registered

| name | kind | area | component | relevance trigger |
|------|------|------|-----------|-------------------|
| `kit-free-suite` | skill | `sim` | — | paths: area `sim` |
| `kit-launch` | skill | `sim` | — | condition: the work ran Kit (a Kit suite, a training, evaluation or capture run, or the bridge), as its PR bodies or record show |
| `film-drives` | skill | `sim` | training and policy export | condition: the work shows drives of a policy in a film redrawn from their record |
| `refreeze-goldens` | skill | `sim` | — | paths: `source/strafer_lab/test_sim/env/test_composition_contract.py`, `source/strafer_lab/strafer_lab/tasks/navigation/{strafer_env_cfg,composed_env_cfg}.py`, `docs/context/training-realism.md` |
| `worktree-measure` | skill | `any` | — | condition: the work's Evidence or record holds a before/after measurement |
| `pr-body` | skill | `any` | — | condition: the work has a main-repository PR |
| `merge-pr` | skill | `any` | — | condition: the work has a main-repository PR |
| `record-deposit` | skill | `cross-area` | the evidence repository | condition: a record landed on the evidence repository's `main` |
| `ship-brief` | skill | `cross-area` | the task repository | condition: a task-repository PR that ships a brief to `completed/` |

## Candidates

| candidate | first instance | second instance |
|-----------|----------------|-----------------|
| a re-anchor tool for `docs/context/training-realism.md`'s line links and the doc test's `ANCHORS` | A change to the navigation cfgs shifted lines that the module links; the doc test failed on each moved link, and every link was found with `grep -n` and edited by hand before the suite passed. | A later realism change shifted them again and was re-anchored by a script kept outside the tree; the next change that shifts a linked line starts without it. |
