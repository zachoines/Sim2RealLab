# Conventions

Cross-cutting rules every agent on this repo must follow. Each item
here exists because the rule was breached at least once and the fix
was annoying.

---

## Commit messages

Plain commit messages. **No `Co-Authored-By:` trailer, no
`🤖 Generated with ...` line, no agent attribution of any kind.**
The author field is the operator; the commit body should read like a
human wrote it.

The commit body **may** reference:

- Task brief names (`<brief-slug>`; the branch already carries one).
- Sibling commit hashes for context (`fixes a regression from b6e46e9`).
- Issue or PR identifiers if external trackers exist.

The commit body **must not** reference:

- The model that produced the change.
- The session or chat that produced it.
- "Generated with" / "Authored by Claude" / similar.

Style: scoped subject (e.g., `fix(strafer_lab/bridge): ...`,
`docs(tasks): ...`). Subject ≤ ~70 chars. Imperative mood. Body
explains *why* and lists the surgical pieces of the change. Match
the tone of `git log --oneline -20` for whichever subtree the change
lives in.

---

## Comment style

**Default to no comments.** Only write one when the WHY is non-obvious
and wouldn't be recovered by a careful read of the surrounding code.
When a comment is warranted, one short sentence (rarely two) is the
target — a hidden constraint, a subtle invariant, a workaround for a
specific bug, or behavior that would surprise a reader.

**Comments must not contain:**

- History (`replaced the old DistanceController`, `previously gated
  behind a lane flag`, `this used to use stock Nav2 BT`).
- Brief / task / PR / commit references — covered by
  [`#no-transient-documentation-references-in-code`](#no-transient-documentation-references-in-code).
- Broad architectural explanations — those belong in a context
  module under `docs/context/` or the relevant design doc.
- Restatement of what the code does. Identifier names already do that.
- Speculation about future work (`could later be extended to ...`).
- Diff-relative phrasing (`now runs concurrently`, `no longer gated`,
  `after the QoS change`). A comment describes the code as it *is*, not
  as it changed — the diff already carries the "what changed."
- Troubleshooting narrative — the rig incident that motivated the code
  (`the node saw stale=['depth'] while depth still flowed`, `starved
  during full bringup + TRT build`). Keep the *functional* fact the code
  depends on (a payload size, a drop mechanism, a kernel clamp); the
  story of which node starved on which day goes to the brief.
- Specific off-robot hardware: a host's name or address, or an off-robot
  machine's product name. Name the host's role instead: the sim host, the
  services host, the robot host. Docs follow the same rule and name a product
  only as the platform class Isaac Sim supports. `Jetson` is fine — it is the
  platform `strafer_ros` targets and the one meaningful hardware
  distinction. Sensor / chassis part names (`D555`, RoboClaw) are facts
  about the code and are fine.

**Why:** comments rot. Architecture prose that names absent files,
knobs, or briefs goes stale silently and misleads the next reader.
Short comments scoped to local non-obvious facts age gracefully
because they're tied to the code immediately below them.

**How to apply:**

- When in doubt, delete the comment. The diff should be smaller than
  what you'd reflexively write.
- If you find yourself describing the design, stop. Move the prose
  to a context module (or omit it — the design likely speaks for
  itself once the comment is gone).
- The XML / YAML / docstring at the top of a config file follows the
  same rule as inline code comments. A file header isn't a free pass
  to paste architecture.
- Counter-example pattern to keep handy: instead of "this BT
  differs from Nav2's stock in two places: <history>", write a
  single line on the one BT.CPP gotcha a future tuner would
  re-introduce if not warned. Same content density, fraction of
  the prose.
- **Scope.** These rules govern shipped **source / config / test**
  content. Briefs and the board, in the task repository, are themselves
  transient docs — PR links, task history, and rig-incident narratives
  belong there, not in code.

This is the project-wide rule; section
[`#no-transient-documentation-references-in-code`](#no-transient-documentation-references-in-code)
below is the narrower, older sibling that called out one specific
kind of rot.

---

## No transient documentation references in code

**Docstrings, comments, CLI `--help` text, error messages, log
strings, and test titles must not reference transient project
artifacts.** Banned phrasing:

- `Task N`, alone or after a host's name (`Jetson Task N`), and `post-Task-N`.
- `Phase 15`, `phase_15`, `PHASE_15_*.md`, install validation
  phases (`Phase A1`, `Phase B4`, ...).
- `Phase 1` / `Phase 2` used to label workstream splits.
- `Section 5.5.4`, `STRAFER_AUTONOMY_NEXT.md`, design-doc section
  numbers.
- Specific commit hashes inside source.
- Branch names inside source (`phase_15`, `main`).

**Why:** task names rename, briefs get deleted, branches merge,
section numbers shift. Source files must read clean a year from now;
the docs that named the work-in-flight at the time the code was
written will not.

**How to apply:**

- When deferring functionality, describe *what* is deferred and
  *why a placeholder is in place* — not "phase 2 will do this."
  Example: instead of `"Phase 2 wires the runtime adapter"`, write
  `"The runtime adapter that wires this to a live Isaac Sim env is
  added separately; this module ships the pure-Python orchestrator
  only."`
- When pointing at a sibling module, link by **module path**
  (`strafer_lab.bridge.graph`), not by task or phase.
- For schemas / output formats produced by other scripts, name
  **the script** (`extract_scene_metadata.py`), not the task that
  created it.
- Commit messages and task briefs **may** reference task IDs and
  commit hashes — those live in git and in the task repository, not
  in source files.

Sweep before every commit:

```
rg -n "Task \d+|Phase [A-D]?\d|phase_15|Section \d+\.\d+|post-Task" path/to/changed/files
```

`make docs-check`, run by both test umbrellas, checks the part of this
rule a pattern can see, in every tracked text file but the checker itself
and documents under an INTERIM banner. On its own it fails on a line
that names the former in-tree home of the briefs or of the records, the
board's file name, the deferred-work list's name, or a dated directory
name (a `-YYYY-MM-DD` suffix). It checks brief and record names only when
clones of the two other repositories are given, a clone of
`Sim2RealLab-Tasks` and one of `Sim2RealLab-Artifacts`:
`make docs-check TASKS_CLONE=<path> ARTIFACTS_CLONE=<path>` (the
checker's `--tasks` and `--records`). Pull-request numbers are listed by
its `--list` and never fail it. The general rule is
[`tasks-and-evidence.md`](tasks-and-evidence.md).

---

## Workspace environment names

**Source code, docstrings, comments, CLI `--help`, and error / log
strings must not name the workspace's specific Python environments.**
Banned in source:

- conda env names — `env_isaaclab3`, `env_infinigen`.
- the planner / VLM venv — `.venv_vlm`.
- contributor-specific interpreter paths.

**Why:** those names are *operator-setup* details, not facts about the
code. A module that says "runs in `.venv_vlm`" couples the source to one
contributor's layout and goes stale the moment an env is renamed or a
second contributor uses a different one. The code doesn't care *which*
env it runs in — only what that env *provides* (e.g. `pxr`, Kit).

**How to apply** — refer to an environment by its **requirement** or a
**stable repo interface**, never its local name:

- instead of "runs in `.venv_vlm`" → "runs in the pxr-free test suite" /
  "an environment without `pxr`".
- instead of "present in `env_isaaclab3`" → "an Isaac Sim Kit env" /
  "an env with `pxr`", or name the `make` target / launcher that owns it
  (`make test-lab-pure`, `$ISAACLAB`, `STRAFER_ISAACLAB_PYTHON`).

**Where the names DO belong** (the env ↔ name source of truth — these
may and should name them): [`repo-topology.md`](repo-topology.md)'s
Python-environments table, `env_setup.sh`, `.env.example`, the repo-root
`Makefile`, and the package READMEs' Install sections.

Sweep before commit:

```
rg -n "env_isaaclab3|env_infinigen|\.venv_vlm" path/to/changed/files
```

Same class of rot as
[`#no-transient-documentation-references-in-code`](#no-transient-documentation-references-in-code):
a name in source that the setup docs already own, drifting silently.

---

## Mermaid edge labels

Mermaid's parser treats `(`, `)`, `[`, `]`, `{`, `}` as node-shape
wrappers even inside edge-label pipes `A -->|text| B`. Any of those
characters in an edge label causes a render failure with a cryptic
`got 'PS'` / `got 'PE'` / `got 'SQS'` / `got 'SQE'` error that names
the token class, not the offending character.

**Substitutes:**

- Rephrase with em-dash: `— deferred: X` instead of `(deferred: X)`.
- Drop delimiters: `run_export(...)` becomes `run_export ...`.
- For numeric ranges: `0..1000` instead of `[0, 1000]`.
- If the literal character is truly required, escape with HTML
  entities: `&#40;` `&#41;` `&#91;` `&#93;` `&#123;` `&#125;`.

After writing or editing a Mermaid diagram, sweep the source for
shape-delimiter characters inside pipes:

```
rg '\|[^|]*[()[\]{}][^|]*\|' path/to/file.md
```

Applies to any Mermaid in this repo (design docs, runbooks, task
briefs, READMEs).

---

## Script and tool placement

Off-robot, non-test Python belongs to a **package**, never to a
top-level dir. There is no `Scripts/` (capital-S) for Python. Decide a
file's home with two questions:

1. **Is it imported, or run directly?**
   - Something `import`s it (a library; no `if __name__ == "__main__"`) →
     it's a **tool** → `source/<pkg>/<pkg>/tools/`.
   - It's run directly (has a CLI / `__main__`; invoked via `$ISAACLAB -p`,
     `python -m`, or a `make` target) and nothing imports it → it's a
     **script** → `source/<pkg>/scripts/`.
2. **(scripts only) operator/pipeline entry point, or one-shot asset
   authoring?** Training / capture / scene-gen / eval / export → `scripts/`
   (flat). Run-by-hand utilities that (re)build or inspect a robot/asset USD
   → `scripts/asset_authoring/`.

Tie-breaker: *does anything import this?* Yes → `tools/`. No, and it has a
`__main__` → `scripts/`. Directories are always lowercase (`scripts/`,
`tools/`) — never `Scripts/`.

`strafer_lab`'s Kit scripts launch via `$ISAACLAB -p <path>`, so the package
keeps a `scripts/` dir rather than adopting `[project.scripts]` console
entries. A pure-Python package may instead expose console entry points
(`strafer_autonomy` does — `strafer-autonomy-cli`, `strafer-executor`).

**Deprecated-but-not-yet-deletable code** — a file another brief owns the
deletion of, or that is kept only so its successor can mine it — lives in a
sibling **`retired/`** under `scripts/` or `tools/`: *deprecated, retained
for reference, not imported or invoked by any live entry point.* `retired/`
is a holding area the owning brief empties on ship; nothing in a live
`scripts/` / `tools/` may import from it. A `tools/retired/` needs an
`__init__.py` (its modules are still importable from the owner that mines
them); a `scripts/retired/` does not. Code with **no** future consumer is
deleted outright (git history is the record), not parked in `retired/`.

**Why:** non-test Python used to scatter across a top-level `Scripts/`,
`source/<pkg>/scripts/`, and `source/<pkg>/<pkg>/tools/` with no rule, so
every new `eval_*.py` / `build_*.py` was a coin flip. One question —
*imported, or run?* — now decides, and the next person doesn't re-derive the
convention by reading the existing layout.

---

## Closed task brief lifecycle

Briefs live in the task repository
([`tasks-and-evidence.md`](tasks-and-evidence.md)). When a brief ships,
**a pull request there stamps it and moves it to `completed/<YYYY>/`,
opened before the PR here merges and merged after it** — never as a
follow-up afterward. The exact sequence is the task repository
README's "Shipping a brief: order of operations"; this section is the
cross-cutting summary, that section is canonical.

The stamp at the top of the moved brief:

```
**Status:** Shipped <YYYY-MM-DD> in `<ship-commit>` (<area>).
**PR:** <github-pr-url>
**Follow-ups:** [`<follow-up.md>`](../../active/<epic>/<follow-up.md>) — short hook.
```

`<ship-commit>` is the **work commit on the branch** (the one that
lands the substantive change), not the merge commit — the merge
commit doesn't exist at PR-creation time, and stamping it was the
recurring "backfill the SHA after merge" step that kept getting
forgotten. `<area>` is the brief's `**Area:**`: one work area, or two
joined by ` + `, the primary first
([`ownership-boundaries.md`](ownership-boundaries.md)). `<follow-up.md>`
is optional. The `**PR:**` line is mandatory for work that landed via
the [task → branch → PR convention](branching-and-prs.md); omit it
only for briefs whose work pre-dates that convention. Historical
entries that carry a merge SHA, or none, are fine — don't churn them
for format consistency.

Do **not** delete the brief outright. Git history records what
changed; the brief records what we set out to do, the acceptance
criteria we held the change to, and which follow-ups it spawned —
those are different artifacts and both are useful.

---

## Task board structure

The board and the briefs live in the task repository
([`tasks-and-evidence.md`](tasks-and-evidence.md)). Its README is
canonical for the layout, the naming rules and the un-park workflow;
this section is the summary the rest of this repository relies on.

**Active and parked briefs live under epic subdirectories.** The epic
set is **fixed and small**, not free-form tagging; the task repository's
README lists it. Adding an epic — or splitting / merging an existing
one — is itself a convention change: a brief there amends the layout,
is reviewed like any other PR, and ships with the rename commits inside
it. Do **not** invent a `misc/` bucket; the urge to do so is the signal
that the brief might belong somewhere else, or that a new epic is
genuinely needed.

**Un-parking is a `git mv`.** A brief in `parked/<epic>/` becomes
pickable by `git mv parked/<epic>/<brief>.md
active/<epic>/<brief>.md` in the task-repository pull request that
picks it up, with its board row in the same commit. No frontmatter
status field, no separate ceremony — the path is the state.

**A board row is one line.** The narrative goes to the brief or to the
measurement record.

**Branch naming is unchanged.** Per
[`branching-and-prs.md`](branching-and-prs.md), branches are
`task/<basename>`. The epic subdir does **not** leak into the
branch name: `active/<epic>/<brief-slug>.md` → branch
`task/<brief-slug>`.

---

## User-facing documentation maintenance

The brief acceptance template already includes:

```
If your work invalidates a fact in any referenced context module,
update that module in the same commit.
```

That covers `docs/context/`. It does **not** cover the rest of
the repo's user-facing surfaces, and those drift fastest when a brief
ships behavior the surfaces previously described as missing,
deferred, or shaped differently. The contract here extends the
maintenance rule beyond context modules.

**Before opening (or merging) the PR for a brief, sweep these surfaces
and update any that your change invalidates — in the same PR.**

| Surface | What to check |
|---|---|
| Top-level [`Readme.md`](../../Readme.md) | "What ships today", "Repository structure" (`Scripts/` listing), "Run". |
| [`source/strafer_lab/README.md`](../../source/strafer_lab/README.md) | "Scripts and tools inventory", "Contracts", "Testing". |
| [`source/strafer_ros/README.md`](../../source/strafer_ros/README.md) | Package list, launch / config surface, topic / action contracts. |
| [`source/strafer_autonomy/README.md`](../../source/strafer_autonomy/README.md) | Skill table, planner endpoints, executor commands. |
| [`source/strafer_vlm/README.md`](../../source/strafer_vlm/README.md) | Endpoint table, env-var / config surface. |
| [`docs/guides/example_commands_cheatsheet.md`](../guides/example_commands_cheatsheet.md) | Operator one-liners — copy-paste fidelity matters. |
| [`docs/guides/sim_bridge_autonomy_cheatsheet.md`](../guides/sim_bridge_autonomy_cheatsheet.md) | Sim-bridge lane runbook: commands paste as they are; every other item is a gotcha of at most three lines. |
| [`CLAUDE.md`](../../CLAUDE.md) and [`.claude/`](../../.claude/) | The hard rules and the index; each rule's, skill's and persona's commands, paths and Make targets; the Bash guard's refusals and their routes. `make test-claude` checks the sizes, the index, staleness and the component map. |

The deferred-work list lives in the task repository. An item a change
ships is deleted from it in the pull request there that ships the brief.

**Interim docs are exempt from this sweep.** A document whose first lines
carry an `> **INTERIM**` banner is historical / superseded — do **not**
update it here or in any implementation PR; update the successor the
banner names. Under `docs/archived/` (frozen, kept for reference):
`INTEGRATION_SIM_IN_THE_LOOP.md`, `STRAFER_AUTONOMY_NEXT.md`. Still among
the guides: `SYSTEM_FLOW_DIAGRAMS.md`, `MISSION_VALIDATION_ARCHITECTURE.md`,
`SIM_TO_REAL_TUNING_GUIDE.md`.

### Trigger heuristics — your change probably invalidates user-facing docs if it:

- Adds, renames, or removes a `Scripts/` or `source/<pkg>/scripts/`
  entry point (the top-level `Readme.md` and the owning package
  README list these by name).
- Changes a CLI surface that operators copy-paste — flags, defaults,
  required args, mutual exclusion (the cheatsheet and runbooks
  embed these).
- Adds, renames, or removes a public function / class / contract
  named in a "What ships today" or "Contracts" listing.
- Ships something listed in the task repository's deferred-work
  list — the entry is deleted there, in the pull request that ships
  the brief.
- Changes test layout, testing entry points, or how to run the
  suite (the `Testing` section in package READMEs commits to a
  specific path / runner).
- Changes a topic name, action name, env var, or config field that
  any README documents.
- Renames or removes a path, Make target, script, module, entry point
  or Kit suite that `CLAUDE.md` or a rule, skill or persona under
  `.claude/` names, or adds a tracked path outside the component map in
  [`ownership-boundaries.md`](ownership-boundaries.md);
  `make test-claude` fails on either.

### Sweep before commit

Pick keywords specific to your change and grep all candidate surfaces
in one shot — empty match = nothing to update:

```
rg -nE "<your-script-name>|<your-flag>|<your-function>|<your-env-var>" \
   Readme.md docs/ source/*/README.md
```

If a hit exists, update the surface in the same commit / PR. The
maintenance contract is identical to the context-module rule: a doc
that lies about the system is worse than no doc, and the agent
shipping the change is closest to the new truth.

### Acceptance-bullet upgrade

New briefs should use the broader template line:

```markdown
- [ ] If your work invalidates a fact in any referenced context
      module, package README, top-level `Readme.md`, or guide under
      `docs/`, update those in the same commit. See the "User-facing
      documentation maintenance" section of
      `Sim2RealLab: docs/context/conventions.md` for the surface list
      and trigger heuristics.
```

Existing briefs authored under the narrower text are not invalidated
by this change — they pick up the broader contract through this
context module on the next ship sweep.
