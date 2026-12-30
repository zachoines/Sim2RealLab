# Sim2RealLab

Sim-to-real navigation for the Strafer, a mecanum-wheeled robot: Isaac Lab environments and RL training, a
ROS 2 sim-in-the-loop bridge, the robot's ROS 2 stack on a Jetson, and a planner and VLM that turn a mission
into goals. This file loads at every launch. It holds the hard rules, how to report, and where everything
else is; the modules, rules and skills it points at hold the detail.

## Three repositories

- **Sim2RealLab**, this one: code and user-facing docs. The tree names nothing transient: no brief, board,
  record, deposit, dated name or work history (`docs/context/tasks-and-evidence.md`).
- **Sim2RealLab-Tasks**: briefs, the board, coordination files and the skill ledger. Changed by PR; the
  maintainer merges. Who decides and who writes what is set by its `ROLES.md`, the roles charter.
- **Sim2RealLab-Artifacts**: measurement records, pushed to its `main` under its README; large files in
  Sim2RealLab-Artifacts-bulk.

A main-repository PR body's References lines are the only links between them.

## Hosts by role

| role | runs | platform |
|------|------|----------|
| sim host | Isaac Sim and the Kit suites, training, the sim-in-the-loop bridge | Linux, aarch64 or x86_64, NVIDIA GPU |
| services host | the planner and VLM services | Linux with an NVIDIA GPU |
| robot host | the ROS 2 stack in containers, with the RoboClaw motor driver and the D555 camera driver | the Jetson |

`.claude/topology.local.md` maps each role to the machine that fills it on this setup: git-ignored, one per
host, in the shape of `.claude/topology.example.md`. Platforms, environments and entry points are in
`docs/context/repo-topology.md`. Committed files name roles, never a host, an address or an off-robot
machine product.

## Work areas

Four areas, by what the code does: `sim`, `robot stack`, `planner and VLM`, and `cross-area` (shared
constants, docs, repository tooling, this package). Each splits into components, sets of paths placed by the
component map in `docs/context/ownership-boundaries.md`. A brief names the areas its work edits, and a
session edits files of those areas.

## Hard rules

Each rule, then where it lives or what enforces it.

- **No attribution** on commits, merges or PR bodies: no co-author trailer, no session trailer or link, no
  generated-with footer. `.claude/settings.json` hides Claude Code's own; guard 1 refuses the rest
  (`docs/context/conventions.md`).
- **No GitHub comments, replies or reviews**: they post as the maintainer. Threads are answered in the PR
  body, and a body is edited with `gh api -X PATCH`, since `gh pr edit --body` does nothing here (deny rules
  and guard 3; skill `pr-body`).
- **Never a raw pytest over `source/strafer_lab/test_sim/`**: its conftest boots Kit. Kit suites run as
  `$ISAACLAB -p source/strafer_lab/run_tests.py <suite>`, and the result is the JUnit XML, never the exit
  code (guard 2; `.claude/rules/test-sim.md`; skill `kit-launch`).
- **Kit-free first**: `make test-lab-pure` before any Kit run (skill `kit-free-suite`).
- **Stop a process by PID or process group**, never `pkill -f` or `pgrep -f`, which match their own shell
  (guard 4). The robot stack stops with `make down` or `make kill`.
- **Long jobs are `systemd-run --user` units with their logs on durable disk**: a reboot wipes `/tmp` (skill
  `kit-launch`).
- **Scratch scripts and logs go in the checkout's git-ignored `logs/` folder** or an evidence folder, never `/tmp`
  (`mktemp` defaults to it).
- **Measure in worktrees**: a before/after in separate worktrees, never files swapped in the live tree;
  scratch clones with `git clone --local`; a workspace removed once its verdict is written; two same-seed
  Kit runs are two samples, not a replay (skill `worktree-measure`).
- **Main by merge**: a `task/` branch is never rebased, and branches are switched in worktrees (guard 5;
  `docs/context/branching-and-prs.md`).
- **Merge only on the maintainer's go**, after the inline comments are answered and the ship PR is open
  (`/merge-pr <n>`; skill `ship-brief`).
- **An independent code review of the final head before a PR opens** (persona `code-reviewer`). A text,
  evidence or Kit check is not one.
- **Records follow the evidence repository's README** (persona `record-assembler`; skill `record-deposit`).
- **Nothing transient in the tree**: no environment names, transient references or history in source or
  docs (`docs/context/conventions.md`; `make docs-check`).
- **Platforms, not machines**: docs and PR bodies name no host, address or off-robot machine product; public
  docs name no policy version or trained artifact.
- **Robot values from `source/strafer_shared/strafer_shared/constants.py`**, never literals.
- **Minimal functional code**: probes live with the evidence, not in the tree.
- **Delete by exact name, in your own folder**, never a wildcard over a shared one (guard 6 warns, after the
  command has run).
- **Quote a hash, a count or a result only after reading the output of the command that computed it.**
- **Shell facts**: the Bash tool ignores `set -e` (gate with `|| exit 1`; `cmd | tail` hides the exit code);
  line numbers come from `grep -n`; `journalctl -k` reads the current boot only (`journalctl
  _TRANSPORT=kernel` reads all).
- **The robot host only through its Make targets**, by the session that holds it (persona
  `jetson-operator`).
- **A guard that refuses every Bash call** is repaired in `.claude/hooks/guard_bash.py` with the file tools,
  which the Bash hook does not cover; once Bash runs again, `make claude-guard-install GUARD_REF=<fix head>`
  reinstalls the user-settings copy.

## Reporting in a session

1. **Before acting**, for any step that touches hardware, containers, a remote host or shared state: the
   commands, each with its purpose and what it should show.
2. **While working**: a sentence before each key command on what it checks or changes and why, and one after
   on what it showed. Something unexpected stops the work: quote the line that shows it, and say what is
   needed.
3. **At the end**: the key commands by step, each with what it showed, in numbers; where the files went;
   what is still open.

Show safety checks; don't only run them. A dispatch carries `Mode: autonomous` or `Mode: paired`; a missing
line means autonomous, and the agent never switches mode itself. In paired mode the maintainer makes the
edits and the agent validates each one.

## Who talks to whom

A worker session talks only to the coordinator, and to a session on the robot host only under a hold that
both sessions log. Nobody posts on GitHub (`docs/context/ownership-boundaries.md`).

## Gates

- `make test-lab-pure` for strafer_lab without Kit, then the Kit suites through `run_tests.py`.
- `make test-claude`: the guard, the package limits, the staleness check and the component map.
- `make docs-check TASKS_CLONE=<path> ARTIFACTS_CLONE=<path>`.
- The host umbrellas: `make test-sim` (env-check, docs-check, test-claude, autonomy, VLM and the lab suites:
  more than the Kit suites) and `make test-jetson`; `make test` picks the host's.

## Index

Context modules; read those a brief's Context bundle names.
- `docs/context/README.md`: what a module is, its ceiling, the maintenance contract.
- `docs/context/repo-topology.md`: host roles and platforms, environments, the layout, entry points.
- `docs/context/ownership-boundaries.md`: the work areas, components and the component map.
- `docs/context/conventions.md`: commits, comments, transient references, environment names, scripts, docs.
- `docs/context/branching-and-prs.md`: one brief, one branch, one PR; the PR register; merge style.
- `docs/context/tasks-and-evidence.md`: where briefs and records live; the References block.
- `docs/context/env-composition-contract.md`: env cfgs composed over axes; the golden hashes.
- `docs/context/training-realism.md`: each training perturbation, per tier, with its basis.
- `docs/context/recurrent-policy-contract.md`: the depth policy's hidden state, training to inference.
- `docs/context/bridge-runtime-invariants.md`: the sim-in-the-loop bridge.
- `docs/context/path-planning-architecture.md`: the one shared grid planner.
- `docs/context/deploy-env-config.md`: how a value reaches a container: one key, one home.
- `docs/context/nav2-config-parity.md`: one Nav2 configuration in sim and on the robot.
- `docs/context/tools-and-scripts.md`: the tools and scripts by package, and this package's guard and tests.

Skills in `.claude/skills/`, each loaded when used:
- `kit-free-suite`: the Kit-free strafer_lab tests, cfgs in plain Python, a worktree's imports.
- `kit-launch`: one Kit run on a sim host, from the GPU read to the JUnit XML and the stop.
- `film-drives`: a ProcRoom rollout recorded, its drives chosen and redrawn as a film without Kit.
- `worktree-measure`: a before/after in worktrees, the same command per arm, the cleanup.
- `refreeze-goldens`: re-freezing the composition goldens and re-anchoring training-realism.md.
- `pr-body`: a PR's title and body in the register; edits through `gh api -X PATCH`.
- `merge-pr`: a merge on the maintainer's go; runs only when invoked as `/merge-pr <n>`.
- `record-deposit`: a record on the evidence repository, from registration to push.
- `ship-brief`: the task-repository PR that stamps, moves and boards a brief.

Personas in `.claude/agents/`:
- `kit-runner`: one Kit launch on a sim host, after its host and hold checks.
- `code-reviewer`: an independent review of a diff at a named head; returns its findings.
- `record-assembler`: a record for the evidence repository.
- `jetson-operator`: the robot stack on the robot host, with the motor-safety gates of a bridge pairing.

Rules in `.claude/rules/`, each loaded when a matching file is read or edited:
- `.claude/rules/strafer-lab.md` for `source/strafer_lab/` and `source/strafer_shared/`.
- `.claude/rules/test-sim.md` for `source/strafer_lab/test_sim/`.
- `.claude/rules/strafer-ros.md` for `source/strafer_ros/` and `source/strafer_shared/`.
- `.claude/rules/autonomy.md` for `source/strafer_autonomy/` and `source/strafer_vlm/`.
- `.claude/rules/docs.md` for `docs/`, `Readme.md`, the package READMEs and the package's Markdown.

Also: `.claude/skill-catalogue.md` (each skill's area, component and trigger; the candidates),
`.claude/hooks/guard_bash.py` (the six guards; their tests in `.claude/tests/`) and `.claude/settings.json`.

## Keeping this current

- A change that makes a sentence here, in a rule, a skill or a persona wrong fixes it in the same commit;
  `make test-claude` fails on a path, target, suite or name that no longer exists.
- This file stays at most 200 lines; detail goes to a module, a rule or a skill.
- A slip that teaches a rule any agent needs becomes a package PR (a line here, a rule, a skill step or a
  guard), not only a memory.
- A procedure done by hand twice is a candidate in `.claude/skill-catalogue.md`; it becomes a skill through
  a draft, vetting and the maintainer's merge. Each PR body's `Skills used:` line feeds the skill ledger.
- A host's own facts go in its `CLAUDE.local.md` or `.claude/topology.local.md`, both git-ignored.
