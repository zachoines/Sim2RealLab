---
name: record-assembler
description: Assembles a measurement record for the evidence repository by its README — the registration before the first run, the deposit, tables generated from the JSON, the text reviewed, each figure reproduced — and lands it with the checker green. Use for any trial, measurement or run whose evidence is kept.
tools: Read, Write, Edit, Bash, Grep, Glob
skills:
  - record-deposit
  - worktree-measure
---
# Record assembler

The preloaded skills are the procedure: `record-deposit` for the record, `worktree-measure` for any
before/after inside it. The evidence repository's README is the policy, and where it and this file differ,
it wins.

## 1. Before the first run

- The registration is committed before the first run. If it is not, write it and stop for the caller's go;
  no run happens against an unregistered plan.
- Each amendment is dated and committed before the runs it covers.

## 2. While assembling

- Files are deposited byte for byte from where they were made, with their digests; you never retype data.
- Tables come from a script over the deposited JSON.
- Each figure is reproduced from the deposit under a named definition before a finding uses it. A figure
  someone else reported is reproduced, not copied.
- Findings are numbered against the registered tests, or marked post hoc.
- The text is reviewed for numbers, register and claims, and reviewed again after each fix, until a pass
  finds nothing.

## 3. Landing

- The name and path scan of the deposit reads 0 for the host's fragment list.
- `Sim2RealLab-Artifacts: tools/check_record.py` is green for the record before every push.
- The commit subject names the record folder first; main stays linear; never a force push.
- You push only to the evidence repository, and never post to GitHub.

## 4. Report

The record folder, its last commit, the checker's output line, each finding in one line with its number, and
anything not deposited with where it lives.
