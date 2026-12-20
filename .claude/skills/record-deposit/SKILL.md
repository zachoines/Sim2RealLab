---
name: record-deposit
description: Land a measurement record on the evidence repository under its README's policy — registration first, amendments before the runs they cover, byte-for-byte deposits, tables generated from the JSON, the text reviewed for numbers, register and claims, each figure reproduced, a name scan, the checker green before every push, a linear main.
when_to_use: When a measurement, a trial or a run's evidence is to be kept — registering a measurement before its first run, depositing its files, writing or correcting its README, or pushing to the evidence repository.
---
# Record deposit

**Area:** `cross-area`. **Component:** the evidence repository. **Relevance trigger:** condition: a record
landed on the evidence repository's `main`.

The policy is the evidence repository's own `Sim2RealLab-Artifacts: README.md`; this is its working order.
The main repository never names a record; a PR cites one only in its References line.

## 1. Register before the first run

- The plan (tests, read rules, stop lines) is committed before the first run.
- An amendment is a dated section of the registration, committed before the runs it covers. On a host whose
  clone is behind, re-check the host's copy first, then commit to `main`.
- A stop line names the registered stop order; check it against the registration before acting on it.

## 2. Deposit

- Files arrive byte for byte (`cp -a` or `rsync -a`) from where they were made, with their digests in
  `SHA256SUMS`; large files go to the bulk repository as its README says.
- `record-files/DEPOSIT.md` says what each file is, where it came from, and how to re-run it.
- Agents' scratch is wiped by a reboot: evidence moves to the deposit, or a durable folder, as it is made.

## 3. Write the README

- Tables are generated from the deposited JSON by a script, never typed.
- Every figure is reproduced from the deposit under a named definition before a finding uses it; a figure
  another session reported is reproduced, not copied.
- Findings are numbered against the registered tests, or marked post hoc.
- Review the text for numbers, register and claims, and iterate until a pass finds nothing. Scope every claim
  to what the runs show; "What this does not show" says the rest.
- A `Skills used: <skill>, <skill>` line (or `Skills used: none`) sits in the README's provenance part,
  written before the record lands.

## 4. Scan, check, push

```bash
# in Sim2RealLab-Artifacts
grep -rniE '<fragment>|<fragment>' <record>/           # the host's name and path fragments, case-insensitive
python3 tools/check_record.py <record>                  # green before every push
git add <record> && git commit -m "<record>: <what>"     # the subject names the record folder first
git pull --rebase origin main                           # main's history stays linear
python3 tools/check_record.py <record>
git push origin main                                    # never a force push
```

- The fragment list comes from the host's `CLAUDE.local.md`; none is written in this repository.
- A record is immutable once a PR cites it or the index lists it: a correction is a dated line or a sibling
  deposit, never an edit of what was published.
