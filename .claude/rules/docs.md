---
paths:
  - "docs/**"
  - "Readme.md"
  - "source/*/README.md"
  - ".claude/**/*.md"
---
# Docs, READMEs and the package's Markdown

- A context module holds stable facts about the system as it is: pointers, not exposition; no history, no
  time-bound text, no rig state; a soft ceiling of about 150 lines (`docs/context/README.md`).
- A change that makes a sentence in a module, a README or a guide wrong fixes it in the same commit
  (`docs/context/conventions.md`, User-facing documentation maintenance).
- `docs/archived/` and the guides under an INTERIM banner are frozen: never edited.
- The tree names no brief, record, deposit, dated directory or PR history:
  `make docs-check TASKS_CLONE=<path> ARTIFACTS_CLONE=<path>` (`docs/context/tasks-and-evidence.md`).
- Platforms only: no host name, address or off-robot machine product, but the role (sim host, services host,
  robot host); no policy version or trained-artifact name in public docs.
- Mermaid edge labels carry no `()[]{}` (`docs/context/conventions.md`, Mermaid edge labels).
- Line numbers come from `grep -n`, never from counting a printed range.
- The package's own limits: CLAUDE.md at most 200 lines, a SKILL.md at most 500; `make test-claude` checks
  sizes, the index, staleness and the component map.
