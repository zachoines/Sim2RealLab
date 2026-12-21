---
name: pr-body
description: Write, open, edit and verify a main-repository pull request in the PR register — a title stating the change, the five body sections, the Skills used line, the References lines in their fixed shapes; edits through gh api PATCH, never gh pr edit; review threads answered in the body, never in comments.
when_to_use: Whenever a main-repository pull request is opened, or its title or body is written or corrected, including after review.
---
# PR body

**Area:** `any`. **Component:** none. **Relevance trigger:** condition: the work has a main-repository PR.

The rules are `docs/context/branching-and-prs.md` (PR register) and `docs/context/tasks-and-evidence.md`
(References); the skeleton is `.github/PULL_REQUEST_TEMPLATE.md`. A PR is the public merge record: written
for a maintainer with repository access and no knowledge of how the work was organised.

## 1. Title

What merging changes, imperative, about 70 characters at most, with the mechanism or consequence when it
fits. Not a process verb, a verdict, an arm or epic token, or a date.

## 2. Body

Five sections, all present, plus one line:

- `## Summary`: the defect or gap, the change, the mechanism. Present tense, third person.
- `## Evidence`: suites with their counts, gates run, a measurement's result in one paragraph with the rule
  it was read by. Each figure as the command printed it.
- `Skills used: <skill>, <skill>` on its own line after Evidence: the package skills and registered tools
  the work invoked, or `Skills used: none`. A persona's preloaded skills count when the persona ran. It is not
  a References line.
- `## Scope`: what is deliberately untouched, defaults changed, the rollback lever, known residuals.
- `## Docs`: each guide or context module touched, one line each.
- `## References`: the only cross-repository links, one line per item, in the shapes the template gives
  (`Tasks:` with the task repository's PR in GitHub's cross-repository form, `Record:` with the evidence
  repository's commit and record folder). A line kind that does not apply is left out.

Register rules: third person; no offers or questions to the reader; no workflow or role vocabulary (who asked,
sessions, rulings, arms); no paths outside the repository; no host names, addresses or off-robot machine
products; no policy versions or trained-artifact names; no attribution footer of any kind.

## 3. Open, edit, verify

```bash
gh pr create --base main --head task/<slug> --title "<title>" --body-file <body.md>
gh api -X PATCH repos/{owner}/{repo}/pulls/<n> -F body=@<body.md>                    # edit the body
gh api -X PATCH repos/{owner}/{repo}/pulls/<n> -f "title=$(tr -d '\n' < <title.txt>)" # edit the title
gh pr view <n> --json title,body -q .body | grep -c '<a phrase from the new text>'     # read it back
```

- `gh pr edit --body` and `--body-file` change nothing here; the Bash guard refuses them.
- A body written but not opened (no push yet, or no PR) is handed off with both routes named:
  `gh pr create --body-file <body.md>` to open it and `gh api -X PATCH … -F body=@<body.md>` to edit it later,
  never `gh pr edit`.
- Read every edit back; a count of 0 means the edit did not land.
- Review threads are answered by editing the body (and the code), never by a comment, reply or review: those
  post as the maintainer. Read threads with `gh pr view <n> --comments` or a GET:

```bash
gh api --method GET repos/{owner}/{repo}/pulls/<n>/comments --paginate
```

- At merge the body agrees with every file the PR ships: a correction is edited in, not appended as dialogue.
