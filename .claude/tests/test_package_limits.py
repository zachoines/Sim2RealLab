"""The Claude Code package's limits, its staleness check and the component map.

Kit-free and standard library only; runs from a fresh clone (make test-claude). It reads the tracked tree
through git ls-files. With TASKS_CLONE or ARTIFACTS_CLONE set to a clone of the task or the evidence
repository, the paths the package names in those repositories are checked too.
"""
import json
import os
import re
import subprocess
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def git(*args):
    return subprocess.run(["git", "-C", ROOT] + list(args), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          check=True).stdout.decode("utf-8")


def tracked():
    return [p for p in git("ls-files", "-z").split("\0") if p]


def read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
        return fh.read()


def glob_regex(glob):
    """A path glob as a regex: ** crosses folders, * and ? do not."""
    i, parts = 0, []
    while i < len(glob):
        if glob.startswith("**/", i):
            parts.append("(?:.*/)?")
            i += 3
        elif glob.startswith("**", i):
            parts.append(".*")
            i += 2
        elif glob[i] == "*":
            parts.append("[^/]*")
            i += 1
        elif glob[i] == "?":
            parts.append("[^/]")
            i += 1
        else:
            parts.append(re.escape(glob[i]))
            i += 1
    return re.compile("^" + "".join(parts) + "$")


def expand_braces(pattern):
    m = re.search(r"\{([^{}]*)\}", pattern)
    if not m:
        return [pattern]
    out = []
    for alt in m.group(1).split(","):
        out.extend(expand_braces(pattern[:m.start()] + alt + pattern[m.end():]))
    return out


def matches(glob, paths):
    rxs = [glob_regex(g) for g in expand_braces(glob)]
    return [p for p in paths if any(rx.match(p) for rx in rxs)]


def package_files(paths=None):
    """The package's tracked files: CLAUDE.md and everything under .claude/."""
    paths = tracked() if paths is None else paths
    return [p for p in paths if p == "CLAUDE.md" or p.startswith(".claude/")]


# Tracked paths allowed under .claude/. Claude Code also writes runtime state there (settings.local.json,
# worktrees/, agent memory, locks); a git add that sweeps any of it in fails here.
CLAUDE_ALLOWLIST = (
    ".claude/settings.json",
    ".claude/hooks/guard_bash.py",
    ".claude/tests/test_*.py",
    ".claude/rules/*.md",
    ".claude/agents/*.md",
    ".claude/skills/*/SKILL.md",
    ".claude/skill-catalogue.md",
    ".claude/topology.example.md",
)

# The redaction classes, as generic patterns: private-range IPv4, MAC addresses, home-directory paths, and
# ~/ outside the tool defaults. The patterns are assembled so this file does not match itself.
REDACTION = (
    ("a private IPv4 address", re.compile(r"\b(?:10(?:\.\d{1,3}){3}|192\.168(?:\.\d{1,3}){2}"
                                          r"|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2})\b")),
    ("a MAC address", re.compile(r"\b[0-9A-Fa-f]{2}(?::[0-9A-Fa-f]{2}){5}\b")),
    ("a home-directory path", re.compile("/" + "home" + "/" + r"[A-Za-z0-9_.-]")),
    ("a home-relative path", re.compile("~" + r"/(?!\.claude/|\.config/|\.ros/)[A-Za-z0-9_.]")),
)


class TestIgnoreRules(unittest.TestCase):
    """.gitignore keeps each host's own files out and lets the package in."""

    IGNORED = (".claude/settings.local.json", ".claude/agent-memory-local/x", ".claude/worktrees/x",
               ".claude/topology.local.md", "CLAUDE.local.md", "source/CLAUDE.local.md")
    NOT_IGNORED = (".claude/settings.json", "CLAUDE.md", ".claude/hooks/guard_bash.py",
                   ".claude/tests/test_package_limits.py", ".claude/rules/x.md", ".claude/agents/x.md",
                   ".claude/skills/x/SKILL.md", ".claude/skill-catalogue.md", ".claude/topology.example.md")

    def ignored(self, path):
        rc = subprocess.run(["git", "-C", ROOT, "check-ignore", "-q", "--no-index", path]).returncode
        self.assertIn(rc, (0, 1), path)
        return rc == 0

    def test_host_files_are_ignored(self):
        for path in self.IGNORED:
            self.assertTrue(self.ignored(path), path)

    def test_package_files_are_not_ignored(self):
        for path in self.NOT_IGNORED + tuple(package_files()):
            self.assertFalse(self.ignored(path), path)


class TestTrackedClaudePaths(unittest.TestCase):
    def test_every_tracked_claude_path_is_allowed(self):
        stray = [p for p in tracked() if p.startswith(".claude/")
                 and not any(glob_regex(g).match(p) for g in CLAUDE_ALLOWLIST)]
        self.assertEqual(stray, [], "tracked under .claude/ but not part of the package: %s" % stray)


class TestRedaction(unittest.TestCase):
    def test_package_names_no_address_or_home_path(self):
        hits = []
        for rel in package_files():
            for number, line in enumerate(read(rel).splitlines(), 1):
                for name, rx in REDACTION:
                    if rx.search(line):
                        hits.append("%s:%d: %s" % (rel, number, name))
        self.assertEqual(hits, [])


def frontmatter(text):
    """The YAML frontmatter as a dict of strings and lists (the subset the package writes), and the body."""
    m = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    if not m:
        return None, text
    data, key = {}, None
    for line in m.group(1).split("\n"):
        item = re.match(r"^\s+-\s+(.*)$", line)
        if item and key is not None:
            data[key].append(item.group(1).strip().strip("\"'"))
            continue
        kv = re.match(r"^([A-Za-z_-]+):\s*(.*)$", line)
        if kv:
            key, value = kv.group(1), kv.group(2).strip()
            if value.startswith("[") and value.endswith("]"):
                data[key] = [v.strip().strip("\"'") for v in value[1:-1].split(",") if v.strip()]
            else:
                data[key] = value.strip("\"'") if value else []
    return data, text[m.end():]


def yaml_unsafe(text):
    """Frontmatter lines whose plain value YAML would misread: a ': ' or ' #' inside, or a leading indicator."""
    m = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    bad = []
    for line in (m.group(1).split("\n") if m else []):
        kv = re.match(r"^[A-Za-z_-]+:\s+(.+)$", line)
        if not kv or kv.group(1)[0] in "\"'[":
            continue
        value = kv.group(1)
        if ": " in value or " #" in value or value[0] in "&*!|>%@`{":
            bad.append(line)
    return bad


def skill_dirs():
    return sorted({p.split("/")[2] for p in tracked() if re.match(r"^\.claude/skills/[^/]+/SKILL\.md$", p)})


def staleness_sources():
    return [p for p in tracked() if p == "CLAUDE.md" or p == ".claude/skill-catalogue.md"
            or re.match(r"^\.claude/(rules/[^/]+\.md|agents/[^/]+\.md|skills/[^/]+/SKILL\.md)$", p)]


def makefile_targets():
    return set(re.findall(r"^([A-Za-z0-9][A-Za-z0-9_.-]*)\s*:(?!=)", read("Makefile"), re.M))


def run_tests_suites():
    import ast
    for node in ast.walk(ast.parse(read("source/strafer_lab/run_tests.py"))):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "SUITES":
            return {k.value for k in node.value.keys} | {"all"}
    raise AssertionError("no SUITES in run_tests.py")


def entry_points():
    names = set()
    for rel in tracked():
        if rel.endswith("pyproject.toml"):
            section = re.search(r"^\[project\.scripts\]\n(.*?)(?=^\[|\Z)", read(rel), re.S | re.M)
            if section:
                names |= set(re.findall(r"^\s*\"?([A-Za-z0-9_.-]+)\"?\s*=", section.group(1), re.M))
    return names


OTHER_REPOS = {"Sim2RealLab-Tasks": "TASKS_CLONE", "Sim2RealLab-Artifacts": "ARTIFACTS_CLONE"}


def code_parts(text):
    """(kind, text, repo): each inline code span, and each fenced block with the repository it runs in
    (a first line '# in Sim2RealLab-Tasks' or '# in Sim2RealLab-Artifacts'; this one otherwise)."""
    out, chunks = [], re.split(r"(?m)^\s*```[^\n]*\n(.*?)^\s*```\s*$", text, flags=re.S)
    for k, chunk in enumerate(chunks):
        if k % 2:
            m = re.match(r"\s*#\s*in\s+(Sim2RealLab-\w+)", chunk)
            out.append(("block", chunk, m.group(1) if m else None))
        else:
            out += [("span", " ".join(s.split()), None) for s in re.findall(r"`([^`]+)`", chunk)]
    return out


class Staleness(object):
    """Every repository path, Make target, Kit suite, entry point, skill and persona the package names exists."""

    def __init__(self):
        self.paths = set(tracked())
        self.top = {p.split("/")[0] for p in self.paths}
        self.dirs = {"/".join(p.split("/")[:k]) for p in self.paths for k in range(1, p.count("/") + 1)}
        self.targets, self.suites, self.entry = makefile_targets(), run_tests_suites(), entry_points()
        self.skills = set(skill_dirs())
        self.personas = {os.path.basename(p)[:-3] for p in self.paths if re.match(r"^\.claude/agents/[^/]+\.md$", p)}

    def ignored(self, path):
        return subprocess.run(["git", "-C", ROOT, "check-ignore", "-q", "--no-index", path]).returncode == 0

    def repo_path(self, token):
        if any(c in token for c in "<>$") or "{owner}" in token or "://" in token:
            return True
        token = re.sub(r"(?::\d+(?:-\d+)?|#L\d+(?:-L?\d+)?)$", "", token).rstrip("/")
        if token.startswith("./"):
            token = token[2:]
        if token.split("/")[0] not in self.top or not token:
            return True
        if token in self.paths or token in self.dirs or self.ignored(token):
            return True
        return any(c in token for c in "*?{") and bool(matches(token, self.paths))

    def other_path(self, repo, path):
        clone = os.environ.get(OTHER_REPOS.get(repo, ""), "")
        if not clone or any(c in path for c in "<>$"):
            return True
        path = path.rstrip("/")
        return os.path.exists(os.path.join(clone, path)) or subprocess.run(
            ["git", "-C", clone, "cat-file", "-e", "refs/remotes/origin/main:" + path],
            stderr=subprocess.DEVNULL).returncode == 0

    def tokens(self, text):
        for tok in re.split(r"[\s=]+", text):
            tok = tok.strip("\"'(),;")
            if tok:
                yield tok

    def problems(self, rel):
        text, out = read(rel), []
        for kind, part, repo in code_parts(text):
            other = re.match(r"^(Sim2RealLab-\w+):\s+(\S+)", part) if kind == "span" else None
            if other:
                if not self.other_path(other.group(1), other.group(2)):
                    out.append("%s: %s: no such path" % (rel, part))
                continue
            for tok in self.tokens(part):
                if repo is not None:
                    looks_like_file = "/" in tok and re.search(r"(\.[A-Za-z0-9]+|/)$", tok)
                    if looks_like_file and not tok.startswith(("-", "/", "~", ".")) and not self.other_path(repo, tok):
                        out.append("%s: %s: %s: no such path" % (rel, repo, tok))
                elif not self.repo_path(tok):
                    out.append("%s: %s: no such path" % (rel, tok))
            if repo is not None:
                continue
            for m in re.finditer(r"(?:^|[\s;&|(])make\s+(?:(?:-\S+|[A-Z_][A-Z0-9_]*=\S*)\s+)*([a-z][a-z0-9_-]*)", part):
                if m.group(1) not in self.targets:
                    out.append("%s: make %s: no such Make target" % (rel, m.group(1)))
            for m in re.finditer(r"run_tests\.py\s+([a-z_]+)\b", part):
                if m.group(1) not in self.suites:
                    out.append("%s: run_tests.py %s: no such suite" % (rel, m.group(1)))
            for m in re.finditer(r"(?:^|\s)(strafer-[a-z][a-z-]*)(?=\s|$)", part):
                if m.group(1) not in self.entry:
                    out.append("%s: %s: no such entry point" % (rel, m.group(1)))
        for m in re.finditer(r"\bskills?\s+`([a-z0-9-]+)`|`/([a-z0-9]+-[a-z0-9-]+)(?:\s[^`]*)?`", text):
            name = m.group(1) or m.group(2)
            if name not in self.skills:
                out.append("%s: skill %s: no such skill" % (rel, name))
        for m in re.finditer(r"\bpersonas?\s+`([a-z0-9-]+)`", text):
            if m.group(1) not in self.personas:
                out.append("%s: persona %s: no such persona" % (rel, m.group(1)))
        return out


class TestSkills(unittest.TestCase):
    def setUp(self):
        self.dirs = skill_dirs()
        self.assertTrue(self.dirs)

    def test_size_and_frontmatter(self):
        for name in self.dirs:
            rel = ".claude/skills/%s/SKILL.md" % name
            text = read(rel)
            self.assertLessEqual(len(text.splitlines()), 500, rel)
            data, body = frontmatter(text)
            self.assertIsNotNone(data, rel)
            self.assertEqual(yaml_unsafe(text), [], rel)
            self.assertEqual(data.get("name"), name, rel)
            self.assertRegex(name, r"^[a-z0-9-]+$")
            self.assertTrue(data.get("description"), rel)
            self.assertLessEqual(len(data.get("description", "")) + len(data.get("when_to_use", "")), 1536, rel)
            self.assertRegex(body, r"\*\*Area:\*\* .+?\. \*\*Component:\*\* .+?\. \*\*Relevance trigger:\*\* ", rel)

    def test_only_merge_pr_is_kept_from_the_model(self):
        held = [n for n in self.dirs
                if frontmatter(read(".claude/skills/%s/SKILL.md" % n))[0].get("disable-model-invocation") == "true"]
        self.assertEqual(held, ["merge-pr"])


def rule_files():
    return sorted(p for p in tracked() if re.match(r"^\.claude/rules/[^/]+\.md$", p))


class TestRules(unittest.TestCase):
    def test_each_rule_is_scoped_and_every_glob_matches(self):
        paths = tracked()
        rules = rule_files()
        self.assertTrue(rules)
        for rel in rules:
            text = read(rel)
            data, _ = frontmatter(text)
            self.assertIsNotNone(data, rel)
            self.assertEqual(yaml_unsafe(text), [], rel)
            globs = data.get("paths")
            self.assertTrue(isinstance(globs, list) and globs, "%s: a rule without paths loads at every launch" % rel)
            for glob in globs:
                self.assertTrue(matches(glob, paths), "%s: %s matches no tracked file" % (rel, glob))
            self.assertLessEqual(len(text.splitlines()), 60, rel)


def agent_files():
    return sorted(p for p in tracked() if re.match(r"^\.claude/agents/[^/]+\.md$", p))


class TestPersonas(unittest.TestCase):
    def setUp(self):
        self.agents = {os.path.basename(p)[:-3]: frontmatter(read(p)) for p in agent_files()}
        self.assertTrue(self.agents)

    def test_frontmatter(self):
        skills = set(skill_dirs())
        for name, (data, _) in self.agents.items():
            rel = ".claude/agents/%s.md" % name
            self.assertIsNotNone(data, rel)
            self.assertEqual(yaml_unsafe(read(rel)), [], rel)
            self.assertEqual(data.get("name"), name, rel)
            self.assertTrue(data.get("description"), rel)
            self.assertTrue(data.get("tools"), rel)
            self.assertNotIn("memory", data, "%s: persona memory would write dated notes into the tree" % rel)
            for skill in data.get("skills") or []:
                self.assertIn(skill, skills, rel)
                held = frontmatter(read(".claude/skills/%s/SKILL.md" % skill))[0].get("disable-model-invocation")
                self.assertNotEqual(held, "true", "%s: a skill kept from the model cannot be preloaded" % rel)
            self.assertLessEqual(len(read(rel).splitlines()), 120, rel)

    def test_description_budget(self):
        lengths = {n: len(d.get("description", "")) for n, (d, _) in self.agents.items()}
        for name, length in lengths.items():
            self.assertLessEqual(length, 800, name)
        self.assertLessEqual(sum(lengths.values()), 8000)

    def test_host_bound_personas_check_host_and_hold_first(self):
        for name in ("kit-runner", "jetson-operator"):
            body = self.agents[name][1]
            first = re.split(r"(?m)^## ", body)[1]
            for needle in (".claude/topology.local.md", "hold", "ssh"):
                self.assertIn(needle, first, "%s: its first section lacks %r" % (name, needle))

    def test_reviewer_writes_nothing(self):
        tools = {t.strip() for t in self.agents["code-reviewer"][0]["tools"].split(",")}
        self.assertFalse(tools & {"Write", "Edit", "NotebookEdit"})


class TestStaleness(unittest.TestCase):
    def test_everything_the_package_names_exists(self):
        check = Staleness()
        problems = [p for rel in staleness_sources() for p in check.problems(rel)]
        self.assertEqual(problems, [])


def context_modules():
    return sorted(p for p in tracked() if re.match(r"^docs/context/[^/]+\.md$", p) and not p.endswith("/README.md"))


class TestModuleIndex(unittest.TestCase):
    def test_context_readme_lists_every_module(self):
        text = read("docs/context/README.md")
        section = re.search(r"^## Current modules\n(.*?)(?=^---|^## )", text, re.S | re.M)
        self.assertIsNotNone(section)
        missing = [m for m in context_modules() if "](%s)" % os.path.basename(m) not in section.group(1)]
        self.assertEqual(missing, [], "modules missing from docs/context/README.md's Current modules")


class TestSettings(unittest.TestCase):
    """The committed settings: attribution hidden, the plain denials, and the guard hook failing closed."""

    HOOK = 'python3 "${CLAUDE_PROJECT_DIR}/.claude/hooks/guard_bash.py" || exit 2'
    DENY = ("Bash(gh pr comment *)", "Bash(gh pr review *)", "Bash(gh issue comment *)")

    def setUp(self):
        self.settings = json.loads(read(".claude/settings.json"))

    def test_only_the_shared_keys(self):
        self.assertEqual(sorted(self.settings), ["$schema", "attribution", "hooks", "permissions"])
        self.assertEqual(sorted(self.settings["permissions"]), ["deny"], "allow rules are host-local")

    def test_attribution_hidden(self):
        self.assertEqual(self.settings["attribution"], {"commit": "", "pr": "", "sessionUrl": False})

    def test_comment_commands_denied(self):
        for rule in self.DENY:
            self.assertIn(rule, self.settings["permissions"]["deny"])

    def test_bash_hook_fails_closed(self):
        entries = [e for e in self.settings["hooks"]["PreToolUse"] if e.get("matcher") == "Bash"]
        self.assertEqual(len(entries), 1)
        self.assertEqual(len(entries[0]["hooks"]), 1)
        hook = entries[0]["hooks"][0]
        self.assertEqual(hook, {"type": "command", "command": self.HOOK, "timeout": 30, "onFailure": "block"})


class TestMakeTargets(unittest.TestCase):
    def test_both_umbrellas_run_the_package_tests(self):
        text = read("Makefile")
        for umbrella in ("test-sim", "test-jetson"):
            body = re.search(r"^%s:.*?(?=^\S)" % umbrella, text, re.S | re.M)
            self.assertIsNotNone(body, umbrella)
            self.assertIn("test-claude", body.group(), umbrella)

    def test_old_umbrella_name_is_an_alias(self):
        text = read("Makefile")
        alias = re.search(r"^test-dgx:.*?(?=^\S)", text, re.S | re.M)
        self.assertIsNotNone(alias)
        self.assertIn("$(MAKE) --no-print-directory test-sim", alias.group())


if __name__ == "__main__":
    unittest.main()
