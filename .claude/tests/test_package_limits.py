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
