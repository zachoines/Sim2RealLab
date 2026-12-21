#!/usr/bin/env python3
"""PreToolUse guard for the Bash tool: refuses the commands this project's standing rules forbid.

Claude Code passes the hook's JSON on stdin. Exit 0 lets the command run; exit 2 refuses it, and the
message on stderr reaches Claude as the reason. Guard 6 only warns: it exits 0 and prints an
``additionalContext`` for Claude, which arrives with the tool result, after the command has run.
Unreadable input, or any error in this script, exits 2: the hook fails closed. An input with no tool
name is read as a Bash call.

  1  attribution text in a commit message, a merge message or a pull-request title or body
  2  a raw pytest that collects source/strafer_lab/test_sim/ outside the boot watchdog with a JUnit XML flag
  3  a GitHub comment, review or reply, and a pull-request body edited through gh pr edit
  4  pkill -f and pgrep -f
  5  a rebase of a task/ branch, after any checkout or switch in the command, and a git pull that
     rebases one by its options, a -c setting or the config
  6  (warns) an rm whose arguments hold an unquoted wildcard outside the session's scratch folder

What it guards against. The guard catches the forms an agent writes by habit or by accident. It is one
layer of three, with the attribution settings and the deny rules in .claude/settings.json, and it is not
a sandbox: a command built on purpose to get past it can. Its principle: text it cannot read is refused,
with a route that names the cause. Its known gaps, the first three written only on purpose:
  - an abbreviated long option, which git and procps read as the whole name (git commit --mess or
    --trai, git pull --reb, pkill --ful): the guards match whole option names;
  - a command word given through a variable or a substitution (G=gh; $G pr comment, $(echo gh) pr
    comment): the guards dispatch on the command word as written;
  - eval and source: eval's text is walked, but a name it assigns keeps its earlier value for guard 1,
    and a sourced file is not read;
  - a -c setting that says false for one rebase key while the config sets the other: git -c
    pull.rebase=false pull rebases a branch whose branch.<b>.rebase is true, which
    branch.autoSetupRebase=always writes on each new tracking branch, but guard 5 takes the -c false as
    the answer.

Guard 1 reads message and body text only, never staged content. Out of its reach: cherry-pick and am,
which replay a commit's existing message. Standard library only; Python 3.8 or later. The only process
it starts is a local git call, run for a rebase, a pull, or a commit that reuses a message. That call
never runs a program or writes a file because of the command's text or the repository's config: no
pager, no signature check, no fsmonitor, no fetch of a missing object (GIT_NO_LAZY_FETCH, and for a git
that predates it no transport allowed at all, remote helpers included), and a value from the command only
after --end-of-options. A reused message named by a value that starts with - is refused as unreadable.
"""
import json
import os
import re
import subprocess
import sys

MAX_DEPTH = 3
GIT_TIMEOUT = 2
READ_LIMIT = 256 * 1024

# The attribution forms are assembled from pieces so that this file, and the commits that carry it,
# never hold them verbatim. A trailer key matches with no word boundary before it, since the guard scans
# escapes such as \n undecoded, and with = as well as :, which git --trailer accepts as its separator.
_CO = "co" + "-authored" + "-by"
_SESSION = "claude" + "-session"
_URL = "claude" + "." + "ai" + "/code/" + "session" + "_"
_ROBOT = "\U0001F916"
ATTRIBUTION = (
    ("a co-author trailer", re.compile(_CO + r"\s*[:=]", re.I)),
    ("a session trailer", re.compile(_SESSION + r"\s*[:=]", re.I)),
    ("a session URL", re.compile(re.escape(_URL), re.I)),
    ("a generated-with footer", re.compile(_ROBOT + r"\s*generated\s+with", re.I)),
    ("a generated-with footer", re.compile(r"generated\s+with\s+\[?\s*" + "claude", re.I)),
)

HOME_RULE_ATTRIBUTION = "docs/context/conventions.md (Commit messages), docs/context/branching-and-prs.md (Register rules)"
HOME_RULE_TEST_SIM = ".claude/rules/test-sim.md"
HOME_RULE_COMMENTS = "CLAUDE.md (Hard rules); skill pr-body"
HOME_RULE_KILL = "CLAUDE.md (Hard rules); skill kit-launch"
HOME_RULE_REBASE = "docs/context/branching-and-prs.md"
HOME_RULE_RM = "CLAUDE.md (Hard rules)"

SHELLS = {"bash", "sh", "zsh", "dash", "ksh"}
SKIP_LEADING = {"then", "do", "else", "elif", "if", "while", "until", "!", "{", "coproc"}
NOT_COMMANDS = {"for", "case", "select", "fi", "done", "esac", "}", "in", "[[", "]]"}
WRAPPER_VALUES = {
    "sudo": {"-u", "-g", "-C", "-D", "-h", "-p", "-r", "-t", "-U", "-T", "--user", "--group", "--chdir",
             "--host", "--prompt", "--role", "--type", "--other-user", "--close-from", "--command-timeout"},
    "doas": {"-u", "-C"},
    "env": {"-u", "-C", "--unset", "--chdir"},
    "nice": {"-n", "--adjustment"},
    "ionice": {"-c", "-n", "-p", "-P", "-u", "--class", "--classdata"},
    "nohup": set(), "setsid": set(), "exec": {"-a"}, "time": {"-f", "-o", "--format", "--output"},
    "command": set(), "stdbuf": {"-i", "-o", "-e", "--input", "--output", "--error"},
    "timeout": {"-s", "-k", "--signal", "--kill-after"},
    "xargs": {"-I", "-n", "-P", "-L", "-d", "-E", "-s", "-a", "--max-args", "--max-procs", "--max-lines",
              "--delimiter", "--eof", "--max-chars", "--arg-file"},
    "flock": {"-w", "-E", "--timeout", "--conflict-exit-code"},
    "systemd-run": {"-u", "--unit", "-p", "--property", "-E", "--setenv", "--description", "--slice", "-M",
                    "--machine", "-H", "--host", "--working-directory", "--uid", "--gid", "--nice",
                    "--on-active", "--on-boot", "--on-startup", "--on-unit-active", "--on-unit-inactive",
                    "--on-calendar", "--timer-property", "--path-property", "--socket-property",
                    "--service-type"},
    "kit_boot_watchdog.sh": {"--attempts", "--stall-window", "--boot-window", "--poll", "--log", "--label"},
}
ENV_RUNNERS = {"conda": {"-n", "--name", "-p", "--prefix", "--cwd"}, "mamba": {"-n", "--name", "-p", "--prefix"},
               "micromamba": {"-n", "--name", "-p", "--prefix"}, "uv": {"--with", "--python", "--project",
               "--directory", "--package", "--env-file", "--extra", "--group"}, "poetry": set(), "pipenv": set()}
SSH_VALUES = set("bcDEeFIiJLlmOoPpQRSWw")
TEXT_FILTERS = {"cat", "tac", "head", "tail", "tr", "cut", "sort", "uniq", "fold", "fmt", "sed", "awk", "grep"}


# --------------------------------------------------------------------------------------------------- lexer

class Word(object):
    """A shell word, as pieces (raw text, kind, payload). Kind None is literal text; "sub" a command
    substitution, whose payload is its tokens; "var" a plain $NAME or ${NAME}, whose payload is the name;
    "other" any other expansion, which the guard does not resolve."""
    __slots__ = ("pieces", "glob", "subs", "fd", "quoted")

    def __init__(self):
        self.pieces, self.glob, self.subs, self.fd, self.quoted = [], False, [], False, False

    def add(self, raw, kind=None, payload=None):
        self.pieces.append((raw, kind, payload))
        if kind == "sub":
            self.subs.append(payload)

    @property
    def value(self):
        return "".join(p[0] for p in self.pieces)


class Redir(object):
    """A redirection. word is the text bash expands for stdin: a here-string's word, or the body of a
    heredoc whose delimiter is unquoted; None for a quoted heredoc, whose body is plain text."""
    __slots__ = ("op", "target", "body", "subs", "expand", "word")

    def __init__(self, op, target=None, body=None, subs=None, expand=False, word=None):
        self.op, self.target, self.body, self.subs, self.expand = op, target, body, subs or [], expand
        self.word = word


class Lexer(object):
    """Splits shell text into words, operators and redirections. Heredoc bodies attach to their
    redirection; command substitutions are lexed recursively and kept as raw text in their word."""

    REDIR = re.compile(r"&>>|&>|<<<|<<-|<<|<>|<&|>>|>&|>\||<|>")
    HEREDOC_SPECIAL = re.compile(r"[\\$`]")
    OP = re.compile(r"&&|\|\||;;&?|;&|\|&|[;&|()]")

    def __init__(self, src):
        self.s, self.n, self.error = src, len(src), None

    def run(self, i=0, term=None):
        s, n, toks, pending = self.s, self.n, [], []
        while i < n:
            c = s[i]
            if c == "\n":
                toks.append(("op", "\n"))
                i += 1
                if pending:
                    i = self._bodies(i, pending)
                    pending = []
                continue
            if c in " \t\r":
                i += 1
                continue
            if c == "\\" and s.startswith("\\\n", i):
                i += 2
                continue
            if c == "#":
                j = s.find("\n", i)
                i = n if j < 0 else j
                continue
            if term == ")" and c == ")":
                return toks, i + 1
            if c in "<>" and s.startswith("(", i + 1):
                w = Word()
                sub, j = self.run(i + 2, ")")
                w.add(s[i:j], "other")
                w.subs.append(sub)
                toks.append(("w", w))
                i = j
                continue
            m = self.REDIR.match(s, i)
            if m:
                i = m.end()
                while i < n and s[i] in " \t":
                    i += 1
                target, i = self.word(i)
                if m.group() in ("<<", "<<-"):
                    r = Redir(m.group(), target.value, expand=not target.quoted)
                    pending.append((target.value, m.group() == "<<-", r))
                elif m.group() == "<<<":
                    r = Redir("<<<", None, target.value, target.subs, word=target)
                else:
                    r = Redir(m.group(), target.value, subs=target.subs)
                toks.append(("r", r))
                continue
            m = self.OP.match(s, i)
            if m:
                toks.append(("op", m.group()))
                i = m.end()
                continue
            w, i = self.word(i)
            if w.fd and i < n and s[i] in "<>":
                continue
            toks.append(("w", w))
        if term == ")":
            self.error = self.error or "unterminated $( or ("
        return toks, n

    def _bodies(self, i, pending):
        s, n = self.s, self.n
        for delim, strip, redir in pending:
            lines = []
            while i < n:
                j = s.find("\n", i)
                line = s[i:j if j >= 0 else n]
                i = j + 1 if j >= 0 else n
                if (line.lstrip("\t") if strip else line) == delim:
                    break
                lines.append(line)
            redir.body = "\n".join(lines)
            if redir.expand:
                redir.word = self._heredoc_word(redir.body)
                redir.subs = redir.word.subs
        return i

    def _heredoc_word(self, body):
        """The body of a heredoc whose delimiter is unquoted, as a Word: bash expands its variables, $(...)
        and backticks, and a backslash quotes only $, `, \\ and a newline."""
        sub, w, i, n = Lexer(body), Word(), 0, len(body)
        while i < n:
            m = self.HEREDOC_SPECIAL.search(body, i)
            j = m.start() if m else n
            if j > i:
                w.add(body[i:j])
            i = j
            if i >= n:
                break
            if body[i] == "\\" and i + 1 < n and body[i + 1] in "$`\\\n":
                if body[i + 1] != "\n":
                    w.add(body[i + 1])
                i += 2
            elif body[i] == "\\":
                w.add("\\")
                i += 1
            elif body[i] == "`":
                i = sub._backtick(i, w)
            elif body.startswith(("$'", '$"'), i):
                w.add("$")
                i += 1
            else:
                i = sub._dollar(i, w)
        self.error = self.error or sub.error
        return w

    def word(self, i):
        s, n, w, start, quoted, digits = self.s, self.n, Word(), i, False, True
        while i < n:
            c = s[i]
            if c in " \t\r\n;&|()<>":
                break
            digits = digits and c.isdigit()
            if c == "\\":
                if s.startswith("\\\n", i):
                    i += 2
                    continue
                w.add(s[i + 1:i + 2])
                i, quoted = i + 2, True
            elif c == "'":
                j = s.find("'", i + 1)
                if j < 0:
                    self.error = "unterminated quote"
                    j = n
                w.add(s[i + 1:j])
                i, quoted = j + 1, True
            elif c == '"':
                i, quoted = self._dquote(i + 1, w), True
            elif c == "$":
                i = self._dollar(i, w)
            elif c == "`":
                i = self._backtick(i, w)
            else:
                if c in "*?[":
                    w.glob = True
                w.add(c)
                i += 1
        w.fd = digits and not quoted and i > start
        w.quoted = quoted
        return w, i

    def _dquote(self, i, w):
        s, n = self.s, self.n
        while i < n:
            c = s[i]
            if c == '"':
                return i + 1
            if c == "\\" and i + 1 < n and s[i + 1] in '"\\$`\n':
                if s[i + 1] != "\n":
                    w.add(s[i + 1])
                i += 2
            elif c == "$":
                i = self._dollar(i, w)
            elif c == "`":
                i = self._backtick(i, w)
            else:
                w.add(c)
                i += 1
        self.error = "unterminated quote"
        return n

    def _dollar(self, i, w):
        s, n = self.s, self.n
        if s.startswith("$((", i):
            depth, j = 2, i + 3
            while j < n and depth:
                depth += {"(": 1, ")": -1}.get(s[j], 0)
                j += 1
            w.add(s[i:j], "other")
            return j
        if s.startswith("$(", i):
            sub, j = self.run(i + 2, ")")
            w.add(s[i:j], "sub", sub)
            return j
        if s.startswith("${", i):
            depth, j = 1, i + 2
            while j < n and depth:
                depth += {"{": 1, "}": -1}.get(s[j], 0)
                j += 1
            m = re.match(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}$", s[i:j])
            w.add(s[i:j], "var" if m else "other", m and m.group(1))
            return j
        if s.startswith("$'", i):
            j = i + 2
            while j < n and s[j] != "'":
                j += 2 if s[j] == "\\" else 1
            w.add(s[i + 2:min(j, n)])
            return j + 1
        m = re.compile(r"\$(?:[A-Za-z_][A-Za-z0-9_]*|[0-9@*#?$!-])").match(s, i)
        if m:
            name = m.group()[1:]
            w.add(m.group(), "other" if name[0] in "0123456789@*#?$!-" else "var", name)
            return m.end()
        w.add("$")
        return i + 1

    def _backtick(self, i, w):
        s, n, j = self.s, self.n, i + 1
        while j < n and s[j] != "`":
            j += 2 if s[j] == "\\" else 1
        if j >= n:
            self.error = "unterminated backtick"
        inner = s[i + 1:min(j, n)].replace("\\`", "`")
        sub = Lexer(inner)
        toks, _ = sub.run()
        self.error = self.error or sub.error
        w.add(s[i:min(j + 1, n)], "sub", toks)
        return j + 1


class Command(object):
    """A simple command. prev is the command piped into it, whose output is its stdin, or None; piped is
    set for every element of a pipeline of two or more, each of which bash runs in a subshell."""
    __slots__ = ("words", "redirs", "prev", "piped")

    def __init__(self):
        self.words, self.redirs, self.prev, self.piped = [], [], None, False


def units(tokens):
    """The simple commands of a token list in order, with "(" and ")" where a subshell opens and closes."""
    out, cur, last = [], Command(), None
    for kind, val in tokens + [("op", ";")]:
        if kind == "w":
            cur.words.append(val)
        elif kind == "r":
            cur.redirs.append(val)
        else:
            if cur.words or cur.redirs:
                cur.prev, cur.piped = last, last is not None or val in ("|", "|&")
                out.append(cur)
                last = cur if val in ("|", "|&") else None
            elif val not in ("|", "|&"):
                last = None
            if val in ("(", ")"):
                out.append(val)
            cur = Command()
    return out


def commands(tokens):
    return [u for u in units(tokens) if isinstance(u, Command)]


# --------------------------------------------------------------------------------------------------- state

CWD = object()


class State(object):
    """What the walk knows: the directory and the pushd stack (dirs); the variables assigned so far (env
    holds a value for paths only when it is known exactly, the hook's environment filling a name the
    command does not assign; texts holds every assigned name's (scan, exact) text for guard 1, as
    word_text gives them, never taken from the hook's environment, and (None, None) for a name assigned
    in a form the guard does not model); the files written so far (vfs); and the shared results.
    out["subs"] keeps each command substitution's tokens and the state it was walked in, by the id of its
    tokens (holding the tokens keeps that id from being reused); out["switches"] the branch switches so
    far, as (repository key, target); out["heredoc"] is set once an unquoted heredoc could not be read."""

    def __init__(self, cwd, scratch, depth=0, remote=False, env=None, texts=None, vfs=None, out=None, dirs=None):
        self.cwd, self.scratch, self.depth, self.remote = cwd, scratch, depth, remote
        self.dirs = dirs if dirs is not None else []
        self.env = env if env is not None else {}
        self.texts = texts if texts is not None else {}
        self.vfs = vfs if vfs is not None else {}
        self.out = out if out is not None else {"refuse": [], "warn": [], "error": None, "subs": {},
                                                "switches": [], "heredoc": False}

    def child(self, cwd=None, remote=None):
        return State(self.cwd if cwd is None else cwd, self.scratch, self.depth + 1,
                     self.remote if remote is None else remote, dict(self.env), dict(self.texts), self.vfs,
                     self.out, list(self.dirs))

    def scope(self):
        """What a subshell's changes must not carry out of it: the directory, its stack and the variables."""
        return self.cwd, list(self.dirs), dict(self.env), dict(self.texts)

    def restore(self, scope):
        self.cwd, self.dirs, self.env, self.texts = scope

    def refuse(self, guard, rule, what, route, home):
        msg = "guard %d (%s): %s. Use instead: %s. Rule: %s" % (guard, rule, what, route, home)
        if msg not in self.out["refuse"]:
            self.out["refuse"].append(msg)

    def expand(self, text):
        """The word with $NAME, ${NAME} and a leading ~ expanded, or None if a variable is unknown."""
        if text is None:
            return None
        unknown = []

        def sub(m):
            name = m.group(1) or m.group(2)
            if name in self.env:
                return self.env[name]
            if name in os.environ and name not in self.texts:
                return os.environ[name]
            unknown.append(name)
            return ""
        out = re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)", sub, text)
        if unknown or "$" in out or "`" in out:
            return None
        if out == "~" or out.startswith("~/"):
            out = os.path.expanduser("~") + out[1:]
        return out

    def path(self, text, base=CWD):
        """The absolute path of a word, relative to base (the working directory by default); None when the
        word, or a relative path's base, is unknown."""
        base = self.cwd if base is CWD else base
        p = self.expand(text)
        if p is None or self.remote:
            return None
        if not os.path.isabs(p):
            if base is None:
                return None
            p = os.path.join(base, p)
        return os.path.normpath(p)


def read_text(state, path):
    """A file's text for guard 1: the content written earlier in the same command, else the regular file on
    disk. None when it cannot be read: an unknown writer; a path that does not exist yet, which an earlier
    part of the command may create (cp, ln, a script); one that is not a regular file (/dev/stdin, a pipe, a
    process substitution); over READ_LIMIT; an error. A read that hangs ends at the hook's timeout, which
    blocks the command."""
    if path is None:
        return None
    if path in state.vfs:
        return state.vfs[path]
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "rb") as fh:
            data = fh.read(READ_LIMIT + 1)
    except OSError:
        return None
    return None if len(data) > READ_LIMIT else data.decode("utf-8", "replace")


# --------------------------------------------------------------------------------------------------- walking

def walk(tokens, state):
    """Each command in turn. A subshell, ( ... ) or an element of a pipeline, keeps its directory and
    variables to itself; the files it writes and the branches it switches stay."""
    opened = []
    for unit in units(tokens):
        if unit == "(":
            opened.append(state.scope())
        elif unit == ")":
            if opened:
                state.restore(opened.pop())
        elif unit.piped:
            scope = state.scope()
            analyze(unit, state)
            state.restore(scope)
        else:
            analyze(unit, state)


def parse_and_walk(text, state):
    if state.depth > MAX_DEPTH:
        state.out["error"] = "nested past depth %d" % MAX_DEPTH
        return
    lex = Lexer(text)
    toks, _ = lex.run()
    if lex.error:
        state.out["error"] = lex.error
    walk(toks, state)


def is_assign(value):
    return re.match(r"^[A-Za-z_][A-Za-z0-9_]*\+?=", value) is not None


# Builtins that assign the names among their arguments, in forms the guard does not model.
ASSIGNERS = {"read", "mapfile", "readarray", "declare", "typeset", "local", "readonly"}


def unresolve(name, state):
    """A name the command assigns in a form the guard does not model: unknown from here on."""
    if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", name):
        state.texts[name] = (None, None)
        state.env.pop(name, None)


def basename(value):
    return value.rstrip("/").rsplit("/", 1)[-1]


def strip_wrappers(argv, state, info, nested=True):
    """Drop leading wrappers (sudo, env, timeout, systemd-run, the boot watchdog, ...). A wrapper that
    runs a shell string (bash -c, eval, ssh, flock -c) has that string walked as its own command, unless
    nested is False, and returns []."""
    while argv:
        a0 = basename(argv[0])
        if is_assign(argv[0]):
            argv = argv[1:]
            continue
        if a0 in SHELLS:
            k = 1
            while k < len(argv) and argv[k].startswith(("-", "+")):
                a = argv[k]
                if a in ("-o", "+o", "-O", "+O"):
                    k += 2
                    continue
                if not a.startswith("--") and "c" in a[1:]:
                    if nested and k + 1 < len(argv):
                        parse_and_walk(argv[k + 1], state.child())
                    return []
                k += 1
            if k < len(argv) and basename(argv[k]) == "kit_boot_watchdog.sh":
                argv = argv[k:]
                continue
            info["shell"] = True
            return argv
        if a0 == "eval":
            if nested:
                parse_and_walk(" ".join(argv[1:]), state.child())
            return []
        if a0 == "ssh":
            i = 1
            while i < len(argv) and argv[i].startswith("-"):
                i += 2 if len(argv[i]) == 2 and argv[i][1] in SSH_VALUES else 1
            if i + 1 < len(argv):
                if nested:
                    parse_and_walk(" ".join(argv[i + 1:]), state.child(remote=True))
                return []
            info["ssh"] = True
            return argv
        if a0 in ENV_RUNNERS and len(argv) > 1 and argv[1] == "run":
            argv, values = argv[2:], ENV_RUNNERS[a0]
            while argv and argv[0].startswith("-"):
                argv = argv[2:] if argv[0] in values else argv[1:]
            continue
        if a0 not in WRAPPER_VALUES:
            return argv
        if a0 == "kit_boot_watchdog.sh":
            info["watchdog"] = True
        values, i = WRAPPER_VALUES[a0], 1
        if a0 == "command" and any(a in ("-v", "-V") for a in argv[1:3]):
            return []
        if a0 == "flock":
            for k, a in enumerate(argv):
                if a in ("-c", "--command") and k + 1 < len(argv):
                    if nested:
                        parse_and_walk(argv[k + 1], state.child())
                    return []
        while i < len(argv):
            a = argv[i]
            if a == "--":
                i += 1
                break
            if a0 == "env" and (a in ("-S", "--split-string") or a.startswith(("-S", "--split-string="))):
                split = a in ("-S", "--split-string")
                text = (argv[i + 1] if i + 1 < len(argv) else "") if split else a[2:] if a[1] == "S" else \
                    a.split("=", 1)[1]
                if nested:
                    parse_and_walk(" ".join([text] + argv[i + (2 if split else 1):]), state.child())
                return []
            if a0 == "env" and is_assign(a):
                i += 1
            elif a.startswith("-") and a != "-":
                i += 2 if a in values else 1
            else:
                break
        if a0 in ("timeout", "flock") and i < len(argv):
            i += 1
        argv = argv[i:]
    return argv


def stdin_text(cmd, state):
    """What the command reads on stdin, where the guard can see it; None when it cannot. A here-string
    and a heredoc whose delimiter is unquoted are read as bash expands them, and are unreadable when any
    expansion in them is. A Bash-tool command has no terminal on stdin, so stdin with no redirection and no
    pipeline predecessor comes from a subshell, a group's redirection or a caller, and is unreadable."""
    for r in reversed(cmd.redirs):
        if r.op in ("<<", "<<-", "<<<"):
            if r.word is None:
                return r.body or ""
            text = word_text(r.word, state)[1]
            if text is None and r.op != "<<<":
                state.out["heredoc"] = True
            return text
        if r.op == "<":
            return read_text(state, state.path(r.target))
    if cmd.prev is not None:
        return producer_text(cmd.prev, state)
    return None


def producer_text(cmd, state):
    """The text a command writes, where it follows from its arguments, files or stdin; else None. echo's
    and printf's arguments are read as bash expands them, and are unreadable when any expansion is."""
    values = [w.value for w in cmd.words]
    argv = strip_wrappers(values, state, {}, nested=False)
    if not argv:
        return None
    a0 = basename(argv[0])
    if a0 in ("echo", "printf"):
        texts = [word_text(w, state)[1] for w in cmd.words[len(values) - len(argv) + 1:]]
        return None if None in texts else " ".join(texts)
    if a0 == "tee":
        return stdin_text(cmd, state)
    if a0 in TEXT_FILTERS:
        # cat's and tac's arguments are all files, - being stdin; the other filters' may be patterns or
        # values, so their text is the files that read, else stdin.
        files = [a for a in argv[1:] if a == "-" or not a.startswith("-")]
        texts = [stdin_text(cmd, state) if a == "-" else read_text(state, state.path(a)) for a in files]
        if a0 in ("cat", "tac") and files:
            return None if None in texts else "\n".join(texts)
        found = [t for t in texts if t]
        if found:
            return "\n".join(found)
        return stdin_text(cmd, state)
    return None


def sub_output(toks, state):
    """What a command substitution prints, where its last command's output follows from its arguments,
    files or stdin, or it is bash's $(< file); else None."""
    walked, cmds = state.out["subs"].get(id(toks)), commands(toks)
    if walked is None or walked[0] is not toks or not cmds:
        return None
    child = walked[1]
    last = cmds[-1]
    if not last.words and [r.op for r in last.redirs] == ["<"]:
        text = read_text(child, child.path(last.redirs[0].target))
    else:
        text = producer_text(last, child)
    return None if text is None else text.rstrip("\n")


def word_text(word, state, skip=0, environ=False):
    """(scan, exact) of a word from its skip-th character on, with the substitutions and variables the
    guard can follow resolved. scan keeps an unresolved piece's raw text, and is None when the word holds
    nothing but unresolved pieces; exact is None when any piece is unresolved. A variable the command has
    not assigned is unresolved, unless environ, for a path, where the hook's environment fills it."""
    scan, exact, known, unresolved = [], [], False, False
    for raw, kind, payload in word.pieces:
        if skip and kind is None:
            raw, skip = raw[skip:], max(0, skip - len(raw))
            if not raw:
                continue
        skip = 0
        if kind is None:
            text, value = raw, raw
        elif kind == "sub":
            text = value = sub_output(payload, state)
        elif kind == "var" and payload in state.texts:
            text, value = state.texts[payload]
            if environ:
                value = state.env.get(payload)
        elif kind == "var" and environ:
            text = value = os.environ.get(payload)
        else:
            text = value = None
        if text is None:
            unresolved = True
            scan.append(raw)
        else:
            known = known or kind is not None or bool(raw.strip())
            scan.append(text)
        if exact is not None:
            exact = None if value is None else exact + [value]
    return ("".join(scan) if known or not unresolved else None), (None if exact is None else "".join(exact))


def assign(word, state):
    """NAME=value: its text for guard 1, and its value for paths when it is known exactly. NAME+=value is
    not modelled."""
    name, op = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)(\+?=)", word.value).groups()
    if op == "+=":
        unresolve(name, state)
        return
    state.texts[name] = word_text(word, state, len(name) + 1)
    path = word_text(word, state, len(name) + 1, environ=True)[1]
    if path is None:
        state.env.pop(name, None)
    else:
        state.env[name] = os.path.expanduser("~") + path[1:] if path == "~" or path.startswith("~/") else path


def kept_text(state, path):
    """The text an append to path keeps: what the command wrote there earlier, else the file on disk (None
    when it cannot be read), else "" for a file that does not exist yet."""
    return read_text(state, path) if path in state.vfs or os.path.lexists(path) else ""


def record_writes(cmd, state, argv):
    for r in cmd.redirs:
        if r.op in (">", ">>", ">|", "&>", "&>>"):
            p = state.path(r.target)
            if p is not None:
                text = producer_text(cmd, state)
                old = kept_text(state, p) if r.op.endswith(">>") else ""
                state.vfs[p] = None if text is None or old is None else old + text
    if argv and basename(argv[0]) == "tee":
        text = stdin_text(cmd, state)
        append = any(a == "--append" or re.match(r"^-[^-]*a", a) for a in argv[1:])
        for a in argv[1:]:
            p = state.path(a) if not a.startswith("-") else None
            if p is not None:
                old = kept_text(state, p) if append else ""
                state.vfs[p] = None if text is None or old is None else old + text
    if argv and basename(argv[0]) in ("cp", "mv", "ln", "install"):
        record_copies(argv, state)


COPY_VALUES = {"-t", "--target-directory", "-S", "--suffix", "-m", "--mode", "-o", "--owner", "-g", "--group"}


def record_copies(argv, state):
    """cp, mv, ln and install write files the guard does not model: each destination is unreadable, and so
    is the file of each source's name in the target folder."""
    ops, target, i = [], None, 1
    while i < len(argv):
        a = argv[i]
        if a == "--":
            ops += argv[i + 1:]
            break
        if a.startswith("--target-directory="):
            target = a.split("=", 1)[1]
        elif a in COPY_VALUES:
            if a in ("-t", "--target-directory") and i + 1 < len(argv):
                target = argv[i + 1]
            i += 2
            continue
        elif not a.startswith("-"):
            ops.append(a)
        i += 1
    if target is None and ops:
        target, ops = ops[-1], ops[:-1]
    for dest in ([target] + [os.path.join(target, basename(o)) for o in ops]) if target else []:
        p = state.path(dest)
        if p is not None:
            state.vfs[p] = None


def analyze(cmd, state):
    for sub in [s for w in cmd.words for s in w.subs] + [s for r in cmd.redirs for s in r.subs]:
        child = state.child()
        if child.depth > MAX_DEPTH:
            state.out["error"] = "nested past depth %d" % MAX_DEPTH
        else:
            walk(sub, child)
            state.out["subs"][id(sub)] = (sub, child)
    words = list(cmd.words)
    while words:
        v = words[0].value
        if v == "function" or (v == "coproc" and len(words) > 2 and words[2].value == "{"):
            words = words[2:]
        elif v == "time":
            words = words[1:]
            while words and words[0].value in ("-p", "--"):
                words = words[1:]
        elif v in SKIP_LEADING:
            words = words[1:]
        else:
            break
    if len(words) > 1 and words[0].value in ("for", "select"):
        unresolve(words[1].value, state)
    if not words or words[0].value in NOT_COMMANDS:
        # A group's, a subshell's or a loop's redirection writes text the guard does not follow.
        record_writes(cmd, state, [])
        return
    values = [w.value for w in words]
    if all(is_assign(v) for v in values):
        for w in words:
            assign(w, state)
        return
    if values[0] == "export":
        for w in words[1:]:
            if is_assign(w.value):
                assign(w, state)
        return
    info = {}
    argv = strip_wrappers(values, state, info)
    argw = words[len(values) - len(argv):]
    if info.get("shell") or info.get("ssh"):
        for r in cmd.redirs:
            if r.op in ("<<", "<<-", "<<<") and r.body:
                parse_and_walk(r.body, state.child(remote=True if info.get("ssh") else None))
    a0 = basename(argv[0]) if argv else None
    if a0 in ASSIGNERS:
        for a in argv[1:]:
            unresolve(re.sub(r"\+?=.*", "", a, flags=re.S), state)
    elif a0 == "printf" and len(argv) > 1 and argv[1].startswith("-v"):
        unresolve(argv[1][2:] or (argv[2] if len(argv) > 2 else ""), state)
    if a0 == "cd":
        target = argv[1] if len(argv) > 1 else "~"
        state.cwd = None if target == "-" else state.path(target)
        return
    if a0 == "pushd":
        if len(argv) == 2 and not re.match(r"^[+-]", argv[1]):
            state.dirs.append(state.cwd)
            state.cwd = state.path(argv[1])
        elif len(argv) == 1 and state.dirs:
            state.cwd, state.dirs[-1] = state.dirs[-1], state.cwd
        else:
            state.cwd, state.dirs = None, []
        return
    if a0 == "popd":
        state.cwd = state.dirs.pop() if len(argv) == 1 and state.dirs else None
        return
    if a0 == "git":
        guard_git(argv, argw, cmd, state)
    elif a0 == "gh":
        guard_gh(argv, argw, cmd, state)
    elif a0 in ("pkill", "pgrep"):
        guard_kill(argv, state)
    elif a0 == "rm":
        guard_rm(argv, [w.glob for w in argw], state)
    if argv:
        guard_pytest(argv, state, info)
    record_writes(cmd, state, argv)


# --------------------------------------------------------------------------------------------------- guard 1

def attribution_in(text):
    for name, rx in ATTRIBUTION:
        if text and rx.search(text):
            return name
    return None


ROUTE_STDIN = "write the text to a file in one command and pass that file in the next"
ROUTE_WORD = ("give the text in the command or a heredoc, or write it to a file in one command and pass that "
              "file in the next")
ROUTE_REMOTE = "run the command in a session on that host"
ROUTE_HEREDOC = "quote the heredoc's delimiter (<<'EOF') so bash keeps $ and backticks as text"
ROUTE_FILE = "write the file in one command and pass it in the next"


def check_texts(texts, what, state):
    """texts: (label, text, route) triples; a None text could not be read, and its route says what to do,
    led by the heredoc route once an unquoted heredoc in the command could not be read."""
    for label, text, route in texts:
        if text is None:
            if state.out["heredoc"]:
                route = ROUTE_HEREDOC + "; or " + route
            state.refuse(1, "attribution", "%s reads %s, which the guard cannot read" % (what, label), route,
                         HOME_RULE_ATTRIBUTION)
            continue
        found = attribution_in(text)
        if found:
            state.refuse(1, "attribution", "%s carries %s in %s" % (what, found, label),
                         "the same text without it (Claude Code's own trailer and footer are hidden by "
                         ".claude/settings.json's attribution keys)", HOME_RULE_ATTRIBUTION)


def file_or_stdin(arg, cmd, state, base=CWD):
    """A message or body file the command names, read relative to base (git's -C folder for git)."""
    if arg == "-":
        return "stdin", stdin_text(cmd, state), ROUTE_STDIN
    text = read_text(state, state.path(arg, base))
    return arg, text, None if text is not None else path_route(arg, state, base)


def path_route(arg, state, base=CWD):
    """The route for a file the command names that the guard cannot read, by its cause."""
    if state.remote:
        return ROUTE_REMOTE
    if arg.startswith(("<(", ">(")):
        return ROUTE_FILE
    if state.expand(arg) is None:
        return "name the file by its path, not through a variable the guard cannot resolve"
    p = state.path(arg, base)
    if p is None:
        return "pass an absolute path: the working directory here is not known"
    if p in state.vfs or not os.path.exists(p):
        return ROUTE_FILE
    if not os.path.isfile(p):
        return "name a regular file, or - for stdin"
    try:
        if os.stat(p).st_size > READ_LIMIT:
            return "keep the text to at most 256 KiB"
    except OSError:
        pass
    return "pass a file the guard can read"


def short_values(argv, start, value_opts, long_values):
    """(option, value, index, skip) of a git-style argument list, short clusters (-am msg) included: the
    value is argv[index][skip:]."""
    out, i = [], start
    while i < len(argv):
        a = argv[i]
        if a == "--":
            break
        if a.startswith("--"):
            name, eq, val = a.partition("=")
            if name in long_values:
                if eq:
                    out.append((name, val, i, len(name) + 1))
                elif i + 1 < len(argv):
                    out.append((name, argv[i + 1], i + 1, 0))
                    i += 1
            else:
                out.append((name, None, i, 0))
        elif a.startswith("-") and len(a) > 1:
            for k, ch in enumerate(a[1:], 1):
                if ch in value_opts:
                    if k + 1 < len(a):
                        out.append(("-" + ch, a[k + 1:], i, k + 1))
                    elif i + 1 < len(argv):
                        out.append(("-" + ch, argv[i + 1], i + 1, 0))
                        i += 1
                    break
                out.append(("-" + ch, None, i, 0))
        i += 1
    return out


def git_dir_and_sub(argv, state):
    """The directory git runs in (after -C), its extra global options, and the subcommand's index."""
    base, extra, i = state.cwd, [], 1
    while i < len(argv):
        a = argv[i]
        if a == "-C" and i + 1 < len(argv):
            base = state.path(argv[i + 1], base)
            i += 2
        elif a in ("-c", "--git-dir", "--work-tree", "--namespace", "--config-env") and i + 1 < len(argv):
            if a in ("--git-dir", "--work-tree"):
                extra += [a + "=" + (state.path(argv[i + 1], base) or argv[i + 1])]
            i += 2
        elif a.startswith("--git-dir=") or a.startswith("--work-tree="):
            k, _, v = a.partition("=")
            extra.append(k + "=" + (state.path(v, base) or v))
            i += 1
        elif a.startswith("-"):
            i += 1
        else:
            return base, extra, i
    return base, extra, None


# Settings that would let a repository's config run a program or a pager from the guard's own git calls.
# A missing object in a partial clone is fetched from its promisor remote, and that fetch runs the transport
# the config names (core.sshCommand, remote.<name>.uploadpack, a remote helper). GIT_NO_LAZY_FETCH stops the
# fetch. For a git that predates it, an empty GIT_ALLOW_PROTOCOL allows no transport at all: it overrides
# every protocol.<name>.allow, the repository's own included, and covers remote helpers on PATH. The
# command-line refusal of each transport git ships stays as a further layer.
GIT_SAFE = ["--no-pager", "-c", "log.showSignature=false", "-c", "core.fsmonitor=false",
            "-c", "protocol.allow=never"] + [
    a for name in ("file", "git", "ssh", "http", "https", "ext", "fd", "ftp", "ftps")
    for a in ("-c", "protocol.%s.allow=never" % name)]
GIT_ENV = {"GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": ""}


def run_git(base, extra, args):
    """(returncode, stdout) of a local git call; (None, "") on a timeout or a failure to start. A value
    taken from the command goes after --end-of-options in args, so it is never read as an option."""
    if base is None:
        return None, ""
    try:
        p = subprocess.run(["git"] + GIT_SAFE + ["-C", base] + extra + args, stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL, timeout=GIT_TIMEOUT, env=dict(os.environ, **GIT_ENV))
        return p.returncode, p.stdout.decode("utf-8", "replace")
    except (OSError, subprocess.SubprocessError):
        return None, ""


def guard_git(argv, words, cmd, state):
    base, extra, si = git_dir_and_sub(argv, state)
    if si is None:
        return
    sub = argv[si]
    if sub == "commit":
        opts = short_values(argv, si + 1, "mFcCt", {"--message", "--file", "--trailer", "--reuse-message",
                                                     "--reedit-message", "--template", "--author",
                                                     "--date", "--fixup", "--squash", "--cleanup"})
        texts = []
        for name, val, k, skip in opts:
            if val is None:
                continue
            if name in ("-m", "--message"):
                texts.append(("its message", word_text(words[k], state, skip)[0], ROUTE_WORD))
            elif name in ("-F", "--file"):
                texts.append(file_or_stdin(val, cmd, state, base))
            elif name == "--trailer":
                texts.append(("a --trailer", word_text(words[k], state, skip)[0], ROUTE_WORD))
            elif name in ("-c", "-C", "--reuse-message", "--reedit-message"):
                rc, out, route = None, "", "name a commit that git log can read in this repository"
                if val.startswith("-"):
                    route = "name the commit by a hash or a ref that does not start with -"
                elif state.remote:
                    route = ROUTE_REMOTE
                else:
                    rc, out = run_git(base, extra, ["log", "-1", "--format=%B", "--end-of-options", val, "--"])
                texts.append(("the message of %s" % val, out if rc == 0 else None, route))
        check_texts(texts, "git commit", state)
    elif sub == "merge":
        opts = short_values(argv, si + 1, "mFsX", {"--message", "--file", "--strategy", "--strategy-option"})
        texts = [("its message", word_text(words[k], state, skip)[0], ROUTE_WORD) if n in ("-m", "--message")
                 else file_or_stdin(v, cmd, state, base)
                 for n, v, k, skip in opts if v is not None and n in ("-m", "--message", "-F", "--file")]
        check_texts(texts, "git merge", state)
    elif sub in ("checkout", "switch") and not state.remote:
        target = switch_target(sub, argv[si + 1:], base)
        if target:
            state.out["switches"].append(((base, tuple(extra)), target))
    elif sub == "rebase":
        guard_rebase(argv, si, base, extra, state)
    elif sub == "pull":
        rebase = pull_rebases(argv, si)
        if rebase is not False:
            guard_rebase(argv, si, base, extra, state, by_config=rebase is None)


REBASE_KEY = re.compile(r"^(?:pull|branch\..*)\.rebase$", re.I | re.S)
FALSE_VALUES = ("false", "no", "off", "0", "")


def pull_rebases(argv, si):
    """True when git pull rebases by its options or a -c setting, False when they say it merges, None when
    neither says and the config decides. A -c setting of any branch's rebase counts, and so does
    --config-env's, whose value the guard does not see."""
    rebase, i = None, 1
    while i < si:
        a = argv[i]
        joined = a.startswith("--config-env=")
        if a in ("-c", "--config-env") or joined:
            setting = a.split("=", 1)[1] if joined else argv[i + 1] if i + 1 < si else ""
            key, eq, value = setting.partition("=")
            if REBASE_KEY.match(key):
                on = a != "-c" or not eq or value.lower() not in FALSE_VALUES
                rebase = bool(rebase) or on
            i += 1 if joined else 2
            continue
        i += 1
    for a in argv[si + 1:]:
        if a in ("-r", "--rebase") or (a.startswith("--rebase=") and a != "--rebase=false"):
            rebase = True
        elif a in ("--no-rebase", "--rebase=false"):
            rebase = False
    return rebase


def config_rebases(base, extra, branch):
    """Whether git pull on branch rebases by the config git reads there (branch.<branch>.rebase, then
    pull.rebase): True, False, or None when git does not answer."""
    for key in ("branch.%s.rebase" % branch, "pull.rebase"):
        rc, out = run_git(base, extra, ["config", "--get", "--end-of-options", key])
        if rc == 0:
            return out.strip().lower() not in FALSE_VALUES
        if rc != 1:
            return None
    return False


# --------------------------------------------------------------------------------------------------- guard 5

CURRENT = object()


def switch_target(sub, args, base):
    """The branches HEAD may be on after git checkout or switch: a name, "" for a detached HEAD, CURRENT
    when it may stay where it is, None when the guard cannot tell; () when HEAD does not move."""
    pos, track, i = [], False, 0
    while i < len(args):
        a = args[i]
        if a == "--":
            if args[i + 1:]:
                return ()
            break
        if a in ("-b", "-B", "-c", "-C", "--create", "--force-create", "--orphan"):
            return (args[i + 1],) if i + 1 < len(args) else (None,)
        if a.startswith(("--create=", "--force-create=", "--orphan=")) or re.match(r"^-[bBcC].", a):
            return (a.split("=", 1)[1] if a.startswith("--") else a[2:],)
        if a in ("--detach", "-d"):
            return ("",)
        if a in ("-p", "--patch") or a.startswith("--pathspec-from-file"):
            return ()
        if a in ("-t", "--track") or a.startswith("--track="):
            track = True
        elif not a.startswith("-") or a == "-":
            pos.append(a)
        i += 1
    if not pos or (sub == "checkout" and len(pos) > 1):
        return ()
    name = pos[0]
    if name == "-" or name.startswith("@{"):
        return (None,)
    out = (name, name.split("/", 1)[1]) if track and "/" in name else (name,)
    if sub == "checkout" and "--" not in args and base is not None and os.path.exists(os.path.join(base, name)):
        out += (CURRENT,)
    return out


def current_branch(base, extra, state):
    """The checked-out branch, or the branch a rebase in progress works on; "" for a detached HEAD; None
    when git does not answer."""
    rc, out = run_git(base, extra, ["symbolic-ref", "--short", "-q", "HEAD"])
    if rc == 0:
        return out.strip()
    if rc != 1:
        return None
    for name in ("rebase-merge/head-name", "rebase-apply/head-name"):
        prc, ppath = run_git(base, extra, ["rev-parse", "--git-path", name])
        head = read_text(state, state.path(ppath.strip(), base)) if prc == 0 and ppath.strip() else ""
        if head:
            return head.strip()
    return ""


def guard_rebase(argv, si, base, extra, state, by_config=False):
    """Refuses a rebase of a task/ branch, and one whose branch the guard cannot tell. by_config is a git
    pull whose options and -c settings say nothing, which rebases only when the config says so: it is
    refused on a task/ branch the guard can name whose config it reads as a rebase, or cannot read."""
    args = argv[si + 1:]
    if argv[si] == "rebase" and any(a in ("--abort", "--quit") for a in args):
        return
    branches = None
    if argv[si] == "rebase":
        pos, i = [], 0
        while i < len(args):
            a = args[i]
            if a in ("--onto", "-s", "--strategy", "-X", "--strategy-option", "-x", "--exec"):
                i += 2
                continue
            if not a.startswith("-"):
                pos.append(a)
            i += 1
        if len(pos) >= 2:
            branches = (pos[1],)
    route = ("take main by merge (git merge origin/main), or re-branch off main; a rebase rewrites a branch "
             "others may hold")
    if branches is None:
        if state.remote and by_config:
            return
        if state.remote:
            state.refuse(5, "rebase", "git %s on another host, whose branch the guard cannot read" % argv[si],
                         route + "; run it in a session on that host", HOME_RULE_REBASE)
            return
        branches, switches = (CURRENT,), state.out["switches"]
        if switches:
            if any(key != (base, tuple(extra)) for key, _ in switches):
                if by_config:
                    return
                state.refuse(5, "rebase", "git %s after a branch switch in another directory earlier in the "
                             "command" % argv[si], route + "; or run the switch and the %s as separate commands"
                             % argv[si], HOME_RULE_REBASE)
                return
            branches = switches[-1][1]
    for branch in branches:
        if branch is None and by_config:
            continue
        if branch is None:
            state.refuse(5, "rebase", "git %s after a git checkout or switch whose branch the guard cannot "
                         "tell" % argv[si], route + "; or name the branch in the switch", HOME_RULE_REBASE)
            return
        if branch is CURRENT:
            branch = current_branch(base, extra, state)
            if branch is None and by_config:
                continue
            if branch is None:
                state.refuse(5, "rebase", "git %s where the guard cannot read the branch" % argv[si],
                             route + "; or run it where git -C <dir> symbolic-ref HEAD answers", HOME_RULE_REBASE)
                return
        if branch.startswith("refs/heads/"):
            branch = branch[len("refs/heads/"):]
        if branch.startswith("task/") and by_config:
            verdict = config_rebases(base, extra, branch)
            if verdict is not False:
                why = ("whose config sets it to rebase (branch.%s.rebase or pull.rebase)" % branch if verdict
                       else "whose rebase config the guard cannot read")
                state.refuse(5, "rebase", "git pull on %s, %s" % (branch, why), route + "; or pass --no-rebase",
                             HOME_RULE_REBASE)
                return
        elif branch.startswith("task/"):
            state.refuse(5, "rebase", "git %s on %s" % (argv[si], branch), route, HOME_RULE_REBASE)
            return


# --------------------------------------------------------------------------------------------------- guard 3

def gh_positionals(argv):
    pos, i = [], 1
    while i < len(argv) and len(pos) < 2:
        a = argv[i]
        if a in ("-R", "--repo", "--hostname"):
            i += 2
            continue
        if not a.startswith("-"):
            pos.append(a)
        i += 1
    return pos, i


def guard_gh(argv, words, cmd, state):
    pos, after = gh_positionals(argv)
    if not pos:
        return
    offset = after if len(pos) == 2 else 2
    args, argw = argv[offset:], words[offset:]
    group, verb = pos[0], (pos[1] if len(pos) > 1 else None)
    route_comment = ("answer review threads in the PR body (skill pr-body) and leave GitHub comments, replies "
                     "and reviews to the maintainer; read threads with gh pr view <n> --comments or a GET")
    if (group, verb) in (("pr", "comment"), ("pr", "review"), ("issue", "comment")):
        state.refuse(3, "github-comments", "gh %s %s posts as the maintainer" % (group, verb), route_comment,
                     HOME_RULE_COMMENTS)
    elif group in ("pr", "issue") and verb in ("close", "reopen") and any(
            a in ("-c", "--comment") or a.startswith("--comment=") for a in args):
        state.refuse(3, "github-comments", "gh %s %s --comment posts a comment as the maintainer" % (group, verb),
                     "gh %s %s <n> without --comment" % (group, verb), HOME_RULE_COMMENTS)
    elif group == "pr" and verb == "edit" and any(
            a in ("-b", "--body", "-F", "--body-file") or a.startswith(("--body=", "--body-file=")) for a in args):
        state.refuse(3, "github-comments", "gh pr edit with a body does not change the body here",
                     "gh api -X PATCH repos/{owner}/{repo}/pulls/<n> -F body=@<file>, then read it back with "
                     "gh pr view <n> --json body", HOME_RULE_COMMENTS)
    elif group == "pr" and verb in ("create", "merge"):
        values = short_values(args, 0, "btF", {"--body", "--title", "--subject", "--body-file"})
        texts = []
        for name, val, k, skip in values:
            if val is None:
                continue
            if name in ("-F", "--body-file"):
                texts.append(file_or_stdin(val, cmd, state))
            elif name in ("-b", "--body", "-t", "--title", "--subject"):
                texts.append((name.lstrip("-"), word_text(argw[k], state, skip)[0], ROUTE_WORD))
        check_texts(texts, "gh pr %s" % verb, state)
    elif group == "api":
        k = argv.index("api") + 1
        guard_gh_api(argv[k:], words[k:], cmd, state)


# gh api fields whose whole text must be readable: a pull request's or issue's body and title, and a
# GraphQL document. Other fields are scanned for what the guard can read of them.
TEXT_FIELDS = {"body", "title", "query"}


def guard_gh_api(args, words, cmd, state):
    method, fields, inputs, endpoint, i = None, [], [], None, 0
    while i < len(args):
        a = args[i]
        nxt = args[i + 1] if i + 1 < len(args) else None
        if a in ("-X", "--method"):
            method, i = (nxt or "").upper(), i + 2
            continue
        if a.startswith("--method="):
            method = a.split("=", 1)[1].upper()
        elif a.startswith("-X") and len(a) > 2:
            method = a[2:].upper()
        elif a in ("-f", "--raw-field", "-F", "--field"):
            if nxt is not None:
                fields.append((a in ("-F", "--field"), nxt, i + 1, 0))
            i += 2
            continue
        elif a.startswith(("--raw-field=", "--field=")):
            fields.append((a.startswith("--field="), a.split("=", 1)[1], i, a.index("=") + 1))
        elif a.startswith(("-f", "-F")) and len(a) > 2:
            fields.append((a.startswith("-F"), a[2:], i, 2))
        elif a == "--input":
            if nxt is not None:
                inputs.append(nxt)
            i += 2
            continue
        elif a in ("-H", "--header", "-q", "--jq", "-t", "--template", "--hostname", "--cache", "-p", "--preview"):
            i += 2
            continue
        elif not a.startswith("-") and endpoint is None:
            endpoint = a
        i += 1
    if method is None:
        method = "POST" if fields or inputs else "GET"
    if method == "GET" or endpoint is None:
        return
    texts = []
    for typed, f, k, skip in fields:
        key, _, val = f.partition("=")
        if typed and val.startswith("@"):
            texts.append(file_or_stdin(val[1:], cmd, state))
        else:
            text = word_text(words[k], state, skip + len(key) + 1)[0]
            texts.append((key, val if text is None and key not in TEXT_FIELDS else text, ROUTE_WORD))
    texts += [file_or_stdin(f, cmd, state) for f in inputs]
    segments = endpoint.split("?", 1)[0].strip("/").split("/")
    route = ("answer review threads in the PR body (skill pr-body); a GET reads them: gh api --method GET "
             "<endpoint>")
    if endpoint.strip("/") == "graphql":
        doc = "\n".join(t for _, t, _ in texts if t)
        if any(t is None for _, t, _ in texts):
            state.refuse(3, "github-comments", "gh api graphql with a document the guard cannot read",
                         "pass the query with -f query='...' or from a file", HOME_RULE_COMMENTS)
        elif re.search(r"\bmutation\b", doc) and re.search(
                r"\b(?:add|update|submit|delete|minimize)\w*(?:Comment|Review)\w*", doc):
            state.refuse(3, "github-comments", "a GraphQL mutation that writes a comment or review",
                         route, HOME_RULE_COMMENTS)
    elif {"comments", "reviews", "replies"} & set(segments):
        state.refuse(3, "github-comments", "gh api %s %s writes a comment, review or reply as the maintainer"
                     % (method, endpoint), route, HOME_RULE_COMMENTS)
    check_texts(texts, "gh api %s %s" % (method, endpoint), state)


# --------------------------------------------------------------------------------------------------- guard 2

PYTEST_VALUES = {"-k", "-m", "-p", "-o", "-c", "-W", "-n", "-r", "--rootdir", "--junit-xml", "--junitxml",
                 "--log-file", "--basetemp", "--deselect", "--ignore", "--ignore-glob", "--confcutdir", "--tb",
                 "--maxfail", "--durations", "--cov", "--cov-report", "--timeout", "--log-level",
                 "--override-ini", "--import-mode", "--capture", "--color", "--junit-prefix", "--log-cli-level",
                 "--dist", "--log-format", "--log-date-format", "--log-file-level", "--html", "--count",
                 "--reruns", "--durations-min", "--cache-clear-dir"}


PYTHON = re.compile(r"^(?:python[0-9.]*|pypy[0-9.]*|python\.sh|isaaclab\.sh)$")


def pytest_args(argv):
    """pytest's arguments when the command runs pytest: as the command, as <tool> run pytest, or as -m pytest
    given to a Python interpreter, Isaac Sim's python.sh or the isaaclab.sh launcher (or a variable naming one);
    else None."""
    name = basename(argv[0])
    if name in ("pytest", "py.test", "pytest-3"):
        return argv[1:]
    if len(argv) > 2 and argv[1] == "run" and basename(argv[2]) in ("pytest", "py.test"):
        return argv[3:]
    if not (PYTHON.match(name) or argv[0].startswith("$")):
        return None
    i = 1
    while i < len(argv) and argv[i].startswith("-") and not argv[i].startswith("--"):
        a = argv[i]
        for k, ch in enumerate(a[1:], 1):
            if ch == "m":
                module, rest = (a[k + 1:], argv[i + 1:]) if k + 1 < len(a) else (
                    argv[i + 1] if i + 1 < len(argv) else "", argv[i + 2:])
                return rest if module in ("pytest", "py.test") else None
            if ch == "c":
                return None
            if ch in "WXQ":
                i += 1 if k + 1 == len(a) else 0
                break
        i += 1
    return None


def collects_test_sim(path):
    parts = path.split("/")
    if "test_sim" in parts:
        return True
    return any(os.path.isdir(os.path.join(path, rel))
               for rel in ("test_sim", "strafer_lab/test_sim", "source/strafer_lab/test_sim"))


def guard_pytest(argv, state, info):
    args = pytest_args(argv)
    if args is None or any(a in ("--version", "-V", "--help", "-h") for a in args):
        return
    # pytest loads the conftest.py of each test* folder under an argument at startup, --ignore or not,
    # so an ancestor of test_sim/ boots Kit even when test_sim/ itself is ignored.
    paths, junit, i = [], False, 0
    while i < len(args):
        a = args[i]
        if a.startswith(("--junit-xml", "--junitxml")):
            junit = True
        if a in PYTEST_VALUES:
            i += 2
            continue
        if not a.startswith("-"):
            paths.append(a.split("::", 1)[0])
        i += 1
    collect = [p for p in paths if "test_sim" in p.split("/")]
    for p in paths if paths else ["."]:
        full = state.path(p)
        if full is not None and collects_test_sim(full):
            collect.append(p if paths else "the current directory, %s" % full)
        elif full is None and not paths:
            collect.append("the current directory, which the guard cannot tell")
    if not collect or (info.get("watchdog") and junit):
        return
    state.refuse(2, "test-sim", "a pytest that collects source/strafer_lab/test_sim/ (%s) outside "
                 "tools/kit_boot_watchdog.sh with --junit-xml: the conftest boots Kit, and outside the watchdog "
                 "nothing relaunches a stalled boot; a failing raw run leaves a carb shared-memory pair in "
                 "/dev/shm; a session that never finishes still exits 0, so the gate is the JUnit XML"
                 % ", ".join(sorted(set(collect))),
                 "$ISAACLAB -p source/strafer_lab/run_tests.py <suite>, or tools/kit_boot_watchdog.sh --log <log> "
                 "-- <python> -m pytest <path> --junit-xml=<xml>, then read the XML; Kit-free tests: "
                 "make test-lab-pure, or pytest with the test folder named", HOME_RULE_TEST_SIM)


# --------------------------------------------------------------------------------------------------- guards 4, 6

KILL_VALUES = set("uUgGPstFdOrq")  # pkill's and pgrep's short options that take a value


def guard_kill(argv, state):
    i = 1
    while i < len(argv):
        a, full = argv[i], argv[i] == "--full"
        if a.startswith("-") and not a.startswith("--"):
            for k, ch in enumerate(a[1:], 1):
                if ch == "f":
                    full = True
                    break
                if ch in KILL_VALUES:
                    i += 1 if k + 1 == len(a) else 0
                    break
        i += 1
        if full:
            state.refuse(4, "pattern-kill", "%s with -f matches every command line holding the pattern, the "
                         "invoking shell's own included" % basename(argv[0]),
                         "kill <pid> recorded at launch; kill -INT -- -<pgid> for the watchdog's child process "
                         "groups (ps -o pgid= --ppid <pid>); or a pattern built at run time and matched with "
                         "awk index(); the robot stack stops with make down or make kill", HOME_RULE_KILL)
            return


def guard_rm(argv, globs, state):
    flagged = []
    for a, g in zip(argv[1:], globs[1:]):
        if not g or a.startswith("-"):
            continue
        p = state.path(a)
        scratch = state.scratch and os.path.normpath(state.scratch)
        if p is not None and scratch and (p == scratch or p.startswith(scratch.rstrip("/") + "/")):
            continue
        flagged.append(a)
    if flagged:
        msg = ("guard 6 (delete-by-name): rm with a wildcard (%s) outside this session's scratch folder. The "
               "command has already run; check that it removed only your own files. Delete by exact name, in "
               "your own folder. Rule: %s" % (", ".join(flagged), HOME_RULE_RM))
        if msg not in state.out["warn"]:
            state.out["warn"].append(msg)


# --------------------------------------------------------------------------------------------------- fallback

FALLBACK = (
    (re.compile(r"\b(?:pkill|pgrep)\b[^\n;&|]*\s(?:--full|-[A-Za-z0-9]*f[A-Za-z0-9]*)\b"),
     (4, "pattern-kill", "pkill or pgrep with -f", "kill <pid>, or the watchdog's process groups", HOME_RULE_KILL)),
    (re.compile(r"\bgh\b[^\n;&|]*\b(?:pr|issue)\s+comment\b|\bgh\b[^\n;&|]*\bpr\s+review\b"),
     (3, "github-comments", "a GitHub comment or review", "the PR body", HOME_RULE_COMMENTS)),
    (re.compile(r"\bgit\b[^\n;&|]*\brebase\b(?![^\n;&|]*--(?:abort|quit))|\bgit\b[^\n;&|]*\bpull\b[^\n;&|]*"
                r"(?:\s-r\b|--rebase)"),
     (5, "rebase", "a rebase whose branch the guard cannot read", "git merge origin/main", HOME_RULE_REBASE)),
)


def fallback(text, state):
    """The command did not lex cleanly: refuse on what a conservative search of the raw text finds."""
    for rx, (n, rule, what, route, home) in FALLBACK:
        if rx.search(text):
            state.refuse(n, rule, what + " in a command the guard could not parse (%s)" % state.out["error"],
                         route, home)
    if re.search(r"\bpytest\b", text) and "test_sim" in text and not (
            "kit_boot_watchdog.sh" in text and re.search(r"--junit-?xml", text)):
        state.refuse(2, "test-sim", "a pytest naming test_sim in a command the guard could not parse",
                     "$ISAACLAB -p source/strafer_lab/run_tests.py <suite>", HOME_RULE_TEST_SIM)
    if re.search(r"\bgit\b[^\n]*\bcommit\b|\bgh\b[^\n]*\b(?:pr|api)\b", text) and attribution_in(text):
        state.refuse(1, "attribution", "attribution text in a command the guard could not parse",
                     "the same text without it", HOME_RULE_ATTRIBUTION)


# --------------------------------------------------------------------------------------------------- main

def check(command, cwd=None, scratch=None):
    """(refusals, warnings) for one Bash command string."""
    state = State(os.path.normpath(cwd) if cwd else None, scratch)
    parse_and_walk(command, state)
    if state.out["error"]:
        fallback(command, state)
    return state.out["refuse"], state.out["warn"]


def internal_error(what):
    """Refuses, as the hook fails closed, and says how to repair a guard that refuses every Bash call."""
    sys.stderr.write("guard internal error: %s; refused, as the hook fails closed. If every Bash call is refused "
                     "this way, repair %s with the file tools, which this hook does not cover (from the reviewed "
                     "fix's .claude/hooks/guard_bash.py); once Bash runs again, reinstall the user-settings copy "
                     "with make claude-guard-install GUARD_REF=<fix head>\n" % (what, os.path.abspath(__file__)))
    return 2


def main():
    try:
        data = json.loads(sys.stdin.read())
    except ValueError as exc:
        return internal_error("the hook input is not JSON (%s)" % exc)
    if not isinstance(data, dict):
        return internal_error("the hook input is not a JSON object")
    if data.get("tool_name") not in (None, "Bash"):
        return 0
    command = (data.get("tool_input") or {}).get("command")
    if not isinstance(command, str):
        return internal_error("tool_input.command is not a string")
    refusals, warnings = check(command, data.get("cwd") or os.getcwd(), data.get("scratchpad_dir"))
    if refusals:
        sys.stderr.write("\n".join(refusals) + "\n")
        return 2
    if warnings:
        sys.stdout.write(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse",
                                                             "additionalContext": "\n".join(warnings)}}))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except BaseException as exc:
        sys.exit(internal_error("%s: %s" % (type(exc).__name__, exc)))
