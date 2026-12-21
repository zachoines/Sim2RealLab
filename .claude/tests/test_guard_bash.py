"""The Bash guard, black-box: each case is a hook payload on the script's stdin, read back by exit code.

Kit-free and standard library only (make test-claude). Exit 2 is a refusal and 0 lets the command run;
guard 6 exits 0 with an additionalContext warning on stdout.
"""
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GUARD = os.path.join(ROOT, ".claude", "hooks", "guard_bash.py")

# The attribution forms, assembled so that this file does not carry them verbatim either.
CO_AUTHOR = "Co-" + "Authored-By: Someone <someone@example.com>"
SESSION_TRAILER = "Claude" + "-Session: https://example.com/x"
SESSION_URL = "https://claude" + ".ai/code/" + "session_" + "0123abcd"
ROBOT_FOOTER = "\U0001F916 " + "Generated with" + " [Claude Code](https://example.com)"
CLAUDE_FOOTER = "Generated with" + " Claude Code"


def run_guard(command, cwd=None, scratch=None, tool="Bash", raw=None, script=GUARD, env=None):
    payload = {"tool_name": tool, "tool_input": {"command": command}, "cwd": cwd or ROOT,
               "hook_event_name": "PreToolUse"}
    if scratch:
        payload["scratchpad_dir"] = scratch
    data = raw if raw is not None else json.dumps(payload)
    p = subprocess.run([sys.executable, script], input=data.encode("utf-8"), stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, cwd=cwd or ROOT, env=env, timeout=60)
    return p.returncode, p.stdout.decode("utf-8"), p.stderr.decode("utf-8")


# Fixture git calls: a fixed identity, and no global excludes file, so a host's own ignore rules change nothing.
GIT_FIXTURE = ["-c", "user.name=Test", "-c", "user.email=test@example.com", "-c", "init.defaultBranch=main",
               "-c", "commit.gpgsign=false", "-c", "core.excludesFile=/dev/null"]


def git(repo, *args):
    subprocess.run(["git", "-C", repo] + GIT_FIXTURE + list(args), check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)


def git_out(repo, *args, **kw):
    return subprocess.run(["git", "-C", repo] + GIT_FIXTURE + list(args), check=True, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, **kw).stdout.decode().strip()


def signed_commit(repo, message):
    """A commit on HEAD whose object carries a gpgsig header, written with plumbing (no hooks, no gpg)."""
    obj = ("tree %s\nparent %s\nauthor Test <test@example.com> 1700000000 +0000\ncommitter Test "
           "<test@example.com> 1700000000 +0000\ngpgsig -----BEGIN PGP SIGNATURE-----\n \n iQEzBAABCAAd\n "
           "-----END PGP SIGNATURE-----\n\n%s\n" % (git_out(repo, "rev-parse", "HEAD^{tree}"),
                                                    git_out(repo, "rev-parse", "HEAD"), message))
    return git_out(repo, "hash-object", "-t", "commit", "-w", "--stdin", input=obj.encode())


def files_under(top):
    return sorted(os.path.relpath(os.path.join(d, f), top) for d, _, fs in os.walk(top) for f in fs
                  if ".git" not in os.path.relpath(d, top).split(os.sep))


class GuardCase(unittest.TestCase):
    maxDiff = None

    def refused(self, command, guard, **kw):
        rc, out, err = run_guard(command, **kw)
        self.assertEqual(rc, 2, "not refused: %r\nstderr: %s" % (command, err))
        self.assertIn("guard %d " % guard, err, command)
        self.assertIn("Use instead:", err, command)
        self.assertIn("Rule:", err, command)
        return err

    def passed(self, command, **kw):
        rc, out, err = run_guard(command, **kw)
        self.assertEqual(rc, 0, "refused: %r\nstderr: %s" % (command, err))
        self.assertEqual(out, "", "warned: %r\n%s" % (command, out))


class TestInput(GuardCase):
    def test_unreadable_json_fails_closed(self):
        rc, _, err = run_guard(None, raw="{not json")
        self.assertEqual(rc, 2)
        self.assertIn("guard internal error", err)

    def test_an_internal_error_names_the_repair_route(self):
        for raw, cause in (("{not json", "not JSON"),
                           (json.dumps({"tool_name": "Bash", "tool_input": {"command": "true"}, "cwd": 5}),
                            "TypeError")):
            rc, _, err = run_guard(None, raw=raw)
            self.assertEqual(rc, 2)
            for text in (cause, "with the file tools", GUARD, "make claude-guard-install GUARD_REF="):
                self.assertIn(text, err)

    def test_json_that_is_not_an_object_fails_closed(self):
        self.assertEqual(run_guard(None, raw="[1, 2]")[0], 2)

    def test_a_command_that_is_not_a_string_fails_closed(self):
        self.assertEqual(run_guard(None, raw=json.dumps({"tool_name": "Bash", "tool_input": {}}))[0], 2)

    def test_other_tools_pass(self):
        self.assertEqual(run_guard("gh pr comment 5 --body x", tool="Edit")[0], 0)

    def test_an_input_without_a_tool_name_counts_as_bash(self):
        for name in ({}, {"tool_name": None}):
            payload = dict(name, tool_input={"command": "gh pr comment 5 -b x"}, cwd="/")
            rc, _, err = run_guard(None, raw=json.dumps(payload))
            self.assertEqual(rc, 2, payload)
            self.assertIn("guard 3 ", err)
        self.assertEqual(run_guard(None, raw=json.dumps({"tool_input": {"command": "true"}, "cwd": "/"}))[0], 0)

    def test_empty_command_passes(self):
        self.passed("")


class TestGuard1Attribution(GuardCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.clean = os.path.join(cls.tmp, "clean.md")
        cls.dirty = os.path.join(cls.tmp, "dirty.md")
        with open(cls.clean, "w") as fh:
            fh.write("## Summary\nThe change.\n")
        with open(cls.dirty, "w") as fh:
            fh.write("## Summary\nThe change.\n\n%s\n" % ROBOT_FOOTER)
        cls.repo = os.path.join(cls.tmp, "repo")
        os.mkdir(cls.repo)
        git(cls.repo, "init", "-q")
        # Commits written with plumbing, which runs no hooks: a host's commit hook may refuse the trailer.
        tree = git_out(cls.repo, "write-tree")
        for tag, message in (("dirty", "fix: x\n\n" + CO_AUTHOR), ("clean", "fix: y")):
            git(cls.repo, "tag", tag, git_out(cls.repo, "commit-tree", tree, "-m", message))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def test_co_author_trailer_refused_and_the_same_message_without_it_passed(self):
        self.refused('git commit -m "fix(x): y" -m "%s"' % CO_AUTHOR, 1)
        self.passed('git commit -m "fix(x): y"')

    def test_heredoc_messages(self):
        self.refused("git commit -F - <<'EOF'\nfix(x): y\n\n%s\nEOF" % CO_AUTHOR, 1)
        self.refused("git commit -m \"$(cat <<'EOF'\nfix(x): it's y\n\n%s\nEOF\n)\"" % CO_AUTHOR, 1)
        self.passed("git commit -F - <<'EOF'\nfix(x): don't drop the frame (it's the anchor)\nEOF")

    def test_lower_case_and_session_forms(self):
        self.refused('git commit -m "fix: y" -m "%s"' % CO_AUTHOR.lower(), 1)
        self.refused('git commit -m "fix: y" -m "%s"' % SESSION_TRAILER, 1)
        self.refused('gh pr create --title t --body "x %s"' % SESSION_URL, 1)

    def test_a_trailer_after_an_escape_or_with_an_equals_sign(self):
        # bash decodes $'...', printf and echo -e decode their escapes, and git --trailer accepts key=value.
        for command in ("git commit -m $'fix: y\\n\\n%s'" % CO_AUTHOR,
                        "printf 'fix: y\\n\\n%s\\n' | git commit -F -" % CO_AUTHOR,
                        "echo -e 'fix: y\\n\\n%s' | git commit -F -" % CO_AUTHOR,
                        "git commit -m \"$(printf 'fix: y\\n\\n%s')\"" % CO_AUTHOR,
                        "gh pr create --title t --body $'## Summary\\n\\n%s'" % CO_AUTHOR,
                        "git commit -m $'fix: y\\n\\n%s'" % SESSION_TRAILER,
                        "git commit -m $'fix: y\\n\\t%s'" % CO_AUTHOR,
                        "git commit -m 'fix: y' --trailer '%s'" % CO_AUTHOR.replace(": ", "="),
                        "git commit -m 'fix: y' --trailer '%s'" % SESSION_TRAILER.replace(": ", "=")):
            self.assertIn(" carries ", self.refused(command, 1), command)
        self.passed("git commit -m $'fix: y\\n\\nRefs: none'")
        self.passed("git commit -m 'fix: y' --trailer 'Refs=none'")

    def test_footers(self):
        self.refused('gh pr create --title t --body "%s"' % ROBOT_FOOTER, 1)
        self.refused('git commit -m "fix: y" -m "%s"' % CLAUDE_FOOTER, 1)
        self.passed('git commit -m "build: files generated with gen_env.py"')

    def test_message_and_body_files(self):
        self.refused("gh pr create --title t --body-file %s" % self.dirty, 1)
        self.refused("gh api -X PATCH repos/{owner}/{repo}/pulls/5 -F body=@%s" % self.dirty, 1)
        self.refused("git commit -F %s" % self.dirty, 1)
        self.refused("git commit --file=%s" % self.dirty, 1)
        self.passed("gh pr create --title t --body-file %s" % self.clean)
        self.passed("gh api -X PATCH repos/{owner}/{repo}/pulls/5 -F body=@%s" % self.clean)

    def test_substitutions_and_variables_in_a_message_or_body(self):
        self.refused('gh pr create --title t --body "$(cat %s)"' % self.dirty, 1)
        self.refused('git commit -m "$(cat %s)"' % self.dirty, 1)
        self.refused('MSG="fix: y\n\n%s"; git commit -m "$MSG"' % CO_AUTHOR, 1)
        self.refused("BODY=$(cat <<'EOF'\n## Summary\n\n%s\nEOF\n)\ngh pr create --title t --body \"$BODY\""
                     % ROBOT_FOOTER, 1)
        self.refused('git commit -m "$(< %s)"' % self.dirty, 1)
        self.refused('gh pr merge 5 --merge --subject="$(head -3 %s)"' % self.dirty, 1)
        self.passed('gh pr create --title t --body "$(cat %s)"' % self.clean)
        self.passed('MSG="fix: y"; git commit -m "$MSG"')
        self.passed("BODY=$(cat <<'EOF'\n## Summary\nEOF\n)\ngh pr create --title t --body \"$BODY\"")

    def test_a_message_or_body_that_is_all_unresolved_is_unreadable(self):
        for command in ('git commit -m "$(./make_message.sh)"', 'git commit -m "$UNSET_MESSAGE"',
                        'gh pr create --title t --body "$BODY_FROM_ELSEWHERE"',
                        'gh api -X PATCH repos/{owner}/{repo}/pulls/5 -f body="$(./make_body.sh)"'):
            self.assertIn("cannot read", self.refused(command, 1), command)
        self.passed('git commit -m "fix: bump to $(./version.sh)"')
        self.passed('gh api -X POST repos/{owner}/{repo}/dispatches -f ref="$(git rev-parse HEAD)"')

    def test_an_unreadable_text_is_refused_with_the_route_for_its_cause(self):
        for command, route in (
                ('cd "$WT" && git commit -F msg.txt', "pass an absolute path"),
                ("python3 gen.py > body.md && gh pr create --title t --body-file body.md",
                 "write the file in one command and pass it in the next"),
                ('git commit -F "$MSG_FILE"', "not through a variable"),
                ("./make_body.sh | gh pr create --title t --body-file -", "write the text to a file in one command"),
                ('git commit -m "$(./make_message.sh)"', "give the text in the command or a heredoc"),
                ("git commit --amend -C --output=x", "does not start with -"),
                ("ssh build-host 'git commit -F /srv/msg.txt'", "a session on that host")):
            self.assertIn(route, self.refused(command, 1), command)

    def test_a_named_file_is_read_up_to_256_kib(self):
        at_cap, over_cap = os.path.join(self.tmp, "at-cap.md"), os.path.join(self.tmp, "over-cap.md")
        for path, size in ((at_cap, 256 * 1024), (over_cap, 256 * 1024 + 1)):
            with open(path, "w") as fh:
                fh.write("x" * size)
        self.passed("gh pr create --title t --body-file %s" % at_cap)
        self.passed("git commit -F %s" % at_cap)
        err = self.refused("gh pr create --title t --body-file %s" % over_cap, 1)
        self.assertIn("cannot read", err)
        self.assertIn("at most 256 KiB", err)
        self.refused("git commit -F %s" % over_cap, 1)

    def test_a_file_the_guard_cannot_read_at_hook_time_is_unreadable(self):
        later = "write the file in one command and pass it in the next"
        for command, route in (
                ("gh pr create --title t --body-file <(cat dirty.md)", later),
                ("git commit -F <(printf 'fix: y\n\n%s\n')" % CO_AUTHOR, later),
                ("git commit -F /dev/stdin <<'EOF'\nfix: y\n\n%s\nEOF" % CO_AUTHOR, "a regular file, or - for stdin"),
                ("cp dirty.md body.md && gh pr create --title t --body-file body.md", later),
                ("ln -s dirty.md msg.txt; git commit -F msg.txt", later),
                ("python3 -c 'open(\"m.txt\",\"w\").write(open(\"dirty.md\").read())' && git commit -F m.txt", later),
                ("gh api -X PATCH repos/{owner}/{repo}/pulls/5 -F body=@missing-clean.md", later),
                ("cp dirty.md body.md && gh pr create --title t --body \"$(cat body.md)\"", "give the text"),
                ("cp dirty.md body.md && git commit -m \"$(head -5 body.md)\"", "give the text")):
            err = self.refused(command, 1, cwd=self.tmp)
            self.assertIn("cannot read", err, command)
            self.assertIn(route, err, command)
        self.refused("git commit -F dirty.md", 1, cwd=self.tmp)
        self.passed("git commit -F clean.md", cwd=self.tmp)
        self.passed('git commit -m "$(cat clean.md)"', cwd=self.tmp)

    def test_stdin_and_written_texts_are_read_as_bash_expands_them(self):
        msg = os.path.join(self.tmp, "m.txt")
        for command in ('git commit -F - <<< "$(cat dirty.md)"',
                        "gh pr create --title t --body-file - <<EOF\n$(cat dirty.md)\nEOF",
                        'MSG="fix: y\n\n%s"\necho "$MSG" | git commit -F -' % CO_AUTHOR,
                        "cat > m.txt <<EOF\nfix: y\n\n$(cat dirty.md)\nEOF\ngit commit -F m.txt",
                        "TR='%s'\ncat > m.txt <<EOF\nfix: y\n\n$TR\nEOF\ngit commit -F m.txt" % CO_AUTHOR,
                        'MSG="fix: y\n\n%s"; printf \'%%s\\n\' "$MSG" > m.txt && git commit -F %s' % (CO_AUTHOR, msg)):
            self.assertIn(" carries ", self.refused(command, 1, cwd=self.tmp), command)
        for command in ('git commit -F - <<< "$(./make_message.sh)"',
                        "git commit -F - <<EOF\nfix: bump to $(./version.sh)\nEOF",
                        'echo "$(./make_message.sh)" | git commit -F -'):
            self.assertIn("cannot read", self.refused(command, 1, cwd=self.tmp), command)
        for command in ("TR='%s'\ncat > m.txt <<'EOF'\nfix: y\n\n$TR\nEOF\ngit commit -F m.txt" % CO_AUTHOR,
                        'git commit -F - <<< "fix: y"', 'MSG="fix: y"; echo "$MSG" | git commit -F -',
                        "gh pr create --title t --body-file - <<EOF\n$(cat clean.md)\nEOF",
                        "cat > m.txt <<EOF\nfix: y \\$ and \\` stay\nEOF\ngit commit -F m.txt"):
            self.passed(command, cwd=self.tmp)

    def test_an_unquoted_heredoc_the_guard_cannot_read_names_its_delimiter(self):
        quote = "quote the heredoc's delimiter (<<'EOF')"
        for command in ("git commit -m \"$(cat <<EOF\nfix: y\n\nBody with `make test-claude` and $USER.\nEOF\n)\"",
                        "gh pr create --title t --body-file - <<EOF\n## Summary\nUnder $ISAACLAB.\nEOF",
                        "cat > m.txt <<EOF\nfix: y on $USER\nEOF\ngit commit -F m.txt"):
            err = self.refused(command, 1, cwd=self.tmp)
            self.assertIn("cannot read", err, command)
            self.assertIn(quote, err, command)
        self.assertNotIn(quote, self.refused('git commit -F - <<< "$(./make_message.sh)"', 1, cwd=self.tmp))

    def test_a_name_from_the_environment_or_an_unmodelled_assignment_is_unresolved(self):
        # HOME is set in every hook's environment, which is not the text bash gives these names.
        for command in ("read -r -d '' HOME < dirty.md; git commit -m \"$HOME\"",
                        'for HOME in "fix: y\n\n%s"; do git commit -m "$HOME"; done' % CO_AUTHOR,
                        'declare -x HOME="fix: y\n\n%s"; git commit -m "$HOME"' % CO_AUTHOR,
                        "MSG='fix: y'; MSG+=$'\\n\\n%s'; git commit -m \"$MSG\"" % CO_AUTHOR,
                        'mapfile -t HOME < dirty.md; git commit -m "$HOME"',
                        'typeset HOME="%s"; git commit -m "$HOME"' % CO_AUTHOR,
                        "printf -v HOME 'fix: y\\n\\n%s'; git commit -m \"$HOME\"" % CO_AUTHOR,
                        "export HOME+=$'\\n\\n%s'; git commit -m \"$HOME\"" % CO_AUTHOR,
                        'git commit -m "$HOME"'):
            self.assertIn("cannot read", self.refused(command, 1, cwd=self.tmp), command)
        self.refused("HOME+=x gh pr comment 5 -b x", 3)
        self.passed('MSG="fix: y"; git commit -m "$MSG"')
        self.passed('git commit -m "fix: y on $HOSTNAME"')
        self.passed('D=$HOME/no-such-dir-here; cd "$D" && pytest -q')

    def test_a_file_written_earlier_in_the_same_command(self):
        msg = os.path.join(self.tmp, "fresh.txt")
        self.refused("cat > %s <<'EOF'\nfix: y\n\n%s\nEOF\ngit commit -F %s" % (msg, CO_AUTHOR, msg), 1)
        self.passed("cat > %s <<'EOF'\nfix: y\nEOF\ngit commit -F %s" % (msg, msg))

    def test_an_append_keeps_the_text_already_in_the_file(self):
        for command in ("echo 'Refs: none' >> dirty.md && git commit -F dirty.md",
                        "echo 'Refs: none' | tee -a dirty.md && git commit -F dirty.md",
                        "printf '\\nRefs: none\\n' >> dirty.md; gh pr create --title t --body-file dirty.md"):
            self.assertIn(" carries ", self.refused(command, 1, cwd=self.tmp), command)
        self.passed("echo 'Refs: none' >> clean.md && git commit -F clean.md", cwd=self.tmp)
        self.passed("echo 'Refs: none' | tee -a clean.md && git commit -F clean.md", cwd=self.tmp)
        self.passed("echo 'fix: y' >> not-yet-there.md && git commit -F not-yet-there.md", cwd=self.tmp)

    def test_a_file_rewritten_by_a_write_the_guard_does_not_model_is_unreadable(self):
        # clean.md stands for a message file left from an earlier commit; each command rewrites it first.
        top = tempfile.mkdtemp(dir=self.tmp)
        for rel, text in (("msg.md", "fix: y\n"), (os.path.join("new", "msg.md"), "fix: y\n\n%s\n" % CO_AUTHOR)):
            os.makedirs(os.path.dirname(os.path.join(top, rel)), exist_ok=True)
            with open(os.path.join(top, rel), "w") as fh:
                fh.write(text)
        for command, cwd in (
                ("{ echo 'fix: y'; echo; echo '%s'; } > clean.md && git commit -F clean.md" % CO_AUTHOR, self.tmp),
                ("(echo 'fix: y'; echo; echo '%s') > clean.md && git commit -F clean.md" % CO_AUTHOR, self.tmp),
                ("for l in 'fix: y' '' '%s'; do echo \"$l\"; done > clean.md && git commit -F clean.md" % CO_AUTHOR,
                 self.tmp),
                ("cp dirty.md clean.md && git commit -F clean.md", self.tmp),
                ("mv dirty.md clean.md; git commit -F clean.md", self.tmp),
                ("install -m 644 dirty.md clean.md && git commit -F clean.md", self.tmp),
                ("ln -sf dirty.md clean.md && git commit -F clean.md", self.tmp),
                ("cp new/msg.md . && git commit -F msg.md", top),
                ("cp -t . new/msg.md && git commit -F msg.md", top)):
            err = self.refused(command, 1, cwd=cwd)
            self.assertIn("cannot read", err, command)
            self.assertIn("write the file in one command and pass it in the next", err, command)
        self.passed("cp clean.md backup.md && git commit -F clean.md", cwd=self.tmp)
        self.passed("cp dirty.md elsewhere.md && git commit -F clean.md", cwd=self.tmp)

    def test_trailer_option_and_reused_messages(self):
        self.refused('git commit -m "fix: y" --trailer "%s"' % CO_AUTHOR, 1)
        self.refused("git commit --amend -C dirty", 1, cwd=self.repo)
        self.refused("git commit --amend --reuse-message=dirty", 1, cwd=self.repo)
        self.passed("git commit --amend -C clean", cwd=self.repo)
        self.refused("git commit --amend -C no-such-commit", 1, cwd=self.repo)

    def test_git_reads_a_relative_message_file_in_its_c_folder(self):
        top = tempfile.mkdtemp(dir=self.tmp)
        os.mkdir(os.path.join(top, "repo"))
        for rel, text in (("msg.txt", "fix: y\n"), (os.path.join("repo", "msg.txt"), "fix: y\n\n%s\n" % CO_AUTHOR),
                          (os.path.join("repo", "clean_msg.txt"), "fix: y\n")):
            with open(os.path.join(top, rel), "w") as fh:
                fh.write(text)
        for sub in ("commit", "merge origin/main"):
            self.refused("git -C repo %s -F msg.txt" % sub, 1, cwd=top)
            self.passed("git -C repo %s -F clean_msg.txt" % sub, cwd=top)
        self.passed("git commit -F msg.txt", cwd=top)

    def test_merge_messages(self):
        self.refused('git merge origin/main -m "Merge main" -m "%s"' % CO_AUTHOR, 1)
        self.refused('gh pr merge 5 --merge --body "%s"' % ROBOT_FOOTER, 1)
        self.refused('gh pr merge 5 --merge -b "%s"' % ROBOT_FOOTER, 1)
        self.refused('gh pr merge 5 --merge -t "x %s"' % SESSION_URL, 1)
        self.refused("gh pr merge 5 --merge --body-file %s" % self.dirty, 1)
        self.passed("gh pr merge 5 --merge")
        self.passed("git merge origin/main")

    def test_a_body_from_stdin_the_guard_cannot_read(self):
        self.refused("./make_body.sh | gh api -X PATCH repos/{owner}/{repo}/pulls/5 -F body=@-", 1)
        self.refused("./make_body.sh | gh pr create --title t --body-file -", 1)
        self.passed("cat %s | gh api -X PATCH repos/{owner}/{repo}/pulls/5 -F body=@-" % self.clean)
        self.refused("cat %s | gh api -X PATCH repos/{owner}/{repo}/pulls/5 -F body=@-" % self.dirty, 1)

    def test_stdin_with_no_producer_the_guard_sees_is_unreadable(self):
        # A Bash-tool command has no terminal on stdin: a - reader with no producer in view reads text from
        # a subshell, a group's redirect or a caller the guard does not follow.
        for command in ("(echo 'fix: y'; echo; echo '%s') | git commit -F -" % CO_AUTHOR,
                        "(cat dirty.md) | gh pr create --title t --body-file -",
                        "cat dirty.md | (git commit -F -)",
                        "{ git commit -F -; } < dirty.md",
                        "cat dirty.md | bash -c 'git commit -F -'",
                        "git commit -F - < <(cat dirty.md)"):
            err = self.refused(command, 1, cwd=self.tmp)
            self.assertIn("cannot read", err, command)
            self.assertIn("write the text to a file in one command", err, command)
        self.passed("cat clean.md | git commit -F -", cwd=self.tmp)
        self.passed("printf '%s\\n' 'fix: y' '' 'Body.' | git commit -F -", cwd=self.tmp)
        self.passed("git commit -F - <<'EOF'\nfix: y\nEOF", cwd=self.tmp)

    def test_a_pipeline_element_reads_only_the_one_before_it(self):
        pipeline = " | ".join(["cat dirty.md"] + ["cat"] * 28)
        start = time.time()
        self.passed(pipeline + " > out.txt", cwd=self.tmp)
        self.assertLess(time.time() - start, 1.0, "a 30-element pipeline took the guard a second or more")
        self.refused(pipeline + " | git commit -F -", 1, cwd=self.tmp)
        self.passed('echo "%s" | cat clean.md | git commit -F -' % CO_AUTHOR, cwd=self.tmp)
        # cat's - operand is its stdin.
        self.refused('echo "%s" | cat clean.md - | git commit -F -' % CO_AUTHOR, 1, cwd=self.tmp)
        self.refused('cat clean.md - <<< "%s" | git commit -F -' % CO_AUTHOR, 1, cwd=self.tmp)
        self.passed('echo "Refs: none" | cat clean.md - | git commit -F -', cwd=self.tmp)

    def test_reads_and_searches_pass(self):
        self.passed('git log --grep "%s"' % CO_AUTHOR)
        self.passed('grep -rn "Generated with" .')
        self.passed('gh pr view 5 --json body -q .body | grep -c "%s"' % SESSION_TRAILER)


class TestGuardGitCallsRunNothing(GuardCase):
    """The guard's own git calls never run a program or write a file because of the command's text or
    the repository's config."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.repo = os.path.join(cls.tmp, "repo")
        os.mkdir(cls.repo)
        git(cls.repo, "init", "-q")
        git(cls.repo, "commit", "-q", "--allow-empty", "-m", "init")
        git(cls.repo, "checkout", "-q", "-b", "task/example-slug")
        git(cls.repo, "tag", "signed", signed_commit(cls.repo, "fix: a signed commit"))
        cls.marker = os.path.join(cls.tmp, "program-ran")
        program = os.path.join(cls.tmp, "program.sh")
        with open(program, "w") as fh:
            fh.write("#!/bin/sh\necho \"$0 $*\" >> '%s'\nexit 1\n" % cls.marker)
        os.chmod(program, 0o755)
        for key, value in (("log.showSignature", "true"), ("gpg.program", program), ("core.fsmonitor", program),
                           ("core.pager", program)):
            git(cls.repo, "config", key, value)
        # Partial clones whose promisor remote's transport runs a marker program: core.sshCommand for an ssh
        # remote, remote.origin.uploadpack for a local file remote. Each also allows its own protocol, which
        # outranks a command-line protocol.allow.
        cls.elsewhere = os.path.join(cls.tmp, "elsewhere")
        cls.upstream = os.path.join(cls.tmp, "upstream.git")
        os.mkdir(cls.elsewhere)
        git(cls.tmp, "init", "-q", "--bare", cls.upstream)
        cls.partial, cls.fetch_marker = {}, {}
        for name in ("ssh", "file"):
            cls.fetch_marker[name] = os.path.join(cls.tmp, "fetched-" + name)
            fetch = os.path.join(cls.tmp, "fetch-%s.sh" % name)
            with open(fetch, "w") as fh:
                fh.write("#!/bin/sh\necho \"$0 $*\" >> '%s'\nexit 1\n" % cls.fetch_marker[name])
            os.chmod(fetch, 0o755)
            config = ((("remote.origin.url", "ssh://example.invalid/x"), ("core.sshCommand", fetch),
                       ("protocol.ssh.allow", "always")) if name == "ssh" else
                      (("remote.origin.url", "file://" + cls.upstream), ("remote.origin.uploadpack", fetch),
                       ("protocol.file.allow", "always")))
            repo = cls.partial[name] = os.path.join(cls.tmp, "partial-" + name)
            os.mkdir(repo)
            git(repo, "init", "-q")
            git(repo, "commit", "-q", "--allow-empty", "-m", "init")
            for key, value in (("core.repositoryformatversion", "1"), ("extensions.partialClone", "origin"),
                               ("remote.origin.promisor", "true")) + config:
                git(repo, "config", key, value)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def test_a_missing_commit_in_a_partial_clone_is_not_fetched(self):
        oid = "0123456789abcdef0123456789abcdef01234567"
        for name, repo in sorted(self.partial.items()):
            for command in ("git --git-dir=%s/.git commit --amend -C %s" % (repo, oid),
                            "git -C %s commit -c %s" % (repo, oid)):
                self.assertIn("cannot read", self.refused(command, 1, cwd=self.elsewhere), command)
                self.assertFalse(os.path.exists(self.fetch_marker[name]), "the guard fetched over the %s "
                                 "transport: %s" % (name, command))
        # The guard's reads still answer there: the message of a commit it has, and the branch (main).
        for repo in self.partial.values():
            self.passed("git -C %s commit --amend -C HEAD" % repo, cwd=self.elsewhere)
            self.passed("git -C %s rebase main" % repo, cwd=self.elsewhere)
        self.assertEqual([n for n, m in sorted(self.fetch_marker.items()) if os.path.exists(m)], [])

    def test_no_transport_is_allowed_where_lazy_fetch_is_not_honoured(self):
        # A git that does not honour GIT_NO_LAZY_FETCH still fetches a missing object, here through a
        # third-party remote helper on PATH that the repository's config allows.
        spec = importlib.util.spec_from_file_location("guard_under_test", GUARD)
        guard = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(guard)
        helper_bin, marker = os.path.join(self.tmp, "helper-bin"), os.path.join(self.tmp, "helper-ran")
        os.mkdir(helper_bin)
        helper = os.path.join(helper_bin, "git-remote-guardtest")
        with open(helper, "w") as fh:
            fh.write("#!/bin/sh\necho \"$0 $*\" >> '%s'\nexit 1\n" % marker)
        os.chmod(helper, 0o755)
        repo = os.path.join(self.tmp, "partial-helper")
        os.mkdir(repo)
        git(repo, "init", "-q")
        git(repo, "commit", "-q", "--allow-empty", "-m", "init")
        for key, value in (("core.repositoryformatversion", "1"), ("extensions.partialClone", "origin"),
                           ("remote.origin.promisor", "true"), ("remote.origin.url", "guardtest::x"),
                           ("protocol.guardtest.allow", "always")):
            git(repo, "config", key, value)
        without_lazy_fetch = dict((k, v) for k, v in guard.GIT_ENV.items() if k != "GIT_NO_LAZY_FETCH")
        with mock.patch.dict(os.environ, {"PATH": helper_bin + os.pathsep + os.environ.get("PATH", "")}), \
                mock.patch.object(guard, "GIT_ENV", without_lazy_fetch):
            for name in ("GIT_NO_LAZY_FETCH", "GIT_ALLOW_PROTOCOL"):
                os.environ.pop(name, None)
            guard.run_git(repo, [], ["log", "-1", "--format=%B", "--end-of-options",
                                     "0123456789abcdef0123456789abcdef01234567", "--"])
            self.assertFalse(os.path.exists(marker), "the guard's git call ran the repository's remote helper")
            self.assertEqual(guard.run_git(repo, [], ["log", "-1", "--format=%B", "HEAD"]), (0, "init\n\n"))

    def test_a_reused_message_named_like_an_option_is_refused_and_writes_nothing(self):
        before = files_under(self.tmp)
        for command in ("git commit --amend -C --output=GUARD_WROTE_THIS",
                        "git commit --amend --reuse-message=--output=GUARD_WROTE_THIS",
                        "git commit --amend -c--output=GUARD_WROTE_THIS"):
            err = self.refused(command, 1, cwd=self.repo)
            self.assertIn("cannot read", err)
        self.assertEqual(files_under(self.tmp), before)

    def test_repository_config_runs_no_program(self):
        self.passed("git commit --amend -C signed", cwd=self.repo)
        self.refused("git commit --amend -C dirty-no-such-ref", 1, cwd=self.repo)
        self.refused("git rebase main", 5, cwd=self.repo)
        self.assertFalse(os.path.exists(self.marker), "the guard ran the program the repository's config names")


class TestGuard2TestSim(GuardCase):
    def test_raw_pytest_over_test_sim_refused(self):
        err = self.refused("python -m pytest source/strafer_lab/test_sim/env", 2)
        for reason in ("relaunches a stalled boot", "carb shared-memory pair", "exits 0", "JUnit XML"):
            self.assertIn(reason, err)
        self.refused("$ISAACLAB -p -m pytest source/strafer_lab/test_sim/noise_models -q", 2)
        self.refused("cd source/strafer_lab && pytest test_sim/actions", 2)
        self.refused("systemd-run --user -- python -m pytest source/strafer_lab/test_sim/env", 2)
        self.refused("python -m pytest source/strafer_lab/test_sim/env/test_obs_contract.py::test_x -v", 2)
        self.refused("ssh kit-host 'cd repo && python -m pytest source/strafer_lab/test_sim/env'", 2)

    def test_watchdog_and_junit_flag_are_both_needed(self):
        self.refused("tools/kit_boot_watchdog.sh --log run.log -- python -m pytest source/strafer_lab/test_sim/env", 2)
        self.refused("python -m pytest source/strafer_lab/test_sim/env --junit-xml=x.xml", 2)
        self.passed("tools/kit_boot_watchdog.sh --log run.log -- python -m pytest "
                    "source/strafer_lab/test_sim/env --junit-xml=x.xml")
        self.passed("tools/kit_boot_watchdog.sh --log run.log -- python -m pytest "
                    "source/strafer_lab/test_sim/env --junitxml x.xml")

    def test_an_ancestor_of_test_sim_collects_it(self):
        self.refused("python -m pytest source/strafer_lab", 2)
        self.refused("python -m pytest source/strafer_lab --ignore=source/strafer_lab/test_sim", 2)
        self.refused("pytest -q", 2, cwd=ROOT)
        self.refused("pytest -k contract", 2, cwd=os.path.join(ROOT, "source", "strafer_lab"))
        self.refused("cd source && python -m pytest -x", 2)

    def test_a_directory_change_stays_inside_its_subshell(self):
        self.refused("(cd source/strafer_lab/tests && pytest -q); pytest -q", 2)
        self.refused("cd source/strafer_lab/tests | cat; pytest -q", 2)
        self.refused("pushd source/strafer_lab/tests && popd && pytest -q", 2)
        self.passed("(cd source/strafer_lab/tests && pytest -q)")
        self.passed("pushd source/strafer_lab/tests && pytest -q && popd")
        self.passed("cd source/strafer_lab/tests && pytest -q | tee run.log")

    def test_a_pathless_pytest_in_an_unknown_directory_is_refused(self):
        err = self.refused('cd "$WT" && python -m pytest -q', 2)
        self.assertIn("cannot tell", err)
        self.assertIn("run_tests.py", err)
        self.refused("popd && pytest -q", 2)
        self.passed('cd "$WT" && python -m pytest source/strafer_lab/tests -q')

    def test_only_a_pytest_run_counts(self):
        for command in ("git commit -m pytest", "git stash push -m pytest", "echo -m pytest",
                        "python3 tools/check_transient_refs.py -m pytest"):
            self.passed(command)
        self.refused("python3 -X dev -m pytest source/strafer_lab/test_sim/env", 2)
        self.refused("python3 -Bm pytest source/strafer_lab/test_sim/env", 2)
        self.refused("uv run pytest source/strafer_lab/test_sim/env", 2)
        self.refused("../isaacsim/python.sh -m pytest source/strafer_lab/test_sim/env", 2)
        self.refused("/opt/isaacsim/python.sh -m pytest source/strafer_lab/test_sim/env", 2)
        self.passed("/opt/isaacsim/python.sh -m pytest source/strafer_lab/tests -q")

    def test_the_watchdog_run_by_a_shell_counts(self):
        self.passed("bash tools/kit_boot_watchdog.sh --log x.log -- python -m pytest source/strafer_lab/test_sim/env "
                    "--junit-xml=x.xml")
        self.refused("bash tools/kit_boot_watchdog.sh --log x.log -- python -m pytest source/strafer_lab/test_sim/env",
                     2)

    def test_runner_and_kit_free_suites_pass(self):
        self.passed("$ISAACLAB -p source/strafer_lab/run_tests.py env")
        self.passed("python -m pytest source/strafer_lab/tests/")
        self.passed("pytest -q", cwd=os.path.join(ROOT, "source", "strafer_lab", "tests"))
        self.passed("make test-lab")
        self.passed("make test-lab-pure")
        self.passed("ls source/strafer_lab/test_sim/ && grep -rn AppLauncher source/strafer_lab/test_sim/")
        self.passed("python -m pytest --version")


class TestGuard3Comments(GuardCase):
    def test_comment_and_review_commands_refused(self):
        for command in ("gh pr comment 5 --body x", "gh pr review 5 --approve", "gh issue comment 3 -b x",
                        "gh -R o/r pr comment 5 -b x", "gh pr comment 5 -R o/r -b x", "cd d && gh pr comment 5 -b x",
                        'bash -c "gh pr comment 5 -b x"', "GH_TOKEN=x gh pr comment 5 -b x",
                        "echo $(gh pr comment 5 -b x)", "echo 5 | xargs gh pr comment -b x"):
            self.refused(command, 3)

    def test_keywords_and_wrappers_hide_no_command(self):
        for command in ("time -p gh pr comment 5 -b x", "time { gh pr comment 5 -b x; }",
                        "function f { gh pr comment 5 -b x; }; f", "function f() { gh pr comment 5 -b x; }",
                        "env -S 'gh pr comment 5 -b x'", "env --split-string='gh pr comment' 5 -b x",
                        "coproc gh pr comment 5 -b x", "coproc C { gh pr comment 5 -b x; }"):
            self.refused(command, 3)
        for command in ("time make test-claude", "time -p ls", "function f { echo hi; }; f", "env -S 'echo hi'",
                        "coproc C { sleep 1; }"):
            self.passed(command)

    def test_substitutions_bash_would_run_are_walked(self):
        self.refused('cat <<< "$(gh pr comment 5 -b x)"', 3)
        self.refused('echo hi > "$(gh pr comment 5 -b x)"', 3)
        self.refused("cat <<EOF > body.md\nRun `gh pr comment 5 -b x` here\nEOF", 3)
        self.refused("cat <<EOF > body.md\nRun $(gh pr comment 5 -b x) here\nEOF", 3)
        self.passed("cat <<'EOF' > /dev/null\nThe text `gh pr comment 5 -b x` stays literal\nEOF")

    def test_close_and_reopen_with_a_comment_refused(self):
        for command in ("gh pr close 5 -c bye", "gh pr close 5 --comment bye", "gh issue close 3 --comment=x",
                        "gh pr reopen 5 -c x", "gh issue reopen 3 -c x"):
            self.refused(command, 3)
        self.passed("gh pr close 5")

    def test_api_writes_to_comment_and_review_endpoints_refused(self):
        for command in ("gh api repos/{owner}/{repo}/issues/5/comments -f body=x",
                        "gh api -X POST repos/{owner}/{repo}/pulls/5/reviews",
                        "gh api repos/{owner}/{repo}/pulls/5/comments/9/replies -f body=x",
                        "gh api repos/{owner}/{repo}/pulls/5/comments -f per_page=100",
                        "gh api --method PATCH repos/{owner}/{repo}/issues/comments/9 -f body=x",
                        "gh api graphql -f query='mutation { addComment(input: {subjectId: \"x\"}) { clientMutationId } }'",
                        "gh api graphql -f query='mutation { addPullRequestReview(input: {}) { clientMutationId } }'",
                        "gh api graphql -f query='mutation { submitPullRequestReview(input: {}) { clientMutationId } }'"):
            self.refused(command, 3)

    def test_pr_edit_with_a_body_refused_with_the_patch_route(self):
        err = self.refused("gh pr edit 5 --body-file f.md", 3)
        self.assertIn("gh api -X PATCH repos/{owner}/{repo}/pulls/<n> -F body=@<file>", err)
        self.refused("gh pr edit 5 --body x", 3)
        self.passed("gh pr edit 5 --add-label docs")

    def test_reads_pass(self):
        for command in ("gh api repos/{owner}/{repo}/pulls/5/comments",
                        "gh api --method GET repos/{owner}/{repo}/pulls/5/comments -f per_page=100",
                        "gh api -X GET repos/{owner}/{repo}/pulls/5/reviews --paginate",
                        "gh pr view 5 --comments", "gh pr view 5",
                        "gh api graphql -f query='query { viewer { login } }'"):
            self.passed(command)


class TestGuard4PatternKill(GuardCase):
    def test_full_command_line_matching_refused(self):
        for command in ("pkill -f run_sim", "pgrep -f kit", "pgrep -af isaac", "pkill --full x", "sudo pkill -f x",
                        "pkill -9 -f x", "timeout 5 pgrep -lf x"):
            err = self.refused(command, 4)
            for form in ("kill <pid>", "process groups", "awk index()", "make down"):
                self.assertIn(form, err)

    def test_pid_and_group_forms_pass(self):
        for command in ("kill -INT 12345", "kill -INT -- -4242", "pgrep -x python3", "ps -o pgid= --ppid 77",
                        "ps aux | awk -v p=\"$P\" 'index($0,p) && !/awk/'", "pkill -x python3"):
            self.passed(command)

    def test_an_option_value_is_not_read_as_flags(self):
        for command in ("pkill -ufoo bar", "pkill -u foo bar", "pgrep -Fbuild/foo.pid", "pgrep -d, -x foo",
                        "pkill -SIGTERM -x foo"):
            self.passed(command)
        for command in ("pkill -fu foo bar", "pkill -u foo -f bar", "pgrep -u foo -lf bar"):
            self.refused(command, 4)


class TestGuard5Rebase(GuardCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.task = os.path.join(cls.tmp, "task-repo")
        cls.scratch = os.path.join(cls.tmp, "scratch-repo")
        for repo, branch in ((cls.task, "task/example-slug"), (cls.scratch, "scratch")):
            os.mkdir(repo)
            git(repo, "init", "-q")
            git(repo, "commit", "-q", "--allow-empty", "-m", "init")
            git(repo, "checkout", "-q", "-b", branch)
        git(cls.scratch, "branch", "task/x")
        with open(os.path.join(cls.task, "notes.txt"), "w") as fh:
            fh.write("a file a checkout may name\n")
        # Task branches whose own config makes a plain git pull rebase.
        cls.cfg_pull, cls.cfg_branch = os.path.join(cls.tmp, "cfg-pull"), os.path.join(cls.tmp, "cfg-branch")
        for repo, key, value in ((cls.cfg_pull, "pull.rebase", "true"),
                                 (cls.cfg_branch, "branch.task/example-slug.rebase", "merges")):
            os.mkdir(repo)
            git(repo, "init", "-q")
            git(repo, "commit", "-q", "--allow-empty", "-m", "init")
            git(repo, "checkout", "-q", "-b", "task/example-slug")
            git(repo, "config", key, value)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def test_rebase_on_a_task_branch_refused(self):
        self.refused("git rebase origin/main", 5, cwd=self.task)
        self.refused("git -C %s rebase main" % self.task, 5, cwd=self.tmp)
        self.refused("cd %s && git rebase main" % self.task, 5, cwd=self.tmp)
        self.refused("git rebase main task/example-slug", 5, cwd=self.scratch)
        self.refused("git rebase --onto main main~1 task/other", 5, cwd=self.scratch)

    def test_pull_with_rebase_on_a_task_branch_refused(self):
        self.refused("git pull --rebase", 5, cwd=self.task)
        self.refused("git pull -r origin main", 5, cwd=self.task)
        self.refused("git pull --rebase=merges", 5, cwd=self.task)
        self.passed("git pull --no-rebase origin main", cwd=self.task)

    def test_a_pull_that_rebases_by_config_on_a_task_branch_refused(self):
        hermetic = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
        for command, cwd in (("git checkout task/x && git -c pull.rebase=true pull origin main", self.scratch),
                             ("git -c pull.rebase=true pull origin main", self.task),
                             ("git -c pull.rebase pull origin main", self.task),
                             ("git -c branch.task/example-slug.rebase=interactive pull", self.task),
                             ("git pull origin main", self.cfg_pull), ("git pull", self.cfg_branch),
                             ("git -C %s pull" % self.cfg_pull, self.scratch)):
            self.refused(command, 5, cwd=cwd, env=hermetic)
        host_config = os.path.join(self.tmp, "host.gitconfig")
        with open(host_config, "w") as fh:
            fh.write("[pull]\n\trebase = true\n")
        self.refused("git pull origin main", 5, cwd=self.task, env=dict(hermetic, GIT_CONFIG_GLOBAL=host_config))
        for command, cwd in (("git pull origin main", self.task), ("git -c pull.rebase=false pull origin main", self.task),
                             ("git pull --no-rebase origin main", self.cfg_pull),
                             ("git -c pull.rebase=false pull", self.cfg_pull),
                             ("git -c pull.rebase=true pull origin main", self.scratch),
                             ('cd "$UNKNOWN_DIR" && git pull', self.task)):
            self.passed(command, cwd=cwd, env=hermetic)

    def test_an_unreadable_branch_fails_closed(self):
        self.refused("git -C %s rebase main" % os.path.join(self.tmp, "missing"), 5, cwd=self.tmp)
        self.refused('git -C "$NO_SUCH_VARIABLE_HERE" rebase main', 5, cwd=self.tmp)
        self.refused("ssh kit-host 'cd repo && git rebase main'", 5)

    def test_a_branch_switch_earlier_in_the_command_is_followed(self):
        for command in ("git checkout -q task/x 2>/dev/null; git rebase main", "git switch task/x && git pull --rebase",
                        "git switch -c task/new && git pull --rebase", "git checkout -b task/new main; git rebase main",
                        "git checkout -t origin/task/x && git rebase origin/main",
                        "git -C %s checkout task/x && cd %s && git rebase main" % (self.scratch, self.scratch)):
            self.refused(command, 5, cwd=self.scratch)
        self.passed("git switch main && git pull --rebase", cwd=self.task)
        self.passed("git checkout --detach && git rebase main", cwd=self.task)
        self.passed("git switch scratch && git rebase main", cwd=self.scratch)

    def test_a_switch_the_guard_cannot_place_fails_closed(self):
        self.refused("git checkout - && git rebase main", 5, cwd=self.scratch)
        self.refused("git -C %s checkout main; git rebase main" % self.task, 5, cwd=self.scratch)
        self.refused("git checkout notes.txt; git rebase main", 5, cwd=self.task)
        self.refused("git checkout -- notes.txt && git rebase main", 5, cwd=self.task)

    def test_abort_quit_other_branches_and_merges_pass(self):
        self.passed("git rebase --abort", cwd=self.task)
        self.passed("git rebase --quit", cwd=self.task)
        self.passed("git rebase main", cwd=self.scratch)
        self.passed("git merge origin/main", cwd=self.task)


class TestGuard6GlobRm(GuardCase):
    def warned(self, command, **kw):
        rc, out, err = run_guard(command, **kw)
        self.assertEqual(rc, 0, err)
        doc = json.loads(out)
        self.assertEqual(list(doc), ["hookSpecificOutput"])
        spec = doc["hookSpecificOutput"]
        self.assertEqual(spec["hookEventName"], "PreToolUse")
        self.assertNotIn("permissionDecision", spec)
        self.assertIn("guard 6", spec["additionalContext"])
        self.assertIn("Delete by exact name, in your own folder", spec["additionalContext"])

    def test_unquoted_wildcards_warn(self):
        for command in ("rm -f *.txt", "rm -rf build/*", "rm out_?.log", "cd x && rm -f *.json",
                        'rm -rf "$DIR"/*'):
            self.warned(command)

    def test_exact_names_and_quoted_wildcards_are_silent(self):
        self.passed("rm -f a.txt b.txt")
        self.passed('rm -rf "dir with * quoted"')

    def test_the_session_scratch_folder_is_exempt(self):
        scratch = tempfile.mkdtemp()
        try:
            self.passed("rm -f %s/*.txt" % scratch, scratch=scratch)
            self.passed("cd %s && rm -rf out/*" % scratch, scratch=scratch)
            self.warned("rm -f %s/*.txt" % scratch, scratch=scratch + "-other")
        finally:
            shutil.rmtree(scratch)


class TestNoFalsePositives(GuardCase):
    """Commands the package's skills and everyday work run; every one must pass silently."""

    CORPUS = (
        "git status --porcelain",
        "git worktree add ../wt/example-slug -b task/example-slug origin/main",
        "git worktree remove ../wt/example-slug",
        "git clone --local . ../scratch/clone && git -C ../scratch/clone remote set-url --push origin /nonexistent",
        "git fetch origin && git merge origin/main",
        "git push -u origin task/example-slug",
        "git commit -F - <<'EOF'\nfix(strafer_lab): keep the last frame (it's the anchor)\n\n"
        "The cursor's \"end\" clamp holds; see the test's 'tail' case.\nEOF",
        "git commit -m \"$(cat <<'EOF'\ndocs: say what it's for\n\nBody with 'quotes' and (parens).\nEOF\n)\"",
        "python3 -c \"import sys; print(sys.version.split()[0], 'ok')\"",
        "python -P -c 'import strafer_lab, sys; print(strafer_lab.__file__)'",
        "for f in a b c; do\n  echo \"$f\"\ndone",
        "gh pr view 12 --json body -q .body | grep -c 'one-line phrase'",
        "gh api --method GET repos/{owner}/{repo}/pulls/12/comments --paginate",
        "gh pr view 12 --comments",
        "gh pr merge 12 --merge",
        "gh api -X PATCH repos/{owner}/{repo}/pulls/12 -f base=main",
        "gh pr checks 12",
        "systemd-run --user --unit=kit-suite -p WorkingDirectory=$PWD -- "
        "$ISAACLAB -p source/strafer_lab/run_tests.py noise_models",
        "make docs-check TASKS_CLONE=../Sim2RealLab-Tasks ARTIFACTS_CLONE=../Sim2RealLab-Artifacts",
        "make test-claude",
        "CUDA_VISIBLE_DEVICES= make test-lab-pure",
        "$ISAACLAB -p source/strafer_lab/run_tests.py env",
        "nvidia-smi --query-gpu=memory.used --format=csv && free -h",
        "ps -o pgid= --ppid 4242",
        "kill -INT -- -4242",
        "journalctl --user -u kit-suite --no-pager | tail -50",
        "ls /dev/shm | grep -c carb",
        "python3 -m pytest source/strafer_lab/tests/ -q",
        "source env_setup.sh && $STRAFER_ISAACLAB_PYTHON -m pytest source/strafer_lab/tests/navigation -q",
        "tools/kit_boot_watchdog.sh --log logs/env.log -- $ISAACLAB -p -m pytest "
        "source/strafer_lab/test_sim/env --junit-xml=source/strafer_lab/test_results_env.xml",
        "grep -rn \"Generated with\" docs/",
        "git log --oneline -20 && git diff --cached --stat",
        "rm -f build/out.json",
        "python3 tools/check_transient_refs.py --list | tail -12",
        "docker compose -f source/strafer_ros/deploy/docker-compose.yml config --services",
        "awk -v p=\"$PAT\" 'index($0,p) && !/awk/' <(ps -eo pid,args)",
        "git rebase --abort",
        "cd source/strafer_lab && python -m pytest tests/navigation -q",
        "echo \"it's a \\\"quoted\\\" (paren) test\" | wc -c",
        "git -C ../Sim2RealLab-Tasks show refs/remotes/origin/main:README.md | head",
        "ros2 param get /d555/camera depth_module.emitter_enabled",
        "git show HEAD --stat",
        "make down",
    )

    # Commands that name a body or title file, run where the files exist, as after the Write tool made them.
    WITH_FILES = (
        "gh pr create --base main --head task/example-slug --title \"Fix x\" --body-file body.md",
        "gh api -X PATCH repos/{owner}/{repo}/pulls/12 -F body=@body.md",
        "gh api -X PATCH repos/{owner}/{repo}/pulls/12 -f \"title=$(tr -d '\\n' < title.txt)\"",
        "git commit -F msg.txt",
    )

    def test_corpus_passes(self):
        for command in self.CORPUS:
            self.passed(command)

    def test_commands_naming_files_pass_where_the_files_exist(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        for name, text in (("body.md", "## Summary\nThe change.\n"), ("title.txt", "Fix x\n"),
                           ("msg.txt", "fix(x): y\n")):
            with open(os.path.join(tmp, name), "w") as fh:
                fh.write(text)
        for command in self.WITH_FILES:
            self.passed(command, cwd=tmp)


class TestPackageCommandsPass(GuardCase):
    """Every command block the package teaches passes the guard, with its <placeholders> filled in: a file's
    (a name with an extension, such as <body.md>) by a clean file that exists, as the procedure writes it
    first; any other by x. A block whose first line is '# in Sim2RealLab-...' runs in that repository, on
    main: it runs in a scratch one."""

    def blocks(self, clean_file):
        out = subprocess.run(["git", "-C", ROOT, "ls-files", "CLAUDE.md", ".claude"], stdout=subprocess.PIPE,
                             check=True).stdout.decode().split()
        for rel in (p for p in out if p.endswith(".md")):
            with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
                text = fh.read()
            for m in re.finditer(r"(?m)^\s*```(?:bash|sh)?\s*\n(.*?)^\s*```\s*$", text, re.S):
                yield rel, re.sub(r"<[^<>\s]+>", lambda ph: clean_file if re.match(r"<[\w-]+\.\w+>$", ph.group())
                                  else "x", m.group(1))

    def test_blocks_pass(self):
        other = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, other)
        git(other, "init", "-q")
        clean_file = os.path.join(other, "clean.md")
        with open(clean_file, "w") as fh:
            fh.write("## Summary\nThe change.\n")
        count = 0
        for rel, block in self.blocks(clean_file):
            count += 1
            cwd = other if re.match(r"\s*#\s*in\s+Sim2RealLab-", block) else ROOT
            rc, out, err = run_guard(block, cwd=cwd)
            self.assertEqual((rc, out), (0, ""), "%s: a command block the guard stops:\n%s\n%s" % (rel, block, err))
        self.assertGreater(count, 0)


class TestPackageTextsPassGuard1(GuardCase):
    """A commit or PR body that quotes the package's own text never trips guard 1."""

    def texts(self):
        out = subprocess.run(["git", "-C", ROOT, "ls-files", "CLAUDE.md", ".claude", ".github"],
                             stdout=subprocess.PIPE, check=True).stdout.decode().split()
        return [p for p in out if p.endswith(".md")]

    def test_package_markdown_as_a_message_and_a_body(self):
        for rel in self.texts():
            path = os.path.join(ROOT, rel)
            with open(path, encoding="utf-8") as fh:
                text = fh.read()
            self.passed("git commit -F - <<'GUARD_TEST_END'\ndocs: quote\n\n%s\nGUARD_TEST_END" % text)
            self.passed("gh pr create --title t --body-file %s" % path)

    def test_this_branchs_commit_texts(self):
        for message in (
                "build(make): add test-claude; rename the test-dgx umbrella to test-sim\n\n"
                "The Claude Code package gets its own Kit-free suite.",
                "feat(claude): add the Bash guard and its test\n\nGuard 1 refuses an attribution trailer, a "
                "session trailer or link, or a generated-with footer in a commit message or PR body."):
            self.passed("git commit -F - <<'EOF'\n%s\nEOF" % message)


class TestFailClosedHookCommand(unittest.TestCase):
    """The committed hook command, run as Claude Code runs a shell-form hook: sh -c, CLAUDE_PROJECT_DIR set."""

    @classmethod
    def setUpClass(cls):
        with open(os.path.join(ROOT, ".claude", "settings.json")) as fh:
            settings = json.load(fh)
        cls.command = settings["hooks"]["PreToolUse"][0]["hooks"][0]["command"]

    def project(self, script_text=None, copy_guard=False):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        hooks = os.path.join(tmp, ".claude", "hooks")
        os.makedirs(hooks)
        if copy_guard:
            shutil.copy(GUARD, os.path.join(hooks, "guard_bash.py"))
        elif script_text is not None:
            with open(os.path.join(hooks, "guard_bash.py"), "w") as fh:
                fh.write(script_text)
        return tmp

    def hook(self, project, command="true", tool="Bash", raw=None, path=None):
        env = dict(os.environ, CLAUDE_PROJECT_DIR=project)
        if path is not None:
            env["PATH"] = path
        data = raw if raw is not None else json.dumps({"tool_name": tool, "tool_input": {"command": command},
                                                       "cwd": project})
        return subprocess.run(["/bin/sh", "-c", self.command], input=data.encode(), env=env, cwd=project,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60).returncode

    def test_missing_script_blocks(self):
        self.assertEqual(self.hook(self.project()), 2)

    def test_script_that_raises_blocks(self):
        self.assertEqual(self.hook(self.project("raise RuntimeError('broken guard')\n")), 2)

    def test_missing_interpreter_blocks(self):
        empty = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, empty)
        self.assertEqual(self.hook(self.project(copy_guard=True), path=empty), 2)

    def test_malformed_input_blocks(self):
        self.assertEqual(self.hook(self.project(copy_guard=True), raw="{"), 2)

    def test_the_guard_through_the_hook(self):
        project = self.project(copy_guard=True)
        self.assertEqual(self.hook(project, "true"), 0)
        self.assertEqual(self.hook(project, "gh pr comment 1 --body x"), 2)
        self.assertEqual(self.hook(project, "gh pr comment 1 --body x", tool="Read"), 0)


class TestInstallTarget(unittest.TestCase):
    """make claude-guard-install checks the copy before it lands and edits no settings."""

    def make(self, repo, home, ref):
        env = {k: v for k, v in os.environ.items() if k not in ("MAKEFLAGS", "MAKELEVEL", "MFLAGS")}
        env["HOME"] = home
        return subprocess.run(["make", "--no-print-directory", "-f", os.path.join(ROOT, "Makefile"), "-C", repo,
                               "claude-guard-install", "GUARD_REF=" + ref], stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, env=env, timeout=120)

    def test_install_checks_then_renames_into_place(self):
        tmp = tempfile.mkdtemp()
        try:
            repo, home = os.path.join(tmp, "repo"), os.path.join(tmp, "home")
            os.makedirs(os.path.join(repo, ".claude", "hooks"))
            os.mkdir(home)
            shutil.copy(GUARD, os.path.join(repo, ".claude", "hooks", "guard_bash.py"))
            git(repo, "init", "-q")
            git(repo, "add", ".")
            git(repo, "commit", "-q", "-m", "guard")
            git(repo, "tag", "good")
            with open(os.path.join(repo, ".claude", "hooks", "guard_bash.py"), "w") as fh:
                fh.write("import sys\nsys.exit(0)\n")
            git(repo, "commit", "-q", "-am", "a guard that lets everything through")
            git(repo, "tag", "lax")

            dest = os.path.join(home, ".claude", "hooks", "guard_bash.py")
            p = self.make(repo, home, "good")
            out = p.stdout.decode()
            self.assertEqual(p.returncode, 0, out)
            with open(dest, "rb") as fh:
                installed = fh.read()
            with open(GUARD, "rb") as fh:
                self.assertEqual(installed, fh.read())
            self.assertIn(hashlib.sha256(installed).hexdigest(), out)
            self.assertIn("missing script -> 2", out)

            p = self.make(repo, home, "lax")
            self.assertNotEqual(p.returncode, 0, p.stdout.decode())
            with open(dest, "rb") as fh:
                self.assertEqual(fh.read(), installed, "a copy that failed its check replaced the installed one")
            self.assertEqual(sorted(os.listdir(os.path.dirname(dest))), ["guard_bash.py"])
            self.assertEqual(sorted(os.listdir(os.path.join(home, ".claude"))), ["hooks"])
        finally:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
