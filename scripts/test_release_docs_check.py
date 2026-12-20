#!/usr/bin/env python3
"""Network-free tests for the release documentation publication check."""
from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import release_docs_check as r

ENV = {
    **os.environ,
    "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
    "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid",
    "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
}


def sh(*args, cwd):
    return subprocess.run(args, cwd=cwd, env=ENV, check=True, capture_output=True, text=True).stdout.strip()


def run_record(commit, branch="release/0.6", **overrides):
    run = {
        "id": 1, "head_sha": commit, "head_branch": branch, "event": "workflow_dispatch",
        "conclusion": "success", "path": r.FULL_VALIDATION_PATH, "html_url": "https://example.invalid/run/1",
        "jobs": [
            {"name": "Plan", "conclusion": "success", "steps": []},
            {"name": r.VERDICT_JOB, "conclusion": "success", "steps": [
                {"name": "Require the plan", "conclusion": "success"},
                {"name": r.RELEASE_STEP, "conclusion": "success"},
                {"name": r.CELLS_STEP, "conclusion": "success"},
            ]},
        ],
    }
    run.update(overrides)
    return run


class TagTests(unittest.TestCase):
    def test_release_branch(self):
        self.assertEqual(r.release_branch("v0.6.0"), "release/0.6")
        self.assertEqual(r.release_branch("v1.12.30"), "release/1.12")

    def test_rejected_tags(self):
        for tag in ("0.6.0", "v0.6", "v0.6.0-rc1", "v0.6.0+build", "v06.0.0", "v0.06.0", "v0.6.00",
                    "audit1103-2026-11-22", "v0.6.0\n", " v0.6.0", "V0.6.0", ""):
            with self.subTest(tag=tag), self.assertRaises(r.CheckError):
                r.release_branch(tag)


class FullValidationTests(unittest.TestCase):
    commit = "a" * 40

    def test_qualifying_run(self):
        self.assertEqual(r.check_full_validation([run_record(self.commit)], self.commit, "release/0.6"),
                         "https://example.invalid/run/1")

    def test_one_qualifying_run_among_others(self):
        runs = [run_record(self.commit, id=7, conclusion="failure"), run_record(self.commit, id=8)]
        r.check_full_validation(runs, self.commit, "release/0.6")

    def test_rejections(self):
        base = run_record(self.commit)
        cases = {
            "other commit": dict(head_sha="b" * 40),
            "other branch": dict(head_branch="master"),
            "scheduled": dict(event="schedule"),
            "failed": dict(conclusion="failure"),
            "other workflow": dict(path=".github/workflows/CI.yml"),
            "no jobs": dict(jobs=[]),
            "missing jobs": dict(jobs=None),
        }
        for label, overrides in cases.items():
            with self.subTest(label), self.assertRaises(r.CheckError):
                r.check_full_validation([run_record(self.commit, **overrides)], self.commit, "release/0.6")
        # A non-release mode run skips the step that fetches the CI runs.
        for step, conclusion in ((r.RELEASE_STEP, "skipped"), (r.CELLS_STEP, "failure"), (r.RELEASE_STEP, None)):
            run = copy.deepcopy(base)
            steps = run["jobs"][1]["steps"]
            if conclusion is None:
                steps[:] = [s for s in steps if s["name"] != step]
            else:
                next(s for s in steps if s["name"] == step)["conclusion"] = conclusion
            with self.subTest(step=step, conclusion=conclusion), self.assertRaises(r.CheckError):
                r.check_full_validation([run], self.commit, "release/0.6")
        failed_verdict = copy.deepcopy(base)
        failed_verdict["jobs"][1]["conclusion"] = "failure"
        duplicated = copy.deepcopy(base)
        duplicated["jobs"].append(copy.deepcopy(base["jobs"][1]))
        for run in (failed_verdict, duplicated):
            with self.assertRaises(r.CheckError):
                r.check_full_validation([run], self.commit, "release/0.6")

    def test_malformed_candidates_do_not_hide_a_qualifying_run(self):
        good = run_record(self.commit)
        bad_jobs = run_record(self.commit, id=2)
        bad_jobs["jobs"] = [None]
        malformed_steps = []
        for steps in (1, None, [None], [{"name": [], "conclusion": "success"}], [{"conclusion": "success"}]):
            bad = copy.deepcopy(good)
            bad["id"] = 3
            bad["jobs"][1]["steps"] = steps
            malformed_steps.append(bad)
        candidates = [[None, good], ["x", good], [bad_jobs, good], [run_record(self.commit, jobs="x"), good]]
        candidates += [[bad, good] for bad in malformed_steps]
        for runs in candidates:
            with self.subTest(runs=str(runs)[:40]):
                r.check_full_validation(runs, self.commit, "release/0.6")
        with self.assertRaisesRegex(r.CheckError, "not an object"):
            r.check_full_validation([None, bad_jobs], self.commit, "release/0.6")
        for bad in malformed_steps:
            with self.assertRaisesRegex(r.CheckError, "not a list of named objects"):
                r.check_full_validation([bad], self.commit, "release/0.6")

    def test_empty_and_malformed(self):
        with self.assertRaisesRegex(r.CheckError, "no runs listed"):
            r.check_full_validation([], self.commit, "release/0.6")
        with self.assertRaises(r.CheckError):
            r.check_full_validation({}, self.commit, "release/0.6")


class RepositoryTests(unittest.TestCase):
    """End-to-end checks against a local bare remote with release and development branches."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.remote = root / "remote.git"
        self.work = root / "work"
        sh("git", "init", "-q", "--bare", str(self.remote), cwd=root)
        sh("git", "init", "-q", "-b", "release/0.6", str(self.work), cwd=root)
        sh("git", "remote", "add", "origin", str(self.remote), cwd=self.work)
        self.project = self.work / "Project.toml"
        self.dev = self.commit_version("0.6.0-DEV")
        self.release = self.commit_version("0.6.0")
        self.later = self.commit_version("0.6.1-DEV")
        sh("git", "push", "-q", "origin", "release/0.6", cwd=self.work)
        sh("git", "switch", "-q", "-c", "master", self.dev, cwd=self.work)
        # A distinct message keeps this commit distinct from the release commit.
        self.master = self.commit_version("0.6.0", "0.6.0 on master")
        self.assertNotEqual(self.master, self.release)
        sh("git", "push", "-q", "origin", "master", cwd=self.work)

    def tearDown(self):
        self.tmp.cleanup()

    def commit_version(self, version, message=None):
        self.project.write_text(f'name = "ProximalBase"\nversion = "{version}"\n')
        sh("git", "add", "Project.toml", cwd=self.work)
        sh("git", "commit", "-q", "-m", message or version, cwd=self.work)
        return sh("git", "rev-parse", "HEAD", cwd=self.work)

    def at(self, commit, tag="v0.6.0", runs=None):
        sh("git", "checkout", "-q", "--detach", commit, cwd=self.work)
        runs = [run_record(commit)] if runs is None else runs
        return lambda: r.check(tag, commit, self.work, self.project, "origin", runs)

    def push_tag(self, commit, tag="v0.6.0", annotated=True):
        extra = ["-a", "-m", tag] if annotated else []
        sh("git", "tag", "-f", *extra, tag, commit, cwd=self.work)
        sh("git", "push", "-q", "-f", "origin", f"refs/tags/{tag}", cwd=self.work)

    def test_qualified_release_commit(self):
        for annotated in (True, False):
            with self.subTest(annotated=annotated):
                self.push_tag(self.release, annotated=annotated)
                lines = self.at(self.release)()
                self.assertIn(f"- tag `v0.6.0` resolves to `{self.release}` on `origin`", lines)
                self.assertTrue(any("is on `release/0.6`" in line for line in lines))

    def test_missing_tag(self):
        with self.assertRaisesRegex(r.CheckError, "does not exist"):
            self.at(self.release)()

    def test_tag_elsewhere(self):
        self.push_tag(self.later)
        with self.assertRaisesRegex(r.CheckError, "resolves to"):
            self.at(self.release)()

    def test_development_version(self):
        self.push_tag(self.dev)
        with self.assertRaisesRegex(r.CheckError, "does not match tag"):
            self.at(self.dev)()

    def test_not_on_release_branch(self):
        self.push_tag(self.master)
        with self.assertRaisesRegex(r.CheckError, "is not on origin/release/0.6"):
            self.at(self.master, runs=[run_record(self.master)])()

    def test_checkout_mismatch(self):
        self.push_tag(self.release)
        check = self.at(self.release)
        sh("git", "checkout", "-q", "--detach", self.later, cwd=self.work)
        with self.assertRaisesRegex(r.CheckError, "the checkout is at"):
            check()

    def test_abbreviated_commit(self):
        self.push_tag(self.release)
        sh("git", "checkout", "-q", "--detach", self.release, cwd=self.work)
        with self.assertRaisesRegex(r.CheckError, "40-digit"):
            r.check("v0.6.0", self.release[:12], self.work, self.project, "origin", [])

    def test_no_full_validation(self):
        self.push_tag(self.release)
        with self.assertRaisesRegex(r.CheckError, "Full validation"):
            self.at(self.release, runs=[run_record(self.dev)])()

    def publish_pages(self, subject, folder="v0.6.0"):
        """Commit a gh-pages branch with `folder` under the given subject, as Documenter would."""
        pages = Path(self.tmp.name) / "pages"
        if not pages.exists():
            sh("git", "init", "-q", "-b", "gh-pages", str(pages), cwd=self.tmp.name)
            sh("git", "remote", "add", "origin", str(self.remote), cwd=pages)
            (pages / "index.html").write_text("redirect\n")
            sh("git", "add", "index.html", cwd=pages)
            sh("git", "commit", "-q", "-m", "build based on 1234567", cwd=pages)
        if folder is not None:
            (pages / folder).mkdir(exist_ok=True)
            (pages / folder / "index.html").write_text(subject + "\n")
            sh("git", "add", folder, cwd=pages)
            sh("git", "commit", "-q", "-m", subject, cwd=pages)
        sh("git", "push", "-q", "-f", "origin", "gh-pages", cwd=pages)

    def publication(self, commit):
        sh("git", "checkout", "-q", "--detach", commit, cwd=self.work)
        return r.check_publication("v0.6.0", commit, self.work, "origin")

    def test_publication_recheck(self):
        self.push_tag(self.release)
        self.publish_pages("unused", folder=None)
        self.assertIn("absent", self.publication(self.release)[2])
        self.publish_pages(f"build based on {self.release[:9]}")
        self.assertIn("built from this commit", self.publication(self.release)[2])
        # Another commit's abbreviation, and one that names no object here.
        for other in (self.later[:9], "0000000"):
            self.publish_pages(f"build based on {other}")
            with self.subTest(other=other), self.assertRaisesRegex(r.CheckError, "already has v0.6.0 built from"):
                self.publication(self.release)
        self.publish_pages("manual edit")
        with self.assertRaisesRegex(r.CheckError, "not a documentation build"):
            self.publication(self.release)

    def test_publication_recheck_ignores_refs_named_like_the_abbreviation(self):
        self.push_tag(self.release)
        self.publish_pages(f"build based on {self.later[:9]}")
        # A local tag named like the other commit's abbreviation, pointing at this commit.
        sh("git", "tag", "-f", self.later[:9], self.release, cwd=self.work)
        with self.assertRaisesRegex(r.CheckError, "already has v0.6.0 built from"):
            self.publication(self.release)

    def test_publication_recheck_sees_a_moved_tag(self):
        self.push_tag(self.release)
        self.publish_pages("unused", folder=None)
        sh("git", "checkout", "-q", "--detach", self.release, cwd=self.work)
        self.push_tag(self.later)
        with self.assertRaisesRegex(r.CheckError, "resolves to"):
            r.check_publication("v0.6.0", self.release, self.work, "origin")
        with self.assertRaisesRegex(r.CheckError, "not a release tag"):
            r.check_publication("v0.6.0-rc1", self.release, self.work, "origin")

    def test_publication_recheck_sees_a_rewritten_branch(self):
        self.push_tag(self.release)
        self.publish_pages("unused", folder=None)
        sh("git", "push", "-q", "-f", "origin", f"{self.dev}:refs/heads/release/0.6", cwd=self.work)
        with self.assertRaisesRegex(r.CheckError, "is not on origin/release/0.6"):
            self.publication(self.release)
        sh("git", "push", "-q", "origin", ":refs/heads/release/0.6", cwd=self.work)
        with self.assertRaisesRegex(r.CheckError, "git fetch"):
            self.publication(self.release)

    def test_main_requires_one_mode(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            r.main(["--tag", "v0.6.0", "--commit", self.release])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            r.main(["--tag", "v0.6.0", "--commit", self.release, "--publication", "--full-validation-runs", "x"])

    def test_main_exit_status_and_summary(self):
        self.push_tag(self.release)
        sh("git", "checkout", "-q", "--detach", self.release, cwd=self.work)
        runs = Path(self.tmp.name) / "runs.json"
        summary = Path(self.tmp.name) / "summary.md"
        args = ["--tag", "v0.6.0", "--commit", self.release, "--repo", str(self.work),
                "--project", str(self.project), "--full-validation-runs", str(runs), "--summary", str(summary)]
        runs.write_text(json.dumps([run_record(self.release)]))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(r.main(args), 0)
        self.assertIn("Publication checks passed", summary.read_text())
        runs.write_text(json.dumps([]))
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(r.main(args), 1)
        self.assertIn("is not published", summary.read_text())
        runs.write_text("not json")
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(r.main(args), 1)


if __name__ == "__main__":
    unittest.main()
