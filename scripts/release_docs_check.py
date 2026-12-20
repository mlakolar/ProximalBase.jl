#!/usr/bin/env python3
"""Check that a pushed release tag may publish versioned documentation.

CI runs this in the release documentation job of `.github/workflows/CI.yml`
before `docs/deploy.jl` publishes `/vX.Y.Z/` and moves `/stable/`. It exits
nonzero, and the job publishes nothing, unless all of the following hold:

1. The tag is `vX.Y.Z` (no pre-release or build suffix, no leading zeros).
2. The commit is a full 40-digit lowercase SHA and is the checked-out HEAD.
3. `version` in `Project.toml` at that commit is exactly `X.Y.Z`.
4. The tag on the remote currently resolves (peeled) to that commit.
5. The commit is the tip, or an ancestor of the tip, of `release/X.Y` on
   the remote.
6. `--full-validation-runs` lists a successful manual Full validation run on
   `release/X.Y` at exactly that commit whose `Full validation verdict` job
   succeeded in release mode: its release-only step that fetches the CI
   runs of the candidate commit and its step that checks the planned cells
   both succeeded (scripts/full_validation_verdict.py then has required all
   planned cells and a successful CI.yml run on the commit).

The runs file is a JSON list of objects with `id`, `head_sha`, `head_branch`,
`event`, `conclusion`, `path`, `html_url` and `jobs` (a list of objects with
`name`, `conclusion` and `steps`, each step with `name` and `conclusion`), as
the workflow collects them from the GitHub API.

No third-party Python dependencies.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

TAG_PATTERN = re.compile(r"v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
SHA_PATTERN = re.compile(r"[0-9a-f]{40}")
FULL_VALIDATION_PATH = ".github/workflows/full-validation.yml"
VERDICT_JOB = "Full validation verdict"
RELEASE_STEP = "Fetch the CI runs of the candidate commit"
CELLS_STEP = "Check the planned cells"


class CheckError(Exception):
    pass


def release_branch(tag: str) -> str:
    """Return `release/X.Y` for the tag `vX.Y.Z`, or raise CheckError."""
    m = TAG_PATTERN.fullmatch(tag)
    if m is None:
        raise CheckError(f"tag {tag!r} is not a release tag vX.Y.Z")
    return f"release/{m[1]}.{m[2]}"


def project_version(path: Path) -> str:
    with open(path, "rb") as handle:
        version = tomllib.load(handle).get("version")
    if not isinstance(version, str):
        raise CheckError(f"{path} has no version string")
    return version


def run_rejection(run: dict, commit: str, branch: str) -> list[str]:
    """Return the reasons a Full validation run does not qualify the commit."""
    reasons = []
    if run.get("path") != FULL_VALIDATION_PATH:
        reasons.append(f"workflow path {run.get('path')!r} is not {FULL_VALIDATION_PATH}")
    if run.get("head_sha") != commit:
        reasons.append(f"head_sha {run.get('head_sha')!r} is not {commit}")
    if run.get("head_branch") != branch:
        reasons.append(f"head_branch {run.get('head_branch')!r} is not {branch}")
    if run.get("event") != "workflow_dispatch":
        reasons.append(f"event {run.get('event')!r} is not workflow_dispatch")
    if run.get("conclusion") != "success":
        reasons.append(f"conclusion {run.get('conclusion')!r} is not success")
    verdicts = [job for job in run.get("jobs") or [] if job.get("name") == VERDICT_JOB]
    if len(verdicts) != 1:
        reasons.append(f"it has {len(verdicts)} {VERDICT_JOB!r} jobs, not one")
        return reasons
    verdict = verdicts[0]
    if verdict.get("conclusion") != "success":
        reasons.append(f"{VERDICT_JOB!r} concluded {verdict.get('conclusion')!r}")
    steps = {}
    for step in verdict.get("steps") or []:
        steps.setdefault(step.get("name"), []).append(step.get("conclusion"))
    for name in (RELEASE_STEP, CELLS_STEP):
        if steps.get(name) != ["success"]:
            reasons.append(f"verdict step {name!r} concluded {steps.get(name)!r}, not ['success'] (release mode)")
    return reasons


def check_full_validation(runs: list, commit: str, branch: str) -> str:
    """Return the URL of a qualifying run, or raise CheckError with every rejection."""
    if not isinstance(runs, list):
        raise CheckError("the Full validation runs file is not a JSON list")
    rejections = []
    for run in runs:
        reasons = run_rejection(run, commit, branch)
        if not reasons:
            return run.get("html_url") or f"run {run.get('id')}"
        rejections.append(f"run {run.get('id')}: " + "; ".join(reasons))
    detail = "".join(f"\n  - {r}" for r in rejections) or " (no runs listed)"
    raise CheckError(
        f"no successful release-mode Full validation run on {branch} at {commit}:{detail}"
    )


def git(*args: str, cwd: Path) -> str:
    result = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        raise CheckError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


def remote_tag_commit(repo: Path, remote: str, tag: str) -> str:
    """Return the commit the remote tag resolves to (the peeled entry for an annotated tag)."""
    out = git("ls-remote", "--tags", remote, f"refs/tags/{tag}", f"refs/tags/{tag}^{{}}", cwd=repo)
    refs = {}
    for line in out.splitlines():
        sha, ref = line.split("\t")
        refs[ref] = sha
    peeled = refs.get(f"refs/tags/{tag}^{{}}") or refs.get(f"refs/tags/{tag}")
    if peeled is None:
        raise CheckError(f"tag {tag} does not exist on {remote}")
    return peeled


def is_on_branch(repo: Path, remote: str, branch: str, commit: str) -> str:
    """Fetch the remote branch tip; return it if the commit is that tip or its ancestor."""
    git("fetch", "--no-tags", remote, f"refs/heads/{branch}", cwd=repo)
    tip = git("rev-parse", "FETCH_HEAD", cwd=repo).strip()
    result = subprocess.run(["git", "merge-base", "--is-ancestor", commit, tip], cwd=repo)
    if result.returncode != 0:
        raise CheckError(f"{commit} is not on {remote}/{branch} (tip {tip})")
    return tip


def check(tag: str, commit: str, repo: Path, project: Path, remote: str, runs: list) -> list[str]:
    """Run every check; return the lines of a passing report or raise CheckError."""
    branch = release_branch(tag)
    if not SHA_PATTERN.fullmatch(commit):
        raise CheckError(f"commit {commit!r} is not a 40-digit lowercase hexadecimal SHA")
    head = git("rev-parse", "HEAD", cwd=repo).strip()
    if head != commit:
        raise CheckError(f"the checkout is at {head}, not {commit}")
    version = project_version(project)
    if version != tag[1:]:
        raise CheckError(f"Project.toml version {version!r} does not match tag {tag}")
    tagged = remote_tag_commit(repo, remote, tag)
    if tagged != commit:
        raise CheckError(f"tag {tag} on {remote} resolves to {tagged}, not {commit}")
    tip = is_on_branch(repo, remote, branch, commit)
    url = check_full_validation(runs, commit, branch)
    return [
        f"- tag `{tag}` resolves to `{commit}` on `{remote}`",
        f"- `Project.toml` version is `{version}`",
        f"- `{commit}` is on `{branch}` (tip `{tip}`)",
        f"- release-mode Full validation: {url}",
    ]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tag", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--project", type=Path, default=Path("Project.toml"))
    parser.add_argument("--remote", default="origin")
    parser.add_argument("--full-validation-runs", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args(argv)
    try:
        runs = json.loads(args.full_validation_runs.read_text())
        lines = check(args.tag, args.commit, args.repo, args.project, args.remote, runs)
    except (CheckError, OSError, ValueError, tomllib.TOMLDecodeError) as err:
        message = f"Release documentation is not published: {err}"
        print(message, file=sys.stderr)
        if args.summary:
            with open(args.summary, "a") as handle:
                handle.write(f"## Release documentation\n\n{message}\n")
        return 1
    report = "## Release documentation\n\nPublication checks passed:\n\n" + "\n".join(lines) + "\n"
    print(report)
    if args.summary:
        with open(args.summary, "a") as handle:
            handle.write(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
