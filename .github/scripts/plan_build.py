#!/usr/bin/env python3
"""Discover LaTeX lecture decks, resolve dependencies, and plan CI compilation."""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SHARED_LATEX_DIRS = {"preamble", "sections", "images", "assets", "style_files", "build"}

SHARED_INFRA_PREFIXES = (
    "LaTeX/preamble/",
    "LaTeX/style_files/",
    ".github/scripts/",
)
SHARED_INFRA_FILES = {
    "LaTeX/sections/cover.tex",
    "LaTeX/sections/toc.tex",
    "LaTeX/references.bib",
    ".github/workflows/lectures.yml",
}

IMAGE_EXTENSIONS = (".pdf", ".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG", ".mps", ".jb2")

# LaTeX comment stripping: match an unescaped '%' (preceded by an even number of backslashes).
COMMENT_RE = re.compile(r"((?:^|[^\\])(?:\\\\)*)%.*$")

# Match \input{...}, \include{...}, and bare \input path
INPUT_BRACE_RE = re.compile(r"\\(?:input|include)\s*\{([^}]+)\}")
INPUT_BARE_RE = re.compile(r"\\input\s+([^\s%{}\[\]]+)")

# Match figure / asset macros (supports Beamer overlays <...> and multiline [...] options)
INCLUDEGRAPHICS_RE = re.compile(
    r"\\includegraphics(?:\s*<[^>]*>)?(?:\s*\[[^\]]*\])?\s*\{([^}]+)\}",
    re.DOTALL,
)
FETCHCONVERT_RE = re.compile(
    r"\\fetchconvertimage(?:only)?\s*\{[^}]*\}\s*\{([^}]+)\}",
    re.DOTALL,
)
CONVERTIMAGE_RE = re.compile(
    r"\\convertimage\s*\{([^}]+)\}\s*\{([^}]+)\}",
    re.DOTALL,
)
FETCHIMAGE_RE = re.compile(
    r"\\fetchimage\s*\{([^}]+)\}",
    re.DOTALL,
)
INCLUDEGIF_RE = re.compile(
    r"\\includeGIF\s*\{([^}]+)\}",
    re.DOTALL,
)
PGFDECLAREIMAGE_RE = re.compile(
    r"\\pgfdeclareimage(?:\s*\[[^\]]*\])?\s*\{[^}]*\}\s*\{([^}]+)\}",
    re.DOTALL,
)
LSTINPUT_RE = re.compile(
    r"\\lstinputlisting(?:\s*\[[^\]]*\])?\s*\{([^}]+)\}",
    re.DOTALL,
)

# Macro token inside a path (e.g., \i, {\i}, \idx, \filename)
MACRO_TOKEN_RE = re.compile(r"\{\\[A-Za-z@]+\}|\\[A-Za-z@]+")

COMPARE_API_FILE_LIMIT = 300
COMPARE_API_COMMIT_LIMIT = 250
PR_API_FILE_LIMIT = 3000


@dataclass
class DeckDeps:
    course: str
    rel_to_latex: str  # e.g., Computer_Vision/01_Introduction_to_Computer_Vision_and_CNNs.tex
    repo_path: str     # e.g., LaTeX/Computer_Vision/01_Introduction_to_Computer_Vision_and_CNNs.tex
    input_files: set[str] = field(default_factory=set)
    exact_assets: set[str] = field(default_factory=set)
    glob_assets: set[str] = field(default_factory=set)
    has_dynamic_input: bool = False


def strip_latex_comments(text: str) -> str:
    """Remove LaTeX comments while preserving escaped percent signs (\\%)."""
    return "\n".join(COMMENT_RE.sub(r"\1", line) for line in text.splitlines())


def discover_courses(repo_root: Path) -> dict[str, list[str]]:
    """Return {course_name: [rel_to_latex_tex_paths...]} sorted deterministically."""
    latex_root = repo_root / "LaTeX"
    courses: dict[str, list[str]] = {}
    if not latex_root.is_dir():
        return courses
    for entry in sorted(latex_root.iterdir(), key=lambda p: p.name):
        if not entry.is_dir() or entry.name in SHARED_LATEX_DIRS or entry.name.startswith("."):
            continue
        decks = sorted(
            f"{entry.name}/{tex.name}"
            for tex in entry.iterdir()
            if tex.is_file() and tex.suffix == ".tex"
        )
        if decks:
            courses[entry.name] = decks
    return courses


def _add_asset_pattern(raw_arg: str, deck: DeckDeps) -> None:
    arg = raw_arg.strip()
    if not arg or "#" in arg:
        return
    if arg.startswith(("http://", "https://")):
        return

    while arg.startswith("./"):
        arg = arg[2:]

    if MACRO_TOKEN_RE.search(arg):
        glob_str = MACRO_TOKEN_RE.sub("*", arg)
        glob_str = re.sub(r"\*+", "*", glob_str)
        repo_glob = f"LaTeX/{glob_str}" if not glob_str.startswith("LaTeX/") else glob_str
        deck.glob_assets.add(repo_glob)
        tail = repo_glob.rsplit("/", 1)[-1]
        if "." not in tail:
            deck.glob_assets.add(f"{repo_glob}.*")
        return

    repo_path = f"LaTeX/{arg}" if not arg.startswith("LaTeX/") else arg
    deck.exact_assets.add(repo_path)
    tail = repo_path.rsplit("/", 1)[-1]
    if "." not in tail:
        for ext in IMAGE_EXTENSIONS:
            deck.exact_assets.add(f"{repo_path}{ext}")


def _resolve_input_candidates(raw_arg: str, repo_root: Path) -> tuple[list[str], Path | None]:
    """Resolve an \\input / \\include target relative to LaTeX/."""
    arg = raw_arg.strip()
    while arg.startswith("./"):
        arg = arg[2:]

    candidates_rel: list[str] = []
    if arg.endswith(".tex"):
        candidates_rel.append(f"LaTeX/{arg}")
    else:
        candidates_rel.append(f"LaTeX/{arg}")
        candidates_rel.append(f"LaTeX/{arg}.tex")

    existing: Path | None = None
    for rel in candidates_rel:
        p = repo_root / rel
        if p.is_file():
            existing = p
            break
    if existing is None and arg.startswith("LaTeX/"):
        p = repo_root / arg
        if p.is_file():
            existing = p
    return candidates_rel, existing


def build_deck_deps(repo_root: Path, course: str, deck_rel: str) -> DeckDeps:
    """Recursively trace all \\input files and image/asset patterns for a deck."""
    repo_path = f"LaTeX/{deck_rel}"
    deps = DeckDeps(course=course, rel_to_latex=deck_rel, repo_path=repo_path)
    deps.input_files.add(repo_path)

    visited: set[Path] = set()
    stack: list[Path] = [repo_root / repo_path]

    while stack:
        current = stack.pop()
        if current in visited or not current.is_file():
            continue
        visited.add(current)

        # Avoid recursing into preamble/ or style_files/ (covered by SHARED_INFRA)
        rel_str = current.relative_to(repo_root).as_posix()
        if rel_str.startswith(("LaTeX/preamble/", "LaTeX/style_files/")):
            continue

        try:
            raw_text = current.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        clean = strip_latex_comments(raw_text)

        for regex in (
            INCLUDEGRAPHICS_RE,
            FETCHCONVERT_RE,
            FETCHIMAGE_RE,
            INCLUDEGIF_RE,
            PGFDECLAREIMAGE_RE,
            LSTINPUT_RE,
        ):
            for match in regex.finditer(clean):
                _add_asset_pattern(match.group(1), deps)

        for match in CONVERTIMAGE_RE.finditer(clean):
            _add_asset_pattern(match.group(1), deps)
            _add_asset_pattern(match.group(2), deps)

        input_args: list[str] = []
        for match in INPUT_BRACE_RE.finditer(clean):
            input_args.append(match.group(1).strip())
        for match in INPUT_BARE_RE.finditer(clean):
            arg = match.group(1).strip()
            if not arg.startswith("{"):
                input_args.append(arg)

        for arg in input_args:
            if not arg or "#" in arg:
                continue
            if MACRO_TOKEN_RE.search(arg) or "\\" in arg:
                deps.has_dynamic_input = True
                continue
            candidates, resolved = _resolve_input_candidates(arg, repo_root)
            for cand in candidates:
                deps.input_files.add(cand)
            if resolved is not None and resolved not in visited:
                stack.append(resolved)

    return deps


def is_shared_infra(path: str) -> bool:
    """Return True if a changed repo path affects all lecture decks."""
    if path in SHARED_INFRA_FILES:
        return True
    for prefix in SHARED_INFRA_PREFIXES:
        if path.startswith(prefix):
            return True
    if path.startswith("LaTeX/") and path.count("/") == 1:
        if path.endswith((".sty", ".cls")):
            return True
    return False


def github_api_get(url: str, token: str | None) -> tuple[int, Any]:
    """Perform a GitHub REST API GET request using stdlib urllib."""
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "KAUST-Academy-Lectures-CI",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read().decode("utf-8")
            return resp.status, json.loads(body) if body else None
    except urllib.error.HTTPError as exc:
        try:
            err_body = exc.read().decode("utf-8")
            parsed = json.loads(err_body) if err_body else None
        except Exception:
            parsed = None
        return exc.code, parsed


def fetch_pr_changed_files(
    repo: str, pr_number: int, token: str | None
) -> tuple[list[str], bool, str]:
    """Return (changed_paths, truncated_or_error, detail)."""
    changed: list[str] = []
    page = 1
    while True:
        url = f"https://api.github.com/repos/{repo}/pulls/{pr_number}/files?per_page=100&page={page}"
        status, data = github_api_get(url, token)
        if status != 200 or not isinstance(data, list):
            return [], True, f"PR files API returned HTTP {status}; falling back to full build"
        if not data:
            break
        for item in data:
            fn = item.get("filename")
            if fn:
                changed.append(fn)
            prev = item.get("previous_filename")
            if prev:
                changed.append(prev)
        if len(changed) >= PR_API_FILE_LIMIT:
            return (
                changed,
                True,
                f"PR changed >= {PR_API_FILE_LIMIT} files (GitHub API cap); falling back to full build",
            )
        if len(data) < 100:
            break
        page += 1
    return sorted(set(changed)), False, f"PR #{pr_number} changed {len(set(changed))} file(s)"


def fetch_rolling_release_info(
    repo: str, rolling_tag: str, token: str | None
) -> tuple[bool, set[str], list[dict[str, Any]]]:
    """Return (exists, asset_names, raw_assets) for the rolling release."""
    encoded = urllib.parse.quote(rolling_tag, safe="")
    url = f"https://api.github.com/repos/{repo}/releases/tags/{encoded}"
    status, data = github_api_get(url, token)
    if status != 200 or not isinstance(data, dict):
        return False, set(), []
    assets = data.get("assets") or []
    names = {a["name"] for a in assets if "name" in a}
    return True, names, assets


def fetch_compare_changed_files(
    repo: str, base_ref: str, head_sha: str, token: str | None
) -> tuple[list[str], str, bool, str]:
    """Return (changed_paths, compare_status, fallback_full, detail)."""
    base_q = urllib.parse.quote(base_ref, safe="")
    head_q = urllib.parse.quote(head_sha, safe="")
    url = f"https://api.github.com/repos/{repo}/compare/{base_q}...{head_q}"
    status, data = github_api_get(url, token)
    if status != 200 or not isinstance(data, dict):
        return (
            [],
            "missing",
            True,
            f"Compare API ({base_ref}...{head_sha[:7]}) returned HTTP {status}; running full build",
        )

    cmp_status = data.get("status", "unknown")
    total_commits = int(data.get("total_commits", 0))
    files = data.get("files") or []

    if cmp_status == "identical":
        return [], "identical", False, f"{base_ref} is already at {head_sha[:7]}"
    if cmp_status != "ahead":
        return (
            [],
            cmp_status,
            True,
            f"Compare status is '{cmp_status}' (non-fast-forward/diverged); running full build",
        )
    if total_commits > COMPARE_API_COMMIT_LIMIT:
        return (
            [],
            cmp_status,
            True,
            f"Compare spans {total_commits} commits (> {COMPARE_API_COMMIT_LIMIT}); running full build",
        )
    if len(files) >= COMPARE_API_FILE_LIMIT:
        return (
            [],
            cmp_status,
            True,
            f"Compare returned {len(files)} files (>= {COMPARE_API_FILE_LIMIT} API cap); running full build",
        )

    changed: set[str] = set()
    for item in files:
        fn = item.get("filename")
        if fn:
            changed.add(fn)
        prev = item.get("previous_filename")
        if prev:
            changed.add(prev)
    return (
        sorted(changed),
        cmp_status,
        False,
        f"Compare {base_ref}...{head_sha[:7]}: {total_commits} commit(s), {len(changed)} file(s)",
    )


def map_changed_files_to_decks(
    changed_files: list[str],
    courses: dict[str, list[str]],
    all_deps: dict[str, DeckDeps],
) -> tuple[bool, str, dict[str, set[str]], set[str]]:
    """Map changed repo paths to affected decks and affected courses.

    Returns:
      (full_rebuild, reason, affected_decks_by_course, deleted_or_course_level_courses)
    """
    for path in changed_files:
        if is_shared_infra(path):
            return True, f"Shared infrastructure changed: {path}", {}, set()

    affected_decks: dict[str, set[str]] = {}
    affected_courses_extra: set[str] = set()
    any_section_changed = any(p.startswith("LaTeX/sections/") for p in changed_files)

    if any_section_changed:
        for deck_rel, deps in all_deps.items():
            if deps.has_dynamic_input:
                affected_decks.setdefault(deps.course, set()).add(deck_rel)

    for path in changed_files:
        if not path.startswith("LaTeX/"):
            continue

        parts = path.split("/")
        if (
            len(parts) == 3
            and parts[1] not in SHARED_LATEX_DIRS
            and parts[2].endswith(".tex")
        ):
            course_name = parts[1]
            deck_rel = f"{parts[1]}/{parts[2]}"
            if deck_rel in all_deps:
                affected_decks.setdefault(course_name, set()).add(deck_rel)
            elif course_name in courses:
                affected_courses_extra.add(course_name)
            continue

        for deck_rel, deps in all_deps.items():
            matched = False
            if path in deps.input_files or path in deps.exact_assets:
                matched = True
            else:
                for pat in deps.glob_assets:
                    if fnmatch.fnmatchcase(path, pat):
                        matched = True
                        break
            if matched:
                affected_decks.setdefault(deps.course, set()).add(deck_rel)

    return False, "", affected_decks, affected_courses_extra


def detect_source_date_epoch(repo_root: Path, explicit: int | None) -> int:
    if explicit is not None:
        return int(explicit)
    res = subprocess.run(
        ["git", "log", "-1", "--format=%ct"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    return int(res.stdout.strip())


def detect_head_sha(repo_root: Path, explicit: str | None) -> str:
    if explicit:
        return explicit.strip()
    res = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def parse_bool(val: str | bool) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"1", "true", "yes", "y", "on"}


def write_github_outputs(path: Path, outputs: dict[str, str]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        for key, value in outputs.items():
            if "\n" in value:
                delim = "__PLAN_EOF__"
                fh.write(f"{key}<<{delim}\n{value}\n{delim}\n")
            else:
                fh.write(f"{key}={value}\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=".", type=Path)
    parser.add_argument("--mode", required=True, choices=["pr", "rolling", "tag", "build_only"])
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    parser.add_argument("--head-sha", default="")
    parser.add_argument("--pr-number", type=int, default=None)
    parser.add_argument("--rolling-tag", default="rolling")
    parser.add_argument("--release-tag", default="")
    parser.add_argument("--create-tag", default="false")
    parser.add_argument("--force-full", default="false")
    parser.add_argument("--courses", default="")
    parser.add_argument("--source-date-epoch", type=int, default=None)
    parser.add_argument("--out-plan", default="build/plan.json", type=Path)
    parser.add_argument("--github-output", default=os.environ.get("GITHUB_OUTPUT", ""))
    parser.add_argument("--changed-files-file", type=Path, default=None)
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    head_sha = detect_head_sha(repo_root, args.head_sha)
    source_date_epoch = detect_source_date_epoch(repo_root, args.source_date_epoch)
    force_full = parse_bool(args.force_full)
    create_tag = parse_bool(args.create_tag)

    courses = discover_courses(repo_root)
    if not courses:
        print("Error: No lecture courses found under LaTeX/", file=sys.stderr)
        return 1

    all_course_names = sorted(courses.keys())
    all_deps: dict[str, DeckDeps] = {}
    for course_name, deck_list in courses.items():
        for deck_rel in deck_list:
            all_deps[deck_rel] = build_deck_deps(repo_root, course_name, deck_rel)

    explicit_courses = [c.strip() for c in args.courses.split(",") if c.strip()]
    if explicit_courses:
        unknown = [c for c in explicit_courses if c not in courses]
        if unknown:
            print(
                f"Error: Unknown course(s) requested: {', '.join(unknown)}. "
                f"Available: {', '.join(all_course_names)}",
                file=sys.stderr,
            )
            return 1

    full_rebuild = False
    reason = ""
    changed_files: list[str] = []
    existing_rolling_assets: set[str] = set()
    stale_assets: list[str] = []
    matrix: list[dict[str, Any]] = []
    needs_publish = False

    release_tag = args.release_tag.strip()
    if args.mode == "rolling":
        release_tag = args.rolling_tag
    prerelease = args.mode == "rolling"

    if explicit_courses:
        full_rebuild = len(explicit_courses) == len(all_course_names)
        reason = f"Manual course selection: {', '.join(explicit_courses)}"
        for c in sorted(explicit_courses):
            matrix.append({"course": c, "decks": courses[c], "all_course_decks": True})
        if args.mode == "rolling":
            exists, existing_rolling_assets, _ = fetch_rolling_release_info(
                args.repo, args.rolling_tag, token
            )
            if not exists:
                missing = [c for c in all_course_names if c not in explicit_courses]
                for c in missing:
                    matrix.append({"course": c, "decks": courses[c], "all_course_decks": True})
                matrix.sort(key=lambda item: item["course"])
                full_rebuild = True
                reason = "Rolling release does not exist yet; building all courses"
            needs_publish = True
        elif args.mode == "tag":
            needs_publish = True

    elif args.mode in ("tag", "build_only"):
        full_rebuild = True
        reason = (
            f"Versioned release {release_tag}: full rebuild of all {len(all_course_names)} courses"
            if args.mode == "tag"
            else f"Manual build_only: full rebuild of all {len(all_course_names)} courses"
        )
        for c in all_course_names:
            matrix.append({"course": c, "decks": courses[c], "all_course_decks": True})
        needs_publish = args.mode == "tag"

    elif args.mode == "pr":
        if args.changed_files_file is not None:
            changed_files = [
                ln.strip()
                for ln in args.changed_files_file.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            truncated = False
            detail = f"Loaded {len(changed_files)} changed file(s) from {args.changed_files_file}"
        else:
            if args.pr_number is None:
                print("Error: --pr-number is required for mode=pr", file=sys.stderr)
                return 1
            changed_files, truncated, detail = fetch_pr_changed_files(
                args.repo, args.pr_number, token
            )

        if force_full or truncated:
            full_rebuild = True
            reason = "Forced full PR build" if force_full else detail
            for c in all_course_names:
                matrix.append({"course": c, "decks": courses[c], "all_course_decks": True})
        else:
            is_full, infra_reason, affected_decks, _ = map_changed_files_to_decks(
                changed_files, courses, all_deps
            )
            if is_full:
                full_rebuild = True
                reason = infra_reason
                for c in all_course_names:
                    matrix.append({"course": c, "decks": courses[c], "all_course_decks": True})
            else:
                for c in sorted(affected_decks.keys()):
                    decks = sorted(affected_decks[c])
                    if decks:
                        matrix.append(
                            {
                                "course": c,
                                "decks": decks,
                                "all_course_decks": len(decks) == len(courses[c]),
                            }
                        )
                total_decks = sum(len(item["decks"]) for item in matrix)
                if total_decks > 0:
                    reason = (
                        f"{detail}; {total_decks} affected deck(s) across "
                        f"{len(matrix)} course(s)"
                    )
                else:
                    reason = f"{detail}; no lecture decks affected"
        needs_publish = False

    elif args.mode == "rolling":
        if args.changed_files_file is not None:
            exists = True
            existing_rolling_assets = {f"{c}.zip" for c in all_course_names} | {
                "All_Lectures.zip",
                "SHA256SUMS.txt",
            }
        else:
            exists, existing_rolling_assets, _ = fetch_rolling_release_info(
                args.repo, args.rolling_tag, token
            )
        expected_course_zips = {f"{c}.zip" for c in all_course_names}
        stale_assets = sorted(
            name
            for name in existing_rolling_assets
            if name.endswith(".zip")
            and name != "All_Lectures.zip"
            and name not in expected_course_zips
        )
        missing_courses = [
            c for c in all_course_names if f"{c}.zip" not in existing_rolling_assets
        ]
        missing_bundle = (
            "All_Lectures.zip" not in existing_rolling_assets
            or "SHA256SUMS.txt" not in existing_rolling_assets
        )

        if force_full or not exists:
            full_rebuild = True
            reason = (
                "Forced full rolling rebuild"
                if force_full
                else f"Rolling release '{args.rolling_tag}' does not exist yet; building all courses"
            )
            for c in all_course_names:
                matrix.append({"course": c, "decks": courses[c], "all_course_decks": True})
            needs_publish = True
        else:
            if args.changed_files_file is not None:
                changed_files = [
                    ln.strip()
                    for ln in args.changed_files_file.read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                ]
                cmp_status = "ahead"
                fallback_full = False
                detail = f"Loaded {len(changed_files)} changed file(s) from {args.changed_files_file}"
            else:
                changed_files, cmp_status, fallback_full, detail = fetch_compare_changed_files(
                    args.repo, args.rolling_tag, head_sha, token
                )

            if fallback_full:
                full_rebuild = True
                reason = detail
                for c in all_course_names:
                    matrix.append({"course": c, "decks": courses[c], "all_course_decks": True})
                needs_publish = True
            else:
                is_full, infra_reason, affected_decks, affected_extra = map_changed_files_to_decks(
                    changed_files, courses, all_deps
                )
                if is_full:
                    full_rebuild = True
                    reason = infra_reason
                    for c in all_course_names:
                        matrix.append({"course": c, "decks": courses[c], "all_course_decks": True})
                    needs_publish = True
                else:
                    courses_to_build = sorted(
                        set(affected_decks.keys()) | affected_extra | set(missing_courses)
                    )
                    for c in courses_to_build:
                        matrix.append(
                            {"course": c, "decks": courses[c], "all_course_decks": True}
                        )
                    full_rebuild = len(courses_to_build) == len(all_course_names)
                    needs_publish = bool(courses_to_build or stale_assets or missing_bundle)
                    parts_msg = [detail]
                    if courses_to_build:
                        parts_msg.append(f"rebuilding course(s): {', '.join(courses_to_build)}")
                    if missing_courses:
                        parts_msg.append(f"missing on rolling: {', '.join(missing_courses)}")
                    if stale_assets:
                        parts_msg.append(f"pruning stale asset(s): {', '.join(stale_assets)}")
                    if not needs_publish:
                        parts_msg.append("no courses affected; nothing to update")
                    reason = "; ".join(parts_msg)

    needs_compile = len(matrix) > 0
    has_work = needs_compile or needs_publish

    plan = {
        "mode": args.mode,
        "repo": args.repo,
        "target_sha": head_sha,
        "short_sha": head_sha[:7],
        "source_date_epoch": source_date_epoch,
        "rolling_tag": args.rolling_tag,
        "release_tag": release_tag,
        "prerelease": prerelease,
        "create_tag": create_tag,
        "full_rebuild": full_rebuild,
        "has_work": has_work,
        "needs_compile": needs_compile,
        "needs_publish": needs_publish,
        "reason": reason,
        "all_courses": all_course_names,
        "course_deck_counts": {c: len(courses[c]) for c in all_course_names},
        "total_repo_decks": sum(len(v) for v in courses.values()),
        "changed_files_count": len(changed_files),
        "stale_assets": stale_assets,
        "matrix": matrix,
    }

    args.out_plan.parent.mkdir(parents=True, exist_ok=True)
    args.out_plan.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    summary_courses = ", ".join(f"{m['course']}({len(m['decks'])})" for m in matrix) or "none"
    print(f"Plan mode={args.mode} sha={head_sha[:7]} epoch={source_date_epoch}")
    print(f"Reason: {reason}")
    print(f"Compile courses ({len(matrix)}): {summary_courses}")
    print(f"needs_compile={needs_compile} needs_publish={needs_publish} full_rebuild={full_rebuild}")

    if args.github_output:
        write_github_outputs(
            Path(args.github_output),
            {
                "has_work": "true" if has_work else "false",
                "needs_compile": "true" if needs_compile else "false",
                "needs_publish": "true" if needs_publish else "false",
                "full_rebuild": "true" if full_rebuild else "false",
                "reason": reason,
                "matrix": json.dumps(matrix, separators=(",", ":")),
                "target_sha": head_sha,
                "short_sha": head_sha[:7],
                "source_date_epoch": str(source_date_epoch),
                "release_tag": release_tag,
                "prerelease": "true" if prerelease else "false",
                "create_tag": "true" if create_tag else "false",
                "publish_mode": args.mode,
            },
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
