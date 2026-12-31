#!/usr/bin/env python3
"""Render GitHub Job Summary, sticky PR comment, and Release Notes Markdown."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

PR_COMMENT_MARKER = "<!-- kaust-lectures-ci-summary -->"


def fmt_size(num_bytes: int | None) -> str:
    if num_bytes is None:
        return "—"
    mib = num_bytes / (1024 * 1024)
    if mib >= 1.0:
        return f"{mib:.1f} MiB"
    kib = num_bytes / 1024
    return f"{kib:.0f} KiB"


def load_course_results(results_dir: Path) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    if not results_dir.is_dir():
        return results
    for p in sorted(results_dir.rglob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and "course" in data and "decks" in data:
            results.append(data)
    results.sort(key=lambda r: r["course"])
    return results


def render_compile_report(
    plan: dict[str, Any],
    course_results: list[dict[str, Any]],
    *,
    is_pr_comment: bool,
    run_url: str = "",
    compile_result: str = "",
) -> str:
    lines: list[str] = []
    if is_pr_comment:
        lines.append(PR_COMMENT_MARKER)

    planned_courses = [m["course"] for m in (plan.get("matrix") or [])]
    reported_courses = {r["course"] for r in course_results}
    missing_courses = [c for c in planned_courses if c not in reported_courses]
    job_failed = compile_result in {"failure", "cancelled"} or bool(missing_courses)

    total_decks = sum(r["deck_count"] for r in course_results)
    failed_decks = sum(r["failed_count"] for r in course_results)
    total_pages = sum(r["total_pages"] for r in course_results)
    total_overfull = sum(r["total_overfull_vbox"] for r in course_results)
    total_missing = sum(r["total_missing_images"] for r in course_results)

    if not planned_courses and not job_failed:
        lines.append("## Lecture PDF Build — No Decks Affected")
        lines.append("")
        lines.append(f"- **Commit:** `{plan.get('short_sha', '')}`")
        lines.append(f"- **Reason:** {plan.get('reason', 'No LaTeX lecture dependencies changed')}")
        return "\n".join(lines) + "\n"

    if total_decks == 0 and job_failed:
        lines.append("## ❌ Lecture PDF Build — FAILED")
        lines.append("")
        lines.append(
            f"- **Commit:** `{plan.get('short_sha', '')}` | **Mode:** `{plan.get('mode', '')}` | "
            f"**Compile job result:** `{compile_result or 'failed'}`"
        )
        lines.append(f"- **Scope:** {plan.get('reason', '')}")
        if missing_courses:
            missing_fmt = ", ".join(f"`{c}`" for c in missing_courses)
            lines.append(
                f"- **Aborted before reporting results:** {missing_fmt}"
            )
        if run_url:
            lines.append(f"- **Logs:** Inspect the [workflow run page]({run_url}) for job failure details.")
        return "\n".join(lines) + "\n"

    overall_failed = failed_decks > 0 or job_failed
    status_badge = "FAILED" if overall_failed else "PASSED"
    icon = "❌" if overall_failed else "✅"
    lines.append(f"## {icon} Lecture PDF Build — {status_badge}")
    lines.append("")
    lines.append(
        f"- **Commit:** `{plan.get('short_sha', '')}` | **Mode:** `{plan.get('mode', '')}` | "
        f"**Decks:** {total_decks - failed_decks}/{total_decks} passed | "
        f"**Pages:** {total_pages:,} | "
        f"**Warnings:** `overfull_vbox={total_overfull}`, `missing_images={total_missing}`"
    )
    lines.append(f"- **Scope:** {plan.get('reason', '')}")
    if missing_courses:
        missing_fmt = ", ".join(f"`{c}`" for c in missing_courses)
        lines.append(f"- **Courses aborted before reporting results:** {missing_fmt}")
    if run_url:
        lines.append(
            f"- **Artifacts:** Compiled PDFs and any failure logs are available on the "
            f"[workflow run page]({run_url})."
        )
    lines.append("")

    lines.append("| Course | Status | Decks | Pages | `overfull_vbox` | `missing_images` | Time |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for r in course_results:
        c_icon = "❌" if r["failed_count"] > 0 else "✅"
        passed = r["deck_count"] - r["failed_count"]
        lines.append(
            f"| `{r['course']}` | {c_icon} | {passed}/{r['deck_count']} | "
            f"{r['total_pages']:,} | {r['total_overfull_vbox']} | "
            f"{r['total_missing_images']} | {r['duration_sec']:.1f}s |"
        )
    lines.append("")

    failing_items = [
        d for r in course_results for d in r["decks"] if d.get("status") != "ok"
    ]
    if failing_items:
        lines.append("### Failed Decks")
        lines.append("")
        for d in failing_items:
            lines.append(f"- **`{d['deck']}`** ({d.get('error_count', 1)} error line(s))")
            if d.get("errors"):
                lines.append("  ```text")
                for err in d["errors"][:8]:
                    lines.append(f"  {err}")
                lines.append("  ```")
        lines.append("")

    all_decks = [d for r in course_results for d in r["decks"]]
    collapse = len(all_decks) > 15
    if collapse:
        lines.append(f"<details><summary>Deck-by-deck details ({len(all_decks)} decks)</summary>")
        lines.append("")

    lines.append("| Deck | Status | Pages | `overfull_vbox` | `missing_images` | Time |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for d in all_decks:
        d_icon = "✅" if d["status"] == "ok" else "❌"
        pages = str(d["pages"]) if d["pages"] is not None else "—"
        lines.append(
            f"| `{d['deck']}` | {d_icon} | {pages} | {d['overfull_vbox']} | "
            f"{d['missing_images']} | {d['duration_sec']:.1f}s |"
        )

    if collapse:
        lines.append("")
        lines.append("</details>")

    return "\n".join(lines) + "\n"


def render_release_notes(manifest: dict[str, Any]) -> str:
    repo = manifest["repo"]
    tag = manifest["release_tag"]
    sha = manifest["target_sha"]
    short_sha = manifest["short_sha"]
    is_rolling = manifest["mode"] == "rolling"

    lines: list[str] = []
    if is_rolling:
        lines.append(
            f"Automatically compiled lecture slide PDFs from `main` at commit "
            f"[`{short_sha}`](https://github.com/{repo}/commit/{sha})."
        )
        lines.append("")
        if manifest["full_rebuild"]:
            lines.append("**Build scope:** Full rebuild of all courses.")
        elif manifest["updated_courses"]:
            updated_fmt = ", ".join(f"`{c}`" for c in manifest["updated_courses"])
            lines.append(
                f"**Updated in this build:** {updated_fmt} "
                f"(unchanged course archives carried forward from the previous `{tag}` release)."
            )
        else:
            lines.append("**Build scope:** Metadata / archive refresh.")
    else:
        lines.append(
            f"Immutable lecture slide PDF snapshot for **`{tag}`** compiled from commit "
            f"[`{short_sha}`](https://github.com/{repo}/commit/{sha})."
        )

    lines.append("")
    lines.append("### Course Archives")
    lines.append("")
    lines.append("| Course | Decks | Archive | Size | Status |")
    lines.append("|---|---:|---|---:|---|")
    for c in manifest["courses"]:
        dl_url = f"https://github.com/{repo}/releases/download/{tag}/{c['zip_name']}"
        status = "Rebuilt" if c["updated"] else "Unchanged"
        lines.append(
            f"| `{c['course']}` | {c['deck_count']} | "
            f"[`{c['zip_name']}`]({dl_url}) | {fmt_size(c['size_bytes'])} | {status} |"
        )

    all_url = f"https://github.com/{repo}/releases/download/{tag}/All_Lectures.zip"
    sums_url = f"https://github.com/{repo}/releases/download/{tag}/SHA256SUMS.txt"
    lines.append(
        f"| **All Courses** | **{manifest['total_decks']}** | "
        f"[`All_Lectures.zip`]({all_url}) | {fmt_size(manifest['all_lectures_size_bytes'])} | Combined |"
    )
    lines.append("")
    lines.append("### Verification")
    lines.append("")
    lines.append(
        f"Download [`SHA256SUMS.txt`]({sums_url}) alongside any ZIP archive and verify with:"
    )
    lines.append("```bash")
    lines.append("sha256sum -c --ignore-missing SHA256SUMS.txt")
    lines.append("```")

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kind", required=True, choices=["job-summary", "pr-comment", "release-notes"]
    )
    parser.add_argument("--plan", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--compile-result", default="")
    parser.add_argument("--run-url", default="")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    if args.kind == "release-notes":
        if args.manifest is None:
            raise SystemExit("--manifest is required for --kind release-notes")
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        content = render_release_notes(manifest)
    else:
        if args.plan is None:
            raise SystemExit("--plan is required for job-summary / pr-comment")
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        results = load_course_results(args.results_dir) if args.results_dir else []
        content = render_compile_report(
            plan,
            results,
            is_pr_comment=(args.kind == "pr-comment"),
            run_url=args.run_url,
            compile_result=args.compile_result,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(content, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
