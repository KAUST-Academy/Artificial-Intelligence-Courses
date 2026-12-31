#!/usr/bin/env python3
"""Compile LaTeX Beamer lecture decks for one course in parallel without shell-escape."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from zip_utils import DEFAULT_COMPRESSLEVEL, sha256_file, write_deterministic_zip

# Kept in sync with build.sh
ERR_RE = re.compile(
    r"^!|\.tex:[0-9]+:.*(Error|Undefined control sequence|Misplaced|Runaway|Illegal parameter|You can't use)"
)
OVERFULL_VBOX_RE = re.compile(r"Overfull \\vbox")
MISSING_IMAGE_RE = re.compile(r"LaTeX Warning: File .* not found")
PDFINFO_PAGES_RE = re.compile(r"^Pages:\s*(\d+)", re.MULTILINE)


def get_pdf_pages(pdf_path: Path) -> int | None:
    """Return page count via pdfinfo, or None if unavailable."""
    try:
        res = subprocess.run(
            ["pdfinfo", str(pdf_path)],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return None
    if res.returncode != 0:
        return None
    match = PDFINFO_PAGES_RE.search(res.stdout)
    return int(match.group(1)) if match else None


def compile_single_deck(
    repo_root: Path,
    course: str,
    deck_rel: str,
    out_dir: Path,
    logs_dir: Path,
    source_date_epoch: int,
) -> dict[str, Any]:
    """Compile a single deck inside an isolated temporary outdir without shell-escape."""
    latex_root = repo_root / "LaTeX"
    deck_path = latex_root / deck_rel
    base = deck_path.stem
    t0 = time.monotonic()

    if not deck_path.is_file():
        return {
            "course": course,
            "deck": deck_rel,
            "stem": base,
            "status": "failed",
            "pages": None,
            "overfull_vbox": 0,
            "missing_images": 0,
            "error_count": 1,
            "errors": [f"Source file not found: LaTeX/{deck_rel}"],
            "duration_sec": round(time.monotonic() - t0, 2),
        }

    env = os.environ.copy()
    env["SOURCE_DATE_EPOCH"] = str(source_date_epoch)
    env["FORCE_SOURCE_DATE"] = "1"
    env["TZ"] = "UTC"

    with tempfile.TemporaryDirectory(prefix=f"latex-{base}-") as tmp_str:
        tmp_dir = Path(tmp_str)
        cmd = [
            "latexmk",
            "-pdf",
            "-pdflatex=pdflatex -no-shell-escape -interaction=nonstopmode -file-line-error %O %S",
            "-interaction=nonstopmode",
            "-file-line-error",
            "-bibtex",
            f"-outdir={tmp_dir}",
            deck_rel,
        ]

        # Run twice (matches build.sh): second invocation exits immediately when
        # converged and ensures Beamer .nav / TOC / lastpage references stabilize.
        first = subprocess.run(
            cmd,
            cwd=str(latex_root),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        second = subprocess.run(
            cmd,
            cwd=str(latex_root),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        status = second.returncode

        log_path = tmp_dir / f"{base}.log"
        pdf_path = tmp_dir / f"{base}.pdf"

        error_lines: list[str] = []
        overfull_vbox = 0
        missing_images = 0

        if log_path.is_file():
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
            for idx, line in enumerate(log_text.splitlines(), start=1):
                if ERR_RE.search(line):
                    error_lines.append(f"L{idx}: {line.strip()}")
                if OVERFULL_VBOX_RE.search(line):
                    overfull_vbox += 1
                if MISSING_IMAGE_RE.search(line):
                    missing_images += 1

        pdf_ok = pdf_path.is_file() and pdf_path.stat().st_size > 0
        failed = (not pdf_ok) or (status != 0) or (len(error_lines) > 0)

        if failed:
            course_log_dir = logs_dir / course
            course_log_dir.mkdir(parents=True, exist_ok=True)
            if log_path.is_file():
                shutil.copy2(log_path, course_log_dir / f"{base}.log")
            else:
                fallback_log = course_log_dir / f"{base}.log"
                fallback_log.write_text(
                    f"=== latexmk exit={status} ===\n"
                    f"--- stdout ---\n{second.stdout or first.stdout}\n"
                    f"--- stderr ---\n{second.stderr or first.stderr}\n",
                    encoding="utf-8",
                )
            snippets = error_lines[:10]
            if not snippets:
                tail = (second.stderr or second.stdout or first.stderr or first.stdout).splitlines()
                snippets = [ln.strip() for ln in tail[-8:] if ln.strip()] or [
                    f"latexmk exited with code {status} (PDF missing or empty)"
                ]
            return {
                "course": course,
                "deck": deck_rel,
                "stem": base,
                "status": "failed",
                "pages": None,
                "overfull_vbox": overfull_vbox,
                "missing_images": missing_images,
                "error_count": max(len(error_lines), 1),
                "errors": snippets,
                "log_file": f"{course}/{base}.log",
                "duration_sec": round(time.monotonic() - t0, 2),
            }

        dest_dir = out_dir / course
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_pdf = dest_dir / f"{base}.pdf"
        shutil.copy2(pdf_path, dest_pdf)
        pages = get_pdf_pages(dest_pdf)

        return {
            "course": course,
            "deck": deck_rel,
            "stem": base,
            "status": "ok",
            "pages": pages,
            "size_bytes": dest_pdf.stat().st_size,
            "overfull_vbox": overfull_vbox,
            "missing_images": missing_images,
            "error_count": 0,
            "errors": [],
            "duration_sec": round(time.monotonic() - t0, 2),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=".", type=Path)
    parser.add_argument("--course", required=True)
    parser.add_argument("--decks-json", default="")
    parser.add_argument("--out-dir", default="build/pdfs", type=Path)
    parser.add_argument("--zip-out", default=None, type=Path)
    parser.add_argument("--logs-dir", default="build/logs", type=Path)
    parser.add_argument("--result-out", default=None, type=Path)
    parser.add_argument("--source-date-epoch", type=int, required=True)
    parser.add_argument(
        "--jobs",
        type=int,
        default=min(os.cpu_count() or 2, 4),
    )
    parser.add_argument("--compresslevel", type=int, default=DEFAULT_COMPRESSLEVEL)
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    course = args.course
    out_dir = args.out_dir.resolve()
    logs_dir = args.logs_dir.resolve()
    result_out = (
        args.result_out.resolve()
        if args.result_out is not None
        else (repo_root / "build" / "results" / f"{course}.json")
    )

    if args.decks_json:
        decks: list[str] = json.loads(args.decks_json)
    else:
        course_dir = repo_root / "LaTeX" / course
        if not course_dir.is_dir():
            print(f"Error: Course directory not found: {course_dir}", file=sys.stderr)
            return 1
        decks = sorted(f"{course}/{p.name}" for p in course_dir.glob("*.tex"))

    if not decks:
        print(f"No decks to compile for course {course}.")
        return 0

    jobs = max(1, min(args.jobs, len(decks)))
    print(
        f"Compiling {len(decks)} deck(s) for {course} "
        f"(jobs={jobs}, SOURCE_DATE_EPOCH={args.source_date_epoch}, -no-shell-escape)"
    )

    t_course = time.monotonic()
    results_by_deck: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        future_map = {
            pool.submit(
                compile_single_deck,
                repo_root,
                course,
                deck_rel,
                out_dir,
                logs_dir,
                args.source_date_epoch,
            ): deck_rel
            for deck_rel in decks
        }
        for future in concurrent.futures.as_completed(future_map):
            res = future.result()
            results_by_deck[res["deck"]] = res
            if res["status"] == "ok":
                print(
                    f"  [OK]   {res['deck']}  pages={res['pages'] or '?'}  "
                    f"overfull_vbox={res['overfull_vbox']}  "
                    f"missing_images={res['missing_images']}  ({res['duration_sec']}s)",
                    flush=True,
                )
            else:
                print(
                    f"  [FAIL] {res['deck']}  errors={res['error_count']}  "
                    f"log=build/logs/{res.get('log_file', '')}  ({res['duration_sec']}s)",
                    flush=True,
                )
                for line in res["errors"][:5]:
                    print(f"         {line}", flush=True)

    ordered_results = [results_by_deck[d] for d in decks]
    failed = [r for r in ordered_results if r["status"] != "ok"]
    total_pages = sum(r["pages"] or 0 for r in ordered_results if r["status"] == "ok")
    total_overfull = sum(r["overfull_vbox"] for r in ordered_results)
    total_missing = sum(r["missing_images"] for r in ordered_results)

    zip_info: dict[str, Any] | None = None
    if not failed and args.zip_out is not None:
        zip_out = args.zip_out.resolve()
        entries = [
            (out_dir / course / f"{r['stem']}.pdf", f"{course}/{r['stem']}.pdf")
            for r in ordered_results
        ]
        count = write_deterministic_zip(
            zip_out,
            entries,
            source_date_epoch=args.source_date_epoch,
            compresslevel=args.compresslevel,
        )
        zip_info = {
            "filename": zip_out.name,
            "file_count": count,
            "size_bytes": zip_out.stat().st_size,
            "sha256": sha256_file(zip_out),
        }
        print(
            f"Packaged {zip_out.name}: {count} PDF(s), "
            f"{zip_info['size_bytes'] / (1024 * 1024):.1f} MiB, sha256={zip_info['sha256'][:12]}..."
        )

    course_summary = {
        "course": course,
        "status": "failed" if failed else "ok",
        "deck_count": len(ordered_results),
        "failed_count": len(failed),
        "total_pages": total_pages,
        "total_overfull_vbox": total_overfull,
        "total_missing_images": total_missing,
        "duration_sec": round(time.monotonic() - t_course, 2),
        "zip": zip_info,
        "decks": ordered_results,
    }

    result_out.parent.mkdir(parents=True, exist_ok=True)
    result_out.write_text(json.dumps(course_summary, indent=2) + "\n", encoding="utf-8")

    if failed:
        print(
            f"\nCourse {course} FAILED ({len(failed)}/{len(ordered_results)} deck(s) failed).",
            file=sys.stderr,
        )
        return 1

    print(
        f"Course {course} OK: {len(ordered_results)} deck(s), {total_pages} pages, "
        f"overfull_vbox={total_overfull}, missing_images={total_missing} "
        f"({course_summary['duration_sec']}s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
