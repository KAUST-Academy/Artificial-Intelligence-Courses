#!/usr/bin/env python3
"""Assemble complete GitHub Release assets (per-course ZIPs, All_Lectures.zip, SHA256SUMS.txt)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from zip_utils import DEFAULT_COMPRESSLEVEL, inspect_zip, merge_course_zips, sha256_file


def github_api_get_json(url: str, token: str | None) -> tuple[int, Any]:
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
        return exc.code, None


def download_release_asset(
    asset_api_url: str, dest: Path, token: str | None, retries: int = 3
) -> None:
    """Download a GitHub Release asset via the API with retries."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    headers = {
        "Accept": "application/octet-stream",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "KAUST-Academy-Lectures-CI",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(asset_api_url, headers=headers)
            with urllib.request.urlopen(req, timeout=180) as resp, dest.open("wb") as out_fh:
                shutil.copyfileobj(resp, out_fh, length=1024 * 1024)
            return
        except Exception as exc:
            last_err = exc
            dest.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(2 * attempt)
    raise RuntimeError(f"Failed to download {asset_api_url} after {retries} attempts: {last_err}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--artifacts-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    parser.add_argument("--compresslevel", type=int, default=DEFAULT_COMPRESSLEVEL)
    parser.add_argument(
        "--reuse-dir", type=Path, default=None, help="Optional local dir for offline testing"
    )
    args = parser.parse_args()

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    all_courses: list[str] = plan["all_courses"]
    mode: str = plan["mode"]
    rolling_tag: str = plan["rolling_tag"]
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Collect newly compiled per-course ZIPs and JSON results from downloaded artifacts
    built_zips: dict[str, Path] = {}
    built_results: dict[str, dict[str, Any]] = {}

    if args.artifacts_dir.is_dir():
        for path in sorted(args.artifacts_dir.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix == ".zip" and path.stem in all_courses:
                built_zips[path.stem] = path
            elif path.suffix == ".json" and path.stem in all_courses:
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    if data.get("course") == path.stem:
                        built_results[path.stem] = data
                except Exception:
                    pass

    # Verify no compiled course reported failure
    failed_courses = [c for c, r in built_results.items() if r.get("status") != "ok"]
    if failed_courses:
        print(
            f"Error: Refusing to package with failed courses: {', '.join(failed_courses)}",
            file=sys.stderr,
        )
        return 1

    # Stage newly built course ZIPs
    staged_zips: dict[str, Path] = {}
    updated_courses: list[str] = []
    for course in sorted(built_zips.keys()):
        dest = out_dir / f"{course}.zip"
        shutil.copy2(built_zips[course], dest)
        staged_zips[course] = dest
        updated_courses.append(course)

    unchanged_courses = [c for c in all_courses if c not in staged_zips]
    stale_assets: list[str] = []
    existing_assets_by_name: dict[str, dict[str, Any]] = {}

    if mode == "rolling":
        if args.reuse_dir is None:
            encoded_tag = urllib.parse.quote(rolling_tag, safe="")
            url = f"https://api.github.com/repos/{args.repo}/releases/tags/{encoded_tag}"
            status, rel_data = github_api_get_json(url, token)
            if status == 200 and isinstance(rel_data, dict):
                for asset in rel_data.get("assets") or []:
                    existing_assets_by_name[asset["name"]] = asset

            expected_zips = {f"{c}.zip" for c in all_courses} | {"All_Lectures.zip"}
            stale_assets = sorted(
                name
                for name in existing_assets_by_name
                if name.endswith(".zip") and name not in expected_zips
            )

        for course in unchanged_courses:
            zip_name = f"{course}.zip"
            dest = out_dir / zip_name
            if args.reuse_dir is not None:
                src = args.reuse_dir / zip_name
                if not src.is_file():
                    print(f"Error: Missing unchanged course ZIP in reuse-dir: {src}", file=sys.stderr)
                    return 1
                shutil.copy2(src, dest)
            else:
                asset = existing_assets_by_name.get(zip_name)
                if asset is None:
                    print(
                        f"Error: Unchanged course '{course}' was not built and '{zip_name}' "
                        f"is missing from release '{rolling_tag}'",
                        file=sys.stderr,
                    )
                    return 1
                print(f"Downloading unchanged {zip_name} from release '{rolling_tag}'...")
                download_release_asset(asset["url"], dest, token)
            staged_zips[course] = dest
    elif unchanged_courses:
        print(
            f"Error: Full release mode '{mode}' missing built ZIP(s) for: {', '.join(unchanged_courses)}",
            file=sys.stderr,
        )
        return 1

    # Assemble All_Lectures.zip deterministically from all per-course ZIPs
    all_zip_path = out_dir / "All_Lectures.zip"
    course_zip_paths = [staged_zips[c] for c in all_courses]
    total_merged = merge_course_zips(
        all_zip_path, course_zip_paths, compresslevel=args.compresslevel
    )
    print(
        f"Assembled All_Lectures.zip: {total_merged} PDF(s), "
        f"{all_zip_path.stat().st_size / (1024 * 1024):.1f} MiB"
    )

    # Compute SHA256SUMS.txt across all ZIPs in deterministic sorted filename order
    all_zip_assets = sorted(course_zip_paths + [all_zip_path], key=lambda p: p.name)
    checksum_lines: list[str] = []
    asset_checksums: dict[str, str] = {}
    for zp in all_zip_assets:
        digest = sha256_file(zp)
        asset_checksums[zp.name] = digest
        checksum_lines.append(f"{digest}  {zp.name}")

    checksums_path = out_dir / "SHA256SUMS.txt"
    checksums_path.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")

    # Build per-course manifest entries
    course_entries: list[dict[str, Any]] = []
    for course in all_courses:
        zp = staged_zips[course]
        zinfo = inspect_zip(zp)
        built_res = built_results.get(course)
        course_entries.append(
            {
                "course": course,
                "zip_name": zp.name,
                "updated": course in updated_courses,
                "deck_count": zinfo["file_count"],
                "pages": built_res["total_pages"] if built_res else None,
                "overfull_vbox": built_res["total_overfull_vbox"] if built_res else None,
                "missing_images": built_res["total_missing_images"] if built_res else None,
                "size_bytes": zinfo["size_bytes"],
                "sha256": asset_checksums[zp.name],
            }
        )

    # Incremental rolling uploads only updated course ZIPs + bundle + checksums
    if mode == "rolling" and not plan.get("full_rebuild", False) and (
        existing_assets_by_name or args.reuse_dir is not None
    ):
        upload_names = [f"{c}.zip" for c in updated_courses] + [
            "All_Lectures.zip",
            "SHA256SUMS.txt",
        ]
    else:
        upload_names = [f"{c}.zip" for c in all_courses] + [
            "All_Lectures.zip",
            "SHA256SUMS.txt",
        ]

    manifest = {
        "mode": mode,
        "repo": args.repo,
        "target_sha": plan["target_sha"],
        "short_sha": plan["short_sha"],
        "source_date_epoch": plan["source_date_epoch"],
        "release_tag": plan["release_tag"],
        "prerelease": plan["prerelease"],
        "create_tag": plan["create_tag"],
        "full_rebuild": plan["full_rebuild"],
        "reason": plan["reason"],
        "updated_courses": updated_courses,
        "unchanged_courses": unchanged_courses,
        "total_decks": total_merged,
        "all_lectures_size_bytes": all_zip_path.stat().st_size,
        "all_lectures_sha256": asset_checksums["All_Lectures.zip"],
        "courses": course_entries,
        "upload_files": upload_names,
        "stale_assets": stale_assets,
    }

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Upload set ({len(upload_names)}): {', '.join(upload_names)}")
    if stale_assets:
        print(f"Stale assets to delete: {', '.join(stale_assets)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
