#!/usr/bin/env python3
"""Deterministic ZIP and checksum helpers for lecture release packaging."""

from __future__ import annotations

import datetime
import hashlib
import os
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Iterable

ZIP_MIN_DATETIME = (1980, 1, 1, 0, 0, 0)
ZIP_FILE_ATTR = 0o644 << 16
ZIP_CREATE_SYSTEM_UNIX = 3
DEFAULT_COMPRESSLEVEL = 1
CHUNK_SIZE = 1024 * 1024


def epoch_to_zip_datetime(epoch: int) -> tuple[int, int, int, int, int, int]:
    """Convert Unix epoch seconds to a deterministic UTC ZIP date_time tuple."""
    dt = datetime.datetime.fromtimestamp(int(epoch), tz=datetime.timezone.utc)
    if dt.year < 1980:
        return ZIP_MIN_DATETIME
    # DOS timestamps store seconds with 2-second granularity.
    return (dt.year, dt.month, dt.day, dt.hour, dt.minute, (dt.second // 2) * 2)


def clamp_zip_datetime(
    dt: tuple[int, int, int, int, int, int],
) -> tuple[int, int, int, int, int, int]:
    """Ensure a ZIP date_time tuple is valid for the ZIP format."""
    if not dt or dt[0] < 1980:
        return ZIP_MIN_DATETIME
    return (dt[0], dt[1], dt[2], dt[3], dt[4], (dt[5] // 2) * 2)


def make_zip_info(
    arcname: str,
    date_time: tuple[int, int, int, int, int, int],
    compress_type: int = zipfile.ZIP_DEFLATED,
) -> zipfile.ZipInfo:
    """Create a normalized ZipInfo for reproducible archives."""
    zi = zipfile.ZipInfo(filename=arcname, date_time=clamp_zip_datetime(date_time))
    zi.compress_type = compress_type
    zi.external_attr = ZIP_FILE_ATTR
    zi.create_system = ZIP_CREATE_SYSTEM_UNIX
    return zi


def write_deterministic_zip(
    out_path: Path,
    entries: Iterable[tuple[Path, str]],
    source_date_epoch: int,
    compresslevel: int = DEFAULT_COMPRESSLEVEL,
) -> int:
    """Write a deterministic ZIP archive with sorted entries and normalized metadata.

    Returns the number of files written.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sorted_entries = sorted(
        ((Path(src), arc.replace("\\", "/").lstrip("/")) for src, arc in entries),
        key=lambda item: item[1],
    )
    date_time = epoch_to_zip_datetime(source_date_epoch)

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{out_path.name}.", suffix=".tmp", dir=str(out_path.parent)
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with zipfile.ZipFile(
            tmp_path,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=compresslevel,
        ) as zf:
            for src_path, arcname in sorted_entries:
                zi = make_zip_info(arcname, date_time, zipfile.ZIP_DEFLATED)
                with src_path.open("rb") as src_fh, zf.open(zi, "w") as dst_fh:
                    shutil.copyfileobj(src_fh, dst_fh, length=CHUNK_SIZE)
        os.replace(tmp_path, out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    return len(sorted_entries)


def merge_course_zips(
    out_path: Path,
    course_zips: Iterable[Path],
    compresslevel: int = DEFAULT_COMPRESSLEVEL,
) -> int:
    """Merge per-course ZIPs into All_Lectures.zip preserving member timestamps.

    Members are written in deterministic sorted order with normalized attributes
    and fast deflate compression. Returns total files merged.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    zip_paths = sorted(Path(p) for p in course_zips)

    members: list[tuple[str, Path, str, tuple[int, int, int, int, int, int]]] = []
    seen: set[str] = set()
    for zp in zip_paths:
        with zipfile.ZipFile(zp, mode="r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                arcname = info.filename.replace("\\", "/").lstrip("/")
                if arcname in seen:
                    raise ValueError(
                        f"Duplicate archive entry '{arcname}' encountered while merging {zp}"
                    )
                seen.add(arcname)
                members.append((arcname, zp, info.filename, info.date_time))

    members.sort(key=lambda item: item[0])

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{out_path.name}.", suffix=".tmp", dir=str(out_path.parent)
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        opened: dict[Path, zipfile.ZipFile] = {}
        try:
            with zipfile.ZipFile(
                tmp_path,
                mode="w",
                compression=zipfile.ZIP_DEFLATED,
                compresslevel=compresslevel,
            ) as out_zf:
                for arcname, zp, orig_name, orig_dt in members:
                    src_zf = opened.get(zp)
                    if src_zf is None:
                        src_zf = zipfile.ZipFile(zp, mode="r")
                        opened[zp] = src_zf
                    zi = make_zip_info(arcname, orig_dt, zipfile.ZIP_DEFLATED)
                    with src_zf.open(orig_name, "r") as src_fh, out_zf.open(
                        zi, "w"
                    ) as dst_fh:
                        shutil.copyfileobj(src_fh, dst_fh, length=CHUNK_SIZE)
        finally:
            for zf in opened.values():
                zf.close()
        os.replace(tmp_path, out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    return len(members)


def inspect_zip(zip_path: Path) -> dict:
    """Return file count, PDF names, and size in bytes for a course ZIP."""
    zip_path = Path(zip_path)
    files: list[str] = []
    with zipfile.ZipFile(zip_path, mode="r") as zf:
        for info in zf.infolist():
            if not info.is_dir():
                files.append(info.filename)
    return {
        "file_count": len(files),
        "files": sorted(files),
        "size_bytes": zip_path.stat().st_size,
    }


def sha256_file(path: Path) -> str:
    """Compute the lowercase SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(CHUNK_SIZE)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()
