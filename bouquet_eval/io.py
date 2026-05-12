"""Atomic per-direction output writes and resume support.

Each direction is written to ``<output_dir>/<src>-<tgt>.jsonl``. Writes are
atomic via ``tempfile.mkstemp`` + ``os.replace`` so that an interrupted run
never leaves a half-written file. ``is_complete`` does a cheap structural
check before deciding to skip a direction on resume.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path


def direction_path(output_dir: str | os.PathLike, src_lang: str, tgt_lang: str) -> Path:
    return Path(output_dir) / f"{src_lang}-{tgt_lang}.jsonl"


def is_complete(path: str | os.PathLike, expected_rows: int | None = None) -> bool:
    """Return True if the file exists and is parseable JSONL of the expected length."""
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return False
    try:
        n = 0
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    json.loads(line)
                    n += 1
        if expected_rows is not None and n != expected_rows:
            return False
        return True
    except (OSError, json.JSONDecodeError):
        return False


def write_jsonl(path: str | os.PathLike, rows: list[dict]) -> None:
    """Atomically write ``rows`` as JSONL to ``path``."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=p.name + ".", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(tmp, p)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def read_jsonl(path: str | os.PathLike) -> list[dict]:
    rows: list[dict] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
