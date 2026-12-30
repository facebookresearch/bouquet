# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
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
    """Cheap structural check: file exists, is non-empty, and its first and
    last non-empty lines parse as JSON. The middle is **not** parsed, but the
    whole file is decoded as UTF-8, so undecodable bytes make it incomplete.
    If ``expected_rows`` is given, the (cheap) non-empty-line count must match.
    """
    p = Path(path)
    try:
        if not p.exists() or p.stat().st_size == 0:
            return False
        first_line: str | None = None
        last_line: str | None = None
        n = 0
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    if first_line is None:
                        first_line = line
                    last_line = line
                    n += 1
        if first_line is None:
            return False
        json.loads(first_line)
        if last_line is not first_line:
            json.loads(last_line)  # type: ignore[arg-type]
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    if expected_rows is not None and n != expected_rows:
        return False
    return True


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


def _atomic_write(path: str | os.PathLike, write) -> None:
    """Call ``write(tmp_path)``, then atomically move the temp file to ``path``."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=p.name + ".", suffix=".tmp", dir=str(p.parent))
    os.close(fd)
    try:
        write(tmp)
        os.replace(tmp, p)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def atomic_write_parquet(df, path: str | os.PathLike) -> None:
    """Atomically write a dataframe to ``path`` as parquet."""
    _atomic_write(path, lambda tmp: df.to_parquet(tmp, index=False))


def atomic_write_text(text: str, path: str | os.PathLike) -> None:
    """Atomically write ``text`` to ``path``."""
    _atomic_write(path, lambda tmp: Path(tmp).write_text(text))


def append_json_history(path: str | os.PathLike, entry: dict, *, validate=None) -> None:
    """Atomic read/append/write protected from concurrent shard writers (POSIX)."""
    import fcntl

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.with_suffix(p.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        history = json.loads(p.read_text()) if p.exists() else []
        if not isinstance(history, list):
            history = [history]
        if validate is not None:
            validate(history)
        history.append(entry)
        atomic_write_text(json.dumps(history, indent=2, ensure_ascii=False) + "\n", p)


def parquet_has_columns(path: str | os.PathLike, required_cols: set[str]) -> bool:
    """True if ``path`` exists, is a valid parquet, and has every required column."""
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return False
    try:
        import pyarrow.parquet as pq

        cols = set(pq.read_schema(p).names)
    except Exception:
        return False
    return required_cols.issubset(cols)
