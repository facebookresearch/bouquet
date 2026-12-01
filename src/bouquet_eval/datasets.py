# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
"""Dataset extension API, with BOUQuET and local Parquet implementations.

Adapters return the same :class:`Pair` objects to the translation runner. The
local adapter projects only needed columns and loads one direction at a time.
It never uploads local/private evaluation data to the Hugging Face Hub.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from bouquet_eval import data
from bouquet_eval.data import Pair


@runtime_checkable
class DatasetAdapter(Protocol):
    """Direction loader; metadata must include a versioned ``name`` and ``split``."""

    def list_directions(self) -> list[tuple[str, str]]: ...
    def load_direction(
        self, src_lang: str, tgt_lang: str, limit: int | None = None
    ) -> list[Pair]: ...
    def metadata(self) -> dict[str, Any]: ...


class BouquetDataset:
    """Backward-compatible adapter for the existing Hub-backed loader."""

    def __init__(self, config: str = data.DEFAULT_CONFIG, split: str = data.DEFAULT_SPLIT):
        self.config, self.split = config, split

    def list_directions(self):
        return data.list_directions(config=self.config, split=self.split)

    def load_direction(self, src_lang, tgt_lang, limit=None):
        return data.load_direction(
            src_lang, tgt_lang, limit=limit, config=self.config, split=self.split
        )

    def metadata(self):
        return {"name": data.DATASET_NAME, "config": self.config, "split": self.split}


def select_adapter_directions(
    adapter: DatasetAdapter,
    src_filter: list[str] | None = None,
    tgt_filter: list[str] | None = None,
    explicit: list[tuple[str, str]] | None = None,
) -> Iterator[tuple[str, str]]:
    available = set(adapter.list_directions())
    if explicit is not None:
        yield from (d for d in explicit if d in available)
        return
    for src, tgt in sorted(available):
        if src_filter and src not in src_filter:
            continue
        if tgt_filter and tgt not in tgt_filter:
            continue
        yield src, tgt


class ParquetDataset:
    """Sentence-level local parallel data with explicit split and optional reversal.

    Accepts a Parquet file, a flat directory, or a root containing ``split=NAME``
    directories. Required columns: src_lang, tgt_lang, src_text, tgt_text.
    Partitioned FLORES files need not contain a physical ``split`` column.
    Both directions reuse each row's own paired texts, never cross-language joins.
    The optional language allow-list keeps rows where either side matches a code.
    """

    def __init__(
        self,
        path: str | Path,
        split: str,
        bidirectional: bool = False,
        languages: Sequence[str] | None = None,
        name: str | None = None,
    ):
        if not split:
            raise ValueError("A local Parquet dataset requires an explicit split.")
        self.path = Path(path).expanduser().resolve()
        self.split = split
        self.bidirectional = bidirectional
        self.languages = frozenset(languages) if languages is not None else None
        if self.languages is not None and not self.languages:
            raise ValueError("The language allow-list must not be empty.")
        self.name = name or str(self.path)
        self._index: dict[tuple[str, str], list[tuple[Path, bool]]] | None = None
        self._files: list[Path] = []
        self._partitioned = False
        self._metadata = None

    def _build_index(self):
        if self._index is not None:
            return
        import pyarrow.parquet as pq

        selected = self.path / f"split={self.split}"
        if self.path.is_file():
            files = [self.path]
            self._partitioned = self.path.parent.name == f"split={self.split}"
        elif selected.is_dir():
            files = sorted(selected.glob("*.parquet"))
            self._partitioned = True
        elif self.path.is_dir():
            if any(p.is_dir() and p.name.startswith("split=") for p in self.path.iterdir()):
                raise ValueError(f"Split {self.split!r} is absent from {self.path}.")
            files = sorted(self.path.glob("*.parquet"))
            self._partitioned = self.path.name == f"split={self.split}"
        else:
            raise FileNotFoundError(self.path)
        if not files:
            raise ValueError(f"No Parquet files for split {self.split!r} in {self.path}.")
        index: dict[tuple[str, str], list[tuple[Path, bool]]] = {}
        used = []
        observed_languages = set()
        for file in files:
            with pq.ParquetFile(file) as pf:
                cols = set(pf.schema_arrow.names)
                required = {"src_lang", "tgt_lang", "src_text", "tgt_text"}
                if not required <= cols:
                    raise ValueError(f"{file}: missing columns {sorted(required - cols)}")
                if not self._partitioned and "split" not in cols:
                    raise ValueError(f"{file}: flat data must contain a split column.")
                projected = ["src_lang", "tgt_lang"] + (["split"] if "split" in cols else [])
                pairs = set()
                for batch in pf.iter_batches(batch_size=8192, columns=projected):
                    for row in batch.to_pylist():
                        if "split" in row and row["split"] != self.split:
                            continue
                        src, tgt = row["src_lang"], row["tgt_lang"]
                        if (
                            not isinstance(src, str)
                            or not isinstance(tgt, str)
                            or not src
                            or not tgt
                        ):
                            raise ValueError(
                                f"{file}: null or empty language code (or non-string value)."
                            )
                        if not all(re.fullmatch(r"[A-Za-z0-9_]+", code) for code in (src, tgt)):
                            raise ValueError(
                                f"{file}: unsafe language code; use ASCII letters, digits and underscores."
                            )
                        observed_languages.update((src, tgt))
                        if self.languages is not None and not ({src, tgt} & self.languages):
                            continue
                        pairs.add((src, tgt))
                if pairs:
                    used.append(file)
                for src, tgt in sorted(pairs):
                    index.setdefault((src, tgt), []).append((file, False))
                    if self.bidirectional and src != tgt:
                        index.setdefault((tgt, src), []).append((file, True))
        if self.languages is not None:
            missing = self.languages - observed_languages
            if missing:
                raise ValueError(f"Languages absent from split {self.split!r}: {sorted(missing)}")
        if not index:
            raise ValueError(f"No rows selected for split {self.split!r}.")
        # Reject a pre-existing reverse pair instead of silently duplicating it.
        for direction, entries in index.items():
            if any(rev for _, rev in entries) and any(not rev for _, rev in entries):
                raise ValueError(
                    f"Direction {direction} is already explicit; omit --bidirectional."
                )
        self._files, self._index = used, index

    def list_directions(self):
        self._build_index()
        return sorted(self._index)

    def load_direction(self, src_lang, tgt_lang, limit=None):
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative")
        self._build_index()
        if limit == 0:
            return []
        import pyarrow.parquet as pq

        out, seen_ids = [], set()
        for file, reverse in self._index.get((src_lang, tgt_lang), []):
            with pq.ParquetFile(file) as pf:
                cols = set(pf.schema_arrow.names)
                projected = ["src_lang", "tgt_lang", "src_text", "tgt_text"]
                projected += [c for c in ("id", "uniq_id", "split", "domain") if c in cols]
                for batch in pf.iter_batches(batch_size=2048, columns=projected):
                    for row in batch.to_pylist():
                        if "split" in row and row["split"] != self.split:
                            continue
                        direct = (row["src_lang"], row["tgt_lang"])
                        if (direct[::-1] if reverse else direct) != (src_lang, tgt_lang):
                            continue
                        source, reference = row["src_text"], row["tgt_text"]
                        if (
                            not isinstance(source, str)
                            or not source.strip()
                            or not isinstance(reference, str)
                            or not reference.strip()
                        ):
                            raise ValueError(f"{file}: null or empty parallel text.")
                        if reverse:
                            source, reference = reference, source
                        uid = row.get("uniq_id")
                        if uid is None and row.get("id") is not None:
                            uid = f"{self.split}:{row['id']}"
                        elif uid is not None:
                            uid = f"{self.split}:{uid}"
                        if uid is not None:
                            if uid in seen_ids:
                                raise ValueError(
                                    f"Duplicate sentence ID {uid!r} for {src_lang}-{tgt_lang}."
                                )
                            seen_ids.add(uid)
                        extra = {"split": self.split}
                        if row.get("id") is not None:
                            extra["sentence_id"] = row["id"]
                        if row.get("domain") is not None:
                            extra["domain"] = row["domain"]
                        out.append(Pair(source, reference, uid, metadata=extra))
                        if limit is not None and len(out) >= limit:
                            return out
        return out

    def metadata(self):
        self._build_index()
        if self._metadata is not None:
            return self._metadata
        # Only files actually selected are fingerprinted. Do not include the
        # allow-list in the resume identity: adding languages must remain safe.
        files = [
            {
                "path": str(p.relative_to(self.path)) if self.path.is_dir() else p.name,
                "bytes": p.stat().st_size,
                "mtime_ns": p.stat().st_mtime_ns,
            }
            for p in self._files
        ]
        self._metadata = {
            "name": self.name,
            "adapter": "parquet",
            "path": str(self.path),
            "split": self.split,
            "bidirectional": self.bidirectional,
            "languages": sorted(self.languages) if self.languages is not None else None,
            "files": files,
            "files_fingerprint": hashlib.sha256(
                json.dumps(files, sort_keys=True).encode()
            ).hexdigest(),
        }
        return self._metadata
