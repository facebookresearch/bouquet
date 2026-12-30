# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
from pathlib import Path

from bouquet_eval.io import direction_path, is_complete, read_jsonl, write_jsonl


def test_direction_path():
    assert direction_path("/tmp/x", "eng_Latn", "fra_Latn") == Path(
        "/tmp/x/eng_Latn-fra_Latn.jsonl"
    )


def test_write_and_read_roundtrip(tmp_path):
    p = tmp_path / "out.jsonl"
    rows = [{"a": 1, "b": "héllo"}, {"a": 2, "b": "wörld"}]
    write_jsonl(p, rows)
    assert p.exists()
    assert read_jsonl(p) == rows


def test_is_complete_missing(tmp_path):
    assert not is_complete(tmp_path / "nope.jsonl")


def test_is_complete_empty(tmp_path):
    p = tmp_path / "empty.jsonl"
    p.write_text("")
    assert not is_complete(p)


def test_is_complete_corrupt(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text("not json\n")
    assert not is_complete(p)


def test_is_complete_with_expected_count(tmp_path):
    p = tmp_path / "ok.jsonl"
    write_jsonl(p, [{"x": 1}, {"x": 2}])
    assert is_complete(p)
    assert is_complete(p, expected_rows=2)
    assert not is_complete(p, expected_rows=3)


def test_atomic_write_no_partial_file_on_failure(tmp_path, monkeypatch):
    """If json.dumps explodes mid-write, the destination file should not exist or stay unchanged."""
    p = tmp_path / "atomic.jsonl"
    write_jsonl(p, [{"good": 1}])
    original = p.read_text()

    bad_rows = [{"ok": 1}, {"bad": object()}]  # object() is not JSON-serializable
    try:
        write_jsonl(p, bad_rows)
    except TypeError:
        pass
    # File should still contain the previous good content (atomic replace never happened).
    assert p.read_text() == original
    # And no leftover .tmp files in the dir (best-effort cleanup).
    assert not list(tmp_path.glob("*.tmp"))


def test_is_complete_validates_only_first_and_last(tmp_path):
    """Speed optimization: middle lines are trusted (writer is atomic).

    A file with valid first and last lines but garbage in the middle is
    considered complete -- this is the deliberate tradeoff that lets resume
    skip ~1M json.loads on large benchmark runs.
    """
    p = tmp_path / "mixed.jsonl"
    p.write_text('{"good": "first"}\nthis line is not json at all\n{"good": "last"}\n')
    assert is_complete(p)
    assert is_complete(p, expected_rows=3)


def test_is_complete_invalid_utf8(tmp_path):
    """Undecodable bytes mean incomplete, like bad JSON, rather than an error."""
    p = tmp_path / "bad_utf8.jsonl"
    # Last row cut inside a multibyte character.
    p.write_bytes('{"t": "ok"}\n{"t": "日本語"}\n'.encode()[:-4])
    assert not is_complete(p)
    # An invalid byte in a middle row: the middle is not parsed, but it is decoded.
    p.write_bytes(b'{"t": 1}\n{"t": "\xff"}\n{"t": 3}\n')
    assert not is_complete(p)


def test_is_complete_catches_bad_last_line(tmp_path):
    p = tmp_path / "trailing_garbage.jsonl"
    p.write_text('{"ok": 1}\nnot json\n')
    assert not is_complete(p)


def test_is_complete_single_valid_line(tmp_path):
    """Single-line file: first == last, must still pass."""
    p = tmp_path / "one.jsonl"
    p.write_text('{"only": 1}\n')
    assert is_complete(p)
    assert is_complete(p, expected_rows=1)
