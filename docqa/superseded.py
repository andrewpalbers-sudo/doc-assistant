"""Superseded documents: which file names have been replaced by which, so old sources are marked.

A folder given to `ingest` may hold `supersedes.json` at its root: a JSON object mapping an old
file name to its replacement's file name, e.g. {"Return_Policy_2023_OLD.pdf": "Refund_Policy_2026.pdf"}.
Names are matched exactly (case-sensitive) against a chunk's `doc_name`. The pairs are kept in the
index directory as `superseded.json`, so they survive a new Assistant on the same index.

A source whose file is an old name gets `SUPERSEDED by <new name>` in its header, but only when the
new name is also among the sources shown in that call; otherwise just `SUPERSEDED`, so a replacement
kept out of scope (allowed_docs) is never revealed.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path

PAIRS_FILE = "supersedes.json"


class SupersedeError(ValueError):
    """A malformed supersedes.json; the message says what to fix."""


def _name_problem(name) -> str | None:
    if not isinstance(name, str) or not name.strip():
        return "must be a non-empty string"
    if "/" in name or "\\" in name:
        return "must be a file name, not a path"
    return None


def validate_pairs(data, where: str) -> dict[str, str]:
    """Return the pairs if `data` is a valid old-name -> new-name object, else raise SupersedeError."""
    if not isinstance(data, dict):
        raise SupersedeError(f"{where}: must be a JSON object mapping an old file name to its replacement")
    for old, new in data.items():
        for label, name in (("old name", old), (f"replacement for {old!r}", new)):
            problem = _name_problem(name)
            if problem:
                raise SupersedeError(f"{where}: {label} {name!r} {problem}")
        if old == new:
            raise SupersedeError(f"{where}: {old!r} cannot supersede itself")
    cycle = _find_cycle(data)
    if cycle:
        raise SupersedeError(f"{where}: cycle {' -> '.join(cycle)}")
    return dict(data)


def _find_cycle(pairs: Mapping[str, str]) -> list[str] | None:
    """The first chain old -> new -> ... that returns to a name already on it, or None."""
    for start in pairs:
        chain, name = [start], pairs[start]
        while name in pairs:
            if name in chain:
                return chain[chain.index(name):] + [name]
            chain.append(name)
            name = pairs[name]
    return None


def load_pairs_file(root: Path) -> dict[str, str] | None:
    """Read `supersedes.json` at the root of a folder; None when `root` is not a folder or has none."""
    path = Path(root) / PAIRS_FILE
    if not Path(root).is_dir() or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))  # tolerate a BOM (Windows Notepad)
    except ValueError as e:
        raise SupersedeError(f"{path}: not valid JSON ({e})") from e
    return validate_pairs(data, str(path))


def marker(doc_name: str, superseded: Mapping[str, str] | None, names_in_call: Iterable[str]) -> str:
    """Header suffix for one source: '', ' SUPERSEDED' or ' SUPERSEDED by <new name>'."""
    new = (superseded or {}).get(doc_name)
    if new is None:
        return ""
    return f" SUPERSEDED by {new}" if new in set(names_in_call) else " SUPERSEDED"


def superseded_names(doc_names: Iterable[str], superseded: Mapping[str, str] | None) -> list[str]:
    """The old names among `doc_names`, once each, in first-seen order."""
    pairs = superseded or {}
    return list(dict.fromkeys(n for n in doc_names if n in pairs))
