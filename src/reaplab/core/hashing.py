"""Canonical hashing: config hashes and streamed artifact hashes (PRD §5 reproducibility)."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

_CHUNK = 1024 * 1024
_CACHE_MIN_BYTES = 1024 * 1024  # only cache >= 1 MiB files (e.g. multi-GB GGUFs)
_CACHE_EDGE_BYTES = 4096
_CACHE_MAX_ENTRIES = 64

_LargeFileKey = tuple[str, int, int, int, int, int, bytes, bytes, bytes]
_LARGE_FILE_CACHE: OrderedDict[_LargeFileKey, str] = OrderedDict()
_CACHE_LOCK = threading.Lock()


def canonical_json(obj: Any) -> str:
    """Deterministic JSON: sorted keys, compact separators, no NaN."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def canonical_hash(obj: Any, length: int = 12) -> str:
    """Short stable hash of any JSON-serializable object."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()[:length]


def file_hash(path: str | Path) -> str:
    """Streamed sha256 of one file (safe for multi-GB GGUFs).

    Regular files >= 1 MiB are memoized in a bounded, thread-safe cache keyed on
    (resolved path, dev, ino, size, mtime_ns, ctime_ns, head/mid/tail 4 KiB slices)
    via ``fstat`` on the open descriptor, so repeated ``config_hash()`` /
    ``artifact_hash()`` calls across sweep stages do not re-read multi-GB GGUFs.
    """
    p = Path(path)
    with open(p, "rb") as f:
        st = os.fstat(f.fileno())
        if stat.S_ISREG(st.st_mode) and st.st_size >= _CACHE_MIN_BYTES:
            resolved = str(p.resolve())
            head = f.read(_CACHE_EDGE_BYTES)
            f.seek(st.st_size // 2)
            mid = f.read(_CACHE_EDGE_BYTES)
            f.seek(st.st_size - _CACHE_EDGE_BYTES)
            tail = f.read(_CACHE_EDGE_BYTES)
            key: _LargeFileKey = (
                resolved,
                st.st_dev,
                st.st_ino,
                st.st_size,
                st.st_mtime_ns,
                st.st_ctime_ns,
                head,
                mid,
                tail,
            )
            with _CACHE_LOCK:
                cached = _LARGE_FILE_CACHE.get(key)
                if cached is not None:
                    _LARGE_FILE_CACHE.move_to_end(key)
                    return cached
            f.seek(0)
            h = hashlib.sha256()
            while chunk := f.read(_CHUNK):
                h.update(chunk)
            digest = h.hexdigest()
            st_after = os.fstat(f.fileno())
            if (st_after.st_size, st_after.st_mtime_ns, st_after.st_ctime_ns) == (
                st.st_size,
                st.st_mtime_ns,
                st.st_ctime_ns,
            ):
                with _CACHE_LOCK:
                    _LARGE_FILE_CACHE[key] = digest
                    _LARGE_FILE_CACHE.move_to_end(key)
                    if len(_LARGE_FILE_CACHE) > _CACHE_MAX_ENTRIES:
                        _LARGE_FILE_CACHE.popitem(last=False)
            return digest

        h = hashlib.sha256()
        while chunk := f.read(_CHUNK):
            h.update(chunk)
        return h.hexdigest()


def dir_hash(path: str | Path) -> str:
    """Order-independent hash of a directory tree: sorted relative paths + content hashes."""
    root = Path(path)
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(p.relative_to(root).as_posix().encode("utf-8"))
            h.update(bytes.fromhex(file_hash(p)))
    return h.hexdigest()


def artifact_hash(path: str | Path) -> str:
    """Hash a file or a checkpoint directory uniformly."""
    p = Path(path)
    return file_hash(p) if p.is_file() else dir_hash(p)
