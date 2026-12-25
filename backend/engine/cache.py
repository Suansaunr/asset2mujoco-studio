"""Chained content-hash incremental cache (vertical pipeline + horizontal per-object caching).

Fingerprint rule:
    fingerprint = SHA256(node_type | canonical_params | upstream_fingerprints | input_file_signatures)[:16]

If a node's persisted `state.json` already has `cache_fingerprint == fingerprint` AND every
declared output artifact still exists on disk, the scheduler skips re-execution in <1ms!
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def file_signature(path: Path | None) -> str:
    """Fast deterministic content signature for a local input artifact (SHA-256 of bytes)."""
    if path is None or not path.exists() or not path.is_file():
        return "missing"
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def compute_fingerprint(
    node_type: str,
    params: dict[str, Any],
    *,
    upstream_fingerprints: dict[str, str] | None = None,
    input_files: list[Path] | None = None,
) -> str:
    payload = {
        "v": 1,
        "type": node_type,
        "params": params,
        "upstream": dict(sorted((upstream_fingerprints or {}).items())),
        "files": [f"{p.name}:{file_signature(p)}" for p in (input_files or [])],
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class ContentHashCache:
    """Evaluates vertical & horizontal cache hits against persisted node states and disk outputs."""

    @staticmethod
    def is_hit(
        node_state: dict[str, Any] | None,
        expected_fingerprint: str,
        required_files: list[Path] | None = None,
        *,
        force_rerun: bool = False,
    ) -> bool:
        if force_rerun or not node_state:
            return False
        if node_state.get("cache_fingerprint") != expected_fingerprint:
            return False
        for f in required_files or []:
            if not f.exists():
                return False
        return True
