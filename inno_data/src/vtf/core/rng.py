"""Deterministic RNG utilities and canonical hashing."""

from __future__ import annotations

import hashlib
import json
import random
from typing import Any

import numpy as np


def make_rng(seed: int) -> tuple[random.Random, np.random.Generator]:
    """Create deterministic Python and NumPy RNG instances from an integer seed."""
    py_rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    return py_rng, np_rng


def canonical_json(obj: Any) -> str:
    """Serialize a dict or Pydantic model to canonical deterministic JSON."""
    if hasattr(obj, "model_dump"):
        obj = obj.model_dump(mode="json")
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_bytes(data: bytes) -> str:
    """Return lowercase hex SHA-256 digest for raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    """Return lowercase hex SHA-256 digest for UTF-8 text."""
    return sha256_bytes(text.encode("utf-8"))


def sha256_json(obj: Any) -> str:
    """Return deterministic SHA-256 digest for a JSON-serializable object or Pydantic model."""
    return sha256_text(canonical_json(obj))
