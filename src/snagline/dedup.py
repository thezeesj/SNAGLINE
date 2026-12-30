# Copyright 2026 SNAGLINE contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Fingerprint deduplication for event payloads.

Maintains a bounded, insertion-ordered table of normalized payload digests to
suppress duplicate consecutive transmissions. The oldest retained fingerprint
is evicted first when the configured bound is exceeded.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from pathlib import PurePath
from typing import Any

DEFAULT_MAX_ENTRIES = 10_000


def _buffer_digest(value: bytes | bytearray | memoryview) -> str:
    """Hash binary content without building a hexadecimal copy of it."""
    if not isinstance(value, memoryview) or value.c_contiguous:
        return hashlib.sha256(value).hexdigest()

    digest = hashlib.sha256()
    if value.nbytes:
        # A non-contiguous view must copy its logical bytes. Slice along the
        # first axis to limit each copy to 64 KiB or one row, whichever is larger.
        row_size = value.nbytes // len(value)
        rows = max(1, (64 * 1024) // row_size)
        for start in range(0, len(value), rows):
            digest.update(value[start : start + rows].tobytes())
    return digest.hexdigest()


def _normalize(value: Any) -> Any:
    """Tag containers as well as extra types so user keys cannot imitate a tag."""
    if isinstance(value, dict):
        pairs = [(_normalize(k), _normalize(v)) for k, v in value.items()]
        return ("dict", sorted(pairs, key=json.dumps))
    if isinstance(value, (list, tuple)):
        return ("list", [_normalize(item) for item in value])
    if isinstance(value, (set, frozenset)):
        # Mixed element types may not be directly comparable.
        return ("set", sorted((_normalize(item) for item in value), key=json.dumps))
    if isinstance(value, (bytes, bytearray)):
        return ("bytes", _buffer_digest(value))
    if isinstance(value, memoryview):
        return ("memoryview", _buffer_digest(value))
    if isinstance(value, PurePath):
        return ("path", type(value).__module__, type(value).__qualname__, str(value))
    if isinstance(value, BaseException):
        return (
            "exception",
            type(value).__module__,
            type(value).__qualname__,
            _normalize(value.args),
        )
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"unsupported payload type: {type(value).__qualname__}")


def _serialize(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True)
    except TypeError:
        # Keep existing JSON fingerprints and separate the two encodings.
        return "extended:" + json.dumps(_normalize(value))


def _validate_max_entries(value: int | None) -> int | None:
    """Return a valid fingerprint-cache bound, or raise ``ValueError``."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"max_entries must be an integer >= 1 or None; got {value!r}")
    return value


class EventDeduplicator:
    """In-memory payload deduplication filter.

    Fingerprints cover JSON values, sets, binary data, paths and exceptions
    with supported arguments. Opaque objects and cyclic payloads pass through
    without caching a fingerprint. Their equivalence cannot be inferred safely
    from their string representation.

    The cache retains at most ``max_entries`` fingerprints (10,000 by default).
    When a new fingerprint exceeds the bound, the oldest inserted fingerprint is
    evicted first. Duplicate lookups do not refresh insertion order. Pass
    ``max_entries=None`` to retain fingerprints without a bound.

    Concurrent calls to ``is_duplicate`` and ``clear`` are serialized.
    """

    def __init__(self, max_entries: int | None = DEFAULT_MAX_ENTRIES) -> None:
        """Create a deduplicator with an optional fingerprint-cache bound."""
        self._max_entries = _validate_max_entries(max_entries)
        self._seen_hashes: OrderedDict[str, None] = OrderedDict()
        self._lock = threading.Lock()

    def is_duplicate(self, payload: Any) -> bool:
        """Check if payload digest has already been observed."""
        try:
            normalized = _serialize(payload)
        except (TypeError, ValueError, RecursionError):
            # Forward payloads that cannot be fingerprinted safely.
            return False
        h = hashlib.sha256(normalized.encode()).hexdigest()
        with self._lock:
            if h in self._seen_hashes:
                return True
            self._seen_hashes[h] = None
            if (
                self._max_entries is not None
                and len(self._seen_hashes) > self._max_entries
            ):
                self._seen_hashes.popitem(last=False)
            return False

    def clear(self) -> None:
        """Reset seen hashes to release fingerprint cache memory."""
        with self._lock:
            self._seen_hashes.clear()
