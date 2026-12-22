import hashlib
import json
from collections.abc import Iterator
from pathlib import Path

from snagline.dedup import EventDeduplicator, _serialize


def test_dedup_duplicate_detection():
    dedup = EventDeduplicator()
    payload = {"key": "val", "count": 1}
    assert _serialize(payload) == json.dumps(payload, sort_keys=True)
    assert not dedup.is_duplicate(payload)
    assert dedup.is_duplicate(payload)
    assert not dedup.is_duplicate({"key": "val", "count": 2})


def test_non_json_values_are_stable_across_reordered_payloads() -> None:
    dedup = EventDeduplicator()
    tags = {"retry", "read", 1}
    payload = {"tags": tags, "steps": [b"\xff", Path("run/log")]}

    assert not dedup.is_duplicate(payload)
    assert dedup.is_duplicate(
        {"steps": [b"\xff", Path("run/log")], "tags": {1, "read", "retry"}}
    )
    assert not dedup.is_duplicate({**payload, "tags": {"retry"}})
    assert not dedup.is_duplicate({**payload, "steps": [b"\x00", Path("run/log")]})
    assert not dedup.is_duplicate({**payload, "steps": [b"\xff", Path("run/other")]})


def test_non_json_values_do_not_hide_distinct_json_events() -> None:
    dedup = EventDeduplicator()
    assert not dedup.is_duplicate({"value": {1, 2}})
    assert not dedup.is_duplicate({"value": [1, 2]})
    assert not dedup.is_duplicate({"value": b"data"})
    assert not dedup.is_duplicate({"value": "b'data'"})
    assert not dedup.is_duplicate({"value": Path("log")})
    assert not dedup.is_duplicate({"value": "log"})


def test_tag_shaped_json_does_not_hide_distinct_values() -> None:
    dedup = EventDeduplicator()
    assert not dedup.is_duplicate({"value": b"data"})
    digest = hashlib.sha256(b"data").hexdigest()
    assert not dedup.is_duplicate({"value": {"$bytes": digest}})
    assert not dedup.is_duplicate({"value": ["bytes", digest]})
    # Both events here need non-JSON handling, even after replacing the set.
    assert not dedup.is_duplicate({"file": Path("log"), "data": b"data"})
    assert not dedup.is_duplicate({"file": Path("log"), "data": ["bytes", digest]})
    assert not dedup.is_duplicate({"file": Path("log"), "tags": {1, 2}})
    assert not dedup.is_duplicate({"file": Path("log"), "tags": {"$set": ["1", "2"]}})


def test_set_fingerprint_is_stable_across_iteration_orders() -> None:
    class OrderedSet(set[str]):
        reverse = False

        def __iter__(self) -> Iterator[str]:
            return iter(sorted(super().__iter__(), reverse=self.reverse))

    ascending = OrderedSet(["red", "blue", "green", "yellow"])
    descending = OrderedSet(ascending)
    descending.reverse = True
    assert ascending == descending
    assert list(ascending) != list(descending)
    assert _serialize({"values": ascending}) == _serialize({"values": descending})


def test_memoryview_and_exception_arguments_are_stable() -> None:
    dedup = EventDeduplicator()
    assert not dedup.is_duplicate({"data": memoryview(b"same")})
    assert dedup.is_duplicate({"data": memoryview(b"same")})
    assert not dedup.is_duplicate({"data": memoryview(b"different")})

    assert not dedup.is_duplicate({"error": ValueError(1, 2)})
    assert dedup.is_duplicate({"error": ValueError(1, 2)})
    # These have the same str() but different argument tuples.
    assert not dedup.is_duplicate({"error": ValueError("(1, 2)")})


def test_binary_fingerprints_are_compact_and_content_sensitive() -> None:
    data = b"ab" * (1024 * 1024)
    assert len(_serialize({"data": data})) < 256
    dedup = EventDeduplicator()
    assert not dedup.is_duplicate({"data": data})
    assert dedup.is_duplicate({"data": bytearray(data)})
    assert not dedup.is_duplicate({"data": data[:-1] + b"c"})

    strided = memoryview(data)[::2]
    assert not dedup.is_duplicate({"data": strided})
    assert dedup.is_duplicate({"data": memoryview(b"a" * len(strided))})
    assert not dedup.is_duplicate({"data": memoryview(data)[1::2]})

    grid = memoryview(b"abcdefghijkl").cast("B", shape=(3, 4))
    assert not dedup.is_duplicate({"data": grid[::2]})
    assert dedup.is_duplicate({"data": memoryview(b"abcdijkl")})


def test_opaque_objects_are_not_suppressed_by_string_collisions() -> None:
    class Message:
        def __init__(self, event_id: str) -> None:
            self.event_id = event_id

        def __str__(self) -> str:
            return "same text"

    dedup = EventDeduplicator()
    first = {"message": Message("first")}
    second = {"message": Message("second")}
    assert not dedup.is_duplicate(first)
    assert not dedup.is_duplicate(second)
    assert not dedup.is_duplicate(first)
    assert not dedup.is_duplicate({"id": "first", "text": "same text"})
    assert dedup.is_duplicate({"id": "first", "text": "same text"})
    assert not dedup.is_duplicate({"id": "second", "text": "same text"})


def test_cyclic_payload_passes_through_without_affecting_other_events() -> None:
    payload: dict[str, object] = {"tags": {"retry"}}
    payload["self"] = payload
    dedup = EventDeduplicator()
    assert not dedup.is_duplicate(payload)
    assert not dedup.is_duplicate(payload)
    plain_cycle: list[object] = []
    plain_cycle.append(plain_cycle)
    assert not dedup.is_duplicate(plain_cycle)
    assert not dedup.is_duplicate({"tags": {"retry"}})
    assert dedup.is_duplicate({"tags": {"retry"}})
