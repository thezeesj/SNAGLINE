import hashlib
import json
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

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


def test_default_cache_keeps_the_most_recent_ten_thousand_payloads() -> None:
    dedup = EventDeduplicator()

    for n in range(10_001):
        assert not dedup.is_duplicate({"n": n})

    assert len(dedup._seen_hashes) == 10_000
    assert dedup.is_duplicate({"n": 1})
    assert dedup.is_duplicate({"n": 10_000})
    assert not dedup.is_duplicate({"n": 0})
    assert len(dedup._seen_hashes) == 10_000


def test_bound_evicts_oldest_insertion_and_keeps_recent_duplicates() -> None:
    dedup = EventDeduplicator(max_entries=2)

    assert not dedup.is_duplicate("first")
    assert not dedup.is_duplicate("second")
    # A duplicate lookup does not refresh insertion age.
    assert dedup.is_duplicate("first")
    assert not dedup.is_duplicate("third")

    assert list(dedup._seen_hashes) == [
        hashlib.sha256(b'"second"').hexdigest(),
        hashlib.sha256(b'"third"').hexdigest(),
    ]
    assert dedup.is_duplicate("second")
    assert dedup.is_duplicate("third")
    assert not dedup.is_duplicate("first")


def test_max_entries_none_explicitly_keeps_an_unbounded_cache() -> None:
    dedup = EventDeduplicator(max_entries=None)

    for n in range(10_001):
        assert not dedup.is_duplicate({"n": n})

    assert len(dedup._seen_hashes) == 10_001
    assert dedup.is_duplicate({"n": 0})


@pytest.mark.parametrize("value", [True, False, "5", 5.0, 0, -1, []])
def test_invalid_max_entries_is_rejected(value: object) -> None:
    with pytest.raises(ValueError, match="max_entries") as raised:
        EventDeduplicator(max_entries=value)  # type: ignore[arg-type]
    assert repr(value) in str(raised.value)


def test_clear_empties_a_bounded_cache_without_disabling_the_bound() -> None:
    dedup = EventDeduplicator(max_entries=2)
    assert not dedup.is_duplicate("first")
    assert not dedup.is_duplicate("second")

    dedup.clear()
    assert len(dedup._seen_hashes) == 0
    assert not dedup.is_duplicate("first")
    assert not dedup.is_duplicate("second")
    assert not dedup.is_duplicate("third")
    assert dedup.is_duplicate("second")
    assert dedup.is_duplicate("third")


def test_unfingerprintable_payloads_neither_count_nor_evict_entries() -> None:
    dedup = EventDeduplicator(max_entries=1)
    opaque = object()

    assert not dedup.is_duplicate({"opaque": opaque})
    assert not dedup.is_duplicate({"opaque": opaque})
    assert len(dedup._seen_hashes) == 0

    assert not dedup.is_duplicate({"value": 1})
    assert not dedup.is_duplicate({"opaque": opaque})
    assert dedup.is_duplicate({"value": 1})


def test_concurrent_same_payload_is_reported_new_once() -> None:
    dedup = EventDeduplicator(max_entries=32)
    worker_count = 16
    start = threading.Barrier(worker_count)
    results: list[bool] = []

    def worker() -> None:
        start.wait()
        results.append(dedup.is_duplicate({"same": "payload"}))

    threads = [threading.Thread(target=worker) for _ in range(worker_count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert results.count(False) == 1
    assert results.count(True) == worker_count - 1


def test_concurrent_insertions_and_clear_keep_the_bound_without_errors() -> None:
    dedup = EventDeduplicator(max_entries=8)
    worker_count = 8
    start = threading.Barrier(worker_count)
    errors: list[BaseException] = []

    def worker(worker_id: int) -> None:
        start.wait()
        try:
            for n in range(500):
                dedup.is_duplicate((worker_id, n))
                if n % 3 == 0:
                    dedup.clear()
        except BaseException as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=worker, args=(worker_id,))
        for worker_id in range(worker_count)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert len(dedup._seen_hashes) <= 8
