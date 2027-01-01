"""Tests for the versioned, per-tenant BaselineStore (P1 item 6)."""

from __future__ import annotations

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from snagline.baseline import BaselineProfile
from snagline.baseline_store import (
    BaselineStore,
    _atomic_write_json,
    capture_from_jsonl,
)


def _trajectory(tmp_path):
    path = tmp_path / "healthy.jsonl"
    rows = [
        {
            "step_id": str(i),
            "episode_id": "ep",
            "timestamp": 1.0 + i,
            "action_type": "tool_call",
            "action_signature": "SIG",
            "tool_name": "search",
            "latency_ms": 100.0 + i,
        }
        for i in range(5)
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return str(path)


def test_store_save_and_load_latest(tmp_path):
    store = BaselineStore(str(tmp_path / "store"))
    profile = BaselineProfile()
    profile.total_steps = 5
    store.save(profile, tenant="acme", deployment="prod")
    loaded = store.load(tenant="acme", deployment="prod")
    assert loaded is not None
    assert loaded.total_steps == 5


def test_store_versions_and_rollback(tmp_path):
    store = BaselineStore(str(tmp_path / "store"))
    v1 = store.save(BaselineProfile(), tenant="t", deployment="d")
    p2 = BaselineProfile()
    p2.total_steps = 9
    v2 = store.save(p2, tenant="t", deployment="d")
    versions = store.list_versions("t", "d")
    assert versions == [v1, v2]
    # load() returns the newest.
    assert store.load("t", "d").total_steps == 9  # type: ignore[union-attr]
    # A specific older version can still be fetched.
    assert store.load_version("t", "d", v1).total_steps == 0  # type: ignore[union-attr]


def test_store_isolation_by_tenant(tmp_path):
    store = BaselineStore(str(tmp_path / "store"))
    p = BaselineProfile()
    p.total_steps = 3
    store.save(p, tenant="acme", deployment="prod")
    # Different tenant has nothing.
    assert store.load(tenant="other", deployment="prod") is None


def test_store_prunes_old_versions(tmp_path):
    store = BaselineStore(str(tmp_path / "store"), max_versions=3)
    for _ in range(5):
        store.save(BaselineProfile(), tenant="t", deployment="d")
    assert len(store.list_versions("t", "d")) == 3


def test_capture_from_jsonl_fits_and_stores(tmp_path):
    store = BaselineStore(str(tmp_path / "store"))
    version = capture_from_jsonl(
        store, _trajectory(tmp_path), tenant="acme", deployment="prod"
    )
    loaded = store.load_version("acme", "prod", version)
    assert loaded is not None
    assert loaded.total_steps == 5
    assert "search" in loaded.tools


def test_prune_is_chronological_not_lexicographic(tmp_path):
    # Issue #451 defect 1: variable-width custom ids pruned by string sort
    # deletes the wrong version. "9" sorts after "10"/"11" lexicographically,
    # so lexicographic pruning kept "9" (the actual oldest) and dropped "10".
    store = BaselineStore(str(tmp_path / "store"), max_versions=2)
    for v in ("9", "10", "11"):
        store.save(BaselineProfile(), tenant="t", deployment="d", version=v)
    assert sorted(store.list_versions("t", "d")) == ["10", "11"]


def test_prune_never_deletes_the_just_written_version(tmp_path):
    # Issue #451 defect 1, sharpest case: at max_versions=1, writing "b" then
    # "a" must keep "a" (the newest), not delete it. Lexicographic pruning
    # deleted "a.json" while latest.json still resolved to it -- the newest
    # baseline was unrecoverable for rollback.
    store = BaselineStore(str(tmp_path / "store"), max_versions=1)
    store.save(BaselineProfile(), tenant="t", deployment="d", version="b")
    p = BaselineProfile()
    p.total_steps = 7
    store.save(p, tenant="t", deployment="d", version="a")
    assert store.list_versions("t", "d") == ["a"]
    rolled_back = store.load_version("t", "d", "a")
    assert rolled_back is not None and rolled_back.total_steps == 7


@pytest.mark.parametrize("bad", ["a/b", "../../evil", "..", ".", "  ", "a\\b", "-x"])
def test_save_rejects_unsafe_version_ids(tmp_path, bad):
    # Issue #451 defect 2: a version id with a path separator crashed save()
    # mid-write *after* advertising the id, and ".." escaped the scope dir.
    # Reject up front, before any file is written.
    store = BaselineStore(str(tmp_path / "store"))
    with pytest.raises(ValueError, match="version id"):
        store.save(BaselineProfile(), tenant="t", deployment="d", version=bad)
    # Nothing leaked outside the scope's versions/ dir (and no partial write).
    stray = [
        p
        for p in (tmp_path / "store").rglob("*.json")
        if p.parent.name != "versions" and p.name != "latest.json"
    ]
    assert stray == [], f"unsafe id wrote outside versions/: {stray}"


def test_save_empty_version_falls_back_to_safe_default(tmp_path):
    # An empty id is falsy and folds to the synthesized time-based default,
    # which is path-safe -- so it must NOT raise (the reject path is for
    # truthy-but-unsafe ids like whitespace or separators).
    store = BaselineStore(str(tmp_path / "store"))
    v = store.save(BaselineProfile(), tenant="t", deployment="d", version="")
    assert store.load_version("t", "d", v) is not None


def test_load_version_rejects_unsafe_id(tmp_path):
    # The read path builds the same on-disk path, so ".." on load must not
    # traverse out of the scope dir either.
    store = BaselineStore(str(tmp_path / "store"))
    store.save(BaselineProfile(), tenant="t", deployment="d", version="v1")
    with pytest.raises(ValueError, match="version id"):
        store.load_version("t", "d", "../../../etc/passwd")


@pytest.mark.parametrize(
    "tenant,deployment",
    [
        ("../escaped", "prod"),
        ("..", ".."),
        ("t", "../../out"),
        ("a/b", "d"),
        ("a\\b", "d"),
        ("", "d"),
        ("t", ""),
        ("t", "  "),
        ("-t", "d"),
        ("t", "."),
    ],
)
def test_scope_segments_are_validated_as_path_safe(tmp_path, tenant, deployment):
    # Issue #770: tenant/deployment were joined into root/<tenant>/<deployment>
    # with no validation, so "../.." wrote and read outside root_dir. Every
    # path funnels through _scope_dir, so the same check covers save, load,
    # load_version and list_versions. Nothing may be written before the raise.
    store = BaselineStore(str(tmp_path / "store"))
    with pytest.raises(ValueError, match="path-safe component"):
        store.save(
            BaselineProfile(), tenant=tenant, deployment=deployment, version="v1"
        )
    with pytest.raises(ValueError, match="path-safe component"):
        store.load(tenant=tenant, deployment=deployment)
    with pytest.raises(ValueError, match="path-safe component"):
        store.list_versions(tenant=tenant, deployment=deployment)
    # No partial write and nothing escaped the store root.
    assert list((tmp_path / "store").rglob("*.json")) == []
    assert not (tmp_path / "escaped").exists()


def test_scope_segment_error_names_the_offending_field(tmp_path):
    # The two segments share one validator; the message must say which one was
    # bad, so an operator can fix the right input.
    store = BaselineStore(str(tmp_path / "store"))
    with pytest.raises(ValueError, match="baseline tenant"):
        store.save(BaselineProfile(), tenant="../x", deployment="prod", version="v1")
    with pytest.raises(ValueError, match="baseline deployment"):
        store.save(BaselineProfile(), tenant="t", deployment="../x", version="v1")


def test_legitimate_scope_names_still_round_trip(tmp_path):
    # The new guard must not collaterally reject names the regex was designed
    # around: dotted, dashed and underscored multi-word scopes are the norm.
    store = BaselineStore(str(tmp_path / "store"))
    store.save(
        BaselineProfile(), tenant="acme-corp", deployment="prod_v2.eu", version="v1"
    )
    assert store.list_versions("acme-corp", "prod_v2.eu") == ["v1"]
    assert store.load("acme-corp", "prod_v2.eu") is not None
    assert store.load_version("acme-corp", "prod_v2.eu", "v1") is not None


# --- issue #1006: max_versions must be a positive integer --------------------

_NOT_A_COUNT = [True, False, 1.5, 2.0, "10", None, [3]]


@pytest.mark.parametrize("bad", _NOT_A_COUNT)
def test_constructor_rejects_non_integer_max_versions(tmp_path, bad: object) -> None:
    # A bool is an int in Python and 1.5 passes ``< 1``, so each of these used
    # to be stored verbatim (or raised a bare TypeError for str / None).
    with pytest.raises(ValueError, match="max_versions must be an integer >= 1"):
        BaselineStore(str(tmp_path / "store"), max_versions=bad)  # type: ignore[arg-type]
    assert not (tmp_path / "store").exists()


@pytest.mark.parametrize("bad", [b for b in _NOT_A_COUNT if b is not None])
def test_save_rejects_non_integer_max_versions(tmp_path, bad: object) -> None:
    root = tmp_path / "store"
    store = BaselineStore(str(root), max_versions=3)
    store.save(BaselineProfile(), version="v0")
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*.json")}
    with pytest.raises(
        ValueError, match=r"max_versions must be an integer >= 1.*save\(\)"
    ):
        store.save(BaselineProfile(), version="v1", max_versions=bad)  # type: ignore[arg-type]
    # Rejected before any file is touched: no version the caller never heard of,
    # and the latest pointer is not rewritten either.
    assert store.list_versions() == ["v0"]
    after = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*.json")}
    assert after == before
    assert not list(root.rglob("*.tmp"))


def test_fractional_max_versions_no_longer_fails_on_the_second_save(tmp_path) -> None:
    # The reported repro: the first save succeeded, the second wrote its
    # version file and then raised TypeError from the slice in _prune.
    with pytest.raises(ValueError, match="max_versions"):
        BaselineStore(str(tmp_path / "store"), max_versions=1.5)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [0, -1])
def test_zero_and_negative_max_versions_still_raise(tmp_path, bad: int) -> None:
    with pytest.raises(ValueError, match="max_versions must be >= 1"):
        BaselineStore(str(tmp_path / "store"), max_versions=bad)
    store = BaselineStore(str(tmp_path / "store"))
    with pytest.raises(ValueError, match=r"max_versions must be >= 1.*save\(\)"):
        store.save(BaselineProfile(), max_versions=bad)


def test_integer_max_versions_prunes_as_before(tmp_path) -> None:
    store = BaselineStore(str(tmp_path / "store"), max_versions=2)
    for version in ("v0", "v1", "v2"):
        store.save(BaselineProfile(), version=version)
    assert store.list_versions() == ["v1", "v2"]
    # The per-call override still wins, and never prunes the version it wrote.
    store.save(BaselineProfile(), version="v3", max_versions=1)
    assert store.list_versions() == ["v3"]
    # save(max_versions=None) means "use the store's limit".
    store.save(BaselineProfile(), version="v4", max_versions=None)
    assert store.list_versions() == ["v3", "v4"]


def test_save_long_version_id_round_trips(tmp_path):
    # Issue #1194: a valid path-safe version id can be long enough that
    # "<id>.json" fits the 255-character filename limit while the sibling temp
    # name ("<id>.json.<random>.tmp") does not. The temp name must stay short
    # so save() succeeds and the version can be loaded back.
    version = "a" * 245
    assert len(version + ".json") == 250
    store = BaselineStore(str(tmp_path / "store"))
    saved = store.save(BaselineProfile(), tenant="t", deployment="d", version=version)
    assert saved == version
    assert store.load_version("t", "d", version) is not None
    assert store.list_versions("t", "d") == [version]
    assert store.load("t", "d") is not None
    versions = tmp_path / "store" / "t" / "d" / "versions"
    assert [p.name for p in versions.iterdir()] == [version + ".json"]


def test_atomic_write_json_concurrent_writers_same_target(tmp_path) -> None:
    # Issue #1138: concurrent writers of one target shared a fixed
    # ``<name>.tmp`` path and raced (FileNotFoundError / torn JSON).
    target = tmp_path / "latest.json"
    errors: list[BaseException] = []

    def writer(value: int) -> None:
        try:
            for _ in range(50):
                _atomic_write_json(target, {"v": value, "pad": "x" * 2000})
        except BaseException as exc:  # noqa: BLE001 - collected and asserted
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["v"] in range(4)
    assert payload["pad"] == "x" * 2000
    assert not list(tmp_path.glob("*.tmp"))


def test_concurrent_saves_preserve_latest_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first_at_prune = threading.Event()
    second_at_prune = threading.Event()
    resume_first = threading.Event()
    resume_second = threading.Event()
    prune = BaselineStore._prune

    def pause_before_prune(
        store: BaselineStore,
        tenant: str,
        deployment: str,
        limit: int,
        keep: str | None = None,
    ) -> None:
        if keep == "first":
            first_at_prune.set()
            assert resume_first.wait(timeout=10)
        elif keep == "second":
            second_at_prune.set()
            assert resume_second.wait(timeout=10)
        prune(store, tenant, deployment, limit, keep)

    monkeypatch.setattr(BaselineStore, "_prune", pause_before_prune)
    first_store = BaselineStore(str(tmp_path), max_versions=1)
    second_store = BaselineStore(str(tmp_path), max_versions=1)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(
            first_store.save, BaselineProfile(fitted_at=1.0), version="first"
        )
        try:
            assert first_at_prune.wait(timeout=10)
            second = pool.submit(
                second_store.save, BaselineProfile(fitted_at=2.0), version="second"
            )
            # Without a save lock, the second writer can flip latest before
            # the first prunes. Always let the first writer prune first.
            second_at_prune.wait(timeout=1)
            resume_first.set()
            assert first.result(timeout=10) == "first"
        finally:
            resume_first.set()
            resume_second.set()
        assert second.result(timeout=10) == "second"

    assert second_store.list_versions() == ["second"]
    latest = second_store.load()
    history = second_store.load_version("default", "default", "second")
    assert latest is not None
    assert history is not None
    assert latest.to_dict() == history.to_dict()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows file sharing rules")
def test_atomic_write_json_retries_when_a_reader_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "latest.json"
    _atomic_write_json(target, {"v": 1})

    with target.open(encoding="utf-8") as reader:

        def release_reader(_delay: float) -> None:
            reader.close()

        monkeypatch.setattr("snagline.baseline_store.time.sleep", release_reader)
        _atomic_write_json(target, {"v": 2})

    assert json.loads(target.read_text(encoding="utf-8")) == {"v": 2}
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.skipif(sys.platform != "win32", reason="Windows file sharing rules")
def test_atomic_write_json_leaves_old_file_when_target_stays_open(
    tmp_path: Path,
) -> None:
    target = tmp_path / "latest.json"
    _atomic_write_json(target, {"v": 1})

    with target.open(encoding="utf-8"), pytest.raises(PermissionError):
        _atomic_write_json(target, {"v": 2})

    assert json.loads(target.read_text(encoding="utf-8")) == {"v": 1}
    assert not list(tmp_path.glob("*.tmp"))


def test_atomic_write_json_failed_write_cleans_up_temp_file(tmp_path) -> None:
    # Issue #1138: a failed dump must not leave its temp file behind, and
    # must not clobber the previous target contents.
    target = tmp_path / "latest.json"
    _atomic_write_json(target, {"v": 1})
    with pytest.raises(TypeError):
        _atomic_write_json(target, {"v": object()})  # type: ignore[dict-item]
    assert json.loads(target.read_text(encoding="utf-8")) == {"v": 1}
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("bad_profile", [object(), None, {"a": 1}])
def test_save_rejects_non_baseline_profile_without_creating_dirs(
    tmp_path: Path, bad_profile: object
) -> None:
    root = tmp_path / "store"
    store = BaselineStore(str(root))
    with pytest.raises(ValueError, match="profile"):
        store.save(bad_profile)  # type: ignore[arg-type]
    assert not root.exists()
