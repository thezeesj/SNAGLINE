Fixes #780

## What

`verify_audit_log_file` and `_load_existing` now detect tail truncation — deleting the most recent audit entries, the easiest way to erase a denied `rm -rf /`, which the hash chain alone can never see because the prefix of a valid chain is itself a valid chain.

The fix is the out-of-band witness option (a) from the issue: a sidecar manifest at `<log>.manifest` recording the entry count and the last entry's hash — a high-water mark, rewritten atomically (temp file + `os.replace`) after every append and after every load of an intact log. Verification compares the file against it:

- fewer entries than the manifest records — a cut tail — fails with `Audit log truncated: the manifest records 5 entries, the file has 3`;
- the same count but a different last entry hash — the tail cut and replaced with fresh, correctly chained entries, which the chain check fully accepts — fails with `Audit log rewritten`;
- more entries than the manifest records still verifies: an append writes the log line before the manifest, so a crash between the two leaves the witness one behind; the next append or load catches it up (loading a log whose witness is behind repairs it, covered by a test);
- a manifest that exists but cannot be parsed fails verification — a witness present but unreadable must not be ignored;
- a log with no manifest (written before the witness existed, or with the sidecar deleted) keeps the chain-only guarantee, which `docs/SECURITY_AUDIT.md` now states precisely instead of the old "any … unauthorized deletion … is immediately flagged" overpromise; loading such a log establishes the witness going forward.

`_load_existing` treats a manifest disagreement exactly like a broken chain: `AuditLogError` under `fail_closed=True`, a logged warning plus load in fail-open. The index-sequence check the issue asked for (start at 0, +1 each entry) was already in `verify()` and is unchanged.

## How I tested

- The issue's repro now prints `(True, None)`, `(False, 'Audit log truncated: the manifest records 5 entries, the file has 3')`, `(False, 'Broken index at line 3…')` — the middle deletion was and still is caught.
- Eight new tests in `tests/test_security_audit.py`: truncation detected, same-count tail rewrite detected, crash window tolerated and repaired, fail-closed raise, fail-open warning, malformed manifest fails, manifest-less log keeps the documented blind spot, and the manifest's content/atomicity after appends.
- Gates, as in CONTRIBUTING: `ruff check src tests` and `ruff format --check` clean; `mypy src tests` reports no new errors (the 11 pre-existing ones in `auto/anthropic.py` and `auto/openai.py` reproduce on master); `python -m pytest tests/ -q` — 2718 passed, 5 skipped, plus one pre-existing order-dependent flake in `test_baseline_store.py` that also fails alone on master; `python benchmarks/detection_accuracy.py --fixtures benchmarks/fixtures --format table` — macro-F1 0.963, 0 healthy controls fired (no detector was touched).

An AI coding assistant (GLM, by Z.ai) helped write this, under my direction; I reviewed the design against the issue and ran the gates.
