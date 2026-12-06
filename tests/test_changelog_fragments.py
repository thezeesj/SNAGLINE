"""Changelog fragments must compile without ever touching shared anchors.

PRs add one file under ``changelog.d`` instead of editing the
``[Unreleased]`` section of ``CHANGELOG.md``, so parallel PRs cannot
conflict with each other. ``.github/scripts/compile_changelog_fragments.py``
turns the fragments into bullets at release time. These tests pin the
naming contract, the insertion behaviour, and the fail-closed cases by
running the script the way the release workflow runs it.
"""

from __future__ import annotations

import pathlib
import subprocess
import sys

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
_SCRIPT = _REPO_ROOT / ".github" / "scripts" / "compile_changelog_fragments.py"
_FRAGMENT_DIR = _REPO_ROOT / "changelog.d"

_CHANGELOG = """\
# Changelog

## [Unreleased]

### Fixed
- Existing entry (#800).

## [0.1.0] - 2026-08-27

- Initial release.
"""


def _run(tmp_path: pathlib.Path, *extra_args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(_SCRIPT),
            "--changelog",
            str(tmp_path / "CHANGELOG.md"),
            "--fragment-dir",
            str(tmp_path / "changelog.d"),
            *extra_args,
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def _setup(tmp_path: pathlib.Path, changelog: str = _CHANGELOG) -> pathlib.Path:
    (tmp_path / "CHANGELOG.md").write_text(changelog)
    fragment_dir = tmp_path / "changelog.d"
    fragment_dir.mkdir()
    return fragment_dir


def test_compile_appends_to_existing_subsection_and_deletes_fragments(
    tmp_path: pathlib.Path,
) -> None:
    fragment_dir = _setup(tmp_path)
    (fragment_dir / "853.fixed.md").write_text("First new fix.\n")
    (fragment_dir / "842.fixed.md").write_text("Second new fix (#842).\n")

    result = _run(tmp_path)

    assert result.returncode == 0, result.stderr
    compiled = (tmp_path / "CHANGELOG.md").read_text()
    # Sorted by issue number inside the subsection, after existing entries.
    assert (
        compiled.index("- Existing entry (#800).")
        < compiled.index("- Second new fix (#842).")
        < compiled.index("- First new fix. (#853)")
    )
    assert "## [0.1.0]" in compiled
    assert list(fragment_dir.iterdir()) == []


def test_compile_creates_missing_subsection(tmp_path: pathlib.Path) -> None:
    fragment_dir = _setup(tmp_path)
    (fragment_dir / "12.added.md").write_text("Brand new capability.\n")

    result = _run(tmp_path)

    assert result.returncode == 0, result.stderr
    compiled = (tmp_path / "CHANGELOG.md").read_text()
    assert "### Added" in compiled
    assert "- Brand new capability. (#12)" in compiled
    # The versioned history below Unreleased is untouched.
    assert compiled.index("### Added") < compiled.index("## [0.1.0]")


def test_orphan_fragment_without_issue_number(tmp_path: pathlib.Path) -> None:
    fragment_dir = _setup(tmp_path)
    (fragment_dir / "+changelog-fragments.changed.md").write_text(
        "Internal release-process change.\n"
    )

    result = _run(tmp_path)

    assert result.returncode == 0, result.stderr
    compiled = (tmp_path / "CHANGELOG.md").read_text()
    bullet = next(
        line for line in compiled.splitlines() if line.startswith("- Internal")
    )
    assert "(#" not in bullet


def test_invalid_fragment_name_fails_closed(tmp_path: pathlib.Path) -> None:
    fragment_dir = _setup(tmp_path)
    (fragment_dir / "notes.md").write_text("Not a fragment name.\n")
    before = (tmp_path / "CHANGELOG.md").read_text()

    result = _run(tmp_path)

    assert result.returncode == 1
    assert "notes.md" in result.stderr
    assert (tmp_path / "CHANGELOG.md").read_text() == before


def test_unknown_fragment_type_fails_closed(tmp_path: pathlib.Path) -> None:
    fragment_dir = _setup(tmp_path)
    (fragment_dir / "853.breaking.md").write_text("Wrong suffix.\n")

    result = _run(tmp_path)

    assert result.returncode == 1
    assert "853.breaking.md" in result.stderr


def test_empty_fragment_body_fails_closed(tmp_path: pathlib.Path) -> None:
    fragment_dir = _setup(tmp_path)
    (fragment_dir / "853.fixed.md").write_text("  \n")

    result = _run(tmp_path)

    assert result.returncode == 1
    assert "empty" in result.stderr


def test_missing_unreleased_section_fails_closed(tmp_path: pathlib.Path) -> None:
    fragment_dir = _setup(
        tmp_path, changelog="# Changelog\n\n## [0.1.0] - 2026-08-27\n\n- Initial.\n"
    )
    (fragment_dir / "853.fixed.md").write_text("New fix.\n")

    result = _run(tmp_path)

    assert result.returncode == 1
    assert "[Unreleased]" in result.stderr
    # Fragment is preserved for a retry after the changelog is repaired.
    assert (fragment_dir / "853.fixed.md").is_file()


def test_check_mode_validates_without_writing(tmp_path: pathlib.Path) -> None:
    fragment_dir = _setup(tmp_path)
    (fragment_dir / "853.fixed.md").write_text("New fix.\n")
    before = (tmp_path / "CHANGELOG.md").read_text()

    result = _run(tmp_path, "--check")

    assert result.returncode == 0, result.stderr
    assert (tmp_path / "CHANGELOG.md").read_text() == before
    assert (fragment_dir / "853.fixed.md").is_file()


def test_no_fragments_is_a_noop(tmp_path: pathlib.Path) -> None:
    _setup(tmp_path)
    before = (tmp_path / "CHANGELOG.md").read_text()

    result = _run(tmp_path)

    assert result.returncode == 0, result.stderr
    assert (tmp_path / "CHANGELOG.md").read_text() == before


def test_readme_in_fragment_dir_is_ignored(tmp_path: pathlib.Path) -> None:
    fragment_dir = _setup(tmp_path)
    (fragment_dir / "README.md").write_text("# Fragments\n")

    result = _run(tmp_path)

    assert result.returncode == 0, result.stderr
    assert (fragment_dir / "README.md").is_file()


def test_shipped_fragment_dir_is_valid() -> None:
    """Every file actually shipped in changelog.d must parse (CI gate)."""
    result = subprocess.run(
        [sys.executable, str(_SCRIPT), "--check"],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert _FRAGMENT_DIR.is_dir()
