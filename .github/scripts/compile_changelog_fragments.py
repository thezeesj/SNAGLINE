#!/usr/bin/env python3
"""Compile ``changelog.d`` fragments into ``CHANGELOG.md``.

Each pull request adds one small file under ``changelog.d`` named
``<issue>.<type>.md`` (or ``+<slug>.<type>.md`` when no issue exists),
instead of editing ``CHANGELOG.md`` directly. Two PRs editing the
``[Unreleased]`` section of one shared file always conflict at the same
anchor; two PRs adding different fragment files never do. At release time
the maintainer runs this script once: fragment bodies become bullets in
the matching ``###`` subsection of ``## [Unreleased]``, and the fragment
files are deleted. The compiled ``CHANGELOG.md`` is then renamed to the
release version heading as before, and
``.github/scripts/extract_release_notes.py`` keeps working unchanged.

Exit codes: ``0`` on success (including "no fragments"); ``1`` with a
message naming the offending file when a fragment name or type is
invalid, a body is empty, or fragments exist but there is no
``## [Unreleased]`` section to receive them.
"""

from __future__ import annotations

import argparse
import dataclasses
import pathlib
import re
import sys

# Keep-a-Changelog subsection order. Fragment suffixes map to headings.
_KINDS: dict[str, str] = {
    "added": "Added",
    "changed": "Changed",
    "deprecated": "Deprecated",
    "removed": "Removed",
    "fixed": "Fixed",
    "security": "Security",
}

_FRAGMENT_RE = re.compile(
    r"^(?:(?P<issue>\d+)|\+(?P<slug>[A-Za-z0-9][A-Za-z0-9_-]*))"
    r"\.(?P<kind>[a-z]+)\.md$"
)

# Files in the fragment directory that are not fragments.
_IGNORED_NAMES = frozenset({"README.md", ".gitkeep"})


@dataclasses.dataclass(frozen=True)
class Fragment:
    """One parsed ``changelog.d`` fragment file."""

    path: pathlib.Path
    kind: str
    body: str
    issue: int | None = None
    slug: str = ""

    def sort_key(self) -> tuple[int, int, str]:
        """Numbered fragments first by issue number, orphans after by slug."""
        if self.issue is not None:
            return (0, self.issue, "")
        return (1, 0, self.slug)


class FragmentError(ValueError):
    """A fragment file that cannot be compiled."""


def parse_fragment(path: pathlib.Path) -> Fragment:
    """Parse one fragment file, raising ``FragmentError`` on any problem."""
    match = _FRAGMENT_RE.match(path.name)
    if match is None:
        raise FragmentError(
            f"{path.name}: expected '<issue>.<type>.md' or '+<slug>.<type>.md' "
            f"with type one of {', '.join(_KINDS)}"
        )
    kind = match.group("kind")
    if kind not in _KINDS:
        raise FragmentError(
            f"{path.name}: unknown type {kind!r}; expected one of {', '.join(_KINDS)}"
        )
    body = path.read_text().strip()
    if not body:
        raise FragmentError(f"{path.name}: fragment body is empty")
    issue_text = match.group("issue")
    return Fragment(
        path=path,
        kind=kind,
        body=body,
        issue=int(issue_text) if issue_text is not None else None,
        slug=match.group("slug") or "",
    )


def load_fragments(fragment_dir: pathlib.Path) -> list[Fragment]:
    """Load and sort every fragment in ``fragment_dir`` (missing dir = none)."""
    if not fragment_dir.is_dir():
        return []
    fragments = [
        parse_fragment(path)
        for path in sorted(fragment_dir.iterdir())
        if path.is_file() and path.name not in _IGNORED_NAMES
    ]
    return sorted(fragments, key=Fragment.sort_key)


def _bullet_lines(fragment: Fragment) -> list[str]:
    """Render one fragment body as changelog bullet lines."""
    body = fragment.body
    if fragment.issue is not None and f"(#{fragment.issue})" not in body:
        body = f"{body} (#{fragment.issue})"
    lines = body.splitlines()
    return [f"- {lines[0]}", *[f"  {line}" for line in lines[1:]]]


def _section_bounds(lines: list[str]) -> tuple[int, int] | None:
    """Return ``(start, end)`` line indices of the ``[Unreleased]`` section."""
    start = None
    for index, line in enumerate(lines):
        if start is None:
            if line.startswith("## [Unreleased]"):
                start = index
        elif line.startswith("## ["):
            return start, index
    if start is None:
        return None
    return start, len(lines)


def _insert_bullets(lines: list[str], heading: str, bullets: list[str]) -> int:
    """Insert ``bullets`` at the end of the ``heading`` subsection.

    Creates the subsection at the end of ``[Unreleased]`` when absent.
    Returns the index just past the inserted bullets.
    """
    section = _section_bounds(lines)
    if section is None:
        raise FragmentError("no '## [Unreleased]' section in CHANGELOG.md")
    sec_start, sec_end = section

    heading_index = None
    sub_end = sec_end
    for index in range(sec_start + 1, sec_end):
        if lines[index].startswith("### "):
            if lines[index].strip() == heading and heading_index is None:
                heading_index = index
            elif heading_index is not None:
                sub_end = index
                break

    if heading_index is None:
        insert_at = sec_end
        new_lines = ["", heading, ""] + bullets
        # Keep exactly one blank line between the new subsection and neighbours.
        lines[insert_at:insert_at] = new_lines
        return insert_at + len(new_lines)

    insert_at = sub_end
    # Drop trailing blank lines of the subsection; they are restored below
    # so the following heading (if any) stays separated by one blank line.
    while insert_at > heading_index + 1 and lines[insert_at - 1] == "":
        insert_at -= 1
    lines[insert_at:insert_at] = bullets
    insert_at += len(bullets)
    if insert_at < len(lines) and lines[insert_at] != "":
        lines.insert(insert_at, "")
        insert_at += 1
    return insert_at


def compile_changelog(text: str, fragments: list[Fragment]) -> str:
    """Return ``text`` with every fragment compiled into ``[Unreleased]``."""
    if not fragments:
        return text
    lines = text.splitlines()
    for kind, heading_title in _KINDS.items():
        group = [fragment for fragment in fragments if fragment.kind == kind]
        if not group:
            continue
        bullets: list[str] = []
        for fragment in group:
            bullets.extend(_bullet_lines(fragment))
        _insert_bullets(lines, f"### {heading_title}", bullets)
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--changelog",
        type=pathlib.Path,
        default=pathlib.Path("CHANGELOG.md"),
    )
    parser.add_argument(
        "--fragment-dir",
        type=pathlib.Path,
        default=pathlib.Path("changelog.d"),
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="validate fragment names and bodies without writing anything",
    )
    args = parser.parse_args(argv)

    try:
        fragments = load_fragments(args.fragment_dir)
    except FragmentError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if args.check:
        print(f"{len(fragments)} changelog fragment(s) valid")
        return 0
    if not fragments:
        return 0

    text = args.changelog.read_text()
    try:
        compiled = compile_changelog(text, fragments)
    except FragmentError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    args.changelog.write_text(compiled)
    for fragment in fragments:
        fragment.path.unlink()
    print(f"compiled {len(fragments)} changelog fragment(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
