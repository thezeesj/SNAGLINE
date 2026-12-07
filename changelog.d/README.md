# Changelog fragments

Do not edit `CHANGELOG.md` in a pull request. Add one fragment file here
instead. Every PR editing the shared `[Unreleased]` section conflicts with
every other PR at the same anchor; fragment files are per-PR files and
never conflict.

## Naming

```
changelog.d/<issue>.<type>.md
changelog.d/+<slug>.<type>.md    # no issue number: use a short slug
```

Types, mapped to Keep a Changelog headings at compile time:

| Suffix    | Heading      |
|-----------|--------------|
| `added`   | Added        |
| `changed` | Changed      |
| `deprecated` | Deprecated |
| `removed` | Removed      |
| `fixed`   | Fixed        |
| `security` | Security    |

## Content

The file body is the bullet text, without the leading `- `. One change per
file. Numbered fragments get ` (#<issue>)` appended automatically when the
body does not already contain it.

Example `changelog.d/853.fixed.md`:

```
LangChain chat signatures no longer hash message object reprs, so repeated
prompts keep one signature and loop detection keeps working.
```

## Compiling at release time

Fragments land in the `## [Unreleased]` section when the maintainer cuts a
release:

```bash
python .github/scripts/compile_changelog_fragments.py
```

That inserts each fragment into its `###` subsection, sorted by issue
number within the subsection, rewrites `CHANGELOG.md`, and deletes the
fragment files. Commit both changes together, then rename
`## [Unreleased]` to the release version heading as before. The release
workflow runs the compiler in check mode (`--check`) before extracting
release notes, and `tests/test_changelog_fragments.py` validates fragment
names and bodies on every run.

In-flight PRs that already edited `CHANGELOG.md` directly: keep the entry
when rebasing, or move it into a fragment and revert the `CHANGELOG.md`
hunk. Either state merges fine; new PRs should use fragments.
