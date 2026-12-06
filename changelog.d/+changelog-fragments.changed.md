Pull requests now add a `changelog.d/<issue>.<type>.md` fragment instead of
editing `CHANGELOG.md` directly, so parallel PRs no longer conflict at the
`[Unreleased]` anchor. Fragments compile into the changelog at release time
with `.github/scripts/compile_changelog_fragments.py`.
