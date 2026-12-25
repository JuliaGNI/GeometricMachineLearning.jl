# Changelog fragments

Each pull request adds its changelog entry here as a file of its own, rather than editing
`CHANGELOG.md` directly. Name the file `<branch>.<section>.md`, replacing each `/` in the branch
name with `-`: for example, branch `fix/solver-tol` writes `changelog.d/fix-solver-tol.fix.md`.

Recognised `<section>` suffixes:

- `.breaking.md` — `### Breaking Changes`
- `.feature.md` — `### New Features`
- `.fix.md` — `### Bug Fixes` (or `### Fixes` where `CHANGELOG.md` uses that heading)
- `.changed.md` — `### Changed`

Write one or more bullets in the style of `CHANGELOG.md`, each opening with a bold lead sentence:

    - **What changed, in one sentence.** Why it matters to a caller.

For a pull request with no user-visible change (such as CI, tests, or refactoring), add a
`Changelog: none` commit trailer instead of a fragment.

At release time, run `harness changelog --root . --apply` to fold all fragments into
`CHANGELOG.md` and delete them before bumping `version` in `Project.toml` and running
`release-notes.jl`. `.githooks/check.jl` rejects direct `CHANGELOG.md` edits on feature branches.
