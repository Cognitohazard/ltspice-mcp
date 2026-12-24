# Changelog fragments

Each file here is one entry of the next release's section of `CHANGELOG.md`.
`scripts/release.sh` renders the fragments into that section, with towncrier,
and deletes them; nobody edits `CHANGELOG.md` by hand.

Name a fragment `+<change>.<type>.md`, where `<type>` is `breaking`, `added`,
`changed` or `fixed`, and write the entry's Markdown without the leading `- `.
It may run over several lines and paragraphs and hold a nested list. A change
with nothing to tell users adds `+<change>.internal.md`, which the release
renders as nothing.

`<letter>-<change>.highlight.md` is for the few changes of a release that a
user must read first, and opens the section. The letter, in place of the `+`,
sets the highlight's place among the others, because towncrier orders such
fragments by name and the `+` ones by text. A highlight says in short what
another fragment says in full and does not replace that fragment, so it does
not satisfy the changelog check on its own.

Preview the next section with `uv run towncrier build --draft --version 0.0.0`.
