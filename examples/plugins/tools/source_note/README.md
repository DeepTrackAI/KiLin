# Source note

Select one complete indexed `.md` or `.txt` fragment from a selected source.
When several eligible sources exist, use the recorded-choice helper; if no
choice can be made or the user cancels, save nothing. When only one is offered,
choose it deterministically. Return exact indexed evidence and save an excerpt
with its original location under a non-overwriting name in `outputs/`.

Settings (defaults in `defaults.json` and parser):

- `max_options`: integer 1–20, default 5. The supplied project type uses 3.
- `max_chars`: integer 100–10000, default 2000. Longer complete fragments
  are skipped, not truncated. This is a bound on the selected excerpt,
  not on overall source-index size.

`MODEL_CALLS.THINKING` is `inherit`; no model calls are made. The copied
`templates/source_note/source_note_guide.md` is an explanatory workspace resource, not a
runtime prompt. Edits to the guide do not change the runner. The tool does not
perform exhaustive search or summarize a complete source, and does not infer
unindexed evidence. Source content is copied to the workspace output only.

Create a Source notes project with small text files and ask `Save a source
note`. If several candidates are eligible, choose a source. The chat cites the
original excerpt; the output records the source path and line range.

The tool uses `require_source_services` with an explicit physical lookup
view and a restricted view for the chosen excerpt. It does not use the
unscoped chunk or rank APIs. Missing scoped services fail explicitly;
empty views offer no choices. The host validates the generation before
publishing the note.
