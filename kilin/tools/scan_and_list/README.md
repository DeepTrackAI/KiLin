# scan_and_list

This package owns the `scan_and_list` registered tool. Its `defaults.json` is independent of `kilin_defaults.json`. Project-type intent settings override packaged `SETTINGS` values; saved project-specific overrides take precedence for exposed settings. See the [configuration policy](../../../docs/configuration.md#tool-configuration-and-resources). Other sections are internal execution parameters. Packaged values are validated on import.

Literal scans count occurrences in selected physical files, including
dependents, retained versions and bibliographies. Paper-oriented wording
limits the scan to independent current document anchors without automatic
relationship expansion. Exact named restrictions do not widen when a file
has no indexed text. Unsearchable members are reported separately. Exports
validate the accepted view after confirmation.

## Defaults

### `SETTINGS`

- `CASE_SENSITIVE` (default `false`): Whether letter case must match.
- `WHOLE_WORDS` (default `true`): Whether a term must not continue into adjacent letters or digits.
- `CONTEXT_LINES` (default `1`): Lines of context kept around each mention (0-5). Allowed range: 0–5.
- `MAX_LISTED` (default `100`): Mentions listed with citations (1-1000); counts include all. Allowed range: 1–1000.

### `HEURISTICS`

- `UNSEARCHABLE_EXAMPLES` (default `5`): Maximum examples of files without indexed searchable text. Allowed range: 0–100.


## Generation settings

The tool collects and reports mentions deterministically. Request
interpretation can use the router with its own bounded nonthinking
settings. The tool does not call the answering model, so it declares no
internal model-call policy.
