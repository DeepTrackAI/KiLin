# paper_overview

This package owns the `paper_overview` registered tool. Its `defaults.json` is independent of `kilin_defaults.json`. Project-type intent settings override packaged `SETTINGS` values; saved project-specific overrides take precedence for exposed settings. See the [configuration policy](../../../docs/configuration.md#tool-configuration-and-resources). Other sections are internal execution parameters. Packaged values are validated on import.

Bibliography containers (`.bib` and `.bbl`) are excluded from paper
selection. To inspect entries, ask an explicit bibliography question instead.

## Defaults

### `SETTINGS`

- `MAX_TOKENS` (default `6000`): Most estimated passage-text tokens across the chosen document and its permitted related members (1000-20000). Allowed range: 1000–20000.

### `HEURISTICS`

- `OPENING_PASSAGES` (default `2`): Number of first passages used to introduce a paper. Allowed range: 1–100.


## Generation settings

Output allowances come from the active session, including per-question GUI
or API settings. They are ceilings for each model call, not target lengths
or a total budget for a multi-call tool. Prose length is controlled by the
prompt or report template; input passage budgets remain separate.

`MODEL_CALLS` contains one key: `THINKING` (packaged value `"inherit"`).
It accepts `inherit`, `on`, or `off` for internal `context.ask_model` calls.
It never infers thinking from a token count. `context.write` always inherits
main-session thinking. Router calls remain nonthinking and separately bounded.

Thinking requests use the user's full allowance. Only nonthinking requests
may use an explicit smaller cap, never exceeding the user's maximum.
Changing `THINKING` to `inherit` resets this tool to the main setting; `on`
forces thinking and bypasses local short-response caps. Restart after editing
cached defaults. See the [shared policy](../../../docs/configuration.md#internal-tool-thinking)
for precedence, output-limit exceptions, and configuration validation.

### Source organization settings

- `TARGET_ROLES` (`target_roles`, default `[]`): eligible anchor roles.
- `EVIDENCE_ROLES` (`evidence_roles`, default `[]`): eligible related roles.
- `RELATED_EVIDENCE` (`related_evidence`, default `[]`): accepted relation
  identifiers to expand. Empty disables expansion. Empty role lists impose
  no extra role restriction. Project overrides retain their precedence.

Only original indexed passages of the chosen target and explicitly permitted
related evidence are used. Bibliography links are not scientific evidence.
Coverage identifies each physical member; unindexed or omitted material is
not negative evidence.

One aggregate passage-text budget is used; anchor opening passages are
preferred when they fit, and the selected evidence is restored to physical
source order.

## Behavioral instructions

The overview synthesis opts into the effective project and intent
instructions. Source selection remains isolated.

The final synthesis supplies conditional evidence facts based on
the distinct physical sources represented in its selected passages. Indexed excerpts
and notes cannot establish exhaustive coverage of the originals.
Technical citation instructions and validation remain unchanged.
