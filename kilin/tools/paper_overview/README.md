# paper_overview

This package owns the `paper_overview` registered tool. Its `defaults.json` is independent of `kilin_defaults.json`. Project-type tool settings override the keys in `SETTINGS`. Other sections are internal execution parameters. All values are read and validated on import.

Bibliography containers (`.bib` and `.bbl`) are excluded from paper
selection. To inspect entries, ask an explicit bibliography question instead.

## Defaults

### `SETTINGS`

- `MAX_TOKENS` (default `6000`): Most estimated tokens of the paper given to the model (1000-20000). Allowed range: 1000–20000.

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
for precedence, the retained exceptions, and migration of obsolete keys.
