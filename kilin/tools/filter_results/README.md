# filter_results

This package owns the `filter_results` registered tool. Its `defaults.json` is independent of `kilin_defaults.json`. Project-type intent settings override packaged `SETTINGS` values; saved project-specific overrides take precedence for exposed settings. See the [configuration policy](../../../docs/configuration.md#tool-configuration-and-resources). Other sections are internal execution parameters. Packaged values are validated on import.

Filtering operates exclusively on saved items from the earlier turn. It does
not perform a new source search or assert that the cited text is current. The
result records the earlier-turn origin.

## Defaults

### `SETTINGS`

- `BATCH_TOKENS` (default `2500`): Estimated tokens of items per model call (500-8000). Allowed range: 500–8000.
- `ITEM_CHARACTERS` (default `400`): Longest item text shown to the model and in the answer (100-2000). Allowed range: 100–2000.

### `ESTIMATES`

- `ITEM_NUMBER_TOKENS` (default `4`): Item number tokens used by this tool during execution. Allowed range: 0–100000.


## Model completion

Model calls must finish with usable final text. A token-limit stop, unfinished
thinking block or missing final answer makes the operation incomplete; it is
not a zero-match result. The coordinator saves an explicit failure notice
and completion metadata without adding retries. Internal parsers never
receive thinking text.

A selector must return item numbers or the explicit `NONE` sentinel. Empty
or malformed text cannot establish that no items matched.

## Generation settings

Output allowances come from the active session, including per-question GUI
or API settings. They are ceilings for each model call, not target lengths
or a total budget for a multi-call tool. Prose length is controlled by the
prompt or report template; input passage budgets remain separate.

`MODEL_CALLS` contains one key: `THINKING` (packaged value `"off"`).
It accepts `inherit`, `on`, or `off` for internal `context.ask_model` calls.
It never infers thinking from a token count. `context.write` always inherits
main-session thinking. Router calls remain nonthinking and separately bounded.

Thinking requests use the user's full allowance. Only nonthinking requests
may use an explicit smaller cap, never exceeding the user's maximum.
Changing `THINKING` to `inherit` resets this tool to the main setting; `on`
forces thinking and bypasses local short-response caps. Restart after editing
cached defaults. See the [shared policy](../../../docs/configuration.md#internal-tool-thinking)
for precedence, output-limit exceptions, and configuration validation.

## Partial completion

Independent batches continue after incomplete generation or malformed
selections. Failed items remain unassessed rather than rejected. Valid matches
are retained with an **Incomplete items** notice and partial status. Only an
explicit `NONE` establishes zero matches; the shared internal adapter owns
any eligible one-time nonthinking recovery.
