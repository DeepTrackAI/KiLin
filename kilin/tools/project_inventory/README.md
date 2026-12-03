# project_inventory

This package owns the `project_inventory` registered tool. Its `defaults.json` is independent of `kilin_defaults.json`. Project-type intent settings override packaged `SETTINGS` values; saved project-specific overrides take precedence for exposed settings. See the [configuration policy](../../../docs/configuration.md#tool-configuration-and-resources). Other sections are internal execution parameters. Packaged values are validated on import.

## Defaults

### `SETTINGS`

- `MAX_LISTED` (default `200`): Files listed by name (1-2000); counts include all. Allowed range: 1–2000.
- `MAX_FOLDERS` (default `20`): Folders shown in the per-folder counts (1-100). Allowed range: 1–100.


## Generation settings

The tool derives counts and file listings deterministically from the
selected source inventory and indexed chunks. It calls neither the
answering model nor the router, so model-generation limits do not apply.

`MODEL_CALLS` contains one key: `THINKING` (packaged value `"inherit"`).
It accepts `inherit`, `on`, or `off` for internal `context.ask_model` calls,
which this tool does not make. See the [shared policy](../../../docs/configuration.md#internal-tool-thinking)
for precedence and configuration validation.
