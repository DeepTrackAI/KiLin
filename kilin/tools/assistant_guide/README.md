# assistant_guide

This package owns the `assistant_guide` registered tool. It answers "What can you do for me?" with one ready-to-send example question for each kind of request the project type supports, written about the project's own files and topics by `kilin.question_suggestions`. Every answer ends with how to add files (drag them onto **sources** in the Workspace panel, or attach them with **+** in the message box) and how to remove one, and a question about files, such as "how to drag files" or "What do you mean by adding files?", gets only what sources are and these steps, without the examples. A project without sources is told how to add its files first, followed by the project type's fixed suggestions. The answer is composed without a model; when the source-specific suggestion pool is missing or invalid, the suggestion service can call the router to pick phrases for the examples. Which files and phrases the examples name is chosen at random from the [seed of the turn](../../../docs/model_management.md#seeds-of-projects-and-turns): each answer shows others, and the same seed shows the same ones again. Projects with indexed sources but no fillable examples keep the fixed suggestions without being described as empty. Its `defaults.json` is independent of `kilin_defaults.json`. Project-type intent settings override packaged `SETTINGS` values; saved project-specific overrides take precedence for exposed settings. See the [configuration policy](../../../docs/configuration.md#tool-configuration-and-resources). Other sections are internal execution parameters. Packaged values are validated on import.

## Defaults

### `SETTINGS`

- `MAX_LISTED` (default `20`): Example questions listed, one per kind of request (1-100). Allowed range: 1–100.


## Generation settings

The answer is composed without the answering model, so its output
allowances do not apply. On-demand suggestion-pool generation can use the
router with its own bounded settings.

The tool does not declare an internal model-call policy because it does
not call the answering model.
