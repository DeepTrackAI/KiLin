# Desktop GUI command and event protocol

This document specifies the **current** desktop protocol between the Python
engine, Qt bridge and JavaScript page. It is not a version-negotiated
schema or an API compatibility guarantee.

## Ownership and transport

The desktop GUI has three communication boundaries:

```text
web/app.js
  | JavaScript calls ChatBridge slots; receives bridge signals
  v
window.py (Qt/QWebChannel, GUI process)
  | newline-delimited JSON on child stdin/stdout
  v
engine.py (sequential dispatcher; separate input-reader thread)
  | core KíLín project, retrieval, model, and conversation APIs
```

- `ChatBridge` in `kilin/gui/window.py` exposes **camelCase** Qt slots and
  typed Qt signals. Some operations, such as native file dialogs, opening a
  workspace file, appearance, and forceful Stop, are handled locally rather
  than passed to the child as commands. Answer cancellation instead sends
  `cancel_answer` to the engine.
- `ChatWindow._send_command()` queues dictionaries until the child runs;
  `_send_pending()` writes one JSON object followed by `\n` per command.
- `kilin.gui.engine.main()` reads commands from stdin and emits one JSON
  object followed by `\n` per event. The event name is under `event`; the
  command action is under `action`. There is currently **no protocol version
  field** or central runtime message schema.
- `ChatWindow._read_events()` buffers partial stdout, decodes complete lines,
  discards malformed/non-object lines, and relays events through the
  `ChatBridge.event` signal as JSON text. It updates `project_root` when a
  valid `opened` event contains a string `project` field.
- Ordinary engine stdout/stderr during a command is redirected to trace
  `runtime.output` events; it must not become unframed protocol stdout.
  Child stderr is also consumed by Qt as a bounded diagnostic tail. The
  engine serializes emitted events under a lock because progress may be
  reported from helper threads; serialization does not imply fixed progress
  event timing.
- The browser's `onEvent()` parses incoming bridge JSON and branches on
  `data.event`. It currently does not independently validate a message
  against a schema; its `JSON.parse()` errors are not caught there.

For orientation, a command and an event look like:

```json
{"action": "ask", "question": "Explain this file",
 "effort": {"model": 2, "search_depth": 2},
 "generation_settings": {"temperature": 0.0}}
```

```json
{"event": "answer_delta", "text": "The file defines..."}
```

The core emits `answer_activity` for each new user-facing activity, with
`index` (zero-based order), `phase`, `label`, and `started_ms` (monotonic
milliseconds relative to the answer's start). These are the exact activity
identifiers and labels stored with completed answers; the browser does not
infer or filter timeline entries from `answer_phase`. The latter describes
control and status changes, including tool confirmation and completion.
The `routed` phase includes `intent` and, only for tool-backed intents,
`tool_name`; the core uses them to form the corresponding activity label.
Enabled direct-answer memory retrieval emits `memory_retrieving` followed by
`memory_ready`, whose `memory_hit_count`, `memory_turn_count`, and
`duration_ms` report the selected messages, distinct turns, and measured
index synchronization plus query duration. The first activity is timed until
the second begins; both appear in the saved turn timeline. The browser uses
core activity labels unchanged instead of inventing memory rows.

Core-owned answer timelines are stored in each completed conversation
turn under `timeline` (`elapsed_ms`, `steps` containing `phase`, `label`,
and `ms`). The `answered`, `opened`, and `conversation_opened` events
include that field as part of their turn objects. Qt's read-only
`conversation_viewed` path returns the same saved turn fields, and the outline
that the engine sends with `outline` for the open chat. The page
maintains only display estimates while an answer is in flight; the
completed summary and activity durations come exclusively from the core.

Every saved completed turn must contain `timeline`; explicit `null` means
the answer was untimed. Missing fields, coercible scalar values, and
inconsistent checkpoints are rejected under the
[shared conversation schema](conversation_ownership.md#current-persisted-schema).
Qt's file reader does not display invalid records as empty chats. Project
usage totals exclude invalid records and accept token counts only as exact
nonnegative integers. Branch copies are counted once by their durable turn
UUID; separate answers with identical question text and timestamps remain
separate uses. Valid state-only and metadata-only records remain
supported without diagnostic events.

## Project-type identifiers

Project selection uses `type_id` in `projects`, `opened` and
`settings.project_types` entries. The cross-layer identifier
schema is owned by [Configuration](configuration.md#canonical-identifiers-and-schemas). The
`open` command accepts `sources: []` with an empty `workspace`: the core
allocates an available `new-project` name. An explicit `workspace` retains
its exact-name and collision semantics. Despite its command
name, `open` creates a new project and never reuses an existing one. `resume`
is the separate operation for opening saved state. On `workspace_conflict`,
`existing_project` is true for any existing profile entry, even an invalid one.
The page may ask whether to resume; confirmation sends `resume` without any
creation settings or pending sources. Cancellation keeps the new-project
inputs available for choosing another destination. Non-project occupied
folders are not offered for resume. The final allocated path is reported by
`opened.project`, not guaranteed by a prior preview. Project identifiers use
`type_id`; source-preview rows use `kind` for file/folder/link classification.

## Engine command inventory

The following are the engine dispatcher actions. Required fields describe
valid requests unless a dispatcher-specific distinction is noted. The
dispatcher extracts some fields directly and forwards others with defaults
for handler validation. The Qt bridge may preprocess JSON strings or
validate a subset before constructing the command.
An empty `workspace` is meaningful for new-project settings. All project
paths and source paths remain subject to downstream core validation.

| Action | Required fields | Optional fields / current meaning |
| --- | --- | --- |
| `readiness` | None | Check selected backend and model availability |
| `install_required_models` | None | Download missing required models |
| `use_installed_models` | None | Substitute available models where supported |
| `settings` | `type_id`, `workspace` | Read project profile or new-project defaults |
| `apply_models` | `settings` | Apply model and search-depth choices to the open project |
| `model_generation_settings` | `request` | Inspect or save one model/backend/mode sampling record; identity and expected record revision are checked. |
| `download_model` | `model_id` | Download selected catalog model |
| `saved_projects` | `workspace` | List recognized projects, including unavailable types, newest first; an explicit workspace checks that folder only |
| `resume` | `project` | Optional `conversation_id` selects that exact saved conversation; without it, the most recently updated conversation that no other session has open is selected |
| `close` | None | Release the active project/models; child remains running |
| `preview` | `sources`, `extensions`, `max_file_bytes` | `workspace` defaults to `""` |
| `open` | `sources`, `type_id`, `workspace` | Create only; `selected_files`, `settings` default to `None`. Blank workspace allocates a fresh default name. |
| `ask` | `question` | `retrieval_count`, `generation_settings`, `effort` default to `None`. `effort` has the zero-based positions of the effort level (`model`) and the search-depth step (`search_depth`), as an object or as its JSON text. `generation_settings._seed` is the seed for this question only, as decimal digits; an empty one or none leaves it to the core. `generation_settings._from_documents` (`true`) answers a [question about the chat](about_the_chat.md#questions-about-the-chat) from the documents instead. |
| `regenerate` | `turn_uuid` | Answer the last question again and replace this answer, which has to be the last one. The other fields are those of `ask`: the settings of this request count, not those of the earlier answer. |
| `regeneration` | `request` | Ask whether the last answer can be regenerated: `project`, `conversation_id`, `effort` as for `ask`, and `request_id`. No model is loaded or called. |
| `outline` | `request` | Ask for the outline of the open chat: `project`, `conversation_id` and `request_id`. No model is loaded or called. |
| `cancel_answer` | None | **Special:** applied by the input thread as soon as it arrives, so it stops a running `ask` or `regenerate` at the model's next token; ends a wait for a tool plan or option; otherwise ignored |
| `new_conversation` | None | Create an empty conversation or reuse an unused empty one |
| `branch_conversation` | None | Create a branch of the active conversation; optional `turn_count` keeps only its first turns (default: all) |
| `select_conversation` | `conversation_id` | Switch to a saved conversation |
| `rename_conversation` | `conversation_id`, `name` | Rename the registered conversation |
| `delete_conversation` | `conversation_id` | Archive/remove it from the visible catalog |
| `check_sources` | `sources` | Report what adding these files and folders would copy and leave out, without copying; the page asks the user before `add_project_sources` |
| `add_project_sources` | `sources` | Optional `selected_files` maps input folders to checked file paths; `decisions` maps `sources/` paths to sync actions. Copy eligible new sources, apply supplied choices for existing copies, and reindex once. |
| `remove_project_sources` | `paths` | Remove confirmed copied project sources |
| `sync_sources` | None | Optional `decisions` maps `sources/` paths to `import`, `replace`, `keep_both`, `delete` or `keep`; an explicit map leaves unlisted files untouched. Omitted or `null` decisions use the core automatic policy: update changed unedited copies, remove deleted unedited copies, and import no new files. Reindex afterward. |
| `edit_folder` | `folder`, `operation` | `folder` is an editable workspace-relative directory (including a nested directory); `operation` is `add`, `replace`, `remove`, or `mkdir`. For `mkdir`, provide `name` as one directory component; other fields are forwarded as keyword arguments. Returns `folder_changed` on success. |
| `rename_project` | `name` | Rename the project |
| `delete_project` | `project` | Move that closed project to `.deleted/` beside it (`kilin.project.delete_project`); then send `projects` |
| `apply_indexing` | `settings` | Atomically save validated indexing settings, reopen the project and revalidate its index; send `indexing_applied` with the `profile` only after reopening succeeds |
| `save_source_cards` | `settings` | Save project-wide source-card policy and both backend generation models, then reconcile derived cards only; send `source_cards_applied` with resolved settings and outcome counts |
| `regenerate_source_cards` | None | Confirmed user action regenerating derived cards without rescanning chunks or rebuilding ordinary retrieval indexes; send `source_cards_regenerated` with counts |
| `save_answer_settings` | `settings` | The dispatcher forwards `None` when omitted; the handler requires an object and an open project. Accepted updates are `temperature` (active standard value), `nonthinking_temperature`, `thinking_temperature`, `thinking`, `max_new_tokens`, and `seed` (decimal digits; an empty one draws a new random seed); other keys are ignored. Complete snapshots must agree with the selected mode. The GUI additionally sends `request_id` (positive integer) and canonical `project` path to correlate the result. |
| `settings_info` | None | Fetch descriptive core and registered tool metadata without opening a project; returns `settings_info` or `settings_info_failed` |
| `source_organization` | `request` | Inspect, preview, apply, initialize or reconcile accepted source organization; correlated `source_organization` reply; see [semantic source commands](#semantic-source-commands) |
| `project_behavior` | None | Read project-wide, capability and intent editors, defaults, identity and revision |
| `save_project_behavior` | `project`, `scope`, `values`, `revision`, `request_id`; `intent_id` for `intent` or `intent_memory` | For `global`, `capabilities` and `memory`, omit `intent_id` or supply `null`. Check project and revision; refresh source indexes only for capabilities. |
| `conversation_feedback` | `project` | Read the active project's feedback revision and per-message ratings without changing its conversation files |
| `save_message_feedback` | `request` | Write one saved-message selection/reaction with project, conversation ID, turn UUID, role, expected revision and positive request ID |
| `change_remembered` | `request` | Remember a message, change or remove what KíLín remembers, or keep a chat out of the project overview, with project, conversation ID, operation, expected revision and request ID, and for a message its turn UUID, role and entry number |
| `memory_messages` | `project` | Optional zero-based `offset` defaults to `0`. Inspect a page of active saved messages and current memory eligibility without an embedding call. |
| `memory_summaries` | `project`, `request` (`request_id`, `references`) | Read current untruncated summaries from referenced active conversation traces, without embeddings or model calls |
| `set_memory_exclusion` | `request` | Exclude/restore one persisted message with project, turn, role, feedback revision and request ID checks |
| `memory_status` | `project` | Read current project policy and last saved derived memory-index counts without a model call |
| `sync_memory_index` | `project` | Synchronize independent conversation memory and emit progress/result; do not rebuild primary-source indexes |
| `plugin_management` | `request` | Inspect, validate or stage changes to application-wide plugins; emits a correlated `plugins` event |
| `versions` | `request_id` | Read application-wide version information and active project creation provenance without loading models |
| `tool_settings` | None | List the open project's tools and their settings |
| `save_tool_settings` | `tool` | `settings` (object of the tool's changeable settings) saved for the open project |
| `plan_choice` | None in the outer dispatcher | **Special:** consumed while awaiting a tool plan/option; otherwise ignored |

For `open`, the page submits preparation settings with
`_gui_full_snapshot: true`, including `_gui_effort_levels`,
`_gui_search_depth`, `_gui_router_models` and `_gui_source_cards`. The
engine separates these GUI settings from ordinary creation parameters.
The `gui.project.creation.settings` diagnostic event records requested
settings and, when the matching displayed defaults are available, their
sparse differences as explicit settings (`provenance: "displayed_defaults"`).
Without matching defaults, explicit settings are unknown (`"unavailable"`);
a direct explicit settings mapping without the snapshot flag is recorded
with `"explicit_request"` provenance. This diagnostic information is distinct
from the project's immutable creation provenance in the Versions panel.

### Plugin management

The Plugins panel is application-wide, independent of the selected project.
`ChatBridge.choosePluginPath(kind)` selects a tool folder or project-type
JSON file without importing or installing it; cancellation returns an
empty string. `ChatBridge.managePlugins(request_json)` decodes the JSON
request and forwards it under the `request` key of `plugin_management`.
The engine does not open a project or load models for this command.

The request must contain nonempty string `request_id` and `operation`.
Supported operations are `list`, `structure`, `validate`, `install`,
`update`, `remove` and `cancel`. Except for `list`, `kind` must be `tool`
or `project_type`. Candidate operations (`structure`, `validate`, `install`,
`update`) require an absolute `path`; updates also require the installed
`name` to match the candidate ID. `remove` and `cancel` require `name`.
Tool validation that executes Python, installation and updates require
`trusted: true`; structural checks do not execute candidate code. For a
project type, structural validation does not bind tools; full validation
checks the tool references. Install, update and removal stage changes for
activation on restart, subject to the runtime lease; cancel discards a
pending change. None of these operations hot-loads a plugin.

The `plugins` response echoes `request_id` and `operation` (empty strings
if those fields were not accepted). It may contain `error`, `validation`,
`change` or `canceled: true`. Listing and mutation requests also return
`inventory`, including `directory`, `installed`, `pending`, runtime
`tools` and `project_types`, and per-inventory `errors`. Mutation requests
refresh that inventory even on failure. Candidate validation returns only
its diagnostic record and does not stage changes. The page correlates
responses by request ID and delegates rendering to `plugin_panel.js`.

### Version reporting

`ChatBridge.applicationVersion()` returns the executing application's
`kilin.__version__` for the banner. `ChatBridge.requestVersions(request_id)`
forwards a version-report request to the engine. The `versions` event echoes
the request ID and carries the active project path (or an empty string),
`creation_provenance`, and `inventory` from `kilin.version_info()`. Creation
provenance is the complete recorded identity for an open project and is
null only when no project is open; failures carry `error`. The Versions section is application-wide and does
not require an open project. The frontend rejects stale replies, renders
local data as text, and can copy the complete snapshot as JSON. Runtime
catalog discovery follows the normal trusted plugin lifecycle; reporting
does not initialize models or execute tools.

### Setting descriptions

`settings_info` requires no project, model, or configuration arguments.
The engine calls `kilin.get_settings_info()` and emits a `settings_info`
event containing `catalog: {format: "settings-info-v1", settings: {...}}`.
The entries contain a `title`, short `summary`, and longer `description`.
Tool entries use the `tools.<registered-name>.<setting>` namespace. The
Qt bridge only forwards the request; it does not parse tool metadata.
On a resource or metadata validation error, `settings_info_failed` carries
only a diagnostic `message`; normal settings, answering and retrieval
remain usable. The page uses the catalog to build help icons for static
and dynamic Settings fields, without embedding the explanatory strings.

### Project behavior editor

The `project_behavior` command emits a `project_behavior` event whose
`behavior` object contains the canonical `project` path, `project_type_id`,
SHA-256 `revision`, `global`, `capabilities` and `memory` editors (each with
`values` and `defaults`), and ordered `intents` (`id`, fixed `tool`,
`values`, `defaults`, `source_first_defaults`, `memory`). The editor resolves
registered project-type definitions with sparse project-local overrides.

`save_project_behavior` accepts the project path, scope (`global`, `intent`,
`capabilities`, `memory`, or `intent_memory`), complete editor values,
revision and positive `request_id`. `intent_id` must identify a registered
intent for the two intent scopes and must be absent or `null` otherwise.
The engine and core reject different projects, stale revisions, invalid
configurations and tool changes. On success the event contains `behavior`
with the updated identity, editors and revision, plus `saved: true`,
`scope`, `intent_id` and `request_id`. Save errors carry `project`,
`scope`, `intent_id`, `request_id` and `error`. Indexing capability edits
trigger index refresh, with configuration restoration and index recovery
on failure.

### Conversation-memory feedback and index status

`conversation_feedback(project)` emits `conversation_feedback` with
`project`, SHA-256 `revision`, and `entries` keyed by saved turn UUID and
`user`/`assistant` role. Each rating has independent `saved` and `reaction`
(`neutral`, `liked`, `disliked`) fields and optional `excluded: true`
(omission means false). Read errors carry `project` and
`error`. The read does not load a model or rewrite saved conversations.

`save_message_feedback(request)` accepts exactly `project`,
`conversation_id`, `turn_uuid`, `role`, `saved`, `reaction`, `revision`, and
positive `request_id`. A `null` value for `saved` or `reaction` preserves
that field's current value under the feedback lock. Both feedback mutation
commands require `revision`
to be a 64-character lowercase hexadecimal SHA-256 digest; `null` is not
accepted. The core compares that digest under the feedback file lock. The
engine verifies the active project and blocks writes during an answer; the
core verifies the saved turn. On success `message_feedback` echoes `project`,
`request_id`, `turn_uuid` and `role` (not `conversation_id`), plus the new
`revision` and complete `entries`. Failure returns the echoed identifiers
and `error`. Validation and stale-revision rejection do not change stored
feedback; a diagnostic or acknowledgement failure after publication does
not imply rollback. The page ignores late acknowledgements and reloads
authoritative feedback after an error. UUIDs persist across branches.
A successful update also emits `memory_status`.

`change_remembered(request)` accepts exactly `project`, `conversation_id`,
`operation`, the SHA-256 `revision` of `memory/remembered.json`, and
`request_id`. The rules for revisions and for a running answer are those of the
feedback, and no model is called. The operations are:

- `keep_out` and `include`: whether the project overview shows the chat.
- `remember` a message: what it asks to remember, or all of it, and of an answer the
  sentence that was saved with it.
- `for_project`: let the entries of a message hold in the whole project.
- `forget` the entries of a message.

The last three also need the `turn_uuid` and `role` of the message, and the
`number` of one of its entries or `null` for all of them (always `null` for
`remember`). `remembered` echoes `project`, `conversation_id`, `operation` and
`request_id`, with the new `revision` and all chats that are `kept_out`, or with an
`error`. After a change of entries it also has those of the open conversation, so
that the page does not wait for the next `outline`:

- `remembered`: the entries that hold there, in the order in which they count.
  `turn_uuid`, `role` and `number` identify an entry; `text` and `project` tell what
  holds, and whether in the whole project; `question` is the position of its turn in the
  conversation, or 0 if it was said in another one.
- `forgotten`: the positions of the confirmations that no longer hold.

`memory_messages(project, offset=0)` emits `memory_messages` with `project`,
`offset`, `total`, `revision`, and up to 100 `messages`. Each message has
`turn_uuid`, `role`, `conversation_id`, `conversation_name`, `turn_number`,
`timestamp`, `preview`, `saved`, `reaction`, `excluded` and status (`eligible`,
`excluded`, `disliked`, `policy`). The inventory reads the authoritative
conversation checkpoints and feedback without embedding or modifying them.
It includes unindexed/excluded messages and deduplicates inherited branch
turns. Errors carry `project`, `offset`, and `error`.

`memory_summaries(project, request)` accepts a positive `request_id` and up
to 100 references, each containing an existing turn UUID4, `role` (`user` or
`assistant`), and up to 20 origins (`conversation_id`, one-based
`turn_number`). Origins are validated against active registered conversation
traces and the saved turn UUID. On success `memory_summaries` returns
`project`, `request_id`, and `summaries`, an array of available
`{turn_uuid, role, text}` entries; on failure it returns `error`. Questions
use the saved question text. Answers prefer the complete, editable trace
representation associated with the saved UUID through an unambiguous
`state.checkpoint.committed` event. An accessible inherited origin can
provide its full representation; otherwise the requested turn's compact
saved representation is used. An explicitly empty full summary is not
replaced by the compact summary. Missing text is omitted. The page refreshes
on every popover expansion, ignores late/wrong-project replies, and inserts
summaries as plain text. The API returns untruncated text; the page limits
question previews to 160 characters including the ellipsis. No preview is
added to the saved answer, no summary is recomputed, and the operation is
read-only.

`set_memory_exclusion(request)` accepts exactly `project`, `conversation_id`,
`turn_uuid`, `role`, boolean `excluded`, SHA-256 `revision`, and positive
`request_id`. `memory_exclusion` echoes `project`, `request_id`, `turn_uuid`
and `role` (not `conversation_id`), with the new feedback revision/entries
on success, or `error` on failure. Save and reaction are preserved. The same
required-revision and post-publication error rules as for message feedback
apply. A successful update also triggers `memory_status`; the derived
index is reconciled at the next applicable synchronization. Commands reject wrong projects, inactive origins, and concurrent
answer generation. Exclusion affects long-term retrieval only, not ordinary
chat history or original checkpoints.

`memory_status(project)` emits `memory_status` with policy `enabled`,
`indexed`, counts (`records`, `questions`, `answers`, `vectors`) and
`feedback_stale`. Counts describe the **last derived index**, not a
real-time guarantee of freshness. `sync_memory_index(project)` emits
`memory_sync_started`, then `memory_synced` with `changed` and
`embedded_count` followed by `memory_status`, or `memory_sync_failed`
with a diagnostic `message`. It requires an idle answer state. These
commands never call ordinary source indexing or modify source citations.

Completed `answered`, `opened` and `conversation_opened` turn objects may
contain `parameters.memory_references`: ordered labels `M1`, `M2`, etc.,
retrieved turn UUID/role, and active conversation/one-based turn origins.
These are navigational identities only, not stored message previews. The
reader does not use an incidental `preview` field. Each retrieved question
or answer has its own clickable line; questions align right and answers left. On expansion the page requests
current text using `memory_summaries`, rather than copying it into the
answer. This text is not the numbered, independently validated documentary
`evidence` list. Links to archived origins are disabled. The source-
reference preview contract is unchanged.

`opened.behavior_presentation` contains the project's effective welcome
prompts and suggestions. The editable intent and project behavior settings
apply only to subsequent requests.

`save_answer_settings` updates the saved project profile and the live chat
settings without asking a question. The Qt bridge accepts either a
settings JSON object or an envelope containing `settings`, `request_id`, and
`project`, which it forwards as command fields. Correlated GUI requests must
match the active project; the engine never applies a late request to a newly
opened project. The page sends only one such request at a time, retains the
latest subsequent edit, and waits for its acknowledgement before sending the
next. Asking a question is blocked while a save is pending; the input is kept.

Success emits `answer_settings_saved` with the full profile values now in
effect. Correlated successes also return `request_id` and `project`. A
correlated failure emits `answer_settings_failed` with the same identity,
`message`, and `verified`: if true, the engine successfully reread
`profile.ini` and reconfigured the live chat, and returns its authoritative
`temperature`, `nonthinking_temperature`, `thinking_temperature`, `thinking`,
`max_new_tokens`, and `seed`. The inactive temperature is retained on every save. If false, the page discards
pending edits and requires reopening the project before answering. The GUI
ignores stale acknowledgements and discards queued edits after any failure.
Uncorrelated callers receive the generic `error` event on failure. An
omitted `settings` field reaches the handler as `None` and is rejected,
not treated as a request to reset defaults.

`model_generation_settings` receives a `request` object through the Qt slot
`modelGenerationSettings`. Its identity consists of `request_id` (positive
integer), `project` (canonical open project path, or empty before creation),
`model_id`, `backend`, `thinking` (Boolean), and `operation` (`inspect` or
`save`). Inspect never selects or loads a model, and returns a core-owned
schema preview with `record_revision`. Save adds that value as `revision`,
`changes` (explicit replacements), and `remove` (saved keys to reset).
Integers in `changes` are exact decimal strings or null where allowed, not
JavaScript numbers. An empty project identity additionally carries the
previous `draft` as JSON text, the selected `standard_temperature`, and
`block_unrequested_cjk` from the creation profile.
The core validates it without writing files; project creation decodes and
validates `_gui_llm_settings` before recording or saving it.

The response event has the same six identity fields, `saved`, `preview`,
and either the authoritative project `llm_settings` snapshot or the updated
creation `draft` as JSON text. A failure carries `error` and, when readable,
the authoritative project snapshot. `saved` identifies a completed record
write even if the subsequent inspection fails. The frontend matches the
entire identity, ignores obsolete acknowledgements, preserves failed staged
edits, and requires a fresh inspection after a stale-write conflict. The
record digest is checked again under the core write lock; edits to other
records do not invalidate this one. Neither inspecting nor saving settings
changes the selected answering model or triggers inference or downloads.

For `resume`, a supplied `conversation_id` must identify an existing
conversation in the given project. An unknown, empty, or invalid explicit
ID produces an `error` event rather than selecting a different chat; no
model is activated. Omitting the field selects the most recently updated
conversation that no other session, such as one in a notebook, has open. An
`opened` event reports the actual selected ID when
activation succeeds. This restores the active chat after Stop or engine
restart; it does not recover unsaved partial model output. `new_conversation`
may reuse an unused empty chat.

`readiness` applies to **new-project creation**, not `resume`. The page can
close Settings and issue `resume` from either saved-project list when the
selected default runtime or models are missing. The engine uses the saved
project profile and lets normal loading report unavailable project-specific
models. A failed resume emits `error` with `resume_released`: `false` when
profile validation failed before the previous session was closed; `true`
when switching had already begun releasing the previous session. For the
latter, the page returns to launch and requests session cleanup rather than
showing the former project as active. New-project preparation remains gated
by successful readiness.

The page invokes the Qt slots rather than writing these dictionaries itself.
The bridge decodes JSON-encoded arguments for source lists, generation
settings, folder edits, and model settings. `openProject()` additionally
rejects a decoded source selection that is not a list of strings, emitting
`error` directly through the Qt bridge. `sourceOrganization()` also emits a local `error` for malformed JSON.
Other malformed slot arguments can raise JSON decoding errors in Qt and do not become normal engine commands.

Native file selection, `openWorkspaceFile`, appearance and backend
preference changes (saved in `preferences.json` by Qt), drag/drop
state, and `stopOperation` are *not* additional engine commands. They use
Qt signals, platform dialogs, local file opening, or process control.
When `setBackendPreference` successfully persists `auto`, `mlx`, or `torch`,
Qt emits `backend_preference_saved` and sends the existing `readiness` engine
command. A write/validation error instead emits `backend_preference_failed`;
no readiness command is sent, and the page restores the last acknowledged
selection. Unsupported values are ignored. The engine resolves the saved
preference at the beginning of each setup operation, while `auto` alone uses
the platform policy. Existing saved project settings remain independent.

Missing-backend instructions are generated by Python for each backend
using `gui_install_command()`. The current backend uses
`install_command`; `install_commands` additionally supplies both
`mlx` and `torch` commands for the Settings model panel. The browser
selects the complete command for the active backend; it must not
modify a command by replacing backend names. For a bundled macOS
app, these commands use its bundled uv and original wheel or pinned
distribution version. Commands are advice, not automatic repairs.

KíLín setup is complete when `ready` (runtime and models), `folder_confirmed`
and `terms_accepted` are all true. `confirmProjectsFolder` saves the folder in
use, and `useDefaultProjectsFolder` the standard folder, by its path; like a
folder chosen with Browse, this creates the folder and restarts the engine.
`acceptTerms(version)` accepts only the current `TERMS_VERSION`. Qt emits
`terms_acceptance_saved` with the submitted `version` **after** successfully
writing `terms_accepted`, then sends the `readiness` engine command. A write
error emits `terms_acceptance_failed` with `version`, `reason: "save_failed"`,
and `message`, without requesting readiness. An outdated submission emits
`terms_acceptance_failed` with `reason: "outdated_version"`, `version`,
`current_version`, and `message`; it makes no preferences change. The page
requests fresh readiness in that case, clears the old checkbox, and requires
agreement to the current text. On a write failure it retains the checkbox
and offers a manual retry. A terms-specific error appears in the modal
welcome dialog rather than in the engine's generic error display.

The page matches the acknowledgement to its pending version. While waiting,
an unrelated or stale `readiness` event cannot acknowledge the write, close
the welcome dialog, or enable another Continue request. A confirmed save is
retained until a matching readiness response confirms the new preferences;
only then can the folder-confirmation follow-up run. A backend or model
failure still affects normal setup readiness independently of terms saving.

### PDF OCR settings and progress

The `settings` and `opened` events include a `pdf_ocr` object:

- `available`: whether local OCR packages and pinned models are
  present and validated (not an inference or binary-compatibility check).
- `selected_pdf_count`: accepted physical PDF sources, including explicit
  imports. Zero when no prepared project is available.
- `recognized_documents` and `recognized_pages`: documents and pages with
  recognized text in the accepted index generation.
- `diagnostics`: original page records with `path`, one-based `page`, and
  `message`, retained for full diagnostic detail.
- `page_diagnostics`: non-runtime page records with the same coordinates,
  a display message, and `severity` (`info`, `warning`, or `error`).
- `environment_diagnostics`: grouped runtime failures, each with a
  `message`, `severity: error`, `page_count`, and `sources` (objects with
  `path` and a list of physical `pages`). The source layer derives both
  classified lists from the accepted page records.
- `missing_cache_count`: accepted PDFs whose recorded extraction is missing
  or incompatible with the loaded generation.

The profile includes `ocr_mode` (`auto`, `off`, or `force`). New-project
creation sends this with the other preparation settings. For an open
project, `apply_indexing` accepts changes to `ocr_mode` using the ordinary
rebuild confirmation, save and recovery path. The `opened` event refreshes
recognition counts and diagnostics; `indexing_applied` acknowledges the
saved profile. No command starts recognition solely for a question or
reference preview.

During actual candidate recognition, ordinary `progress` events use
`stage: recognizing_pdf`; their `message` includes the source-relative PDF
path and physical page number/total. The overall percentage is still within
the source-reading stage. It is not a prediction of OCR completion time.

### Source-card settings and regeneration

The `settings` and `opened` events include `source_cards` (the validated
project-wide indexing policy and independent MLX/PyTorch generation models).
`opened` also includes `source_card_summary` (total, valid, ineligible,
failed, and embedded card counts). Source-card generation uses the existing
`progress` event with `stage: building_source_cards` and `current`/`total`
counts. The browser displays these separately from ordinary retrieval
indexing. A saved policy has precedence over its project type's defaults;
model selections are stored independently of interactive answering models.

A new project's `open` settings may include `_gui_source_cards`. The core
validates the entire payload before preparing the project, then writes its
own `[source_cards]` and `[source_card_generation]` profile sections before
initial indexing. The page never writes `profile.ini` directly. Models may
be loaded only in accordance with the project's download policy, which the
GUI sets to disallow implicit downloads during preparation.

`save_source_cards` saves the policy and both backend model choices before
reconciling only the card indexes. Valid cached cards remain reusable when
only generation-model settings change. The engine restores the previous
profile on failure and reports errors explicitly. `regenerate_source_cards`
forces new attempts for selected cards, without touching ordinary indexes.
The GUI requires confirmation before sending the regeneration command.
During a warm refresh, the RAG core temporarily unloads the answering and
separate router models only when generation is needed. It then reloads the
answering model and restores history, settings, and token totals. An
unrecoverable restore failure closes the session rather than leaving the
model state silently inconsistent.

### Source import recovery

A successful `preview` can additionally include `failed_sources`, a list
of inaccessible selections with their zero-based request `index`, original
`path` and `message`. The remaining roots preserve request order. The page
removes failed selections and retains the checkboxes of successful roots.
An `error` with `source_preview_failed: true` and `failed_sources` rejects
the preview; unvalidated selections are discarded rather than resubmitted.
For an open workspace, `sources_checked` excludes inaccessible selections
from `sources` and lists them with inspection-failure reasons in `files`.
A partial import after revalidation can publish `opened` followed by an
`error` with `source_import_warning: true` and a warning `message`.
The warning does not invalidate the newly opened project.

The `opened` event includes `source_read_failures`, a list of source-relative
`path` and `message` records for file-local failures excluded from the
accepted index. It is empty after successful repair and refresh. The page
marks these files as not indexed, separately from PDF OCR diagnostics.
If import recovery cannot restore a valid index, the engine closes the
session and attempts to reopen the project and conversation; failure to
reopen emits `backend_failed` rather than retaining stale evidence.

### Indexing-settings failure recovery

The frontend shows an in-progress status until `indexing_applied` confirms
that the project has reopened and its indexes have been revalidated with
the new indexing settings; compatible artifacts can be reused. An `error`
means the change failed, not that the values were saved. Before changing
`profile.ini`, the engine snapshots its complete text. If the operation
fails, it compares the actual file with the snapshot and restores any
changed profile using `atomic_write_text` rather than overwriting the file
in place. This includes failures after `configure_project` published a
new profile but before that method returned. A rejection before profile
publication leaves the current session active.

If the engine already began replacing the session, recovery closes the
partial session and tries to reopen the original project and selected
conversation. Successful recovery can emit `opened` before the final
`error` explaining why the indexing change failed. If the profile cannot
be verified or restored, or the original session cannot be reactivated,
the engine emits `backend_failed` followed by `error`, attempts to close
the session, and asks the user to inspect `profile.ini` and reopen the
project. If even closing fails, the user should restart KíLín. No event
claims that the previous index files were transactionally restored: the
core checks or rebuilds index artifacts on the next successful open.

### Interactive tool decisions

`ChatEngine.ask()` supplies callbacks to the RAG session when the
child-process command reader is available. A tool can emit an `answer_phase`
with phase `processing` and a `plan` or `choice` payload. The engine then
calls the same stdin iterator **during** that answer and accepts the next
`plan_choice` command.

- Tool plans accept `continue`, `quick`, or `cancel`. Invalid values or EOF
  cancel the plan.
- Option questions accept `option:<zero-based index>` or `cancel`. An
  invalid/out-of-range value or EOF cancels the question.
- A question with `allow_cancel: false` has no Cancel button. KíLín itself asks
  it, before an answer is written: how to answer a question that was
  [asked twice in a row](answering_pipeline.md#intent-routing-and-fallback),
  and whether to read
  [a file that the message only names](answering_pipeline.md#a-file-that-the-message-asks-for).
- Other commands received while waiting emit an `error` with
  `pending_choice: true`, asking the user to answer the pending decision;
  they are consumed rather than queued for execution afterward. This
  rejects the unrelated command, not the running answer. The page
  displays the notice but retains the prompt and busy state. Ordinary
  errors without this flag still terminate the pending answer.
- An idle `plan_choice` that reaches the ordinary dispatcher is ignored.

The page attaches a complete plan or choice card before showing the
waiting status, replaces any earlier prompt, and focuses the first
button. It clears queued progress labels both when asking and when
answering, so old waiting labels do not outlive the controls. A card
can submit only once; detached or superseded cards cannot send choices.
Document-selection questions always offer Cancel. Network plans retain
their separate Authorize lookup and Stay offline controls; rendering
or focusing a prompt never authorizes it.

This path is why the child must keep *one shared iterator* over stdin.

## Semantic source commands

The headless engine accepts an ordinary sequential `source_organization`
action with a `request` object. This protocol is available to Python engine
clients and the browser editor through `ChatBridge.sourceOrganization()`;
the bridge forwards the JSON request without interpreting semantic edits.
All requests require the open project's absolute `project` path, positive integer
`request_id`, and an `operation`. A stale project or closed/busy session
cannot mutate another workspace. The response has event `source_organization`
and echoes the operation, project and request ID.

| Operation | Additional fields | Effect |
| --- | --- | --- |
| `inspect` | None | Read saved and current organization; no repair or write |
| `preview` | `revision`, `sha256`; optional `edits`, `organization`, `adopt_type_defaults`, `role_mapping`, `relation_mapping`, `adopt_detector_versions` | Validate a batch against the displayed exact saved identity; no write |
| `apply` | `preview_id` | Consume the current server-side preview and atomically apply it through the core |
| `initialize` | None | Explicitly initialize missing metadata, never overwrite malformed metadata |
| `reconcile` | None | Materialize defaults and reconcile selected paths/discovery under accepted settings |

The preview's ordered edits are JSON objects with `kind`:
`role` requires `path` and `role` (null resets to the accepted default);
`relation` requires `source`, `target`, `relation` and `action` (`link`,
`unlink` or `restore_suppression`); `resolve` requires `path` and boolean
`restore`. All paths are source-relative; declarations and graph constraints
are validated by the core. The `organization` object follows the existing
[declaration schema](PROJECT_TYPE_SCHEMA.md#source-organization-declarations).
After inspection, submit a preview with the returned revision and digest.
An example element of its `edits` list is:

```json
{"kind": "role", "path": "manuscript.md", "role": "under_review"}
```

A preview response includes `inspection`, `proposed_source_organization`,
`discovery`, `changed`, and an opaque `preview_id`. Only the most recent
successful preview is retained in the engine, bound to the current workspace;
once a request passes the command-envelope and active-project checks and
reaches preview execution, it invalidates the previous preview even if the
new proposal fails. Apply and other accepted semantic mutations also
consume the preview. Closing/activating the project or refreshing sources
invalidates it. Apply accepts only the identifier, never a client-supplied
replacement manifest. The core revalidates exact bytes, inventory and
proposal before committing. Conflicts require a new inspection and preview.

`inspection` includes `revision`, `sha256`, canonical `source_organization`,
`selected`, `active_files`, `current_files`, `active_relations`,
`inactive_files`, `inactive_relations`, `pending`, `pending_roles` and
`retained_versions`. Successful apply/initialize/reconcile
replies retain the committed revision/digest/state at the top level, and
include `changed`, `discovery` and the refreshed inspection. The metadata
refresh uses no model generation or physical index rebuild. `error` denotes
command or reconciliation failure; `error_type` and `conflict` identify
rejected commands. `refresh_error` or `trace_error` after a successful mutation
is not rollback; inspect again instead of resubmitting the mutation. A source
root or physical inventory change still requires the normal source/index
refresh before using the new physical sources.

`opened` includes a `source_organization` object with `inspection` or an
inspection error. Physical creation, imports, sync, removal and index refresh
also emit `source_organization_lifecycle` events with `project`, `operation`,
`inspection`, `changed`, `added_files`, `new_pending_roles`, `discovery`,
`error` and `trace_error`. These describe the semantic outcome, not index
completion. Refresh reconciliation is reported before physical indexing;
a subsequent indexing failure does not undo the recorded semantic result.
The browser keeps one request and preview for the current open project.
Only replies matching project, request ID and operation may settle a command.
Project activation, lifecycle observations, draft edits and engine
interruption invalidate local preview authority. A lifecycle observation is
not an indexing or command-completion acknowledgement. On the corresponding
`opened`, the browser can prompt once for the union of newly pending paths
still pending in the fresh inspection. No semantic command or role change
is sent merely by displaying the dialog. Workspace shortcuts and ordinary
settings use the same existing preview/apply protocol. The editor shows
pending assignments, retained versions, inactive records, discovery proposals
and diagnostics. A preview displays canonical changes, and Apply sends only
the opaque token; the browser does not write the manifest. A rejected or
uncertain apply requires fresh inspection and is never retried automatically.

## Frontend event inventory

Events are JSON objects with an `event` string plus event-specific fields.
The table groups the names consumed by the current JavaScript `onEvent()`.
It records the primary fields, not a complete static type specification:
optional details from core progress callbacks and other contextual fields
can accompany an event.

| Group | Events and representative payloads |
| --- | --- |
| Setup | `readiness` (`backend`, `ready`, `environment_ready`, `unavailable_reason` (empty unless the selected backend is unsupported), `required_models`, `cached_models`, `missing_models`, `replacements`, `can_use_installed`, `install_command`, `install_commands` (backend-to-command map), `projects_folder`, `folder_confirmed`, `terms`, `terms_version`, `terms_accepted`, `copyright` (the Settings copyright line, built from the package authors)); `installed_models_used` (`replacements`, updated model settings); `backend_preference_saved`, `backend_preference_failed` (Qt events: saved `backend` or failed `backend` and `message`); `terms_acceptance_saved` (`version`); `terms_acceptance_failed` (`version`, `reason`, `message`, and `current_version` for outdated terms) |
| Installation | `installation_started` (`total`, `backend`, `models`: the missing models in download order); `installation_progress` (`index`, `total`, `model_id`, progress details); `installation_model_complete` (`model_id`, elapsed times); `installation_complete` (`elapsed_seconds`) |
| Projects folder (Qt) | `projects_folder` (`folder`: effective folder, `standard`: default without a saved choice, `saved`: saved choice or empty string, `missing`: whether a saved folder is unavailable); `projects_folder_cancelled` (native Browse dialog dismissed); `projects_folder_failed` (`message`: unable to save the chosen folder) |
| Settings/models | `settings` (`profile`, project types, model choices, backend, search depth, `selection_reason_codes`, `thinking_switches`: cached model IDs mapped to `True` when toggling `enable_thinking` changes one sample rendered prompt, `False` when unchanged; omitted when unknown (not verified model reasoning)); `models_applied` (updated levels, models and profile, plus `thinking_switches`); `model_generation_settings` (correlated preview, saved state and snapshot or error); `indexing_applied` (`profile` after successful reopening and index revalidation); `source_cards_applied` (validated settings and card counts), `source_cards_regenerated` (card counts); `answer_settings_saved` (confirmed `temperature`, `nonthinking_temperature`, `thinking_temperature`, `thinking`, `max_new_tokens`, `seed`, plus `request_id` and `project` for correlated saves); `answer_settings_failed` (`request_id`, `project`, `message`, `verified`, plus reconciled settings when verified); `model_download_started`, `model_download_progress`, `model_downloaded` (model ID and download status); `project_behavior` (`behavior` containing validated editors, defaults, identity and revision; correlated save status or error); `settings_info` (validated core/tool descriptive catalog), `settings_info_failed` (metadata diagnostic only); `tool_settings` (`tools`, each with `name`, `summary`, `intents`, `settings`, `type_settings`, `per_intent`; after a save also `tool` and `saved` or `error`) |
| Plugins | `plugins` (`request_id`, `operation`, optional `error`, `validation`, `change`, `canceled`, `inventory` with installed, runtime and pending records) |
| Versions | `versions` (`request_id`, `project`, `creation_provenance`, `inventory` or `error`) |
| Semantic source organization | `source_organization` (correlated operation, inspection, preview or mutation outcome); `source_organization_lifecycle` (project, operation, reconciliation outcome and pending roles) |
| Managed source synchronization | `sources_synchronized` (`project`, `index_status`, `changes`, `skipped_source_formats`, `source_read_failures`, `workspace_files`); emitted before answering when automatic synchronization returns an outcome. The page refreshes the matching open workspace and source warnings without ending the answer operation. |
| Source/project | `projects` (`projects`); `preview` (`roots`); `opened` (`project`, `type_id`, `profile`, `turns`, `source_organization`, workspace and conversation metadata); `question_suggestions` (`project`; `questions`, each with `intent` and `question`: ready-to-send example questions about the project's own sources; and `welcome`: headings about the same sources for the top of an empty chat; sent just before every `opened` of that project and before the `conversation_opened` of each new empty chat, chosen anew each time; an empty list keeps the project type's fixed suggestions or welcome prompts); `folder_changed` (`folder`, `operation`, `paths`, `workspace_files`); `source_changes` (`added`, `changed`, `deleted`, `edited`), sent after a saved project reopens if a file can be imported, updated or removed; `sources_checked` (`sources`; `add` with `name`, `kind`, number of `files` and `state`: `new`, `renamed` for a different source with a taken name, or `existing` when imported from the same path; left-out `files` with `path` and `reason_code`; `skipped_folders` without any file to copy; `changes` of existing sources since they were copied, by group), the answer to `check_sources`, which copies nothing |
| Conversation memory | `conversation_feedback` (project, revision, entries or error); `message_feedback` (project, request ID, turn UUID/role, revision/entries or error); `memory_messages` (paged authoritative inventory); `memory_summaries` (project, request ID, `summaries` or error); `memory_exclusion` (project, request ID, turn UUID/role, revision/entries or error); `memory_status` (last indexed counts, enabled, stale feedback); `memory_sync_started`, `memory_synced`, `memory_sync_failed` (project, embedded count or error status) |
| Conversation | `conversation_opened` (`turns`, settings, usage, conversation metadata, `workspace_files`); `conversations` (catalog, active ID, `workspace_files`); `conversation_delete_started` (`conversation_id`); `conversation_viewed` (`conversation_id`, saved `turns` and their `outline`, or `turns` null when unreadable; `outline` is null if it cannot be made), sent by Qt for a chat read while an answer runs; `outline` (`project`, `conversation_id`, `request_id`; `topics`, each a list of questions with `number`, `turn_uuid`, `question`, `outcome` and `status`; the unanswered ones again in `not_found`; the number of `questions`; `remembered`, `forgotten` and `revision` as after `change_remembered`; the outline to copy in `markdown`; or an `error`); `project_overview` (`project`, `request_id`; `name` of the project; `chats` in the order of the request, each with `conversation_id`, `name`, `last_question` time, `continues`, `topics`, `questions` and `remembered`, the entries that hold only there; `remembered` with those for the whole project, each with the `conversation_id` and `name` of the chat that lists it, or empty ones; `not_found` with the chat of each question; `kept_out`; the number of `questions`; the `revision` for `change_remembered`; the overview to copy in `markdown`; or an `error`), sent by Qt; `remembered` (`project`, `conversation_id`, `operation`, `request_id`, `revision`, `kept_out` or error; after a change of entries also `remembered` and `forgotten`) |
| Answer | `status` (`message`); `answer_phase` (`phase` and phase-specific details); `answer_activity` (`index`, `phase`, `label`, `started_ms`); `answer_delta` (`text`); `usage_progress` (token counts); `answered` (`turn`, `usage`, `workspace_files`, and what KíLín remembers in the conversation, as in `outline`); `answer_cancelled` (`usage`); `regeneration` (`project`, `conversation_id`, `request_id`; `turn_uuid` of the last answer, the `reason` why it cannot be regenerated or null, and the names of the settings that would differ in `changes`; or an `error`); `progress` (core progress record) |
| Evidence (Qt worker) | `reference_preview` (`project`, `conversation_id`, `turn_uuid`, `turn_index`, `citation`, `request_id`, `path`, `page`, `start_line`, `end_line`, `location`, `note`, `lines`); `reference_error` (same request identity and `message`) |
| Creation conflict | `workspace_conflict` (`workspace`, `existing_project`, `message`); current session remains active and destination is unchanged |
| Diagnostics | `trace_ready` (`trace_path`, `scope`, `conversation_id`); `error` (`message`, optionally `trace_path`, `pending_choice`; `resume_released` for saved-project opening failures); `backend_failed` (`message`) |
| Process recovery | `stopped` (optional `removed_projects`: empty creation claims removed; `preserved_projects`: known workspaces left intact); `backend_restarted` (`message`, `exit_code`, `diagnostic`) |

### Source-aware empty-chat questions

The `question_suggestions` event uses **saved** topic and term words only.
Project activation and creation do not trigger a router-model generation.
When a valid pool is unavailable, file-name-only questions can still be
shown immediately; the remaining slots use the configured fixed suggestions.
The `assistant_guide` tool may generate and save a source-specific pool when
explicitly invoked. Subsequent empty chats reuse it and vary their choices
without new model calls. Cache keys include the router model, indexed
passages, and whether the project prefers code or documents. Existing
suggestion pools are reused only when their format and fingerprint are valid.

Saved project overrides of `welcome_prompts` or `suggestions` take precedence
over generated landing content. For mixed-source projects, code projects
prefer code files, while other project types prefer relevant documents;
accepted topics and themes must appear together in an indexed passage of
one of those files. A received suggestion event updates an already visible
empty chat and remains available for an ensuing `opened` event for the same
project.

`answered.turn.parameters.model_summary` is a core-produced model
description that includes the active chat model, thinking request,
observed thinking-text status for direct answers when available, `T=`,
and the maximum answer-token setting. `thinking_observed` is an optional
boolean separate from the configured and effective thinking requests.
The frontend displays the summary
unchanged; if that field is absent, it reconstructs the line from available
saved parameters.

Seeds travel as text of decimal digits in both directions, because JavaScript
rounds whole numbers above 2^53. In events they are `settings.profile.seed`,
`answer_settings_saved.seed`, `answer_settings_failed.seed` and the `seed` of
each turn object. The latter is null if the
[seed](model_management.md#seeds-of-projects-and-turns) had no effect on the
answer: no call was sampled, and no tool chose anything at random.
`parameters.seed` is always there, but the page must not display that number.

The browser calls the Qt slot `previewReference(conversation_id,
turn_uuid, turn_index, citation, request_id)`, using the actual saved citation
number and zero-based turn index. The bridge authorizes the request against
the committed evidence of the active or separately viewed chat. It does not
accept source paths from the browser. The independent single-worker pool
performs source I/O and extraction off the UI thread; the engine's generation
queue is not involved. A newer click discards queued older jobs and ignores
any running job's late response. The browser also matches `project`,
`conversation_id`, `turn_uuid`, `turn_index`, `citation` and `request_id`
before rendering a preview or error. These events cannot finish an answer.
Project replacement, closure or engine recovery invalidates the desktop
snapshots and pending requests. On application shutdown the worker finishes
its current read before the bridge is destroyed.

There is no reference-preview command in the answering engine. A successful
response includes the source-relative `path`, nullable page,
`start_line`, `end_line`, `location`, `note`, and `lines` containing
`number`, `text` and `highlighted`. It verifies the saved excerpt within
its recorded line range in current source text, with up to five
surrounding lines on either side. A known PDF page or notebook cell is
checked at its recorded local lines; surrounding lines never cross the
page or cell boundary. File-wide previews use the same verification,
including ordinary text and code. Excerpts are never relocated to a
different line range, and unverified current lines are never highlighted.
Missing, ambiguous or unverified local context uses the saved passage.
Unknown historical HTML reading modes, unknown notebook cells and missing
physical PDF pages are not guessed. Page-local PDF evidence without
a recorded page uses the saved passage without reading the current file;
continuous extracted-text evidence retains its file-wide coordinates.
A preview is not necessarily a historical source snapshot.
Invalid citation identities produce `reference_error` with the same
correlation fields and `message`.

The desktop preview worker lazily caches expensive PDF, Word, converted
HTML and parsed notebook preview text in memory, independently of the
index. The private
cache retains up to 32 source/mode pairs within an estimated 16 MiB text
and metadata budget, evicting least-recently-used entries. Oversized entries
are not retained. Each access still validates current project ownership,
file containment and the saved citation. Cached sources require a matching
current SHA-256 digest; on a miss, the source is checked again after reading.
Detected source changes invalidate cached text; unavailable files use saved
excerpts. Project opening, refresh, closure and backend recovery replace the
cache. Physical pages and cells use the same extractors as indexing; blank
positions are not renumbered.
No cache is persisted, no additional model call is made, and the first PDF
preview still uses the existing complete-document extraction path.

Deleting a conversation moves its JSON into `logs/traces/.deleted/`; the
hidden `.conversation_*.json.lock` sidecar stays at its original path.
`conversation_delete_started` is sent before the archive operation, so an
error may be followed by a refreshed catalog instead of deletion.
The process-recovery events `stopped` and `backend_restarted`,
`conversation_viewed`, `project_overview`, `projects_folder`,
`projects_folder_cancelled`, `projects_folder_failed`, and some `error` events
originate in `window.py`, not `engine.py`. Diagnostic trace event names such as `gui.project.settings.saved` are a **separate** trace
schema and are not browser events.

### Open-project source-add confirmation

`check_sources` delegates the import plan to
`kilin.preview_project_sources()`. A `sources_checked` event lists only
eligible imports in `add`, with core-allocated destination names (`state` is
`new`, `renamed`, or `existing`). The `sources` array in the plan corresponds
to these eligible imports, even when the user's original selection includes
files that cannot be copied. The GUI keeps the originally requested paths in
the event for confirmation and rechecks the plan on the add command.

Direct files bypass directory suffix and protected-name filters but remain
subject to the project's saved nonempty/file-size rule. Empty and oversized
files appear in `files` with `empty_file` and `file_too_large` reason codes.
Missing, linked, or unsupported paths and conflicting destination names
produce an `error` event rather than a misleading addition preview. Name
collisions within one selection batch use the same hashed destination names
as the importer. The plan is read-only, not a reservation: filesystem changes
between preview and import are checked again by the core.

On resume, `source_changes` describes pending source differences without
modifying snapshots. The user must confirm synchronization; accepted changes
are indexed once afterward. A deleted original explicitly kept by the user
is detached. If that original later returns to the same path, the retained
copy is reported as `changed`, and an explicit `replace` or `keep_both`
choice is needed to reconcile it; the automatic core policy keeps it.
Replacing a source with an empty or oversized original fails before copying.

### Source-preview contract

`preview.roots` is an ordered array corresponding to selected input roots.
Each root contains `path`, `files` (selected relative paths), and `skipped`
(entries containing `path`, `reason_code`, `reason`, and `size_bytes`). The page
preserves checkbox choices by path. It makes an explicitly skipped item
selectable only when its machine-readable `reason_code` is `file_too_large`;
selecting it increases the submitted size limit. The human-readable `reason`
is still displayed but is never used to decide file eligibility. All other
skipped entries remain unavailable.

The core `kilin.repository.scan_repository()` owns selection decisions.
The identifiers themselves are defined in the packaged
`kilin/repository_reason_codes.json` and loaded and validated once by
`kilin.repository_reason_codes`. The scanner and Python GUI engine import
the corresponding named constants. Its `entries` contain `reason_code` for
both selected and skipped rows. The supported values are:

| `reason_code` | Selection meaning |
| --- | --- |
| `selected` | File matches the selection |
| `file_too_large` | Eligible file exceeds the configured size limit |
| `empty_file` | File has zero bytes |
| `file_type_not_selected` | File suffix is not selected |
| `protected_file` | Protected filename or environment file |
| `blocked_file_type` | Protected suffix, such as a model weight |
| `excluded_path` | File or directory excluded by the user |
| `outside_scope` | Entry outside the included paths |
| `link_not_followed` | Descendant symbolic link or junction |
| `excluded_directory` | Built-in protected or generated directory |
| `unsupported_entry` | Nonregular filesystem entry, or a name with a backslash or a leading drive letter |
| `inspection_failed` | An entry or directory could not be inspected |

The `settings` event includes a `selection_reason_codes` dictionary with
exactly the symbolic-name/value pairs from the packaged JSON file. The web
page receives this dictionary before normal preview interaction and uses
`selection_reason_codes.FILE_TOO_LARGE` to identify the sole explicitly
selectable skip reason. It does not fetch local files, hard-code reason values,
or infer eligibility from display messages. Missing or malformed packaged
identifiers are errors; there is no silent fallback vocabulary. Other GUI
settings and project profiles do not override this protocol resource.

The GUI forwards codes from directory-scan reports unchanged. Explicitly
selected individual files bypass filename and suffix filtering; empty or
oversized ones carry the same `empty_file` or `file_too_large` code. The page
never interprets the English message.

### Answer phases and event ordering

The phase strings used by the web page are the values of
`kilin.rag.ANSWER_PHASE_*`: `routing`, `routed`, `retrieving`,
`evidence_ready`, `memory_retrieving`, `memory_ready`, `generating`,
`saving`, `completed`, and `processing`.
`kilin.gui.engine.ENGINE_PHASE_LOADING_MODEL` adds `loading_model` when
switching the MLX chat model. The strings are duplicated as JavaScript
constants and are covered by the Qt-free protocol tests.

A common successful answer can send `status`, several `answer_phase`,
`answer_activity`, and `progress` events, zero or more `answer_delta` and
`usage_progress` events,
and a final `answered` event with the saved turn. Live `usage_progress`
reports `input_tokens` and `output_tokens` accumulated since the answer
began across the answering, routing and tool model sessions. In contrast,
`opened`, `conversation_opened`, `answered` and `answer_cancelled` report
`usage.chat` and `usage.project` totals from valid committed usage records,
each with input/output tokens and `answers`. Project totals include archived
chats and deduplicate shared branch turns by UUID. The exact number of phase
updates and intermediate order **depend on intent, tools, model switches,
and retrieval paths**. `answer_delta` reports batched model text; the
browser's further character-by-character reveal is a presentation effect.
An error may terminate the answer path without `answered`; a `cancel_answer`
ends it with `answer_cancelled` instead.

`regenerate` sends the same events. Its `answered.turn` names the turn that it
replaces in `parameters.replaces_turn_uuid`. Lists of turns contain replaced
turns at their saved positions, so an index into `turns` is always the position
in the saved conversation. The page groups them; the
[core](answering_pipeline.md#regenerating-the-last-answer) decides which ones
are replaced and whether an answer can be regenerated.

`opened` establishes an active project and the initial conversation state;
`conversation_opened` switches the visible saved conversation. Catalog
updates can arrive separately as `conversations`. The page treats the
backend's serialized turn as the authoritative completed answer, not a
partial visible stream.

## Errors, Stop, and restart

- The normal engine command loop reads one JSON object per line. An invalid
  JSON line or non-object command becomes an `error` beginning `The
  background task failed:`; missing required fields produce the same general
  error path. An unknown action produces `Unknown command.`. The loop
  continues afterward. Inside the interactive tool wait, malformed JSON is
  reported as `Unreadable command.` and the wait continues.
- `ChatWindow._read_events()` silently ignores malformed stdout lines or
  dictionaries without an `event` key; the bridge only forwards recognized
  frames. `onEvent()` has no branch for unknown event names.
- An answer is stopped with the `cancel_answer` command. A thread in the
  engine reads input while `ask` runs and sets the Stop request that every
  model call of the answer checks after each token, including routing and
  tools. The answer ends with `answer_cancelled`; no turn is saved, and the
  project and loaded models stay open.
- The page's answer Stop calls `ChatBridge.cancelAnswer()`, which sends
  `cancel_answer` and starts the window's `CANCEL_GRACE_MS` timer
  (30,000 milliseconds). An `answered`, `answer_cancelled` or `error` event
  stops it; otherwise the window kills the engine as below. Cancellation
  is a request, not a guarantee that it wins a race with normal completion:
  an already completed answer can still end with `answered`.
- `ChatBridge.stopOperation()` is the forceful Stop for other operations,
  and the fallback when an engine does not respond: it emits
  `stopRequested`; the Qt window clears queued commands, kills its child
  using `QProcess.kill()`, starts a new child, and emits `stopped`. Loaded
  models are lost. Any unsaved partial answer is not committed as a
  completed turn. Stop is conservative about project files. The core has
  already published `profile.ini` when `project_created` (`workspace`) is
  emitted, so a delayed `opened` event does not make that project disposable.
  After stopping the child, Qt can remove only a directory containing its
  `.kilin-creating` marker and no other entries, with the marker naming the
  stopped engine's process ID and recording that it created this folder.
  Unrecognized markers and pre-existing empty folders are retained.
  Qt never recursively deletes a project or a populated partial
  workspace based on a PID or queued event.
  `stopped` reports removed empty claims as `removed_projects` and paths
  known to be preserved as `preserved_projects`. The latter may be a
  completed project or partial files requiring inspection; it is not an
  exhaustive inventory if an interruption occurred before any event.
- On unexpected child exit, Qt prepares a `backend_restarted` message and
  starts a replacement child. The page requests settings/readiness again
  and may attempt to reopen the former project. The diagnostic text is
  bounded; these events do not claim recovery of an interrupted operation.
- Normal window closure or application exit closes the child's standard input
  after already written commands, discards unsent commands, and suppresses
  restarts. The engine's existing input-loop cleanup releases the active
  project and closes its trace loggers. The window waits up to 3,000 ms for
  this graceful exit; if the child is still running, it kills the child and
  waits up to another 3,000 ms. Closing is not a request to commit an unfinished
  answer or a multi-file transaction. A forced fallback can leave an
  incomplete recording; Stop retains its separate behavior described above.

## Known limitations and deferred changes

1. **Frontend event and phase identifiers are not generated from Python.**
   The test suite characterizes current names and checks phase agreement,
   but no shared runtime schema or identifier generator is implemented.
2. **Structured scan codes do not cover all diagnostics.** Source preview
   eligibility uses the validated JSON `reason_code` vocabulary, but
   general `error` event messages and some other diagnostic text remain
   human-readable strings without a universal structured error schema.
3. **Malformed payload validation is distributed.** Qt slots, the dispatcher,
   the engine methods, and the page have different failure policies. This
   document describes them; it does not introduce global validation.
4. **Native Qt/WebEngine coverage is opt-in.** The ordinary protocol tests
   cannot validate native page rendering, dialogs or PDF interactions. The
   isolated `test__webengine_smoke.py` can be enabled on a supported GUI
   installation; it is not a default full native acceptance suite.

## Change impact and verification

The transport separates Qt-local actions, ordinary engine commands and
commands accepted during an active answer. Preserve that distinction when
adding an action; a handler working in isolation does not prove that the
input thread, interactive wait and frontend agree about when it is usable.

Review `kilin/gui/window.py`, `kilin/gui/engine.py`, `kilin/gui/web/app.js`
and the core phase definitions in `kilin/rag.py` together. Update the command
or event inventory in this page, the affected lifecycle description and the
tests of the [commands](../tests/kilin/gui/test_engine__protocol.py), the
[events](../tests/kilin/gui/test_engine__events.py), the
[bridge](../tests/kilin/gui/test_window__bridge.py) and the
[shared names](../tests/kilin/gui/test__protocol.py). Exercise
[exact resume](../tests/kilin/gui/test_engine__resume.py) and relevant
frontend recovery/confirmation tests. The
[source-backed inventory check](../tests/setup/test__documentation_assets.py)
detects missing names, not complete payload validation or native acceptance.

## Related

[GUI architecture](gui_architecture.md), [Configuration](configuration.md),
[Answering lifecycle](answering_pipeline.md), [Development](development.md).
