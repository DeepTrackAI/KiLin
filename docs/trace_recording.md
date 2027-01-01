# Diagnostic trace recording

What KíLín records of its work, when it writes the records, and what happens if
that fails. How the files are built is in
[Trace architecture](trace_architecture.md).

Enabled tracing records all available structured diagnostic events, including
complete prompts, model responses, retrieved content and token IDs. Trace
content is not automatically redacted or sanitized.

## Enabling or disabling tracing

A `RAGSession` creates enabled project and conversation traces when
`trace=None` (the default):

```python
session = kilin.RAGSession(project_directory)
```

A low-level `TraceConfig` is disabled by default; activate it explicitly when
constructing a `TraceLogger` or supplying configuration to another caller:

```python
from pathlib import Path
import kilin

path = Path("/path/to/workspace/logs/traces/conversation.json")
config = kilin.TraceConfig(enabled=True, output_path=path)
logger = kilin.TraceLogger(config, default_directory=path.parent)
try:
    logger.emit("custom.ready", component="example", data={"ok": True})
finally:
    logger.close()
```

Pass `kilin.TraceConfig(enabled=False)` to a RAG session to disable diagnostic
events. This **does not disable conversation persistence**. The session still
holds exclusive ownership of its conversation path and saves checkpoints
there; see [conversation-file ownership](conversation_ownership.md).

Tracing activation is fixed for a RAG session. `switch_conversation()` requires
the new conversation sink to agree with the shared project sink's `enabled`
value and rejects a mismatch before changing the active session. Close and
reopen the RAG session to change tracing activation.

`TraceConfig` has four fields:

| Field | Default | Effect |
| --- | --- | --- |
| `enabled` | `False` | Enable or disable optional diagnostic recording. |
| `output_path` | `None` | Exact JSON path or output folder; `None` uses the caller's default folder. |
| `include_embedding_vectors` | `False` | Allow complete numerical embedding vectors, which can be large. |
| `failure_policy` | `"warn"` | Handle optional event-write I/O failures with `"warn"` or `"raise"`. |

An enabled RAG trace must use the session's authoritative conversation path.
RAG binds an unspecified output path to that file and rejects a different
path. Required conversation writes always propagate failures, independently
of the diagnostic policy.

### Project-creation ordering

The core reserves the creation destination before opening its project trace;
precreating a trace inside a fresh destination would make it occupied. The GUI
requests this ordinary tracing behavior. Core callers can request it with
`prepare_sources_workspace(..., trace=kilin.TraceConfig(enabled=True))`.
The configuration must not specify a path because automatic allocation may
choose a different destination. The preparation owns and closes this sink.
Its final completion and closing writes occur before profile publication, so
strict failures at either point still roll back the new workspace. Warning
policy allows successful creation while marking the recording incomplete.
Caller-owned sinks are also supported; omitting the argument preserves
untraced low-level preparation. A caller-owned sink remains open and receives
completion after publication; an exception from that diagnostic write cannot
undo the published workspace. For a later import or synchronization, pass
the opened project sink to `add_project_sources(..., trace=trace)` or
`sync_project_sources(..., trace=trace)` respectively.

GUI creation conflicts and preparation failures before session switching
do not append errors to the previous project's trace. The
[GUI activation lifecycle](gui_architecture.md#creation-conflicts-and-activation)
owns session-switch ordering and the
[workspace contract](project_workspaces.md#failure-behavior-and-limitations)
owns filesystem recovery.

## Recorded data

An enabled logger always makes its `include_content` and `include_token_ids`
properties true. A disabled `NullTraceLogger` makes them false, allowing
callers to avoid constructing expensive diagnostic artifacts. These sink
capabilities apply to both built-in and custom events; content and token
recording have no separate configuration fields.

A grouped `conversation_*.json` file holds diagnostic events and resumable
conversation state. The latter stores the question, answer, evidence, history,
and checkpoint identity needed to reopen the conversation. Disabling tracing
does not remove this state. `trace.started` records the scope, output path,
embedding-vector policy and runtime environment. Exact diagnostic artifacts
are stored inline, not loaded from separate files. Reopening retains existing
event values. A declared unsupported trace version is rejected without
modifying the original file. System-test recordings must satisfy the current
recording format and its validation requirements.

The [current conversation schema](conversation_ownership.md#current-persisted-schema)
is validated before a logger appends `trace.started` to an existing record.
Required checkpoint writes validate the complete merged candidate, including
turns, evidence, explicit nullable timing, and checkpoint content hashes.
Optional diagnostic failure policy cannot suppress a schema error or convert
invalid persisted history into a new empty conversation. State-only records
and valid incomplete diagnostic attempts remain supported.

Managed workspaces use shared event numbering across conversation and project
traces. Initialization, source operations, indexing and configuration are
recorded in `project.json`. An enabled RAG session creates its own project
sink unless the caller supplies a shared `project_trace`; the owner closes
the sink. The GUI shares one project sink through conversation switches.
See [Trace architecture](trace_architecture.md) for event contracts, settings
provenance, sequence scope, ownership, and completeness limitations.

Tracing only captures information that the execution components expose:
external backends and custom tools may not offer every diagnostic detail.
Token IDs are included when available; embeddings are included only when
explicitly enabled. Diagnostic coverage follows the producing component;
the logger does not synthesize missing backend details or run model inference
to obtain them.

### Model-call observations and outcomes

For each generation attempt whose `llm.call.input` was recorded, the LLM
writes one terminal `llm.call.output` event on normal return or exception,
subject to trace-storage health. The `call_id` links input, native generation
span, token observations and terminal outcome, even when several calls share
a conversation turn. `generation_span_id` links the outcome to its native
span when one started. A native span can complete while the LLM rejects its
result. Validation failures before input recording do not constitute recorded
native calls.

| Outcome | Meaning at the LLM boundary |
| --- | --- |
| `returned` | A `GenerationResult` was returned; application-level validation may still reject it. |
| `incomplete` | Output was rejected with `IncompleteModelResponse`, including empty decoded text. |
| `cancelled` | Cooperative Stop propagated; no successful result was returned. |
| `failed` | Native execution or another call-stage operation raised. |

The terminal event records available output usage, finish reason, repetition
observations, durations, and, on an exception, its type, message and applicable
reason. Diagnostic errors encountered while recovering partial output are
reported separately in `observation_errors`. An unknown count or finish
reason remains null. A known zero count is not replaced by an unknown value.
`finish_reason` describes backend termination (inferred from Torch's returned
sequence when necessary); `outcome` describes the LLM call, not the same
thing. A nonempty repetition- or length-limited result can be returned by the
LLM and subsequently rejected by the conversation or tool. RAG's completion
validation and history rollback remain independent. Cancelled/rejected
observations are diagnostic evidence, not successful conversation messages.

The terminal event stores two inline text sections when decoded text is
available: `02_raw_generated_text` preserves the adapter's decoded string
exactly (including whitespace); `01_generated_answer` is the normalized
reply with surrounding whitespace removed. Raw text means the available
**decoded** output, not undecoded bytes or special tokens excluded by the
native decoder. An empty decoded string is recorded as such, whereas absent
decoded text produces no text artifact.

Both native adapters emit `llm.call.output.tokens` when a generated-token
count is available. `01_output_token_ids` in its exact content preserves
native IDs in sequence order, including MLX's terminal EOS or length response,
with null entries for unavailable IDs. `output_token_ids_observed_count`
counts the known integer entries; `output_token_ids_complete` describes
coverage relative to the recorded count. These fields do not establish that
a failing backend exposed its entire generation.

`output_token_count_complete` distinguishes a returned sequence or a normally
ended/cooperatively stopped MLX stream from a partial observation after an
exception. For MLX the count is the number of yielded responses; any pending
detokenizer bytes that were not yielded on cancellation are unavailable.
For Torch, returned sequence IDs and their count are retained even on Stop.
If native generation raises after an existing stopping criterion exposed a
sequence, the last available prefix is recorded with source
`stopping_criteria_token_ids` and incomplete count coverage. No additional
stopping criterion, inference, or tokenization is required to reconstruct
missing observations. The `retokenized_decoded_text` fallback for
returned custom-backend results is an estimate, not a native count.

These guarantees apply to ordinary Python execution, including cooperative
cancellation and handled exceptions. A process kill, power loss, backend
failure before exposing output, or failed trace write can leave observations
unavailable. `trace_incomplete: false` describes storage/recording health,
not proof that every backend exposed every requested diagnostic.

For a direct model answer, `llm.call.input` records the resolved request
in both `thinking` and `chat_template.enable_thinking`, matching prompt
rendering and tokenization. Turn parameters instead retain `thinking` as
the configured session value at the time of the turn and record
`thinking_effective` separately. The latter is absent on tool-written
answers and may be absent from saved turns. These values describe the
requested template policy, not proof that a particular model complied.
`llm.call.output` additionally records the boolean `thinking_observed` for
returned text (null when no result was prepared): recognized thinking content is nonempty (including
unfinished template-opened thinking), or is absent. This is not a test of
internal reasoning. Direct model turns record that observation when
available; tool-written turns do not claim a single observation. An intent
override is recorded within these events and the turn's checkpoint.

Native sampling observations distinguish `requested_generation` (core values
and sparse advanced overrides), `resolved_generation` (including model and
backend defaults and the actual numeric token allowance), and `generation`
(active managed controls and the language-suppression fields).
`generation_provenance.sources` identifies the origin of each resolved value;
`inherit_sampling` records the independent-call policy and
`sampling_diagnostics` describes ignored or unavailable recommendations.
Project-bound calls additionally include in `generation_provenance`: standard
temperature, its origin, resolved sampling mode, native temperature, any
active native override, saved override keys and diagnostics.
`project.llm_settings.changed` records a sparse before/after record and its
model/backend/mode identity. Reopening historical turns retains current
project preferences rather than restoring these recorded observations.
Neutral or inactive sampling fields do not appear in the active dictionary.
The `generation.settings.overrides.changed` event distinguishes newly explicit
values or conversation origins even when the effective value has not changed.
These observations describe KíLín's managed native controls, not every internal
backend option or numerical operation.

`turn.seed.resolved` records the
[seed of the turn](model_management.md#seeds-of-projects-and-turns) once, after
routing: `seed`, `source` (`set`, `model`, `calculated` or `random`),
`chat_number` (0 for a chat without one) and `turn_number`. The saved turn
repeats it in its parameters as `seed`, together with `sampled_calls` and, for
an answer written by a tool, `random_choices`. In a
sampled call, `generation.seed` is the seed of that call and the source of
`seed` in `generation_provenance.sources` is `turn`, or `project_override` if
the turn started from the seed that is set for the model. `gui.question.saved`
contains the seed as well, so that a replay can hand it over.

A question [about the chat](about_the_chat.md#questions-about-the-chat) adds
`turn.about_chat.recognized` before the routing: `kind`, `where` and `formatted` tell what
was recognized, `topic` what it is about, `answered` whether it was answered without a
model, and `references` how many saved turns the answer shows, none if nobody has
mentioned the topic. If it is answered like this,
`intent.classification.decided` has the intent `about_the_chat` and a `shortcut` such as
`about_chat:topic`, and there is no routing, retrieval or generation. `turn.started` has
`from_documents` if the documents were asked for instead.

A message with something [to remember](about_the_chat.md#what-is-remembered) adds
`turn.to_remember.recognized` before the routing: how many `entries` it has, how many of
them for the `project`, whether it also `asks` for something, and whether they were
`refused` because the chat has too many. If it asks for nothing else,
`intent.classification.decided` has the intent `remembering` and the `shortcut`
`to_remember`, and there is no routing, retrieval or generation. After the turn was saved,
`turn.to_remember.saved` has the `remembered_revision`, or `turn.to_remember.failed` the
error.

A [regenerated answer](answering_pipeline.md#regenerating-the-last-answer) adds:

| Event | When and what |
| --- | --- |
| `turn.regeneration.refused` | Nothing was asked: `reason` is `no_answer`, `not_last` or `same_answer` |
| `turn.regeneration.started` | After routing: `replaced_turn_uuid` and `replaced_turn_number`, both seeds (`replaced_seed`, `seed`), whether chance or the user had a part in the earlier answer (`random`, `asked_user`), and `changed_settings` with the value before and after |
| `turn.regeneration.completed` | After the new turn was saved: both turn identities, the `question_marks` that were copied, and the `feedback_revision` after that |
| `turn.regeneration.marks_failed` | The answer was saved, but the marks of the question could not be copied |

`turn.started` has `replaces_turn_uuid`, which is null for an ordinary question.
A stopped or failed attempt ends with `turn.failed`, as for any question, and
without `turn.regeneration.completed`. The saved parameters of every turn tell
with `asked_user` whether a plan or a choice was shown to the user.

Completed-turn parameters also include a core-formatted `model_summary`
with the active chat model ID, recorded temperature, thinking request
(resolved per-intent value for direct answers), observed thinking-text
status when available, and maximum output tokens.
This describes the chat session's settings; tool-owned internal model
calls may use different generation parameters. The GUI shows the stored
summary, with a field-based fallback when the summary is absent.

Every tool run is recorded as a `tool.run` span in the turn: its `name`, the
`settings` it ran with (including any the project changed in Settings →
Tools), its `internal` values (the other sections of its `defaults.json`,
such as `MODEL_CALLS`, which only the tool sets), how long it took, and
whether it completed or failed. Saving tool
settings records `project.tool_settings.saved` with the tool and its changed
values.

Tools that explicitly compose behavioral instructions record
`tool.instructions.prepared`, with boolean `project` and `intent`
inclusion flags and `added_characters` (the extra system-prompt length,
including separators and the task boundary). The event describes prompt
preparation, not necessarily a completed call: a tool-owned size limit can
reject the prompt afterwards, or an existing retry can reuse it. Operational
calls do not emit this event. Both this event and direct-answer
`generation.input.prepared` include `conditional_prompts` (active names
in registry order), `conditional_source_count` (distinct citable physical
sources, or null for a tool call without conditional opt-in), and
`conditional_incomplete_coverage`. These fields contain no instruction
text or source content.
`generation.input.prepared.history_message_count` counts the actual
restored user and assistant messages, excluding the system prompt and
skipped incomplete turns. Its history instruction is present when
full history or compact excerpts are supplied. `llm.call.input` has the
actual token counts and the complete composed messages.
Direct generation also records
`conditional_answer_guidance` (active names only, in registry order).
The editable wording is available from the project-type configuration and
is not duplicated in this event.

### Missing citations

`answer.citations.added` lists the
[citations added](answering_pipeline.md#missing-citations) to an answer that
had none: for each one the `citation` number and the `match`, the share of the
statement's distinctive words found in the passage. The event is not written
if nothing was added; the turn parameter `added_citations` is then `0`, or
absent if the answer was not compared.

### Compact context

The `generation.input.prepared` event of a direct answer contains a
`compact_context` object. It describes the final prepared
input, not an earlier candidate or proof that generation completed:

| Field | Meaning |
| --- | --- |
| `enabled`, `max_tokens` | Effective configured flag and additional-token ceiling. |
| `effective`, `turn_ids` | Whether the section was admitted and its original one-based turn positions (empty when absent). |
| `reason` | Admission or omission reason. |
| `estimated_tokens` | Estimate including incremental framing, zero when absent. |
| `omitted_count` | Considered positions not rendered, including exclusions, duplicates and over-budget pairs; zero if selection was bypassed. |
| `baseline_template_tokens`, `candidate_template_tokens` | Measured complete-template counts, or null when unavailable/not attempted. |
| `actual_added_tokens` | Measured candidate minus baseline when admitted; zero when omitted. |

The reasons are `accepted`, `disabled`, `zero_budget`, `history_none`,
`output_only`, `historical_lookup`, `no_candidates`, `no_eligible_turns`,
`budget_exhausted`, `preflight_unavailable`, `actual_budget_exceeded`,
`baseline_output_no_room`, `context_no_room`, and
`auto_output_allowance`. The latter means extra input would shorten the
longest possible answer under Auto. For example, with `enabled: true`,
`max_tokens: 512`, baseline 900 and candidate 1040 template tokens,
`accepted` records 140 actual added tokens and the selected turn positions.
If Auto instead rejects the candidate, the measured counts may be the same,
but `effective` is false, `turn_ids` empty and `actual_added_tokens` zero.

Compare the prepared event with the corresponding direct answer's
`llm.call.input` event: inspect `details.input_token_count` and the
structured messages in `exact_content`. An accepted candidate's token
count should match this input; an omitted candidate submits the baseline
instead. No tool or operational call receives this
compact-context metadata, and it contains no excerpt text, UUIDs or summary
provenance. The excerpts themselves are in the model input of the same trace,
which is private project data and must not be shared without review.

### Project-type metadata

The [identifier schema](configuration.md#canonical-identifiers-and-schemas)
distinguishes profile `type_id` from qualified `project_type_id` in turn and
intent metadata. An empty source collection reports
`index.empty` and index status `empty` without fabricating passages or
saving a retrieval bundle.

## Persistence and write failures

Trace updates use the [atomic-write and ownership contract](conversation_ownership.md#atomic-writes-and-cleanup),
not an independent persistence mechanism. The distinction here is between
optional diagnostic events and mandatory resumable-state checkpoints.

An optional event-write I/O failure marks the logger failed. With `"warn"`,
it emits a `RuntimeWarning` and stops recording later optional events on that
logger. With `"raise"`, it raises a `RuntimeError` for the write failure.
Managed traces also try to mark the shared recording incomplete, but that
best-effort write can fail independently.

Required conversation-state writes still call `update_conversation()` after
an optional diagnostic failure. They validate and atomically write the merged
state, propagate failures, and restore the logger's previous in-memory resume
state if serialization or writing fails. A successful checkpoint can therefore
save an answer even when its diagnostic recording is incomplete.

When the GUI updates active conversation metadata, it delegates the write to
the active trace so later diagnostic events cannot undo a rename or timestamp
change from an obsolete snapshot. These are single-file guarantees, not
transactions across metadata, model state, or multiple files; no power-loss
durability is claimed.

## When a conversation trace is written

The file of a conversation is always written as a whole. Outside of a question, each
event writes it at once; only progress and answer activities wait half a second. A
question records about fifty events, and the file of a long chat has many megabytes.
While a question is answered, the file is therefore written only:

| When | So that |
| --- | --- |
| With the first event | The question is in the file from the start |
| Before each call of a language model (`llm.call.started`) | The complete prompt is in the file if the process ends in the model |
| Before a model is loaded (`model.chat.load.started`, `model.embedding.load.started`) | The file names the model if the computer has no room for it |
| With saved conversation state | A saved answer never waits |
| At a failure (status `failed`, or a name that ends with `.failed` or `.error`) | The error is in the file |
| With the next event, two seconds after the last write | The file follows a long answer |
| When the question ends, also if it failed or was stopped | No event is missing afterwards |

Every event is recorded, in the same order and with its own time; only the time of
writing changes. If the process ends during a question, but not in a model, its last
events are missing, at most those of two seconds. The saved conversation is not
affected.

`TraceLogger.question()` marks a question. `RAGSession.ask()` opens one, and the app
opens another around it, so that the events of its request are included: the outermost
one decides. If the last write fails, the `failure_policy` applies. If the question
failed too, its own error stays and gets a note about the write.

## Project trace publication

The shared project trace (`project.json`) retains every recorded event and
its original sequence, identity, timing, payload, and span relationships.
Each rewrite reads and writes the full workspace history. The logger
therefore accumulates events in memory and publishes its complete current
run at checkpoints, preserving the sessions of other writers. Every event is
recorded; only the time of its publication depends on this policy.

The project logger publishes immediately at lifecycle checkpoints
(`trace.started`, `session.ready`, `indexing.completed`, `session.closed`,
`trace.closed`), source preparation and synchronization completions
(`workspace.prepare.completed`, `workspace.sync.completed`),
`project.source_cards.regenerate.completed`, `project.llm_settings.changed`,
project-scoped `gui.*` events, and failed events. Configuration and source
snapshots publish immediately as well, under the project lease.
Explicit flushes also publish pending events: after the core saves project
configuration (including unchanged settings), after the final initialization
progress event, and at core and engine question boundaries. Normal close
publishes pending events and serializes the terminal event with other writers.
An explicit flush with no pending events does not rewrite the trace. A
strict diagnostic failure after an answer's checkpoint does not undo that
saved turn; the recording can nevertheless be incomplete.

For other project events, publication occurs when a new event arrives at
least two seconds after the last successful publication. The interval is
measured from the end of the write. There is no background timer, and
pending events can remain unpublished for longer during inactivity.

Atomic replacement preserves the previous readable file if publication
fails, but does not guarantee persistence through a power loss. A forced
termination can lose any events still buffered in memory. The allocation
counter is updated at event allocation, not publication; missing allocated
events, including gaps between traces, invalidate an interrupted recording.
The system-testing reader reconstructs the original sequence from project,
conversation, and archived traces. A temporarily incomplete live trace is
not a valid closed reference experiment. Close the recording normally before
validation, replay, or comparison; never renumber or reconstruct missing
events to make validation pass.

## Stopped and failed answers

An acknowledged cooperative cancellation saves no turn: the conversation's
`resume_state.turns` gains a turn only at its checkpoint. The GUI can retain
partial text and show "Stopped at your request" without that text becoming
resumable history. The [Stop protocol](gui_protocol.md#errors-stop-and-restart)
owns the request, token-boundary checks, completion race and forced fallback.

When diagnostic recording succeeds, the stopped turn's operation under
`sessions["05_conversations"]["turns"]` has `"status": "failed"`, and its
`result` has `"error_type": "GenerationCancelled"` and
`"message": "Stopped by the user."`. `sessions["06_runtime"]` also gets a
`gui_answer_cancelled` operation with `"reason": "Stopped by the user."`,
timed when the answer ended. Any other failure has a different
`error_type`.

When enabled, tracing records each core-owned answer activity as an
`answer.activity` event with `index`, `phase`, `label`, and
`started_ms`. These are the same starts the GUI receives in real time and
that the completed `ConversationTurn.timeline` retains with durations.
The activity list remains saved with the turn when optional tracing is off.
Activity event writes are throttled like progress updates; normal checkpoint
writes flush all pending events.

Normal GUI closure requests engine cleanup by ending command input. For a
completed, idle project, this writes `gui.project.closed` and the closing
`trace.closed` events for the conversation and project loggers. If cleanup
fails or the window must forcibly terminate an unresponsive engine, these
closing events may be absent. The trace retains events already written
before termination. A mid-turn exit can leave an operation without
a completion/failure event; reopening numbers later turns above it. In a
conversation trace, events other than throttled progress and answer-activity
updates rewrite the file as they are emitted. Do not infer a successful answer from
the mere presence of a traced turn operation.

An answer that **fails before its checkpoint** adds no turn; the GUI shows
the error and puts the question back. Its failure is recorded when diagnostic
writes succeed. A final GUI notification can fail after the turn is saved:
the outer `gui.question.request` span may then fail while the checkpoint and
successful core turn remain authoritative. An answer the model could not
finish (for example, it reached its token limit) is
different: it emits `generation.incomplete` and, if its checkpoint succeeds,
saves a turn with an answer explaining that no reliable result was produced,
or with the text [before a repetition](answering_pipeline.md#repetition-terminated-generation),
and the details under its `completion` parameter. Rejected thinking, when
present, is retained in the separate `incomplete_thinking` turn parameter;
rejected final answer text is retained in `incomplete_answer`. Both are
available in the GUI's collapsible diagnostic views, not as part of the
answer. The
[completion contract](answering_pipeline.md#model-output-completion-and-bounded-recovery)
owns incomplete versus partial outcomes and their use in later history.

## Privacy, storage, and deletion

Traces are private *only to the extent that their files and environment are
private*. Their content can include secrets, confidential code or documents,
model prompts and outputs, traceback contents, local paths, and tool stdout.
There is no privacy-safe export or automatic scrubbing. Keep these files out
of public repositories, control filesystem permissions, and treat backups
and archived conversations as sensitive.

Deleting a conversation JSON also deletes its persisted resume state, not
just diagnostic events. Archived copies, backups, and external copies may
remain after deletion. Ordinary file deletion is not guaranteed secure
physical erasure. For the GUI's archival and lock rules, see
[conversation-file ownership](conversation_ownership.md).

## Performance analysis

For read-only timing analysis of existing conversation traces, and an optional
standardized-question notebook, see [Performance analysis](performance.md).
The analysis uses the recorded timing data. Raw traces remain sensitive
project data.

## Operation recording

The shared project trace preserves explicit conversation lifecycle, feedback,
and manual memory commands independently of conversation selection. The
conversation trace records each question request and the core turn, including
persistent checkpoint and turn identifiers and correlated interactive choices.
Generated titles and automatic memory synchronization are diagnostics rather
than independent user commands. A proposal and its outcome share an
interaction ID; option labels are retained alongside numeric indices.

See [Trace architecture](trace_architecture.md#conversation-operations) for
the command boundaries and the creation-time recording version. Reopening a
workspace does not reconstruct missing operations or add a creation-time
recording marker. Complete reference experiments require a recorded lifecycle
that satisfies independent validation.

## Tests

The tracing contract is tested without network or model dependencies:

```sh
python -m pytest -q \
    tests/kilin/test_trace_logging.py \
    tests/kilin/test_trace_logging__project.py \
    tests/kilin/test_trace_logging__publication.py \
    tests/kilin/system_testing/test__trace_publication.py \
    tests/kilin/test_rag__trace.py \
    tests/kilin/test__conversation_lifecycle.py
```

The project targets Python 3.12; run these tests under that interpreter and
verify the OS-specific file-lock behavior on supported platforms.

### Project renaming

A successful GUI project rename records `gui.project.rename.requested` in
its original directory before closing the session and releasing all trace
leases. After the folder move and successful internal reopening, the same
project trace records `gui.project.rename.completed`. Both point events
include the same `rename_id`, `source_directory`, `destination_directory`,
and `conversation_id`. Paths are historical provenance. Neither a span nor
an owned trace file is held across the filesystem move. Failed renames do not
emit a successful completion, even if the old workspace is reopened during
recovery. A no-op rename emits neither marker. System-test validation requires
both matching markers for every successful internal reopening; independent
path observations alone cannot substitute for a recorded rename command.

Shared trace publication uses atomic UTF-8 replacement. Transient Windows
access-denied or sharing/lock violations during replacement receive a bounded
one-second retry using the same closed temporary file under the existing
lease. Persistent failures retain the ordinary diagnostic failure policy.

### Change impact and verification

Diagnostic writes can fail without the same policy as a required checkpoint.
Preserve that distinction when changing trace event names, projection or
write frequency. Review `trace_logging.py`, `conversation_format.py`, the
producer and any consumer such as `assets/trace_benchmark.py` together;
trace layout changes can break analysis even when the visible answer works.

Run the suites above and [benchmark parsing](../tests/test__trace_benchmark.py).
Use fault injection to check checkpoint failures, optional write failures,
reopen and active metadata updates. When the shared conversation structure
or lock ownership changes, also follow
[conversation verification](conversation_ownership.md#regression-testing).
Timing optimization must not silently weaken checkpoint or diagnostic
visibility guarantees.

## Repetition observations

The model output event may carry a `repetition` record with detector policy,
phase, availability, generated-token observations, window counts and density.
The policy gives the evidence of both phases: `patterns` and `density` while
thinking, `answer_patterns` and `answer_density` elsewhere.
A finish reason of `repetition` denotes an incomplete generation. Saved
ordinary answers retain the corresponding `generation_repetition` metadata;
individual tool-call observations remain in the full execution trace.
Resolved detection flags are distinct from native sampling penalties. The
observations refer to the recorded call, not the current model preferences.
If a tool declares `repetitive_replies`, answer detection is off in its own
requests, and the input event gives `call` as the origin of that setting.

## Related

[Conversation ownership](conversation_ownership.md), [Answering](answering_pipeline.md),
[Performance](performance.md), [Security](security.md).
