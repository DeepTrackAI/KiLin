# Project and conversation diagnostic traces

How the trace files are built, numbered and shared. What is recorded, and when,
is in [Trace recording](trace_recording.md).

The project and conversation traces share a single event-number namespace
within each workspace. Event payloads are stored in grouped JSON diagnostics.

## Files and ownership

- `logs/traces/project.json` holds project-level diagnostic sessions.
- Conversation trace files hold the conversation checkpoint and grouped
  diagnostic sessions under exclusive writer ownership.
- `logs/traces/.sequence.json` contains only the trace format version,
  allocation high-water mark, and a persistent incomplete-recording flag.
  It must accompany a copied test workspace. Its lock companion, like other
  ownership companions, must not be removed while writers are active.

The project trace and allocation counter take short write leases. Each
project-trace writer replaces only its own hierarchical session projection;
other writers' sessions are preserved. Project-trace writes do not acquire a
workspace-wide session lock. A project trace does not own a conversation
checkpoint.

### Readable JSON layout

Project and conversation traces share the private `_trace_json` formatter.
Arrays containing at least sixteen integers use sixteen values per line;
other values use the standard two-space JSON layout, including booleans,
floating-point values and mixed arrays. The standard JSON encoder owns
escaping and validation.

Integer-array grouping affects only whitespace outside JSON strings. It
preserves event identities, token identifiers, Unicode text, scalar types,
mapping and array order, and conversation resume state. Canonical event
fingerprints and reference receipts are independent of this formatting.
Writers use atomic replacement under their ownership and failure policies.
Files are formatted when written; reading a file does not reformat it.

Formatting takes most of the time of a write. A conversation trace therefore
keeps the text of every operation that has ended, of earlier runs, and of the
saved state (`JSONText`), and formats only what is new. The file is the same,
byte for byte, as if everything were formatted again.

### Levels of a trace file

Events are grouped, not listed one after the other. This is a chat after one
question; the sequence number of each event gives the order in time:

```text
conversation_2026-12-26T13-54-25.json
├─ trace_format_version, trace_scope, sequence_scope, trace_id …
└─ sessions
   ├─ 01_trace                    start and end of a run
   ├─ 01_trace_2                  the same after the chat was opened again
   ├─ 04_indexing                 models that were loaded
   ├─ 05_conversations
   │  ├─ turns
   │  │  └─ turn_0001             one question
   │  │     └─ stages
   │  │        ├─ 01_question     the question and its settings
   │  │        ├─ 02_embedding
   │  │        ├─ 03_retrieval
   │  │        ├─ 04_llm_input    exact input of the model calls
   │  │        └─ 05_generation
   │  │           └─ operations
   │  │              └─ 01_llm_call
   │  │                 ├─ event         start: number, time, IDs, status
   │  │                 ├─ details       its data; exact_content for texts
   │  │                 ├─ completion    end: number, time, IDs, status
   │  │                 ├─ result        data of the end
   │  │                 └─ timing
   │  ├─ operations               events of the chat outside a question
   │  └─ resume_state             the chat itself: name, turns, checkpoint
   └─ 06_runtime                  requests of the app, printed output
```

An operation that is a single event has no `completion` and no `result`.
`project.json` has the same levels, with `02_project` and `03_sources`
instead of `05_conversations`. Several runs write into it, so the name of a
session ends with the `trace_id` of its run, such as
`02_project_trace_5e5c744d5367`.

## Event identity

Each recorded event in a managed project receives a positive project-wide
`sequence` number before publication. This order is allocation order, not a
claim that operations in different processes completed sequentially. A process
can reserve a number and fail before its event reaches disk. Sequence gaps or
an incomplete-recording flag should therefore be treated as reasons to reject
or investigate a recording rather than silently reordering or renumbering it.

The hierarchical projection includes explicit event type, component, event ID,
trace ID, sequence, timing and correlation metadata. An operation span retains
its start metadata in `event` and its terminal metadata in `completion`.
The original status of the start is retained as `started_status`; the
summary status and completion time remain available for inspection. Sampled
progress checkpoints retain event identity as well. Top-level event counts
describe the publishing logger run, not the entire history.

Conversation archival preserves the event numbers in the archived file. The
new active conversation does not re-emit those historical events. Standalone
loggers outside a managed project retain local numbering (`sequence_scope`
`logger`).

The `trace_format_version` and `sequence_scope` identify the format and
numbering scope. Replay validation requires the supported format and project
scope; the presence of diagnostic events alone does not establish replay
eligibility. Saved events are never renumbered to repair a recording. A
missing or malformed shared counter for an already project-numbered workspace
is not repaired by guessing new numbers. Optional trace-write failures follow
the configured warning/raise policy; the incomplete flag is persisted on a
best-effort basis. The replay validator independently checks for gaps and
missing data.

Missing-counter discovery includes managed JSON traces with custom names and
case variants such as `conversation.json` or `custom.JSON`, including archived
files. Initialization stops if a history directory or JSON candidate is
unreadable or linked, because the recorder cannot establish that older
numbered events are absent. Ordinary counter allocation does not rescan the
trace history.

## Recording coverage

The GUI maintains a project trace alongside the active conversation trace.
Conversation switching and archival follow their ownership rules.
Before archival, pending diagnostics are published; a trace that already
contains all recorded events is left byte-for-byte unchanged.

### Generation observations

The LLM records a call identity separately from the conversation turn, links
native token observations to the generation span, and writes a terminal
outcome for each recorded input under normal Python return/exception handling.
Native decoded output and token IDs are retained independently of acceptance
by RAG or a tool. See [model-call observations and outcomes](trace_recording.md#model-call-observations-and-outcomes)
for exact artifacts, unknown/partial count coverage and failure boundaries.

### Project operations

Project creation starts its trace only after the destination has been safely
reserved. The creation trace is owned by workspace preparation and is closed
before the profile is published. Its completion and closing writes remain
inside the creation rollback boundary: a strict diagnostic failure removes
the new trace and other files owned by that attempt. Warning policy preserves
successful creation and marks recording incomplete where possible. A creation
conflict does not write to the occupied destination. Caller-owned sinks retain
their caller's lifetime and receive completion after profile publication.

A successful creation or subsequent import emits `workspace.prepare.started`,
`workspace.source.copied` for each processed source, and
`workspace.prepare.completed`, correlated by a `batch_id`. The start records
requested source paths, selected files, project type, import policy, and
profile settings. Each copy event records the original source, its kind, the
managed workspace-relative destination, and the actual copied and preserved
original-relative filenames. For a direct file, the managed destination is the
file itself, which may have been renamed to avoid a collision. For a folder,
append each copied relative filename to the managed destination. Do not infer
historical imports from the current external directory contents.

Synchronization records `workspace.sync.started`, the applied decisions in
`workspace.sync.file` or `workspace.sync.detached`, and
`workspace.sync.completed`, with a common batch ID and actual results. Source
removal and explicit resource edits also leave project diagnostics. These
operations are not automatically considered safe to replay: additive source
imports can be reconstructed from the retained workspace copies, whereas
replacement, deletion, or manual resource edits may destroy historical inputs.

Index preparation, including model loading, index reuse/rebuild decisions,
source-card reconciliation, and preparation progress, is recorded in the
project trace. The physical repository manifest already computed by indexing
is included under the `source_manifest` field in
`index.check.completed` or `index.empty`; it records relative filenames,
sizes, and SHA-256 digests without rereading files for tracing. The
`manifest_path` field, where present, points to
`indexes/index_source_state.json`. Comparing these
manifests can detect changed or removed indexed source content. Source-card
regeneration is recorded separately. Question-related model switches and
inference, evidence, and mandatory checkpoints remain in conversation traces.

Explicit [semantic source-manifest mutations](source_manifest.md) emit
`source_organization.committed` when tracing is supplied, with the previous
and committed revision/digest and the state under `source_organization`.
Lifecycle reconciliation emits `source_organization.reconciled` with the
same identity and state fields on a changed manifest. Neither is the physical
`source_manifest` field of index events. Replay requires complete semantic
command and lifecycle chains, including creation and opening observations,
regardless of whether any roles or relationships were edited. See
[semantic replay](system_testing.md#semantic-source-organization).

The headless engine records explicit source-organization commands in the
project trace as `gui.source_organization.<operation>.requested` and
`.completed` or `.failed`, with a common `command_id`, the original JSON
request and the resulting identity, proposal or error. Apply additionally
retains the original `preview_request` and `preview_command_id`; the opaque
preview ID is a live engine token, not a portable replay input. Rejected
foreign-project or malformed envelopes never write to another project's
trace. A completed mutation may include `refresh_error` or `trace_error`;
these are independent post-publication diagnostics, not rollback markers.

`gui.source_organization.observed` records opening and lifecycle outcomes,
including the semantic revision, digest, canonical state, pending paths and
any independent reconciliation error. The question-request span captures
`source_organization_revision` and `source_organization_sha256` (or
`source_organization_error`) at request start without rescanning source text.
These are observations, not a guarantee that no external edit will occur
while answering; tool source-operation records describe actual bound views.
The physical index `source_manifest` is recorded independently. Replay
reissues the recorded explicit decisions chronologically against live preview
identities and compares the resulting semantic observations independently.

Grouped source-first operations retain the physical citation records. Their
`retrieval.sources.ranked` diagnostics describe the selected anchors and
member paths under `source_operation`, including semantic revision, manifest
digest, selection/index generation, effective policy and scope. Final
`retrieval.coverage` and `retrieval.tool.coverage` report requested/selected/
represented groups, represented anchors, unique physical evidence counts,
unselected groups and unavailable members. A shared physical passage is
recorded once and may represent several selected groups. These diagnostics
are representation records, not full-review or replay certificates.

### Configuration and lifecycle

The GUI emits `gui.project.creation.settings` with the original request,
`explicit_settings`, and `provenance`. A direct API request is treated as
explicit. A full GUI settings form is compared recursively to the defaults
last sent for that project type, and the comparison baseline is retained in
`displayed_defaults`. Unchanged fields are inherited; lists are treated as
whole values. Reaffirming a displayed value is indistinguishable from leaving
it unchanged. If the comparison baseline is unavailable, explicit settings
are recorded as null rather than guessed. The original request is preserved
regardless of provenance; this classification does not change the settings
applied during ordinary creation. `project_seed` is the seed that the new
project got, whether it was typed or drawn; only a typed one is also an
explicit setting.

`gui.project.open` spans identify creation, resumption, or an internal reopen
with the selected conversation ID. `gui.project.configuration.effective`
records the effective profile, effort levels, router models, search depths,
source-card settings, behavior and tools after saved defaults are established.
A failed diagnostic snapshot is recorded explicitly. Subsequent saved profile,
model, tool, behavior and card settings changes are traced in the project.

Each activation retains its own configuration event and global sequence
number. The first complete configuration retains all settings groups and
additional fields. When all settings other than the observed project path
match the most recent complete observation, store one direct reference:

```json
{
  "configuration_content_reference": {
    "sequence": 124,
    "sha256": "<64 lowercase hexadecimal characters>"
  },
  "project": "/exact/recorded/workspace/path"
}
```

The reference has this form whether or not the workspace has moved. The
digest is SHA-256 of the referenced
payload with only `behavior.project` removed, encoded as UTF-8 JSON with
sorted object keys, compact separators, unescaped Unicode, and no nonfinite
numbers. Array ordering and scalar representations are significant.
Inspection restores `behavior.project` from `project`, without normalizing
its spelling or consulting the current filesystem. An explicit null value is
preserved; an absent project field is ineligible for compaction. All other
behavior values and unknown fields remain significant. A reference is written
only when it is smaller than the full payload. The reserved reference field
cannot be mixed with full settings groups.

Changed settings require a new full observation. Restoring settings after a
different full observation also writes a new full observation. References
point directly to the latest full snapshot, never to another reference or a
superseded snapshot.

Compact configuration and source observations select their payloads and
reserve their sequences under the project publication lease. Each uses the
project trace already read for that publication and requires no separate
persistent index or cache.
The lock order is project publication lease, then short sequence lease;
ordinary events release the sequence lease before taking the publication
lease. A failed publication releases the project lease before applying the
recording-health and warning/raise policy. The two files are not a multi-file
atomic transaction. Concurrent writers must use the same trace format and
reference rules.

System-testing inspection resolves references in global sequence order,
checks their digest and latest-full-snapshot identity, and supplies independent
copies of the complete payload to validation, timeline reconstruction, replay
and comparison. Publication receipts fingerprint these decoded payloads, so a
full configuration and its compact representation have the same trace-prefix
digest. Invalid references are blocking recording issues. Inspection does not
rewrite the original files.

### Repeated source snapshots

The same direct-reference mechanism reduces repeated project-level source
payloads without eliding operations. For completed non-turn observations the
following fixed groups can be replaced by `source_snapshot_reference`:

| Event | Snapshot fields |
| --- | --- |
| `source.scan.completed` | `selected_files`, `entries` |
| `index.check.completed` | `source_manifest`, `expected_metadata`, `saved_metadata` |
| `gui.source_organization.observed` | `source_organization`, `selected`, `pending`, `pending_roles`, `retained_versions` |

The top-level `source_snapshot_reference` field is reserved for this format.
The reference has the same `sequence` and `sha256` structure as the
configuration reference. Its digest covers exactly the omitted fields as a
canonical JSON object. Other details (including historical paths, completeness,
index reuse decisions, semantic revision/digest, and lifecycle outcomes) stay
inline. A changed group is stored in full. A complete scan is required, and
failed or incomplete full observations do not become reference targets. The
next complete observation is retained in full after such an observation.
These group references are local to one project trace and one event type,
and are used only when the canonical compact representation is smaller.
Source-snapshot compaction does not apply to empty-index or conversation
events. Semantic commits and completed applications additionally support the
independent manifest representation below.

The inspector expands source snapshots before validation, replay, comparison,
and publication-receipt fingerprinting, checking that the target is the latest
preceding full observation of the same event type. Missing, ambiguous, forward,
chained, superseded, mixed full/reference, and digest-mismatched references are
blocking recording issues. A compact observation is never reconstructed from
the current source files or manifest. Programs that read the JSON directly
must also handle `source_snapshot_reference`.

Local analysis details also use the recording reader, so references have the
same meaning in event inventories and exact-text lookup as in replay and
comparison. Decoder issues are shown alongside partial local diagnostics.
Invalid event payloads remain available as explicitly labelled unverified
details, which may contain independently decoded fields. They are not claimed
to be raw or fully verified, and current workspace state never repairs them.
Raw hierarchy inspection remains available independently; exact model text
must additionally match its saved comparison-report digest.

### Shared semantic manifests

`source_organization.committed`, `source_organization.reconciled`, and
`gui.source_organization.apply.completed` can replace an unchanged top-level
`source_organization` field with `semantic_snapshot_reference`. This reference
contains a sequence number and SHA-256 digest of the canonical JSON object
`{"source_organization": <exact original manifest>}`. The manifest's own
recorded revision and file digest remain separate and unchanged.

The target is the latest preceding raw full semantic observation among these
three event types and `gui.source_organization.observed`, in the same project
trace. Mapping order is immaterial; scalar types, array order, and all manifest
fields remain significant. References are direct, digest-checked and emitted
only when smaller. An incomplete or failed full semantic observation requires
fresh full evidence. A reference never becomes a target, including an opening
observation using `source_snapshot_reference`.

Opening observations use complete source-group
compaction; they supply full manifest targets but do not emit semantic-only
references. Otherwise a later source-group reference could depend indirectly
on a semantic reference. A first opening after a semantic change may therefore
retain one additional full manifest as its source-group target.

All event identities, sequencing, span and command correlations, requests,
revision chains, errors, refresh results and nested inspection data stay
intact. In particular, an inspection result is not assumed to equal the
earlier committed state. Shared manifests resolve before source groups, so
validation, replay, comparison, analysis and receipt hashes see the original
full details. Malformed, ambiguous, wrong-scope, mixed, forward, chained,
superseded and digest-invalid references are blocking recording issues.
Resolution never consults the workspace's current semantic manifest.

### Session closure

`gui.project.closed` records the selected conversation when the GUI releases
the project. A standalone RAG session similarly records its initialization and
closure in its project sink; switching its conversation does not change that
sink's lifetime. The replacement conversation sink must have the same tracing
activation as the project sink. A mismatch is rejected before any session or
ownership change. Changing activation requires closing the session and
opening another with the desired configuration.

If RAG initialization fails, constructed model sessions and owned trace sinks
are closed, including when final readiness notification fails. Cleanup errors
are attached to the original exception rather than replacing it.

### Conversation operations

The shared project trace records the conversation catalog and active identity
at each opening. Explicit create, select, rename, delete, and reset commands
have `gui.conversation.*` operation spans with request data, results, and
terminal status. Creation records whether the command created or reused an
empty conversation, the selected conversation, and its branch origin and
inherited turn count, if any. Inherited turns retain their persistent UUIDs;
branching does not ask their questions again. Deletion records the archive
and replacement identity, including whether a replacement was created.
Selecting the already active conversation is recorded as a no-op. Generated
titles are separate diagnostics, not explicit rename requests. Changing what
KíLín remembers, or keeping a chat out of the project overview, is
`gui.conversation.remembered`, with the `operation`, for an entry its
`turn_uuid`, `role` and `number`. `gui.conversation.remembered.saved` has the new
`revision`, all chats that are kept out afterwards and, after a change of an entry,
the `entries` that its message has then: the `number` of each, and whether it holds
in the whole `project`. The remembered words are not in this trace.

Each `gui.question.request` span in the conversation trace retains the
question passed to the backend, the title question, requested retrieval
count, generation settings, effort selectors, a `seed` that was set for this
question (else null), and active conversation ID.
The GUI's full-form generation settings are compared with the saved profile
before applying the request. Reaffirming an unchanged value is not separately
observable. Partial/direct requests are explicit. The resolved selection is
recorded in `gui.question.settings.resolved`. The core turn is correlated to
the request by its parent span. `state.checkpoint.committed` and
`gui.question.saved` identify the persisted turn UUID and checkpoint, so the
original request is not confused with a branch's inherited turn. The latter
also contains the `seed` that the turn was answered with, whatever chose it.
Settings
changes performed while answering are part of that question operation, not
additional user commands. Direct RAG calls retain their own core turn input
and checkpoint diagnostics, but are not GUI command recordings.

The GUI request span also covers delivery of the saved answer to the frontend.
A delivery failure can therefore fail that outer span after a successful core
turn and checkpoint. Validation must inspect the persisted checkpoint and
core outcome independently of the GUI request's terminal status.

Routing and tool choices record a proposal and decision (or failure) with a
common interaction ID and turn correlation. Decisions retain whether a
callback was actually invoked, its response, and the chosen option label as
well as the original index. Plans record the semantic action, confirmation
policy, and whether confirmation was requested. Automatic defaults are not
user choices. Invalid or ended GUI input and callback failures are recorded
separately; recording them does not change ordinary cancellation behavior.
A replay must resolve the original label/action against the newly offered
choices, not blindly reuse the index.

Feedback and memory exclusions record their requested mutations and revision,
conversation ID, persistent turn UUID, role, and committed rating/revision.
Manual memory updates have project-level spans; automatic memory updates
have turn-level spans. Result metadata describes the eligible records,
origins, fingerprints, priorities, and index counts without duplicating the
message texts or vectors. Model-call diagnostics can separately contain
retrieved memories in recorded prompts. Memory remains derived from the
authoritative conversation and feedback state; see
[conversation memory](conversation_memory.md).

### Recording completeness

The creation event carries `operation_recording_version` in addition to the
structural trace-format version. Opening a workspace does not add a missing
creation marker or reconstruct unrecorded operations. A fresh workspace with
tracing enabled throughout is required for a reference experiment. The
marker is necessary but not sufficient: independent validation must also
check event coverage, sequence continuity, command completion, referenced
files and identities. An unrecorded change cannot always be detected from
traces alone. Interrupted or unsuccessful commands are not silently treated
as completed replay inputs.

These records are the inputs to timeline reconstruction and independent replay,
implemented in the system-testing package. See
[Trace recording](trace_recording.md) for activation and failure policy.

For offline inspection of a closed workspace, see
[System testing](system_testing.md). The validator expands compact span
terminals, checks global event identity, and uses explicit command boundaries
rather than inferring commands from display titles.

## Related

[Trace recording](trace_recording.md),
[Conversation ownership](conversation_ownership.md),
[Performance](performance.md), [System testing](system_testing.md).
