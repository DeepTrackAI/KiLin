# Project and conversation diagnostic traces

The project and conversation traces share a single event-number namespace
within each workspace. The existing grouped JSON format remains the diagnostic
format; there is no second journal of event payloads.

## Files and ownership

- `logs/traces/project.json` holds project-level diagnostic sessions.
- Conversation trace files retain the existing conversation checkpoint and
  grouped diagnostic sessions. Their existing exclusive writer ownership
  is unchanged.
- `logs/traces/.sequence.json` contains only the trace format version,
  allocation high-water mark, and a persistent incomplete-recording flag.
  It must accompany a copied test workspace. Its lock companion, like other
  ownership companions, must not be removed while writers are active.

The project trace and allocation counter take short write leases. Each
project-trace writer replaces only its own hierarchical session projection;
other writers' sessions are preserved. No workspace-wide session lock is
introduced. A project trace does not own a conversation checkpoint.

### Readable JSON layout

Project and conversation traces share the private `_trace_json` formatter.
Arrays containing at least sixteen integers use sixteen values per line;
other values retain the standard two-space JSON layout. This reduces token
array whitespace without removing events, changing values or adding a storage
format. Booleans, floating-point values and mixed arrays retain their original
layout. The standard JSON encoder still owns escaping and validation.

This layout changes only whitespace outside JSON strings. Event identities,
token identifiers, Unicode text, scalar types, mapping and array order, and
conversation resume state are unchanged. Canonical event fingerprints and
reference receipts therefore remain identical. The writers retain their
existing atomic replacement, ownership and failure policies. Existing files
are not proactively reformatted; ordinary future writes use the shared layout.

## Event identity

Each newly recorded event in a managed project receives a positive project-wide
`sequence` number before publication. This order is allocation order, not a
claim that operations in different processes completed sequentially. A process
can reserve a number and fail before its event reaches disk. Sequence gaps or
an incomplete-recording flag should therefore be treated as reasons to reject
or investigate a recording rather than silently reordering or renumbering it.

The hierarchical projection includes explicit event type, component, event ID,
trace ID, sequence, timing and correlation metadata. An operation span retains
its start metadata in `event` and its terminal metadata in `completion`.
The original status of the start is retained as `started_status`; the existing
summary status and completion time remain available for inspection. Sampled
progress checkpoints retain event identity as well. Top-level event counts
continue to describe the publishing logger run, not the entire history.

Conversation archival preserves the event numbers in the archived file. The
new active conversation does not re-emit those historical events. Standalone
loggers outside a managed project retain local numbering (`sequence_scope`
`logger`).

The `trace_format_version` and `sequence_scope` distinguish the new project
recordings from earlier diagnostics. Existing historical recordings are not
renumbered and must not be assumed replayable. A missing or malformed shared
counter for an already project-numbered workspace is not repaired by guessing
new numbers. Optional trace-write failures retain the existing warning/raise
policy; the incomplete flag is persisted on a best-effort basis. The replay
validator must independently check for gaps and missing data.

Missing-counter discovery includes managed JSON traces with custom names and
case variants such as `conversation.json` or `custom.JSON`, including archived
files. Initialization stops if a history directory or JSON candidate is
unreadable or linked, because the recorder cannot establish that older
numbered events are absent. Ordinary counter allocation does not rescan the
trace history.

## Recording coverage

The GUI maintains a project trace alongside the active conversation trace.
Conversation switching and archival retain their existing ownership rules.
Before archival, pending diagnostics are published; a trace that already
contains all recorded events is left byte-for-byte unchanged.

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
is included under the existing `source_manifest` field in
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
`source_manifest` field of index events. Replay validates complete semantic
command and lifecycle chains when the engine recording protocol is present;
older histories retain default-only additive validation. See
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
The existing physical index `source_manifest` field is unchanged. Replay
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
applied during ordinary creation.

`gui.project.open` spans identify creation, resumption, or an internal reopen
with the selected conversation ID. `gui.project.configuration.effective`
records the effective profile, effort levels, router models, search depths,
source-card settings, behavior and tools after saved defaults are established.
A failed diagnostic snapshot is recorded explicitly. Subsequent saved profile,
model, tool, behavior and card settings changes are traced in the project.

Each activation retains its own configuration event and global sequence
number. The first complete configuration retains all seven settings groups.
An unchanged configuration records a direct reference to the most recent
complete observation:

```json
{
  "configuration_reference": {
    "sequence": 124,
    "sha256": "<64 lowercase hexadecimal characters>"
  }
}
```

The digest is SHA-256 of the referenced complete payload encoded as UTF-8
JSON with sorted object keys, compact separators, unescaped Unicode, and no
nonfinite numbers. Array ordering and scalar representations are significant.
The complete-payload digest includes the historical workspace path in
`behavior.project`. When only that path changes, a distinct reference shares
all other configuration content and retains the exact current path inline:

```json
{
  "configuration_content_reference": {
    "sequence": 124,
    "sha256": "<64 lowercase hexadecimal characters>"
  },
  "project": "/exact/recorded/workspace/path"
}
```

This digest uses the same encoding with only `behavior.project` removed.
Inspection restores that field from `project`, without normalizing its
spelling or consulting the current filesystem. An explicit null path is
preserved; an absent path is ineligible for this representation. All other
behavior values, unknown fields, scalar types and list ordering still affect
equality. A relocation reference is written only when it is smaller than the
full payload. Both reference fields are reserved and cannot be mixed with
each other or full settings groups.

Changed settings require a new full observation. Restoring settings after a
different full observation also writes a new full observation. Both kinds of
reference point directly to the latest full snapshot; they never form chains
or skip newer full snapshots. Ordinary exact references remain available when
the complete payload, including the historical path, matches that snapshot.

Compact configuration and source observations select their payloads and
reserve their sequences under the project publication lease. Each uses the
project trace already read for that publication and requires no separate
persistent index or cache.
The lock order is project publication lease, then short sequence lease;
ordinary events release the sequence lease before taking the publication
lease. A failed publication releases the project lease before applying the
existing recording-health and warning/raise policy. The two files are not a
multi-file atomic transaction. Do not mix older and newer concurrent writers.

System-testing inspection resolves references in global sequence order,
checks their digest and latest-full-snapshot identity, and supplies independent
copies of the complete payload to validation, timeline reconstruction, replay
and comparison. Publication receipts fingerprint these decoded payloads, so a
full configuration and its compact representation have the same trace-prefix
digest. Invalid references are blocking recording issues. Original
files are not rewritten. Existing full-snapshot recordings remain readable
without migration; older readers need the updated inspector to interpret new
compact recordings. The trace hierarchy and counter format remain unchanged.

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
Empty-index and conversation events keep their existing formats. Semantic
commits and completed applications additionally support the independent
manifest representation below. Historical event values are not compacted
retroactively.

The inspector expands source snapshots before validation, replay, comparison,
and publication-receipt fingerprinting, checking that the target is the latest
preceding full observation of the same event type. Missing, ambiguous, forward,
chained, superseded, mixed full/reference, and digest-mismatched references are
blocking recording issues. A compact observation is never reconstructed from
the current source files or manifest. Older full-snapshot recordings remain
readable; direct JSON readers must understand the new reference field.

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

Opening observations continue to use their existing complete source-group
compaction; they supply full manifest targets but do not emit semantic-only
references. This preserves savings across repeated GUI openings and avoids
making a later source-group reference depend indirectly on a semantic
reference. A first opening after a semantic change may therefore retain one
additional full manifest as its source-group target.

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
titles are separate diagnostics, not explicit rename requests.

Each `gui.question.request` span in the conversation trace retains the
question passed to the backend, the title question, requested retrieval
count, generation settings, effort selectors, and active conversation ID.
The GUI's full-form generation settings are compared with the saved profile
before applying the request. Reaffirming an unchanged value is not separately
observable. Partial/direct requests are explicit. The resolved selection is
recorded in `gui.question.settings.resolved`. The core turn is correlated to
the request by its parent span. `state.checkpoint.committed` and
`gui.question.saved` identify the persisted turn UUID and checkpoint, so the
original request is not confused with a branch's inherited turn. Settings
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
message texts or vectors. Memory remains derived from the authoritative
conversation and feedback state.

### Recording completeness

The creation event carries `operation_recording_version` in addition to the
structural trace-format version. Workspaces created before full operation
recording do not acquire this marker on reopening. A fresh workspace with
tracing enabled throughout is required for a reference experiment. The
marker is necessary but not sufficient: independent validation must also
check event coverage, sequence continuity, command completion, referenced
files and identities. An unrecorded change cannot always be detected from
traces alone. Interrupted or unsuccessful commands are not silently treated
as completed replay inputs.

These records are the inputs to timeline reconstruction and independent replay,
implemented in the system-testing package. See [Trace recording](trace_recording.md) for
activation and failure policy.

For offline inspection of a closed workspace, see
[System testing](system_testing.md). The validator expands compact span
terminals, checks global event identity, and uses explicit command boundaries
rather than inferring commands from display titles.
