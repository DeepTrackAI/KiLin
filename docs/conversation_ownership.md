# Conversation-file ownership

KíLín stores resumable conversation state and, when tracing is enabled,
structured diagnostic events in the same `conversation_*.json` document.
The session's checkpoint and callback lifecycles distinguish committed turns
from unsuccessful operations. This document describes how KíLín keeps
individual conversation files consistent across components and processes.

## Current persisted schema

`kilin/conversation_format.py` owns the shared validation contract used by
RAG, tracing, the named conversation store, conversation memory, GUI readers,
and system-test inspection. Resumable state exists only in
`sessions["05_conversations"]["resume_state"]`. The session's separate
`turns` mapping contains diagnostics; `resume_state.turns` is the list of
completed, durable question/answer records. Diagnostics cannot supply
missing resumable fields.

Registration and resumable history are independent groups. An absent group
is valid; a partially present group is invalid. Fixed records reject unknown
fields. Required nullable fields must be present as JSON `null` when unused.
Readers reject duplicate JSON keys, incorrect scalar types, and unsupported
state fields without coercion, repair, or file rewriting. Resumable-state
parameters contain only finite JSON values. Diagnostics may contain nonfinite
numbers; these do not prevent restoring valid history. Recording
inspection has its own, stricter requirements for diagnostic data.

| Lifecycle state | Required content |
| --- | --- |
| New trace before any completed answer | Empty `resume_state` is valid. |
| Named conversation before any answer | All seven registration fields; no history required. |
| Core-only conversation | `system_prompt` and `turns`; [not registered](#when-a-conversation-is-registered). |
| Registered conversation with history | Complete registration and history groups. |
| Full branch | Copies completed turns and any applicable checkpoint. |
| Truncated branch | Keeps `system_prompt` and the selected prefix of `turns`; omits both checkpoint fields. |
| Interrupted attempt | Retains the previous completed state; an unfinished diagnostic turn does not become saved history. |

A missing conversation file means a new in-memory history. An invalid
file never means an empty history. The named store retains accessible valid
records, reports invalid candidates through logging and `discovery_errors()`,
and refuses to silently create an empty replacement if every registered
candidate is invalid. Valid core-only files remain outside the named catalog
and are retained when a separate named conversation is created.

With each question, the app needs the tokens of every chat, and the
[conversation memory](conversation_memory.md) their messages. The files are
large, because they have the diagnostics too. Both therefore read them through
`ConversationValues` (`kilin/_conversation_values.py`): each version of a file
passes the same validation, and a file is read again only if its identity,
size or time changed. Nothing is kept of a file that changed less than three
seconds ago, because some file systems count time in steps of two.

### Registration fields

Every registered conversation contains `conversation_id`, `name`,
`created_at_utc`, `updated_at_utc`, `parent_conversation_id`,
`origin_checkpoint_id`, and `origin_turn_count`. Identifiers remain safe,
opaque strings; they need not follow the generated identifier's spelling.
Names are nonblank strings of at most 80 characters. Metadata timestamps
are valid UTC dates and times, accepting both `Z` and `+00:00`. Validation
and chronological ordering use the same parser. New metadata timestamps use
`Z`; reading existing records does not rewrite their timestamp spelling.

Parent and origin checkpoint identifiers are explicitly nullable.
`origin_turn_count` is an exact nonnegative integer or `null`; a Boolean is
not an integer here. Absence of this field is not interpreted as `null`.
Direct construction of `ConversationInfo` requires all registration fields,
including nullable ones. The store explicitly assigns `None` when creating
an independent conversation and records the retained turn count for a branch.

A registered conversation can also have a `number`, a positive exact integer.
The store gives the next one (1, 2, 3 …) to every conversation it creates,
branches included, and never gives a number twice in a project: those of
deleted conversations stay taken, and conversations that another session has
saved meanwhile count too. The number never changes, whatever happens
to the name, the file or the order of the conversations, because the
[seeds of its turns](model_management.md#seeds-of-projects-and-turns) are
calculated from it. Conversations from earlier versions have none and are not
given one; their turns count as those of conversation 0.

### When a conversation is registered

The project knows only its registered conversations. They are in the list of the app
and in the [overview](answering_pipeline.md#overview-of-a-project), the
[conversation memory](conversation_memory.md) reads them if it is switched on, their
messages can be liked, and what they ask to remember is remembered.

The app registers a conversation when it creates the file. A session that is opened
from Python does it with the first answer, in the same write as the turn:

| File of the session | When it is registered |
| --- | --- |
| A new one directly in `logs/traces`, chosen by the session or by the caller | With its first answer |
| The one that goes on after `reset()` | With its first answer, as another conversation; the archived file keeps its own registration |
| A core-only one directly in `logs/traces`, such as that of an earlier version | With its next answer; the turns stay as they are |
| A registered one | It stays as it is |
| One in another folder of `logs` | Never, because the store does not look there |

`session.conversation_id` has the identifier, and `None` as long as the
conversation is not registered. A question that is stopped or fails registers
nothing. Each answer updates `updated_at_utc`, by which the lists are ordered.
An app that already has the project open lists the conversation when it opens the
project again.

The number is chosen when the question begins, because its seed depends on it, and
is saved with the answer. If another session creates a conversation in between,
both can get the same number and the same name ("Conversation 3"). Their
identifiers differ, so the project does not mix them up.

### Completed turns and evidence

Every completed turn contains these seven fields:

| Field | Current value |
| --- | --- |
| `conversation_turn_uuid` | Unique, lowercase, hyphen-free UUID4 string. |
| `timestamp` | Saved timestamp string, retained without rewriting. |
| `question`, `answer` | Strings, including valid empty strings. |
| `evidence` | List of complete evidence records; an empty list is valid. |
| `parameters` | JSON mapping whose keys vary by answering path. |
| `timeline` | Valid timing record or explicit `null` for an untimed answer. |

Each evidence record requires `citation`, `path`, `start_line`, `end_line`,
`symbol`, `text`, `cell`, and `context_role`. Citation and line numbers are
positive exact integers, with `end_line >= start_line`. `cell` is a positive
exact integer or `null`; `symbol` is a string or `null`; `context_role` is
`"direct"`, `"related"`, `"alternative"`, or `null`. Text is a string and
the saved path is a nonempty, NUL-free string. Historical evidence is read
without resolving or requiring the source file to exist. These references
grant no filesystem access.

A record can also have `kind` and `section`, both strings or `null`, and for a
PDF file its `page` and `pdf_extraction` (how the text of the page was read).
A page excludes a `cell`, and a section such as "Page 3" must agree with it.

A timeline requires `elapsed_ms` and `steps`; every step requires `phase`,
`label`, and `ms`. Durations are nonnegative exact integers, step durations
sum to elapsed time, and phase and label are nonblank strings;
`answer_timeline.py` owns these rules. Missing timing and explicit
`null` timing have different meanings: only the latter is an untimed turn.

A turn whose parameters contain `replaces_turn_uuid` is a
[regenerated answer](answering_pipeline.md#regenerating-the-last-answer). It
names the turn directly before it, which has the same question; any other value
is invalid. The replaced turn itself is not changed. It keeps its position, so
the numbers and the seeds of all turns stay the same.

### Checkpoint consistency

The outer `checkpoint_id` and `checkpoint` object are optional together.
When present, the checkpoint requires `checkpoint_id`,
`parent_checkpoint_id`, `conversation_sha256`, `index_fingerprint`, and
`turn_count`. The two checkpoint identifiers must agree, the exact integer
count must match the saved turn list, and the SHA256 must match the
sorted, UTF-8 JSON serialization of `system_prompt` and `turns`.
The parent identifier is explicitly nullable and the index fingerprint is
a string. Checkpoint identifiers are not recomputed using current models,
project locations, or index settings: the original full snapshot includes
runtime information absent from this persisted checkpoint summary.

All writers validate the complete candidate after merging an update. A
partial metadata update is allowed only when the resulting full record is
valid. Rejected candidates leave both saved bytes and active in-memory state
unchanged. Conversation initialization validates existing data under its
ownership lease before diagnostic writes or model initialization.

## The ownership contract

![TraceLogger or a session owns a companion lock before validated state is atomically checkpointed to conversation JSON; conflicting writers fail.](figures/conversation-ownership.svg)

*Figure: Companion-file advisory ownership coordinates KíLín writers while atomic replacement protects one committed conversation file.*

**At most one active KíLín writer can own a canonical conversation JSON path
at any time.** Before reading an existing conversation for modification, a
writer must acquire exclusive ownership. A conflicting acquisition raises
`ConversationLockedError` immediately; it never replaces the conversation
JSON or waits indefinitely for the existing writer.

The implementation lives in `kilin/conversation_ownership.py`:

- `ConversationFileLock(path)` holds exclusive ownership for the duration of
  an open session or a short-lived store operation.
- `conversation_write_ownership(path, ownership=...)` validates an already
  held token or acquires and releases a temporary lock.
- `ConversationLockedError` is a `RuntimeError` indicating an active writer.
  I/O failures such as permission errors remain `OSError`.

`ConversationFileLock` canonicalizes paths with `Path.resolve()` before
checking ownership. Path aliases such as `/var` and `/private/var` on macOS
therefore cannot create separate owners for the same file.

The OS lock belongs to a persistent *companion file*, such as:

```text
logs/traces/
    conversation_2026-10-12T20-00-00.json
    .conversation_2026-10-12T20-00-00.json.lock
```

On macOS/Linux, the lock uses nonblocking `fcntl.flock`. On Windows, it uses
`msvcrt.locking`. A process-local registry also rejects competing instances
inside one Python process. The JSON itself is atomically replaced, so the
lock cannot be attached to its replaceable inode. The companion remains on
disk after closure; **its existence does not mean that the file is locked**.
Do not remove lock files while KíLín may still be using them, because a
removed/recreated companion can break coordination between writers.
The leading dot hides the sidecar in Finder and typical Linux file browsers.

## Lifetimes and ownership

| Component | Who holds the lock? | When is it released? |
| --- | --- | --- |
| Conversation `TraceLogger` | Its own `ConversationFileLock` | `close()`, including exceptions during the final write |
| `RAGSession` with an owned trace | The owned trace logger | Session close or failed initialization |
| `RAGSession` with a caller-owned trace | The caller's trace logger | The caller must close the logger |
| `RAGSession` with tracing disabled | An independent session lock | Session close, successful switch away, or failed initialization |
| `ConversationStore` editing an inactive conversation | A short-lived lock | The operation returns or raises |
| `ConversationStore` editing the active conversation | A borrowed owner from RAG or the GUI logger | The originating owner releases it |

Shared project traces and the sequence counter use short write leases,
not conversation-lifetime ownership. See
[Trace architecture](trace_architecture.md).

Passing an ownership token to a store operation does not transfer the lease.
The store checks the token and never releases a borrowed lease. GUI metadata
updates (`rename`, `touch`) and branch creation borrow the active owner;
otherwise the store acquires a temporary lease for the target. The store
cannot update or archive a conversation owned by another process.

For an active traced conversation, the GUI supplies the trace's
`update_conversation` callback as the store's `state_writer` argument. The
store validates the saved record, invokes that writer while borrowing the
existing lock, and changes its in-memory metadata **only after a successful
write**. There is no separate store write to overwrite with a stale trace
snapshot later. When tracing is disabled or the record is inactive, the store
uses its own atomic JSON writer. Callers using `state_writer` must ensure that
it targets the same file as the borrowed ownership token.

A tracing-disabled RAG session *still saves checkpoints* and retains
exclusive ownership. This is important because disabling diagnostic tracing
must not disable persistence protection.

The timeline of an answer is part of its serialized `ConversationTurn`, so it
is written with the checkpoint, under the same lease.

## Stable turn IDs and separate feedback ownership

Each committed turn includes a `conversation_turn_uuid` allocated when the
completed turn is constructed, alongside its timestamp. Branching preserves
these IDs, and invalid or duplicate stored identities are not repaired.
The checkpoint remains authoritative for questions and answers.

What the user likes, dislikes or excludes is stored in a separate
project-local `memory/feedback.json`, and what KíLín was asked to remember in
`memory/remembered.json`. Both name their messages by the turn UUID. Each has
its own companion-file lock and is replaced atomically, so no conversation
checkpoint is rewritten and no hash changes. Archiving a conversation does not
delete these files; another branch retaining the turn UUID can still use them.
See [Conversation memory](conversation_memory.md) for the strict schemas,
revision checks, and active-origin rules.

## Switching, resetting, and archiving

When switching conversations, RAG acquires (or validates) the target lock
and reads its state **before releasing the previous writer**. If acquisition
or initial state validation fails, it retains the prior conversation path,
turns, and ownership. Later model/history reconfiguration is not guaranteed
to roll back as one transaction.

A project can be open in the GUI and in a notebook at the same time, each with a
conversation of its own. When the GUI opens a project or deletes its open
conversation, it therefore takes the most recently updated conversation that no
other session has open, or a new one (`ConversationStore.select_free()`). Choosing
one in the list that is in use shows an error, and the open conversation stays.

The GUI attempts to open the destination trace before closing the current
one. If the new logger cannot acquire its target, the previous GUI trace
remains active. This also works when the GUI owns the trace used by RAG:
RAG borrows it rather than acquiring a second lock.

`RAGSession.reset()` renames the current JSON to a timestamped
`conversation_*.json` file **in the same directory**, while owning the original
path. It clears the in-memory turns and checkpoint identity, resets chat
history to the system instruction, and continues a fresh conversation under
the original path, with a [registration of its own](#when-a-conversation-is-registered).
Loaded models and indexes are reused. An archive retained
in `logs/traces/` still matches conversation discovery and memory scans; it
can remain eligible for memory under the usual validation and indexing policy.
Resetting alone does not exclude that retained history from memory.

GUI deletion uses `ConversationStore.archive()`, which borrows the active
owner where applicable and moves only the JSON to `logs/traces/.deleted/`.
The hidden lock companion remains at its original path even while a borrowed
writer holds the lease. Before archiving an active trace, the GUI flushes only
pending diagnostics. It then closes the old logger with `emit_event=False`
to release ownership without rewriting the archived JSON. An inactive
conversation is locked independently during archival; a competing owner
prevents deletion.

The `.deleted` directory is outside active catalog discovery and conversation
memory scans. Derived memory records are reconciled on the next applicable
memory synchronization; see [Conversation memory](conversation_memory.md).
There is no in-app restore command for these archives. Exceptional restoration
requires closing all KíLín instances using the project, moving the JSON back to
`logs/traces/`, and reopening the project. Returning it under its original
filename reuses the hidden lock. If an archive collision added a suffix,
restore to an unused conversation filename; a different filename receives
its own companion upon first use. A manual move performed while a writer is
active does not participate in the locking protocol. In macOS Finder, use
Command-Shift-Period to reveal the hidden `.deleted` folder if necessary.

## Atomic writes and cleanup

Conversation JSON, trace output, and supporting project metadata are written
through the internal `atomic_write_text` helper. It creates a fresh,
uniquely named temporary file in the destination directory and atomically
replaces the destination after completing the write. A pre-existing `.tmp`
symlink cannot redirect the write; an unsuccessful write or replacement
removes the temporary file and preserves the prior destination. The same
helper is used for cached source text. File-format
choices (such as indentation and sorting) remain with the callers.

This atomicity concerns **one file at a time**. It does not synchronize
multiple files, protect against programs bypassing the advisory lock, or
force data to stable storage after power loss. File access and permissions
remain the responsibility of the local environment; this helper introduces
no configurable permissions policy.

On `RAGSession.close()`, KíLín attempts every owned model's cleanup, closes
both the owned conversation trace and the owned project trace, and releases
its direct-write lock even if one cleanup step raises. Caller-owned trace
sinks remain open for their owner to close. The first failure still
propagates, with later failures attached as exception notes. Failed
initialization likewise attempts cleanup of constructed model sessions,
owned trace sinks, and the session's conversation lease, preserving the
initialization error and attaching cleanup failures as notes.

## Errors and recovery

For example, a second writer can be opened safely only after the first
has closed:

```python
from pathlib import Path

import kilin
from kilin.conversation_ownership import ConversationLockedError

path = Path("/path/to/project/logs/traces/conversation_example.json")
config = kilin.TraceConfig(enabled=True, output_path=path)
first = kilin.TraceLogger(config, default_directory=path.parent)
try:
    try:
        kilin.TraceLogger(config, default_directory=path.parent)
    except ConversationLockedError:
        # The first logger still owns the path and can keep writing.
        pass
finally:
    first.close()
```

Normal cleanup explicitly closes the active logger and any RAG-owned direct
lease. If an independent process exits unexpectedly, the operating system
releases its OS lock. The `.lock` file may remain; it does not need manual
cleanup. A failure while opening an existing trace releases any newly
acquired lock even if the saved JSON is invalid. Failure to acquire a lock
does not alter the existing conversation JSON.

These locks are **advisory**. They coordinate KíLín components that use the
ownership protocol; they cannot prevent another program from ignoring the
companion file and modifying the JSON. They do not provide encryption,
resistance to hostile local processes, a durable disk-flush guarantee, or a
transaction spanning multiple files or the store's in-memory registry.

## Change impact and verification

The persistent companion exists because atomically replacing the JSON would
replace the inode on which a direct file lock was held. Borrowed ownership
and delegated active-state writing prevent the store and trace logger from
becoming competing writers within one session. Do not replace those
mechanisms with an existence check on `.lock` or a second metadata writer.

For a format or ownership change, inspect `conversation_format.py`,
`conversation_ownership.py`, `atomic_writes.py`, `ConversationStore`,
`TraceLogger` and the RAG/GUI callers together. Preserve validation before
switch-away and correct cleanup for owned versus borrowed leases. Update
saved-state fixtures, trace consumers and the corresponding diagram; a
format-compatible reader does not prove correct writer coordination.

## Regression testing

The following suites cover the main ownership guarantees:

```sh
python -m pytest -q \
    tests/kilin/test_conversation_ownership.py \
    tests/kilin/test_trace_logging.py \
    tests/kilin/test_rag__conversation.py \
    tests/kilin/test_rag__registration.py \
    tests/kilin/test_conversations__metadata.py \
    tests/kilin/test_conversations__archiving.py \
    tests/kilin/gui/test_engine__conversation_ownership.py
```

Tests verify competing writers in one process and across separate processes,
canonical path aliases, recovery after abrupt process termination, failed
trace construction, trace-close errors, tracing-disabled persistence, active
metadata updates, registration, archival, and GUI target-switch conflicts. Each
test runs with isolated local files and no model downloads.

The project requires Python 3.12. Verify platform-specific locking on macOS
and Windows in addition to any local CI environment.

## Related

[Answering lifecycle](answering_pipeline.md), [Trace recording](trace_recording.md),
[GUI protocol](gui_protocol.md), [Security](security.md).
