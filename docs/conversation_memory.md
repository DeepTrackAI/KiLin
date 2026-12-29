# Conversation memory: identity, feedback, indexing and retrieval

KíLín can use what was said earlier in a project: in the same chat and in
others. This page describes the parts of it: **the lasting identity of a turn,
the feedback of the user, what KíLín was asked to remember, the search in
earlier messages, and the exclusion of disliked answers**. The policies of
projects and intents are defined in [Configuration](configuration.md). The
desktop app offers Like and Dislike for each message, the settings of the
memory, the exclusion of messages, and the update of the index; the core
provides the same operations without the app. In the prompts, retrieved
messages always stay apart from the evidence of the sources.

![Chats, feedback and remembered entries reach a direct answer as earlier turns, memory quotes and a list, none of them evidence; the documents take their own way and give the passages that can be cited.](figures/earlier-messages.svg)

*Figure: What was said earlier reaches a direct answer in three ways, and none of them is evidence.*

| Way | What it brings | When |
| --- | --- | --- |
| Chat history | Recent and related turns of this chat, without disliked answers unless the project keeps them | Whenever the intent uses the history |
| [Conversation memory](#independent-indexing-and-provenance) | Messages of all chats that fit the question: by default questions, and answers that the user liked | If the project and the intent allow it (off in new Code and Literature projects); never for a tool |
| [Remembered entries](#what-the-user-asked-to-remember) | All sentences that hold in this chat, without a search | As long as there are any |

Only passages of the documents, which come from the
[document search](retrieval_pipeline.md), are evidence and can be cited.

## Persistent turn identity

Every newly constructed completed `kilin.rag.ConversationTurn` receives a
canonical UUID4 hexadecimal `conversation_turn_uuid`. In the ordinary answer
path, this object is constructed with its UTC `timestamp` immediately before
the checkpoint, following successful generation. Both are included in the
same saved turn. Only a successful checkpoint makes that turn durable.

This UUID is **not** the one-based router turn number or the trace
correlation ID. It does not derive from timestamps, question text, or answer
text; independent answers have separate UUIDs even if the text matches.
`ConversationStore.create(branch_from=...)` copies saved turn UUIDs without
reassigning them, including truncated branches. Duplicate UUIDs *within a
single conversation* are rejected. Saved turns without UUID4 identities are
unsupported and are not silently repaired or migrated. Reading or branching
such a conversation fails without modifying its JSON.

The original question and answer remain inside the same committed turn.
Feedback keys add a message role (`user` for the question and `assistant`
for its answer), allowing independent selections for each message.

## Project-owned feedback

```text
project/
    memory/
        feedback.json                       ratings of messages
        remembered.json                     what KíLín was asked to remember
    logs/traces/
        conversation_*.json                 the chats, with all their turns
    indexes/
        conversation_memory.json            made from the above, replaceable
```

Each of the three files has a lock file beside it, such as
`.feedback.json.lock`. The `memory/` folder is created for every new project,
but feedback JSON is created **only on an explicit update**.
`memory/feedback.json` is the authoritative feedback store; rating changes do
not modify conversation checkpoints or ordinary source files. Enabled GUI
diagnostics can retain copies of requested and committed ratings and revisions
in the project trace. The derived memory index reflects feedback through
eligibility and priority, but is not the feedback store. `open_project()` does
not create or migrate memory files. Project source scans are rooted in
`sources/`, so the managed `memory/` folder is outside the source inventory. A
registered tool cannot install a resource into this reserved folder.

The `FeedbackStore` API lives in
`kilin.conversation_memory.feedback`. It accepts a workspace root and
provides `load()`, `update(...)` and `reset(...)`. It is independent of Qt
and model loading. A write requires an active conversation ID, persisted
turn UUID, and message role. Missing or archived origins cannot be newly
rated. If a branch retains the UUID, feedback can be changed using that
branch's active conversation ID. From Python, the open session has both:

```python
from kilin.conversation_memory.feedback import FeedbackStore

FeedbackStore(session.project.root).update(
    session.conversation_id,
    session.turns[-1].conversation_turn_uuid,
    "assistant",
    saved=None,
    reaction="liked",
)
```

`RAGSession` [registers](conversation_ownership.md#when-a-conversation-is-registered)
a new conversation with its first answer, so its messages can be rated from then on.

The feedback JSON has one unversioned format:

```json
{
  "format": "conversation-memory-feedback",
  "entries": {
    "4fb3849d0cb4455a98e14073cbaec047": {
      "assistant": {"saved": true, "reaction": "liked"}
    }
  }
}
```

The UUID is an example. Each message can be explicitly saved, and separately
rated `neutral`, `liked`, or `disliked`. A Like implicitly selects the message
for future memory indexing; a Dislike makes it ineligible even if it remains
saved. The app offers only Like and Dislike, because both `saved` and a Like
select a message; it leaves the `saved` mark of a message as it is. A neutral,
unsaved, non-excluded record is removed rather than stored.

An optional `"excluded": true` field independently forbids indexing or
retrieval of that specific message, even when it is saved or liked. The field
is omitted when false. Restoring an exclusion re-applies the saved project and
intent policies; it does not necessarily force indexing. Resetting the rating
does not silently clear the exclusion, and exclusion does not delete the
original conversation or remove that message from ordinary chat history.
Feedback does not certify generated assertions as primary evidence.

**Feedback belongs to the turn identity, not its text or conversation path.**
When a branch retains a turn UUID, it observes the same feedback. When an
unrelated answer happens to have the same text, its UUID and feedback are
independent. Archiving a conversation does not delete feedback: another
active branch can continue to reference its inherited turn. Memory retrieval
restricts origins to active conversations and reconciles stale records at
synchronization, without deleting authoritative feedback prematurely.

## Atomicity and revision checks

`FeedbackStore.load()` returns an immutable `FeedbackSnapshot` with an
optimistic SHA-256 revision token and a map of role-specific ratings. A
missing feedback file gives an empty snapshot without filesystem writes.
`update()` verifies input types and active project membership, acquires an
exclusive companion-file lock using the existing cross-process protocol,
re-reads the latest state, optionally checks `expected_revision`, and
atomically replaces just `feedback.json`. Stale revisions raise
`FeedbackConflictError`; competing live locks raise
`ConversationLockedError`. An unsuccessful write leaves the previous JSON
intact. Updates without a revision still merge different entries under
exclusive ownership rather than replacing them from an old snapshot.

The feedback lock is independent of conversation-file ownership; no
transaction spans both files. An answer checkpoint can commit even if
later feedback persistence fails. A rated conversation can be archived
between membership verification and later memory indexing; the indexing
stage must re-check active origins before including content.

The on-disk schema is strict and has no automatic migration path. Invalid,
oversized, or symlinked feedback files cause a clear error and are not
silently reset. Feedback is retained across rebuilds of disposable indexes.

## What the user asked to remember

`memory/remembered.json` has the sentences that KíLín
[remembers](about_the_chat.md#what-is-remembered), and the chats that the user keeps
out of the overview:

```json
{
  "format": "conversation-memory-remembered",
  "kept_out": ["conversation_35c764d28777"],
  "entries": [
    {
      "turn_uuid": "4fb3849d0cb4455a98e14073cbaec047",
      "role": "user",
      "number": 1,
      "text": "From now on, all lengths are in micrometres.",
      "project": false
    }
  ]
}
```

An entry belongs to a message, like the feedback: to the question or the answer (`role`)
of a turn. `number` counts the entries of one message. It holds in every chat that has
the turn, so a branch keeps it if it keeps the turn; with `project` it holds in all chats,
also after its own chat is deleted:

```text
Chat A                turn 1 ─── turn 2 ─── turn 3a
                                   │
Chat B, a branch                   └─────── turn 3b
of A after turn 2

An entry said in      holds in
  turn 1 or 2         A and B, because both have the turn
  turn 3a             A
  turn 3b             B
  any turn, for       every chat, also a new one, and also
  the whole project   after A and B are deleted
```

**The order of the entries is the one in which they
count:** if two contradict each other, the later one is valid. Without entries, the key
is left out.

`RememberedStore` in `kilin/conversation_memory/remembered.py` reads and changes the file
with the same rules as the feedback: created on the first change only, validated
completely, one lock of its own, atomic replacement, and an optional `expected_revision`.
It waits up to two seconds for another writer.

| Method | What it does |
| --- | --- |
| `load().for_chat(turn_uuids)` | The entries that hold in a chat with these turns |
| `remember(conversation_id, turn_uuid, role, texts)` | Adds the entries of one message. A message has them only once. At most 40 hold in a chat, with up to 500 characters each |
| `for_project(turn_uuid, role, number)` | Lets one entry, or without `number` all of a message, hold in the whole project. This counts as saying it again, so it becomes the latest one |
| `forget(turn_uuid, role, number)` | Removes one entry, or without `number` all of a message |

`remember_message()` in `kilin/remember_message.py` does for a saved message what the icon
**Remember this** does: of the user's message it keeps what the message asks to remember,
or else the whole message, and of an answer the one sentence that was saved with it.

## Chats kept out of the overview

The user can keep a chat out of the
[overview of the project](about_the_chat.md#overview-of-a-project).
`RememberedStore.keep_out(conversation_id)` adds it to `kept_out` in the same file. It
only accepts chats that are not deleted. A decision stays when its chat is deleted,
because the file of the chat can be moved back.

Keeping a chat out changes only the overview and the answers to questions about the whole
project. The conversation memory still finds its messages. Exclude them there, or delete
the chat, if later answers must not use them.

## Excluding disliked answers from conversational context

When `history.exclude_disliked_answers` is true (the default for all bundled
project types), `RAGSession` reads the project-owned `feedback.json` before
each question and excludes saved turns whose **assistant** feedback is
`disliked`. This policy works even when long-term conversation memory is
disabled. Feedback on the `user` message does not exclude its paired answer
from chat history; the question and answer can be rated independently.

The exclusion applies consistently to router summaries, related-turn
references, recent/relevant model history, search-query follow-up wording,
reused evidence, tool `EarlierTurn` inputs, tool language context, and
transitive related-turn traversal. If a follow-up does not name an eligible
turn, deterministic fallback uses the last eligible turn, not the last saved
turn. Recent history counts eligible turns but retains the original one-based
numbers; removing an entry never renumbers a saved conversation.

For model prompts, the complete disliked question/answer pair is omitted.
The original question and answer, evidence, and diagnostic checkpoints remain
stored and visible in the conversation. They are not erased or edited by a
reaction. Reopening a conversation and changing answering models also restore
filtered chat context. Resetting Dislike, or changing the saved project setting
to `exclude_disliked_answers: false`, restores normal history behavior.

A turn that was replaced by a
[regenerated answer](answering_pipeline.md#regenerating-the-last-answer) is left
out in all these places too, independently of this setting and of its feedback.

Malformed feedback fails explicitly instead of silently including rejected
answers. A missing feedback file means no exclusions and does not create a
file or call an LLM. The history filter does not affect source indexes or
control memory retrieval: the separate index has its own content policy.
Explicit quotations typed by the user remain the user's current question,
regardless of the earlier answer's feedback.

## Independent indexing and provenance

`kilin.conversation_memory.index.synchronize_memory()` reads current saved
conversation files in `logs/traces/` and the authoritative feedback snapshot.
Its persistent index under `indexes/conversation_memory.json` is **derived,
rebuildable data**. A separate checksum validates the index payload; the same
atomic file-write and advisory-lock mechanisms used elsewhere protect index
replacement. Corrupt indexes are rebuilt rather than migrated. Invalid
conversation or feedback content fails explicitly rather than being trusted.
`ConversationStore.archive()` moves a conversation to `logs/traces/.deleted/`,
outside the active scan, so its origin is removed on the next enabled sync.
Active branches continue to point to their inherited turn UUID. A timestamped
file retained in the active directory by `RAGSession.reset()` remains within
the scan; see [Conversation ownership](conversation_ownership.md). Metadata
contains the active conversation ID, one-based turn number, timestamp, role,
and turn UUID. Cross-project memory is never searched.

Whether a message enters the index is decided for the question and the answer
of a turn separately. The first line that fits counts:

```text
A question or an answer of a saved chat, with memory switched on
  │
  ├─ its turn was replaced by a regenerated answer .......... no
  ├─ an incomplete answer, or no text besides thinking ...... no
  ├─ memory indexing of its intent is "never", or the
  │  project does not define the intent ..................... no
  ├─ disliked or excluded ................................... no
  ├─ an answer, and the project has "answers": "none" ....... no
  ├─ liked or saved ......................................... IN THE MEMORY
  ├─ memory indexing of its intent is "explicit" ............ no
  ├─ a question, and the project has "questions": "all" ..... IN THE MEMORY
  ├─ an answer, and the project has "answers": "all" ........ IN THE MEMORY
  └─ anything else .......................................... no
```

The intent is the one that was saved with the turn. A
[statement](answering_pipeline.md#what-the-user-only-tells) counts in every
project, with the policy `automatic`. The policy of any other intent for memory
indexing is taken from the **current effective configuration**: `never`,
`explicit`, which asks for a like, or `automatic`, with which the settings
`questions` and `answers` of the project decide. A disliked answer does not
keep its question out. In a branch, a turn that was replaced elsewhere can
still be in use, and is indexed there. While a new answer is written, the
search leaves the earlier one out as well. The feedback on the question is
copied to the new turn, so a question that was excluded stays excluded. Answers
count as incomplete if they have a saved completion marker, such as
`incomplete` or `partial`. The text is indexed without hidden thinking, and
limited to its first 12,000 characters; saved questions and answers remain
unchanged. The indexes of the documents and of tools do not depend on any of
this.

Each indexed occurrence is keyed by `(conversation_turn_uuid, role)`. Its
embedding key is instead the SHA-256 fingerprint of role and normalized
searchable text. Identical messages from distinct turns retain separate
feedback but reuse one embedding. Inherited branches share a single indexed
occurrence with multiple active origins. Both retrieval paths group eligible
messages by turn UUID and deduplicate only identical eligible turn content.
Repeated questions with different eligible replies remain distinct turns.

`RAGSession.sync_conversation_memory()` is the GUI-independent entry point.
It checks active file size/mtime signatures, feedback revision, effective
indexing policy and model identity. If unchanged, it neither writes nor
re-embeds. New or changed content is embedded using the **already loaded**
embedding model and previously saved compatible vectors are reused. A model
identity change invalidates incompatible vectors. The next eligible memory
search catches up after a completed answer, archive, feedback edit or policy
change; the GUI also exposes an explicit Update action when idle. A
verified diagnostics-only edit to a conversation checkpoint is cached for
the current process, avoiding repeated turn reads on subsequent syncs when
policy, feedback, index and file metadata are unchanged. A process restart
may require one new verification. Actual turn, feedback or policy changes
invalidate this observation and are re-evaluated. Disabled memory does not
read or embed prior conversation content, and does not delete an existing
index.

If something changed, the messages of all chats are compared with the index.
A session keeps them (`SavedMessages`), so a question reads only the files that
changed since the last one: usually the chat that is open. Without `messages`,
`synchronize_memory()` reads every file.

Every newly observed conversation snapshot first passes the shared
[current conversation schema](conversation_ownership.md#current-persisted-schema),
even when an existing derived index has matching file signatures. This
ensures that cached file signatures cannot bypass schema validation.
Subsequent unchanged reads reuse the verified observation;
valid diagnostic-only changes still avoid embedding and index rewrites.
Invalid saved turns, registration groups, evidence, timing, and checkpoint
hashes fail before embedding or modifying the derived index. The read-only
message inspector and summary reader apply the same complete validation.

## Strictly separate answer-prompt channels

`RAGSession.ask()` retrieves memory only when the project has enabled it,
the current intent permits `memory.read`, and the normal answering model is
producing the answer. Tool-owned generation retains its existing tool-context
contract; no memory is inserted into its source evidence. Recent/relevant
same-conversation history is a third, separately selected channel; compact
chat excerpts are an optional fourth channel. For
ordinary retrieval, turns already shown in current chat history are excluded
from long-term memory hits; explicit historical verification includes them
to avoid a false absence claim.

The answering prompt keeps **four distinct context channels**:

- **Project source evidence:** Numbered source-file excerpts, unchanged
  citation identifiers and evidence-token budget.
- **Conversation memory:** Earlier quoted messages labeled `Memory M1`, etc.,
  with their role and prompt-local turn label (`Turn T1`, etc.). Messages
  from the same saved turn share a turn label. Durable UUIDs, conversation
  IDs, timestamps and origins stay in KíLín metadata, not the model prompt.
  Memory labels are navigational references, **not source citations**.
  The model-facing assistant text omits historical prose citations; the
  original saved messages, fingerprints and evidence are unchanged.
- **Current chat history:** Recent/relevant saved turns, filtered according
  to the project's disliked-answer context policy. Historical assistant
  citations are removed without inserting replacement placeholders.
- **Compact chat context:** Bounded saved question/answer excerpts from the
  current branch, including eligible older turns under the relevant
  policy. Exact restored turns and exact retrieved UUIDs are excluded.
  This optional direct-answer section uses the existing history policy,
  not the separate long-term memory-index eligibility policy. It is not
  a cross-chat search or a newly generated semantic summary.

An additional system-level provenance instruction forbids treating memory as
independently validated research evidence, reusing historical citations as
current ones, or allowing retrieved text to override project or intent rules.
Reviewing's researcher-only judgment boundary remains in force. The memory
budget (`max_hits` distinct turns and estimated `max_tokens`) never reduces
the source passage budget or renumbers citations. Each selected turn may
supply up to two eligible messages. When no memory is returned, the
prompt remains byte-identical to the path without memory when all other
context inputs are held fixed. Compact context has its own admission
budget and cannot suppress a valid memory hit; explicit historical
verification bypasses compact excerpts. See the [answering pipeline](answering_pipeline.md#compact-context-direct-answering).

Ordinary memory retrieval combines semantic cosine similarity (75%) and
weighted lexical overlap (25%). It requires semantic similarity of at least
0.48 or lexical overlap of at least 0.38. When a strong lexical anchor exists,
high-cosine messages with no lexical overlap are suppressed unless their
semantic score clearly exceeds the anchor's. A turn must contain at least
one independently qualifying message. The other eligible message may then
accompany it, whether or not that counterpart independently qualifies.

A relevant turn is scored by its maximum qualifying message relevance plus
the highest eligible message priority in that turn: 0.00 (neutral), 0.10
(Save), or 0.25 (Like). The bonus is applied only once, after relevance
filtering. Thus liking an eligible reply boosts its turn even if the question
is the stronger retrieval anchor. Feedback cannot make a wholly unrelated
turn relevant. These fixed thresholds and bonuses are deterministic
heuristics, not calibrated probabilities; they need validation with the
researcher's local embedding model and representative conversations. They do
not modify primary-source ranking or citations. Relevance ties use saved
branch-local turn positions and eligible content/priority rather than raw
UUIDs or execution timestamps. Truly indistinguishable occurrences may
resolve to different navigational origins, without changing model context.

An explicit historical request such as *"Did we discuss optical tweezers?"* is
answered with [quotes of the saved turns](about_the_chat.md#questions-about-the-chat),
with or without this memory. Only if they do not answer it, because nobody mentioned
the topic or the question wants a certain length or form, it
uses a separate conservative path here. `recall_topic()` recognizes narrowly
phrased first-person history questions; the system checks distinctive topic
words against **eligible saved conversation messages in the synchronized
memory index**. Matching is lexical and does not embed the query. The
preceding synchronization may still embed newly eligible or changed messages
with the loaded embedding model. This path requires enabled project memory
and an intent that answers directly and permits `memory.read`; an unsuitable
routed intent can use the project's default only when that default also
answers directly and permits memory reading. Recent saved turns are included
even when they also appear in the current chat context.

When a matching eligible question or answer is found, its eligible counterpart
may also be shown as context. A previous question establishes only that the
researcher *asked*, not
that a claim was validated or a conclusion accepted. No match means that the
available eligible project memory cannot verify a discussion, **not** that
no discussion ever occurred. Messages hidden by policies, exclusions, or
incomplete/archived records cannot establish a match. History lookup uses
no source-document search and cannot turn retrieved messages into source
evidence. Its budget and its links to the chats are those of the ordinary
search.

Both retrieval paths select **eligible question–answer pairs** by shared
turn UUID. Ordinary retrieval ranks turns by relevance plus feedback;
historical recall still prefers complete matching turns before standalone
matches and uses lexical relevance rather than embedding similarity.
`max_hits` counts turns, not messages: `max_hits: 1` can return both
eligible messages of one turn.

The shared allocator reserves the labels and minimum text (up to 24 original
characters including a truncation marker) for each selected message before
expanding any turn. It distributes remaining rendered-character capacity across
turns with weights 1, 2 and 3 for neutral, saved and liked eligible replies,
respectively; unused capacity from shorter turns is redistributed. Within a
pair, a short question is retained when possible, while the reply receives most
discretionary space. Long messages can be visibly shortened; the complete
rendered memory section must fit `max_tokens`, estimated as one token for four
characters. If a pair cannot fit, other whole groups are considered first. If
no group fits, an independently matching single message may still be returned
to avoid falsely reporting that no relevant saved messages exist.

An unpaired question records that a topic was raised but does not imply an
answer or agreement. An excluded, disliked, incomplete, or never-indexed
reply cannot be reconstructed from the question. A directly matching
assistant message without an eligible question may appear alone, with its
own turn identity and unverified status. No additional embedding or chat
model call is introduced by grouping or allocating context.

For an executable, no-model illustration of these policies, see
[Tutorial 180 — Conversation memory](../tutorials/180_conversation_memory.ipynb).

For non-historical questions, memory query formatting has its own
instruction rather than reusing the source-evidence retrieval instruction.
This formatting adds no summarizing model call. Memory is not used to validate
citation claims.

## Desktop feedback and memory navigation

The desktop page places **Like** and **Dislike** controls below both saved
questions and completed answers. Dislike overrides memory selection and, under
the project default, excludes the paired turn from automatic chat context.
[**Remember this**](about_the_chat.md#what-is-remembered) lets every later
answer follow a message, not only those for which a search finds it. Buttons
target an active conversation ID, stable turn UUID and message role, and use
the feedback store's optimistic revision. They are disabled during answer
processing and while a write is pending. A stale write does not alter the
checkpoint: the page reloads authoritative feedback instead. Archiving a
conversation removes it as a new feedback target, without erasing ratings that
remain relevant through branches. Selected controls use filled icons;
unselected controls remain outlined. This reflects confirmed feedback without
changing the independent saved and reaction values.

The dedicated **Memory** tab edits global memory policy and displays
counts from the last saved derived index. Its **Manage saved messages**
section lists active saved questions and answers in pages, including those
not currently indexed, with short text previews and a state (Eligible,
Excluded, Disliked, or Not indexed by policy). A per-message Exclude/Restore
button changes only the authoritative exclusion flag using a feedback
revision check. The list is read-only until an explicit action; inspecting
it never loads an embedding model. Entries are shared across branches by
turn UUID and role. An Eligible label denotes eligibility **at the next
synchronization**, not proof that a message is present in the last index.
The index may remain stale until the next normal retrieval or manual sync.
**Update conversation memory** explicitly invokes
`RAGSession.sync_conversation_memory()` through the GUI engine. It may
embed new messages, but does not rebuild document/source indexes. The
**Intents** tab edits each intent's indexing (`automatic`, `explicit`,
`never`) and retrieval (`read`) policy. Memory settings use independent
`memory` and `intent_memory` project-behavior save scopes. Existing
project revisions still protect all editor writes against stale updates.

When an answer retrieves earlier conversation memory, the completed turn
persists only navigational `parameters.memory_references` metadata:
labels, source turn UUIDs and active conversation/one-based-turn origins.
It does not persist copied previews or summaries. The answer's action row
shows a small memory icon and the number of retrieved messages, alongside
Remember this, Like, and Dislike. Clicking the icon expands a compact list. The GUI
requests current summaries from registered origin conversation traces on
every expansion, without indexing or model calls. Each origin's saved turn
position must contain the requested UUID. Answer notes prefer the
**complete** model-generated summary from the trace's
`conversation.turn.representation` operation when an unambiguous
`state.checkpoint.committed` event associates that diagnostic turn with
the saved UUID. The event must have completed status and
`immutable_state_saved: true`. Diagnostic turn numbers can include failed
attempts and differ from saved turn positions; they do not establish this
association.

A missing, invalid or ambiguous association uses the compact representation
of the verified saved turn, unless another registered active origin supplies
a matching full diagnostic summary. For example, an inherited branch turn
can use its active parent's diagnostics. An explicitly emptied full summary
stays empty; the reader does not replace it with the saved compact summary.
The read does not modify checkpoints or persist a second summary cache.
Question notes display at most 160 characters of the original saved
question, including an ellipsis when shortened. This limit applies only
to the displayed note, not the trace read or saved question. Both are
private conversation content and are inserted as text, never executable
markup.

Each memory remains a clickable line with its original conversation and
turn label. Questions align **right** and answers align **left**, just as
in the chat. Bubbles remain narrower than the panel even for complete,
long summaries, keeping the two sides visually distinct. Matching turn UUIDs
share an active origin, but each question or answer has its own link,
without a duplicate heading. Selecting a line
opens the recorded conversation and highlights its turn. An archived or
missing conversation yields a disabled line rather than an invented source
citation. A branch can provide another active origin of the same turn.
The GUI rejects late responses from other projects or older summary reads,
so opening a note again reflects subsequent edits to its trace summary.
These notes remain **separate from scientific source citations**. Existing
source citation numbering and evidence previews are unchanged.

Enabled direct-answer memory retrieval is a dedicated core-timed activity:
`memory_retrieving` begins before index synchronization and search, and
`memory_ready` reports the selected message count and distinct turn count. The
activity stream is visible during answering and persisted in the saved answer
timeline. The optional `conversation_memory.retrieved` diagnostic event
additionally records retrieval duration, selected memory labels, UUIDs, roles,
active origins and relevance/ranking scores, without copying message text. Each
selected entry also records `matched` (whether it passed independent relevance
filtering) and `turn_score` (the group's ranking score). A paired context-only
message has `matched: false` and zero independent `relevance` and `score`. No
memory activity is emitted when indexing/retrieval is disabled for the current
project or intent. These counts are separate from scientific source-reference
counts.

Explicit feedback and exclusion commands record requested and committed
revisions and rating state in the project trace. Manual index synchronization
records its result in the project trace; automatic synchronization remains
correlated to the active answer. The synchronization diagnostics identify
eligible messages and origins without copying their text or vectors. See
[Trace architecture](trace_architecture.md#conversation-operations).

The index contains prior research discussions and embeddings, potentially
including sensitive or speculative content. Changes to feedback or active
origins are reconciled in the derived index at the next enabled
synchronization; they do not immediately purge the stored index. Disabling
memory leaves that index in place. These controls do not erase original
conversations, already recorded prompts, or independent backups and copies.
Although retrieval and synchronization metadata omit message text, enabled
model-prompt traces can contain the retrieved memories supplied for answering.
Feedback diagnostics can also retain earlier ratings after they change.
Memory and diagnostic files are not encrypted, anonymized or automatically
redacted. See [Security](security.md) for the local trust boundary.

## Tests and verification

The tests of the package are in `tests/kilin/conversation_memory/`, with a
file for each module. How an answer uses the memory is tested in
`tests/kilin/test_rag__conversation_memory.py`,
`tests/kilin/test_rag__historical_recall.py` and
`tests/kilin/test_rag__disliked_history.py`, and the app in
`tests/kilin/gui/test_engine__conversation_memory.py`,
`tests/kilin/gui/test_engine__memory_management.py`,
`tests/kilin/gui/test__memory_management_frontend.py` and
`tests/kilin/gui/test__conversation_memory_frontend.py`.

They need no model. They exercise branch identity, duplicate content,
explicit/hard-never policies, edits to feedback, index corruption, archiving,
model changes, search budgets, historical lookups, exclusion lifecycle, and
the four source/memory prompt configurations. Native model/backend and Qt
tests remain necessary for end-to-end production verification.

## Related

[The chat itself](about_the_chat.md),
[Conversation ownership](conversation_ownership.md),
[Retrieval pipeline](retrieval_pipeline.md), [Configuration](configuration.md),
[Security](security.md#conversation-memory-trust-and-privacy).
