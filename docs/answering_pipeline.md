# Answering, routing, tools and conversation lifecycle

## Top-level API and state ownership

`kilin.rag.RAGSession` is the coordinator for one opened project,
retrieval state, live chat/embedding sessions, optional separate router and
one active conversation. The Python entry point for a question is:

```python
import kilin

session = kilin.RAGSession("/path/to/existing/project")
try:
    answer = session.ask("Which module builds the lexical index?")
finally:
    session.close()
```

The path is illustrative; opening a session can load models and may access
the Hugging Face cache/network according to the project's settings. For
reproducible local-only execution set `allow_download = false` in the saved
profile before opening and ensure models are cached.

`RAGSession` owns the authoritative `ConversationTurn` list, selected
conversation path and project/index state. `ChatSession` separately owns its
in-memory messages and configured preferences while borrowing an LLM. The
coordinator owns the loaded answering and router resources; routing can reuse
the answering LLM without adding its messages to conversation history.
The optional GUI
adapts callbacks and displays core-owned timelines without maintaining a
separate record. A `ToolContext`
provides scoped operations for registered distribution and trusted user
tools. These services do not grant arbitrary filesystem or command access;
trusted Python plugins themselves execute with the user's permissions.
The tool API is not a Python sandbox.

## Which way a message takes

![A message is confirmed if it only asks to remember something, answered with quotes if it is about the chat itself, and otherwise gets an intent, whose tool or the answering model writes the answer. Only the last two use models and documents.](figures/message-ways.svg)

*Figure: The first way that fits is taken. Only the last two use a model or the documents.*

`ask()` looks at a message in this order:

1. **It only asks to remember something** ("From now on, all lengths are in
   micrometres."). KíLín confirms it with a fixed text and saves the entry
   with the turn; see [What is remembered](#what-is-remembered).
2. **It is a question about the chat or the project itself** ("What did we
   decide about the laser?"). The answer quotes what the saved turns tell
   about it; see [Questions about the chat](#questions-about-the-chat). If
   they tell nothing, the question goes on.
3. **Everything else gets an intent,** by a shortcut or cue of the project type
   or by the router model; see
   [Intent routing and fallback](#intent-routing-and-fallback). If the intent
   has a tool, the tool writes the answer, with the model calls and documents
   that it needs. Otherwise the answering model gives a direct answer, with
   searched passages, one document, reused evidence or none.

A message that asks to remember something and also asks a question goes on,
and its sentence is remembered with the turn. A message that an intent of the
project type recognizes by its wording goes straight to the third way, and so
does a call with `from_documents=True`, `reuse_evidence=True` or a
`retrieval_query`.

## One turn, in execution order

![A caller asks RAGSession, which reads the project, gets an intent, passages and optional earlier messages, has a model or a tool write the answer, checks the citations and saves one completed turn. Something to remember and questions about the chat skip these steps.](figures/answer-sequence.svg)

*Figure: A high-level view of a successful turn. The sequence below has more details, such as the router's summary of the answer.*

```text
ask(question, options)
   |
   +-- validate request, mark usage, start trace
   +-- resolve effective settings and eligible history
   +-- something to remember -> confirm it, if the message asks nothing else
   +-- question about the chat itself -> answer from the saved turns
   +-- resolve intent: shortcut, router model or configured default
   +-- settle the turn's seed; every sampled call of the turn uses it
   +-- select related turns, retrieval mode and search query
   +-- acquire ordinary evidence when required
   |     +-- search -> ranked chunks within the resolved source view
   |     +-- document -> eligible full document with budget
   |     +-- reuse -> verified current evidence from related turns
   |     `-- none -> no new evidence
   +-- retrieve conversation memory when permitted for a direct answer
   +-- choose exactly one answer producer
   |     +-- registered tool (owns its retrieval and generation) -> ToolResult
   |     `-- compose optional compact context for direct answers
   |         -> preflight actual template and output allowance
   |         -> ChatSession.reply() with accepted context, history and evidence
   +-- validate completion or retain an explicitly incomplete result
   +-- remove citations behind what the user has settled (direct answer)
   +-- add missing citations (direct answer with evidence)
   +-- normalize citations and check citation IDs
   +-- prepare optional router-generated summary; collect token usage
   +-- freeze core activity timeline; form ConversationTurn + representation
   +-- persist checkpoint; append committed turn
   +-- save what the message asks to remember
   `-- notify completed phase (observer)
```

The state machine uses `ANSWER_PHASE_*` identifiers (`routing`, `routed`,
`retrieving`, `evidence_ready`, `memory_retrieving`, `memory_ready`,
`generating`, `saving`, `completed`, and `processing`). Not every intent
performs every phase; tools may control additional progress and confirmation. See [GUI protocol](gui_protocol.md)
for event wire fields and the distinction between backend and frontend
operation states. One answer producer does not imply one model call:
routing, evidence checks, tool-owned generation and answer summarization
can have separate calls. A callback's failure **before** commitment can
abort the turn; a failure in the final completed notification is traced
but should not recast a committed answer as a failed generation.

### Core answer timelines

`RAGSession.ask()` is the single owner of answer activities. It converts
phase notifications into an ordered stream of activity starts, including intent and conversation-history decisions, retrieval results,
skipped retrieval, detailed tool messages, and generation transitions. It
reports each start through the optional `activity_callback` with an index,
phase, label, and monotonic start offset (`started_ms`). The GUI uses these
labels unchanged; it never derives, suppresses, or renames timeline entries.
The routed activity shows the intent identifier in parentheses after its
readable name, with `using <tool_name>` when the selected intent has a tool.
Repeated notifications for an activity already in progress update that
activity rather than creating artificial duplicate starts.

When conversation memory is enabled for the current answering intent, the
core adds `memory_retrieving` immediately before the index synchronization
and memory query. The following `memory_ready` phase reports both the number
of retrieved **messages** and the number of distinct originating **turns**,
including zero results. The retrieval activity has its own measured duration
in the saved timeline, separate from documentary source retrieval and model
generation. No memory activities appear when memory is disabled, denied by
the intent, or unavailable to a tool-owned answer.

When diagnostic tracing is enabled, those same activity starts appear as
`answer.activity` events, with the identical fields and order.
Tracing is optional: each committed `ConversationTurn.timeline` still stores
an `AnswerTimeline` with `elapsed_ms` and ordered `AnswerTimelineStep`
records (`phase`, `label`, `ms`). The record contains the same activities
reported live and traced, with each span measured by the core monotonic
clock. Durations are non-overlapping and add to the recorded total. This
recording requires neither GUI callbacks nor diagnostic tracing.

The duration measures `ask()` up to the conversation checkpoint. It includes
routing, history selection, retrieval, model or tool execution, and time
waiting for tool confirmation. The `saving` activity begins before the
checkpoint and is retained, but the disk write is excluded from timing.
The post-commit `completed` phase is a status notification, not an activity
in the already-committed turn. Model loading before `ask()` and GUI rendering
are outside the core timeline. The timeline needs no model call and no
checkpoint of its own; a trace gets one event for each activity, with
bounded refresh frequency.

For example, notebook code can inspect the committed timeline directly:

```python
answer = session.ask("How is the lexical index built?")
timeline = session.turns[-1].timeline
if timeline is not None:
    print(f"Answer processing: {timeline.elapsed_ms} ms")
    for step in timeline.steps:
        print(step.phase, step.label, step.ms)
```

The timeline is part of the turn in the authoritative checkpoint and follows
that turn when a conversation is branched. An interrupted or uncommitted
answer has no saved timeline. Turns without a timeline remain readable,
but have no recorded activity breakdown. The GUI reads timelines directly
from saved turns and does not maintain a separate timing file or attempt
to reconstruct missing activity data.

## Intent routing and fallback

`answering.route_question()` takes the question, project type and compact
representations of prior turns. If the active conversation has no eligible
turn (including when all earlier turns are small talk or excluded by
feedback), intents with `reuse` retrieval or a tool declaring
`follows_up=True` are unavailable. They are omitted from the router prompt
and cannot be selected through shortcuts, wording cues, repeated-question
choices, or a retry or fallback. This restriction does not depend on
whether other conversations in the project contain saved answers. Tools
with only `follows_up_when` remain available: for example, a line rewrite
can operate directly on a named document without a previous writing check.
An eligible configured shortcut pattern can match without an additional
LLM call. Otherwise a router model produces a
structured decision (`RouteDecision`) with intent, standalone/follow-up
judgment and related prior-turn identifiers. Parsed IDs are checked against
available history and additional reference or distinctive-term heuristics;
not every related ID proposed by the model is automatically accepted.
An invalid or missing intent falls back to the project's default intent
when eligible, rather than interpreting an arbitrary tool name. If the
default is unavailable, a suitable allowed ordinary intent is used; if no
valid choice or safe fallback exists, routing fails explicitly.

Intent validation is independent of history-field validation, also when the
router is asked a second time. For example, a router response with
`"related_turns": "1,2"` is normalized to `[1, 2]` without replacing its
valid intent. A string is recoverable only when its entire content consists
of unsigned decimal integers separated by commas (a single integer string
is also accepted). Other non-list values are discarded, not interpreted as
references. Missing or invalid standalone flags retain the position-based
default; explicit valid related IDs still imply a nonstandalone question.
The same integer bounds, deduplication, recency limits, relevance checks and
excluded-turn checks apply to normalized IDs as to JSON arrays. Field repairs
are recorded in the `fallback` field of the trace together with any
subsequent wording-based intent replacement. The raw reply remains available
in content-inclusive traces. Repairs require no additional model calls and
do not bypass the configured intent's prerequisites or required wording.
The eligibility check does not require earlier source evidence: individual
follow-up tools still validate whether the earlier result is usable.

A question with the same normalized wording as an earlier question is
recognized as a repeat; only case, Unicode compatibility, whitespace and
punctuation are ignored. Word order, negation, inflection, names and numbers
remain significant. Questions that depend on earlier referents can repeat
only the immediately preceding turn. Disliked turns are excluded.

A repeated question is still routed by the model. If it immediately follows
the original and a choice callback is available, the user selects **Same
way again** (reuse the previous saved route) or **Try another way** (request
an alternative intent and preserve its new history decision). The second
choice excludes the previous intent and reuse-only intents. Invalid model
replies use a suitable allowed fallback, never the excluded default; without
any suitable alternative, routing fails explicitly. Only the second choice
adds guidance to take a different approach and suppresses automatic addition
of previous-turn evidence. The repeated-question dialog has no Cancel button;
the normal Stop control remains available. Without a callback, the router
selects the route normally. `RouteDecision.repeated_turn` is traced.

Registered project types declare their supported intents, which can include
ordinary answering, named-document reading, source inventory, mention
finding/classification, report generation, related-turn reuse and small
talk. Intent JSON selects retrieval and history behavior, a system
instruction, optional answer guidance, a request-local thinking policy,
and possibly a registered tool.
`project_type._parse_intent()` defaults to `search` for ordinary intents,
`none` for tools if no mode is specified, `hybrid` strategy and `relevant`
history. Always inspect the validated `Intent` record rather than relying
on optional fields being present verbatim in a JSON file.

For source-first ordinary answers, the selected intent also owns
source/passage quotas, hard estimated evidence-token limits and a bounded
versus exhaustive source-coverage policy. Context expansion and related
turns compete for the same final evidence budget. An explicit request for
all sources triggers exhaustive source-coverage reporting; when a source
cannot be represented, a deterministic notice is appended **after** the
model reply. This reports source representation, not full-document review.
When the selected source-first intent opts into `grouped`, the source quota
counts logical anchors, original anchor passages receive priority, and
shared physical evidence is charged only once. The answer prompt lists
selected logical groups with their original physical citation numbers.
Coverage distinguishes evidence-bearing groups from represented anchors;
a supplement-only match cannot satisfy a request for a read manuscript. The
notice then says how many of the documents were read, and whether linked files
were left out.
Lookup-only members do not provide scientific supporting evidence.
Details and example per-intent JSON are in
[Retrieval pipeline](retrieval_pipeline.md#per-intent-source-first-configuration).
Tool-backed intents keep their separately validated tool settings.

`use_router=False` bypasses classification and uses the project's default
intent. A GUI effort selection or router-model choice is not itself an
intent. Router calls have their own token limits and can increase answer
latency; see [Package defaults](package_defaults.md).

## History and follow-up semantics

Saved turns include original question, answer, evidence, timestamp and
parameters. `turn_representation()` constructs a compact summary used when
routing later questions: the question, cited sources and a one-sentence
answer summary. For eligible routed answers, `summarize_answer()` can ask
the router model for that sentence once, before the turn is saved. When a
generated summary is available, the representation records the model
under `summary_model`. The summary is bounded to 200 characters for the
router. A longer generated sentence is also saved as a whole, as
`full_summary`, for [outlines](#outline-of-a-conversation); the
`conversation.turn.representation` diagnostic trace operation retains it for
the GUI. Neither changes router inputs.
The answer's first sentence is kept for one-sentence answers, small talk,
incomplete answers, unrouted turns, and when the summary call fails. Saved
routing summaries are reused, never regenerated. `refers_back()` identifies
follow-up phrasing;
`search_text()` incorporates earlier user wording according to the verified
decision. `select_history()` applies the intent's policy:

- `none`: do not send previous turns to the answering prompt.
- `recent`: send a recent bounded window.
- `relevant`: choose validated related turns where available.

After the router call, two kinds of wording rules from the project type
can change its intent; the router's related turns and standalone
judgement are kept. An intent's `cues` are patterns searched in the
question: the first eligible intent, in the project type's order, whose cue
matches replaces the router's choice ("give me an overview of the Smith
paper" is `paper_overview`, "how does X differ from Y" is
`compare_sources`). Without a cue, the wording can rule out the router's
choice: an intent with `requires` patterns needs one of them to match (a
reference check needs words such as "references" or "cite"), and a tool
that works on an earlier answer (`follows_up`, such as `show_source` or
`filter_results`) is not used when the question names a file and says
nothing of earlier answers ("In Figure 1G of smith20.pdf, what does 79.7
represent?"), since such a question is new and the tool would only report
that it found no earlier answer. A question sent to such a tool always
relates to an earlier turn (the last one that is not small talk, when the
router names none); a tool with `follows_up_when` (`writing_check`, for
"rephrase line 75") does so only for the questions it accepts, and is not
ruled out for naming a file. When a router reply selects an unavailable
or ruled-out intent, the router is asked once more with those intents
left out of the list. If that call fails, names an unknown intent or still
names an excluded intent, an allowed ordinary fallback is used, preferring
the default. An allowed retry intent is not rejected merely because its
history fields needed repair. The initial history judgement remains in use
for wording-based rerouting; choosing "Try another way" instead uses the
alternative route's checked history.

Finally, an intent with `needs_text` patterns works on a text of the user. If a
matching request has none, neither in the message nor in the conversation, the
default intent takes its place without another model call: "Suggest three titles
for the paper." in an empty chat is `grounded_writing`, which reads the
documents, and not `writing`, which would have to invent a paper. See
[Intents that work on a text](PROJECT_TYPE_SCHEMA.md#intents-that-work-on-a-text).

Before routing, tools with a `routing` callback add cues and descriptions
built from the project's own files (`with_project_routing`):
`templated_report` is cued by the names of the report templates in the
project's `templates/`, so a template added there is routed to without
editing the project type.

A turn that was [replaced by a regenerated answer](#regenerating-the-last-answer)
is always left out, in the same places as a rejected one.

Disliked-answer exclusion is controlled by the saved project setting
`history.exclude_disliked_answers` and is enabled by default for every
project type, independently of long-term memory indexing. At the start of
an answer, the core reads project-local feedback for the saved turn UUIDs.
A rejected assistant answer excludes the **complete question/answer pair**
from automatic model context, while leaving the original saved turn intact.
The router never receives the rejected turn's question, summary or sources.
Related-turn numbers are not renumbered; references to rejected turns are
dropped, recent history selects the last eligible turns, and deterministic
fallback skips rejected last turns.

The same eligibility set controls follow-up search wording, source-evidence
reuse and merging, tool `EarlierTurn` records, transitive related-turn links,
and model/tool language context. Reopening a conversation or switching chat
models rebuilds safe history as necessary. Invalid feedback causes an error,
not permissive fallback. Disabling the project policy or resetting Dislike
restores ordinary context behavior; the stored conversation is unchanged.
The feedback store adds only local file reads and no model calls. Details
are in [Conversation memory](conversation_memory.md).

The prompt history contains selected prior **questions and answers**, not
full prior evidence payloads. Related-turn evidence may be carried forward
separately when an intent permits it. This distinction affects privacy,
context size and the interpretation of follow-up answers. The router's
summary is derived from saved turns; it is distinct from the separate,
project-local long-term conversation-memory index.

For an enabled memory policy and an intent allowing `memory.read`, the core
synchronizes eligible saved messages and performs independent memory
retrieval before direct model generation. The previous conversation text
appears under a dedicated `CONVERSATION MEMORY` heading, never within
numbered source `Evidence`. A system-level provenance rule distinguishes
historical assistant assertions from current documentary evidence. Search hits have separate relevance, preference weights and an independent token
budget. Completed turns retain only navigational identities in
`parameters.memory_references`, not copies of remembered text or summaries.
The GUI requests the current question or answer summary from the origin
conversation trace when the memory note is expanded. Model-facing memory
headers use local message and turn labels, never regenerated UUIDs or
execution timestamps. The trace operation
retains the complete router-generated answer summary independently of the
bounded, saved routing representation. Neither memory notes nor generated
summaries are independent source `Evidence`.
Without memory hits, the prompt says nothing about the memory. For explicit conversation-history
questions (such as *"Did we discuss optical tweezers?"*) that the saved turns do
not [answer themselves](#questions-about-the-chat), the core selects a
non-tool, memory-reading default intent when the routed intent cannot read
memory, and skips documentary retrieval. It checks eligible indexed saved
messages lexically, including recent turns that already appear in chat
context, without another model call. A matching question establishes that
the topic was raised, not that its answer was accepted. When there is no
match the model is instructed to report uncertainty, not to claim the topic
was never discussed. Historical lookup remains subject to project and intent
memory policies. Eligible question/answer pairs stay adjacent within the
memory hit and text budgets, so matching questions cannot fill the result
list while crowding out all corresponding saved replies. Tool-owned answer
generation does not receive blended
memory or source passages. See [Conversation memory](conversation_memory.md).

## Compact context (direct answering)

An optional `EARLIER CHAT CONTEXT` section supplements, but never replaces,
the full recent/relevant history. It is assembled only from already
committed turns in the active conversation branch. The goal is to preserve
continuity when an older decision is outside the actual restored history,
even if the current question is self-contained. No model writes an excerpt,
and nothing is searched, embedded or saved for it.

- An excerpt is the bounded question and answer representation that is saved
  with a turn, with the router's summary of the answer if there is one. If it
  is unusable, it is derived from the turn again. It has no assistant thinking
  and no historical citation markers.
- Only complete question/answer pairs are eligible, and only those that may be
  used as history: no small talk, and no disliked answer if the project
  excludes them. `none` disables the channel; `recent` stays in the
  configured recent window; `relevant` may consider older committed turns.
- Turns that are restored as full history are left out, by their position, and
  those that are supplied as exact conversation-memory hits, by their UUID.
  The memory search does not depend on the excerpts.
- The newest complete pairs that fit are preferred, and then rendered in
  chronological order with their original one-based turn positions. The
  estimate includes framing, provenance and other incremental composition
  overhead. Compact excerpts remain explicitly labeled historical data, not
  project-owned behavioral instructions, citable evidence or verified facts.
- There are no excerpts for exact/output-only revisions, for a question about
  earlier messages that the conversation memory looks up, for tool-owned
  answers, routing, query reformulation, or summaries. With the
  conversation memory off, such a question gets the excerpts like any other,
  because nothing else tells the model what was said. If the optional section
  is present, the current request is placed last, after final conditional
  guidance.

Global History settings enable compact context by default with a 512-token
ceiling (0–4096). Before admitting a section, the core compares the
prompts with and without it, using the loaded tokenizer's actual chat template
and effective thinking settings. The added input must fit the ceiling and
leave room for the whole answer length. When context metadata or
tokenization is unavailable, or there is no such room, the entire optional
section is omitted. Evidence, exact history, model settings and output limits
are never reduced for it. **With the answer length Auto there are no
excerpts,** because Auto reserves all remaining context for the answer. They
need a numeric answer length. The comparison is CPU-side tokenization, not
inference.

See [Configuration](configuration.md#project-behavior-overrides) for
headless controls and [Trace recording](trace_recording.md#compact-context)
for actual selection and token accounting.

## Retrieval options and evidence

`ask()` supports per-turn `retrieval_count`, `retrieval_query`,
`reuse_evidence`, answer guidance and generation settings. The original
question remains the question to answer even when search text differs.
`RAGSession` then chooses among `search`, `document`, `reuse` and `none`.
The retrieved evidence supplies exact text and source coordinates, with
citation numbers referenced by the answer. A named-document operation may
use a restricted [source view](retrieval_pipeline.md#source-views-and-operation-snapshots)
or a full-document token budget; its semantics cannot be emulated reliably
by global top-k alone. The session resolves one immutable operation from the
accepted manifest and loaded index. Ordinary intent relation policies govern
which one-hop evidence and lookup members may participate. Every search
channel, card score and context-expansion step uses that membership.
The shared documentary resolver uses the original question, not rewritten
retrieval text. Explicit comparison operands restrict the view, unless the
question compares them with anything else in the project. Ambiguous,
unresolved or unavailable operands require clarification before ranking,
evidence reuse or answer generation; an empty restriction does not become
project-wide. Clear documentary requests need no additional router call.
For a follow-up that names no document, the router's SAME keeps the
earlier document, ALL or DIFFERENT searches the project, and an unclear
reply asks for clarification.
The optional turn-level `source_resolution` record identifies requested
operands independently of retrieved passages. Follow-ups resolve against
linked earlier turns where available, and revalidate the resulting paths
against current selection and eligibility. Historical identities do not grant
permission to read. Output-only revisions can use the earlier answer
without treating an output name as an input document.
Complete-document selection reads one eligible original target/candidate. The `reuse` path and
`include_related_evidence` retain only current eligible passages whose
saved source identity, indexed text/coordinates and on-disk content agree.
Ordinary turns save their evidence-source hashes for this purpose;
unverified citations remain historical records, not current support.
No-retrieval conversation and historical memory operations are distinct
from current source-evidence reuse.

For ordinary **hybrid** `search` intents, routed answers make at most
one evidence-sufficiency check per search round (one by default) using the
selected answering model, greedy decoding and thinking off. The check
receives the complete selected evidence only when its prompt fits within
`RAG.MAX_EVIDENCE_CHECK_CHARACTERS`; otherwise it is skipped without
truncating passages. A clear "no" requests one further page of
`retrieval_count` results, bounded by `RAG.MAX_EXPANDED_RESULTS`, and
records `extra_searches`. All rounds reuse the same query embedding for
this turn; the model never rewrites the query. Set `RAG.EXTRA_SEARCHES=0`
to disable checks. Unclear or failed checks retain current evidence.

**Source-first** retrieval already selects evidence within its configured
source and token budget. Asking for more results without changing that
budget cannot expand the evidence, so the model check and retry are
skipped for source-first. Tool-owned searches retain independent limits;
`find_fact` defaults to one additional ranked page and reports a
worst-case quick-plan estimate before the user confirms. Its check also
skips prompts beyond its configured character limit. Evidence remains a
selection from the documents, not the entire corpus; the answer must not
claim a missing detail is absent from the underlying documents.

The evidence budget is not a guaranteed universal hard cap for every
prompt. Retrieved chunks, related evidence, full-document selection, chat
history and tool notes have different limits. See
[Retrieval pipeline](retrieval_pipeline.md) for how each channel and
`DocumentSelection` works.

## Answer production: model versus tool

For a normal answer, KíLín rebuilds `ChatSession` history from the selected
turns and project/intent system prompts, constructs an evidence prompt and
calls `ChatSession.reply()`. Generation settings permit validated
`thinking`, `temperature` and `max_new_tokens`; `ask(..., seed=...)` sets the
[seed of the turn](model_management.md#seeds-of-projects-and-turns). The
implementation restores
chat history if a pre-commit failure would otherwise leave uncommitted
messages in memory. A model's `finish_reason = length` is checked by the completion contract
below; truncated text is not accepted as a successful final answer.

The core also records `model_summary` in completed-turn parameters,
using the active chat model ID and the recorded thinking, temperature and
configured maximum output tokens. Automatic budgeting is displayed as
`max tokens: Auto`; the saved `max_new_tokens` remains null so reopening
restores automatic budgeting, not a fixed per-call limit. For direct
answers it reports the resolved per-intent thinking request when present,
and `thinking_observed` separately when the model returned nonempty
recognized thinking content (true) or did not (false). Tool answers do not
claim a single observed mode. The GUI renders the saved description when
present; otherwise it uses the saved individual settings.

When the question is about several documents (a number of them, "review
the five articles", or all of them, "all the papers") and the evidence
comes from at least two, the evidence prompt names those documents and
asks the model to cover each in turn under its own heading, saying plainly
when one is not relevant or the evidence does not cover it.

An intent can override thinking for this direct model answer only. A
missing or null policy inherits the session setting; an explicit boolean
is passed to `ChatSession.reply(thinking=...)` without reconfiguring the
session. The configured `thinking` remains resumable state, while
`thinking_effective` records the requested value for this answer. Tool
intents cannot declare explicit overrides. See
[Per-intent thinking policy](configuration.md#per-intent-thinking-policy).

Tool internal judgments and streamed final writing are separate adapters.
Their thinking, output-limit, parser/display and history-restoration contract
is owned by [tool generation settings](tool_packages.md#generation-settings-for-tools).
The completion checks below apply after those settings have been resolved.

For a tool intent, `tools/_registry.run_tool()` invokes the registered
distribution or trusted user package with a `ToolRequest` and a `ToolContext`. It returns `ToolResult`
containing `answer`, numbered evidence, summary metadata and the `streamed`
flag. `streamed=True` means the tool already sent output through the
provided writer and it must not be emitted again. The context can supply
controlled model calls, ranking, notes, output-file access and confirmation.
The context is a bounded service interface, not a sandbox for trusted
Python plugin execution.

Some tools plan potentially large operations and ask the GUI for a
`continue`, `quick` or `cancel` choice via `ToolPlan`. The engine may accept
a `plan_choice` command **during** an active answer. A headless call with no
confirmation callback follows the tool's specified default execution path.
See [Extension interfaces](extension_interfaces.md) and
[Tool packages](tool_packages.md).

`generate_paper_summary` may request PDF output through an **optional**
`pdf_writer` supplied by the GUI. The core tool cannot presume PySide6 or
Qt is installed. Any PDF page-count and metadata validation should be
performed by the writer/tool according to their own documented contracts.

## Model-output completion and bounded recovery

The core checks completion separately from whether a model emitted text.
Direct answers and tool model services reject `finish_reason=length`, unclosed
`<think>` blocks, and replies with no final content. `IncompleteModelResponse`
carries a reason, finish reason and raw text; only safe status metadata is
copied to item results and completion status. Rejected thinking can be saved
separately for inspection, as described below. Model traces retain generated
content according to the configured trace policy.

`side_reply(require_complete=True)` supplies isolated messages and per-call
settings without mutating the conversation or its configured preferences.
Tools never receive truncated text as parser input.

### Effective behavioral instructions

After final intent selection, the coordinator captures the resolved project
and intent system prompts in a small immutable `InstructionContext`.
Both ordinary answering and the tool calls that write text for the user use
its composition. Tools opt in explicitly with `context.instruct(system)`;
calls that read, check, select or classify keep their own system prompts (see
[which calls to compose](tool_packages.md#behavioral-instructions-for-tools)).
Project-wide behavioral constraints and intent-specific specialization are
additive. Technical local output requirements and answer guidance remain
separate. The optional `conditional_prompts` map adds named instructions
after the project and intent text, before any local task instructions.
Intent values override project values by name. See the
[project-type schema](PROJECT_TYPE_SCHEMA.md#conditional-instructions).

Project system prompts define enduring roles and epistemic boundaries;
intent system prompts specialize the task. Evidence-dependent citation
and attribution guidance belongs in the named conditions. Answer guidance
primarily controls presentation; it is resolved once, with intent guidance
taking precedence over an explicit caller value, then the project default.
An empty explicit value suppresses fallback at that level.

For a direct reply, the core counts distinct physical sources in the
final citable evidence tuple, after filtering, budgeting, authorization
and renumbering. Conversation memory, previous answers and stale
citation IDs do not count as evidence. Zero sources activates
`evidence_unavailable`; one or more activates `evidence_available`;
more than one also activates `multiple_sources`. Search, document
reading and evidence reuse work from indexed material, so
`incomplete_coverage` conservatively applies to these operations,
even when indexed coverage is exhaustive. Source-free direct answers
do not assert incomplete documentary coverage.

When actual earlier user/assistant messages are restored or compact
excerpts are accepted for a direct reply, a separate system instruction
says to use those channels for continuity but
not treat earlier assistant statements as verified facts, documentary
evidence or established hypotheses. Its current-evidence-only citation
sentence is appended only when numbered documentary evidence is present.
When neither full history nor compact excerpts are supplied, this
instruction is absent. Evidence of earlier turns reaches an answer only as
[verified and renumbered evidence](#retrieval-options-and-evidence). The
[conversation memory](conversation_memory.md) has rules of its own.

The final synthesis in batch review, fact finding and paper overview
also supplies actual citable-source counts and conservative coverage
facts. Analytical structured notes and operational calls do not
automatically receive conditional prose. Citation mapping, source
authorization and validation apply to all of them.

The evidence prompt of a direct answer has a packaged sentence on where
citations go, and one on what a search does not cover. A project type that
configures `evidence_available` or `incomplete_coverage` has a wording of its
own, so the packaged sentence is left out, also if the condition is set to
`false`. A separate `conditional_answer_guidance` map in project
and intent definitions supplies optional project-owned text near the
final direct answering request. It uses the same evidence facts and name
order as the system conditions, with independent per-name inheritance.
Only text or false is permitted; absent settings add nothing. The final
prompts of tools do not get this text.

The brainstorming project types use neutral global answer guidance and
intent-specific guidance for generating ideas, refining a selected idea,
checking evidence, and exploring research context. This prevents a default
request for divergent alternatives from leaking into follow-up evaluation.
What a project itself sets counts more than both.

The composed system prompt, with its conditional text and the history
instruction, counts as input like every other message, so the answer length
Auto takes it into account. An explicit answer length is not reduced to the
remaining context.

The exact composed messages and token counts are in the trace of the
model call. For tool integration and prompt-budget boundaries, see
[Behavioral instructions for tools](tool_packages.md#behavioral-instructions-for-tools).

### One recovery attempt for internal thinking

The shared `context.ask_model` adapter retries exactly once when the effective
mode was thinking, the finish reason is `length`, and a visible thinking block
remains unclosed. The retry uses the **original system prompt, request and
user-selected allowance**, with thinking disabled. Temperature and model are
unchanged. In particular, a small nonthinking metadata cap is not reinstated
for this recovery attempt. The next logical call uses its configured policy.

A nonthinking failure, a truncated final answer after closed thinking, an
invalid parsed result, or an unrelated backend error does not trigger this
retry. Failure after the retry propagates normally. Direct answers, routers,
and final streaming `context.write` calls are not automatically retried,
and neither is a reply that was stopped because it
[repeats itself](#repetition-terminated-generation).

Both attempts contribute their actual input/output usage. The model
trace records each attempt; `tool.generation.retry` records why recovery was
attempted. `internal_generation.calls` records attempt numbers, thinking,
requested caps and completion status. Failed text remains diagnostic only,
never evidence, parser input, or successful thinking displayed in the answer.
When a rejected reply contains thinking, the coordinator preserves that
thinking separately in the saved turn's optional `incomplete_thinking`
parameter. The GUI exposes it in a collapsed **Thinking from incomplete
generation** section, including after reopening the conversation. This
applies to direct replies and tool model calls, including failed attempts
followed by a successful retry. Thinking is retained whether generation
ends at the output limit or stops with an unclosed thinking block. Rejected
final answer text, whether from a direct reply or `context.write`, is
retained in a separate optional `incomplete_answer` parameter and displayed
in a collapsed **Partial answer from incomplete generation** section.
Both sections can appear together if thinking finished but the answer was
truncated. Partial answer text is shown literally, without interpreting
unverified citations or incomplete Markdown. Internal parser output remains
in the trace rather than being presented as a draft answer. The answer
remains the validated result or an explicit failure notice; neither
history, citations, answer copying nor memory consumes the rejected text.
A manual Stop discards the turn, which is not saved yet.
Planning estimates and tool `model_calls` fields describe logical requests;
recovery can add one actual inference to each eligible request.

### Reading a document part again in halves

Reading notes grow with the text they cover, so a dense part can reach the
output limit where its halves do not. The shared reading notes
(`take_notes`, used by `batch_review`, `find_fact` and
`generate_paper_summary`) therefore read a part of at least two passages
again as two halves when its reply ends at the limit. A half that reaches the
limit is halved once more, so a part adds at most six calls. They are new
requests on fewer passages, with the same citation numbers, and not a repeat
of the request that failed. The truncated reply is neither parsed nor reused.

A part counts as read only when all its pieces are. If one fails, the whole
part is incomplete, as described below, and the notes of its other pieces are
discarded. Unparseable notes, unfinished thinking, a repetition stop or a
backend error are not read again. These calls come on top of the plan's
reading parts and time estimate, and outside `max_model_calls`, which limits
the planned parts. `tool.part.halved` records each halving, and the
`tool.part.notes` event of such a part gives its number of `pieces`.

### PDF pages cited in reading notes

The shared reading notes show a PDF passage with its number and its page, for
example `[2] Source: scan.pdf | Page 3 | Lines 1-3`. A model can cite the page,
`[3]`, instead of the passage, `[2]`. Such a note would be rejected, or credited
to whatever passage has the number 3. Cited pages are therefore replaced by the
passages on them before the notes are checked:

- `[Page 3]` always means the page.
- A plain number can be a passage of the part, one of its pages, or both. The
  whole reply decides: its numbers are pages if at least one can only be a page,
  and at most as many can only be passages. A stray number in a reply that cites
  passages, such as a reference of the document, is not taken for a page.
- A page stands for all passages of the part that are on it. Passages overlap, so
  a term often selects two of the same page, with the same sentence in both.

Other numbers stay as they are, and a note whose number is no passage of the part
is still rejected. `tool.part.notes` gives the number of changed citations as
`page_citations`; its `raw` reply stays as the model wrote it.

If all numbers of a reply can be both, they count as passages. In a part with
passages 2 and 3 on pages 3 and 4, `[3]` alone is passage 3.

### Notes that cite the passage next to the right one

A model that reads many passages often cites the one before the right one. In
the recorded readings of several passages, every fifth note does so, and in those
of a long PDF four of ten. The number of a note is therefore corrected by
comparing its words, as for [missing citations](#missing-citations):

- The cited passage lacks the note if it does not contain at least half of its
  distinctive words and all of its numbers. Otherwise nothing changes.
- The note then gets another passage of the same part that does contain them,
  and at least a quarter more of the words than the cited one. Among equally good
  passages, the nearest one is chosen.

Notes that cite several passages, and notes that match no passage, stay as they
are. `tool.part.notes` gives the number of corrected notes as `moved_citations`,
only if there are any; its `raw` reply stays as the model wrote it.

The comparison sees words, not meaning. If a note rewrites its passage in other
words and another passage about the same thing uses the words of the note, the
number can move although it was right. Of 81 corrections checked by hand, this
happened once.

### Independent work and partial results

Tool loops catch typed incomplete-result failures at independent item
boundaries: document-reading parts, sentence/filter/classification batches,
report sections and reference judgments. They retain checked successful items
and continue. Invalid selector output is an unassessed batch, not zero
matches; only `NONE` establishes an empty selection. Failed note parts are
omitted rather than represented as `NOTHING`. Failed claims are `failed` and
unrated, never `not supported` or assigned invented quotations.

Tool answers include an **Incomplete items** notice and safe item-specific
metadata in `incomplete_items`. Summaries and `parameters.completion` use
`status="partial"` when useful independent work survives, otherwise
`status="incomplete"`. Reading counts exclude failed parts, and synthesis
prompts explicitly warn against interpreting missing notes as absent evidence.
A necessary input with no usable notes stops dependent synthesis. Optional
`show_source` explanations can fail without hiding the verbatim passages.

History omits wholly incomplete turns and thinking-only answers as
user/assistant pairs. Partial answers retain their completed content and
warning. Original turn numbers and diagnostic records remain intact.

Reports with independent completed sections may be saved as explicitly
labelled `*_summary_partial.md` files with placeholders for unfinished
sections. Failed placeholders are never fed into later writing prompts.
Surviving sections are checked after document-wide trimming. Partial drafts
have `valid=false`, receive no PDF, and do not replace complete reports.
When no usable notes or sections survive, no report is published. An
otherwise complete single-document report with complete reading coverage
may be saved after explicit user approval as `*_summary_with_warnings.md`,
with a PDF if the writer is available. Approvable warnings are template
length violations and explicitly marked unavailable reference sections,
provided at least one notes-based section survives when references are
unavailable. The omission is not a completed section, a bibliographic
entry or evidence of absence. Both the paper-summary and reference-check
tools use the shared deterministic bibliography extractor. Printed headings
take precedence within their own list; unheaded numbered lists require
independent bibliographic evidence and reliable bounds. Citation analysis
uses the corresponding indexed body, not the bibliography itself. See
the [reference-check documentation](../kilin/tools/reference_check/README.md)
for numbering, PDF provenance and ambiguity handling. The report itself
records the warnings and
its summary retains `status="partial"`, `valid=false` and
`validation_override=true`. Without approval or with structural or model
completion failures, invalid citations or incomplete reading, this separate
approval path cannot publish the report.

Schema repair is separate from completion recovery; a completion-failed
classification batch is not sent through schema repair. Backend and
programming errors propagate rather than triggering a general retry.
Completion validation and partial recovery do not prove factual correctness,
citation support, correct routing or exhaustive retrieval. An assistant
prompt ending in `<think>` also establishes an open thinking
block when the output has no delimiters, even if the backend reports `stop`
or the requested thinking setting is off. If neither the output nor the
rendered prompt identifies thinking, the coordinator cannot infer it from
untagged text alone. The internal thinking recovery remains restricted to
thinking calls terminated by the output limit.

## Citation checks and answer truthfulness

![After a reply, five steps follow each other: completeness, numbers instead of words, statements that the user has settled, missing citations, and numbers without a passage. The answer is then saved with its passages and the notes of these steps.](figures/citation-checks.svg)

*Figure: What happens to the citations of an answer before it is saved.*

1. A reply that is cut off, still thinking or repeating itself is replaced by a
   notice, and the turn keeps no evidence; see
   [Model-output completion](#model-output-completion-and-bounded-recovery).
2. Citations written as words become numbers.
3. In a direct answer, a citation behind something that the user has settled is
   removed if its passage does not say it; see
   [In later answers](#in-later-answers).
4. A direct answer that cites none of its passages gets the numbers of those
   whose words it repeats; see [Missing citations](#missing-citations).
5. Numbers without a passage are noted. The answer stays as it is.

Prose citations such as `[source 3]` or `[Citation 3]` are normalized to `[3]`
in streamed and saved answers without rewriting inline or fenced Markdown code
examples.
After output normalization, `_invalid_citations()` checks whether cited
numeric identifiers correspond to supplied evidence. Invalid references are
recorded in turn parameters. Bare prose placeholders such as `[source]`,
`[sources]` and `[src]` are counted separately in
`unresolved_citation_placeholders` when present. The placeholder check
excludes ordinary Markdown code and links, including escaped brackets.
These are **diagnostics**, not semantic verification of scientific claims;
neither triggers another generation or auto-correction of the text.
An answer may contain unsupported claims even if all citation IDs resolve.
Only an answer without any citation [gets some](#missing-citations).

Historical assistant messages, including retrieved memories and router
summaries, enter model context without turn-local prose citation labels.
No neutral citation placeholder is inserted. Literal code and common
Markdown links remain intact, and user questions, saved answers and their
evidence are not edited. Only verified evidence reused in the current
answer receives current citation numbers. Plain bracketed numbers in prose
are interpreted as citation syntax; use code spans or escaped brackets
for literal numeric expressions.

To prevent the most common invalid citation, the evidence prompt names the
valid evidence numbers and says that bracketed numbers inside the evidence
text are the documents' own references: passages of scientific papers
carry their reference markers ("... memory capacity [23]"), which the
model otherwise copies as citations.

This evidence prompt is the only instruction that asks for citation
numbers. An answer without evidence, such as small talk or a search that
found nothing, receives the question as written and is asked for none.
The bundled project types therefore do not ask for citations in their
own instructions and guidance, which every answer receives: small models
follow them and cite sources that do not exist. Numbers a model writes
anyway are recorded as `invalid_citations`.

The GUI's citation previews are derived from saved exact evidence and source
coordinates. They must not silently substitute a different file or invent
supporting text if the source has changed since indexing.

For PDFs, evidence stores the one-based physical page supplied by the index,
when known. This is the page position in the file, not a printed page label
or the citation number. The same saved location is rendered in the answer
prompt, accounted for in evidence budgeting, and delivered to the GUI.
If a direct answer has evidence from known pages and its question asks for
pages ("citing each physical page", "on which page"), the prompt also asks to
name them in the text (`_page_instruction`). It does so after the earlier
turns, because the model tends to continue in the style of answers without
pages.
Notebook cell identifiers are likewise rendered with cell-local line ranges.
Evidence also retains the original source-unit `kind` and `section` when
known. The same core location formatter supplies answer headers, evidence
budgeting, and GUI labels. It preserves headings, JSON keys, bibliography
entry types and code symbols without treating them as page numbers. Word
and document-mode HTML use extracted-text lines; code-mode HTML uses source
lines. Writing-check evidence records raw or continuous extracted text,
not page-local coordinates inferred from a paragraph. The original passage
text is unchanged. For a known PDF page, a preview
checks the cited lines on that page instead of searching other pages. It
shows the saved passage and an explanatory note if verification fails.

Saved evidence can lack its page, kind or section. It stays readable, and
the checkpoint as it is. Reuse requires a unique exact
indexed passage, including all recorded provenance fields, with verified
source identity. Missing metadata is never reconstructed; optional fields
may be absent when they are also absent from the indexed passage.
Page-local PDF evidence without a recorded physical page shows only the
saved passage, without extracting the current file or inferring a page.
Continuous extracted-text PDF evidence retains its file-wide coordinates.
HTML evidence with an unknown reading mode shows only the saved passage: the
present project profile does not tell how the file was read. When the
mode is known, the preview uses that mode and verifies the recorded lines.
Source explanations spanning structural boundaries cite their contributing
original passages rather than assigning the window a single arbitrary
section. Project-summary citations still identify physical documents with
representative passages; a representative page or heading is not proof of
every statement about that document.

### Missing citations

A complete direct answer that was given evidence and cites none of it is
compared with that evidence by `kilin/_citation_matching.py`. No model is
asked, and nothing but citations is added.

Every sentence and list item is a statement. A passage is cited behind it if
the passage

- contains at least half of the statement's distinctive words and numbers
  (`CITATION_MIN_MATCH`, see
  [packaged defaults](package_defaults.md#rag--evidence-retention-indexing-and-progress-reporting)),
  where words that few passages contain count more;
- contains all of its numbers; and
- matches clearly better than any passage of another file. "No statistical
  tests were reported" can belong to each of three studies, so it stays
  without a citation.

A statement that names one of the files is compared with that file only.
Sentences that follow each other and repeat the same passage share one
citation, after the last of them. Headings, tables, code and questions are
left alone. So is a statement that has as many words in common with something that
[the user has settled](#in-later-answers) as with any passage.

The turn parameter `added_citations` holds how many citations were added; `0`
means that no statement matched. It is absent if the answer was not compared:
it already had a citation, had no evidence, was incomplete or came from a
tool, or the project type sets `evidence_available` to `false`. Where the
instructions ask for "Evidence notes", as `grounded_writing` does, citations
are added in that section only, and an answer without it is left alone.

Some answers end with the numbers of all their passages, one below the other. This
does not tell what comes from where. If there are five passages or more, such a list
is removed, and the answer is compared like one without citations. A list of only some
passages stays.

A match shows where the words of a statement come from, not that it is right:
a statement that turns a finding around still repeats its words. Paraphrases
and answers in another language than their evidence stay uncited. Citations are
added after the answer has been streamed, so a client must show the returned
or saved answer at the end.

### Citations written as words

Reading notes give the location of a passage as `(source coordinates: citation
10: notes.md | Section: Methods | Lines 4-8)`. A model can copy this, or only
its words, instead of writing `[10]`. The answer would then have no link to its
evidence, and an answer of `find_fact` would show no evidence at all, because
that tool returns the passages that its answer cites. `find_fact` and
`batch_review` therefore put brackets around the number after the word
"citation": `Citation: 10` becomes `Citation: [10]`. All words stay.

This is done only if

- the answer has no number in brackets. If it has one, "citation 12" can be a
  reference of the paper; and
- the model was given a passage with that number.

Other words are not read: "passage 5" can be the age of a cell culture, and
"source 2" a lamp. The tool summary gives the number of changed places as
`linked_citations`, only if there are any. As with missing citations, the
answer changes after it has been streamed.

## Persistence and exactly one committed turn

`_save_conversation()` writes resumable state using the active trace sink or
a dedicated atomic file writer when tracing is disabled. A successfully
committed turn is appended once to the session; an exception that aborts
before commitment must not be misreported as a saved turn. Enabled traces and saved conversation
state share the `conversation_*.json` representation; tracing-disabled
sessions still write their checkpoints and own the conversation lock.

An explicitly incomplete result is different from an aborted operation.
`ask()` converts an unrecoverable `IncompleteModelResponse` into a visible
incomplete-answer notice with safe `parameters.completion` metadata; that
notice can be checkpointed. A tool can similarly publish a labelled partial
result from independent successful items. Neither case makes truncated text
a reliable answer. Cancellation and unrelated propagated exceptions do not
follow this incomplete-result path. The completion section above defines
what later history may reuse.

`ConversationStore` manages multiple named conversations (create, select,
rename, touch, archive). `RAGSession.switch_conversation()` loads a different
conversation without reloading models or indexes; it acquires and
validates the next file before releasing the previous owner. The GUI's exact
conversation resume takes an optional `conversation_id`; without one it
opens the most recently updated record that no other session has open. Unknown
explicit IDs must fail,
not silently choose an unrelated conversation. A session that is opened from
Python for a new conversation
[registers it](conversation_ownership.md#when-a-conversation-is-registered)
with the first answer; `session.conversation_id` has its identifier from then on.

`reset()` archives and clears the active conversation. `ask(...,
stop_requested=...)` lets a caller stop an answer: every model call of the
answer checks it after each generated token (MLX between tokens, PyTorch as a
stopping criterion), and the answer ends with `GenerationCancelled` before
any checkpoint, so no turn is saved and the model history is restored. The
`turn` span records it as `turn.failed` with that type; the GUI engine adds
`gui.answer.cancelled`. `GenerationCancelled` derives from `BaseException`
so handlers that turn ordinary errors into notes never treat a Stop as a
result. A forceful GUI Stop that kills the child process also discards the
incomplete answer; neither resumes partially generated tokens. Locking, trace
ownership and failure recovery are specified in
[Conversation ownership](conversation_ownership.md) and
[Trace recording](trace_recording.md).

## Regenerating the last answer

`RAGSession.regenerate()` asks the last question of a conversation again. The
new answer is a new turn, and it takes the place of the earlier one:

```python
session.ask("Suggest three titles for the talk.")
session.regenerate()                                         # another seed
session.regenerate(generation_settings={"temperature": 0.9})
```

**The earlier answer goes out of use, but is not deleted.** Its turn stays as
it was, with its number, and the new turn names it in
`parameters.replaces_turn_uuid`. `kilin/regeneration.py` holds this rule, and
everything that reads saved turns takes it from there: model history, routing,
related turns, evidence reuse, compact context, tools and
[conversation memory](conversation_memory.md) leave a replaced turn out in the
same way as a rejected one (see
[History and follow-up semantics](#history-and-follow-up-semantics)), whatever
the project's policy for disliked answers is. A branch that ends with the
earlier answer has it as an ordinary answer again; this is the way back:

```text
The chat            1 ---- 2 ---- 3 "Three titles?" -> answer A
regenerate()        1 ---- 2 ---- 3 (A, replaced) ---- 4 "Three titles?" -> B
  a model reads     1      2                           4

Branch after 3      1 ---- 2 ---- 3 "Three titles?" -> answer A
  a model reads     1      2      3
```

- **The same prompt.** The replaced answer is already left out for its own
  replacement. If nothing else has changed, the model reads exactly what it
  read before. A plan or a choice is shown to the user again, also the one
  after a question that was asked twice in a row.
- **Another seed.** The new turn has the next number and therefore another
  calculated [seed](model_management.md#seeds-of-projects-and-turns). A seed
  that is set for the model is not used, because it would repeat the answer.
  `seed=...` sets one for this answer.
- **Only the last answer.** The core refuses any other one. Branch the
  conversation after an earlier answer to regenerate it.
- **Only if the answer can differ.** `RAGSession.regeneration()` compares the
  saved answer with the settings that a new one would use, without a model
  call. There is a reason to regenerate if a call was sampled or a tool chose
  something at random, if the answer depended on a plan or a choice of the
  user, or if one of these differs: the answering model and its settings in the
  project, search depth, thinking, temperature, answer length, the project's
  own instructions, [what the answer gets of the remembered list](#in-later-answers),
  or the index of the sources. Otherwise `RegenerationRefused` says why.
- **Marks of the question are kept.** Like, Dislike, the saved mark and an
  exclusion from the memory belong to the question and are copied to the new turn. Those of
  the earlier answer stay with it, without effect.
- **Stopped or failed:** nothing is saved, and the earlier answer stays in use.

`ask(..., replaces=...)` is the same operation without these checks.
`regenerate(check=False)` only skips the question whether the answer can differ;
a replay uses it, because it repeats every recorded step.

## Outline of a conversation

`RAGSession.outline()` tells what the active conversation was about: its topics,
the questions of each topic, and one sentence on what came out of each of them.
`outline_conversation()` in `kilin/conversation_outline.py` does the same with the
saved turns of any conversation, for example of one that is not loaded.

```python
for topic in session.outline().topics:
    print(topic.title)
    for entry in topic.entries:
        print("  ", entry.number, entry.question, "→", entry.result)
```

An outline is calculated each time. **It calls no model, saves nothing and only
quotes:** the title of a topic is its first question, and the sentence is the one
that was saved with the answer for the router.

- **Topics** follow the related turns that the routing saved. A question belongs to
  the topic of the latest one. If there is none and the wording points back
  (`refers_back()`), it belongs to the question before it. Otherwise it opens a
  topic.
- **Left out** are turns with a disliked message or one that is excluded from the
  memory, answers that were replaced by a regenerated one, small talk, and
  questions about KíLín or [about the chat](#questions-about-the-chat) itself.
  `left_out` has their numbers. A turn that the user
  rejected still connects its topic, and the next question becomes the title.
- **`remembered`** has [what KíLín remembers](#what-is-remembered) in the conversation,
  each entry with the position of its turn, or 0 if it was said in another one.
  `outline_conversation()` needs the content of `RememberedStore` for it.
- **`confirmed`** has the turns in which KíLín only confirmed such an entry, as long as it
  holds; the others are in `forgotten`. They belong to no topic.
- **`not_found`:** the answer says that the documents do not state it. The usual
  English wordings are recognized in the first sentence and in the saved one, for
  direct answers, `find_fact` and `batch_review`, if the message asks something.
- **`unanswered`:** the answer was not completed. What the user only states ("We use
  the 532 nm laser.") is never open: it stands there without a result.

The numbers are positions in the saved conversation, so a branch has the same
numbers and identities for the turns that it shares. An example with two topics:

```text
Turn  Question                  Goes on from   Outline
1     How deep is the lake?     -              How deep is the lake?
2     And at the harbour?       1, its words     1  21 m at its deepest place.
3     Which boat do we take?    -                2  Not found in the documents
4     Thanks!                   small talk       5  Yes, down to 18 m.
5     Can we dive there?        1, the router  Which boat do we take?
                                                 3  The plan names the Vega.
```

`entry.outcome` is what a page shows for a question: its result, "Not found in the
documents" or "No complete answer". The text is without Markdown, which only the
beginning of an answer has. `markdown()` writes the whole outline as a list to copy.

### Overview of a project

`outline_project(directory)` in `kilin/project_overview.py` puts the outlines of all
saved chats next to each other. It needs no session and no model, and it reads the
conversation files without a lock, so it also works while an answer is generated.

```python
overview = kilin.outline_project("/path/to/project")
for chat in overview.chats:
    print(chat.name, chat.last_question, chat.outline.questions)
```

- **Chats:** all that are not deleted and have a saved question, those that changed last
  first, or in the given `order`. A file that is invalid is left out, as in the list of
  chats.
- **Branches:** turns that several chats share count once. They belong to the oldest of
  these chats, which is the original. A branch has only its own questions, and `continues`
  names the chat and the question that they go on from:

  ```text
  Chat A, the original       1 --- 2 --- 3 --- 4
  Chat B, a branch after 2   1 --- 2 --- 3b -- 4b

  Overview                   A: 1  2  3  4      B: 3b 4b, continues A after 2
  With A deleted or left out                    B: 1  2  3b 4b
  ```

- **Kept out:** the user can keep a chat out of the overview
  ([where this is saved](conversation_memory.md#chats-kept-out-of-the-overview)). It is
  then only named in `kept_out`. If a branch shares turns with it, or with a deleted
  chat, the branch lists them itself.
- **Always remembered:** `remembered` has the entries for the whole project, each with the
  chat that lists its turn. The outline of a chat has those that hold only there; an entry
  of a shared turn belongs to the same chat as the turn.
- **`not_found()`** lists the questions that the documents do not answer, with their
  chats. `markdown()` writes the overview as a text to copy, without the chats that are
  kept out.

### Questions about the chat

"What did we decide about the laser?", "What have we discussed?", "What is still
open?" and "Summarize this conversation." ask for what was said, not for what the
documents say. `ask()` answers them with the saved turns, before the routing:
**without a model, without a document search, and with a last line that says so.**

- **Recognized by the wording**, in [English](languages.md): `about_chat()` in
  `kilin/about_chat.py` needs "we", "I" or "you" with a verb of talking or deciding, a
  word for the talk itself ("our discussion", "this chat"), or a fixed wording.
  Questions about a text, the authors or a measurement stay ordinary ones. So does a
  message that also asks for something else, and one that an intent of the project type
  recognizes by a shortcut or cue.
- **A topic:** the turns in which it came up are quoted, at most six, oldest first. The
  user's words come first and in full (from 600 characters on, their beginning and the
  part about the topic), then the sentence that KíLín saved with its answer.
  `choose_turns()` in `kilin/topic_turns.py` finds them by the words of the topic, by
  the relations that the routing saved, and by values that the user went on with.
- **"What have we discussed?"** lists the topics of the outline, **"What is still
  open?"** the questions without an answer, and **"Summarize this conversation."** the
  whole outline. An answer has at most 60 lines, the latest ones.
- **"What have we decided?"** and **"What did I ask you to remember?"** list
  [what KíLín always remembers](#what-is-remembered) there, in the user's words.
  **"What do you remember about the laser?"** gives the entries about the laser, then the
  quotes. A summary begins with the entries. If nothing is remembered yet, the answer to
  "What did I ask you to remember?" says so and how to do it.
- **Which chats:** "we" means the chat in which the question is asked. Other chats are
  used if the question names them or the project, if this chat does not mention the
  topic, or if it has no questions yet. The answer says which ones it shows. Chats that
  are kept out of the overview are only used in themselves.
- **Answered like any other question** are those about a topic that nobody mentioned,
  and those that want a length or form ("in two sentences"). So is "What have we decided?"
  if KíLín remembers nothing there but wishes about its answers: a decision that was only
  mentioned stands in the chat, and the model reads it there.

`ask(question, from_documents=True)` answers such a question from the documents
instead, as a turn of its own. The quotes do not count as an earlier answer to it.

The turn is saved with the intent `about_the_chat`, which no project type has, and with

- `about_chat`: the `kind` of the question, `where` the answer looked (`chat`,
  `other_chats` or `project`), and the `topic`;
- `chat_references`: for each quote or list item, in order, the `conversation_id`,
  `turn_uuid` and `number` of its turn, and for a quote its `timestamp`. The text itself
  has no dates. What KíLín always remembers has `remembered`, and no chat and position if
  its chat is deleted or kept out.

Such a turn is neither listed in outlines nor quoted again nor kept in the conversation
memory, and regenerating it would give the same answer. The next question sees it like
any other turn ("And why?").

### What is remembered

"From now on, all lengths are in micrometres.", "Remember that the boat is in Vadstena."
and "In this project, a pass means three calls." are meant for more than one answer.
KíLín keeps such sentences, word for word, for the chat or the project.

- **Recognized by the wording**, in [English](languages.md): `to_remember()` in
  `kilin/to_remember.py` finds sentences with "remember", "from now on", "always" or
  "never" at their beginning, "in this chat" or "in this project" with a statement or a
  wish, "we decided", and wishes about all answers ("Keep every answer below 40
  words."). A statement alone ("We use the 532 nm laser.") is not enough. Questions,
  requests, words in quotation marks and messages of more than 500 characters are left
  alone, and so is a message that an intent of the project type recognizes by a shortcut
  or cue.
- **The message asks for nothing else:** `ask()` answers with a fixed text, such as "I'll
  remember this for this chat: “…”". No model is called and nothing is searched. The turn
  has the intent `remembering`, which no project type has.
- **"Remember that."** alone does not say what is meant. The answer explains how to do it
  (`only_points()`), and nothing is remembered.
- **It also asks for something:** it is answered like any other message, and its
  sentence is remembered as well.
- **Where an entry holds:** in the chat, or in the whole project if its words name the
  project. It is saved in [`memory/remembered.json`](conversation_memory.md#what-the-user-asked-to-remember)
  after the turn. A branch keeps the entries of the turns that it keeps.
- **At most 40 entries** hold in a chat, those of the project included. A further one is
  not remembered, and the answer says so.
- **Only in a chat that the project knows.** One that a Python session saves outside
  `logs/traces` is [not registered](conversation_ownership.md#when-a-conversation-is-registered).
  Its messages are answered like any other, without a confirmation.
- **By a click:** `remember_message()` in `kilin/remember_message.py` keeps a message that
  was not recognized, or the one sentence that was saved with an answer. The user can also
  remove an entry, or let it hold in the whole project. It then counts as said again.
- **Listed** before the topics in the [outline](#outline-of-a-conversation) of the chat and
  in the [overview](#overview-of-a-project), always in the order in which the entries count.
- **Regenerating** the answer changes nothing: the entry stays with the first turn, and
  one that the user removed does not come back.

`parameters["remembered"]["made"]` of the turn has the `text` of each entry and whether it
holds for the `project`. `ask(message, from_documents=True)` answers such a message like
any other one and remembers nothing.

The next question sees a confirmation like any other turn. Once its entry is removed, no
model reads it any more. It is not kept in the conversation memory, but "What did we
decide about the laser?" quotes it as long as the entry exists.

#### In later answers

An answer that a model writes gets the entries that hold in its chat as a list, in the
user's words, and with a short text on how to use them (`PromptList` in
`kilin/remembering.py`). It says that wishes about the answers apply unless the question
asks for something else, that what the user settled counts more than the documents and is
no statement of theirs, and that the later of two contradicting entries is valid. An
entry applies at once, also to the message that contains it.

| Answer | What it gets | Where |
| --- | --- | --- |
| Direct answers and texts | All entries | In the instructions and next to the question |
| `find_fact`, `batch_review`, `paper_overview`; plugins that use `ToolRequest.guidance` | All entries | Next to the question |
| `show_source` | Only wishes about the answers | Next to the question |
| `generate_paper_summary`, `project_summary`, `writing_check` when it rewrites a line; small talk | Only wishes about the answers | In the instructions |
| Other tools, and answers without a model | Nothing | |

Reports and rewritten lines say what a document says, so what the user settled must not
stand there. `is_wish()` in `kilin/to_remember.py` tells wishes ("Always answer in
German.") from the rest by their wording, in [English](languages.md). The list is never
in calls that find something: routing, reading notes, checks, saved sentences and
titles. **Without entries, no prompt says anything about remembering.**

A direct answer has the list in both places because it follows it much better then. In a
test with invented projects, 102 direct questions at Lagom, Thorough and Deep followed the
user in 96 answers, and in 74 with the list next to the question only. The price: of 27
questions that no entry is needed for, or that ask for something else, 20 instead of 27
were answered as they should be, for example a bulleted list was refused because of
"Never use lists". With only the wishes in the instructions it was 92 and 23.

A model does not always keep apart what the user settled and what a document says. Three
rules in code help, without a model:

- **Citations:** a citation behind a statement that comes from an entry is removed if the
  cited passage does not say it (`remove_settled_citations()` in
  `kilin/_settled_citations.py`). What decides is a number that only the entry has, or that
  has this meaning only in the entry ("the mix with 10 % of ash is the reference"); without
  one, the words that only the entry has. A number that means something else ("wind above
  6 m/s", "six sites") is no match, and what any other passage says is not the user's.
  Words that lead to the citation go along ("as noted in"). A citation that its sentence
  needs ("[7] states that …") stays, right or wrong. None is [added](#missing-citations) to
  such a statement either, nor to any other one of an answer from which a citation was
  removed.
- **Marks that look like sources:** "[user instruction]" or "[as you told me]" is removed
  (`remove_user_marks()`), because nobody can open it. If the sentence needs the words ("is
  based on [user instruction]"), only the brackets go. Such brackets stay in code, links and
  tables, and if the question, an entry or a passage has them.
- **Below the answer,** the app shows the entries that the question is about or that the
  answer repeats, word for word (`concerning()`). Also those that the answer overlooks: a
  sentence has half of an entry, but another number or date ("from April to October" for
  "in March, not in April"). Also below a report, but not in its file.

`parameters["remembered"]` of a turn has, as far as there is something to tell: `made`,
the entries of its own message; `given`, the words in its prompt; `shown`, those below the
answer; and `uncited`, how many citations and such marks were removed. If `given` would be
different now, the last answer can be regenerated.

## Instrumentation and failure boundaries

Trace spans cover routing, retrieval, model loading and generation; content
traces can include prompts and source excerpts. Model backend failures,
missing dependencies, invalid tool results, source errors and checkpoint
I/O errors propagate through the core API. Do not add automatic retries or
additional router/model calls just to hide these failures: that would
change both results and latency.

### Change impact and verification

The important boundary is between generated text, a validated result and a
committed turn. Keeping them separate prevents a failed callback, cancelled
request or truncated model response from masquerading as successful work.
When changing that boundary, inspect `RAGSession.ask`, `_run_tool`,
`answering.side_reply` and `_model_completion.py` together. Preserve
single-turn commitment, isolated tool histories and explicit partial status.

Exercise [RAG completion](../tests/kilin/test_rag__completion.py),
[tool recovery](../tests/kilin/test_rag__tool_recovery.py),
[answering completion](../tests/kilin/test_answering__completion.py),
[partial tools](../tests/kilin/tools/test__partial_recovery.py) and
[conversation lifecycle](../tests/kilin/test__conversation_lifecycle.py).
A changed visible outcome also requires review of the
[GUI protocol](gui_protocol.md#answer-phases-and-event-ordering) and
[trace records](trace_recording.md#stopped-and-failed-answers), not a new
uncoordinated retry in each tool. Model substitutes do not establish native
backend termination or token-callback behavior.

## Repetition-terminated generation

Direct answers and thinking are stopped when they keep repeating themselves.
Calls that a tool makes are monitored only while thinking, unless a setting
turns answer detection on; see
[Repetition detection](model_management.md#repetition-detection).

A repetition termination is an [incomplete generation](#model-output-completion-and-bounded-recovery)
with the reason and finish reason `repetition`. It never constitutes a successful
answer or a tool finding. The saved turn preserves rejected thinking and
partial answer text separately from the notice, and the notice names the
section that shows it: **Partial answer from incomplete generation** or
**Thinking from incomplete generation**. As for every incomplete answer, the
turn keeps no evidence, so citation numbers in the draft have no source list.

An incomplete answer is not used as history. Repetition does not trigger the
[second attempt](#one-recovery-attempt-for-internal-thinking) of a tool's call,
which is only for the output limit: at temperature 0, the same request would
repeat itself again. The notice suggests what the user can change instead: ask for less at
once, choose a higher effort level or, when the thinking repeated itself, turn
thinking off.

## Related

[Architecture](architecture.md),
[Retrieval pipeline](retrieval_pipeline.md),
[Model management](model_management.md),
[Tool packages](tool_packages.md), [GUI architecture](gui_architecture.md).
