# Answering, routing, tools and conversation lifecycle

What happens between a message and the saved turn: who answers it, what the
answer gets of the documents and of the chat, and how it is checked, saved,
stopped or made again.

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

![A message is confirmed if it only asks to remember something, answered with quotes if it is about the chat itself, noted if it only tells something, and otherwise gets an intent, whose tool or the answering model writes the answer. The first two use neither models nor documents.](figures/message-ways.svg)

*Figure: The first way that fits is taken. The first two use neither a model nor the documents. The larger one of the router model and the answering model recognizes a statement, tells what a file says about it, and checks whether a report or small talk is meant.*

`ask()` looks at a message in this order:

1. **It only asks to remember something** ("From now on, all lengths are in
   micrometres."). KíLín confirms it with a fixed text and saves the entry
   with the turn; see [What is remembered](about_the_chat.md#what-is-remembered).
2. **It is a question about the chat or the project itself** ("What did we
   decide about the laser?"). The answer quotes what the saved turns tell
   about it, or says that nobody has mentioned the laser; see
   [Questions about the chat](about_the_chat.md#questions-about-the-chat). A
   question that wants a certain length or form goes on.
3. **It only tells something** ("The first ferry leaves at 7:10 now."). A model
   recognizes this, and KíLín takes note of it: with the user's words, and with
   what a file says about it; see
   [What the user only tells](#what-the-user-only-tells).
4. **Everything else gets an intent,** by a shortcut or cue of the project type
   or by the router model; see
   [Intent routing and fallback](#intent-routing-and-fallback). If the router
   chooses a report or small talk, a model checks this choice; see
   [A second opinion on reports](#a-second-opinion-on-reports) and
   [Small talk](#small-talk). If the intent has a tool, the tool writes the answer, with the model calls and documents
   that it needs. Otherwise the answering model gives a direct answer, with
   searched passages, one document, reused evidence or none.

A message that asks to remember something and also asks a question goes on,
and its sentence is remembered with the turn. A message that an intent of the
project type recognizes by its wording goes straight to the fourth way, and so
does a call with `reuse_evidence=True` or a `retrieval_query`. With
`from_documents=True`, the first two ways are left out.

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
   +-- short reply to KíLín's question -> keep the intent of that answer
   +-- something that the user only tells -> intent for a note
   +-- resolve intent: shortcut, router model or configured default
   |     `-- report or small talk chosen by the router -> a model checks it
   +-- settle the turn's seed; every sampled call of the turn uses it
   +-- select related turns, retrieval mode and search query
   +-- acquire ordinary evidence when required
   |     +-- search -> ranked chunks within the resolved source view
   |     +-- document -> eligible full document with budget
   |     +-- reuse -> evidence of related turns, or a search if it is outdated
   |     +-- none -> no new evidence
   |     `-- a file that the message asks for -> read it with the last two, too
   +-- retrieve conversation memory when permitted for a direct answer
   +-- choose exactly one answer producer
   |     +-- registered tool (owns its retrieval and generation) -> ToolResult
   |     +-- note -> the user's words, and one sentence from the passages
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
LLM call, and so can [a reply to a question of KíLín](#what-the-user-only-tells).
Otherwise a router model produces a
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
of previous-turn evidence. It also searches all files again, if
[a single one](retrieval_pipeline.md#the-document-of-the-last-answer) was enough
before. The repeated-question dialog has no Cancel button;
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

### A second opinion on reports

Some tools list, count or quote: all places of a word, the files of the project,
the sentences about a topic. Such a report does not answer a question, and the
router, a small model, takes many questions for a request for one. "When were
the tulips planted?" then gets a list of the files. These tools therefore
declare `second_opinion=True`: `scan_and_list`, `batch_classify`,
`find_passages`, `project_inventory`, `suggest_reference` and `show_source`.

When the router chooses the intent of such a tool, `route_question()` asks a
model one more question. It gives the message and the project type's own
descriptions of this intent and of the default intent, and the model replies
with the number of the way that fits. If this is the default intent, it takes
the place of the tool. What the router said about earlier turns stays, and the
`fallback` field of the trace tells what happened. Any other reply, and a call
that fails, leaves the choice of the router.

- **The larger model is asked:** the router model if the names of both models
  tell that it has more parameters, otherwise the answering model. The call is
  greedy and without thinking, whatever the settings of the answers are.
- **Only the router's choice is judged.** What a shortcut or a cue recognizes by
  its wording goes to the tool directly, and so does what the user chooses with
  **Same way again** or **Try another way**.
- **The model does not see the earlier turns,** so its reply does not change with
  what was said before. The price is that it can misread a very short follow-up,
  such as "And the lilies?" after a list of places.
- **The router is not asked again.** In the trial below, its next choice for a
  question was mostly another report or small talk.

The words of this question are in `kilin/answering.py`. They were tried on
invented requests for which the router (Qwen3-4B) had chosen a report. Some
wanted one, and others wanted an answer; many of the latter were written to
sound like a request for a list. Qwen3-4B got more of them than the other
models, because it is also the usual router. A change of the words needs a new
trial, with small and large models.

| Model asked | Requests for a report that kept it | Questions that got an answer |
| --- | --- | --- |
| Qwen3-1.7B | 82 of 82 | 0 of 49 |
| Qwen3-4B | 149 of 156 | 45 of 86 |
| Qwen3-8B | 75 of 82 | 39 of 49 |
| Qwen3-14B | 79 of 82 | 33 of 49 |
| Qwen3.8-27B | 79 of 82 | 47 of 49 |

For comparison: if a request for a report had to contain one of a long list of
words, such as "mention", "every" or "files", 99 of the 156 would have kept it.

### What the user only tells

"The first ferry leaves at 7:10 now." asks for nothing. Read as a question, it
got an answer such as "The documents do not mention this time.", or a report.
So `route_question()` asks a model first what the message is: does it tell a
fact, a decision or a change of plan, does it want something, is it a text to
work on, or small talk? This is the same model as for the second opinion, asked
in the same way. If the message only tells something, the router is not asked,
and the message gets the intent `statement` of `kilin/statements.py`, which no
project type has.

> Noted: “The first ferry leaves at 7:10 now.” timetable.md says that it leaves at
> 7:40 [1].

- **The user's own words** stand in the note, so it cannot turn around what was
  said, in any language. A quote of more than 200 characters is shortened. The
  note asks nothing back, and the message is not added to
  [what is remembered](about_the_chat.md#what-is-remembered); for this, the user
  says so. "What have we decided?"
  [lists it](about_the_chat.md#questions-about-the-chat) all the same.
- **What a file says** about it can follow, in one sentence with a citation. The
  model that has recognized the statement writes it, in a second short call
  without thinking (`passage_prompt()`). It gets at most five passages, which are
  found with the words of the message in the whole project, and the last message
  and answer if the words point back to them ("That is too late for us."). KíLín
  does not ask which document is meant.
- **This sentence is left out** if it cites none of these passages, if it
  shares no word with what was said, if it tells of a file what only the user has
  said, if it asks something, and if it tells what the files do not mention
  (`passage_sentence()`). When in doubt, the note ends after the quote. The same
  holds if nothing was found or if the call fails. Only the passages that the note
  cites are saved with it.
- **Not judged** are messages with a question mark or more than 400 characters, a
  mere "Yes.", what a shortcut or a cue recognizes, and what changes the last
  answer ("Make it shorter."). A message that also asks to remember something is
  not judged either, and no message in a project type whose default intent answers
  without documents, such as creative brainstorming: its answer takes up what the
  user tells. If the reply is unclear or the call fails, the router decides, as
  without this step.
- **A later question** sees the note like any other turn. The note belongs to the
  turn before it, so "What are its limits?" still means the document that was
  discussed there.
- **A reply** that only agrees or refuses ("OK", "Yes, please.", "No, thanks.")
  belongs to the question at the end of the last answer, if there is one. It
  keeps the intent of this answer, or gets the default one if a tool wrote it,
  and the router is not asked. "OK" after any other answer stays small talk, and
  "Thanks!" always does.

The question about the kind of message was tried on invented messages without a
question mark, in seven languages:

| Model asked | Statements that it recognized | Requests that it took for one | Texts to work on that it took for one |
| --- | --- | --- | --- |
| Qwen3-1.7B | 34 of 54 | 0 of 118 | 5 of 5 |
| Qwen3-4B | 89 of 103 | 26 of 266 | 2 of 15 |
| Qwen3-8B | 48 of 54 | 3 of 118 | 0 of 5 |
| Qwen3-14B | 49 of 54 | 1 of 118 | 0 of 5 |
| Qwen3.8-27B | 52 of 54 | 4 of 118 | 0 of 5 |

A small model takes some requests for statements, such as "Group the options by
topic." The user then gets a note instead of an answer, and can send the message
again and choose **Try another way**.

The sentence about a file was tried with 72 invented statements in eight small
projects. For 53 of them, a file says something that matters:

| Model | Right | Something else | No sentence |
| --- | --- | --- | --- |
| 4B | 17 | 3 | 33 |
| 8B | 10 | 0 | 43 |
| 14B | 25 | 3 | 25 |
| 27B | 37 | 0 | 16 |

The rules for leaving a sentence out were chosen with these replies, so new ones can
come out a little worse. Small models often write nothing, or in another language than
that of the message; then the user only gets the quote.

### Small talk

To a small router model, a short message easily looks like small talk: "How cold
does it get in the tower?", "Once more in plain words." or "What can you do for
me?" An answer to small talk sees neither the chat nor the documents, so all of them
would get "Hello! How can I help you today?" If the router chooses small talk,
`route_question()` therefore asks the larger model what the message is, with the
question of [the last section](#what-the-user-only-tells). Only a greeting, thanks or
small talk stays what it is. For anything else, the router chooses again, without
small talk among its intents.

- **The settings tell what small talk is,** not the name: an intent without a tool,
  with the history policy `none` and the retrieval mode `none`. An intent of your own
  that works on the message alone, such as a translation, needs another history
  policy; see [Intent objects](PROJECT_TYPE_SCHEMA.md#intent-objects).
- **The model is asked once about a message.** If it has just told that the message is
  no statement, its reply counts here, too.
- **Not judged** is what a shortcut recognizes, such as "Thanks!". The choice of the
  router also stands if the reply is unclear, if the call fails, and in a project
  type whose default intent has a tool.
- **The router is asked again,** unlike for a report: "Once more in plain words." and
  "What can you do for me?" need other intents than the default one.

This was tried with invented messages in ten languages: 43 greetings, thanks and
other small talk, and 84 questions and requests that are short, sound friendly or
follow a greeting ("Hi, which files read ports.json?"). The router was Qwen3-4B, which
took 28 of these 84 for small talk:

| Model asked | Small talk that stayed | Requests still taken for it | Requests with a fitting intent, before | After |
| --- | --- | --- | --- | --- |
| Qwen3-4B | 42 of 43 | 6 of 84 | 51 of 84 | 64 of 84 |
| Qwen3-8B | 42 of 43 | 1 of 84 | 53 of 84 | 74 of 84 |
| Qwen3-14B | 42 of 43 | 0 of 84 | 53 of 84 | 73 of 84 |
| Qwen3.8-27B | 43 of 43 | 1 of 84 | 52 of 84 | 74 of 84 |

Qwen3-1.7B recognized only 26 of the 43. It judges only if both models are this small.

## History and follow-up semantics

Saved turns include original question, answer, evidence, timestamp and
parameters. `turn_representation()` constructs a compact summary used when
routing later questions: the question, cited sources and a one-sentence
answer summary. For eligible routed answers, `summarize_answer()` can ask
the router model for that sentence once, before the turn is saved. When a
generated summary is available, the representation records the model
under `summary_model`. The summary is bounded to 200 characters for the
router. A longer generated sentence is also saved as a whole, as
`full_summary`, for [outlines](about_the_chat.md#outline-of-a-conversation); the
`conversation.turn.representation` diagnostic trace operation retains it for
the GUI. Neither changes router inputs.
The answer's first sentence is kept for one-sentence answers, small talk,
incomplete answers, unrouted turns, and when the summary call fails. Saved
routing summaries are reused, never regenerated. `refers_back()` identifies
follow-up phrasing;
`search_text()` incorporates earlier user wording according to the verified
decision. A turn that the router names is dropped if the question neither points
back nor shares a term with it. It can still tell
[which document is meant](retrieval_pipeline.md#the-document-of-the-last-answer).
`select_history()` applies the intent's policy:

- `none`: do not send previous turns to the answering prompt.
- `recent`: send a recent bounded window.
- `relevant`: choose validated related turns where available.

After the router call, two kinds of wording rules from the project type
can change its intent, before a model may check [small talk](#small-talk) or give
a tool [a second opinion](#a-second-opinion-on-reports); the router's related
turns and standalone judgement are kept. An intent's `cues` are patterns searched in the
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
questions (such as *"Did we discuss optical tweezers?"*) that are not
[answered with quotes](about_the_chat.md#questions-about-the-chat), because
they want a certain length or form, the core selects a non-tool,
memory-reading default intent when the routed intent cannot read memory, and
skips documentary retrieval. It checks eligible indexed saved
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
`RAGSession` then chooses among `search`, `document`, `reuse` and `none`; the
last two become one of the first two if the message
[asks for a file](#a-file-that-the-message-asks-for), and `reuse` becomes
`search` if it has [nothing to use again](#passages-of-earlier-answers).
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
against current selection and eligibility. After a search of the whole project,
the document that the last answer cites
[comes first](retrieval_pipeline.md#follow-up-questions), or is searched alone if
a model finds
[the answer in it](retrieval_pipeline.md#the-document-of-the-last-answer).
Historical identities do not grant permission to read. Output-only revisions can
use the earlier answer without treating an output name as an input document.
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

### Passages of earlier answers

An intent with the mode `reuse` goes on from the answers to which the message is
related, or else from the last one. It gets their passages once more, without a
search, if **all** of them are still in the index as they were saved with the
answer: the same text, in a file with the same content. Otherwise it searches,
like any other question that points back to an earlier one. So there is a search

- after an answer of a tool. It saves no versions of its files, and it cites only
  a few passages or single lines, which seldom tell more than the answer itself;
- after a change of one of these files. Without it, the passages of this file
  would be missing, and nothing would say so;
- if none of the passages is from a document that the message is about.

An intent that only reworks an answer ("Half as long, please.", "In German,
please.") needs no passages for this: what it needs is in the answer. It has
`search_instead: false` in its
[retrieval object](PROJECT_TYPE_SCHEMA.md#retrieval-object). If it cannot use the
earlier passages again, it works on the answer alone, without a search and without
citations, like "Make it shorter." In trials, a search made short answers longer and
brought in facts from other texts, also with large models. There is a search all the
same if the message asks for what is in a file, or if the earlier answer was cut off.

Nor does this intent tell the model that it has no evidence, as an answer without
passages does elsewhere: nothing is missing. With this sentence, models of all sizes
doubted the right answer that they had before them, called it speculation, or refused.
So it has `evidence_unavailable: false` in both maps of
[conditional instructions](PROJECT_TYPE_SCHEMA.md#conditional-instructions), and an
`answer_guidance` of its own, which asks for the new version only. If the earlier
passages are used again, the instructions on citations apply as always.

Below the new answer, the user is told if a file no longer says what the earlier
answer cites from it: "`oven.md` has changed since the earlier answer." This needs
two things: the version of the file that was saved with the answer is another one,
and a line or sentence of a cited passage is not in the file any more. So there is
no such line for a file that was only read, saved again, changed in another place,
renamed or removed, nor after an answer of a tool.

The saved turn has the mode that was used in the end as `retrieval_mode`, and that
of the intent as `intent_retrieval_mode`.

### A file that the message asks for

An intent with the mode `none` works with what the user and the chat say, and
one with the mode `reuse` with the passages of earlier answers. If the message
asks for what is in a file of the project, this file is read all the same.
Without it, the model could only guess what the file says.

| The message asks for | Mode `none` | Mode `reuse` |
| --- | --- | --- |
| one file | The whole file is read, within the budget `max_tokens` of the intent. | If the earlier passages are not from this file, the project is searched as for any other question. |
| several files | Their best passages are read. | The same, if one of them is not among the earlier passages. |
| no file | Nothing is read. | The earlier passages are used again, [if they can be](#passages-of-earlier-answers). |

With the mode `reuse`, a message can name a file also by its kind: "Does the
letter agree with play.md?", "What do the two bills say?". If the earlier
passages are not from the letter or the bills, the project is searched too; see
[Documents named by their kind](retrieval_pipeline.md#documents-named-by-their-kind).

The wording tells whether a message asks for a file that it names;
`named_files()` in `kilin/_document_resolution.py` reads it. "What is the
funniest line in play.md?" does, and "Invent a storm, but ignore play.md" does
not. A file that is attached to the message is always wanted. A name in a
quotation belongs to a text of the user. With the mode `none`, only the name of
a file counts: "Smith (2023)" can be a reference in a text to edit. With the
mode `reuse`, it means a paper, as in any question about documents.

"I lost play.md. How do I tell the stage manager?" leaves it open, and so does a
message that brings a text ("Shorten this sentence about play.md: ..."). Then the
user decides: "Should I read play.md for this?" has the buttons **Read it** and
**Just answer**. If nobody can be asked, as in a call without `choice_callback`,
the file is read, because an answer that needs it would be invented. No model is
asked: in trials, small and large ones took a file that was only mentioned for
one that is needed, or the other way round, with every wording of the question.

An intent with [`target_roles`](PROJECT_TYPE_SCHEMA.md#retrieval-object) reads
only files with one of these roles, also if the message asks for another one.
The user is told so below the answer: "`play.md` was not read: this kind of
request only reads files with the role `reviewer_comments`." The model is not
told, because it then refuses to work on a text that the message brings itself.

No file is read for small talk (an intent with neither history nor retrieval),
for a mere change of the last answer ("Make it shorter.") and for a question about
the chat. A call with `reuse_evidence=True` keeps to the earlier passages, unless
none of them is from a file that the message names.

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
facts. Fact finding leaves out `incomplete_coverage` when it has read every
passage of every file: its own prompt then says so, and the answer may say
that a file does not state something. Analytical structured notes and
operational calls do not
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

The brainstorming project types use neutral global answer guidance.
Brainstorming (Grounded) also has intent-specific guidance for generating
ideas, refining a selected idea, checking evidence, and exploring research
context. This prevents a default request for divergent alternatives from
leaking into follow-up evaluation. Brainstorming (Creative) has it only for
checking evidence. For ideas and explanations, the global guidance holds
there, so the request decides on the number, the length and the form. Its
system prompt asks for several different ideas unless the request names a
number. What a project itself sets counts more than both.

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
remains the validated result, the text
[before a repetition](#repetition-terminated-generation) or an explicit failure
notice; neither history, citations, answer copying nor memory consumes the
rejected text.
A manual Stop discards the turn, which is not saved yet.
Planning estimates and tool `model_calls` fields describe logical requests;
recovery can add one actual inference to each eligible request.

### Reading notes of the tools

Tools that read whole documents write notes, whose rules are in
[Shared reading notes](tool_packages.md#shared-reading-notes): a part whose
reply is cut off or repeats itself is read again in halves, and numbers that
cite a page or the passage next to the right one are corrected.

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

1. A reply that is cut off or still thinking is replaced by a notice, and the
   turn keeps no evidence; see
   [Model-output completion](#model-output-completion-and-bounded-recovery).
   One that repeats itself
   [ends before the repetition](#repetition-terminated-generation).
2. Citations written as words become numbers.
3. In a direct answer, a citation behind something that the user has settled is
   removed if its passage does not say it; see
   [In later answers](about_the_chat.md#in-later-answers).
4. A direct answer that cites none of its passages gets the numbers of those
   whose words it repeats; see [Missing citations](#missing-citations).
5. Numbers without a passage are noted. The answer stays as it is.

Prose citations such as `[source 3]` or `[Citation 3]` are normalized to `[3]`
in streamed and saved answers without rewriting inline or fenced Markdown code
examples.
After output normalization, `_invalid_citations()` checks whether cited
numeric identifiers correspond to supplied evidence. Invalid references are
recorded in turn parameters. A number in code, such as `rows[0]`, is no
citation, here and wherever KíLín reads what an answer cites
(`cited_numbers()`). Bare prose placeholders such as `[source]`,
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
found nothing, receives the question as written and is asked for none. An
intent can also have [answers without citations](#answers-without-citations).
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
[the user has settled](about_the_chat.md#in-later-answers) as with any passage.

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

### Answers without citations

A text for a manuscript shall have no evidence numbers. An intent such as
`writing` therefore sets `evidence_available` to `false` in both maps of its
[conditional instructions](PROJECT_TYPE_SCHEMA.md#conditional-instructions).
If it reads [a file that the message asks for](#a-file-that-the-message-asks-for),
the passages have no numbers in its prompt, and no rule for citations follows
them: a model that sees numbers writes them, even if it is told not to.

The line in front of each passage still says where it stands, as in
`my_notes.md:1-7`. Some models copy it in front of the text that they write.
KíLín takes it out of the saved answer if it is a line of its own with other
text behind it, exactly as in the prompt, and no line of the message or of a
passage. All else stays, also a line that a model has changed. The turn
parameter `removed_headers` gives the number of these lines, only if there are
any.

The passages are saved with the answer and shown beside it as always. The turn
parameter `cites_evidence` is `false`, and the app links no number to a passage:
in "Birds sleep standing [3]", the number is a reference of the text itself.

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
  own instructions, [what the answer gets of the remembered list](about_the_chat.md#in-later-answers),
  or the index of the sources. Otherwise `RegenerationRefused` says why.
- **Marks of the question are kept.** Like, Dislike, the saved mark and an
  exclusion from the memory belong to the question and are copied to the new turn. Those of
  the earlier answer stay with it, without effect.
- **Stopped or failed:** nothing is saved, and the earlier answer stays in use.

`ask(..., replaces=...)` is the same operation without these checks.
`regenerate(check=False)` only skips the question whether the answer can differ;
a replay uses it, because it repeats every recorded step.

## The chat itself

What was said has a page of its own: [The chat itself](about_the_chat.md).

- [Outline](about_the_chat.md#outline-of-a-conversation) of a conversation, and
  [overview](about_the_chat.md#overview-of-a-project) of a project, both without
  a model.
- [Questions about the chat](about_the_chat.md#questions-about-the-chat), which
  `ask()` answers from the saved turns.
- [What is remembered](about_the_chat.md#what-is-remembered), how the entries
  reach the prompts of [later answers](about_the_chat.md#in-later-answers), and
  the tests with models behind their wording.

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

An answer, thinking, or the reply to a request of a tool is stopped when it
keeps repeating itself; see
[Repetition detection](model_management.md#repetition-detection).

A repetition termination is an [incomplete generation](#model-output-completion-and-bounded-recovery)
with the reason and finish reason `repetition`. What the user gets of a direct
answer, or of the one that a tool lets the model write (`context.write`),
depends on what stands before the repetition:

- **Some text:** `before_repetition()` ends the answer behind the last sentence
  or line that says something new: at least four of its letters are in no passage
  of 30 characters that stands further up as well. Numbers are not compared,
  because a list goes on counting although its text returns. A heading by itself
  and a sentence without an end do not count. The answer keeps its evidence and
  citations and ends with a notice that it may be incomplete. Its `completion`
  has `status="partial"`, so later questions can build on it. All of the text is
  under **Partial answer from incomplete generation**.
- **Nothing, or the thinking repeats itself:** a notice stands in place of the
  answer and names the section that shows the text: **Partial answer from
  incomplete generation** or **Thinking from incomplete generation**. As for
  every incomplete answer, the turn keeps no evidence, so citation numbers in the
  draft have no source list, and it is not used as history. The notice suggests
  what the user can change: ask for less at once, choose a higher effort level
  or, when the thinking repeated itself, turn thinking off.

A tool's own request (`context.ask_model`) that is stopped gives no finding.
Repetition does not trigger the
[second attempt](#one-recovery-attempt-for-internal-thinking) of such a call,
which is only for the output limit: at temperature 0, the same request would
repeat itself again. Reading notes are asked for again
[in halves](tool_packages.md#reading-a-document-part-again-in-halves), which
are other requests.

## Related

[Architecture](architecture.md),
[Retrieval pipeline](retrieval_pipeline.md),
[Model management](model_management.md),
[Tool packages](tool_packages.md), [GUI architecture](gui_architecture.md).
