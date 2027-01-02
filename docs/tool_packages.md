# Modular tools in KíLín

A tool answers one kind of request in its own way, instead of the usual search
and answer: it counts mentions, reads a whole paper, or checks a list of
references. This page explains how tools are built, what they have in common,
and what they may do. What each tool does, and its own settings, is in
[the README of the tool](extension_interfaces.md#available-built-in-tools).

## Ownership and boundaries

KíLín's tools are Python packages under `kilin/tools/`. The registry
(`kilin/tools/_registry.py`) finds these packages and those that the user has
installed. A package is a tool if it exposes a `PLUGIN` descriptor, which
connects the name of the tool with its `parse_settings`, its `run` and optional
functions such as `workspace_resources`. The registry checks the descriptor and
binds it to the folder that it was read from. A project type selects registered
tools by name and configures them; it cannot load code.

A tool owns its code, its checked default values (`defaults.json`), its
`README.md`, and the files that it brings into a project, such as report
templates, with their format and their checks. It declares these files, and the
core installs those that the project type needs; see
[Tool resource contract](project_workspaces.md#tool-resource-contract).

These modules and this folder are private. They are not tools that a project
type can name:

- `_contract.py`: what a tool gets and returns (request, context, result).
- `_registry.py`: finding, checking and running tools.
- `_defaults.py`: reading and checking a `defaults.json`.
- `_model_calls.py`: the thinking policy of a tool's own model calls.
- `_shared/`: services for reading, searching, planning, citing and saving.

A tool does not import another tool to use a part of it. What two tools need
becomes a module of `_shared/` with its own tests. Tools may import shared
modules; a shared module does not import a tool, and does not depend on the
configuration of one.

## Standard tool layout

```text
kilin/tools/example_tool/
    __init__.py        # The PLUGIN descriptor and the documented exports
    tool.py            # The settings, their parser, and run()
    _configuration.py  # Checks the defaults when the tool is imported
    defaults.json      # Settings, and values that only the tool uses
    settings_info.json # What each setting means, for the app
    languages/         # Words it recognizes and texts it writes, by language
    README.md          # What the tool does, and every default
    CHANGELOG.md       # Changes of the tool, by version
    templates/         # Only when the tool ships files for a project
```

A tool can have more private modules, such as the report parser of
`generate_paper_summary`. All of KíLín's tools are packages, not single
modules, and a new package is found without a central list. Tools of the user
have the same descriptor; see the
[plugin API](PLUGIN_API.md#user-storage-discovery-and-validation) for where
they are stored, how they are checked, and when a restart is needed. The
[public plugin API](PLUGIN_API.md) also tells which files are optional.

The words that a tool recognizes in a message or a document, and the texts that
it writes without a model, stand in `languages/en.py` and not between the code;
see [Languages](languages.md). A tool without any needs no such folder. Import
the modules of a package relatively, and other packages by their documented
exports.

A tool never imports the GUI. What only the GUI can do reaches the tool as a
callback: `generate_paper_summary` gets a function that writes a PDF
(`kilin/gui/_report_pdf.py`), and saves its Markdown report also without one.

## Settings that several tools have

These settings mean the same in every tool that has them. Their default values
are in the README of each tool, because they differ. The unit of a plan differs
too: `batch_review` counts parts of a document, `reference_check` claims,
`suggest_reference` papers.

### Asking before a run

| Setting | Meaning |
| --- | --- |
| `CONFIRMATION` | When the tool shows its plan and asks before it starts: `always`, `never`, or `when_large`. |
| `LARGE_BATCHES` | With `when_large`, a plan with more units than this is large. |

The plan says what will be read, with how many model calls, and about how long
it takes. The user can continue, run the quick version, or cancel. The quick
version is a smaller job, not the same answer faster; the README of each tool
tells what it leaves out. Any other answer cancels. Where nobody can be asked,
as in a notebook without a callback, the tool runs the whole plan.

The expected time comes from the section `ESTIMATES` of the tool's
`defaults.json`: how many tokens the instructions and the replies have, and how
fast the model is. The packaged speeds are those of an 8B model in 4 bits on
Apple silicon: 700 tokens of a prompt read and 25 tokens written in a second,
and one second for each call. A larger model is slower. Estimates never limit a
run or a reply, unless the README of the tool says so for a value.

| Value | Default | Range |
| --- | --- | --- |
| `PROMPT_TOKENS_PER_SECOND` | 700 | 0.001–1000000000 |
| `REPLY_TOKENS_PER_SECOND` | 25 | 0.001–1000000000 |
| `CALL_SECONDS` | 1 | 0–1000000000 |

### How much is read

| Setting | Meaning |
| --- | --- |
| `PART_TOKENS`, `BATCH_TOKENS` | Estimated tokens of one part or batch, which is one model call. A single passage that is longer is a part of its own. |
| `MAX_MODEL_CALLS` | Most parts or batches of one answer. Later ones are not read, and the answer says so. |

`MAX_MODEL_CALLS` limits what was planned. A model call that is repeated
without thinking, or a part that is read again in halves, comes on top; see
[Completion, display and accounting](#completion-display-and-accounting). In
`writing_check` it counts every request, also the one that describes the
document.

These settings are not those of an ordinary search. The limits of an intent's
`retrieval` object (`max_sources`, `passages_per_source`, `max_passages`,
`evidence_tokens`, `coverage`) apply when the model answers from a search. An
intent with a `tool` runs the tool instead, and the tool has its own settings.
A tool can use `kilin.retrievals.evidence_budget.EvidenceLimits` and
`allocate_evidence` for limits of this kind, but then it has to offer, check
and document them itself. See
[source-first configuration](retrieval_pipeline.md#per-intent-source-first-configuration).

### Which files a search reads

`scan_and_list`, `batch_classify`, `find_passages` and `find_fact` settle which
files they read before they read anything:

- A question that names files, or points back to them, reads only these. If it
  needs others too, such as "Which papers give a higher temperature than A?" and
  "List the mentions of dye in A and in the other studies", the next two rules
  hold, and the named files are read first. KíLín tells this in the same way as
  for an ordinary answer; see
  [Named documents and the rest of the project](retrieval_pipeline.md#named-documents-and-the-rest-of-the-project).
- A question that points back to a document which nobody has named, but which the
  last answer cites, reads all files, this one first. `find_fact` answers a
  question, so it first asks a model whether
  [this document is enough](retrieval_pipeline.md#the-document-of-the-last-answer).
- A question about papers ("which papers use …") reads the documents that stand
  on their own: no supplements and other linked files, no old versions, no
  bibliographies.
- Any other question reads every selected file, with all of these.

"First" means that a limit leaves out the other files before the named ones,
and that a quick answer has passages of both. A file that the question names
and that cannot be used stops the search. Selected files without searchable
text, such as a scanned PDF without text recognition, are named in the answer:
that nothing was found in them means nothing. No other linked file is added,
except by the relations in the settings of `find_fact`.

### Roles and linked files

A project knows which role each file has, such as `paper` or `supplementary`,
and how files are linked, such as `supplement_to`; see
[Source organization](source_manifest.md). Tools that read one document, or one
document after the other, have settings for both:

| Setting | Meaning |
| --- | --- |
| `TARGET_ROLES` | Roles that the document may have. |
| `EVIDENCE_ROLES` | Roles that files linked to it may have. |
| `RELATED_EVIDENCE` | Relations of the linked files that are read too. |

An empty list of roles permits all roles. An empty list of relations reads only
the document. The values are identifiers of the project; an unknown one is
refused.

- Only files that are linked directly are read, not those linked to them.
- The document is read first, then its linked files in the order of their
  paths. A part never mixes files, and a citation names the file it is from.
- A bibliography is never read as evidence.
- A linked file without searchable text is named as not read.

### Thinking

`MODEL_CALLS.THINKING` tells whether the model may think in the tool's own
calls: `inherit` (as in the chat), `on` or `off`. The text that the user sees
always follows the chat. See
[Internal thinking policy](#internal-thinking-policy).

## Tool-owned settings information

Every tool of KíLín has a `settings_info.json` beside its `defaults.json`. It
has a `title`, a `summary` and a `description` for **each key of `SETTINGS`**,
in lowercase, as the settings are named everywhere else. The app shows the
title and the summary beside the setting. The file has no default values, no
ranges and nothing about how the app looks. The core gives these texts through
`kilin.get_tool_settings_info(tool_name)` and `kilin.get_settings_info()`, and
checks their keys against `defaults.json` without loading a model. A wrong or
missing text never changes what a tool does. A small plugin may leave the file
out and then has no texts; a file that is there is checked.

## Configuration precedence

A setting has its value from up to three places. The project counts before the
project type, and the project type before the tool:

```text
Example: how many parts does find_fact read at most?

3. The project        profile.ini                  [tool.find_fact]
   Settings → Tools                                max_model_calls = 120
        │ not set
        ▼
2. The project type   project_types/<type>.json    "tool": {"name":
   intent fact_finding                               "find_fact",
        │                                            "max_model_calls": 200}
        │ not set
        ▼
1. The tool           find_fact/defaults.json      "SETTINGS": {
   always has a value                                "MAX_MODEL_CALLS": 200}

The first value from above counts: here 120.
```

The tool checks the value in every place. A setting that differs between the
intents of a project type, such as the template of a report, cannot be changed
for a project.
[Configuration](configuration.md#tool-configuration-and-resources) owns these
layers: how they are saved, reset and checked.

The other sections of `defaults.json`, such as `ESTIMATES` and `MODEL_CALLS`,
exist only in the file of the tool: neither a project type nor a project can
change them. The file is read once, so restart KíLín or the notebook after
editing it. Broken JSON and a value that is missing, unknown, of the wrong type
or out of range are refused; they never change a tool silently. Exact values
and ranges are in the README of the tool and in its `_configuration.py`.

## Tool retrieval and settings

`ToolContext.rank(query)` gives the complete hybrid ranking of the original
passages. `ToolContext.retrieve(RetrievalRequest(...))` is an optional service
for tools that find documents by their source cards and need limited evidence.
A `RetrievalRequest` (`kilin.retrievals.requests`) has the strategy, explicit
`EvidenceLimits`, the scope, optionally a comparison and the kinds of cards;
the `RetrievalResult` has original passages, the paths of the selected sources,
and the coverage. Retrieval calls no answering model, and a tool does not get
the limits of an intent that answers from a search.

`ToolContext.card(path)` is optional too. It gives the fields of a source's
valid cards by name: metadata (`title`, `authors`, `year`, `venue`,
`identifiers`) and statements (`abstract`, `aim`, `methods`, `findings`,
`limitations`, ...), or `None` when the source has no valid card or the context
has no cards. It reads the cards made at indexing and calls no model, so a tool
can describe a document without a summary of its own. A card is written by a
model: it can help to find a passage, but it is no evidence.

`suggest_reference` uses both ways, by its setting
[`DISCOVERY_STRATEGY`](../kilin/tools/suggest_reference/README.md#settings).
That a paper is found does not mean that it supports the statement: the tool
judges it from its original passages, which it ranks separately.

A tool finds the documents that a question means in the same way as an ordinary
answer: by path, by description, or because an earlier turn was about them,
before any passage is ranked. An unclear or unavailable document leads to a
question to the user and not to a wider search. Tools keep their own rules on
roles, on how much they read, and on whether they read one document or several.
The name of a file in `outputs/` is never taken for a source. That a source is
selected does not mean that all of it was read, or that it supports a claim.

## Creating a tool

Follow the [checklist](extension_interfaces.md#implementing-a-built-in-tool)
for the parser, the runner, the descriptor, the intent of a project type, the
packaging and the tests. The layout and the boundaries above belong to it. A
tool that needs files in the project declares them; it does not copy them. Its
settings, its results and its cost belong in its own README, not in a second
manual of all tools.

## Behavioral instructions for tools

A project type, and the user, can tell KíLín how to answer: the system prompts
of the project and of the intent. The coordinator puts them together once for
each question. Direct answers use them. A tool decides for each model call: a
call that writes text for the user takes them, and a call that finds something
keeps only its own system prompt.

~~~python
notes = context.ask_model(notes_system, notes_prompt, None)
answer = context.write(context.instruct(system), prompt, None)
~~~

`context.instruct` puts the text of the project and of the intent before the
tool's own system prompt, with an instruction to keep the format that the tool
needs. It calls no model, and it changes neither the request, nor the answer
guidance, the generation settings, the parsers or the checks of evidence. Use
it once for a system prompt, and before the tool measures the prompt.

A final answer from evidence can also take the
[conditional instructions](PROJECT_TYPE_SCHEMA.md#conditional-instructions) of
the project:

~~~python
system = context.instruct(
    system,
    source_count=len(citable_source_paths),
    incomplete_coverage=True,
)
answer = context.write(system, prompt, None)
~~~

Count the files that the evidence of this prompt comes from, not all selected
files and not the turns. `source_count=0` means that nothing can be cited;
without it, no conditional instruction is used. Say when the documents were not
read completely, or when this is not known. Do not give these instructions to a
call whose reply the tool reads, only because it is about evidence.

| Take the instructions | Keep their own system prompt |
| --- | --- |
| The final answer | Notes on a document and checks of it |
| Report sections, headlines and their repairs | Condensing notes, choosing documents or references |
| The explanation of a source | Grammar and style findings, the description of a document |
| The rewrite of a sentence | Routing, choosing terms, judging whether evidence is enough |
| | Copying passages, checking references, choosing item numbers, sorting |

Why the right column stays alone: the instructions of a project say how to
answer. A small model applies them to the reading as well. It merges separate
facts into one note per topic, copies passages until its limit, wraps the word
for an empty part in a bullet, or reports correct wording as an error. Later
calls read these replies as data, so what is lost there is lost. Put criteria
for the reading into the question or the template of the report.

Without instructions, as in a context made by a test, `context.instruct`
returns the tool's prompt unchanged. A tool never reads the configuration of
the project itself, and never puts text from a source into a system prompt. Its
parsers and checks still decide: an instruction cannot guarantee what a model
does.

The instructions count as part of the prompt when the automatic length of a
reply is worked out. A length that the user set stays as it is. The limits for
passages and batches count only passages, not the whole prompt; the limit on
characters of `writing_check` and the measured work of `project_summary` count
the instructions too.

### Compact chat context: direct answers only

The setting for compact chat context adds excerpts of the chat only to direct
answers, after the history is chosen and the memory is read. Tools never get
them: not in `ToolRequest.text` or `ToolRequest.earlier`, not through
`context.instruct`, and not in any model call. Excerpts in the final text of a
tool would need a place and a limit of their own.

| Tools and services | Why their model calls get no excerpts |
| --- | --- |
| `batch_review`, `find_fact`, `paper_overview`; `document_notes` | Notes and answers stay with the document, its citations and the size that the tool checks. |
| `project_summary`, `generate_paper_summary`; `report_headlines` | A report keeps its structure and exact selection, and pays each addition once per document. |
| `writing_check` | It checks this document, and the tool reads its replies. |
| `show_source` | It explains this source. |
| `batch_classify`, `filter_results`, `find_passages`, `scan_and_list` | The tool reads the replies as numbers, labels or terms. |
| `reference_check`, `suggest_reference`; `claims` | An excerpt of a chat is no evidence. |
| `choose_document`, `group_reading`, `search_sources`, `mentions`, `term_filter`, `enough_evidence` | Which source may be read is decided separately. |
| `assistant_guide`, `project_inventory` | They do not call the answering model. |

`ask_model`, `write`, `ask_router`, `ask_check` and `ask_judge` therefore work
the same with and without this setting, also for tools of the user. The router
and the summary of an answer are independent of it as well.

## Generation settings for tools

A tool calls models through its context. Internal judgments and the text for
the user are kept apart; both use the active answering model, its temperature
and the length that the user allows. The code is in `tools/_model_calls.py`,
`answering.side_reply()` and `RAGSession._run_tool()`.

| Service | Thinking | What the tool gets |
| --- | --- | --- |
| `ToolContext.ask_model` | `MODEL_CALLS.THINKING` of the tool | The reply without thinking. Completed thinking is shown and saved separately. |
| `ToolContext.write` | As in the chat | The whole reply with its thinking, which is also streamed to the user. |
| `ToolContext.ask_router` | Never | The reply of the router model, which does not depend on the tool's policy. |
| `ToolContext.ask_check` | Never | A short yes or no of the answering model. |
| `ToolContext.ask_judge` | Never | The same of the larger one of the answering model and the router model. |

These calls do not change the conversation or the settings of the chat, and
their replies are not turns of it. The model has to support the switch for
thinking; if it does not, a policy cannot make it obey.

A reply that keeps repeating itself is
[stopped](model_management.md#repetition-detection), whichever of the first two
services asks for it. A tool declares `repetitive_replies` if the replies to its
own requests (`ask_model`) repeat themselves rightly; of the shipped tools only
`batch_classify` does.

Every sampled call of a turn gets its
[seed](model_management.md#seeds-of-projects-and-turns) from the chat session,
whichever service makes it. `ToolContext.rng` starts from the same turn's seed
and serves everything else that a tool chooses at random; of the shipped tools
only `assistant_guide` uses it. If a tool drew from it, the answer's
`parameters.random_choices` is true, and the app shows the seed. The rules for
tools are in
[Plugin authoring](PLUGIN_AUTHORING.md#give-the-same-answer-again). Two tests
apply them to all shipped tools: one reads
[their code](../tests/kilin/tools/test__architecture.py) for random numbers,
clocks, models and network access, the other
[runs each tool twice](../tests/kilin/tools/test__repeatability.py).

### Internal thinking policy

A tool that calls the answering model for its own work has a `MODEL_CALLS`
section in its `defaults.json`. `assistant_guide`, `project_inventory` and
`scan_and_list` have none, because they do not call it. A tool of the user may
leave out the section or the whole file, and then its calls do as the chat
does. A section that is there is checked:

```json
{
  "MODEL_CALLS": {
    "THINKING": "inherit"
  }
}
```

This is an excerpt, not a complete `defaults.json`. `THINKING` can be
`inherit`, `on` or `off`, applies to `ask_model`, and is the only key. Thinking
is never switched by the length of a reply. Tools whose replies are numbers,
labels or notes can switch it off without changing the chat. After a change of
the packaged value, restart KíLín or the notebook.

### Output-limit resolution

The length that the user allows applies to **each call**. It includes thinking
and the final text, and follows the `generation_settings` of the question. It
is no target for the length of a text, and no budget for the whole run. The
sizes of passages, batches and parts, and the limits on words in a template,
are something else.

1. A call with thinking uses the full allowance, and ignores a smaller limit of
   the tool.
2. A call without thinking and without a limit of the tool uses it too.
3. A call without thinking and with a limit of the tool uses the smaller of the
   two. It can never exceed what the user allows.

When the user sets no maximum (`None`), the length follows from the model and
its context; a limit of the tool still applies to a call without thinking. A
limit is a positive integer. What the user sets is neither rounded nor raised.

Use `None` for analysis, explanations, notes, report sections, judgments and
lists of any length. A small limit is only for a really short reply. The report
tool has two, `WRITING.HEADLINE_TOKENS` and `WRITING.REFERENCES_TOKENS`, which
apply only without thinking; see its
[README](../kilin/tools/generate_paper_summary/README.md).

The router has limits of its own, whatever the user allows in the chat: for
choosing an intent or a document, for naming terms, topics, categories or a
statement, and for the title of a conversation. They belong to the
[answering defaults](package_defaults.md#answering--routing-and-conversation-heuristics),
to the shared services, or to the GUI. Do not make a common limit out of them.
The values `*_REPLY_TOKENS` in `ESTIMATES` are only estimates, and rough ones
with thinking.

### Completion, display and accounting

A call is not repeated because of its length limit. There are two exceptions:
the core repeats an internal call
[once without thinking](answering_pipeline.md#model-output-completion-and-bounded-recovery)
when its thinking used up the allowance, and the shared reading notes read a
part
[again in halves](#reading-a-document-part-again-in-halves).
`write`, direct answers and the router are never repeated. All attempts count
toward the actual usage, while plans and `model_calls` count requests.
`reference_check` also reports the attempts of each stage as `model_attempts`.

Thinking is removed before a tool reads a reply. After each completed call it
is shown to the user, without the reply itself, and saved before the tool's
answer. A failed or cut reply is kept for diagnosis; it is never read by a
parser and never shown as completed thinking. The summary of the tool has
`internal_generation.policy` and `internal_generation.calls`, with requested
thinking, limits, attempts and how each call ended; the traces of the model
have the effective allowance. See
[trace records](trace_recording.md#recorded-data).

### Validation of customized tool configuration

The settings of a tool are the keys of its `SETTINGS`, in lowercase. An unknown
or invalid one is refused. There are no settings for the length of replies:
`answer_tokens`, `note_tokens` and `section_tokens` are not accepted, neither
in an intent nor in uppercase in `SETTINGS`. The names can differ between
tools: `reference_check` has `max_checked_claims` and no `max_model_calls`.
Neither the reading of sources nor saved answers have to be redone after a
change.

## Shared reading notes

`batch_review`, `find_fact` and `generate_paper_summary` read a document part by
part and write notes that cite its passages (`take_notes()` in
`kilin/tools/_shared/document_notes.py`). The three rules below hold for all of
them. `find_fact` asks for them in its own words, and enters them into
[a record of each file](../kilin/tools/find_fact/README.md#the-record-of-a-file).
`project_summary` has notes of its own.

A part without anything to note gets the reply `NOTHING`. A bullet in front of
it, small letters and a full stop do not matter. A tool can recognize the same in
other words: `find_fact` also takes "The price is not mentioned in this part".
Any other reply without a cited passage is unusable, and the part counts as
[not read](#partial-tool-completion).

### Reading a document part again in halves

Reading notes grow with the text they cover, so a dense part can reach the
output limit where its halves do not. A model that is
[stopped because it repeats itself](model_management.md#repetition-detection)
has often stayed with one passage and left out the others. In both cases, a part
of at least two passages is read again as two halves, and a half with the same
problem is halved once more, so a part adds at most six calls. They are new
requests on fewer passages, with the same citation numbers, and not a repeat of
the request that failed. The reply that was cut off is neither parsed nor
reused.

A part counts as read only when all its pieces are. If one fails, the whole
part is [incomplete](#partial-tool-completion), and the notes of its other
pieces are discarded. Unparseable notes, unfinished thinking or a backend error
are not read again. These calls come on top of the plan's reading parts and time
estimate, and outside `max_model_calls`, which limits the planned parts.
`tool.part.halved` records each halving with its reason, and the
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
comparing its words, as for [missing citations](answering_pipeline.md#missing-citations):

- The cited passage lacks the note if it does not contain at least half of its
  distinctive words and all of its numbers. Otherwise nothing changes.
- The note then gets another passage of the same part that does contain them,
  and at least a quarter more of the words than the cited one. Among equally good
  passages, the nearest one is chosen.

Notes that cite several passages, and notes that match no passage, stay as they
are. `tool.part.notes` gives the number of corrected notes as `moved_citations`,
only if there are any; its `raw` reply stays as the model wrote it.

A note of `find_fact` can begin with a subject in the words of the question,
"exposure time: 37 ms". They can stand in a passage without the fact, so only
what is stated about the subject is
compared. If that is short, such as "37 ms", the subject is compared as well,
and the other passage has to contain all of the statement. The summary of the
tool has the number of corrected findings.

The comparison sees words, not meaning. If a note rewrites its passage in other
words and another passage about the same thing uses the words of the note, the
number can move although it was right. Of 81 corrections checked by hand, this
happened once.

## Partial tool completion

A tool that works on independent items can catch `IncompleteModelResponse` for
one of them, keep the checked results of the others, and return them with the
shared `partial_result`. The
[completion contract](answering_pipeline.md#independent-work-and-partial-results)
owns what the status means, what happens to work that depends on a failed part,
how such an answer is used later, and when a partial report is saved. A tool
must not repeat a failed call, read a cut reply, or treat an item that was not
judged as a negative result. Reading a part
[again in halves](#reading-a-document-part-again-in-halves)
belongs to the shared `take_notes`; use it instead of a loop of your own.

The usual checks of evidence and templates still apply, and so does
[Generated output safety](#generated-output-safety): a partial report never
replaces a complete one.

## Generated output safety

A tool writes files with `kilin/tools/_shared/outputs.py`, into the `outputs/`
folder of the project. A name is a single file name that every system accepts.
Absolute paths, `..`, path separators and device names of Windows are refused.
An existing file or symbolic link is never overwritten: a name that is taken
gets the next number.

A Markdown report and its PDF are first written to a hidden file that the tool
creates for itself in `outputs/`. The complete file then gets its name in one
step, by a hard link that never replaces a file. Where the file system has no
hard links, it is copied to a file that must not exist yet; this cannot
overwrite anything either, but it is not a single step. The hidden file is
removed in every case. A tool must not look for a free name and then open it
for writing.

The PDF callback gets the path of the hidden file, **not** the later name. It
may replace the content of this file; only the tool gives the report its name.
If the PDF fails, the saved Markdown report stays.

## Change impact and verification

The services of the context keep changes of the model policy out of the tools.
Before changing them, look at `ToolContext`, `_model_calls.py`, `side_reply`
and `RAGSession._run_tool` together, and then at what each tool reads from its
replies. A new limit, repetition or model call changes what a user pays and
what an answer contains; it is not merely a cleanup.

Run [model-call policy tests](../tests/kilin/tools/test__model_calls.py),
[budget inheritance](../tests/kilin/test_rag__tool_budgets.py),
[thinking capture](../tests/kilin/test_rag__tool_thinking.py),
[bounded recovery](../tests/kilin/test_rag__tool_recovery.py),
[partial results](../tests/kilin/tools/test__partial_recovery.py),
[repeated runs](../tests/kilin/tools/test__repeatability.py) and
[output publication](../tests/kilin/tools/_shared/test_outputs.py), and the
tests of the tools concerned. The tests of the shared modules are under
`tests/kilin/tools/_shared/`; the PDF writer is checked with the GUI. A tool
must stay useful without Qt.

## Related

[Extension interfaces](extension_interfaces.md),
[Configuration](configuration.md), [Answering pipeline](answering_pipeline.md),
[Project workspaces](project_workspaces.md).
