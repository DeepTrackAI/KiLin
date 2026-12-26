# Modular tools in KíLín

## Ownership and boundaries

KíLín's bundled tools are Python subpackages under `kilin/tools/`.
The registry (`kilin/tools/_registry.py`) discovers distribution and user
packages exposing
a `PLUGIN` descriptor, validates their contracts and binds each descriptor
to its observed package root. The descriptor connects a stable tool identifier
to `parse_settings`, `run` and optional hooks such as `workspace_resources`. Project-type JSON may
select and configure registered tools, but cannot load arbitrary code.

Each bundled tool owns its implementation, its validated packaged
`defaults.json`, and its local `README.md`. When a tool needs packaged templates, those
resources also live in its package. The workspace planner rejects files
outside their declaring tool package. Only the configured resources are
installed into new project workspaces. The core always creates the
`templates/` folder, including when the selected tools have no templates.
Declared template files are installed under `templates/<registered_tool_name>/`.
Each tool owns its formats and validation rules.

The following files and directories form private infrastructure rather
than tools callable by project types:

- `_contract.py`: request, context, result, and validation contracts.
- `_registry.py`: controlled registration and tool selection.
- `_defaults.py`: cached, defensive loading of tool-owned JSON files.
- `_shared/`: reusable source-processing, conversation, planning, and
  output services. Shared algorithms never import executable tool packages.

Do not import one executable tool to reuse an implementation detail from
another. Extract the reusable operation into a private `_shared/` module
with its own tests. Tool packages may import private shared services,
but shared infrastructure should not depend on a tool's configuration.

## Standard tool layout

```text
kilin/tools/example_tool/
    __init__.py        # PLUGIN descriptor and documented exports
    tool.py            # Settings dataclass, parser, runner
    _configuration.py  # Strictly validate defaults on import
    defaults.json      # Tool-owned settings and internal parameters
    settings_info.json # Descriptive metadata for settings
    languages/         # Words it recognizes and texts it writes, by language
    README.md          # Explanation of every default
    templates/         # Only when this tool ships resources
```

The reference `generate_paper_summary` tool additionally has a private
report-template parser and a pure report HTML formatter. Qt-based PDF writing
remains an optional private GUI adapter (`kilin/gui/_report_pdf.py`), passed
to the tool as a callback. The tool does not import the GUI, and it
saves validated Markdown even without a PDF backend. Other tools can add private
modules as needed.
All registered built-in tools use packages, not flat `.py` modules. New
packages are discovered without editing a central implementation list.
User packages follow the same descriptor contract; see the
[plugin API](PLUGIN_API.md#user-storage-discovery-and-validation) for their
storage, validation, trust boundary and restart requirements.
The words that a tool recognizes in a message or a document, and the texts that it
writes without a model, stand in `languages/en.py` and not between the code; see
[Languages](languages.md). A tool without any needs no such folder.
Use relative imports for package-local modules. The
[public plugin API](PLUGIN_API.md) defines the descriptor and optional files. Use
their documented package exports.

## Generated output safety

Tools that create files use the private shared output service in
`kilin/tools/_shared/outputs.py`. Names must be single, portable basenames;
absolute paths, parent traversal, path separators, and Windows device names
are rejected. Existing filenames and symbolic links are not overwritten.

Markdown and optional PDF reports are written to exclusively created,
hidden staging files inside the project's `outputs/` directory. Complete
files are preferably published through an atomic, no-replace hard link.
Where the filesystem cannot create hard links, an exclusive-create copy
preserves the no-overwrite guarantee, though the copy is not atomic. If a
name is already occupied, the next numbered name is used. Staging files
are cleaned up on both success and failure. Tool writers must not choose
a free name and open that path for ordinary truncating output.

The PDF callback receives a staging filename, **not** the eventual public
filename. A renderer can replace the temporary file's contents; only the
tool publishes the finished report. If PDF rendering fails, the saved
Markdown report remains available.

## Tool-owned settings information

Every existing bundled tool supplies a `settings_info.json` next to its
`defaults.json`. The metadata contains the descriptive `title`, `summary`
and `description` of **each public key in `SETTINGS`**, with lowercase
keys matching the normalized names returned by the tool-settings API.
It does not contain default values, validation policy or UI-specific help
markup. The core resolves this metadata through
`kilin.get_tool_settings_info(tool_name)` and includes it in the complete
`kilin.get_settings_info()` catalog. Core validation verifies the
metadata keys against the tool's `defaults.json` without loading a model.
Unknown or invalid descriptions are not used by tool execution and cannot
change a tool's behavior. Future interfaces can consume the same metadata. A minimal plugin may omit
the help file; the metadata interface then returns an empty mapping. Supplied
metadata remains subject to validation.

## Configuration precedence

A tool's effective settings are resolved before `run()` through the
[configuration layers](configuration.md#tool-configuration-and-resources).
That page owns packaged/intent/project precedence, `[tool.<name>]`
persistence, reset behavior and the restriction on differing per-intent
values. The tool remains responsible for validating all accepted settings.

Internal sections such as `MODEL_CALLS` and `ESTIMATES` are tool-owned,
process-cached resources, not settings that a project can override. Their
exact values and constraints belong in the tool's README and
`_configuration.py`. Invalid JSON or missing, unknown, mistyped or
out-of-range values must fail validation rather than change policy silently.

## Retrieval evidence budgets and tool-owned limits

Source-first retrieval budgets (`max_sources`, `passages_per_source`,
`max_passages`, `evidence_tokens`, `coverage`) belong to an ordinary
model-answering intent's `retrieval` object in its project-type JSON.
They are not generic tool inference limits. An intent with a `tool`
executes the registered tool in place of the ordinary answer pipeline;
its own validated `part_tokens`, batch sizes, number of model calls,
confirmation policy and other exposed settings apply instead.

Tools can reuse the pure `kilin.retrievals.evidence_budget.EvidenceLimits`
and `allocate_evidence` functions for **their own** source/passage limits,
but must explicitly expose, validate and document any such settings in
their own tool package. Existing tools do not silently inherit source-first
budgets.

See [Source-first configuration and coverage](retrieval_pipeline.md#per-intent-source-first-configuration)
for exact accepted values, limits, estimate semantics, and coverage notices.

## Tool retrieval and settings

`ToolContext.rank(query)` remains a complete hybrid ranking of original
chunks. For tools needing source-card discovery and answer-ready bounded
evidence, `ToolContext.retrieve(RetrievalRequest(...))` is an optional
service. `RetrievalRequest` from `kilin.retrievals.requests` contains the
strategy, explicit `EvidenceLimits`, source scope, optional comparison, and
optional registered card-kind filter; `RetrievalResult` contains original
chunks, selected source paths, and coverage metadata. No answering model is
called by retrieval. Tools do not automatically inherit the ordinary
question-answering intent's evidence budgets.

`ToolContext.card(path)` is optional too: it returns the fields of an
indexed source's valid cards by name, the metadata (`title`, `authors`,
`year`, `venue`, `identifiers`) and statements (`abstract`, `aim`,
`methods`, `findings`, `limitations`, ...), or `None` when the source has
no valid card or the context has no cards. It reads the cards built at
indexing and calls no model, so a tool can describe a document (its
field, aim and main findings) without a summary call of its own.

For `suggest_reference`, the tool-local `SETTINGS` values in
`defaults.json` define `DISCOVERY_STRATEGY` (default `hybrid`) and
`DISCOVERY_TOKENS` (default `8000`). The project-type intent's `tool` object
may override these settings, followed by saved project `[tool.name]`
settings. When `source_first` is explicitly selected, candidate papers
are source-ranked using scientific-paper cards where present. The tool
continues to verify claims against separately ranked original passages in
its verification view. Each ranking operation is constrained by its own
resolved membership; matching formatted-query embeddings are reused across
bound views within the operation. Candidate selection does not establish
scientific support. `FILES`, `PASSAGES`, and `PASSAGE_TOKENS` determine how
many papers are judged and how much content is selected for each judgment.

Documentary tools share the same operand resolution as ordinary RAG:
identification of explicit paths, descriptions and earlier documentary
references precedes retrieval. Ambiguity or unavailable explicit inputs
produces a clarification rather than an unrestricted search. Tools retain
their operation-specific role policies, selection budgets and reading
strategies, including single-document versus multi-document operations.
Output filenames remain separate from documentary input operands.
A selected source does not imply that every passage was read or that the
source supports the claim.

## Creating a tool

Follow the [registration and extension checklist](extension_interfaces.md#implementing-a-built-in-tool)
for the parser, runner, descriptor, project intent, packaging and tests.
The layout and shared-service boundary above remain part of that contract.
A tool needing workspace files declares resources; it does not copy them
from a GUI handler. Tool-specific parameters, outputs and confirmation cost
belong in its own README rather than in a second global tool manual.

## Behavioral instructions for tools

The coordinator resolves the effective project and selected intent system
prompts once per request, including saved overrides. Direct answering uses
the same composition as before. In a tool, opt in explicitly at each model
call that writes text for the user, and leave the calls that find something
on their own system prompt:

~~~python
notes = context.ask_model(notes_system, notes_prompt, None)
answer = context.write(context.instruct(system), prompt, None)
~~~

The helper preserves the original task system prompt and places it after
the project and intent text, with an explicit instruction to retain required
technical output formats. It does not change the user prompt, inherited
answer guidance, generation settings, parsers, or evidence checks. Compose
only once per system prompt, before any operation-owned prompt-size check or
actual prompt-work accounting. No additional inference is required.

For final evidence-based prose, tools may also opt into configured
conditional instructions using call-local facts:

~~~python
system = context.instruct(
    system,
    source_count=len(citable_source_paths),
    incomplete_coverage=True,
)
answer = context.write(system, prompt, None)
~~~

Count distinct physical paths actually represented by citable material
in the final prompt, not all selected files or conversation turns.
`source_count=0` means no citable sources; omitting it (the default)
means conditional instructions are not applied. Report incomplete or
unestablished original-document coverage explicitly. Do not opt
structured intermediate outputs into final-answer citation prose merely
because they refer to evidence. See the
[conditional instructions schema](PROJECT_TYPE_SCHEMA.md#conditional-instructions).

Use this for the final answer or synthesis, report prose (including
headlines and repairs), source explanations, and rewrites. Leave reading
notes, per-document notes and checks, note condensation, grammar and style
findings, routing, term/document selection, evidence sufficiency, literal
extraction, reference verification, numeric item selection, and other
operational classifications on their original isolated prompts. A tool may
do both kinds of work. For instance, a report's reading notes and
bibliography selection stay isolated while its sections are composed, and a
writing check's document brief and findings stay isolated while a requested
rewrite is composed.

The project and intent text says how to answer. A small model can apply it to
the extraction itself, merging separate facts into one note per topic,
transcribing passages until the output limit, wrapping the `NOTHING` sentinel
in a bullet, or reporting correct wording as an error. Later calls read those
replies as data, so what is lost there cannot be recovered. A project's own
instructions therefore shape what a tool writes, not what it notes or flags;
put reading criteria in the question or the report template.

In a standalone context without request instructions, the helper returns the
local prompt unchanged. Do not fetch project configuration from a tool or
insert untrusted source material in the system prompt. Local output
contracts remain enforced by the existing deterministic parsers and
validators; prompt composition alone cannot guarantee model adherence.

The full composed system prompt is tokenized with the other model messages.
Auto generation allowances therefore include the added tokens. Explicit
numeric output allowances retain their existing policy (not clamped to
context metadata). Passage and batch limits are still evidence/content
limits, not whole-model-context guarantees. Where a call is composed, writing
check's hard combined-character limit and project summary's actual
prompt-work counter include the added instructions.

### Compact chat context: direct answers only

The project-wide compact chat context setting applies exclusively to direct
answers composed by RAG after history selection and memory retrieval.
It does not change `ToolRequest.text`, `ToolRequest.earlier`, the existing
instruction helper, a model callback's messages, or any tool-owned size
check. Substantive tool synthesis and writing are also excluded: introducing
excerpts there would require a separate tool-specific placement and budget
contract. The existing conditional final-answer guidance is likewise not
propagated into tool-owned prompts by this feature.

The callback audit covers the following model consumers. In every case
the existing call and prompt are retained:

| Consumers | Existing purpose | Why no compact excerpts |
| --- | --- | --- |
| `batch_review`, `find_fact`, `paper_overview`; shared `document_notes` | Intermediate document reading and final synthesis | Preserve document-local reasoning, citations and tool-owned size checks. |
| `project_summary`, `generate_paper_summary`; shared `report_headlines` | Document notes, key-document selection, report synthesis, headlines and repairs; reference selection | Protect report structure, exact selection and repeated document-call costs. |
| `writing_check`, including `_review` | Document brief, review, writing suggestions and repair | Keep technical output contracts and current-document scope. |
| `show_source` | Source-specific explanation | Preserve source identity and scope. |
| `batch_classify`, `filter_results`, `find_passages`, `scan_and_list` | Classification, ordered filtering, topic/passage extraction and optional router term selection | Preserve structured/operational contracts. |
| `reference_check`, `suggest_reference`; shared `claims` | Claim focus, literal extraction, matching and evidence verification | Excerpts are not documentary evidence. |
| Shared `choose_document`, `group_reading`, `search_sources`, `mentions`, `term_filter`, `enough_evidence` | Source selection/reformulation, term selection and evidence sufficiency | Preserve source authorization and isolated router/check calls. |
| `assistant_guide`, `project_inventory` | Operations without the answering model | No new model work is introduced. |

The coordinator's `ask_model`, `write`, `ask_router` and `ask_check`
adapters retain their existing settings, language inputs, cancellation and
completion handling. Custom tools receive exactly the same host contract.
Routing and the existing per-answer router summary also remain independent
of compact context. These boundaries prevent optional continuity data from
being injected implicitly into machine-readable inputs or multiplied by
per-document and per-chunk calls.

## Generation settings for tools

The implementation owners are `tools/_model_calls.py`,
`answering.side_reply()` and the adapters in `RAGSession._run_tool()`.
The policy separates internal judgments from final visible writing while
preserving the active answering model, temperature and user allowance.

| Adapter | Thinking policy | Returned and displayed text |
| --- | --- | --- |
| `ToolContext.ask_model` | Tool-owned `MODEL_CALLS.THINKING` | Returns thinking-free text for parsers; completed thinking is captured separately for display and persistence. |
| `ToolContext.write` | Inherits the active session setting | Streams and returns the full user-visible reply, including thinking. |
| `ToolContext.ask_router` | Separate deterministic, nonthinking router policy | Isolated router reply; not controlled by the tool's answering-model policy. |

Side calls supply isolated messages and immutable per-call settings. They
do not mutate conversation history or configured thinking preferences, and
their replies are not inserted as extra persistent conversation turns. Models
still need to support the existing template control; a policy request does not guarantee
that an unsupported model obeys it.

Every sampled call of a turn gets its [seed](model_management.md#seeds-of-projects-and-turns)
from the chat session, whichever adapter makes it. `ToolContext.rng` starts from
the same turn's seed and serves everything else that a tool chooses at random;
of the shipped tools only `assistant_guide` uses it. If a tool drew from it,
the answer's `parameters.random_choices` is true, and the app shows the seed.
The rules for tools are in
[Plugin authoring](PLUGIN_AUTHORING.md#give-the-same-answer-again). Two tests
apply them to all shipped tools: one reads
[their code](../tests/kilin/tools/test__architecture.py) for random numbers,
clocks, models and network access, the other
[runs each tool twice](../tests/kilin/tools/test__repeatability.py).

### Internal thinking policy

Bundled tools that make internal answering-model calls declare a
`MODEL_CALLS` section in their packaged `defaults.json`. The deterministic
`assistant_guide`, `project_inventory` and `scan_and_list` tools omit it
because they do not call the answering model. A plugin may omit this
section or the entire file; any internal calls then inherit the active
session. When supplied, the section must satisfy the same strict validation:

```json
{
  "MODEL_CALLS": {
    "THINKING": "inherit"
  }
}
```

This is a valid excerpt, not a complete replacement defaults file.
`THINKING` accepts `inherit`, `on` or `off` for internal `ask_model` calls.
There is no short-reply threshold or token-based thinking switch, and `write`
is unaffected. See each tool's README/defaults for its chosen policy: the
selection tools and document-processing tools can deliberately opt out of
thinking for machine-readable requests without changing the user's main
session. Changing the packaged policy requires a process/kernel restart.

### Output-limit resolution

The allowance is **per call**, includes thinking and final output together,
and incorporates the active per-question `generation_settings`. It is not
a target prose length or an aggregate allowance for a complete tool run.
Input passage/batch/reading budgets and report-template word limits have
different purposes.

1. A thinking call uses the active session maximum, ignoring a local cap.
2. A nonthinking call without a local cap also inherits that maximum.
3. A nonthinking call with a cap uses the smaller of that cap and the
   session maximum. It cannot silently raise the user's selected maximum.

With a session maximum of `None`, inherited calls keep the backend/context-
derived budget; an explicit nonthinking local cap still applies. Caps must
be positive integers, excluding booleans. User limits are not rounded or
restricted to powers of two, and no minimum generation length is imposed.

Use `None` for ordinary analysis, source explanations, document notes,
report sections, reference judgments and variable-length selection lists.
A small cap is reserved for genuinely short metadata. The report tool's
`WRITING.HEADLINE_TOKENS` and `WRITING.REFERENCES_TOKENS` are such exceptions:
they apply only when thinking is off and are documented in its
[README](../kilin/tools/generate_paper_summary/README.md).

Router intent decisions, document selection, term/topic extraction,
category/statement extraction and GUI conversation titles have separate
nonthinking limits; they are not capped by the answering session's maximum.
Their owners are the [answering defaults](package_defaults.md#answering--routing-and-conversation-heuristics),
shared tool services and the GUI title helper. Do not copy these limits into
a new universal tool budget. A tool's `ESTIMATES.*_REPLY_TOKENS` values are
planning estimates only, particularly approximate when thinking is enabled.

### Completion, display and accounting

Output-limit resolution itself never retries a call. The core's separate
[completion and recovery contract](answering_pipeline.md#model-output-completion-and-bounded-recovery)
permits one narrowly eligible internal thinking recovery; it excludes final
streaming `write`, direct answers and routers. Both attempts count toward
actual usage, even though planning and existing `model_calls` counters count
logical requests. The shared reading notes can also read a part again
[in halves](answering_pipeline.md#reading-a-document-part-again-in-halves),
which adds calls in the same way. The reference checker additionally samples the
adapter's attempt count around each verification request, reporting
`model_attempts` by stage; other tools are unchanged.

Successful internal replies are stripped of thinking before tool parsers
consume them. The coordinator emits captured thinking after each completed
call, not the intermediate structured reply, and saves it before the tool's
composed answer. Failed/truncated text remains diagnostic, never parser
input or successful thinking displayed to the user. `write` retains the
full streamed reply. The tool summary records `internal_generation.policy`
and `internal_generation.calls` with requested thinking, caps, attempts and
completion status; model traces record the effective allowance. See
[trace records](trace_recording.md#recorded-data) for diagnostic ownership.

### Validation of customized tool configuration

Use the documented tool-specific `SETTINGS` keys for customized intent
settings. Output allowances inherit the active session as described above;
`answer_tokens`, `note_tokens` and `section_tokens` are not accepted as
intent settings, nor are their uppercase equivalents in packaged
`SETTINGS`. Unknown or invalid settings fail validation.

`reference_check` accepts `max_checked_claims` as its claim limit, not
`max_model_calls`. Other tools may define their own `max_model_calls`
settings; consult each tool's configuration documentation.

`MODEL_CALLS` accepts only `THINKING`. Internal estimate groups must match
the owning tool's validated defaults. They do not set generation limits;
use the active session settings and the documented output-limit policy.
Restart the process/kernel after editing packaged defaults. These settings
changes require neither source reindexing nor rewriting saved answers.

## Partial tool completion

A tool may catch `IncompleteModelResponse` at an independent item boundary
and retain checked successes using the shared `partial_result` helper. The
[completion contract](answering_pipeline.md#independent-work-and-partial-results)
owns status meanings, dependency failure, history reuse and partial-report
publication. Tools must not add another generation retry, parse truncated
text or turn an unassessed item into a negative finding. Reading a document
part again [in halves](answering_pipeline.md#reading-a-document-part-again-in-halves)
belongs to the shared `take_notes` service: use it rather than a loop of your
own.

Keep the normal evidence/template checks in that path. Output publication
still follows [generated output safety](#generated-output-safety); a partial
result does not authorize overwriting a completed report.

## Change impact and verification

The adapter boundary keeps model-policy changes out of individual tools.
When changing it, review `ToolContext`, `_model_calls.py`, `side_reply` and
`RAGSession._run_tool` together, then inspect each affected tool parser.
New caps, retries or model calls change user cost and completion behavior;
they are not merely implementation cleanups.

Run [model-call policy tests](../tests/kilin/tools/test__model_calls.py),
[budget inheritance](../tests/kilin/test_rag__tool_budgets.py),
[thinking capture](../tests/kilin/test_rag__tool_thinking.py),
[bounded recovery](../tests/kilin/test_rag__tool_recovery.py),
[partial results](../tests/kilin/tools/test__partial_recovery.py),
[repeated runs](../tests/kilin/tools/test__repeatability.py) and
[output publication](../tests/kilin/tools/_shared/test_outputs.py), plus the
affected tool's tests. Shared-service tests live under
`tests/kilin/tools/_shared/`; native PDF acceptance remains a separate GUI
check. Preserve a useful headless path without Qt.

## Related

[Extension interfaces](extension_interfaces.md), [Configuration](configuration.md),
[Answering pipeline](answering_pipeline.md), [Project workspaces](project_workspaces.md).
