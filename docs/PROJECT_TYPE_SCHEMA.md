# Project-type JSON schema (version 2)

For authors of project types: every field of the JSON file, its values, and what
holds without it. The [versioning policy](versioning.md) tells when the
generation of this schema is raised.

## Identity and compatibility

A project type is a single UTF-8 JSON object, not executable Python. It
selects source defaults, shared instructions, routing, retrieval, history,
conversation memory and optionally registered tools. Distribution definitions
live under `kilin/project_types/`; user definitions live under
`plugins/project_types/` in the user-level plugin directory returned by
`kilin.plugins.plugin_directory()`. Neither belongs to a workspace.

Name the file `<type-id>.json`. Its stem is the stable type identifier saved
in `profile.ini`. Type and intent IDs match `[a-z][a-z0-9_-]{0,31}`. Tool IDs
instead match `[a-z][a-z0-9_]*` and must match a Python package directory and
its `PLUGIN.name`. Distribution IDs take precedence over user conflicts.
Every definition must explicitly declare an independent SemVer 2.0.0
`version` (initially `"0.1.0"`) and integer `schema_version: 2`. Missing
or malformed declarations, unsupported schema generations, unknown fields
and duplicate JSON object keys are errors. Booleans are not accepted as
integers. Field names are case-sensitive.
The runtime parser, not a second schema implementation, is authoritative:
see [project_type.py](../kilin/project_type.py). Schema generation is
independent of the Python tool API and the application version.

## What a definition consists of

```text
literature.json                  the file name is the ID of the type
│
├─ which type it is              schema_version, version, display_name,
│                                description
├─ which files it reads          extensions, max_file_bytes,
│                                source_organization
├─ how they are indexed          capabilities, retrieval_instruction
├─ what every answer is told     system_prompt, conditional_prompts,
│                                answer_guidance, conditional_answer_guidance
├─ what counts from earlier      history, conversation_memory
├─ how a new project starts      generation
├─ what an empty chat shows      welcome_prompts, welcome_templates,
│                                suggestions, suggestion_templates
└─ intents                       one for each kind of question
   ├─ question_answering         answers with the project's documents
   │  ├─ when it is chosen       description, shortcuts, cues, requires,
   │  │                          needs_text; default_intent if none fits
   │  ├─ what it reads           retrieval, history, memory
   │  └─ what it is told         system_prompt, answer_guidance, thinking …
   └─ reference_check            leaves the answer to a tool
      ├─ when it is chosen       the same fields
      └─ tool                    its name, and settings that differ
```

An intent inherits what it does not set. The tables below have every field
with its accepted values and defaults.

## Required project-wide fields

| Field | Accepted value |
| --- | --- |
| `version` | Required independent implementation version, strict SemVer 2.0.0. |
| `schema_version` | Required integer schema generation, currently 2. |
| `display_name` | Nonblank text shown in the selector. |
| `description` | Nonblank text about the project, shown to the router. |
| `extensions` | Nonempty list of literal file suffixes starting with `.`; normalized to lowercase. A suffix does not implement a new source reader. |
| `max_file_bytes` | Positive integer size limit per source file. |
| `retrieval_instruction` | Nonblank task description for embedding queries. |
| `system_prompt` | Nonblank shared answer instructions. |
| `conditional_prompts` | Optional object of named system conditions (see below); absent means no project-wide conditions. |
| `conditional_answer_guidance` | Optional object of project-owned final-answer conditions (see below). |
| `history.exclude_disliked_answers` | Required boolean, excludes disliked answers from context without deleting history. |
| `conversation_memory` | Object with all five fields below, even when disabled. |
| `intents` | Nonempty object mapping intent IDs to their definitions, in routing order. |

`history.recent_turns` is optional (integer 0–100; defaults to
`PROJECT_TYPES.DEFAULT_RECENT_TURNS` in `kilin_defaults.json`, currently 2).
`history.compact_context` is an optional object with two optional keys:
`enabled` (boolean, default true) and `max_tokens` (integer 0–4096,
default 512). Missing fields inherit the corresponding packaged defaults.
Zero disables excerpts. The budget limits additional direct-answer prompt
tokens including provenance overhead; it does not replace full history,
memory or documentary evidence. The upper bound limits optional prompt
growth; the model context window may impose a tighter limit.

Conversation memory is distinct from recent or related turns and source
retrieval. The memory object accepts exactly:

| Field | Accepted values |
| --- | --- |
| `enabled` | Boolean. |
| `questions` | `all` or `none`. |
| `answers` | `none`, `selected`, or `all`. |
| `max_hits` | Integer 1–20; maximum distinct retrieved conversation turns, each with up to two eligible messages within `max_tokens`. |
| `max_tokens` | Integer 128–20000. |

## Optional project-wide fields

| Field | Accepted values and defaults |
| --- | --- |
| `default_intent` | One of the defined intent IDs; defaults to the first intent. |
| `answer_guidance` | Text; empty by default. |
| `source_organization` | Role vocabulary, default role, relation types and deterministic discovery declarations. See below. |
| `generation` | `thinking` (boolean), `temperature` and `thinking_temperature` (standard finite numbers from 0 to 2), and `max_new_tokens` (positive integer or null for Auto). Omitted fields inherit packaged profile defaults. Applies to new projects only. |
| `capabilities.code_graph` | `true`, `false`, or `"auto"` (default). |
| `capabilities.document_headers` | Boolean; default false. |
| `capabilities.source_cards` | Optional object with `enabled` (boolean, false), `kind` (snake-case identifier or null), `automatic` (boolean, defaults to enabled). |
| `welcome_prompts`, `suggestions` | Lists of nonblank strings, default empty. |
| `welcome_templates` | List of nonblank fill-in headings, default empty. |
| `suggestion_templates` | Object mapping known intent IDs to one nonblank template or a nonempty list of templates. |

Template placeholders are `{file}`, `{file2}`, `{topic}`, `{term}`, and
`{theme}`. Other placeholders or unmatched braces fail validation. Source-card
kinds must correspond to the available card-generation behavior when used;
this JSON field does not register a new card generator. The parser accepts
an identifier structurally, rather than importing a generator by name.

## Source organization declarations

`source_organization` declares a vocabulary, not assignments to individual
files. It is independent of intrinsic file eligibility, physical indexing,
source-card kinds and conversation memory. Both distribution and user types use the same declaration parser. New projects
capture the accepted vocabulary and exact type identity in the
[semantic source manifest](source_manifest.md); later changes to installed
defaults require explicit adoption. Deterministic discovery executes under
accepted settings. [Source views](retrieval_pipeline.md#source-views-and-operation-snapshots)
resolve accepted declarations for each search.

If the object is omitted, the neutral default is the single role
`unassigned`, the two generic relations, and no automatic rules. If supplied,
`roles` and `default_role` are required. The other fields are optional.

| Field | Accepted values and defaults |
| --- | --- |
| `roles` | Nonempty array of unique role IDs. |
| `default_role` | One of the declared roles; not inferred from file extension. |
| `relation_types` | Object mapping relation IDs to objects containing exactly `behavior`: `dependency` or `association`. Omitted defaults to the two generic relations. |
| `automatic_rules` | Array of objects containing exactly `id`, `detector`, `relation`, `mode`. Omitted defaults to empty. |

Role, relation and rule IDs match `[a-z][a-z0-9_-]{0,31}`. Case and whitespace
are not normalized. `attached_to` is always a directed `dependency`, from
the dependent file to its parent. `related_to` is always a symmetric
`association`, preserving both files' independence. Both are supplied even
when omitted and cannot be redefined with a different behavior. A role
alone does not grant access to a file or establish a scientific publication.

The closed detector registry currently accepts only `latex_bibliography`.
Its declared relation must exist and have `dependency` behavior. The rule
may name a custom dependency relation. Each detector can occur at most once
per vocabulary; duplicate rule IDs also fail validation. Rule mode `apply`
applies confidently identified selected relationships; `propose` returns
them for user acceptance. Omit the rule to disable discovery.
No rule accepts executable expressions, Python paths, or arbitrary imports.
Explicit manifest reconciliation executes the accepted rule and preserves
manual links and suppressions. See [deterministic discovery](source_manifest.md#deterministic-bibliography-discovery).

Example declaration (inside a complete project type):

```text
"source_organization": {
  "roles": ["document", "bibliography", "supplementary"],
  "default_role": "document",
  "relation_types": {
    "bibliography_for": {"behavior": "dependency"},
    "supplement_to": {"behavior": "dependency"}
  },
  "automatic_rules": [
    {
      "id": "latex_bibliography",
      "detector": "latex_bibliography",
      "relation": "bibliography_for",
      "mode": "propose"
    }
  ]
}
```

| Bundled type | Default role | Additional roles | Declared discovery |
| --- | --- | --- | --- |
| `code` | `source` | test, documentation, example, configuration, data | None |
| `literature` | `document` | paper, supplementary, reference, bibliography, background | LaTeX bibliography (`apply`) |
| `writing` | `document` | draft, reference, bibliography, figure, supporting | LaTeX bibliography (`apply`) |
| `reviewing` | `unassigned` | under_review, reviewer_comments, supplementary, reference, bibliography, background, guidelines | LaTeX bibliography (`apply`) |
| `grounded_brainstorming` | `material` | paper, background, notes, data, supporting | None |
| `creative_brainstorming` | `material` | notes, background, data, supporting | None |

Literature, writing and reviewing also declare `bibliography_for` and
`supplement_to` as dependencies. In reviewing, `under_review` is for the
manuscript or proposal, and `reviewer_comments` for what the reviewer has
written about it. The intent `review_writing`, which edits such comments,
may read only the latter. KíLín never infers these roles from a file.
The parsed `ProjectType.source_organization` contains immutable tuples of
roles, `RelationType` and `DiscoveryRule` records. Inspect available relation
IDs with `.relation_ids`. `kilin.parse_source_organization()` validates a
standalone declaration using the same parser.

## Intent objects

Every intent requires a nonblank `description` for the router. If the tool of
an intent wants [a second opinion](answering_pipeline.md#a-second-opinion-on-reports),
a model also compares this description with that of the default intent. An
ordinary (non-tool) intent also requires a nonblank `system_prompt`. A tool writes its
own answer, so that prompt may be omitted for tool-backed intents.

Use the project system prompt for the enduring role and boundaries; use
the intent system prompt for the task objective and method. Neither should
assume that evidence is supplied. Answer guidance should primarily describe
presentation, organization and length; it need not repeat behavioral rules.
Intent guidance (including empty text) takes precedence over caller guidance,
which in turn takes precedence over the project default if supplied.

KíLín assigns citation numbers to the citable evidence of each answer.
Use conditional instructions for citation behavior instead of asking for
citations or showing "[1]"-style examples in an unconditional
`system_prompt` or `answer_guidance`. Those layers also reach answers
without evidence, where smaller models may invent numbers. The technical
citation mapping and validation remain core-owned.

| Field | Accepted values and defaults |
| --- | --- |
| `description` | Required nonblank text describing when to select this intent. |
| `system_prompt` | Instruction added to shared prompt; required for ordinary intents, optional text for a tool. |
| `conditional_prompts` | Optional object; each named value overrides the project-wide value. Omitted names inherit. |
| `conditional_answer_guidance` | Optional object; each named value overrides the project-wide final-answer guidance. Omitted names inherit. |
| `answer_guidance` | Text or null, defaults to null (inherit). |
| `history.policy` | `none`, `recent`, or `relevant` (default). |
| `shortcuts` | List of regular expressions matching entire questions; skips model routing. |
| `cues` | List of patterns searched in a question after history routing. A matching shortcut or cue also keeps the intent for questions that KíLín would answer [from the chat itself](about_the_chat.md#questions-about-the-chat), such as "What did we decide about the budget?" in minutes of meetings. |
| `requires` | List of patterns, at least one of which a question must match for this route to stand. |
| `needs_text` | List of patterns that name the [texts this intent works on](#intents-that-work-on-a-text). |
| `thinking` | Boolean or null (default null, inherit); tools require null or omission. |
| `memory.indexing` | `automatic` (default), `explicit`, or `never`. |
| `memory.read` | Boolean, defaults to true. |
| `retrieval` | Object described below. |
| `tool` | Object described below; omit for ordinary answering. |

Patterns are compiled case-insensitively. Missing pattern lists are empty.
Write distinguishing descriptions and narrowly scoped patterns; do not make
all intents match the same broad question.

An ordinary intent with the history policy `none` and the retrieval mode `none` is
for small talk, whatever its name. Its turns are left out of
[outlines](about_the_chat.md#outline-of-a-conversation) and of what the router reads,
and the router's choice of it stands only if a model
[finds nothing else in the message](answering_pipeline.md#small-talk). Give an intent
that works on the message alone, such as a translation, the history policy `recent`.

### Intents that work on a text

Some intents only rework what the user supplied: `writing` does not search the
documents. Without a text, such an intent has nothing to go by, and a model
invents something. `needs_text` lists what these texts are called in the
subject of the project type, and the requests for a new one:

```text
{
  "needs_text": [
    "\\b(?:titles?|abstracts?|introductions?|paragraphs?)\\b",
    "\\b(?:draft|write|compose|suggest)\\b"
  ]
}
```

If a request matches one of the patterns and there is no text, the default
intent of the project type answers it instead. KíLín decides whether there is
one, in the same way for every project type:

- **in the message:** a quotation, words behind a colon, a further sentence or
  line;
- **in the conversation:** the request points back ("make it shorter", "the last
  sentence"), or an earlier turn is about the part that it names ("shorten the
  introduction"). Only turns count whose message brought a text, or which this
  intent or the default intent answered.

Statements ("We use the 532 nm laser."), questions and lasting wishes are no
requests; the router's choice stands for them, and in every doubtful case. No
model is called for this rule, and the router does not see it. Choose a default
intent that searches the documents, and give this field to other intents only.

### Conditional instructions

The optional `conditional_prompts` object can appear at the project-type
root and in individual intents. It contains only the following names, in
their deterministic composition order:

| Condition | When active |
| --- | --- |
| `evidence_available` | At least one physical source provides citable material to this call. |
| `evidence_unavailable` | No physical source provides citable material to this call. |
| `multiple_sources` | More than one distinct physical source provides citable material (not passages, logical groups or past turns). |
| `incomplete_coverage` | Original-document coverage is incomplete or cannot be established; indexed text alone cannot establish complete extraction. Only `find_fact` leaves it out after it has read every passage of every file. |

Each value is `true` (use KíLín's default text), `false` (disable the
condition), or nonblank text (replace the default). An omitted intent
name inherits the project-wide setting. An omitted project-wide name
has no conditional instruction. Unknown names, null, empty text and other
types are rejected. The keys are not expressions or executable code.

For example, this fragment belongs at the root of a complete type:

```text
{
  "conditional_prompts": {
    "evidence_available": true,
    "evidence_unavailable": true,
    "multiple_sources": "Explain agreements and disagreements with citations.",
    "incomplete_coverage": true
  }
}
```

The framework default text in `kilin/_instructions.py` has the following
purposes:

- `evidence_available`: cite project-supported claims immediately after
  the statements they support, using current evidence numbers only;
  distinguish documented findings from reasoning.
- `evidence_unavailable`: explicitly state the lack of citable project
  evidence to the model, prohibit fabricated citations and project
  attribution, and allow identified general knowledge, reasoning or
  speculation only within the project and intent's role.
- `multiple_sources`: attribute source-specific claims to their respective
  sources and cite each side of a comparison separately.
- `incomplete_coverage`: distinguish information not found in examined
  material from absence in original documents; indexed text may be incomplete.

A source-free intent can set these four names to `false`; it can also
override only one name without affecting the others. With
`evidence_available` off in both maps, the answers
[have no citations](answering_pipeline.md#answers-without-citations); otherwise
KíLín adds the
[missing ones](answering_pipeline.md#missing-citations). All six bundled
types enable the four conditions, except for explicit opt-outs in
small talk and dedicated source-free editing intents. `rephrase_previous` in
Literature and Code only turns off `evidence_unavailable`: without passages, the
earlier answer
[is all that it needs](answering_pipeline.md#passages-of-earlier-answers). Writing's
`grounded_writing` intent replaces the citation-placement text so that
citations appear in separate evidence notes, not in the copyable
manuscript draft. It turns the multi-source text off: the numbers in the
notes already identify each source. These are ordinary editable intent
overrides; all other conditions inherit the project settings.

Grounded brainstorming may use identified general scientific knowledge
and provisional scientific reasoning even when no relevant project
evidence reaches the answer. Creative brainstorming can explore even
more freely. Their factual research and verification intents still
require documentary support. The no-evidence condition does not grant
permission to invent facts or override role-specific restrictions in
Literature, Reviewing, Code or Writing.

A type without the field has no conditions. The conditions add
no model requests. System conditions operate only for direct answers and
tools that supply call-local evidence facts (see [answering pipeline](answering_pipeline.md#effective-behavioral-instructions)).

### Conditional answer guidance

The optional `conditional_answer_guidance` object accepts the same condition
names as `conditional_prompts`, but is an independent instruction channel.
Values must be nonblank text or `false`; there is no framework text default
and `true` is invalid. An omitted project-wide name contributes nothing.
An omitted intent name inherits the matching project setting, while false
explicitly disables it. Local saved overrides and Restore defaults work as
for other project settings.

For example, this fragment belongs at the root of a complete type:

```text
{
  "conditional_answer_guidance": {
    "evidence_available": "Cite the supporting passage after each claim.",
    "evidence_unavailable": "Identify the absence of project evidence."
  }
}
```

The ordinary answering path resolves this text from the same call-local
evidence facts as system conditions, but supplies it near the final
request, separately from the system prompt and ordinary answer guidance.
The two maps are editable independently; when customizing citation
behavior, review both to avoid conflicting guidance. Each bundled type
declares its text in its JSON definition; source-free opt-outs explicitly
disable both maps. Grounded writing uses guidance for separate Evidence
notes. When an intent replaces the citation text, show the notation, for
example "[1]", in its `evidence_available` guidance. That text is sent only
with evidence, and without the notation a model may name its sources in
words instead of citing them. Tools use the system conditions and the ordinary
guidance; this field does not reach their prompts.

### Retrieval object

| Field | Accepted values and defaults |
| --- | --- |
| `mode` | `search` (default without tool), `document`, `reuse`, or `none` (required/default with tool). |
| `strategy` | `hybrid` (default) or `source_first`. |
| `include_related_evidence` | Boolean, false by default; related earlier conversation evidence. |
| `search_instead` | Boolean, true by default; only for the mode `reuse`. Search if the earlier passages can no longer be used. With `false`, for an intent that only reworks an answer, work on the earlier answer alone. |
| `related_evidence` | Ordinary intent only: array of unique declared relation IDs for linked original evidence; default empty. |
| `related_lookup` | Ordinary intent only: array of unique declared relation IDs for linked lookup material; default empty. |
| `target_roles` | Ordinary intent only: array of unique declared role IDs. The intent reads only files with one of them; default empty, for files of every role. |
| `prefer_source_code` | Boolean, false by default. |
| `max_tokens` | Integer 1000–200000; document-reading budget defaults to packaged `PROJECT_TYPES.DOCUMENT_MAX_TOKENS` (currently 30000). |
| `max_sources` | Integer 1–50; omitted defaults to 3 in source-first search. |
| `passages_per_source` | Integer 1–10; omitted defaults to 1. |
| `max_passages` | Integer 1–200; defaults to 8. |
| `evidence_tokens` | Integer 1000–200000; defaults to 5000. |
| `coverage` | `bounded` (default) or `exhaustive`. |
| `grouped` | Boolean, false by default; true selects logical-group source-first retrieval. |

The five source-first fields (`max_sources` through `coverage`) may be
specified only for non-tool intents with mode `search` and strategy
`source_first`. Coverage describes the retrieval objective, not proof that
all sources were read; budgets still apply. `grouped: true` is allowed only
for an ordinary `source_first` search intent; tool-backed intents must omit
the field. Grouped source quotas count logical anchors and passage quotas
apply to groups, with shared physical passages counted once against global
passage and estimated-token limits. The mode `document` reads one
selected file/function subject to the budget, `reuse` uses related earlier
evidence, or searches if
[some of it is outdated](answering_pipeline.md#passages-of-earlier-answers)
(unless `search_instead` is false), and
`none` requests no ordinary evidence. With the last two, a file
that the message asks for
[is read all the same](answering_pipeline.md#a-file-that-the-message-asks-for).
See the [retrieval pipeline](retrieval_pipeline.md) for precise behavior.

The two relation policies are independent of `include_related_evidence` and
comparison semantics. Both arrays must refer to the enclosing type's
relation vocabulary, and `target_roles` to its roles; unknown IDs, duplicates
and non-array values are errors. Tool-backed intents must omit these three
fields, even if empty; their policies are tool-owned. `reference_check` and `suggest_reference` declare role and
relation settings in their `tool` objects, and `find_fact` its relations.
The registered tool validates
identifier syntax and its optional policy callback is validated against
the type vocabulary; project overrides additionally use the accepted
manifest vocabulary. Ordinary intents may retain declarations when retrieval is
`none`, but no retrieval is enabled by these fields. Literature, writing and
reviewing ordinary intents that search or reuse evidence declare `supplement_to`
and the generic `attached_to` for evidence, and `bibliography_for` for lookup.
Those of the other bundled types declare `attached_to`, their only
dependency. A dependent file is not an independent candidate, so without its
relation it is searched only when the question names it, and a follow-up loses
what the answer before it took from this file. Other intents default
to empty arrays. Ordinary search expands the allowed
one-hop evidence and lookup members before ranking. For example, a restricted
manuscript search with `related_evidence: ["supplement_to"]` can rank its
selected supplement, but `related_lookup: ["bibliography_for"]` does not
make bibliography text scientific support. A physical lookup view may use
lookup members instead. `target_roles` holds for every way in which an
ordinary intent reads: a search, a whole document and the passages of earlier
answers. A file that the question names, but whose role is another one, is not
read, and the answer says so. A file that is linked to a readable one by a
relation above comes with it, whatever its own role is.
`project_behavior.json` may override these ordinary intent arrays
but cannot edit the vocabulary. The core source-view resolver validates a
`SourcePolicy` using these role and relation IDs against the project's
**accepted** vocabulary; an installed type update does not silently import new
roles or relation semantics. Unknown IDs require explicit adoption or revised policy. See
[source views](retrieval_pipeline.md#source-views-and-operation-snapshots).

### Tool object

`tool` must be a JSON object with `name` (the registered ID) and optional
settings fields defined by that tool's `parse_settings`. The tool replaces
ordinary retrieval and answering; set `retrieval.mode` to `none` or omit it.
Do not set a per-intent `thinking` override; tool-owned `MODEL_CALLS` and
session generation policy govern calls. Unknown tool-specific fields fail
when the tool parser runs. A name is never a Python module path. The Python
package must be compatible and registered; a JSON definition alone cannot
install it.

## Complete example and validation

This standalone project type uses the bundled inventory tool, so no additional
Python package is required. The source selection and retrieval instructions
are still necessary project-wide fields even for a deterministic tool.

```json
{
  "version": "0.1.0",
  "schema_version": 2,
  "source_organization": {
    "roles": ["notes"],
    "default_role": "notes"
  },
  "display_name": "Text inventory",
  "description": "Inventory a collection of plain text notes.",
  "extensions": [".txt", ".md"],
  "max_file_bytes": 2000000,
  "retrieval_instruction": "Find relevant notes.",
  "system_prompt": "Describe the selected project files.",
  "capabilities": {"code_graph": false},
  "history": {
    "exclude_disliked_answers": true,
    "compact_context": {"enabled": true, "max_tokens": 512}
  },
  "conversation_memory": {
    "enabled": false,
    "questions": "all",
    "answers": "selected",
    "max_hits": 4,
    "max_tokens": 2000
  },
  "default_intent": "inventory",
  "intents": {
    "inventory": {
      "description": "List selected files.",
      "history": {"policy": "none"},
      "retrieval": {"mode": "none"},
      "tool": {"name": "project_inventory", "max_listed": 20}
    }
  },
  "suggestions": ["List my project files."]
}
```

Save as `text-inventory.json` outside the active plugin store. Validate it
without activating any candidate code:

```python
from pathlib import Path
from kilin import plugins

path = Path("text-inventory.json")
structural = plugins.validate_project_type(path, bind_tools=False)
assert structural.error is None, structural.error
print(structural.required_tools, structural.bound)
# Resolve references to already installed, trusted tools.
bound = plugins.validate_project_type(path)
assert bound.available, bound.error
```

Structural validation checks the JSON, field values and tool-reference shape
but not availability or tool-specific settings. Full validation resolves
registered tools and runs their settings parsers, and can initialize the
runtime catalog. `kilin.project_type.load_project_types(directory)` is the
strict explicit-folder loader, not a registration or installation API.
Use `plugins.install_project_type(path)` or **Settings > Plugins** to queue
a new definition. The next eligible process startup publishes pending changes
before discovery. An unresolved but structurally valid installed type is
listed as unavailable, with the reason; it does not hide unrelated projects.

The runtime catalog captures the raw definition and parsed configuration;
`kilin.project_type_catalog()` retains diagnostics, `kilin.project_type_ids()`
returns usable IDs, and `kilin.project_type_raw(type_id)` returns a defensive
copy of an available definition. `plugins.list_project_types()` also reports
conflicting candidates. See the [tool API](PLUGIN_API.md) for trust, storage,
validation, lifecycle and trace identity.

## Settings precedence and updates

A new workspace inherits the selected type's source and generation defaults,
then explicit creation settings. Saved profiles take precedence on reopen.
Workspace behavior overrides are checked against the captured installed type;
they do not rename intents or change their tool bindings. Tool defaults are
owned by the tool parser, its intent's `tool` fields override them, and saved
workspace tool settings override the intent. Internal tool-owned model policy
is separate. See [configuration](configuration.md) for the full settings
precedence. Updating a definition does not rewrite profiles, source files,
workspace templates or historic trace identities. Changing IDs or required
settings can make existing workspaces unavailable; keep stable IDs and test
updates on disposable workspaces before staging them.

## Related

[Plugin authoring](PLUGIN_AUTHORING.md), [Python tool API](PLUGIN_API.md),
[Configuration](configuration.md), [Extension interfaces](extension_interfaces.md).
