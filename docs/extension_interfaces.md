# Extension interfaces and tool architecture

## Extension philosophy

KíLín is extensible through **explicit, validated components**, not by
loading arbitrary Python code mentioned in a project JSON. A new reader,
project type or registered tool must preserve provenance, settings and
workspace ownership and must not require Qt in the core. This document
explains the implemented extension points and where modification is needed;
distribution and trusted user tool packages are discovered automatically
through their descriptors, and project types through JSON definitions.
See the [plugin API](PLUGIN_API.md#user-storage-discovery-and-validation)
for storage, trust, and validation. The headless
[management API](PLUGIN_API.md#managed-installation-and-deferred-activation)
stages installation, updates and removal until the next eligible runtime.

| Extension | Registration / owner | Main invariant |
| --- | --- | --- |
| Project type | Distribution and user `project_types/<type_id>.json` | Validate all intents, tools, sources and prompts before use. |
| New source format | `sources/extensions/sources_<suffix>.py`, dispatched by `sources.py` | Return well-formed `SourceFile` / `SourceUnit` records with exact provenance. |
| Code graph language | `retrievals/code_graph/extensions/` | Extract structural hints without executing source code. |
| Tool plugin | Distribution and user `tools/<name>/__init__.py` exposing `PLUGIN` | Validate settings; honor `ToolRequest`, `ToolContext`, `ToolResult`. |
| Tool workspace asset | Tool's `workspace_resources(settings)` and `project_layout.py` | Declare safe relative destinations, install in core, preserve user edits. |
| LLM behavior | `LLM`, `GenericLLM`, `LLMRegistry` | Register an explicit Python behavior class matched to reliable model metadata; generic compatible models remain usable. |
| Model backend | `llm/`, `embeddings.py`, `runtime.py` | Maintain validated tokenizer and vector/generation contracts; not a JSON-only extension. |
| Retrieval strategy | `retrievals/strategies/` and `rag.py` integration | Preserve chunk alignment, ranking and evidence coordinates; not dynamically registered today. |

## Creating a project type

Packaged JSON files serve as examples. A project type is a
`<type_id>.json` resource describing source selection, prompts, history,
conversation memory and intents. The loader derives the type ID from the
filename and rejects duplicate JSON keys. Each definition declares an
independent SemVer `version` and integer `schema_version`, neither inferred
from the KíLín release or tool API. The history exclusion policy and
conversation-memory object are required even when memory is disabled.
`default_intent` is optional and defaults to the first declared intent.
The optional `capabilities` object defaults to automatic code-graph
selection, no document headers and disabled source cards. Source cards
and document headers are independent indexing capabilities.

The [project-type JSON schema](PROJECT_TYPE_SCHEMA.md) is the authoritative
reference for required fields, accepted values, defaults and examples.
See [Retrieval pipeline](retrieval_pipeline.md) for indexing behavior and
[plugin authoring](PLUGIN_AUTHORING.md) for installing user types.

Optional `source_organization` declares a type's source roles, default role,
relationship behaviors, and closed-registry deterministic discovery rules.
It is parsed into immutable records before tool binding. Both generic
`attached_to` and `related_to` are always present. Ordinary intents can
separately declare `retrieval.related_evidence` and `retrieval.related_lookup`;
these are not conversation evidence or tool settings. See the
[source-organization schema](PROJECT_TYPE_SCHEMA.md#source-organization-declarations)
for defaults and validation. [Accepted source organization](source_manifest.md)
owns project-local assignments, links, settings and deterministic discovery
previews; ordinary retrieval and scoped tool services resolve one-hop
relationships against these accepted settings.

The runtime catalog captures the raw JSON and validated definition once per
process, in discovery order. Structural validation precedes resolution of
required tools and validation of their settings. A malformed definition or
unavailable required tool makes only that type unavailable. A missing or
empty catalog does not prevent saved-workspace inspection. There is no
mandatory type ID. `ProjectTypeId` is a string alias; IDs must start with a
lowercase letter, contain only lowercase letters, digits, hyphens or
underscores, and be at most 32 characters long.

Use the core API to inspect the catalog:

```python
import kilin

for type_id, info in kilin.project_type_catalog().items():
    print(type_id, info.origin, info.version, info.schema_version,
          info.available)
    if not info.available:
        print(info.error)
```

Each immutable information record includes its source path, origin,
required tool IDs (after successful structural validation), implementation
version, schema generation and diagnostic. `kilin.project_type_ids()` and
`load_project_types()` list
only available types. `kilin.project_type(type_id)` and
`kilin.project_type_raw(type_id)` return defensive copies; neither editing
those copies nor changing the original files affects the runtime snapshot.
Project-local behavior overrides use the same captured raw definition.
Restart to activate changes. `load_project_types(directory)` remains a
strict, separately cached validation operation: it rejects empty folders
and any invalid definition and does not register them. Clearing its cache
refreshes explicit validation, not the runtime catalog. Automatic discovery
loads distribution definitions first and then user definitions in filename
order. Distribution IDs take precedence. `kilin.plugins.list_project_types()`
also includes rejected duplicate candidates; `validate_project_type()` can
check a user JSON candidate without adding it to the runtime catalog.

The GUI selects the first available type for new-project defaults. Saved
workspaces whose type is missing or unavailable remain listed with their
original type ID and diagnostic; neither automatic selection nor opening
substitutes another type. Opening such a workspace fails before models are
loaded, its files are modified, or the previous active session is released.
The `projects` event adds `available` (boolean) and `unavailable_reason`
(string or null) to each saved-project record. When no type is available,
`settings` returns `profile: null`, `project_types: []`, and a
`project_type_error` message rather than constructing a creation profile.
An obsolete new-project selection similarly returns the available list and
an error, allowing the GUI to request fresh defaults for a valid selection.
Reinstall or correct the definition or its required tools and restart to
restore availability without modifying the saved workspace.

A project type does not name the source folder: every project uses
`sources/`. See
[workspace source convention](project_workspaces.md#source-directory-convention)
for the required layout and rejection of unsupported source paths. A type
cannot bypass the core's creation-only ownership rules or authorize reuse of
an occupied workspace. Empty projects are supported for every type. Missing
welcome content has generic fallbacks; project-type prompts, tools and
retrieval policies still control answers.

Each intent key names an operation. Its fields may supply a description,
shortcuts, wording `cues` that set the intent, `requires` patterns a
question must match for the intent, `needs_text` patterns that name the texts
it works on, history policy, retrieval
mode/strategy, instruction, and a tool reference. `Intent` is the validated in-memory record; its values are not
always a literal one-to-one copy of keys in JSON because the loader applies
defaults. Supported history modes are `none`, `recent`, `relevant`; supported
retrieval modes are `none`, `search`, `document`, `reuse`. The implemented
retrieval strategies are `hybrid` and `source_first`. The generic
`source_first` strategy uses the optional source-card vector index plus
semantic, lexical and applicable graph source rankings. It can be selected
in custom project-type JSON without enabling `document_headers`; the
packaged literature answering intents already use `source_first`. A missing tool
name or an unregistered name fails validation rather than importing a
module by string.

For new projects, the top-level `generation` object may specify
`temperature` (finite and nonnegative) or `thinking` (a boolean), or
both. Missing fields inherit the packaged `PROJECT_PROFILE` defaults.
Explicit creation settings override these values, and opening a saved
project never reapplies them. The active project's `profile.ini` owns
subsequent user edits; see
[initialization and precedence](configuration.md#new-project-generation-defaults).

Ordinary intents can also declare `thinking: true`, `false`, or `null`.
An omitted or null field inherits the configured chat setting; a boolean
overrides only the direct answer request. Tool-backed intents must leave
this field omitted or null, because their model calls are tool-owned.
The parser rejects explicit overrides on tools. See the complete
[thinking policy and precedence](configuration.md#per-intent-thinking-policy).

The captured distribution or user project type is an inheritance baseline. Each project's
optional `project_behavior.json` can override shared prompts, router
settings, history, retrieval and existing intent behavior without changing
intent IDs or tool bindings. It also stores the optional `code_graph` and
`document_headers` index capabilities; source cards retain their profile
ownership. The core validates each resolved type. See
[project behavior overrides](configuration.md#project-behavior-overrides).

Adding a new project type requires checking its source-selection defaults,
router prompts, installed tool requirements, selected template resources,
and how the GUI lists it. Merely adding a type ID is not proof that the
entire pipeline supports its source formats or domain reasoning.

## Metadata contract for configurable settings

Shared setting explanations belong to `kilin/settings_info.json`. Each
bundled tool provides `settings_info.json` with one record per
normalized `SETTINGS` key from its `defaults.json`. Records have only
`title`, `summary` and `description` and are served through KíLín's
core `get_settings_info()` interface without importing the GUI. Values,
validity and precedence remain owned by the existing settings parsers.
The metadata resource must be included in the tool package-data table
and verified in wheel tests. A minimal plugin may omit help metadata. See
[configuration metadata](configuration.md#settings-information-explanations-not-configuration).

## Source access by built-in tools

Source readers operate on the validated selection produced by the
repository scanner/importer. Tools must preserve that authorization even
when an indexed file names another file. For a scoped operation, request
`ToolSourceServices` through `require_source_services(context, policy, scope)`.
The host resolves a `SourceView` from the accepted source organization and
physical inventory under the requested `SourcePolicy` and `SourceScope`,
binding all views for the tool run to one captured source/index generation.
Use its scoped `rank()` and `retrieve()` services for evidence, its
`read_bytes()` service for authorized raw content, and `validate()` before
publishing derived output. Lookup-only members are not ranking evidence.
Raw reads preserve workspace containment and verify the captured content
digest. Missing scoped services, unauthorized reads and stale views are
errors, not permission to fall back to unrestricted ranking or file access.

For example, `reference_check` obtains bibliography candidates from
`citing.view.lookup` and reads selected `.bib` and `.bbl` companions through
`optional_source_bytes(citing, path)`, which delegates to the bound
`read_bytes()` service when raw content is available. Missing or ambiguous
companions must not resolve to unrelated files. The full physical inventory
and its services remain available for tools intentionally operating on that
inventory, not as substitutes for scoped access.

See the [source-view services](PLUGIN_API.md#source-view-services) for
API details and the [security policy](security.md#workspace-source-access-policy)
for workspace containment and the limits of these checks.

## Source reader/extractor contract

`sources/sources.py` dispatches by supported extension to modules under
`sources/extensions/`. A reader may implement `read_source_file(path,
relative_path)` to load non-UTF-8-backed content (as the PDF and Word
`.doc`/`.docx` readers do). An extractor implements
`extract_source_units(...)` using the signature
expected by the dispatcher. A format that can be read either as text or as
code, such as HTML, also implements `extract_code_units(source_file)`:
when the project reads files as code (`as_code=True`), its
`read_source_file` is skipped, the file is kept as written, and
`extract_code_units` splits it. Returned records must use consistent relative
paths, exact text, inclusive source-coordinate ranges and valid symbol,
section and cell fields. Reading a file does not execute its code.

When adding a suffix:

1. Specify binary versus UTF-8 reading and optional dependencies.
2. Implement deterministic units with stable order and correct provenance.
3. Add validation/dispatch and tests for empty, malformed and unusually
   large content; do not assume a file named `.pdf` is parseable.
4. Ensure citation previews can interpret the coordinates (especially PDF
   page-local and notebook cell-local line numbers).
5. Recheck chunk identities, source manifests and incremental index reuse.
6. Update project-type suffix defaults **only if** the project type should select
   the new format automatically; explicit files follow different policy.

Code relationship extractors for Python, MATLAB, JavaScript, R and HTML
live under `retrievals/code_graph/extensions/`; their results are
heuristic, not execution or complete semantic analysis. A plain call is
matched only to names of the caller's own language (notebooks count as
Python). A hook that calls into another language declares
`CALLS_INTO`, mapping the prefix it writes before such a call to that
language's file type: MATLAB's `{"py": ".py"}` links
`py.helpers.smooth(x)` to the Python function, and HTML's `{"": ".js"}`
lets inline handlers reach JavaScript by plain name.

A new language's passage kinds belong in `sources/source_kinds.py`: add
its functions and methods to `CALLABLE_KINDS` (methods also to
`METHOD_KINDS`), its classes to `CLASS_KINDS`, its top-level file code to
`MODULE_CONTEXT_KINDS`, and its prefix to `CODE_KIND_PREFIXES`. Retrieval
then follows its functions through the code graph and searches its
passages with their file path, like Python's. Kinds left out still index
and retrieve; they only miss that behaviour.

## Source-card kind contract

`retrievals/source_cards/` defines the active, optional whole-source
card contract. A `SourceDescriptor` carries the file's
identity and existing chunk identifiers, without assigning a content kind
from a filename suffix. `SourceCard` holds immutable metadata, substantive
statements with original-chunk provenance, and source/generation/validation
fingerprints. `SourceCardResult` records `valid`, `not_applicable` or
`failed` separately from card content.

A trusted Python `SourceCardKind` supplies `identifier`, `schema_version`,
`validation_version`, `precheck(source)` and `validate(card)`.
`precheck` must be conservative: `False` means definitely ineligible, while
`True` does not establish eligibility. It is not a model inference call.
`SourceCardRegistry` refuses duplicate/unknown names and obsolete card
versions, verifies generic provenance, then delegates to the kind's own
schema checks. Kind registration must be explicit in source code; project
JSON must not contain executable import paths.

The packaged literature retrieval intents use `source_first`, which
searches source-card vectors as one of its ranking channels. Project types
can select trusted registered card kinds without loading arbitrary modules.
See [Retrieval pipeline](retrieval_pipeline.md#generic-source-card-contracts).

The `scientific_paper` kind keeps a consistent research-oriented schema,
including bibliographic metadata and cited aims, methods, data, findings,
and limitations. Its candidate check does not classify a PDF as a paper.
The generation response confirms or rejects the kind in the same inference
call that writes the card. Only supplied chunk IDs may support statements.

Additional kinds require explicit implementation and registration, with
kind-specific fields, instructions and validation under the generic card
contract. See [Scientific-paper cards](retrieval_pipeline.md#scientific-paper-cards)
for the implemented kind.

## Implementing a built-in tool

![Validated project intents resolve registered distribution and user tools, which consume ToolRequest and ToolContext and return ToolResult for checkpointing.](figures/tool-contract.svg)

*Figure: The tool registry, request/context contract, optional confirmation callbacks and answer persistence are explicitly owned interfaces.*

The [standard tool layout](tool_packages.md#standard-tool-layout) specifies
the package, configuration and resource files. The
[public plugin API](PLUGIN_API.md) specifies the `Tool` descriptor exported
as `PLUGIN` by each package. It declares its identity, versions, parser,
runner, optional `follows_up` or `follows_up_when` behavior, optional
`routing`, `workspace_resources` and `source_policies` callbacks. The
`source_policies(settings)` callback declares the tool's source policies for
validation at configuration boundaries; it does not authorize runtime
source access. The loader binds resources to the actual imported package.
`routing(settings, project_root, others)`
returns a `ToolRouting` (cues and router description) built from the
project's own files, which `with_project_routing` adds to the intent before
each question is routed (`generate_paper_summary` describes the project's
report templates this way). Project-type JSON can select an existing entry,
not load another implementation by string.

For a user plugin, follow the [authoring guide](PLUGIN_AUTHORING.md) and
[public API](PLUGIN_API.md), rather than changing the distribution package.

Implement a distribution extension in this order:

1. Create the package, validated settings/parser and `run()` implementation.
   Document every owned default and supported request in its README.
2. Reuse private shared services where semantics match; do not import an
   executable sibling tool to reuse its policy. Put words and texts into
   [`languages/en.py`](languages.md).
3. Export the descriptor as `PLUGIN` in the package initializer, then select
   the tool in an intended project-type intent. Discovery is automatic;
   registration and selection differ.
4. Add deterministic tests under `tests/kilin/tools/<name>/test_tool.py`
   for parsing, invalid inputs, results, registry selection and optional
   resource declarations. Shared helpers have their own `_shared/` tests.
5. Include JSON, README and resources in `pyproject.toml` package data and
   verify an installed wheel. Source-checkout imports alone miss this step.

The request/result contract below defines the integration boundary;
[tool generation settings](tool_packages.md#generation-settings-for-tools)
define the supplied model services. Extend the smallest necessary boundary
rather than building a parallel settings, retry or filesystem subsystem.

### Request and context

`ToolRequest` includes the user's question, search-relevant user text,
optional guidance, the user's wishes about the answers and referenced earlier turns. `ToolContext` supplies the
project root; all indexed chunks; the code graph; a ranking callback;
retrieval count; source-file and unsearchable-file queries; controlled router
and answering-model calls; streaming output; progress/done callbacks;
confirmation; trace and turn ID; optional PDF writer; and optional document
choice callback. It can also supply bounded `retrieve(request)` and
`source_view(policy, scope)` services; use the latter for generation-bound
scoped access as described above. These are **capabilities supplied by the
caller**, not license to bypass project file ownership. The
[public plugin API](PLUGIN_API.md#execution-context-and-data-records) is the
authoritative field-level reference.

`ToolResult` has four fields:

- `answer`: final Markdown text, with numeric citations if evidence exists;
- `evidence`: provenance records numbered to match the answer;
- `summary`: JSON-compatible tool metadata saved with the turn;
- `streamed`: whether the answer was already emitted through the context
  writer (avoid duplicate output).

`parse_settings` should reject unknown names and invalid types before a
model run. `run` must return a valid result or propagate an explicit error.
A tool that needs many model calls should produce a `ToolPlan` and follow
the configured confirmation behavior. `continue`, `quick` and `cancel`
are exact user-choice identifiers; Quick may intentionally be a smaller,
nonexhaustive operation. Headless callers may not supply a confirmation
callback, so document the default policy and cost.

### Available built-in tools

| Tool ID | Main implementation purpose | Authoritative reference |
| --- | --- | --- |
| `project_inventory` | Summarize selected files and unsearchable source coverage. | [README](../kilin/tools/project_inventory/README.md) |
| `scan_and_list` | Count and list literal mentions with source locations. | [README](../kilin/tools/scan_and_list/README.md) |
| `batch_classify` | Classify many mentions in model-assisted batches. | [README](../kilin/tools/batch_classify/README.md) |
| `batch_review` | Read one logical target in source-ordered parts and answer from notes. | [README](../kilin/tools/batch_review/README.md) |
| `filter_results` | Filter items of an earlier answer against a follow-up. | [README](../kilin/tools/filter_results/README.md) |
| `find_fact` | Find one fact or a complete set across a document/corpus. | [README](../kilin/tools/find_fact/README.md) |
| `find_passages` | Locate relevant literal passages/sentences. | [README](../kilin/tools/find_passages/README.md) |
| `paper_overview` | Produce a bounded overview of an eligible paper and permitted evidence. | [README](../kilin/tools/paper_overview/README.md) |
| `project_summary` | Map eligible logical anchors under a project template; preserve physical evidence citations, aggregate excerpt budgets and member coverage. | [README](../kilin/tools/project_summary/README.md) |
| `reference_check` | Check a paper's references against the project's files, find their citations, and judge each claim against the cited paper. | [README](../kilin/tools/reference_check/README.md) |
| `suggest_reference` | Suggest papers for a statement from model-assessed passages; include checked quotations when available. | [README](../kilin/tools/suggest_reference/README.md) |
| `writing_check` | Check a document's grammar and style paragraph by paragraph, with consistency checks in code; suggest changes and save the report. | [README](../kilin/tools/writing_check/README.md) |
| `assistant_guide` | Answer "What can you do for me?" with one ready-to-send example question per kind of request, about the project's own files. | [README](../kilin/tools/assistant_guide/README.md) |
| `show_source` | Display requested exact source context. | [README](../kilin/tools/show_source/README.md) |
| `generate_paper_summary` | Create template-driven reports with original physical citation sources. | [README](../kilin/tools/generate_paper_summary/README.md) |

These tools do not have identical output formats, costs or confirmation
policies. Consult their own READMEs, `defaults.json` and tests before
assuming reusable behavior.

## Workspace resources are declared, not blindly copied

Declare `workspace_resources(settings)` in the descriptor when a tool needs
packaged files.
It returns `WorkspaceResource` declarations; the tool does not install them.
The [resource contract](project_workspaces.md#tool-resource-contract) owns
package containment, safe destinations, conflict detection and preservation
of existing files.

A new template must be requested by the configured intent/tool, not copied
to every project merely because it ships in a package. Test both fresh
creation and reopening after a user edits or deletes the installed resource.
Explicit repair remains distinct from ordinary opening.

## Shared private services

`tools/_shared/` currently groups document selection, note-taking/citations,
prior-turn matching, mention and term scanning, sentence splitting,
reference-list extraction, planning,
path disambiguation, safe output-file access and source statistics. These
modules are private implementation helpers. Prefer them when semantics match,
but do not silently move a tool's policy into a shared service unless
multiple tools really need the same contract.

Document-reading tools validate passage citations through
`tools/_shared/citations.py`. Valid individual references and bounded
ranges may contribute evidence; invalid range parts never contribute
partial evidence. Numeric missing references remain in
`invalid_citations`, while malformed or invalid ranges appear in
`invalid_citation_groups` when present. Citation validation checks
identifiers, not factual support. The maximum expansion of an individual
citation range is 100 passages.


The report-generation package has an additional `_report_template.py` and
`_report_format.py` to validate Markdown templates and report formatting;
the template format, parser and report checks themselves are shared in
`kilin/tools/_shared/report_templates.py`, which each report tool calls with
its own limits (`TemplateRules`).
`kilin/tools/_shared/report_selection.py` discovers templates in their
owning report namespaces using those limits. It resolves qualified paths
and explicit scope, and reports ambiguous requests instead of silently
selecting a different report tool. The same private module owns the common
template-selection and dynamic routing algorithms. Each report tool supplies
its own template loader, diagnostics, choice prompt, routing vocabulary and
description limits; the tools do not import each other.
The GUI offers PDF rendering through its optional `_report_pdf.py`; core
tools should still function without Qt (Markdown output remains available).

## Extending models or retrieval

An explicit `LLMRegistry` can select a registered LLM behavior class from a
`ModelSignature`. `create_llm(..., registry=...)` uses that registry after
loading; `describe_llm(..., registry=...)` inspects available local metadata
without loading weights. A unique reliable match selects the specialization;
missing or ambiguous matches use `GenericLLM`. Matcher, configuration, and
load errors propagate. This Python extension point does not install or discover
plugins automatically. See [Model management](model_management.md#independent-llm-generation).

A new execution backend remains a source-code extension. It must implement
cache resolution, model/tokenizer loading, chat
formatting, generation, embedding normalization, explicit download control,
cleanup and tests on supported hardware. A new retrieval strategy must
preserve exact `Chunk` references, source positions, indexing identity and
fusion compatibility and be integrated with `RAGSession`; changing the
strategy can invalidate answer-ranking expectations even without changing
an index file format.

## Tests and review checklist

- Declare the plugin explicitly; reject unknown tools/settings/intent references.
- Validate function return types and source provenance; handle malformed
  source/LLM output without hidden retries.
- Keep model access, source reading and filesystem work in core services.
- Check tool `summary` JSON serializability and citation/evidence numbering.
- Confirm resource destinations cannot traverse outside the project or
  overwrite edited user files.
- Preserve `kilin` imports without Qt and test the headless path.
- Test both project creation and reopening; preserve saved user state.
- Update tool README, local module docstrings and the module map.

Use [tool dependency checks](../tests/kilin/tools/test__architecture.py),
[resource contracts](../tests/kilin/tools/test__resources.py),
[project-type contracts](../tests/kilin/test__project_type_contract.py) and
the affected package's tests. Update the consuming intent, module docstrings,
local README, package-data declaration and [module map](module_map.md)
together. Source-format changes also require coordinate/citation and cache
checks, as described in [Source pipeline](source_pipeline.md#change-impact-and-verification).
For optional GUI adapters, run supported-host Qt smoke tests separately.
See [Development](development.md) for full verification.

## Desktop plugin management protocol

The application-level Plugins panel uses the same local QWebChannel and
JSON-line engine transport as the [GUI protocol](gui_protocol.md). The
`ChatBridge.choosePluginPath(kind)` slot returns a native folder (`tool`) or
JSON (`project_type`) selection, or an empty string on cancellation. It does
not validate or execute code. `ChatBridge.managePlugins(request_json)`
forwards a JSON object in the engine command
`{"action": "plugin_management", "request": {...}}`.

Each request contains a nonempty string `request_id` and `operation`. The
engine emits a `plugins` event with the same `request_id` and `operation`,
plus operation-specific fields below. The adapter does not require an open
project or load models, and errors do not close an active session.

| Operation | Additional request fields | Successful reply |
| --- | --- | --- |
| `list` | None | `inventory` |
| `structure` | `kind`, absolute `path` | `validation` (structural only) |
| `validate` | `kind`, absolute `path`, `trusted: true` for Python | `validation` (runtime or bound) |
| `install` | `kind`, absolute `path`, `trusted: true` for Python | `change`, `inventory` |
| `update` | `kind`, `name`, absolute `path`, `trusted: true` for Python | `change`, `inventory` |
| `remove` | `kind`, `name` | `change`, `inventory` |
| `cancel` | `kind`, `name` | `canceled: true`, `inventory` |

`kind` is `tool` or `project_type`. The update candidate's basename/stem must
match the selected ID. `trusted` must be the exact Boolean true for a Python
runtime check, installation or update; structure checks never execute the
candidate. The page asks for trust on each such operation and never reuses a
previous confirmation. JSON project types do not execute candidate Python.

`inventory` contains `directory`, `tools`, `project_types`, `installed`,
`pending`, and `errors`. The arrays serialize the public core records with
string paths and explicit `available` for runtime records. `errors` maps each
unreadable inventory category to its diagnostic; independent categories remain
visible. A `validation` record includes the original diagnostic, warnings,
identity fields and either `runtime_checked` or `bound`. Structural success
is distinct from runtime availability. A `change` serializes the pending
operation, not an active installation. Operation failures include `error`;
mutations still return the actual inventory when possible. The page matches
responses to the outstanding request and never retries interrupted mutations
automatically. Pending changes require all runtimes using the directory to
close before the next eligible startup; no workspace manifest is introduced.

The adapter lives in `kilin/gui/_plugin_management.py`; the isolated browser
controller in `kilin/gui/web/plugin_panel.js` renders all paths and diagnostics
as text. All installation and activation policy stays in `kilin.plugins`.
See [Plugin API](PLUGIN_API.md#desktop-plugin-management).

## Related

[Tool packages](tool_packages.md),
[Answering pipeline](answering_pipeline.md),
[Source pipeline](source_pipeline.md),
[Configuration](configuration.md).
