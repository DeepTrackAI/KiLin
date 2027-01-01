# Extension interfaces and tool architecture

## Extension philosophy

KíLín can be extended in several places, always by **explicit components that
are checked**: a project JSON can name a tool, but never load Python code. What
is added must keep the origin of every text, the settings and the ownership of
files in a project, and the core must stay usable without Qt. This page tells
where the places are, and what a new component has to do there.

Tools and project types of the user are found by themselves; see the
[plugin API](PLUGIN_API.md#user-storage-discovery-and-validation) for where
they are stored, how far they are trusted and how they are checked. The
[management functions](PLUGIN_API.md#managed-installation-and-deferred-activation)
install, update and remove them at the next start.

| Extension | Where | What must hold |
| --- | --- | --- |
| Project type | `project_types/<type_id>.json`, of KíLín and of the user | All intents, tools, sources and prompts are checked before use. |
| Source format | `sources/extensions/sources_<suffix>.py`, called by `sources.py` | It returns `SourceFile` and `SourceUnit` records with the exact place of each text. |
| Language of the code graph | `retrievals/code_graph/extensions/` | It finds relations without running the code. |
| Tool | `tools/<name>/__init__.py` with a `PLUGIN`, of KíLín and of the user | It checks its settings and follows `ToolRequest`, `ToolContext` and `ToolResult`. |
| Files that a tool brings into a project | `workspace_resources(settings)` of the tool, and `project_layout.py` | It declares safe places; the core installs, and keeps what the user has changed. |
| Behavior of a language model | `LLM`, `GenericLLM`, `LLMRegistry` | A Python class is registered for reliable metadata of a model; other compatible models stay usable. |
| Backend for models | `llm/`, `embeddings.py`, `runtime.py` | Tokenizer, vectors and generation keep their contracts. JSON alone is not enough. |
| Retrieval strategy | `retrievals/strategies/` and `rag.py` | Passages, ranking and places stay aligned. Strategies are part of the source code and cannot be registered. |

## Creating a project type

A project type is a JSON file `<type_id>.json`. It says which files a project
takes, how KíLín routes, searches and answers, and which tools it uses. The
[project-type JSON schema](PROJECT_TYPE_SCHEMA.md) owns every field with its
accepted values, its default and a complete example; the files in
`kilin/project_types/` are examples too.
[Plugin authoring](PLUGIN_AUTHORING.md) tells how to install one.

### The catalog of types

KíLín reads all definitions once for each process: first its own, then those of
the user, each in the order of the file names. A type of KíLín counts before
one of the user with the same ID. The structure of a definition is checked
first, then its tools are looked up and their settings checked. If something is
wrong or a tool is missing, only this type is unavailable. No type is
mandatory, and saved projects can be inspected without any.

```python
import kilin

for type_id, info in kilin.project_type_catalog().items():
    print(type_id, info.origin, info.version, info.schema_version,
          info.available)
    if not info.available:
        print(info.error)
```

A record also has the path of the file and, if the structure is valid, the IDs
of the tools that the type needs. `kilin.project_type_ids()` and
`load_project_types()` list only available types. `kilin.project_type(type_id)`
and `kilin.project_type_raw(type_id)` give copies. Neither a change of these
copies nor of the files has an effect before the next start.
`kilin.plugins.list_project_types()` also has the definitions that were refused
because their ID is taken.

To check a definition without adding it to the catalog, use
`kilin.plugins.validate_project_type()`. `load_project_types(directory)` checks
a whole folder strictly: it refuses an empty folder and any invalid file, and
it keeps a cache of its own, separate from the catalog.

### A project whose type is not available

The project stays in the list, with the ID of its type and the reason. KíLín
never takes another type in its place. Opening such a project fails before a
model is loaded, a file of it is changed or the open project is closed. Install
or correct the type or its tools and restart; the project itself needs no
change.

In the engine protocol of the app, each project of the `projects` event has
`available` (true or false) and `unavailable_reason` (a text or null). The
first available type is offered for a new project. Without any, `settings` has
`profile: null`, `project_types: []` and a `project_type_error`. If the type
that was chosen for a new project is gone, the answer has an error and the
available types, so that the page can ask for defaults of a valid one.

### What a type decides, and what a project can change

- **Sources.** Every project has its files in `sources/`; a type cannot name
  another folder. See the
  [workspace source convention](project_workspaces.md#source-directory-convention).
  It cannot bypass the rules for creating a project or take a folder that is in
  use. A project of every type can be empty.
- **Texts.** Without welcome texts in the type, KíLín shows general ones.
- **Generation.** `generation` gives the temperature and the thinking of new
  projects. What the user sets when creating a project counts before it, and a
  saved project is never changed. See
  [new-project defaults](configuration.md#new-project-generation-defaults).
- **Thinking of an intent.** An intent can switch thinking on or off for its
  direct answers. An intent with a tool cannot, because the tool owns its model
  calls. See the
  [thinking policy](configuration.md#per-intent-thinking-policy).
- **Roles and links of sources.** `source_organization` declares the vocabulary
  and the rules that find links; see the
  [source-organization schema](PROJECT_TYPE_SCHEMA.md#source-organization-declarations).
  The accepted roles and links belong to the project; see
  [Source organization](source_manifest.md).
- **Changes in a project.** `project_behavior.json` can change prompts,
  routing, history, retrieval and the behavior of the intents, and the index
  settings `code_graph` and `document_headers`, but not the IDs of intents or
  their tools. Source cards belong to the saved profile. The changed type is
  checked as a whole. See
  [project behavior overrides](configuration.md#project-behavior-overrides).

Before you use a new type, create a project with it. Check which files it
takes, where the router sends typical questions, whether its tools and
templates are there, and how the app lists it. That a type is valid does not
show that KíLín can read all its formats or answer well in its field.

## Metadata contract for configurable settings

The app and other interfaces show what a setting means. These explanations
stand in `kilin/settings_info.json` and, for tools, in the `settings_info.json`
of each tool; see
[Tool-owned settings information](tool_packages.md#tool-owned-settings-information)
and
[configuration metadata](configuration.md#settings-information-explanations-not-configuration).
They have no values and no ranges: these belong to the code that checks a
setting. Each of these files has to be in the package data of `pyproject.toml`,
which the tests of an installed wheel check.

## Source access by built-in tools

A tool may read what the user has selected in the project, and nothing else.
That one indexed file names another one is no permission to open it.

A tool that works on some of the documents asks for them with
`require_source_services(context, policy, scope)`. The policy says what the
files are for and which roles and relations are permitted, the scope which of
them the request means. KíLín decides from the accepted organization of the
project and gives `ToolSourceServices` for exactly these files. All services of
one run belong to the same state of the sources and the index:

- `rank()` and `retrieve()` search these files only. Files that are there only
  to be looked up, such as a bibliography, are not ranked as evidence.
- `read_bytes()` gives the content of one of them, after comparing it with the
  indexed state, and only from inside the workspace.
- `validate()` has to be called before something is saved.

A missing service, a file that is not permitted and a state that has changed
are errors. They are no reason to search everything or to open a file directly.

For example, `reference_check` gets the bibliography files of a paper from
`citing.view.lookup` and reads them with `optional_source_bytes(citing, path)`,
which uses `read_bytes()`. If such a file is missing or ambiguous, no other
file is taken in its place. The complete list of files stays available for
tools that are about all files, such as `project_inventory`.

See the [source-view services](PLUGIN_API.md#source-view-services) for API
details and the [security policy](security.md#workspace-source-access-policy)
for workspace containment and the limits of these checks.

## Source reader/extractor contract

`sources/sources.py` calls the module for a file extension under
`sources/extensions/`. Such a module can have three functions:

- `extract_source_units(...)`, with the signature that the caller expects,
  divides a file into units. Every module has it.
- `read_source_file(path, relative_path)` loads a file that is not UTF-8 text,
  such as a PDF or a Word file (`.doc`, `.docx`).
- `extract_code_units(source_file)` is for a format that can be text or code,
  such as HTML. When a project reads files as code (`as_code=True`),
  `read_source_file` is skipped, the file is kept as it is written, and this
  function divides it.

The records must have consistent relative paths, the exact text, the first and
last line, and valid symbols, sections and cells. Reading a file never runs its
code.

To add an extension:

1. Settle whether the file is binary or UTF-8, and what it needs beyond the
   usual dependencies.
2. Make units in a stable order, with the right places.
3. Connect it, and test empty, damaged and very large files. That a file is
   named `.pdf` does not mean that it is one.
4. See to it that the preview of a citation understands the places, above all
   lines that count within a page of a PDF or a cell of a notebook.
5. Check the identities of passages, the source manifest and the reuse of an
   index.
6. Add the extension to a project type **only if** projects of this type should
   take such files by themselves. A file that the user adds explicitly follows
   other rules.

The relations between functions in Python, MATLAB, JavaScript, R and HTML are
found under `retrievals/code_graph/extensions/`. They are good guesses from the
text, not a complete analysis. A plain call is matched only to names of the
same language; notebooks count as Python. A language that calls into another
one declares `CALLS_INTO`: the prefix that it writes before such a call, and
the file type of the other language. MATLAB's `{"py": ".py"}` links
`py.helpers.smooth(x)` to the Python function, and HTML's `{"": ".js"}` lets a
handler in the page reach JavaScript by its plain name.

The kinds of passages of a new language belong in `sources/source_kinds.py`:
functions and methods in `CALLABLE_KINDS` (methods also in `METHOD_KINDS`),
classes in `CLASS_KINDS`, code at the top of a file in `MODULE_CONTEXT_KINDS`,
and the prefix in `CODE_KIND_PREFIXES`. Retrieval then follows the functions
through the code graph and searches their passages with the path of the file,
as for Python. A kind that is left out is still indexed and found; it only
misses this.

## Source-card kind contract

A source card describes a whole source; cards are optional.
`retrievals/source_cards/` defines what a kind of card needs:

- A `SourceDescriptor` has the identity of the file and the IDs of its
  passages. It does not guess a kind from the file extension.
- A `SourceCard` has metadata, statements with the passages that they come
  from, and fingerprints of the source, the generation and the check.
- A `SourceCardResult` says whether a card is `valid`, `not_applicable` or
  `failed`, apart from its content.
- A `SourceCardKind` is a trusted Python class with `identifier`,
  `schema_version`, `validation_version`, `precheck(source)` and
  `validate(card)`. `precheck` calls no model. `False` means that the source is
  certainly not of this kind; `True` does not mean that it is.
- The `SourceCardRegistry` refuses names that are taken or unknown and cards of
  an old version, checks where the statements come from, and then calls the
  kind's own checks. A kind is registered in the source code; a project JSON
  cannot name a module.

The kind `scientific_paper` has bibliographic metadata and cited aims, methods,
data, findings and limitations. Its `precheck` does not decide that a PDF is a
paper: the same model call that writes the card confirms or refuses this. A
statement may only cite passages that the call was given. A new kind has its
own fields, instructions and checks under the same contract.

Project types can use registered kinds. With the strategy `source_first`, as in
the packaged literature intents, the cards are one of the channels of the
search. See
[source-card contracts](retrieval_pipeline.md#generic-source-card-contracts)
and [scientific-paper cards](retrieval_pipeline.md#scientific-paper-cards).

## Implementing a built-in tool

![An intent names a tool, the registry finds it, its run function gets a ToolRequest and a ToolContext, and returns a ToolResult that becomes a turn of the chat.](figures/tool-contract.svg)

*Figure: What a tool gets, what it does, and what it returns.*

An intent of a project type names a tool and its settings. The registry finds
the tool and checks the settings. Its `run()` gets the request and the services
that it may use. Most tools settle which documents are meant, show their plan
if it is large, read and ask the models, check what they reply, and put the
answer together. A part that fails is named, and never counts as "nothing
found". KíLín checks the citations of the result, saves it as a turn of the
chat, and shows it. Asking the user and writing a PDF are services that only
some hosts have.

The [standard tool layout](tool_packages.md#standard-tool-layout) shows the
files of a package. Its `PLUGIN` is a `Tool`, described in the
[public plugin API](PLUGIN_API.md#descriptor-and-settings): name, versions,
settings parser, `run()`, and these optional functions:

- `follows_up` or `follows_up_when` says that the tool works on an earlier
  answer, always or for some questions.
- `second_opinion` says that the tool lists, counts or quotes and does not
  answer a question. The larger of the router model and the answering model then
  [checks the choice of the router](answering_pipeline.md#a-second-opinion-on-reports).
- `repetitive_replies` says that the model's replies to the tool's own requests
  can repeat themselves rightly, such as a label for each of many items. They
  are then not [stopped for it](model_management.md#repetition-detection).
- `routing(settings, project_root, others)` adds cues and a description to the
  intent before a question is routed, from the files of the project. In this
  way `generate_paper_summary` tells the router which report templates there
  are.
- `workspace_resources(settings)` names files that a new project gets.
- `source_policies(settings)` names the roles and relations that the settings
  use, so that unknown ones are refused with the settings. It permits no
  access.

For a tool of your own, follow the [authoring guide](PLUGIN_AUTHORING.md) and
do not change the installed package. To add a tool to KíLín:

1. Create the package with its checked settings, their parser and `run()`. Say
   in its README what it does, costs and leaves out, with every default.
2. Use shared private services where they do what you need. Do not import
   another tool. Put words and texts into [`languages/en.py`](languages.md).
3. Export the descriptor as `PLUGIN`, and name the tool in an intent of a
   project type. The registry finds it without a list; a tool that no intent
   names is never used.
4. Add tests under `tests/kilin/tools/<name>/`: parsing, invalid settings,
   results, what happens when a model call fails, and declared resources. A new
   shared module has its own tests under `_shared/`.
5. Put the JSON files, the README and the resources into the package data of
   `pyproject.toml`, and check an installed wheel. Imports from a source
   checkout do not show that a file is missing.

Do not build a second system for settings, repeated calls or saved files: use
[the services for model calls](tool_packages.md#generation-settings-for-tools),
for [partial results](tool_packages.md#partial-tool-completion) and for
[output files](tool_packages.md#generated-output-safety).

### Request and context

A `ToolRequest` has the question, the user's own words from which terms may be
taken, the earlier turns that the question points back to, the answer guidance,
and the user's wishes for answers. A `ToolContext` has the services: the
indexed passages and their ranking, files and source views, the router and the
answering model, progress messages, confirmation and choice, the trace, and a
PDF writer if there is one. A service that the host does not have is `None`,
and the tool has to work without it or say what is missing. The
[public plugin API](PLUGIN_API.md#execution-context-and-data-records) describes
every field.

A `ToolResult` has the answer in Markdown, the evidence whose numbers the
answer cites, a summary for the saved turn, and whether the answer has already
been streamed; see
[Results, failures and interactions](PLUGIN_API.md#results-failures-and-interactions).

`parse_settings` refuses unknown names and wrong values before a model runs.
`run()` returns a complete result or raises an error. A tool that needs many
model calls makes a `ToolPlan` and asks with it, as its settings say; see
[Asking before a run](tool_packages.md#asking-before-a-run).

### Available built-in tools

![Five ways in which tools use the documents of a project: some passages, one whole document, a part of every document, every whole document, or no document.](figures/tool-reading.svg)

*Figure: How much of the documents each tool reads.*

The request decides how much a tool reads, and so how long it takes and what it
can miss:

- **Some passages.** `suggest_reference`, `reference_check`, `paper_overview`,
  the quick answer of `find_fact`, and `show_source` read passages that a
  search finds or an earlier answer cited. This takes one or a few calls. What
  the search does not find, the answer cannot tell.
- **One whole document.** `batch_review`, `generate_paper_summary` and
  `writing_check` read it in order, with one call for each part or paragraph.
- **A part of every document.** `project_summary` reads an excerpt of each,
  with one call for each document.
- **Every whole document.** `find_fact` reads every passage and `find_passages`
  every sentence with the model, which can take many calls. `scan_and_list` and
  `batch_classify` find words with code; only the second one asks the model, to
  sort what was found.
- **No document.** `project_inventory` uses the list of files and the index,
  `filter_results` the items of an earlier answer, and `assistant_guide` the
  suggested questions.

| Tool | What it does | Reference |
| --- | --- | --- |
| `assistant_guide` | Answers "What can you do for me?" with example questions about the project's own files. | [README](../kilin/tools/assistant_guide/README.md) |
| `project_inventory` | Counts and lists the files of the project, and names those without searchable text. | [README](../kilin/tools/project_inventory/README.md) |
| `scan_and_list` | Counts and lists every place where a word or phrase stands. | [README](../kilin/tools/scan_and_list/README.md) |
| `batch_classify` | Finds these places and sorts them into groups. | [README](../kilin/tools/batch_classify/README.md) |
| `find_passages` | Lists every sentence, or every file, about a topic. | [README](../kilin/tools/find_passages/README.md) |
| `find_fact` | Finds a fact or a complete list, in one document or in all. | [README](../kilin/tools/find_fact/README.md) |
| `filter_results` | Narrows down what an earlier answer listed. | [README](../kilin/tools/filter_results/README.md) |
| `show_source` | Shows the exact text behind an earlier answer, and explains it if asked to. | [README](../kilin/tools/show_source/README.md) |
| `batch_review` | Reads one whole document and answers a question about it. | [README](../kilin/tools/batch_review/README.md) |
| `paper_overview` | Gives a short summary of one paper in the chat. | [README](../kilin/tools/paper_overview/README.md) |
| `generate_paper_summary` | Writes a report on one paper from a template. | [README](../kilin/tools/generate_paper_summary/README.md) |
| `project_summary` | Writes one report on all documents from a template. | [README](../kilin/tools/project_summary/README.md) |
| `reference_check` | Checks the references of a paper, where they are cited, and whether the cited works support it. | [README](../kilin/tools/reference_check/README.md) |
| `suggest_reference` | Finds papers of the project that could be cited for a statement. | [README](../kilin/tools/suggest_reference/README.md) |
| `writing_check` | Checks grammar, style and consistency of a document, and suggests changes. | [README](../kilin/tools/writing_check/README.md) |

Their results, costs and questions to the user differ. Read the README of a
tool before you build on it.

## Workspace resources are declared, not blindly copied

A tool that brings files into a project, such as templates, returns them as
`WorkspaceResource` from its `workspace_resources(settings)`. It does not copy
them. The [resource contract](project_workspaces.md#tool-resource-contract)
owns where they may go, what happens with a name that is taken, and that files
of the user are kept.

A project gets a file only if its type and the settings of the tool need it,
not because the package has it. Test a new project, and a project that is
opened again after the user has changed or deleted the file: opening never
brings it back; only an explicit repair does.

## Shared private services

`tools/_shared/` has what several tools need. These modules are private: use
them inside KíLín if they do exactly what you need, and move a rule of one tool
there only if another tool really follows the same rule. The
[module map](module_map.md) lists all of them:

- **Choosing files and documents:** `search_sources`, `choose_document`,
  `group_reading`, `earlier_turns`, `source_access`, `paths`.
- **Finding words and sentences:** `terms`, `term_filter`, `mentions`,
  `scan_settings`, `sentences`, `latex_text`, `code_text`.
- **Reading and judging with a model:** `document_notes`, `enough_evidence`,
  `model_results`, `claims`, `_rating`.
- **Citations and references:** `citations`, `references`, `author_year`.
- **Reports:** `report_templates`, `report_selection`, `report_headlines`,
  `report_numbers`.
- **Plans, long lists and files:** `planning`, `long_lists`, `outputs`.

Tools that read documents check their citations with `citations.py`. A number
or a range of at most 100 passages counts if all its passages exist. If a part
of a range does not exist, nothing of this range becomes evidence. Numbers
without a passage stand in `invalid_citations` of the summary, and ranges that
cannot be read or go too far in `invalid_citation_groups`. That a passage
exists does not mean that it supports the statement.

The two report tools share the format of the templates, its parser and the
checks of a report (`report_templates.py`), each with its own limits
(`TemplateRules`). `report_selection.py` finds the templates of both in their
own folders, recognizes paths and the scope of a request, and asks when a name
can mean two reports, so that a name never leads to the wrong tool. Each tool
has its own loader, texts, words for the router and question for the user.
`generate_paper_summary` also has `_report_template.py` with its limits and
`_report_format.py`, which turns a report into HTML for the PDF. The PDF writer
belongs to the GUI (`_report_pdf.py`); without Qt, tools save Markdown.

## Extending models or retrieval

An `LLMRegistry` can choose a Python class for a language model from its
`ModelSignature`. `create_llm(..., registry=...)` uses it after loading the
model; `describe_llm(..., registry=...)` looks at the metadata on the disk
without loading weights. One certain match selects the class. With no match or
several, `GenericLLM` is used. Errors in a matcher, in the configuration or
while loading are raised. Such a registry is made in Python; it does not find
or install plugins. See
[Model management](model_management.md#independent-llm-generation).

A new backend is a change of the source code. It needs finding and downloading
models with explicit permission, loading of model and tokenizer, the format of
a chat, generation, normalized embeddings, cleaning up, and tests on hardware
that it supports.

A new retrieval strategy must keep the exact `Chunk` records, their places, the
identity of the index and the way in which rankings are joined, and it has to
be built into `RAGSession`. It can change the order of the evidence, and so the
answers, without any change of the index files.

## Tests and review checklist

- Unknown tools, settings and references of intents are refused.
- Return types and places of texts are checked. Damaged sources and unusable
  replies of a model are handled without repeating calls in secret.
- Models, sources and files are reached only through the services of the core.
- The `summary` of a tool can be written as JSON, and its citations fit its
  evidence.
- Declared files cannot leave the project or overwrite what the user has
  changed.
- `kilin` can be imported without Qt, and the tool works without the app.
- A new project and one that is opened again both work, and saved state is
  kept.
- README, docstrings and the [module map](module_map.md) say what the code
  does.

Run the
[tests of dependencies between tools](../tests/kilin/tools/test__architecture.py),
[of declared files](../tests/kilin/tools/test__resources.py),
[of project types](../tests/kilin/test__project_type_contract.py) and
[of the READMEs of the tools](../tests/kilin/tools/test__readmes.py), and those
of the package. Change the intent that uses the tool, the docstrings, the
README, the package data and the module map together. A change of a source
format also needs the checks of places, citations and caches in
[Source pipeline](source_pipeline.md#change-impact-and-verification). What
belongs to the GUI is checked with Qt on a supported system. See
[Development](development.md) for the complete procedure.

## Desktop plugin management protocol

The application-level Plugins panel uses the same local QWebChannel and
JSON-line engine transport as the [GUI protocol](gui_protocol.md). The
`ChatBridge.choosePluginPath(kind)` slot returns a native folder (`tool`) or
JSON (`project_type`) selection, or an empty string on cancellation. It does
not validate or execute code. `ChatBridge.managePlugins(request_json)` forwards
a JSON object in the engine command `{"action": "plugin_management", "request":
{...}}`.

Each request contains a nonempty string `request_id` and `operation`. The
engine emits a `plugins` event with the same `request_id` and `operation`, plus
operation-specific fields below. The adapter does not require an open project
or load models, and errors do not close an active session.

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
identity fields and either `runtime_checked` or `bound`. Structural success is
distinct from runtime availability. A `change` serializes the pending
operation, not an active installation. Operation failures include `error`;
mutations still return the actual inventory when possible. The page matches
responses to the outstanding request and never retries interrupted mutations
automatically. Pending changes require all runtimes using the directory to
close before the next eligible startup; no workspace manifest is introduced.

The adapter lives in `kilin/gui/_plugin_management.py`; the isolated browser
controller in `kilin/gui/web/plugin_panel.js` renders all paths and diagnostics
as text. All installation and activation policy stays in `kilin.plugins`. See
[Plugin API](PLUGIN_API.md#desktop-plugin-management).

## Related

[Tool packages](tool_packages.md), [Answering pipeline](answering_pipeline.md),
[Source pipeline](source_pipeline.md), [Configuration](configuration.md).
