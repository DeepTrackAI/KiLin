# KíLín technical documentation

How KíLín works, and what a change has to keep, for people and agents who use it
from Python, extend it or maintain it. The main [README](../README.md) tells how
to install it, the [README of the interface](../kilin/gui/README.md) how to use
the app, and the [tutorials](../tutorials/) show each part in a notebook.

![Everything happens on your computer: KíLín reads your documents into passages, finds those for your question, and a language model or a tool writes an answer whose citations lead back to the passages. Programs and models come from the network, and references if you allow it.](figures/glance.svg)

*Figure: From your documents to an answer that you can check, on your computer.*

KíLín reads copies of your documents and divides them into passages, which know
their file and place. For a question it finds the passages that fit, by meaning,
words and code. A language model on your computer, or a tool, writes the answer,
and the citations are compared with the passages. A click on a citation shows
its passage in the document. The chat is saved, with what KíLín should remember,
and reports become files of the project.

## Where to begin

| You want to | Read first | Then |
| --- | --- | --- |
| Understand the system | [Architecture](architecture.md) | [Module map](module_map.md), and the page of the part |
| Upgrade, or know what does not work yet | [Upgrading, and known problems](upgrading.md) | [Installers](release.md) |
| Know why an answer is as it is | [Answering pipeline](answering_pipeline.md) | [Retrieval](retrieval_pipeline.md), [Trace recording](trace_recording.md) |
| Add or update documents | [Project workspaces](project_workspaces.md) | [Roles and links of sources](source_manifest.md) |
| Know how files are read | [Source pipeline](source_pipeline.md) | [Signs in PDFs](pdf_signs.md), [saved indexes](retrieval_pipeline.md#index-persistence-and-identity) |
| Correct what KíLín reads in a paper | [Paper formats](paper_formats.md#if-kílín-reads-a-paper-wrongly) | [Signs in PDFs](pdf_signs.md) |
| Write a project type or a tool | [Plugin authoring](PLUGIN_AUTHORING.md) | [Project-type schema](PROJECT_TYPE_SCHEMA.md), [Tool API](PLUGIN_API.md) |
| Change the app | [GUI architecture](gui_architecture.md) | [GUI protocol](gui_protocol.md), [Conversation ownership](conversation_ownership.md) |
| Compare answers before and after a change | [Tutorial 240](../tutorials/240_system_tests.ipynb) | [System testing](system_testing.md#a-test-suite-of-your-own), [Performance](performance.md) |
| Test, build or release | [Development](development.md) | [Versioning](versioning.md), [Installers](release.md) |

## All pages, in reading order

**Each rule has one detailed home.** Other pages say as much as they need to be
understood, and link to it. In doubt, the code under `kilin/` counts, with its
checked resources: a page that differs from it is wrong, and an error in the
code is reported separately, not described away.

### Start

| Page | What it tells |
| --- | --- |
| [Architecture](architecture.md) | The parts of KíLín, which one may use which, and how long their state lives |
| [Upgrading, and known problems](upgrading.md) | What to do before a new version, what is different afterwards, and what does not work yet |
| [Security](security.md) | What is trusted, where sensitive data are, what KíLín does not promise |

### Projects and settings

| Page | What it tells |
| --- | --- |
| [Project workspaces](project_workspaces.md) | The folders of a project: how it is made, opened and changed, and what stays after a failure |
| [Accepted source organization](source_manifest.md) | Roles of files and links between them: format, preview and apply, updates |
| [Configuration](configuration.md) | Who owns a setting, which value counts, and what a project can change |
| [Packaged defaults](package_defaults.md) | Every key of the core's defaults, with its bounds and effect. Those of a tool are in its README |

### From a file to an answer

| Page | What it tells |
| --- | --- |
| [Source pipeline](source_pipeline.md) | Which files are read, how, and how they become passages with their place |
| [Signs in PDFs](pdf_signs.md) | Why PDFs lose signs, the table that brings them back, the signs that people type in another way, and how to add one to either table |
| [Paper formats](paper_formats.md) | What publishers print around the text of a paper, how KíLín keeps it apart, and how to add a format |
| [Retrieval pipeline](retrieval_pipeline.md) | How passages and documents are ranked and chosen, and how indexes are saved |
| [Answering pipeline](answering_pipeline.md) | One question from the routing to the saved turn: history, completeness, citations, partial results, regenerating |
| [The chat itself](about_the_chat.md) | Outline of a chat, overview of a project, questions about what was said, and what KíLín always remembers |
| [Conversation memory](conversation_memory.md) | Likes, exclusions, and the search in earlier messages |
| [Model management](model_management.md) | Loading models, their settings and limits, seeds, and language models without a project |
| [Languages](languages.md) | Where the words are by which KíLín recognizes messages and documents, and how to add a language |

### Tools and project types

| Page | What it tells |
| --- | --- |
| [Plugin authoring](PLUGIN_AUTHORING.md) | Making tools and project types of your own, step by step, also with a language model |
| [Project-type schema](PROJECT_TYPE_SCHEMA.md) | Every field of a project type. [Changes](PROJECT_TYPE_SCHEMA_CHANGELOG.md) |
| [Tool API](PLUGIN_API.md) | What a tool gets, returns and may import; installing and discovering plugins. [Changes](PLUGIN_API_CHANGELOG.md) |
| [Tool packages](tool_packages.md) | What all tools have in common: settings, reading, model calls, files that they write |
| [Extension interfaces](extension_interfaces.md) | Adding a type, reader, source card or tool to KíLín itself, and the [list of its tools](extension_interfaces.md#available-built-in-tools) |

### The app

| Page | What it tells |
| --- | --- |
| [README of the interface](../kilin/gui/README.md) | Using the app, and where its parts are |
| [GUI architecture](gui_architecture.md) | The processes, what happens in them, and who shows what |
| [GUI protocol](gui_protocol.md) | All commands and events between the page and the engine |

### Records, tests and measurements

| Page | What it tells |
| --- | --- |
| [Conversation ownership](conversation_ownership.md) | The file of a chat: its format, who may write it, and how it is kept intact |
| [Trace recording](trace_recording.md) | What KíLín records of its work, when it is written, and what a failure does |
| [Trace architecture](trace_architecture.md) | How the trace files are built and numbered. [Changes](TRACE_FORMAT_CHANGELOG.md) |
| [System testing](system_testing.md) | Recording a session, replaying it and comparing the answers; a test suite of your own |
| [Performance](performance.md) | Measuring with traces, and what the times mean |

### Development and releases

| Page | What it tells |
| --- | --- |
| [Development](development.md) | Style, tests, GitHub's checks, packages, and the steps of a release |
| [Module map](module_map.md) | Every Python module, and the page that explains it |
| [Architecture diagrams](diagrams.md) | The figures, their rules and their pages |
| [Versioning](versioning.md) | The releases, what has a version, and when it is raised |
| [Installers for macOS and Windows](release.md) | How they are built, what they install, updates and failures, manual tests, signing |
| [README publication](readme_publication.md) | Links of the main README on GitHub and on PyPI |

## Change-impact navigator

These are starting points, not exhaustive test selections. Read the primary
contract, inspect the listed implementation and its callers, then expand the
regression set for the actual change. Owner pages explain design rationale,
invariants, failure boundaries and native/model checks that substitutes cannot
cover. The [verification procedure](development.md#pull-request-verification-procedure)
still applies after a focused subset passes.

| Proposed change | Contract to read first | Update/review together | Representative verification |
| --- | --- | --- | --- |
| Create/open projects or change their layout | [Workspaces](project_workspaces.md) | Reservation, profile publication, resources, GUI activation and saved-layout compatibility. | [Creation](../tests/kilin/test_project__creation.py), [transactions](../tests/kilin/test__project_transactions.py), [GUI creation](../tests/kilin/gui/test_engine__creation.py) |
| Import, synchronize or remove sources | [Source pipeline](source_pipeline.md), [workspace updates](project_workspaces.md#explicit-imports-and-source-selection) | Selection, provenance/version records, original-file protection and explicit index refresh. | [Source management](../tests/kilin/test_workspace__source_management.py), [source changes](../tests/kilin/test_workspace__source_changes.py) |
| Change accepted source roles, links or settings | [Source manifest](source_manifest.md) | Selected inventory, graph validation, creation journal, revision/content ownership and replay boundaries. | [Manifest](../tests/kilin/test_source_manifest.py), [recording validation](../tests/kilin/system_testing/test_experiment.py) |
| Add a reader or change chunk boundaries | [Source extensions](extension_interfaces.md#source-readerextractor-contract) | Dispatch, exact text/coordinates, citation previews, chunk IDs and cache reuse. | [Readers](../tests/kilin/sources/), [chunking](../tests/kilin/test_chunking.py), [index provenance](../tests/kilin/test_rag__index_provenance.py) |
| Add a sign to the table for PDFs | [Signs in PDFs](pdf_signs.md#add-a-sign) | Paper and page of the entry; projects read their PDFs again once. | [Table](../tests/kilin/sources/pdf_signs/test_table.py), [look-up](../tests/kilin/sources/pdf_signs/test__pdf_signs.py) |
| Add a sign that people type in another way | [Signs in PDFs](pdf_signs.md#signs-that-people-type-in-another-way) | Which sign is typed and which is printed; no file is read again. | [Table](../tests/kilin/sources/test_typed_signs.py), [search](../tests/kilin/tools/_shared/test_terms.py) |
| Add the lines of a publisher to the table of paper formats | [Paper formats](paper_formats.md#add-a-format) | Paper and page of the entry, invented names in its example; projects read their PDFs again once. | [Table](../tests/kilin/sources/pdf_marks/test_table.py), [rule](../tests/kilin/sources/pdf_marks/test__pdf_marks.py) |
| Change how tables are written or found | [Tables](source_pipeline.md#tables) | All readers that write them, rows as sentences in the tools, reader versions; projects read these files again once. | [Text of tables](../tests/kilin/sources/test__tables.py), [tables of PDFs](../tests/kilin/sources/extensions/test__pdf_tables.py), [rows as sentences](../tests/kilin/tools/_shared/test_sentences__tables.py) |
| Change retrieval, expansion or saved indexes | [Retrieval](retrieval_pipeline.md) | All channel depths/order, model identity, evidence labels, checksum and empty-state behavior. | [Retrieval](../tests/kilin/retrievals/), [RAG corrections](../tests/kilin/test_rag__retrieval_corrections.py), [empty projects](../tests/kilin/test_rag__empty_workspace.py) |
| Change answer completion or tool model calls | [Answering](answering_pipeline.md), [tool policy](tool_packages.md#generation-settings-for-tools) | Side-call isolation, thinking/budgets, retries, partial status, usage and committed history. | [Completion](../tests/kilin/test_rag__completion.py), [recovery](../tests/kilin/test_rag__tool_recovery.py), [budgets](../tests/kilin/test_rag__tool_budgets.py) |
| Add a project type, tool or template | [Extensions](extension_interfaces.md), [Plugin API](PLUGIN_API.md) | Parser/registry, intents, settings/resources, package data, local README and module map. | [Type contracts](../tests/kilin/test__project_type_contract.py), [tool boundaries](../tests/kilin/tools/test__architecture.py), [resources](../tests/kilin/tools/test__resources.py) |
| Change the outline, questions about the chat or what is remembered | [The chat itself](about_the_chat.md) | Words of the language files, prompts of later answers, `memory/remembered.json`, the app's lists. | [Questions](../tests/kilin/test_about_chat.py), [what to remember](../tests/kilin/test_to_remember.py), [outline](../tests/kilin/test_conversation_outline.py) |
| Change model loading or generation controls | [Models](model_management.md) | Backend/tokenizer, history, completion metadata, download policy, cleanup and saved configuration. | [Runtime](../tests/kilin/test_runtime.py), [chat units](../tests/kilin/test_chat.py), [embedding units](../tests/kilin/test_embeddings.py) |
| Change defaults or saved settings | [Configuration](configuration.md) | Owning JSON/validator, initialization versus reopening, GUI controls and cache invalidation. | [Core defaults](../tests/kilin/test_defaults.py), [tool settings](../tests/kilin/test_tool_settings.py), [documented values](../tests/setup/test__documentation_assets.py) |
| Change conversation fields or writer ownership | [Conversation ownership](conversation_ownership.md), [conversation memory](conversation_memory.md), [traces](trace_recording.md) | Store/logger/RAG/GUI writers, old-state fixtures, lock cleanup and trace consumers. | [Format](../tests/kilin/test_conversation_format.py), [ownership](../tests/kilin/test_conversation_ownership.py), [lifecycle](../tests/kilin/test__conversation_lifecycle.py) |
| Change GUI commands, events or Stop | [Protocol](gui_protocol.md), [GUI lifecycle](gui_architecture.md) | Bridge, input thread/dispatcher, interactive waits, page state and actual committed results. | [Commands](../tests/kilin/gui/test_engine__protocol.py), [bridge](../tests/kilin/gui/test_window__bridge.py), [resume](../tests/kilin/gui/test_engine__resume.py), [native smoke](../tests/kilin/gui/test__webengine_smoke.py) |
| Change tracing or performance analysis | [Traces](trace_recording.md), [measurements](performance.md) | Event producers, projection, checkpoint/failure policy, parser fixtures and privacy. | [Trace logger](../tests/kilin/test_trace_logging.py), [benchmark parser](../tests/test__trace_benchmark.py) |
| Change an installer or the release workflow | [Installers](release.md) | Launcher, updates and locks, version numbers, names of the files, the user's projects and plugins. | [macOS builder](../tests/setup/test__macos_builder.py), [Windows installer](../tests/setup/test__windows_installer.py), [release workflow](../tests/setup/test__native_release_workflow.py) |

## Coverage and limits

The [module map](module_map.md) assigns every production Python module to a
primary reference. The [diagrams](diagrams.md) are editable schematics of
boundaries and flows, not exhaustive API/state-machine specifications. Source
and owner-page conditions take precedence over a simplified arrow or caption.

Documentation checks verify links, inventories, selected source-backed
contracts and organization. They do not establish that every prose claim is
correct, that evidence is factually sufficient, or that native models and Qt
work on every host. Distinguish observed behavior, tested guarantees and
proposals in reviews; do not fill gaps with architectural intent.

## Related

[Integrated-documentation maintenance](development.md#maintaining-an-integrated-reference),
[PR verification](development.md#pull-request-verification-procedure),
[README publication](readme_publication.md),
[diagram maintenance](diagrams.md#maintaining-the-figures).
