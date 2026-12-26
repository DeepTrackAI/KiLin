# KíLín architecture

## Purpose and current scope

KíLín is a local-first question-answering application and extensible Python
framework for working with user-supplied code and literature. Project types
are provided through validated JSON definitions. It provides a core API,
retrieval, locally executed model sessions, structured conversations,
registered distribution and trusted user tools, and an optional desktop
interface. Both extension categories support user-level installation and
restart-based activation. Autonomous multi-agent operation, sandboxed code
execution and distributed inference are not established capabilities.

A major design invariant is that importing `kilin` does not construct a
model or start Qt. Project creation, source ownership, indexing, retrieval,
conversation persistence and tool contracts are core responsibilities. The
GUI is an adapter over these operations. See the source-level package facade
at [`kilin/__init__.py`](../kilin/__init__.py) to distinguish exported
names from private implementation functions.

## Executable boundaries

![Python clients and an optional Qt desktop both use the same GUI-independent KíLín core.](figures/architecture.svg)

*Figure: The optional desktop has its own Qt-to-engine transport; the Python core owns projects, retrieval, answering and local persistence.*

The diagram is conceptual, not a claim that all calls form one synchronous
stack. The Qt window manages a child process; the engine dispatches commands
and emits JSON events. Tool confirmation can interrupt normal command
processing while an answer waits for a choice. The exact wire contract is in
[GUI protocol](gui_protocol.md), not this overview.

There are three distinct kinds of state: (1) packaged resources in the
installed module, (2) user-owned project files and application preferences,
and (3) live session state (loaded model references, in-memory turns, frontend
presentation state). Their lifetimes and owners must not be conflated.

## Main core components

| Layer | Modules and responsibility |
| --- | --- |
| API and entry points | `kilin/__init__.py` is the curated public facade; `cli.py` starts the optional GUI and prints the version inventory of `versioning.py`; `gui/__main__.py` launches the GUI directly. |
| Project lifecycle | `project.py` validates `profile.ini`, creates/opens workspaces; `project_layout.py` plans shared folders and tool resources. |
| Settings | `defaults.py` reads the packaged defaults; `project_type.py` reads project types; `project_behavior.py`, `tool_settings.py` and `model_settings.py` keep what a project changes; `settings_info.py` explains every setting. |
| Languages | `languages/` holds the words that KíLín recognizes and the texts that it writes without a model. |
| Workspace contents | `workspace.py` imports cumulative sources; `project_files.py` edits outputs/templates; `workspace_resources.py` validates packaged resource declarations. |
| Accepted source organization | `source_manifest.py` owns revisioned semantic roles and links; `source_organization.py` validates vocabulary; `source_views.py` resolves operation-specific membership against the selected physical generation. |
| Selection and text | `repository.py` enforces scan policy and manifests; `sources/` supplies readers and provenance-bearing source units; `chunking.py` creates bounded chunks. |
| Retrieval | `retrievals/` builds semantic, lexical, graph and optional source-card indexes, persists validated records, fuses rankings and identifies named-document context. |
| Answering | `rag.py` coordinates an operation; `answering.py` routes intents and selects history; `chat.py` retains conversation state while borrowing an LLM; `embeddings.py` produces query/document vectors. |
| Models | `llm/` owns standalone generation, per-call settings/results, behavior selection and backend resources; `runtime.py`, `model_defaults.py`, `huggingface.py`, `query_formats.py` choose backends, model IDs, cached snapshots and embedding-query formats. |
| Tools | `tools/_registry.py` resolves configured distribution and trusted user tool packages; `_contract.py` defines requests, context, and results; `_shared/` holds reusable private services. |
| Plugin lifecycle | `plugins/` owns extension discovery, validation, installation and deferred activation. |
| Conversation | `conversations.py` owns the project catalog; `conversation_format.py` defines the stored state; `conversation_ownership.py` coordinates writers; `atomic_writes.py` replaces one file safely. |
| Conversation memory | `conversation_memory/` owns feedback, derived memory indexing, retrieval and historical recall, independently of original source evidence. |
| Diagnostics | `trace_logging.py` implements optional diagnostic events and shared conversation checkpoints; `docs/performance.md` describes trace-derived benchmarking. |
| System testing | `system_testing/` validates recordings, generates references, replays recorded operations and compares results. |
| Desktop | `gui/engine.py` orchestrates core operations; `window.py` owns Qt/QProcess/QWebChannel; `web/app.js` owns frontend state; supporting GUI modules own preferences/model choices/PDF rendering. |

The [module map](module_map.md) assigns all implementation modules (including
individual tools and language-specific readers) to a document. Module
imports and `__all__` declarations define actual callable boundaries;
architecture tables are explanatory, not an alternate API specification.

### Project-type identity

`ProjectTypeId` identifies a validated `ProjectType` configuration;
`ProjectProfile.type_id` selects it for a workspace. The catalog discovers
distribution definitions first, followed by user definitions, in filename
order within each group. Invalid definitions are inspectable but unavailable;
distribution IDs take precedence over conflicting user IDs. No particular
type ID is mandatory. See [extension interfaces](extension_interfaces.md#creating-a-project-type)
for catalog behavior, [configuration](configuration.md#canonical-identifiers-and-schemas)
for field names and [project workspaces](project_workspaces.md) for empty
creation and later source import.

## Lifecycle of a project

1. **Select sources.** The scanner previews a directory with packaged and
   caller-supplied filters. Explicit individual-file imports have separate
   eligibility rules and must not be inferred from directory preview alone.
2. **Create workspace.** Core creation validates and reserves a fresh
   destination, initializes resources and sources, and publishes the profile
   last. Opening saved state and later imports/synchronization are separate
   operations. See [workspace ownership](project_workspaces.md#creation-opening-and-explicit-updates)
   for collision and rollback rules, including empty projects.
3. **Open session.** `RAGSession` opens the project, resolves the
   conversation path and establishes conversation ownership through the
   trace or an explicit lock when tracing is disabled. It validates saved
   conversation state before project diagnostics, indexing or model
   construction. After preparing project diagnostics and selecting a
   backend, it loads the embedding model, builds or reuses retrieval
   indexes and prepares configured source cards. It then loads the main
   answering model, restores conversation history and applicable saved
   generation settings, and reports readiness.
4. **Answer.** Project-type intents determine routing, history policy,
   retrieval mode and optional tool. Source-aware operations resolve the
   accepted semantic graph and physical selection under the effective policy.
   Logical grouping does not change physical evidence coordinates. Evidence
   and its provenance accompany the model or tool answer; successful turns
   are checkpointed. Conversation memory provides separate historical
   context, not additional original source evidence.
5. **Resume.** Conversation selection and metadata are managed separately
   from loading an answer model. A session can change conversations without
   rebuilding indexes or models (subject to any encountered errors).
6. **Close/recover.** Session cleanup releases model references and
   conversation ownership; persistent indexes and completed turns remain.

See [Source pipeline](source_pipeline.md), [Retrieval pipeline](retrieval_pipeline.md),
[Answering pipeline](answering_pipeline.md) and
[Conversation ownership](conversation_ownership.md) for the precise
contracts. Project creation and source synchronization are **different**
transactions; a successful source import may remain after a later import
fails.

## Data ownership and isolation

A workspace is an organizational directory, **not a process security
sandbox**. Beside `profile.ini` it has the core folders `indexes/`, `logs/`,
`memory/`, `outputs/`, and `templates/`. All projects keep their sources in
its `sources/` folder; the profile cannot redirect
source access to an alternative root. Cumulative imports use
`sources.json` and single-origin mirrors use `source_snapshot.json` for
provenance. The root `source_manifest.json` separately owns accepted roles,
links, suppressions and organization settings; `indexes/index_source_state.json`
records derived physical identities. Semantic edits need no index rebuild.
[Project workspaces](project_workspaces.md) owns the differences between their
update operations, and [Accepted source organization](source_manifest.md)
owns the semantic contract. Imports do not modify source originals.

A saved project's `profile.ini` takes precedence over new-project defaults.
The desktop's immutable `gui/defaults.json` is combined with per-user
`preferences.json`, not rewritten in place. The project's own model and
search settings still take precedence. Installed GUI workspaces belong in a
user-owned data directory, while a recognized source checkout defaults to
its `sandbox/`. See [Configuration](configuration.md).

A conversation file can contain both committed turns and detailed traces.
Advisory companion-file locks coordinate KíLín writers; atomic replacement
protects individual writes, but does not create a multi-file database
transaction or prevent a noncooperating local process from altering files.
See [Conversation ownership](conversation_ownership.md) and
[Security](security.md).

## Dependency and extension rules

- The core must be useful without importing Qt, WebEngine or a GUI module.
- Project types are declarative JSON with validated intents; they select
  registered tool IDs, not arbitrary Python modules.
- Distribution and user tools expose versioned `PLUGIN` descriptors and use
  `ToolContext`. Packages own their defaults, documentation and optional
  resources. User Python code is trusted, not sandboxed. See the
  [authoring guide](PLUGIN_AUTHORING.md) and [schema](PROJECT_TYPE_SCHEMA.md).
- Source extraction is delegated by suffix, retaining source references;
  adding a format does not mean its contents are automatically safe or
  indexable.
- Retrieval methods operate on aligned chunks/indexes; persistent indexes
  are tied to source fingerprints and embedding-model identity.
- Model loading depends on selected backend, cached snapshots and settings;
  `allow_download` controls permitted model retrieval in model sessions.

Detailed extension instructions and failure cases appear in
[Extension interfaces](extension_interfaces.md). Avoid using internal
helpers as an implied stable public API simply because Python permits it.

## Failure and recovery boundaries

Invalid project types, profile values, tool settings or packaged resources
should fail validation instead of being silently reinterpreted. Missing
models or optional dependencies can prevent session construction; initial
cleanup attempts to release acquired locks and partially loaded sessions.
Index integrity mismatches cause a rebuild rather than trusting unchecked
vectors. A propagated generation failure does not commit a successful
answer. A handled incomplete result can instead save an explicit notice or
partial result under the [completion contract](answering_pipeline.md#model-output-completion-and-bounded-recovery).

Cooperative answer cancellation retains loaded models without committing a
partial answer; forced process replacement loses that live state. Neither
continues an interrupted generation. The
[GUI protocol](gui_protocol.md#errors-stop-and-restart) owns the exact Stop,
restart and resume behavior, while [Answering](answering_pipeline.md)
owns completion and checkpoint outcomes. Frontend timing and diagnostic
traces are separate records, not alternative sources of committed truth.

## Architectural checks before changes

The core/adapter split allows the same ownership and validation rules to
serve Python clients and the desktop. Preserve that direction when extracting
shared code; moving a GUI helper into the core must not import Qt implicitly.

Use the [change-impact navigator](README.md#change-impact-navigator) to find
the primary contract and tests. Cross-layer changes must check core imports,
saved-profile precedence, source-original protection, index identity,
answer/checkpoint semantics and writer ownership together. Start with
[public API checks](../tests/test__public_api.py) and
[tool dependency boundaries](../tests/kilin/tools/test__architecture.py),
then the affected subsystem suites. The verification procedure belongs to
[Development](development.md); performance changes additionally require
measurements and observable-result invariance.

## Related

[Documentation index](README.md), [Module map](module_map.md),
[Extension interfaces](extension_interfaces.md), [Security](security.md).
