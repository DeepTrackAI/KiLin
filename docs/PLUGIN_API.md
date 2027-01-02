# Python tool plugin API

For authors of tools in Python: what a tool declares, gets and returns, what it
may import, and how plugins are stored, checked and installed. The
[versioning policy](versioning.md) tells when the generation of this API is
raised.

## Scope and compatibility

For a complete development and testing workflow, including authoring with a
frontier LLM, see the [plugin authoring guide](PLUGIN_AUTHORING.md). The
[project-type JSON schema](PROJECT_TYPE_SCHEMA.md) specifies the separate
declarative extension contract. The [example pack](../examples/plugins/README.md)
contains copyable packages, matching definitions and offline smoke checks.

The public authoring interface is `kilin.tools`. `PLUGIN_API_VERSION` is an
integer generation of that interface, independent of KíLín's release version.
Version 1 defines the descriptor and execution contract below. The registry
checks each descriptor's `api_version` before publishing the registry; values
of the wrong type or an unsupported generation are rejected. An incompatible
contract change requires a new API generation. Additions must preserve
existing documented behavior within a generation.

The runtime discovers distribution and user-level tool packages. Each
bundled descriptor declares its individual version and API explicitly.
Both declarations are required; missing fields are errors. Project types
declare their own implementation `version` and separate JSON
`schema_version`. Their runtime catalog retains missing-tool diagnostics;
see [Project-type JSON schema](PROJECT_TYPE_SCHEMA.md).

Tool Python code is trusted, in-process code. An API check establishes
compatibility, not safety. The supplied services and filesystem helpers
establish conventions and ownership boundaries; they are not a sandbox.

## Descriptor and settings

The supported authoring imports are available from `kilin.tools`, without
constructing the runtime registry, loading project-type definitions or starting
models or Qt. See the [tool contracts](../kilin/tools/_contract.py) for exact
signatures and attribute documentation.

```python
"""A minimal deterministic tool using only the public authoring API.

The settings control how many times the original question is repeated.
There are no model calls, filesystem operations, or required assets.

"""

from dataclasses import dataclass

from kilin.tools import (
    Tool,
    ToolContext,
    ToolRequest,
    ToolResult,
    check_int,
    reject_unknown,
)


@dataclass(frozen=True)
class Settings:
    """Validated repetition settings.

    Attributes
    ----------
    count: int
        Number of repetitions, from one to ten.

    """

    count: int


def parse_settings(data: dict, where: str) -> Settings:
    """Validate settings from the project type or workspace.

    Parameters
    ----------
    data: dict
        Raw settings, without the tool name.
    where: str
        Diagnostic location of the configuration.

    Returns
    -------
    Settings
        Validated repetition settings.

    """

    reject_unknown(where, data, ("count",))
    return Settings(check_int(where, data, "count", 1, 1, 10))


def run(
    settings: Settings, request: ToolRequest, context: ToolContext,
) -> ToolResult:
    """Return the question repeated without invoking host services.

    Parameters
    ----------
    settings: Settings
        Validated repetition count.
    request: ToolRequest
        Original user question.
    context: ToolContext
        Host services, not needed by this deterministic operation.

    Returns
    -------
    ToolResult
        Repeated question and count, with no claimed source evidence.

    """

    return ToolResult(
        answer="\n".join([request.question] * settings.count),
        evidence=(),
        summary={"count": settings.count},
    )


PLUGIN = Tool(
    name="repeat_question",
    summary="Repeat a question a specified number of times.",
    version="0.1.0",
    api_version=1,
    parse_settings=parse_settings,
    run=run,
)
```

The complete example is also available as a
[copyable source package](../examples/plugins/tools/repeat_question/). Keep
it in a draft folder until you have reviewed it, then use the management
operations described below. Discovery requires no central registry
edit, build metadata, package installer or Python distribution.
The descriptor name must match the package directory and match
`[a-z][a-z0-9_]*`. Declare the API generation the code implements as a literal
integer, not the current host constant: otherwise an incompatible future host
could appear compatible. The descriptor has the following fields:

| Field | Contract |
| --- | --- |
| `name` | Stable, registered string identifier; use lowercase package-safe names. |
| `summary` | Human-readable explanation of the operation. |
| `version` | Required individual tool version, strict SemVer 2.0.0, independent of KíLín. |
| `api_version` | Required integer generation of the host API implemented by the descriptor. |
| `parse_settings(data, where)` | Validate a configuration mapping; return a settings dataclass or raise `ValueError` with the field/location. |
| `run(settings, request, context)` | Execute with validated settings and return `ToolResult`. |
| `follows_up` | Whether the tool always operates on an earlier answer; defaults to false. Automatic routing excludes its intents when no eligible earlier turn exists in the active conversation. |
| `follows_up_when(question)` | Optional predicate for conditional follow-up behavior. Without `follows_up=True`, the tool remains available for first questions. |
| `second_opinion` | Whether a model is asked, when the router chose the tool, if [an ordinary answer fits the message better](answering_pipeline.md#a-second-opinion-on-reports); defaults to false. For a tool that lists, counts or quotes and does not answer a question. |
| `repetitive_replies` | Whether the model's replies to the tool's own requests can repeat themselves rightly, such as a label for each of many items; defaults to false. They are then not [stopped for it](model_management.md#repetition-detection). |
| `routing(settings, project_root, others)` | Optional project-specific `ToolRouting` or `None`; `others` contains settings of other intents using the tool. |
| `source_policies(settings)` | Optional pure tuple of `SourcePolicy` declarations; identifiers are validated at configuration boundaries. |
| `workspace_resources(settings)` | Optional tuple of `WorkspaceResource` declarations for new workspaces. |

Settings must round-trip through `dataclasses.asdict` and JSON. Use strings,
booleans, finite numbers, `None`, lists/tuples and string-keyed dictionaries;
the parser must accept the JSON representation (tuples become lists). Reject
unknown keys, inappropriate types and out-of-range values. The supported
helpers are `reject_unknown`, `check_bool`, `check_int`, and `check_choice`.
Project-type intent values and workspace overrides are validated by the same
parser. Do not treat a required but missing setting as a successful default.
Bundled tools retain their `defaults.json` and `settings_info.json`. A minimal
plugin may omit either file. If `defaults.json` declares `SETTINGS`, registration
validates those defaults with the parser and checks dataclass/JSON compatibility.
Required settings without declared defaults are validated when configured.
An absent model-call policy inherits the active session; a supplied policy
must be valid. Missing help returns an empty mapping. Malformed supplied help
is rejected by the metadata interface for bundled tools; for user plugins
it produces a nonfatal warning and empty metadata. See
[tool packages](tool_packages.md) and [configuration](configuration.md).

## Execution context and data records

`ToolRequest` contains `question`, `text`, optional `guidance`, `wishes`, and
`earlier` (a tuple of `EarlierTurn` records containing number, question,
evidence paths/texts/lines and citation numbers, link status, answer and an
optional `source_resolution` record). The resolution record preserves earlier
operand identity, not current authorization to read. `related` has the turns that
the router relates to the question, in the same form, also if nothing in its words
points back to them. They only tell which document it can be about.

Use the supplied context rather than constructing a RAG session, importing the
GUI, or invoking another tool. Treat indexed data and host-owned records as
read-only.

`guidance` has the answer guidance of the project and what the user asked KíLín
[to remember](about_the_chat.md#in-later-answers). Put it next to the question, once,
in the call that writes the answer, and in no call that finds or checks something. A tool
that says or rewrites what a document says uses `wishes` instead: only the user's wishes
about the answers, such as their language. It is empty if there are none.
`another_way` tells that the user has asked the same question again and wants it
answered in another way.

| `ToolContext` field | Supported behavior |
| --- | --- |
| `project_root`, `source_root` | Workspace root and optional canonical `sources/` root. |
| `chunks`, `graph`, `rank`, `retrieval_count` | Indexed `Chunk` records, `CodeGraph`, complete hybrid ranking and configured retrieval count. |
| `source_files()`, `unsearchable(paths)` | Selected source paths and sizes; files without indexed text. |
| `validate_publication()` | Optional host callback to recheck accepted source bytes immediately before publishing a durable result. |
| `source_view(policy, scope)` | Optional host factory returning `ToolSourceServices` bound to one operation generation. |
| `source_discovery(policy)` | Optional internal host callback exposing documentary identification metadata before binding retrieval services. |
| `record_source_resolution(decision)` | Optional internal host callback for persisting an operand decision, separate from the resulting evidence. |
| `retrieve(request)` | Optional bounded retrieval returning `RetrievalResult`. |
| `card(path)` | Optional indexed metadata/statements mapping or `None`, without a new model call. |
| `ask_router(system, prompt, max_new_tokens)` | Controlled router call, greedy and without thinking. |
| `ask_model(system, prompt, max_new_tokens)` | Internal answering-model call under the tool's model policy. `None` for the budget inherits the session limit. |
| `instruct(system, *, source_count=None, incomplete_coverage=False)` | For calls that write text for the user, not for reading notes, checks or selection: compose effective project and intent instructions, optionally activating named conditions using the distinct physical sources actually citable in this call (zero means none; None opts out). Pass incomplete/unknown original coverage explicitly. Call before prompt-size checks; no inference. With no request instructions, returns the local prompt unchanged. |
| `ask_check(system, prompt, max_new_tokens)` | Optional short answering-model check, without thinking; otherwise use `ask_router`. |
| `ask_judge(system, prompt, max_new_tokens)` | The same for the larger one of the answering model and the router model, for a question that decides which files are searched; otherwise use `ask_check`. |
| `write(system, prompt, max_new_tokens)` | Stream the final answer using session policy; return that reply and set `ToolResult.streamed=True`. |
| `model_id`, `model_attempt_count()` | Model identifier and optional cumulative internal-generation attempt count. |
| `progress(message, **details)`, `done(message, **details)` | Report progress and result status. |
| `confirm`, `choose` | Optional host callbacks; use the recorded interaction helpers below. |
| `rng` | `random.Random` that starts from the [seed of the turn](model_management.md#seeds-of-projects-and-turns): the only source of a tool's random choices. Unseeded in a context made without a turn. See [Give the same answer again](PLUGIN_AUTHORING.md#give-the-same-answer-again). |
| `trace`, `trace_turn_id` | Host-owned diagnostic sink and turn correlation ID. |
| `write_pdf(markdown, path, label=...)` | Optional PDF renderer; returns actual page count. |
| `suggestions()`, `fixed_suggestions` | Optional current suggested questions and fixed example requests, both without those of the intent being answered: its shortcuts tell which fixed ones these are. |

Compact chat context is a direct-answer feature, not a tool callback
capability. Enabling `history.compact_context` does not add excerpts to
`ToolRequest`, `instruct()`, `ask_model()`, `write()`, `ask_router()`,
`ask_check()` or `ask_judge()`, nor to `ToolRequest.text` and `earlier`. Do not
copy the direct-answer section into tool prompts, including final synthesis. This
keeps parser inputs, evidence authorization and tool-owned prompt budgets
independent of optional prior-chat context.

Optional callbacks may be `None` in notebooks or headless tests. A tool must
handle their absence according to the documented operation rather than assume
that a user or renderer is available.

The following record types are exported from the same public namespace. Their
fields and constructor semantics are part of the tool-facing contract.

| Record | Fields and semantics |
| --- | --- |
| `Chunk` | `identifier`, source-relative `path`, exact extracted `text`, one-based inclusive `start_line`/`end_line`, `kind`, optional `symbol`, `section`, `cell`. |
| `HybridResult` | `score` (rank-fusion score), `chunk`, `channels`. |
| `CodeGraph` | `entities` and `relations`; `CodeEntity(name, kind, path)` and `CodeRelation(source, relation, target)`. |
| `EvidenceLimits` | `max_sources`, `passages_per_source`, `max_passages`, `max_tokens`, `coverage` (`bounded` or `exhaustive`). |
| `RetrievalRequest` | `query`, `limits`, `strategy` (`source_first` or `hybrid`), relative `scope`, `scope_mode`, `compare`, `card_kinds`, `include_bibliographies` (`None`, `False`, or `True`; source-first only), optional resolved `view`. |
| `RetrievalResult` | Original `passages` in citation order, selected physical `sources`, JSON-compatible `coverage`, optional logical `groups` and resolved `view`. In grouped mode `sources` contains distinct represented physical paths; `groups` records selected anchors. Source selection does not imply exhaustive reading. |
| `SourceScope`, `ScopeMode` | Immutable mode and ordered explicit path operands; project, preferred or restricted. |
| `SourcePolicy`, `SourcePurpose` | Document/lookup/raw purpose, target/candidate/evidence/lookup role filters, permitted `related_evidence` and `related_lookup`, and opt-in `grouped`. |
| `SourceFileState`, `SourceInventory` | Physical path, recorded digest, indexed availability and captured index generation. |
| `SourceOperation`, `SourceView` | Frozen semantic and physical generation, effective policy/scope, targets, candidates and groups. |
| `SourceGroup`, `UnavailableMember` | Anchor-centered physical evidence/lookup membership and unavailable-path reasons. |
| `SourceGroupCoverage` | Actual represented members and anchor representation; not full-document review. |
| `Suggestion` | `intent`, `question`. |
| `ToolRouting` | Additional regex `cues` and router `description`. |
| `WorkspaceResource` | Package-owned file `source`, workspace-relative POSIX `destination`. |

See the [retrieval pipeline](retrieval_pipeline.md) and the [retrieval request
contracts](../kilin/retrievals/requests.py) for semantics of limits, source
coverage and evidence. Chunk coordinates refer to the source reader's
extracted content, not necessarily literal file bytes. Notebook lines are
cell-local and PDF lines are page-local with section provenance. A card
is not original source evidence.

### Source-view services

The immutable source-view records and these functions are exported from
`kilin.tools`, without initializing the catalog or loading models:

| Service | Contract |
| --- | --- |
| `capture_source_inventory(inspection, index_state, indexed, index_generation)` | Capture the host's coherent physical selection and index identities. |
| `resolve_source_view(inspection, inventory, policy, scope)` | Validate against accepted project vocabulary and selected membership; resolve one-hop views without I/O. |
| `validate_source_view(view, inspection, inventory, policy, scope)` | Compare with current supplied state; raise `SourceViewConflict` on incompatible or stale views. |
| `read_source_bytes(project_root, source_root, view, path)` | Read a permitted selected file and verify its captured digest, within the workspace's boundary for raw reads. |
| `group_coverage(group, passages)` | Derive physical group representation from original returned chunks. |

See [source views](retrieval_pipeline.md#source-views-and-operation-snapshots)
for field defaults, purpose, scope, relationship direction, availability and
snapshot semantics. With no resolved view or explicit scope mode,
`scope=None`/omitted is project-wide; `scope=()` is restricted empty. A
nonempty explicit scope defaults to restricted except for a single comparison
operand, which defaults to preferred. An explicit mode takes precedence.
When a `RetrievalRequest` receives a resolved `view` and both `scope` and
`scope_mode` are omitted, it inherits the view's scope. Any explicitly
resolved scope that differs from the view is rejected. `compare` does not
enable grouping.

The records and pure resolver are available to host code and controlled
fixtures. A prepared `RAGSession.source_view(policy, scope)` resolves against
the live accepted manifest and loaded index generation. `retrieve()` enforces
an explicit scope or validated `view` before all ranking channels and
expansion. Grouped documentary views require `source_first`; ungrouped
views support both strategies. Stale views, grouped hybrid and raw ranking
requests fail clearly. Grouped requests count anchors for `max_sources`,
and `passages_per_source` is a target for each selected group. Shared
original passages consume the hard global passage and estimated-token
budgets only once. `groups` reports represented physical members, lookup
membership, unavailable members and actual anchor representation; coverage
counts evidence-bearing groups and anchors separately.
The result carries its resolved view. Scoped tools obtain services
through `require_source_services(context, policy, scope)`. The host captures
one generation lazily and resolves all subsequent views for that tool run
against it. For example:

```python
from kilin.tools import SourcePolicy, SourceScope, require_source_services

citing = require_source_services(
    context, SourcePolicy(related_lookup=("bibliography_for",)),
    SourceScope("restricted", (manuscript,)),
)
for path in citing.view.lookup:
    data = citing.read_bytes(path)
```

This example assumes the project accepts `bibliography_for` and `manuscript` is
an eligible relative `Path`. The returned `ToolSourceServices` exposes `view`,
immutable `chunks`, `files` (including unindexed members), scoped `rank(text)`,
`retrieve(request)`, `card(path)`, `read_bytes(path)` and `validate()`.
Construct bounded requests with `view=services.view` to inherit the exact
scope; the host rejects scope changes. Query embeddings are reused across views
within one run. Raw views cannot rank or retrieve passages. Cards are available
only for eligible independent anchors, and lookup-only members are not document
ranking evidence. `read_bytes` verifies the captured content digest and that
the file is in the workspace. The optional `read_pdf_text(path)` service
exposes the verified cached text and page records for an OCR-aware PDF
generation, or None for native-only indexes. It never initiates recognition;
incompatible cached text requires a source refresh. A host can lack this
callback. Validate before saving derived output. Changed operation identities
cause an explicit conflict. When the host supplies
`context.validate_publication`, invoke it after staging file contents and
immediately before making the file visible. This augments view validation with
a fresh content check on systems with unreliable change timestamps. The
callback is independent of the GUI.

Tool evidence may include the source-owned `pdf_extraction` record for a
physical PDF page. Supply its original `page`, `kind="pdf_page"`, and
`section="Page N"` coordinates, with no notebook cell. The tool registry
validates and serializes that record centrally; tools need not implement
OCR-specific JSON serialization. An already serialized complete record is
also accepted. Arbitrary objects in evidence or summaries remain invalid.
The normalized evidence returned by the registry retains its `Path`, with
extraction metadata as a JSON dictionary.

Tools may declare `source_policies(settings)` on their descriptor;
`check_source_ids` validates arrays of distinct identifiers, and
`validate_source_policy` checks the accepted vocabulary. The bound type
validates declared policies at load time; project overrides validate merged
settings before persistence against accepted organization. Runtime views
are always validated again. In a directly constructed `SourcePolicy`,
`target_roles=None` imposes no additional anchor-role restriction, whereas
`target_roles=()` permits no roles. `candidate_roles=None` inherits the
`target_roles` filter; explicit candidate filters may differ. The bundled
reference tools normalize their empty configured role arrays to `None`,
so their JSON settings do not have the same empty-role semantics as direct
`SourcePolicy` construction. Empty relation tuples disable expansion.
Missing scoped services are errors, not permission to fall back to
`context.rank()`.
`chunks`, `rank`, `source_files` and the related inventory services are for
tools that intentionally work on the physical inventory.
Do not scan the project or open metadata independently from a tool to
invent an operation snapshot.
These APIs preserve correctness of selection and provenance, not security
against arbitrary trusted in-process Python. No plugin sandbox is provided.

## Results, failures and interactions

Return `ToolResult(answer, evidence, summary, streamed=False)`. The Markdown
answer uses one-based `[n]` citations corresponding to `evidence` records:
`citation`, `path`, `start_line`, `end_line`, `symbol`, `text`, and `cell`.
Use a source-relative `pathlib.Path` for `path`; the host serializes it.
Evidence text must match the original extracted source lines, using the
source-unit coordinates described above. `summary` contains JSON-safe facts
saved with the turn. Use an empty evidence tuple when no evidence is
cited. Do not manufacture evidence from model responses or diagnostic data.

The host raises `IncompleteModelResponse` for rejected model completions;
its `reason`, `finish_reason`, `raw_text`, and `to_dict()` distinguish failure
from a result. The raw text is not a valid answer. Internal thinking retries
and token budgets are owned by the host. For independent items, use
`partial_result(result, failures, completed=True)` to retain verified work
and mark incomplete items; set `completed=False` if nothing was assessed.
`GenerationCancelled` inherits `BaseException`; let it propagate so Stop
cannot become a successful or partial answer. See the
[answering pipeline](answering_pipeline.md).

For user interactions, use `confirm_plan(plan, policy, large_batches,
context)` and `ask_choice(question, options, context)` rather than invoking
the raw callbacks. Both helpers preserve the host's interaction records.
`ToolPlan` has `tool`, `summary`, `scope`, `items`, `batches`, `batches_to_run`,
`estimated_seconds`, `quick_items`, `quick_seconds`, optional `details`,
`quick_label`, `quick_note`, and `operation`. Confirmation policies are
`always`, `when_large`, and `never`; choices are `continue`, `quick`, and
`cancel`. The confirmation helper returns `(choice, asked)` and continues
without asking when no callback exists. The choice helper returns a zero-based
option index or `None` for cancellation, invalid choice, or absent callback.
The tool owns the meaning and handling of its quick/cancel options.
A `continue` result with `asked=False` is not user consent to external data
disclosure. For a network operation that sends project data outside the
local system, require an available confirmation callback, an explicit
operation-specific plan identifying the data and destination, and an
affirmative response with `asked=True`. Without that approval, do not
perform the external operation. The bundled `reference_check` tool follows
this contract for its optional online lookups.

`ToolTrace` describes the supported trace interface: `include_content`,
`emit(event_type, *, component, data=None, status="completed", turn_id=None)`
and `span(event_type, *, component, data=None, turn_id=None)`. A span is a
context manager yielding its ID; it propagates operation failures. Use
`component="tool"` and the supplied turn ID. Do not include source or prompt
content unless `include_content` is true. Do not close the trace, alter its
configuration, write its files or invent interaction events. See
[trace recording](trace_recording.md).

## Source and output ownership

Use `selected_paths(context)` to obtain the active selected-source inventory.
`selected_source_file(project_root, source_root, path, selected)` validates a
selected source-relative regular file under the project's real `sources/`
directory and returns a contained path or `None`. It rejects alternate roots,
symlinks, and junctions. Handle an absent `source_root` explicitly. These
helpers are not a security sandbox.
`save_output_file(project_root, name, text)` writes a text output under a safe,
unique filename in the workspace's outputs folder without overwriting an
existing file. Use relative imports for package-local code and locate owned assets relative
to `Path(__file__).parent`. The loader binds the actual package directory, not
a path claimed by the descriptor. Registered tools expose `resource_root`;
`model_calls` and `internal_defaults` resolve against it. These properties
require a registered descriptor. The core validates and copies declared
`WorkspaceResource` files when creating a workspace. Refer to the
[workspace contract](project_workspaces.md) for ownership and safe publication.

Template resources must be declared under `templates/<registered_tool_name>/`.
Use the public, side-effect-free helpers to construct paths and declarations:

```python
from pathlib import Path
from kilin.tools import template_resource, templates_folder

resource = template_resource(Path(__file__).parent / "templates/report.md",
                             "my_tool")
# resource.destination == "templates/my_tool/report.md"
folder = templates_folder(project_root, "my_tool")
```

The core checks ownership against the registered descriptor, not a name
supplied by the caller. A raw `WorkspaceResource` can also declare nested
files under that namespace. The helpers do not create directories; the core
installs only required resources during project creation or explicit repair.
Do not scan another tool's namespace or fall back to packaged files when a
user-owned template is missing. Tool-specific formats are not restricted to
Markdown. Other workspace resource categories follow their own documented
contracts.

## Catalog access and initialization

`kilin.tools.registered_tools()` returns a read-only mapping of the runtime's
tool definitions. `kilin.tools.tool_choices()` returns available identifiers
in their established order. `kilin.project_type_ids()` returns the project
catalog's identifiers. Catalog queries initialize the needed definitions on
first use; ordinary contract imports do not. The runtime tool registry is created once per process. Public package
directories with `__init__.py` are discovered automatically; private
packages are excluded. The registry and chooser each define their own
canonical bundled-tool order, with additional bundled names and then user
names appended alphabetically.
An invalid bundled descriptor prevents publication; invalid user packages
are reported individually. Recursive initialization fails explicitly.
Project types are discovered after tools and retain individual diagnostics.
Explicit directory validation remains strict.

`ToolName` is an open `str` alias; it is not authorization to import arbitrary
Python paths. `parse_tool(where, data)` resolves a configured ID and validates
settings; `run_tool(use, request, context)` dispatches a validated `ToolUse`.

Use the explicit catalog accessors rather than mutable registry dictionaries
or import-time snapshots. Tool-specific settings, constants and helpers belong
to their owning tool packages, not the shared authoring facade. Independent
plugins should use the documented shared interfaces, not private modules.

## User storage, discovery and validation

`kilin.plugins.plugin_directory()` returns the captured absolute location:

| Platform | Default user plugin directory |
| --- | --- |
| macOS | `~/Library/Application Support/kilin/plugins` |
| Linux | `$XDG_DATA_HOME/kilin/plugins`, or `~/.local/share/kilin/plugins` |
| Windows | `%LOCALAPPDATA%/kilin/plugins`, or `~/AppData/Local/kilin/plugins` |

An absolute `KILIN_PLUGINS_DIR` overrides this location. Set it before the
first catalog query or `plugin_directory()` call. Resolving the location or
importing the API does not create files. Starting a runtime creates its
private coordination files. Management may also create user storage folders.
There is no workspace-level plugin store, registry database or dependency
installer. A missing directory is normal. Managed installation (described
below) creates the following active layout; it may also be created manually
while all KíLín processes and notebook kernels using the directory are closed:

```text
plugins/
    tools/
        repeat_question/
            __init__.py
    project_types/
        repetition.json
```

A tool package may also contain its own Python modules, `defaults.json`,
`settings_info.json` and resources. Use relative imports for package-local
code. The loader imports a user package in its own namespace, without
adding its directory to `sys.path`, and uses source rather than cached
bytecode. A package must consist of regular files and directories (no links
or junctions, except ignored cache files). Dependencies must already be
available in KíLín's Python environment. Do not import other plugins.

Project types refer to tool IDs, not Python module paths. For example,
[`repetition.json`](../examples/plugins/project_types/repetition.json) uses
the minimal tool above:

```json
{
  "version": "0.1.0",
  "schema_version": 2,
  "source_organization": {
    "roles": [
      "document",
      "notes"
    ],
    "default_role": "document",
    "relation_types": {
      "attached_to": {
        "behavior": "dependency"
      },
      "related_to": {
        "behavior": "association"
      }
    },
    "automatic_rules": []
  },
  "display_name": "Repetition",
  "description": "Repeat a question using a deterministic tool.",
  "extensions": [".txt", ".md"],
  "max_file_bytes": 4096,
  "retrieval_instruction": "Find relevant information.",
  "system_prompt": "Use the configured repetition tool.",
  "history": {"exclude_disliked_answers": true},
  "conversation_memory": {
    "enabled": false,
    "questions": "all",
    "answers": "selected",
    "max_hits": 4,
    "max_tokens": 2000
  },
  "intents": {
    "repeat": {
      "description": "Repeat a question.",
      "tool": {"name": "repeat_question", "count": 2}
    }
  }
}
```

Copying code into the tools directory is an explicit trust decision: the
next runtime will import it with the user's permissions. Review generated
code, particularly file access, network operations and dependencies, before
copying or enabling trusted validation. Do not change the directory contents
while a runtime is active: a plugin may read resources or import modules
lazily. Use the managed operations below rather than editing installed files.
Bundled IDs take precedence over user IDs; conflicts
are visible as rejected candidates. An unavailable tool makes only types
that require it unavailable. A missing optional help file is harmless;
invalid user help is reported as a warning and omitted from settings help.

The headless inspection and validation interface is `kilin.plugins`:

```python
from pathlib import Path
from kilin import plugins

for info in plugins.list_tools():
    print(info.name, info.origin, info.available, info.error, info.warnings)
for info in plugins.list_project_types():
    print(info.type_id, info.origin, info.available, info.error)

candidate = Path("drafts/repeat_question").resolve()
structure = plugins.validate_tool(candidate)
print(structure.error, structure.sha256, structure.runtime_checked)
# Only after inspecting and trusting the code:
checked = plugins.validate_tool(candidate, trusted=True)
print(checked.available, checked.error)

kind = plugins.validate_project_type(Path("drafts/repetition.json"),
                                     bind_tools=False)
print(kind.error, kind.required_tools, kind.bound)
```

The default tool validation checks directory layout, source syntax and
JSON, without executing candidate code. Trusted validation imports the
candidate in a fresh interpreter, with a bounded 30-second worker timeout.
It checks the descriptor, version, defaults and optional help, without
replacing an already loaded plugin. It does not execute the tool runner or
prove its safety, and the worker is **not a security sandbox**. Structural
success is reported as `error is None` with `runtime_checked=False`; only
successfully runtime-checked candidates have `available=True`. Similarly,
project-type validation with `bind_tools=False` checks structure without
resolving tool references; `bound=False` means it is not execution-ready.
The default (`bind_tools=True`) resolves required tools against the current
catalog and validates their settings. It may initialize trusted installed
plugins. Validation is not installation and never activates the candidate.

The host validates settings dataclasses and JSON-compatible result data at
configuration and execution boundaries, but cannot prove semantic accuracy
or resource use in advance. Use deterministic unit tests for those behaviors.

## Managed installation and deferred activation

The headless management API accepts ordinary Python package folders and JSON
files. It copies candidates, rather than installing Python distributions or
linking to a developer's draft. Existing user installations require an
explicit update; bundled entries cannot be modified by this API. Validate
Python only after reviewing and trusting its code. Installation and updates
of tools require `trusted=True` and execute the staged copy in the existing
validation worker. This worker is not a security sandbox. Its plugin store
is disposable, so catalog queries by the candidate cannot activate pending
changes in the real store. Third-party dependencies must already be present.

```python
from pathlib import Path
from kilin import plugins

# These queue changes; they do not hot-reload the runtime.
plugins.install_project_type(Path("drafts/repetition.json"))
plugins.install_tool(Path("drafts/repeat_question"), trusted=True)

for entry in plugins.list_installed_plugins():
    print(entry.kind, entry.name, entry.path)
for change in plugins.pending_changes():
    print(change.kind, change.name, change.action, change.version,
          change.api_version, change.schema_version, change.error)

# Later, after the initial installation has activated:
# plugins.update_tool(Path("drafts/repeat_question"), trusted=True)
# plugins.update_project_type(Path("drafts/repetition.json"))
# plugins.uninstall_tool("repeat_question")
# plugins.uninstall_project_type("repetition")
# plugins.cancel_pending_change("tool", "repeat_question")
```

The `InstalledPlugin` and `PendingPluginChange` records are immutable.
`list_installed_plugins()` enumerates user entries without importing them,
including broken packages and user entries conflicting with bundled IDs.
`pending_changes()` lists complete queued operations, including activation
errors and each validated replacement's `version`, `sha256`, and applicable
`api_version` (tool) or `schema_version` (project type). A removal has no
replacement identity. The replacement may differ from the still-active
catalog entry. These queries do not initialize the active catalog or
acquire a runtime lease. By contrast, `list_tools()` and `list_project_types()` inspect
the active catalogs and may start a runtime. Management raises a validation
or filesystem error on an unsuccessful copy or candidate check; it does not
publish an incomplete operation. A project-type JSON may be installed before
its required tools; structural validation does not execute Python or bind
tool settings, and discovery reports it as unavailable until those tools
can be resolved.

A runtime holds a lease on the captured plugin directory until process exit.
All cooperating KíLín runtimes using that directory, including notebook
kernels and the desktop parent and engine, must close before a pending change
can activate. The first subsequent runtime applies the queue before discovering
plugins. Other runtimes starting while a lease exists continue to use the old
installation. An engine restart while the desktop window is open therefore
cannot activate replacements. A process using only management APIs does not
hold a runtime lease; its first catalog access may activate the queue if no
other runtime remains. Closing a workspace does not release its process lease.

The private `.management/` directory contains the coordination lock, OS-locked
runtime leases, staged copies and a pending-operation journal. It is not a
second plugin registry or workspace manifest. An exclusive gate serializes
short state transitions, and one live staging reservation per ID prevents
concurrent updates of that entry. Trusted validation runs outside the gate.
Pending operations activate deterministically (tools, then project types,
sorted by ID), with one recoverable transaction per entry, not an all-or-none
transaction across the entire queue. An update first moves the old entry to
its private backup, then publishes the checked replacement by rename. If a
process is interrupted, the next eligible startup recovers the operation
before discovering packages. Recoverable errors preserve the old entry and
retain a diagnostic in the queue; cancel the operation or repair the cause
and restart. Canceling a pending change never undoes a published installation.
A corrupt or ambiguous private journal fails closed rather than overwriting
an unknown entry. Replacement identities are captured from staged content
and verified against its digest before activation. The tool descriptor is
not executed again merely to obtain its queued version. Project-type
metadata is also rechecked during structural validation. Incomplete journal
records cannot establish an activation identity; the runtime rejects them
rather than guessing versions. Do not edit the journal manually. The
mechanism protects against cooperating-process interruption, not sudden
storage loss, malicious plugins, or manual edits to an active or pending
installation. Use a local filesystem supporting the operating system's file
locks and atomic renames. Workspaces and copied workspace assets are not
modified by installation, updates or removal.

## Desktop plugin management

Open **Settings > Plugins**, above the project-specific settings tabs. This
application-level section is available before creating a workspace or loading
models. The **Tools** tab of a project edits the settings of tools used by that
project, not the installed plugins. The Plugins section displays bundled and
user entries separately, including unavailable definitions, implementation
versions, API or schema generations, captured digests, required tools and
diagnostics. Bundled entries are read-only; a conflicting user copy is shown
separately and can be removed. Refresh reads the current catalog and durable
operation queue, not a hot-reloaded catalog.

Choose a tool package folder or project-type JSON file. Selection alone does
not import the candidate or change installed files. **Check structure** checks
layout, syntax or JSON without executing candidate Python; **Validate** checks
the actual descriptor or resolves the required tools, without installing.
Each trusted Python validation, installation or update requires a separate
confirmation describing its source path and execution permissions. A successful
validation is not a security audit. An installation validates a new staged
copy, even if the original candidate was already validated.

**Install** queues a new entry. **Update** on an existing user entry chooses a
replacement with the same ID. **Remove** queues removal, including for broken
entries; neither operation modifies workspaces. Structurally valid project
types may be queued even when the current runtime lacks required tools. Pending
changes and recovery errors are displayed separately from the active inventory,
with the replacement version, API/schema generation, and digest.
Cancel pending change discards an uncommitted operation. The core retains final
authority over paths, conflicts, validation and activation. No changes are
silently applied on closing Settings, closing a project or restarting the
engine. Quit all KíLín applications and Python/notebook runtimes using this
plugin directory, then launch again. If a validation or mutation is interrupted,
refresh the actual queue before retrying; the interface never automatically
repeats a potentially committed mutation.

See the [desktop plugin protocol](extension_interfaces.md#desktop-plugin-management-protocol)
and the [frontend regression tests](../tests/kilin/gui/test__plugins_frontend.py).

## Execution identity

The immutable discovery records retain an origin, implementation version,
API or schema generation, and SHA-256 digest. Tool
identity hashes sorted relative file names and contents, excluding bytecode
and `__pycache__`; JSON identity hashes the captured definition bytes.
These portable identities do not include absolute user paths. The trace's
`turn.settings.snapshot` includes `project_type_plugin` when available,
and the selected `tool.run` span always includes `plugin` (null if the
identity is unavailable). Persisted turn parameters include the
selected identities as `project_type_plugin` and `tool_plugin` when known.
These describe the package bytes captured during registration, not a proof
of the behavior of arbitrary code or external dependencies.

## System-testing provenance and replay

Every `gui.project.configuration.effective` observation also records
`plugins`, with the captured `project_type` identity and a mapping `tools`
from configured tool IDs to their identities. This includes tools that have
not yet executed. The compact configuration-reference digest covers this
field; equal snapshots can be referenced, while changed plugin bytes produce a
new full observation. The tool execution span and saved turn parameters record
the selected implementation, not just the set of available plugins.

[System testing](system_testing.md) separates historical inspection from
fresh execution. Validation, comparison, and retained-replay receipt reading
use the recorded identities without importing installed plugin packages or
requiring the original project type to exist. The saved profile still must
satisfy its syntax, value, filesystem and recorded-state contracts. Every
opening configuration requires the complete plugin snapshot, and every tool
execution requires its plugin field. Missing required metadata or malformed
identities block recording validation. Null identities and unavailable
turn identities are `unknown`; no historical identity is inferred. A difference
in identity alone is not a change to persistent workspace settings and does
not invalidate a recording.

Fresh replay preflight resolves the current project type and all tools
required by its definition, the historical configuration, or historical
execution. Missing or unavailable requirements fail before creating a
workspace, loading models, or archiving a previous managed replay. Replaying
uses the current compatible implementation, not a reconstruction of old
code. The managed execution receipt's `environment.plugins` records the
portable identities checked at preflight, alongside the existing KíLín
package/environment fingerprint. No unrelated installed plugins or absolute
plugin locations are included in this receipt field.

Comparison JSON contains per-workspace and per-aligned-operation
`plugin_provenance` observations. Markdown and notebook reports distinguish
known changes, unknown identities and one-sided observations (for
example, a different routed tool); only known changes become plugin identity
differences in `ReplayResult.differences`. Batch reports flag these as
environment changes for review, not answer-quality verdicts. A missing
identity never becomes the current installed identity. These observations
identify captured package bytes, not a complete fingerprint of third-party
libraries, model weights, or arbitrary runtime effects. The normal
system-testing restrictions on persistent configuration changes remain in
force. See the [plugin provenance tests](../tests/kilin/system_testing/test__plugin_provenance.py)
for deterministic external-plugin execution, replay and offline inspection.

## Verification

The authoring boundary has fresh-interpreter tests in
[the plugin API regression suite](../tests/test__plugin_api.py). They check
import order, absence of catalog reads, one-time concurrent construction,
failed and recursive initialization, identifier validation, and descriptor
execution using the public interface. The
[registration tests](../tests/kilin/tools/test__registration.py) additionally
check bundled descriptors, optional resources, discovery and relocation.
The [tests of `kilin.plugins`](../tests/kilin/plugins/) exercise discovery,
validation, trusted staging, pending operations, multiple processes, lazy
resources, crash recovery, declarative type installation, versions and the
[example pack](../examples/plugins/README.md).

## Related

[Extension interfaces](extension_interfaces.md),
[Tool packages](tool_packages.md), [Development](development.md),
[Security](security.md).
