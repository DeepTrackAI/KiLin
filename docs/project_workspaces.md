# Project workspaces and tool resources

The authoritative [versioning policy](versioning.md) defines version
ownership, compatibility, and contributor obligations.

KíLín creates and opens project workspaces through **core Python APIs**.
The GUI does not decide which folders or packaged tool resources a project
needs. This document describes the filesystem contract and how to extend it
without adding tool-specific conditions to project creation.

## Workspace structure

![Packaged defaults are only read, preferences and plugins belong to a user, and the projects folder holds projects of eight parts: settings, changed behavior, order of the sources, memory, sources, indexes, chats, and results.](figures/workspace-ownership.svg)

*Figure: Defaults, preferences, default workspace locations and persisted project state are intentionally different ownership layers.*

Every newly initialized project has the following core entries:

```text
project/
    profile.ini
    source_manifest.json
    sources/
    indexes/
    logs/
    memory/
    outputs/
    templates/
```

The `templates/` and `memory/` directories **always exist**. The latter
owns the user's ratings of messages, what KíLín was asked to remember, and
which chats the user keeps out of the project overview. Its files are not
project sources, and they are written only when the user changes something.
See [Conversation memory](conversation_memory.md) for the ownership contract.
The templates folder also exists in projects that do
not currently use a templated tool. Users can add Markdown templates or
other resources manually under `templates/<registered_tool_name>/`.
The `outputs/` directory is a general area for
project-owned results. Neither `outputs/` nor `templates/` is indexed as a
source directory. All project scans are rooted in `sources/`, so managed
folders and project-root metadata are outside the source inventory. User
files or directories inside `sources/` may use these same names. The reserved
`.kilin_versions/` directory is excluded from ordinary scans; only explicitly
recorded retained versions are selected separately. Standalone
`scan_repository()` calls can still scan arbitrary directories.

The derived `indexes/index_source_state.json` records the physical source
inventory used for index reuse; it is distinct from `sources.json` (managed
imports and retained versions) and `source_snapshot.json` (single-source
mirror bookkeeping). The project-root `source_manifest.json` holds accepted
source organization, initialized before profile publication for new projects.
Existing projects missing the manifest require explicit initialization;
opening remains read-only. Creation and explicit source operations reconcile
accepted defaults and relationships once per completed batch. The optional
`on_organization` observer reports new assignments, pending roles, retained
versions, proposals and reconciliation errors without changing physical API
return types. Use `refresh_source_manifest()` for manually arrived files.
The semantic format is `kilin-source-manifest-v2`. Other formats are rejected
without modifying the manifest. Moving a complete workspace preserves the
accepted assignments.
See [Accepted source organization](source_manifest.md) for the schema,
editing API, reconciliation, and writer ownership.
See [Index persistence](retrieval_pipeline.md#index-persistence-and-identity)
for cache reuse and rebuild behavior.

### Source-directory convention

Every project keeps its sources in `sources/`, whatever its project type
and however it is created: `initialize_project()`,
`prepare_project_workspace()`, and `prepare_sources_workspace()` all create
it. The name is the core constant
`kilin.workspace_resources.PROJECT_SOURCES_DIRECTORY`; it is not a setting.
Project types decide how sources are read, indexed, and answered, not the
folder name. A project-type JSON file must not contain a `source_directory`
field; unknown settings are rejected.

The saved `[project] source` value is required and must be exactly `sources`.
The field declares the layout; it cannot redirect source access. Any other
value, an absolute path or a spelling such as `./sources` included, is
rejected in both the core and GUI. The physical `sources/` entry must exist
as a real directory: files, symbolic links, and junctions are rejected.
Opening and validation never move, rename or delete anything.

### Links instead of folders

The folders of a project are real folders. KíLín does not follow a symbolic
link or a Windows junction in the place of `sources/`, `indexes/`, `logs/`,
`memory/`, `outputs/` or `templates/`, or of a folder in them: what it saves,
moves or deletes there would be outside of the project. It names the folder
and changes nothing. A project folder that is itself a link is not in the
app's list of projects, and is not deleted.

Put the real folder in its place. To keep projects on another drive, choose a
projects folder there.

### Selected sources and authorized reads

A project tool's source-data access is limited to files **selected into the
workspace**, not arbitrary files visible on the host filesystem. Imports
from external folders are explicit user operations; a name or relative
path written inside an imported document never authorizes another import.
The current index source state records selected relative paths. The
project's canonical `sources/` directory determines where those names
resolve, while a shared core check rejects alternate roots, traversal,
symbolic links, and junctions. A selected file missing from its managed location is reported
unavailable, not substituted from the workspace root or original folder.

For example, `.bib` and `.bbl` are ordinary selectable literature sources:
they are copied, indexed, and searchable like `.tex`. A reference checker
may use their bibliography metadata only if those files were selected.
Selection from a folder uses the active project extension/profile policy;
users can control that selection before import. No LaTeX declaration
silently adds additional files. Explicit semantic reconciliation may link
selected bibliography companions under accepted deterministic rules; it does
not import or index any new file. See [deterministic discovery](source_manifest.md#deterministic-bibliography-discovery)
and [Security](security.md#workspace-source-access-policy)
for the limits of this application-level contract.

## Creation, opening, and explicit updates

**Creating a new project never reuses an existing project or a nonempty
folder.** This rule is enforced in the core, independently of the GUI.

| Operation | Contract |
| --- | --- |
| `kilin.initialize_project(path, type_id)` | Create in a nonexistent or empty directory, with an empty `sources/` folder. |
| `kilin.prepare_sources_workspace(...)` | Create a new managed `sources/` tree and record imports in `sources.json`. Never resume a saved workspace. |
| `kilin.open_project(path)` | Read and validate a saved profile and source path without changing files or creating missing folders. |
| `kilin.add_project_sources(path, source_paths, ...)` | Explicit cumulative import using the saved profile. Preserve existing snapshots unless `replace_existing=True` is requested. |
| `kilin.prepare_project_workspace(source, type_id, parent)` | Create a fresh single-source mirror in `sources/` and record `source_snapshot.json`. |
| `kilin.synchronize_project_workspace(source, path)` | Synchronize only recorded mirror paths. Repair tracked edits or missing copies, remove tracked deletions, and preserve untracked local files. |
| `kilin.project.configure_project(path, settings)` | Explicitly validate and update the saved profile. |
| `kilin.project.delete_project(path)` | Move a closed project into the `.deleted/` folder beside it, keeping its files. A name already there gets `_2`, `_3`, ... |

`configure_project` is exported by `kilin.project`, not by the top-level
`kilin` facade. In Python code, import it explicitly with
`from kilin.project import configure_project`. It updates the saved profile;
it does not reconfigure an already loaded `RAGSession` or rebuild indexes.

An explicit occupied project raises `kilin.ProjectAlreadyExistsError`, a
subclass of `kilin.WorkspaceOccupiedError`. Other nonempty destinations,
partial initialization, linked roots, and in-progress creation are rejected.
Even malformed `profile.ini` entries count as an existing project. Creating
inside another project's directory is also rejected. There is no creation
option that overrides these safeguards. Source basenames do not select a
project source root: single-folder mirrors always copy into `sources/`,
and cumulative imports allocate entries beneath that directory.

For automatic workspace naming, omit `workspace_directory` and supply
`workspace_root`. With sources, the core derives a base name from the first
source's safe stem and eight-character path hash. Without sources, it uses
`new-project`. In either case, it then tries `-2`, `-3`, and subsequent free
names. Every existing entry is occupied, including empty folders and symbolic
links. Single-source mirrors use `project_<source-name>` and the same
numbered-sibling allocation. The final name is reserved exclusively;
`default_workspace_path()` merely suggests the base and is not a reservation.

```python
import kilin

first = kilin.prepare_sources_workspace(
    ["/path/to/source"], kilin.project_type_ids()[0],
    workspace_root="/path/to/projects",
)
second = kilin.prepare_sources_workspace(
    ["/path/to/source"], kilin.project_type_ids()[0],
    workspace_root="/path/to/projects",
)
assert first.root != second.root
```

Empty managed projects may use automatic naming or an explicit destination.
Both contain no placeholder sources or dummy indexes:

```python
project = kilin.prepare_sources_workspace(
    [], kilin.project_type_ids()[0],
    workspace_root="/path/to/projects",
)
# For an explicitly chosen name, use the third positional argument instead:
# project = kilin.prepare_sources_workspace(
#     [], kilin.project_type_ids()[0], "/path/to/new_workspace"
# )
project = kilin.add_project_sources(
    project.root, ["/path/to/notes.txt"]
)
```

Creation installs the normal profile, directories, and selected resources.
`sources.json` is written when sources are first imported. For each
copied file it records the copy's size and modification time at import
(`stamps`), so a later change to the original or to the copy can be told
apart. Later imports
respect the saved profile and never modify it implicitly. Existing source
folders are copied into a new destination rather than adopted in place.
Model loading is a separate session operation.

### Managed import ownership format

`sources.json` uses integer generation **2**, declared by
`kilin.workspace.SOURCE_MANIFEST_VERSION`. Its top-level object contains
exactly `version` and `sources`; `sources` is a list of records with these
fields:

| Field | Requirement | Meaning |
| --- | --- | --- |
| `original` | Required nonempty string | Recorded path selected for import. The original need not still exist. |
| `name` | Required safe, unique entry name | Destination inside `sources/`; `.kilin_versions` is reserved. |
| `kind` | Required `"file"` or `"folder"` | Source identity captured at import, never inferred from current disk contents. |
| `files` | Required list | Unique normalized relative filenames currently tracked. An empty inventory is valid. |
| `stamps` | Required mapping | Known import-time `size` and `mtime_ns`, both nonnegative integers, for tracked files only. |
| `versions` | Optional list | Retained versions with their original relative filename, archive path, and SHA-256 digest. |

Each source has one destination and each destination has one owner. File
records may track only their original basename. Inventories reject traversal,
duplicate paths, and file/directory conflicts. Retained versions must stay
inside their owner's `.kilin_versions/<name>/` namespace. Unexpected fields
are rejected at both the manifest and record levels.

Source names, selected filenames, and version paths use the same canonical
path rules as semantic source manifests. Ambiguous case or Unicode spellings,
including directory prefixes, are rejected across effective managed paths.
Names with control characters, Windows device names (such as `NUL.txt`),
forbidden Windows characters (including colons in any component), trailing
spaces or dots, and other noncanonical components are rejected. This
portable rule applies on all platforms to managed paths. A preexisting
nonportable name is rejected, not silently renamed or removed; the user
must explicitly resolve the incompatible name. Imports and synchronization
validate selected destinations against recorded ownership and existing local names
before starting batch diagnostics or copying files. Selecting a valid subset
of a folder is allowed; excluded originals do not gain workspace ownership.

Empty or partial `stamps` mappings are valid after a copy succeeded but its
metadata could not be recorded. Such files have an unknown comparison
baseline: preserving or inspecting a local copy does not invent a stamp.
Only copying the file establishes a new baseline. Missing originals, missing
workspace copies, and retained versions without an active copy remain valid
ownership states.

Unsupported versions and incomplete records are rejected before
ownership-dependent operations change files. Ownership is not repaired by
filesystem inference or automatic conversion. This format is independent of
the physical repository snapshot and semantic `source_manifest.json` formats.

## Initial project creation

`kilin.project` calls `kilin.project_layout.plan_project_layout(type_id)` for
**new profiles**. The planner reads the validated `ProjectType` and
examines its intents. When an intent uses a registered tool, the tool may
provide an optional `workspace_resources(settings)` declaration. The settings
are those already validated by the project's tool registry.

`plan_project_layout` verifies that each declared file belongs to the
registered tool's package, validates its workspace-relative destination,
and deduplicates resources required by multiple intents. Conflicting destinations are rejected rather than
resolved by silent precedence. Planning does not write files.

For new projects, the core first validates the profile contents and resource
plan, creates required directories, installs **only the resources in the
plan**, and prepares the selected source snapshots and provenance. The
`profile.ini` file is then published atomically, without replacement, as the
final initialization step. No tool-specific resource selection occurs in the GUI.

The bundled types are Code Repository, Literature Collection, Writing,
Brainstorming (Creative) (`creative_brainstorming`), Brainstorming
(Grounded) (`grounded_brainstorming`), and Reviewing Assistant. The two
brainstorming types share the same source layout but differ in
whether ordinary ideation retrieves project evidence by default.

The bundled project types initially install these resources:

| Type | `templates/` contents after new project creation |
| --- | --- |
| `code` | Empty directory, ready for user templates |
| `literature` | `generate_paper_summary/`: `research_briefing.md`, `popular_science_summary.md`, `technical_summary.md`, `experimental_protocol.md`, `README.md`; `project_summary/`: `project_overview.md`, `literature_table.md`, `README.md` |
| `reviewing` | Empty directory, ready for user templates |
| `writing` | The same two namespaces and their resources as `literature` |
| `grounded_brainstorming` | Empty directory, ready for user templates |
| `creative_brainstorming` | Empty directory, ready for user templates |

The resource plan is determined by the registered tools and settings of
configured intents. In Literature and Writing, `templated_report` selects
any individual-paper template (`template: "choose"`), and
`templated_project_report` selects whole-project formats. Their resource
plans include all bundled templates for the respective tools and each
namespace's `README.md` format guide. The project initializer does not
hard-code these names or select resources by project type.

## Existing projects and user ownership

`kilin.open_project()` validates the existing profile and source path without
writing anything. It **does not reinstall templates or recreate folders**.
Calling a creation API on that directory raises an ownership error instead
of reopening it. As a result:

- Edits and new user-created templates remain untouched on reopening.
- Templates deliberately deleted by a user stay deleted.
- Missing derived or resource folders remain missing on read-only opening.
  Explicitly call `kilin.project_layout.ensure_project_folders(root)` to
  restore empty core folders, and `install_project_resources()` to repair
  selected resources. A missing `sources/` directory is an invalid project,
  not a derived-cache repair case.
- Existing, unrelated template files are never removed simply because they
  are not mentioned by the current project type.
- A missing selected template causes the report tool to report an error
  rather than silently fall back to the globally shipped version.

Report discovery searches the appropriate tool namespace: individual-paper
formats belong in `templates/generate_paper_summary/`, and whole-project
formats in `templates/project_summary/`. Files directly under `templates/`
are not discovered as report templates.

An explicit, **opt-in** restoration is possible from the Python API:

```python
from kilin.project_layout import (
    install_project_resources,
    plan_project_layout,
)

install_project_resources(project.root, plan_project_layout(project.profile.type_id))
```

This installs only missing packaged resources; it never overwrites existing
files.

The core creates `outputs/` independently and does not move or delete
unrelated folders or generated files implicitly.

## `profile.ini` and the Settings panel

`profile.ini` owns the saved model, generation, indexing, retrieval and
shared tool settings. Creation defaults do not overwrite explicitly saved
profile values. The optional `project_behavior.json` owns project-local
behavior overrides; inherited behavior is resolved against the registered
project type. Source organization, per-source card overrides and conversation
feedback have separate owners (`source_manifest.json`,
`source_card_sources.json` and `memory/`, respectively). See
[Configuration](configuration.md) for precedence and ownership.

The profile can be edited by hand while the project is closed. Reopening
reads and validates it; invalid settings prevent opening, and changes to
indexing settings invalidate the affected derived indexes.

| Section and keys | Settings place | Saved from the GUI |
| --- | --- | --- |
| `[project] type_id`, `source` | Chosen at creation | Never; `source` is always `sources` |
| `[project] extensions`, `max_file_bytes` | Project → Indexing | When entered and the user agrees to rebuild the index |
| `[pdf] ocr_mode` | Project → Indexing (PDF processing) | When entered and the user agrees to rebuild the index |
| `[chunking]` | Project → Indexing | When entered and the user agrees to rebuild the index |
| `[models] backend` | KíLín setup → Computation backend | At creation only |
| `[models] embedding_*`, `query_format` | Project → Models | When changed; a new embedding asks first and rebuilds the index |
| `[effort.mlx]`, `[effort.torch]` | Project → Models (effort levels) | When changed |
| `[router]` | Project → Models (intent model) | When changed |
| `[source_card_generation]` | Project → Models (source-card generation) | With **Save source-card settings** |
| `[source_cards]` | Project → Indexing (source cards) | When entered and the user agrees to rebuild the index |
| `[generation] temperature`, `thinking_temperature`, `max_new_tokens`, `thinking` | Project → Answers | When entered; the temperature field belongs to the chosen thinking setting |
| `[generation] seed` | Project → Answers (random seed) | When entered; an empty field or **New random seed** draws a new one |
| `[search] depth` | Project → Answers ([search depth](configuration.md#search-depth)) | When entered |
| `[tool.<name>]` | Project → Tools | When changed; only values that differ from the project type |
| `[models] allow_download` | None | Never; the GUI writes `False` so models are downloaded only from Settings |
| `[generation] block_unrequested_cjk` | None | Never; edit by hand to change |
| `[models] chat_mlx`, `chat_torch` | None | Kept equal to the Lagom (level 3) model; GUI answers use the chosen level's model on MLX |
| `[retrieval] count` | None | Never; edit by hand to change. Tools that search and Python code use it; for other answers of the app, [search depth](configuration.md#search-depth) takes its place |
| `[metadata]` | Settings → Versions | Never; written once, when the project is created |

### The project's seed

`[generation] seed` is a whole number from 0 to 2^63 - 1. KíLín calculates the
[seed of every turn](model_management.md#seeds-of-projects-and-turns) from it.
Two projects with the same seed, sources and settings give the same answers to
the same questions in the same order, even above temperature zero.

Every new project gets a random seed of at most ten digits, unless one is given
in Settings or in the creation settings:

```python
import kilin
from kilin.project import configure_project

project = kilin.prepare_sources_workspace(
    sources, "literature", "/path/to/new_workspace", settings={"seed": 42},
)
configure_project(project.root, {"seed": None})  # Draws a new one.
```

A new seed changes only the questions that follow. Saved answers keep the seed
they were made with. A project from an earlier version has no seed; opening it
does not change that. The app gives it one with its next question. In Python,
its turns draw a random seed until `configure_project` sets one.

### Changes to the indexing settings

Indexing edits made in the GUI are acknowledged only after the updated
project has reopened. The engine retains a complete snapshot of the
previous `profile.ini` and, if the operation fails after publication,
restores that text using atomic file replacement. A failure before the
profile changes leaves the existing session intact. If the engine already
started reopening the project, it restores the previous conversation after
the profile is recovered. If restoration or reactivation cannot be
verified, the project is left inactive and the user must inspect the
saved profile and reopen it (or restart KíLín if closing failed).

This is a **single-file profile rollback**, not a transaction over
`indexes/`, source manifests, and the index metadata. The core validates
saved index settings and source state on reopening and rebuilds stale
indexes as needed. A failed rebuild can therefore leave intermediate index
artifacts even when the previous profile has been restored.

The project's name is its folder's name, so it is not in `profile.ini`.
KíLín setup's Appearance and projects folder are per-user GUI preferences
in `preferences.json`, not project settings.

## Tool resource contract

An independently implemented tool may declare resources by adding an
optional callback to its `Tool` entry in `kilin.tools._registry`. The
callback accepts validated tool settings and returns a tuple of
`kilin.workspace_resources.WorkspaceResource` objects.

For example, the existing report tool declares a packaged file under
`kilin/tools/generate_paper_summary/templates/` and a destination under the
project's `templates/generate_paper_summary/` folder. The public helpers
`kilin.tools.template_resource(source, tool_name)` and
`kilin.tools.templates_folder(project_root, tool_name)` construct the resource
and locate the namespace without creating directories. A custom format with
no bundled file is not declared as a packaged resource. Users can create the
namespace and add the file manually before running the tool.
Declaring a resource does not copy it. The core
performs all installation.

A resource source must be a regular file inside the declaring tool's
package, not a symlink or a file owned by another tool. A declaration's
destination must be a safe, relative POSIX file path. A resource under
`templates/` must belong to the declaring registered tool's namespace.
Different tools may use identical template filenames in their own folders.
Absolute paths, traversal components, empty components, Windows drive
paths, and destinations inside source, index, log, or output areas are
rejected. Destination names must be portable, and neither the destination
nor its managed parents may be symbolic links or junctions.
Existing files are preserved even during explicit resource restoration.

Bundled tools own their validated defaults and README. User tools may omit
optional metadata and declare their own workspace resources. The actual
registered package owns the resource source. Updating or removing a plugin
does not overwrite existing workspace files. Unavailable types retain
saved workspaces but prevent execution until their requirements are restored.
See [plugin authoring](PLUGIN_AUTHORING.md).

## Explicit imports and source selection

Automatic directory scanning uses the project's configured extension list,
protected-filename rules, and maximum file size. Directly selected source
files may have other extensions or normally excluded names. The core copies
such files without changing `profile.ini` if they have an installed source
extension module or contain valid UTF-8 text without NUL characters. The
managed import inventory records their explicit selection. The final source
selection includes eligible snapshots even if the ordinary directory scan
would exclude them. Unsupported binary snapshots already in a workspace
remain on disk and in the import inventory, but are excluded from indexing
with reason `unsupported_source_format`. The GUI marks these files as not
indexed. Actual extraction errors for supported formats still propagate.

When a source snapshot is deleted through
`kilin.remove_workspace_sources(project, paths)`, only files within a
managed `sources/` folder can be removed. Original source paths are not
modified, and `sources.json` is updated to reflect removed entries. The API
revalidates the current profile and canonical source directory before removal.
Index refreshing is a separate core operation.

`kilin.preview_project_sources(project, paths)` previews cumulative imports
without writing or reserving any files. It uses the core importer's
source-validation, file-size, source-format, directory-selection, and
destination-naming rules. Direct files of zero bytes, above the saved limit,
or in an unsupported format appear in the excluded-file report; missing or
linked paths fail validation. A direct core import that explicitly requests
an unsupported file fails before copying, while default folder selections
omit unsupported files. The GUI imports only the eligible preview selection.
Same-name sources in one batch receive the same distinct destination names
the importer would allocate. Preview is advisory: importing revalidates the
filesystem and project profile before copying.

`kilin.find_source_changes(project)` compares previously imported files with
originals using the saved metadata stamps. It also recursively scans tracked
source folders for **new eligible files**, including files in newly created
subfolders. It reports workspace-relative paths in four categories: `added`,
`changed`, `deleted`, and `edited`. Empty folders and folders with no eligible
files do not create additions. New-file discovery uses the saved project's
file-extension, protected-name, link, file-size, and source-format
selection policies.

Matching size and nanosecond modification time are treated as unchanged; this
is a fast heuristic, not proof of identical contents. Previously tracked
paths that vanish are `deleted`, including files renamed or moved to another
path. Files at the new path may independently be reported as `added`; KíLín
does not infer a relocation or transfer tracking identity between paths.
Files without a known stamp, missing workspace copies, and symlinks are
skipped. A valid partial `stamps` mapping differs from an absent required
mapping: only the partial mapping is accepted. Reimporting while preserving
local copies retains unknown stamps until an explicit copy succeeds.
An original directory that is unavailable may look deleted, so a caller
should confirm bulk deletions. Unreadable source paths raise errors rather
than silently triggering deletion. Independently edited workspace copies
are classified as `edited` if the original changed or disappeared.

`kilin.sync_project_sources(project, decisions=...)` accepts individual
workspace-relative paths from that report. Permitted actions depend on the
change category:

| Category | Available actions | Default without `decisions` |
| --- | --- | --- |
| `added` | `import`, `keep` | `keep` (ignore new path) |
| `changed` | `replace`, `keep`, `keep_both` | `replace` for tracked files; `keep` for restored detached files |
| `deleted` | `delete`, `keep` | `delete` |
| `edited` | `keep`; also `replace` / `keep_both` when the original exists, or `delete` if it does not | `keep` |

When a `decisions` mapping is given, **unlisted files are untouched**. All
requested actions are validated before changes start. `keep` on a changed
original leaves the difference pending; `keep` on a deleted original detaches
the file from the original inventory while preserving the workspace copy.
If its original returns at the same path, the retained copy is reported
as `changed`, not `added`: the user can explicitly `replace` or
`keep_both` without overwriting it automatically. Until then, the
detached copy remains untouched, even by default synchronization.

`import` rejects unrelated collisions with workspace files. `replace` on
an edited copy is destructive and therefore requires an explicit per-file
action. New files are never imported without a decision.

`keep_both` preserves the previous workspace copy under the reserved directory
`sources/.kilin_versions/<source-name>/...`, then updates the active copy
from the current original. Archived filenames have stable version-specific
paths and include a sequence number and a content digest. These historical
files are separately tracked in `sources.json` and explicitly selected for
**retrieval indexing as independent sources**. They keep their own source
paths in chunks, retrieval results, and citations. They are not overwritten
when the current source changes again, and removing the current copy does not
automatically delete its retained versions.

`kilin.list_source_versions(project)` lists these retained version paths
along with their original workspace paths and saved SHA-256 digests. A saved
version is omitted from that listing if the version file was removed or
replaced by a symbolic link. The reserved version directory is excluded from
ordinary scanning; only versions recorded in `sources.json` are explicitly
included. As with all other selected sources, **indexing still obeys the
saved file-size limits and supported extraction formats**. An oversized or
unsupported retained copy remains on disk but is excluded from indexing.
Synchronization revalidates the format of originals before copying or
replacing them; a rejected replacement leaves the existing copy intact.
Indexing past versions in the same project may also introduce conflicting
evidence; their distinct citation paths identify the version.

If original metadata changes but the contents remain identical according to
SHA-256, synchronization updates filesystem metadata and the copy's stamp
without recopying bytes or creating a redundant version. Unchanged metadata
does not trigger a hash comparison. Synchronization refuses to replace
an existing copy with an empty or oversized original under the saved
project file-size limit, before changing any files. The saved limit also
applies when importing newly discovered files. Files are processed
independently: earlier successful operations can remain if a later
operation fails. A failed archive copy does not overwrite the active
source.

On project resume, the desktop engine runs change detection and offers
per-file choices when an original differs; dismissing the dialog leaves
copies unchanged. Synchronization is always a deliberate user action in
the GUI. The core `sync_project_sources` API does not refresh indexes:
after accepted changes, callers should invoke
`RAGSession.refresh_sources(project)` once, or reopen a RAG session to
trigger incremental indexing. The GUI refreshes once after applying a
batch. This API is specific to managed multi-source workspaces;
`kilin.synchronize_project_workspace()` is the single-source mirroring
API described below.

### Single-source mirror ownership and synchronization

A workspace uses at most one external-source ownership format:

| Ownership metadata | Meaning |
| --- | --- |
| Neither file | Empty or manually populated project with no recorded external owner. |
| `sources.json` only | Cumulative managed imports. |
| `source_snapshot.json` only | A mirror of one original folder. |
| Both files | Conflicting ownership; source operations are rejected. |

A present malformed file, symlink, junction, or non-file entry is an error,
not missing ownership. The semantic `source_manifest.json` is independent of
these files and can describe sources in any of the valid ownership modes.
Neither an import nor a mirror operation converts the other ownership mode.
Cumulative import preview, import, and synchronization reject a valid mirror;
read-only selection and version queries validate its metadata without creating
import records. Explicit local source deletion remains available and retains
mirror provenance, allowing a later mirror synchronization to restore a
tracked copy. Removing manual files without an ownership record does not
create `sources.json`.

Ownership validation precedes copying, deletion, trace creation, semantic
writer locks, and RAG session preparation. Rejected ownership changes leave
source files and saved state unchanged. Read-only access to the saved project
profile and accepted semantic record remains available for inspection.

`prepare_project_workspace()` creates a fresh mirror and records the absolute
original directory plus selected file sizes and SHA-256 hashes. An empty
selection still records that owner. `synchronize_project_workspace()` requires
valid saved mirror provenance matching the explicitly supplied original.
Missing, corrupt, incomplete, or conflicting provenance is rejected without
writing, renaming, deleting, or reconstructing the source tree.

Synchronization scans and validates the whole planned batch before applying
it. It repairs edited or missing **tracked** copies, deletes tracked copies
no longer selected in the original, and imports newly selected originals
only into unoccupied paths. Any new original colliding with an untracked
local file is rejected before the first copy or deletion. Linked parents
are rejected. Original file/directory transitions are supported only when
planned tracked deletions own every blocking entry; untracked descendants,
including empty directories, block replacement. A tracked leaf symlink can
be replaced without reading or modifying its external target.

Untracked local files, links, unrelated empty directories, and retained-version
contents are preserved. Cleanup attempts only the empty parents of removed
tracked files. There is no recursive removal or reconstruction of `sources/`.
Files are copied through unique temporary siblings and checked against the
scanned hash; newly owned names are published exclusively without overwriting
a concurrent local file. Unchanged tracked copies retain their inode.

The batch is not one filesystem transaction. If a later copy or deletion
fails, earlier completed changes remain and their actual inventory is saved
atomically so a later synchronization can continue. A provenance write error
is reported, with the original physical error preserved when both fail;
completed physical changes are never falsely described as rolled back.
Original folders are never modified. As with other workspace operations,
these checks do not provide isolation against arbitrary concurrent writers.

## Project-owned outputs and templates

The following GUI-independent core functions manage user-owned files:

- `kilin.add_project_files(project, folder, paths, replace=False)` copies
  selected local files or directories into `outputs/`, `templates/`, or an
  existing subdirectory within either. Naming collisions use numeric suffixes
  unless replacement is explicitly requested.
- `kilin.create_project_folder(project, folder, name)` creates one new
  subdirectory under an existing editable directory, without overwriting.
- `kilin.replace_project_file(project, path, source)` replaces an existing
  regular file in one of those folders.
- `kilin.remove_project_files(project, paths)` removes files or directories
  inside **either** `outputs/` or `templates/`, but cannot remove the managed
  folders themselves.
- `kilin.list_project_files(project)` provides a filesystem inventory,
  including empty folders, without importing the GUI. It revalidates the
  captured source directory and saved profile, and prunes symbolic links
  and junctions before enumerating their contents. An unavailable project
  type does not prevent listing, and missing derived folders remain missing.

All editable paths are checked for portable spelling, physical containment
and symbolic-link or junction traversal. Imported directory contents are
checked before copying. Source and project-file deletion validate the
complete selection before deleting any item, including duplicate or nested
resolved destinations. Case and Unicode-normalized path aliases are treated
conservatively as the same destination even on case-sensitive filesystems.
These checks are preflight checks, not protection against concurrent
filesystem changes. These operations do not require a
model or reindexing, and the GUI only delegates
the file operations and reports their results. The workspace tree's context
menu adds files to the selected directory (or the selected file's parent)
and creates subdirectories. Native file drops target the deepest visible
editable directory at the drop position.

## Failure behavior and limitations

An invalid profile or resource plan fails before reservation. The core uses
exclusive filesystem creation to claim a `.kilin-creating` marker and holds
it throughout initialization. Competing processes cannot initialize the same
workspace. An explicit destination is checked again after the marker is
claimed, not just before it. The running creator removes its marker on a
normal exit.

The profile is published **last** using a same-directory temporary file and
an exclusive hard link. Publication never replaces an existing profile,
including one that unexpectedly appears during initialization. Filesystems
that cannot provide this operation fail closed, without an overwrite fallback.
This is atomic visibility, not a guarantee against power loss.

When source preparation owns an enabled trace, its completion and closing
writes finish before profile publication. Strict diagnostic failures therefore
remain inside the creation rollback boundary; warning policy permits creation
with an incomplete recording. Caller-owned sinks remain open and receive
completion after publication. A failure in that final caller-owned diagnostic
write does not undo the published project.

On failure, the journal rolls back resources created by this attempt; it does
not recursively delete arbitrary contents. A pre-existing empty destination
is retained. A root created by this attempt is removed only if empty; shared
parent directories are not removed. Unexpected unrelated files are preserved.
A process termination may leave the marker and partial resources on disk.
Such a directory remains occupied and requires deliberate inspection/recovery;
creation never guesses that a marker is stale or silently clears the folder.
When the GUI stops its engine, it may remove an otherwise empty directory
containing only a marker matching that stopped engine's process ID and
recording that the attempt created the directory. Pre-existing empty folders
and markers without this ownership information are retained. The GUI
never recursively deletes a project or its contents. A published project is
preserved even if the GUI has not yet processed its `opened` event. Incomplete
files may therefore require explicit inspection and removal by the user.

After a project is established, cumulative source additions and later source
synchronization are deliberately **not** all-or-nothing transactions.
Successful earlier imports remain when a later import fails, and provenance
is updated after each successful imported source. Removal likewise updates
provenance to reflect what remains after a partial failure.

Exclusive creation coordinates cooperating creators, not arbitrary hostile
processes that change files or links while an operation is running. Source
updates are not serialized by the creation marker. These APIs are not a
filesystem security sandbox. No model is loaded by initializing folders or
managing project-owned files.

The GUI reads the core file inventory. Empty directories are represented
with a trailing `/` rather than invented by the frontend.

## Change impact and verification

Creation, read-only opening, explicit updates and generated output publication
are distinct operations because they protect different user-owned state.
The same layout validation applies to new and saved projects.

Review `project._preparing_project`, `_project_creation.py`,
`project_layout.py`, `workspace_resources.py` and the affected `workspace.py`
operation together. Changes to sources must also update provenance, source
selection and [index refresh](retrieval_pipeline.md#incremental-updates).
Changes to outputs/templates must preserve their non-source status and
[tool output publication](tool_packages.md#generated-output-safety).

Exercise [creation](../tests/kilin/test_project__creation.py),
[reservation and rollback](../tests/kilin/test__project_transactions.py),
[resource planning](../tests/kilin/test_project_layout.py),
[source management](../tests/kilin/test_workspace__source_management.py),
[synchronization](../tests/kilin/test_workspace__source_changes.py) and
[user files](../tests/kilin/test_project_files.py). Check the
[GUI creation adapter](../tests/kilin/gui/test_engine__creation.py) as well;
Qt-free tests cannot prove native file-dialog or filesystem-platform behavior.

## Related

[Configuration](configuration.md), [Source pipeline](source_pipeline.md),
[Tool packages](tool_packages.md), [Conversation ownership](conversation_ownership.md),
[Security](security.md).
