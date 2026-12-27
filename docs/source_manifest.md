# Accepted source organization

The project-root `source_manifest.json` is the authoritative semantic record
of why selected files belong to a project and how they are related. It is not
an import inventory, a retrieval index, a scientific classification model, or
permission to read a file. The core API works without Qt or model sessions.

Explicit Python editing operations, creation, source updates and explicit
source refresh reconcile accepted deterministic relationships. Immutable
[source views](retrieval_pipeline.md#source-views-and-operation-snapshots)
resolve the accepted graph and a captured physical generation for an explicit
operation policy. Ordinary retrieval and source-aware tools use these views;
logical document groups preserve the physical identity of every cited passage.
The desktop editor delegates to the headless engine, and complete recorded
semantic histories can be validated and replayed chronologically. Semantic
edits change eligibility and grouping, not the underlying physical index.
See [Retrieval](retrieval_pipeline.md#source-views-and-operation-snapshots),
[GUI editing](../kilin/gui/README.md#source-organization), and
[semantic replay](system_testing.md#semantic-source-organization).

For an ordinary answer explicitly naming a dependent file, KíLín can use a
restricted physical lookup instead of independent-document discovery. Naming
both a manuscript and its supplement permits both named operands without
creating a separate paper candidate or widening the search to unrelated
files. A request naming only the manuscript continues to use its configured
logical evidence group. In the bundled project types that group holds its
attached files (`attached_to`) and, in `literature`, `writing` and
`reviewing`, its supplements (`supplement_to`). Project-wide questions search
them as well. Document-only tools retain their stricter policies.

## Ownership and initialization

| Record | Owner and meaning |
| --- | --- |
| `source_manifest.json` | Accepted roles, links, suppressions, root identity and organization settings. |
| `sources.json` | Managed import provenance and retained versions. |
| `source_snapshot.json` | Single-source mirror bookkeeping. |
| `indexes/index_source_state.json` | Derived physical-file hashes and sizes for incremental indexing. |
| `source_card_sources.json` | Source-card generation overrides. |
| `project_behavior.json` | Ordinary-intent policies and other behavior overrides. |

All new-project creation paths initialize the manifest at revision zero
inside the exclusive creation transaction, after copying sources
and before publishing `profile.ini`. A failure rolls back the journaled
manifest with the other newly created resources. Each selected file receives
the accepted default role with origin `default`, including explicitly imported
UTF-8 text with unusual extensions and eligible tracked retained versions.
Literal bibliography declarations are discovered under the accepted rules,
without model calls or full-document extraction.

Accepted settings contain the captured project-type identifier, implementation
SemVer, schema generation, definition origin and SHA-256 of its exact JSON
bytes. The small saved vocabulary includes the default role, all relation
behaviors, automatic rule declarations and detector identities. It does not
snapshot the entire project type, tool registry or model configuration.
The installed `latex_bibliography` detector has identity `1`. A different
saved identity is not automatically reinterpreted. Explicit detector
adoption previews the new behavior.

### Initializing missing organization metadata

`open_project()` and `inspect_source_manifest()` never create or change
metadata; a session
[reconciles it](source_pipeline.md#automatic-synchronization-of-managed-sources)
when it opens. If `source_manifest.json` is missing, **Organize sources** in
the GUI offers to create it; in Python, call
`kilin.initialize_source_manifest(project)`. This establishes revision one with
the defaults of the current project type. It infers no roles from file names,
imports nothing and does not change the source layout or the index. Then assign
roles and relationships through preview and apply, and refresh the semantic
metadata of an active session.

A valid manifest is never replaced. A malformed or unsupported one raises a
diagnostic and stays as it is. Back it up and resolve the problem
deliberately; never recover by overwriting it with an empty graph.

## Format and graph rules

The format authority is `kilin.SOURCE_ORGANIZATION_FORMAT`, with value
`kilin-source-manifest-v2`, reported as `source_organization` by
`kilin.version_info()`. It is independent of the managed-import
`kilin.workspace.SOURCE_MANIFEST_VERSION`. The supported semantic format
requires the canonical `project:sources` binding. Unsupported formats and
bindings are rejected without modification. JSON contains precisely the
following fields. A complete example (with an illustrative digest):

```json
{
  "format": "kilin-source-manifest-v2",
  "revision": 3,
  "source_root": {"base": "project", "path": "sources"},
  "organization": {
    "derived_from": {
      "project_type": "reviewing",
      "project_type_version": "0.1.0",
      "schema_version": 1,
      "origin": "distribution",
      "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    },
    "roles": ["unassigned", "primary", "supplementary", "reference", "bibliography"],
    "default_role": "unassigned",
    "relation_types": {
      "attached_to": {"behavior": "dependency"},
      "related_to": {"behavior": "association"},
      "bibliography_for": {"behavior": "dependency"},
      "supplement_to": {"behavior": "dependency"}
    },
    "automatic_rules": [
      {"id": "latex_bibliography", "detector": "latex_bibliography", "relation": "bibliography_for", "mode": "apply"}
    ],
    "detector_versions": {"latex_bibliography": "1"}
  },
  "files": {
    "manuscript.tex": {"role": "primary", "origin": "user"},
    "refs.bib": {"role": "bibliography", "origin": "user"},
    "supplement.pdf": {"role": "supplementary", "origin": "user"}
  },
  "relations": [
    {"source": "supplement.pdf", "target": "manuscript.tex", "type": "supplement_to", "origin": "user", "rule": null}
  ],
  "suppressed_automatic": [
    {"source": "refs.bib", "target": "manuscript.tex", "type": "bibliography_for"}
  ],
  "unresolved": []
}
```

`revision` is a nonnegative integer (not a boolean). A saved organization must
explicitly contain both generic relations and every detector identity. The
[project-type declaration schema](PROJECT_TYPE_SCHEMA.md#source-organization-declarations)
owns vocabulary validation. A file role origin is `default` or `user`;
materialized defaults need not equal a later adopted default. A relation has
origin `user` with `rule: null`, or `rule` with a syntactically valid rule
identifier. A suppression records an exact edge independently of rule version.

File identities are exact POSIX-style paths relative to the project's
`sources/` directory. Reject absolute file paths, traversal, noncanonical
separators, Windows device names (including with extensions), forbidden Windows
characters, control characters, trailing dots/spaces and portable case/Unicode
aliases, including aliased directory components. Live selection uses the same
scanner and recorded explicit imports/versions as RAG. Linked or escaping
descendants are not permitted. An incomplete scan cannot serve as a deletion
list.

The saved root binding must be exactly
`{"base": "project", "path": "sources"}`. Other roots and alternative spellings
are rejected. The core validates the physical source directory independently;
the saved binding is identity evidence and does not authorize file reads.
Moving the whole current workspace keeps this relative binding and the accepted
source identities.

```text
File                 Role           Link to the file above  What it means
-------------------  -------------  ----------------------  -------------------
manuscript.tex       primary                                a document
  +- supplement.pdf  supplementary  supplement_to           evidence for it
  +- protocol.docx   unassigned     attached_to             evidence for it
  +- refs.bib        bibliography   bibliography_for        only looked up
letter.tex           primary                                another document
  +- refs.bib        bibliography   bibliography_for        the same file again
smith2020.pdf        reference                              a document
lee2021.pdf          reference      related_to              one more document
```

A file with an active dependency (`supplement_to`, `attached_to`,
`bibliography_for`) is not a document of its own: it is found through its
parent, or when a question names it. An association (`related_to`) changes
nothing about either file. What a link adds to a search is the choice of the
project type; the sketch shows the bundled Reviewing type.

Dependencies point from dependent to parent and may have multiple parents.
Self-links and directed cycles among active declared dependencies are rejected.
Associations have lexically ordered endpoints, are symmetric, and preserve
both files' independence. Duplicate links, duplicate suppression keys,
noncanonical persisted associations and duplicate JSON members are rejected.
Unknown syntactically valid role, relation or rule IDs and missing endpoints
remain inspectable but inactive. This is distinct from malformed structure,
which is rejected. A previously missing endpoint cannot become active simply
because a file appears with that name.

The writer serializes UTF-8 JSON with sorted object keys and canonical ordering
of file records, edges, suppressions and unresolved records. The bounds
are 16 MiB encoded metadata, 10,000 assignments, 10,000 unresolved records,
40,000 links, 40,000 suppressions, 256 items in each declaration collection,
4,096 UTF-8 bytes per path, 128 bytes per detector identity and revisions up
to 2^63 - 1. The scan of the sources has limits of its own for entries and
file sizes. Unreadable or excessive metadata is never silently reset.

## Python operations

The following example imports two actual files and explicitly assigns their
roles. It neither moves source bytes nor calls a model.

```python
import kilin

project = kilin.prepare_sources_workspace(
    ["/data/manuscript.pdf", "/data/supplement.pdf"],
    "reviewing",
    "/work/review",
)
inspection = kilin.inspect_source_manifest(project)
assert inspection.binding_matches

preview = kilin.preview_source_manifest(project, (
    kilin.RoleEdit("manuscript.pdf", "primary"),
    kilin.RoleEdit("supplement.pdf", "supplementary"),
    kilin.RelationEdit("supplement.pdf", "manuscript.pdf", "supplement_to"),
))
print(preview.before.snapshot.manifest.revision, preview.after.revision)
result = kilin.apply_source_manifest(project, preview)
assert result.snapshot == kilin.read_source_manifest(project)
```

`read_source_manifest()` validates the saved manifest and returns an
immutable snapshot with the original-byte SHA-256. It does not refresh the
profile or scan sources. `inspect_source_manifest()` refreshes the saved
profile, validates the live source layout, scans the selected inventory and
reports active assignments, active relationships, pending selected paths and
inactive records. A matching filename cannot authorize a noncanonical source
root. Neither operation writes metadata or adopts installed project-type
defaults.

`preview_source_manifest(project, edits)` validates the entire proposed batch
without writing. `apply_source_manifest(project, preview)` revalidates it under
writer ownership and returns the durable snapshot. The operation records are:

| Operation | Effect |
| --- | --- |
| `RoleEdit(path, role)` | Assign a declared role explicitly, even if its value equals the default. |
| `RoleEdit(path)` | Clear the explicit assignment to the **accepted** default, origin `default`. |
| `RelationEdit(source, target, relation)` | Add or pin one manual link between active selected paths. |
| `RelationEdit(source, target, relation, "unlink")` | Disconnect a stored link and suppress automatic recreation of that exact edge. |
| `RelationEdit(source, target, relation, "restore_suppression")` | Explicitly clear that suppression; an accepted detector may recreate the edge in the same preview. |
| `ResolveSourceEdit(path, restore=True)` | Explicitly restore a retained role and its eligible links. |
| `ResolveSourceEdit(path)` | Reset an unresolved role to the accepted default; remove its old incident links but retain suppressions. |

Manual linking does not clear a previous suppression: the manual link is
active and automatic recreation remains disabled. A no-op disconnect of an
absent link makes no change. Ordered edits are applied together; the final
proposed graph, rather than every intermediate graph, must be valid.

An empty batch previews reconciliation. New selected paths receive the saved
default; accepted paths no longer selected are retained in `unresolved` with
reason `removed`. Reappearing paths remain inactive until explicit restoration
or reset. A dangling link with a formerly unassigned endpoint uses reason
`missing_assignment` when that endpoint becomes selected. In-place content
replacement at an active selected path retains its role and manual links;
rule-owned links are reconciled against the current declarations. A read-only
inspection does not persist an observed removal: commit reconciliation when
recording removal matters. Deletion and recreation between reconciliations
cannot reliably be distinguished from ordinary replacement.

There is no source-root rebind operation. Preview and apply validate the
current canonical directory before editing metadata; a profile that names a
different source root is rejected without changing sources or semantic state.
Use explicit source import, removal and synchronization for changes to the
contents of `sources/`.

## Accepted settings and adoption

Installed type defaults may change between processes without affecting saved
organization. New selected files receive the accepted default until explicit
adoption. To preview the current installed type, use
`preview_source_manifest(project, adopt_type_defaults=True)`. To edit
project-local settings, supply `organization=...` with a validated
`SourceOrganization` declaration instead. The latter retains the original
captured type provenance. The `project_behavior.json` editor does not own
these settings.

If a used role disappears or a used relation disappears or changes behavior,
the preview fails until the user supplies explicit `role_mapping` or
`relation_mapping` dictionaries, or resolves incompatible records separately.
An identity relation mapping explicitly accepts a changed behavior under the
same identifier. Existing role origins and suppressions are retained through
mappings. Canonicalization must not merge existing links or suppressions;
resolve collisions first. A change to an existing automatic edge's rule
declaration is rejected until the edge is pinned or disconnected. Detector
implementation versions alone can be adopted explicitly without changing the
accepted vocabulary.

## Deterministic bibliography discovery

An explicit manifest preview runs the accepted `latex_bibliography` rule, when
the saved detector identity matches the installed implementation. It reads only
active, selected `.tex` files within the workspace, using the same raw-read
boundary as the reference tools. It neither opens bibliography entries nor runs
LaTeX. It recognizes literal `\bibliography{...}` and `\addbibresource{...}`
arguments at the top brace level, ignoring comments and verbatim examples. No
macro expansion, input/include traversal or TeX conditional evaluation is
performed. This is lexical discovery, not a TeX interpreter.

An explicit name resolves relative to the referring document's directory; a
unique bare basename can resolve elsewhere in the selected collection. An
explicit relative path (including `./`) must match its normalized location
inside the source root; absolute paths, traversal outside the source root,
macro paths, remote URLs, unselected names and ambiguous basenames do not
produce links. Selected inactive matches cannot be substituted by another file
with the same basename. An implicit compiled companion must be a selected
`.bbl` with the same stem in the same directory. Both the declared database and
compiled companion can be linked. A shared bibliography can have several
parents. No role is inferred, and no supplement or primary manuscript is
guessed from its name. Missing or unreadable text is reported; an unreadable
referring document does not cause accepted automatic links to be deleted.

The saved rule's mode determines whether eligible edges are applied or
returned as proposals. `preview.discovery` and `result.discovery` are
immutable `SourceDiscovery` records with `added`, `removed`, `proposed`
and `diagnostics` tuples. A diagnostic identifies the rule, target, reason
and detail. Manual links outrank automatic edges, including when a candidate
would close a dependency cycle. Unlinking an accepted edge suppresses exact
automatic recreation even after reopening or adopting a new detector.
Inactive endpoints remain excluded until explicitly resolved. Repeated
unchanged reconciliation does not write or advance the revision. A
`propose` rule returns candidates without persisting them; accept one via
an explicit `RelationEdit`, which pins a user-owned link.

For a manifest saved with a different detector identity,
preview adoption without changing the saved project-type declarations:

```python
preview = kilin.preview_source_manifest(
    project, adopt_detector_versions=True,
)
print(preview.discovery.added, preview.discovery.removed)
print(preview.discovery.proposed, preview.discovery.diagnostics)
result = kilin.apply_source_manifest(project, preview)
```

A mismatched detector otherwise produces a diagnostic and does not alter
its existing links. If adopting a new version would leave an active
previously automatic link unverifiable because its referring source cannot
be read, adoption fails rather than certifying that link under the new
implementation. Explicit adoption of installed type defaults also adopts
its detector identities. Revalidation repeats discovery before committing;
changed semantic outcomes require a fresh preview. Source bytes are not
stored in the semantic manifest.

For example, selected `paper.tex` and `other.tex` can both declare
`\bibliography{refs}` while `paper.bbl` is the compiled companion of
`paper.tex`. The preview contains three independent dependency edges:
`refs.bib -> paper.tex`, `refs.bib -> other.tex`, and `paper.bbl -> paper.tex`.
`reference_check` independently chooses inline references, then compiled
references, then the database. The semantic graph does not change that
consumption precedence or authorize an import. Discovery runs in semantic
previews and the source lifecycle, always under the saved detector identities.
Retained historical copies are not candidates for automatic discovery.

## Source lifecycle and metadata refresh

Creation (including an empty project), managed batch imports, mirror and
managed synchronization, and managed removal reconcile the actual selected
inventory. Every newly selected path receives its saved default once per
batch, including explicitly selected UTF-8 text files with no specialized
reader. Unsupported binary copies are not selected, but their physical
ownership records and bytes are preserved. Same-path replacement retains
accepted roles and manual links. Known missing paths become unresolved;
a reappearing path needs an explicit `ResolveSourceEdit`.
An unobserved deletion and recreation between refreshes is indistinguishable
from replacement at the same path.

The functions that create, import, synchronize and remove do not return this
outcome. Pass an optional `on_organization` observer to receive one immutable
`SourceLifecycleResult` after publication, including on a partially completed
update. The observer
runs outside semantic writer ownership. For example:

```python
outcomes = []
project = kilin.prepare_sources_workspace(
    [paper, supplement], "reviewing", destination,
    on_organization=outcomes.append,
)
outcome = outcomes[-1]
if outcome.error:
    print(outcome.error)
else:
    print(outcome.inspection.pending_roles)
    print(outcome.discovery.proposed)
```

`added_files` records newly materialized defaults; intersect these paths with
`inspection.pending_roles` to ask only about new files. The core does not
prompt or assign scientific roles. `pending_roles` includes current
`unassigned` roles and selected unresolved paths. `selected` includes all
selected physical files; `current_files` excludes tracked historical copies
listed in `retained_versions`. Retained versions can be edited one by one and
are indexed like other files. They do not become new
current-primary candidates or automatic bibliography parents merely because
`keep_both` saved them. Untracked contents of the reserved version directory
are excluded from scans of managed sources.

For manually arrived files or recovery after a partial operation, call
`kilin.refresh_source_manifest(kilin.open_project(project.root))`. This also
runs before explicit `RAGSession.refresh_sources(project)` indexing. A failed
physical batch may leave successful copies or deletions in place; provenance
and semantic reconciliation describe the actual completed portion, not the
requested batch. A semantic error is returned separately, or warned about
when the physical API has no observer. Observer failures cannot roll back
completed operations. The original physical exception is still raised.
Missing metadata requires explicit initialization, corruption requires
review, and a noncanonical source root is rejected without a rebind fallback.
Normal refresh never adopts installed type or detector defaults.

After committing only role or relationship changes, call
`session.refresh_source_metadata()`. The returned `SourceMetadataRefresh`
contains a new inspection, suggestions and welcome prompts regenerated from
the existing indexed chunks and saved word pool without a model call. It
neither prepares physical indexes nor prepares source cards. The session's
conversation, chunks, vectors, cards and models are retained. Subsequent
ordinary or bounded retrieval resolves a new view from the accepted metadata
and loaded index. Suggestion generation uses physical-file eligibility,
independently of role-aware retrieval views.

## Write safety, tracing and replay

A stable `.source_manifest.json.lock` sidecar uses the same advisory locks
between processes as [saved chats](conversation_ownership.md). It is created on
explicit editing, initialization or lifecycle refresh of an existing manifest,
not on read, and remains on disk after releasing the lease. Do not remove a
sidecar that could be in use. A competing writer or a stale revision,
exact-content digest, root, source selection, or changed discovery outcome
raises `SourceManifestConflict`. Create a fresh preview rather than overwriting
another editor's work. A no-op does not advance revision or rewrite the
manifest. Atomic replacement preserves the previous file on a failed write; it
is not a cross-file transaction or a power-loss durability guarantee.

If supplied with a caller-owned trace logger, a successful mutation emits
`source_organization.committed` with previous/current revision and SHA-256,
and the committed state under `source_organization`. No event is emitted for
a no-op. Trace failures after publication are reported by `result.trace_error`;
the returned snapshot is still committed and must not be retried as if it
had rolled back. Lifecycle refresh emits `source_organization.reconciled`
with the same state and identity fields when it changes the manifest. The
manifest of a new project belongs to its creation and is no change of its own.

System-test validation requires the current semantic command protocol and
the complete chronological history, including for default-only assignments.
Recorded creation and lifecycle observations, accepted revision/digest, and
question-start identities must form a consistent history ending at the saved
semantic state. Explicit edits, declarations and automatic-discovery outcomes
are supported. Direct core mutations without corresponding replayable engine
commands are not replayable. Replay runs the accepted editor commands again at
their place, instead of installing the final manifest before earlier
questions. See
[semantic source organization in system testing](system_testing.md#semantic-source-organization).

The [headless engine protocol](gui_protocol.md#semantic-source-commands)
exposes these same operations with a correlated request and an opaque
server-side preview. It records explicit command inputs and outcomes in the
project trace, alongside semantic lifecycle observations. The adapter uses
metadata-only session refresh after committed semantic edits; physical source
changes retain their normal indexing lifecycle. The command recording
contract is described in [Trace architecture](trace_architecture.md).

In the desktop GUI, **Organize sources** in Workspace (or the source
organization entry in Settings > General) opens the same editor. Workspace rows
display accepted roles and active links, with subdued styling only for active
dependency sources. Right-click role, link and disconnect shortcuts use the
same preview/apply transaction; no file is moved or hidden. Newly pending
assignments prompt once when the physical operation completes. Select one or
more source-relative paths to stage role assignments or explicit default
resets, or select one to inspect and edit relationships. Inactive records,
retained versions and pending roles are visible but not automatically restored.
Unresolved selected files can be restored or reset explicitly. Ordinary
settings provide role and discovery-mode controls; advanced settings retain
explicit vocabulary mappings, rule declarations, installed defaults and
detector adoption. Every staged batch is previewed through the core before
Apply; closing the editor without applying leaves the manifest unchanged.
Missing metadata can be initialized after confirmation, while malformed
metadata remains an inspection error. See the
[GUI guide](../kilin/gui/README.md#source-organization).

Organization is not authorization. A link may refer to a selected SVG or
other file with no reader; it does not make the contents searchable or widen
the authority of a raw source-reading tool. Reconciliation uses the current
scanner, not the stored graph, to establish live selection.
Locks coordinate cooperating KíLín writers; they do not prevent external
programs from bypassing them, nor guarantee race-free protection against
hostile filesystem or profile changes. See [Security](security.md).

## Related

[Source pipeline](source_pipeline.md),
[Retrieval pipeline](retrieval_pipeline.md),
[Project type schema](PROJECT_TYPE_SCHEMA.md),
[System testing](system_testing.md), [Security](security.md), and
[Tutorial 170](../tutorials/170_project_types.ipynb), which shows accepted
roles, automatic bibliography links, shared supplements, restricted views and
the rejection of stale views with fictional sources and without a model.
