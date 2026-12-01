# Accepted source organization

The project-root `source_manifest.json` is the authoritative semantic record
of why selected files belong to a project and how they are related. It is not
an import inventory, a retrieval index, a scientific classification model, or
permission to read a file. The core API works without Qt, source readers or
model sessions.

This implementation establishes the manifest and its explicit Python editing
operations. Automatic detection, reconciliation on existing-project source
updates, retrieval views, tool-specific policies and GUI editing are subsequent
work. Existing physical indexing and answering are unchanged by role edits.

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
inside the existing exclusive creation transaction, after copying sources
and before publishing `profile.ini`. A failure rolls back the journaled
manifest with the other newly created resources. Each selected file receives
the accepted default role with origin `default`, including explicitly imported
unsupported formats and tracked retained versions. No content is extracted.

Opening a project never initializes or reconciles metadata. For an existing
workspace missing the semantic manifest, call
`kilin.initialize_source_manifest(project)` explicitly. This establishes
revision one under the same current format, not a migration from an old
index filename. A valid existing manifest is not replaced. Malformed or
unsupported metadata raises a diagnostic and remains intact. Back it up and
resolve the problem deliberately; never recover by overwriting it with an
empty graph.

Accepted settings contain the captured project-type identifier, implementation
SemVer, schema generation, definition origin and SHA-256 of its exact JSON
bytes. The small saved vocabulary includes the default role, all relation
behaviors, automatic rule declarations and detector identities. It does not
snapshot the entire project type, tool registry or model configuration.
`not-implemented` is the detector identity in this stage: no detector has run.

## Format and graph rules

The format authority is `kilin.SOURCE_ORGANIZATION_FORMAT`, with value
`kilin-source-manifest-v1`, reported as `source_organization` by
`kilin.version_info()`. It is independent of the managed-import
`kilin.workspace.SOURCE_MANIFEST_VERSION`. JSON contains precisely these
fields. An illustrative complete manifest (the digest is illustrative):

```json
{
  "format": "kilin-source-manifest-v1",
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
    "detector_versions": {"latex_bibliography": "not-implemented"}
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

`revision` is a nonnegative integer (not a boolean). A saved organization
must explicitly contain both generic relations and every detector identity.
The [project-type declaration schema](PROJECT_TYPE_SCHEMA.md#source-organization-declarations)
owns vocabulary validation. A file role origin is `default` or `user`;
materialized defaults need not equal a later adopted default. A relation
has origin `user` with `rule: null`, or `rule` with a syntactically valid rule
identifier. A suppression records an exact edge independently of rule version.

File identities are exact POSIX-style paths relative to the configured source
root. Reject absolute file paths, traversal, noncanonical separators,
control characters, trailing dots/spaces and portable case/Unicode aliases,
including aliased directory components. Live selection uses the same scanner
and recorded explicit imports/versions as RAG. Linked or escaping descendants
are not permitted. An incomplete scan cannot serve as a deletion list.

A source root inside the workspace is stored relative to the project, with
`.` for the project root itself. Other roots have `base: "absolute"` and an
absolute POSIX spelling of the resolved path. The saved binding is compared
with the currently configured resolved root; it is never used to authorize
reads. Moving a project with its relative source tree preserves the binding.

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
of file records, edges, suppressions and unresolved records. The v1 bounds
are 16 MiB encoded metadata, 10,000 assignments, 10,000 unresolved records,
40,000 links, 40,000 suppressions, 256 items in each declaration collection,
4,096 UTF-8 bytes per path, 128 bytes per detector identity and revisions up
to 2^63 - 1. The complete source scan also retains its existing entry and
file-size limits. Unreadable or excessive metadata is never silently reset.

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

`read_source_manifest()` parses only the saved state and returns an immutable
snapshot with the original-byte SHA-256. `inspect_source_manifest()` refreshes
the profile, scans the selected inventory and reports active assignments,
active relationships, pending selected paths and inactive records. A binding
mismatch yields no active assignments or links, even for identical filenames.
Neither read performs a write or consults today's project-type defaults.

`preview_source_manifest(project, edits)` validates the entire proposed batch
without writing. `apply_source_manifest(project, preview)` revalidates it under
writer ownership and returns the durable snapshot. The operation records are:

| Operation | Effect |
| --- | --- |
| `RoleEdit(path, role)` | Assign a declared role explicitly, even if its value equals the default. |
| `RoleEdit(path)` | Clear the explicit assignment to the **accepted** default, origin `default`. |
| `RelationEdit(source, target, relation)` | Add or pin one manual link between active selected paths. |
| `RelationEdit(source, target, relation, "unlink")` | Disconnect a stored link and suppress automatic recreation of that exact edge. |
| `RelationEdit(source, target, relation, "restore_suppression")` | Explicitly clear that suppression, without creating a link or running detection. |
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
replacement at an active selected path retains its role and links. A
read-only inspection does not persist an observed removal: commit reconciliation
when recording removal matters. Deletion and recreation between reconciliations
cannot reliably be distinguished from ordinary replacement.

If the configured corpus changes, a normal preview raises a binding conflict.
Use `preview_source_manifest(project, rebind=True)` to inspect the transition.
The preview marks all previously accepted paths `root_rebound`; matching
filenames are not automatically associated with their old meaning. Unmatched
new paths receive the accepted default. Explicit `ResolveSourceEdit` records
can accompany a rebind when the user has deliberately resolved those identities.
The operation changes only the manifest binding; it does not change the saved
profile or import/move any source files.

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
resolve collisions first. A change to an existing automatic edge's rule or
detector identity is rejected until the edge is pinned or disconnected. Later
discovery will provide detector-specific previews rather than silently adopting
new behavior.

## Write safety, tracing and replay

A stable `.source_manifest.json.lock` sidecar uses the existing cross-process
advisory ownership protocol. It is created on explicit editing/initialization,
not on read, and remains on disk after releasing the lease. Do not remove a
sidecar that could be in use. A competing writer or a stale revision,
exact-content digest, root, or source selection raises `SourceManifestConflict`.
Create a fresh preview rather than overwriting another editor's work. A no-op
does not advance revision or rewrite the manifest. Atomic replacement preserves
the previous file on a failed write; it is not a cross-file transaction or a
power-loss durability guarantee.

If supplied with a caller-owned trace logger, a successful mutation emits
`source_organization.committed` with previous/current revision and SHA-256,
and the committed state under `source_organization`. No event is emitted for
a no-op. Trace failures after publication are reported by `result.trace_error`;
the returned snapshot is still committed and must not be retried as if it
had rolled back. Initial creation is part of the existing creation operation,
not a separate mutation. System-test validation explicitly rejects semantic
mutation events and edited manifests until command replay is implemented.

Organization is not authorization. A link may refer to a selected SVG or
other file with no reader; it does not make the contents searchable or widen
the authority of a raw source-reading tool. Rebinding and reconciliation
use the current scanner, not the stored graph, to establish live selection.
Locks coordinate cooperating KíLín writers; they do not prevent external
programs from bypassing them, nor guarantee race-free protection against
hostile filesystem or profile changes. See [Security](security.md).
