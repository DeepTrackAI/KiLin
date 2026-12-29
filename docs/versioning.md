# Versioning policy

This document is the authoritative versioning policy for KíLín. It applies to
human contributors, maintainers, and AI coding agents. MUST and MUST NOT
identify requirements; SHOULD identifies a recommendation that requires a
reason for departing from it. The technical contracts remain defined in their
own reference documents. If implementation and policy disagree, report the
inconsistency rather than inventing a different versioning rule.

## Releases of KíLín

Every release has an annotated Git tag, `v<version>`, which is never changed.
Betas and release candidates are tagged on `develop`, stable releases on `main`.

| Release | Stage |
| --- | --- |
| `0.1.0b1`, `0.1.0b2`, `0.1.0b3`, `0.1.0b4` | Published betas |
| `0.1.0b5` | The present release |
| `0.1.0b6` and so on, if needed | Further betas |
| `0.1.0rc1` and so on | Release candidates |
| `0.1.0` | The first stable release |

[Development](development.md#public-prerelease-sequence) has the steps of a
release, [Installers](release.md) what belongs to macOS and Windows, and
[Upgrading](upgrading.md) what a user has to know.

## What has a version

Versions identify different objects and MUST evolve independently:

| Object | Scheme | Authority | Present value |
| --- | --- | --- | --- |
| KíLín application | Canonical PEP 440 release | `pyproject.toml`; runtime `kilin.__version__` | The present release |
| Individual tool | Semantic Versioning 2.0.0 | `Tool.version` | Each its own; `kilin --versions` lists them |
| Individual project type | Semantic Versioning 2.0.0 | JSON `version` | Each its own; `kilin --versions` lists them |
| Tool API | Positive integer | `kilin.tools.PLUGIN_API_VERSION` | `1` |
| Project-type schema | Positive integer | `kilin.project_type.PROJECT_TYPE_SCHEMA_VERSION` | `2` |
| Trace format | Positive integer | `TRACE_FORMAT_VERSION` in `kilin/_trace_project.py` | `1` |
| Other persistent formats | Format-specific | Owning module's declaration | Existing values |
| Individual project instance | Creation provenance, not a release number | Saved creation metadata | Actual creation identity |

An application release MUST NOT automatically increment any plugin version,
compatibility generation, or persistent-format version. A stable application
release MUST NOT automatically promote tools or project types to `1.0.0`.

## Application version

`pyproject.toml` is the only authoritative application release declaration.
Runtime consumers MUST use `kilin.__version__`, which resolves the executing
source checkout's version when available and the installed distribution
version otherwise. Traces, project creation metadata, replay receipts, CLI
output, and GUI responses MUST use that same value. Recording validation MUST
also compare recorded application versions against the inspecting runtime's
`kilin.__version__`, without rewriting historical values. Third-party
dependency versions can be read from their own installed distribution metadata.
Build and release tooling that runs before installation MAY read the
manifest directly; it MUST NOT introduce an independent application version.

KíLín uses the canonical PEP 440 subset `MAJOR.MINOR.PATCH`,
`MAJOR.MINOR.PATCHbN`, and `MAJOR.MINOR.PATCHrcN`. Components are nonnegative
ASCII decimal integers without leading zeroes; beta and release-candidate
numbers start at 1. The supported native build range is `1` through `999` for
the prerelease number. A development or local version, alpha, epoch, post
release, or noncanonical alias is not a supported public release form under
this policy. Examples: `0.1.0b2`, `0.1.0rc1`, `0.1.0`, and `0.1.1`.
`0.1.0-beta.2`, `v0.1.0`, `0.1`, and `0.1.0.dev1` are not canonical release
values for the manifest.

The `v` prefix belongs to the Git tag, not the application version. A release
advances the appropriate beta or RC number, or promotes an accepted candidate
to the stable version. Stable releases follow the application's documented
compatibility commitments. Published versions, tags, and artifacts MUST NOT
be reused for different contents.

## Tool and project-type implementation versions

Use strict [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html).
Every tool MUST supply `version` and `api_version` explicitly to `Tool`.
Every project-type JSON MUST contain both `version` and `schema_version`.
Missing, null, malformed, or unsupported declarations MUST fail validation;
there are no implicit defaults. The version string is not normalized.
The implementation version describes the plugin, not the host or its schema.

Examples of valid plugin versions are `0.1.0`, `1.2.3`, `0.1.0-beta.2`,
and `1.2.3+build.5`. The core has exactly three numeric components with no
leading zeroes. Prerelease identifiers follow SemVer rules, including no
leading zeroes in numeric prerelease identifiers. Build identifiers follow
SemVer rules and do not affect precedence. `1.2`, `01.2.3`, `1.2.3-01`,
`0.1.0b2`, `dev`, an empty string, whitespace, and non-string values are
invalid. Tools and project types use the same validator.

For example, a tool descriptor declares the independent values
`version="0.1.0"` and `api_version=1`. A project-type definition declares
`"version": "0.1.0"` and `"schema_version": 2` in its JSON object.
These examples show only the version fields, not complete definitions.
See the [tool API](PLUGIN_API.md) and [project-type schema](PROJECT_TYPE_SCHEMA.md)
for complete authoring contracts.

### Version increment rules

Determine increments relative to the last published implementation of the
component, not every commit or development PR. Before the first publication,
multiple development changes can be consolidated into the initial release.

| Change | Before plugin 1.0.0 | From plugin 1.0.0 |
| --- | --- | --- |
| Compatible bug correction | `0.1.0` → `0.1.1` | `1.2.3` → `1.2.4` |
| Compatible functionality | `0.1.0` → `0.2.0` | `1.2.3` → `1.3.0` |
| Incompatible behavior or settings contract | `0.1.0` → `0.2.0` | `1.2.3` → `2.0.0` |
| Promotion to independently validated maturity | `0.x.y` → `1.0.0` | Not applicable |

When increasing a major or minor component, reset the subordinate components
according to SemVer. Each plugin reaches `1.0.0` independently when its
behavior and public contract are considered mature and validated by users.
A release of KíLín `0.1.0` does not itself establish that maturity.

KíLín does not require dependency resolution, version-range selection, or
simultaneous installation of multiple versions of a plugin. A declared
version does not replace validation of the current host contract.

### Ownership of changes

| Change | Version affected |
| --- | --- |
| Shared retrieval, model interface, memory, GUI, or plugin management | Application |
| Tool-specific algorithm, prompt, settings, or behavioral contract | Individual tool |
| Project-type prompt, intents, retrieval, or defaults | Individual project type |
| User modification of a project instance | None of the distributed releases |
| Incompatible host tool API or project-type schema | Corresponding contract generation and affected implementations as appropriate |

Changes in bundled plugins are included in a subsequent application release.
Changes to shared host services MUST NOT automatically propagate version
increments to all dependent plugins. Formatting, comments, docstrings,
documentation, and tests alone do not require a plugin implementation-version
increment when its behavior and public contract remain unchanged. A change
that does affect behavior must be assessed even if implemented in a resource
rather than a Python file. Contributors MUST explain the versioning impact
of substantive changes, including why any relevant version is unchanged.

## Compatibility generations

The tool API, project-type schema, and trace format have independent positive
integer generations. Each has exactly one authoritative declaration in its
owning module. Host writers, validators, and consumers MUST use that
contract's authority, not a copied literal. A plugin's declared API or
schema generation, however, is the generation it actually implements, not a
reference to a moving host constant. Otherwise, old code could claim
compatibility with a new incompatible host without being changed or tested.

Missing declarations and unsupported generations MUST fail clearly. Integer
validation MUST reject booleans, floats, strings, and other non-integers;
`True` and `1.0` must not be accepted simply because they compare equal to
`1`. The current runtime supports one generation of each contract. There
is no requirement to implement compatibility adapters for older generations.

The tool API has generation 1 and the project-type schema generation 2; both
are published. An incompatible change to either MUST increment its generation,
also before the first stable release. A published API or schema generation
MUST NOT be reset or reused for a different incompatible contract to obtain a
particular stable-release number. The trace format has generation 1, whose
contract is finalized at KíLín 0.1.0; incompatible changes after that
release MUST increment its generation. Pre-stable trace representations
need not be compatible with the final generation 1 contract.

| Change | Contract generation |
| --- | --- |
| Tool-specific correction, feature, or settings change | Tool API unchanged |
| Compatible extension to the public tool interface | Tool API unchanged |
| Incompatible public descriptor, callback, or execution-context contract | Tool API incremented |
| Project-type prompts, defaults, or intents | Schema unchanged |
| Compatible extension to the JSON schema | Schema unchanged |
| Incompatible required JSON structure or interpretation | Schema incremented |
| Change to generated trace content within the same contract | Trace format unchanged |
| Incompatible event structure, field meaning, or provenance representation | Trace format incremented |

Compatible extensions MUST actually be understood safely by existing
consumers of the generation; a field is not automatically compatible merely
because it is optional. See the [trace recording reference](trace_recording.md)
for the trace contract. Validate changes against readers as well as writers.

## Persistent formats

Other persisted structures, including operation recordings, manifests,
indexes, replay receipts, comparison reports, and source-card data, retain
independent format versions or descriptive format identifiers owned by their
respective modules. Retain their existing generations; do not reset them
with the application release. A change in data content or a correction
within the existing format does not require a format increment. An
incompatible structure or field interpretation requires an increment.
Compatible optional additions may retain the existing generation only if
readers can safely handle them. Use strict version validation and reject
unsupported formats with clear diagnostics without silently overwriting
user data. An unnumbered format should be reported as such, not assigned an
invented generation. Do not introduce a general migration framework without
an actual compatibility requirement.

The trace declaration is exposed as `kilin.TRACE_FORMAT_VERSION` (the
same value is exported by `kilin.trace_logging`). Existing numbered format
owners are listed below; these names are also the sources for version
inventory consumers. The integers are independent contracts, not aliases
for the trace format or the application version.

| Format | Owning declaration |
| --- | --- |
| Trace and shared sequence counter | `kilin._trace_project.TRACE_FORMAT_VERSION` |
| Operation recording | `kilin._trace_project.OPERATION_RECORDING_VERSION` |
| Repository manifest | `kilin.repository._MANIFEST_VERSION` |
| Managed source manifest | `kilin.workspace.SOURCE_MANIFEST_VERSION` |
| [Semantic source organization](source_manifest.md) | `kilin.SOURCE_ORGANIZATION_FORMAT` (`kilin-source-manifest-v2`) |
| Pending plugin operation | `kilin.plugins._management.PENDING_OPERATION_FORMAT_VERSION` |
| Comparison report | `kilin.system_testing.comparison.COMPARISON_FORMAT_VERSION` |
| Reference receipt | `kilin.system_testing.reference.REFERENCE_RECEIPT_FORMAT_VERSION` |
| Replay receipt | `kilin.system_testing.replay_management.REPLAY_RECEIPT_FORMAT_VERSION` |
| Generation sweep | `kilin.system_testing.sweep._FORMAT` |

Other files have a name instead of a number, for example `project_behavior.json`
and the three files of the conversation memory: the ratings, the remembered
entries and the index. `kilin --versions` lists every format.

Readers of a conversation document reject an explicitly declared trace
version that is not a supported integer. A state-only conversation can
exist without a trace header before tracing begins; this is not a claim of
compatibility with an unsupported trace generation. System-test inspection
reports unsupported traces without decoding their events.

The persisted project profile and standalone conversation resume state are
unnumbered. Required fields are enforced directly; a missing
field is not a request for an older-version default.
Conversation state embedded in a trace follows the same strict validation
while the pre-stable trace contract remains generation 1 under the policy
above. The schema and legitimate lifecycle states are documented in
[conversation-file ownership](conversation_ownership.md#current-persisted-schema).

## Project creation provenance

A new project records immutable origin metadata in `profile.ini` when it is
published, using the actual captured runtime and
project-type identity. The five fields are:

```ini
[metadata]
created_with_kilin = 0.1.0b4
created_with_project_type = literature
created_with_project_type_version = 0.4.0
created_with_project_type_schema_version = 2
created_with_project_type_sha256 = <captured SHA-256 digest>
```

These illustrative values MUST NOT be hard-coded into creation code. Renaming,
relocation, settings changes, or application and plugin upgrades MUST NOT
modify creation provenance. Every persisted project MUST contain all five
fields, including projects created through the core Python API. Profiles
without creation metadata are invalid and MUST NOT be assigned invented
historical values. Creation provenance is descriptive,
not a compatibility gate or an instruction to pin the active project type.
The instance evolves through its own user configuration, sources, outputs,
and conversation history. No independently incremented project-instance
version or last-opened application version is required. Execution provenance
records the actual identities used at each execution independently of origin.

Python exposes the saved record as `QAProject.creation_provenance`, a frozen
`kilin.ProjectCreationProvenance` object separate from `ProjectProfile`.
The property is required and is never `None` on a valid project. Absent,
incomplete, or malformed metadata is reported as an invalid profile without
rewriting it. Read-only inspection with `require_registered_type=False`
uses the same schema without activating the current project-type catalog. The application version is validated against
the canonical stable, beta, and release-candidate syntax during both creation
and reopening. Historical, well-formed versions are read without checking
them against the current runtime, catalog, or supported generations. Native
build limits are not imposed on historical provenance.

## Content fingerprints and execution provenance

A version declares the intended implementation release; a SHA-256 digest
identifies captured contents. Preserve both. A tool fingerprint includes the
package files under the existing digest contract, including packaged
changelogs; documentation-only edits can therefore change fingerprints
without changing the declared implementation version. A project-type digest
identifies the JSON definition, not its adjacent changelog. Distribution
packaging MUST preserve the resources covered by tool fingerprints.

Record actual host, plugin implementation, compatibility-generation, and
content identities in traces and replay provenance where applicable. Never
substitute current catalog information for historical observations. Report
missing, invalid, or unsupported provenance explicitly; do not invent a
version or relax identity comparisons to obtain matching results. Pending
plugin replacement metadata is bound to the validated staged digest. Do not
execute staged Python merely to display a version number.

## Changelogs

Create the following independent changelogs:

- [Application changelog](../CHANGELOG.md).
- Each bundled tool's `kilin/tools/<tool>/CHANGELOG.md`.
- Each bundled project type's `kilin/project_types/<type-id>.CHANGELOG.md`,
  next to its JSON definition.
- [Tool API changelog](PLUGIN_API_CHANGELOG.md).
- [Project-type schema changelog](PROJECT_TYPE_SCHEMA_CHANGELOG.md).
- [Trace-format changelog](TRACE_FORMAT_CHANGELOG.md).

Before and through the release of KíLín `0.1.0`, these files contain only a
heading and a statement of their scope and activation policy. There is no
requirement to reconstruct beta or release-candidate history, including for
plugins. **Changelog maintenance becomes mandatory after the first stable
application release.** Individual plugin versions still evolve independently
and need not be `1.0.0` when that maintenance starts.

After activation, record substantive changes under an `Unreleased` heading
in the affected component's changelog. On publication, group entries under
the actual version or generation and release date, retaining existing
history. Note compatible additions, fixes, changed behavior, removals,
breaking changes, and applicable migration instructions. Contract changelogs
also record compatible extensions that retain the same generation, with the
application release in which they appear. The application changelog summarizes
significant bundled-plugin changes and links to component changelogs without
duplicating all details. Independent external plugin authors maintain their
own version history. Routine formatting or test maintenance without a
contract or behavioral change need not be recorded individually.

## Compatibility policy

Before KíLín `0.1.0`, backward compatibility is not required, including with
`0.1.0b1`. Do not add legacy fallbacks, implicit plugin versions, or migration
machinery solely to preserve earlier prerelease behavior. This does not
permit misrepresenting history, destructive handling of incompatible user
data, or reusing a published version for a different contract. After the
stable release, assess compatibility explicitly for each affected interface
and persistent format and provide migration guidance or implementation when
required by its commitments. Independent plugin maturity remains governed
by its own SemVer contract.

## Version reporting

The public `kilin.version_info()` interface, `kilin --versions` (including
`--versions --json`), and the desktop Settings > Versions panel must consume
one structured, JSON-compatible, deterministic inventory. Include the actual
application version, supported API/schema/trace generations, individual
bundled and user plugin versions and origins, available/unavailable status,
active and pending changes, other authoritative persistent-format identifiers,
and diagnostics. Unknown values remain unknown. Report active and pending
versions separately. A queued installation or replacement retains its
validated implementation version, applicable API/schema generation, and
content digest in the durable pending-operation record. A removal has no
replacement identity. Pending metadata describes the validated candidate,
not an active registration; reading it does not execute candidate code.
The lightweight `kilin --version` displays only the
application version without discovering plugins. Inventory collection may
use the normal trusted runtime catalog initialization and lifecycle; it MUST
NOT initialize models, run tools, or execute staged replacement code merely
for reporting. The structured inventory has top-level `application`, `contracts`,
`persistent_formats`, `tools`, `project_types`, `installed`, `pending`,
`directory`, and `errors` fields. Each catalog record retains the declared
version, compatibility generation, origin, availability, fingerprint, and
diagnostic fields. Installed entries alone are not proof of a validated
implementation. Collection initializes the runtime catalogs before reading
installed and pending state, so completed startup activation is reflected
in the latter inventories. Each inventory failure is reported independently.
Descriptive format identifiers remain strings, including unnumbered markers.

Use `kilin --version` for the application alone, `kilin --versions` for a
human-readable report, or `kilin --versions --json` for the complete structured
inventory. JSON output is intended for automation. Non-ASCII characters are
escaped in the JSON text so restrictive output encodings do not lose data;
JSON decoding restores the original values. Trusted plugin discovery messages
printed through Python's standard output are redirected to standard error by
the CLI. In Python, `kilin.version_info()` returns an independent
snapshot suitable for JSON serialization. Reports can contain local paths and
plugin diagnostics, so inspect them before sharing outside the local system.

The GUI uses the same runtime data for the application banner,
plugin panel, and project creation provenance. It does not maintain version
strings independently in frontend assets.
The desktop Versions section is application-wide and available before a
project is opened. It presents the core inventory in collapsible groups and
can copy the complete snapshot as JSON, including separate active-project
creation provenance (`None` only when no project is open). The bridge
obtains the banner value from `kilin.__version__`; report requests are correlated by request ID and
project, and stale replies are discarded. The Plugins panel consumes the
same plugin-record inventory rather than a separately collected catalog.

## Release checklist

Use the [development procedure](development.md#public-prerelease-sequence)
and the page on the [installers](release.md) for technical build and publication
steps. For every application release, the release maintainer MUST:

1. Establish the exact intended release baseline and compare it with the
   last published versions. Assess tool and project-type implementation
   versions, API/schema/trace generations, and persistent-format changes.
   Change only the declarations whose contracts or implementations warrant
   an increment. Check that all required plugin declarations are explicit.
2. Set the canonical application version in `pyproject.toml`, bring the list of
   [releases](#releases-of-kílín) up to date, and synchronize
   the root package entry in `uv.lock` without unrelated dependency changes.
   Update the release version in `CITATION.cff`; set the actual release date
   when it is known. Maintain consistency assertions against the authoritative
   manifest instead of duplicating the current version in tests.
3. Update current-release information in `README.md`, including badges,
   installation commands, GitHub release URLs, and versioned native assets.
   Regenerate `README.pypi.md` with `python -m setup.generate_pypi_readme`
   and verify with `python -m setup.generate_pypi_readme --check`; do not
   edit the generated file manually. Bring [Upgrading](upgrading.md) up to
   date: what is different since the last release, tried with a project that
   the last release has made, and the known problems. Update the release procedure and
   applicable active-release examples. Keep historical examples accurate.
4. After changelog activation, finalize the relevant independent changelog
   entries. Before activation, retain the introductory files without release
   entries. Include packaged changelogs in resource and distribution checks.
5. Validate the exact commit: focused and full Python tests, the independent
   test runner, documentation/style/public API checks, installed-wheel
   resource and version tests, system-test provenance, and native builds.
   Check application, CLI and GUI version reports. Build and inspect the
   wheel and sdist; verify their metadata and tag-pinned PyPI description.
   Test native upgrade ordering across beta, RC, and stable versions.
6. Use the matching immutable tag `v<version>` on the validated commit and
   the corresponding GitHub Release stage. Verify native asset names,
   checksums, and both platform checks. Publish only reviewed, matching
   artifacts to PyPI following the release procedure; never reuse a released
   version or move a published tag. Publication requires explicit approval.

## Contributor and AI review checklist

For each substantive PR, contributors and coding agents MUST identify the
actual baseline and affected versioned components, compare against the last
published implementations, assess compatibility and version increments,
update relevant declarations and documentation, and explain why other
versions remain unchanged. Update the relevant changelogs after activation.
Do not add defaults to hide missing declarations or alter user provenance
to match the current release. Preserve existing test coverage, adding cases
for valid versions, missing declarations, malformed types and syntax,
unsupported generations, and safe failure. Check package resources and
runtime provenance where affected. Verify that the PR's scope is atomic and
its changes apply to its actual baseline. Report incomplete verification,
intentional prerelease incompatibilities, and deferred work explicitly.

## Related

[Development](development.md), [Tool API](PLUGIN_API.md),
[Project-type schema](PROJECT_TYPE_SCHEMA.md),
[Plugin authoring](PLUGIN_AUTHORING.md), [Trace recording](trace_recording.md),
[Project workspaces](project_workspaces.md), [Installers](release.md),
[System testing](system_testing.md).
