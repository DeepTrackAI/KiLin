# Authoring your own KíLín plugins

For everybody who wants a project type or a tool of their own: the way from a
first draft to the installed plugin. The [versioning policy](versioning.md) tells
when the version of a plugin is raised.

## Choose the smallest extension

A project type is declarative: use JSON alone to configure source types,
answering instructions, intents, history, retrieval and existing tools. Add
Python only for an operation that needs explicit behavior, such as a
measurement, validated structured output or a deterministic analysis. A
Python tool plugin and its project-type JSON are independent artifacts; the
JSON selects the tool by ID and supplies settings. They use the same contracts
as bundled components. User plugins do not require changes to KíLín itself.

The [Python API v1](PLUGIN_API.md) and [project-type schema v2](PROJECT_TYPE_SCHEMA.md)
are the authoring contracts. The [example pack](../examples/plugins/README.md)
contains complete source packages and matching JSON. It is included in the
source distribution, not installed as executable tools in the wheel.

When defining source organization, use the declared vocabulary and closed
set of detector names from the
[project-type schema](PROJECT_TYPE_SCHEMA.md#source-organization-declarations).
Do not name a Python function as a discovery detector. Keep ordinary-intent
role and relation policies separate from tool-owned settings; ordinary answering
applies them when resolving the active view, and deterministic discovery
operates under the accepted manifest. The [source-view contracts](PLUGIN_API.md#source-view-services)
resolve accepted roles and relationships for host-provided snapshots.
Specify distinct target and candidate roles, supporting evidence and lookup
relations, and explicit scope; bibliographies are not publications. Use
custom role and relation IDs only when declared in the accepted vocabulary.
Test two parents sharing a dependency and a restricted empty scope. Do not
make a relation or a role grant filesystem access. Bounded `retrieve()`
validates and enforces explicit scopes and views; grouped documentary views
require source-first retrieval. Count anchors for logical quotas and unique
physical passages for hard budgets. Inspect `result.groups` and anchor
coverage rather than counting physical `result.sources` as papers. Obtain
view-bound ranking, chunks, retrieval and verified physical reads through
`require_source_services`. Raw-file views do not permit passage ranking or
retrieval. Fail explicitly when a required service is unavailable, rather
than falling back to unrestricted ranking or raw reads. See [Scoped source
services](#scoped-source-services).

## A repeatable development loop

1. Specify the task, accepted inputs, expected answer/evidence and output
   files, settings and bounds, how to handle absence of data, and whether a
   user choice or local model call is necessary. Write deterministic examples
   of success, failure and cancellation before implementing.
2. Choose a unique stable ID. Keep a draft directory outside the user plugin
   store. Write `__init__.py` exposing `PLUGIN = Tool(...)`, with an explicit
   SemVer 2.0.0 implementation version (initially `0.1.0`) and literal
   `api_version=1`. Both are required. Keep package-local imports
   relative. A minimal tool needs no metadata files; more advanced tools can
   declare their own settings metadata, defaults and workspace resources.
3. Use only supported `kilin.tools` imports and the supplied request/context
   services. Reject unknown or invalid settings; use JSON-compatible dataclass
   values. Keep model work bounded, verify evidence and output before
   returning, use recorded interaction helpers, and let cancellation
   propagate. Do not depend on other plugins or private host modules.
4. Review the complete draft as executable code before running any validation
   that imports Python. Check import-time side effects, dependency imports,
   file paths, subprocesses, network operations and possible data disclosure.
   Use structural validation first; it does not import candidate Python.
5. Run isolated trusted validation, then deterministic execution tests with
   synthetic inputs. Exercise invalid settings and missing sources/services,
   multiple selections, cancellation, repeat runs, and safe output naming.
   Validation alone does not run the tool or demonstrate its correctness.
6. Declare the project type's independent SemVer `version` and integer
   `schema_version` explicitly, then validate the matching JSON structurally.
   Install or update both artifacts
   with the core API or the desktop Plugins panel, then close every process
   using that store. Restart and check catalog diagnostics and tool binding.
   Use a disposable workspace before testing on valuable data.
7. Assess the individual version against the last published implementation
   using the [versioning policy](versioning.md). Increment it when behavior
   or the contract warrants a new release; source digests can also change
   when the declared version remains unchanged.
   Review updates for compatibility with saved workspace settings. Never edit
   an installed package while a runtime is active.

## Developing with a frontier LLM

A frontier LLM can draft a plugin without having access to the whole KíLín
repository or to the user's data. Provide these three reference documents,
only the relevant example files, and a small fictional input/output example.
Do not upload real workspaces, papers, credentials, trace contents or
confidential research unless you have separately decided that the provider
may receive them. Neither authoring nor installing a plugin requires a
frontier-model service, API key, or network access from KíLín.

A useful starting prompt (replace the placeholders):

```text
Implement a KíLín user plugin for [task] using the supplied Python tool API
v1, project-type JSON schema v2, and examples. Do not modify the host package.
Return a folder named [tool_id] with __init__.py exposing PLUGIN, any local
modules/resources, and a separate [type-id].json. Use only public kilin.tools
imports and the standard library unless I approve another dependency.

Inputs: [selected sources, user request, settings].
Outputs: [answer, exact evidence, machine-readable summary, optional file].
Bounds: [maximum work, input size, token or output limits].
Failure and cancellation behavior: [what must be preserved, what to report].

Use a JSON-compatible settings dataclass and explicit validators. Declare
api_version=1 and version="0.1.0" (strict SemVer). The project-type JSON
must also declare version="0.1.0" and schema_version=2. No network access,
package installation, subprocesses or filesystem writes at import time. Do not
introduce private host imports or dependencies on other plugins. Use safe
workspace resource and output helpers. Do not invent evidence.

Provide a minimal model-free test using controlled services and cases for
invalid settings, missing inputs, cancellation and repeated execution.
Explain all file access and any optional services. If the required capability
is absent from the documented API, explain the limitation instead of
inventing an interface. Wait for my review before execution or installation.
```

Check the model's output against the actual API, not just against plausible
names. Return validation diagnostics and the failing synthetic test to the
model for a narrowly scoped correction. Re-review changed bytes. A successful
trusted check is not a security review or proof of correctness. A plugin
executes with the user's permissions; only install code you trust.

## Safe isolated trial

Run the following command from a checkout or unpacked source distribution
with KíLín installed in the active interpreter:

```bash
python examples/plugins/check_examples.py
```

The example runner uses its own temporary user store, stages source packages,
starts a fresh child to activate them, runs model-free tests and removes the
temporary directory only after all children exit. It leaves the user's actual
plugin store and workspaces unchanged. The same runner is used for the
installed-wheel acceptance check. Its source is a template for plugin tests;
use explicit synthetic model services and small, nonconfidential sources.

To validate a draft yourself without executing candidate Python:

```python
from pathlib import Path
from kilin import plugins

candidate = Path("drafts/source_note")
info = plugins.validate_tool(candidate)
print(info.error, info.sha256, info.runtime_checked)
```

After reviewing the candidate, use `plugins.validate_tool(candidate,
trusted=True)`. Check `info.available`, `info.error` and `info.warnings`.
The validation subprocess has a timeout and disposable plugin store, but it
is not a security sandbox. It does not execute the runner. For a JSON file,
use `plugins.validate_project_type(path, bind_tools=False)` first; the default
full check binds against the *current* installed catalog. A candidate tool
that is only staged is not yet available to the current process. The
catalog, including its selected plugin root, is fixed for that process; do
not try to refresh it by reloading Python modules.

## Installation and maintenance

The way of a tool from your folder into KíLín, with the functions of
`kilin.plugins`:

```text
drafts/my_tool/               your folder, outside the plugin store
   │
   │  validate_tool(path)                 reads the files, runs nothing
   │  validate_tool(path, trusted=True)   imports it in a separate process
   │
   ▼  install_tool(path, trusted=True)    copies it, and checks the copy
a pending change              KíLín still runs with the plugins it had;
   │                          pending_changes(), cancel_pending_change()
   │
   ▼  close every program and notebook that uses KíLín, then start it
an installed tool             list_tools(); a project type can now use it
   │
   ▼  update_tool(path, trusted=True), uninstall_tool("my_tool")
a pending change              and so on
```

If a change cannot be made at the start, the plugin that was there stays, and
`pending_changes()` tells the reason. A project type is one JSON file and takes
the same way, without `trusted`: `install_project_type(path)`.

The desktop **Settings > Plugins** section is application-level. Choose the
folder containing `__init__.py` (not its parent) or the individual JSON file.
Use Check structure, then Validate after review. Install queues a new entry;
Update on an existing user entry chooses a replacement with the same ID;
Remove queues removal even when a plugin is broken. Distribution entries
are read-only. Pending changes can be canceled before activation. Close all
applications, Python processes and notebook kernels using that directory,
then start again. Engine recovery or closing one workspace is not enough.

The functions above do the same without the app. Their paths and records are
described in the [plugin API](PLUGIN_API.md). The queued replacement identity
is distinct from the active plugin's identity until activation. Dependencies
must already be available in the active interpreter. The manager does not
install wheels, PyPI packages or ZIP archives or resolve dependencies. Keep
drafts and tests under version control separately from the active plugin store.
Do not edit its private management journal.

New type IDs appear in project selection only when available. Existing
workspaces whose type or required tool is absent remain on disk and visible
with a diagnostic. Restore the required compatible plugin and restart;
never rewrite a saved profile to bypass the missing requirement. Removing a
plugin does not remove its existing workspace outputs or copied resources.
Historical traces and comparisons remain readable; a fresh replay checks
current availability and reports known plugin identity changes.

## Scoped source services

A tool that selects documents or supporting evidence should declare its
source policies in validated settings and use `require_source_services`
from `kilin.tools`. The optional `Tool.source_policies` callback returns a
pure tuple of policies, checked against the enclosing type and accepted
project vocabulary. Do not interpret relationship graphs independently.
Use a document view for eligible publication anchors, separate lookup views
for physical queries, and restricted views when the user selects a target.
Use only the bound chunks, rank, card, retrieval and verified-byte services.
Call `validate()` before writing derived outputs. Test empty restrictions,
missing services, stale views and separate evidence/lookup membership.
The runnable `examples/plugins/tools/source_note` example uses an explicit
lookup view and then a restricted view of the chosen original excerpt.
See [source-view services](PLUGIN_API.md#source-view-services).

## Give the same answer again

Every question has a [seed](model_management.md#seeds-of-projects-and-turns)
that is saved with its answer. The same question, sources, settings and seed
must give the same model calls, answer and files. Users repeat an answer this
way, and [system tests](system_testing.md) compare versions of KíLín with it.

- **Model calls:** use those of the context (`ask_model`, `write`,
  `ask_check`, `ask_judge`, `ask_router`). KíLín sets their seeds. A model that a
  tool loads itself would be sampled without one.
- **Random choices:** draw them only from `context.rng`, such as
  `context.rng.choice(items)`. The functions of the module `random`, a
  generator of your own, and random identifiers differ each time.
- **Libraries that take a seed:** draw one for each,
  `seed=context.rng.getrandbits(32)`.
- **Order:** sort what comes from a set, and what comes from a folder. The
  order of a set of strings changes with every start of Python.
- **Time:** do not let the clock, a date or a time limit change the answer.
  Measuring how long something takes is fine.
- **Parallel work:** collect results in a fixed order, not in the order in
  which they finish, and make model calls one after the other.

Say in the README what cannot be repeated, such as the answers of an online
service. `reference_check` is the only tool that ships with KíLín for which
this holds, and only if the user allows an online lookup.

To test it, run the tool twice with stand-ins for the services, each time with
`rng=random.Random(7)`, in two processes with different values of
`PYTHONHASHSEED`. KíLín does this with
[its own tools](../tests/kilin/tools/test__repeatability.py).

## Acceptance checklist

- Stable ID, explicit version and API/schema generation; no private imports,
  unreviewed dependencies, or import-time model/workspace operations.
- JSON round-trip settings, invalid and boundary inputs, defaults and
  workspace override precedence tested.
- Bounded work; exact source evidence and honest coverage; no unrelated file
  access, source modifications or output overwrites.
- Optional callbacks handled, recorded interactions, incomplete generation
  and cancellation handled according to the host contract.
- The same question gives the [same answer again](#give-the-same-answer-again)
  with the same seed; the README names what cannot be repeated.
- Structural and trusted checks succeed; real deterministic execution tests
  succeed; installation, update and removal verified in an isolated store.
- README documents every setting, expected inputs, output and limitations.
  Review the complete package before each trusted execution.

## Project-owned templates

Declare packaged templates with `kilin.tools.template_resource(source, name)`
and resolve the project's directory with `kilin.tools.templates_folder(root,
name)`. The namespace is `templates/<registered_tool_name>/`; the core
checks declarations and copies only missing resources during creation or
explicit repair. Existing project files are not rewritten on plugin upgrade.
See the [tool API](PLUGIN_API.md).

## Related

[Python tool API](PLUGIN_API.md), [Project-type JSON schema](PROJECT_TYPE_SCHEMA.md),
[Security](security.md).

In a source checkout, [Tutorial 170](../tutorials/170_project_types.ipynb)
introduces project types and [Tutorial 190](../tutorials/190_create_custom_tool.ipynb)
introduces the tool contract. The guided LLM-assisted exercises in
[Tutorial 210](../tutorials/210_develop_project_types_with_llm.ipynb) and
[Tutorial 220](../tutorials/220_develop_tools_with_llm.ipynb) cover requirements,
drafting, review, correction, and model-free checks in a disposable store.
Installation in the regular user store remains an explicit manual step.
