# Copyable KíLín plugin examples

These are ordinary draft sources, not bundled registrations. Copy the desired
folder and matching JSON to a separate draft area. Read every file before
trusted validation or installation. See the [authoring guide](../../docs/PLUGIN_AUTHORING.md),
[tool API](../../docs/PLUGIN_API.md), and [project-type schema](../../docs/PROJECT_TYPE_SCHEMA.md).

| Tool package | JSON definition | Demonstrates |
| --- | --- | --- |
| [repeat_question](tools/repeat_question/) | [repetition.json](project_types/repetition.json) | Minimal descriptor, settings parser, deterministic answer. |
| [source_note](tools/source_note/) | [source-notes.json](project_types/source-notes.json) | Public data contracts, optional metadata, declared resource, recorded choice, exact evidence and unique output. |
| [word_count](tools/word_count/) | [output-word-count.json](project_types/output-word-count.json) | Tutorial 180's bounded deterministic analysis of a Markdown output. |

All example tools use the public tool API v1 and declare their individual
version as `0.1.0`. Each example project type declares version `0.1.0` and
schema generation 1. The examples declare document and notes roles,
with the two generic relations and no discovery rules. Their tool-backed
intents do not declare ordinary-intent relation policies. No model calls or third-party dependencies beyond KíLín are needed
by the operations. Ordinary application startup and indexing can still
require configured models. The package folder name must be preserved, or
changed consistently with its descriptor ID and JSON references.

## Verify in an isolated store

From the repository or unpacked sdist, in an interpreter where KíLín is
installed, run `python examples/plugins/check_examples.py`. The checker uses
temporary directories and new child interpreters; it does not alter the real
user plugin store. It checks structure, trusted validation, managed
installation, source choices and exact evidence, workspace resources and
settings, safe output publication, update, deferred activation and removal.
It is not a sandbox or security audit.

## Install in the application

Open **Settings > Plugins** and select the tool folder, check structure,
review the source, then Validate and Install. Choose the matching JSON file
and install it. Quit every application or kernel using the same store and
restart; the new type is then available for creating a workspace. Use the
example request described in each package's README. Do not select or modify
files under the active store while a runtime holds a lease.
