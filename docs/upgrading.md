# Upgrading, and known problems

For everybody who already uses KíLín: what to do before a new version, what is
different afterwards, and what does not work yet.
[Installation](../README.md#installation) tells how to get the new version.

## Before you upgrade

1. Close KíLín, and every notebook that uses it.
2. Copy your whole projects folder. KíLín setup, at the top of Settings, shows
   where it is.
3. Copy the [folder of your plugins](PLUGIN_API.md#user-storage-discovery-and-validation),
   if you have installed any.

**Keep the copies until you have opened your projects in the new version, seen
your chats and got an answer.** Before the first stable version, KíLín does not
promise that an older version can read what a newer one has saved.

## Upgrading from beta 3

Nothing has to be changed by hand. Settings, project types and tools of your own
stay valid: the generation of the
[project-type schema](PROJECT_TYPE_SCHEMA.md) is still 2, and that of the
[tool API](PLUGIN_API.md) still 1.

**There is no way back without your copy.** Beta 3 refuses every chat that was
begun or continued in 0.1.0b4, and does not open a project that has no other
chats.

### The first time you open a project

KíLín reads your files again, because it reads many of them better now: tables
and signs in PDFs, footnotes in Word files, tables of web pages, headings and
functions in code. Then it renews the index:

| Project type | Passages that are embedded again |
| --- | --- |
| Literature, Reviewing | Those of PDFs, and those that have changed |
| Code, Writing, both Brainstorming types | All |

This happens once, without a download. In a large project it can take as long as
when the project was made, so begin with a small one.

### What is different

- **Remember this** has taken the place of "Save to memory" below a message.
  KíLín then follows the message in every later answer. It does the same if you
  write "From now on, …". See
  [What KíLín remembers](../kilin/gui/README.md#what-kílín-remembers). The
  entries are in a new file of the project, `memory/remembered.json`. Messages
  that you saved in beta 3 stay selected for the conversation memory; to select
  others, use Like.
- **Every project has a random seed,** so that the same question can give the
  same answer again. A project from beta 3 gets one with its next question in
  the app. See [The project's seed](project_workspaces.md#the-projects-seed).
- **The reference check** lists a verdict "supported" as unrated and to check if
  its quote was not found, was too short, or was not given. Before, it was a
  suggestion with a rating. Look at everything that reads these results.
- **Linked folders inside a project are refused on Windows too:** a junction is
  treated like a symbolic link. Put the real folder in its place, or choose a
  projects folder on the other drive. See
  [Links instead of folders](project_workspaces.md#links-instead-of-folders).
- **On Linux and macOS,** files with a backslash in their name, or with a name
  that begins like a drive (`c:notes.md`), are skipped and listed with the
  reason. Before, one of them stopped the whole scan.

### Python code

These public names are gone:

| Gone | Use instead |
| --- | --- |
| `LLM.sampling_defaults` | `LLM.descriptor.native_recommendations`, or `kilin.inspect_llm_settings()` for all values with their origin |
| `kilin.detect_repository_changes()` | `scan_repository()`, `build_repository_manifest()` and `compare_repository_manifests()` |
| `TraceLogger.readable_path` | `TraceLogger.output_path`, the same file |
| `ProjectType.label` | `ProjectType.display_name` |
| `kilin.SourceRoot` | Nothing: the sources of a project are always in `sources/` |
| `kilin.DOCUMENT_REASON_CHOICES` | The single constants, such as `kilin.DOCUMENT_REASON_SEARCH` |

A chat that is asked from Python now belongs to the project like one of the app,
from its first saved answer on; see
[When a conversation is registered](conversation_ownership.md#when-a-conversation-is-registered).

## Upgrading from beta 2

Do the steps below first, then read what holds for beta 3.

1. **Project types of your own:** compare them with
   [generation 2 of the schema](PROJECT_TYPE_SCHEMA.md) before you change the
   generation that they declare. `conversation_memory.max_hits` counts turns
   now, with up to two messages each. Lower it if the memory should stay as
   large as before.
2. **Settings of `batch_classify`:** remove the key `candidates: mentions` from
   your project types and from the profiles of your projects. Looking for
   mentions is the only way now.
3. **Leave the records of earlier versions as they are:** the `[metadata]` of a
   project and its traces.

KíLín names a project type that it cannot use, and changes nothing in it. The
Python tool API is still generation 1.

## Known problems in 0.1.0b4

- **Questions with "it" that name no file** are often refused with "No
  unambiguous earlier document was found. Please name the document(s) to use.":
  "How long does it take to …?", or "What are its limitations?" after a question
  that named no file. In Literature and Writing projects this can be the first
  question of a chat. Name the file, or ask without "it".
- **Some questions about the content of documents** get a list of places or files
  instead of an answer.
- **"Draft a paragraph from facts.md"** in a Writing project can be written
  without reading the file. Check its numbers.
- **Lists of mentions** leave words out in many PDFs, and can say "0 mentions"
  although the word is there: words with "fi", "fl" or "ff" ("significant",
  "fluorescence"), and words with an apostrophe ("Alzheimer's disease").
- **A report about a plan or a very short text** can state results that the file
  does not have.
- **The writing check** can call an acronym undefined although the file defines
  it.
- **The reference check** does not read every form of a list of references, and
  can report a paper of the project as missing.
- **A single chat of several hundred questions** can stop the other chats of its
  project, if the project uses the conversation memory. Begin a new chat in time.
- **Search depth** has an effect [in Code projects only](configuration.md#search-depth).

## Related

[Installation](../README.md#installation),
[Project workspaces](project_workspaces.md),
[Versioning](versioning.md), [Native installers and releases](release.md).
