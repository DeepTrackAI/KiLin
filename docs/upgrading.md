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

## Upgrading from beta 4

Nothing has to be changed by hand. Settings, project types and tools of your own
stay valid, and your chats open as before.

### What is read again

KíLín reads your PDFs again, because it reads them better now: letters that a font
joins, such as the "fi" in "significant"; text that is printed sideways; and what
a publisher prints around a paper. Then it embeds their passages again, in projects
of every type. This happens once, when you open a project, and without a download.

### What is different

- **Questions get answers instead of lists.** Before KíLín lists places, files or
  sentences, a model looks once more whether you have asked for a list. See
  [A second opinion on reports](answering_pipeline.md#a-second-opinion-on-reports).
- **Follow-up questions** such as "What are its limitations?" are no longer refused
  if no question before has named a file. The document that the last answer cites
  comes first.
- **If you only tell KíLín something,** it takes note of it: "Noted: “The roof was
  painted last week.”" If a file says something else, this follows in one sentence.
  Only "From now on, …" or **Remember this** makes KíLín follow it in later
  answers. See [What the user only tells](answering_pipeline.md#what-the-user-only-tells).
- **A file that you ask for is read,** also when KíLín writes a text for you: "Draft
  a paragraph from facts.md". If it is not clear whether you need the file, KíLín
  asks: "Should I read play.md for this?". See
  [A file that the message asks for](answering_pipeline.md#a-file-that-the-message-asks-for).
- **In Literature projects, a document can be named by its kind.** "Does the letter
  agree with smith2020.pdf?" reads both, and "Compare the two studies" only the two
  studies. See [Documents named by their kind](retrieval_pipeline.md#documents-named-by-their-kind).
- **Lists of places find more:** words with "fi", "fl" or "ff" in every PDF, and
  "Alzheimer's" also where a paper prints another apostrophe.
- **"The file does not state it"** is said only if every passage of the file was
  read. Otherwise the answer says that it was not found in the passages read.
- **An answer that begins to repeat itself** ends there. What came before stays, with
  a line that says so. Before, you got only a notice.

### Reviewing projects

Files have two new roles. `under_review` takes the place of `primary`.
`reviewer_comments` is for what you have written about the manuscript: when you ask
KíLín to improve your comments, it reads only files with this role, and tells you if
you name another file. New projects have both. A project from beta 4 works as
before and keeps its roles until you take over the new ones:

1. Open **Organize sources** in Workspace, then "Accepted organization settings",
   and choose "Adopt currently installed project-type declarations".
2. Only if a file has the role `primary`: open "Advanced settings", and write
   `{"primary": "under_review"}` in the field "Explicit role mappings".
3. Choose **Preview / reconcile**, then **Apply preview**.
4. Give the files with your comments the role `reviewer_comments`.

### Tools of your own

KíLín now also stops a model that repeats itself when a tool has asked it. If the
right replies to your tool repeat themselves, such as one label for each of forty
places, declare `repetitive_replies=True`. A tool that lists or counts can declare
`second_opinion=True`. Both are optional; see
[Descriptor and settings](PLUGIN_API.md#descriptor-and-settings).

## Upgrading from beta 3

Read also what holds for beta 4, above.

Nothing has to be changed by hand. Settings, project types and tools of your own
stay valid: the generation of the
[project-type schema](PROJECT_TYPE_SCHEMA.md) is still 2, and that of the
[tool API](PLUGIN_API.md) still 1.

**There is no way back without your copy.** Beta 3 refuses every chat that was
begun or continued in a later version, and does not open a project that has no other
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

Do the steps below first, then read what holds for beta 3 and beta 4.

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

## Known problems in 0.1.0b5

- **"What are its limitations?"** can mix several documents, if the question before
  named no file. Name the file.
- **Some questions about the content of documents** still get a list of places or
  files instead of an answer, mostly with the smaller models. Send the question
  again, and choose **Try another way**.
- **A file that is not in the project** is not always noticed: a name with a typing
  error, or a kind of file that KíLín does not read, such as `table.csv`. The answer
  then comes from the other files, or from what the model knows.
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
[Versioning](versioning.md), [Installers](release.md).
