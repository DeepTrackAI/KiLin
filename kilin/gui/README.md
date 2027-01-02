# KíLín desktop interface

The desktop interface is a local Qt shell around KíLín's project, retrieval
and model APIs. The web page owns presentation state; a separate Python
process owns filesystem access, indexing, model sessions and conversation
storage.

This page tells how to start the interface, how it behaves for its user, and
where its parts are. [GUI architecture](../../docs/gui_architecture.md)
describes the processes and what happens in them, and the
[protocol](../../docs/gui_protocol.md) lists all commands and events.

## Launch and dependencies

With synchronization and automatic preparation of missing GUI/backend
dependencies, launch from the repository with:

```sh
uv run kilin --gui
```

`uv run` synchronizes the project environment, including the core OCR
runtime after a repository update. The `kilin` command checks
the required modules and may invoke `uv sync --inexact --extra gui --extra mlx`
on an Apple Silicon Mac, or `uv sync --inexact --extra gui --extra torch` on
other supported platforms, when GUI/backend modules are missing. This adds
packages to the local environment, removes none, and contacts package
repositories. Its `--backend` argument chooses the packages that are prepared;
it does not change the backend of a project. Models are managed separately.

To use an already-installed environment **without synchronization**, run:

```sh
uv run --no-sync python -m kilin.gui
```

This bypasses both uv's initial synchronization and the KíLín CLI's optional
dependency repair. Missing GUI modules will instead cause startup to fail.
Use this bypass only with a fully synchronized installation.
The `--no-sync` option is an **uv** option, not a `kilin` option. Running
`uv run --no-sync kilin --gui` skips only uv's initial synchronization:
KíLín's launcher can still call `uv sync` if dependencies are missing.

When a selected backend is missing, setup displays a command for that
backend, not the platform-default `app` extra. A checkout uses
`uv sync --inexact --extra gui --extra mlx` or `--extra torch`, which keeps the
other backend. An ordinary
installed Python environment uses the matching `kilin[gui,mlx]` or
`kilin[gui,torch]` extra with that interpreter; if pip is absent, uv
can install into the same interpreter using `uv pip install --python`.
The macOS application uses the copy of uv inside its `.app` bundle and
its original wheel or pinned PyPI distribution, since its managed Python
environment does not include pip. This permits adding PyTorch even when
Apple Silicon initially installed MLX through `kilin[app]`. Run the
displayed repair command explicitly and restart the application. These
instructions do not auto-install packages, replace the current project
backend preference, or download model weights.

### Desktop passkey

The prerelease desktop GUI uses a basic passkey access check before
opening its main window. To obtain a passkey, contact the KíLín core
developers. The passkey is requested on the first launch for each
user account. Letter case and surrounding spaces do not matter;
select **Quit** to close KíLín.

After successful entry, the desktop interface remembers activation
for that account and opens directly on subsequent launches.

## Files of the package

| Files | What they do |
| --- | --- |
| `app.py` | Creates the Qt application, asks for the passkey and opens the window |
| `window.py` | The window, the bridge to the page (`ChatBridge`), the engine's process, and the reader of cited sources |
| `engine.py` | Runs the commands of the page one after the other, in a process of its own |
| `preferences.py`, `defaults.json` | Defaults for new projects, and the user's changes to them |
| `model_settings.py`, `model_catalog.py` | Effort levels and search depth of a project; the models that KíLín suggests or finds on the computer |
| `_activation.py`, `_paths.py` | The passkey; the user's folders, and how to install a backend |
| `_outline.py`, `_source_organization.py`, `_plugin_management.py` | Write what the core knows as data for the page |
| `_reference_preview.py`, `_report_pdf.py` | Show a cited passage in its source; write a report as a PDF |
| `web/index.html`, `web/app.js`, `web/styles.css` | The page. The identifiers in `index.html` are the contract used by the scripts |
| The other scripts in `web/` | Parts of the page with a subject of their own, such as the outline or the plugins |
| `icons/` | The logo; its [README](icons/README.md) documents the artwork |

## First start

A welcome dialog summarizes KíLín and shows the full terms of use
(`terms.txt`), with links to the Apache 2.0 licence and Hugging Face's terms
and privacy policy, opened in the system browser. The user ticks the agreement
and clicks Continue; until Qt confirms the saved agreement, the dialog cannot
be dismissed. A failed save displays an error inside the dialog and allows a
manual retry without clearing the checkbox. The agreed version is saved as
`terms_accepted`; changing the text needs a new `TERMS_VERSION` in
`preferences.py`, so every user is asked again.

Then **KíLín setup**, at the top of Settings, leads through what is left:

- **The projects folder.** Setup recommends the folder in use (**Confirm
  projects folder**); **Browse** chooses another one, and **Use default** the
  standard one. Each saves the folder by its path and creates it. In a source
  checkout, the standard folder is the repository's `sandbox/`; an installed
  KíLín suggests `KíLín` in the Documents of the operating system.
  [Configuration](../../docs/configuration.md#gui-defaults-and-writable-preferences)
  tells how the folder is found and overridden.
- **The computation backend.** Automatic uses MLX on native Apple Silicon and
  PyTorch otherwise. An explicit choice holds for setup checks, downloads of
  required models and compatible cached alternatives, with no silent fallback
  to the other backend. If the runtime is unavailable, or MLX is unsupported on
  the platform, setup says so. If the preferences file cannot be saved, the
  previous selection is restored and an error is shown.
- **The models** that the defaults for new projects use. **Install required
  models** downloads them. If some are missing but installed models of the same
  role exist, **Use installed models** takes the closest installed size (for
  example 14B rather than 4B for a missing 8B model) and saves that choice.

The setup blocks projects until the terms are accepted and the folder is
confirmed. After that, saved projects can be opened without downloading
anything, each with its own saved backend and models; only new projects need
the backend and models of the setup. The card is folded with "Ready" when
everything is installed (click to see each check), and opens by itself when
something is missing or a download runs.

A chosen projects folder that is missing or not mounted is skipped with a
note, and setup asks again. Changing the folder restarts the engine, so it is
offered only on the start screen. Existing projects are never moved, and KíLín
does not search other locations. A project folder that is a link or a Windows
junction is not listed, and a project with a linked folder inside does not
open: put the real folder in its place, or choose a projects folder on the
other drive. The operating system, iCloud, OneDrive or another service may
synchronize the folder; choose one that is not synchronized for sensitive data.

## A new project and its sources

Choose a project type, then local files or directories in the native dialog or
by drag-and-drop. The tree shows selected and skipped entries; protected ones
remain unavailable. Oversized eligible files can be checked explicitly, which
raises the submitted size limit. Additional UTF-8 file types can be entered in
Settings. The [protocol](../../docs/gui_protocol.md#source-preview-contract)
lists the reasons for which a file is skipped.

- The sources are **copied** into the `sources/` folder of the project's
  workspace. The originals are not changed. The workspace also has
  `profile.ini`, `indexes/` and `logs/`. It is a way to organize files, not an
  execution sandbox.
- New projects may start without sources, which can be added later. No example
  is selected automatically.
- Creating a project always makes a new folder: the same sources give numbered
  ones, and `new-project`, `new-project-2` and so on skip every folder that
  exists. If you name an occupied folder, KíLín offers to resume the project in
  it, without importing the pending sources or applying the new settings, or
  lets you choose another one. The open project stays open meanwhile.
- Projects never download models while they are prepared. Missing ones are
  downloaded with the buttons in Settings.

### Adding, updating and removing sources

In an open project, only the sidebar's `sources` tree accepts dropped files
or folders. It highlights during a native file drag; other workspace areas
reject drops. A confirmation explains the copy and index update before any
import command is sent. Direct empty and oversized files are left out,
missing or linked source paths are rejected, and same-name imports show
their distinct destination names. Confirmed imports use saved filters,
update the managed import inventory and indexes, and keep the active
conversation.

Imports are cumulative: copies change only after your choice. On resume, the
GUI checks the originals for changes and asks which files to update, preserve
as versions, keep, or remove. A kept copy whose original has disappeared
remains detached; restoring the original offers explicit reconciliation
without silently overwriting the kept copy. Updates that exceed the project's
saved file-size limit are rejected.

Right-click a file or folder inside `sources` (not `sources` itself) to delete
the copy after a confirmation. The index then drops it; originals outside the
workspace and saved chats are untouched.

Added or modified files alone are chunked and embedded; unchanged chunks and
vectors are reused. Lexical statistics and the global code graph are rebuilt,
so that retrieval behaves as after a full rebuild. Changed embedding or
chunking settings, or an unusable cache, trigger a full rebuild.

During indexing, the message box, Ask, attachment, effort and Branch controls
are disabled, and the progress area has its own Stop button. A draft is kept.

### Other folders of the workspace

The `outputs` and `templates` folders are always shown and can be edited
from their right-click menus: **Add files to …** copies files in (a taken
name is replaced after confirmation, or the copy is numbered), **Replace
with another file…** overwrites one file keeping its name, and **Delete**
removes a file or folder. Neither folder is indexed, so these edits only
refresh the tree. Reports that KíLín writes go to `outputs/`, so they can never
come back as sources; saving never overwrites a file but adds `-2`, `-3` and so
on.

The tree hides dot-prefixed files and directories (including everything below
`.deleted/`) and the lock files of conversations under `logs/`. This affects
only the display.

## Source organization

Use **Organize sources** in Workspace, right-click an eligible source file,
or choose **Source organization settings** in Settings > General. This edits
semantic metadata, not the source files or physical indexes. The Workspace
entry shows the number of selected files and pending role assignments.
Role labels beside selected source files reflect accepted state only. A chain
button identifies active relationships; hover to see the other files,
directions, types and origins, or activate it to manage those relationships.
Dependent files have subdued names while remaining visible and openable in
the same physical folders. A symmetric association alone does not dim a file.
A dependent shared by several parents remains subdued until its last active
dependency is disconnected.

- Right-click a selected source for **Set role**, **Link to** (choose the other
  source, type and dependency direction), **Disconnect from** (choose an
  individual active relationship), or **Manage relationships**. Role and
  disconnect shortcuts open a focused preview, not an immediate mutation.
  Disconnecting an automatic relationship suppresses its recreation.
- When creating a project or adding or synchronizing sources introduces new
  pending role assignments, a compact assignment dialog opens after the
  engine reports that the project is ready. Select roles individually or in
  batches. Sources with accepted defaults need no prompt. Closing without
  applying leaves the pending roles visible; reopening alone does not repeat
  the prompt. Pending attachments return the unsent question to the composer.
- In the full editor, filter paths or show only pending assignments; select
  multiple files to stage a shared explicit role or reset to the accepted
  default. Select one source to inspect stored and suppressed relationships.
  Stage links, disconnects, manual pins, or restoration of automatic
  eligibility. Selected unresolved paths require explicit restoration or
  reset before assignment. Inactive records and retained historical versions
  remain visible.
- Accepted organization settings provide a role list, default-role selector
  and a mode selector for each configured discovery rule (apply, propose or
  disable). Disabling removes that rule from the declaration; restore it in
  Advanced settings or explicitly adopt the installed type's declarations.
  Advanced settings retain relationship types, rule definitions, explicit
  JSON mappings and detector adoption. All project sources use `sources/`.
  The core validates all declaration fields against the
  [source organization schema](../../docs/PROJECT_TYPE_SCHEMA.md#source-organization-declarations).
- Review the ordered staged changes and choose **Preview / reconcile**. The
  engine validates the batch and reports canonical differences, discovery
  diagnostics and proposed automatic links. Stage a proposal as a manual link
  if desired, then preview again. Only **Apply preview** commits changes;
  closing or discarding the draft does not alter accepted metadata. A stale
  preview or uncertain outcome requires fresh inspection, never automatic retry.

The editor can initialize genuinely missing metadata only after confirmation.
It does not overwrite malformed metadata. Opening and refreshing inspection
are read-only; a semantic commit does not rebuild physical indexes. Role and
relationship choices survive reopening and synchronization according to the
[manifest lifecycle](../../docs/source_manifest.md).

## Project types and tools

The app lists the available [project types](../../docs/PROJECT_TYPE_SCHEMA.md)
in catalog order, the bundled ones first, and selects the first one. A type
sets the instructions, the file types and size limit, the initial temperature
and thinking, and the kinds of questions (intents) that it knows. Saved
projects keep their type; an unknown or unavailable type is reported without
modifying the workspace. Types are validated when KíLín starts; mistakes name
the type and field. [Tutorial 170](../../tutorials/170_project_types.ipynb)
builds a new one.

An intent can name a **tool** instead of retrieval and an answering prompt.
Each tool is a package in `kilin/tools/` with a README of its own, and
[Modular tools](../../docs/tool_packages.md) tells what they have in common.
[Tutorial 190](../../tutorials/190_create_custom_tool.ipynb) writes one. Tools that
call the model many times first show a plan (scope, model calls, estimated
time) with **Continue**, **Quick** (a smaller, non-exhaustive version) and
**Cancel**, when the plan is larger than the tool's `large_batches` setting.
Its `confirmation` can be always, when_large or never.

### The empty chat

An empty chat shows a heading and up to three questions. Questions about the
project's own sources come first, each of another kind. The fixed suggestions
of the project type fill the rest: "What can you do for me?", "How do I add my
files?", and one of the others at random. A "…" in a suggestion is selected
when it is clicked, ready to be replaced.

Opening a project never starts a model call to fill this screen. Asking "What
can you do for me?" can create new questions and headings with the router
model, which later empty chats reuse. Their phrases must occur in the indexed
files, and types that work with documents prefer documents where there is also
code. Welcome prompts and suggested questions saved in the project settings
always take precedence.

## Settings

From top to bottom, Settings has:

- **KíLín setup**, for the whole app: backend, Appearance and projects folder
  (see [First start](#first-start)), the terms of use, and a copyright line
  built from the package authors.
- **Plugins**: install, update, check and remove
  [tools and project types of your own](../../docs/PLUGIN_AUTHORING.md). A
  change takes effect after a restart.
- **Versions**: a [report](../../docs/versioning.md#version-reporting) to copy.
- **Project**, in seven tabs.

| Tab | Contents |
| --- | --- |
| General | Name of the project, Delete, source organization |
| Indexing | File types, size limit, chunks, PDF processing, code graph and document headers, source cards |
| Memory | What the conversation memory keeps and gives to answers, its index, saved messages |
| Models | Effort levels, embedding and intent model, generation settings of each model, models for source cards |
| Answers | Temperature, answer length, random seed, search depth, thinking |
| Intents | Instructions, and what each kind of question does: routing, history, retrieval, prompts |
| Tools | Settings of the tools that the project uses |

Labels and ⓘ help come from the `settings_info.json` resources of the core and
the tools. Hover, focus or click an icon; click elsewhere or press Escape to
close it.

### When a change is saved

**On the start screen,** nothing is saved: the values are kept on the page and
written only into the new project's `profile.ini` when it is created. The
project after it starts from the defaults again.

**With an open project,** a change is submitted when you choose it, or when you
leave a field or press Enter. Intents, Memory, code graph and document headers,
source cards and the generation settings of a model have a Save button instead.
The line under the tabs reports the status.

- **Answer settings** are saved once the engine acknowledges it. While one save
  is pending, only the latest combination of later edits is queued. The next
  question waits for the save; its text is kept. On failure the engine rereads
  the profile and the page restores the confirmed values, or requires reopening
  the project if the saved state cannot be verified.
- **A download, another embedding model or query format, or an Indexing
  change** asks first, because it can take a while; cancelling puts the saved
  value back. Success is confirmed only after the project reopens with its new
  settings. If rebuilding fails, the engine restores a changed `profile.ini`
  atomically and, if required, attempts to reopen the previous conversation. If
  recovery also fails, the project is closed where possible, and the GUI asks
  for inspection and reopening. Rollback covers the profile file, **not** every
  intermediate index artifact; those are validated when the project reopens.
- **Intents, Memory, code graph and document headers** save only what differs
  from the project type, in the project. **Restore defaults** goes back to the
  type, and **Reload settings** resolves an editor that is out of date: all of
  them share one revision, so that two edits cannot overwrite each other.

If switching projects fails after the former session has been released, the
GUI returns to the start screen and displays the error. A profile rejected
before that leaves the open project as it is.

### Models, effort and thinking

There are five **effort levels**, each with a name and a language model, and
five steps of **search depth**, each a number of passages (1–200). The effort
picker next to the message box combines them freely. **Search depth has an
effect in Code projects only:** the other project types set the number of
passages for each kind of question, in the tab Intents
([Search depth](../../docs/configuration.md#search-depth)). The middle level's
model is also the project's chat model. On PyTorch every level uses one chat
model. Choosing another language model does not rebuild the index.

The **intent model** classifies questions and writes chat titles, without
switching the answering model. A change applies at once: a separately loaded
one is released, and the replacement loads when first needed.

Models can be chosen from those in the local cache. "Downloaded" means that a
configuration, a tokenizer and all weights are there, by a check that reads
only small files; whether a model works shows when it is loaded. See
[Model management](../../docs/model_management.md). A cached model is a
language or an embedding model by its preset, by an "embed" in its name or a
sentence-transformers configuration, then by its architecture. A selected
model that is not downloaded shows a Download button.

**Thinking** is requested through the model's chat template. The GUI renders
each cached template with and without it for one sample prompt, and shows
"thinking switch detected" when the prompts differ, "no template switch
detected" when they do not, or nothing when it cannot tell. This neither loads
the model nor proves that it can think. An intent can override the request for
its own answers, as the bundled `small_talk` does; see
[Per-intent thinking policy](../../docs/configuration.md#per-intent-thinking-policy).

**Answer generation settings** inspects and configures one model, backend and
thinking mode without selecting it, loading weights or downloading files. The
parameter groups and validation rules come from the LLM core. Inherited values
are read-only until Override is selected; Reset removes that override. Save
validates the entire selected record atomically. Cancel edits discards only
unsaved changes; switching records or closing Settings asks before discarding
them. Overrides are stored in the project's `llm_settings.json`, or held as a
validated draft for the next new project. A native-temperature override is
shown next to the simple temperature control instead of silently changing the
project temperature.

The **answer length** is a safety ceiling, not a requested length; a blank one
leaves the rest of the model's context. An answer that the model's limit has
cut off is saved with a notice. The **random seed** of a project is drawn when
it is created; [seeds](../../docs/model_management.md#seeds-of-projects-and-turns)
tells what it repeats.

### Defaults and preferences

What a new project begins with comes from three places:

- `defaults.json` of this package: appearance, backend, effort levels, search
  depth, intent and embedding models, query format, projects folder.
- The project type, and the core's packaged defaults for what it leaves out:
  [temperature, thinking and answer length](../../docs/configuration.md#new-project-generation-defaults),
  file types and chunks.
- The user's own `preferences.json`, which holds only what differs from
  `defaults.json`. The app writes it when you change the appearance, the
  backend or the projects folder, accept the terms, or choose **Use installed
  models**.

The preferences are kept in:

- macOS: `~/Library/Application Support/kilin/preferences.json`
- Linux: `${XDG_CONFIG_HOME:-~/.config}/kilin/preferences.json`
- Windows: `%APPDATA%/kilin/preferences.json` (with a home fallback)

The [configuration page](../../docs/configuration.md#gui-defaults-and-writable-preferences)
has the variables that override this. Invalid JSON, unsupported keys and invalid
values produce errors; the file is not silently reset. Do not edit the installed
`defaults.json`: a new version replaces it.

A saved project keeps every setting in its own `profile.ini`, so later changes
of any default affect new projects only. Missing GUI settings are added when a
project is created or first opened.

## Writing and reading in a chat

The message box expands as text is typed, pasted or restored from a draft, up
to 250 pixels, and then scrolls. **Enter** sends; **Shift+Enter** inserts a
newline.

Files attached to a message are first added to the project's sources and
indexed, without the add dialog; the question then lists their `sources/`
paths under `Attached files:` and shows valid ones as chips that open the
workspace tree there. If an attached source still needs a role, KíLín opens the
source organization editor and keeps the question and imported paths in the
message box. Review the roles, close the editor, and send the draft.

Answers are rendered as Markdown (headings, lists, quotes, code, tables, links,
bold, italic and struck text, LaTeX maths) by building DOM nodes, never by
parsing HTML, so model output cannot inject markup. Signs that only look like
marks stay, as in `file_name`, `__init__`, `2*3`, `x**2` and `*.py`. Only links
to `https` addresses can be opened; an image is not loaded, but shown as a link.
Attribute-free `<br>`, `<br/>` and `<br />` tags create line breaks in inline
Markdown, including in table headers and cells, and `<sub>` and `<sup>` lower
and raise text. They remain literal in code spans and fenced code blocks; other
raw HTML is not interpreted.

What is indented below an item of a list belongs to it: another list, a
paragraph, a quote, code, a table or maths. So does text below a line that ends
with two spaces. A numbered list shows the numbers that are written, and counts
on where each of them is the same. Items that begin with `[ ]` or `[x]` have a
box, which cannot be ticked. In a table, a bar inside code or maths does not
divide a cell.

LaTeX maths (`$…$`, `\(…\)`, `$$…$$`, `\[…\]`) is drawn by the bundled KaTeX
(`web/katex/`, MIT) as MathML, without fonts or network access; LaTeX it cannot
read stays as text, and the `\label` of an equation is left out. Spaces inside
its signs do not matter, as in `$ x $`. Prices, as in "between $ 5 and $ 10",
and other dollar signs are no maths. Fenced `latex` blocks display source text
with long lines wrapped, while preserving explicit line breaks and indentation;
other code blocks scroll horizontally. A code block can have others inside, as
the text of a README has. The page itself cannot load remote URLs, which does
not prevent the engine from downloading models.

### While an answer is written

The interface displays what happens as it happens: loading a model, identifying
the intent, choosing earlier turns, retrieving or reusing references (also what
is skipped), tool progress, and reading the references before the first word
streams. Each label is shown for at least 450 ms, so the display is at most one
short step behind, and can be opened as a list. A finished answer shows "Took
Ns"; expanding it lists the same activities with the durations that the core
has measured and saved with the turn. Other chats can be read meanwhile; the
chat that is answering is in italics with a spinner.

Text is forwarded a few times per second and rendered while it streams. On MLX
this is token by token; PyTorch delivers the whole reply at once. The model's
thinking shows live in a grey box that folds into "Thought for Ns" when the
answer starts; saved answers keep a collapsed "Show thinking". When the answer
completes, its citations become links. An answer that repeats its evidence
without citing it gets its citations then, too.

Tokens are the pieces of text models work in (about ¾ of a word). Each
answer counts the tokens the models read (question, evidence, instructions,
history) and wrote, over the answer model, the router, and every tool call;
the count updates live next to the timer and is saved with the turn. The gauge
button next to Ask shows the project's total (every chat, deleted ones
included; turns branched chats share count once); its menu splits it into read
and written, and shows this chat's total.

**Stop** ends an answer at the model's next token. The project and the loaded
models stay, the partial text is shown in gray as "Interrupted, not saved", and
the question returns to the message box. If the engine does not react within
30 seconds, or if something else than an answer runs, Stop ends the engine's
process and starts a new one: loaded models are lost, and completed writes
remain on disk. This does not undo a copy, an index write, a download or a
change of a conversation that was in progress. KíLín never deletes a project
after Stop: it removes only an empty folder whose marker says that the stopped
engine has created it. Completed projects and partial workspaces are kept and
reported, and a partial one may have to be removed by hand before its folder
can be used again.

### Below a message

- **Regenerate**, below the last answer, asks its question again with the
  present settings and puts the new answer in its place. The earlier answer
  stays readable in a folded line. The
  [core](../../docs/answering_pipeline.md#regenerating-the-last-answer) tells
  when this is possible.
- **Branch from here** makes a new chat with the turns up to this message.
- **Remember this** adds the message to what KíLín
  [always remembers](#what-kílín-remembers).
- **Like** selects the message for the conversation memory, prioritizes it
  there and gives a liked reply more room. **Dislike** excludes it from the
  memory and, by default, removes its turn from the history of later answers.
  Both can be reversed. They are saved in the project's `memory/feedback.json`,
  apart from the conversations. A stale or invalid update shows an error and
  reloads the saved marks. The controls are unavailable while an answer is
  written.

When an answer uses the conversation memory, a memory icon with the number of
retrieved messages stands next to these buttons. It opens the **Earlier
conversation memory**: the questions on the right, at most 160 characters each,
and the answers on the left. A click goes to the message in its chat, unless
the chat was deleted. These are **not scientific source citations** and do not
change the numbers of the citations. The setting Maximum memory turns limits
turns, not messages: a turn may bring its question and its answer.

### References

Clicking an answer selects its evidence when the side panels are visible;
selecting text does not change the current reference. The References panel
identifies the selected answer as `Turn N` with its saved summary, or a short
excerpt of the question. When fewer passages are cited than were read, the
number of cited ones appears below. Answers without evidence have a notice.

Clicking a citation opens the panels and shows the cited passage in its source.
So does Enter or Space on a focused answer. A citation is a link only if the
answer has evidence with this number. Surrounding lines are shown only when the
saved excerpt can be verified at its recorded place; if the passage has moved
or cannot be verified, the preview shows the saved passage with a note.

## Chats and projects in the left panel

**New chat** keeps the earlier conversations in the list. An unused empty chat
is used again. A branch copies the resumable state of its parent and records
where it began; it does not copy the parent's event history. Changing the chat
keeps the loaded models and indexes.

Right-click the open project to rename it; its settings icon opens its
Settings. Other projects have no settings icon, because Settings save into the
open project. Renaming a project moves its folder, reloads the conversations
and restores the selected chat; if reopening fails, KíLín attempts to restore
the old folder.

Drag the divider between Projects and Conversations to adjust their heights.
Both lists scroll independently. Double-click the divider to restore the
default (up to five projects, with the remaining space for conversations).
Folding either section gives the other the available space; unfolding restores
the remembered split. The menu of each section offers Last updated,
Alphabetical (A–Z), and Manual order. Alphabetical sorting uses the displayed
title, ignores case, and orders numbers naturally (Project 2 before
Project 10). Manual ordering enables dragging rows; switching modes retains the
manual order. These choices are remembered on this computer, the order of the
conversations separately for each project.

Deleting a chat moves its file to `logs/traces/.deleted/`, where it can be
restored while KíLín is closed.
[Conversation ownership](../../docs/conversation_ownership.md) describes this,
and how two KíLíns are kept from writing the same chat.

## What KíLín remembers

Write *"From now on, give all lengths in micrometres."*, *"Remember that the
boat is in Vadstena."*, *"We decided to survey twelve sites."* or *"In this
project, a pass means three calls."* KíLín repeats your words and follows them
in every later answer of the chat, or of the whole project if your sentence
names the project. Below the confirmation you can choose:

- **For the whole project:** it holds in all chats, as if you had just said it
  there.
- **Remove:** KíLín does not follow it any more.
- **Answer this instead:** it was meant as an ordinary message. KíLín forgets it
  and answers it from the documents.

If your message also asks something, it is answered, and your words count
already for this answer. **Always remembered**, at the top of the outline and
of the overview, lists everything with the same buttons. The icon **Remember
this** below a message does the same as writing it; below an answer it keeps
the sentence that KíLín saved with it, which you then see. If two entries
contradict each other, the later one counts. What you ask for in a message
should come first, but a model does not always do that: with "Never use lists",
a request for a list can be answered without one. Then remove the entry. Below
an answer that uses something you decided, KíLín shows your own words, so that
you can tell them from what the documents say. Up to 40 entries hold in a chat.
The sentences are recognized in [English](../../docs/languages.md); for other
languages use the icon. The
[core](../../docs/about_the_chat.md#what-is-remembered) tells more.

## Outline, questions about the chat, and overview

From three questions on, **Outline** in the side panels shows what the chat was
about: its topics and, in the topic that is being read, every question with one
sentence on what came out of it. Click a line to go to that question. The sign
before a topic opens or closes it without leaving the answer. Questions that the
documents do not answer are listed again at the end. **Copy outline** copies the
outline as text. It comes from the saved turns, without calling a model: the
[core](../../docs/about_the_chat.md#outline-of-a-conversation) tells what
belongs to it. Answers that you dislike leave it at once.

Questions about the chat, such as *"Which laser did we choose?"*, *"What is
still open?"* or *"Summarize this conversation."*, are answered from the chat
itself, at once and without a model. For a topic, KíLín quotes what you wrote
about it, with its answer, or one sentence of a long one. What you told it after
that follows as a list, because it can change what was quoted. Click a quote or
a line to go to that question. If the chat does not mention the topic, or if you
ask about the project, the other chats are quoted too. If nobody has mentioned
it, KíLín says so, and does not search the documents by itself. *"What have we
decided?"* lists what you asked KíLín to remember, then all that you only told
it. *"What do you remember about the laser?"* gives what it remembers about one
topic, together with the quotes. **Answer from the documents instead**, below
such an answer, asks the same question as an ordinary one. The
[core](../../docs/about_the_chat.md#questions-about-the-chat) tells which
questions it recognizes.

The list icon next to **Conversations** opens the overview of the project in
place of the chat. It shows every chat as in the list, with the day of its last
question. Open a chat there to see its topics and results, and click a question
to go to it. A branch lists only its own questions and names the chat that it
continues. Questions that the documents do not answer are listed at the end,
with their chats. What KíLín always remembers in the whole project stands at the
top. **Copy overview** copies all of it as text. Switch **In the overview** off
to keep a chat out; it then stands in a closed list at the end and can be taken
back in. This does not delete anything, and the conversation memory still finds
its messages. The overview is made without a model, so it also opens while an
answer is written.

## Appearance

The page, the window and the Dock icon follow the Appearance setting:
`icons/kilin-light.png` for light, `icons/kilin-dark.png` for dark, and the
operating system's color scheme for System. Missing icon files leave Qt's
default icon. The welcome screen shows the full mosaic qilin with the KíLín
logotype; in an open project the sidebar has the mascot alone. Palette and
decorations are CSS only and do not change labels for assistive technology.

## Trace privacy

The engine always records its work. Traces and conversation checkpoints can
contain complete questions, answers, source excerpts, paths, settings, token
identifiers and diagnostic output, without redaction. Treat the entire
workspace, especially `logs/`, as sensitive data. See
[Trace recording](../../docs/trace_recording.md) and
[Security](../../docs/security.md).

## Related

[GUI architecture](../../docs/gui_architecture.md),
[GUI protocol](../../docs/gui_protocol.md),
[Configuration](../../docs/configuration.md),
[Project workspaces](../../docs/project_workspaces.md),
[Answering lifecycle](../../docs/answering_pipeline.md).
