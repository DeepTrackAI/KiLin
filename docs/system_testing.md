# System testing: reference inspection, replay, and comparison

For everybody who wants to see how a change of KíLín, a model or a setting
changes the answers. [A test suite of your own](#a-test-suite-of-your-own) goes
through it step by step; the sections after it are the reference.

The `kilin.system_testing` package inspects a closed, recorded project as a
reference experiment. It reads the ordinary project and conversation traces,
including archived conversations, and reconstructs the recorded user commands
in project-wide sequence order. Inspection does not start the GUI, initialize
an inference backend, load models, or download resources. Replay is a separate,
explicit operation that runs the validated history in a new workspace.
Comparison reads both existing recordings independently; optional embedding
evaluation is explicitly enabled by the researcher.

See [trace architecture](trace_architecture.md) for the recording format and
[conversation ownership](conversation_ownership.md) for checkpoint and archive
semantics.

## From the recipe to the transcript

![A recipe is recorded once and gives a reference. After a change, the recorded steps are replayed and give a second project. Both are compared and checked without a model, and a transcript shows their answers side by side.](figures/system-test-run.svg)

*Figure: A system test repeats the same steps before and after a change, and shows what is different in the answers.*

1. **Record once.** A recipe says what a user does in the app: open files, ask
   questions, begin another chat. The first run does this with the engine of the
   app and the real models. The result is the reference, a project with every
   step, answer and seed. It stays the same until the recipe changes.
2. **Replay after a change** of KíLín, of a model or of a setting. A run does the
   recorded steps once more, with the same seeds and choices, and this gives a
   second project.
3. **Compare and read.** Without a model, KíLín compares both projects step by
   step and tells where they began to differ. If a [`suite.py`](#what-must-hold)
   says what must hold whatever a model writes, this is checked in both. The
   [transcript](#transcripts) shows the answers side by side.
   [Comments](#reviewers-comments) of those who read it are kept apart from the
   recordings, and appear in it.

[A test suite of your own](#a-test-suite-of-your-own) shows how to do this for
your documents. The sections before it describe each part: what a reference has
to be, how it is validated, replayed and compared, and what the numbers mean.

## A test suite of your own

A suite is a folder with experiments that matter to you: your documents, your
questions, and your project types and tools if you have some. After a change of
KíLín, of a model or of a setting it shows you what has changed in the answers.
KíLín has all the code that a suite needs. [`examples/system_tests/`](../examples/system_tests/)
is a small complete suite that you can copy. To learn it by doing, begin with
[Tutorial 240](../tutorials/240_system_tests.ipynb): it adds an experiment to this
suite and checks it, without a model, and then records and replays it if you like.

| Path | What it is | Who writes it |
| --- | --- | --- |
| `workspaces/<name>_generator.ipynb` | The recipe: what the experiment does | You |
| `workspaces/<name>_fixtures/` | Its documents and other input files | You |
| `workspaces/GENERATOR_FIXTURES.md` | Fingerprints of the input files (optional) | You |
| `suite.py` | What must hold, whatever a model writes (optional) | You |
| `run_all.ipynb` | Your settings, and a few calls | You |
| `workspaces/<name>_original/`, `<name>_reference.json` | The reference and its receipt | The first run |
| `workspaces/<name>_replay/`, `_comparison.*`, `_analysis.md` | The last replay, and what is different | Every run |
| `transcripts/` | Both, side by side, for people to read, and a list of all comments | Every run |
| `comments/` | What reviewers think of the answers | [The form](#reviewers-comments) |
| `_run_bundles/` | One zip for each run | Every run |

### Make a suite, step by step

1. **Copy the example** to a folder beside the checkout of KíLín. The checkout has to be
   [set up](../README.md#getting-started) with `setup/setup.sh` or, on Windows,
   `setup/setup.ps1`, which also installs Jupyter. With a link, your suite uses the same
   environment:

   ```bash
   ln -s ../KiLin/.venv .venv
   uv run jupyter lab
   ```

   On Windows, `mklink /J .venv ..\KiLin\.venv` in the command prompt makes the link.
2. **Write a recipe**, `workspaces/<name>_generator.ipynb`. Names usually begin with
   a number (`030_two_papers`), because experiments run in alphabetical order. The
   important part is a function that does what a user would do in the app:

   ```python
   def record(recorder):
       """Ask about two papers, and go on in a second chat."""
       recorder.open([FILES / "first.pdf", FILES / "second.pdf"])
       recorder.ask("Q01", "Which method does first.pdf use?",
                    source_names=("first.pdf",), terms=("interferometry",))
       recorder.call(recorder.engine.create_conversation,
                     expected="conversation_opened")
       recorder.ask("Q02", "Compare the methods of both papers.")
   ```

   `source_names` and `terms` say what a good answer has. A missing one is noted, but
   it is no error, because a model may word its answer differently. What must never
   happen, you check yourself, and raise an error. Steps that many recipes share, such as
   reports, settings, reopening a project or regenerated answers, are in
   `kilin.system_testing.recipe_support` and in
   [`Recorder`](#scripted-references-and-notebook-batch-workflows).
3. **List the input files** in `GENERATOR_FIXTURES.md`, so that a file that was changed
   by accident stops the run. `uv run python -m kilin.system_testing.check` prints the
   line for a new file.
4. **Say what must hold** in [`suite.py`](#what-must-hold).
5. **Run it** with [`run_all.ipynb`](#run-a-suite). The first run records the references,
   and each later one replays them.
6. **Keep it in Git**: recipes, input files, references, receipts, transcripts and
   comments. The `.gitignore` of the example leaves out what a run makes again.
   Its `.gitattributes` is necessary: references have fingerprints, and Git must not
   change their line ends. References contain the full documents and answers, so think
   of who can read the repository.

If you change a recipe, its reference has to be recorded again. Remove the old one and its
replay with [`clear_originals` and `clear_replays`](#clear-the-results), and set
`run_generators=True` for the next run.

### What must hold

A model can word an answer in many ways. Some things have to hold anyway, and KíLín can
check them in the recordings, in references and in replays:

```python
from pathlib import Path

from kilin.system_testing.recorded_contracts import AnswerRules
from kilin.system_testing.source_contracts import SourceRules
from kilin.system_testing.suite import Suite

SUITE = Suite(
    Path(__file__).parent,
    sources={"030_two_papers": SourceRules(
        questions=2, scopes={1: ("first.pdf",)})},
    answers={"010_first_chat": AnswerRules(evidence=False)},
)
```

- `SourceRules`: how many questions there are, which files the answer to a question may
  use, which bibliography belongs to a text, and which files are only a part of another
  document. An answer from a file that was not permitted is an error. If the routing
  model has not restricted the search as you intended, this is a note.
- `AnswerRules`: whether there may be evidence, whether the messages from the
  conversation memory are checked, which questions ask for a report, and a check of
  your own for each answer.
- `plugins`: tools and project types that KíLín does not have itself. They are installed
  for the tests only, in a plugin store of their own.
- `baseline`: one version of KíLín that records all references. Each of them then gets
  a certificate, `<name>_baseline.json`, and a run with `baseline_version` set accepts
  no other. Without it, you compare any two versions.

All of this is optional, and a suite without `suite.py` works too.

### Run a suite

`run_all.ipynb` begins with two calls. The first one gives the tests empty settings and a
plugin store of their own, so that nothing depends on what you have set in the app:

```python
from kilin.system_testing.isolation import configure_environment
from kilin.system_testing.suite import load_suite

SUITE = load_suite()
configure_environment(SUITE.workspaces, plugins=SUITE.plugins)
```

Then `SuiteRun` does the rest:

```python
from kilin.system_testing.suite_run import RunSettings, SuiteRun

run = SuiteRun(SUITE, RunSettings(backend="mlx", run_generators=True))
run.run()  # Record, replay, compare and check, one after the other.
run.review()  # Prints what to look at, and returns the overview as HTML.
run.save_summary()  # workspaces/_suite_summary.md and .json
run.save_bundle()  # One zip in _run_bundles/
```

| What do you want? | `run_generators` | `run_replay` |
| --- | --- | --- |
| Compare this KíLín with the references | `False` | `True` |
| Record the missing references, and replay them | `True` | `True` |
| Analyze the last replays again, without a model | `False` | `False` |

Creating `SuiteRun` checks the settings, the recipes and the input files. This takes
a moment and needs no model. An error of one experiment does not stop the others, and
if the code of KíLín changes on disk, no further experiment starts. `RunSettings` has
all settings with their defaults.

Commands for the folder of a suite, for all experiments or for the named ones:

```bash
uv run python -m kilin.system_testing.check
uv run python -m kilin.system_testing.transcripts
```

### Read the results

Begin with `workspaces/_suite_summary.md`. A complete run only says that all questions
could be asked again. Whether the answers are as good as before is for you to decide.
Read the transcripts, first those of the experiments that need a review.

| What you see | What it means |
| --- | --- |
| An experiment is blocked | The replay stopped, or a rule is broken. Look at it before anything else. |
| An answer used a file that it was not allowed to use | An error of KíLín, not of the model. |
| The search was not restricted as intended | The routing model understood the question differently. This does not prove an error. |
| Another answer at temperature 0 | Compare first what the model got: settings, prompt, evidence, history. If all are the same, the model or its library has changed. |
| Another answer at a higher temperature | Expected, unless the seed is fixed. Judge whether it is supported by the evidence. |
| An answer is incomplete, or no longer is | Look at the reason and at the token limits. |
| The result of a tool is unknown | There is no information. The same answer does not prove that the tool succeeded. |
| A measurement is not available | It is not zero. Without documents there are no citations to compare. |
| Another duration | Only compare it on the same computer and with the same settings. |

### Clear the results

`clear_originals`, `clear_replays` and `clear_transcripts` in `kilin.system_testing.clearing`
remove what a run has made, for all experiments or for the named ones. They never touch
recipes, input files or comments, and `delete=False` only lists the files:

```python
from kilin.system_testing.clearing import clear_replays

clear_replays(SUITE, ["010_first_chat"], delete=False)
```

The rest of this section describes the parts that can also be used on their own. They
need no model, and they never change a workspace.

### Transcripts

A transcript shows an experiment turn by turn for people to read, the reference
on the left and the replay on the right:

```python
from kilin.system_testing.transcripts import export_transcripts

export_transcripts("workspaces")  # writes transcripts/<stem>.md and an index
```

The same from the folder of the suite, for example after new comments, for all
experiments or for the named ones:

```bash
uv run python -m kilin.system_testing.transcripts
uv run python -m kilin.system_testing.transcripts 020_literature
uv run python -m kilin.system_testing.transcripts --check
```

- The list of turns at the top links to each turn, and below each turn a link leads
  back to the list.
- Each turn says whether the answer is the same, different or was not reached.
  Changed words are marked. *Details* compares what can explain a difference,
  and the turn's status names the details that differ.
- An answer stands in one cell of a table. Its code keeps its lines and signs.
  Headings, lists and tables in it are shown with their Markdown signs. *Finish*
  says why the model stopped, and whether the answer is **incomplete**.
- The model's thoughts are folded in a row of their own above the answer. If only
  they differ, the turn counts as different, and only *Thoughts* is marked.
- Regenerated answers and all their earlier versions are shown. Each one says
  which turn it replaces and which one replaced it.
- Pages leave out timestamps, identifiers, timings and absolute paths. A diff of
  two versions of a page therefore shows changed behavior and new comments only.
  `check=True` reports what is out of date without writing.
- During a run, pass its `results` and `comparisons` from `batch.run_batch`. The
  page then says how this replay ended, and a replay of an earlier run is never
  shown as the result of this one. Without them, the saved comparison, analysis
  and `_batch_summary.json` are used, and the page says that they are historical.
- `stems` selects experiments and leaves the other pages and index entries as
  they are, so a runner can write each page as soon as its experiment is done.
- Without `stems`, pages are removed whose reference no longer exists. Only files
  whose first line is KíLín's marker (`generated_marker`) are ever removed.

`Turn 3 · Q03` is the third question of the reference, in the order in which they were
asked, with a replay or without. A regenerated answer has a number of its own. The
comments use the same numbers. Number the questions of a recipe in this order too, so
that its notes name the same questions.

If a suite has its own script that writes the pages, `script` names it in them.

### Reviewers' comments

Whether an answer is good is decided by people. Their comments are stored apart
from the recordings, in one file for each experiment and reviewer
(`comments/<stem>_<username>.json`), and are shown in the transcript. In a notebook, there
is a form to write them, which needs `ipywidgets` (in the dependency group `dev`):

```python
from kilin.system_testing.suite import load_suite
from kilin.system_testing.transcript_review import TranscriptReview

TranscriptReview(load_suite()).form
```

The same without the form:

```python
from pathlib import Path
from kilin.system_testing.transcript_comments import (
    load_reviews, review_targets, save_review, update_comments,
)
from kilin.system_testing.transcripts import load_chats, ordered_turns

folder, stem = Path("comments"), "010_hello_world"
targets = review_targets(ordered_turns(load_chats(
    Path("workspaces") / f"{stem}_original")))
saved = load_reviews(folder, stem).get("anna", {})
edited = update_comments(saved, targets, {"experiment": "Clear answers."})
save_review(folder, stem, "anna", edited, expected=saved)
```

A comment refers to the exact text of an original question and to the answer that
it was written for. If that answer changes, the comment is shown as stale until
the reviewer edits or reconfirms it. If the question is gone, it moves to the
historical comments. A new replay changes neither. `save_review` refuses to
overwrite a file that changed since it was loaded.

`transcripts/COMMENTS.md` lists the comments of all experiments, to keep track of what
has to improve. Each one has a link to its question and says whether the last replay
gave the same answer. The index of the transcripts links to it, and counts the comments
of each experiment by the word that they begin with, such as `TODO:` or `CHECK:`. Any
word in capital letters works, if a colon follows. The list is written together with the
transcripts, also when the form saves, as soon as there is a comment.

### Which code ran

A long run must not be attributed to code that it did not execute. Python goes on
with the modules it imported, also when the checkout is switched meanwhile:

```python
from kilin.system_testing.source_identity import (
    git_source, kilin_source, source_label,
)

print(source_label(kilin_source()))  # gv/topic @ ffdc289, clean
```

The first call of `kilin_source` remembers the source; `configure_environment`
makes it. A later call raises `RuntimeError` if the files on disk have changed.
`SuiteRun` calls it before each experiment and stops when it fails: the finished
experiments remain valid, the next ones would not be. `git_source` describes the
suite's own checkout in the same form.

### Run bundles

`save_run_bundle` writes one zip with the files of a run, to compare it later or
to let somebody else look at it. Its name says which KíLín recorded the
references and which one replayed them:

```python
from kilin.system_testing.run_bundle import save_run_bundle

save_run_bundle(".", ["010_hello_world"], kilin_source(),
                suite=git_source("."), extra=["comments"])
```

It contains the batch summary and, for each experiment, the comparison, analysis,
publication receipt and transcript. With `traces=True` (the default), the traces,
outputs and settings of both workspaces are added, but not the source files.
`extra` names the suite's own files and folders. `SuiteRun.save_bundle` adds its
summary, and the recipe, the certificate and the comments of each experiment. A
recording tells only the version of the KíLín that made it; a suite that knows the
commit, for example from its certificates, passes it as `recorded`.
`MANIFEST.json` lists both sources and all files. An existing bundle is never
replaced. Bundles contain the full questions and answers: review them before
sharing.

## Preparing an original reference workspace

- Create a **new** project with ordinary tracing enabled throughout. Use the
  recording version supported by the installed system-testing package.
- Choose the project type, models and persistent project settings at creation.
  Keep persistent settings fixed during the experiment, except for generation
  settings submitted with a question and recorded model-specific override
  saves or resets. Use the ordinary Models settings editor or the core
  writer with the active project trace; do not edit `llm_settings.json`
  directly.
- Add sources through normal project operations, including selected folder
  subsets and additive synchronization. Do not remove, replace, rename or
  manually edit managed sources. Retain all managed copies.
- Ask questions, regenerate the last answer, respond to choices and plans, and
  use normal conversation creation, selection, branching, renaming, deletion,
  reset, feedback, exclusion, memory synchronization and source-card
  regeneration commands. Chats can be kept out of the project overview and
  taken back in, and everything that KíLín is asked to remember can be changed
  with its buttons.
- Do not manually alter templates, generated outputs, profile files, traces,
  indexes, or saved feedback. Avoid cancelled or interrupted operations and
  concurrent writers. A committed incomplete model result is a valid recorded
  question outcome, not an interrupted command. Close the project before
  inspection or copying it.
- Renaming the project folder through KíLín is supported. The operation is
  recorded as a close followed by reopening the same active conversation.
  The replay retains its designated workspace name.
- Keep the original workspace unchanged. Replay requires a separate sibling
  workspace path that does not yet exist.

GUI appearance and view-only actions are not replay inputs. A recording
without the required commands and creation metadata, such as that of a direct
core-only session, is not a complete reference experiment. No migration of
traces or inference of missing commands is attempted. Regenerate references
that lack the current recording protocol.

## Inspecting a recording

```python
from pathlib import Path

from kilin.system_testing import Experiment

experiment = Experiment(Path("workspaces/010_original"))
report = experiment.validate()
print(report.valid, report.event_count)
for issue in report.issues:
    print(issue.code, issue.path, issue.sequence, issue.message)
for warning in report.warnings:
    print(warning.code, warning.message)

if report.valid:
    for operation in experiment.timeline():
        print(operation.start_sequence, operation.kind, operation.status)
```

`validate()` returns a `ValidationReport`. `issues` contains blocking errors;
`warnings` contains environmental differences and inspection limitations.
`events` preserves every successfully decoded original event in allocation
order, including logger lifecycle and other diagnostics outside command
intervals. `operations` is the candidate command timeline, even for an invalid
reference. Use `timeline()` to obtain a validated timeline: it raises
`InvalidRecordingError` with the full report if errors exist. Both methods
read fresh data; the object does not cache or repair an earlier result.

`TimelineOperation` exposes the stable `kind`, `start_sequence`,
`end_sequence`, recorded `request`, `status`, and associated `events`.
`operation.matching("tool.choice.decided")`, for example, selects actual
recorded decisions. Each `TraceEvent` retains the relative file and hierarchy
location, original metadata, details, and separately retained exact content.
An operation interval contains intermediate diagnostics, not extra commands.
Generated titles remain diagnostic observations rather than user requests.

## Validation contract

Validation checks the current trace format and recording marker, counter
health and contiguous sequences, unique event identities, paired spans,
logger lifetimes, and unambiguous chronological command boundaries. A
missing counter, malformed trace, missing archive or interrupted command is
an error, not permission to reconstruct the missing history. The one
supported detached-writer case is an active conversation archived by a
recorded successful deletion. A project rename is validated using matching
request/completion markers around a successful close and internal reopening,
corroborated by recorded directory paths and the restored conversation.
Missing or incomplete rename markers, same-directory internal reopens,
mismatched active conversations, failed renames, and unsupported persistent
configuration mutations are blocking issues. Recorded absolute paths are compared
lexically in their original platform's path syntax, never opened on the
inspection machine.

The source checks use recorded copy outcomes and historical indexing
manifests. The final managed source inventory and content hashes must agree
with the additive history. Original external paths are provenance, not
locations to reopen. Recorded folder selections and collision-adjusted
managed paths remain available in the timeline. The original source tree
need not be accessible on the inspection machine. Incidental regular
`.DS_Store` files not present in the recorded source inventory are ignored
by validation and replay verification. Links, nonregular entries, missing
recorded files and all other unexpected files remain subject to the existing
checks. No metadata files are removed from the workspace. Final file
comparisons use the same policy. Reference-publication receipts omit
regular `.DS_Store` files from their artifact fingerprints.

Conversation identities, branch prefixes, saved question/checkpoint
identities and final saved content hashes are checked against the operation
history, including archived state. Question settings and interactive proposals
and responses are correlated with their core turns. A failed outer request
with a committed checkpoint has the distinct status `committed_with_error`;
it remains a blocking reference issue but its durable effect is not erased
from the candidate history. Feedback mutations are checked against their
recorded revisions and final authoritative state.

[What KíLín remembers](about_the_chat.md#what-is-remembered) is followed from
step to step: the messages that asked for it, and every click that changed it.
The saved file must be the result, word for word.

Recorded explicit settings are interpreted using the original displayed
values or submitted request, not the current package defaults. Saved profile
settings and behavior revisions are checked against historical configuration
records. No historical configuration is rewritten; new replays use the current
creation defaults and report configuration differences normally.

The [seed](model_management.md#seeds-of-projects-and-turns) recorded with every
question must be the one that was saved with its answer, and every conversation
must have the number that it was created with.

A [regenerated answer](answering_pipeline.md#regenerating-the-last-answer) is a
command of its own, `regenerate`, with everything that a question has. Its
request, the core turn and the saved turn must name the same replaced answer.
This has to be the last one of the conversation, to the same question. The marks
of the question must have moved to the new turn. A refused attempt, or marks that
could not be copied, make the recording unsuitable as a reference. Recordings
without regenerated answers stay valid as they are.

A question [about the chat](about_the_chat.md#questions-about-the-chat) can be
asked for the documents instead (`Recorder.ask(..., from_documents=True)`). Its
request, the core turn and the saved turn must agree on this.

A `save_llm_settings` operation is reconstructed from the existing
`project.llm_settings.changed` event after an atomic replacement of one
model/backend/mode's sparse override record. The before/after records must
agree with the chronological state, each subsequent question's saved
settings snapshot, reopened configurations and final `llm_settings.json`.
An unchanged save emits no event and adds no operation. Resetting a record
removes its explicit values, not the inherited recommendations. Replay uses
the normal core writer on the replay workspace, never the historical
absolute settings path. Inspection does not load model metadata or weights.
All other unsupported persistent setting mutations remain blocking issues.

Committed incomplete model responses retain the normal `ask` operation and
`completed` command status. Validation correlates a direct
`generation.incomplete` observation with the saved turn's `completion`
metadata and checks tool-level partial/incomplete metadata against the
saved tool result. Missing checkpoints, failed or cancelled commands remain
invalid. Replay regenerates the question once under the ordinary generation
policies; it does not force the same termination outcome. Comparison reports
the actual completion and finish reasons, including improvements or
regressions in completion. Incomplete display turns remain excluded from
successful model history by the ordinary answering pipeline.

Python, platform and installed-package differences are reported as warnings;
no model availability or inference-quality check is performed.

### Manual source mutations

A prepared session detects changes made directly to its managed sources
on open and before a question. Content or semantic changes detected through
automatic synchronization emit the project event
`source.synchronization.external`, with its reason, available previous and
new content/semantic identities, and index delta. Turn parameters include
`source_index_generation`. Index and lifecycle failures remain separately
diagnosed. A hash-equal metadata touch does not create an external-change
event or change the index generation.

The strict replay validator reports `source.history.external` when these
events are present. It cannot reconstruct arbitrary manually replaced or
deleted historical bytes from the final source tree. It does not interpret
a manual change as a recorded import or invent historical contents. Ordinary
recorded additive imports and unchanged questions keep their existing replay
policy. Preserve an independent source snapshot if exact historical
reproduction is necessary.

## Replaying a reference

Keep the experiments in a separate repository (for example,
`my_system_tests`), with original and replay workspaces at the same level so
both can be opened in the ordinary GUI. Notebooks and the comparison
reports also belong in that repository. The replay implementation itself
belongs to KíLín; it does not require an experiment repository to be initialized
as a Git repository.

```text
my_system_tests/
    run_all.ipynb
    workspaces/
        010_literature_original/
        010_literature_replay/    # created by replay()
        010_literature.ipynb
        010_literature_comparison.json
        010_literature_comparison.md
        020_code_original/
        020_code_replay/
        020_code.ipynb
```

From a notebook in `workspaces/`:

```python
from kilin.system_testing import Experiment, ReplayError

experiment = Experiment("010_literature_original")
report = experiment.validate()
report.raise_for_errors()

result = experiment.replay(
    progress=lambda i, n, op: print(i, n, op.kind)
)
print(result.workspace, result.operation_count, result.validation.valid)
for difference in result.differences:
    print(difference.sequence, difference.field)
    print("original:", difference.original)
    print("replayed:", difference.replayed)
```

`replay()` validates again before any execution. An optional `destination`
argument selects another absent sibling directory. By default the suffix
`_original` is replaced with `_replay`, or `_replay` is appended. Existing
paths, including empty directories, symbolic links and junctions, are
refused. Trace and artifact readers also reject nonportable or escaping
managed child paths and do not descend into linked directories. Move or
remove an earlier replay yourself before running another. The package never
automatically replaces or deletes a workspace.

### Diagnostic interaction replay

Use the managed API to investigate later operations after a changed local
model confirmation:

```python
action = experiment.run_replay(existing_replay="archive",
                               interaction_policy="diagnostic")
comparison = experiment.compare()
```

The default interaction policy remains `"strict"`. Diagnostic mode explicitly
authorizes Continue for unmatched model plans and records unconsumed
historical responses. If the user chose the quick answer in the recorded plan
of the same tool, it chooses the quick answer again: the plan's scope or
wording changed, not the user's choice. An intervention abandons the remaining
recorded responses for that question; these are never reused for another prompt.

Diagnostic mode also selects a recorded option whose label changed only in
its trailing parenthesized annotation, such as a document's reason:
`tiunn26braph2.pdf (best match for the question)` is selected as
`tiunn26braph2.pdf (in this project)` when that is the one live option with
the name `tiunn26braph2.pdf`. Only the last trailing group is dropped, so
`Smith (2020).pdf` and `Smith (2021).pdf` remain different names. The
selection is recorded as an intervention with both labels. The user's
decision is unchanged, so the question's remaining recorded responses are
kept. Strict replay still requires the exact label.

Unexpected network plans, other unmatched option questions, protocol errors,
source/state mismatches and invalid recordings still stop execution.
No turn is skipped or fabricated; all existing turn-identity and lifecycle
checks remain mandatory. A failed replay is retained as before.

A managed replay receipt records the mode, original sequence, abandoned
proposals and decisions (for a renamed option, the consumed proposal and
decision), live prompt, synthetic response and reason for
each intervention. Comparison relaxes semantic-response matching only at
those question sequences and only when both recording prefixes exactly
match the verified diagnostic receipt. A fully aligned diagnostic
comparison has status `diagnostic`, not `complete`; it cannot certify strict
release acceptance. Use a fresh strict replay for release verification.

### Semantic source organization

Complete recordings require creation and lifecycle observations, accepted
revision/digest and question-start semantic identity. Executed semantic
commands (inspect, preview, apply, initialize and reconcile) require
correlated requests and outcomes, including explicit edits. Validation
verifies their chronological chain, validates
explicit edits with the core's pure transformations, checks recorded automatic
relationship deltas against the proposal and requires the final saved
[semantic source organization](source_manifest.md) to match its recorded state.
Physical indexing manifests remain separate. A direct core mutation without a
correlated replayable command, missing or externally replaced metadata,
incomplete preview linkage, stale question identity, or unrecorded mutation
blocks validation. Recordings without the current semantic command protocol
are rejected, even for empty workspaces or unchanged default roles. A saved
manifest or core reconciliation history alone cannot establish a replayable
semantic history.

Replay executes semantic commands through the ordinary headless engine. It
rebinds preview requests to the actual replay revision and digest and uses the
new single-use preview token for the corresponding apply. It never copies the
final reference manifest, trusts a historical token, or imports later files
before their recorded availability. Inherited project-type defaults and
accepted detector identities are resolved in the new environment. Explicit
historical edits, declarations, mappings and adoption requests are preserved;
a command that no longer succeeds stops replay and retains the partial
workspace. Initialization of an already initialized manifest is replayable as
a no-op; external deletion of metadata is not a supported replay input.
Physical source history is still additive: replacement, detachment and removal
remain unsupported.

Comparison reports include semantic snapshots and bound source-view scope,
policy, group membership and coverage observations, including at questions.
Changed inherited policies, discovery results and physical index generation
are reported as differences rather than silently normalized. Preview tokens,
command IDs and relocated project paths are not semantic inputs. Unavailable
observations are not treated as equal. The first observed divergence may be a
semantic observation; this is not a causal claim.

### Execution and settings

Replay calls the synchronous `ChatEngine` commands used by the ordinary
frontend. It does not launch the desktop GUI. This is real execution, not a
simulation: models must be available according to the current environment
and the project settings; retrieval, routing, answering, tool calls, and
persistence run normally. Tools producing PDFs may initialize the ordinary
offscreen Qt report renderer. Recorded, compatible approvals for online
reference lookup may also result in ordinary network requests. Replay does
not force offline mode or install missing models outside the normal policies.
Only replay trusted reference workspaces, and review their operations before
execution if they contain network approvals or downloads.

Run the notebook from the common parent directory, not from a workspace
containing `profile.ini`. The existing GUI defaults command can consult a
profile in the working directory even when requesting new-project defaults;
replay refuses that situation before creating a workspace.

The original project type is retained. Inherited creation settings and
inherited per-question settings use current defaults. Explicit historical
settings are supplied as overrides. The original submitted form's fields
are retained, including partial backend mappings. Effort and search-depth
choices are reapplied to the current configuration. Effective profile,
behavior, tool, model and question settings are compared with the recorded
values, not forced to match them. If a changed policy makes an original
operation impossible, replay stops rather than silently changing that policy.

The original managed source copies supply all source bytes. Copy outcomes
identify the collision-adjusted managed names and selected files; later files
are imported only at their recorded operation. Replayed source inventories
and hashes must agree with the recorded historical manifests. Original
external source paths are never opened. The final retained folder snapshot
can expose future file names to source-change previews earlier than in the
original, but not to the managed source index before import. No-effect
requests for unretained external inputs can be omitted with an explicit
reported difference. A source command with no identifiable retained input
cannot be reproduced and is rejected. Do not include irrelevant, unretained
sources in reference commands.

Every question gets the seed that was saved with the original answer, whatever
chose it then, and the replayed project gets the seed of the original one. A
replay in the same environment therefore repeats sampled answers too, as long
as the program sends the same prompts.

A regenerated answer replaces the corresponding answer of the replay, with the
recorded settings and seed. The replay does not ask again whether the answer can
differ. What the check of this version finds is recorded and compared.

A question about the chat is answered again from the turns of the replay, so its quotes
change if the answers before it do. A transcript lists the quoted questions by their
turn numbers.

The replay remembers what its own messages ask for, and repeats the clicks of the
recording for the corresponding messages. A sentence that was remembered from an
answer is the one of the new answer. If the recognition has changed, so that
a message is remembered in another way, the first click on it can stop the replay.

Every question is executed in the mapped conversation with its recorded
inputs. New conversation and turn IDs are allocated normally; branch
prefixes must consist of the corresponding replayed turns. Explicit names,
feedback, exclusions, chats that are kept out of the project overview, changes
of what KíLín remembers, memory synchronization, archive operations, selection,
reset, project reopenings and card regeneration are replayed through the
same engine. Replay calls the engine reset operation directly rather than
through the desktop command loop. It creates and selects a new registered
empty conversation, leaving the previous conversation selectable; it does
not invoke `RAGSession.reset()`. A validated project rename is replayed through
the normal close and explicit resume commands, restoring the mapped active
conversation without renaming the replay directory. Normal resume can also emit a
source-change diagnostic that the original internal reopening did not emit.
The relocation provenance and this normalization are reported separately
from effective settings differences. Automatic titles, answers, index files,
cards, templates and outputs are produced afresh; they are not copied from
the reference.

### Interactions and failure

Only responses actually requested from the original user are replayed.
Option responses require the same question and a unique matching label in
the live choices; the original numeric position is not reused. An option
reordering or other option-list difference is recorded. Diagnostic replay
can also select an option whose annotation alone changed (see
[Diagnostic interaction replay](#diagnostic-interaction-replay)).
Confirmation plans must retain their tool, action, scope, and semantic
details, including the meaning of quick mode when selected. Ordinary
model-work counts may differ and are reported. Network approvals additionally
require matching work counts. Timing estimates are not replay inputs. An
unexpected, missing, cancelled, or ambiguous interaction stops the run; there
is no fallback choice, retry, or new approval inferred from a changed model
response.

`ReplayResult` contains the closed replay workspace path, completed operation
count, original-to-replay conversation IDs and turn UUIDs, observed
`ReplayDifference` records, and an independent validation report for the new
workspace. The replay must itself validate and contain the same sequence of
command kinds. Differences in regenerated answers are not replay failures;
answer comparison is a separate concern. The returned mappings allow later
comparison to align branches and messages without relying on generated IDs.

On divergence, `ReplayError` gives the original operation sequence (if
known), the count of successfully checked operations, the destination path,
observed differences, and final validation when available. The partial replay
is closed if possible and retained for diagnosis; it is never presented as a
successful replay. Invalid original recordings raise `InvalidRecordingError`
before replay. Destination conflicts are rejected before execution.

## Repeating single questions

A complete replay is the test that decides. It takes long, though, and after
the first changed answer all later questions of the chat have another history.
`repeat_question()` asks one recorded question by itself, for example while you
change the code that it uses:

```python
experiment = Experiment("260_long_chat_original")
outcome = experiment.repeat_question(17)
print(outcome.status, outcome.first_difference)
```

`repeat_questions()` does this with all questions of the recording, or with the
numbers that you give it. The numbers are those of the transcripts, from 1. A
regenerated answer counts as a question.

```python
from kilin.system_testing.questions import repeat_report

print(repeat_report(experiment.repeat_questions()))
```

| Outcome | Meaning |
| --- | --- |
| `same` | The new answer equals the recorded one exactly |
| `different` | It does not |
| `refused` | The question cannot be asked by itself; `reason` says why |
| `failed` | It got no answer, for example because a tool asked something else than in the recording; `reason` holds the error |

`first_difference` tells where both executions began to differ: a setting, an
excerpt, a prompt, a reply. It can be there although the answers are the same.
`comparison` holds all observations in the form of
[a comparison report](#comparing-recorded-workspaces).

**What a question finds.** Each question runs in a temporary copy of the
workspace, with KíLín's ordinary engine and the real models. Before it starts,
the copy is put back to the moment before the question:

- the chats that existed then, with their names and their turns up to that
  moment. Conversation memory therefore finds the same earlier turns;
- the ratings of messages and the messages left out of the memory;
- the chats that are kept out of the project overview;
- everything that KíLín was asked to remember until then and that still held;
- the settings of the project and of the models, and the chat model that was
  loaded;
- the generated files. A report of the same question gets the same name again.

The question gets the seed, the settings, the approved plans and the choices of
the recording. The recording itself is only read, and the copy is deleted.

**What it does not show.**

- A question is refused if files were imported, the organization of the sources
  was changed, or other source cards were made after it: the copy has the
  sources of the end. Only a replay can test it.
- Every question gets the recorded history. What a changed answer does to the
  questions after it, only a replay shows.
- Each question opens the project again and loads the models. For all questions
  of a recording, this takes longer than a replay.

By default the interaction policy is `diagnostic`, so that a changed plan of a
tool is a difference and not a failure (see
[Diagnostic interaction replay](#diagnostic-interaction-replay)).

## Comparing recorded workspaces

Once the replay exists, comparison can run independently, including from a
fresh process using the current package. It does not require a `ReplayResult`,
load the original answering model, or issue another question:

```python
from kilin.system_testing import Experiment

experiment = Experiment("010_literature_original")
comparison = experiment.compare()
comparison.display()
paths = comparison.save()
print(paths)
```

`destination` optionally selects another sibling replay. Both workspaces
must remain closed and stable throughout comparison. Validation errors are
included in the report, and an invalid or missing replay is not treated as
an empty successful run. No command pairs are inferred from invalid records.
When both recordings validate but their operations diverge, only the
unambiguous common prefix is paired. Matching uses recorded requests,
source effects, conversation/turn identities, branch prefixes, and semantic
user interactions, never answer similarity. A historical override may become
identical to a new default: its submitted value must still be preserved,
while the changed provenance remains observable. `comparison.complete`
means the full valid command histories align, not that their outputs match
or that every metric is available.

`comparison.data` is a JSON-compatible snapshot with `format_version`
(currently 2), `original`, `replayed`, `alignment`, `summary`, `operations`,
`final_state`, `embedding_evaluation`, `files`, and `report_issues`. The
workspace sections include validation issues, recorded model/environment
provenance, command counts, final catalogs, and token coverage. Alignment
includes the mapped conversation IDs and turn UUIDs and any unmatched
command suffixes. Each operation retains intermediate stage observations,
source manifests and settings differences. Each matched committed question
is counted once, including when its turn is inherited in multiple branches.
A `regenerate` operation also has `regeneration`: for both sides, whether the
earlier answer depended on chance or on the user, which settings differed from
it, and which marks of the question were kept. A question has `remembered`: what
KíLín was asked to remember with it, what the answer was given of the list, and
whether both are the same. The conversations of `final_state` tell in
`remembered_equal` whether the same holds in them at the end. A sentence that was
remembered from an answer may have other words.

### Metrics and coverage

- Text: exact saved equality, normalized visible equality and multiset
  token F1 (Dice overlap of words and punctuation). Normalization removes
  model thinking blocks, applies Unicode NFC and collapses whitespace, but
  retains case, punctuation and numbered citations. Empty pairs are not
  assigned an invented similarity.
- Evidence and resolved citations: three set Jaccard similarities are
  reported independently. Structural agreement compares managed relative
  paths, exact text SHA-256, line coordinates, symbol, section, cell, page
  and kind. Missing metadata is not inferred or wildcarded. Content
  agreement compares only managed relative path and exact text hash;
  repeated identical text in the same file may collapse into one item.
  Source agreement compares only managed relative paths. Empty unions
  are unavailable; one empty side and one nonempty side give zero.
  Matching content does not establish matching physical locations.
  `jaccard`, rank-prefix overlap and mean absolute rank displacement use
  the identity without page and kind. Scores and generated chunk identifiers
  are excluded. Source-only rankings have unavailable structural and content
  metrics. Ranking occurrences are paired by channel and ordinal, not assumed
  to describe identical searches.
- Citations: numbered bracket citations are resolved against each saved
  evidence list, so renumbering alone does not imply changed evidence. The
  parser reports unresolved references and is syntactic; it does not check
  whether cited evidence supports a claim or whether a bracketed number in
  code is a citation.
- Execution: recorded intents, tools, interaction proposals and decisions,
  model-call provenance and available exact-text artifact metrics, event
  counts, status, and durations. Only recorded token counts are used. Saved
  turn totals and traced chat-call totals are separate observations, not
  additive. Generated titles and diagnostics outside command intervals are
  also retained. Nested inclusive timings are not a wall-time breakdown.
  Cross-logger command timing uses recorded UTC boundaries when no matching
  outer span duration is available.
- Files: final regular files in `sources`, `templates` and `outputs` are
  compared by relative path, size and SHA-256. Added, removed and changed
  files are distinguished. Byte changes in generated files are not semantic
  differences; indexes are neither copied nor judged by their bytes.

Unavailable measurements are `None` in Python and `null` in JSON. Means
include only available measurements and report available and total counts.
Neither an empty evidence union nor a missing trace field is replaced by
zero. Malformed optional diagnostic numbers are reported as unavailable.
No composite quality score, pass threshold, LLM judge, or correctness verdict
is computed.

### First observed divergence

The comparison reports the earliest observed difference among aligned model
calls, effective settings, plugin identities, context, retrieval rankings,
saved evidence and answers. The diagnostic uses the original recording's
sequence order, with the corresponding replay sequence where available.
Plugin identity changes are located at their recorded project-opening,
turn-settings or tool-execution boundary. Unknown, invalid and one-sided
plugin observations are unavailable identity comparisons, not evidence of
changed implementation. Equal normalized prompts
are not equal exact model inputs. Output changes with identical zero- or
nonzero-temperature inputs are distinguished from output changes with
unverified or changed inputs. Unlocalized changes and unavailable metrics
remain explicit. Later changed question numbers are possible downstream
observations, not evidence of causality. Unmatched operations, timing and
final file inventories are covered by the existing independent diagnostics.
Supported-format reports remain readable without this optional field.

### Context, tool coverage and independent inspection

Each side's independent event inventory and saved-question observations are
retained even without alignment. The supported comparison report format
is 2 and requires independent event counts reconciling with each side's
event total. These counts are not inferred from aligned stages or
outside-command observations. Regenerate unsupported or incomplete reports
using the current comparison implementation; the loader rejects unsupported
formats rather than migrating them in place. Unverified saved text from an
invalid recording is labeled as such; unmatched questions do not contribute
to paired metrics. Aligned history selections resolve branch-local turn
numbers through validated saved prefixes and the reconstructed identity
map. Memory inventories compare mapped turn/role identities and origins
without regard to inventory order; retrieval order, content fingerprints,
priorities and scores remain separate. Missing observations and unknown identities are unavailable, not
empty selections.

In addition to raw rendered prompts, structured-input comparisons normalize
only corroborated memory headers in the final user message. Headers must
agree with the selected-memory record's label, role and deterministic
prompt-local turn label. The label is mapped to the recorded identity for
diagnostics. Ordinary question text and memory content remain unchanged.
Obsolete, ambiguous or uncorroborated headers are unavailable. Neither model
input nor trace data are changed; raw rendered-prompt comparison still uses
the actual input.

Functional tool-summary comparisons separate known elapsed-time and plan-time
fields. Explicit incomplete or invalid outcomes remain visible even when
both sides fail identically. Unreported completion is not proof of success.

Closed GUI inspection after replay can append open, select and close commands.
A validated suffix consisting solely of such sessions without source changes
is annotated as inspection-only if the replay matches the preceding prefix.
Strict alignment remains divergent; substantive changes and failed commands
never qualify. A fresh replay reproduces the entire valid history.

### Effective model settings, outcome transitions and performance

Each paired model call retains the recorded backend, device, model source,
recognized Hugging Face snapshot revision, effective generation settings
(including suppression fields), template settings, thinking flag, token
counts, count coverage, native termination reason, and LLM outcome. Exact
model-output metrics and hashes use `02_raw_generated_text`, not the
normalized `01_generated_answer` section. A paired terminal event may have
no decoded text, and then no exact output, or only partial usage. Comparisons
are by enclosing stage and occurrence, not by semantic equivalence. Snapshot
revisions are recognized lexically in the matching repository cache path.
Unversioned local model paths do not establish revision identity; no model
files are opened.

`summary.model_reproducibility` counts input calls and unpaired inputs in
matched commands. Each equality statistic has `equal`, `available` and
`total` counts. Conditional categories require equal recorded model identity,
effective settings, exact rendered prompt and input-token count. Metadata-
normalized structured prompts are reported separately and never used to
qualify exact-input reproducibility. For zero and nonzero temperatures the
report records `identical_inputs`, `available_outputs` and `equal_outputs`.
Missing, ambiguous or incomplete input metadata cannot qualify. Explicitly
failed, cancelled or rejected LLM outcomes do not qualify for conditional
output metrics, although their available raw text remains inspectable.
Equal output
text is not proof of answer correctness or a universal determinism guarantee.

Tool outcomes are `complete`, `incomplete`, `unknown` or `not_applicable`.
An absent tool summary with no recorded tool start is not applicable; absence
of a completion flag in a returned tool is unknown. Explicit validation
failure, incomplete items or recorded incomplete completion takes precedence
over a nominal success. Completion of a trace span or existence of a filename
alone does not demonstrate success. The paired `transition` describes a
reproduced completion/limitation, potential regression, possible improvement,
changed outcome or unavailable comparison. Historical generator hints remain
reference observations. Saved output paths are observations; the independent
final file inventories retain their actual hashes and presence.

The `performance` section covers each independently valid full workspace,
including overhead outside matched commands. Categories select corroborated
recorded spans for project initialization, indexing, model loading, retrieval
and embeddings, model inference, and question duration. Intervals within each
category and logger clock domain are merged to avoid counting nested spans
more than once. Categories overlap and are not additive; measurements are
reported with span coverage and no automatic performance thresholds. The
recorded output-event generation duration is used when the duplicate detail
is omitted. Generation and reply throughput use measured generated-token
counts from either MLX (`generated_tokens`) or PyTorch
(`generated_token_ids`) with positive corresponding durations, as a ratio
of total covered tokens to total covered time. Estimated counts (including
`retokenized_decoded_text`), unknown count sources, explicitly partial count
coverage and missing measurements are excluded from these rates. Recorded
output-token totals can still include estimated counts and observed partial
prefixes. Neither rate is necessarily decoding-only
throughput. Missing samples remain unavailable. Hardware/cache conditions
are not controlled by these observations.

### Optional embedding evaluation

For semantic answer comparison, explicitly choose a local or already cached
embedding model, and preferably pin its revision for repeated experiments:

```python
comparison = experiment.compare(
    embedding_model="your/local-or-cached-embedding-model",
    embedding_backend="auto",
    embedding_revision=None,
)
comparison.display()
comparison.save(overwrite=True)
```

A single evaluator instance embeds both normalized visible answers and is
closed after use. Cosine similarity is reported in [-1, 1]. The evaluator
uses the same model on both sides regardless of their original embedding
settings. The evaluation model, backend, requested revision and resolved
source are reported when available. Downloads, retries and fallback models
are not requested. Model loading or embedding errors leave the metric
unavailable with an explanation. No additional answer-generation calls are
made. With `embedding_model=None` (the default), no model is loaded.

### Reports and batch execution

`display()` renders Markdown in a notebook or prints it in a terminal.
`save()` writes `<experiment>_comparison.json` and
`<experiment>_comparison.md` beside the workspaces, removing the original's
`_original` suffix. Existing regular report files are replaced only with
`overwrite=True`. This flag applies to reports, not replay workspaces.
Each report file is published atomically, but the pair is not a filesystem
transaction. The JSON report contains saved answers and potentially
sensitive trace observations; keep it with the private experiment data.

A root-level batch notebook can enumerate `workspaces/*_original` and
compare each independently. Leave replay disabled unless explicitly
requested, never automatically delete an existing replay, and collect errors
per experiment so a divergent run does not suppress unrelated comparisons.

### Native sampling observations

Model-call comparisons retain requested, resolved, and provenance records
separately from the active `generation` dictionary. Differences in inactive
filters or seeds at temperature zero do not establish a difference in active
sampling settings; nonneutral penalties remain part of that comparison. The
active dictionary describes managed controls, not all native model
configuration, accelerator state, or effective kernel behavior. Application
replay still reexecutes the recorded operation; it does not reconstruct
arbitrary Python-only sampling overrides or historical native RNG states.
Recorded project-local advanced override changes can be replayed through the
supported project settings commands described above.

Each question lists the seed of both answers. A matching seed is not a
guarantee of identical generated output.

## Limits and ownership

Inspection assumes a stable, closed workspace. It does not acquire a writer
lock, so it creates no lock companions, nor does it make an atomic snapshot
of a concurrently changing directory. Copying or reading files can affect
filesystem access times; no workspace file contents are changed by inspection.
Only retained recording evidence is validated. It is not a cryptographic
attestation of all past actions: unrecorded actions or changes restored before
inspection cannot always be detected. Templates and generated outputs do not
have a complete historical mutation inventory, so the preparation protocol
prohibits manual changes. Validation does not authenticate the producer or
certify answer quality, verify real-model availability, or compare generated
indexes or outputs. A valid report establishes the checked recording
contracts, not deterministic reproducibility of model inference.

Replay assumes the original remains closed and unchanged throughout the run.
It does not hold a lock on the reference and must not be used with concurrent
writers. Environment and real-model availability remain the researcher's
responsibility. Replay establishes that the recorded operations and their
required durable effects were reproduced, not that regenerated model outputs
are identical or correct. Comparison is a separate read-only operation and never executes replay.

The [module map](module_map.md) lists the package modules and their tests.

## Managed replay and reference publication

The low-level `Experiment.replay()` requires an absent destination.
Use the managed API to make the policy for an existing replay explicit:

```python
from kilin.system_testing import Experiment

experiment = Experiment("workspaces/010_original")
action = experiment.run_replay(existing_replay="archive")
print(action.status, action.archived_workspace, action.error)
```

The original must validate before applying the requested replay policy.
`retain` (the default) leaves an existing replay unchanged and inspects its
recorded execution provenance without executing another replay or checking
live plugin eligibility. `archive` establishes plugin eligibility before
moving an existing replay into a unique directory under `_replay_archive`
outside workspace discovery and executing a fresh replay. `error` refuses
an existing replay. An archive uses a same-filesystem rename, not
copy-and-delete. A failed replay preserves the previous archive and any
partial new recording. No policy overwrites an original. A nonstandard
archive directory must be separate from the workspace discovery directory,
and only directories with the `_replay` suffix can be archived. Close both
projects before invoking this API.

A `ManagedReplay` distinguishes a completed execution, retained recording,
and failed action. A `retained` action status does not certify recording
validity or equivalence to the original. Inspect validation and comparison
results independently. Only a successful fresh execution writes an exclusive
`logs/system_testing_execution.json` receipt, containing the recorded input
and output trace fingerprints, package content digest, available Git revision
and dirty status, Python/platform information, and UTC execution bounds.
Model identities and resolved revisions remain in the recorded trace model
observations. A missing receipt is reported as unavailable; the
inspection machine's environment is never attributed to a retained replay.
Failure to publish provenance is reported separately from replay completion.
Receipts are local integrity observations, not cryptographic attestations of
which process executed the code or protection from a malicious editor.

Generators can publish an optional sibling `<stem>_reference.json` receipt:

```python
from kilin.system_testing import publish_receipt, inspect_receipt

report = experiment.validate()
report.raise_for_errors()
publish_receipt(experiment.workspace, report, coverage=[])
print(inspect_receipt(experiment.workspace, report))
```

Publish only after the reference is complete and closed. The receipt records
the original event prefix, command count, managed source/template/output
hashes and generator coverage observations. It is never rewritten by an
ordinary replay or inspection. Later closed GUI inspection may extend the
trace without modifying the published prefix or managed files. It may also use
a later KíLín, whose effective defaults differ: at the end of a recording, the
settings of sessions that only open the project, select chats and close it are
not compared with those of the reference. The saved files still are. Additional
substantive commands are reported as an extension; changed prefix or file
contents are reported separately. These observations do not override the
recording validator or block intentionally extended valid references.
A reference without a receipt, such as one recorded by hand, can be used, too.

Comparison reports include `reference_publication` and `replay_execution`
observations, including whether the recorded input matches the current
reference exactly or only a historical prefix. These receipts do not
replace structural validation or strict
command alignment. No historical environment is inferred when it was not
recorded. The optional receipt does not fingerprint every workspace file or
detect changes that have been restored before inspection.


## Scripted references and notebook batch workflows

KíLín owns the recording, validation, replay, comparison and analysis
interfaces, the packaged notebook templates, and the
[transcripts and run bundles](#a-test-suite-of-your-own). The experimental
repository owns trusted experiment recipes, local source fixtures, reference
and replay workspaces, and experimental results. Comparison reports use format 2;
reference-publication and replay-execution receipts are independently
versioned and each currently uses format 1.

- `kilin.system_testing.generation` provides `Recorder`,
  `generate_reference`, `check_output` and `reference_overview`. Recipes
  supply a trusted function receiving the recorder, explicit project
  settings, the expected operation sequence, and a coverage callback.
  Staging occurs in `_recordings/` beside `workspaces/`, outside normal GUI
  discovery. Successful closed recordings are validated before publication
  and receive a reference receipt. Failed staging recordings remain for
  diagnosis. Existing originals, replays and receipts are protected.
  Scripted interactions allow only explicitly approved local plans and
  uniquely matching option labels. Recipe hints are coverage observations,
  not scientific judgments. The adapter uses the ordinary engine and does
  not change answer generation, retrieval, routing or tool behavior.
  `Recorder.save_llm_settings(model_id, backend, thinking, values)` records
  a complete sparse override replacement for an open project, including
  an unloaded model. An empty dictionary resets that mode; omitted keys
  inherit defaults. Include `save_llm_settings` in the expected operation
  sequence only when a record actually changes. `Recorder.ask(...,
  expected_completion="incomplete")` can assert a deterministic incomplete
  result in a recipe. Other accepted expectations are `"partial"` and
  `"complete"` (no explicit incompletion recorded, not a correctness
  verdict). Omit the expectation for stochastic experiments; observed
  completion metadata is retained in the recipe results and overview.
  `Recorder.regenerate(label, ...)` replaces the last answer of the active
  chat, with the options of `ask`, and is the operation `regenerate`.
- `kilin.system_testing.batch` provides `discover_originals`, `run_batch`,
  `load_snapshot`, `collect_issues`, `group_issues` and `save_batch_summary`.
  It manages replay through `Experiment.run_replay`, compares each pair
  once, and supplies that same snapshot to generated comparison and answer
  notebooks. The caller controls the replay policy, report overwrite,
  notebook refresh and optional evaluation model. Templates are packaged
  resources in `kilin/system_testing/_notebooks/`; only these templates
  are executed automatically. Local template copies are not required or
  consulted. Historical snapshots are explicitly
  distinguished from current comparisons; failures do not silently fall
  back to stale data.
- `kilin.system_testing.analysis` presents comparison snapshots as escaped
  HTML and Markdown. It includes answer and operation explorers, batch
  summaries, event inventories, and optional exact local trace text
  verified against its recorded hashes. Use `discover_reports(directory)`
  to load existing direct `*_comparison.json` reports without replaying
  experiments. It returns separate mappings of validated snapshots and
  read or validation errors, keyed by experiment stem. Optional local event
  details and exact-text lookups use the same trace decoder and reference
  verification as validation and replay. Each workspace is decoded once per
  render, across conversations. Local decoding issues remain visible, including
  issues in incomplete standalone recordings. Event details with decoding
  failures are labelled unverified; they may contain independently expanded
  fields and are not claimed to be either raw or fully verified data.
  Original trace files are unchanged. Rendering does not load models,
  revalidate a saved report, or change its metrics.

### Release verification

A release check is a comparison between a fixed reference collection and
replays generated by the current implementation. Set the existing-replay
policy to `archive` for fresh replays; retaining or comparing saved
workspaces is useful for diagnostic inspection but does not constitute a
fresh replay. No longitudinal benchmark or automatic release verdict is
produced.

The batch dashboard separates execution status, paired measurement
coverage, behavioral agreement and tool-outcome transitions. A complete
comparison may still contain review findings. Blocking recording, replay,
alignment, comparison and requested artifact failures are critical;
intermediate failed stages in otherwise valid matched commands, incomplete
tool outcomes, unresolved citations, other remembered things and configuration
or behavior changes require review. Ordinary text differences, known relocation differences,
nonzero-temperature variation with identical recorded inputs and historical
generator hints are informational. A reproduced limitation is not evidence
of a new regression, and an incomplete-to-complete transition is not proof
of scientific improvement.

Aggregate agreement counts sum observed numerators and denominators, not
experiment-level percentages. Each metric includes available observation
counts and snapshot coverage. Current-invocation aggregates exclude saved
comparison snapshots; partial comparisons retain their measured common
prefix without implying complete execution. A report-only dashboard labels
its observations as saved. Missing observations are never assumed equal.

Event-count differences are attributed to aligned operations when the
stage counts reconcile with the independent workspace inventories. The
remaining differences are reported outside matched commands. When the
attribution is unavailable, only reconciled workspace totals are reported.
Related observations are grouped by aligned operation and diagnostic
category, retaining every underlying observation, including independent
recording-side sequences. Grouping does not establish causation. The answer
explorer's difference filter includes identical answers with incomplete
outcomes, citation problems or execution differences; timing alone is not
a behavioral difference.

For example, in a separate experiment repository with `workspaces/` and
one batch notebook:

```python
from pathlib import Path
from kilin.system_testing.batch import discover_originals, run_batch
from kilin.system_testing.analysis import batch_overview

root = Path.cwd()
reports, runs = run_batch(
    discover_originals(root / "workspaces"), root,
    run_replay=False, run_comparison=True, save_reports=True,
    overwrite_reports=True, save_visual_analysis=True,
    run_notebooks=False, refresh_notebooks=False,
)
html = batch_overview(reports, runs=runs)
```

The workflow modules do not add required installation dependencies. For
notebook creation and execution, install JupyterLab (or the corresponding
`nbformat`, `nbclient`, `jupyter_client` and `ipykernel` packages) in the
same Python environment as KíLín. These dependencies are imported only at
the notebook stages. `mistune` 3 is optional for formatted Markdown answers;
without it, answer text remains escaped. Normal system-testing imports do
not load Jupyter, a model backend or Qt. Generating and replaying actual
experiments still requires the configured KíLín backend and models.

## Plugin provenance and availability

Configuration snapshots record the project-type and configured tool
identities; tool spans record the selected implementation. The environment
receipt records the required plugin identities at fresh replay preflight.
Known changes in version, API/schema or content digest are environment
differences, not answer-quality assessments. An identity that a recording
gives as unknown stays unknown. Validation, inspection of a retained replay
and comparison do not import the original plugins. Fresh replay resolves the
current compatible requirements before creating a destination, loading models
or archiving a previous managed replay. It does not reconstruct historical
code.
See [the plugin API provenance contract](PLUGIN_API.md#system-testing-provenance-and-replay).


## Independent generation sweeps

A sweep uses the existing LLM call and trace interfaces rather than replaying
an entire workspace. It is an explicitly launched, sequential experiment.
It neither edits a project nor selects, retries or optimizes configurations
on behalf of the researcher. Compare one variable at a time where possible.
The [generation evaluation tutorial](../tutorials/230_evaluate_llm_generation.ipynb)
shows a small opt-in experiment using cached weights.

```python
from kilin.system_testing.sweep import run_generation_sweep

summary = run_generation_sweep(
    "new-experiment",  # must not already exist
    models={"local": {"model_id": "/path/to/cached/model", "backend": "mlx"}},
    questions={"addition": "What is 23 + 19? Return only the integer."},
    configurations={
        "thinking-06": {"thinking": True, "temperature": 0.6,
                        "max_new_tokens": 2048},
        "thinking-10": {"thinking": True, "temperature": 1.0,
                        "max_new_tokens": 2048},
    },
    seeds=(42, 43),
    allow_download=False,
    evaluator=lambda label, question, answer: answer.strip() == "42",
)
```

Use native temperatures, not project-standard temperature mappings. Models
must specify `mlx` or `torch`, and may pin a revision. All configurations
must explicitly specify temperature, thinking and output-token allowance
(`None` means Auto). Optional advanced settings must be supported by all
selected backends. Omitted sampling settings inherit the normal model policy;
set every relevant parameter explicitly for strict cross-model comparisons.
Seeds are a separate axis; `None` retains native randomness. A seed does not
make greedy decoding stochastic and cannot guarantee identical results
across hardware, versions, model revisions or backend implementations.

The runner validates the finite cross product before creating the destination
or loading weights. It loads one model at a time, closes it when done, and
supplies the same optional system message and independent question to every
case. Each planned case is attempted once. Failed model loads leave their
cases unrun, ordinary inference errors are recorded, and cancellation stops
the entire sweep. Trace I/O failure aborts rather than continuing an
unrecordable experiment. The destination must be a new directory in an
existing parent; files are never overwritten by the runner.

Retained files:

| File | Contents |
|---|---|
| `plan.json` | Explicit configurations, questions, seeds, environment and evaluator identity. |
| `loads.jsonl` | Loaded model identity, revision where known, device, timing and loading failures. |
| `runs.jsonl` | Flushed per-attempt records: raw text, result, requested/resolved/applied settings, sources, completion, timing, observed usage and quality score where available. |
| `traces/` | Ordinary inference and model-loading traces with referenced artifacts. |
| `status.json` | Finished or cancelled; absence means an interrupted run. |
| `summary.json` | Offline aggregation of recorded outcomes and planned denominators. |

A successful generation is not necessarily a correct answer. Repetition,
token exhaustion and unfinished thinking remain incomplete. Quality scores
are evaluated only for complete answers by an optional trusted local
callback; missing or failed assessments remain unscored. Retain the evaluator
source with the experiment if its identity alone is insufficient to
reproduce assessment. No LLM judge is invoked by the framework. For manual
assessment, keep a separate mapping of completed attempt numbers to human
scores (0–1) and supply it when summarizing:

```python
from kilin.system_testing.sweep import summarize_generation_sweep

# Read-only; human scores remain separate from evaluator scores.
# Only supply scores for completed recorded attempt numbers.
report = summarize_generation_sweep("new-experiment", manual_scores={1: 0.8})
```

Summaries distinguish planned, recorded and not-run cases, with completion
rate computed over recorded attempts (including failures/cancellation) and
`None` for empty groups. They report counts, means and population standard
deviations for measured values, including per-question variation over seeds.
Token counts of decoded thinking and final-answer segments are explicitly
retokenized estimates, not exact generated-token partitions. Total native
generated counts retain their source; observed usage may be incomplete on
errors or cancellation. Use the per-attempt records to inspect uncertainty,
quality, timing and reliability jointly, rather than ranking by a single
mean. Interruption leaves the plan, existing complete journal rows and trace
artifacts available; malformed journal records are rejected, not silently
repaired. A sweep does not resume automatically.

All recorded prompts and outputs are local, unredacted experiment data.
Review them before sharing. Neither an experiment nor a summary modifies
packaged model defaults. Use measured evidence and independent validation
before proposing a separate model-profile change.

## Related

[Trace architecture](trace_architecture.md),
[Conversation ownership](conversation_ownership.md),
[Answering lifecycle](answering_pipeline.md),
[Plugin API](PLUGIN_API.md), [Development](development.md).
