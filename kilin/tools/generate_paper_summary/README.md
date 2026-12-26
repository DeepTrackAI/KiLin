# `generate_paper_summary`

This tool converts one paper into a structured Markdown report using a
project-owned template. It reads a paper in parts, collects notes, writes
sections, checks their structure, length and numbers, and saves the report to
the project's `outputs/` directory. The model can still make factual errors:
validation checks structure, not scientific correctness.

Bibliography containers (`.bib` and `.bbl`) are excluded from paper
selection. Explicit saved-output operands retain their existing behavior.

## Selecting the source paper or a saved output

An explicitly named file in `outputs/` can be used as input to a new report.
The tool matches a **complete filename**, ignoring letter case, or a path
relative to `outputs/` (for example, `outputs/reports/notes.md` or
`reports/notes.md`). A shorter stem, an author name, or a filename embedded
inside another name does not select a saved report. If files in separate
subfolders have the same basename, specify their relative path. A request
naming multiple output files asks for one file rather than guessing.

Otherwise the shared indexed-source selector identifies the paper from its
filename, earlier conversation or retrieval evidence, asking when unclear.
This prevents `smith20_reference_check.md` in `outputs/` from being
mistaken for the indexed `smith20.pdf` just because the author/year matches.

There are two limited shortcuts for saved files:

- **"My paper"** (similar first-person wording, or a request mentioning
  **"outputs"**) can use a sole readable output when no indexed source or
  other file is explicitly named.
- **"This PDF"** can use a sole PDF in `outputs/` if the workspace contains
  no indexed sources and the request does not name another file. It does not
  treat a Markdown report as a PDF. If there are multiple saved PDFs, the
  user must name one.

"This paper" normally refers to the indexed paper under discussion; it does
not automatically select a generated report. Files in `outputs/` are never
indexed and are read only when explicitly selected by a tool.

## Bibliographic citations for Word and PDF papers

The report citation is assembled deterministically, without a model call.
A PDF provides its title and author through PDF metadata; `.docx` and
Word 97–2003 `.doc` use their stored document properties. The first
passages may provide a DOI or publication year. If there is no plausible
metadata title, the citation names the file and explicitly notes the
missing title rather than inventing bibliographic details. Reading Word
metadata does not require the other Word reader to be installed.

The tool is a self-contained package:

- `tool.py`: settings validation, resource declarations, and execution.
- `_configuration.py`: validates all packaged defaults at import time.
- `_report_template.py`: reads templates and checks generated reports with
  this tool's limits; the format, parser and checks are shared with the
  other report tools in `kilin/tools/_shared/report_templates.py`.
- `defaults.json`: default settings and private algorithm parameters.
- `templates/`: Markdown templates available for selective installation.

## Configuration and precedence

The `SETTINGS` section supplies defaults for the tool's
`SummarySettings`. The selected project-type intent's `tool` entry can
override the documented settings, and saved project-specific overrides take
precedence for exposed settings. Omitted keys retain the preceding layer's
value. See the [configuration policy](../../../docs/configuration.md#tool-configuration-and-resources).
Tool defaults are independent of `kilin_defaults.json`. The remaining
sections are tool-internal configuration, not per-intent or saved project
overrides.

All packaged values are validated before the tool is usable. Values are
read once per Python process; edits require restarting KíLín. No tool
uses the global README to define its settings.

## `SETTINGS` — project-type-overridable values

| Key | Default | Meaning and validation |
| --- | --- | --- |
| `TEMPLATE` | `research_briefing` | Default template ID when no format is named; a safe filename stem, without `.md` or directory separators, or `choose` for automatic selection of the only valid template or an explicit choice. |
| `PART_TOKENS` | 6000 | Approximate paper tokens read per model call; integer, 1000–16000. |
| `REPAIR_ATTEMPTS` | 1 | Allowed targeted revisions per nonconforming headline or section; integer, 0–4. |
| `MAX_MODEL_CALLS` | 20 | Limit on paper-reading parts; integer, 1–200. |
| `CONFIRMATION` | `when_large` | Confirmation policy: `always`, `when_large`, or `never`. |
| `LARGE_BATCHES` | 3 | Reading parts above which `when_large` requests confirmation; integer, 0–100. |

## `PAPER` — initial paper analysis

| Key | Default | Meaning and validation |
| --- | --- | --- |
| `BEGINNING_PASSAGES` | 3 | First passages searched for title, authors and publication metadata; positive integer. |
| `BEGINNING_CHARACTERS` | 1500 | Maximum characters inspected near the paper beginning; positive integer. |
| `ORGANISATION_WORDS` | 10 words | Lowercase terms distinguishing an authoring organization from a person (e.g. `consortium`, `laboratory`); nonempty list of distinct words. |

## `REFERENCES` — reference extraction

The reference list is split into entries by the shared, model-free
extractor in `kilin/tools/_shared/references.py`. This tool owns the
thresholds: the first five keys below are passed to it as
`REFERENCE_LAYOUT`, so other tools using the extractor keep their own
values. The tool passes the paper's file, so a PDF's reference list is
read again in column order when that layout corresponds to the indexed
bibliography and physical page content (two-column lists are otherwise
interleaved). An unmatched extraction never supplies an unindexed list.
Heading-free lists require recognizable bibliography structure and bounds
and support bracketed, full-stop and closing-parenthesis numbering.
Compact interior notes and supplementary links can be retained when
bounded by successive numbers in a clear bibliography. Following prose
and captions are not reference entries. Corroborated PDF article-number
page furniture is ignored without deleting unconfirmed numeric locators.
The lines that indexed passages overlap on are read once. When no list
can reliably be identified, the existing explicit warning/approval path
applies; this does not establish the absence of references.
`DEFAULT_REFERENCE_ITEMS` and `COMMON_WORDS` are used only by this tool,
when choosing entries for a report.

| Key | Default | Meaning and validation |
| --- | --- | --- |
| `REFERENCE_CHARACTERS` | 40000 | Maximum characters considered from the beginning of the reference entries; positive integer. |
| `NUMBERED_ENTRIES_MIN` | 5 | Minimum numbered reference lines for a number-based split of a headed list; positive integer. |
| `RUNNING_LINE_REPEATS` | 3 | Repetitions needed to classify a short line as running page furniture; positive integer. |
| `RUNNING_LINE_WORDS` | 12 | Maximum words in a candidate running line; positive integer. |
| `ENTRY_MIN_WORDS` | 5 | Minimum words in a candidate reference entry; positive integer. |
| `DEFAULT_REFERENCE_ITEMS` | `[1, 3]` | Lower and upper item limits if a references section has no explicit limit; two positive ascending integers. |
| `COMMON_WORDS` | 6 words | Lowercase words ignored when matching reference text (e.g. `this`, `paper`); nonempty list of distinct words. |

## `WRITING` — report-writing prompts

| Key | Default | Meaning and validation |
| --- | --- | --- |
| `EARLIER_SECTION_WORDS` | 30 | Words retained from previously written sections to discourage repetition; positive integer. |
| `HEADLINE_TOKENS` | 128 | Nonthinking cap for a headline; ignored when thinking is on. Positive integer. |
| `REFERENCES_TOKENS` | 128 | Nonthinking cap for reference identifiers; ignored when thinking is on. Positive integer. |

## `ESTIMATES` — model-time planning assumptions

- `NOTE_REPLY_TOKENS` (default `256`): expected reply tokens for
  duration estimates only; never a generation cap. Range: 1-131072.
- `SECTION_REPLY_TOKENS` (default `512`): expected reply tokens for
  duration estimates only; never a generation cap. Range: 1-131072.

These values are **planning estimates**, not model-specific measurements.
They preserve the original assumptions for a small local model on Apple
silicon. Model-speed calibration is a separate concern.

| Key | Default | Meaning and validation |
| --- | --- | --- |
| `PROMPT_TOKENS_PER_SECOND` | 700.0 | Estimated model prompt-processing throughput; positive finite number. |
| `REPLY_TOKENS_PER_SECOND` | 25.0 | Estimated generation throughput; positive finite number. |
| `CALL_SECONDS` | 1.0 | Estimated fixed latency per model call; nonnegative finite number. |
| `PART_PROMPT_TOKENS` | 300 | Estimated instruction tokens in each reading-part call; nonnegative integer. |
| `SECTION_PROMPT_TOKENS` | 400 | Estimated instruction tokens in a writing call; nonnegative integer. |
| `REPLY_SHARE` | 0.6 | Expected average proportion of the allowed output-token budget consumed; finite fraction from 0 to 1. |
| `REFERENCES_REPLY_TOKENS` | 20 | Estimated response tokens for choosing reference numbers; nonnegative integer. |

## `TEMPLATE_VALIDATION` — report checks

| Key | Default | Meaning and validation |
| --- | --- | --- |
| `LIMIT_TOLERANCE` | 0.1 | Permitted fractional deviation from word-count limits, but not item limits; finite fraction from 0 to 1. |
| `MIN_TOTAL_WORDS` | 50 | Smallest allowed template `max_words` front-matter value; positive integer. |

## Numbers that the document does not contain

A template asks for findings, also of a study plan that has none, and a model
then tends to invent measured values. So every number of the headline and of
the sections written from notes is looked up in the passages of the document
(`kilin/tools/_shared/report_numbers.py`, no model). A section with other
numbers is sent for fixing with the reading notes, as a section of the wrong
length is (`REPAIR_ATTEMPTS`). Numbers that stay become a validation warning:
the user is asked before the report is saved, and the saved file names them. A
partial report names them without asking.

A number counts as known if the document has it as a word, rounded to at least
two digits, as a share or a percentage, or in a unit 1,000 times larger or
smaller. Whole numbers up to ten, passage citations, list numbers and exponents
are not checked.

What this does not do: a correct value that the model calculated itself, such
as a difference, is named as well, and an invented statement without a number
is not found.

## Report formatting and PDF output

This tool writes a validated or explicitly approved warning report to the
project's `outputs/` folder. Its private `_report_format.py` converts the supported
report Markdown to escaped, styled HTML and extracts the report title. It
has no GUI or PySide6 dependency. Formatting options are arguments of the
formatter, not tool defaults.

PDF generation is **optional**: the caller can supply the `ToolContext`
`write_pdf` callback to render the Markdown. The desktop GUI supplies the
private `kilin/gui/_report_pdf.py` adapter, which uses Qt's `QPdfWriter`
and tries to fit the report on an A4 page by reducing its font size.
When no callback is available (for example, from the CLI or a notebook),
the Markdown report is still saved and no PDF is attempted. PDF errors
or multi-page output are reported without discarding the Markdown file.

The tool provides the PDF renderer with a private staging path in `outputs/`.
Once a nonempty PDF is produced, it publishes the file under a numbered,
non-overwriting name. The renderer must write to the staging path it is
given, not select its own destination. Failed renders leave no partial
public PDF and do not remove the saved Markdown report.

PDF generation is not a project-type output-format setting. The caller
controls whether a PDF renderer is available through `ToolContext`.

## Using any template of the project

An intent whose `template` setting is `"choose"` (`templated_report`, in the
Literature and Writing Assistant project types) uses any template in the
project's `templates/generate_paper_summary/` folder, so anyone can add a
report format by adding
a Markdown file there, without editing a project type:

- **Routing.** Before each question is routed, `routing(settings,
  project_root, others)` reads the project's templates and returns cues and
  a router description (`ToolRouting`, added by `with_project_routing`). A
  template whose title or file name has at least two words is cued after
  a word asking to write ("write a journal club handout of smith20") or
  before "of", "for", "on", "from" or "about" ("journal club for smith20");
  the intent's own cues add "... template" forms ("use the minutes template
  for smith20"). Templates that another intent of the project type names
  (the four fixed Literature intents) are left to that intent.
- **Choosing.** A complete template ID, filename (with or without `.md`),
  or title names the format. Use the qualified workspace path to resolve
  ambiguous names across report tools. For example, use the complete path
  in backticks: `templates/generate_paper_summary/lab notes.md`.
  Single or double quotes also delimit a path. Unquoted qualified paths
  end at the first complete `.md` suffix; quote paths with punctuation or
  an embedded `.md` that could be mistaken for the end of the filename.
  Include `.md` in an unquoted path followed by other words. In unqualified
  names, spaces, underscores, and hyphens are interchangeable; a shorter
  name within a longer one is not a second
  match. If two distinct templates are named, KíLín asks for exactly one
  filename instead of silently picking the first. A uniquely named template
  takes precedence over the configured default; an invalid named template
  is rejected. When none is named, a fixed configured template is loaded
  and validated. With `choose`, the project's only valid template is used,
  or the user chooses among several (`ToolContext.choose`). No valid
  template produces a diagnostic. The desktop GUI receives the choices
  through the shared, traced `ask_choice` protocol before waiting for a
  selection; cancellation or an invalid response stops the report. Without
  an interactive callback, the answer lists the templates and how to name
  one.
- **Listing and checking.** "Which templates do I have?" lists each
  template with its description, and those that break a rule with the
  problem (`templates_answer`). "Check my journal_club template" says
  whether it can be used, with its sections and limits, or what to fix.
  Neither reads a document.
- **The format guide.** `templates/generate_paper_summary/README.md` (shipped in
  `templates/` here and installed with the templates) explains the format
  for people writing a template by hand, with a complete example that the
  tests check is valid. `template_names` skips it.

## Workspace resources

The core always creates `templates/` and `outputs/` for every project.
On **new** project creation, the tool's `workspace_resources(settings)`
returns the one bundled template selected by each configured intent, and
for an intent using any template (`"choose"`) every bundled template and
`README.md`.
The core deduplicates repeated declarations and copies only required files.
An unbundled custom template name results in no packaged resource:
users can create the Markdown file manually in
`templates/generate_paper_summary/`.

Opening an existing project never replaces, recreates, or deletes its
project-owned templates. Edited and custom files take precedence over the
bundled resources; a missing file is reported instead of silently read
from the package. Both `load_template` and `template_names` require an
explicit directory to avoid accidentally reading global shipped assets.
Symbolic links are not accepted as project templates. See
`docs/project_workspaces.md` for the workspace resource contract.

## Tests

`tests/kilin/tools/generate_paper_summary/test_tool.py` tests the settings,
registry integration, resource selection, parsing, and model-free error
paths. `tests/kilin/tools/test__defaults.py` tests the shared private
defaults reader. Further model orchestration tests can exercise the
`ToolContext` callbacks with fakes instead of requiring an LLM.

## Model completion

Model calls must finish with usable final text. A token-limit stop, unfinished
thinking block or missing final answer makes the operation incomplete; it is
not a zero-match result. The shared adapter may retry unfinished exhausted
thinking once without thinking; failed items remain explicitly incomplete.
Internal parsers never receive thinking or truncated output.

A report with no usable cited notes is not written. Independent useful
sections may survive an item failure as an explicitly marked partial draft,
subject to the partial-completion rules below. An otherwise complete
report with character, word or item-count violations or explicitly marked
unavailable references may instead be saved with explicit user approval;
see **Validation warnings** below. Structural errors, model-completion
failures, invalid citations and incomplete reading cannot be overridden
by that approval. No invalid result is promoted to a validated report.
Existing files remain untouched.

## Section text

The template supplies each heading. A reply that repeats the section's name
loses the repetition, whether it is a heading, a line of its own or a label
in front of the text ("Controls and Quality Checks: Negative controls
included ..."). A sentence that starts with the name is kept. Lines of the
request that a reply copies in front of the text ("What it contains: ...",
"Length: about 110 words (90-130)") are removed too, also in project reports.

A section outside its word limits is rewritten, at most `REPAIR_ATTEMPTS`
times; one that is too short also gets the reading notes. A rewrite above the
maximum is not sent back: it loses whole trailing sentences until it fits.

When the whole report exceeds the template's `max_words`, the sections with the
most words to spare lose trailing sentences as well, as long as each stays
within its own limits.

## Validation warnings

The headline is checked immediately after each model call. The same
`REPAIR_ATTEMPTS` budget used for sections governs headline rewrites. A
repair names the measured character count and aims below the exact limit.
If the budget is exhausted, the shortest nonempty headline is retained,
not cut mechanically. An empty normalized headline is also retried; if
none is usable it remains an incomplete item.

When reading coverage and generation are complete, the tool uses the
existing choice callback to list residual template length violations and
unavailable reference sections and offer **Save report anyway**. Each
validation problem appears on its own bulleted line in the dialog. An
unavailable reference list is replaced by an explicit notice, not an
invented reference or a counted list item. Such a notice is not passed to
later synthesis calls or counted as a completed section. Approval of a
reference omission requires at least one usable section written from the
paper's notes; a report containing only an unavailable bibliography (or
only bibliographic metadata) is not sufficient. The decision is independent
of the pre-reading confirmation policy. Only explicit selection saves the
existing draft, without more model calls. Cancellation, an invalid choice
or no callback (for example a headless script) leaves no new report file.

Approved reports use `*_summary_with_warnings.md` and, when a PDF writer
is available, a correspondingly named PDF. Both include the warnings below
the headline. The result remains `status: partial`, `valid: false`,
`reason: report_validation` and records `validation_override: true` and
the original validation problems. Existing outputs are never overwritten.


## Generation settings

Output allowances come from the active session, including per-question GUI
or API settings. They are ceilings for each model call, not target lengths
or a total budget for a multi-call tool. Prose length is controlled by the
prompt or report template; input passage budgets remain separate.

`MODEL_CALLS` contains one key: `THINKING` (packaged value `"off"`).
It accepts `inherit`, `on`, or `off` for internal `context.ask_model` calls.
It never infers thinking from a token count. `context.write` always inherits
main-session thinking. Router calls remain nonthinking and separately bounded.

Thinking requests use the user's full allowance. Only nonthinking requests
may use an explicit smaller cap, never exceeding the user's maximum.
Changing `THINKING` to `inherit` resets this tool to the main setting; `on`
forces thinking and bypasses local short-response caps. Restart after editing
cached defaults. See the [shared policy](../../../docs/configuration.md#internal-tool-thinking)
for precedence, output-limit exceptions, and configuration validation.

## Partial completion

Internal calls share the coordinator's one nonthinking recovery attempt when
thinking exhausts the allowance before closing. A reading part whose notes
reach the output limit is read again
[in halves](../../../docs/answering_pipeline.md#reading-a-document-part-again-in-halves).
A note that cites a PDF page instead of a passage number is credited to
[the passages on that page](../../../docs/answering_pipeline.md#pdf-pages-cited-in-reading-notes).
A note that cites the passage next to the right one is
[corrected](../../../docs/answering_pipeline.md#notes-that-cite-the-passage-next-to-the-right-one).
Reading parts and report sections that still fail are explicitly recorded;
independent work continues.
Failed notes and section placeholders are never supplied as evidence to later
sections. If useful checked sections remain, the tool saves a labelled
`*_summary_partial.md` with `status: partial`, `valid: false`, omissions and no
PDF. Existing complete outputs remain intact. With no usable notes/sections,
no report is published. The separate approval path for length warnings and
unavailable references does not bypass these partial-completion safeguards.

### Source organization settings

- `TARGET_ROLES` (`target_roles`, default `[]`): eligible anchor roles.
- `EVIDENCE_ROLES` (`evidence_roles`, default `[]`): eligible related roles.
- `RELATED_EVIDENCE` (`related_evidence`, default `[]`): accepted relation
  identifiers to expand. Empty disables expansion. Empty role lists impose
  no extra role restriction. Project overrides retain their precedence.

Only original indexed passages of the chosen target and explicitly permitted
related evidence are used. Bibliography links are not scientific evidence.
Coverage identifies each physical member; unindexed or omitted material is
not negative evidence.

Reading parts never mix physical members. The anchor is read first, then
related members in relative-path order, each in indexed passage order.
`max_model_calls` limits planned reading-part calls across the group; final
synthesis/section calls and existing bounded recovery are separate.

Reports with incomplete reading coverage use the partial Markdown filename
and produce no PDF. Bibliographic metadata and reference entries come only
from the anchor. Group reports include a physical passage-number source map
in addition to the template-controlled body. The explicit output operand
remains a separate single-file read and is never imported or indexed.

## Behavioral instructions

Headlines, section prose, and their existing repairs opt into project and
intent instructions. Cited reading notes and reference-entry number selection
remain isolated: the template's section guidance, not the project
instructions, decides what is noted.
