# `generate_paper_summary`

Writes a report on one paper from a template and saves it in the project's
`outputs/` folder: "Write a research briefing for patil25", "Write a popular
science summary of smith20", "Use the minutes template for smith20". It reads
the whole paper in parts, takes notes, writes one section after the other, and
checks each. The checks cover structure, length, citations and numbers. The
model can still get facts wrong.

## How it works

1. **Template.** The question names it, or the intent has one; see
   [Choosing the template](#choosing-the-template).
2. **Paper.** The question names it or points back to it; see
   [Choosing the paper or a saved file](#choosing-the-paper-or-a-saved-file).
3. **Plan.** It shows the number of parts and the expected time. See
   [Asking before a run](../../../docs/tool_packages.md#asking-before-a-run).
   The quick version reads only the first part, so its report is a partial one.
4. **Notes.** The paper is read in order, and then its
   [linked files](../../../docs/tool_packages.md#roles-and-linked-files), if
   the settings permit them. For each part, the model writes notes for the
   sections of the template, which cite the numbers of its passages. A note
   that cites
   [a page](../../../docs/tool_packages.md#pdf-pages-cited-in-reading-notes)
   or
   [the passage next to the right one](../../../docs/tool_packages.md#notes-that-cite-the-passage-next-to-the-right-one)
   is corrected. A part whose notes reach the output limit or repeat
   themselves is read again
   [in halves](../../../docs/tool_packages.md#reading-a-document-part-again-in-halves).
5. **Report.** The model writes the headline and each section in a call of its
   own, from the notes and the beginnings of the earlier sections. The headings
   come from the template, the [citation](#the-citation-of-the-paper) and the
   [references](#the-references) from the paper.
6. **Checks.** What breaks a limit or has a number that the paper does not
   contain is sent back with exactly this problem, at most `REPAIR_ATTEMPTS`
   times. See [What is checked](#what-is-checked).
7. **File.** The report is saved as Markdown and, in the app, as a PDF. See
   [The saved report](#the-saved-report).

The headline, the sections and their repairs follow the
[instructions of the project](../../../docs/tool_packages.md#behavioral-instructions-for-tools).
The notes and the choice of references do not: the template decides what is
noted.

## Choosing the template

The templates are Markdown files in `templates/generate_paper_summary/` of the
project. A new file is a new report format. How to write one is explained in
the [guide](templates/README.md) that is installed with them.

- A template is named by its title, its file name (with or without `.md`), or
  its complete path. Spaces, underscores and hyphens count as the same, and a
  shorter name inside a longer one is no second match.
- A named template counts before the one of the intent. If it cannot be used,
  the answer says what is wrong; no other template is taken in its place. If
  the question names two templates, KíLín asks for one file name.
- Without a name, the template of the setting `TEMPLATE` is used. With
  `choose`, it is the only usable template of the project, or the user chooses.
  Cancelling stops the report. Where nobody can be asked, the answer lists the
  templates and says how to name one.
- The tool `project_summary` has templates too. If both have the same name, use
  the path in backticks or quotes, such as
  `templates/generate_paper_summary/lab notes.md`. A path without quotes ends
  at its first `.md`, and needs this ending if words follow.

"Which templates do I have?" lists the templates with their descriptions, and
what is wrong with those that cannot be used. "Check my journal_club template"
tells whether one can be used, with its sections and limits, or what to
correct. Neither reads a document.

**How a question reaches the tool.** The Literature project type has an intent
for each of the four shipped templates, and it and the Writing Assistant have
`templated_report` for all others (`TEMPLATE` is `choose`). Before a question
is routed, `routing()` reads the project's templates and adds them to this
intent. A title or file name of at least two words is recognized after a word
that asks for writing ("write a journal club handout of smith20") and before
"of", "for", "on", "from" or "about" ("journal club for smith20"); any name is
recognized with the word "template". Templates that another intent has are left
to it.

## Choosing the paper or a saved file

The paper is the source that the question names or points back to. When that is
unclear, the user chooses. A bibliography file is never taken for a paper.

A file in `outputs/` can be read as well, for example to turn notes into a
report. It is never indexed, and only read when the request means it:

- The question has its complete file name, in any case, or its path, such as
  `outputs/reports/notes.md` or `reports/notes.md`. A part of the name or an
  author is not enough: `smith20_reference_check.md` is not taken for
  `smith20.pdf`. If two folders have a file of this name, give the path. If the
  question names several files, the answer asks for one.
- "My paper", or a request with the word "outputs", means the only readable
  file in `outputs/`, if the question names no source and no other file.
- "This PDF" means the only PDF in `outputs/`, if the project has no sources
  and the question names no other file.

"This paper" means the source that the conversation is about, and not a report
that was written about it.

## The citation of the paper

It is put together by code, never by the model: title and author from the
metadata of a PDF or a Word file (`.docx`, `.doc`), and a DOI or a year from
the first passages. Without a plausible title, the citation has the file name
and says that the title is missing.

## The references

The model only chooses numbers of the paper's own reference list; the entries
are copied. How such a list is found and divided into entries is explained in
[`reference_check`](../reference_check/README.md#reading-the-reference-list);
the limits below are those of this tool. If no list is found, the section says
so. That does not mean that the paper has none.

## What is checked

- **Section names.** If a reply repeats the name of its section, as a heading,
  as a line or as a label ("Controls and Quality Checks: Negative controls
  included ..."), the repetition is removed. A sentence that begins with the
  name is kept. Lines of the request at the beginning of a reply ("What it
  contains: ...", "Length: about 110 words (90-130)") are removed too.
- **Length of a section.** A section outside its limit is written again. If it
  is too short, the model gets the notes again. A new version that is too long
  is not sent back: it loses its last sentences until it fits.
- **Length of the report.** If all sections together exceed `max_words` of the
  template, those with the most words to spare lose their last sentences, as
  long as they stay within their own limits.
- **Headline.** It is checked after each call. A repair names the number of
  characters and aims below the limit. When no attempts are left, the shortest
  one is kept and not cut. An empty headline is asked for again; without any,
  the headline counts as missing.
- **Citations.** A section that cites a passage that does not exist or was not
  read counts as missing.

### Numbers that the document does not contain

A template asks for findings, also of a study plan that has none, and a model
then tends to invent measured values. So every number of the headline and of
the sections written from notes is looked up in the passages of the document
(`kilin/tools/_shared/report_numbers.py`, no model). A section with other
numbers is sent back with the reading notes. The warning about those that stay
is made from the text that is saved: a number in a sentence that was cut,
because the report was too long, is not named.

A number counts as known if the document has it as a word, rounded to at least
two digits, as a share or a percentage, or in a unit 1,000 times larger or
smaller. Whole numbers up to ten, passage citations, list numbers and exponents
are not checked, and neither is the 100 in the formula of a percentage, such as
"(a - b) / a × 100". In "3 × 100 ml" it is checked.

What this does not do: a correct value that the model calculated itself, such
as a difference, is named as well, and an invented statement without a number
is not found.

## The saved report

| What happened | File in `outputs/` | PDF |
| --- | --- | --- |
| Everything was read and written, and no check failed. | `<paper>_summary.md` | yes |
| Everything was read and written, but a length is wrong, a number is not in the paper, or the references could not be read, and the user chose **Save report anyway**. | `<paper>_summary_with_warnings.md` | yes |
| A part of the paper was not read, or the headline or a section is missing, but at least one section is complete. | `<paper>_summary_partial.md` | no |
| Anything else, or the user did not choose to save it. | none | no |

- The question whether to save a report with warnings lists every problem. It
  does not depend on `CONFIRMATION`. Only the explicit choice saves the report,
  without another model call. Where nobody can be asked, it is not saved. If
  only the references are missing, at least one section must have been written
  from the notes.
- A report with warnings has them below its headline, and a partial one says at
  the top that it is incomplete. Missing sections are marked, and numbers that
  are not in the paper are named. A missing section or list of references is
  never given to the model for a later section.
- The result has `status: partial` and `valid: false` in both cases; for a
  report that was saved with warnings also `validation_override: true`. See
  [Independent work and partial results](../../../docs/answering_pipeline.md#independent-work-and-partial-results).
- Without any usable note, no report is written.
- If linked files were read, a list at the end tells which passage numbers
  belong to which file. The citation and the references are always those of the
  paper.
- An existing file is
  [never overwritten](../../../docs/tool_packages.md#generated-output-safety).

The PDF is made by the caller, through `write_pdf` of the
[context](../../../docs/PLUGIN_API.md#execution-context-and-data-records). The
app has one (`kilin/gui/_report_pdf.py`), which makes the text smaller until it
fits on an A4 page. In a notebook there is none, and only the Markdown file is
saved. If the PDF fails or has more than one page, the answer says so, and the
Markdown file stays. The tool itself needs no Qt: `_report_format.py` turns the
Markdown of a report into safe HTML for the PDF. Whether a PDF is made cannot
be set in a project type.

## Templates in a project

A new project gets the shipped template that each of its intents names, and
with `choose` all of them and the guide. A template that is not shipped is not
installed: write the file yourself. Opening a project never replaces, restores
or deletes its templates, and a missing one is reported, not read from the
package. Links and Windows junctions are not accepted. See
[Tool resource contract](../../../docs/project_workspaces.md#tool-resource-contract).

## Settings

A project type or a project can change these values
([which one counts](../../../docs/tool_packages.md#configuration-precedence)).
See also
[Settings that several tools have](../../../docs/tool_packages.md#settings-that-several-tools-have).

| Setting | Default | Range | Meaning |
| --- | --- | --- | --- |
| `TEMPLATE` | `research_briefing` | a name, `choose` | File name of the template without `.md`, for a question that names none. `choose` takes the only one or asks. |
| `PART_TOKENS` | 6000 | 1000–16000 | Estimated tokens of a part. |
| `REPAIR_ATTEMPTS` | 1 | 0–4 | Most repairs of the headline and of each section. |
| `MAX_MODEL_CALLS` | 20 | 1–200 | Most parts, of the paper and its linked files together. Later parts are reported as not read. |
| `CONFIRMATION` | `when_large` | `always`, `when_large`, `never` | When to show the plan and ask first. |
| `LARGE_BATCHES` | 3 | 0–100 | With `when_large`, plans with more parts than this ask first. |
| `TARGET_ROLES` | none | roles | Roles that the paper may have; an empty list permits all. |
| `EVIDENCE_ROLES` | none | roles | Roles that files linked to it may have; an empty list permits all. |
| `RELATED_EVIDENCE` | none | relations | Relations of the linked files that are read too; an empty list reads only the paper. |

## Internal values

Only the tool uses these values; a project cannot change them.

| Value | Default | Range | Meaning |
| --- | --- | --- | --- |
| `PAPER.BEGINNING_PASSAGES` | 3 | 1–100 | First passages that are searched for title, authors, DOI and year. |
| `PAPER.BEGINNING_CHARACTERS` | 1500 | 1–1000000 | Most characters of them. |
| `PAPER.ORGANISATION_WORDS` | 10 words | lowercase words | Words that show that an author is an organization ("consortium", "laboratory"). |
| `REFERENCES.REFERENCE_CHARACTERS` | 40000 | 1–1000000 | Most characters of the reference list, from its beginning. |
| `REFERENCES.NUMBERED_ENTRIES_MIN` | 5 | 1–1000 | Fewest numbered lines for dividing a list with a heading at its numbers. |
| `REFERENCES.RUNNING_LINE_REPEATS` | 3 | 1–1000 | Repetitions that make a short line a running head or foot. |
| `REFERENCES.RUNNING_LINE_WORDS` | 12 | 1–1000 | Most words of such a line. |
| `REFERENCES.ENTRY_MIN_WORDS` | 5 | 1–1000 | Fewest words of an entry. |
| `REFERENCES.DEFAULT_REFERENCE_ITEMS` | 1, 3 | two rising numbers | Fewest and most references, if the template gives no limit. |
| `REFERENCES.COMMON_WORDS` | 6 words | lowercase words | Words that do not count when a reply is compared with the entries ("this", "paper"). |
| `WRITING.EARLIER_SECTION_WORDS` | 30 | 1–100000 | Words of each earlier section that the model sees, so that it does not repeat them. |
| `WRITING.HEADLINE_TOKENS` | 128 | 1–100000 | Longest reply for the headline. A real limit, which applies only without thinking. |
| `WRITING.REFERENCES_TOKENS` | 128 | 1–100000 | Longest reply for the numbers of references. A real limit, which applies only without thinking. |
| `TEMPLATE_VALIDATION.LIMIT_TOLERANCE` | 0.1 | 0–1 | Share by which a limit on words may be missed. Limits on items are exact. |
| `TEMPLATE_VALIDATION.MIN_TOTAL_WORDS` | 50 | 1–1000000 | Smallest `max_words` that a template may have. |
| `ESTIMATES.PART_PROMPT_TOKENS` | 300 | 0–1000000 | Expected tokens of the instructions for a part. |
| `ESTIMATES.NOTE_REPLY_TOKENS` | 256 | 1–131072 | Expected tokens of the notes on a part. |
| `ESTIMATES.SECTION_PROMPT_TOKENS` | 400 | 0–1000000 | Expected tokens of the instructions for a section. |
| `ESTIMATES.SECTION_REPLY_TOKENS` | 512 | 1–131072 | Expected tokens of a section. |
| `ESTIMATES.REPLY_SHARE` | 0.6 | 0–1 | Share of these tokens that a reply uses on average. |
| `ESTIMATES.REFERENCES_REPLY_TOKENS` | 20 | 0–1000000 | Expected tokens of the reply that chooses references. |
| `MODEL_CALLS.THINKING` | `off` | `inherit`, `on`, `off` | Whether the model may [think](../../../docs/tool_packages.md#internal-thinking-policy). It applies to all calls of this tool, also to those that write the report. |

The [speeds of the model](../../../docs/tool_packages.md#asking-before-a-run)
are the same in all tools.
