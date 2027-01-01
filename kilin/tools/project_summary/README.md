# `project_summary`

Writes one report on all the documents of a project from a template and saves
it in `outputs/`: "Write a project overview", "Make a literature table". A
search answers from the few passages that fit a question. This tool reads
something of every document, up to `MAX_DOCUMENTS`, and says which ones it
could not read. The Literature and the Writing Assistant project types have it,
as the intent `templated_project_report`.

## How it works

1. **Template.** The question names it, or it is the one of the setting; see
   [Choosing the template](#choosing-the-template).
2. **Documents.** All that stand on their own, in the order of their paths; see
   [Documents and their files](#documents-and-their-files).
3. **Plan.** One model call for each document and one for each section that the
   model writes, with the expected time. See
   [Asking before a run](../../../docs/tool_packages.md#asking-before-a-run).
   The quick version ("Shorter reading") reads a shorter excerpt of each
   document (`READING.QUICK_DOCUMENT_TOKENS`). Repairs, condensed notes and
   repeated calls come on top. The plan says how many documents are left out.
4. **Notes.** The model reads an excerpt of each document, takes notes for the
   sections, and says which conditions of the template the document meets. Code
   checks these answers against the original passages. See
   [Reading a document](#reading-a-document) and
   [How the answers on a document are checked](#how-the-answers-on-a-document-are-checked).
5. **Report.** The model writes the sections about all documents and the
   headline; code writes the entries and tables with one line per document, and
   the lists of documents. See [Writing the sections](#writing-the-sections).
6. **File.** The report is saved, with everything that is missing or doubtful.
   See [The saved report](#the-saved-report).

Sections, headline and their repairs follow the
[instructions of the project](../../../docs/tool_packages.md#behavioral-instructions-for-tools).
Notes, their condensing and the choice of documents do not.

## Choosing the template

A project template is a Markdown file in `templates/project_summary/` of the
project with `scope: project` at its top. How to write one is explained in the
[guide](templates/README.md) that is installed with the two shipped templates:

- **Project Overview** (`project_overview.md`): scope, themes, methods,
  findings, gaps, where to start. Scope, themes and methods cover all
  documents.
- **Literature Table** (`literature_table.md`): an overview that covers all
  documents, a table with a row for each study (aim, methods, samples or data
  set, main finding), and a line for each review or other document.

A template has sections written from all documents
(`## Main Themes (180-260 words)`), and it can have:

- **sections with an entry for each document**: `## Models (per document)` with
  `When:` (which documents) and `Do:` (what to write for each, with an optional
  `(max 30 words)`). `(per document, table)` with `Do: | Dataset | Size |`
  gives a row of a table for each. A template can have 26 of them at most,
  because each gets a letter;
- `**Documents:** {documents}`: the number of documents, written by code;
- `{key_documents}` in the instruction of a section with a limit on items: the
  model chooses documents, and code writes their titles.

The choice follows the same rules as
[for one paper](../generate_paper_summary/README.md#choosing-the-template): a
template that the question names counts before the setting, `choose` takes the
only usable one or asks, and nothing else is taken in place of one that cannot
be used. A template for one document is refused here. If both report tools have
a template of the same name, a request about the whole project settles it;
otherwise use the path, such as `templates/project_summary/lab notes.md`, in
backticks or quotes.

## Documents and their files

A document is a source that stands on its own: no bibliography, no old version,
and no file that is only linked to another one. It need not be a scientific
paper. The settings for
[roles and linked files](../../../docs/tool_packages.md#roles-and-linked-files)
can restrict the documents and add their linked files. For example, if the
project knows the relation `supplement_to`:

```json
{
  "name": "project_summary",
  "target_roles": ["paper"],
  "evidence_roles": ["supplementary"],
  "related_evidence": ["supplement_to"]
}
```

Two papers that share a supplement are then two documents, `G1` and `G2`, with
three files, `[1]`, `[2]` and `[3]`. A citation always names a file: a value
from the supplement cites `[3]`, also in the row of `G1`. The supplement is
listed once, and what was read of it is reported for each document. It does not
count as independent confirmation of both papers. If each document has one file
and all were read, the report needs no `G` numbers.

The main files get the first numbers. Files that could not be read keep their
number and are never cited, so the numbers can have gaps.

## Reading a document

The excerpt of a document has about `DOCUMENT_TOKENS` tokens, for all its files
together:

- its source card (title, aim, methods, findings), if it has one;
- its first passages (title, abstract). The very first one is always read,
  however long it is. With several files, one first passage of each file comes
  before all others, if it fits;
- the passages that share most words with the template: the names and
  instructions of its sections and its conditions. They are put into the order
  of the document: by page in a PDF, by cell in a notebook.

A passage that does not fit is left out, and never cut.

One model call for each document asks for a note for each section about all
documents, or `NONE`, and for each condition whether the document meets it
(`YES`, `NO` or `UNCLEAR`), the words that decide it, and what `Do:` asks for:
an entry, or one value for each column of the table. If a call fails, the
document counts as not read, and the others go on.

### How the answers on a document are checked

The answers are compared with the **original indexed passages** of the files
that were read (`_facts.py`), without a model. The source card was written by a
model, so it proves nothing: what is copied from it is checked like everything
else.

- **Quotes.** Words that stand in one passage in the same order are always
  accepted. Case, punctuation and line breaks do not matter; signs, decimals,
  percentages and inequalities do. An ellipsis in a quote can join passages of
  one file, but not of two files. If a reply has several quotes for a
  condition, the first one found in the document is used.
- **Summaries.** An entry, a value or a quote in other words is accepted
  sentence by sentence. One passage must have all numbers of the sentence with
  their units, all its names, at least two thirds of its topic words, and at
  least half of those of each clause. Another spelling of a unit is the same
  unit ("1.8 micrometres", "1.8 µm"). Words of the template's own question do
  not count.
- **Opposites.** A summary is not accepted if only one of the two has a "not",
  or if it says "increased" and the passage "reduced".
- **Additions.** An ending that the passage does not support is replaced by
  "…": "The mean drift was 2.4 micrometers, indicating a stable system" becomes
  "The mean drift was 2.4 micrometers…". An ending that restricts the statement
  ("but only in fixed samples") is never left out: the sentence is then not
  accepted at all.
- **Table rows.** A value without support is shown as *not confirmed*, and the
  **Check** list names its column. If no value of a row is confirmed, the
  document is **unclear**. `not reported` can stand for a missing value; a
  repeated column heading is no value.
- **"No".** That nothing is said does not make a "no", and neither does a
  general quote. A document says "no" only in an exact quote in which the main
  action of the condition is negated together with a topic word of the
  condition. A related activity, a part of the documents ("not trained on
  labeled data"), one of several alternatives, "not all" and a double negative
  ("did not fail to train") are not enough. Without such a quote, the document
  is **not found in the text read**: that is what the model answered, not a
  statement about the whole document. It is **unclear** if the quote speaks of
  the condition, or if a file of the document was not read.
- A missing or invalid answer is **unclear**.

These checks compare words, not meaning. They notice common ways to turn a
finding around, but not a value that was given to the wrong one of two
conditions in the same passage.

## Writing the sections

**Sections about all documents.** The model writes each from the notes of all
documents, compares and groups them, and cites them as `[n]`. If the notes
exceed `READING.GROUP_TOKENS`, they are first condensed in groups, with their
citations. Code then checks the section:

- Its length is within the limits of the template.
- Every citation names a file that was read. Documents are cited and not named
  in the text ("Document 4").
- Every sentence, list item and part between semicolons that states something
  has its own citation at its end. The citation of the sentence before does not
  count.
- At least one telling word of the statement stands in the cited file. Words
  that most documents have do not count. This finds a wrong number; it does not
  show that the file says the same.
- A citation of several files does not tell what is from which file, so it is
  checked more strictly. If commas or "and" separate several statements, each
  of them needs a cited file that has all its telling words, its numbers and
  names such as "Study A", and each cited file has to support one of them.
  Otherwise each file has to support the whole statement. A summary in other
  words can therefore stay doubtful although it is right.
- Numbers, values with units and comparisons such as "p < 0.05" stand in the
  cited file, with their sign, exponent (`5e-3`) and direction.
- A sentence that says that documents agree or disagree cites at least two of
  them in each citation. A file that they share does not count as two.
- A section marked `all documents` cites every document that was read. A
  document without a note for this section is given to the model with its title
  and its other notes.

A section with a problem is written again, at most `REPAIR_ATTEMPTS` times,
with the problem and with the notes it was written from. (Only when documents
are named instead of cited, it gets the section alone, which has the numbers.)
After that, code writes "Document 1 and 4 both…" as "[1] and [4] both…", if all
these documents exist, and removes brackets that cite nothing. It never changes
a citation in any other way. What is still wrong stands in the **Check** list.
If documents have several files, a section with such a problem, other than its
length, is withheld.

**Entries and tables for each document.** Written by code from the checked
answers, never by the model: how many documents meet the condition ("3 of 12
documents."), which are unclear and why, in which nothing was found, which were
not read, and then one entry or row for each match. If nothing is confirmed and
something is unclear or not read, it says "No confirmed matches" and not that
there are none. If documents have several files, the quote for a condition and
each value of a table have their own citation.

**Headline.** It is checked after each call, and written again at most
`REPAIR_ATTEMPTS` times. If it is still too long, the shortest one is cut at a
word, without a final "and" or "of". If not even its first word fits, it stays,
and the **Check** list says so. Citations are removed from it. If there is no
headline at all, the title of the template takes its place, and the **Check**
list says why.

## The saved report

The report is saved as `outputs/<template>_project_report.md` and shown in the
chat. It ends with the numbered list of documents and files. A citation `[n]`
opens a passage of the file that was read: one with a checked quote or a
supported summary, if there is one. One passage cannot show all that a long
document says.

A report is partial when a document failed, was left out or has a file that was
not read, when an answer on a document is unclear or not confirmed, or when a
check failed. It is saved all the same:

- A notice below the headline says that it is incomplete.
- A **Check** list before the documents names sections outside their limits or
  with doubtful citations, sections that could not be written, documents that
  could not be read, and up to ten unclear answers.
- A **Coverage** section names up to ten documents that were left out. If a
  document has several files, or one could not be read, it also says how much
  was read of each file.
- The result has `status: partial` and `valid: false`, and all details:
  `uncertain_checks` with document and reason, all paths that were left out,
  and `member_coverage`, which tells for each file whether it was `read`,
  `omitted`, `failed` or `unavailable`. A file that is `read` gave a part of
  the excerpt, not its whole text. `coverage.read` counts documents in the same
  sense. `physical_locations` has the place of each passage shown, and `work`
  has the number of model calls and the estimated tokens of their prompts.

An existing file is
[never overwritten](../../../docs/tool_packages.md#generated-output-safety). If
the sources change during the run, or the user stops it, nothing is saved.

## Limits

A document is read in an excerpt, so relevant facts can be missing. The checks
compare words, values and citations. They cannot show that a summary is right,
that all relevant passages were read, or that a quote supports a wider
conclusion: it can be about another experiment. So `valid: true` means that
**the automatic checks of structure, coverage and sources passed**, and not
that the content is right. Read the cited documents before you rely on a
statement or a value.

## Settings

A project type or a project can change these values
([which one counts](../../../docs/tool_packages.md#configuration-precedence)).
See also
[Settings that several tools have](../../../docs/tool_packages.md#settings-that-several-tools-have).

| Setting | Default | Range | Meaning |
| --- | --- | --- | --- |
| `TEMPLATE` | `choose` | a name, `choose` | File name of the template without `.md`, for a question that names none. `choose` takes the only one or asks. |
| `DOCUMENT_TOKENS` | 2500 | 300–16000 | Estimated tokens that are read of a document, with all its files. |
| `MAX_DOCUMENTS` | 200 | 1–2000 | Most documents. Later ones, in the order of their paths, are left out. |
| `REPAIR_ATTEMPTS` | 2 | 0–4 | Most repairs of the headline and of each section. |
| `CONFIRMATION` | `when_large` | `always`, `when_large`, `never` | When to show the plan and ask first. |
| `LARGE_BATCHES` | 10 | 0–1000 | With `when_large`, plans with more model calls than this ask first. |
| `TARGET_ROLES` | none | roles | Roles that a document may have; an empty list permits all. |
| `EVIDENCE_ROLES` | none | roles | Roles that files linked to it may have; an empty list permits all. |
| `RELATED_EVIDENCE` | none | relations | Relations of the linked files that are read too; an empty list reads only the document. |

## Internal values

Only the tool uses these values; a project cannot change them.

| Value | Default | Range | Meaning |
| --- | --- | --- | --- |
| `READING.QUICK_DOCUMENT_TOKENS` | 600 | 100–16000 | The same as `DOCUMENT_TOKENS`, for the quick version. |
| `READING.GROUP_TOKENS` | 6000 | 1000–64000 | Most tokens of notes in one call; more are condensed first. |
| `TEMPLATE_VALIDATION.LIMIT_TOLERANCE` | 0.1 | 0–1 | Share by which a limit on words may be missed. |
| `TEMPLATE_VALIDATION.MIN_TOTAL_WORDS` | 50 | 1–100000 | Smallest `max_words` that a template may have. |
| `ESTIMATES.MAP_PROMPT_TOKENS` | 300 | 0–100000 | Expected tokens of the instructions for a document. |
| `ESTIMATES.MAP_REPLY_TOKENS` | 250 | 1–131072 | Expected tokens of the reply on a document. |
| `ESTIMATES.SECTION_PROMPT_TOKENS` | 300 | 0–100000 | Expected tokens of the instructions for a section. |
| `ESTIMATES.SECTION_REPLY_TOKENS` | 400 | 1–131072 | Expected tokens of a section. |
| `MODEL_CALLS.THINKING` | `off` | `inherit`, `on`, `off` | Whether the model may [think](../../../docs/tool_packages.md#internal-thinking-policy). It applies to all calls of this tool, also to those that write the report. |

The [speeds of the model](../../../docs/tool_packages.md#asking-before-a-run)
are the same in all tools.
