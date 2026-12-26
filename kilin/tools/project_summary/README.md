# project_summary

This package owns the `project_summary` registered tool: one report on all
the documents of a project, written from a project template (`scope:
project`). Where a search-based answer reads the few passages a question
retrieves, this tool enumerates eligible independent logical documents before the
configured `MAX_DOCUMENTS` limit. A skipped or failed member makes the
saved report explicitly partial. It is offered by the
`templated_project_report` intent of the Literature and Writing Assistant
project types.

For "write a project overview", the tool:

1. **Chooses the template**: the project template the question names (by
   title or complete file name), otherwise the fixed configured template.
   With `choose` and no named template, the tool uses the only valid project
   template or asks the user to choose among several. If none is usable,
   the tool reports the problem; without an interactive callback, the user
   must name one when several are available. Names that overlap are resolved
   by their complete boundaries; naming multiple templates is an error.
   Invalid named or fixed templates are rejected without fallback; cancelled
   or invalid interactive choices stop the report before reading documents.
   The GUI receives the shared traced choice event before it waits for
   an answer. A document-scoped template named in the request or set
   as the fixed default is rejected; broken project templates are reported,
   including invalid UTF-8 files.
2. **Plans the work**: one model call per document and one per written
   section, with an estimated time (`ESTIMATES`). With `CONFIRMATION`
   `when_large`, a plan of more than `LARGE_BATCHES` calls asks first; the
   quick version ("Shorter reading") uses a smaller aggregate group excerpt
   (`QUICK_DOCUMENT_TOKENS`). Independent anchors beyond `MAX_DOCUMENTS`, in
   path order, are left out and the plan says so. The saved report
   also identifies omitted files in a **Coverage** section (up to ten
   filenames; all omitted paths remain in result metadata).
3. **Reads each selected document** (the map step, below).
4. **Writes the report** (the reduce step, below), checks it against the
   template (`TEMPLATE_VALIDATION`), and saves it to
   `outputs/<template>_project_report.md`, closed by the numbered list of
   the logical documents and physical sources. The chat answer is the
   report; citation `[n]` names an original physical evidence file, with a
   representative original passage shown as evidence. What the checks still found (sections
   outside their limits or citing doubtfully, sections that could not be
   written, documents that could not be read) is saved in the report, in
   a **Check** list before the documents. In any partial result, a
   prominent notice immediately below the headline identifies the report
   as incomplete even before the reader reaches the checks. The metadata
   reports `status: partial` and `valid: false` when a document failed,
   a document was omitted, a per-document evidence check is unresolved,
   or validation found a problem. `uncertain_checks` records every such
   condition with its document number and reason; the saved **Check**
   section shows up to ten. The `coverage` counts distinguish indexed,
   selected, and successfully read documents.

### Logical documents and physical sources

The host resolves one immutable project-wide document view after validating
its template. Independent current anchors are enumerated in path order.
Bibliographies (`.bib` and `.bbl`), retained historical versions and accepted
dependent files do not become independent rows. The remaining anchors are
not necessarily verified scientific publications. Unindexed or unavailable
members are disclosed rather than silently represented by their parents.

The settings `target_roles`, `evidence_roles` and `related_evidence` control
the accepted roles and one-hop relationships. Empty role filters impose no
additional restriction; an empty relation list reads anchors alone. For
example, in a project whose accepted vocabulary defines `supplement_to`:

```json
{
  "name": "project_summary",
  "target_roles": ["paper"],
  "evidence_roles": ["supplementary"],
  "related_evidence": ["supplement_to"]
}
```

Two papers with a shared supplement yield two report rows (`G1`, `G2`) and
three physical citation IDs (`[1]`, `[2]`, `[3]`). A table value from the
supplement cites `[3]`, even when the row belongs to `G1`. The source list
contains the supplement once; each row's membership and reading status is
reported separately. A shared member is not independent confirmation of
both papers. The report's numeric citations are allocated to physical paths,
with anchor IDs first; failed or omitted reads can leave gaps. Unread paths
never receive evidence records. The compact single-file report format is
retained when every selected group has just its anchor and was read.

Group excerpts reserve one fitting opening passage from each member before
selecting further topical passages. The card, labelled original passages
and attachments share a single approximate token budget per group. An
oversized group passage is omitted, never cut. The historical first-passage
exception remains for single-file excerpts. Shared file preparation is
reused, but repeated input in different map prompts is still model work.
Metadata `work` records attempted model and map calls, estimated prompt
tokens, successful mapped passages and distinct physical passages. Plan
time estimates use the prepared full and quick excerpts; subsequent
condensation, repair and backend recovery may add calls.

`coverage.indexed` counts eligible indexed anchors; `eligible_documents`
includes unindexed anchors. `coverage.read` counts successful maps, not
fully read manuscripts. `member_coverage` records each selected group's
indexed, selected and successfully mapped passages, unavailable reasons and
status (`read`, `omitted`, `failed`, `unavailable`). A `read` member supplied
an excerpt, not necessarily its entire text. A missing member or one with no
fitting passage makes the report partial. Failed maps cannot contribute
citations. Stale views and generation cancellation prevent publication.


## Project templates

A project template is a report template in `templates/project_summary/`
(see the tool's `README.md` in that folder and the shared parser) with
`scope: project` in its front matter. Besides sections written from all
documents (`## Main Themes (180-260 words)`), it can have:

- **per-document sections**: `## Models (per document)` with `When:` (which
  documents) and `Do:` (what to write for each, optionally `(max 30
  words)`); `(per document, table)` with `Do: | Dataset | Size |` gives a
  table row per document. Templates support at most 26 per-document
  sections (lettered A–Z); larger templates are rejected before use;
- `**Documents:** {documents}`: the number of documents, written by code;
- `{key_documents}` in a section's instruction: the model picks documents
  (with an item limit), code writes their titles.

Two templates and a format guide are shipped and installed in new projects: **Project
Overview** (`project_overview.md`: scope, themes, methods, findings,
gaps, where to start; scope, themes and methods cover all documents) and **Literature Table**
(`literature_table.md`: an overview covering all documents, a table row
per study with its aim, methods, data and main finding, and a line per
review or other document).
Templates for one document belong in `templates/generate_paper_summary/`.
That tool also lists and checks both report namespaces. A qualified path
such as `templates/project_summary/project_overview.md` distinguishes
identical names belonging to different report tools. If a name is shared,
an explicit report scope can resolve the tie; otherwise KíLín requests a
qualified path rather than choosing a tool by its order. Enclose complex
paths in backticks or quotes, for example
`templates/project_summary/lab notes.v2.md`. Include `.md` when an
unquoted path is followed by other words; its first complete `.md` suffix
ends the path. Qualified references match filenames, not title aliases.
A qualified path in an unrelated plugin's namespace cannot select a
built-in report template of the same name.

## Reading the selected documents (the map step)

It reads a short excerpt of each document (`_documents.py`), of about
`DOCUMENT_TOKENS` tokens:

- what the document's source card says (title, aim, methods, findings),
  when it has one;
- its opening passages (title, abstract); the first is always read for
  a single-file document, while grouped excerpts skip openings that
  do not fit the aggregate budget;
- the passages that share most words with what the template asks for
  (its sections' names and instructions, and its per-document conditions
  and actions), in document order.

Logical groups are numbered in anchor path order; physical source numbers
are distinct identifiers. Notebook passages are
read by cell number and then by their cell-local line ranges. PDF pages
are likewise ordered by page number before page-local lines.

One model call per logical group with fitting passages (`_mapping.py`) asks for:

1. a note for each section written from all documents (`notes`
   sections): what the document contributes to it (for a section about
   the collection as a whole, what the document is about), or `NONE`;
2. for each per-document section, whether the document meets its `When:`
   condition (`YES`, `NO` or `UNCLEAR`), the excerpt's words that decide
   it, and for a yes the entry its `Do:` asks for; for a table, one
   `VALUE` line per column, each asked for by its column's name.

Code checks the reply against the **original indexed passages** of the files
that were read (`_facts.py`). The source card in the excerpt was written by a
model, so that it proves nothing. What the reply copies from there is checked
like everything else:

- **Quotes.** Words that stand in one passage in the same order are always
  accepted. Case, punctuation and line breaks do not matter; numerical signs,
  decimal values, percentages and mathematical inequalities do. An ellipsis
  in a `QUOTE` may join passages of the same physical file, but not of
  different files. If a reply has several `QUOTE` lines for one condition, the
  first one found in the document is used.
- **Summaries.** An `ENTRY`, a `VALUE` or a `QUOTE` in other words is accepted
  sentence by sentence. One passage must have all numbers of the sentence with
  their units, all its names, at least two thirds of its topic words, and at
  least half of those of each clause. Another spelling of a unit is the same
  unit ("1.8 micrometres", "1.8 µm"). Words of the template's own question
  (`When:`, `Do:` and the columns) do not count.
- **Opposites.** A summary is not accepted if only one of the two has a "not",
  or if it says "increased" and the passage "reduced".
- **Additions.** An ending that the passage does not support is replaced by
  "…": "The mean drift was 2.4 micrometers, indicating a stable system" becomes
  "The mean drift was 2.4 micrometers…". An ending that restricts the statement
  ("but only in fixed samples") is never left out: the sentence is then not
  accepted at all.
- **Table rows.** A value without support is shown as *not confirmed*, and the
  **Check** section names its column. If no value of a row is confirmed, the
  document is **unclear**. `not reported` may stand for a missing value; a
  repeated column heading is no value.
- **Negative answers.** `CHECK ...: NO` is **not** established by silence or
  by a general quote. A document says so itself only in an exact quotation
  with an explicit negation and a topic term of the template's `When:` clause
  in the *negated clause*. The negation must apply to the condition's main
  action, not a related activity or a restricted subset. Double negatives
  ("did not fail to train"), partial quantifiers ("not all"), and limited
  conditions ("not trained on labeled data") are not enough, nor is negating
  one alternative of a compound `When:` condition. Without such a quotation,
  the document is **not found in the text read**: this is what the model
  answered, not a statement about the whole document. It is **unclear** if the
  quotation speaks of the condition, or if a group member was not read.
- Missing or invalid answers are **unclear**. The checks call no model.

These checks compare words, not meaning. They notice common ways to turn a
finding around, but not a value that was given to the wrong one of two
conditions in the same passage. Read the cited document before you rely on a
value.

The count line of each per-document section names the documents that are
unclear, with the reason, those in which nothing was found, and those that were
not read. When no matches are verified but some documents are unresolved or
unread, the section says "No confirmed matches" rather than claiming none
exist. Every unclear document and every value that is not confirmed also makes
the saved result `status: partial`, `valid: false`, with details in the result
metadata and its **Check** section. A document whose call fails is reported as
not read; other documents continue.

## Writing the report (the reduce step)

`_reduce.py` writes each section in the template's order:

- **Sections from all documents**: one call per section from every
  document's note for it, citing documents as `[n]`, comparing and
  grouping them rather than describing them one by one. When the notes
  exceed `GROUP_TOKENS`, each group is first condensed into short lines of
  facts that keep their document numbers. The prompt asks for citations
  such as `[2]` or `[1, 4]` (never "Document 2"), agreements and
  disagreements between at least two documents, and no claims about what
  the documents lack unless the notes show it. Code then checks each
  section: every bracket must cite existing documents (`[n1]` or `[7]` of
  five does not), documents must not be named in the text ("Document 4"),
  and a section written from notes must cite at least one document. Each
  substantive sentence, independent list item and semicolon-separated
  assertion must also carry its own citation; a citation in a preceding
  sentence cannot validate an uncited claim. Text following the final
  citation must not introduce another unsupported assertion. Each
  citation is additionally checked against **original indexed source
  passages**, not the mapping model's notes or table entries. Numerical
  values, value-unit pairs and statistical inequalities must have
  matching literal anchors in their cited source, including signs,
  scientific exponents (`5e-3`) and comparison direction. The existing
  word-overlap check uses the clause preceding each citation and
  compares distinctive word stems against the original indexed passages,
  ignoring vocabulary common to most documents. A citation of several
  documents is **not automatically treated as a list**. Where the prose
  separates substantive assertions by commas or conjunctions, each part
  must have an identifiable anchor in a cited source, and each cited
  document must support at least one part. Source assignments also check
  the exact signed values, value-unit pairs and comparisons belonging to
  that part; distinct measurements need not appear in every document.
  A single indivisible claim cited to multiple sources must be supported
  by each source independently. The grouped-claim check conservatively
  requires the substantive wording and numerical anchors to be present
  in the original text, including short labels such as Study A and Study
  B. Paraphrased or ambiguous attributions can therefore remain partial.
  When source support cannot be established, the
  model is asked to reconsider the citation; it is never silently changed
  by code. In strict mode, a cited phrase with no recognizable source
  anchor is flagged even without a better alternative. These checks do
  not prove semantic entailment; statements can remain unsupported even
  when some vocabulary overlaps the source. Literal checks identify
  absent numbers, reversed signs and inequalities, and uncited
  substantive assertions, but cannot prove scientific correctness. Short nonnumerical
  fragments may not constitute separate claims. A sentence saying
  documents agree, disagree, concur or conflict must cite at least
  two documents in each citation (the shipped Project Overview has no
  agreements section: notes taken one document at a time cannot show
  agreement between documents) ("agree on X [1], and on Y [2]" is sent
  back). A section marked `all documents` in its heading's brackets
  (`## Scope of the Collection (80-120 words, all documents)`) must cite
  every document read: one without a note for that section (a paper
  says nothing of "the scope of the collection") is represented by its
  title and its other notes, and the repair names those left out. A
  section with such a problem, or outside its limits, is rewritten up to
  `REPAIR_ATTEMPTS` times. Each rewrite gets the notes the section was
  written from, so what it adds and the numbers it cites come from them.
  Only one that turns documents named in the text into citations gets the
  section alone, which already has the numbers.
  Then code writes documents still named in the text as citations
  ("Document 1 and 4 both…" becomes "[1] and [4] both…", only when every
  number is a document), removes brackets still citing no document, and
  lists what remains wrong in the report's Check list. In group reports
  unresolved source attribution after repair withholds
  that section rather than retaining a misleading physical citation. An
  agreement needs independent group evidence, and `all documents` coverage
  cannot be established by a shared supplement alone.
- **Per-document sections**: assembled by code, never by the model: a
  count ("3 of 12 documents."), the unclear documents with why and those
  not read, then one entry or table row per matching logical group. In a
  group report the condition quotation and every nonmissing table cell
  have independently verified physical citation IDs.
- **`{documents}`** and **`{key_documents}`**: the count, and the chosen
  documents' titles, written by code.
- **Citation evidence**: the tool's `[n]` citation identifies the entire
  physical file. The displayed evidence excerpt is an original passage that
  was read. It contains a checked positive or negative quotation, or supports a
  checked summary, where possible, rather than always being the first page.
  One excerpt cannot establish every claim about a long document; the
  report's physical source list retains the complete path.
  `physical_locations` records its representative page/section, line range
  and notebook cell. Reduction and repair use only the original passages
  supplied in successful map calls, not unread passages from that file.
- **The headline**, when the template asks for one, is checked immediately
  after each call. The shared headline helper performs at most
  `REPAIR_ATTEMPTS` targeted rewrites. If the shortest usable headline
  is still too long, the existing word-boundary fallback is applied
  without a final "and" or "of". If no whole word fits, the original
  headline remains and the final Check list reports its length violation.
  Numbered citations are removed from headlines. The existing publication
  policy for explicitly partial project reports is unchanged.

## Defaults (`defaults.json`)

### `SETTINGS`

Project-type intent settings (the `tool` object) override these packaged
defaults. Saved project-specific overrides take precedence for exposed
settings. See the [configuration policy](../../../docs/configuration.md#tool-configuration-and-resources).

- `TEMPLATE` (default `"choose"`): the project template's file name
  without `.md`, or `choose` to use the only valid template or ask for a
  choice when the question names none. An explicit name in the question
  takes precedence over this setting.
- `DOCUMENT_TOKENS` (default `2500`): approximate aggregate excerpt
  tokens per logical group (300-16000).
- `MAX_DOCUMENTS` (default `200`): most independent anchors (1-2000).
- `TARGET_ROLES` (default `[]`): allowed accepted anchor roles.
- `EVIDENCE_ROLES` (default `[]`): allowed accepted supporting roles.
- `RELATED_EVIDENCE` (default `[]`): accepted evidence relation IDs to
  expand. Empty lists preserve anchor-only reading unless an explicit
  role filter or relationship is configured.
- `REPAIR_ATTEMPTS` (default `2`): rewrites per nonconforming headline
  or section outside its limits or with a citation problem (0-4).
- `CONFIRMATION` (default `"when_large"`): `always`, `when_large` or
  `never`.
- `LARGE_BATCHES` (default `10`): with `when_large`, plans with more model
  calls than this ask first (0-1000).

### `READING`

- `QUICK_DOCUMENT_TOKENS` (default `600`): aggregate group excerpt tokens
  in the quick version (100-16000).
- `GROUP_TOKENS` (default `6000`): most tokens of notes written from in
  one call; more are condensed in groups first (1000-64000).

### `TEMPLATE_VALIDATION`

- `LIMIT_TOLERANCE` (default `0.1`): fraction by which word limits may be
  missed either way (0-1).
- `MIN_TOTAL_WORDS` (default `50`): smallest `max_words` a template may
  set.

### `ESTIMATES`

Planning assumptions for the time shown in the plan, not limits.

- `PROMPT_TOKENS_PER_SECOND` (default `700.0`) and
  `REPLY_TOKENS_PER_SECOND` (default `25.0`): model speeds.
- `CALL_SECONDS` (default `1.0`): fixed time per call.
- `MAP_PROMPT_TOKENS` (default `300`) and `MAP_REPLY_TOKENS` (default
  `250`): a document call's instructions and reply.
- `SECTION_PROMPT_TOKENS` (default `300`) and `SECTION_REPLY_TOKENS`
  (default `400`): a section call's instructions and reply.

### `MODEL_CALLS`

- `THINKING` (default `"off"`): `inherit`, `on` or `off` for the tool's
  model calls.

## Limits

A document is read through a bounded excerpt, so some relevant facts
may never be provided to the model. The verification step checks source
wording, table values, numerical assertions, comparisons and citation
anchors deterministically. It cannot prove that a paraphrase is true, that
all relevant passages were read, or that a quoted fact supports the model's
broader interpretation. In particular, a valid source quotation may be
about a different experiment or data subset. `valid: true` therefore means
**the automated structural, coverage and source-anchoring checks passed**,
not that the scientific content has been independently established.
Unresolved source evidence remains visible in a partial report. Researchers
must check substantive conclusions against their original cited documents.

## Behavioral instructions

Report sections, headlines, and their existing repairs opt into project and
intent instructions. Each document's notes and checks, note condensation and
key-document number selection remain isolated. Actual prompt-work estimates
include the composed system prompts.
