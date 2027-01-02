# `reference_check`

Checks the references of one paper against the other files of the project:
"Check the references of the Smith paper". It tells which cited works the
project has and which are missing, where the paper cites each of them, and
whether the cited works say what the paper cites them for. References, files
and citations are found by rules, without a model, and each result has its
reason. Only the last question goes to the answering model.

## How it works

1. **The paper** is the one that the question names or points back to;
   otherwise the user chooses. A bibliography file is never taken for a paper.
2. **The references** are read from the paper and numbered; see
   [Reading the reference list](#reading-the-reference-list). A
   [LaTeX paper](#latex-papers) is read in its own way.
3. **The files** of the project are compared with each entry; see
   [Matching references to files](#matching-references-to-files).
4. **The citations** in the text are found, each with its sentence; see
   [Finding the citations](#finding-the-citations).
5. **The claims** are checked: each sentence with each cited work that the
   project has. See [Checking the claims](#checking-the-claims). First the plan
   is shown; see
   [Asking before a run](../../../docs/tool_packages.md#asking-before-a-run).
   The quick version checks the first `QUICK_CLAIMS` claims. The user can also
   skip this step.
6. **The report** is saved, and the chat shows the most important results; see
   [The answer and the report](#the-answer-and-the-report).
7. **Links** for missing works are added, without any network access. If the
   user wants, they are looked up online; see
   [Links and online lookup](#links-and-online-lookup).

## Reading the reference list

The rules are in `kilin/tools/_shared/references.py`; other tools use them with
their own limits. They copy the entries of the paper and invent nothing.

- **Beginning and end.** A list begins at its heading, such as "References and
  Notes", "8. References" or "Bibliography", also if a journal prints it with
  space between the letters. "Literature" counts if the text has none of the
  others. A heading in the table of contents begins no list. It ends at the
  next heading (acknowledgements, supplementary information, another list, or
  "Figure legends" in a draft), at the note of a publisher, at the caption of a
  table or figure, or where the numbers start again at 1. If the last entry of
  a page is longer than any reference, it ends where a reference can end: an
  appendix or the lives of the authors can follow without a known heading.
- **Numbers.** In a numbered list, each entry begins with the next number:
  `[3]`, `3.`, `3)`, `(3)`, or `3` alone, also a raised one, with or without a
  space in front of a name ("110.Smith"). A number or label that stands alone
  on its line belongs to the line below. A number that does not follow the one
  before, such as the second half of a range of pages ("…919–\n927."), stays
  inside its entry. Where Word or Markdown numbers the list, the text has only
  a mark for each entry; its number is then its place in the list. A "1)"
  behind a comma, a bracket or a dash, "a (4, 6," / "1) design", does not begin
  a second list.
- **Labels.** Some lists print a label in place of a number: "[LDS+02] J.
  Liphardt, …" in mathematics, "[Liphardt et al., 2002] Jan Liphardt, …" in
  computer science, "[S3]" in a supplement. The entries are then numbered in
  their order, and the answer shows the label behind the number. A list has
  labels if it begins with one, and two of them have digits or there are five.
- **Authors.** In a list without numbers, a reference begins where the one
  before is complete and a line begins with authors in a usual form: "Smith,
  J. A.", "Smith JA", "Smith, John A.", "John A. Smith", or an organization
  before the year. The names can go on over several lines. Where the year
  stands at the end, one name alone could also be a publisher: it has to have
  the form of the other names and to go on in the alphabet. If most references
  begin with something else, such as their titles, the list is divided at
  their ends. A dash for the authors of the reference before, "———, 2016.",
  begins a reference too, and their names are put in its place. So does a title
  in quotation marks behind a complete reference, as of a page without authors.
- **Paragraphs.** A Word, Markdown or text file has no pages, and an empty line
  ends a paragraph there. Most paragraphs are one reference each. One that goes
  on with the reference before belongs to it, such as its DOI, or the next line
  of a text that was pasted from a PDF. One that has neither authors at its
  beginning nor a date or an address is left out, and the answer names it. A
  heading ends the list, unless references follow on it ("Books").
- **Marks, notes and comments.** A mark in front of a reference, such as
  "*Smith, J." or "•• 12.", is no part of it. A note between the heading and
  the first reference ("References marked with an asterisk are included in the
  analysis.") is left out, and the answer names it. A comment that a journal
  prints below a reference belongs to that reference.
- **Several lists.** A paper can have a main and a supplementary list, each
  numbered from 1. The one that the question names is checked; otherwise the
  user chooses. Where nobody can be asked, it is the first one, and the answer
  says so. Citations are looked for in the text that belongs to the chosen
  list. A list that goes on with the numbers of the one before is a part of it:
  some journals print the references 1–56, then the methods, and then those
  that only the methods cite, 57–74. The text in between cites the list, too,
  and so does the text behind the last list.
- **No heading.** A list without one needs at least five entries in order,
  numbered with brackets, a full stop or a closing parenthesis, with authors
  and dates, a place in a journal or a strong identifier, and a recognizable
  end. An address alone is an entry as well. Dates in a chronology or
  instructions that mention an identifier are not enough. Other text can divide
  the list, for instance the last lines of the paper, above the second column.
  A short text in between, such as the head of a page or a comment on a
  reference, does not matter if few references have one. A heading in the same
  list counts more than such a run of numbers. The other forms of numbers count
  in a text that has neither: raised ones, for instance, which Word puts in
  front of endnotes when it saves a PDF.
- **What belongs to an entry.** Its DOI or PMID on the next line does, and the
  second half of an address or the page behind a volume; text and captions
  after it do not. Short notes and links to supplements between two printed
  numbers are kept if the list around them is clear. Page numbers, running
  heads and the number of the article at the foot of a page are removed, the
  latter only if it is confirmed by several pages. A head or foot can also look
  like a reference: the first and last lines of a page are left out if they
  stand on three pages, also with another page number. Of a heading on each
  page of the list, the first one counts. Lines that two indexed passages share
  are read once.
- **PDF.** The columns can be mixed in the extracted text, so pages with two or
  three columns of the same width are read again column by column, and a number
  that is printed beside a reference comes in front of it. If the text ends in
  all columns above the heading of the list, it is read before the list. A page
  is used in this way only if it has the same lines, in any order. The text by
  columns counts if more of its references have a date, a usual length and the
  next number, or end as references do. The lines of the list are then taken
  out of the text that cites it. Pages from text recognition keep their order,
  and a page that is not indexed adds nothing. In doubt, the indexed text
  counts.

If the text of the paper cannot be separated safely from an earlier list, it is
not used, and the answer says that citations and claims could not be checked.
That no list is found does not mean that the paper has none.

Endnotes of a Word file are no list yet, because what is read of the file does
not tell which sentence each of them belongs to. If most of them are
references, the answer asks for a PDF of the file, whose raised numbers tell
it.

## Matching references to files

Each entry is compared with every file of the project that can be a cited work
(`_matching.py`), in this order:

1. The DOI of the file stands in the entry. For an entry without a title: its
   year and its first page or article number stand on the first page of the
   file, with its first author.
2. The entry has the words of the title in the metadata of a PDF. The title
   counts only if it has enough telling words and most of them are printed on
   the first page, so not "Microsoft Word - draft.docx".
3. Otherwise, the words of the entry stand on the first page of the file.

The first author of the entry has to be among the authors in the metadata or on
the first page of the file. The result is:

| Result | Meaning |
| --- | --- |
| found | The file is the cited work. |
| probable | It is probably the cited work, with the reason. The same title with another first author is usually a preprint. |
| missing | The project does not have it. |
| unreadable | The entry is too short to tell. |

Other files that fit too are listed. For a probable match, the results of the
claims are provisional until the file has been checked.

## Finding the citations

The text before the list is searched for these forms, and tells which of them
the paper uses. The text behind the last list is searched for the same form. By
author and year, only what fits an entry counts there, because it can also have
another list, such as the other papers of a series (`_citations.py`):

- **Numbers in brackets** (`[3]`, `[2, 5–7]`, `[3, Theorem 1.2]`) or
  parentheses (`(6,7)`), if the paper uses parentheses more often. The number
  of an equation or a step is no citation.
- **Labels in brackets** (`[Ash70, LDS+02]`, `[S1–S3]`), if the list has these
  labels. The answer shows the numbers of the entries in their place.
- **Raised numbers** in a PDF. The font size and position of the print have to
  confirm them; exponents, units and subscripts are left out, and so are the
  numbers in a list of authors. A range that is broken over two lines
  ("accumulation⁵⁹⁻" / "⁶¹") is read as one. The count in "high (3)⁴⁵,⁴⁶" is no
  argument of a function. Four digits and more are numbers of the list in a row,
  as Word prints endnotes that stand together: "⁸⁹¹⁰" for 8, 9 and 10.
- **Written numbers**: `Ref. 50`, `refs. 12,13`, `refs 8,19,20`, also in a
  paper that has no others.
- **Author and year**, also if the list has numbers. Entries without one are
  numbered in their order. These forms are looked for: "(Smith 2020)",
  "(Smith et al., 2020; Lee and Wu 2019a, b)", with "e.g.", "see" or a page
  ("2020, p. 17" or "2020: 17"), and "Smith and Lee (2020)" or "Smith et al.
  (2020a, 2021)" in a sentence, also "Smith/Lee (2020)" and "Smith and
  colleagues (2020)", all of them also in square brackets
  (`kilin/tools/_shared/author_year.py`). This form is used if it cites more
  entries than the numbers do, or, in a list without printed numbers, more than
  half of them: brackets can also have the numbers of equations, steps or
  paragraphs.

A citation by author and year means the entry with the same first author and
year. A label in front of the entry says both. Otherwise, the list can print
the authors in every usual form: "Smith, J. A.", "Smith JA", "Smith, John A.",
"John A. Smith", "Smith et al." or the name of an organization, with a comma,
"and", "&" or a slash between them. The year stands behind them, also with its
month ("Mar. 2020"), or at the end of the entry; the day on which a page was
read is not meant. Of the years of two editions, "1950/2020", one has to agree,
and an entry without a year fits if no other one does. The last word of a
family name counts, without accents, hyphens and case, also if the end of a
line divides it ("Heu-" / "vel"). Names of organizations count as a whole, also
those with "of", and the text is searched for those that the list has ("Kite
contributors, 2020"). Their short name fits too ("WHO 2020" for the "World
Health Organization"): in capitals, the first letters of the words with more
than three letters. A second author and the number of authors have to agree, as
far as they are known. Entries with the same first author and year get "a",
"b", ... in the order of the list, if these letters are not printed. A citation
that fits several entries is listed as ambiguous, and these entries are not
called uncited.

Words in front of the authors can be read as names: in "(KITE, Smith et al.,
2020)", what is cited stands there. If a citation with several names fits no
entry, it means the one that has all these names and the year, and whose first
author is among them, or the one that fits it without the first name.

A citation that fits none is listed as not in the list. What could also be
something else, because its name is not one family name ("The Ice Office,
2020"), is listed apart from it, as something that looks like a citation. A
name alone is left out if an entry has it together with this year, for instance
as its second author, if a volume follows ("Nature (2015) 12:5"), and if it is
a common word ("Phase 2020").

A sentence that is broken by the end of a page is put together first, also
around a page number, a running head, or the caption of a figure at the top of
the next page. The caption keeps its own citations. A citation at the top of a
page, "(Smith, 2020)." or the second half of one, "Smith, 2020).", belongs to
the sentence above it. This follows the pages and lines of the file; where they
are missing or unclear, nothing is joined.

The answer names references that are never cited, and numbers that are cited
but not in the list. The latter usually means that the list was divided
wrongly.

### LaTeX papers

A `.tex` file is read by `_latex.py`. Its references are, in this order:

1. the `thebibliography` environment in the file, in its printed order;
2. a compiled `.bbl` file;
3. `.bib` databases: first those that the paper names, in its order, then other
   linked ones. Only cited entries are listed, because a database often holds a
   whole library. They are numbered by their first citation, which can differ
   from the compiled paper.

The files of 2 and 3 are used only if they are linked to the paper by a
relation in `RELATED_LOOKUP` and have a permitted role. The Literature and the
Reviewing Assistant project types have the relation `bibliography_for`. That
the paper names a file is not enough to open it; other selected files are named
only to explain what is missing or ambiguous. See
[Security](../../../docs/security.md).

Citation commands (`\cite`, `\citep`, `\citet`, `\parencite`, `\autocite`, ...)
are read as the numbers that they print. The rest is turned into readable text,
line by line: dashes, letters, accents and common signs as they are printed,
web addresses and DOIs as they are, and a command that the paper defines
without arguments as its text. Keys that are cited but not in the bibliography
are listed in a note. `\nocite` is no citation.

The entries of 1 and 2 are read in the form in which the BibTeX styles of
publishers write them, for example those of the American Physical Society, the
Association for Computing Machinery, the American Chemical Society, the
American Psychological Association and Elsevier. The names of fields, which
such a style writes and does not print, are left out, and the address of a link
stands at the end of its entry. A `.bbl` file of the package `biblatex` has
another form and is not read; its `.bib` file is.

## Checking the claims

A claim is one citing sentence with one cited work. For each, the model reads
the passages of the cited work that are closest to the sentence
(`_shared/claims.py`).

- **Context.** The model also gets up to two sentences before and one after it
  from the same paragraph, at most 140 words with the sentence itself. If the
  sentence points back with words such as "this", "these" or "it", the
  sentences before it are also used for the search. For a row of a table, the
  context is the header of its columns.
- **Several references in one sentence.** The model is first asked what each of
  them is cited for (one call for the sentence). This only helps the search;
  the sentence of the paper is what is judged. If the sentence does not tell
  which part each reference is for, as with "[11-18]" after a list, a work that
  supports some parts is *partly supported*, and the comment says which.
- **A sentence about a publication**, such as "The results of this study were
  published [22]", is compared by the study that the sentences before describe.
  The cited work need not say that it was published, but it has to report this
  study.
- **Second look.** If the verdict is *not supported* or *no matching passage*,
  the model reads the next `RETRY_PASSAGES` passages in another call. A better
  verdict replaces the first one, and the comment says so.

A file without searchable text needs no call. If a judgment cannot be
completed, the claim is *failed*, which says nothing about the work; the others
go on, and the result is
[partial](../../../docs/answering_pipeline.md#independent-work-and-partial-results).

### Verdicts

| Verdict | Meaning |
| --- | --- |
| supported | The passages say what the sentence attributes to the work. |
| partly supported | They say a part of it, or something weaker, narrower or under other conditions. |
| background | The sentence only names the work as the source of a method, a tool, a dataset or a topic, and the passages are about it. |
| not supported | They are about the topic, but do not say it. |
| contradicted | They say the opposite or give another result. |
| no matching passage | None of the passages that were read is about the sentence. |

The model also has to quote the sentence that its verdict rests on. Code looks
for it in the passages: its words in their order, with the same numbers in
their places, also in names such as "CD4", the same negations and the same
direction ("increased" or "reduced"). Case, spaces, citation numbers that the
model leaves out, and words that a PDF divides at the end of a line do not
matter. A quote that is found is shown in the words of the passage, with the
numbers, signs and brackets at its ends, but without the last full stop, and
without the `\cite` of a LaTeX file in front of it. Quotation marks and accents
of a LaTeX file are shown as they are printed.

| Check of the quote | Name in the data | Meaning |
| --- | --- | --- |
| quote found | `exact` | It stands there word for word; its lines are given. |
| quote close | `approximate` | Its words stand there in their order, but not without something in between, such as a citation. |
| quote not found | `rejected` | It is dropped, and the comment says what the model quoted. |
| quote too short | `short` | It was not looked for. |
| no quote | `missing` | The model gave none. |
| | `not required` | A verdict that finds no support needs none. |

A work is *contradicted* only with a confirmed quote, otherwise it is *not
supported*. A work that supports the sentence, fully or in part, without a
found or close quote is counted as **to check**. That a quote is found shows
where it stands, not that the verdict is right.

### Rating

A work with a verdict that says something for it gets up to five stars, with a
score from 0 to 100: `★★★★½ (88/100)`. The verdict sets the band: 70–100 for
*supported*, 40–70 for *partly supported*, 10–40 for *background*. A confirmed
quote, and how many telling words of the sentence it has, decide the place in
the band. Ten points are half a star. All other verdicts, and support or
background without a found quote, are **unrated** and show empty stars, not a
score of zero. A rating needs no model. It is a rule of thumb: neither a
probability nor a measure of scientific quality.

## The answer and the report

The report is saved as `outputs/<paper>_reference_check.md`, and never
[overwrites](../../../docs/tool_packages.md#generated-output-safety) another
file. It has every reference with its file, the sentences that cite it, their
verdicts, the context that the model read and the text of the searches. The
chat has the numbers, the found, probable and missing references, the problems,
and the claims that are not fully supported. The confirmed quotes are its
evidence. Citing sentences are shown with their citations as raised numbers and
the checked one in bold. The number of a reference is never written as `[12]`,
because the chat would take it for a link to evidence.

Both tell how many requests were made to the model, for each stage: what
references are cited for, first judgments, second looks. If KíLín can count
them, they also tell the attempts, which include
[repeated calls](../../../docs/tool_packages.md#completion-display-and-accounting).
The plan estimates requests; it is no strict limit.

In the saved data, `verdicts` counts the verdicts of the model after the check
of the quotes, and `display_verdicts` counts them as they are shown, with **to
check**. `evidence_status_counts` has the checks of the quotes. Each rated work
and each claim in the trace has `verdict`, `display_verdict` and
`evidence_status`; the trace also has the passages of both readings, the place
of the quote and the rating.

## Links and online lookup

Each missing reference gets a link, which is made without network access: its
printed DOI, marked as not verified, or a search in Google Scholar by its
title. A title of one word is searched together with its author. An entry
without a title is searched by author, journal, year, volume and first page or
article number. An entry that is too short for the comparison with files gets a
link too if it has these, and can be looked up. A browser opens only when the
user clicks.

If the question asks for links, or if `ONLINE_LOOKUP` is on, the tool offers to
look the missing works up in Crossref and OpenAlex. It **asks before every
lookup**. Without a yes, or where nobody can be asked, the links stay as they
are. A question for links checks no claims, and permission for one is not
permission for the other.

- Only the missing entries and verified identifiers are sent, never the text of
  the paper.
- A result becomes a verified DOI link only if author, year and title agree or,
  for an entry without a title, journal, volume, first page or article number
  and year, and the author if printed. If several results fit, none is taken.
- Failed and uncertain lookups keep their search link.
- No PDF is downloaded, and nothing is added to the sources.
- The answers of these services change, so an answer with an online lookup
  cannot be repeated exactly, not even with the same
  [seed](../../../docs/model_management.md#seeds-of-projects-and-turns).

## Limits

- Citations by author and year are read only in common forms. A reference that
  is cited in another form is called uncited.
- Raised numbers are recognized only in PDFs. Without a comma between them,
  "¹²" can only be read as 12, and not as 1 and 2.
- An unusual layout can still divide or join entries wrongly.
- A claim is judged from a few passages, and not from the whole work. The
  verdict of the model can be wrong: it tells where to look.

## Settings

A project type or a project can change these values
([which one counts](../../../docs/tool_packages.md#configuration-precedence)).
See also
[Settings that several tools have](../../../docs/tool_packages.md#settings-that-several-tools-have).

| Setting | Default | Range | Meaning |
| --- | --- | --- | --- |
| `MAX_LISTED` | 20 | 1–1000 | Most items of each kind in the chat, those that need attention first. The report has all. |
| `VERIFY` | `true` | `true`, `false` | Whether claims are checked with the model. |
| `PASSAGES` | 6 | 1–20 | Most passages of the cited work that are read for a claim. |
| `PASSAGE_TOKENS` | 5000 | 300–16000 | Most estimated tokens of these passages; one often has 700 to 1000. The best one is always read. |
| `RETRY_PASSAGES` | 8 | 0–20 | Most further passages of a second look, also within `PASSAGE_TOKENS`. 0 turns it off. |
| `FOCUS_CLAIMS` | `true` | `true`, `false` | Whether the model is asked what each reference in a sentence is cited for. |
| `MAX_CHECKED_CLAIMS` | 100 | 1–1000 | Most claims. Later ones are reported as not checked. The calls for a second look and for `FOCUS_CLAIMS` do not count, so this is no limit on model calls. |
| `QUICK_CLAIMS` | 5 | 1–100 | Claims of the quick version, in the order of the paper. |
| `CONFIRMATION` | `when_large` | `always`, `when_large`, `never` | When to show the plan and ask first. |
| `LARGE_BATCHES` | 10 | 0–1000 | With `when_large`, plans with more claims than this ask first. |
| `ONLINE_LOOKUP` | `false` | `true`, `false` | Whether an online lookup is offered after every check. The tool asks all the same. |
| `MAX_ONLINE` | 100 | 1–1000 | Most missing references in one lookup. The others keep their search link. |
| `TARGET_ROLES` | none | roles | Roles that the paper may have; an empty list permits all. |
| `CANDIDATE_ROLES` | none | roles | Roles that a cited work may have; an empty list permits all. |
| `EVIDENCE_ROLES` | none | roles | Roles that files linked to a cited work may have; an empty list permits all. |
| `LOOKUP_ROLES` | none | roles | Roles that the bibliography files of the paper may have; an empty list permits all. |
| `RELATED_EVIDENCE` | none | relations | Relations of the linked files that can support a claim too; an empty list uses only the cited work. |
| `RELATED_LOOKUP` | none | relations | Relations of the bibliography files; an empty list uses none. |

## Internal values

Only the tool uses these values; a project cannot change them.

| Value | Default | Range | Meaning |
| --- | --- | --- | --- |
| `REFERENCES.REFERENCE_CHARACTERS` | 100000 | 1–1000000 | Most characters of the list, from its beginning. |
| `REFERENCES.NUMBERED_ENTRIES_MIN` | 5 | 1–1000 | Fewest numbered lines for dividing a list with a heading at its numbers. |
| `REFERENCES.RUNNING_LINE_REPEATS` | 3 | 1–1000 | Repetitions that make a short line a running head or foot. |
| `REFERENCES.RUNNING_LINE_WORDS` | 12 | 1–1000 | Most words of such a line. |
| `REFERENCES.ENTRY_MIN_WORDS` | 5 | 1–1000 | Fewest words of an entry. A shorter one is kept if each entry of the list has a number, if the file has no pages, or if it has a number and a DOI or a place in a journal. |
| `MATCHING.FIRST_CHARACTERS` | 1500 | 100–100000 | Characters of a file that count as its first page. |
| `MATCHING.TITLE_WORDS_MIN` | 3 | 1–100 | Fewest telling words of a title in the metadata. |
| `MATCHING.TITLE_ON_PAGE` | 0.6 | 0–1 | Least share of them on the first page, so that the title counts. |
| `MATCHING.TITLE_FOUND` | 0.8 | 0–1 | Least share of them in the entry for *found*. |
| `MATCHING.TITLE_PROBABLE` | 0.5 | 0–1 | The same for *probable*, with the first author. Not above `TITLE_FOUND`. |
| `MATCHING.PAGE_FOUND` | 0.85 | 0–1 | Without such a title: least share of the entry's words on the first page for *found*. |
| `MATCHING.PAGE_PROBABLE` | 0.65 | 0–1 | The same for *probable*, with the first author. Not above `PAGE_FOUND`. |
| `MATCHING.ENTRY_WORDS_MIN` | 4 | 1–100 | Fewest telling words of an entry; one with fewer is *unreadable*. |
| `MATCHING.COMMON_WORDS` | 17 words | lowercase words | Words that do not tell works apart ("journal", "review"). |
| `CITATIONS.BRACKET_MARKERS_MIN` | 5 | 1–1000 | Fewest citations in brackets for a PDF to use brackets and not raised numbers. A file without raised numbers can have fewer. |
| `CITATIONS.SUPERSCRIPT_RATIO` | 0.85 | 0.1–1 | A digit smaller than this share of the letters of its line is raised. |
| `CITATIONS.SIGNATURE_CHARACTERS` | 8 | 3–100 | Letters and digits before a raised number that have to agree in the PDF and in the text. |
| `CITATIONS.MAX_RANGE` | 50 | 1–1000 | Longest range in a citation; "1–4" has 3. |
| `CITATIONS.UNIT_WORDS` | 15 words | lowercase words | Words after which a single digit is an exponent ("cm2"; but in "nm23" it is a citation). |
| `CITATIONS.BYLINE_SHARE` | 0.5 | 0–1 | A sentence with a larger share of capitalized words is a list of authors or addresses, whose raised numbers are no citations. |
| `ESTIMATES.PROMPT_OVERHEAD_TOKENS` | 450 | 0–100000 | Expected tokens of the instructions for a claim. |
| `ESTIMATES.JUDGE_REPLY_TOKENS` | 256 | 1–131072 | Expected tokens of a judgment. |
| `ESTIMATES.REPLY_SHARE` | 0.6 | 0–1 | Share of these tokens that a judgment uses on average. |
| `MODEL_CALLS.THINKING` | `inherit` | `inherit`, `on`, `off` | Whether the model may [think](../../../docs/tool_packages.md#internal-thinking-policy) before it judges. |

The [speeds of the model](../../../docs/tool_packages.md#asking-before-a-run)
are the same in all tools.
