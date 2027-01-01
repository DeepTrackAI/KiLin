# Source selection, import, extraction and chunking

## Scope and owners

Source ingestion converts **local files chosen by the user** into text units
with traceable origin, then token-bounded chunks for retrieval. The four
operations should not be mistaken for one transaction:

![Directory scanning and explicit file selection feed two possible managed-source workflows, followed by file readers, source units and chunks.](figures/source-ingestion.svg)

*Figure: Source selection, the two managed-import APIs, format-specific extraction and chunk identity are distinct; original source files remain unchanged.*

| Step | Owner / main API | Output |
| --- | --- | --- |
| Preview policy | `repository.scan_repository()` | Scan report with entries, selected files, skip codes |
| Snapshot / source management | Create through preparation APIs; update through explicit import/synchronization APIs | Managed copies and import inventory |
| File content | `sources.read_repository_files()` | `SourceFile` records |
| Natural units | `sources.extract_source_units()` | `SourceUnit` records |
| Chunking | `chunking.chunk_source_units()` | `Chunk` records with stable identifiers |
| Change comparison | `repository.build_repository_manifest()`, `compare_repository_manifests()` | Added, removed, modified content state |

The complete workspace ownership model, including which APIs create
`sources.json` or `source_snapshot.json`, is documented in
[Project workspaces](project_workspaces.md).

## 1. Selecting sources is policy, not reading

`scan_repository(repository, *, extensions, include_paths, exclude_paths,
max_file_bytes, max_entries)` walks a resolved local root using `os.scandir`.
It rejects remote-looking addresses, invalid size limits, a home/root scan,
and malformed relative include/exclude paths. Directories are inspected
without following descendant symlinks/junctions. Entries are sorted for a
stable report; a scan can report `complete=False` when a non-root directory
could not be inspected. Exceeding `max_entries` raises rather than returning
a falsely complete inventory.

The report contains the resolved repository root, normalized suffixes,
include/exclude paths, byte/entry totals, `selected_files`, and entry rows.
Each row has `path`, `status`, a human-readable `reason`, and a stable
`reason_code`. The codes are defined in
[`repository_reason_codes.json`](../kilin/repository_reason_codes.json),
validated once by `repository_reason_codes.py`, and transmitted to the
frontend in its settings event. The code decides what the app offers, not the
wording of the reason: only a file skipped for `file_too_large` can still be
ticked, which raises the limit. See [GUI protocol](gui_protocol.md).

Scanning **does not establish an access-control boundary**. Between a
filesystem check and subsequent opening another process may change a path.
The directory scanner's exclusions are project/source-selection defaults,
not a guarantee that every secret has been identified. Especially important:
**direct file selection has a separate rule from automatic directory scans**.
An explicitly imported regular file may have an excluded-looking name or
extension. The managed import inventory (`sources.json`) records the selection.
The workspace applies a format check after metadata-only scanning, including
explicit imports and retained versions: a source must have an installed
extension module or contain valid UTF-8 text without NUL characters. The
text fallback is checked in bounded blocks, without extracting documents or
importing reader dependencies. Unsupported formats are excluded with reason
code `unsupported_source_format`; existing copies and ownership records are
preserved. Supported-format extraction errors and filesystem errors still
propagate.

External POSIX repository records can retain valid local names that are
not portable across platforms. Native Windows scans and manifest reads
reject nonportable path components before interpreting them as filesystem
paths. Managed workspace imports and operations use the stricter portable
rule on every platform (see the [workspace contract](project_workspaces.md)).

Packaged `REPOSITORY` exclusions and default suffixes are documented in
[Package defaults](package_defaults.md). A project type and saved profile
also set selection rules; see [Configuration](configuration.md).

## 2. Snapshot and provenance alternatives

Source processing can read managed copies from two distinct workflows:

| Workflow | Creation API and provenance | Explicit update path |
| --- | --- | --- |
| Cumulative imports | `prepare_sources_workspace()`; `sources.json` records imported copies. | `add_project_sources()`, managed removal and `sync_project_sources()`. |
| Single-source mirror | `prepare_project_workspace()`; `source_snapshot.json` records the mirror. | `synchronize_project_workspace()`. |

Their replacement/deletion semantics are not interchangeable. The complete
[workspace contract](project_workspaces.md#explicit-imports-and-source-selection)
owns those semantics, collision handling, original-file protection and
partial-failure behavior. Source readers should consume the resulting
validated selection, not perform another implicit import or synchronization.

An empty newly created managed workspace is valid. It uses the same
[core source-directory convention](project_workspaces.md#source-directory-convention)
as a populated project; no example corpus is invented. Creation eligibility
and later import APIs are documented with
[workspace creation](project_workspaces.md#creation-opening-and-explicit-updates).
Opening a saved profile requires the canonical real `sources/` directory.
Another folder is rejected without changing user files. Outputs/templates are
separately managed user files and remain outside source indexing.

After explicit source changes, the GUI asks the core to refresh indexes.
Imports and indexing are not a single multi-file transaction: successful
copies can remain when a later import or index refresh fails. Do not infer
that a valid managed import inventory proves a completed retrieval rebuild.

### Recoverable source failures

A project refresh isolates expected file-local access failures and known
invalid document content, including encrypted PDFs. Damage to a Word file or a
PDF gives errors of many kinds, so every error while it is read counts as
invalid content; only trouble of the computer, such as too many open files,
does not. Other valid sources remain available. Failed managed files stay in
the workspace and in the semantic source selection, but their text, chunks,
content identities and source cards are excluded from the accepted index
generation. A subsequent refresh retries these files, including those repaired
without reimporting. The workspace shows their paths and reasons; the index
trace retains the underlying failures. Pages that cannot be recognized are a
matter of their own; see [PDF OCR](#pdf-ocr).

Standalone manifest construction, repository reading and extraction remain
strict by default. Unsafe paths, invalid ownership, incomplete directory scans,
unexpected errors of other readers and indexing infrastructure failures are not
converted into successful partial indexes. A copy failure can still interrupt a
multi-file import; earlier completed copies are preserved.

The optional source-card channel runs *after* ordinary chunk, semantic,
lexical and graph indexing. It selects eligible documents, reuses cached
cards and embeds missing summaries without replacing original passage
evidence. See [Automatic source-card indexing](retrieval_pipeline.md#automatic-source-card-indexing).

## 3. Reading files and retaining source coordinates

`read_repository_files(report)` consumes the report's `selected_files` in
order. It resolves each selected path again, rejects traversal, links,
non-files and paths escaping the selected root, then uses a suffix-specific
reader if one exists. Other inputs are decoded as UTF-8. Binary content is
not automatically made readable by giving it a textual suffix. The PDF
reader uses two required package dependencies: `pypdf` opens the PDF,
checks encryption, counts pages and supplies fallback text; `pdfminer-six`
provides the primary layout-aware extraction. The same PDF always gives the
same text: text boxes at equal distances, as in tables, keep the order in
which they are found. Some PDFs lose signs such as "−" and "≤", or give another
one; a [table](pdf_signs.md) that everybody can extend tells what the page shows.
The words of a printed line stay together and in order, also at a wide space or
a raised number. Text that is printed upwards, downwards or slanting is read as
words, and a page that is printed sideways is turned first. Words in a figure
stand behind the text of the page, and what a reader cannot see of a page or a
figure is left out. What publishers print around the text, such as the date of a
download, is taken out of the pages and written once;
[Paper formats](paper_formats.md) also tells how to add one.
Tables with a caption are written row by row; see [Tables](#tables).
Invalid and encrypted PDFs are rejected. By default
the reader takes the text that a PDF contains and rejects a PDF without any;
project indexing also recognizes scanned pages. See [PDF OCR](#pdf-ocr).

A Word `.docx` file is read with `python-docx` into Markdown-style text:
headings become `#` lines, numbered or bulleted items become indented `-`
lines, and each table row becomes one line of cells separated by ` | `; see
[Tables](#tables).
Indented paragraphs without numbering are not turned into list items. Signs of
the font "Symbol", such as µ and ≤, become ordinary characters. A binary Word
`.doc` file is read with `olefile`: paragraphs, table rows and notes are kept
the same way, but headings are not recognized. Word files are recognized by
their first bytes, so a `.doc` renamed to `.docx` (or the reverse) is still
read by the right reader.

The reader can consume selected files from an incomplete scan report, subject
to the same path and content checks. `build_repository_manifest()` instead
requires a complete scan report, and checks each selected path again before
reading it. A partial selection can yield readable files but cannot establish
authoritative repository state for source removal or index validation.

`SourceFile` contains a relative path and extracted text; `SourceUnit`
contains a path, text, inclusive line range, kind, optional symbol/section,
optional notebook cell, and optional child units. The `extract_source_units`
entry point chooses format-specific parsing and validates unit provenance.
It does **not execute source files or notebook cells**.

| Extension module | Implemented structural unit strategy |
| --- | --- |
| `sources_py.py` | Python AST declaration boundaries and subordinate regions |
| `sources_m.py` | MATLAB declaration/section patterns in text |
| `sources_md.py` | ATX Markdown headings and sections |
| `sources_ipynb.py` | Notebook JSON: code cells with their [printed output](#notebooks), Markdown cells, and cell coordinates |
| `sources_pdf.py` | Native and recognized PDF page text; physical page/section coordinates; what a publisher prints around the text as a unit of its own (`pdf_marks`) |
| `sources_docx.py` | Word text with its notes in reading order; Markdown heading sections |
| `sources_doc.py` | Old Word 97-2003 text with its notes in reading order; no headings |
| `sources_html.py` | HTML page text with heading sections; as code, source markup split at main HTML elements |
| `sources_js.py` | JavaScript line-leading functions, classes, and direct methods; lexical masking and balanced braces prevent spurious declarations and scope crossings |
| `sources_r.py` | R top-level functions, classes, and S4 methods, with attached comment blocks and class-method children |
| `sources_json.py` | JSON preserved as written; top-level object keys become child units for large files |
| `sources_tex.py` | LaTeX front matter and sections at `\part` to `\subsubsection`; the setup before `\begin{document}` and everything after `\end{document}` left out |
| `sources_bib.py` | BibTeX entries and macros as independently indexed units with citation keys |
| `sources_bbl.py` | Compiled LaTeX `\bibitem` references with original line and key provenance |
| `sources_txt.py` | Nonblank paragraph text units |

Web pages may leave out end tags. In the page text, a paragraph, list item,
cell or row ends where the next one begins, and headings, preformatted text
and tables inside a cell stand on their own lines between the parts of the
row. Such a table only arranges the page; see [Tables](#tables).

Footnotes and endnotes of Word files stand below the paragraph or table that
has their mark, with the number that Word shows: `Footnote 2: Smith (2020),
p. 5.` There is no number if the author chose the mark, or if the count begins
again on each page or in each section.

A `.docx` file is read as if all tracked changes were accepted: inserted text
is there, deleted text is not. In an old `.doc` file, deleted text is read
too.

Some content is never read: raw cells, warnings and pictures of
[notebooks](#notebooks); headers, footers, comments, text boxes, pictures,
equations and the automatic table of contents of Word files; comments and other
annotations of PDFs. A question about such content finds nothing, although the
file is indexed.

JavaScript extraction uses lexical masking within `sources_js.py` to keep
comments, strings, template literals, and likely regex literals out of
structural matching. It preserves source offsets and balances braces to
separate declarations from unrelated statements. This is a conservative
heuristic, not an ECMAScript parser: inline/mixed-line declarations,
dynamic code, and executable template interpolations are not fully
analyzed. Unrecognized text remains searchable as source context.

R extraction similarly preserves the original source text and line
provenance. Top-level `r_function`, `r_class`, and `r_method` units include
their associated comments. A comment-only line between a function's
parameter list and its opening brace does not terminate the function.
Other statements remain in `r_script` units. R readers use structural
heuristics rather than executing R or building a complete syntax tree.

JSON extraction retains the original file text and line coordinates.
Large top-level objects can be divided into child units at their
keys, while arrays and single-line objects remain whole. The reader
is a structural scan, not JSON validation; malformed JSON can still
be searched. Projects selecting `.json` record `json_source_units`
(`top-level-keys-v2`) in index metadata. Key line coordinates follow
Python's `splitlines` boundaries, including Unicode separators inside JSON
strings. Index reuse requires the matching extraction-format marker for
projects selecting `.json`. Other projects do not depend on that marker.

Word title and author properties are read separately for document
search headers and the paper-summary tool. The property reader handles OLE
(`.doc`) and OOXML (`.docx`) containers based on their signatures, returning
missing metadata on unreadable documents. It does not invent bibliographic
information or change the stored-file size policy.

**HTML as text or as code.** A project reads its files as code when its
type's `code_graph` capability is `true`, as for Code projects;
`"auto"` and `false` read them as text. HTML is the one format read
differently: as text, `read_source_file` keeps what a reader sees, with
headings, lists and tables, and leaves out scripts, styles and tags, like
a Word file; as code, `read_repository_files(..., as_code=True)` keeps the
file as written and `extract_source_units(..., as_code=True)` uses the
reader's `extract_code_units`. Citation line numbers refer to the text
that was indexed, so the reference preview reads the file the same way.
The index records `html_as_code` for projects that select `.html`, and
HTML cached as code has a separate identity from HTML cached as page text.
In a Code project, a page imports its local scripts and follows leading
direct calls from inline `on...` handlers. The graph reader ignores HTML
comments, inert
templates, and JavaScript string contents. HTML read as page text does not
contribute code-graph relationships, even when it contains examples of
markup. JavaScript functions and methods link their plain calls.

Literature profiles allow `.bib` and `.bbl` alongside `.tex`.
Selected bibliography files are ordinary indexed sources, not hidden
auxiliary resources: a BibTeX entry and a compiled `\bibitem` can each
be searched with its original source provenance. The lightweight
extractors do not compile LaTeX or prove that a cited paper supports a
scientific claim. Bibliographic declarations in a `.tex` document are
resolved by the reference checker and semantic discovery only against files
explicitly included in the workspace source inventory. The accepted manifest
can link both declared databases and same-directory compiled companions during
[deterministic discovery](source_manifest.md#deterministic-bibliography-discovery).
The reference checker independently retains its consumption precedence. See the
[workspace source-access policy](security.md#workspace-source-access-policy).

The intrinsic eligibility rules in `source_eligibility.py` distinguish
bibliography containers (`.bib` and `.bbl`, case-insensitively) from
independent document candidates. Both formats remain indexed physical files:
file inventories, literal scans and explicit bibliography lookup retain their
original paths and coordinates. Paper-oriented discovery, scientific-paper
cards, reference suggestions, and project reports exclude these containers
before applying selection limits. Eligibility of another suffix does not
establish that its contents are a publication. These deterministic rules do
not authorize additional reads or infer semantic relationships.

The implementation uses the actual suffix-to-reader dispatch in
`sources/sources.py` and its `extensions/` directory. An unsupported suffix
may be decoded as text, but it is not thereby semantically parsed. PDF OCR
is governed by the explicit extraction policy. Exhaustive language parsing
and executing notebooks are **not** features of this pipeline.

**Coordinate conventions:** `Chunk.start_line`/`end_line` are one-based
inclusive and refer to the source unit's coordinate system, not necessarily
a single physical file-wide line number. Notebook positions are cell-local;
PDF text is page-local with section provenance. Word (`.docx` and `.doc`)
line numbers refer to the extracted Markdown-style text, not to Word
pages. Citations and source previews must preserve these distinctions.
`Evidence` retains the source-unit `kind`, `section`, symbol, cell and
physical PDF page where available. `kind` distinguishes raw HTML units
from extracted Markdown-style units; when saved evidence does not say which
of them it is, that stays unknown and is not guessed from the settings of the
project. Tools that read whole files can record `raw_text` or
`extracted_text`, because their lines count through the file. Altering a
reader's coordinate convention is a compatibility-sensitive change; update
tests and evidence consumers.

### Tables

A passage with a value from a table is only useful if it shows to which row and
column the value belongs. So a table is one paragraph in the text of a source,
with a line for each row:

```text
Table 1. Age and weight of the patients.

Variable | Control | Treated
Women |  |
Age (years) | 45.2 | 47.1
Weight (kg) | 61.0 |
Men |  |
Age (years) | 50.2 | 51.1
```

- **Each value stands below its header.** Empty cells stay. A cell that goes
  over several columns counts for each of them. If a row has only one cell,
  such as the heading of a group, its text stands in the first column.
- **Long tables have parts.** A part has at most about 600 tokens, so that it
  fits into one passage. Each further part begins with the start of the caption
  and "…", the header, and the heading of the group to which its rows belong.
- **A table is a passage of its own**, with its caption and a short note below
  it, if the page or section around it is too long for one passage.

[`_tables.py`](../kilin/sources/_tables.py) writes tables in this form and
finds them again in the text; nothing is saved beside it. The tools take each
row as a sentence of its own and add the header of its columns. The writing
check leaves the rows out. Markdown and LaTeX files keep the tables that their
authors wrote; in Markdown, the tools find the rows as well.

**PDFs.** A PDF does not say what a table is. It only has letters and lines
with their places, and `pdfminer.six` gives the cells in any order, often
column by column. The reader looks for a caption, such as "Table 1", "TABLE IV"
or "Extended Data Table 2", and for the printed lines or shaded areas beside
it. Printed lines, or strips without words, divide the columns. Printed lines,
the distance of the lines and empty cells show where a row begins. The table
then stands right behind its caption. No word of the page is lost, and all
other text stays as it is.

If something is in doubt, the text of the table stays as `pdfminer.six` gives
it. This is so for a table without a caption, also if it is the rest of one
from the page before; for one whose columns or rows are not clear; for one that
is printed sideways on a page with other text; and for one in a picture, or on
a page whose text KíLín has to [recognize](#pdf-ocr). In a scan that came with
its text, the printed lines are only a picture, so the places of the words
alone show the table.

**Web pages and Word files.** A cell over several rows counts for each of them.
Many web pages use tables only to arrange their parts. If a cell has a heading,
code, another table or more than 1,000 characters, each row is a paragraph of
its own, without empty cells. In an old `.doc` file, the end of a row looks
like an empty cell; if the rows have different numbers of cells, each of them
is a paragraph of its own.

### Notebooks

Code and Markdown cells are read as they were saved; KíLín never runs them.
What a code cell has printed stands below its code, after a line `Output:`, so
that a value is found together with the code that gave it:

```text
weights = [812, 797, 828]
print(f"mean weight: {sum(weights) / len(weights):.1f} g")
Output:
mean weight: 812.3 g
```

| Read | Not read |
| --- | --- |
| Printed text (stdout) | Warnings, logs and other text on stderr |
| The plain text of a result, such as a number or a table | Its HTML, LaTeX or Markdown form |
| The name and the message of an error | Its traceback |
| The line that stands for a picture, such as `<Figure size 640x480 with 1 Axes>` | The picture |
| | Progress bars and other widgets |

- **At most 2,000 characters for each cell**, all its outputs together. Of a
  longer output, the beginning and the end are read, with up to 1,000
  characters each, cut at the end of a line. Between them stands a line such as
  `[… 3,412 characters left out …]`. So a value from the middle of a long table
  or log is not found. The number is `_MAX_OUTPUT_CHARACTERS` in
  [`sources_ipynb.py`](../kilin/sources/extensions/sources_ipynb.py); it is not
  a setting.
- **Colors and overwritten text are left out.** Of a line that a program has
  written over, such as a printed progress bar, only the last state is read.
- **An output can be older than its code.** If a cell was changed and not run
  again, the new code stands above the old output.
- **Every search reads the output too.** An exact search for a word also finds
  the word where it was printed.
- **Lines count through the code and the output.** If a cell has three lines of
  code, `Output:` is its line 4.
- **Pictures count for the size of the file**, although they are not read. Code
  projects skip files over 1 MB, which a notebook with many pictures can reach.
  "Maximum file size (bytes)" under Project → Indexing raises the limit.

### PDF OCR

Project indexing recognizes the text of scanned PDF pages on this computer.
PDFium draws the pages, and RapidOCR 3.10.0 recognizes them with ONNX Runtime
on the processor. These packages and headless OpenCV belong to the core
installation, also with the desktop installers and in a checkout, whose
launch brings them up to date. They are loaded when the first page needs them;
reading sources never installs or downloads anything. No text or picture of a
PDF is sent to a service.

RapidOCR brings its models along: the PP-OCRv6 detector and recognizer and the
PP-OCRv4 orientation classifier. They are checked against the SHA-256
checksums of the
[RapidOCR 3.10.0 registry](https://github.com/RapidAI/RapidOCR/blob/v3.10.0/python/rapidocr/default_models.yaml),
and the recognizer must contain its character dictionary. Missing or damaged
models are reported.

OpenCV is pinned to 4.14.0.94, which has a wheel for macOS 14 on Apple
Silicon. There the MLX backend also requires `opencv-python`, which installs
into the same `cv2` package folder. The `mlx` and `app` extras therefore pin
it to the same OpenCV build, so that either installation order leaves one
consistent version. The two distributions still own the same files:
uninstalling one of them in place can damage the other, so prefer a clean
versioned runtime.

```python
from pathlib import Path
from kilin.sources.extensions.sources_pdf import read_pdf_with_ocr

source = read_pdf_with_ocr(
    Path("/path/to/document.pdf"), Path("document.pdf"), mode="auto"
)
print(source.text)
for page in source.pdf_pages:
    print(page.page, page.method, page.diagnostic)
```

| Mode | Which pages are recognized | When a page fails |
| --- | --- | --- |
| `off` | None. Only the text that the PDF contains is read. | |
| `auto` | Pages with little or badly damaged text, if they show something. | The page keeps its own text, and its record says why. |
| `force` | All pages. The text that the PDF contains is not used. | The reader raises an error. |

`auto` looks closer at a page with fewer than 32 letters and digits, or with
many missing glyphs. What a publisher prints around the text does not count, so
a scan with the stamp of a library is recognized too. It recognizes the page if
glyphs are missing, if a page without text shows anything, or if pictures cover
about 60% of a page with little text. Only pictures at the top level of the
page count, so nested or inline pictures, tiled scans and watermarks can
mislead this rule; `force` is the way around it. Pages are drawn at 300 DPI,
with at most 4096 pixels on a side and 16 million pixels in all; larger pages
get a lower resolution. These values are not settings. Lines stay in the order
in which the model returns them: check columns, equations and exact quotations
against the page.

Pages keep their physical position. If the engine finds no text on a page,
the record of the page says so; the page keeps the text it had, or is empty
with `force`. If no page of a PDF can be read, the reader raises an error,
while project indexing keeps the empty file with its page records and
continues with the other sources.

**Page records.** Each page has a record with its number, the method
(`native`, `ocr` or `empty`) and a diagnostic; a recognized page also has the
version of the engine, the model, the resolution and the mean confidence, if
the model gives one for every line. The records live in
`sources/_extraction.py`, independent of the engine.
`read_repository_files()` reads with `pdf_ocr_mode="off"` by default; with
`"auto"` or `"force"` it returns the records in `SourceFile.pdf_pages`.
Source units and chunks carry the record of their page as `pdf_extraction`.
It is never part of the text or of what is embedded. The tool registry turns
this one record into a JSON dictionary and refuses every other object, and
the answering core turns it back for saved evidence.

**In a project.** The setting is `[pdf] ocr_mode`; a profile without it uses
`auto`. An update or repair of the packages or models changes the identity of
the extraction, so the next synchronization reads the PDFs again and embeds
their passages, but not those of other files. No tool and no question starts a
recognition. The reference check combines recognized pages with the
column-ordered text of the PDF, but does not look for superscripts in a
document with recognized passages, because that search does not know pages. The
writing check uses the cached text, keeps paragraphs within their pages, and
numbers its review lines through the document while its evidence keeps the
page. Saved citations keep their record when a PDF is read again.

**Failures.** Every batch of files starts PDFium and the engine at most once
and uses them for all its PDFs. If one of them cannot start, the batch does not
try again, and the next batch does. A PDF that cannot be opened or drawn
concerns only that file. The page diagnostics of a project are grouped: a
runtime that is missing is one error with all its pages; other outcomes are an
information, a warning or an error of their page. A page where nothing was
recognized is only an information if the document has other text and no missing
glyphs; it can still show text, so look at it if you expected some.

After repairing an installation, open the project again. If pages were not
recognized because a package or a model did not start, KíLín tries to start it
each time a project is opened or its sources have changed. As soon as it
starts, these PDFs are read again. Until then they keep the text that they
contain, and are not read each time.

### Cache of the extracted text

`kilin.sources._text_cache` owns `indexes/source_text.json`: its format, the
identity of an extraction, the checks before reuse, and the page diagnostics.
For a PDF the entry holds the mode, the extractor and the OCR packages and
models beside the hash of the file, and an entry that does not match or is
damaged is not used. A new sign in the [table for PDFs](pdf_signs.md), or a new
line in that of [paper formats](paper_formats.md), changes the extractor.
Entries of other formats depend on the hash of the file, and those of HTML
files also on whether they were read as code. Some formats also have a version
of their reader (`_READER_VERSIONS`). It is raised when a reader gives another
text, other passages or other names for the same file. The next refresh then
reads all files of this format again and embeds the passages that changed.

The coordinator of the retrieval asks this module and decides about vectors and
indexes; it reads no page records and loads no OCR package. The summary in the
app counts the files of the accepted index state. Entries that are missing or
stale are counted separately and add nothing to the recognized pages.

## 4. Chunk boundaries and identifiers

`chunk_source_units(units, *, count_tokens, target_tokens, max_tokens,
overlap_tokens)` uses the **selected embedding tokenizer** to estimate
length, not a universal character-to-token conversion. It honors natural
units where possible, subdivides oversized units, and can overlap adjacent
chunks according to the validated parameters. `max_tokens >= target_tokens`
and `0 <= overlap_tokens < target_tokens` are required. A callback reporting
a negative or non-integer count raises a validation error.

```text
File                Units                 Chunks
------------------  --------------------  -------------------------------------
notes.md
   1 # Storage      Storage  lines 1-4    lines 1-4    the whole unit
   5 # Results      Results  lines 5-36   lines 5-16   the unit is too long, so
  36 (last line)                          lines 15-25  it is divided; two lines
                                          lines 24-36  overlap
tracks.py
   1 import os      module   lines 1-5    lines 1-5
   6 def first      first    lines 6-7    lines 6-7
   9 class Tracker  Tracker  lines 9-16   lines 9-16   a whole class; if it is
                      add    lines 12-13               too long, a chunk for
                      total  lines 15-16               each of its parts
paper.pdf
     two pages      Page 1   lines 1-40   page 1, lines 1-40
                    Page 2   lines 1-38   page 2, lines 1-38
tracks.ipynb
     two cells      cell 1   lines 1-2    cell 1, lines 1-2
                    cell 2   lines 1-9    cell 2, lines 1-9
```

A unit that fits `max_tokens` stays whole. A longer one is divided into its
child units if they cover it, otherwise at line ends near `target_tokens`,
and neighbors share whole lines up to `overlap_tokens`. The child units of a
page or section with [tables](#tables) are each table with its caption, each
further part of a long one, and the text between them. Only a single line
that is too long is divided inside. Lines count through the file, but in a PDF
through the page and in a notebook through the cell.

A `Chunk` preserves `identifier`, relative `path`, exact fragment `text`,
start/end line, `kind`, `symbol`, `section`, and `cell`. The identifier is
content/location-derived using an unambiguous JSON-array encoding. A change
in the identifier algorithm is an index-format compatibility change: old
indexes may need rebuilding. The generic `CHUNKING` default arguments are
**different** from `PROJECT_PROFILE` values persisted in newly created
projects; the active RAG pipeline passes its project's saved values.

## 5. Refreshing sources and avoiding unnecessary embeddings

[Accepted source organization](source_manifest.md) uses the authoritative
selected inventory for role and relationship editing and lifecycle
reconciliation. Managed imports, synchronization and removals reconcile
completed changes under the saved defaults, even after partial failures.
`refresh_source_manifest()` reconciles manually arrived selected files and
reports pending roles, retained versions and discovery proposals. Explicit
semantic edits and `RAGSession.refresh_source_metadata()` do not update
physical fingerprints, rebuild indexes or prepare source cards.

The derived index source state (`indexes/index_source_state.json`) stores
a repository manifest of selected file fingerprints for change comparison.
After a source update, `RAGSession.refresh_sources(project)` first reconciles
semantic metadata, returning its separate outcome, then connects the new
inventory to extraction, chunking and index reuse. Changes
to a reader's text or coordinates can change chunk identity even when the
original file is unchanged, so reader changes need cache/evidence tests too.

The [incremental-index contract](retrieval_pipeline.md#incremental-updates)
owns reuse eligibility, model identity, full-rebuild fallback and which
indexes are rebuilt. Index source state equality is not index-payload integrity;
`retrievals.persistence` validates that separate boundary. A refresh should
not silently reuse vectors merely because a path or model ID looks familiar.

### Automatic synchronization of managed sources

Opening a RAG session reconciles the selected inventory against the saved
source organization. Before each new answer, `RAGSession.ensure_sources_current()`
checks the managed `sources/` directory and the saved selection policy. A
standalone caller should invoke this method before obtaining a new source view.
`open_project()`, source inspection, and an existing source view do not
perform an implicit refresh or write any metadata.

The loaded session captures a complete selection, the root identity, relevant
indexing configuration, and file device, inode, size, modification and change
timestamps. An unchanged reliable snapshot requires no rehashing or indexing.
A metadata-only change is confirmed by SHA-256; identical bytes reuse the
existing generation, including its text, chunks, vectors and cards. Systems
without reliable change timestamps, including Windows, where the change
timestamp is the creation time, use content verification: every selected
source is hashed at the start of each answer and accepted bytes are checked
again immediately before committing it. Intermediate checks compare the
stamps and hash evidence files not covered by the initial check. Generated
reports are also checked immediately before publication; a PDF rendered
after its Markdown report is checked separately. For unchanged sources,
ordinary questions therefore require two full hashing passes, not one pass
per model call or checkpoint. Fresh answers never reuse a standalone
call's check. The desktop uses the same `ask()` operation and receives a
notification when automatic synchronization and indexing have completed.
Outside an answer, each check hashes the accepted selection again.
These checks detect same-size, same-timestamp changes present at a content
verification boundary, but do not lock files against concurrent edits.
Only the session keeps these identities. The saved index state holds sizes and
SHA-256 hashes, so a project can move to another computer.

Manual additions, removals and changed bytes go through the incremental
indexing and the saved default roles and rules. A rename is a removal and an
addition, not a transfer of an accepted role. Removed semantic records and
historical references are retained; reappearing files still require explicit
role resolution. No original import location is synchronized automatically.
A complete empty directory is valid. An unavailable directory or incomplete
scan is not an empty project. An unreadable selected file retains its
selection and organization, but no old passage or accepted content identity;
it is retried at the next operation.

Index preparation compares extraction hashes with the accepted manifest
and rechecks the selection before publishing artifacts. Reusable settings
are invalidated before replacing the retrieval bundle and content state, and
published last. A failed refresh retains the previous loaded index identity
but blocks its use until a successful refresh. Already committed semantic
changes are not rolled back.

Operations freeze one physical and semantic generation. Evidence files are
verified by SHA-256 before use, including the passages that a tool gets. The
built-in source-display and saved-list-filtering tools may also
return excerpts saved with an earlier answer; those are compared with that
answer, not with newer bytes at the same path, and do not count as current.
Metadata is rechecked before accepting results and saving answers.
Changes cause an explicit error and require a new question, not an automatic
model retry. A report published while the generation was valid remains on
disk if a subsequent check fails; the staged PDF receives an additional check
before publication. Streamed text is a draft until the checkpoint commits.

These are best-effort freshness checks for cooperative local filesystems and
the session's sequential operation owner, not an OS-level atomic snapshot
or a transaction coordinating independent processes. Do not edit source
files concurrently with preparation or generation when reproducibility
matters. Incompatible index/model settings require the normal explicit
refresh or reopen workflow.

## Errors, boundaries and validation

- Failures to list or read a selected root, inconsistent scan reports,
  relative path traversal, or invalid source records propagate as explicit
  errors; callers must not treat a partial scan as a complete deletion list.
- File selection is a usability and privacy precaution, not a robust
  race-free isolation boundary or a comprehensive secret scanner.
- Explicit user import does not make an unreadable format extractable.
- Workspace deletion must be confined to managed source snapshots. Source
  originals should never be deleted by cleanup or reindexing operations.
- Changing extraction or chunk identity affects cache reuse, evidence
  coordinates and citation reproducibility; test these together.

## Change impact and verification

Selection, decoding and structural extraction are separate so a policy change
does not silently become a content transformation. When adding a reader,
follow the [extension checklist](extension_interfaces.md#source-readerextractor-contract)
and preserve exact text, stable ordering and the declared coordinate system.
Changes to unit boundaries or chunk IDs require review of cache reuse,
code graphs and citation previews together.

Run [scanner tests](../tests/kilin/test_repository__scan.py),
[source reader tests](../tests/kilin/sources/),
[chunking](../tests/kilin/test_chunking.py),
[eligible documents](../tests/kilin/test_source_eligibility.py),
[bibliographies in all tools](../tests/kilin/test__bibliography_eligibility.py),
[index provenance](../tests/kilin/test_rag__index_provenance.py) and
[reference previews](../tests/kilin/gui/test__reference_preview.py).
The [source-selection suite](../tests/kilin/gui/test__source_selection_frontend.py)
checks reason-code independence from human-readable wording. Real malformed
PDFs and optional readers may require additional format-specific fixtures;
no reader should execute notebook or source code to obtain text.

## Related

[Project workspaces](project_workspaces.md),
[Retrieval pipeline](retrieval_pipeline.md),
[GUI protocol](gui_protocol.md), [Security](security.md).
