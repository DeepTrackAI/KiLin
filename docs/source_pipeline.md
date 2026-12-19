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
frontend in its settings event. The only special GUI opt-in is a file skipped
for `file_too_large`; protected or linked files do not become selectable
merely because a display message changes. See [GUI protocol](gui_protocol.md).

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
propagate. Do not add a security prohibition to the GUI by reinterpreting a
scanner explanation.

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
Alternative roots and source-root rebinding are rejected without changing
user files. Outputs/templates are separately managed user files and remain
outside source indexing.

After explicit source changes, the GUI asks the core to refresh indexes.
Imports and indexing are not a single multi-file transaction: successful
copies can remain when a later import or index refresh fails. Do not infer
that a valid managed import inventory proves a completed retrieval rebuild.

### Recoverable source failures

A project refresh isolates expected file-local access failures and known
invalid document content, including encrypted PDFs. Other valid sources
remain available. Failed managed files stay in the workspace and in the
semantic source selection, but their text, chunks, content identities and
source cards are excluded from the accepted index generation. A subsequent
refresh retries these files, including those repaired without reimporting.
The workspace shows their paths and reasons; the index trace retains the
underlying failures. This policy is distinct from page-level OCR outcomes,
which retain their existing handling and diagnostics.

Standalone manifest construction, repository reading and extraction remain
strict by default. Unsafe paths, invalid ownership, incomplete directory
scans, unexpected reader errors and indexing infrastructure failures are
not converted into successful partial indexes. A copy failure can still
interrupt a multi-file import; earlier completed copies are preserved.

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
provides the primary layout-aware extraction. Invalid and encrypted PDFs
are rejected. The native-only reader rejects entirely textless PDFs; project
indexing can recognize scanned pages automatically. Ordinary repository
reading remains native-only by default; see [PDF OCR](#pdf-ocr).
A Word `.docx` file is read with `python-docx` into Markdown-style text:
headings become `#` lines, numbered or bulleted items become indented `-`
lines, and each table row becomes one line of cells separated by ` | `.
Indented paragraphs without numbering are not turned into list items. A
binary Word `.doc` file is read with `olefile`: the body text, paragraphs and
table rows are kept the same way, but headings are not recognized. Word
files are recognized by their first bytes, so a `.doc` renamed to `.docx`
(or the reverse) is still read by the right reader.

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
| `sources_ipynb.py` | Notebook JSON, code/Markdown cell text and cell coordinates |
| `sources_pdf.py` | Native and recognized PDF page text; physical page/section coordinates |
| `sources_docx.py` | Word body text in reading order; Markdown heading sections |
| `sources_doc.py` | Old Word 97-2003 body text in reading order; no headings |
| `sources_html.py` | HTML page text with heading sections; as code, source markup split at main HTML elements |
| `sources_js.py` | JavaScript line-leading functions, classes, and direct methods; lexical masking and balanced braces prevent spurious declarations and scope crossings |
| `sources_r.py` | R top-level functions, classes, and S4 methods, with attached comment blocks and class-method children |
| `sources_json.py` | JSON preserved as written; top-level object keys become child units for large files |
| `sources_tex.py` | LaTeX front matter and sections at `\part` to `\subsubsection`; setup before `\begin{document}` left out |
| `sources_bib.py` | BibTeX entries and macros as independently indexed units with citation keys |
| `sources_bbl.py` | Compiled LaTeX `\bibitem` references with original line and key provenance |
| `sources_txt.py` | Nonblank paragraph text units |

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
not authorize additional reads or infer semantic relationships. Regression
coverage is in [bibliography eligibility tests](../tests/kilin/test__bibliography_eligibility.py).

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
from extracted Markdown-style units; unknown historical modes are not
inferred from current project settings. Raw-document tools can record
`raw_text` or `extracted_text` for their actual file-wide coordinate system.
These are evidence metadata, not changes to index formats or chunk identity.
Altering a reader's coordinate convention is a compatibility-sensitive
change; update tests and evidence consumers.

## 4. Chunk boundaries and identifiers

`chunk_source_units(units, *, count_tokens, target_tokens, max_tokens,
overlap_tokens)` uses the **selected embedding tokenizer** to estimate
length, not a universal character-to-token conversion. It honors natural
units where possible, subdivides oversized units, and can overlap adjacent
chunks according to the validated parameters. `max_tokens >= target_tokens`
and `0 <= overlap_tokens < target_tokens` are required. A callback reporting
a negative or non-integer count raises a validation error.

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
[index provenance](../tests/kilin/test_rag__index_provenance.py) and
[reference previews](../tests/kilin/gui/test__reference_preview.py).
The [source-selection suite](../tests/kilin/gui/test__source_selection.py)
checks reason-code independence from human-readable wording. Real malformed
PDFs and optional readers may require additional format-specific fixtures;
no reader should execute notebook or source code to obtain text.

## PDF OCR

The PDF extension provides local recognition during project indexing, as
well as a standalone explicit extraction entry point. PDFium, RapidOCR,
ONNX Runtime and headless OpenCV are installed with the core package, also
when using the desktop installers or the normal checkout setup. A normal
checkout launch synchronizes these requirements after an update. OCR is
optional to use, not a separately installed extra; recognition is initialized
lazily and never installs dependencies while reading sources.

The adapter renders candidate pages with PDFium and uses RapidOCR 3.10.0
with ONNX Runtime CPU inference. OpenCV is pinned to 4.14.0.94 to retain a
macOS 14-compatible Apple Silicon wheel and satisfy the existing NumPy
requirement. This preserves the installer support target; wheel availability
alone does not establish runtime compatibility. On Apple Silicon the MLX
backend also requires `opencv-python`, which installs into the same `cv2`
package folder. The `mlx` and `app` extras therefore pin it to the same
OpenCV build, so that either installation order leaves one consistent
version, and no OpenCV source build is attempted on macOS 14.
The two distributions still own overlapping files; uninstalling either
in place can damage the other. Prefer a clean versioned runtime and verify
OCR and MLX on the supported macOS 14 target.
The pinned bundled PP-OCRv6 detector and recognizer and PP-OCRv4 orientation
classifier are validated against their published SHA-256 checksums. Missing
or corrupt models are reported, not downloaded. The recognition model must
contain its character dictionary. No PDF text or images are sent to a service.
The model hashes are taken from the
[RapidOCR 3.10.0 registry](https://github.com/RapidAI/RapidOCR/blob/v3.10.0/python/rapidocr/default_models.yaml).

```python
from pathlib import Path
from kilin.sources.extensions.sources_pdf import read_pdf_with_ocr

result = read_pdf_with_ocr(
    Path("/path/to/document.pdf"), Path("document.pdf"), mode="auto"
)
print(result.source_file.text)
for page in result.pages:
    print(page.page, page.method, page.diagnostic)
```

The available policies are `off` (native text only), `auto` (assess sparse
or severely corrupted native text and recognize candidate pages), and
`force` (recognize all pages, without extracting native glyph text or falling
back to native text). Auto
mode keeps usable native text, preserves blank pages and records recognition
failures without discarding existing native text. The standalone reader
rejects a wholly unreadable PDF; automatic project ingestion retains an
empty representation and page diagnostics so other sources can be indexed.
Force mode raises on recognition errors; pages with no
recognized text remain empty. Page records remain aligned with the physical
page separators. OCR-derived text carries the engine version, model identity,
effective rendering resolution and available line-recognition confidence.

The initial auto policy uses a conservative threshold of 32 alphanumeric
characters, a missing-glyph count, and approximately 60% raster-image coverage
for sparse nonempty text. It uses top-level image bounds; unusual nested or
inline images, tiled scans, watermarks and layout errors can defeat the
heuristic. Force mode is the explicit override. Rendering targets 300 DPI
with a 4096-pixel side limit and 16-million-pixel area limit; large pages are
rendered at reduced resolution. These are implementation defaults, not user
settings. The model's recognition order is used as returned; scientific
columns, equations and exact quotations require independent verification.

This entry point returns metadata separately from `SourceFile`. The explicit
repository reader also accepts `pdf_ocr_mode="auto"` or `"force"`, and stores
physical page records in `SourceFile.pdf_pages`. These records are propagated
to source units and chunks as `pdf_extraction`; they are not inserted into
source text or embedding input. The default repository reader remains `off`.
The immutable record and its source-coordinate validation live in
`sources/_extraction.py`, independently of the recognition backend. At the
shared tool registry boundary, only this known source record is encoded
as a JSON dictionary. The strict JSON validator still rejects arbitrary
objects; the answering core restores typed metadata for saved evidence.
The existing extraction fields and cache formats remain unchanged.

The extraction-aware source-text cache records the PDF policy, extractor and
local OCR resource identity separately from the original file hash. Explicit
OCR preparation reuses compatible cached text and page metadata, and rejects
stale or malformed PDF cache records. Other source types keep their existing
cache identity.

Project indexing applies `[pdf] ocr_mode`, defaulting to `auto` even for
existing profiles without this optional setting. Installing, upgrading or
repairing the local OCR runtime changes the extraction identity when its
recorded resources differ. The next synchronization reads affected PDFs
again and updates derived indexes without re-embedding unrelated
files. Unchanged PDFs reuse their cached recognition. No tool or question
initiates recognition. Reference checking combines indexed recognized pages
with native column-ordered text when available; superscript glyph geometry
is disabled for documents containing OCR passages because the matcher is
not page-local. Writing checking uses verified cached PDF text, keeps
paragraphs within physical pages, and records page-local evidence while
using unique continuous review-line numbers for its reports and follow-ups.
Saved OCR citations remain annotated even if the current extraction changes.

Each source-reading batch lazily initializes PDFium and the recognition
engine only when required. It reuses the successful runtime across PDFs
and remembers initialization failures for that batch. A failed runtime
is not repeatedly initialized for subsequent pages or documents. The next
source-reading batch can try again. A failure opening or rendering a
particular PDF is still reported as a document/page problem, not an
installation-wide failure. Forced recognition continues to fail explicitly.

Page records retain the original diagnostic strings and coordinates. The
source layer groups shared runtime failures across accepted PDFs and
classifies other outcomes as informational, warning or error. No-text
results are informational when the document retains text, unless native
glyph corruption was detected. Wholly unreadable documents remain warnings.
A no-text result does not prove a visual page contains no meaningful text;
inspect it if text was expected. Known missing-package messages in earlier
caches are also grouped, without rereading their PDFs. This reporting change
does not change the cache schema, extraction identity or saved evidence.
After repairing an installation, refresh sources. If versions and model
checksums have not changed, a failed extraction can remain cached; the
normal identity-based refresh is not an explicit retry of all recognition
failures. No-text-only information is not a reason to rebuild a usable
index automatically.

### Source-owned extraction cache

The private `kilin.sources._text_cache` module owns the persisted text-cache
codec, extraction identities, reuse checks, and page diagnostics. The
retrieval coordinator requests these services and manages retrieval-vector
reuse and index publication; it does not interpret page records or load OCR
resources itself. Recognition is still performed only by source ingestion.
The GUI summary uses the `files` mapping of the accepted repository manifest
rather than the scanner's temporary `selected_files` list. Missing or stale
entries are counted separately and cannot contribute recognition statistics.
The existing cache, index settings, and source-card representation digests
remain unchanged, so this correction alone does not require OCR to rerun.

## Automatic synchronization of managed sources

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
These identities are session-local; the portable index source manifest
remains unchanged.

Manual additions, removals and changed bytes use the existing incremental
indexing and saved default role/rule policy. A rename is a removal and an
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
verified by SHA-256 before use, including bound tool chunks and legacy tool
inputs. The built-in source-display and saved-list-filtering tools may also
explicitly return historical excerpts; those are matched to the actual
recorded turn, not verified against newer bytes at the same path. They
are not granted current source provenance.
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

## Related

[Project workspaces](project_workspaces.md),
[Retrieval pipeline](retrieval_pipeline.md),
[GUI protocol](gui_protocol.md), [Security](security.md).
