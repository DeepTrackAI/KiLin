# Retrieval and index architecture

## Responsibilities and public interfaces

KíLín separates **source processing** from **retrieval**. The former yields
provenance-bearing `Chunk` records; the latter produces several rankings,
combines them and expands evidence for explicit code or document references.
The main orchestration belongs to `kilin.rag.RAGSession` and the algorithms
live under `kilin/retrievals/`.

![The question is compared with vectors, word statistics and the code graph of the same passages; the three rankings are joined by place into numbered evidence.](figures/retrieval-indexes.svg)

*Figure: The `hybrid` strategy ranks the same passages in three ways and joins the places, never the scores. The code graph takes part only when code is named.*

`kilin.retrievals.__init__` exposes the supported records and functions;
private helpers and individual extension internals should not be treated as
stable public interfaces. The three hybrid-ranking channels can operate over
the **same ordered chunks** but employ different scores and heuristics.

## Semantic channel

`EmbeddingSession` loads the configured embedding model and tokenizer, then
exposes `count_tokens()`, `embed_documents()` and `embed_query()`; token and
vector behavior is backend-specific. `build_semantic_index()` couples
retrieval chunks with document embeddings. `semantic_search()` embeds a query
and ranks candidates using the stored numerical vectors. The implementation
validates embedding shape, cardinality and finite numeric values; persistent
semantic content must match the referenced chunk order.

Embedding-query formatting is not universal. `query_formats.py` defines
`plain` and Qwen3-compatible modes, while the project's `profile.ini` stores
the configured query format. Do not conflate display text, retrieval query
text, model-specific embedding query format and the original user question.
The Qwen3 query formatter is applied by the relevant semantic-search path,
not by modifying original source files.

Indexed text is not always the displayed passage. Python, MATLAB,
JavaScript, and R code passages are embedded and lexically indexed with
file paths in front and, for Python, the first line of the module docstring
(`_retrieval_text` in `rag.py`). This helps find functions by module purpose
even when their names and bodies use different words. Evidence, citations,
and the answering model retain the original passage text.
The search-text format is recorded in index settings (`retrieval_text`);
index reuse requires compatible settings, including the applicable
`code_path_languages` marker for code-path indexing.

In project types with the `document_headers` capability enabled, eligible
document passages are indexed after a short header: the document title,
first author when known, file name, and available section and page
information (`retrievals/document_headers.py`). PDF and Word metadata
provide titles and first-author surnames when plausible. Markdown and Word
passages can supply a suitable level-one heading when no metadata title is
available; LaTeX uses
its `\title` declaration. The fallback title is the filename stem.
Section headings come from the extracted sections or recognized names
("Methods", "Data availability") and numbering ("3.1. Software architecture").
This helps find a methods paragraph for a question about its paper even
when the passage never repeats the paper's name. The header format is
recorded in the index settings (`document_headers`).

The passage with what a publisher prints around a paper, such as the date of
a download, has no header ([Paper formats](paper_formats.md)). It is short, so
with the title it would come before the text of the paper for each question
that names it.

## Lexical channel

`retrieval_lexical.py` tokenizes text into lowercase words, source-oriented
identifier components and adjacent bigrams. It builds a normalized sparse
TF-IDF representation using term counts and inverse document frequency.
`lexical_search()` ranks the passages that share a term with the question.
The others are left out, so they get no points when the rankings are combined.
The tokenizer is ASCII-oriented and does **not** perform stemming or general
multilingual linguistic analysis. A lexical score should never be compared
directly to a semantic score as though they represented the same scale.

## Code-aware channel

`code_graph/code_graph.py` represents code entities/relations and constructs
an indexed graph from source units. The Python extension uses AST-oriented
heuristics for definitions, references and imports; MATLAB uses text
patterns. JavaScript uses lexical masking and source-unit boundaries for
plain calls and inheritance. These are useful structured hints, **not
complete semantic call graphs** or code execution or static type checking.

R support recognizes `r_function`, `r_method`, and `r_class` for explicit
references, caller/callee expansion, and class-method expansion. Retrieved
`r_script` passages may lead to the top-level functions in their file.
R's `read.data`-style dotted function names are matched as complete
identifiers, not as the separate `read` or `data` functions. R graph
extraction uses lexical masks to reject calls, `library`/`require`/
`requireNamespace`/`source` statements, and inheritance declarations in
comments or quoted text while preserving literal loader arguments.
It is still a heuristic: dynamic code, nonliteral loaders, and dispatch
through `$`, `@`, or `::` are not resolved.

`retrieval_code.py` resolves likely code entities in a question and finds
related chunks. The channel runs only when the question names a file,
function, or class (`names_code` in `context_expansion.py`). For ordinary
prose, it would match common words to identifiers and introduce noise.
Graph structure and chunk provenance must agree: a stale graph can misdirect
named-function context even when semantic vectors remain readable.
Several names can be equally near to the question, such as a MATLAB function
and its file of the same name. The more specific name counts, then the first
in the alphabet, so that a question gets its passages in the same order in
every process.
The index settings record the format of the graph (`code_graph_format`) if
the project selects Python, MATLAB, notebook, JavaScript, R or HTML-as-code
files and builds graphs. An index with another format is built again; an
index without code does not depend on it. The format of JSON chunks has a
marker of its own (`json_source_units`).

Cross-language calls are explicitly declared by each language extension.
For example, MATLAB `py.pkg.module.func(...)` resolves to a Python symbol
only when the qualified name or a unique qualified suffix matches. An
unrelated function with the same final name is **not** evidence of a call.
Graph relations identify entities by their qualified name, which is
unique in the graph. A name is built from the file's path without its
extension (`pkg/utils.py` gives module `pkg.utils` and function
`pkg.utils.helper`). Files whose module names would be the same get a
qualifier after a colon: their file type when that tells them apart
(`pkg/utils.py` and `pkg/utils.js` give `pkg.utils:py.helper` and
`pkg.utils:js.helper`), otherwise their whole path (`a.b.py` and `a/b.py`
give `a.b:a.b.py` and `a.b:a/b.py`). Other names have no qualifier.
Language extensions match plain names within their declared reachability.
Prefixed calls preserve the target language's qualified identity before
the relation is emitted: even when MATLAB and Python define the same
module and function, an explicit `py.` call can reach only Python.
Multiple physical Python owners (including notebooks) remain ambiguous.
An unresolved reference keeps its spelling unless that spelling is already
a graph entity identity; then an explicit `unresolved:` label prevents a
false graph hop to that entity.
Literal HTML script and R source imports resolve the exact selected path,
not another file with the same module spelling; missing paths remain
unresolved. Remaining plain relation targets use only the caller's
plain-call languages, not languages reachable exclusively by a prefix.
Matching names against question words uses the plain name (`plain_name`),
so `pkg.utils:py` still matches "utils";
`module_names(path)` lists the three forms a file's module can take.

JavaScript entities (`js_function`, `js_method`, `js_class`) participate in
explicit-name, caller/callee, and class-method expansion. Retrieved
`js_module_context` passages can bridge to the file's top-level functions.
Graph extraction does not resolve object calls, dynamic dispatch, or
executable template interpolations; such relationships require source
inspection rather than an inferred graph edge.

HTML is interpreted differently according to the project type. A Code
project retains the markup and extracts imports from local `<script src>`
tags and leading direct calls from inline `on...` handlers. The HTML graph
hook parses actual tags, ignoring comments, JavaScript string contents and
inert templates; it does not execute scripts or analyze arbitrary handler
expressions. HTML chunks lack declaration symbols, so code search uses the
page-level entity to follow an HTML-to-JavaScript relationship. HTML read
as page text does not contribute to the code graph, even when that text
includes displayed markup examples. Other code files in the project still
do. HTML without extractable visible text is permitted and yields no chunks.

Expansion also follows retrieved documentation, module headers, and test
calls to implementing functions. Exact qualified names and uniquely resolved
suffixes are preferred. An unresolved qualified name can still suggest a
unique leaf-name alternative. Supported matches consume the documentation
bridge budget first; ambiguous leaf names are not guessed. Alternatives
remain labeled as such rather than being asserted to identify the named code.

Related functions compete for `RETRIEVAL.RELATED_PASSAGES_MAX` passages,
using the **same validated cosine scores** already computed by semantic
search. Non-unit embeddings retain the ordinary cosine contract. No extra
query embedding, vector conversion, or rescoring is performed for expansion.
RAG retains the complete eligible semantic ranking for expansion and uses
the configured channel depth for ordinary fusion. Reusing the scores does
not by itself deepen the fused semantic channel. The scores hold for one
question only.

Within the authorized membership, explicit code files and named functions are
included in full by context expansion, subject to the final evidence limits.
Every eligible direct neighbor requested by a relationship question contributes
context outside the shared passage budget, but each long related function is
still limited to `RELATED_CHUNKS_MAX` chunks (currently two). Those chunks
prioritize call sites and question terms. Zero means unlimited for either
passage cap; these settings are not a promise that every related function is
included in full. Alternatives follow supported related passages in the shared
budget.

For source-preferring intents, each channel ranks `SOURCE_SEARCH_DEPTH`
times the retrieval count. Its best source-code results retain their order,
followed by its overall best `SOURCE_SEARCH_OTHERS`, before fusion.
`SOURCE_SEARCH_RESULTS` fused results are kept, or the retrieval count when
larger. Documentation and tests count as wanted results when asked for.
Tutorials and tests can otherwise outrank the implementing code merely
because they use a question's words more often.

### Requested, related and alternative passages

Final RAG evidence prioritizes requested targets, keeps the order within each
group, and labels `context_role` as `direct`, `related`, or `alternative`.
Direct targets win over other labels. The prompt instructs the model to
attribute alternatives to their actual paths and symbols, not to equate
differently qualified names without evidence. The optional label is persisted
with evidence and included in traces; an absent label means unclassified
(`None`). When evidence is reused from an earlier turn, its direct-target label
becomes related; an alternative warning is retained. Source text is unchanged.

## Hybrid combination: ranks rather than scores

`retrieval_hybrid.hybrid_search()` takes ordered semantic, lexical and code
channel results. It performs **reciprocal-rank fusion (RRF)**: for each
channel, a chunk's contribution is `1 / (rank_constant + rank)` using a
one-based rank. Each channel has equal weight and raw channel scores are
discarded; repeated chunk identifiers inside one channel contribute only
once. The combined results are sorted by descending fused score, then
stable chunk identifier for ties. `RETRIEVAL.RRF_RANK_CONSTANT` is the
packaged default smoothing constant. Per-query retrieval count limits the
ranked output; explicit context expansion may yield more evidence.

To choose documents, or the parts of one document, the complete rankings are
combined, not only their best results. A passage without a word of the question
is not in the lexical ranking. It then gets the middle one of the positions
that this ranking leaves, as do all others like it, so that the other channels
decide their order. The same holds for documents. If such passages got nothing,
every passage with the word "this" could come before them.

This has two implications for developers: (1) changing the relative channel
scales does not directly influence fusion, but changing **order** does;
(2) an optimization must preserve the content and ordering of evidence,
not just the number of embeddings or the final answer string.

## Which documents a question means

Retrieval resolves an explicit source scope before ranking. A `project` scope
considers eligible project-wide members; a `preferred` scope prioritizes
explicit operands while permitting other eligible candidates; a `restricted`
scope admits only the authorized members. The shared documentary resolver
distinguishes these scopes from negative decisions (ambiguous, unresolved or
unavailable documents) and output-only operations. Explicit operands restrict
the scope unless the request also needs other documents. A missing document
that a request asks to read never authorizes a broader search. Resolution
identifies paths using metadata before opening a bound view; current selection,
policy and the operation snapshot still determine authorization. Semantic,
lexical, card and graph ranking and subsequent context expansion must stay
within that membership. Related helpers, tests, documentation and alternatives
can contribute only when admitted by the resolved view. The complete eligible
semantic ranking can be reused without another embedding call. See
[Source views and operation snapshots](#source-views-and-operation-snapshots)
for the membership and validation contracts.

### All documents, or a number of them

Explicit requests for all sources ("all five papers", "each study",
"across the articles") are recognized independently of source ranking
by `retrievals/source_coverage.py`. Such requests activate exhaustive
coverage for source-first answers. The quantifier must apply to the
document noun, allowing common modifiers ("each relevant peer-reviewed
paper", "all the works"). Quantified entities ("all functions in the
sources", "each study participant") do not request exhaustive document
coverage. "Two papers" or "across the five papers" specifies a bounded
document count unless there is also a document quantifier. Non-document
uses such as "two sources of error" do not count as documentary subsets.
Filename tokens and backticked literals are not natural-language cues.

For "all of them" or "each of them", a preceding explicit question
target takes precedence over incidental mentions: "which functions read
documents, and what each of them does" concerns functions, not documents.
With no recognized antecedent, ordinary documentary follow-ups retain
the implicit-document behavior; intents with `prefer_source_code = true`
do not assume that an unresolved pronoun refers to documents. Explicit
document requests remain valid for those intents. This is a conservative
English wording heuristic, not general grammatical or cross-turn
coreference resolution. It does not introduce another model call.

The exhaustive-request decision is shared by scope widening, exhaustive
coverage and ungrouped answer formatting. Numeric subsets still request
per-document treatment without switching to exhaustive mode. For such
documentary requests, an ungrouped answer with multiple represented sources
receives an instruction to cite numbered evidence under each source heading.
Headings are not citations. A paper named in a question is searched, not
appended in full: code-oriented full-file expansion applies only to code files.

### Names of files and authors

A file is named in a question (`named_paths` in
`retrievals/document_reading.py`) by its path, its file name, a stem that looks
like a file name (with a digit, `_`, `-` or `.`, as in `smith2020`), a stem in
backticks, or an author-year citation. A plain-word stem counts only when
followed by a noun for that kind of file: a document noun for documents ("the
hinton paper", "the architecture document"), "notebook" for notebooks, "module"
or "script" for other files ("the chat module"). "File" is not enough: "the
configuration file" in a question, or in text pasted into it, does not name
`configuration.md`, and "the config file" does not name `config.py`.

A word that begins a file name names this file only if the question uses it as
the name of an author (`_names_author`). Ordinary words begin file names too:
"How does memory decay?" is not about `memory_2019.pdf` alone. Only documents
are named in this way, never code files or notebooks. The word counts if it
includes digits ("lee25"), starts with a capital letter in a possessive
("Smith's", "SMITH's", "McDonald's"), or precedes a document noun ("smith
paper", "smith's review"). If the file name has a number, as for a year, the
word also counts if it has a capital letter inside a sentence ("What does Smith
say?") without being a label ("Figure 3") or an abbreviation ("DNA"), or if it
is one of the authors on the source card. In small letters, such an author
counts only in a question without any capital letter: "Are the young mice
faster?" does not name `young2018.pdf`. Some words are never authors: nouns for
documents ("What does the paper report?", `paper_a.pdf`) and words that point
to one ("the paper", "our paper", `our_model.pdf`). Behind "a" or "an", a noun
marks no file: "Write a review article." does not name `review.docx`, but "the
review article" does. Author candidates must be complete tokens, not parts of
numeric, underscore-separated, hyphenated, dotted or path-qualified identifiers
("model" in `download_model`, `model2024_loader`, `model2024-analysis.pdf` or
`package.model`).

Explicit names are matched case-insensitively at filename and path boundaries
(with Unicode normalization for matching). Longer overlapping mentions take
precedence: `paper.pdf.pdf` does not also name `paper.pdf`, and
`papers/report.pdf` does not also name the root-level `report.pdf`.
Independently mentioned files are retained even if one is given by its
complete path and another by its basename. A complete repository-relative
path wins over a basename at the same mention; a bare basename without
an exact root-level path can still identify several candidates in different
directories. Named inactive sources remain known to ordinary scope
resolution: explicitly requesting one is not equivalent to searching the
remaining project. Stem and author inference run only when no explicit
name matches; fragments of longer filename-like identifiers are not
treated as independent names.

Ordinary RAG intents with `prefer_source_code = true` disable author-prefix
inference throughout source-scope resolution, including earlier-turn questions
and fallback search. A name in a question about code ("How does Model load
it?") then does not select the documentation in `model2026_management.md`.
Explicit paths, filenames, marked stems, source-card descriptions and earlier
evidence remain available; the accepted source view still determines which
files are eligible. Other intents and document-oriented tools retain the
default author-matching behavior. Explicit names affect final scope resolution,
so weak matches could incorrectly narrow or prioritize the search.

### Follow-up questions

Which document a follow-up means (`resolve_documents` in
`kilin/_document_resolution.py`) is decided by its wording when that is clear.
Words for one document ("What are its limitations?", "Who is it by?", "that
study") mean the one that the earlier turns were about:

| The earlier turns | Searched |
| --- | --- |
| Named, described or chose one document | This document |
| Named several, as in "Compare A with B" | Nothing: the answer asks for the name |
| Named none, so the whole project was searched | The project, first the documents that the last answer cites. A single one [can be enough](#the-document-of-the-last-answer) |
| Asked for a document that was not found | Nothing: the answer asks for the name |
| There are none | Nothing: the answer asks for the name |

Small talk ("Thank you!") and an answer that was cut off do not count as earlier
turns. Behind an answer that is not based on documents, such as one on how to
use KíLín, the last one that is counts too. If there is none, the whole project
is searched.

**In a project with a single document,** "it" is this document, also in the first
question of a chat, unless an earlier turn named another file or asked for one
that is not there. A file that belongs to a document, such as a bibliography or
a linked supplement, does not count as one of its own; see
[Source organization](source_manifest.md). A question that names nothing is
searched in the whole project then, without asking the router model.

A pronoun that stands for nothing ("How long does it take to train the
network?") or for something in the question itself ("the calibration procedure
and its limits", "How does yeast keep its shape?") also keeps a document that
was named before. Without one it is no reason to ask: the project is searched.
So is "What does it cost?", which is about a thing. The words that can stand
between an "it" that is a document and the end of the question, as in "What does
it conclude?", are a short list, `_BEHIND_IT` in the
[language file](languages.md).

**A study that the question names itself** ("the study by Brink", "Brink's
article", "the survey of 2022", "Brink and Vroom (2020)") is not the document of
an earlier turn, even if a question has named that one. Such a document can
mention Brink in a sentence, and then it only seems to have the answer. So KíLín
reads "another study" there and searches the whole project. There are two
exceptions:

- The author or the year stands on the [card](#scientific-paper-cards) of the
  document that the last answer was about. Then the question is about this one.
- A file fits the name, such as `brink2020.pdf`. Then the question
  [names this file](#names-of-files-and-authors).

A name alone does not count, because it can be one of the authors of the last
document: "What does Brink recommend?". The wordings are in `STUDY_OF` in the
[language file](languages.md). In a question about code, a name is no author.

**A study that is named by its subject** ("the study on pine", "the one about
kites", "the review of bridges", "the pine study") is often the one of the last
answer, so KíLín first looks at what the documents are about. It reads "another
study" there only if another document is clearly more about the subject:

- A word of the subject stands in its title, that is, in the name of its file or
  in its first 400 characters.
- These words stand in at least every tenth of its passages, and in twice as many
  as in the document of the last answer, in relation to the length.

If no document is called so, "the study on pine" is another one if the last
document never has the word. All other questions are about the last document: "the
full paper", "the text about the methods", "the work on it". The wordings are in
`STUDY_ON` in the [language file](languages.md).

**Words for several** ("Do they agree?", "Which of them is newer?", "these
articles", "both") can mean documents that the earlier turns compared, those
that the last answer cites, or other things in it, such as its results. So the
project is searched, these documents first. If the last answer cites only one,
or not as many as the question says ("the two papers"), all documents count
alike. Words such as "they" often mean something in the question itself: "Do
cells lose their nucleus?" keeps no documents. `SEVERAL_BACK` in the
[language file](languages.md) tells the two apart by what stands in front.

Other words for many documents ("the other papers", "all") or for the project
itself ("the project evidence", "summarize this collection") search the whole
project. After a preposition ("one paper in this collection"), project
wording only locates something else and does not widen the request. The router
model judges only the remaining requests: SAME keeps the earlier document, ALL
or DIFFERENT (another document that the question does not name) searches the
whole project, and an unclear or failed reply asks the user to name the
document.

Tools that need exactly one document (`choose_document`: paper overviews,
templated reports, full reading, reference and writing checks) ask the
user when the request resolves to the whole project. The choice list holds
at most four eligible files, the likeliest first, each with why it is
offered: the files of the earlier turns ("used in turn 2"), the file whose
passages rank highest for the question, preferring the tool's file types
("best match for the question"), the other files among those passages
("matches the question"), then other files, preferred types first ("in this
project"). The ranking uses the operation's scoped source view and only
orders the list; it never chooses. Where nobody can be asked, or the user
cancels, the answer names the best matches and asks for a file.

### The document of the last answer

If the last answer cites one document, and nobody has named it, then it is
likely that "it" means this document, but not certain. After "Which string stays
in tune longest?", the question "What are its limitations?" is about the study
that was cited, and "Who makes it?" can have its answer in another file. So a
model is asked one question first: do the best passages of this document answer
the question?

| The model says | Searched | Below the answer |
| --- | --- | --- |
| Yes | This document alone, with the files that belong to it | If the answer begins with what is not stated: that only `strings.md` was searched, and that "in all files" behind the question searches the others too |
| No | The project, this document first | "`strings.md`, the file discussed in turn 1, does not seem to say this, so all files were searched." Nothing if the answer cites this document all the same |
| Neither of them, or the call fails | The project, this document first | Nothing |

- **Who asks:** ordinary answers from a search, and `find_fact`. Not a question
  about source code, because other files call a function and test it. Tools that
  list or count something read all files, this document first.
- **Which model is asked:** the
  [larger one](model_management.md#router-and-loaded-session-reuse) of the
  answering model and the router model. The smallest models say yes too easily,
  and then the answer is not found if it stands in another file.
- **When:** the question points back to the document, or to it and to others that
  the question names ("Compare it with A"). Not if it needs more than these
  ("Which papers support it?", "Who cites it?"), not if it
  [names another study](#follow-up-questions), not after **Try another way**,
  and not with `use_router=False`.
- **Without "it":** nothing in "Who paid for the study?" or "Vem betalade
  arbetet?" points back, and only the router relates them to the last answer.
  The document of this turn is tried in the same way, and nothing else of the
  turn is used. The router often relates questions that stand alone, such as
  "How much flour does a loaf need?". So if the document is not enough, all
  files count alike, as without the question to the model, and the line comes
  only if the words speak of the document: "the study", "the authors", "How many
  took part in it?", "And the costs?" (`GOES_ON` in the
  [language file](languages.md)). A question for several documents ("Which files
  ...?") means all of them. "Yes, please." asks nothing, and what it agrees to
  can stand in every file, so the model is not asked about it.
- **What the model gets:** the passages of the document that are ranked best for
  the question, as many as fit into `RAG.MAX_EVIDENCE_CHECK_CHARACTERS`. It
  replies with one word and does not think.
- **What is saved:** the decision for the question itself, and in `alone` the
  document and what the model said. So after "Who paid for the study?", a later
  "it" means this study again, also if another document had the answer.

### Documents named by their kind

"Does the letter agree with smith2020.pdf?" names one document by its file and
another by what it is. A search needs both. `with_documents_by_kind()` in
`kilin/_document_resolution.py` takes in the second one, behind the decision
that names, authors and earlier turns have given. It asks no model: when KíLín
makes [cards](#scientific-paper-cards) for the papers of a project, the model
says of every other file in one sentence what it is, and the noun in it counts.

| The question | Searched |
| --- | --- |
| "Does the letter agree with A?" | A and the letter |
| "Do the reports confirm A?" | A and all reports |
| "Does the letter agree with A?", with two letters | The project, first A |
| "Compare the two studies", with two papers | These two |
| "Compare the two studies", with three papers | The project |
| "Do both studies follow the course plan?", with no such file | The project, first the two studies |
| "What does the letter say?" | The project |
| "What does the letter in A say?", "Does A mention the letter?" | A |

- **A file name counts too,** if the question has all of its words: "the loan
  agreement" is `loan_agreement.pdf`. A single word counts only if the sentence
  has it as well, because "the calibration" is mostly no document, although a
  file is called `calibration.md`.
- **Project types without cards** have no such sentences. There, only the names
  of the files count.
- **Only a search** takes in these documents, in ordinary answers and in tools
  that search as they do. Not a question about code, not a tool that reads
  whole documents, and no file that the kind of request may not read because of
  its role.

The words stand in the [language file](languages.md): `BY_KIND` and `CALLED` in
`document_names.py`, `PART` and `SAYS` in `document_use.py`.

### Described documents

A document can also be described instead of named ("the 2017 paper", "the BRAPH
2 paper", "the Smith paper", "the earlier BRAPH framework").
`retrievals/source_descriptions.py` matches such a description against the
source cards: a year against the card's year (or, when the card has none, the
year an author-year file name starts with), and every other word against the
card's title, its authors and the name at the beginning of the file name. Among
several papers with an author of that name, those with it as the first author
count. "Earlier" or "original" (and "later" or "newer") pick the oldest (or
newest) of the papers that fit. Numbered title names such as "BRAPH 2" and
"BRAPH2" are treated as exact version aliases, not as general fuzzy matches. A
description resolves only when exactly one paper fits; a paper with no known
year fits any year, so it keeps a year description ambiguous. "This" or "that"
before an article, preposition or verb ("identify this as a synthetic study")
is a pronoun, not the start of a description.

A description that names a paper which is not there ("the Miller paper", "the
2011 study") stops the request and asks the user to name the document. So does
the name of an unknown file, if the request asks to read it: "Summarize
report.pdf", "What does report.pdf say?". In "Which function writes
report.pdf?", "Write a CONTRIBUTING.md" and "FileNotFoundError: data.txt", the
file is only a topic, as is one in a statement or in a text to work on
("Improve this sentence: ..."). Other words that fit no title stop nothing,
because they often name a part of a document or its content: "the ablation
study", "the full paper", "the abstract of the paper". A name is a word with a
capital letter, or one with its year ("the lee25 paper"). Software with several
papers about it ("the BRAPH software") is a topic, not one of them. Two
exceptions apply to what stops a request. In a request for the whole project
that is not a comparison ("summarize this collection; distinguish the three
studies, the KíLín article and its supplement"), descriptions name parts of
that whole: matched or not, they neither narrow nor stop it. A file the
question itself presents as absent or hypothetical ("a missing BibTeX file
(si_additions.bib)", "a hypothetical extra.bib") is a topic, not a document to
read; "Read the missing file notes.pdf" still names one.

### Named documents and the rest of the project

Named and described targets are combined, and a resolved scope is restricted
to them, unless the answer is in other documents. The words for this are in
`kilin/languages/en/document_use.py`.

| Request | Searched |
| --- | --- |
| "What does A say about our results?", "Which papers are cited in A?", "Read A and list the functions" | A |
| "Do our results agree with A?", "Which papers support A?", "Find a source for the first sentence of A", "What does A report, and what did the original experiment show?" | The project, A first |
| A is only a model for the form: "Write a test for the reader in the style of A", "Draft a report with the same headings as A" | The project, A first |
| "Rewrite B in the style of A" | A and B |
| "Which papers cite A?", "Where is A used?", "Write a README.md" | The project, A first if it is there |
| "Summarize all papers except A", "Do not cite A" | The project; the question tells the model to leave A out |

"A first" is the scope *preferred*: the named documents come first, and the
others are searched too.

**A request is read step by step**, such as "Read A" and "list the functions".
"The functions", "the sources" and "which papers" ask for others only in the
step that names A. Behind "Read A", they are its own. "Other papers", "the
project" and "who disagrees" ask for others in every step. "It" is the document
that was named before, in this request or in an earlier turn: "Read A. Which
papers support it?"

### Comparisons

A comparison retains all reliably identified sources, including the earlier
turn's document when the question says "it", or its documents when it says
"both papers". What else they are compared with can be anywhere in the project.

| Comparison | Searched |
| --- | --- |
| "Compare A with B", "Read A and compare it with B" | A and B |
| "Compare the two methods in A", "Compare the abstract of A with the conclusion" | A |
| The same with an instruction: "... and list the methods", "... with regard to cost" | A and B |
| "Compare A with our results", "Compare our results with A", "How does A change the comparison across all studies?" | The project, A first |
| "Compare Raman scattering with fluorescence" | The project |
| "Compare A with another paper", "Compare these studies with A" in a new chat | Nothing: the answer asks for the name |

So **a comparison is refused only if it refers to a document that is neither
named nor known from an earlier turn.** Tools that search, such as `find_fact`,
follow the same rules; see
[Which files a search reads](tool_packages.md#which-files-a-search-reads). A
tool that reads whole documents takes the named ones alone, also if the project
would be searched with them first, unless the question names the rest of the
project ("all other papers"). For "Which papers cite A?" it takes the project.
No scope resolution guarantees that every requested source fits the evidence
budget.

An explicit follow-up to a previous comparison or contrast (for example,
"summarize that comparison" or "our first comparison") can inherit its exact
saved operands as a set. A demonstrative plural ("both papers", "those
documents", "the two papers", "which of the two") can also refer to an
established set when conversational antecedents are supplied. "The two papers"
is such a set only if the earlier turn is about two. Without a set, generic
plurals retain project-wide behavior. This uses the nearest linked successful
restricted resolution, not the files that happened to supply passages; for a
comparison, linked turns that asked for one come first, and "first" takes the
earliest of them. Explicitly added files ("revisit our first comparison using
study_c.txt too") join an inherited set of several documents; a single earlier
document is not taken for a comparison's set, and the request asks instead.
Every member must still be selected and eligible under the current source
policy. An unresolved historical comparison, including multiple evidence paths
with no successful resolution record, is not permission to search the whole
project. Singular references ("that paper") still require a unique operand, and
explicit new filenames and project-wide requests retain precedence.
Single-document reading still requires one document. Set inheritance does not
introduce a model call or change retrieval or evidence budgets.

## Four-channel source-first retrieval and evidence budgets

`retrievals/strategies/retrieval_sources.py` ranks sources independently
from complete semantic, lexical, applicable code-graph and source-card
rankings. Each available channel contributes one reciprocal-rank score per
source; repeated chunks or card kinds do not inflate a source's rank.
An opt-in grouped view substitutes logical anchors for physical sources;
see [logical-group retrieval](#logical-group-retrieval).
A card-ranked source need not have any globally top-ranked passage to
be selected. All answer evidence still comes from the original chunks,
not from generated card statements.

![Four rankings give points to documents; the documents that the question is about are chosen first, then their passages within two hard limits, and the result is numbered evidence with a report of the documents it covers.](figures/source-first-retrieval.svg)

*Figure: `source_first` chooses documents first and passages second. Source cards help to choose documents and are never evidence.*

Independent source discovery excludes `.bib` and `.bbl` before assigning
channel positions or selecting source and passage quotas. Source-first
lookup can include their original indexed passages when the question or
explicit scope identifies a bibliography. Their scientific-paper cards
remain ineligible. Paper-oriented coverage counts eligible document
candidates, not all selected physical files. This distinction does not
certify that every remaining PDF or other file is a paper.

Fusion gives every source a position in every channel, so in a small
project every source is ranked, however unrelated, and a position says
nothing about how relevant a source is. Before sources are chosen,
`relevant_sources` therefore keeps only those the question is about: a
source the question names, a source with a passage among the first
*count* passages of the fused passage ranking (*count* is the intent's
evidence count), and the source whose card ranks first. A comparison
keeps at least two sources, and a question naming a number of sources
("review the five articles", `requested_source_count`) at least that many
(the next ranked ones when fewer qualify).
Explicit operands are retained by the relevance filter. Exhaustive
coverage bypasses the filter. In grouped mode, relevance depth counts
distinct logical anchors reached through their evidence members rather
than physical passage positions. Minimum representation targets apply
only when sufficient ranked candidates exist and remain subject to the
final evidence limits. The trace event `retrieval.sources.ranked` lists
the sources filtered out as `unrelated`.

`retrievals/evidence_budget.py` adds validated per-intent **hard evidence
limits** for source-first retrieval. Each selected source receives one
original passage where it fits. The strategy then approaches the optional
per-source target and fills remaining capacity from relevant original
passages. A configured source quota is a target, not permission to exceed
any hard passage or estimated-token limit. The budgeter preserves entire
chunks and their line ranges; it skips oversized chunks rather than
silently shortening evidence. Each token estimate includes the actual
citation header, source-relative path and provenance label, and follows
`document_reading.estimate_tokens` (one token per four characters, rounded
up). This **is not** exact tokenizer or total conversation accounting.

A source is represented if at least one original passage reaches the
answer, not if its entire content was read. A compound PDF may contain
many people, applications, or experiments. Even if every requested file
is represented, not all of those records need be present. The coverage
diagnostics include the initial passage-selection cap as well as final
allocation limits; the former can exclude passages before final token
budgeting. When `report_generation` hits a passage or token limit, the
answering prompt and returned answer state that content coverage is
limited and that the report is not an exhaustive inventory. This does
not change retrieval quotas or supply missing content. For a complete
inventory, a separately planned full-document reading workflow with
explicit item-level coverage is needed.

### Per-intent source-first configuration

Add these fields to an ordinary model-answering intent's `retrieval` object
in `kilin/project_types/<type>.json`. Each field is validated during
project-type loading. The intent is selected by routing, or by the default
intent when routing is disabled. Configured budgets are not overridden by
the project's ordinary `retrieval_count` (which remains relevant to other
strategies).

| Setting | Allowed values | Behavior |
| --- | --- | --- |
| `strategy` | `"source_first"` | Source-level four-channel RRF followed by original evidence. |
| `grouped` | Boolean | Opt into logical-group source-first retrieval; default false. |
| `max_sources` | Integer 1–50 | Upper bound on selected logical anchors in grouped mode, otherwise represented sources; default 3. |
| `passages_per_source` | Integer 1–10 | Target per selected group or physical source; default 1. |
| `max_passages` | Integer 1–200 | Final hard number of original evidence passages; default 8. |
| `evidence_tokens` | Integer 1000–200000 | Final hard estimate of evidence tokens, including source headers; default 5000. |
| `coverage` | `"bounded"` or `"exhaustive"` | Coverage policy; default `"bounded"`. |
| `include_related_evidence` | Boolean | Earlier cited passages compete for the **same** limits. |

For example, the following retrieval object illustrates a source-first
comparison intent using the bundled Literature settings:

```json
{
  "related_evidence": [
    "supplement_to",
    "attached_to"
  ],
  "related_lookup": [
    "bibliography_for"
  ],
  "mode": "search",
  "strategy": "source_first",
  "max_sources": 12,
  "passages_per_source": 3,
  "max_passages": 32,
  "evidence_tokens": 16000,
  "coverage": "bounded",
  "include_related_evidence": true
}
```

Consult the registered project-type definition for its per-intent defaults
(for Literature, [`literature.json`](../kilin/project_types/literature.json)).
These settings are not universal limits on project size, the number of
indexed sources, or standalone tools.

### Coverage meaning and failure behavior

`bounded` selects the most relevant source set within configured limits.
It **does not** claim every source was checked. `exhaustive` attempts to
represent every requested source with at least one original passage.
Questions explicitly asking about *all*, *each*, or *every* source request
exhaustive mode for that turn, regardless of the configured bounded default.
A restriction to several resolved documentary operands admits only their
authorized members.

If not every requested source can be represented in exhaustive mode, KíLín
appends a deterministic **Coverage incomplete** notice to the answer, without
another model call. It identifies how many requested sources had at least one
passage and notes unindexed sources separately. In grouped mode, it says
instead how many of the documents were read, and whether linked files are
missing. For a bounded question explicitly asking about a number of papers (for
example, five), a shortfall between that number and the distinct files in the
**final** answer evidence also produces a notice. It does not turn a bounded
request into an exhaustive search, invent the identities of missing papers, or
raise the configured hard limits.

The saved turn parameters contain a `coverage` record (requested/represented
counts, missing paths, limit reasons, estimated evidence tokens and
`complete`), and the trace receives `retrieval.coverage`. For an explicit
numeric count, the record additionally contains `specified_source_count`
and `specified_count_met`; these fields refer to the number asked for,
not the number of individually identified files. `complete` describes the
explicitly selected source set. All coverage
reports express **source representation in the supplied context, not an
exhaustive reading of each document**. No additional model calls or
background batches are started. Where source basenames collide, the answer
prompt uses their distinct source-relative paths.

The final limiter runs after context expansion **and** related-turn evidence
have been considered. Expansion and follow-ups cannot bypass the passage,
source or estimated evidence-token caps. Citation numbers are rebuilt from
the retained passages. Large contexts can still exceed the full model's
available context because chat history, system instructions and the question
are outside these *evidence* limits.

Tools selected by `tool` replace this ordinary retrieval path. A tool
continues to own its own validated `part_tokens`, batch and model-call
limits, configured in that tool's `defaults.json`, the project-type
intent's `tool` object, or saved `[tool.<name>]` overrides (where exposed).
Tools can use `EvidenceLimits` and `allocate_evidence` for equivalent
evidence budgeting, but do not inherit ordinary intent limits implicitly.
Registered tools can use `ToolContext.retrieve()` without changing
`ToolContext.rank()`.

The supported answering retrieval strategies are `hybrid` and
`source_first`. Literature project defaults use `source_first`.

## Source cards

A source card is a short description of one document, written by a model from
chosen passages of it. Cards help to find documents and are **never
evidence**: answers cite the original chunks. Literature projects write cards
of scientific papers by default.

### Generic source-card contracts

The `retrievals/source_cards/` package defines the records. A
`SourceDescriptor` describes a selected file by its relative path, known
title, suffix and existing chunk identifiers, including files without
extractable text. A file extension **does not classify its content**: a PDF
is not necessarily a scientific paper, and a chunkless image need not have
a card.

A `SourceCard` contains the source path, registered card-kind ID, schema and
validation versions, source SHA-256, optional model/generation fingerprints,
kind-specific metadata and substantive `CardStatement` records. Statements
refer to original chunk identifiers rather than PDF-only page coordinates.
Generic validation checks source ownership, nonempty fields, duplicate
references and that citations resolve to chunks permitted for card creation.
A kind-specific validator remains responsible for content rules; citations
establish traceability, **not proof of semantic support**.

`SourceCardResult` separately represents `valid`, `not_applicable` and
`failed` outcomes. The `SourceCardRegistry` stores trusted Python kind
implementations and rejects unknown/duplicate IDs or obsolete versions.
A kind's deterministic `precheck` may rule out clearly ineligible sources;
positive results are only candidates, with full eligibility deferred to the
kind's generation/verification logic. Project JSON never imports kind code.

### Scientific-paper cards

`source_cards/kinds/scientific_paper.py` implements the trusted kind
`scientific_paper` (schema version 1, validation version 1). Its substantive
summary fields are `abstract`, `aim`, `methods`, `data`, `findings`, and
`limitations`. Bibliographic metadata records `title`, `authors`, `year`,
`venue`, and `identifiers` when available. Each nonempty substantive statement
must cite original chunk IDs.

The kind covers research articles, preprints, reviews, conference papers,
methods papers and scientific-software papers. File extensions alone do not
establish eligibility. A deterministic precheck rejects bibliography containers
(`.bib` and `.bbl`) and sources with no extracted chunks or usable text.
Bibliography containers are excluded before card-generation planning; cards for
them are not reused or ranked. For the remaining candidates, **one**
dedicated-model call jointly decides applicability and produces the card. An
explicit non-paper verdict yields `not_applicable`; malformed, ambiguous,
truncated or unsupported responses yield `failed`, not a speculative card. No
separate eligibility or provenance model call is made. Non-paper sources remain
available through ordinary retrieval. The model's reason, one sentence, tells
what such a source is:
[Documents named by their kind](#documents-named-by-their-kind).

Passage selection takes the first three chunks in reading order and up to two
lexical matches per methods/data/findings/limitations query. The entire system
and user prompt, including labels, source metadata and excerpt text, is bounded
by the configured estimated input-token limit. The first excerpt can be clipped
while retaining its chunk identifier. Passages are encoded as quoted untrusted
data; instructions embedded inside them have no authority. Field citations use
numbered prompt excerpts and are converted to existing chunk IDs. Invalid
citation groups cause their field to be omitted; at least one supported
substantive field is required. Presence of a chunk reference does **not** prove
that the statement is semantically entailed by that chunk.

For the search, the kind makes three texts of a card: abstract and aim,
methods and data, findings and limitations.

### Model that writes the cards

`SourceCardGenerator` in `source_cards/generation.py` runs the model of the
`[source_card_generation]` settings (see
[Model management](model_management.md)), independent of the models for
answers and routing. The packaged default is Qwen3-8B. The model is loaded for
the first card that is needed and released after the last one, before the
answering model is loaded when a project opens. If all cards are current, it
is not loaded. A search never writes a card. The generator accepts only
complete replies; the kind writes the prompt and keeps it within the
configured input limit.

### Automatic source-card indexing

On opening a project and on `refresh_sources()`, `RAGSession` first indexes
the passages, words and code. Then it calls `reconcile_source_cards()` in
`retrievals/source_cards/indexing.py`, which writes the cards that are missing
or out of date and embeds the search texts without current vectors, with the
embedding model that is already loaded. A failed card, or a document that is
not a paper, does not disturb the search in passages.

`source_cards/index.py` keeps the outcomes by path and kind, and the vectors
apart from them. Its `plan_source_card_updates()` names the missing and
outdated cards without a model. `source_cards/persistence.py` saves both in
`indexes/`:

| File | Content | What makes an entry new |
| --- | --- | --- |
| `source_cards.json` | For each source the card, or why there is none; hash of the source, versions, model and settings. | The file or its extracted text changed, or the schema or validation version of the kind; a saved card does not pass its validation. A failed attempt is repeated with another model or other settings. A valid card outlives a change of the model. |
| `source_card_vectors.json` | Vectors of the search texts of each valid card, and the identity of the embedding model. | The card, its search texts or the embedding model changed. |

Each file has a format name and a SHA-256 checksum of its content, and is
replaced in one step. The two together are not one transaction: cards are saved
first, and after an interruption the reader drops the groups of vectors that no
longer fit and keeps the others. A missing file counts as empty. A damaged
file, or one of another format, raises `ValueError`; the coordinator notes it
in the trace and builds the entries again. Programs that write at the same time
need a coordination of their own.

`search_source_cards()` compares the vector of a question with these vectors.
It embeds nothing, starts no model and adds no card text to the evidence.
`source_first` uses it as its fourth channel.

Project-type `capabilities.source_cards` defines default `enabled`, `kind`
and `automatic` values. Project-level overrides are saved in
`[source_cards]` of `profile.ini`, independently of generation-model
settings. Source-specific overrides use case-sensitive, source-relative
paths in `source_card_sources.json`. The master `enabled` switch disables
the card channel, even when a source override requests a card. Individual
sources can opt out or select another registered kind; the selected kind
must still pass content eligibility. With `automatic = false`, valid cached
cards can be searched, but missing and outdated cards are not generated.
See [Configuration](configuration.md#source-card-indexing-policy).

### Regeneration and memory-safe refresh

`RAGSession.refresh_source_cards()` reconciles only the derived card and
embedding caches. `RAGSession.regenerate_source_cards()` explicitly forces
new card-generation attempts but leaves extracted chunks and semantic,
lexical and graph indexes unchanged. Both honor the saved project-wide card
policy and per-source overrides. Model parameters and source eligibility are
validated by the core, independently of the GUI.

During initial project opening, card generation precedes interactive model
loading. On refresh, the core checks for pending generation before releasing
interactive resources. If new cards are needed, it saves the answering
history, generation settings, and token totals; releases the answering
and any separately loaded router model; generates cards with the dedicated
model; then restores the answering session. A warm refresh requiring no
cards does not reload interactive models. Failure to restore the answering
model closes the session explicitly, requiring the project to be reopened.

## Named-document retrieval and full-document reading

There are several distinct retrieval modes determined by the selected
`ProjectType.Intent`:

| Mode | Meaning |
| --- | --- |
| `search` | Search the indexed corpus with the configured strategy and count. |
| `document` | Identify and read a named or contextually selected whole document, fitted to a token budget. |
| `reuse` | Reuse evidence from related earlier turns without a new general search. |
| `none` | Generate or otherwise handle a request without retrieval. |

With `reuse` and `none`, a file that the message asks for
[is read all the same](answering_pipeline.md#a-file-that-the-message-asks-for).

See the canonical values in `project_type.py`. The `document` path uses
`retrievals/document_reading.py`: `named_paths()`, `dominant_path()`,
`read_document()` and `DocumentSelection` distinguish explicit names from
search-ranked document selection, then fit content into a budget. Tools also
use shared document resolution under `tools/_shared/choose_document.py`.
A document-scoped request may require ranking enough material **inside that
document**, even if global top-k omitted its relevant passages; therefore
simply deleting an additional ranking query can be a correctness regression.

`retrievals/context_expansion.py` separately expands evidence near named source
references using `ContextExpansionPlan` and the graph. This expansion is not
the same as model-based intent routing in `answering.py`; the latter decides
which **operation** to perform, not which chunk matches a function name.

## Index persistence and identity

```text
indexes/
    source_text.json          text of every file, as it was read
    retrieval.json            passages, vectors, word statistics, code graph
    settings.json             what the index was built with
    index_source_state.json   size and SHA-256 of every indexed file
    source_cards.json         card of each document, or why it has none
    source_card_vectors.json  vectors of the cards
    conversation_memory.json  messages of the saved chats
    suggestion_words.json     words for suggested questions

What changed           Text      Passages, vectors  Cards          Card vectors
---------------------  --------  -----------------  -------------  ------------
one file               its       its                its            its
recognition of scans   all PDFs  all PDFs           changed PDFs   new cards
sizes of the passages  -         all                changed files  new cards
embedding model        -         all                changed files  all
model for the cards    -         -                  failed ones    new cards
roles and links        -         -                  -              -
```

The table says what is made again, a dash means nothing. "Changed files" are
those whose passages are no longer the same. Word statistics and the code graph
are built for the whole project whenever a passage changes. Other settings of
the index, such as the file types, count like the sizes of the passages, and so
does a new format after an update of KíLín.
[Conversation memory](conversation_memory.md) describes its own file.

`PersistentIndexes` stores aligned semantic and lexical data plus a
`CodeGraph`, source fingerprint and embedding-model identity. The persisted
JSON includes chunks, vectors, lexical statistics, code relations and a
payload SHA-256 checksum. `save_indexes()` uses atomic single-file
replacement. `load_indexes()` validates the serialized structure, vector
cardinality/finite values, lexical vocabulary consistency, identifier
uniqueness, content fingerprint and full payload checksum.

Two checks address different failure modes:

- **Source fingerprint / `indexes_are_current()`:** does this bundle represent
  the current ordered chunks and code graph?
- **Payload checksum / identity:** were the serialized vectors, statistics
  and model reference preserved as expected? A matching checksum is an
  integrity check, **not an authenticity or tamper-proof security scheme**.

Backend/library versions are not all encoded in the index identity. A source
snapshot alone does not guarantee semantic compatibility after changing
models or indexing parameters. Index reuse requires compatible formats and
model-snapshot identity.

The RAG coordinator stores the selected physical-file repository manifest
in `indexes/index_source_state.json`. Its hash and size records describe
derived index state, separate from managed imports (`sources.json`) and
the [project-root semantic manifest](source_manifest.md). Missing or
incompatible index metadata prevents cache reuse. Rebuilding derived
indexes does not modify original sources or user artifacts.

The extracted text of every file is kept beside the indexes; see
[Cache of the extracted text](source_pipeline.md#cache-of-the-extracted-text).
The record of a recognized PDF page travels with its chunk through the saved
index and into saved evidence, and is part of the chunk's identity, but never
of its text. The preview of an earlier citation shows the saved evidence and
does not read the PDF again. The index settings record the mode and the
identity of the text recognition. If only they change, the vectors of all other
files stay valid. An index is used again only if the text of its PDFs is cached
too, because tools read it. Attempts at a card of a PDF also record a digest of
its chunks, beside the hash of the file, so that a PDF that is read differently
gets a new card.

### Incremental updates

`RAGSession.refresh_sources(project)` reconciles semantic metadata before
physical preparation and returns its separate `SourceLifecycleResult`.
After only a role/link edit, use `RAGSession.refresh_source_metadata()` to
inspect current assignments, pending roles and retained versions and refresh
headings from saved data. This path never calls embedding or card preparation
and does not rebuild the indexes. Subsequent retrieval resolves a fresh
view from the accepted metadata and the loaded physical generation.

`RAGSession` can reuse cached embeddings for unchanged chunks when a saved
index and the current embedding-model snapshot and chunking configuration
allow it. Changed/new chunks are embedded; removed entries disappear from
the new index. The lexical index and global code graph are rebuilt for the
complete updated corpus. If cache validation fails, rebuilding is safer than
mixing vectors from different settings.

A model ID string is not necessarily sufficient to identify the actual
cached weights. `retrievals/model_identity.py` resolves embedding-model
identity as used by cache validation. For downloads and explicit local
snapshots see [Model management](model_management.md).

### Projects without indexed passages

A project with no selected sources, or no extractable chunks, has index
status `empty`. RAG keeps an empty retrieval container and the current
source inventory in memory; it does not persist a dummy index or call the
query embedder. Previously saved caches are not served as evidence in this
state. Adding sources invokes normal indexing on refresh. Models, prompts and
tools are those of any project of this type.

## Source views and operation snapshots

`kilin.source_views` resolves accepted source organization without reading
files, consulting installed project-type defaults, constructing models or
changing indexes. The records and services are also exported through
`kilin.tools`. Ordinary RAG search, complete-document reading, current
reference reuse, bounded tool retrieval and source-aware tools enforce
these views. The session captures the accepted manifest and its loaded
physical generation before retrieval. The view is read-only: no role
assignment, discovery, index construction or new embedding model is needed
to resolve it.

### Scope and purpose

| Scope mode | Meaning |
| --- | --- |
| `project` | No explicit operands; consider eligible anchors project-wide. |
| `preferred` | Keep explicit target operands first and permit other eligible candidates. In a hybrid search, the best passage of each operand comes first; further ones leave half of the places to the others. |
| `restricted` | Limit anchors to the explicit operands; an empty tuple means no targets, candidates or members. |

`SourceScope` uses distinct canonical source-relative `Path` operands.
Both syntax and exact membership in the inspected selected inventory are
validated. Unknown or ineligible explicit operands raise an error; they do
not trigger a project-wide search. Related members may be included in a
restricted view only by the effective relationship policy for its anchors.

`SourcePolicy` selects the purpose (`document`, `lookup` or `raw`), optional
role filters and permitted relation IDs. It never changes accepted roles or
imports files. For `document`, targets and independent candidates must have
active accepted roles, cannot be active dependency children or retained
historical versions, and cannot be bibliography containers. This is an
eligibility rule, not a scientific-publication classifier. `lookup` and
`raw` can explicitly target any selected physical file, including a
bibliography, a dependent, an unresolved assignment or a retained version.
They do not discover independent publications; their anchors are lookup
members. A source without an active role cannot satisfy a named-role filter.

| Policy field | Meaning and default |
| --- | --- |
| `target_roles` | Target roles; `None` permits any eligible target. |
| `candidate_roles` | Independent candidate roles; `None` inherits `target_roles`. |
| `evidence_roles` | Related evidence member roles; `None` permits any eligible member. |
| `lookup_roles` | Related lookup member roles; `None` permits any eligible member. |
| `related_evidence` | One-hop relation IDs allowed for supporting evidence; empty by default. |
| `related_lookup` | One-hop relation IDs allowed for lookup; empty by default. |
| `grouped` | Opt into logical-group ranking and quotas for documentary source-first retrieval; false by default. |

An explicit empty role tuple permits no matching roles; role filters for
related members do not remove a selected anchor. Unknown policy identifiers
are rejected against the **accepted** vocabulary, not today's installed
project type. A mismatch requires explicit settings adoption or a revised
policy. Comparison and grouping are separate from scope, and `compare` does
not switch grouping on.

### Physical members and logical anchors

A `SourceGroup` has one physical anchor, a tuple of physical evidence members,
lookup members and unavailable-member diagnostics. For a dependency, expand
from parent to immediate dependent; for an association, expand symmetrically
only if its relation type is allowed. The latter never changes independence.
Do not follow a dependent's own links recursively. If two anchors share a
supplement or bibliography, both groups retain its path and the view's union
contains it only once. Bibliography containers cannot enter scientific
support membership even if an evidence relation or role names them. Inactive
relationships are diagnostic only and cannot authorize access to missing
files or unresolved roles.

Membership and availability differ: a selected file without extracted
passages can be a member, reported as `unindexed`. A missing or unresolved
related path is reported as `unselected` or `unresolved` and is not included
in usable membership. `raw_unavailable` identifies missing captured byte
identity; it need not imply that indexed evidence is absent. The view does
not assert that a source was read or that its content supports a claim.

### Capturing and validating an operation

Use the authoritative `inspect_source_manifest(project)` result and the
same physical generation's original indexed paths and repository manifest
(`indexes/index_source_state.json`). `capture_source_inventory()` captures
physical paths, recorded SHA-256 identities and whether each has indexed
passages. The host supplies a SHA-256 index-generation identity including
applicable indexing configuration (not just a chunk/graph fingerprint).
Unindexed selected paths without captured hashes are visible but cannot be
verified for a raw read. Stale index entries outside the selection are
rejected. A `SourceOperation` freezes semantic revision, exact manifest-byte
digest, physical inventory/generation, retained-version identities, scope and
effective policy. Do not refresh one service's view mid-operation while
another service uses the old snapshot.

For a host/notebook that already captured its physical state, for example:

```python
from pathlib import Path
import kilin
from kilin.tools import (
    SourcePolicy, SourceScope, capture_source_inventory,
    resolve_source_view, validate_source_view,
)

inspection = kilin.inspect_source_manifest(project)
# index_state, indexed_paths and index_generation are captured by the host.
inventory = capture_source_inventory(
    inspection, index_state, indexed_paths, index_generation,
)
policy = SourcePolicy(
    target_roles=("under_review",),
    related_evidence=("supplement_to",),
    related_lookup=("bibliography_for",),
    grouped=True,
)
scope = SourceScope("restricted", (Path("manuscript.pdf"),))
view = resolve_source_view(inspection, inventory, policy, scope)
print(view.targets, view.evidence, view.lookup, view.unavailable)
validate_source_view(view, inspection, inventory, policy, scope)
```

The example assumes a Reviewing vocabulary, and that the manuscript has this
role. `validate_source_view()` compares the resolved view with an
explicitly supplied current inspection, inventory and policy; mismatches
raise `SourceViewConflict`. The resolver does not rescan or hash source
bytes. Reuse one validated immutable view for an operation. No lock is held
during model work. The host must supply coherent captured generations and
validate current state before using a view with different index objects.

`read_source_bytes(project.root, project.source, view, path)` allows only a
member of the captured view, checks that it is a selected file inside the
workspace, and returns bytes only when their SHA-256 matches the
captured identity. A changed root, unselected member, missing digest,
symlink escape or changed bytes raises `SourceViewConflict`. This is a
best-effort consistency and containment service, not a race-free filesystem
opener or a Python sandbox. Trusted plugins retain the user's permissions.

### Enforcing a view before ranking

A loaded `RAGSession` supplies a live view through
`source_view(policy, scope)`. For example, a host with an already prepared
session can request independent scientific evidence, including the permitted
supplementary relation:

```python
from pathlib import Path
from kilin.tools import SourcePolicy, SourceScope, RetrievalRequest
from kilin.retrievals.evidence_budget import EvidenceLimits

view = session.source_view(
    SourcePolicy(related_evidence=("supplement_to",)),
    SourceScope("restricted", (Path("manuscript.pdf"),)),
)
request = RetrievalRequest(
    "What were the measured effects?",
    EvidenceLimits(3, 2, 6, 3000),
    view=view,
)
```

This example assumes the Reviewing, Writing or Literature vocabulary and a
selected independent manuscript. A bounded retrieval host validates a
supplied view against the current accepted manifest and loaded physical
generation before scoring. A stale or altered view raises
`SourceViewConflict`; an explicitly empty restriction returns empty coverage
without a query embedding. Ordinary search resolves the question's recognized
operands and uses its intent's `target_roles`, `related_evidence` and
`related_lookup` arrays.
Explicit physical lookup may include dependent or bibliography files. A
recognized removed operand or an ineligible explicit documentary operand
fails rather than widening the scope. How a question names its operands:
[Which documents a question means](#which-documents-a-question-means).

The private `_scope` projection limits semantic vectors, lexical vectors,
chunks and the code-entity graph before scoring or rank fusion. Original
corpus-wide TF-IDF weights and all eligible vector identities are reused.
Excluded graph entities cannot seed a search or bridge between eligible files;
context planning and expansion also receive the projected graph and chunks.
Card paths must be indexed independent candidates in the view before their
vectors are scored. Related lookup members do not vote as documentary
support. An explicitly preferred scope retains other eligible candidates
but prioritizes its operands; restricted scopes admit only their permitted
physical members. Complete-document mode selects one eligible target or
candidate, not an automatically merged document. Grouped views support
source-first retrieval only; hybrid, complete-document and raw ranking
requests using them fail explicitly. Without grouping, the quotas count
physical sources.

The single-document tools `paper_overview`, `batch_review` and
`generate_paper_summary` choose one eligible anchor through a bound source
service and then resolve its explicitly permitted related evidence. This is
separate from grouped search and ordinary complete-document retrieval.
Their shared reading helper preserves original passage coordinates and orders
members anchor first, then by relative path. The overview shares one passage
text budget; multi-part tools share their reading-call limit across members.
Coverage reports processed passages per member, including absent and
unindexed members. A related passage never counts as a read anchor. Explicit
physical lookup stays single-file; explicit saved-output inputs remain
outside the indexed-source view and do not enter the manifest.

The project-wide `project_summary` uses the same accepted source policies. It
enumerates independent anchors before applying `max_documents`. A logical group
receives one bounded map excerpt, including permitted related evidence; no
search or embedding is needed for this enumeration. Physical citation IDs are
distinct from logical report rows. A shared attachment can contribute to
multiple map prompts without becoming a separate row or duplicating its
physical citation. Failed and omitted reads supply no evidence. Actual model
calls and estimated prompt costs include repeated shared excerpts, while final
physical source identities are deduplicated. See the
[project-summary guide](../kilin/tools/project_summary/README.md).

Ordinary turns record `evidence_source_sha256` in saved parameters. Current
reuse or related-turn merging retains only evidence in the active view with
matching captured source hashes, a unique exact indexed passage (including
page, cell, kind and section), and unchanged on-disk source bytes. Missing
provenance is not inferred from the current index. Only files actually reused
are hashed, not the full corpus. Unverifiable evidence is not reused as current
support; historical citations remain unchanged. An intent with the mode `reuse`
[searches](answering_pipeline.md#passages-of-earlier-answers) if some of its
evidence cannot be verified.

### Logical-group retrieval

Set `grouped: true` on an ordinary source-first search intent, or supply a
resolved view with `SourcePolicy(grouped=True)` to a bounded retrieval
request. The bundled default is `false`; comparison alone never enables
grouping. Grouped views have documentary purpose. An ordinary
explicit bibliography lookup instead uses a physical lookup view.

Each eligible evidence member can contribute its best channel position to
its parent anchors, but an anchor receives at most one vote per channel.
Repeated passages and card kinds cannot inflate its score. A shared best
member gives its parents equal channel rank (subsequent positions skip the
tied ranks). Equal fused scores are ordered by source-relative anchor path.
Lookup-only members do not vote or appear as supporting evidence; cards
remain physical discovery hints. One query embedding and the projected
physical channels serve all groups. Grouping never rebuilds or
merges indexes.

`max_sources` limits selected anchors, not their combined physical files.
`passages_per_source` is a desired number of passages per selected group,
not per attachment. First reserve a fitting original anchor passage for
each selected group, then try to represent any still-unrepresented groups,
then approach their desired quotas and fill remaining capacity. A lower
ranked fitting anchor passage may be selected when a larger passage does not
fit. Expand context only within the selected groups' evidence membership.
Deduplicate shared physical passages before charging `max_passages` and
`evidence_tokens`; one shared passage may contribute to each selected parent
but consumes the global budget once. The estimate of evidence tokens
includes physical citation headers and text, not the full model context.
Any original lookup passages in a separate explicit lookup request are
subject to that request's physical evidence budget.

For example, two selected papers sharing one supplement and one bibliography
can be represented by three original evidence passages (one per paper and
one shared supplement) under `max_sources=2`, `passages_per_source=2` and
`max_passages=3`. The bibliography is recorded as lookup membership but is
not a fourth scientific passage. The original supplement citation is shared,
not copied under synthetic paper paths. If neither anchor has an indexed
passage, their shared supplement may still represent both groups under a
one-passage cap, but neither anchor is represented.

### Group coverage contract

`RetrievalResult` keeps original chunks and physical `sources`. In grouped
mode `sources` lists distinct represented physical paths in citation order;
`groups` records selected anchors even when no passage fits. With a
resolved view, `SourceGroupCoverage` records actual represented physical
members, omitted available members, unavailable members and whether the
anchor has an original returned passage. `group_coverage(group, passages)`
derives representation from those passages. `RetrievalResult.groups` holds
selected groups' coverage and `coverage["groups"]` is its JSON-compatible
representation. The view-aware result validates membership and duplicate
physical passages; a shared chunk can represent more than one group without
changing its path or identifier. Representation does not mean complete
review, and a supplement alone does not represent its anchor.

Grouped reports add `requested_groups`, `selected_groups`,
`represented_groups` (at least one evidence member), `represented_anchors`
(at least one passage of the anchor itself), `missing_groups`,
`missing_anchors`, `unselected_groups` and `unselected_group_details`.
The physical `requested_sources`/`represented_sources` counts refer to
unique evidence paths, not the number of papers. Lookup memberships and
unavailable members remain explicit in group rows. `complete` concerns
representation of requested anchors and their authorized evidence paths;
it does not certify that unavailable attachments were read. A shared
member in an unselected group's diagnostic row does not count that group
as selected or represented. Explicit requests for a number of documents
are checked against represented anchors. Ordinary answer prompts identify
the selected groups using original citation numbers, with missing anchors
marked explicitly. Selection and final coverage traces also record the
captured manifest revision/digest, physical generations, policy and scope.
Group-aware complete-document reading is a separate operation, not enabled
by this setting.

## Tool-owned bounded retrieval

The core `RetrievalRequest` and `RetrievalResult` records in
`retrievals/requests.py` provide a bounded retrieval interface independent of
answer generation and intent routing. Request construction and validation
require no model, but semantic retrieval can require query embedding.
`ToolContext.retrieve(request)` delegates to the same `RAGSession._retrieve()`
path used by ordinary answering. The request owns its strategy (`hybrid` or
`source_first`), `EvidenceLimits`, explicit source-relative scope, comparison
behavior, and optional registered source-card-kind filter. Omitted `scope` is
project-wide; `scope=()` is an empty restriction. `scope_mode` explicitly
selects the scope, or defaults to preferred for a single comparison operand and
restricted for other explicit operands. Use `request.source_scope` for the
normalized record. The private retrieval entry point requires an explicit
normalized scope mode. Source selection prioritizes operands within the already
authorized rankings. The coordinator validates explicit operands against the
captured physical inventory and handles empty restrictions without querying
models. Both strategies support nonempty restricted and preferred operands and
validated ungrouped views; source-first also accepts grouped documentary views.
The coordinator resolves an operation when the caller omits a view, preserving
independent-document source-first discovery and explicit physical lookup. The
result returns the resolved view, original indexed `Chunk` objects in citation
order, the source-ranked candidates (represented physical paths in grouped
mode), and a deterministic coverage report. A selected source may not have a
passage that fits the token budget; selection is **not** evidence that it
supports the user's question.

Tools must opt in; `ToolContext.rank(query)` still returns a complete hybrid
ranking without source cards or hard evidence limits. Exhaustive scanners use
full rankings or original chunks **within their bound source views**, without
imposing ordinary retrieval limits. `retrieve()` never inherits ordinary
answering-intent limits: tools must declare their own budgets in validated tool
settings. The hard limits cover selected original passages, source headers and
estimated evidence tokens, not model output, full chat history, or the complete
source contents. Unknown card kinds are rejected, and card-kind filtering
applies only to source-first discovery.
`RetrievalRequest.include_bibliographies` is optional and valid only for
source-first retrieval: `None` recognizes explicit bibliography lookup from the
query or scope, `False` requires independent document candidates, and `True`
permits bibliography text. No value admits bibliography paper cards. Reference
suggestions explicitly use `False`.

See [Tool retrieval and settings](tool_packages.md#tool-retrieval-and-settings)
and [suggest_reference](../kilin/tools/suggest_reference/README.md) for a
concrete consumer.

### Remaining tool consumers

`find_fact`, `find_passages`, `scan_and_list`, and `batch_classify` bind a
source view before scanning or ranking. Explicit paper-oriented requests
use independent current document anchors; literal physical lookups retain
selected dependents, retained versions, and bibliography containers. No
relationship expansion is implicit in these tools; `find_fact` also reads
the files linked to its documents by the relations in its `related_evidence`
setting, unless the question names a dependent file itself. Exact restrictions
preserve selected but unindexed members as coverage omissions, not negative
matches. Long-list exports validate their captured view after confirmation.

`writing_check` resolves one selected physical file and reads its verified
bytes through a restricted `raw` view. It does not assemble a logical group.
A named dependent or retained version may be checked explicitly, but it
cannot become an independent discovery candidate. Binary document readers
receive a temporary copy of the verified bytes. The tool revalidates the
operation and byte identity before report publication or rewrite return.

`show_source` may add context only from selected indexed files whose saved
quotation still matches its original coordinate. Otherwise it labels the
saved quotation as historical evidence. `filter_results` classifies saved
items without fresh retrieval. Neither historical operation turns earlier
text into verified current evidence. Physical project inventory and assistant
guide operate on the physical inventory.

## Independent conversation-memory retrieval

Conversation memory is a separate index under
`indexes/conversation_memory.json`, not another hybrid/source-first passage
channel. The core indexes eligible saved questions and assistant messages
from active conversations according to project and original-intent policy,
user feedback, and a durable turn UUID. Fingerprints let independently
repeated text share embedding vectors without sharing feedback. Branches
preserve UUID identity and contribute additional active origins. A file and
feedback manifest invalidates the derived index when changes occur, without
calling `refresh_sources()` or changing source-card indexes.

`RAGSession.sync_conversation_memory()` exposes deterministic synchronization
for headless clients. The next eligible `RAGSession.ask()` reconciles stale
conversation memory before searching. The memory search uses the loaded
embedding model, a dedicated query instruction when applicable, semantic and
lexical relevance gating, and only then a small priority for selected (liked or
saved) messages.
Each result has its own identity and active conversation origin, a maximum
hit count, and a separate estimated token budget.

**Memory hits never become `Chunk` or `Evidence` records** and cannot enter
`evidence_block()`, the numbered source citation namespace, or the
source-evidence budget. The answer prompt renders distinct source and memory
sections; the system instructions label historical assistant assertions as
unverified. Current chat history is a third channel. The memory-only path can
work with an intent's source retrieval mode set to `none`. No memory index is
read or embedded when the project memory setting is disabled. See
[Conversation memory](conversation_memory.md) for provenance and security.

## Retrieval versus generation

`RAGSession.ask()` maps retrieved chunks or selected documents to `Evidence`
records with source location and exact text. These are inputs to the
answer-generation prompt or a registered tool. It may append evidence cited by
related prior turns as configured. Retrieval **does not guarantee** that the
model uses, cites or correctly interprets its evidence; KíLín performs a fast
deterministic check for citation identifiers that do not correspond to
available evidence.
[Answering](answering_pipeline.md#citation-checks-and-answer-truthfulness) owns
that diagnostic and its limitations.

No universal evidence-token budget guarantees every retrieval result fits
in a model's context. Full-document reading has its own configured budget.
The index is a convenience for local content discovery; it does not assert
that an answer is scientifically valid.

## Tracing and performance analysis

The RAG and retrieval paths emit timed spans/events for preparation,
retrieval and generation; trace details can be expensive and sensitive.
[Performance](performance.md) analyzes existing diagnostic traces without
changing retrieval. A faster version needs reproducible measurements and a
check that the evidence keeps its order, not only fewer model calls.

Progress wording describes actual work, not project IDs. Relationship
search runs when the scoped graph contains entities and the question names
code. The progress messages report the actual result count or explain
which condition caused the channel to be skipped.

## Change impact and verification

Rank fusion deliberately compares channel order rather than incompatible
raw score scales. A change to indexing text, tokenizer, embedding identity,
context expansion or rank depth can therefore alter evidence without changing
the final answer API. Review persistence identity, RAG orchestration and
evidence labels alongside the specific ranking algorithm.

Run [retrieval algorithms and persistence](../tests/kilin/retrievals/),
[index provenance](../tests/kilin/test_rag__index_provenance.py),
[retrieval corrections](../tests/kilin/test_rag__retrieval_corrections.py)
and [empty workspaces](../tests/kilin/test_rag__empty_workspace.py).
Check stable source coordinates, tie ordering, direct/related/alternative
labels, incompatible-cache rejection and explicit failure cases. A
deterministic unit substitute validates structure, not live embedding
quality; evaluate ranking quality separately before claiming a retrieval
improvement.

## Related

[Source pipeline](source_pipeline.md),
[Answering pipeline](answering_pipeline.md),
[Package defaults](package_defaults.md),
[Model management](model_management.md).
