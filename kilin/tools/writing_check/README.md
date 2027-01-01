# `writing_check`

Checks the grammar and style of one document of the project, or of a part of
it, and suggests changes: "Check the grammar and style of draft.tex",
"Proofread the methods section", "Are there typos in the abstract?" It never
changes the document. What can only be seen in the whole document (acronyms,
terms, spelling) is checked by rules; each paragraph is checked by the
answering model, and every suggestion of the model is checked before it is
shown.

The Literature, Writing Assistant and Reviewing Assistant project types have
it. Words such as "check the grammar of", "proofread the manuscript" or "are
there typos" lead to it without the router; other questions reach it only with
a word such as grammar, spelling, typos, style or wording. "Rewrite this",
"polish the introduction" and "proofread this: …" stay with the writing
assistant's own intent for rewriting. In the Reviewing Assistant it checks the
language of the reviewed document; "proofread my comments" and "check the
English of my review" stay with the intent for the review.

## How it works

1. **The document** is one file. Every selected file can be named, also a
   supplement or an old version; otherwise the current documents of the project
   are considered, and the user is asked when it is unclear. Files with the
   extensions `.tex`, `.md` and `.txt` are read as they are written, `.docx` as
   Markdown, `.doc` as plain text, and `.pdf` as its indexed text.
2. **The part** is the one that the question names; see
   [The part to check](#the-part-to-check).
3. **The rules** run on the whole document, and the findings in the part are
   kept; see [Checks by rules](#checks-by-rules).
4. **The plan** shows the number of model calls: one for each paragraph and
   kind of check, and one to describe a document without a source card. A reply
   that cannot be read costs one more. See
   [Asking before a run](../../../docs/tool_packages.md#asking-before-a-run).
   The quick version checks the grammar of the first `QUICK_PARAGRAPHS`
   paragraphs. If the user cancels, the findings of the rules are still shown.
5. **The model** checks each paragraph; see
   [Checks by the model](#checks-by-the-model).
6. **The answer** has the first `CHAT_FINDINGS` findings under the headings of
   the document: "line 12 · grammar: “We tracks” → “We tracked” (agreement)
   [1]". Below them stand the first ten acronyms for which the document has no
   definition: "line 14 · ROV: “the ROV was lost” [2]". The paragraphs of both
   are the evidence, so that a later question about them has the whole
   paragraph. The report has all findings, with one table for each section, and
   all these acronyms with their sentences. It is saved as
   `outputs/<document>_writing_check.md`, but not if it would list nothing: no
   findings, acronyms, dropped suggestions or failed calls. See
   [Generated output safety](../../../docs/tool_packages.md#generated-output-safety).

A call that fails, or whose reply cannot be read, is reported for its
paragraph; the others go on, and the result is
[partial](../../../docs/answering_pipeline.md#independent-work-and-partial-results).
If the file changes during the check, the check stops, and nothing is saved.

## Sections and paragraphs

- **LaTeX**: the text between `\begin{document}` and `\end{document}`, or the
  whole file for a chapter. Sections are those from `\part` to
  `\subsubsection`, numbered as LaTeX prints them, and the `abstract`
  environment. Math, floats, literal text and bibliographies are left out, but
  the `\caption` of a float is a paragraph of its own. Each line is reduced to
  the text that it prints (`kilin/tools/_shared/latex_text.py`). Citations
  become `[cite]`, `\citeauthor` and `\citeyear` become `[author]` and
  `[year]`. A command that the file defines without arguments, such as
  `\newcommand{\ours}{Our Toolbox}`, is read as its text. One that is defined
  in another file is read as its name when it stands like a word (`\ours{}`),
  and left out otherwise.
- **Markdown**: headings with `#`, numbered if the title begins with a number
  ("2.1 Data"). Code blocks are left out, links and emphasis are reduced to
  their words.
- **PDF**: the text as it was indexed, page by page. Sections begin at headings
  that are numbered in order or have a usual name, such as "Methods". A
  sentence that the layout interrupts with an empty line is put together again,
  but only on the same page: a paragraph never goes over the end of a page.
  Words that are divided at the end of a line are joined.
- **Plain text** has only paragraphs.
- **Tables** are left out in all of these, but their captions are read.

A paragraph ends at an empty line, a heading, a list item or a line that prints
nothing; a comment line does not end it. It keeps its lines in the file, its
section and its place in it.

## The part to check

It is read from the question without a model, in this order:

| The question has | What is checked |
| --- | --- |
| Text in quotes or after a colon, of four words or more | The paragraphs with this text; if the document does not have it, the text itself. |
| "lines 120–180", "line 12" | The paragraphs on these lines. |
| "the second paragraph of the introduction", "paragraph 2 of section 1", "the last paragraph" | This paragraph, counted in the section with its subsections, or in the document. |
| "section 2.3", "§2" | This section with its subsections. |
| "the methods section", "the section on data analysis" | The section with this title, or the only one whose title has all these words. |
| "check the results", "check the methods" | The section whose title follows "the", or the only one whose title has these words. |
| Nothing of this | The whole document. |

Case, numbers and a final "s" do not matter for names. The name of a file
("methods.tex") and words for what is checked ("the grammar", "the style") are
no names of sections. If the document does not have the section or the
paragraph, or if several sections fit, the user chooses from the headings or
takes the whole document. Where nobody can be asked, the answer lists the
headings.

A text that only stands in the question is labelled as such: its findings have
no citation, and its lines are not given as lines of the document.

## Checks by rules

| Check | Kind | What is found |
| --- | --- | --- |
| Acronyms | consistency | Used before the definition, defined again, or explained only in another part: in the text and not in the abstract, in the abstract and not in the text, or only in a caption. |
| Terms | consistency | A term written in several ways, such as "data set", "data-set" and "dataset": each less frequent form, with the most frequent one as the suggestion. |
| Spelling | consistency | US and UK spelling together: each use of the less frequent one (`SPELLING_PAIRS`, with its common endings). |
| Promotional words | style | Each word in `PROMOTIONAL_WORDS`. |
| Repeated words | grammar | A word written twice ("the the"), but not "that that" and "had had". |
| Long sentences | style | More than `LONG_SENTENCE_WORDS` words. In a caption, each part between full stops, semicolons and colons counts for itself. The mark `[cite]` is no word. |

A definition is "long form (ACR)" or "ACR (long form)". The first letters of
the long form have to give the acronym, where parts of a word with a hyphen can
count and small words such as "of" can be skipped; or its letters stand in this
order inside the words, as in "multilayer perceptron (MLP)". The abstract is
checked on its own, because journals expect that the text defines its acronyms
again. It is the section with this title, if it has at most 500 words: in a PDF,
it can go on into the text. Otherwise it is the first paragraph of at least 40
words behind the heading, a line or a word "Abstract".
Captions are not checked for acronyms, because they can define one again. Neither
is what has no sentences, where initials and addresses look like acronyms:

- lists of references. A list is found by its heading or by its numbered entries,
  and ends at the latest with its section;
- keywords: the paragraph that begins with this word, or in LaTeX an environment
  (`keyword`, `keywords`, `IEEEkeywords`) or a command (`\keywords`);
- the title, the authors and their addresses: what stands before the abstract
  without a heading of its own.

Web addresses, file names and names from code do not count as terms. If two
forms or spellings are equally frequent, nothing is reported.

**An acronym without a definition is no finding.** It can be a name, a unit or a
word in capitals, and no rule can tell them apart. So these are not counted, and
the answer gives the sentence in which each of them first stands, cut to the
words around it: whoever reads it sees whether something is missing. They come
in the order of the text, and those of one sentence together. Two kinds are left
out: acronyms that everybody knows (`KNOWN_ACRONYMS`), and those that something
in the document explains without defining them. This is the case if an acronym
stands alone in brackets somewhere, as in "die Kamera (MRT)", or if words right
beside it spell it, as in "SD, standard deviation; SEM = standard error of the
mean". A row of a table of abbreviations counts too, and so does a command such
as `\newacronym`. Such an explanation gives no finding, but it can prevent one:
an acronym that the text explains first is not "used before its definition".

The same pass gives the model what it has to keep: the defined acronyms, the
preferred terms and the spelling.

## Checks by the model

Each paragraph is a call of its own: one for grammar (only clear errors) and,
if asked for, one for style (at most five changes, only where a reader would
stumble). The model must not replace a correct word to sound better, and not
add, remove or weaken a statement, a hedge or a modal verb. It is told:

1. what the document is: title, venue, aim, methods and findings of its source
   card. Without a card, one call describes the document in two or three
   sentences from its headings and first paragraphs. If this fails or its
   prompt is too long, the checks go on without it;
2. the acronyms, terms and spelling to keep;
3. the section, and what a section with such a title is for ("methods: what was
   done, usually in the past tense");
4. the paragraph, with the last sentence before and the first one after it as
   context. A sentence of more than 500 characters is cut there and marked as
   abbreviated; the paragraph itself is never cut.

The instructions of the project do not count here, so that they do not change
what is an error.

The model answers with three lines for each change, `ORIGINAL`, `SUGGESTION`
and `REASON`, or with `NONE`. The labels are read in a slightly different form
too: in small letters or bold type, with numbers, or with other endings
("**Suggested:**"). If a reply cannot be read completely, the model gets it
back once, together with the paragraph, and only has to write it in the right
form. Changes that could be read are kept. If the second reply does not help,
the answer names the paragraph among the incomplete items: only `NONE` means
that the model found nothing.

The original is found in the paragraph regardless of spaces, quotation marks,
dashes and case, and without a full stop, a comma or an ellipsis that the model
added. The finding shows the words of the document, cut to those that change
with two words on each side.

### What is dropped

A suggestion is dropped if its original words are not in the paragraph, if it
quotes the sentences around it, or if nothing changes. It is also dropped if it

- changes a number, a negation, a citation or its placeholder. Citations such
  as "(Smith et al., 2020)" are compared by the works that they cite, so one
  can move into the sentence; names of organizations are kept as a whole;
- changes a hedge or a modal verb ("virtually", "would", "may"), or a word that
  gives a statement its direction ("increased", "higher", "safe");
- changes the order of such words, or moves them to another subject, such as
  the other of two treatments. Each sentence is compared with its new wording,
  so a sentence without such a word can get another order. If the number of
  sentences changes, the whole text is compared;
- removes a defined acronym or a preferred term, or uses a form that the
  document does not use;
- is only a piece of the original and at least three words shorter, such as "the
  the" for a whole sentence. In a grammar check only a repetition may go: every
  word that says something has to be in the suggestion too. In a style check
  words may go at the beginning or at the end, but not at both.

The chat counts dropped suggestions by reason. The report lists them with the
reason, except those that only quote the context or change nothing. These rules
compare words: they can drop a harmless change, and they cannot show that the
meaning is the same. **Read each suggestion before you use it.**

## Rewriting a line

After a check, "suggest a better phrasing for line 75", "split the sentence at
line 75", or a finding pasted with "rephrase it" comes back to this tool
(`_followup.py`): a word that asks for a rewrite (rephrase, rewrite, reword,
split, shorten, simplify, phrasing, alternatives) and "line N", in either
order. The other intents see only the few words that the answer showed, and
would invent the rest.

1. The document is the one that the question names ("rephrase line 6 of
   draft.tex"), otherwise the one of the latest writing check in the
   conversation. If the question names several, or there was no check, KíLín
   asks.
2. The text is the whole sentence with the finding that the check listed at
   this line: one that the question quotes, otherwise a long sentence if the
   question says "split" or "long", otherwise the first. If no finding is
   listed there, it is the paragraph at this line. "extracted-text line N", as
   in the reports on PDF and Word files, is recognized too.
3. One call asks for two or three complete versions, and for two or three
   sentences if the finding is a long sentence. The model gets the paragraph,
   the description of the document and what to keep. This call follows the
   [instructions of the project](../../../docs/tool_packages.md#behavioral-instructions-for-tools).
4. A version is dropped if it is cut short with an ellipsis, changes nothing,
   breaks one of the [rules above](#what-is-dropped), or has more than two
   telling words that the paragraph does not have.

The answer has the text with its paragraph as evidence, the versions that are
left, and those that were dropped, with the reason.

## Limits

- A LaTeX file is checked on its own. `\input` and `\include` are not followed:
  check the other files one by one. A main file that only includes others gives
  an answer that says so.
- Numbers of sections are worked out from the usual commands. Own commands and
  changed counters can print other numbers.
- For PDF and Word files, line numbers are those of the extracted text and not
  of the page. The citation opens the original file.

## Settings

A project type or a project can change these values
([which one counts](../../../docs/tool_packages.md#configuration-precedence)).
See also
[Settings that several tools have](../../../docs/tool_packages.md#settings-that-several-tools-have).

| Setting | Default | Range | Meaning |
| --- | --- | --- | --- |
| `LEVEL` | `auto` | `auto`, `grammar`, `style`, `all` | What the model checks. `auto` is grammar, and style too when the question asks about style, wording, clarity, concision, readability, flow or tone. `all` is both. The rules always run. |
| `CONFIRMATION` | `when_large` | `always`, `when_large`, `never` | When to show the plan and ask first. |
| `LARGE_BATCHES` | 30 | 0–1000 | With `when_large`, plans with more model calls than this ask first. |
| `MAX_MODEL_CALLS` | 100 | 1–500 | Most requests to the model, also failed ones, second ones for a reply that could not be read, and the one that describes the document. The limit holds for a plan that the user confirmed, too. Paragraphs beyond it are reported as not checked. |
| `MAX_PROMPT_CHARACTERS` | 16000 | 2000–100000 | Longest prompt with its instructions, also for a rewrite and with the instructions of the project. A longer one is not sent and does not count as a request; nothing is cut. It limits characters, not tokens. |
| `QUICK_PARAGRAPHS` | 10 | 1–1000 | Paragraphs of the quick version. |
| `CHAT_FINDINGS` | 20 | 0–200 | Most findings in the chat. The report has all. |

The result counts the requests to the model (`model_calls`), the checks of
paragraphs that were tried (`model_attempted_checks`) and completed
(`model_checks`), and those left out because of the size of their prompt or the
limit on calls.

## Internal values

Only the tool uses these values; a project cannot change them.

| Value | Default | Range | Meaning |
| --- | --- | --- | --- |
| `CHECKS.LONG_SENTENCE_WORDS` | 40 | 10–200 | Words of a sentence that is not yet long. |
| `CHECKS.PROMOTIONAL_WORDS` | 16 words | lowercase words | Words that praise ("novel", "state-of-the-art"). |
| `CHECKS.SPELLING_PAIRS` | 82 pairs | `us:uk` | US and UK spelling ("color:colour"). The usual endings of verbs ("-ize", "-yze") and nouns ("-or", "-er") are recognized too. |
| `CHECKS.KNOWN_ACRONYMS` | 50 words | lowercase words | Acronyms that need no definition ("dna", "pdf", "gb", Roman numerals). |
| `ESTIMATES.PROMPT_OVERHEAD_TOKENS` | 700 | 0–100000 | Expected tokens of a prompt: instructions, context and paragraph. |
| `ESTIMATES.REPLY_TOKENS` | 150 | 1–131072 | Expected tokens of a reply. |
| `MODEL_CALLS.THINKING` | `off` | `inherit`, `on`, `off` | Whether the model may [think](../../../docs/tool_packages.md#internal-thinking-policy) before it checks a paragraph or rewrites a line. |

The [speeds of the model](../../../docs/tool_packages.md#asking-before-a-run)
are the same in all tools.
