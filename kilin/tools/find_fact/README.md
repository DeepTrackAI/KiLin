# `find_fact`

Finds a fact, or a complete list, in one paper or in all: "What sample size
does that paper use?", "Which model does each paper use?", "Give a full list of
the datasets in that paper". A search ranks a few passages, and the one with
the fact may not be among them. This tool can read every passage instead.

## How it works

1. The files are chosen:
   [which files a search reads](../../../docs/tool_packages.md#which-files-a-search-reads).
   Files that are linked to these documents by a relation in
   `RELATED_EVIDENCE`, such as supplements, are read after them, whether or not
   the question mentions them. Only direct links count, and a bibliography is
   never read as a linked file. A question that names a linked file itself,
   such as a supplement, reads only the files that it names. A question that
   points back to the document of the last answer ("Who paid for it?") reads
   this one alone if
   [the answer is in it](../../../docs/retrieval_pipeline.md#the-document-of-the-last-answer).
2. Reading everything takes time, so by default the user always chooses first:
   read everything, a quick answer, or cancel. See
   [Asking before a run](../../../docs/tool_packages.md#asking-before-a-run).
   The plan for named documents lists the linked files.
3. **Everything:** each file is read in parts. For each part, the model notes
   the facts in it, with the numbers of the passages, and
   [a record of the file](#the-record-of-a-file) keeps them. The model then
   answers from the records. It is told which files are linked to which
   document, and to give their facts in the answer for that document.
4. **Quick, with exact terms in the question:** in the same way, but only the
   passages with these terms are read. If there are more than `QUICK_PASSAGES`,
   those that a search ranks best for the question are read, and the plan and
   the answer say "the 60 best of 300 passages". A document can word a term
   differently: "37 ms exposure" for "exposure time". If some of the terms have
   no match, the passages ranked closest to them are read too, in turns, up to
   one page of results (the project's `retrieval_count`), and the plan says so.
   Names of documents, phrases such as "linked supplementary evidence" and
   small words such as "they" are not searched for.
5. **Quick, without exact terms or without a match:** the model answers from
   the best-ranked passages. Before that, it is asked whether these passages
   answer the question. If it clearly says no, the next page of results is
   added, up to `EXTRA_SEARCHES` times.

All passages have one numbering across the files, so a citation is never
ambiguous. Only cited passages are kept as evidence. A phrase in quotes that is
cited to the wrong passage gets the number of the passage that contains it.
Citations to passages that do not exist are counted in the result. If the
answer has no citation but names one, such as "Citation: 10", the number is
[put in brackets](../../../docs/answering_pipeline.md#citations-written-as-words).
Notes that cite
[a page](../../../docs/tool_packages.md#pdf-pages-cited-in-reading-notes)
or
[the passage next to the right one](../../../docs/tool_packages.md#notes-that-cite-the-passage-next-to-the-right-one)
are corrected.

The final answer follows the
[instructions of the project](../../../docs/tool_packages.md#behavioral-instructions-for-tools);
the notes, the terms and the check of the passages do not.

A part whose notes reach the output limit or repeat themselves is read again
[in halves](../../../docs/tool_packages.md#reading-a-document-part-again-in-halves).
A part that still fails is left out, the answer names it, and the result is
[partial](../../../docs/answering_pipeline.md#independent-work-and-partial-results).
If nothing was found in the other parts either, there is no final answer.
Selected files without searchable text are named as well.

## The record of a file

One part of a file says nothing about the others. So every file that is read
has a record, which begins with "nothing found". The model only notes the facts
in a part, for example "The largest bell weighs 900 kg [4]". It never sees the
record. The code keeps it:

- A fact that several passages repeat stands there once, with the numbers of
  all of them. Another value never replaces the first one: the answer is written
  from both. Notes that begin with the same thing and a colon, such as
  "weight: 900 kg", stand together.
- "Not stated in this part" is no fact, so it changes nothing. It is one only if
  the cited passage says itself that something is missing: "The age of the bells
  is not known." If the notes on a part say nothing else, the part counts as read,
  also if they cite a wrong passage.
- How much of the file was read decides what the answer may say about something
  that was not found:

| What was read | What the answer may say |
| --- | --- |
| Every passage of the file | The file does not state it. |
| Some of them: a quick answer, a part that failed, or more parts than `MAX_MODEL_CALLS` | It was not found in the passages read. |

This also holds for a quick answer from the best-ranked passages, which needs no
notes and has no record.

The model gets the findings of each file to write the answer. The files without
any share one line, and those of which nothing could be read another one. "Not
stated" is about the text of a file: a picture or a scanned page can show more.

A large project that is read completely can have more findings than one prompt
can take. Up to `FINDINGS_TOKENS`, those from the passages that a search ranks
best for the question are kept. A line below the answer then says how many
there are, for example "the 240 of 600 findings that rank best", and nothing is
called absent in a file that lost some.

## Settings

A project type or a project can change these values
([which one counts](../../../docs/tool_packages.md#configuration-precedence)).
See also
[Settings that several tools have](../../../docs/tool_packages.md#settings-that-several-tools-have).

| Setting | Default | Range | Meaning |
| --- | --- | --- | --- |
| `PART_TOKENS` | 6000 | 1000–16000 | Estimated tokens of a part. |
| `MAX_MODEL_CALLS` | 200 | 1–500 | Most parts. Later parts are not read, and the answer says so. |
| `CONFIRMATION` | `always` | `always`, `when_large`, `never` | When to ask first. `always`, because the user chooses between a thorough and a quick answer. |
| `LARGE_BATCHES` | 0 | 0–100 | With `when_large`, plans with more parts than this ask first. |
| `QUICK_PASSAGES` | 60 | 5–500 | Most passages with an exact term that a quick answer reads: those ranked best for the question. The ones closest to a term without a match are read as well. |
| `FINDINGS_TOKENS` | 20000 | 1000–200000 | Estimated tokens of all findings that the final answer is written from. Beyond that, those ranked best for the question are kept. |
| `EXTRA_SEARCHES` | 1 | 0–5 | Most further pages of results for a quick answer without exact terms. 0 turns the question to the model off. |
| `MAX_CHECK_CHARACTERS` | 12000 | 128–100000 | Longest prompt of that question. With a longer one it is not asked, and the passages stay as they are. |
| `RELATED_EVIDENCE` | none | relations | Relations of the linked files that are read too. The project types `literature` and `reviewing` have `supplement_to` and `attached_to`, `code` has `attached_to`. |

## Internal values

Only the tool uses these values; a project cannot change them.

| Value | Default | Range | Meaning |
| --- | --- | --- | --- |
| `ESTIMATES.NOTES_PROMPT_TOKENS` | 300 | 0–100000 | Expected tokens of the instructions in each call. |
| `ESTIMATES.QUICK_ANSWER_SECONDS` | 2 | 0–1000000000 | Expected time of a quick answer without notes. |
| `ESTIMATES.NOTE_REPLY_TOKENS` | 256 | 1–131072 | Expected tokens of the notes on a part. |
| `ESTIMATES.ANSWER_REPLY_TOKENS` | 512 | 1–131072 | Expected tokens of the final answer. |
| `MODEL_CALLS.THINKING` | `inherit` | `inherit`, `on`, `off` | Whether the model may [think](../../../docs/tool_packages.md#internal-thinking-policy) before it writes notes. The final answer follows the chat. |

The [speeds of the model](../../../docs/tool_packages.md#asking-before-a-run)
are the same in all tools.
