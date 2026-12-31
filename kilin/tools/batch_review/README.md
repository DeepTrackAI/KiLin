# `batch_review`

Reads one whole document and answers a question about it: "Read the whole Smith
2020 paper", "Go through train.py and tell me what it saves". A long document
does not fit well into one prompt of a small model: the call is slow, and the
answer misses much of the text. This tool reads the document part by part, and
answers from its notes.

## How it works

1. The document is the one that the question names or points back to. When that
   is unclear, the user chooses. In a project with code, a question that names
   a function reads that function. A bibliography file is read only when the
   question names it.
2. The plan shows the number of parts and the expected time. See
   [Asking before a run](../../../docs/tool_packages.md#asking-before-a-run).
   The quick version reads the passages with the exact terms of the question
   or, without any, the most relevant passages that fit into one part.
3. The document is read in order, and then its
   [linked files](../../../docs/tool_packages.md#roles-and-linked-files), if
   the settings permit them. For each part, the model writes notes that cite
   the numbers of its passages. A note without a valid number is dropped. A
   note that cites
   [a page](../../../docs/tool_packages.md#pdf-pages-cited-in-reading-notes)
   or
   [the passage next to the right one](../../../docs/tool_packages.md#notes-that-cite-the-passage-next-to-the-right-one)
   is corrected.
4. The model answers from all notes. Every passage that was read is evidence,
   so each citation opens its passage. The result lists citations to passages
   that do not exist or were not read. If the answer has no citation but names
   one, such as "Citation: 10", the number is
   [put in brackets](../../../docs/answering_pipeline.md#citations-written-as-words).

The final answer follows the
[instructions of the project](../../../docs/tool_packages.md#behavioral-instructions-for-tools);
the notes and the choice of the document do not.

A part whose notes reach the output limit or repeat themselves is read again
[in halves](../../../docs/tool_packages.md#reading-a-document-part-again-in-halves).
A part that still fails is left out; it does not count as a part without
relevant content. The other parts go on, the model is told that parts are
missing, and the result is
[partial](../../../docs/answering_pipeline.md#independent-work-and-partial-results).
Without any usable note there is no final answer. The result names the files of
the document that were read, left out by the limit, or without searchable text.

## Settings

A project type or a project can change these values
([which one counts](../../../docs/tool_packages.md#configuration-precedence)).
See also
[Settings that several tools have](../../../docs/tool_packages.md#settings-that-several-tools-have).

| Setting | Default | Range | Meaning |
| --- | --- | --- | --- |
| `PART_TOKENS` | 6000 | 1000–16000 | Estimated tokens of a part. |
| `MAX_MODEL_CALLS` | 20 | 1–200 | Most parts, of the document and its linked files together. Later parts are reported as not read. |
| `CONFIRMATION` | `when_large` | `always`, `when_large`, `never` | When to show the plan and ask first. |
| `LARGE_BATCHES` | 3 | 0–100 | With `when_large`, plans with more parts than this ask first. |
| `TARGET_ROLES` | none | roles | Roles that the document may have; an empty list permits all. |
| `EVIDENCE_ROLES` | none | roles | Roles that files linked to it may have; an empty list permits all. |
| `RELATED_EVIDENCE` | none | relations | Relations of the linked files that are read too; an empty list reads only the document. |

## Internal values

Only the tool uses these values; a project cannot change them.

| Value | Default | Range | Meaning |
| --- | --- | --- | --- |
| `ESTIMATES.PROMPT_OVERHEAD_TOKENS` | 300 | 0–100000 | Expected tokens of the instructions in each call. |
| `ESTIMATES.NOTE_REPLY_TOKENS` | 256 | 1–131072 | Expected tokens of the notes on a part. |
| `ESTIMATES.ANSWER_REPLY_TOKENS` | 512 | 1–131072 | Expected tokens of the final answer. |
| `MODEL_CALLS.THINKING` | `off` | `inherit`, `on`, `off` | Whether the model may [think](../../../docs/tool_packages.md#internal-thinking-policy) before it writes notes. The final answer follows the chat. |

The [speeds of the model](../../../docs/tool_packages.md#asking-before-a-run)
are the same in all tools.
