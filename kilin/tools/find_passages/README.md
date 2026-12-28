# `find_passages`

Lists every sentence, or every file, about a topic, judged by meaning: "List
the sentences that discuss network analysis", "Which papers use XYZ 2 as an
analysis tool?" A sentence can be about a topic without naming it, and can name
it in passing. A search shows only the best passages; this tool has the model
judge every sentence. The sentences are then copied word for word.

## How it works

1. The router model names the topic, the document if the question names one,
   and whether the user wants sentences or files. If its reply cannot be used,
   the topic is the question without words such as "list the sentences that".
2. The files are chosen:
   [which files a search reads](../../../docs/tool_packages.md#which-files-a-search-reads).
3. The plan shows the number of sentences and of model calls, and the expected
   time. See
   [Asking before a run](../../../docs/tool_packages.md#asking-before-a-run).
   The quick version depends on the question: with exact terms, it takes the
   sentences that contain them, without the model; otherwise, it judges the
   sentences of the best-ranked passages.
4. The text of each file is divided into sentences, in the order of its pages.
   A sentence in two overlapping passages counts once. Sentences of fewer than
   four words, such as headings and labels, are left out. Each row of a table
   is a sentence of its own, however short; the model and the answer get it
   with the header of its columns. In the quick version,
   passages that do not follow each other are divided separately, so that no
   sentence is put together across a gap.
5. The model gets the sentences in batches and answers with the numbers of
   those about the topic, or with `NONE`. Numbers that are not in the batch are
   ignored if at least one is valid.
6. The answer lists the sentences by file, each with its place and with every
   passage that it comes from as evidence. If the question asks for files and
   more than one was read, it lists the files, each with its number of
   sentences and one example.

A list of more than 20 can be saved as a Markdown file in `outputs/`; otherwise
the chat shows at most 20. Where nobody can be asked, as in a notebook, it
shows up to `MAX_LISTED`.

A batch whose reply is incomplete or cannot be used counts as not read. The
answer and a saved list name it, the other batches go on, and the result is
[partial](../../../docs/answering_pipeline.md#independent-work-and-partial-results).
Only `NONE` means that nothing in a batch is about the topic. Any other error
of the model stops the tool. Selected files without searchable text are named
too.

## Settings

A project type or a project can change these values
([which one counts](../../../docs/tool_packages.md#configuration-precedence)).
See also
[Settings that several tools have](../../../docs/tool_packages.md#settings-that-several-tools-have).

| Setting | Default | Range | Meaning |
| --- | --- | --- | --- |
| `BATCH_TOKENS` | 2500 | 500–8000 | Estimated tokens of sentences in one model call. |
| `MAX_MODEL_CALLS` | 200 | 1–500 | Most batches. Sentences beyond them are not read, and the answer says so. |
| `QUICK_PASSAGES` | 40 | 5–200 | Best-ranked passages that the quick version reads. |
| `MAX_LISTED` | 100 | 10–1000 | Most sentences listed with a citation. The counts include all. |
| `CONFIRMATION` | `when_large` | `always`, `when_large`, `never` | When to show the plan and ask first. |
| `LARGE_BATCHES` | 3 | 0–100 | With `when_large`, plans with more batches than this ask first. |

## Internal values

Only the tool uses these values; a project cannot change them.

| Value | Default | Range | Meaning |
| --- | --- | --- | --- |
| `HEURISTICS.MIN_WORDS` | 4 | 1–100 | Fewest words of a sentence. |
| `ESTIMATES.TOPIC_REPLY_TOKENS` | 128 | 1–100000 | Longest reply of the router model that names the topic. This is a real limit, not an estimate. |
| `ESTIMATES.SENTENCE_NUMBER_TOKENS` | 2 | 0–100000 | Tokens that the number of a sentence adds, when sentences are put into batches. |
| `ESTIMATES.JUDGE_PROMPT_TOKENS` | 150 | 0–100000 | Expected tokens of the instructions in each call. |
| `ESTIMATES.JUDGE_REPLY_ESTIMATE_TOKENS` | 15 | 0–100000 | Expected tokens of a reply. |
| `MODEL_CALLS.THINKING` | `off` | `inherit`, `on`, `off` | Whether the model may [think](../../../docs/tool_packages.md#internal-thinking-policy) before it judges. |

The [speeds of the model](../../../docs/tool_packages.md#asking-before-a-run)
are the same in all tools.
