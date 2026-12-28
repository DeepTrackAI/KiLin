# `suggest_reference`

Finds papers of the project that could be cited for a statement: "Suggest a
reference for: anomalous diffusion is common in living cells", "Which paper
should I cite for BRAPH2?" The papers are found by a search; the answering
model then judges each one from its passages, in the same way as
[`reference_check`](../reference_check/README.md#checking-the-claims).

## How it works

1. **The statement.** It is the text in quotes or after a colon. Otherwise the
   router model copies it out of the question; the copy is used only if most of
   its words stand in the question, and if not, the whole question is the
   statement. If the statement has fewer than `STATEMENT.MIN_WORDS` words, the
   answer asks to write it.
2. **The papers.** With the setting `DISCOVERY_STRATEGY` = `hybrid`, the
   passages of all papers are ranked, and a paper counts by its best one. With
   `source_first`, the papers themselves are ranked, also by the source cards
   of scientific papers. The best `FILES` papers are kept. A paper that has the
   statement word for word is kept as well: it need not be the user's own
   draft.
3. **The plan** shows how many papers will be judged. See
   [Asking before a run](../../../docs/tool_packages.md#asking-before-a-run).
   The quick version judges only the best `QUICK_FILES` papers.
4. **The judgment.** For each paper, the model gets the passages closest to the
   statement and gives a [verdict](../reference_check/README.md#verdicts), the
   sentence that it rests on, and a critical comment. It is told that a paper
   that repeats the statement with a citation is not its source: this is at
   most partial support, and the original is elsewhere. Code checks the quote
   and [rates](../reference_check/README.md#rating) the paper. A file without
   searchable text needs no model call and is reported as such.
5. **The answer** has the papers that support the statement fully or in part
   first, the best ones first in each group, with the check of the quote, the
   rating and the comment. The confirmed quotes are its evidence. Then come the
   papers **to check**: the model says that they support the statement, but its
   quote was not found, was too short to check or is missing. Papers that only
   give background are listed separately, and all others without stars.

### The paper for a name

"Which paper should I cite for BRAPH2?" or "the reference for TrackMate" asks
for the paper that introduces a software, a method or a dataset. Such a
question becomes the statement "BRAPH2 (BRAPH 2) was introduced (first
presented) in this work", with both spellings of a version number, so that
papers that only use it are not suggested. It is recognized without a model if
the name has at most four words, each with a capital letter or a digit, or next
to a word such as "software" or "dataset". Other wordings and names in
lowercase ("the braph toolbox", "scikit-learn") are left to the router model.
Its answer counts only if the name stands in the question and looks like one:
with a capital letter, a digit or a hyphen, or with a word such as "toolbox" in
the question. A topic such as "anomalous diffusion" stays a statement.

## Limits

- Only the files of the project are searched. If none supports the statement,
  the answer says so.
- A paper is judged from a few passages, and the verdict of the model can be
  wrong. It tells where to look.
- Only papers that stand on their own are suggested, never a bibliography file:
  an entry there is no evidence from the paper itself. Passages of
  [linked files](../../../docs/tool_packages.md#roles-and-linked-files) can
  support a paper if the settings permit it, and are cited with their own file.
- If the judgment of a paper cannot be completed, this says nothing against the
  paper. It is listed as incomplete, the others go on, and the result is
  [partial](../../../docs/answering_pipeline.md#independent-work-and-partial-results).

## Settings

A project type or a project can change these values
([which one counts](../../../docs/tool_packages.md#configuration-precedence)).
See also
[Settings that several tools have](../../../docs/tool_packages.md#settings-that-several-tools-have).

| Setting | Default | Range | Meaning |
| --- | --- | --- | --- |
| `FILES` | 5 | 1–20 | Most papers judged. |
| `PASSAGES` | 4 | 1–20 | Most passages read of each paper. |
| `PASSAGE_TOKENS` | 4000 | 300–16000 | Most estimated tokens of these passages. The best one is always read. |
| `QUICK_FILES` | 2 | 1–20 | Papers that the quick version judges. |
| `CONFIRMATION` | `when_large` | `always`, `when_large`, `never` | When to show the plan and ask first. |
| `LARGE_BATCHES` | 5 | 0–1000 | With `when_large`, plans with more papers than this ask first. |
| `DISCOVERY_STRATEGY` | `hybrid` | `hybrid`, `source_first` | How the papers are found. |
| `DISCOVERY_TOKENS` | 8000 | 300–16000 | Most estimated tokens of the passages that `source_first` compares. |
| `CANDIDATE_ROLES` | none | roles | Roles that a suggested paper may have; an empty list permits all. |
| `EVIDENCE_ROLES` | none | roles | Roles that files linked to it may have; an empty list permits all. |
| `RELATED_EVIDENCE` | none | relations | Relations of the linked files that can support the statement too; an empty list uses only the paper. |

## Internal values

Only the tool uses these values; a project cannot change them.

| Value | Default | Range | Meaning |
| --- | --- | --- | --- |
| `STATEMENT.MIN_WORDS` | 4 | 1–100 | Fewest words of a statement. |
| `STATEMENT.ROUTER_TOKENS` | 256 | 20–2000 | Longest reply of the router model that copies the statement. |
| `STATEMENT.ROUTER_WORD_SHARE` | 0.8 | 0–1 | Least share of its words that stand in the question. |
| `ESTIMATES.PROMPT_OVERHEAD_TOKENS` | 450 | 0–100000 | Expected tokens of the instructions for a paper. |
| `ESTIMATES.JUDGE_REPLY_TOKENS` | 256 | 1–131072 | Expected tokens of a judgment. |
| `ESTIMATES.REPLY_SHARE` | 0.6 | 0–1 | Share of these tokens that a judgment uses on average. |
| `MODEL_CALLS.THINKING` | `inherit` | `inherit`, `on`, `off` | Whether the model may [think](../../../docs/tool_packages.md#internal-thinking-policy) before it judges. |

The [speeds of the model](../../../docs/tool_packages.md#asking-before-a-run)
are the same in all tools.
