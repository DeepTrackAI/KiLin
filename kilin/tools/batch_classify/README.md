# `batch_classify`

Finds every mention of a word, name or phrase and sorts the mentions into
groups: "Which mentions of Python are the authors' own code, and which are
citations?" Code finds and counts the mentions; the answering model only
chooses a group for each. So a mention that it skips or invents cannot change
the counts unnoticed.

## How it works

1. The mentions are found as in
   [`scan_and_list`](../scan_and_list/README.md#how-it-works): the same terms,
   files and rules.
2. The groups come from the setting `CATEGORIES`. Without it, the router model
   proposes two to six groups from the question. There is always one more,
   `unclear`. If no groups can be made out, the answer asks for them.
3. The plan shows the groups, the number of mentions and of model calls, and
   the expected time. See
   [Asking before a run](../../../docs/tool_packages.md#asking-before-a-run).
   The quick version sorts one batch, taken in turn from all files, and says
   that its counts are those of a sample.
4. The model gets the mentions in batches, with the lines around them, and
   answers with a group and a short reason for each. Only numbers of the batch
   and existing groups are accepted. For mentions without a valid group it is
   asked once more, in smaller batches; what is still missing is reported as
   not classified.
5. The answer has the number of mentions in each group, and lists them with
   their reasons and places,
   [shown as there](../scan_and_list/README.md#how-it-works). It says what was
   read, and names the files without searchable text.

The replies have the same form for every mention, so the model is not
[stopped for repeating itself](../../../docs/model_management.md#repetition-detection).
A batch whose reply is incomplete stays unclassified and is not asked again.
The other batches go on, and the result is
[partial](../../../docs/answering_pipeline.md#independent-work-and-partial-results).

## Settings

A project type or a project can change these values
([which one counts](../../../docs/tool_packages.md#configuration-precedence)).
See also
[Settings that several tools have](../../../docs/tool_packages.md#settings-that-several-tools-have).

| Setting | Default | Range | Meaning |
| --- | --- | --- | --- |
| `CASE_SENSITIVE` | `false` | `true`, `false` | Whether upper and lower case must always match, also if the question does not say so. |
| `WHOLE_WORDS` | `true` | `true`, `false` | Whether a term has to be a whole word. |
| `CONTEXT_LINES` | 2 | 0–5 | Lines before and after a mention that the model reads. |
| `MAX_LISTED` | 100 | 1–1000 | Most mentions listed with a citation. The counts include all. |
| `CATEGORIES` | none | 2–8 names of up to 40 characters | Fixed groups. An empty list lets the router model propose them. |
| `BATCH_TOKENS` | 2500 | 500–8000 | Estimated tokens of mentions in one model call. |
| `MAX_MODEL_CALLS` | 30 | 1–200 | Most batches. Mentions beyond them are reported as not classified. Asking again for missing groups does not count. |
| `CONFIRMATION` | `when_large` | `always`, `when_large`, `never` | When to show the plan and ask first. |
| `LARGE_BATCHES` | 2 | 0–100 | With `when_large`, plans with more model calls than this ask first. |

## Internal values

Only the tool uses these values; a project cannot change them.

| Value | Default | Range | Meaning |
| --- | --- | --- | --- |
| `ESTIMATES.REPLY_TOKENS_PER_ITEM` | 25 | 0–100000 | Expected tokens of the reply for one mention. |
| `ESTIMATES.PROMPT_OVERHEAD_TOKENS` | 350 | 0–100000 | Expected tokens of the instructions in each call. |
| `ESTIMATES.RETRY_GROUP` | 8 | 1–10000 | Most mentions in a call that asks again for missing groups. This is a real limit, not an estimate. |
| `MODEL_CALLS.THINKING` | `off` | `inherit`, `on`, `off` | Whether the model may [think](../../../docs/tool_packages.md#internal-thinking-policy) before it chooses groups. |

The [speeds of the model](../../../docs/tool_packages.md#asking-before-a-run)
are the same in all tools.
