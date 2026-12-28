# `filter_results`

Narrows down what an earlier answer listed: "Among those 7, how many are about
XYZ 2?", "Of these sentences, which discuss limitations?" It judges the
mentions, sentences or passages of the earlier answer, and searches nothing.

## How it works

1. The items are those that the earlier turn cited. The turn is the one that
   the question points back to, otherwise the newest one with evidence.
2. The answering model gets the items in batches and answers with the numbers
   of those that match, or with `NONE`. Numbers that are not in the batch are
   ignored.
3. The answer lists the matching items with their files and lines. They are
   copied, not written again, and the answer names the turn they are from.

A batch whose reply is incomplete, or has neither a valid number nor `NONE`, is
not judged. Only `NONE` means that nothing matches. The answer names such a
batch, the others go on, and the result is
[partial](../../../docs/answering_pipeline.md#independent-work-and-partial-results).

## Limits

The items are those saved with the earlier answer. The tool does not check
whether the files have changed since.

## Settings

A project type or a project can change these values
([which one counts](../../../docs/tool_packages.md#configuration-precedence)).

| Setting | Default | Range | Meaning |
| --- | --- | --- | --- |
| `BATCH_TOKENS` | 2500 | 500–8000 | Estimated tokens of items in one model call. |
| `ITEM_CHARACTERS` | 400 | 100–2000 | Longest text of an item, for the model and in the answer. The evidence keeps the whole text. |

## Internal values

Only the tool uses these values; a project cannot change them.

| Value | Default | Range | Meaning |
| --- | --- | --- | --- |
| `ESTIMATES.ITEM_NUMBER_TOKENS` | 4 | 0–100000 | Tokens that the number of an item adds, when items are put into batches. |
| `MODEL_CALLS.THINKING` | `off` | `inherit`, `on`, `off` | Whether the model may [think](../../../docs/tool_packages.md#internal-thinking-policy) before it judges. |
