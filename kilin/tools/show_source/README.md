# `show_source`

Shows the exact text behind an earlier answer, and explains it if the question
wants more than to see it: "Show me that sentence", "Where exactly does it say
that?", "What is that passage talking about?" It works on what the earlier
answer cited, and searches nothing else.

## How it works

1. Mostly, the last answer with sources is meant: "Show me that line." The
   router can name an older one. It is taken if the question says so ("your
   first answer"), or if it is about something that only stands there: "the
   line on the roof".
2. The passages that this answer cites are shown. If some of them, or the names
   of their files, have a word that tells what the question is about ("roof"),
   only these. If there are more than `MAX_PASSAGES`, the words that they share
   with the question and the earlier answer decide. Rare words count most. If
   the answer cites nothing, the passage with the best words is shown. The same
   words tell which sentence of a passage is meant.
3. Each passage is looked up in the index, by its file, its place and its text.
   The meant sentence is marked and shown with the sentences before and after
   it, also across passages. It is shown whole, even if the answer cites only
   some of its lines. A row of a table is a sentence of its own; rows are shown
   below each other, under the header of their columns. Code has no sentences: a
   passage of code is shown as a block with all of its lines, as they stand in
   the file, without what is before and after it.
4. If the question only asks to see the text ("Show me that line."), this is
   all, and no model is asked. Otherwise the model explains the shown text in
   one to three sentences, from this text only, or answers what the question
   wants to know about it. It gets the instructions of the project and of the
   intent, and what the user wishes for answers, such as their language. It
   does not get what the user has settled in the conversation: the explanation
   says what the source says.

A text is shown word for word, with its lines joined. Some signs of the file
would change how the answer looks or what it says:

- The sign of a heading at the beginning is left out. It would make a heading
  of the whole quotation.
- A block of code in such a text becomes code inside of the line, without the
  name of its language. If only one end of the block is shown, its marks are
  left out.
- Quotation marks and accents of a LaTeX file are shown as they are printed. In
  Markdown, their "`" would begin code. Commands stay.
- The numbers that the file cites with get round brackets: "(7)" for "[7]". The
  chat would link them to the passages of this answer. Brackets stay in code
  and in formulas, and where they belong to something else, as in `x[1]`,
  "in [0, 1]" and "[2008]". Text that writes about such brackets, for example
  about a style of citations, also gets round ones.

The prompt marks the meant sentence with `>>` and `<<`. If the model copies a
sentence with these marks, the explanation is shown without them. If it copies
nothing but the passage, there is no explanation: the passage stands above.

If the index no longer has a passage at its place, the text that was saved with
the earlier answer is shown on its own, and the answer says so. Code that only
stands in other lines now gets their numbers. If no sentence
shares a word with the question or the earlier answer, the whole passage is
shown without a marked sentence.

If the explanation cannot be completed, the passages are shown all the same,
and the result is partial.

## Limits

The passages are compared with the index, not with the files themselves.

## Settings

A project type or a project can change these values
([which one counts](../../../docs/tool_packages.md#configuration-precedence)).

| Setting | Default | Range | Meaning |
| --- | --- | --- | --- |
| `CONTEXT_SENTENCES` | 2 | 0–10 | Sentences shown before and after the meant one. |
| `MAX_PASSAGES` | 3 | 1–10 | Most cited passages shown. |

## Internal values

Only the tool uses these values; a project cannot change them.

| Value | Default | Range | Meaning |
| --- | --- | --- | --- |
| `HEURISTICS.MIN_WORDS` | 4 | 1–100 | Fewest words of a sentence, when the passages are divided into sentences. |
| `MODEL_CALLS.THINKING` | `inherit` | `inherit`, `on`, `off` | Whether the model may [think](../../../docs/tool_packages.md#internal-thinking-policy) before the explanation. |
