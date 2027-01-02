# `scan_and_list`

Lists and counts every place where a word, name or phrase stands: "List all
mentions of transfer learning", "How many times does the Smith paper say MRI?"
A search shows only the best passages. This tool reads every indexed line, and
counts without a model.

In the project types Literature and Code, a question that asks how often a word
in quotes is written always gets here: "How often does the diary mention
“fog”?" For the others, the router chooses the tool.

## How it works

1. The router model names the terms, and the document if the question has one.
   Both are accepted only if they stand in the user's own words. Terms in
   quotes are taken as they are. A question without a term ("list every mention
   of it") gets it from the earlier questions. If there is none either, the
   answer asks to put the words in quotes.
2. The files are chosen:
   [which files a search reads](../../../docs/tool_packages.md#which-files-a-search-reads).
3. The text is searched for the words as they stand in the question. Upper and
   lower case may differ, unless the project type or the question wants them as
   they are: "every exact occurrence of Ebb", "case-sensitive", "in capitals".
   For a name without capitals, "exact" does not say so, because a sentence can
   begin with it. Signs that people
   [type in another way](../../../docs/pdf_signs.md#signs-that-people-type-in-another-way)
   may differ too: "Alzheimer's" also finds "Alzheimer’s". A word can be divided
   at the end of a line. An underscore or a hyphen at an end belongs to the
   name, and a minus to its number: "_xyz" does not find "xyz", and "-0.4" does
   not find "0.4". A place in two overlapping passages counts once.
4. With other spaces, hyphens or underscores, it is another spelling: for
   "XYZ2", "XYZ 2" and "xyz-2" are not counted. If upper and lower case must
   match, other capitals are one too. The answer names them, with how often they
   occur, so that the user can ask for them too.
5. The answer has the number of mentions for each file and each term, lists the
   mentions, and says what was read. Each mention cites its exact lines.

How a mention is shown depends on where it stands:

- **In code**, as its line, sign by sign, also in a block of code in a Markdown
  file. A long line is cut on both sides of the mention.
- **In a text**, in bold type with the words around it. Code and bold type
  around it are not cut in the middle. A number in square brackets gets round
  ones, because the chat would take "[3]" for a source of the answer.

A list of more than 20 mentions can be saved as a Markdown file in `outputs/`;
the chat then keeps the counts. The saved file has no citation numbers, because
they mean something only in the chat. If the user does not save it, the chat
shows at most 20 mentions. Where nobody can be asked, as in a notebook, it
shows up to `MAX_LISTED`.

## Limits

Synonyms and other wordings are not found; for these, see
[`find_passages`](../find_passages/README.md). Selected files without
searchable text, such as a scanned PDF without text recognition, are named in
the answer.

## Settings

A project type or a project can change these values
([which one counts](../../../docs/tool_packages.md#configuration-precedence)).

| Setting | Default | Range | Meaning |
| --- | --- | --- | --- |
| `CASE_SENSITIVE` | `false` | `true`, `false` | Whether upper and lower case must always match, also if the question does not say so. |
| `WHOLE_WORDS` | `true` | `true`, `false` | Whether a term has to be a whole word. Otherwise "cell" is also found in "cells" and "excellent". |
| `CONTEXT_LINES` | 1 | 0–5 | Lines before and after a mention that its citation shows too. |
| `MAX_LISTED` | 100 | 1–1000 | Most mentions listed with a citation. The counts include all. |

## Internal values

Only the tool uses these values; a project cannot change them.

| Value | Default | Range | Meaning |
| --- | --- | --- | --- |
| `HEURISTICS.UNSEARCHABLE_EXAMPLES` | 5 | 0–100 | Most files without searchable text that the answer names; the others are counted. |
