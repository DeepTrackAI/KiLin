# Languages

KíLín recognizes many things by their words: what a message asks for, which
document it means, where the references of a paper begin. It also writes some
answers without a model, and the texts around those of the model. All of this was
made for English. The words and the texts stand in files of their own, so that
another language can be added without a change of the code. English is the only
language so far, and nothing in the app chooses one.

## Where the words are

| What | Where |
| --- | --- |
| Words and texts of the core and of what the tools share | [`kilin/languages/en/`](../kilin/languages/en/), one file for each subject. Its `__init__.py` lists them. |
| Words and texts of one tool | `languages/en.py` in the folder of the tool. A plugin can have such a folder as well, but `kilin.languages`, which chooses the language, is not part of the [plugin API](PLUGIN_API.md) yet. |
| Shortcuts, cues and example questions of the intents | The JSON file of the [project type](PROJECT_TYPE_SCHEMA.md) |
| Common words that do not count when questions are compared, words that the writing check marks | `defaults.json` of the core and of the tools, see [packaged defaults](package_defaults.md) |
| Text of the app | `kilin/gui/`, and in the code of the tools (see [below](#outside-these-files)) |

A file with words has no logic: only patterns, lists, tables and texts. The
comment above each of them tells what it is for, with an example.

Messages and documents each have their own language, because a user can ask in
one language about papers in another one:

- `MESSAGES`: what users write, and what KíLín answers without a model;
- `DOCUMENTS`: the text of papers and other sources, and what is quoted from
  them.

```text
a module asks for          one constant chooses       and the words are in

MESSAGES.about_chat  ───►  MESSAGE_LANGUAGE    ───►   kilin/languages/en/
(what users write)         = "en"                     about_chat.py

DOCUMENTS.papers     ───►  DOCUMENT_LANGUAGE   ───►   kilin/languages/en/
(text of papers)           = "en"                     papers.py

MESSAGES of a tool   ───►  MESSAGE_LANGUAGE    ───►   kilin/tools/find_fact/
(such as find_fact)        = "en"                     languages/en.py
```

Both constants are in `kilin/languages/__init__.py`. A module names the file
that it uses once and takes everything from there:

```python
from kilin.languages import MESSAGES, counted

_WORDS: Final = MESSAGES.about_chat
_TEXTS: Final = MESSAGES.chat_answers

if _WORDS.SUMMARY.search(message):
    title = _TEXTS.TITLES["summary"].format(place=_TEXTS.PLACES["chat"])
    questions = counted(3, _TEXTS.QUESTIONS)  # "3 questions"
```

New wording goes into such a file as well, not between the code. A text is a whole
sentence with places to fill in, such as `{name}`. It is not put together from
parts, because other languages have another word order.

## Add a language

The steps for Swedish, `sv`:

1. Copy `kilin/languages/en/` to `kilin/languages/sv/`, and `languages/en.py` of
   each tool to `languages/sv.py`. Change `en` to `sv` in the examples at the top
   of the files. A tool that does not have the language uses its English words.
2. Translate each constant. The names stay as they are. A name with an underscore
   is a part of the patterns below it; another language can have other parts.
   Named groups such as `(?P<topic>…)`, places to fill in such as `{place}` and
   the keys of tables stay as well, because the code uses them. In a table of
   numbers and in one with `WORDS` at the end of its name, the keys are words and
   the values stay. What a text calls by its title in the app, such as **Remember
   this**, keeps this title as long as the app is in English.
3. Some patterns read what KíLín wrote before: a request such as "rephrase line
   12" finds the line in the answer of a writing check. Their comments say so.
   Translate the pattern and the text together.
4. Add the language to `_LANGUAGES` in `kilin/languages/__init__.py` and in the
   `languages/__init__.py` of the tools.
5. Run `python -m pytest tests/kilin/languages`. It lists every name that is
   missing or has another form (`differences()` in
   `kilin/languages/completeness.py`).
6. Set `MESSAGE_LANGUAGE`, `DOCUMENT_LANGUAGE` or both in
   `kilin/languages/__init__.py`, and try real messages and documents. Write tests
   with them: whether a pattern recognizes the right messages is not checked by
   step 5.

## Outside these files

This is still in the code, because it needs a decision or more than other words:

- **Prompts are in English** in every language. Models follow them in English,
  and answer in the language of the question. The words that a prompt asks for in
  the reply, such as `VERDICT: supported` or "not reported", and the problems that
  a checked section is sent back with belong to the prompts.
- **What the app shows while KíLín works**: the steps ("Reading the references and
  citations"), plans, questions with buttons, and errors. They should get their
  language together with the app.
- **Short summaries** of the answers without a model, such as "Outline of this
  chat: listed from the saved questions." They go into the prompts of later
  questions. The app shows them beside the answer as well.
- **KíLín's own labels** for places and names, such as "Page 3", "Stamp on pages
  1 to 12", "Extracted lines", "Branch 2" and "Attached files:". Saved chats have
  them, and the code reads them again.
- **The choice holds for the whole program.** To choose a language for each
  project or chat, the functions would have to get the words as an argument. All
  places begin with `_WORDS.`, `_TEXTS.` or a similar name and are easy to find.
- **Two forms for a number.** `counted()` knows a text for one thing and a text for
  several. Some languages have more.
- **Rules of English grammar.** A few functions compare words without their
  endings: "epochs" with "epoch", "aims" with "aimed". For another language they
  need other rules, or none:

  | Function | What it does |
  | --- | --- |
  | `_singular()` in `kilin/answering.py` | Compares the terms of two questions |
  | `_stem()` in `kilin/topic_turns.py` | Finds earlier questions about a topic |
  | `_word_forms()` in `kilin/retrievals/context_expansion.py` | Finds functions by the words of their names |
  | `_words()` in `kilin/tools/show_source/tool.py` | Chooses the sentence that is meant |
  | `_words()` in `kilin/tools/writing_check/_scope.py` | Finds a section by its title |
  | `option_rejection()` in `kilin/tools/writing_check/_followup.py` | Counts the new words of a rewrite |
  | `_spelling_forms()` in `kilin/tools/writing_check/_checks.py` | Forms the pairs of US and UK spelling |
  | `_action_forms()` in `kilin/tools/project_summary/_mapping.py` | Finds the action of a condition |
  | `topic_stems()` in `kilin/tools/project_summary/_facts.py` | Compares a statement with its source |

## Related

[The chat itself](about_the_chat.md),
[Project-type schema](PROJECT_TYPE_SCHEMA.md),
[Packaged defaults](package_defaults.md), [Tool packages](tool_packages.md).
