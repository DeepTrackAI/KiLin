# Languages

KíLín recognizes many things by their words: what a message asks for, which
document it means, where the references of a paper begin. It also gives some
answers without a model. All of this was made for English. The words and the
answers stand in files of their own, so that another language can be added
without a change of the code. English is the only language so far, and
nothing in the app chooses one.

## Where the words are

| What | Where |
| --- | --- |
| Words of the core and of what the tools share | [`kilin/languages/en/`](../kilin/languages/en/), one file for each subject. Its `__init__.py` lists them. |
| Words of one tool | `languages/en.py` in the folder of the tool. A plugin can do the same. |
| Shortcuts and cues of the intents | The JSON file of the [project type](PROJECT_TYPE_SCHEMA.md) |
| Common words that searches ignore | `COMMON_WORDS` in the [packaged defaults](package_defaults.md) |
| Text of the app | `kilin/gui/` |

A file with words has no logic: only patterns, lists, tables and texts. The
comment above each of them tells what it is for, with an example.

Messages and documents each have their own language, because a user can ask in
one language about papers in another one:

- `MESSAGES`: what users write, and what KíLín answers without a model;
- `DOCUMENTS`: the text of papers and other sources, and what is quoted from
  them.

A module names the file that it uses once and takes everything from there:

```python
from kilin.languages import MESSAGES

_WORDS: Final = MESSAGES.about_chat

if _WORDS.SUMMARY.search(message):
    ...
```

New wording goes into such a file as well, not between the code.

## Add a language

The steps for Swedish, `sv`:

1. Copy `kilin/languages/en/` to `kilin/languages/sv/`, and `languages/en.py` of
   each tool to `languages/sv.py`. A tool that does not have the language uses
   its English words.
2. Translate each constant. The names stay as they are. A name with an underscore
   is a part of the patterns below it; another language can have other parts.
   Named groups such as `(?P<topic>…)`, places to fill in such as `{place}` and
   the keys of tables stay as well, because the code uses them. In a table of
   numbers and in one with `WORDS` at the end of its name, the keys are words and
   the values stay.
3. Add the language to `_LANGUAGES` in `kilin/languages/__init__.py` and in the
   `languages/__init__.py` of the tools.
4. Run `python -m pytest tests/kilin/languages`. It lists every name that is
   missing or has another form (`differences()` in
   `kilin/languages/completeness.py`).
5. Set `MESSAGE_LANGUAGE`, `DOCUMENT_LANGUAGE` or both in
   `kilin/languages/__init__.py`, and try real messages and documents. Write tests
   with them: whether a pattern recognizes the right messages is not checked by
   step 4.

## Outside these files

- **Prompts are in English** in every language. Models follow them in English,
  and answer in the language of the question.
- **The choice holds for the whole program.** To choose a language for each
  project or chat, the functions would have to get the words as an argument. All
  places begin with `_WORDS.` or a similar name and are easy to find.
