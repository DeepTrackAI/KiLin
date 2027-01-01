# The chat itself: outline, overview, questions, and what is remembered

KíLín can look at a conversation as well as at the documents: it tells what the
chat or the project was about, answers questions about what was said, and keeps
what the user asks it to remember. **All of this comes from the saved turns and
the user's own words, without a model.** Only the answers that follow a
remembered entry are written by one.

| The user wants to | Section | In the app |
| --- | --- | --- |
| See the topics and results of a chat | [Outline](#outline-of-a-conversation) | **Outline** in the side panels |
| See all chats of a project | [Overview](#overview-of-a-project) | The list icon next to **Conversations** |
| Ask what was said or decided | [Questions about the chat](#questions-about-the-chat) | An ordinary message |
| Have something followed from now on | [What is remembered](#what-is-remembered) | An ordinary message, or **Remember this** |

How it looks is in the
[README of the interface](../kilin/gui/README.md#outline-questions-about-the-chat-and-overview),
and how a message gets here in
[Which way a message takes](answering_pipeline.md#which-way-a-message-takes). The
search in earlier messages is another matter: [Conversation memory](conversation_memory.md).

## Outline of a conversation

`RAGSession.outline()` tells what the active conversation was about: its topics,
the questions of each topic, and one sentence on what came out of each of them.
`outline_conversation()` in `kilin/conversation_outline.py` does the same with the
saved turns of any conversation, for example of one that is not loaded.

```python
for topic in session.outline().topics:
    print(topic.title)
    for entry in topic.entries:
        print("  ", entry.number, entry.question, "→", entry.result)
```

An outline is calculated each time. **It calls no model, saves nothing and only
quotes:** the title of a topic is its first question, and the sentence is the one
that was saved with the answer for the router.

- **Topics** follow the related turns that the routing saved. A question belongs to
  the topic of the latest one. If there is none and the wording points back
  (`refers_back()`), it belongs to the question before it. Otherwise it opens a
  topic.
- **Left out** are turns with a disliked message or one that is excluded from the
  memory, answers that were replaced by a regenerated one, small talk, and
  questions about KíLín or [about the chat](#questions-about-the-chat) itself.
  `left_out` has their numbers. A turn that the user
  rejected still connects its topic, and the next question becomes the title.
- **`remembered`** has [what KíLín remembers](#what-is-remembered) in the conversation,
  each entry with the position of its turn, or 0 if it was said in another one.
  `outline_conversation()` needs the content of `RememberedStore` for it.
- **`confirmed`** has the turns in which KíLín only confirmed such an entry, as long as it
  holds; the others are in `forgotten`. They belong to no topic.
- **`not_found`:** the answer says that the documents do not state it. The usual
  English wordings are recognized in the first sentence and in the saved one, for
  direct answers, `find_fact` and `batch_review`, if the message asks something.
- **`unanswered`:** the answer was not completed. What the user only states ("We use
  the 532 nm laser.") is never open: it stands there without a result.
- **`told`** marks a message that KíLín only took
  [note](answering_pipeline.md#what-the-user-only-tells) of.

The numbers are positions in the saved conversation, so a branch has the same
numbers and identities for the turns that it shares. An example with two topics:

```text
Turn  Question                  Goes on from   Outline
1     How deep is the lake?     -              How deep is the lake?
2     And at the harbour?       1, its words     1  21 m at its deepest place.
3     Which boat do we take?    -                2  Not found in the documents
4     Thanks!                   small talk       5  Yes, down to 18 m.
5     Can we dive there?        1, the router  Which boat do we take?
                                                 3  The plan names the Vega.
```

`entry.outcome` is what a page shows for a question: its result, "Not found in the
documents" or "No complete answer". The text is without Markdown, which only the
beginning of an answer has. `markdown()` writes the whole outline as a list to copy.

## Overview of a project

`outline_project(directory)` in `kilin/project_overview.py` puts the outlines of all
saved chats next to each other. It needs no session and no model, and it reads the
conversation files without a lock, so it also works while an answer is generated.

```python
overview = kilin.outline_project("/path/to/project")
for chat in overview.chats:
    print(chat.name, chat.last_question, chat.outline.questions)
```

- **Chats:** all that are not deleted and have a saved question, those that changed last
  first, or in the given `order`. A file that is invalid is left out, as in the list of
  chats.
- **Branches:** turns that several chats share count once. They belong to the oldest of
  these chats, which is the original. A branch has only its own questions, and `continues`
  names the chat and the question that they go on from:

  ```text
  Chat A, the original       1 --- 2 --- 3 --- 4
  Chat B, a branch after 2   1 --- 2 --- 3b -- 4b

  Overview                   A: 1  2  3  4      B: 3b 4b, continues A after 2
  With A deleted or left out                    B: 1  2  3b 4b
  ```

- **Kept out:** the user can keep a chat out of the overview
  ([where this is saved](conversation_memory.md#chats-kept-out-of-the-overview)). It is
  then only named in `kept_out`. If a branch shares turns with it, or with a deleted
  chat, the branch lists them itself.
- **Always remembered:** `remembered` has the entries for the whole project, each with the
  chat that lists its turn. The outline of a chat has those that hold only there; an entry
  of a shared turn belongs to the same chat as the turn.
- **`not_found()`** lists the questions that the documents do not answer, with their
  chats. `markdown()` writes the overview as a text to copy, without the chats that are
  kept out.

## Questions about the chat

"What did we decide about the laser?", "What have we discussed?", "What is still
open?" and "Summarize this conversation." ask for what was said, not for what the
documents say. `ask()` answers them with the saved turns, before the routing:
**without a model, without a document search, and with a last line that says so.**

- **Recognized by the wording**, in [English](languages.md): `about_chat()` in
  `kilin/about_chat.py` needs "we", "I" or "you" with a verb of talking or deciding, a
  word for the talk itself ("our discussion", "this chat"), or a fixed wording.
  Questions about a text, the authors or a measurement stay ordinary ones. So does a
  message that also asks for something else, and one that an intent of the project type
  recognizes by a shortcut or cue.
- **A topic:** the turns in which it came up are quoted, at most six, oldest first. The
  user's words come first and in full (from 600 characters on, their beginning and the
  part about the topic), then KíLín's answer without its citations. Of an answer with
  more than 600 characters, or with a table, a title, code or a quote, only the sentence
  that was saved with it is shown, and below a statement of the user only what a file
  says about it. `choose_turns()` in `kilin/topic_turns.py` finds the turns by the words
  of the topic, also in another form ("heating" and "heat"), by the relations that the
  routing saved, and by values that stand with the topic in an answer and that the user
  went on with. The words of an incomplete answer and the numbers of citations do not
  count. Of a topic with several words, a part is enough, unless one turn has them all.
  Then questions with only some of them are left out ("Test the pump." for "paint
  tests"). What the user told stays.
- **What the user told later** follows as a list if something that the user
  [only told](answering_pipeline.md#what-the-user-only-tells) is quoted: "No, we take the
  big one after all." changes it without naming the topic. These are all later statements
  of the same chat, at most the last six.
- **Several topics** in one question, divided by "and", "or", "as well as" or commas
  ("the laser or the camera"), are looked for one by one, and the quotes stand in one
  list. Words that stand in the chat as the question has them ("black and white paint")
  are one topic.
- **A topic that nobody has mentioned** is named: "“camera” did not come up in the chats
  of this project." Nothing else is done about it: no model answers, and the documents
  are not searched. If it stands only in what is not quoted, such as disliked turns and
  incomplete answers, the answer says this.
- **"What have we discussed?"** lists the topics of the outline by their questions, and
  below them what the user
  [only told](answering_pipeline.md#what-the-user-only-tells). **"What is still open?"**
  lists the questions without an answer, and **"Summarize this conversation."** the whole
  outline. Each list has at most 60 lines, the latest ones.
- **"What did I ask you to remember?"** lists
  [what KíLín always remembers](#what-is-remembered) there, in the user's words, or says
  that there is nothing yet and how to do it. **"What do you remember about the laser?"**
  gives the entries about the laser, then the quotes. A summary begins with the entries.
- **"What have we decided?"** lists these entries, unless they are only wishes about the
  answers, and then everything that the user
  [only told](answering_pipeline.md#what-the-user-only-tells), oldest first. In a project
  they stand by chat, and the chat that changed last comes at the end, so that a later
  decision stands below an earlier one. What KíLín remembers has the same order. KíLín
  does not judge which of these messages are decisions. Without any, the answer says
  that no decision is noted.
- **Which chats:** "we" means the chat in which the question is asked. Other chats are
  used if the question names them or the project, if this chat does not mention the
  topic, or if it has no questions yet. The answer says which ones it shows. Chats that
  are kept out of the overview are only used in themselves.
- **Answered like any other question** are those that want a length or form ("in two
  sentences"). So is "What have we decided?" in a project type without notes, such as
  creative brainstorming, if nothing is remembered there: what was decided stands in the
  chat, and the model reads it there.

`ask(question, from_documents=True)` answers such a question from the documents
instead, as a turn of its own. The quotes do not count as an earlier answer to it.

The turn is saved with the intent `about_the_chat`, which no project type has, and with

- `about_chat`: the `kind` of the question, `where` the answer looked (`chat`,
  `other_chats` or `project`), and the `topic`;
- `chat_references`: for each quote or list item, in order, the `conversation_id`,
  `turn_uuid` and `number` of its turn, and for a quote its `timestamp`. The text itself
  has no dates. What KíLín always remembers has `remembered`, and no chat and position if
  its chat is deleted or kept out. What else the user told has `told` in a list.

Such a turn is neither listed in outlines nor quoted again nor kept in the conversation
memory, and regenerating it would give the same answer. The next question sees it like
any other turn ("And why?").

## What is remembered

"From now on, all lengths are in micrometres.", "Remember that the boat is in Vadstena."
and "In this project, a pass means three calls." are meant for more than one answer.
KíLín keeps such sentences, word for word, for the chat or the project.

- **Recognized by the wording**, in [English](languages.md): `to_remember()` in
  `kilin/to_remember.py` finds sentences with "remember", "from now on", "always" or
  "never" at their beginning, "in this chat" or "in this project" with a statement or a
  wish, "we decided", and wishes about all answers ("Keep every answer below 40
  words."). A statement alone ("We use the 532 nm laser.") is not enough; it gets
  [a short note](answering_pipeline.md#what-the-user-only-tells). Questions,
  requests, words in quotation marks and messages of more than 500 characters are left
  alone, and so is a message that an intent of the project type recognizes by a shortcut
  or cue.
- **The message asks for nothing else:** `ask()` answers with a fixed text, such as "I'll
  remember this for this chat: “…”". No model is called and nothing is searched. The turn
  has the intent `remembering`, which no project type has.
- **"Remember that."** alone does not say what is meant. The answer explains how to do it
  (`only_points()`), and nothing is remembered.
- **It also asks for something:** it is answered like any other message, and its
  sentence is remembered as well.
- **Where an entry holds:** in the chat, or in the whole project if its words name the
  project. It is saved in [`memory/remembered.json`](conversation_memory.md#what-the-user-asked-to-remember)
  after the turn. A branch keeps the entries of the turns that it keeps.
- **At most 40 entries** hold in a chat, those of the project included. A further one is
  not remembered, and the answer says so.
- **Only in a chat that the project knows.** One that a Python session saves outside
  `logs/traces` is [not registered](conversation_ownership.md#when-a-conversation-is-registered).
  Its messages are answered like any other, without a confirmation.
- **By a click:** `remember_message()` in `kilin/remember_message.py` keeps a message that
  was not recognized, or the one sentence that was saved with an answer. The user can also
  remove an entry, or let it hold in the whole project. It then counts as said again.
- **Listed** before the topics in the [outline](#outline-of-a-conversation) of the chat and
  in the [overview](#overview-of-a-project), always in the order in which the entries count.
- **Regenerating** the answer changes nothing: the entry stays with the first turn, and
  one that the user removed does not come back.

`parameters["remembered"]["made"]` of the turn has the `text` of each entry and whether it
holds for the `project`. `ask(message, from_documents=True)` answers such a message like
any other one and remembers nothing.

The next question sees a confirmation like any other turn. Once its entry is removed, no
model reads it any more. It is not kept in the conversation memory, but "What did we
decide about the laser?" quotes it as long as the entry exists.

### In later answers

An answer that a model writes gets the entries that hold in its chat as a list, in the
user's words, and with a short text on how to use them (`PromptList` in
`kilin/remembering.py`). It says that wishes about the answers apply unless the question
asks for something else, that what the user settled counts more than the documents and is
no statement of theirs, and that the later of two contradicting entries is valid. An
entry applies at once, also to the message that contains it.

| Answer | What it gets | Where |
| --- | --- | --- |
| Direct answers and texts | All entries | In the instructions and next to the question |
| `find_fact`, `batch_review`, `paper_overview`; plugins that use `ToolRequest.guidance` | All entries | Next to the question |
| `show_source` | Only wishes about the answers | Next to the question |
| `generate_paper_summary`, `project_summary`, `writing_check` when it rewrites a line; [notes](answering_pipeline.md#what-the-user-only-tells); small talk | Only wishes about the answers | In the instructions |
| Other tools, and answers without a model | Nothing | |

Reports, rewritten lines and notes say what a document says, so what the user settled must
not stand there. `is_wish()` in `kilin/to_remember.py` tells wishes ("Always answer in
German.") from the rest by their wording, in [English](languages.md). The list is never in
calls that find something: routing, reading notes, checks, saved sentences and titles.
**Without entries, no prompt says anything about remembering.**

A direct answer has the list in both places because it follows it much better then. In a
test with invented projects, 102 direct questions at Lagom, Thorough and Deep followed the
user in 96 answers, and in 74 with the list next to the question only. The price: of 27
questions that no entry is needed for, or that ask for something else, 20 instead of 27
were answered as they should be, for example a bulleted list was refused because of
"Never use lists". With only the wishes in the instructions it was 92 and 23.

A model does not always keep apart what the user settled and what a document says. Three
rules in code help, without a model:

- **Citations:** a citation behind a statement that comes from an entry is removed if the
  cited passage does not say it (`remove_settled_citations()` in
  `kilin/_settled_citations.py`). What decides is a number that only the entry has, or that
  has this meaning only in the entry ("the mix with 10 % of ash is the reference"); without
  one, the words that only the entry has. A number that means something else ("wind above
  6 m/s", "six sites") is no match, and what any other passage says is not the user's.
  Words that lead to the citation go along ("as noted in"). A citation that its sentence
  needs ("[7] states that …") stays, right or wrong. None is [added](answering_pipeline.md#missing-citations) to
  such a statement either, nor to any other one of an answer from which a citation was
  removed.
- **Marks that look like sources:** "[user instruction]" or "[as you told me]" is removed
  (`remove_user_marks()`), because nobody can open it. If the sentence needs the words ("is
  based on [user instruction]"), only the brackets go. Such brackets stay in code, links and
  tables, and if the question, an entry or a passage has them.
- **Below the answer,** the app shows the entries that the question is about or that the
  answer repeats, word for word (`concerning()`). Also those that the answer overlooks: a
  sentence has half of an entry, but another number or date ("from April to October" for
  "in March, not in April"). Also below a report, but not in its file.

`parameters["remembered"]` of a turn has, as far as there is something to tell: `made`,
the entries of its own message; `given`, the words in its prompt; `shown`, those below the
answer; and `uncited`, how many citations and such marks were removed. If `given` would be
different now, the last answer can be regenerated.

## Change impact and verification

The wording decides: what is recognized too easily takes an ordinary question
away from the documents. A change of the words in the
[language files](languages.md) needs examples of both kinds, and a change of the
text in a prompt needs new tests with models. Run the tests of
[recognizing questions](../tests/kilin/test_about_chat.py),
[their answers](../tests/kilin/test_chat_answers.py),
[choosing turns](../tests/kilin/test_topic_turns.py),
[the outline](../tests/kilin/test_conversation_outline.py),
[the overview](../tests/kilin/test_project_overview.py),
[recognizing what to remember](../tests/kilin/test_to_remember.py),
[a message that the user points at](../tests/kilin/test_remember_message.py) and
[settled citations](../tests/kilin/test__settled_citations.py).

## Related

[Answering pipeline](answering_pipeline.md),
[Conversation memory](conversation_memory.md),
[Conversation ownership](conversation_ownership.md),
[Languages](languages.md), [GUI architecture](gui_architecture.md).
