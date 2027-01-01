"""Write the answers about the chat in English.

Key Features
------------
- Answers to "What have we decided?" and other questions about the chat.
- What KíLín answers if it is asked to remember something, or only told
  something.
- The outline of a chat and the overview of the project as texts.

Module Structure
----------------
The comment above a constant tells where the text stands. Words in braces, such
as ``{place}``, are filled in. A pair of texts is for one thing and for
several.

Examples
--------
>>> from kilin.languages.en.chat_answers import PLACES, TITLES
>>> TITLES["open"].format(place=PLACES["chat"])
'Not answered in this chat'

"""

from __future__ import annotations

from typing import Final

__all__ = [
    "ALL_ANSWERED", "ALWAYS_REMEMBERED", "AND_MORE", "ASKED_TO_REMEMBER",
    "CHATS", "CHATS_NOT_LISTED", "CONTINUES", "FROM_OUTLINES",
    "FROM_THIS_OUTLINE", "LIST_BEGINS", "MORE_CHATS", "MORE_NOT_LISTED",
    "MORE_QUESTIONS", "NEITHER_SEARCHED", "NEVER_CAME_UP", "NOTED",
    "NOTHING_YET", "NOT_COMPLETE", "NOT_QUOTED", "NOT_REMEMBERED",
    "NOT_SEARCHED", "NO_DECISION", "OUTCOMES", "PLACES", "QUESTION",
    "QUESTIONS", "QUOTED_FROM", "QUOTED_INSTEAD", "REMEMBERED_ABOUT",
    "REMEMBERED_FOR_CHAT", "REMEMBERED_FOR_PROJECT", "SAID_ABOUT",
    "SEVERAL_TOPICS", "THIS_CHAT", "TITLES", "TOLD_LATER", "TOO_MANY",
    "TOPIC", "TOPICS", "UNCLEAR", "WHOLE_PROJECT", "WITHOUT_CHATS",
    "YOUR_WORDS",
]

# Which turns an answer is about: this chat, others, or the whole project.
PLACES: Final[dict[str, str]] = {
    "chat": "this chat",
    "other_chats": "the other chats",
    "project": "this project",
}
# The title of an answer, by the kind of the question. The last one is for a
# list of what the user told without asking for anything.
TITLES: Final[dict[str, str]] = {
    "covered": "Topics in {place}",
    "open": "Not answered in {place}",
    "summary": "Outline of {place}",
    "remembered": "Always remembered in {place}",
    "told": "What you told me in {place}",
}
# Two parts of an outline.
ALWAYS_REMEMBERED: Final[str] = "Always remembered"
TOPICS: Final[str] = "Topics"
# What came out of a question, in place of a sentence of the answer. The first
# one is also the title of a list of such questions.
OUTCOMES: Final[dict[str, str]] = {
    "not_found": "Not found in the documents",
    "unanswered": "No complete answer",
}
# Things that are counted, in the texts below.
QUESTIONS: Final[tuple[str, str]] = (
    "{number} question", "{number} questions")
MORE_QUESTIONS: Final[tuple[str, str]] = (
    "{number} more question", "{number} more questions")
CHATS: Final[tuple[str, str]] = ("{number} chat", "{number} chats")
MORE_CHATS: Final[tuple[str, str]] = (
    "{number} more chat", "{number} more chats")

# Behind a topic with several questions.
AND_MORE: Final[str] = "and {questions}"
# A long list has only its end.
LIST_BEGINS: Final[str] = "This list begins with question {number}."
MORE_NOT_LISTED: Final[str] = "{number} more not listed here."
CHATS_NOT_LISTED: Final[str] = "{chats} not listed here."
# A list of open questions without any.
ALL_ANSWERED: Final[str] = "Every question in {place} was answered."
# Behind the name of a branch, and as a sentence of its own.
CONTINUES: Final[str] = "continues *{chat}* after question {number}"

# "What did we say about the laser or the camera?": one topic, several topics,
# the titles, and where a quote is from.
TOPIC: Final[str] = "\u201c{topic}\u201d"
SEVERAL_TOPICS: Final[str] = "{topics} and {last}"
REMEMBERED_ABOUT: Final[str] = "Always remembered about {topics}"
SAID_ABOUT: Final[str] = "What was said about {topics}"
# A topic that nobody has mentioned, by the chats that the question means. The
# other sentence is for one that stands only in turns that are not quoted.
NEVER_CAME_UP: Final[dict[str, str]] = {
    "project": "{topics} did not come up in the chats of this project.",
    "other_chats": "{topics} did not come up in the other chats of this "
    "project.",
}
NOT_QUOTED: Final[str] = (
    "{topics} only came up in messages that are not quoted here, such as "
    "those that you disliked.")
QUESTION: Final[str] = "question {number}"
THIS_CHAT: Final[str] = "This chat"
NOT_COMPLETE: Final[str] = "No complete answer."
# The title of a list below the quotes. It can change what was quoted.
TOLD_LATER: Final[str] = "What you told me after that"

# The last lines of an answer: what it comes from.
NOT_SEARCHED: Final[str] = "The documents were not searched."
NEITHER_SEARCHED: Final[str] = (
    "Neither the documents nor {chats} that you keep out of the overview were "
    "searched.")
ASKED_TO_REMEMBER: Final[str] = "This is what you asked KíLín to remember."
YOUR_WORDS: Final[str] = (
    "These are your words, not remembered as decisions. If two of them "
    "disagree, the later one counts.")
QUOTED_FROM: Final[dict[str, str]] = {
    "chat": "These are quotes from this chat.",
    "project": "These are quotes from the chats of this project.",
    "other_chats": "These are quotes from other chats of this project.",
}
QUOTED_INSTEAD: Final[str] = (
    "This chat does not mention it, so these are quotes from other chats of "
    "this project.")
FROM_THIS_OUTLINE: Final[str] = "This comes from the outline of this chat."
# The first one is for a chat without any question. The last one can follow
# each of them.
FROM_OUTLINES: Final[dict[str, str]] = {
    "chat": "This chat has no questions yet, so this comes from the "
    "overview of the project",
    "other_chats": "This comes from the outlines of the other chats",
    "project": "This comes from the overview of the project",
}
WITHOUT_CHATS: Final[str] = ", without {chats} that you keep out of it"

# "What have we decided?" without anything.
NO_DECISION: Final[str] = "I have not noted a decision in {place} yet."
# "What did I ask you to remember?" without anything.
NOTHING_YET: Final[str] = (
    "You have not asked me to remember anything in {place} yet.\n\n"
    "To do so, write it in a message, for example \u201cFrom now on, give "
    "all lengths in micrometres.\u201d, or click **Remember this** below a "
    "message or an answer."
)
# In front of the words that KíLín remembers from now on.
REMEMBERED_FOR_CHAT: Final[str] = "I'll remember this for this chat"
REMEMBERED_FOR_PROJECT: Final[str] = (
    "I'll remember this for the whole project")
# In front of the user's words if a message only tells something. In an
# outline, where they stand already, it is a sentence of its own.
NOTED: Final[str] = "Noted"
# Behind an entry that holds in the whole project.
WHOLE_PROJECT: Final[str] = "whole project"
# The answer to "Remember that."
UNCLEAR: Final[str] = (
    "Nothing is remembered yet, because I can't tell which words you mean. "
    "Click **Remember this** below your message or below an answer, or write "
    "the sentence itself, for example \u201cRemember that the samples are "
    "kept at 4 \u00b0C.\u201d"
)
# If a chat has too many entries.
NOT_REMEMBERED: Final[str] = "This is not remembered: {words}"
TOO_MANY: Final[str] = (
    "KíLín can remember {number} things for one chat, those for the whole "
    "project included. Remove one of them first."
)
