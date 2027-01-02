"""Test the note for what the user only tells."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest

import kilin
from kilin import statements
from kilin.statements import (
    STATEMENT, Note, intent_of, passage_prompt, passage_sentence,
)

TOLD = "The ferry leaves at 7:10 now, not at 7:40."


def _passages(*texts: str) -> list[SimpleNamespace]:
    """Return numbered passages, each from a file of its own."""

    return [SimpleNamespace(
        citation=number, path=Path(f"island/file_{number}.md"), text=text,
        section="Winter", symbol=None,
    ) for number, text in enumerate(texts, 1)]


class TestStatementIntent(unittest.TestCase):

    def test_no_project_type_has_it(self) -> None:
        for type_id in ("code", "creative_brainstorming",
                        "grounded_brainstorming", "literature", "reviewing",
                        "writing"):
            with self.subTest(type_id=type_id):
                project = kilin.project_type(type_id)
                self.assertNotIn("statement", project.intents)
                self.assertIs(intent_of(project, "statement"), STATEMENT)
                default = project.default_intent
                self.assertIs(
                    intent_of(project, default), project.intents[default])
                for unknown in ("no_such_intent", "", None, 1, ["statement"]):
                    self.assertIsNone(intent_of(project, unknown))

    def test_own_intent_of_a_project_type_counts(self) -> None:
        project = kilin.project_type("literature")
        own = replace(project.intents["question_answering"],
                      intent_id="statement")
        project = replace(
            project, intents={**project.intents, "statement": own})
        self.assertIs(intent_of(project, "statement"), own)


class TestNote(unittest.TestCase):

    def test_user_is_quoted_word_for_word(self) -> None:
        for told, words in (
            (TOLD, f"\u201c{TOLD}\u201d"),
            ("we take the bus", "\u201cwe take the bus\u201d."),
            ("  Two boats:\n- the red one\n- the blue one\n",
             "\u201cTwo boats: - the red one - the blue one\u201d."),
            ("What a wind!", "\u201cWhat a wind!\u201d"),
            ("Die F\u00e4hre f\u00e4hrt ab dem 4. Mai.",
             "\u201cDie F\u00e4hre f\u00e4hrt ab dem 4. Mai.\u201d"),
            ("\u6e21\u8f6e\u4e03\u70b9\u5f00\u3002",
             "\u201c\u6e21\u8f6e\u4e03\u70b9\u5f00\u3002\u201d"),
            # Here, square brackets would be a citation.
            ("The times in [2] and [1, 3] are old.",
             "\u201cThe times in (2) and (1, 3) are old.\u201d"),
            # But these are none.
            ("`boats[1]` and boats[0] are red.",
             "\u201c`boats[1]` and boats[0] are red.\u201d"),
        ):
            with self.subTest(told=told):
                self.assertEqual(Note(told).text, f"Noted: {words}")
                self.assertEqual(Note(told).summary, "Noted.")

    def test_long_message_is_shortened_between_two_words(self) -> None:
        most = statements._LONGEST_QUOTE
        exact = ("ferry " * most)[:most - 1] + "s"
        self.assertEqual(Note(exact).text, f"Noted: \u201c{exact}\u201d.")
        told = "The ferry, " * 40
        words = Note(told).text.removeprefix("Noted: \u201c")
        self.assertTrue(words.endswith("The ferry\u2026\u201d")
                        or words.endswith("ferry, The\u2026\u201d"), words)
        self.assertLessEqual(len(words), most + 2)
        self.assertTrue(told.startswith(words[:-2]))

    def test_what_a_file_says_stands_behind_it(self) -> None:
        note = Note(TOLD, "timetable.md [2] has 7:40, and so has crew.md [3].")
        self.assertEqual(note.text, (
            f"Noted: \u201c{TOLD}\u201d timetable.md [2] has 7:40, and so has "
            "crew.md [3]."))
        # An outline has the message itself, and no passages.
        self.assertEqual(note.summary, (
            "Noted. timetable.md has 7:40, and so has crew.md."))


class TestPassagePrompt(unittest.TestCase):

    def test_sections_in_their_order(self) -> None:
        prompt = passage_prompt(
            TOLD, _passages("At 7:40.\n", "Two sailors."),
            ("When does it leave?", "At 7:40."))
        self.assertTrue(prompt.startswith(
            "Passages from the files of the project:\n\n"
            "[1] file_1.md\nAt 7:40.\n\n[2] file_2.md\nTwo sailors.\n\n"
            "This was said before: When does it leave?\n"
            "The answer was: At 7:40.\n\n"
            f"This is new: \"{TOLD}\"\n\nIf a passage says"), prompt)
        self.assertTrue(prompt.endswith("reply only: NOTHING"))

    def test_nothing_that_a_model_could_copy(self) -> None:
        """Keep out headings and lines, and the words for user and message."""

        prompt = passage_prompt(TOLD, _passages("At 7:40."))
        self.assertNotIn("said before", prompt)
        for word in ("Winter", "Line", "|", "island", "user", "message",
                     "such as", "example"):
            with self.subTest(word=word):
                self.assertNotIn(word, prompt)
                self.assertNotIn(word, statements.PASSAGE_SYSTEM)


class TestPassageSentence(unittest.TestCase):

    evidence = _passages(
        "The first ferry leaves at 7:40.",
        "Dr. Lund checks the ferry on 4 May. It costs 0.25 crowns.",
        "Two sailors work on it. The harbour is closed at night.",
        "\u6e21\u8f6e\u4e03\u70b9\u56db\u5341\u5f00\u3002")

    def _taken(self, reply: str, told: str = TOLD) -> str:
        return passage_sentence(reply, told, self.evidence)

    def test_sentence_of_a_file(self) -> None:
        for sentence in (
            "timetable.md says that the first ferry leaves at 7:40 [1].",
            "timetable.md has 7:40. [1]",
            "timetable.md [1] and crew.md [3] have another first ferry.",
            "This contradicts [1], which has 7:40.",
            "Der Fahrplan nennt noch 7:40 [1].",
            "timetable.md: 7:40 [1]",
        ):
            with self.subTest(sentence=sentence):
                self.assertEqual(self._taken(sentence), sentence)
                # Whatever a model writes around it.
                self.assertEqual(self._taken(
                    f"Yes, it does.\n\n- {sentence}\n\nThe time is new."),
                    sentence)
        self.assertEqual(
            self._taken("1. The plan has 7:40 [1]. The crew is two [3]."),
            "The plan has 7:40 [1].")

    def test_only_with_passages_that_the_model_got(self) -> None:
        for reply in ("", "NOTHING", "NOTHING [1]", "The plan has 7:40.",
                      "The plan has 7:40 [5].", "The plan has 7:40 [1, 5].",
                      "[1]"):
            with self.subTest(reply=reply):
                self.assertEqual(self._taken(reply), "")

    def test_nothing_ends_the_reply(self) -> None:
        said = "The plan has 7:40 [1]."
        for reply, taken in (
            (f"{said} NOTHING", said),
            (f"{said} Nothing else changes.", said),
            (f"NOTHING\n\n{said}", ""),
            (f"**Nothing** because of this: {said}", ""),
            ("Nothing in the files changes [1].", ""),
            ("crew.md says nothing about it [3].", ""),
        ):
            with self.subTest(reply=reply):
                self.assertEqual(self._taken(reply), taken)

    def test_reply_that_was_cut_off(self) -> None:
        """Take a complete sentence, but not the beginning of one."""

        said = "The plan has 7:40 [1]."
        for reply, taken in (
            (f"{said} The crew [3] has two", said),
            (f"{said}\n- The crew [3] has two sail", said),
            ("The plan has 7:40 [1], and the crew", ""),
            ("The plan has 7:40 [1", ""),
            ("The plan has 7:40 [1]", "The plan has 7:40 [1]"),
            ("The plan [1] has 7.", "The plan [1] has 7."),
        ):
            with self.subTest(reply=reply):
                self.assertEqual(self._taken(reply), taken)

    def test_no_question(self) -> None:
        """Take what stands in front of one, but not the question."""

        for end in ("7:40 [1].", "7:40 [1]!", "7:40. [1]"):
            with self.subTest(end=end):
                self.assertEqual(self._taken(
                    f"The plan has {end} Should it change [1]?"),
                    f"The plan has {end}")
        for reply in ("Should the 7:40 in the plan [1] change?",
                      "\u8ba1\u5212\u8981\u6539\u5417 [1]\uff1f"):
            with self.subTest(reply=reply):
                self.assertEqual(self._taken(reply), "")
        self.assertEqual(self._taken(
            "\u8ba1\u5212\u662f\u4e03\u70b9\u56db\u5341 [4]\u3002"
            "\u8981\u6539\u5417\uff1f",
            "\u6e21\u8f6e\u4e03\u70b9\u5341\u5206\u5f00\u3002"),
            "\u8ba1\u5212\u662f\u4e03\u70b9\u56db\u5341 [4]\u3002")

    def test_not_what_the_user_has_said(self) -> None:
        """A file does not say it, whatever the model cites."""

        ferry = "\u041f\u0430\u0440\u043e\u043c \u0438\u0434\u0451\u0442"
        for told, reply in (
            (TOLD, "The ferry leaves at 7:10 now [1]."),
            (TOLD, "The ferry leaves at 7:10 now, not at 7:40 [1]."),
            ("Dr. Berg checks the ferry on 9 May.",
             "crew.md says that Dr. Berg checks the ferry on 9 May [2]."),
            # Neither if the citation, or only the name of a file, is in front.
            (TOLD, "[1] The first ferry leaves at 7:10 now."),
            (TOLD, "timetable.md [1]: The first ferry leaves at 7:10 now."),
            ("The harbour is open at night.",
             "crew.md [3]: The harbour is open at night."),
            ("Harbour nights are free.", "crew.md [3]: They are free."),
            # Another file has these words, not the one that is cited.
            ("The harbour is full.",
             "timetable.md says that sailors sleep in the harbour [1]."),
            # Or in other scripts.
            (f"{ferry}.", f"{ferry} [1]."),
        ):
            with self.subTest(reply=reply):
                self.assertEqual(self._taken(reply, told), "")
        # The next sentence can be about the file.
        self.assertEqual(self._taken(
            "The ferry leaves at 7:10 now [1]. The timetable has 7:40 [1]."),
            "The timetable has 7:40 [1].")
        # A file with the same facts may be named, and so may what the user
        # has just called wrong.
        for told, reply in (
            ("Two sailors work on it.",
             "crew.md says that two sailors work on it [3]."),
            ("Three sailors work on it, not two.",
             "crew.md says that two sailors work on it [3]."),
            ("The harbour is open at night.",
             "crew.md says that the harbour is closed, not open [3]."),
        ):
            with self.subTest(told=told):
                self.assertEqual(self._taken(reply, told), reply)

    def test_only_what_has_to_do_with_the_message(self) -> None:
        """Leave out other facts, and a mere name of a file."""

        other = "crew.md says that two sailors work on it [3]."
        for told, reply in (
            (TOLD, other),
            ("My brother is a cook.", "crew.md says that it costs 0.25 [2]."),
            (TOLD, "timetable.md [1]."),
            # The name of a file does not make it fit.
            ("The file is lost.", "file_2.md says that it costs 0.25 [2]."),
            ("The file is lost.", "file_2 says that it costs 0.25 [2]."),
        ):
            with self.subTest(reply=reply):
                self.assertEqual(self._taken(reply, told), "")
        # In every script.
        ferry = "\u041f\u0430\u0440\u043e\u043c"
        for reply in (f"{ferry}: 7:40 [1].", "\u0412 7:40 [1]."):
            with self.subTest(reply=reply):
                self.assertEqual(
                    self._taken(reply, f"{ferry} \u0438\u0434\u0451\u0442."),
                    reply if ferry in reply else "")
        # The message can point back to what was said before.
        for reply, taken in ((other, other), (other.replace(" [3]", ""), "")):
            with self.subTest(reply=reply):
                self.assertEqual(passage_sentence(
                    reply, "That is not enough.", self.evidence,
                    "How many sailors are there?"), taken)

    def test_not_what_the_files_do_not_mention(self) -> None:
        for reply in (
            "The files do not mention the weather [1].",
            "crew.md [3] does not specify who steers.",
            "timetable.md does not mention when the first ferry returns [1].",
            "There is no information about the wind in the files [1].",
        ):
            with self.subTest(reply=reply):
                self.assertEqual(self._taken(reply), "")

    def test_period_that_ends_no_sentence(self) -> None:
        for sentence in (
            "Dr. Lund checks it on 4. Mai, as crew.md says [2].",
            "In St. Olof, K. Holm steers e.g. Fig. 2 of crew.md [2].",
            "Es kostet z. B. 0.25 Kronen laut crew.md [2].",
            "crew.md [2] has 0.25 crowns.",
        ):
            with self.subTest(sentence=sentence):
                self.assertEqual(
                    list(statements._sentences(sentence)), [sentence])
        self.assertEqual(
            self._taken("It leaves later. [1] states that it is 7:40."),
            "[1] states that it is 7:40.")


if __name__ == "__main__":
    unittest.main()
