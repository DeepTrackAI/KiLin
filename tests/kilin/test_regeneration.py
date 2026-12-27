"""Verify which turns count as replaced and when another answer can differ."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import unittest

from kilin.regeneration import (
    REPLACES_FIELD, Regeneration, RegenerationRefused, SettingChange,
    check_replacements, compare_answer_settings, replaced_turns,
)


def _turn(identity, question="Question", replaces=None):
    """Return the part of a saved turn that these rules read."""

    return {"conversation_turn_uuid": identity, "question": question,
            "parameters": {} if replaces is None
            else {REPLACES_FIELD: replaces}}


class TestReplacedTurns(unittest.TestCase):

    def test_the_turn_before_a_replacement_is_replaced(self):
        new = {REPLACES_FIELD: "a"}
        for parameters, numbers in (
            ([], set()), ([{}], set()), ([{}, {}], set()),
            ([{}, new], {1}), ([{}, new, new], {1, 2}),
            ([{}, {}, new, {}, {}, new], {2, 5}),
            ([{}, {REPLACES_FIELD: None}], set()), ([new, {}], set()),
        ):
            with self.subTest(parameters=parameters):
                self.assertEqual(replaced_turns(parameters), numbers)
                self.assertEqual(replaced_turns(iter(parameters)), numbers)

    def test_a_branch_that_ends_with_it_has_it_in_use(self):
        parameters = [{}, {}, {REPLACES_FIELD: "b"}]
        self.assertEqual(replaced_turns(parameters), {2})
        self.assertEqual(replaced_turns(parameters[:2]), frozenset())

    def test_valid_replacements(self):
        for turns in (
            [], [_turn("a")], [_turn("a"), _turn("b", "Other")],
            [_turn("a"), _turn("b", replaces="a"),
             _turn("c", replaces="b"), _turn("d", "Other")],
        ):
            with self.subTest(turns=len(turns)):
                check_replacements(turns)

    def test_a_turn_can_only_replace_the_one_before_it(self):
        for name, turns in (
            ("first turn", [_turn("a", replaces="x")]),
            ("itself", [_turn("a"), _turn("b", replaces="b")]),
            ("earlier turn", [_turn("a"), _turn("b"),
                              _turn("c", replaces="a")]),
            ("no identity", [_turn("a"), _turn("b", replaces=1)]),
            ("other question", [_turn("a"),
                                _turn("b", "Other", replaces="a")]),
        ):
            with self.subTest(name), self.assertRaisesRegex(
                    ValueError, "invalid replaced turn"):
                check_replacements(turns)


class TestAnotherAnswer(unittest.TestCase):

    SAVED = {
        "chat_model": "model", "retrieval_count": 8, "thinking": False,
        "temperature": 0.0, "max_new_tokens": None, "sampled_calls": 0,
        "llm_settings": {"model": {"mlx": {"thinking": {"top_p": 0.9}}}},
    }

    def _compare(self, saved=(), current=()):
        return compare_answer_settings(
            "a", {**self.SAVED, **dict(saved)},
            {**self.SAVED, **dict(current)})

    def test_nothing_random_and_nothing_changed(self):
        state = self._compare()
        self.assertEqual(state, Regeneration("a"))
        self.assertEqual(state.reason, "same_answer")

    def test_answer_without_a_model_stays_the_same(self):
        for intent, reason in (("about_the_chat", "same_answer"),
                               ("remembering", "same_answer"),
                               ("question_answering", None)):
            with self.subTest(intent=intent):
                state = self._compare(
                    {"intent": intent, "sampled_calls": 2},
                    {"temperature": 0.7})
                self.assertEqual(state.reason, reason)

    def test_chance_or_the_user_had_a_part(self):
        for saved in ({"sampled_calls": 2}, {"random_choices": True},
                      {"asked_user": True}):
            with self.subTest(saved=saved):
                state = self._compare(saved)
                self.assertIsNone(state.reason)
                self.assertEqual(state.changes, ())
                self.assertEqual(state.asked_user, "asked_user" in saved)
                self.assertEqual(state.random, "asked_user" not in saved)

    def test_older_answer_counts_as_random(self):
        """KíLín did not save then whether a call was sampled."""

        saved = dict(self.SAVED)
        del saved["sampled_calls"]
        self.assertTrue(compare_answer_settings(
            "a", saved, self.SAVED).random)

    def test_every_setting_counts(self):
        for name, value in (
            ("chat_model", "other"), ("retrieval_count", 5),
            ("thinking", True), ("temperature", 0.7),
            ("max_new_tokens", 500), ("project_behavior_revision", "1"),
            ("source_index_generation", "2"),
        ):
            with self.subTest(name=name):
                state = self._compare(current={
                    name: value, "llm_settings": {}
                } if name == "chat_model" else {name: value})
                self.assertIsNone(state.reason)
                self.assertFalse(state.random)
                self.assertIn(
                    SettingChange(name, self.SAVED.get(name), value),
                    state.changes)

    def test_only_the_settings_of_the_used_model_count(self):
        own = {"mlx": {"thinking": {"top_p": 0.8}}}
        before = self.SAVED["llm_settings"]["model"]
        self.assertEqual(self._compare(current={
            "llm_settings": {"model": own}
        }).changes, (SettingChange("model_settings", before, own),))
        self.assertEqual(self._compare(current={
            "llm_settings": {**self.SAVED["llm_settings"], "other": own}
        }).changes, ())
        self.assertEqual(self._compare(current={"llm_settings": {}}).changes,
                         (SettingChange("model_settings", before, {}),))
        self.assertEqual(self._compare(
            saved={"llm_settings": None}, current={"llm_settings": {}},
        ).changes, ())

    def test_what_is_remembered_counts(self):
        def remembers(*words, **other):
            return {"remembered": {"given": list(words), **other}}

        self.assertEqual(
            self._compare(remembers("a", "b"), remembers("b")).changes,
            (SettingChange("remembered", ["a", "b"], ["b"]),))
        self.assertEqual(self._compare(current=remembers("a")).changes,
                         (SettingChange("remembered", [], ["a"]),))
        for saved, current in (
            (remembers("a", shown=["a"], uncited=2), remembers("a")),
            ({}, remembers()), ({"remembered": None}, {}),
        ):
            with self.subTest(saved=saved, current=current):
                self.assertEqual(self._compare(saved, current).changes, ())

    def test_reasons_are_explained(self):
        self.assertEqual(Regeneration(None).reason, "no_answer")
        for reason, words in (("no_answer", "no answer"),
                              ("not_last", "Only the last answer"),
                              ("same_answer", "would be the same")):
            with self.subTest(reason=reason):
                error = RegenerationRefused(reason)
                self.assertEqual(error.reason, reason)
                self.assertIn(words, str(error))


if __name__ == "__main__":
    unittest.main()
