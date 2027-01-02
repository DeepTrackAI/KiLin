"""Test the fields of an intent: types, defaults, and combinations.

Every test changes one intent of a small valid definition.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from copy import deepcopy
import unittest

import kilin
from kilin.project_type import (
    HISTORY_POLICY_CHOICES, RETRIEVAL_MODE_CHOICES, _parse_project_type,
)
from kilin.tools import ToolUse

from tests.kilin._project_type_support import ProjectTypeFixture, _type_data


class TestIntentFields(ProjectTypeFixture):
    """Validate independent intent contracts using synthetic definitions."""

    def _with_intent(self, **changes: object) -> dict[str, object]:
        """Return a fresh type whose only intent contains these fields.

        Parameters
        ----------
        **changes: object
            Intent overrides to exercise independently.

        Returns
        -------
        dict[str, object]
            Synthetic type with one modified intent.

        """

        data = _type_data()
        data["intents"]["explain"].update(changes)
        return data

    def test_omitted_thinking_defaults_to_inheritance(self) -> None:
        """Old JSON definitions acquire no explicit thinking policy."""

        intent = self._load("omittedthinking", _type_data()).intents[
            "explain"
        ]
        self.assertIsNone(intent.thinking)

    def test_thinking_accepts_only_boolean_or_null_values(self) -> None:
        """Preserve explicit true, false, and null without coercion."""

        for index, value in enumerate((True, False, None)):
            with self.subTest(value=value):
                data = self._with_intent(thinking=value)
                intent = self._load(f"thinking{index}", data).intents[
                    "explain"
                ]
                self.assertIs(intent.thinking, value)

    def test_thinking_rejects_other_json_types(self) -> None:
        """Reject strings and numbers, including bool-like zero and one."""

        invalid = ("false", "true", "null", "", 0, 1, 0.0, 1.0, [], {})
        for index, value in enumerate(invalid):
            with self.subTest(value=value):
                data = self._with_intent(thinking=value)
                with self.assertRaisesRegex(
                    ValueError, "thinking must be true, false, or null"
                ) as caught:
                    self._load(f"invalidthinking{index}", data)
                self.assertIn("samples.intents.explain", str(caught.exception))

    def test_tool_thinking_accepts_only_inheritance(self) -> None:
        """Do not imply control over internal model calls made by tools."""

        for index, options in enumerate(({}, {"thinking": None})):
            with self.subTest(options=options):
                data = self._with_intent(
                    tool={"name": "scan_and_list"}, **options
                )
                intent = self._load(f"toolthinking{index}", data).intents[
                    "explain"
                ]
                self.assertIsNone(intent.thinking)
                self.assertIsNotNone(intent.tool)
        for value in (True, False):
            with self.subTest(value=value):
                data = self._with_intent(
                    tool={"name": "scan_and_list"}, thinking=value
                )
                with self.assertRaisesRegex(
                    ValueError, "thinking must be null or omitted"
                ) as caught:
                    self._load(f"tooloverride{value}", data)
                self.assertIn("samples.intents.explain", str(caught.exception))

    def test_invalid_intent_identifiers_and_non_object_values(self) -> None:
        """Reject bad names and arrays where an intent object is needed."""

        for index, intent_id in enumerate(
            ("Invalid", "0number", "a" * 33, "has space")
        ):
            with self.subTest(intent_id=intent_id):
                data = _type_data()
                data["intents"] = {intent_id: data["intents"]["explain"]}
                with self.assertRaisesRegex(ValueError, "Intent ID"):
                    self._load(f"intentid{index}", data)
        data = _type_data()
        data["intents"] = {"explain": ["not", "an", "object"]}
        with self.assertRaisesRegex(ValueError, "must be an object"):
            self._load("intentobject", data)

    def test_intent_required_descriptions_and_instructions(self) -> None:
        """Require guidance for an LLM intent but not for a tool intent."""

        for index, field in enumerate(("description", "system_prompt")):
            for invalid in (None, "", 23):
                data = self._with_intent(**{field: invalid})
                with self.assertRaisesRegex(ValueError, field):
                    self._load(f"itext{index}{str(invalid)}", data)
        data = _type_data()
        del data["intents"]["explain"]["system_prompt"]
        with self.assertRaisesRegex(ValueError, "system_prompt"):
            self._load("noinstruction", data)

    def test_intent_default_and_explicit_history_policies(self) -> None:
        """Allow each policy and reject unknown policy or history shape."""

        for index, policy in enumerate(HISTORY_POLICY_CHOICES):
            data = self._with_intent(history={"policy": policy})
            item = self._load(f"policy{index}", data)
            self.assertEqual(item.intents["explain"].history_policy, policy)
        for index, bad in enumerate(("all", 1, True, [], None)):
            with self.subTest(bad=bad):
                data = self._with_intent(history={"policy": bad})
                with self.assertRaisesRegex(ValueError, "history' policy"):
                    self._load(f"policybad{index}", data)
        with self.assertRaisesRegex(ValueError, "history"):
            self._load("historyarray", self._with_intent(history=[]))

    def test_retrieval_modes_and_strategy(self) -> None:
        """Accept supported search modes and the hybrid strategy."""

        for index, mode in enumerate(RETRIEVAL_MODE_CHOICES):
            data = self._with_intent(
                retrieval={"mode": mode, "strategy": "hybrid"}
            )
            item = self._load(f"mode{index}", data).intents["explain"]
            self.assertEqual(item.retrieval_mode, mode)
            self.assertEqual(item.retrieval_strategy, "hybrid")
        for field, invalid, error in (
            ("mode", "unknown", "retrieval' mode must be one of"),
            ("strategy", "semantic", "retrieval' strategy must be"),
        ):
            data = self._with_intent(retrieval={field: invalid})
            with self.assertRaisesRegex(ValueError, error):
                self._load(f"invalid{field}", data)
        with self.assertRaisesRegex(ValueError, "retrieval"):
            self._load("retrievalarray", self._with_intent(retrieval=[]))

    def test_related_evidence_requires_a_boolean(self) -> None:
        """Do not accept numeric truthiness for retrieval configuration."""

        for index, valid in enumerate((True, False)):
            data = self._with_intent(
                retrieval={"include_related_evidence": valid}
            )
            self.assertIs(
                self._load(f"relatedok{index}", data)
                .intents["explain"].include_related_evidence,
                valid,
            )
        for index, bad in enumerate(("yes", None, 0, 1, [])):
            data = self._with_intent(
                retrieval={"include_related_evidence": bad}
            )
            with self.assertRaisesRegex(ValueError,
                                        "include_related_evidence"):
                self._load(f"relatedbad{index}", data)

    def test_search_instead_requires_a_boolean(self) -> None:
        """Search by default, also if a type has never heard of it."""

        default = self._load("insteaddefault", self._with_intent(
            retrieval={"mode": "reuse"}))
        self.assertTrue(default.intents["explain"].search_instead)
        # Another mode does not read it, so changing the mode is no error.
        for index, mode in enumerate(("reuse", "search", "none")):
            data = self._with_intent(
                retrieval={"mode": mode, "search_instead": False})
            self.assertFalse(
                self._load(f"insteadok{index}", data)
                .intents["explain"].search_instead)
        for index, bad in enumerate(("no", None, 0)):
            data = self._with_intent(retrieval={"search_instead": bad})
            with self.assertRaisesRegex(ValueError, "search_instead"):
                self._load(f"insteadbad{index}", data)

    def test_only_reworks_of_an_answer_do_not_search_instead(self) -> None:
        """Find them in the packaged types that reuse evidence."""

        found = {(type_id, name) for type_id in kilin.project_type_ids()
                 for name, intent in (
                     kilin.project_type(type_id).intents.items())
                 if not intent.search_instead}
        self.assertEqual(found, {("code", "rephrase_previous"),
                                 ("literature", "rephrase_previous")})

    def test_source_code_preference_requires_a_boolean(self) -> None:
        """Parse the optional preference for source code over docs."""

        default = self._load("preferdefault", self._with_intent())
        self.assertFalse(default.intents["explain"].prefer_source_code)
        data = self._with_intent(retrieval={"prefer_source_code": True})
        self.assertTrue(
            self._load("preferok", data)
            .intents["explain"].prefer_source_code
        )
        for index, bad in enumerate(("yes", None, 1)):
            data = self._with_intent(retrieval={"prefer_source_code": bad})
            with self.assertRaisesRegex(ValueError, "prefer_source_code"):
                self._load(f"preferbad{index}", data)

    def test_code_explanation_prefers_source_code(self) -> None:
        """Code explanation and debugging rank documentation later."""

        from kilin.project_type import project_type

        intents = project_type("code").intents
        self.assertTrue(intents["code_explanation"].prefer_source_code)
        self.assertTrue(intents["debugging"].prefer_source_code)
        self.assertFalse(intents["code_generation"].prefer_source_code)

    def test_document_token_budget_boundaries(self) -> None:
        """Enforce inclusive minimum and maximum evidence budgets."""

        for index, valid in enumerate((1000, 200000)):
            data = self._with_intent(retrieval={"max_tokens": valid})
            self.assertEqual(
                self._load(f"budgetok{index}", data)
                .intents["explain"].max_tokens,
                valid,
            )
        for index, bad in enumerate((0, 999, 200001, True, "30000", 1.5)):
            data = self._with_intent(retrieval={"max_tokens": bad})
            with self.assertRaisesRegex(ValueError, "max_tokens"):
                self._load(f"budgetbad{index}", data)

    def test_answer_guidance_and_shortcuts(self) -> None:
        """Preserve absent-versus-empty guidance and compile shortcuts."""

        data = self._with_intent(
            answer_guidance="  Be direct.  ",
            shortcuts=["hello", "YES|NO"],
        )
        intent = self._load("shortcutok", data).intents["explain"]
        self.assertEqual(intent.answer_guidance, "Be direct.")
        self.assertEqual(len(intent.shortcuts), 2)
        self.assertTrue(intent.shortcuts[0].fullmatch("HELLO"))
        self.assertTrue(intent.shortcuts[1].fullmatch("no"))
        data = self._with_intent(answer_guidance="  ")
        self.assertEqual(
            self._load("guidanceblank", data)
            .intents["explain"].answer_guidance,
            "",
        )
        for index, bad in enumerate((False, 1, [])):
            data = self._with_intent(answer_guidance=bad)
            with self.assertRaisesRegex(ValueError, "answer_guidance"):
                self._load(f"guidancebad{index}", data)
        for index, bad in enumerate(("hi", [""], [1])):
            data = self._with_intent(shortcuts=bad)
            with self.assertRaisesRegex(ValueError, "shortcuts"):
                self._load(f"shortcutsbad{index}", data)
        with self.assertRaisesRegex(ValueError, "regular expression"):
            self._load("regexbad", self._with_intent(shortcuts=["("]))

    def test_wording_fields_are_compiled_patterns(self) -> None:
        """Compile cues, required words and texts case-insensitively."""

        data = self._with_intent(cues=[r"\boverview of\b"], requires=["cite"],
                                 needs_text=[r"\babstracts?\b"])
        intent = self._load("cuesok", data).intents["explain"]
        self.assertTrue(intent.cues[0].search("An OVERVIEW of it"))
        self.assertTrue(intent.requires[0].search("does it CITE x?"))
        self.assertTrue(intent.needs_text[0].search("Shorten the Abstract"))
        plain = self._load("cuesnone", self._with_intent())
        for field in ("cues", "requires", "needs_text"):
            self.assertEqual(getattr(plain.intents["explain"], field), ())
        for index, field in enumerate(("cues", "requires", "needs_text")):
            with self.assertRaisesRegex(ValueError, field):
                self._load(
                    f"cuesbad{index}", self._with_intent(**{field: ["("]})
                )

    def test_unknown_intent_and_nested_keys_are_rejected(self) -> None:
        """Reject unexpected intent, history, and retrieval properties."""

        scenarios = (
            (("system_promt",), "samples.intents.explain"),
            (("history", "polcy"), "samples.intents.explain.history"),
            (
                ("retrieval", "include_releated_evidence"),
                "samples.intents.explain.retrieval",
            ),
        )
        for index, (keys, location) in enumerate(scenarios):
            with self.subTest(keys=keys):
                data = _type_data()
                target = data["intents"]["explain"]
                for key in keys[:-1]:
                    target = target.setdefault(key, {})
                target[keys[-1]] = "ignored before validation"
                with self.assertRaisesRegex(
                    ValueError, "unknown settings"
                ) as caught:
                    self._load(f"unknownintent{index}", data)
                self.assertIn(location, str(caught.exception))
                self.assertIn(keys[-1], str(caught.exception))

    def test_tool_defaults_and_retrieval_incompatibility(self) -> None:
        """Tools default to no retrieval and permit absent instructions."""

        data = _type_data()
        data["intents"] = {
            "use_tool": {
                "description": "Find mentions.",
                "tool": {"name": "scan_and_list"},
            },
        }
        result = self._load("toolvalid", data).intents["use_tool"]
        self.assertEqual(result.retrieval_mode, "none")
        self.assertEqual(result.system_prompt, "")
        self.assertIsNotNone(result.tool)
        bad = deepcopy(data)
        bad["intents"]["use_tool"]["retrieval"] = {"mode": "search"}
        with self.assertRaisesRegex(ValueError, "replaces retrieval"):
            self._load("toolsearch", bad)
        bad = deepcopy(data)
        bad["intents"]["use_tool"]["tool"] = {"name": "not_a_tool"}
        with self.assertRaisesRegex(ValueError, "tool"):
            self._load("unknowntool", bad)

    def test_tool_configuration_validation_is_independent_of_json_intents(
        self,
    ) -> None:
        """Use synthetic tool fixtures instead of named packaged intents."""

        base = _type_data()
        base["intents"] = {
            "delegate": {
                "description": "Process matches.",
                "tool": {"name": "scan_and_list"},
            },
        }
        for index, (options, message) in enumerate((
            ({"context_lines": -1}, "context_lines"),
            ({"whole_words": "yes"}, "whole_words"),
            ({"unknown_option": 1}, "unknown"),
        )):
            data = deepcopy(base)
            data["intents"]["delegate"]["tool"].update(options)
            with self.subTest(options=options):
                with self.assertRaisesRegex(ValueError, message):
                    self._load(f"toolbad{index}", data)
        data = deepcopy(base)
        data["intents"]["delegate"]["tool"] = {
            "name": "batch_classify",
            "categories": ["one", "two"],
        }
        result = self._load("classifyvalid", data)
        self.assertEqual(
            result.intents["delegate"].tool.settings.categories,
            ("one", "two"),
        )
        obsolete = deepcopy(data)
        obsolete["intents"]["delegate"]["tool"]["candidates"] = "mentions"
        with self.assertRaisesRegex(
            ValueError, "unknown settings.*candidates"
        ):
            self._load("classifyobsolete", obsolete)
        data["intents"]["delegate"]["tool"]["categories"] = ["one"]
        with self.assertRaisesRegex(ValueError, "2-8"):
            self._load("classifybad", data)

    def test_a_tool_reference_needs_a_tool_name(self) -> None:
        """Read a type without its tools, but not with a wrong name."""

        data = _type_data()
        intent = {"description": "Leave it to a tool."}
        data["intents"]["explain"] = intent
        intent["tool"] = {"name": "not_installed", "limit": 5}
        config = _parse_project_type("samples", data, bind_tools=False)
        self.assertEqual(config.intents["explain"].tool,
                         ToolUse("not_installed", {"limit": 5}))
        for value, message in (
            ("reference_check", "must be an object"),
            (["reference_check"], "must be an object"),
            ({}, "invalid tool name"),
            ({"name": 5}, "invalid tool name"),
            ({"name": "Reference check"}, "invalid tool name"),
            ({"name": "../reference_check"}, "invalid tool name"),
        ):
            with self.subTest(value=value):
                intent["tool"] = value
                with self.assertRaisesRegex(ValueError, message):
                    _parse_project_type("samples", data, bind_tools=False)


class TestCodeRelationshipCues(unittest.TestCase):
    """Questions about calls and inheritance explain code, not list it."""

    def test_cues_match_relationship_questions_only(self) -> None:
        cues = kilin.project_type("code").intents["code_explanation"].cues
        for question, expected in (
            ("Which function does js_function_A call?", True),
            ("Which functions or methods call js_function_A?", True),
            ("What calls save?", True),
            ("Which class does JsChildClass extend?", True),
            ("If I change py_function_B, which functions are affected?",
             True),
            ("Find every use of js_function_A.", False),
            ("How many files mention js_function_B?", False),
            ("List every call to save.", False),
            ("Write a function which calls load_data.", False),
            ("Which functions handle file loading?", False),
        ):
            with self.subTest(question=question):
                self.assertEqual(
                    any(cue.search(question) for cue in cues), expected
                )


class TestCountingCues(unittest.TestCase):
    """Count a word by looking for it, not by asking a model."""

    def test_how_often_a_quoted_word_is_written(self) -> None:
        for question, expected in (
            ('How often does the contract mention "liability"?', True),
            ("How many times does “novel” occur in the abstracts?", True),
            ("how often is the term `overfitting` used?", True),
            ('How often are "mean" and "median" mentioned?', True),
            ('In minutes.docx, how many times do we say "postpone"?', True),
            ('How often do they contain the phrase "as far as we know"?',
             True),
            # These are about the thing, not about the word.
            ('How often is the "safety valve" checked?', False),
            ('How often does the committee use the "fast track"?', False),
            ('How many times did the "pilot group" meet?', False),
            ('How many times does it read "config.json"?', False),
            # Nothing tells where the word begins and ends.
            ("How often does the contract mention liability?", False),
        ):
            for name in ("literature", "code"):
                intent = kilin.project_type(name).intents["mention_listing"]
                with self.subTest(name=name, question=question):
                    self.assertEqual(any(cue.search(question)
                                         for cue in intent.cues), expected)


class TestReviewingPassageCues(unittest.TestCase):
    """Search for passages by the wording, but not for one that is known."""

    def test_one_known_sentence_is_not_searched_for(self) -> None:
        cues = kilin.project_type("reviewing").intents["passage_finding"].cues
        for question, expected in (
            ("Find all sentences on dropouts.", True),
            ("Can you locate the passages that mention the pilot?", True),
            ("Please list every passage that deals with ethics.", True),
            ("List the risks, quoting the sentence for each.", True),
            ("List the claims with the passages that support them.", True),
            ("Show me that sentence.", False),
            ("Show me what stands before the sentence on dropouts.", False),
            ("Find the figure that belongs to the passage on funding.",
             False),
            ("Could you show the paragraph after this passage?", False),
        ):
            with self.subTest(question=question):
                self.assertEqual(
                    any(cue.search(question) for cue in cues), expected
                )


if __name__ == "__main__":
    unittest.main()
