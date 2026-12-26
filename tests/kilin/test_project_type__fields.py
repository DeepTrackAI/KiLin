"""Test the fields of a project type: types, defaults, and limits.

Every test changes one field of a small valid definition.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from copy import deepcopy
from dataclasses import FrozenInstanceError
import unittest

from kilin.defaults import load_defaults_section
from kilin.project_type import (
    DOCUMENT_MAX_TOKENS, load_project_types, project_type,
)

from tests.kilin._project_type_support import ProjectTypeFixture, _type_data


class TestProjectTypeFields(ProjectTypeFixture):
    """Check project-type field types, defaults, and boundaries."""

    def test_conditional_prompts_parse_at_both_scopes(self):
        raw = _type_data()
        base = self._load("unconditional", raw)
        self.assertEqual(base.conditional_prompts, ())
        self.assertEqual(base.intents["explain"].conditional_prompts, ())
        raw["conditional_prompts"] = {
            "evidence_available": "  Custom citation text.  ",
            "evidence_unavailable": True,
        }
        raw["intents"]["explain"]["conditional_prompts"] = {
            "evidence_available": False,
        }
        loaded = self._load("conditional", raw)
        self.assertEqual(dict(loaded.conditional_prompts), {
            "evidence_available": "Custom citation text.",
            "evidence_unavailable": True,
        })
        self.assertEqual(dict(loaded.intents["explain"].conditional_prompts),
                         {"evidence_available": False})
        for index, value in enumerate((None, {"bad_name": True},
                                       {"evidence_available": 0},
                                       {"multiple_sources": " "})):
            for intent in (False, True):
                candidate = deepcopy(raw)
                scope = (
                    candidate["intents"]["explain"] if intent else candidate
                )
                scope["conditional_prompts"] = value
                with self.subTest(value=value, intent=intent):
                    with self.assertRaisesRegex(ValueError, "conditional"):
                        self._load(f"bad_conditional_{index}_{intent}",
                                   candidate)

    def test_private_parser_rejects_non_object_definitions(self) -> None:
        """Defensively validate direct calls to the JSON object parser."""

        with self.assertRaisesRegex(ValueError, "must be an object"):
            from kilin.project_type import _parse_project_type

            _parse_project_type("samples", [])

    def test_minimal_definition_uses_valid_defaults(self) -> None:
        """Load all implicit options for a type with one search intent."""

        loaded = self._load("minimal", _type_data())
        intent = loaded.intents["explain"]
        self.assertEqual(loaded.extensions, (".txt", ".md"))
        self.assertEqual(loaded.answer_guidance, "")
        self.assertEqual(loaded.welcome_prompts, ())
        self.assertEqual(loaded.suggestions, ())
        self.assertEqual(loaded.code_graph, "auto")
        self.assertEqual(
            loaded.recent_turns,
            load_defaults_section("PROJECT_TYPES")["DEFAULT_RECENT_TURNS"],
        )
        self.assertEqual(loaded.default_intent, "explain")
        self.assertEqual(intent.history_policy, "relevant")
        self.assertEqual(intent.retrieval_mode, "search")
        self.assertEqual(intent.retrieval_strategy, "hybrid")
        self.assertFalse(intent.include_related_evidence)
        self.assertEqual(intent.max_tokens, DOCUMENT_MAX_TOKENS)
        self.assertIsNone(intent.answer_guidance)
        self.assertIsNone(intent.tool)
        self.assertEqual(intent.shortcuts, ())
        with self.assertRaises(FrozenInstanceError):
            loaded.display_name = "other"
        with self.assertRaises(FrozenInstanceError):
            intent.description = "other"

    def test_unknown_project_and_nested_keys_are_rejected(self) -> None:
        """Reject misspelled fields without disallowing custom type IDs."""

        scenarios = (
            (("display_nam",), "samples"),
            (("capabilities", "code_grap"), "samples.capabilities"),
            (("history", "recent_turn"), "samples.history"),
        )
        for index, (keys, location) in enumerate(scenarios):
            with self.subTest(keys=keys):
                data = _type_data()
                target = data
                for key in keys[:-1]:
                    target = target.setdefault(key, {})
                target[keys[-1]] = 1
                with self.assertRaisesRegex(
                    ValueError, "unknown settings"
                ) as caught:
                    self._load(f"unknownproject{index}", data)
                self.assertIn(location, str(caught.exception))
                self.assertIn(keys[-1], str(caught.exception))

    def test_unknown_keys_are_reported_in_sorted_order(self) -> None:
        """Multiple typos produce a deterministic, actionable error."""

        data = _type_data()
        data["zeta_typo"] = 1
        data["alpha_typo"] = 2
        with self.assertRaisesRegex(
            ValueError, r"unknown settings: alpha_typo, zeta_typo"
        ):
            self._load("severalunknown", data)

    def test_optional_text_fields_are_stripped(self) -> None:
        """Normalize optional labels, guidance, and example strings."""

        data = _type_data()
        data.update({
            "display_name": "  A title  ",
            "answer_guidance": "  Respond briefly.  ",
            "welcome_prompts": [" First question ", " Second question "],
            "suggestions": [" Try this "],
        })
        item = self._load("stripped", data)
        self.assertEqual(item.display_name, "A title")
        self.assertEqual(item.answer_guidance, "Respond briefly.")
        self.assertEqual(item.welcome_prompts,
                         ("First question", "Second question"))
        self.assertEqual(item.suggestions, ("Try this",))

    def test_suggestion_templates_are_checked(self) -> None:
        """Keep valid fill-in questions; reject bad intents or names."""

        data = _type_data()
        data["suggestion_templates"] = {
            "explain": [
                "  Explain {topic} in {file} and {file2}.  ",
                "Which files mention {term}?",
            ],
        }
        item = self._load("templates", data)
        self.assertEqual(
            item.suggestion_templates,
            (
                ("explain", "Explain {topic} in {file} and {file2}."),
                ("explain", "Which files mention {term}?"),
            ),
        )
        self.assertEqual(self._load("no-templates", _type_data())
                         .suggestion_templates, ())
        for index, value in enumerate((
            [],
            {"unknown": "Explain {file}."},
            {"explain": " "},
            {"explain": 3},
            {"explain": "Explain {paper}."},
            {"explain": "Explain {file."},
            {"explain": ["Explain {file}.", ""]},
        )):
            with self.subTest(value=value):
                data = _type_data()
                data["suggestion_templates"] = value
                with self.assertRaisesRegex(
                    ValueError, "suggestion_templates"
                ):
                    self._load(f"badtemplates{index}", data)

    def test_welcome_templates_are_checked(self) -> None:
        """Keep valid fill-in headings; reject bad text or placeholders."""

        data = _type_data()
        data["welcome_templates"] = ["  What about {topic}?  ", "Hello."]
        item = self._load("welcome", data)
        self.assertEqual(
            item.welcome_templates, ("What about {topic}?", "Hello.")
        )
        self.assertEqual(
            self._load("no-welcome", _type_data()).welcome_templates, ()
        )
        for index, value in enumerate((
            "What about {topic}?",
            [" "],
            [3],
            ["What about {paper}?"],
            ["What about {topic?"],
        )):
            with self.subTest(value=value):
                data = _type_data()
                data["welcome_templates"] = value
                with self.assertRaisesRegex(ValueError, "welcome_templates"):
                    self._load(f"badwelcome{index}", data)

    def test_packaged_types_guide_adding_sources(self) -> None:
        """Send questions about adding files to the assistant guide."""

        for type_id, item in load_project_types().items():
            with self.subTest(type_id=type_id):
                self.assertNotIn("source_help", item.intents)
                intent = item.intents["assistant_help"]
                self.assertEqual(intent.tool.name, "assistant_guide")
                self.assertTrue(
                    any(
                        pattern.fullmatch("how do I add my papers")
                        for pattern in intent.shortcuts
                    )
                )
                self.assertTrue(
                    any(
                        pattern.fullmatch("how to drag files")
                        for pattern in intent.shortcuts
                    )
                )
                self.assertEqual(
                    item.suggestions[:2],
                    ("What can you do for me?", "How do I add my files?"),
                )
                # Shown in a project without sources: each can be sent as
                # it is, with nothing to fill in.
                for text in item.suggestions:
                    self.assertNotIn("…", text)
                    self.assertNotIn("...", text)

    def test_packaged_suggestion_templates_name_their_intents(self) -> None:
        """Every packaged type has fill-in questions for its own intents."""

        for type_id, item in load_project_types().items():
            with self.subTest(type_id=type_id):
                self.assertTrue(item.suggestion_templates)
                self.assertTrue(item.welcome_templates)
                self.assertLessEqual(
                    {intent for intent, _ in item.suggestion_templates},
                    set(item.intents),
                )

    def test_missing_required_and_invalid_text_fields(self) -> None:
        """Reject missing, blank, or non-string required descriptions."""

        fields = (
            "display_name", "description", "retrieval_instruction",
            "system_prompt",
        )
        counter = 0
        for field in fields:
            for value in (None, "  ", 3, [], True):
                with self.subTest(field=field, value=value):
                    data = _type_data()
                    data[field] = value
                    with self.assertRaisesRegex(ValueError, field):
                        self._load(f"text{counter}", data)
                    counter += 1
        for field in fields:
            with self.subTest(missing=field):
                data = _type_data()
                del data[field]
                with self.assertRaisesRegex(ValueError, field):
                    self._load(f"missing{field}", data)

    def test_optional_lists_must_contain_nonblank_text(self) -> None:
        """Validate both optional display-list fields independently."""

        for index, (field, value) in enumerate(
            (field, value)
            for field in ("welcome_prompts", "suggestions")
            for value in ("text", [""], [17], [None], {})
        ):
            with self.subTest(field=field, value=value):
                data = _type_data()
                data[field] = value
                with self.assertRaisesRegex(ValueError, field):
                    self._load(f"list{index}", data)

    def test_extension_validation(self) -> None:
        """Require a nonempty suffix list and preserve lowercase output."""

        for index, values in enumerate(
            ([], "py", ["py"], ["."], [".py", ""])
        ):
            with self.subTest(values=values):
                data = _type_data()
                data["extensions"] = values
                with self.assertRaisesRegex(ValueError, "extensions|suffix"):
                    self._load(f"suffix{index}", data)
        data = _type_data()
        data["extensions"] = [".PY", ".Md"]
        self.assertEqual(
            self._load("uppercase", data).extensions,
            (".py", ".md"),
        )

    def test_extensions_use_repository_scanner_grammar(
        self,
    ) -> None:
        """Reject wildcard patterns that the repository scanner rejects."""

        data = _type_data()
        data["extensions"] = [".py*"]
        with self.assertRaisesRegex(ValueError, "suffix|extensions"):
            self._load("wildcard", data)

    def test_normalized_extension_duplicates_are_removed(self) -> None:
        """Deduplicate equivalent suffixes using the scanner's grammar."""

        data = _type_data()
        data["extensions"] = [".PY", ".py", ".tar.GZ", ".TAR.gz"]
        self.assertEqual(
            self._load("deduplicated", data).extensions,
            (".py", ".tar.gz"),
        )

    def test_invalid_literal_extension_patterns(self) -> None:
        """Reject unsafe suffixes before scanning a project."""

        for index, extension in enumerate((
            ".py*", ".pdf?", ".py/file", ".py file", ".py\\ext",
            ".", ".py!", ".py;",
        )):
            with self.subTest(extension=extension):
                data = _type_data()
                data["extensions"] = [extension]
                with self.assertRaisesRegex(ValueError, "suffix"):
                    self._load(f"unsafe-suffix{index}", data)

    def test_positive_file_size_requires_integer_not_boolean(self) -> None:
        """Do not interpret booleans or numeric strings as byte counts."""

        for index, value in enumerate((None, 0, -5, True, 12.5, "4096")):
            with self.subTest(value=value):
                data = _type_data()
                data["max_file_bytes"] = value
                with self.assertRaisesRegex(ValueError, "max_file_bytes"):
                    self._load(f"bytes{index}", data)
        data = _type_data()
        data["max_file_bytes"] = 1
        self.assertEqual(self._load("onebyte", data).max_file_bytes, 1)

    def test_nested_fields_require_json_objects(self) -> None:
        """Reject malformed capabilities, history, and intents objects."""

        for index, (field, value) in enumerate(
            (field, value)
            for field in ("capabilities", "history", "intents")
            for value in ([], None, "text", 9)
        ):
            with self.subTest(field=field, value=value):
                data = _type_data()
                data[field] = value
                with self.assertRaisesRegex(ValueError, field):
                    self._load(f"object{index}", data)

    def test_code_graph_accepts_true_false_auto_and_rejects_others(
        self,
    ) -> None:
        """Accept each canonical graph setting, excluding numeric aliases."""

        for index, value in enumerate((True, False, "auto")):
            data = _type_data()
            data["capabilities"] = {"code_graph": value}
            self.assertEqual(self._load(f"graphok{index}", data).code_graph,
                             value)
        for index, value in enumerate((1, 0, None, "yes", "AUTO", [])):
            with self.subTest(value=value):
                data = _type_data()
                data["capabilities"] = {"code_graph": value}
                with self.assertRaisesRegex(ValueError, "code_graph"):
                    self._load(f"graphbad{index}", data)

    def test_document_headers_accepts_booleans_only(self) -> None:
        """Default to no paper index and reject non-boolean settings."""

        self.assertFalse(
            self._load("paperdefault", _type_data()).document_headers
        )
        for index, value in enumerate((True, False)):
            data = _type_data()
            data["capabilities"] = {"document_headers": value}
            self.assertIs(
                self._load(f"paperok{index}", data).document_headers, value
            )
        for index, value in enumerate((1, 0, None, "true", [])):
            with self.subTest(value=value):
                data = _type_data()
                data["capabilities"] = {"document_headers": value}
                with self.assertRaisesRegex(ValueError, "document_headers"):
                    self._load(f"paperbad{index}", data)

    def test_retired_papers_strategy_and_settings_are_rejected(self):
        """Reject obsolete configuration with and without headers."""

        for enabled in (False, True):
            with self.subTest(document_headers=enabled):
                data = _type_data()
                data["capabilities"] = {
                    "document_headers": enabled,
                }
                intent = next(iter(data["intents"].values()))
                intent["retrieval"] = {
                    "mode": "search", "strategy": "papers",
                }
                with self.assertRaisesRegex(
                    ValueError, "retrieval' strategy"
                ):
                    self._load(f"retiredpapers{enabled}", data)

        for index, key in enumerate((
            "max_papers", "passages_per_paper",
        )):
            with self.subTest(key=key):
                data = _type_data()
                intent = next(iter(data["intents"].values()))
                intent["retrieval"] = {
                    "mode": "search", "strategy": "source_first",
                    key: 2,
                }
                with self.assertRaisesRegex(ValueError, key):
                    self._load(f"retiredsetting{index}", data)

    def test_source_first_strategy_is_generic_and_opt_in(self) -> None:
        """Allow source-first without paper indexing or stored card kinds."""

        data = _type_data()
        intent = next(iter(data["intents"].values()))
        intent["retrieval"] = {
            "mode": "search", "strategy": "source_first",
            "max_sources": 4, "passages_per_source": 1,
        }
        config = self._load("sourcefirst", data)
        self.assertFalse(config.document_headers)
        self.assertFalse(config.source_cards_enabled)
        selected = next(iter(config.intents.values()))
        self.assertEqual(selected.retrieval_strategy, "source_first")
        self.assertEqual(selected.max_sources, 4)
        self.assertEqual(selected.passages_per_source, 1)
        self.assertEqual(
            selected.source_limits().max_sources, 4
        )
        self.assertEqual(
            selected.source_limits().passages_per_source, 1
        )
        default_data = _type_data()
        next(iter(default_data["intents"].values()))["retrieval"] = {
            "mode": "search", "strategy": "source_first",
        }
        default = next(iter(self._load(
            "sourcefirstdefaults", default_data
        ).intents.values()))
        self.assertEqual(default.source_limits().max_sources, 3)
        self.assertEqual(default.source_limits().passages_per_source, 1)
        self.assertEqual(
            project_type("literature").intents[
                "question_answering"
            ].retrieval_strategy,
            "source_first",
        )

    def test_packaged_literature_type_indexes_papers(self) -> None:
        """Index papers for literature projects but not for code projects."""

        literature = project_type("literature")
        self.assertTrue(literature.document_headers)
        self.assertFalse(project_type("code").document_headers)
        for intent_id in ("question_answering", "compare_sources",
                          "report_generation"):
            with self.subTest(intent=intent_id):
                self.assertEqual(
                    literature.intents[intent_id].retrieval_strategy,
                    "source_first",
                )
        limits = literature.intents["compare_sources"].source_limits()
        self.assertEqual(
            (limits.max_sources, limits.passages_per_source,
             limits.max_passages, limits.max_tokens),
            (12, 3, 32, 16000),
        )

    def test_source_first_limits_are_per_intent_and_validated(self):
        data = _type_data()
        intent = next(iter(data["intents"].values()))
        intent["retrieval"] = {
            "mode": "search", "strategy": "source_first",
            "max_sources": 7, "passages_per_source": 3,
            "max_passages": 12, "evidence_tokens": 7500,
            "coverage": "exhaustive",
        }
        loaded = next(iter(self._load(
            "sourcebudgetok", data
        ).intents.values()))
        self.assertEqual(
            loaded.source_limits().max_sources, 7
        )
        self.assertEqual(loaded.source_limits().max_passages, 12)
        self.assertEqual(loaded.source_limits().max_tokens, 7500)
        self.assertEqual(loaded.source_limits().coverage, "exhaustive")
        invalid = (
            ("max_sources", True),
            ("passages_per_source", 0),
            ("max_passages", 201),
            ("evidence_tokens", 999),
            ("coverage", "all"),
        )
        for count, (key, value) in enumerate(invalid):
            with self.subTest(key=key, value=value):
                original = intent["retrieval"][key]
                intent["retrieval"][key] = value
                try:
                    with self.assertRaisesRegex(ValueError, key):
                        self._load(f"sourcebudgetbad{count}", data)
                finally:
                    intent["retrieval"][key] = original

    def test_source_first_limits_cannot_be_ignored_by_other_modes(self):
        data = _type_data()
        intent = next(iter(data["intents"].values()))
        for count, (mode, strategy) in enumerate((
            ("search", "hybrid"), ("document", "source_first"),
            ("none", "source_first"),
        )):
            with self.subTest(mode=mode, strategy=strategy):
                intent["retrieval"] = {
                    "mode": mode, "strategy": strategy,
                    "max_passages": 8,
                }
                with self.assertRaisesRegex(ValueError, "source-first"):
                    self._load(f"budgetmode{count}", data)

    def test_history_recent_turns_range(self) -> None:
        """Accept zero through one hundred turns, rejecting invalid values."""

        for index, value in enumerate((0, 1, 20, 21, 99, 100)):
            data = _type_data()
            data["history"]["recent_turns"] = value
            self.assertEqual(
                self._load(f"recentok{index}", data).recent_turns,
                value,
            )
        for index, value in enumerate((-1, 101, "2", None, False, 2.5)):
            with self.subTest(value=value):
                data = _type_data()
                data["history"]["recent_turns"] = value
                with self.assertRaisesRegex(ValueError, "recent_turns"):
                    self._load(f"recentbad{index}", data)

    def test_intents_and_default_intent_must_be_consistent(self) -> None:
        """Reject empty mappings and missing default-intent references."""

        for index, (field, value, error) in enumerate((
            ("intents", {}, "at least one intent"),
            ("default_intent", "missing", "default_intent"),
        )):
            data = _type_data()
            data[field] = value
            with self.assertRaisesRegex(ValueError, error):
                self._load(f"defaultbad{index}", data)
        data = _type_data()
        data["intents"]["second"] = {
            "description": "Answer another question.",
            "system_prompt": "Be concise.",
        }
        data["default_intent"] = "second"
        self.assertEqual(
            self._load("defaultsecond", data).default_intent,
            "second",
        )

    def test_source_card_capability_is_checked(self) -> None:
        """Accept true, false and a name in lower case, nothing else."""

        data = _type_data()
        data["capabilities"] = {"source_cards": {
            "enabled": True, "kind": "literature_v2", "automatic": False,
        }}
        config = self._load("cards", data)
        self.assertTrue(config.source_cards_enabled)
        self.assertFalse(config.source_cards_automatic)
        self.assertEqual(config.source_card_kind, "literature_v2")
        for index, (field, value, message) in enumerate((
            ("enabled", 1, "enabled must be true or false"),
            ("enabled", None, "enabled must be true or false"),
            ("automatic", "yes", "automatic must be true or false"),
            ("kind", "Literature", "snake-case"),
            ("kind", "", "snake-case"),
            ("kind", 2, "snake-case"),
            ("kinds", "literature", "unknown settings"),
        )):
            with self.subTest(field=field, value=value):
                data["capabilities"]["source_cards"] = {field: value}
                with self.assertRaisesRegex(ValueError, message):
                    self._load(f"badcards{index}", data)

    def test_new_project_limits_have_bounds(self) -> None:
        """Refuse numbers that no temperature and no length can have."""

        for index, (field, value, message) in enumerate((
            ("temperature", 10**400, "must be finite"),
            ("thinking_temperature", 10**400, "must be finite"),
            ("thinking_temperature", 2.01, "between 0 and 2"),
            ("max_new_tokens", 0, "positive or null"),
            ("max_new_tokens", True, "positive or null"),
            ("max_new_tokens", 1.0, "positive or null"),
        )):
            with self.subTest(field=field, value=value):
                data = _type_data()
                data["generation"] = {field: value}
                with self.assertRaisesRegex(ValueError, message):
                    self._load(f"badlimit{index}", data)


if __name__ == "__main__":
    unittest.main()
