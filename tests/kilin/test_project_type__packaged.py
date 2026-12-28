"""Test the project types that come with KíLín.

Read the real JSON files and check what other parts rely on, without
asserting their texts, which are meant to be edited.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest

from kilin import project
from kilin.project_type import (
    MEMORY_INDEXING_CHOICES,
    HISTORY_POLICY_CHOICES,
    RETRIEVAL_MODE_CHOICES,
    RETRIEVAL_STRATEGY_CHOICES,
    PROJECT_TYPES_DIR,
    Intent,
    ConversationMemorySettings,
    ProjectType,
    load_project_types,
    project_type,
)


class TestPackagedProjectTypes(unittest.TestCase):
    """Check real JSON files without asserting their mutable prose."""

    def test_builtin_types_load_as_independent_json_files(self) -> None:
        """All packaged JSON files are parsed in deterministic file order."""

        paths = sorted(PROJECT_TYPES_DIR.glob("*.json"))
        self.assertGreaterEqual(len(paths), 2)
        types = load_project_types()
        self.assertEqual(list(types), [path.stem for path in paths])
        self.assertIn("code", types)
        self.assertIn("literature", types)
        self.assertEqual(
            project.project_type_ids(), tuple(types)
        )
        for path in paths:
            with self.subTest(type_id=path.stem):
                raw = json.loads(path.read_text(encoding="utf-8"))
                definition = types[path.stem]
                self.assertIsInstance(definition, ProjectType)
                self.assertEqual(definition.id, path.stem)
                self.assertEqual(project_type(path.stem), definition)
                self.assertIsNot(project_type(path.stem), definition)
                self.assertEqual(
                    definition.extensions,
                    tuple(ext.lower() for ext in raw["extensions"]),
                )
                self.assertEqual(
                    definition.max_file_bytes, raw["max_file_bytes"]
                )
                self.assertEqual(
                    list(definition.intents), list(raw["intents"])
                )
                self.assertIn(definition.default_intent, definition.intents)
                self.assertTrue(definition.retrieval_instruction)
                self.assertTrue(definition.system_prompt)
                self.assertTrue(definition.description)
                self.assertTrue(definition.display_name)

    def test_brainstorming_ids_and_labels_are_explicit(self) -> None:
        """Creative and grounded brainstorming keep distinct type contracts.

        """

        types = load_project_types()
        self.assertNotIn("brainstorming", types)
        self.assertEqual(next(iter(types)), "code")
        self.assertEqual(
            types["creative_brainstorming"].display_name,
            "Brainstorming (Creative)",
        )
        self.assertEqual(
            types["grounded_brainstorming"].display_name,
            "Brainstorming (Grounded)",
        )
        self.assertIn(
            "open_ideation", types["creative_brainstorming"].intents
        )
        self.assertNotIn(
            "open_ideation", types["grounded_brainstorming"].intents
        )
        for type_id in (
            "creative_brainstorming", "grounded_brainstorming"
        ):
            with self.subTest(type_id=type_id):
                self.assertEqual(
                    project.default_project_profile(type_id).type_id,
                    type_id,
                )

    def test_packaged_conditional_answer_guidance_respects_opt_outs(self):
        """Keep all project-owned conditions explicit, including writing."""

        for type_id, config in load_project_types().items():
            with self.subTest(type_id=type_id):
                settings = dict(config.conditional_answer_guidance)
                self.assertEqual(len(settings), 4)
                self.assertTrue(all(isinstance(v, str)
                                    for v in settings.values()))
                for intent in config.intents.values():
                    guidance = dict(intent.conditional_answer_guidance)
                    for name, value in intent.conditional_prompts:
                        if value is False:
                            self.assertIs(guidance[name], False)
        writing = project_type("writing").intents["grounded_writing"]
        guidance = dict(writing.conditional_answer_guidance)
        self.assertIn("Evidence notes", guidance["evidence_available"])
        self.assertIs(guidance["multiple_sources"], False)

    def test_brainstorming_guidance_is_scoped_to_the_intent(self) -> None:
        """Keep divergent ideation separate from refinement and evaluation."""

        for type_id in (
            "creative_brainstorming", "grounded_brainstorming",
        ):
            with self.subTest(type_id=type_id):
                config = project_type(type_id)
                self.assertNotIn("wild-card", config.answer_guidance)
                self.assertNotIn("set of hypotheses", config.answer_guidance)
                for name in (
                    "grounded_ideation", "develop_idea", "evidence_check",
                    "research_context", "cross_domain",
                    "challenge_assumptions",
                ):
                    self.assertTrue(config.intents[name].answer_guidance)
                self.assertIn("selected idea",
                              config.intents["develop_idea"].answer_guidance)
                self.assertIn("provisional",
                              config.intents["evidence_check"].answer_guidance)
                self.assertIn("Do not introduce new hypotheses",
                              config.intents["evidence_check"].system_prompt)
        creative = project_type("creative_brainstorming")
        self.assertIn("wild-card",
                      creative.intents["open_ideation"].answer_guidance)

    def test_packaged_generation_defaults_are_explicit(self) -> None:
        """Use nonzero, type-specific temperatures without thinking."""

        expected_temperatures = {
            "code": 0.2,
            "literature": 0.3,
            "reviewing": 0.2,
            "writing": 0.6,
            "grounded_brainstorming": 0.6,
            "creative_brainstorming": 0.9,
        }
        for type_id, definition in load_project_types().items():
            with self.subTest(type_id=type_id):
                self.assertIs(definition.generation_thinking, False)
                self.assertIsNotNone(definition.generation_temperature)
                self.assertGreater(definition.generation_temperature, 0)
                if type_id in expected_temperatures:
                    self.assertEqual(
                        definition.generation_temperature,
                        expected_temperatures[type_id],
                    )
                profile = project.default_project_profile(type_id)
                self.assertIs(profile.thinking, False)
                self.assertEqual(
                    profile.temperature, definition.generation_temperature
                )

    def test_packaged_intents_are_valid_and_usable(self) -> None:
        """Exercise parsed options for every current and future intent."""

        for type_id, definition in load_project_types().items():
            with self.subTest(type_id=type_id):
                self.assertTrue(definition.intents)
                self.assertGreater(definition.max_file_bytes, 0)
                self.assertGreaterEqual(definition.recent_turns, 0)
                self.assertTrue(definition.extensions)
                for intent_id, intent in definition.intents.items():
                    with self.subTest(type_id=type_id, intent=intent_id):
                        self.assertIsInstance(intent, Intent)
                        self.assertEqual(intent.intent_id, intent_id)
                        self.assertTrue(intent.description)
                        self.assertIn(
                            intent.history_policy,
                            HISTORY_POLICY_CHOICES,
                        )
                        self.assertIn(
                            intent.retrieval_mode,
                            RETRIEVAL_MODE_CHOICES,
                        )
                        self.assertIn(
                            intent.retrieval_strategy,
                            RETRIEVAL_STRATEGY_CHOICES,
                        )
                        if intent.tool is None:
                            self.assertTrue(intent.system_prompt)
                        else:
                            self.assertEqual(intent.retrieval_mode, "none")
                        for shortcut in intent.shortcuts:
                            self.assertIsInstance(shortcut, re.Pattern)
                            self.assertTrue(shortcut.flags & re.IGNORECASE)

    def test_descriptions_name_intents_of_their_own_type(self) -> None:
        """The router reads "(fact_finding)" as the intent to take instead."""

        # Literature has no paper_summary. But with research_briefing, the
        # right name, the router gives some ordinary questions to a tool.
        # Before this text changes, try the new one with the real router.
        known = {("literature", "report_generation"): {"paper_summary"}}
        count = 0
        for type_id, definition in load_project_types().items():
            for intent_id, intent in definition.intents.items():
                # Quoted examples and paths can contain other names.
                text = re.sub(r"""(?<!\w)(['"]).*?\1(?!\w)""", "",
                              intent.description)
                names = set(re.findall(
                    r"(?<![\w/])[a-z]+(?:_[a-z]+)+(?![\w/])", text))
                count += len(names)
                with self.subTest(type_id=type_id, intent_id=intent_id):
                    self.assertEqual(
                        names - set(definition.intents),
                        known.get((type_id, intent_id), set()),
                    )
        self.assertGreater(count, 20)

    def test_packaged_conversation_memory_defaults(self) -> None:
        """Type defaults are explicit, including reviewing and writing."""

        expected_enabled = {
            "writing", "creative_brainstorming", "grounded_brainstorming",
            "reviewing",
        }
        for name, definition in load_project_types().items():
            with self.subTest(type_id=name):
                self.assertIsInstance(
                    definition.conversation_memory,
                    ConversationMemorySettings,
                )
                memory = definition.conversation_memory
                self.assertEqual(memory.enabled, name in expected_enabled)
                self.assertEqual(memory.questions, "all")
                self.assertEqual(memory.answers, "selected")
                self.assertEqual(memory.max_hits, 4)
                self.assertEqual(memory.max_tokens, 2000)
                self.assertTrue(definition.exclude_disliked_answers)
                self.assertTrue(
                    all(intent.memory_indexing in MEMORY_INDEXING_CHOICES
                        for intent in definition.intents.values())
                )
        for name in (
            "code", "literature", "creative_brainstorming",
            "grounded_brainstorming",
        ):
            intent = project_type(name).intents["small_talk"]
            self.assertEqual(intent.memory_indexing, "never")
            self.assertFalse(intent.memory_read)
        for name in ("code", "literature"):
            intent = project_type(name).intents["project_inventory"]
            self.assertEqual(intent.memory_indexing, "explicit")
            self.assertFalse(intent.memory_read)
        self.assertNotIn("small_talk", project_type("reviewing").intents)
        self.assertEqual(
            project_type("reviewing").intents["review_writing"]
            .memory_indexing, "never",
        )


    def test_only_packaged_small_talk_disables_thinking(self) -> None:
        """Other packaged intents inherit the configured session setting."""

        for type_id in ("code", "literature"):
            for intent_id, intent in project_type(type_id).intents.items():
                with self.subTest(type_id=type_id, intent_id=intent_id):
                    if intent_id == "small_talk":
                        self.assertIs(intent.thinking, False)
                    else:
                        self.assertIsNone(intent.thinking)

    def test_packaged_defaults_follow_current_json_configuration(self) -> None:
        """Project profiles adopt configured file suffixes and size limits."""

        for type_id in load_project_types():
            with self.subTest(type_id=type_id):
                definition = project_type(type_id)
                profile = project.default_project_profile(type_id)
                self.assertEqual(profile.type_id, type_id)
                self.assertEqual(profile.extensions, definition.extensions)
                self.assertEqual(
                    profile.max_file_bytes, definition.max_file_bytes
                )
                self.assertGreater(profile.target_tokens, 0)
                self.assertLessEqual(
                    profile.target_tokens, profile.max_tokens
                )

    def test_every_packaged_file_rejects_unknown_fields(self) -> None:
        """Reject typos at every configuration level in every JSON file."""

        definitions = {
            path.stem: json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(PROJECT_TYPES_DIR.glob("*.json"))
        }
        self.assertGreaterEqual(len(definitions), 2)
        count = 0
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for type_id, data in definitions.items():
                intent_id = next(iter(data["intents"]))
                locations = (
                    ("", ()),
                    (".capabilities", ("capabilities",)),
                    (".history", ("history",)),
                    (f".intents.{intent_id}", ("intents", intent_id)),
                    (
                        f".intents.{intent_id}.history",
                        ("intents", intent_id, "history"),
                    ),
                    (
                        f".intents.{intent_id}.retrieval",
                        ("intents", intent_id, "retrieval"),
                    ),
                )
                for location, keys in locations:
                    with self.subTest(type_id=type_id, location=location):
                        changed = deepcopy(definitions)
                        target = changed[type_id]
                        for key in keys:
                            target = target.setdefault(key, {})
                        target["unrecognized_setting"] = True
                        directory = root / f"case{count}"
                        directory.mkdir()
                        for name, content in changed.items():
                            (directory / f"{name}.json").write_text(
                                json.dumps(content), encoding="utf-8"
                            )
                        with self.assertRaisesRegex(
                            ValueError, "unknown settings"
                        ) as caught:
                            load_project_types(directory)
                        self.assertIn(
                            f"{type_id}{location}", str(caught.exception)
                        )
                        self.assertIn(
                            "unrecognized_setting", str(caught.exception)
                        )
                        count += 1
                tool_id = next(
                    (
                        name for name, intent in data["intents"].items()
                        if "tool" in intent
                    ),
                    None,
                )
                if tool_id is not None:
                    with self.subTest(type_id=type_id, location="tool"):
                        changed = deepcopy(definitions)
                        changed[type_id]["intents"][tool_id]["tool"][
                            "unrecognized_setting"
                        ] = True
                        directory = root / f"case{count}"
                        directory.mkdir()
                        for name, content in changed.items():
                            (directory / f"{name}.json").write_text(
                                json.dumps(content), encoding="utf-8"
                            )
                        with self.assertRaisesRegex(
                            ValueError, "unknown settings"
                        ) as caught:
                            load_project_types(directory)
                        self.assertIn(
                            f"{type_id}.intents.{tool_id}.tool",
                            str(caught.exception),
                        )
                        count += 1

    def test_packaged_files_accept_textual_and_intent_edits(self) -> None:
        """Modified descriptions and intent IDs preserve schema validity."""

        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            for path in PROJECT_TYPES_DIR.glob("*.json"):
                raw = json.loads(path.read_text(encoding="utf-8"))
                raw["display_name"] = "A revised name"
                raw["description"] = "A revised description"
                raw["system_prompt"] = "A revised system prompt"
                raw["retrieval_instruction"] = "A revised instruction"
                raw["welcome_prompts"] = ["A new welcome prompt"]
                raw["suggestions"] = ["A new suggestion"]
                raw["intents"] = {
                    "new_intent": {
                        "description": "A replacement intent.",
                        "system_prompt": "Reply to the user.",
                    }
                }
                raw["default_intent"] = "new_intent"
                raw["suggestion_templates"] = {
                    "new_intent": "Explain {file}."
                }
                (folder / path.name).write_text(
                    json.dumps(raw), encoding="utf-8"
                )
            definitions = load_project_types(folder)
            self.assertIn("code", definitions)
            self.assertIn("literature", definitions)
            for definition in definitions.values():
                self.assertEqual(definition.default_intent, "new_intent")
                self.assertEqual(list(definition.intents), ["new_intent"])
                self.assertEqual(definition.display_name, "A revised name")


if __name__ == "__main__":
    unittest.main()
