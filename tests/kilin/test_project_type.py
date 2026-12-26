"""Test loading project types, their defaults, and their memory policy.

Exercise folders with small definitions: order, damaged files, the cache,
and what a type sets for new projects. The other modules of this name cover
the packaged types, the fields, and the catalog of a running KíLín.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import replace
import json
import unittest
from unittest.mock import patch

import kilin
from kilin import project
from kilin.project_type import (
    MEMORY_ANSWER_CHOICES,
    MEMORY_INDEXING_CHOICES,
    MEMORY_QUESTION_CHOICES,
    ConversationMemorySettings,
    load_project_types,
    project_type,
)

from tests.kilin._project_type_support import ProjectTypeFixture, _type_data


class TestProjectGenerationDefaults(ProjectTypeFixture):
    """Check type-provided creation defaults and saved-profile precedence."""

    def test_generation_defaults_are_optional_and_independent(self) -> None:
        """Omitted keys inherit packaged settings independently."""

        base = self._load("no-generation", _type_data())
        self.assertIsNone(base.generation_thinking)
        self.assertIsNone(base.generation_temperature)

        raw = _type_data()
        raw["generation"] = {"thinking": False}
        thinking = self._load("thinking-only", raw)
        self.assertIs(thinking.generation_thinking, False)
        self.assertIsNone(thinking.generation_temperature)

        raw = _type_data()
        raw["generation"] = {"temperature": 0.9}
        temperature = self._load("temperature-only", raw)
        self.assertIsNone(temperature.generation_thinking)
        self.assertEqual(temperature.generation_temperature, 0.9)

        raw = _type_data()
        raw["generation"] = {"thinking": True, "temperature": 0}
        both = self._load("both", raw)
        self.assertIs(both.generation_thinking, True)
        self.assertEqual(both.generation_temperature, 0.0)

    def test_generation_rejects_invalid_settings(self) -> None:
        """Reject invalid, misspelled, and nonfinite defaults on load."""

        cases = (
            (None, "object"),
            ([], "object"),
            ({"unexpected": True}, "unknown settings"),
            ({"thinking": None}, "generation' thinking must be true"),
            ({"thinking": 1}, "generation' thinking must be true"),
            ({"thinking": "false"}, "generation' thinking must be true"),
            ({"temperature": None}, "generation.temperature"),
            ({"temperature": True}, "generation.temperature"),
            ({"temperature": "0.9"}, "generation.temperature"),
            ({"temperature": -0.1}, "generation.temperature"),
            ({"temperature": float("nan")}, "generation.temperature"),
            ({"temperature": float("inf")}, "generation.temperature"),
        )
        for index, (generation, error) in enumerate(cases):
            with self.subTest(generation=generation):
                raw = _type_data()
                raw["generation"] = generation
                with self.assertRaisesRegex(ValueError, error):
                    self._load(f"bad-generation-{index}", raw)

    def test_creation_writes_defaults_but_explicit_settings_win(self) -> None:
        """Saved settings remain authoritative after type defaults change."""

        from kilin.workspace import prepare_sources_workspace

        raw = _type_data()
        raw["generation"] = {"thinking": False, "temperature": 0.9}
        definition = replace(self._load("creative", raw), id="code")
        with patch(
            "kilin.project.load_project_types",
            return_value={"code": definition},
        ):
            default = project.default_project_profile("code")
            self.assertIs(default.thinking, False)
            self.assertEqual(default.temperature, 0.9)

            created = project.initialize_project(
                self.root / "default-project", "code"
            )
            self.assertIs(created.profile.thinking, False)
            self.assertEqual(created.profile.temperature, 0.9)

            explicit = prepare_sources_workspace(
                [], "code", self.root / "explicit-project",
                settings={"thinking": True, "temperature": 0.4},
            )
            self.assertIs(explicit.profile.thinking, True)
            self.assertEqual(explicit.profile.temperature, 0.4)

        reopened = project.open_project(created.root)
        self.assertIs(reopened.profile.thinking, False)
        self.assertEqual(reopened.profile.temperature, 0.9)
        updated = project.configure_project(
            created.root, {"thinking": True, "temperature": 0.3}
        )
        self.assertIs(updated.profile.thinking, True)
        self.assertEqual(updated.profile.temperature, 0.3)
        self.assertEqual(
            project.open_project(created.root).profile.temperature, 0.3
        )


class TestConversationMemoryPolicy(ProjectTypeFixture):
    """Validate the new schema without legacy fallback processing."""

    def test_minimal_new_schema_and_intent_defaults(self) -> None:
        """Memory and disliked history are distinct validated policies."""

        item = self._load("defaultmemory", _type_data())
        self.assertEqual(item.conversation_memory.questions, "all")
        self.assertEqual(item.conversation_memory.answers, "selected")
        self.assertTrue(item.exclude_disliked_answers)
        self.assertEqual(item.intents["explain"].memory_indexing,
                         "automatic")
        self.assertTrue(item.intents["explain"].memory_read)
        self.assertEqual(MEMORY_QUESTION_CHOICES, ("all", "none"))
        self.assertEqual(MEMORY_ANSWER_CHOICES,
                         ("none", "selected", "all"))
        self.assertIs(kilin.ConversationMemorySettings,
                      ConversationMemorySettings)

    def test_required_settings_have_no_legacy_fallback(self) -> None:
        """Old type documents cannot be loaded as the new format."""

        for index, removed in enumerate((
            "conversation_memory", "exclude_disliked_answers",
        )):
            data = _type_data()
            if removed == "conversation_memory":
                del data["conversation_memory"]
            else:
                del data["history"][removed]
            with self.subTest(removed=removed):
                with self.assertRaisesRegex(ValueError, removed):
                    self._load(f"memorymissing{index}", data)

    def test_global_memory_values_are_strictly_validated(self) -> None:
        """Reject invalid values, missing fields, and unknown settings."""

        invalid = (
            ("enabled", 1),
            ("enabled", "true"),
            ("questions", "selected"),
            ("answers", "liked"),
            ("max_hits", 0),
            ("max_hits", 21),
            ("max_hits", True),
            ("max_tokens", 127),
            ("max_tokens", 20_001),
            ("max_tokens", 2000.0),
        )
        for index, (key, value) in enumerate(invalid):
            with self.subTest(key=key, value=value):
                data = _type_data()
                data["conversation_memory"][key] = value
                with self.assertRaisesRegex(ValueError, key):
                    self._load(f"memoryinvalid{index}", data)
        for index, key in enumerate((
            "enabled", "questions", "answers", "max_hits", "max_tokens",
        )):
            data = _type_data()
            del data["conversation_memory"][key]
            with self.subTest(missing=key):
                with self.assertRaisesRegex(ValueError, "requires"):
                    self._load(f"memoryfield{index}", data)
        data = _type_data()
        data["conversation_memory"]["unknown"] = True
        with self.assertRaisesRegex(ValueError, "unknown settings"):
            self._load("memoryunknown", data)

    def test_disliked_history_requires_a_boolean(self) -> None:
        """A disliked answer exclusion cannot accept a truthy integer."""

        for index, value in enumerate((None, 0, 1, "false", [])):
            data = _type_data()
            data["history"]["exclude_disliked_answers"] = value
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    ValueError, "exclude_disliked_answers"
                ):
                    self._load(f"dislikedinvalid{index}", data)
        data = _type_data()
        data["history"]["exclude_disliked_answers"] = False
        self.assertFalse(
            self._load("dislikeddisabled", data).exclude_disliked_answers
        )

    def test_intent_memory_policy_validation(self) -> None:
        """Indexing and read permissions are independent intent options."""

        for index, mode in enumerate(MEMORY_INDEXING_CHOICES):
            data = _type_data()
            data["intents"]["explain"]["memory"] = {
                "indexing": mode, "read": False,
            }
            result = self._load(f"intentmemory{index}", data)
            self.assertEqual(result.intents["explain"].memory_indexing, mode)
            self.assertFalse(result.intents["explain"].memory_read)
        for index, (field, value) in enumerate((
            ("indexing", "sometimes"), ("indexing", True),
            ("read", 1), ("read", "no"), ("unrecognized", False),
        )):
            data = _type_data()
            data["intents"]["explain"]["memory"] = {field: value}
            with self.subTest(field=field, value=value):
                with self.assertRaisesRegex(ValueError, field):
                    self._load(f"intentbadmemory{index}", data)


class TestProjectTypeLoading(ProjectTypeFixture):
    """Test file discovery, strict JSON, lookup, and process caching."""

    def test_discovery_order_and_custom_types(self) -> None:
        """A custom directory need not contain the two built-in types."""

        definitions = {"zeta": _type_data(), "alpha": _type_data()}
        types = load_project_types(self._folder("ordered", definitions))
        self.assertEqual(list(types), ["alpha", "zeta"])
        self.assertEqual(types["alpha"].id, "alpha")
        self.assertEqual(types["zeta"].id, "zeta")

    def test_missing_or_empty_directory_is_rejected(self) -> None:
        """Report the absence of JSON definitions explicitly."""

        for folder in (self.root / "missing", self.root / "empty"):
            with self.subTest(folder=folder):
                if folder.name == "empty":
                    folder.mkdir()
                with self.assertRaisesRegex(ValueError, "no project type"):
                    load_project_types(folder)

    def test_bad_json_and_non_object_roots(self) -> None:
        """Give descriptive errors for broken or non-object JSON input."""

        for name, content, message in (
            ("syntax", "{", "not valid JSON"),
            ("list", "[]", "one project type object"),
            ("null", "null", "one project type object"),
        ):
            with self.subTest(name=name):
                folder = self.root / name
                folder.mkdir()
                (folder / "samples.json").write_text(
                    content, encoding="utf-8"
                )
                with self.assertRaisesRegex(ValueError, message):
                    load_project_types(folder)

    def test_duplicate_keys_are_rejected_at_every_json_level(self) -> None:
        """Reject duplicate IDs rather than silently taking the last."""

        raw = json.dumps(_type_data())
        inputs = (
            '{"display_name":"a","display_name":"b"}',
            raw.replace(
                '"max_file_bytes": 4096',
                '"max_file_bytes": 4096, "max_file_bytes": 4096',
            ),
        )
        for index, content in enumerate(inputs):
            with self.subTest(index=index):
                folder = self.root / f"duplicate{index}"
                folder.mkdir()
                (folder / "samples.json").write_text(
                    content, encoding="utf-8"
                )
                with self.assertRaisesRegex(
                    ValueError, "Repeated keys in .*samples.json"
                ):
                    load_project_types(folder)

    def test_writing_default_intent_has_source_first_retrieval(self) -> None:
        """Prefer grounded writing without losing source-free editing.

        """

        definition = project_type("writing")
        self.assertEqual(definition.default_intent, "grounded_writing")
        grounded = definition.intents[definition.default_intent]
        self.assertIsNone(grounded.tool)
        self.assertEqual(grounded.retrieval_mode, "search")
        self.assertEqual(grounded.retrieval_strategy, "source_first")
        self.assertEqual(grounded.history_policy, "relevant")
        self.assertEqual(definition.intents["writing"].retrieval_mode,
                         "none")
        self.assertEqual(definition.intents["writing"].history_policy,
                         "recent")

    def test_writing_file_types_preserve_approved_defaults(self) -> None:
        """Keep Writing Assistant source formats from the base branch.

        """

        self.assertEqual(
            set(project_type("writing").extensions),
            {
                ".pdf", ".doc", ".docx", ".md", ".txt", ".tex",
                ".bib", ".bbl", ".py", ".m", ".ipynb", ".html",
            },
        )

    def test_lookup_reports_unknown_project_type(self) -> None:
        """Include valid type identifiers in an unknown-type error."""

        with self.assertRaisesRegex(ValueError, "Unknown project type"):
            project_type("not_a_packaged_type")

    def test_cached_folder_uses_original_objects_until_cleared(self) -> None:
        """A known directory remains cached until explicitly cleared."""

        folder = self._folder("cached")
        original = load_project_types(folder)
        raw = _type_data()
        raw["display_name"] = "A new title"
        (folder / "samples.json").write_text(
            json.dumps(raw), encoding="utf-8"
        )
        self.assertIs(load_project_types(folder), original)
        self.assertEqual(original["samples"].display_name,
                         "Experimental type")
        try:
            load_project_types.cache_clear()
            refreshed = load_project_types(folder)
            self.assertEqual(refreshed["samples"].display_name,
                             "A new title")
        finally:
            load_project_types.cache_clear()

    def test_invalid_kind_ids_are_rejected(self) -> None:
        """Validate IDs from filenames using the restricted ID grammar."""

        for name in ("BadName", "2invalid", "too" + "x" * 33):
            with self.subTest(name=name):
                folder = self._folder(name, {name: _type_data()})
                with self.assertRaisesRegex(ValueError, "Project type ID"):
                    load_project_types(folder)

    def test_later_file_with_unknown_field_fails_entire_directory(
        self,
    ) -> None:
        """A valid first JSON file must not mask a broken later file."""

        valid = _type_data()
        broken = _type_data()
        broken["misspelled_description"] = "not a valid field"
        folder = self._folder(
            "laterunknown", {"alpha": valid, "zeta": broken}
        )
        with self.assertRaisesRegex(
            ValueError, "zeta.*unknown settings.*misspelled_description"
        ):
            load_project_types(folder)

    def test_valid_kind_id_boundaries(self) -> None:
        """Allow valid separators and the largest permitted identifier."""

        for index, type_id in enumerate(("x", "a-b_c2", "a" * 32)):
            with self.subTest(type_id=type_id):
                folder = self._folder(f"valid{index}",
                                      {type_id: _type_data()})
                self.assertEqual(
                    load_project_types(folder)[type_id].id, type_id
                )


if __name__ == "__main__":
    unittest.main()
