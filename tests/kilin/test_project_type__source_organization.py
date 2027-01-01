"""Exercise source organization through the existing project-type parser.

The declaration layer must preserve structural-only plugin validation,
independent catalog diagnostics, ordinary intent behavior overrides, and
read-only opening. No files are assigned roles or linked in this PR.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from copy import deepcopy
from dataclasses import FrozenInstanceError
import importlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import kilin
from kilin.plugins import validate_project_type
from kilin.project_type import _parse_project_type
from tests.kilin._project_type_support import _type_data, _organized_type

_types = importlib.import_module("kilin.project_type")


class TestProjectTypeSourceOrganization(unittest.TestCase):
    """Keep declarations within the same parser and catalog contract."""

    def test_bundled_vocabulary_and_conservative_rules(self):
        defaults = {
            "code": "source", "literature": "document",
            "writing": "document", "reviewing": "unassigned",
            "grounded_brainstorming": "material",
            "creative_brainstorming": "material",
        }
        for type_id, role in defaults.items():
            with self.subTest(type_id=type_id):
                config = kilin.project_type(type_id)
                org = config.source_organization
                self.assertEqual(org.default_role, role)
                self.assertIn(role, org.roles)
                self.assertIn("attached_to", org.relation_ids)
                self.assertIn("related_to", org.relation_ids)
                if type_id in ("literature", "writing", "reviewing"):
                    self.assertIn("bibliography", org.roles)
                    self.assertEqual(len(org.automatic_rules), 1)
                    rule = org.automatic_rules[0]
                    self.assertEqual(rule.detector, "latex_bibliography")
                    self.assertEqual(rule.relation, "bibliography_for")
                    self.assertEqual(rule.mode, "apply")
                else:
                    self.assertEqual(org.automatic_rules, ())
                for intent in config.intents.values():
                    if intent.tool is not None:
                        self.assertEqual(intent.related_evidence, ())
                        self.assertEqual(intent.related_lookup, ())
        reviewing = kilin.project_type("reviewing")
        # A manuscript and the comments on it are never taken for each other.
        for role in ("under_review", "reviewer_comments"):
            self.assertIn(role, reviewing.source_organization.roles)
            self.assertNotEqual(reviewing.source_organization.default_role,
                                role)
        self.assertEqual({
            name: intent.target_roles
            for name, intent in reviewing.intents.items()
            if intent.target_roles
        }, {"review_writing": ("reviewer_comments",)})
        self.assertNotIn("generate_paper_summary", {
            i.tool.name for i in reviewing.intents.values() if i.tool
        })
        self.assertNotIn("project_summary", {
            i.tool.name for i in reviewing.intents.values() if i.tool
        })

    def test_follow_ups_read_linked_files_like_first_questions(self):
        found = []
        for type_id in kilin.project_type_ids():
            config = kilin.project_type(type_id)
            first = config.intents[config.default_intent]
            for name, intent in config.intents.items():
                if intent.retrieval_mode == "reuse":
                    found.append((type_id, name))
                    with self.subTest(type_id=type_id, intent=name):
                        self.assertEqual(intent.related_evidence,
                                         first.related_evidence)
                        self.assertEqual(intent.related_lookup,
                                         first.related_lookup)
        self.assertEqual(len(found), 4)

    def test_omitted_organization_and_policies_have_neutral_defaults(self):
        raw = _type_data()
        config = _parse_project_type("example", raw, bind_tools=False)
        self.assertEqual(config.source_organization.default_role,
                         "unassigned")
        intent = config.intents["explain"]
        self.assertEqual(intent.related_evidence, ())
        self.assertEqual(intent.related_lookup, ())
        self.assertEqual(intent.target_roles, ())
        self.assertFalse(intent.include_related_evidence)

    def test_custom_intent_policy_is_distinct_from_conversation_policy(self):
        raw = _organized_type()
        raw["intents"]["explain"]["retrieval"]["target_roles"] = [
            "references", "article"]
        config = _parse_project_type("example", raw, bind_tools=False)
        intent = config.intents["explain"]
        self.assertEqual(intent.related_evidence, ("attached_to",))
        self.assertEqual(intent.related_lookup, ("citations_for",))
        self.assertEqual(intent.target_roles, ("references", "article"))
        self.assertTrue(intent.include_related_evidence)
        raw["intents"]["explain"]["retrieval"]["related_evidence"].clear()
        self.assertEqual(intent.related_evidence, ("attached_to",))
        self.assertEqual(deepcopy(config), config)

    def test_invalid_intent_policies_and_tool_ownership(self):
        for key, known, other in (
            ("related_evidence", "attached_to", "article"),
            ("related_lookup", "attached_to", "article"),
            ("target_roles", "article", "attached_to"),
        ):
            for value in (None, True, known, {}, [None], ["unknown"],
                          [other], [known, known]):
                raw = _organized_type()
                raw["intents"]["explain"]["retrieval"][key] = value
                with self.subTest(key=key, value=value):
                    with self.assertRaisesRegex(ValueError, key):
                        _parse_project_type("example", raw, bind_tools=False)
            raw = _organized_type()
            raw["intents"]["explain"] = {
                "description": "Use tool", "tool": {"name": "not_loaded"},
                "retrieval": {key: []},
            }
            with self.assertRaisesRegex(ValueError, "tool-backed"):
                _parse_project_type("example", raw, bind_tools=False)

    def test_tool_policies_validate_when_bound(self):
        for key, values, message in (
            ("candidate_roles", ["article"], None),
            ("candidate_roles", ["unknown"], "unaccepted roles"),
            ("related_evidence", ["unknown"], "unaccepted relations"),
        ):
            with self.subTest(key=key, values=values):
                raw = _organized_type()
                raw["intents"]["explain"] = {
                    "description": "Find relevant publications",
                    "tool": {"name": "suggest_reference", key: values},
                }
                _parse_project_type("example", raw, bind_tools=False)
                if message is None:
                    _parse_project_type("example", raw, bind_tools=True)
                else:
                    with self.assertRaisesRegex(ValueError, message):
                        _parse_project_type("example", raw, bind_tools=True)

    def test_grouped_retrieval_is_explicit_and_source_first_only(self):
        raw = _organized_type()
        retrieval = raw["intents"]["explain"]["retrieval"]
        self.assertFalse(_parse_project_type(
            "example", raw, bind_tools=False,
        ).intents["explain"].grouped)
        retrieval.update(strategy="source_first", grouped=True)
        self.assertTrue(_parse_project_type(
            "example", raw, bind_tools=False,
        ).intents["explain"].grouped)
        for key, value in (("grouped", 1), ("strategy", "hybrid"),
                           ("mode", "document")):
            invalid = deepcopy(raw)
            invalid["intents"]["explain"]["retrieval"][key] = value
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, "grouped"):
                    _parse_project_type("example", invalid, bind_tools=False)
        raw["intents"]["explain"] = {
            "description": "Use tool", "tool": {"name": "not_loaded"},
            "retrieval": {"grouped": False},
        }
        with self.assertRaisesRegex(ValueError, "tool-backed"):
            _parse_project_type("example", raw, bind_tools=False)


    def test_structural_validation_does_not_bind_tools(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "example.json"
            raw = _organized_type()
            raw["intents"]["report"] = {
                "description": "Report", "tool": {"name": "not_loaded"},
            }
            path.write_text(json.dumps(raw), encoding="utf-8")
            with patch.object(
                _types, "parse_tool", side_effect=AssertionError
            ):
                result = validate_project_type(path, bind_tools=False)
                self.assertIsNone(result.error)
                self.assertFalse(result.bound)
                self.assertEqual(result.required_tools, ("not_loaded",))
                raw["source_organization"]["automatic_rules"][0][
                    "detector"
                ] = "custom.python"
                path.write_text(json.dumps(raw), encoding="utf-8")
                result = validate_project_type(path, bind_tools=False)
                self.assertIn("detector", result.error)
                self.assertFalse(result.bound)

    def test_duplicate_nested_json_keys_are_rejected(self):
        raw = json.dumps(_organized_type())
        with TemporaryDirectory() as directory:
            path = Path(directory) / "example.json"
            for old, new in (
                ('"default_role": "article"',
                 '"default_role": "article", "default_role": "references"'),
                ('"behavior": "dependency"',
                 '"behavior": "dependency", "behavior": "association"'),
                ('"mode": "propose"', '"mode": "propose", "mode": "apply"'),
            ):
                with self.subTest(old=old):
                    path.write_text(raw.replace(old, new), encoding="utf-8")
                    result = validate_project_type(path, bind_tools=False)
                    self.assertIn("Repeated keys in", result.error)

    def test_user_catalog_isolates_bad_organization_and_preserves_copies(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            distribution = root / "distribution"
            distribution.mkdir()
            plugins = root / "plugins"
            user = plugins / "project_types"
            user.mkdir(parents=True)
            valid = _organized_type()
            bad = deepcopy(valid)
            bad["source_organization"]["default_role"] = "unknown"
            for folder, name, data in (
                (distribution, "distributed", _type_data()),
                (user, "custom", valid), (user, "invalid", bad),
            ):
                (folder / f"{name}.json").write_text(
                    json.dumps(data), encoding="utf-8",
                )
            with (
                patch.object(_types, "PROJECT_TYPES_DIR", distribution),
                patch.object(_types, "_catalog", None),
                patch.object(_types, "_rejected_types", ()),
                patch.object(_types, "_ensure_runtime", return_value=plugins),
            ):
                catalog = kilin.project_type_catalog()
                self.assertEqual(catalog["custom"].origin, "user")
                self.assertTrue(catalog["custom"].available)
                self.assertTrue(catalog["distributed"].available)
                self.assertFalse(catalog["invalid"].available)
                self.assertIn("default_role", catalog["invalid"].error)
                copy = kilin.project_type("custom")
                with self.assertRaises(FrozenInstanceError):
                    copy.source_organization.roles = ()
                raw = kilin.project_type_raw("custom")
                raw["source_organization"]["roles"].clear()
                self.assertEqual(kilin.project_type_raw("custom"), valid)
                self.assertEqual(kilin.project_type("custom"), copy)
