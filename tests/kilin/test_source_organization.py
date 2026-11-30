"""Exercise source-organization declarations without projects or models."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
import unittest

import kilin
from kilin.source_organization import (
    DEFAULT_SOURCE_ORGANIZATION,
    DiscoveryRule,
    RelationType,
    SourceOrganization,
    parse_source_organization,
)


def _declaration() -> dict:
    """Return fresh example declarations with a custom relation ID."""
    return {
        "roles": ["paper", "bibliography"],
        "default_role": "paper",
        "relation_types": {"references_for": {"behavior": "dependency"}},
        "automatic_rules": [{
            "id": "references", "detector": "latex_bibliography",
            "relation": "references_for", "mode": "propose",
        }],
    }


class TestSourceOrganization(unittest.TestCase):
    """Validate and freeze the graph vocabulary independently of graph IO."""

    def test_default_and_explicit_generic_relations(self):
        self.assertEqual(DEFAULT_SOURCE_ORGANIZATION.roles, ("unassigned",))
        self.assertEqual(DEFAULT_SOURCE_ORGANIZATION.default_role,
                         "unassigned")
        self.assertEqual(DEFAULT_SOURCE_ORGANIZATION.automatic_rules, ())
        for relations in ({}, {
            "attached_to": {"behavior": "dependency"},
            "related_to": {"behavior": "association"},
        }):
            with self.subTest(relations=relations):
                actual = parse_source_organization({
                    "roles": ["unassigned"], "default_role": "unassigned",
                    "relation_types": relations,
                })
                self.assertEqual(actual, DEFAULT_SOURCE_ORGANIZATION)
        self.assertIs(kilin.SourceOrganization, SourceOrganization)
        self.assertIs(kilin.parse_source_organization,
                      parse_source_organization)

    def test_declaration_is_immutable_and_independent(self):
        raw = _declaration()
        parsed = parse_source_organization(raw)
        raw["roles"].clear()
        raw["relation_types"]["references_for"]["behavior"] = "association"
        raw["automatic_rules"][0]["mode"] = "apply"
        self.assertEqual(parsed.roles, ("paper", "bibliography"))
        self.assertEqual(parsed.relation_types[-1],
                         RelationType("references_for", "dependency"))
        self.assertEqual(parsed.automatic_rules, (DiscoveryRule(
            "references", "latex_bibliography", "references_for", "propose",
        ),))
        self.assertEqual(deepcopy(parsed), parsed)
        for record, field, value in (
            (parsed, "default_role", "bibliography"),
            (parsed.relation_types[-1], "behavior", "association"),
            (parsed.automatic_rules[0], "mode", "apply"),
        ):
            with self.subTest(field=field):
                with self.assertRaises(FrozenInstanceError):
                    setattr(record, field, value)

    def test_malformed_declaration_fields(self):
        for value in (None, [], True, 1, "roles"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "organization"):
                    parse_source_organization(value)
        for field, values in (
            ("roles", (None, "paper", [], [True], ["Paper"], [" paper"],
                       ["paper", "paper"], ["a.b"], ["a" * 33], [[]])),
            ("default_role", (None, True, "Paper", "unknown", [])),
            ("relation_types", (None, [], {"bad": {}},
                                {"bad": {"behavior": []}},
                                {"bad": {"behavior": "parent"}},
                                {"Bad": {"behavior": "dependency"}},
                                {"bad": {"behavior": "dependency",
                                         "extra": True}},
                                {"attached_to": {"behavior": "association"}},
                                {"related_to": {"behavior": "dependency"}})),
            ("automatic_rules", (None, {}, [None], ["latex_bibliography"],
                                 [{}])),
            ("unexpected", (True,)),
        ):
            for value in values:
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(ValueError, "organization"):
                        parse_source_organization({
                            **_declaration(), field: value,
                        })
        for field in ("roles", "default_role"):
            raw = _declaration()
            del raw[field]
            with self.assertRaisesRegex(ValueError, field):
                parse_source_organization(raw)

    def test_rule_combinations_are_closed(self):
        for field, values in (
            ("id", (None, 1, "bad.id")),
            ("detector", (None, [], "unknown", "module.function")),
            ("relation", (None, "not_declared", "related_to")),
            ("mode", (None, True, "off", "execute")),
            ("function", ("custom.module",)),
        ):
            for value in values:
                raw = _declaration()
                raw["automatic_rules"][0][field] = value
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(ValueError, "organization"):
                        parse_source_organization(raw)
        for changed in ({}, {"id": "second"}, {"relation": "attached_to"}):
            raw = _declaration()
            raw["automatic_rules"].append({
                **raw["automatic_rules"][0], **changed,
            })
            with self.subTest(changed=changed):
                with self.assertRaisesRegex(ValueError, "Duplicate"):
                    parse_source_organization(raw)
        raw = _declaration()
        raw["automatic_rules"][0]["mode"] = "apply"
        self.assertEqual(parse_source_organization(raw).automatic_rules[0]
                         .mode, "apply")

    def test_direct_construction_rejects_mutable_or_invalid_records(self):
        parsed = parse_source_organization(_declaration())
        for field, value in (
            ("roles", ["paper"]), ("default_role", "unknown"),
            ("relation_types", []), ("relation_types", ()),
            ("relation_types", parsed.relation_types * 2),
            ("automatic_rules", list(parsed.automatic_rules)),
        ):
            with self.subTest(field=field, value=value):
                with self.assertRaises(ValueError):
                    replace(parsed, **{field: value})
