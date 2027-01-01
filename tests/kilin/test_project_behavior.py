"""Test project-local behavior overrides without loading model backends.

Use real packaged type definitions with isolated workspaces to check
validation, inheritance, independent projects, revision checks, and resets.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import kilin
from kilin.project_behavior import (
    PROJECT_BEHAVIOR_FILE,
    effective_project_type,
    project_behavior_settings,
    save_project_behavior,
)
from kilin.project_type import project_type
from tests.kilin._project_behavior_support import ProjectBehaviorFixture


class TestProjectBehavior(ProjectBehaviorFixture):

    def test_unedited_projects_use_packaged_configuration(self):
        base = project_type("literature")
        self.assertEqual(effective_project_type(self.first), base)
        self.assertIsNot(effective_project_type(self.first), base)
        self.assertFalse((self.first / PROJECT_BEHAVIOR_FILE).exists())
        values = project_behavior_settings(self.first)
        self.assertEqual(values["global"]["values"],
                         values["global"]["defaults"])
        self.assertEqual(len(values["intents"]), len(base.intents))

    def test_conditional_defaults_customization_inheritance_and_reset(self):
        from kilin._instructions import CONDITIONAL_PROMPTS

        defaults = project_behavior_settings(self.first)
        self.assertEqual(defaults["conditional_prompt_defaults"],
                         dict(CONDITIONAL_PROMPTS))
        global_settings = defaults["global"]["values"]["conditional_prompts"]
        self.assertTrue(all(global_settings.values()))
        self.save_global(conditional_prompts={
            **global_settings, "evidence_available": "Project citation style.",
        })
        self.save_intent("question_answering", conditional_prompts={
            "evidence_available": "Intent citation style.",
            "multiple_sources": False,
        })
        config = effective_project_type(self.first)
        self.assertEqual(
            dict(config.conditional_prompts)["evidence_available"],
            "Project citation style.",
        )
        intent = config.intents["question_answering"]
        self.assertEqual(dict(intent.conditional_prompts), {
            "evidence_available": "Intent citation style.",
            "multiple_sources": False,
        })
        self.assertEqual(effective_project_type(self.second),
                         project_type("literature"))
        # Removing the packaged small-talk override genuinely inherits;
        # restoring it returns to the packaged disabled setting.
        self.save_intent("small_talk", conditional_prompts={})
        actual = effective_project_type(self.first)
        self.assertEqual(actual.intents["small_talk"].conditional_prompts, ())
        payload = project_behavior_settings(self.first)
        for name in ("small_talk", "question_answering"):
            record = next(i for i in payload["intents"] if i["id"] == name)
            payload = save_project_behavior(
                self.first, "intent", record["defaults"], intent_id=name,
                expected_revision=payload["revision"],
            )
        save_project_behavior(
            self.first, "global", payload["global"]["defaults"],
            expected_revision=payload["revision"],
        )
        self.assertEqual(effective_project_type(self.first),
                         project_type("literature"))
        for value in ({"bad": True}, {"evidence_available": " "},
                      {"evidence_available": {"$delete": True}}, None):
            before = (self.first / PROJECT_BEHAVIOR_FILE).read_bytes()
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.save_global(conditional_prompts=value)
            self.assertEqual((self.first / PROJECT_BEHAVIOR_FILE).read_bytes(),
                             before)

    def test_conditional_answer_guidance_round_trip(self):
        """Persist sparse overrides independently of system conditions."""

        self.save_global(conditional_answer_guidance={
            "evidence_available": "Project guidance.",
        })
        self.save_intent("question_answering", conditional_answer_guidance={
            "evidence_available": False,
            "multiple_sources": "Compare independently.",
        })
        config = effective_project_type(self.first)
        self.assertEqual(dict(config.conditional_answer_guidance), {
            "evidence_available": "Project guidance.",
        })
        intent = config.intents["question_answering"]
        self.assertEqual(dict(intent.conditional_answer_guidance), {
            "evidence_available": False,
            "multiple_sources": "Compare independently.",
        })
        self.assertTrue(dict(config.conditional_prompts)["evidence_available"])
        self.assertEqual(effective_project_type(self.second),
                         project_type("literature"))
        with self.assertRaises(ValueError):
            self.save_global(conditional_answer_guidance={
                "evidence_available": True,
            })
        payload = project_behavior_settings(self.first)
        for record in payload["intents"]:
            if record["id"] == "question_answering":
                self.save_intent(record["id"],
                    conditional_answer_guidance=record["defaults"][
                        "conditional_answer_guidance"
                    ])
        self.save_global(conditional_answer_guidance=payload["global"][
            "defaults"
        ]["conditional_answer_guidance"])
        self.assertEqual(effective_project_type(self.first),
                         project_type("literature"))

    def test_grounded_writing_citation_overrides_are_editable(self):
        workspace = self.root / "writing_citations"
        kilin.initialize_project(workspace, "writing")
        payload = project_behavior_settings(workspace)
        values = deepcopy(payload["global"]["values"])
        values["conditional_prompts"]["evidence_available"] = (
            "Project citation style."
        )
        payload = save_project_behavior(
            workspace, "global", values,
            expected_revision=payload["revision"],
        )
        name = "grounded_writing"
        record = next(i for i in payload["intents"] if i["id"] == name)
        packaged = record["defaults"]["conditional_prompts"]
        self.assertIn("In the Evidence notes",
                      packaged["evidence_available"])
        self.assertIs(packaged["multiple_sources"], False)
        config = effective_project_type(workspace)
        self.assertEqual(dict(config.intents[name].conditional_prompts),
                         packaged)
        for override in (
            {"evidence_available": False},
            {"evidence_available": "Custom drafting citations."},
            {},
        ):
            with self.subTest(override=override):
                values = deepcopy(record["values"])
                values["conditional_prompts"] = override
                payload = save_project_behavior(
                    workspace, "intent", values, intent_id=name,
                    expected_revision=payload["revision"],
                )
                config = effective_project_type(workspace)
                self.assertEqual(
                    dict(config.intents[name].conditional_prompts),
                    override,
                )
                effective = dict(config.conditional_prompts)
                effective.update(override)
                self.assertEqual(
                    effective["evidence_available"],
                    override.get("evidence_available",
                                 "Project citation style."),
                )
        record = next(i for i in payload["intents"] if i["id"] == name)
        save_project_behavior(
            workspace, "intent", record["defaults"], intent_id=name,
            expected_revision=payload["revision"],
        )
        config = effective_project_type(workspace)
        self.assertEqual(dict(config.intents[name].conditional_prompts),
                         packaged)

    def test_writing_default_inherits_unless_project_overrides(self):
        """Keep an explicit project-local writing preference authoritative.

        """

        workspace = self.root / "writing_project"
        kilin.initialize_project(workspace, "writing")
        self.assertEqual(
            effective_project_type(workspace).default_intent,
            "grounded_writing",
        )
        self.assertFalse((workspace / PROJECT_BEHAVIOR_FILE).exists())
        settings = project_behavior_settings(workspace)
        self.assertEqual(
            settings["global"]["defaults"]["default_intent"],
            "grounded_writing",
        )
        values = deepcopy(settings["global"]["values"])
        values["default_intent"] = "writing"
        save_project_behavior(
            workspace, "global", values,
            expected_revision=settings["revision"],
        )
        self.assertEqual(
            effective_project_type(workspace).default_intent, "writing"
        )
        saved = json.loads(
            (workspace / PROJECT_BEHAVIOR_FILE).read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(saved["global"], {"default_intent": "writing"})

    def test_global_changes_are_private_and_survive_reopening(self):
        changed = self.save_global(
            description="My project", welcome_prompts=["Welcome back"],
            system_prompt="Only refer to this project's records.",
            history={"recent_turns": 7},
        )
        actual = effective_project_type(self.first)
        self.assertEqual(actual.description, "My project")
        self.assertEqual(actual.recent_turns, 7)
        self.assertEqual(actual.welcome_prompts, ("Welcome back",))
        self.assertEqual(
            effective_project_type(self.second).description,
            project_type("literature").description,
        )
        saved = json.loads(
            (self.first / PROJECT_BEHAVIOR_FILE).read_text(encoding="utf-8")
        )
        self.assertNotIn("suggestions", saved["global"])
        self.assertEqual(saved["global"]["history"], {"recent_turns": 7})
        self.assertEqual(changed["global"]["values"]["description"],
                         "My project")

    def test_intents_are_independent_and_unchanged_fields_inherit(self):
        modified = self.save_intent(
            "question_answering", description="My personalized routing",
            thinking=True,
        )
        config = effective_project_type(self.first)
        self.assertTrue(config.intents["question_answering"].thinking)
        self.assertEqual(config.intents["question_answering"].description,
                         "My personalized routing")
        self.assertEqual(
            config.intents["fact_finding"],
            project_type("literature").intents["fact_finding"],
        )
        self.assertIsNone(
            effective_project_type(self.second)
            .intents["question_answering"].thinking
        )
        self.assertTrue(modified["revision"])
        state = json.loads(
            (self.first / PROJECT_BEHAVIOR_FILE).read_text(encoding="utf-8")
        )
        self.assertEqual(state["intents"]["question_answering"], {
            "description": "My personalized routing", "thinking": True,
        })

    def test_strategy_change_removes_incompatible_packaged_limits(self):
        payload = project_behavior_settings(self.first)
        original = next(
            item for item in payload["intents"]
            if item["id"] == "question_answering"
        )
        values = deepcopy(original["values"])
        self.assertEqual(values["retrieval"]["strategy"], "source_first")
        values["retrieval"]["strategy"] = "hybrid"
        for key in (
            "max_sources", "passages_per_source", "max_passages",
            "evidence_tokens", "coverage",
        ):
            values["retrieval"].pop(key)
        self.save_intent("question_answering", retrieval=values["retrieval"])
        self.assertEqual(
            effective_project_type(self.first)
            .intents["question_answering"].retrieval_strategy, "hybrid"
        )
        state = json.loads(
            (self.first / PROJECT_BEHAVIOR_FILE).read_text(encoding="utf-8")
        )
        removal = state["intents"]["question_answering"]["retrieval"]
        self.assertEqual(removal["max_passages"], {"$delete": True})

    def test_invalid_values_and_stale_saves_leave_file_unchanged(self):
        current = self.save_global(description="Saved")
        path = self.first / PROJECT_BEHAVIOR_FILE
        before = path.read_bytes()
        values = deepcopy(current["global"]["values"])
        values["default_intent"] = "missing_intent"
        with self.assertRaisesRegex(ValueError, "default_intent"):
            save_project_behavior(self.first, "global", values)
        self.assertEqual(path.read_bytes(), before)
        values["default_intent"] = "question_answering"
        with self.assertRaisesRegex(ValueError, "changed since"):
            save_project_behavior(
                self.first, "global", values, expected_revision="stale"
            )
        self.assertEqual(path.read_bytes(), before)

    def test_tool_binding_cannot_be_overridden(self):
        current = project_behavior_settings(self.first)
        intent = next(x for x in current["intents"]
                      if x["id"] == "fact_finding")
        values = deepcopy(intent["values"])
        values["thinking"] = True
        with self.assertRaisesRegex(ValueError, "thinking"):
            save_project_behavior(
                self.first, "intent", values, intent_id="fact_finding"
            )
        values = deepcopy(intent["values"])
        values["tool"] = "unknown"
        with self.assertRaisesRegex(ValueError, "editable intent"):
            save_project_behavior(
                self.first, "intent", values, intent_id="fact_finding"
            )
        self.assertFalse((self.first / PROJECT_BEHAVIOR_FILE).exists())

    def test_project_decides_whether_a_rework_searches(self):
        """Keep this when the app saves the fields that it shows."""

        name = "rephrase_previous"
        for instead in (False, True):
            payload = project_behavior_settings(self.first)
            values = deepcopy(next(
                item["values"] for item in payload["intents"]
                if item["id"] == name))
            self.assertIs(values["retrieval"]["search_instead"], False)
            values["system_prompt"] = f"Rework it. {instead}"
            values["retrieval"]["search_instead"] = instead
            save_project_behavior(
                self.first, "intent", values, intent_id=name,
                expected_revision=payload["revision"])
            self.assertIs(effective_project_type(
                self.first).intents[name].search_instead, instead)

    def test_source_policy_overrides_are_independent_and_validated(self):
        """Save roles and relations without changing the vocabulary."""

        original = project_type("literature")
        manifest = self.first / kilin.SOURCE_MANIFEST_FILE
        accepted = manifest.read_bytes()
        other = self.second / kilin.SOURCE_MANIFEST_FILE
        other_accepted = other.read_bytes()
        payload = project_behavior_settings(self.first)
        item = next(x for x in payload["intents"]
                    if x["id"] == "question_answering")
        values = deepcopy(item["values"])
        self.assertEqual(values["retrieval"]["target_roles"], [])
        values["retrieval"]["related_evidence"] = ["attached_to"]
        values["retrieval"]["related_lookup"] = []
        values["retrieval"]["target_roles"] = ["paper"]
        saved = save_project_behavior(
            self.first, "intent", values, intent_id="question_answering",
            expected_revision=payload["revision"],
        )
        config = effective_project_type(self.first)
        intent = config.intents["question_answering"]
        self.assertEqual(intent.related_evidence, ("attached_to",))
        self.assertEqual(intent.related_lookup, ())
        self.assertEqual(intent.target_roles, ("paper",))
        self.assertEqual(intent.include_related_evidence,
                         original.intents["question_answering"]
                         .include_related_evidence)
        self.assertEqual(config.source_organization,
                         original.source_organization)
        self.assertEqual(effective_project_type(self.second), original)
        self.assertEqual(manifest.read_bytes(), accepted)
        self.assertEqual(other.read_bytes(), other_accepted)
        path = self.first / PROJECT_BEHAVIOR_FILE
        before = path.read_bytes()
        for key in ("related_lookup", "target_roles"):
            changed = deepcopy(values)
            changed["retrieval"][key] = ["unknown"]
            with self.assertRaisesRegex(ValueError, key):
                save_project_behavior(
                    self.first, "intent", changed,
                    intent_id="question_answering",
                    expected_revision=saved["revision"],
                )
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(manifest.read_bytes(), accepted)
        save_project_behavior(
            self.first, "intent", item["defaults"],
            intent_id="question_answering",
        )
        self.assertEqual(effective_project_type(self.first), original)
        self.assertEqual(manifest.read_bytes(), accepted)
        self.assertEqual(other.read_bytes(), other_accepted)

    def test_grouped_override_preserves_manifest_and_other_projects(self):
        manifest = self.first / kilin.SOURCE_MANIFEST_FILE
        before = manifest.read_bytes()
        payload = project_behavior_settings(self.first)
        record = next(item for item in payload["intents"]
                      if item["id"] == "question_answering")
        self.assertFalse(record["values"]["retrieval"]["grouped"])
        values = deepcopy(record["values"])
        values["retrieval"]["grouped"] = True
        self.save_intent("question_answering", retrieval=values["retrieval"])
        self.assertTrue(effective_project_type(self.first)
                        .intents["question_answering"].grouped)
        self.assertFalse(effective_project_type(self.second)
                         .intents["question_answering"].grouped)
        self.assertEqual(manifest.read_bytes(), before)
        values["retrieval"]["strategy"] = "hybrid"
        with self.assertRaisesRegex(ValueError, "grouped"):
            self.save_intent("question_answering",
                             retrieval=values["retrieval"])
        self.assertTrue(effective_project_type(self.first)
                        .intents["question_answering"].grouped)


    def test_tool_and_global_editors_cannot_change_relation_ownership(self):
        """Leave vocabulary with the type and policies with their owners."""

        payload = project_behavior_settings(self.first)
        item = next(x for x in payload["intents"]
                    if x["id"] == "reference_check")
        values = deepcopy(item["values"])
        for key in ("related_evidence", "target_roles"):
            self.assertNotIn(key, values["retrieval"])
            changed = deepcopy(values)
            changed["retrieval"][key] = []
            with self.assertRaisesRegex(ValueError, "tool-backed"):
                save_project_behavior(
                    self.first, "intent", changed,
                    intent_id="reference_check",
                )
        global_values = deepcopy(payload["global"]["values"])
        global_values["source_organization"] = {}
        with self.assertRaisesRegex(ValueError, "project-wide"):
            save_project_behavior(self.first, "global", global_values)
        self.assertFalse((self.first / PROJECT_BEHAVIOR_FILE).exists())

    def test_restoring_defaults_removes_sparse_overrides(self):
        self.save_global(description="Personal")
        self.save_intent("question_answering", thinking=True)
        current = project_behavior_settings(self.first)
        save_project_behavior(
            self.first, "global", current["global"]["defaults"]
        )
        current = project_behavior_settings(self.first)
        intent = next(x for x in current["intents"]
                      if x["id"] == "question_answering")
        save_project_behavior(self.first, "intent", intent["defaults"],
                              intent_id="question_answering")
        saved = json.loads(
            (self.first / PROJECT_BEHAVIOR_FILE).read_text(encoding="utf-8")
        )
        self.assertEqual(saved["global"], {})
        self.assertEqual(saved["intents"], {})
        self.assertEqual(effective_project_type(self.first),
                         project_type("literature"))

    def test_indexing_capabilities_inherit_and_remain_project_local(self):
        current = project_behavior_settings(self.first)
        defaults = current["capabilities"]["defaults"]
        values = {"code_graph": False,
                  "document_headers": not defaults["document_headers"]}
        updated = save_project_behavior(
            self.first, "capabilities", values,
            expected_revision=current["revision"],
        )
        self.assertEqual(updated["capabilities"]["values"], values)
        self.assertEqual(effective_project_type(self.first).code_graph, False)
        self.assertEqual(
            effective_project_type(self.first).document_headers,
            values["document_headers"],
        )
        self.assertEqual(effective_project_type(self.second).document_headers,
                         defaults["document_headers"])
        saved = json.loads((self.first / PROJECT_BEHAVIOR_FILE).read_text())
        self.assertEqual(saved["capabilities"], values)
        self.save_global(description="Separate global edit")
        save_project_behavior(self.first, "capabilities", defaults)
        saved = json.loads((self.first / PROJECT_BEHAVIOR_FILE).read_text())
        self.assertEqual(saved["capabilities"], {})
        self.assertEqual(effective_project_type(self.first).code_graph,
                         defaults["code_graph"])
        self.assertEqual(effective_project_type(self.first).description,
                         "Separate global edit")

    def test_indexing_capability_values_are_strictly_validated(self):
        current = project_behavior_settings(self.first)
        defaults = current["capabilities"]["values"]
        for invalid in (
            {**defaults, "code_graph": "enabled"},
            {**defaults, "document_headers": 1},
            {**defaults, "source_cards": {"enabled": False}},
            {"code_graph": False},
        ):
            with self.subTest(value=invalid):
                with self.assertRaises(ValueError):
                    save_project_behavior(
                        self.first, "capabilities", invalid,
                        expected_revision=current["revision"],
                    )
                self.assertFalse((self.first / PROJECT_BEHAVIOR_FILE).exists())
        with self.assertRaisesRegex(ValueError, "changed since"):
            save_project_behavior(self.first, "capabilities", defaults,
                                  expected_revision="obsolete")

    def test_index_compatibility_metadata_tracks_capabilities(self):
        from kilin.rag import RAGSession
        session = object.__new__(RAGSession)
        session.project = kilin.open_project(self.first)
        session.backend = "mlx"
        previous = session._index_metadata()
        current = project_behavior_settings(self.first)
        save_project_behavior(
            self.first, "capabilities",
            {"code_graph": False, "document_headers": False},
            expected_revision=current["revision"],
        )
        changed = session._index_metadata()
        self.assertEqual(changed["code_graph"], False)
        self.assertNotIn("document_headers", changed)
        self.assertNotEqual(previous, changed)
        self.assertEqual(session._index_metadata(), changed)

    def test_memory_overrides_are_project_local_and_revision_checked(self):
        """Global memory is saved independently of profile and sources."""

        initial = project_behavior_settings(self.first)
        self.assertEqual(initial["memory"]["values"],
                         initial["memory"]["defaults"])
        self.assertFalse(initial["memory"]["values"]["enabled"])
        self.assertEqual(initial["global"]["values"]["history"], {
            "recent_turns": 2,
            "compact_context": {"enabled": True, "max_tokens": 512},
        })
        updated = self.save_memory(
            enabled=True, questions="none", answers="all",
            max_hits=6, max_tokens=2400,
            exclude_disliked_answers=False,
        )
        effective = effective_project_type(self.first)
        self.assertTrue(effective.conversation_memory.enabled)
        self.assertEqual(effective.conversation_memory.questions, "none")
        self.assertEqual(effective.conversation_memory.answers, "all")
        self.assertEqual(effective.conversation_memory.max_hits, 6)
        self.assertEqual(effective.conversation_memory.max_tokens, 2400)
        self.assertFalse(effective.exclude_disliked_answers)
        self.assertFalse(effective_project_type(self.second)
                         .conversation_memory.enabled)
        self.assertTrue(effective_project_type(self.second)
                        .exclude_disliked_answers)
        self.assertEqual(updated["memory"]["values"]["max_hits"], 6)
        path = self.first / PROJECT_BEHAVIOR_FILE
        state = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(state["format"], "project-behavior")
        self.assertEqual(state["memory"]["max_hits"], 6)
        self.assertEqual(state["global"], {})
        with self.assertRaisesRegex(ValueError, "changed since"):
            save_project_behavior(
                self.first, "memory", updated["memory"]["defaults"],
                expected_revision=initial["revision"],
            )
        self.assertEqual(path.read_text(encoding="utf-8"),
                         json.dumps(state, ensure_ascii=False, indent=2)
                         + "\n")

    def test_memory_and_standard_intent_editors_do_not_erase_each_other(self):
        """Changing ordinary intent options retains memory selections."""

        self.save_intent_memory("question_answering", indexing="never",
                                read=False)
        self.save_intent("question_answering", thinking=True)
        current = project_behavior_settings(self.first)
        item = next(x for x in current["intents"]
                    if x["id"] == "question_answering")
        self.assertEqual(item["memory"]["values"],
                         {"indexing": "never", "read": False})
        self.assertTrue(item["values"]["thinking"])
        self.save_intent_memory("question_answering", indexing="explicit")
        state = json.loads(
            (self.first / PROJECT_BEHAVIOR_FILE).read_text()
        )
        self.assertEqual(state["intents"]["question_answering"], {
            "thinking": True,
            "memory": {"indexing": "explicit", "read": False},
        })
        self.save_global(history={"recent_turns": 8})
        self.save_memory(exclude_disliked_answers=False)
        self.assertEqual(effective_project_type(self.first).recent_turns, 8)
        self.assertFalse(effective_project_type(self.first)
                         .exclude_disliked_answers)
        # Reset either editor without altering the other editor's changes.
        current = project_behavior_settings(self.first)
        item = next(x for x in current["intents"]
                    if x["id"] == "question_answering")
        save_project_behavior(
            self.first, "intent", item["defaults"],
            intent_id="question_answering",
        )
        current = project_behavior_settings(self.first)
        item = next(x for x in current["intents"]
                    if x["id"] == "question_answering")
        self.assertEqual(item["memory"]["values"],
                         {"indexing": "explicit", "read": False})
        save_project_behavior(
            self.first, "intent_memory", item["memory"]["defaults"],
            intent_id="question_answering",
        )
        state = json.loads((self.first / PROJECT_BEHAVIOR_FILE).read_text())
        self.assertNotIn("question_answering", state["intents"])
        self.assertEqual(effective_project_type(self.first).recent_turns, 8)

    def test_invalid_memory_saves_are_atomic(self):
        """Malformed policies never replace the saved behavior file."""

        initial = self.save_memory(enabled=True)
        path = self.first / PROJECT_BEHAVIOR_FILE
        before = path.read_bytes()
        values = initial["memory"]["values"]
        for invalid in (
            {**values, "max_tokens": False},
            {**values, "max_hits": 0},
            {**values, "enabled": 1},
            {**values, "answers": "likes"},
            {**values, "exclude_disliked_answers": "false"},
            {key: value for key, value in values.items()
             if key != "questions"},
        ):
            with self.subTest(value=invalid):
                with self.assertRaises(ValueError):
                    save_project_behavior(self.first, "memory", invalid)
                self.assertEqual(path.read_bytes(), before)
        item = next(x for x in initial["intents"]
                    if x["id"] == "question_answering")
        for invalid in (
            {"indexing": "sometimes", "read": True},
            {"indexing": "never", "read": 1},
            {"indexing": "never"},
        ):
            with self.subTest(intent_memory=invalid):
                with self.assertRaises(ValueError):
                    save_project_behavior(
                        self.first, "intent_memory", invalid,
                        intent_id=item["id"],
                    )
                self.assertEqual(path.read_bytes(), before)
        with self.assertRaises(ValueError):
            save_project_behavior(self.first, "intent_memory", {
                "indexing": "never", "read": False,
            }, intent_id="not_an_intent")
        self.assertEqual(path.read_bytes(), before)

    def test_memory_policy_never_changes_source_index_compatibility(self):
        """Memory changes cannot invalidate document/source indexes."""

        from kilin.rag import RAGSession

        session = object.__new__(RAGSession)
        session.project = kilin.open_project(self.first)
        session.backend = "mlx"
        before = session._index_metadata()
        self.save_memory(enabled=True, max_tokens=3000)
        self.save_intent_memory("question_answering", indexing="explicit")
        self.assertEqual(session._index_metadata(), before)

    def test_unknown_behavior_format_is_rejected_without_rewriting(self):
        """Reject unknown formats without rewriting stored project settings."""

        path = self.first / PROJECT_BEHAVIOR_FILE
        content = json.dumps({
            "format": "other-format", "project_type_id": "literature",
            "global": {}, "intents": {}, "capabilities": {},
        })
        path.write_text(content, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Unsupported.*format"):
            effective_project_type(self.first)
        self.assertEqual(path.read_text(encoding="utf-8"), content)

    def test_corrupted_or_foreign_overrides_fail_closed(self):
        path = self.first / PROJECT_BEHAVIOR_FILE
        saved = {
            "format": "project-behavior", "project_type_id": "literature",
            "global": {}, "intents": {}, "capabilities": {}, "memory": {},
        }
        path.write_text(json.dumps(saved), encoding="utf-8")
        self.assertEqual(effective_project_type(self.first),
                         project_type("literature"))
        for value, message in (
            (json.dumps({**saved, "project_type_id": "code"}),
             "belongs to another project type"),
            (json.dumps({**saved, "intents": {"other": {}}}),
             "unknown settings: other"),
            (json.dumps({**saved, "unexpected": 1}),
             "unknown settings: unexpected"),
            (json.dumps(saved)[:-1] + ', "global": {}}',
             "Repeated keys in project_behavior.json: 'global'"),
            ("{not valid json", "not valid UTF-8 JSON"),
        ):
            with self.subTest(message=message):
                path.write_text(value, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    effective_project_type(self.first)

    def test_unusable_files_are_refused_and_kept(self):
        """Do not read links, folders, long or incomplete files."""

        path = self.first / PROJECT_BEHAVIOR_FILE
        saved = {
            "format": "project-behavior", "project_type_id": "literature",
            "global": {}, "intents": {}, "capabilities": {}, "memory": {},
        }
        outside = self.root / "outside.json"
        outside.write_text(json.dumps(saved), encoding="utf-8")
        path.mkdir()
        with self.assertRaisesRegex(ValueError, "regular project file"):
            effective_project_type(self.first)
        path.rmdir()
        try:
            path.symlink_to(outside)
        except OSError as error:
            self.skipTest(f"No links on this system: {error}")
        with self.assertRaisesRegex(ValueError, "regular project file"):
            effective_project_type(self.first)
        path.unlink()
        for value, message in (
            ([], "must be an object"),
            ({key: value for key, value in saved.items()
              if key != "memory"}, "missing required settings"),
        ):
            with self.subTest(message=message):
                path.write_text(json.dumps(value), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    effective_project_type(self.first)
        path.write_text(json.dumps(saved), encoding="utf-8")
        size = path.stat().st_size
        with patch("kilin.project_behavior._MAX_BYTES", size):
            effective_project_type(self.first)
        with patch("kilin.project_behavior._MAX_BYTES", size - 1):
            with self.assertRaisesRegex(ValueError, "too large"):
                effective_project_type(self.first)

    def test_a_change_must_be_complete_and_not_too_long(self):
        """Refuse it before the file is written."""

        with self.assertRaisesRegex(ValueError, "must be an object"):
            save_project_behavior(self.first, "global", ["history"])
        with patch("kilin.project_behavior._MAX_BYTES", 300):
            with self.assertRaisesRegex(ValueError, "too large"):
                self.save_global(system_prompt="x" * 300)
        self.assertFalse((self.first / PROJECT_BEHAVIOR_FILE).exists())

    def test_disliked_answers_count_without_other_history_settings(self):
        """The memory editor owns one field of the history."""

        path = self.first / PROJECT_BEHAVIOR_FILE
        packaged = project_type("literature")
        for history in ({}, {"history": {"$delete": True}}):
            with self.subTest(history=history):
                path.write_text(json.dumps({
                    "format": "project-behavior",
                    "project_type_id": "literature", "global": history,
                    "intents": {}, "capabilities": {},
                    "memory": {"exclude_disliked_answers": (
                        not packaged.exclude_disliked_answers
                    )},
                }), encoding="utf-8")
                effective = effective_project_type(self.first)
                self.assertEqual(effective.exclude_disliked_answers,
                                 not packaged.exclude_disliked_answers)


if __name__ == "__main__":
    unittest.main()
