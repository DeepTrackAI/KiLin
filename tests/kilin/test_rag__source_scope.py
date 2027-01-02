"""Enforce a live semantic view in every retrieval mode.

Use real workspaces and accepted metadata with deterministic in-memory
physical indexes. Models are replaced, not ranking or source resolution.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import kilin
from kilin import rag
from kilin._document_resolution import DocumentResolution
from kilin._evidence_provenance import _chunk_evidence
from kilin.answering import _NO_SIGN, RouteDecision, refers_back
from kilin.repository import build_repository_manifest
from kilin.retrievals import build_lexical_index
from kilin.retrievals.code_graph import CodeEntity, CodeGraph, CodeRelation
from kilin.retrievals.source_cards.index import (
    SourceCardVector, SourceCardVectorIndex,
)
from kilin.retrievals.evidence_budget import EvidenceLimits, evidence_tokens
from kilin.source_views import SourcePolicy, SourceScope, SourceViewConflict
from kilin.tools import (
    EarlierTurn, RetrievalRequest, ToolRequest, ToolResult, ToolUse,
)
from tests.kilin._rag_support import _intent, _session, _turn, _type_config
from tests.kilin.retrievals._support import chunk
from tests.kilin.tools._shared._support import tool_context


class TestLiveSourceScope(unittest.TestCase):

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.project = kilin.initialize_project(
            Path(directory.name) / "workspace", "reviewing",
        )
        self.a = Path("manuscript.md")
        self.b = Path("unrelated.md")
        self.si = Path("supplement.md")
        self.bib = Path("refs.bib")
        self.empty = Path("empty.md")
        self.texts = {
            self.a: "experiment description",
            self.b: "memory memory experiment private distractor",
            self.si: "Memory measurements reveal a robust response.",
            self.bib: "memory bibliography entry",
            self.empty: "unextractable document",
        }
        for path, text in self.texts.items():
            (self.project.source / path).write_text(text, encoding="utf-8")
        self.edit(
            kilin.RoleEdit(self.a.as_posix(), "under_review"),
            kilin.RoleEdit(self.b.as_posix(), "reference"),
            kilin.RoleEdit(self.si.as_posix(), "supplementary"),
            kilin.RoleEdit(self.bib.as_posix(), "bibliography"),
            kilin.RoleEdit(self.empty.as_posix(), "under_review"),
            kilin.RelationEdit(self.si.as_posix(), self.a.as_posix(),
                               "supplement_to"),
            kilin.RelationEdit(self.bib.as_posix(), self.a.as_posix(),
                               "bibliography_for"),
        )
        self.session = _session(self.project.root)
        self.session.project = self.project
        self.session.chunks = [
            chunk("a", self.texts[self.a], path=self.a.as_posix(),
                  kind="markdown_text"),
            chunk("b", self.texts[self.b], path=self.b.as_posix(),
                  kind="markdown_text"),
            chunk("si", self.texts[self.si], path=self.si.as_posix(),
                  kind="markdown_text"),
            chunk("bib", self.texts[self.bib], path=self.bib.as_posix(),
                  kind="text_file"),
        ]
        self.session.indexes = SimpleNamespace(
            fingerprint="test-index",
            embedding_model_identity=None,
            semantic=rag.SemanticIndex(tuple(self.session.chunks), (
                (0.1, 0.9), (1.0, 0.0), (0.8, 0.2), (1.0, 0.0),
            )),
            lexical=build_lexical_index(self.session.chunks),
            code_graph=CodeGraph((), ()),
        )
        self.session.embedding_session.embed_query.return_value = [1.0, 0.0]
        self.session.source_card_vectors = SourceCardVectorIndex(
            "test-model", tuple(SourceCardVector(
                path, "scientific_paper", "a" * 64, "b" * 64,
                ((1.0, 0.0),),
            ) for path in (self.b, self.si, self.bib, self.empty)),
        )
        self.session._prepared_index_metadata = {"test": "configuration"}
        self.session._prepared_source_root = self.project.source.resolve()
        self.refresh_state()
        self.policy = SourcePolicy(
            related_evidence=("supplement_to",),
            related_lookup=("bibliography_for",),
        )

    def edit(self, *edits):
        return kilin.apply_source_manifest(
            self.project, kilin.preview_source_manifest(self.project, edits),
        )

    def refresh_state(self):
        self.session._current_index_source_state = build_repository_manifest({
            "repository": str(self.project.source), "complete": True,
            "selected_files": [p.as_posix() for p in self.texts],
        })

    def view(self, *paths, policy=None, mode="restricted"):
        return self.session.source_view(
            self.policy if policy is None else policy,
            SourceScope(mode, paths),
        )

    def retrieve(self, view, strategy="source_first", count=2):
        return self.session._retrieve_for_tool(RetrievalRequest(
            "memory", EvidenceLimits(count, 1, count, 2000, "exhaustive"),
            strategy=strategy, view=view,
        ))

    def test_tool_views_share_generation_and_query_embedding(self):
        from kilin._tool_sources import ToolSourceHost

        host = ToolSourceHost(self.session, None)
        citing = host.bind(self.policy, SourceScope("restricted", (self.a,)))
        candidates = host.bind(SourcePolicy(target_roles=("reference",)),
                               SourceScope())
        self.assertEqual({c.path for c in citing.chunks}, {self.a, self.si})
        self.assertEqual({c.path for c in candidates.chunks}, {self.b})
        self.assertEqual(citing.view.lookup, (self.bib,))
        self.assertEqual(citing.read_bytes(self.bib),
                         self.texts[self.bib].encode())
        with self.assertRaises(SourceViewConflict):
            citing.read_bytes(self.b)
        with self.assertRaises(SourceViewConflict):
            citing.card(self.si)
        with self.assertRaises(ValueError):
            host.bind(self.policy, SourceScope("restricted", (Path("X"),)))
        self.assertEqual({r.chunk.path for r in citing.rank("memory")},
                         {self.a, self.si})
        self.assertEqual({r.chunk.path for r in candidates.rank("memory")},
                         {self.b})
        result = citing.retrieve(RetrievalRequest(
            "memory", EvidenceLimits(2, 1, 2, 2000), view=citing.view,
        ))
        self.assertTrue(result.passages)
        self.assertEqual(result.view, citing.view)
        self.session.embedding_session.embed_query.assert_called_once()
        with self.assertRaisesRegex(ValueError, "bound source view"):
            citing.retrieve(RetrievalRequest(
                "memory", EvidenceLimits(2, 1, 2, 2000),
                scope=(self.b,),
            ))
        empty = host.bind(self.policy, SourceScope("restricted"))
        self.assertEqual(empty.rank("not embedded"), [])
        self.session.embedding_session.embed_query.assert_called_once()

    def test_tool_service_rejects_changed_generation_and_raw_bytes(self):
        from kilin._tool_sources import ToolSourceHost

        host = ToolSourceHost(self.session, None)
        bound = host.bind(self.policy, SourceScope("restricted", (self.a,)))
        (self.project.source / self.bib).write_text(
            "changed", encoding="utf-8",
        )
        with self.assertRaises(SourceViewConflict):
            bound.read_bytes(self.bib)
        self.edit(kilin.RoleEdit(self.a.as_posix(), "background"))
        with self.assertRaises(SourceViewConflict):
            bound.rank("memory")
        with self.assertRaises(SourceViewConflict):
            host.bind(self.policy, SourceScope())
        self.session.embedding_session.embed_query.assert_not_called()

    def test_reference_suggestion_bound_evidence_and_physical_quote(self):
        from kilin._tool_sources import ToolSourceHost
        from kilin.tools.suggest_reference import tool

        host = ToolSourceHost(self.session, None)
        context = tool_context(
            source_view=host.bind, progress=Mock(), done=Mock(),
            trace=Mock(), trace_turn_id=None, confirm=None,
            ask_router=Mock(return_value="NONE"),
            ask_model=Mock(return_value="VERDICT: supported\n"
                           "QUOTE: Memory measurements reveal a robust "
                           "response.\nCOMMENT: Data."),
            rank=Mock(side_effect=AssertionError("Unscoped rank")),
        )
        request = ToolRequest("Suggest a reference for: memory measurements "
                              "are reported here", "memory measurements")
        for strategy in ("hybrid", "source_first"):
            with self.subTest(strategy=strategy):
                context.ask_model.reset_mock()
                result = tool.run(tool.SuggestReferenceSettings(
                    files=1, candidate_roles=("under_review",),
                    related_evidence=("supplement_to",),
                    confirmation="never", discovery_strategy=strategy,
                ), request, context)
                self.assertEqual(result.summary["papers_checked"], 1)
                context.ask_model.assert_called_once()
                prompt = context.ask_model.call_args.args[1]
                self.assertIn("Related source: supplement.md", prompt)
                self.assertNotIn("private distractor", prompt)
                self.assertNotIn("bibliography entry", prompt)
                self.assertEqual([item["path"] for item in result.evidence],
                                 [self.si])
        context.rank.assert_not_called()

    def reading_context(self):
        from kilin._tool_sources import ToolSourceHost

        host = ToolSourceHost(self.session, None)
        return tool_context(
            instruct=lambda system, **kwargs: system,
            source_view=host.bind, project_root=self.project.root,
            graph=self.session.indexes.code_graph, retrieval_count=4,
            chunks=self.session.chunks,
            progress=Mock(), done=Mock(), trace=Mock(), trace_turn_id=None,
            choose=None, confirm=None, model_id="fake", write_pdf=None,
            ask_router=Mock(return_value="NONE"), ask_model=Mock(),
            write=Mock(return_value="Measured response [2]."),
            rank=Mock(side_effect=AssertionError("Unscoped rank")),
        )

    def test_group_reading_resolves_one_anchor_and_shared_members(self):
        from kilin.tools._shared.group_reading import choose_group

        self.edit(kilin.RelationEdit(self.si.as_posix(),
                                     self.empty.as_posix(), "supplement_to"))
        policy = SourcePolicy(target_roles=("under_review",),
                              related_evidence=("supplement_to",))
        context = self.reading_context()
        for name, expected in ((self.a, [self.a, self.si]),
                               (self.empty, [self.si])):
            with self.subTest(name=name):
                reading = choose_group(
                    ToolRequest(f"Read {name}", f"Read {name}"), context,
                    policy, question="Which?", example="Read paper.md",
                )
                self.assertEqual(reading.anchor, name)
                self.assertEqual([c.path for c in reading.chunks], expected)
                self.assertEqual(reading.members, (name, self.si))
                self.assertEqual(len(reading.parts(1000)), len(expected))
                rows = reading.coverage(range(len(expected)))
                self.assertEqual(rows[0]["complete"], name == self.a)
                self.assertTrue(rows[1]["complete"])
        context.ask_model.assert_not_called()
        context.rank.assert_not_called()

    def test_evidence_searches_include_attached_files(self):
        """090 and 180: attached files were never searched.

        calibration.txt is attached to draft.txt, methods.md to
        observations.md.

        """

        self.edit(*(kilin.RelationEdit(path.as_posix(), self.a.as_posix(),
                                       "attached_to")
                    for path in (self.b, self.bib)))
        self.refresh_state()
        for name, intents in (
            ("reviewing", ("question_answering", "compare_sources")),
            ("literature", ("question_answering", "compare_sources",
                            "report_generation")),
            ("writing", ("grounded_writing", "research", "verification")),
            ("code", ("code_explanation", "code_generation", "debugging")),
            ("creative_brainstorming", (
                "evidence_check", "research_context", "grounded_ideation")),
            ("grounded_brainstorming", (
                "evidence_check", "research_context", "grounded_ideation",
                "cross_domain", "challenge_assumptions", "develop_idea")),
        ):
            for intent in intents:
                config = kilin.project_type(name).intents[intent]
                for question in (
                    "What calibration checks did we discuss?",
                    "What calibration checks does manuscript.md describe?",
                ):
                    with self.subTest(type=name, intent=intent,
                                      question=question):
                        view = self.session._ordinary_source_view(
                            ToolRequest(question, question), config,
                        )
                        self.assertIn(self.b, view.evidence)
                        self.assertEqual(
                            self.si in view.evidence,
                            name in ("reviewing", "literature", "writing"))
                        self.assertNotIn(self.b, view.candidates)
                        self.assertNotIn(self.bib, view.evidence)

    def test_group_reading_reports_missing_and_unindexed_members(self):
        from kilin.tools._shared.group_reading import choose_group

        self.edit(kilin.RelationEdit(self.empty.as_posix(),
                                     self.a.as_posix(), "attached_to"))
        policy = SourcePolicy(
            related_evidence=("attached_to", "supplement_to"),
        )
        request = ToolRequest("Read manuscript.md", "Read manuscript.md")
        reading = choose_group(request, self.reading_context(), policy,
                               question="Which?", example="Read paper.md")
        row = next(row for row in reading.coverage(())
                   if row["path"] == self.empty.as_posix())
        self.assertIn("unindexed", row["unavailable"])
        (self.project.source / self.empty).unlink()
        del self.texts[self.empty]
        self.edit()
        self.refresh_state()
        reading = choose_group(request, self.reading_context(), policy,
                               question="Which?", example="Read paper.md")
        row = next(row for row in reading.coverage(())
                   if row["path"] == self.empty.as_posix())
        self.assertIn("unselected", row["unavailable"])
        self.assertNotIn(self.empty, reading.members)
        self.assertFalse(row["complete"])

    def test_group_reading_rejects_ambiguous_and_ineligible_targets(self):
        from kilin.tools._shared.group_reading import choose_group

        policy = SourcePolicy(target_roles=("under_review",))
        context = self.reading_context()
        for question in ("Read manuscript.md and empty.md",
                         "Read unrelated.md"):
            with self.subTest(question=question):
                result = choose_group(
                    ToolRequest(question, question), context, policy,
                    question="Which?", example="Read paper.md",
                )
                self.assertIsInstance(result, str)
        self.session.embedding_session.embed_query.assert_not_called()
        context.ask_model.assert_not_called()

    def test_group_overview_preserves_original_evidence_order(self):
        from kilin.tools.paper_overview import tool

        context = self.reading_context()
        result = tool.run(tool.OverviewSettings(
            target_roles=("under_review",),
            related_evidence=("supplement_to",),
        ), ToolRequest("Summarize manuscript.md", "Summarize manuscript.md"),
            context)
        self.assertEqual([e["path"] for e in result.evidence],
                         [self.a, self.si])
        self.assertEqual([e["citation"] for e in result.evidence], [1, 2])
        prompt = context.write.call_args.args[1]
        self.assertLess(prompt.index("Source: manuscript.md"),
                        prompt.index("Source: supplement.md"))
        self.assertNotIn("private distractor", prompt)
        self.assertNotIn("bibliography entry", prompt)
        self.assertTrue(all(row["complete"] for row in
                            result.summary["member_coverage"]))
        context.rank.assert_not_called()

    def test_group_overview_reports_unread_anchor(self):
        from kilin.tools.paper_overview import tool

        self.edit(kilin.RelationEdit(self.si.as_posix(),
                                     self.empty.as_posix(), "supplement_to"))
        context = self.reading_context()
        context.write.return_value = "Supplement reports the response [1]."
        result = tool.run(tool.OverviewSettings(
            target_roles=("under_review",),
            related_evidence=("supplement_to",),
        ), ToolRequest("Summarize empty.md", "Summarize empty.md"), context)
        self.assertEqual([e["path"] for e in result.evidence], [self.si])
        self.assertIn("empty.md: no searchable text", result.answer)
        self.assertFalse(result.summary["member_coverage"][0]["complete"])

    def test_group_batch_review_uses_one_reading_call_limit(self):
        from kilin.tools.batch_review import tool

        context = self.reading_context()
        context.ask_model.return_value = "- Experiment described [1]"
        context.write.return_value = "Experiment described [1]."
        result = tool.run(tool.ReviewSettings(
            target_roles=("under_review",),
            related_evidence=("supplement_to",),
            max_model_calls=1, confirmation="never",
        ), ToolRequest("Read manuscript.md", "Read manuscript.md"), context)
        self.assertEqual([e["path"] for e in result.evidence], [self.a])
        context.ask_model.assert_called_once()
        self.assertEqual(result.summary["plan"]["batches"], 2)
        self.assertEqual(result.summary["plan"]["batches_to_run"], 1)
        self.assertFalse(result.summary["reading_complete"])
        self.assertIn("supplement.md (linked file): 0 of 1", result.answer)

    def test_reviewing_instructions_reach_synthesis_not_notes(self):
        """Apply the saved role boundary to the answer, not to the notes.

        """

        from kilin.project_behavior import (
            project_behavior_settings, save_project_behavior,
        )

        from kilin.tool_settings import save_tool_settings

        save_tool_settings(
            self.project.root, "batch_review",
            {"related_evidence": ["supplement_to"]},
        )
        session = self.session
        intent_id = "document_reading"
        config = session._behavior_config()
        self.assertIn("ROLE BOUNDARY", config.system_prompt)
        base_project = config.system_prompt
        base_intent = config.intents[intent_id].system_prompt

        for marker in ("FIRST", "SECOND"):
            with self.subTest(marker=marker):
                payload = project_behavior_settings(self.project.root)
                values = dict(payload["global"]["values"])
                values["system_prompt"] = base_project + " " + marker
                save_project_behavior(
                    self.project.root, "global", values,
                    expected_revision=payload["revision"],
                )
                payload = project_behavior_settings(self.project.root)
                selected = next(i for i in payload["intents"]
                                if i["id"] == intent_id)
                values = dict(selected["values"])
                values["system_prompt"] = base_intent + " " + marker
                save_project_behavior(
                    self.project.root, "intent", values,
                    intent_id=intent_id,
                    expected_revision=payload["revision"],
                )
                chat = session.chat_session
                chat.generate.reset_mock()
                chat.generate.side_effect = [
                    SimpleNamespace(
                        text="- Experiment description [1]",
                        finish_reason=None, repetition=(),
                        prompt_opens_thinking=False,
                    ),
                    SimpleNamespace(
                        text="- Robust response [2]", finish_reason=None,
                        repetition=(), prompt_opens_thinking=False,
                    ),
                    SimpleNamespace(
                        text="The documents describe measurements [1, 2].",
                        finish_reason=None, repetition=(),
                        prompt_opens_thinking=False,
                    ),
                ]
                with (
                    patch.object(session, "_route",
                                 return_value=RouteDecision(intent_id, True)),
                    patch.object(session, "_ask_router",
                                 return_value='{"terms": []}'),
                    patch.object(session, "_save_conversation",
                                 side_effect=lambda pending_turn, **kw:
                                 session.turns.append(pending_turn)),
                ):
                    answer = session.ask(
                        "Read the whole manuscript.md", use_router=False,
                    )
                self.assertIn("describe measurements", answer)
                self.assertEqual(chat.generate.call_count, 3)
                systems = [c.args[0][0]["content"]
                           for c in chat.generate.call_args_list]
                *notes, synthesis = systems
                for system in notes:
                    self.assertTrue(system.startswith("You read one part"))
                    self.assertNotIn("ROLE BOUNDARY", system)
                    self.assertNotIn(marker, system)
                self.assertIn(base_project + " " + marker, synthesis)
                self.assertIn(base_intent + " " + marker, synthesis)
                self.assertEqual(synthesis.count("ROLE BOUNDARY"), 1)
                if marker == "SECOND":
                    self.assertNotIn("FIRST", synthesis)
                from kilin._instructions import CONDITIONAL_PROMPTS

                for name, text in CONDITIONAL_PROMPTS.items():
                    self.assertNotIn(text, systems[0])
                    self.assertNotIn(text, systems[1])
                    if name == "evidence_unavailable":
                        self.assertNotIn(text, systems[2])
                    else:
                        self.assertEqual(systems[2].count(text), 1)
                self.assertIn("take notes", systems[0])
                self.assertIn("take notes", systems[1])
                self.assertIn("cite passage numbers", systems[2])
                self.assertEqual(
                    [item.path for item in session.turns[-1].evidence],
                    [self.a, self.si],
                )

    def test_group_batch_review_cancel_and_explicit_physical_lookup(self):
        from kilin.tools.batch_review import tool

        context = self.reading_context()
        context.confirm = Mock(return_value="cancel")
        result = tool.run(tool.ReviewSettings(confirmation="always"),
                          ToolRequest("Read supplement.md",
                                      "Read supplement.md"), context)
        context.ask_model.assert_not_called()
        context.write.assert_not_called()
        self.assertEqual(result.evidence, ())
        self.assertEqual(result.summary["document"], self.si.as_posix())
        self.assertEqual(len(result.summary["member_coverage"]), 1)

    def test_group_report_saves_partial_only_and_anchor_metadata(self):
        from kilin.tools.generate_paper_summary import tool
        from kilin.tools._shared.report_templates import (
            ReportTemplate, TemplateSection,
        )

        context = self.reading_context()
        context.ask_model.side_effect = [
            "- Experiment described [1]",
            "The experiment is described in the manuscript [1].",
        ]
        template = ReportTemplate("test", "Test Report", "", (
            TemplateSection("Summary", words=(3, 30)),
        ))
        with (
            patch.object(tool, "choose_template", return_value=template),
            patch.object(tool, "reference_entries", return_value=[]) as refs,
            patch.object(tool, "_write_pdf") as pdf,
        ):
            result = tool.run(tool.SummarySettings(
                target_roles=("under_review",),
                related_evidence=("supplement_to",),
                max_model_calls=1, confirmation="never",
            ), ToolRequest("Summarize manuscript.md",
                           "Summarize manuscript.md"), context)
        self.assertEqual([e["path"] for e in result.evidence], [self.a])
        self.assertEqual(result.summary["status"], "partial")
        self.assertFalse(result.summary["valid"])
        self.assertFalse(result.summary["reading_complete"])
        self.assertEqual([c.path for c in refs.call_args.args[0]], [self.a])
        pdf.assert_not_called()
        saved = self.project.root / result.summary["saved"]
        self.assertTrue(saved.name.endswith("_summary_partial.md"))
        self.assertIn("supplement.md (linked file): 0 of 1",
                      saved.read_text(encoding="utf-8"))

    def project_report_context(self, template=None):
        from kilin.tools.project_summary import tool

        context = self.reading_context()
        folder = self.project.root / "templates/project_summary"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "test_report.md").write_text(template or (
            "---\ntitle: Test Report\nscope: project\nmax_words: 200\n"
            "---\n\n**Documents:** {documents}\n\n"
            "## Measurements (per document, table)\n\n"
            "When: the document describes memory measurements.\n"
            "Do: | Measurement | Outcome |\n"
        ), encoding="utf-8")
        settings = tool.ProjectSummarySettings(
            template="test_report", target_roles=("under_review",),
            related_evidence=("supplement_to",), confirmation="never",
        )
        request = ToolRequest("Write test_report", "Write test_report")
        return tool, settings, request, context

    def project_report_two_anchors(self):
        self.edit(
            kilin.RoleEdit(self.b.as_posix(), "under_review"),
            kilin.RoleEdit(self.empty.as_posix(), "reference"),
            kilin.RelationEdit(self.si.as_posix(), self.b.as_posix(),
                               "supplement_to"),
            kilin.RelationEdit(self.bib.as_posix(), self.b.as_posix(),
                               "bibliography_for"),
        )
        self.session.chunks = [
            replace(c, start_line=47, end_line=47) if c.path == self.si
            else c for c in self.session.chunks
        ]

    def test_project_report_shared_member_has_one_physical_citation(self):
        self.project_report_two_anchors()
        tool, settings, request, context = self.project_report_context()
        context.ask_model.return_value = (
            "CHECK A: YES\nQUOTE A: Memory measurements reveal a robust "
            "response.\nVALUE A1 Measurement: Memory measurements\n"
            "VALUE A2 Outcome: robust response"
        )
        result = tool.run(settings, request, context)
        self.assertEqual(result.summary["coverage"]["selected"], 2)
        self.assertEqual(result.summary["coverage"]["read"], 2)
        self.assertEqual(result.summary["work"]["map_calls"], 2)
        self.assertEqual(result.summary["work"]["model_calls"], 2)
        self.assertEqual([e["path"] for e in result.evidence],
                         [self.a, self.b, self.si])
        self.assertEqual(result.evidence[2]["start_line"], 47)
        self.assertEqual(result.summary["physical_sources"]["3"],
                         self.si.as_posix())
        self.assertIn("2 of 2 documents.", result.answer)
        self.assertIn("| manuscript.md (G1) [3] | Memory measurements [3]",
                      result.answer)
        self.assertIn("| unrelated.md (G2) [3] | Memory measurements [3]",
                      result.answer)
        self.assertEqual(result.answer.count("[3] `supplement.md`"), 1)
        self.assertNotIn("refs.bib", result.answer)
        for call in context.ask_model.call_args_list:
            self.assertIn("Source [3] supplement.md", call.args[1])
            self.assertNotIn("bibliography entry", call.args[1])
        self.assertTrue(result.summary["valid"], result.answer)
        context.rank.assert_not_called()
        self.session.embedding_session.embed_query.assert_not_called()

    def test_project_report_caps_logical_anchors_before_maps(self):
        self.project_report_two_anchors()
        tool, settings, request, context = self.project_report_context()
        context.ask_model.return_value = "CHECK A: UNCLEAR\nQUOTE A: NONE"
        result = tool.run(replace(settings, max_documents=1), request,
                          context)
        context.ask_model.assert_called_once()
        self.assertEqual(result.summary["coverage"]["omitted"],
                         [self.b.as_posix()])
        self.assertEqual([e["path"] for e in result.evidence],
                         [self.a, self.si])
        self.assertIn("it covers only 1 of 2 documents", result.answer)
        self.assertFalse(result.summary["valid"])
        self.assertNotIn("private distractor",
                         context.ask_model.call_args.args[1])

    def test_project_report_omitted_member_is_not_negative_evidence(self):
        self.project_report_two_anchors()
        tool, settings, request, context = self.project_report_context()
        context.confirm = Mock(return_value="quick")
        context.ask_model.return_value = "CHECK A: NO\nQUOTE A: none"
        with patch.object(tool._config, "QUICK_DOCUMENT_TOKENS", 20):
            result = tool.run(replace(settings, max_documents=1,
                                      confirmation="always"), request,
                              context)
        rows = result.summary["member_coverage"][0]["members"]
        self.assertEqual([row["status"] for row in rows],
                         ["read", "omitted"])
        self.assertEqual([e["path"] for e in result.evidence], [self.a])
        self.assertIn("not all of its files were read", result.answer)
        self.assertIn("can still be in a part that was not read",
                      result.answer)
        self.assertFalse(result.summary["valid"])

    def test_project_report_unindexed_related_member_is_disclosed(self):
        self.project_report_two_anchors()
        self.edit(kilin.RoleEdit(self.empty.as_posix(), "supplementary"),
                  kilin.RelationEdit(self.empty.as_posix(),
                                     self.a.as_posix(), "supplement_to"))
        tool, settings, request, context = self.project_report_context()
        context.ask_model.return_value = "CHECK A: UNCLEAR\nQUOTE A: NONE"
        result = tool.run(settings, request, context)
        rows = result.summary["member_coverage"][0]["members"]
        missing = next(row for row in rows if row["path"] == "empty.md")
        self.assertEqual(missing["status"], "unavailable")
        self.assertIn("unindexed", missing["unavailable"])
        self.assertIn(1, result.summary["incomplete_groups"])
        self.assertNotIn(self.empty, [e["path"] for e in result.evidence])
        self.assertFalse(result.summary["valid"])

    def test_project_report_failed_map_does_not_claim_shared_read(self):
        self.project_report_two_anchors()
        tool, settings, request, context = self.project_report_context()
        context.ask_model.side_effect = [
            "CHECK A: UNCLEAR\nQUOTE A: NONE", RuntimeError("map failed"),
        ]
        result = tool.run(settings, request, context)
        self.assertEqual(result.summary["failed"], [2])
        self.assertEqual([e["citation"] for e in result.evidence], [1, 3])
        rows = result.summary["member_coverage"][1]["members"]
        self.assertEqual([row["status"] for row in rows],
                         ["failed", "failed"])
        self.assertIn("Not read: G2.", result.answer)
        self.assertIn("`unrelated.md` (not read), `supplement.md` (not read)",
                      result.answer)
        self.assertFalse(result.summary["valid"])

    def test_project_report_unread_anchor_not_substituted_by_supplement(self):
        self.edit(kilin.RoleEdit(self.a.as_posix(), "reference"),
                  kilin.RelationEdit(self.si.as_posix(),
                                     self.empty.as_posix(), "supplement_to"))
        tool, settings, request, context = self.project_report_context()
        context.ask_model.return_value = (
            "CHECK A: YES\nQUOTE A: Memory measurements reveal a robust "
            "response.\nENTRY A: Memory measurements | robust response"
        )
        result = tool.run(settings, request, context)
        self.assertEqual([e["path"] for e in result.evidence], [self.si])
        self.assertEqual([e["citation"] for e in result.evidence], [2])
        self.assertIn("`empty.md` (not read)", result.answer)
        self.assertNotIn("[1]", result.answer)
        self.assertFalse(result.summary["valid"])

    def test_project_report_repair_uses_physical_not_parent_text(self):
        self.edit(kilin.RoleEdit(self.empty.as_posix(), "reference"))
        template = (
            "---\ntitle: Test Report\nscope: project\nmax_words: 200\n"
            "---\n\n## Findings (3-40 words)\n\nReport findings.\n"
        )
        for repair in (0, 1):
            with self.subTest(repair=repair):
                tool, settings, request, context = (
                    self.project_report_context(template)
                )
                context.ask_model.side_effect = [
                    "NOTE 1: Memory measurements reveal a robust "
                    "response [2].",
                    "Memory measurements reveal a robust response [1].",
                    "Memory measurements reveal a robust response [2].",
                ]
                result = tool.run(replace(settings, repair_attempts=repair),
                                  request, context)
                self.assertEqual(result.summary["valid"], bool(repair),
                                 result.answer)
                if repair:
                    self.assertIn("robust response [2].", result.answer)
                else:
                    self.assertIn("could not be traced to",
                                  result.answer)
                self.assertNotIn("robust response [1].", result.answer)

    def test_project_report_generation_cancel_publishes_nothing(self):
        from kilin.tools import GenerationCancelled

        self.project_report_two_anchors()
        tool, settings, request, context = self.project_report_context()
        context.ask_model.side_effect = [
            "CHECK A: UNCLEAR\nQUOTE A: NONE", GenerationCancelled(),
        ]
        with self.assertRaises(GenerationCancelled):
            tool.run(settings, request, context)
        self.assertFalse(list((self.project.root / "outputs").glob("*.md")))

    def test_project_report_rejects_stale_view_before_publication(self):
        self.project_report_two_anchors()
        tool, settings, request, context = self.project_report_context()

        def change(*args):
            self.edit(kilin.RoleEdit(self.b.as_posix(), "background"))
            return "CHECK A: UNCLEAR\nQUOTE A: NONE"

        context.ask_model.side_effect = change
        with self.assertRaises(SourceViewConflict):
            tool.run(settings, request, context)
        self.assertFalse(list((self.project.root / "outputs").glob("*.md")))

    def test_restrict_before_channels_and_source_limits(self):
        from kilin.retrievals.source_cards import index

        for strategy in ("hybrid", "source_first"):
            with self.subTest(strategy=strategy):
                view = self.view(self.a)
                with (
                    patch.object(rag, "semantic_search",
                                 wraps=rag.semantic_search) as semantic,
                    patch.object(rag, "lexical_search",
                                 wraps=rag.lexical_search) as lexical,
                    patch.object(index, "_cosine") as cosine,
                ):
                    result = self.retrieve(view, strategy)
                for search in (semantic, lexical):
                    self.assertEqual({item.path for item in
                                      search.call_args.args[0].chunks},
                                     {self.a, self.si})
                self.assertTrue(result.passages)
                self.assertEqual({item.path for item in result.passages},
                                 {self.a, self.si})
                self.assertEqual(result.view, view)
                self.assertEqual(result.coverage["requested_sources"], 2)
                self.assertNotIn(self.bib, result.sources)
                # All cached cards here are ineligible (a supplement,
                # bibliography, unrelated paper, or unindexed anchor).
                cosine.assert_not_called()
        self.assertEqual(self.session.embedding_session.embed_query.call_count,
                         2)

    def test_excluded_cards_are_not_scored(self):
        from kilin.retrievals.source_cards import index

        vector_index = self.session.source_card_vectors
        self.session.source_card_vectors = replace(vector_index, records=(
            *vector_index.records,
            SourceCardVector(self.a, "scientific_paper", "a" * 64,
                             "b" * 64, ((0.1, 0.9),)),
        ))
        with patch.object(index, "_cosine", wraps=index._cosine) as cosine:
            result = self.retrieve(self.view(self.a))
        cosine.assert_called_once()
        self.assertIn(self.a, result.sources)
        self.assertNotIn(self.b, result.sources)

    def test_graph_ranking_and_expansion_receive_only_allowed_entities(self):
        session = self.session
        names = ("main.target", "other.distractor", "extra.measure")
        chunks = [replace(item, kind="python_function", symbol=name)
                  for item, name in zip(session.chunks[:3], names)]
        chunks.append(session.chunks[3])
        session.chunks = chunks
        session.indexes.semantic = replace(session.indexes.semantic,
                                           chunks=tuple(chunks))
        session.indexes.lexical = build_lexical_index(chunks)
        session.indexes.code_graph = CodeGraph(tuple(
            CodeEntity(name, "python_function", item.path)
            for name, item in zip(names, chunks[:3])
        ), (CodeRelation(names[0], "calls", names[1]),
            CodeRelation(names[1], "calls", names[2])))
        view = self.view(self.a)
        with (
            patch.object(rag, "code_search", wraps=rag.code_search) as code,
            patch.object(rag, "expand_retrieval_context",
                         wraps=rag.expand_retrieval_context) as expand,
        ):
            result = session._retrieve_for_tool(RetrievalRequest(
                "Explain target()", EvidenceLimits(2, 1, 2, 2000),
                strategy="hybrid", view=view,
            ))
        code.assert_called_once()
        expand.assert_called_once()
        graph, ranked_chunks = code.call_args.args[:2]
        self.assertEqual({item.path for item in graph.entities},
                         {self.a, self.si})
        self.assertEqual(graph.relations, ())
        self.assertEqual({item.path for item in ranked_chunks},
                         {self.a, self.si})
        self.assertEqual(expand.call_args.args[2], graph)
        self.assertNotIn(self.b, result.sources)
        session.embedding_session.embed_query.assert_called_once()

    def test_physical_tool_scope_before_truncation(self):
        for strategy in ("source_first", "hybrid"):
            with self.subTest(strategy=strategy):
                result = self.session._retrieve_for_tool(RetrievalRequest(
                    "memory", EvidenceLimits(1, 1, 1, 1000),
                    strategy=strategy, scope=(self.a,),
                ))
                self.assertEqual(tuple(item.path for item in result.passages),
                                 (self.a,))

    def test_lookup_can_rank_bibliography_but_not_unrelated_papers(self):
        view = self.view(self.a, policy=replace(self.policy, purpose="lookup"))
        result = self.retrieve(view)
        self.assertEqual({item.path for item in result.passages},
                         {self.a, self.bib})
        self.assertNotIn(self.si, result.sources)
        with self.assertRaisesRegex(ValueError, "conflicts"):
            self.session._retrieve_for_tool(RetrievalRequest(
                "memory", EvidenceLimits(2, 1, 2, 2000),
                view=view, include_bibliographies=False,
            ))

    def test_preferred_comparison_keeps_other_eligible_candidates(self):
        result = self.retrieve(self.view(self.a, mode="preferred"))
        self.assertEqual(result.sources[0], self.a)
        self.assertTrue(result.passages)
        self.assertIn(self.b, result.view.candidates)
        self.assertNotIn(self.bib, result.sources)

    def test_empty_and_unindexed_restrictions_never_embed(self):
        for path in ((), (self.empty,)):
            result = self.retrieve(self.view(*path))
            self.assertEqual(result.passages, ())
            self.assertEqual(result.coverage["requested_sources"], len(path))
            if path:
                self.assertIn("empty.md", result.coverage["missing_sources"])
        self.session.embedding_session.embed_query.assert_not_called()

    def test_stale_and_forged_view_fail_before_query(self):
        view = self.view(self.a)
        forged_group = replace(view.groups[0], evidence=(self.a, self.b))
        forged = replace(view, groups=(forged_group,))
        with self.assertRaises(SourceViewConflict):
            self.retrieve(forged)
        self.edit(kilin.RoleEdit(self.a.as_posix(), "reference"))
        with self.assertRaises(SourceViewConflict):
            self.retrieve(view)
        view = self.view(self.a)
        self.session.indexes.fingerprint = "new-index"
        with self.assertRaises(SourceViewConflict):
            self.retrieve(view)
        self.session.embedding_session.embed_query.assert_not_called()

    def test_index_generation_changed_during_query_rejected(self):
        view = self.view(self.a)

        def embed(*args, **kwargs):
            self.session.indexes.fingerprint = "new-index"
            return [1.0, 0.0]

        self.session.embedding_session.embed_query.side_effect = embed
        with self.assertRaisesRegex(SourceViewConflict, "generation changed"):
            self.retrieve(view)

    def test_document_selection_only_uses_targets(self):
        view = self.view(self.a)
        selection = self.session._read_document("memory", 1000, view=view)
        self.assertEqual(selection.path, self.a)
        self.assertEqual(tuple(item.path for item in selection.chunks),
                         (self.a,))
        self.assertIsNone(self.session._read_document(
            "memory", 1000, view=self.view(self.empty),
        ))
        selection = self.session._read_document(
            "memory", 1000, view=self.view(self.bib,
                                          policy=SourcePolicy("lookup")),
        )
        self.assertEqual(selection.path, self.bib)

    def test_named_document_not_preferred_by_passage_quota(self):
        intent = replace(_intent(), retrieval_strategy="source_first",
                         related_evidence=("supplement_to",),
                         related_lookup=("bibliography_for",),
                         passages_per_source=4)
        request = ToolRequest("Explain manuscript.md", "memory")
        view = self.session._ordinary_source_view(request, intent)
        self.assertEqual(view.operation.scope.mode, "restricted")
        self.assertEqual(set(view.evidence), {self.a, self.si})
        view = self.session._ordinary_source_view(
            ToolRequest("Compare manuscript.md with others", "memory"),
            intent,
        )
        self.assertEqual(view.operation.scope.mode, "preferred")
        self.assertIn(self.b, view.candidates)
        # Explicitly naming a supplement is a physical lookup, not an
        # independent-document candidate.
        view = self.session._ordinary_source_view(
            ToolRequest("Read supplement.md", "memory"), intent,
        )
        self.assertEqual(view.operation.policy.purpose, "lookup")
        self.assertEqual(view.lookup, (self.si,))

    def test_comparison_with_one_document_searches_the_project(self):
        intent = replace(_intent(), retrieval_strategy="source_first")
        for question, search, mode in (
            ("Compare our draft with manuscript.md.", True, "preferred"),
            ("Compare our draft with manuscript.md.", False, "restricted"),
            ("Compare the parts of manuscript.md.", True, "restricted"),
        ):
            with self.subTest(question=question, search=search):
                view = self.session._ordinary_source_view(
                    ToolRequest(question, "memory"), intent,
                    route_scope=search,
                )
                self.assertEqual(view.operation.scope.mode, mode)
                self.assertEqual(view.operation.scope.paths, (self.a,))
                self.assertEqual(self.b in view.candidates,
                                 mode == "preferred")

    def test_documents_named_by_their_kind(self):
        intent = replace(_intent(), retrieval_strategy="source_first")
        self.session.source_cards = SimpleNamespace(records=[
            SimpleNamespace(result=SimpleNamespace(
                status="not_applicable", path=self.b, card=None,
                reason="The text is a letter, not a scientific paper."))])
        question = "Does the letter agree with manuscript.md?"
        for expected, search, options in (
            ((self.a, self.b), True, {}),
            # A question about code, and a kind of request that reads only
            # files with another role.
            ((self.a,), True, {"prefer_source_code": True}),
            ((self.a,), True, {"target_roles": ("under_review",)}),
            ((self.a,), False, {}),
        ):
            with self.subTest(search=search, options=options):
                view = self.session._ordinary_source_view(
                    ToolRequest(question, "memory"),
                    replace(intent, **options), route_scope=search,
                )
                self.assertEqual(view.operation.scope.mode, "restricted")
                self.assertEqual(view.operation.scope.paths, expected)
        # An answer that searches the project anyway only notes the name.
        record = {}
        self.session._ordinary_source_view(
            ToolRequest(question, "memory"), intent, route_scope=True,
            whole=True, record=record)
        self.assertEqual(record["source_resolution"]["paths"],
                         [self.a.as_posix()])

    def test_explicit_linked_sources_in_ordinary_answers(self):
        """Rank only the named files, without creating paper candidates."""

        intent = replace(_intent(), retrieval_strategy="source_first",
                         related_evidence=("supplement_to",),
                         related_lookup=("bibliography_for",))
        for question in (
            "Compare manuscript.md and supplement.md.",
            "Compare the paper manuscript.md and supplement.md.",
        ):
            with self.subTest(question=question):
                view = self.session._ordinary_source_view(
                    ToolRequest(question, "memory"), intent,
                    route_scope=True,
                )
                self.assertEqual(view.operation.policy.purpose, "lookup")
                self.assertEqual(view.operation.scope.mode, "restricted")
                self.assertEqual(set(view.lookup), {self.a, self.si})
                self.assertEqual(view.candidates, ())
                result = self.retrieve(view, count=4)
                self.assertEqual({item.path for item in result.passages},
                                 {self.a, self.si})
        # A document-only tool must still reject a dependent target.
        with self.assertRaises(ValueError):
            self.view(self.si)
        view = self.session._ordinary_source_view(
            ToolRequest("Explain manuscript.md", "memory"), intent,
        )
        self.assertEqual(set(view.evidence), {self.a, self.si})

    def test_ordinary_answer_reads_only_files_with_its_roles(self):
        """Exclude other files from a search, a reading and earlier passages.

        What is linked to a file with the right role still comes with it.

        """

        intent = replace(_intent(), related_evidence=("supplement_to",))

        def ordinary(question: str, *roles: str):
            return self.session._ordinary_source_view(
                ToolRequest(question, "memory"),
                replace(intent, target_roles=roles), route_scope=True)

        view = ordinary("How strong is the response?", "under_review")
        self.assertEqual(view.operation.scope.mode, "project")
        self.assertEqual(set(view.evidence), {self.a, self.empty, self.si})
        self.assertEqual(
            {item.path for item in self.retrieve(view, count=4).passages},
            {self.a, self.si})
        view = ordinary("Explain manuscript.md.", "under_review")
        self.assertEqual(view.operation.scope.paths, (self.a,))
        # "It" is the only file that can be read.
        view = ordinary("How long is it?", "reference")
        self.assertEqual(view.operation.scope.paths, (self.b,))
        for question in ("Explain unrelated.md.", "Explain supplement.md.",
                         "Compare manuscript.md with unrelated.md."):
            with self.subTest(question=question), self.assertRaisesRegex(
                    SourceViewConflict, "is not eligible"):
                ordinary(question, "under_review")
        view = ordinary("Explain supplement.md.",
                        "under_review", "supplementary")
        self.assertEqual(view.lookup, (self.si,))
        view = ordinary("How strong is the response?")
        self.assertEqual(set(view.evidence),
                         {self.a, self.b, self.empty, self.si})

    def test_explicit_lookup_operand_precedes_earlier_paper(self):
        view = self.session._ordinary_source_view(
            ToolRequest("Find refs.bib entries about this paper", "memory",
                        earlier=(EarlierTurn(1, "Read manuscript.md",
                                             (self.a,)),)),
            _intent(),
        )
        self.assertEqual(view.operation.scope.paths, (self.bib,))
        self.assertEqual(view.operation.policy.purpose, "lookup")
        self.assertEqual(view.lookup, (self.bib,))

    def test_raw_view_cannot_rank_passages(self):
        with self.assertRaisesRegex(ValueError, "Raw-file"):
            self.retrieve(self.view(self.a, policy=SourcePolicy("raw")))
        self.session.embedding_session.embed_query.assert_not_called()

    def test_removed_prefix_does_not_block_named_current_sources(self):
        """A removed shorter filename must not poison a current report."""

        old = Path("Hum_Castro.pdf")
        current = Path("Hum_Castro.pdf.pdf")
        criteria = Path("Review instructions, VR-BUL-call3.docx")
        for path in (old, current, criteria):
            self.texts[path] = "test document"
            (self.project.source / path).write_text(
                self.texts[path], encoding="utf-8",
            )
        self.edit(*(kilin.RoleEdit(path.as_posix(), "under_review")
                    for path in (old, current, criteria)))

        # Reconcile a removed source exactly as in the saved workspace.
        (self.project.source / old).unlink()
        del self.texts[old]
        self.edit()
        self.session.chunks.extend(
            chunk(f"report-{number}", self.texts[path],
                  path=path.as_posix())
            for number, path in enumerate((current, criteria))
        )
        self.refresh_state()
        inspection = kilin.inspect_source_manifest(self.project)
        self.assertIn(old.as_posix(),
                      {item.path for item in inspection.inactive_files})
        intent = replace(_intent(), retrieval_strategy="source_first",
                         related_evidence=("supplement_to",),
                         related_lookup=("bibliography_for",))
        question = (
            "Using the report generation intent, evaluate and contrast "
            "the candidates in Hum_Castro.pdf.pdf, based on the criteria "
            "in Review instructions, VR-BUL-call3.docx. Present it as a "
            "table and use a broad range of grades, but always being fair "
            "in the comparison. Use also half-grades as you see fit."
        )
        with patch.object(self.session, "_ask_router") as router:
            view = self.session._ordinary_source_view(
                ToolRequest(question, question, earlier=(
                    EarlierTurn(1, "Read unrelated.md", (self.b,)),
                )), intent, route_scope=True,
            )
        router.assert_not_called()
        self.assertEqual(view.operation.scope.mode, "restricted")
        self.assertEqual(set(view.operation.scope.paths), {current, criteria})
        self.assertEqual(set(view.evidence), {current, criteria})
        for unavailable in (
            "Read Hum_Castro.pdf.",
            "Compare Hum_Castro.pdf.pdf with Hum_Castro.pdf.",
        ):
            with self.subTest(question=unavailable):
                with self.assertRaisesRegex(SourceViewConflict,
                                            "no longer selected"):
                    self.session._ordinary_source_view(
                        ToolRequest(unavailable, unavailable), intent,
                    )

    def test_unresolved_answer_stops_before_retrieval_or_generation(self):
        """The real answer state machine must save a clarification only."""
        session = self.session
        intent = _intent()
        config = _type_config(intent)
        config.retrieval_instruction = "Retrieve evidence"
        question = "Compare manuscript.md with unknown.pdf."
        with (
            patch.object(session, "_behavior_config", return_value=config),
            patch.object(session, "_route", return_value=RouteDecision(
                intent.intent_id, True,
            )),
            patch.object(session, "_save_conversation", side_effect=lambda
                         pending_turn, **options: session.turns.append(
                             pending_turn)),
        ):
            answer = session.ask(question, use_router=False)
        self.assertIn("unknown.pdf", answer)
        self.assertEqual(session.turns[-1].evidence, ())
        record = session.turns[-1].parameters["source_resolution"]
        self.assertEqual(record["status"], "unresolved")
        self.assertIsNotNone(record["index_generation"])
        session.embedding_session.embed_query.assert_not_called()
        session.chat_session.reply.assert_not_called()

    def test_multiple_named_documents_cannot_enter_single_document_read(self):
        session = self.session
        intent = _intent("document")
        config = _type_config(intent)
        config.retrieval_instruction = "Retrieve evidence"
        with (
            patch.object(session, "_behavior_config", return_value=config),
            patch.object(session, "_route", return_value=RouteDecision(
                intent.intent_id, True,
            )),
            patch.object(session, "_save_conversation", side_effect=lambda
                         pending_turn, **options: session.turns.append(
                             pending_turn)),
        ):
            answer = session.ask("Read manuscript.md and unrelated.md",
                                 use_router=False)
        self.assertIn("needs one document", answer)
        self.assertEqual(session.turns[-1].evidence, ())
        session.embedding_session.embed_query.assert_not_called()
        session.chat_session.reply.assert_not_called()

    def test_comparison_follow_up_reaches_generation_with_both_sources(self):
        """A saved comparison's operands, not incidental evidence, persist."""

        session = self.session
        prior = self.earlier_turn()
        record = DocumentResolution("restricted", (self.a, self.b)).record()
        session.turns = [replace(
            prior, question="Compare manuscript.md and unrelated.md.",
            parameters={**prior.parameters, "source_resolution": record},
        )]
        intent = replace(
            _intent(related=True), retrieval_strategy="source_first",
            max_sources=2, passages_per_source=2,
        )
        config = _type_config(intent)
        config.retrieval_instruction = "Retrieve evidence"
        config.conditional_prompts = (
            ("evidence_available", "Cite the selected sources."),
            ("multiple_sources", "Compare physical sources."),
        )
        decision = RouteDecision(intent.intent_id, False,
                                 related_turn_ids=(1,))
        question = (
            "Summarize that comparison as two differences and one shared "
            "principle. Attribute each claim to its physical paper."
        )
        with (
            patch.object(session, "_behavior_config", return_value=config),
            patch.object(session, "_route", return_value=decision),
            patch.object(session, "_save_conversation", side_effect=lambda
                         pending_turn, **options: session.turns.append(
                             pending_turn)),
            patch.object(session, "_ask_router") as scope_router,
        ):
            session.ask(question, use_router=False)
        turn = session.turns[-1]
        resolution = turn.parameters["source_resolution"]
        self.assertEqual(resolution["status"], "restricted")
        self.assertEqual(resolution["paths"], [self.a.as_posix(),
                                               self.b.as_posix()])
        self.assertEqual(resolution["antecedents"], [1])
        self.assertEqual({item.path for item in turn.evidence},
                         {self.a, self.b})
        system = session.chat_session.restore_history.call_args.args[0]
        self.assertIn("Cite the selected sources.", system[0]["content"])
        self.assertIn("Compare physical sources.", system[0]["content"])
        scope_router.assert_not_called()
        session.embedding_session.embed_query.assert_called_once()
        session.chat_session.reply.assert_called_once()

    def test_standalone_topical_pronoun_does_not_inherit_document(self):
        session = self.session
        prior = replace(self.earlier_turn(), question="Read manuscript.md")
        intent = _intent()
        config = _type_config(intent)
        config.retrieval_instruction = "Retrieve evidence"
        for question, status in (
            ("What is optical trapping, and how does it work?", "project"),
            ("Explain that paper.", "restricted"),
        ):
            with self.subTest(question=question):
                session.turns = [prior]
                with (
                    patch.object(session, "_behavior_config",
                                 return_value=config),
                    patch.object(session, "_route",
                                 return_value=RouteDecision(
                                     intent.intent_id, True,
                                 )),
                    patch.object(session, "_save_conversation",
                                 side_effect=lambda pending_turn, **options:
                                 session.turns.append(pending_turn)),
                ):
                    session.ask(question, use_router=False)
                record = session.turns[-1].parameters["source_resolution"]
                self.assertEqual(record["status"], status)
                self.assertEqual(record["paths"], ["manuscript.md"]
                                 if status == "restricted" else [])

    def ask(self, question, related=(), intent=None, use_router=False,
            another_way=False, dropped=(), **options):
        """Ask as in the app; return the saved turn. Only the models are fake.

        Parameters
        ----------
        question: str
            The message.
        related: tuple[int, ...], optional
            Turns that the router relates to it. Defaults to none.
        intent: Intent | None, optional
            Its kind. Defaults to an ordinary question.
        use_router: bool, optional
            Whether KíLín may ask a model about the question. What the router
            says is fixed here. Defaults to ``False``.
        another_way: bool, optional
            Whether the user has asked this before and wants another answer.
            Defaults to ``False``.
        dropped: tuple[int, ...], optional
            Turns that it relates, although no word of the question shows it.
            Defaults to none.
        **options
            Other options of ``RAGSession.ask``.

        """
        intent = intent or _intent()
        config = _type_config(intent)
        config.retrieval_instruction = "Retrieve evidence"
        with (
            patch.object(self.session, "_behavior_config",
                         return_value=config),
            patch.object(self.session, "_route", return_value=RouteDecision(
                intent.intent_id, not related, related_turn_ids=related,
                refers_back=refers_back(question), another_way=another_way,
                dropped_turns=tuple((number, _NO_SIGN) for number in dropped),
            )),
            patch.object(self.session, "_save_conversation",
                         side_effect=lambda pending_turn, **options:
                         self.session.turns.append(pending_turn)),
        ):
            self.session.ask(question, use_router=use_router, **options)
        return self.session.turns[-1]

    def search_that_found(self, *paths):
        """Return a turn whose question named no document."""
        prior = self.earlier_turn()
        return replace(
            prior, question="Which experiments were made?",
            evidence=tuple(item for item in prior.evidence
                           if item.path in paths),
            parameters={
                **prior.parameters,
                "source_resolution": DocumentResolution("project").record(),
            },
        )

    def test_follow_up_to_a_search_begins_with_its_document(self):
        for related in ((1,), ()):
            with self.subTest(related=related):
                self.session.turns = [self.search_that_found(self.b)]
                turn = self.ask("What are its limits?", related)
                record = turn.parameters["source_resolution"]
                self.assertEqual((record["status"], record["paths"]),
                                 ("preferred", ["unrelated.md"]))
                self.assertEqual(turn.evidence[0].path, self.b)
                self.assertIn(self.a, {item.path for item in turn.evidence})
                self.assertEqual(turn.answer, "model answer")

    NOTE = ("`unrelated.md`, the file discussed in turn 1, does not seem to "
            "say this, so all files were searched.")

    def follow_up(self, reply, question="What are its limits?", **options):
        """Ask after an answer from one document, and count the checks.

        Parameters
        ----------
        reply: str
            What the model says: is this document enough?
        question: str, optional
            The question.
        **options
            Options of ``ask``.

        Returns
        -------
        tuple[ConversationTurn, list[str]]
            The new turn, and the prompts of the checks.

        """
        self.session.turns = [self.search_that_found(self.b)]
        with patch.object(self.session, "_ask_judge",
                          return_value=reply) as judge:
            turn = self.ask(question, **{
                "use_router": True, "intent": self.bounded(), **options})
        return turn, [call.args[1] for call in judge.call_args_list]

    @staticmethod
    def bounded(**options):
        """Return an ordinary intent that asks nothing about its passages."""
        return replace(_intent(), retrieval_strategy="source_first",
                       related_evidence=("supplement_to",), **options)

    def test_document_of_the_last_answer_can_be_enough(self):
        turn, prompts = self.follow_up("Yes.")
        self.assertEqual({item.path for item in turn.evidence}, {self.b})
        self.assertEqual(turn.answer, "model answer")
        # A later question can need the other files again.
        record = turn.parameters["source_resolution"]
        self.assertEqual((record["status"], record["paths"]),
                         ("preferred", ["unrelated.md"]))
        self.assertIs(record["alone"]["enough"], True)
        self.assertEqual(len(prompts), 1)
        self.assertIn(self.texts[self.b], prompts[0])
        self.assertNotIn(self.texts[self.si], prompts[0])
        self.assertIn("Question: What are its limits?\n", prompts[0])

    def test_other_files_are_searched_if_it_is_not_enough(self):
        before = self.follow_up("", use_router=False)[0]
        self.assertEqual(before.answer, "model answer")
        for reply, answer in (
            ("no", f"model answer\n\n{self.NOTE}"),
            # Nobody knows, so nothing is said.
            ("Perhaps", "model answer"),
        ):
            with self.subTest(reply=reply):
                turn, prompts = self.follow_up(reply)
                self.assertEqual(turn.evidence, before.evidence)
                self.assertIn(self.a, {item.path for item in turn.evidence})
                self.assertEqual(turn.answer, answer)
                self.assertEqual(len(prompts), 1)
        self.assertNotIn("alone", turn.parameters["source_resolution"])

    def test_no_note_if_the_answer_cites_the_document(self):
        """A model can say no, and the answer finds it there all the same."""
        reply = self.session.chat_session.reply
        for answer, note in (
            ("Ten mice [1].", ""), ("Ten mice [source 1].", ""),
            ("Ten mice [2].", f"\n\n{self.NOTE}"),
            ("<think>It is in [1].</think>\n\nTen mice [2].",
             f"\n\n{self.NOTE}"),
        ):
            with self.subTest(answer=answer):
                reply.return_value = answer
                streamed = []
                turn, _ = self.follow_up(
                    "no", token_callback=streamed.append)
                self.assertEqual(turn.evidence[0].path, self.b)
                self.assertTrue(turn.answer.endswith(note or "]."))
                self.assertEqual("".join(streamed), note)

    def test_incomplete_answer_gets_no_note(self):
        self.session.chat_session.reply.return_value = ""
        turn, _ = self.follow_up("no")
        self.assertIn("completion", turn.parameters)
        self.assertNotIn(self.NOTE, turn.answer)

    def test_answer_that_does_not_find_it_tells_what_was_searched(self):
        reply = self.session.chat_session.reply
        reply.return_value = (
            "<think>Is it stated?</think>\n\nThe file does not state it.")
        for said, note in (("yes", (
                "Only `unrelated.md` was searched, the file discussed in turn "
                "1. To search the others too, ask again with \"in all "
                "files\".")), ("no", self.NOTE), ("perhaps", "")):
            with self.subTest(said=said):
                streamed = []
                turn, _ = self.follow_up(said, token_callback=streamed.append)
                self.assertTrue(
                    turn.answer.endswith(f"state it.\n\n{note}" if note
                                         else "state it."))
                self.assertTrue("".join(streamed).endswith(note))

    def test_files_of_a_document_are_read_with_it(self):
        """The supplement belongs to the manuscript."""
        found = self.search_that_found(self.a)
        with patch.object(self, "search_that_found", return_value=found):
            turn, prompts = self.follow_up("yes")
        self.assertIn(self.texts[self.si], prompts[0])
        self.assertEqual({item.path for item in turn.evidence},
                         {self.a, self.si})

    def test_nothing_is_asked_about_other_questions(self):
        for question, options in (
            ("What are its limits?", {"use_router": False}),
            # The last answer was not what the user wanted.
            ("What are its limits?", {"another_way": True}),
            # Of code, other files call it and test it.
            ("What are its limits?",
             {"intent": self.bounded(prefer_source_code=True)}),
            ("What does manuscript.md report?", {}),
            ("Do our results agree with it?", {}),
            ("What are its limits, according to all files?", {}),
            ("Which experiments failed?", {}),
            # It names another study itself.
            ("What does the study by Moreau report?", {"related": (1,)}),
            ("What does the study by Moreau report?", {"dropped": (1,)}),
            ("How many mice died in Moreau's study?", {"dropped": (1,)}),
            # This is the subject of manuscript.md.
            ("What does the report on descriptions say?", {"related": (1,)}),
        ):
            with self.subTest(question=question, options=options):
                turn, prompts = self.follow_up("no", question, **options)
                self.assertEqual(prompts, [])
                self.assertEqual(turn.answer, "model answer")

    def test_tool_knows_that_another_answer_is_wanted(self):
        for wanted in (True, False):
            with self.subTest(wanted=wanted), patch.object(
                    rag, "run_tool",
                    return_value=ToolResult("ok", (), {})) as runner:
                self.session._run_tool(
                    ToolUse("project_inventory", None), "Who paid?",
                    RouteDecision("test_intent", True, another_way=wanted),
                    trace_turn_id=None, report_phase=Mock())
                request = runner.call_args.args[1]
                self.assertIs(request.another_way, wanted)

    def test_larger_model_tells_whether_it_is_enough(self):
        """A small one finds too easily that a document has the answer."""
        for answering, routing, larger in (
            ("example/a-1.7B", "example/r-4B", True),
            ("example/a-8B", "example/r-4B", False),
        ):
            with self.subTest(answering=answering), \
                    patch.object(rag, "side_reply",
                                 return_value="no") as side, \
                    patch.object(rag, "run_tool", return_value=ToolResult(
                        "ok", (), {})) as runner:
                self.session.turns = [self.search_that_found(self.b)]
                answers = self.session.chat_session
                router = Mock(input_token_total=0, output_token_total=0)
                answers.model_id = answering
                self.session.router_model = routing
                self.session._router_session = router
                asked = router if larger else answers
                turn = self.ask("What are its limits?", use_router=True,
                                intent=self.bounded())
                self.assertIs(
                    turn.parameters["source_resolution"]["alone"]["enough"],
                    False)
                # Other side replies are the summary of the answer.
                self.assertEqual(
                    [call.args[0] for call in side.call_args_list
                     if "You check search results" in call.args[1]], [asked])
                # A tool gets it beside the check of its own passages.
                self.session._run_tool(
                    ToolUse("project_inventory", None), "Who paid?",
                    RouteDecision("test_intent", True), trace_turn_id=None,
                    report_phase=Mock())
                context = runner.call_args.args[2]
                for ask, model in ((context.ask_judge, asked),
                                   (context.ask_check, answers)):
                    self.assertEqual(ask("system", "prompt", 8), "no")
                    side.assert_called_with(
                        model, "system", "prompt", max_new_tokens=8)

    def test_question_that_only_the_router_ties_to_the_last_one(self):
        """Its words name no document, and nothing in them points back."""
        for question, noted in (("Who paid for the study?", True),
                                ("Wer hat die Studie bezahlt?", False)):
            before = self.follow_up("", question, use_router=False)[0]
            for reply, files in (("yes", {self.b}), ("no", None)):
                with self.subTest(question=question, reply=reply):
                    turn, prompts = self.follow_up(
                        reply, question, dropped=(1,))
                    self.assertEqual(len(prompts), 1)
                    self.assertIn(self.texts[self.b], prompts[0])
                    if files:
                        self.assertEqual(
                            {item.path for item in turn.evidence}, files)
                    else:
                        self.assertEqual(turn.evidence, before.evidence)
                    self.assertEqual(turn.answer, "model answer" + (
                        f"\n\n{self.NOTE}" if reply == "no" and noted
                        else ""))
                    # The last turn is used for nothing else.
                    for key in ("history_turn_ids", "related_turn_ids",
                                "standalone", "retrieval_query"):
                        self.assertEqual(turn.parameters.get(key),
                                         before.parameters.get(key))
                    self.assertEqual(
                        turn.parameters["source_resolution"]["status"],
                        "project")

    def test_message_that_asks_nothing_is_not_asked_about(self):
        """What it agrees to can stand in every file."""
        for question, number in (
            ("Yes, please.", 0), ("Go on.", 0),
            # These have no rare word, or no question mark.
            ("Who did the work?", 1), ("Why?", 1),
            ("Explain the limitations.", 1),
        ):
            for options in ({"related": (1,)}, {"dropped": (1,)}):
                with self.subTest(question=question, options=options):
                    _, prompts = self.follow_up("no", question, **options)
                    self.assertEqual(len(prompts), number)

    def test_turn_that_does_not_count_is_not_tried(self):
        """Its answer was disliked or replaced."""
        for dropped in ((1,), (7,), ()):
            with self.subTest(dropped=dropped), patch.object(
                    self.session, "_excluded_history_turns",
                    return_value=frozenset((1,))):
                turn, prompts = self.follow_up(
                    "no", "Who paid for the study?", dropped=dropped)
                self.assertEqual(prompts, [])
                self.assertEqual(turn.answer, "model answer")

    def test_tool_gets_the_turns_of_the_router(self):
        """Apart from those to which the words of the question point back."""
        self.session.turns = [self.search_that_found(self.b)] * 3
        decision = RouteDecision(
            "test_intent", False, related_turn_ids=(2,), refers_back=True,
            dropped_turns=((1, "small talk"), (3, _NO_SIGN)))
        with patch.object(rag, "run_tool", return_value=ToolResult(
                "ok", (), {})) as runner:
            self.session._run_tool(
                ToolUse("project_inventory", None), "Who paid?", decision,
                trace_turn_id=None, report_phase=Mock())
        request = runner.call_args.args[1]
        self.assertEqual([turn.number for turn in request.related], [3, 2])
        self.assertEqual(
            [(turn.number, turn.linked) for turn in request.earlier],
            [(3, False), (2, True)])

    def test_tool_that_has_asked_gets_the_note(self):
        """Only below an answer that a model has written."""
        intent = replace(_intent("none"), tool=ToolUse("find_fact", None))
        record = DocumentResolution("preferred", (self.b,), alone=(
            DocumentResolution("restricted", (self.b,),
                               "the file discussed in turn 1")))
        other, own = (_chunk_evidence(item, 1)
                      for item in self.session.chunks[:2])
        for enough, evidence, streamed, more, noted in (
            (False, other, True, {}, True), (True, other, True, {}, False),
            (None, other, True, {}, False),
            # The document has the answer after all.
            (False, own, True, {}, False),
            # It was cancelled, or could not be completed.
            (False, other, False, {}, False),
            (False, other, True, {"status": "partial"}, False),
        ):
            with self.subTest(enough=enough, path=evidence["path"],
                              streamed=streamed, more=more):
                result = ToolResult("Ten mice [source 1].", (evidence,), {
                    "source_resolution": replace(
                        record, enough=enough).record(), **more}, streamed)
                with patch.object(self.session, "_run_tool",
                                  return_value=result):
                    turn, prompts = self.follow_up("no", intent=intent)
                self.assertEqual(prompts, [])
                self.assertEqual(turn.answer, "Ten mice [1]." + (
                    f"\n\n{self.NOTE}" if noted else ""))

    def test_follow_up_begins_with_the_document_that_was_cited(self):
        """The answer before had passages of all files, and cites one."""
        self.session.turns = [replace(
            self.search_that_found(*self.texts),
            answer="Two were made [2].")]
        turn = self.ask("What are its limits?")
        self.assertEqual(
            turn.parameters["source_resolution"]["paths"], ["unrelated.md"])
        self.assertEqual(turn.evidence[0].path, self.b)

    def test_they_are_the_documents_that_were_cited(self):
        """Begin with both, and search the other files too."""
        self.session.turns = [replace(
            self.search_that_found(*self.texts),
            answer="One was made [2], and one was not [1].")]
        turn = self.ask("Do they agree?")
        record = turn.parameters["source_resolution"]
        self.assertEqual((record["status"], record["paths"], record["reason"]),
                         ("preferred", ["manuscript.md", "unrelated.md"],
                          "the files discussed in turn 1"))
        self.assertEqual({item.path for item in turn.evidence[:2]},
                         {self.a, self.b})

    def test_small_talk_changes_no_follow_up(self):
        small_talk = _intent("none", policy="none")
        for before, question, status, paths in (
            ((self.b,), "What are its limits?", "preferred", ["unrelated.md"]),
            # As the first question of a chat.
            (None, "What are its limits?", "unresolved", []),
            (None, "What does the study report?", "project", []),
        ):
            with self.subTest(before=before, question=question):
                self.session.turns = [] if before is None else [
                    self.search_that_found(*before)]
                self.ask("Thank you!", intent=small_talk)
                record = self.ask(question).parameters["source_resolution"]
                self.assertEqual((record["status"], record["paths"]),
                                 (status, paths))

    def keep_one_document(self):
        """Remove all files but the manuscript, its supplement and list."""
        for path in (self.b, self.empty):
            (self.project.source / path).unlink()
            del self.texts[path]
        self.edit()
        self.refresh_state()
        kept = [place for place, item in enumerate(self.session.chunks)
                if item.path in self.texts]
        semantic = self.session.indexes.semantic
        self.session.chunks = [self.session.chunks[place] for place in kept]
        self.session.indexes.semantic = rag.SemanticIndex(
            tuple(self.session.chunks),
            tuple(semantic.embeddings[place] for place in kept))
        self.session.indexes.lexical = build_lexical_index(
            self.session.chunks)

    def test_first_question_is_about_the_only_document(self):
        question = "What are its limits?"
        turn = self.ask(question)
        self.assertEqual(
            turn.parameters["source_resolution"]["status"], "unresolved")
        self.session.turns = []
        self.keep_one_document()
        turn = self.ask(question)
        record = turn.parameters["source_resolution"]
        self.assertEqual((record["status"], record["paths"]),
                         ("restricted", ["manuscript.md"]))
        self.assertEqual({item.path for item in turn.evidence}, {self.a})
        self.assertEqual(turn.answer, "model answer")

    def test_tools_know_the_only_document(self):
        from kilin._tool_sources import ToolSourceHost
        from kilin.tools._shared.choose_document import choose_document
        from kilin.tools._shared.group_reading import choose_group
        from kilin.tools._shared.search_sources import (
            resolve_tool_documents,
        )

        request = ToolRequest("Summarize it.", "Summarize it.")
        texts = {"question": "Which?", "example": "read a.md"}

        def chosen():
            """Return what each way of choosing a document chooses."""
            host = ToolSourceHost(self.session, None)
            context = self.reading_context()
            context.source_discovery = host.discover
            document = choose_document(request, context, **texts)
            group = choose_group(request, context, SourcePolicy(), **texts)
            search = resolve_tool_documents(
                request, context, SourcePolicy(purpose="lookup"))
            context.ask_router.assert_not_called()
            return (document, getattr(group, "anchor", group), search.paths,
                    search.message())

        refused = ("No unambiguous earlier document was found. Please name "
                   "the document(s) to use.")
        self.assertEqual(chosen(), (refused, refused, (), refused))
        self.keep_one_document()
        document, group, search, _ = chosen()
        self.assertEqual(
            document, (self.a, "the only document of the project"))
        self.assertEqual((group, search), (self.a, (self.a,)))

    def test_revision_uses_history_without_new_documentary_evidence(self):
        session = self.session
        prior = self.earlier_turn()
        session.turns = [prior]
        intent = _intent()
        config = _type_config(intent)
        config.retrieval_instruction = "Retrieve evidence"
        with (
            patch.object(session, "_behavior_config", return_value=config),
            patch.object(session, "_route", return_value=RouteDecision(
                intent.intent_id, True,
            )),
            patch.object(session, "_save_conversation", side_effect=lambda
                         pending_turn, **options: session.turns.append(
                             pending_turn)),
            patch.object(session, "sync_conversation_memory") as memory,
        ):
            session.ask("Make it shorter.", use_router=False)
        turn = session.turns[-1]
        self.assertEqual(turn.evidence, ())
        self.assertEqual(turn.parameters["source_resolution"]["status"],
                         "output_only")
        self.assertIn(1, turn.parameters["history_turn_ids"])
        memory.assert_not_called()
        session.embedding_session.embed_query.assert_not_called()
        session.chat_session.reply.assert_called_once()

    def test_discovery_does_not_bind_excluded_passage_services(self):
        """Real tool host must not bind chunks for a negative decision."""
        from kilin._tool_sources import ToolSourceHost
        from kilin.tools.find_fact import tool as fact
        from kilin.tools.find_passages import tool as passages
        from kilin.tools.scan_and_list import tool as scan
        from kilin.tools.batch_review import tool as review
        from kilin.tools.paper_overview import tool as overview
        from kilin.tools.reference_check import tool as references
        from kilin.tools.writing_check import tool as writing

        cases = (
            (fact, "Find a fact in missing.pdf"),
            (passages, "Find sentences about memory in missing.pdf"),
            (scan, 'List mentions of "memory" in missing.pdf'),
            (review, "Read missing.pdf"),
            (overview, "Summarize missing.pdf"),
            (references, "Check the references of missing.pdf"),
            (writing, "Check the grammar of missing.pdf"),
        )
        for tool, question in cases:
            with self.subTest(tool=tool.__name__):
                host = ToolSourceHost(self.session, None)
                context = self.reading_context()
                context.source_discovery = host.discover
                context.record_source_resolution = host.record_resolution
                context.source_view = Mock(side_effect=host.bind)
                with patch.object(host, "_bind_view") as bind:
                    result = tool.run(tool.parse_settings({}, "test"),
                                      ToolRequest(question, question),
                                      context)
                self.assertEqual(result.evidence, ())
                self.assertEqual(host.resolution["status"], "unresolved")
                context.source_view.assert_not_called()
                bind.assert_not_called()
                context.ask_model.assert_not_called()
                context.ask_router.assert_not_called()
                context.write.assert_not_called()
        self.session.embedding_session.embed_query.assert_not_called()

    def test_removed_known_target_never_becomes_project_search(self):
        (self.project.source / self.a).unlink()
        self.session.chunks = self.session.chunks[1:]
        self.session._current_index_source_state["files"].pop(
            self.a.as_posix()
        )
        with self.assertRaisesRegex(SourceViewConflict, "no longer selected"):
            self.session._ordinary_source_view(
                ToolRequest("Read manuscript.md", "memory"), _intent(),
            )
        with self.assertRaisesRegex(SourceViewConflict, "no longer selected"):
            self.session._ordinary_source_view(
                ToolRequest("What are its limitations?", "memory", earlier=(
                    EarlierTurn(1, "Read manuscript.md", (self.a,)),
                )), _intent(),
            )

    def earlier_turn(self):
        evidence = tuple(
            rag.Evidence(**_chunk_evidence(item, number))
            for number, item in enumerate(self.session.chunks, 1)
        )
        return _turn(evidence=evidence, parameters={
            "evidence_source_sha256": {
                path: item["sha256"] for path, item in
                self.session._current_index_source_state["files"].items()
            },
        })

    def test_current_reuse_checks_view_digest_and_original_chunk(self):
        prior = self.earlier_turn()
        view = self.view(self.a)
        result, = self.session._current_evidence_turns((prior,), view)
        self.assertEqual({item.path for item in result.evidence},
                         {self.a, self.si})
        self.assertEqual(len(prior.evidence), 4)
        (self.project.source / self.si).write_text("changed contents")
        result, = self.session._current_evidence_turns((prior,), view)
        self.assertEqual(tuple(item.path for item in result.evidence),
                         (self.a,))
        unknown, = self.session._current_evidence_turns(
            (replace(prior, parameters={}),), view,
        )
        self.assertEqual(unknown.evidence, ())
        bad = replace(prior, evidence=(replace(prior.evidence[0],
                                               text="incorrect"),))
        result, = self.session._current_evidence_turns((bad,), view)
        self.assertEqual(result.evidence, ())

    def test_current_reuse_rejects_a_source_turned_link(self):
        # Same bytes, so the same digest, but read through a link outside.
        prior = self.earlier_turn()
        view = self.view(self.a)
        source = self.project.source / self.si
        outside = self.project.root.parent / "supplement copy.md"
        outside.write_bytes(source.read_bytes())
        source.unlink()
        try:
            source.symlink_to(outside)
        except (OSError, NotImplementedError) as error:
            self.skipTest(f"cannot create links: {error}")
        result, = self.session._current_evidence_turns((prior,), view)
        self.assertEqual(tuple(item.path for item in result.evidence),
                         (self.a,))

    def test_current_reuse_requires_complete_recorded_identity(self):
        # A heading is part of the original evidence identity; absence is
        # valid only if the corresponding indexed field is also absent.
        self.session.chunks[0] = replace(self.session.chunks[0],
                                         section="Methods")
        prior = self.earlier_turn()
        original = prior.evidence[0]
        view = self.view(self.a)
        for fields in ({"kind": None}, {"section": None},
                       {"section": "Results"}, {"kind": "text_file"}):
            with self.subTest(fields=fields):
                incomplete = replace(original, **fields)
                turn = replace(prior, evidence=(incomplete,))
                result, = self.session._current_evidence_turns((turn,), view)
                self.assertEqual(result.evidence, ())
                self.assertEqual(turn.evidence, (incomplete,))
        turn = replace(prior, evidence=(original, prior.evidence[2]))
        result, = self.session._current_evidence_turns((turn,), view)
        self.assertEqual(result.evidence, turn.evidence)
        self.assertIsNone(result.evidence[1].section)

    def test_current_reuse_rejects_duplicate_exact_identity(self):
        prior = self.earlier_turn()
        view = self.view(self.a)
        duplicate = replace(self.session.chunks[0], identifier="duplicate")
        self.session.chunks.append(duplicate)
        result, = self.session._current_evidence_turns((prior,), view)
        self.assertEqual(result.evidence, (prior.evidence[2],))
        self.assertEqual(len(prior.evidence), 4)

    def test_answer_search_reuse_and_related_turns_use_same_view(self):
        session = self.session
        prior = self.earlier_turn()
        session.turns = [prior]
        intent = replace(_intent(related=True),
                         related_evidence=("supplement_to",))
        config = _type_config(intent)
        config.retrieval_instruction = "Retrieve evidence"
        decision = RouteDecision(intent.intent_id, False,
                                 related_turn_ids=(1,))
        with (
            patch.object(session, "_behavior_config",
                         return_value=config),
            patch.object(session, "_route", return_value=decision),
            patch.object(session, "_save_conversation", side_effect=lambda
                         pending_turn, **options: session.turns.append(
                             pending_turn)),
        ):
            session.ask("Explain manuscript.md", use_router=False)
            self.assertEqual(
                {item.path for item in session.turns[-1].evidence},
                {self.a, self.si},
            )
            self.assertEqual(set(session.turns[-1].parameters[
                "evidence_source_sha256"]), {"manuscript.md", "supplement.md"})
            self.assertEqual(len(prior.evidence), 4)
            session.embedding_session.embed_query.reset_mock()
            session.ask("Explain manuscript.md", reuse_evidence=True,
                        use_router=False)
            self.assertEqual(
                {item.path for item in session.turns[-1].evidence},
                {self.a, self.si},
            )
            session.embedding_session.embed_query.assert_not_called()

    def test_grouped_shared_members_use_one_physical_budget(self):
        self.edit(
            kilin.RelationEdit(str(self.si), str(self.b), "supplement_to"),
            kilin.RelationEdit(str(self.bib), str(self.b), "bibliography_for"),
        )
        view = self.view(self.a, self.b,
                         policy=replace(self.policy, grouped=True))
        limits = EvidenceLimits(2, 2, 3, 2000, "exhaustive")
        result = self.session._retrieve_for_tool(RetrievalRequest(
            "memory", limits, view=view,
        ))
        self.assertEqual(set(result.sources), {self.a, self.b, self.si})
        self.assertEqual(len(result.passages), 3)
        self.assertEqual(sum(item.path == self.si for item in result.passages),
                         1)
        for row in result.groups:
            self.assertTrue(row.anchor_represented)
            self.assertEqual(set(row.represented), {row.group.anchor, self.si})
            self.assertIn(self.bib, row.group.lookup)
            self.assertNotIn(self.bib, row.represented)
        self.assertEqual(result.coverage["requested_groups"], 2)
        self.assertEqual(result.coverage["selected_groups"], 2)
        self.assertEqual(result.coverage["represented_groups"], 2)
        self.assertEqual(result.coverage["represented_anchors"], 2)
        self.assertEqual(result.coverage["requested_sources"], 3)
        self.assertEqual(result.coverage["represented_sources"], 3)
        self.assertTrue(result.coverage["complete"])
        self.assertEqual(
            result.coverage["source_operation"]["manifest_sha256"],
            view.operation.manifest_sha256,
        )
        self.assertEqual(
            result.coverage, json.loads(json.dumps(result.coverage)),
        )
        self.session.embedding_session.embed_query.assert_called_once()

    def test_grouped_limit_does_not_count_unselected_parent(self):
        self.edit(kilin.RelationEdit(str(self.si), str(self.b),
                                    "supplement_to"))
        view = self.view(self.a, self.b,
                         policy=replace(self.policy, grouped=True))
        result = self.session._retrieve_for_tool(RetrievalRequest(
            "memory", EvidenceLimits(1, 2, 3, 2000, "exhaustive"), view=view,
        ))
        row, = result.groups
        other, = {self.a, self.b} - {row.group.anchor}
        self.assertEqual(set(result.sources), {row.group.anchor, self.si})
        self.assertEqual(result.coverage["selected_groups"], 1)
        self.assertEqual(result.coverage["represented_anchors"], 1)
        self.assertEqual(result.coverage["unselected_groups"], [str(other)])
        self.assertEqual(result.coverage["missing_groups"], [str(other)])
        self.assertIn("sources", result.coverage["limits_hit"])
        detail, = result.coverage["unselected_group_details"]
        self.assertIn(str(self.si), detail["represented_members"])
        self.assertFalse(detail["anchor_represented"])
        self.assertFalse(result.coverage["complete"])

    def test_grouped_unchunked_anchor_is_not_read_by_supplement_match(self):
        self.edit(kilin.RelationEdit(str(self.si), str(self.empty),
                                    "supplement_to"))
        view = self.view(self.empty, policy=replace(self.policy, grouped=True))
        result = self.retrieve(view, count=1)
        self.assertEqual(result.sources, (self.si,))
        row, = result.groups
        self.assertEqual(row.group.anchor, self.empty)
        self.assertEqual(row.represented, (self.si,))
        self.assertFalse(row.anchor_represented)
        self.assertEqual(result.coverage["represented_groups"], 1)
        self.assertEqual(result.coverage["represented_anchors"], 0)
        self.assertEqual(result.coverage["missing_anchors"], [str(self.empty)])
        self.assertFalse(result.coverage["complete"])
        self.assertIn(str(self.empty), result.coverage["unindexed_sources"])
        self.session.embedding_session.embed_query.assert_called_once()

    def test_grouped_shared_passage_represents_two_unindexed_groups(self):
        self.edit(kilin.RelationEdit(str(self.si), str(self.empty),
                                    "supplement_to"))
        session = self.session
        session.chunks = session.chunks[1:]
        session.indexes.semantic = replace(
            session.indexes.semantic, chunks=tuple(session.chunks),
            embeddings=session.indexes.semantic.embeddings[1:],
        )
        session.indexes.lexical = build_lexical_index(session.chunks)
        view = self.view(self.a, self.empty,
                         policy=replace(self.policy, grouped=True))
        result = session._retrieve_for_tool(RetrievalRequest(
            "memory", EvidenceLimits(2, 1, 1, 2000, "exhaustive"),
            view=view,
        ))
        self.assertEqual(result.sources, (self.si,))
        self.assertEqual(len(result.passages), 1)
        self.assertEqual(result.coverage["selected_groups"], 2)
        self.assertEqual(result.coverage["represented_groups"], 2)
        self.assertEqual(result.coverage["represented_anchors"], 0)
        for row in result.groups:
            self.assertEqual(row.represented, (self.si,))
        session.embedding_session.embed_query.assert_called_once()

    def test_grouped_document_read_rejects_unsupported_mode(self):
        view = self.view(self.a, policy=replace(self.policy, grouped=True))
        with self.assertRaisesRegex(ValueError, "source-first"):
            self.session._read_document("memory", 2000, view=view)
        self.session.embedding_session.embed_query.assert_not_called()

    def test_grouped_empty_or_unindexed_scope_never_embeds(self):
        policy = replace(self.policy, grouped=True)
        for paths in ((), (self.empty,)):
            with self.subTest(paths=paths):
                result = self.retrieve(self.view(*paths, policy=policy))
                self.assertEqual(result.passages, ())
                self.assertEqual(result.sources, ())
                self.assertEqual(
                    result.coverage["requested_groups"], len(paths),
                )
                self.assertEqual(result.coverage["represented_anchors"], 0)
                if paths:
                    self.assertEqual(result.groups[0].group.anchor, self.empty)
                    self.assertFalse(result.groups[0].anchor_represented)
        self.session.embedding_session.embed_query.assert_not_called()

    def test_grouped_budget_tries_lower_ranked_fitting_anchor(self):
        session = self.session
        huge = replace(session.chunks[0], text="memory " * 1000)
        small = replace(session.chunks[0], identifier="a-small", text="data",
                        start_line=2, end_line=2)
        si = replace(session.chunks[2], text="memory " * 1000)
        session.chunks = [huge, small, si, session.chunks[3]]
        session.indexes.semantic = rag.SemanticIndex(tuple(session.chunks), (
            (0.9, 0.1), (0.1, 0.9), (1.0, 0.0), (1.0, 0.0),
        ))
        session.indexes.lexical = build_lexical_index(session.chunks)
        view = self.view(self.a, policy=replace(self.policy, grouped=True))
        limits = EvidenceLimits(1, 1, 1, 60, "exhaustive")
        result = session._retrieve_for_tool(RetrievalRequest(
            "memory", limits, view=view,
        ))
        self.assertEqual(result.passages, (small,))
        self.assertTrue(result.groups[0].anchor_represented)
        self.assertIn("tokens", result.coverage["limits_hit"])
        self.assertLessEqual(result.coverage["estimated_evidence_tokens"], 60)
        session.embedding_session.embed_query.assert_called_once()

    def ask_grouped(self, question, **limits):
        """Answer from one group of documents, after an earlier answer.

        Other limits can allow more groups. Return the turn and the function
        that writes the prompt.
        """
        session = self.session
        session.turns = [self.earlier_turn()]
        intent = replace(_intent(related=True), **{
            "retrieval_strategy": "source_first", "grouped": True,
            "max_sources": 1, "passages_per_source": 2, "max_passages": 3,
            "evidence_tokens": 2000, "related_evidence": ("supplement_to",),
            "related_lookup": ("bibliography_for",), **limits,
        })
        config = _type_config(intent)
        config.retrieval_instruction = "Retrieve evidence"
        config.conditional_prompts = (
            ("evidence_available", "Cite the selected sources."),
            ("multiple_sources", "Compare physical sources."),
            ("incomplete_coverage", "Coverage marker."),
        )
        decision = RouteDecision(
            intent.intent_id, False, related_turn_ids=(1,),
        )
        with (
            patch.object(session, "_behavior_config", return_value=config),
            patch.object(session, "_route", return_value=decision),
            patch.object(session, "_save_conversation", side_effect=lambda
                         pending_turn, **options: session.turns.append(
                             pending_turn)),
            patch.object(rag, "_answer_prompt",
                         wraps=rag._answer_prompt) as prompt,
        ):
            session.ask(question, use_router=False)
        return session.turns[-1], prompt

    def test_grouped_answer_from_all_documents_counts_the_groups(self):
        turn, _ = self.ask_grouped("Compare all papers.")
        coverage = turn.parameters["coverage"]
        self.assertEqual(coverage["mode"], "exhaustive")
        self.assertEqual(coverage["requested_groups"], 3)
        self.assertEqual(coverage["selected_groups"], 1)
        self.assertFalse(coverage["complete"])
        self.assertTrue(turn.answer.endswith(
            "Not all documents were read: this answer uses 1 of 3. A passage "
            "from a supplement does not mean that its paper was read. Some "
            "linked files were left out or could not be read."), turn.answer)

    def test_answer_tells_whether_documents_or_linked_files_are_missing(self):
        documents, linked = "Not all documents were read", "Some linked files"
        for question, missing in (
            # All papers are read, but not the supplement.
            ("Compare manuscript.md with unrelated.md.", (linked,)),
            # A paper without readable text has no linked files.
            ("Compare unrelated.md with empty.md.", (documents,)),
        ):
            with self.subTest(question=question):
                turn, _ = self.ask_grouped(
                    question, coverage="exhaustive", max_sources=2,
                    passages_per_source=1, max_passages=2)
                self.assertEqual(tuple(
                    text for text in (documents, linked)
                    if text in turn.answer), missing)

    def test_answer_about_a_document_without_text_says_so(self):
        for grouped in (True, False):
            with self.subTest(grouped=grouped):
                turn, prompt = self.ask_grouped(
                    "What does empty.md report?", grouped=grouped)
                self.assertEqual(
                    turn.answer,
                    "No usable text was found in the requested documents, so "
                    "this question cannot be answered from them. For "
                    "example, a file is a scan without text. Please choose "
                    "other documents.",
                )
                self.assertEqual(turn.evidence, ())
                self.assertEqual(
                    turn.parameters["source_resolution"]["reason"],
                    "No current searchable evidence.",
                )
                prompt.assert_not_called()

    def test_grouped_answer_limits_related_turns_and_counts_anchors(self):
        session = self.session
        turn, prompt = self.ask_grouped(
            "Compare two papers: manuscript.md and unrelated.md")
        coverage = turn.parameters["coverage"]
        self.assertTrue(coverage["grouped"])
        self.assertEqual(coverage["requested_groups"], 2)
        self.assertEqual(coverage["selected_groups"], 1)
        self.assertFalse(coverage["specified_count_met"])
        selected, = prompt.call_args.kwargs["groups"]
        self.assertTrue({item.path for item in turn.evidence}
                        <= set(selected.group.evidence))
        rendered = rag._answer_prompt(*prompt.call_args.args,
                                      **prompt.call_args.kwargs)
        self.assertIn("LOGICAL DOCUMENT GROUPS", rendered)
        self.assertIn("do not count a supplement as another paper", rendered)
        self.assertIn("this answer uses 1 of 2.", turn.answer)
        self.assertLessEqual(evidence_tokens(turn.evidence), 2000)
        messages = session.chat_session.restore_history.call_args.args[0]
        system = messages[0]["content"]
        self.assertIn("Cite the selected sources.", system)
        self.assertEqual("Compare physical sources." in system,
                         len({item.path for item in turn.evidence}) > 1)
        self.assertIn("Coverage marker.", system)
        session.embedding_session.embed_query.assert_called_once()

    def test_grouped_intent_explicit_lookup_remains_physical(self):
        intent = replace(_intent(), retrieval_strategy="source_first",
                         grouped=True,
                         related_evidence=("supplement_to",),
                         related_lookup=("bibliography_for",))
        view = self.session._ordinary_source_view(
            ToolRequest("Inspect refs.bib", "Inspect refs.bib"), intent,
            route_scope=True,
        )
        self.assertEqual(view.operation.policy.purpose, "lookup")
        self.assertFalse(view.operation.policy.grouped)
        self.assertEqual(self.retrieve(view).sources, (self.bib,))

    def test_grouped_graph_expansion_cannot_cross_unselected_groups(self):
        session = self.session
        names = ("main.target", "other.distractor", "extra.measure")
        chunks = [replace(item, kind="python_function", symbol=name)
                  for item, name in zip(session.chunks[:3], names)]
        chunks.append(session.chunks[3])
        session.chunks = chunks
        session.indexes.semantic = replace(session.indexes.semantic,
                                           chunks=tuple(chunks))
        session.indexes.lexical = build_lexical_index(chunks)
        session.indexes.code_graph = CodeGraph(tuple(
            CodeEntity(name, "python_function", item.path)
            for name, item in zip(names, chunks[:3])
        ), (CodeRelation(names[0], "calls", names[1]),
            CodeRelation(names[1], "calls", names[2])))
        view = self.view(self.a, self.b,
                         policy=replace(self.policy, grouped=True))
        with patch.object(rag, "expand_retrieval_context",
                          wraps=rag.expand_retrieval_context) as expand:
            result = session._retrieve_for_tool(RetrievalRequest(
                "Explain target()", EvidenceLimits(1, 2, 3, 2000), view=view,
            ))
        group, = result.groups
        graph = expand.call_args.args[2]
        self.assertTrue({entity.path for entity in graph.entities}
                        <= set(group.group.evidence))
        self.assertEqual(graph.relations, ())
        session.embedding_session.embed_query.assert_called_once()


if __name__ == "__main__":
    unittest.main()
