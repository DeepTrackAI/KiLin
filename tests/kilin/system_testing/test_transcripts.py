"""Test the side-by-side transcripts of recorded experiments."""

# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0103:invalid-name
# pylint: disable=protected-access

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
import re
from shutil import copytree
import unittest
from unittest.mock import patch

from kilin.conversations import ConversationStore
from kilin.regeneration import REPLACES_FIELD
from kilin.system_testing import transcripts
from kilin.system_testing.transcript_comments import (
    review_targets, save_review, update_comments,
)
from kilin.system_testing.transcripts import (
    export_transcripts, generated_marker, load_chats, main, ordered_turns,
    render_transcript,
)
from tests.kilin.system_testing._transcript_support import (
    STEM, TranscriptRepository, evidence, save, turn,
)


class TestReferenceOnly(TranscriptRepository):
    """Without a replay, a page shows the reference alone."""

    def test_chats_branches_and_deleted_chats(self):
        text = render_transcript(self.original, self.recipe)
        self.assertTrue(text.startswith(generated_marker() + "\n"))
        for part in (
            "Project type: literature · Backend: mlx",
            f"Workspaces: [reference](../workspaces/{STEM}_original/)\n",
            "4 turns · No replay yet",
            "## Chat 1: Main chat\n", "## Chat 2: Branch\n",
            "*Branch of “Main chat”.*",
            "*Continues from Turn 1 · Q01, shown above.*", "(deleted)",
            # Literal recipe questions have a label, others do not.
            "### Turn 1 · Q01\n", "### Turn 2\n", "### Turn 3 · Q03\n",
            "| [Turn 1 · Q01](#turn-1--q01) | reference only "
            "| Which method is used? |",
            "Reference · Intent: `question_answering` · Model: test "
            "(T=0.0) · Finish: stop · Cited sources: [1] `paper.pdf`, "
            "lines 3–9; *+1 not cited*",
            "| **Answer** | Method A [1]. | *No replay* |",
        ):
            self.assertIn(part, text)
        # A turn that a branch shares with its parent is shown once.
        self.assertEqual(text.count("> Which method is used?"), 1)

    def test_links_between_the_list_and_the_turns(self):
        text = render_transcript(self.original, self.recipe)
        top, *sections = text.split("\n### ")
        self.assertIn("\n## Turns\n\n| Turn | Status | Question |\n", top)
        # Each entry leads to the heading of its turn, which is there once.
        links = re.findall(r"^\| \[(.+?)\]\(#(.+?)\) \|", top, re.M)
        self.assertEqual(links, [
            ("Turn 1 · Q01", "turn-1--q01"), ("Turn 2", "turn-2"),
            ("Turn 3 · Q03", "turn-3--q03"), ("Turn 4", "turn-4")])
        self.assertEqual(sorted(name for name, _ in links),
                         sorted(part.split("\n")[0] for part in sections))
        # Below its details, each turn leads back.
        for part in sections:
            self.assertEqual(part.count("](#turns)"), 1)
            self.assertIn("\n\n[↑ Back to the list of turns](#turns)\n",
                          part.split("</details>")[-1])

    def test_nothing_that_changes_between_runs(self):
        text = render_transcript(self.original, self.recipe)
        for volatile in ("2026-12-01", "conversation_", str(self.root)):
            self.assertNotIn(volatile, text)

    def test_workspace_without_chats(self):
        original = self.workspaces / "910_empty_original"
        original.mkdir()
        text = render_transcript(original)
        self.assertIn("*No saved conversations.*", text)
        self.assertNotIn("## Turns", text)
        self.assertIn("0 turns · No replay yet", text)

    def test_chat_without_turns(self):
        chats = load_chats(self.original)
        empty = replace(chats[0], turns=(), conversation_id="none",
                        parent_conversation_id="gone")
        with patch.object(transcripts, "load_chats", return_value=[empty]):
            text = render_transcript(self.original)
        self.assertIn("*No turns.*", text)
        self.assertIn("*Branch of “an earlier chat”.*", text)

    def test_invalid_conversation_names_the_file(self):
        traces = self.root / "930_bad_original" / "logs" / "traces"
        traces.mkdir(parents=True)
        (traces / "conversation_bad.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "conversation_bad.json"):
            load_chats(self.root / "930_bad_original")

    def test_labels_of_a_suites_own_helpers(self):
        self.write_recipe(
            'ask_report(r, "Q01", "Which method is used?", "x.md")\n',
            'other(r, "Q02", "And the alternative?")\n',
            'ask_report(r, "Q03")\n',
            'r.ask("Label", "Discarded?")\n',
            'build()("Q04", "Discarded?")\n',
        )
        # KíLín's own helper is known. A suite can name others.
        text = render_transcript(self.original, self.recipe)
        self.assertIn("### Turn 1 · Q01\n", text)
        self.assertNotIn("Q02", text)
        self.assertNotIn("Q04", text)
        text = render_transcript(self.original, self.recipe,
                                 question_helpers={"other": 1})
        self.assertIn("### Turn 1 · Q01\n", text)
        self.assertIn(" · Q02\n", text)

    def test_repeated_questions_and_unreadable_cells(self):
        self.recipe.write_text(json.dumps({"cells": [
            {"cell_type": "code", "source": ["%magic is no Python\n"]},
            {"cell_type": "code", "source": ['r.ask("Q07", "Again?")\n',
                                             'r.ask("Q08", "Again?")\n']},
        ]}), encoding="utf-8")
        self.assertEqual(transcripts._recipe_labels(self.recipe, {}),
                         {"Again?": ["Q07", "Q08"]})
        turns = [{"conversation_turn_uuid": n, "question": "Again?",
                  "parameters": {}} for n in range(3)]
        labels = {"Again?": ["Q07", "Q08"]}
        title = transcripts._titles(turns, labels)
        self.assertEqual([title(n) for n in range(3)],
                         ["Turn 1 · Q07", "Turn 2 · Q08", "Turn 3"])
        # A regenerated answer does not take the label of a later question.
        turns[1]["parameters"][REPLACES_FIELD] = 0
        title = transcripts._titles(turns, labels)
        self.assertEqual([title(n) for n in range(3)],
                         ["Turn 1 · Q07", "Turn 2", "Turn 3 · Q08"])

    def test_regenerated_answers_name_each_other(self):
        store = ConversationStore(self.original)
        first = turn(10, "Once more?", "One.")
        second = turn(11, "Once more?", "Two.", **{
            REPLACES_FIELD: first.conversation_turn_uuid})
        third = turn(12, "Once more?", "Three.", **{
            REPLACES_FIELD: second.conversation_turn_uuid})
        main = store.create()
        save(store, main, [first, second])
        # The third answer exists in the branch only.
        branch = store.create(branch_from=main.conversation_id)
        save(store, branch, [first, second, third])
        page = render_transcript(self.original)
        self.assertEqual([line.split(" | ")[1] for line in page.split("\n")
                          if line.startswith("| [Turn ")][-3:], [
            "reference only · replaced", "reference only", "reference only"])
        sections = page.split("\n### ")[-3:]
        self.assertEqual([section.split("\n")[4] for section in sections], [
            "*Replaced by Turn 6.*",
            "*Regenerated answer, replaces Turn 5.*",
            "*Regenerated answer, replaces Turn 6.*"])

    def test_missing_recipe_has_no_labels(self):
        self.recipe.unlink()
        self.assertIn("### Turn 1\n",
                      render_transcript(self.original, self.recipe))


class TestSideBySide(TranscriptRepository):
    """A page compares each reference turn with its replay."""

    def test_same_different_and_missing_turns(self):
        self.add_replay()
        (self.workspaces / f"{STEM}_comparison.md").write_text(
            "x", encoding="utf-8")
        text = render_transcript(self.original, self.recipe, self.replay)
        for part in (
            f"Workspaces: [reference](../workspaces/{STEM}_original/) · "
            f"[replay](../workspaces/{STEM}_replay/) · [comparison report]"
            f"(../workspaces/{STEM}_comparison.md)\n",
            "4 turns: 1 same, 1 different answers, 2 not matched",
            "| [Turn 1 · Q01](#turn-1--q01) | ✅ same "
            "| Which method is used? |",
            "| [Turn 2](#turn-2) | ⚠️ different · Tool |",
            "| [Turn 3 · Q03](#turn-3--q03) | ❌ not reached |",
            "## Chat 3: Conversation 3 (deleted)",
            # Equal facts are listed once, others get a row of their own.
            "Both · Intent: `question_answering` · Model: test (T=0.0) · "
            "Finish: stop · Cited sources: [1] `paper.pdf`, lines 3–9; "
            "*+1 not cited*",
            "| **Tool ≠** | `find_fact` | `show_source` |",
            "| Uncited <del>answer.</del> "
            "| Uncited <ins>answer, revised.</ins> |",
            "| **Answer** | ## Heading<br><br>Method B. | *Not reached* |",
        ):
            self.assertIn(part, text)

    def test_links_start_at_the_folder_of_the_page(self):
        text = render_transcript(self.original, output=self.root)
        self.assertIn(f"[reference](workspaces/{STEM}_original/)", text)
        text = render_transcript(self.original,
                                 output=self.root / "docs" / "pages")
        self.assertIn(f"[reference](../../workspaces/{STEM}_original/)",
                      text)

    def test_other_question_and_additional_turns(self):
        self.add_replay(turn(0, "Another question?", "Method A [1]."),
                        *(turn(n, f"More {n}?", "") for n in range(1, 5)))
        text = render_transcript(self.original, None, self.replay)
        self.assertIn("**❌ Different question", text)
        self.assertIn("| **Question ≠** | Which method is used? | "
                      "Another question? |", text)
        self.assertIn("## Only in the replay\n\n### Replay turn 5\n\n"
                      "> More 4?\n\n| | Replay |", text)
        self.assertIn(", 1 only in the replay", text)

    def test_thoughts_stand_apart_from_the_answer(self):
        thoughts = "<think>\nA or B? See [2].\n</think>\n\n"
        self.add_replay(
            replace(self.cited_turn(), answer=f"{thoughts}Method A [1]."),
            *(turn(n, f"More {n}?", f"{thoughts}Yes.") for n in range(1, 5)))
        text = render_transcript(self.original, None, self.replay)
        folded = ("<details><summary>Show</summary>A or B? See [2]."
                  "</details>")
        self.assertIn("**⚠️ Different answer**", text)
        self.assertIn(f"| **Thoughts ≠** | — | {folded} |\n"
                      "| **Answer** | Method A [1]. | Method A [1]. |", text)
        # The thoughts cite nothing.
        self.assertIn("Cited sources: [1] `paper.pdf`, lines 3–9; "
                      "*+1 not cited*", text)
        self.assertIn("> More 4?\n\n| | Replay |\n| --- | --- |\n"
                      f"| **Thoughts** | {folded} |\n"
                      "| **Answer** | Yes. |", text)
        self.assertNotIn("think&gt;", text)

    def test_unreadable_replay_is_reported(self):
        self.add_replay()
        path = next((self.replay / "logs" / "traces").glob("conv*.json"))
        path.write_text("{}", encoding="utf-8")
        text = render_transcript(self.original, None, self.replay)
        self.assertIn("The replay could not be read: ", text)
        self.assertIn("4 not matched", text)


class TestDetails(TranscriptRepository):
    """The details of a turn tell what can explain a difference."""

    def reports(self) -> None:
        """Write the reports of a run whose replay stopped at Q03."""

        done = {"status": "completed"}
        asks = [{"kind": "ask", **done}] * 4
        edits = [{"kind": "source_organization", **done}] * 3
        self.write_report(f"{STEM}_comparison.json", {
            "original": {
                "operations": [{"kind": "create_project", **done}, asks[0],
                               *edits, *asks[1:],
                               {"kind": "close_project", **done}],
                "environments": [{"packages": {"kilin": "0.1.0b2"}}]},
            "replayed": {"operations": [
                {"kind": "create_project", **done}, *asks[:2],
                {"kind": "ask", "status": "failed"}]},
            "alignment": {"turn_uuids": {}},
            "replay_execution": {"recorded": {"environment": {
                "kilin_version": "0.1.0b3",
                "git_revision": "1d0fa6b000379"}}},
        })
        (self.workspaces / f"{STEM}_analysis.md").write_text(
            "# Analysis\n\n- REVIEW: Q02: intended restriction not "
            "established.\n- REVIEW: whole run note.\n", encoding="utf-8")
        self.write_report("_batch_summary.json", [
            {"experiment": "other_original", "replay_error": "Other."},
            {"experiment": f"{STEM}_original",
             "replay_error": "Replay failed at original sequence 9."}])

    def test_context_memory_coverage_and_run(self):
        copied = self.cited_turn()
        self.add_replay(copied, turn(
            1, "Generated question 1", "Uncited answer.",
            [evidence(1, "notes.md", 1, 4)],
            tool={"name": "find_fact", "passages": 4, "seconds": 2.5,
                  "report": "/Users/me/report.md"},
            history_turn_ids=[1], evidence_from_turns=[1],
            memory_references=[{
                "label": "M1", "role": "assistant",
                "turn_uuid": copied.conversation_turn_uuid}],
            coverage={"complete": False, "represented_sources": 1,
                      "requested_sources": 2, "limits_hit": ["max_tokens"],
                      "missing_sources": ["paper.pdf"]},
            completion={"incomplete_items": [
                {"item": "notes.md, reading part 2",
                 "reason": "token_limit"}]},
            evidence_source_sha256={"notes.md": "ab" * 32},
            usage={"input_tokens": 120, "output_tokens": 30},
            invalid_citations=[7],
        ))
        self.reports()
        text = render_transcript(self.original, self.recipe, self.replay)
        for part in (
            "Runs: reference KíLín 0.1.0b2 · replay KíLín 0.1.0b3, commit "
            "1d0fa6b · Replay stopped at Q03: Replay failed at original "
            "sequence 9. (historical report)",
            "🔎 **Review:** whole run note.",
            "🔎 **Review:** intended restriction not established.",
            # The same answer can still come from another context.
            "| [Turn 2 · Q02](#turn-2--q02) | ✅ same · Before this turn, "
            "Earlier turns in context, Evidence from earlier turns, "
            "Memory, Coverage, Unfinished parts, Source versions, Tool "
            "results, Prompt size (tokens) (T: unavailable), Invalid "
            "citations · 🔎 review |",
            "*After the last question:* Reference: closed the project",
        ):
            self.assertIn(part, text)
        block = text.split("### Turn 2 · Q02\n")[1].split("### Turn 3")[0]
        self.assertIn("<details><summary>Details</summary>", block)
        for row in (
            "| **Before this turn ≠** | edited source organization ×3 | — |",
            "| **Earlier turns in context ≠** | — | Turn 1 |",
            "| **Evidence from earlier turns ≠** | — | reused from Turn 1 |",
            "| **Memory ≠** | — | M1: answer of Turn 1 |",
            "| **Coverage ≠** | — | incomplete · 1/2 sources · limits: "
            "max_tokens · missing: paper.pdf |",
            "| **Unfinished parts ≠** | — | notes.md, reading part 2 "
            "(token_limit) |",
            "| **Source versions ≠** | — | notes.md abababa |",
            "| **Tool results ≠** | — | passages 4 |",
            "| **Prompt size (tokens) ≠** | — | 120 |",
            "| **Answer size (tokens)** | — | 30 |",
            "| **Invalid citations ≠** | — | [7] |",
        ):
            self.assertIn(row, block)
        self.assertNotIn("seconds", text)
        self.assertNotIn("/Users/me", text)

    def test_routing_thinking_settings_and_prompts(self):
        chat = transcripts.Chat("Chat", "a", None, "", False, (
            {"conversation_turn_uuid": "1"}, {"conversation_turn_uuid": "2"}))
        index = transcripts._TurnIndex(
            chat.turns, {"1": 1, "2": 2}, {"1": ("1", "2"), "2": ("1", "2")})
        cells = transcripts._detail_cells({
            "conversation_turn_uuid": "2", "answer": "Yes [1].",
            "evidence": [evidence(1, "a|b.md", 2, 2),
                         evidence(2, "c.md", 1, 3)],
            "parameters": {
                "history_turn_ids": [], "related_turn_ids": [1, 9],
                "related_evidence_count": 1,
                "memory_references": [
                    {"label": "M1", "turn_uuid": "gone"}, "no record", {}],
                "intent_history_policy": "relevant",
                "intent_retrieval_mode": "search", "standalone": True,
                "historical_lookup": True, "retrieval_mode": "search",
                "coverage": {"complete": True},
                "tool": {"name": "x", "found": True, "id": "0" * 32,
                         "text": "x" * 61, "path": "C:\\a", "none": None},
                "thinking": True, "thinking_effective": False,
                "thinking_observed": True, "incomplete_thinking": True,
                "generation_applied": {"temperature": 0.5},
                "generation_repetition": {"detected": True},
                "system_prompt": "abc", "answer_guidance": "de",
            },
        }, index)
        self.assertEqual(
            {key: cells[key] for key in (
                "context", "reused", "memory", "routing", "retrieval",
                "coverage", "tool", "thinking", "settings", "prompts",
                "passages")},
            {"context": "none", "reused": "1 related passage from Turn 1",
             "memory": "M1",
             "routing": "history relevant · retrieval search · standalone "
                        "question · searched past chats",
             "retrieval": "search · 2 passages", "coverage": "complete",
             "tool": "found yes",
             "thinking": "requested on · used off · observed in output · "
                         "**cut off**",
             "settings": "temperature 0.5 · **repetition detected**",
             "prompts": "system prompt ba7816b (3 chars) · guidance "
                        "959a45d (2 chars)",
             "passages": "[1] `a\\|b.md`, line 2 · cited<br>"
                         "[2] `c.md`, lines 1–3"})

    def test_findings_of_the_last_run_replace_those_of_the_analysis(self):
        self.add_replay()
        self.reports()
        self.write_report("_batch_summary.json", [
            {"experiment": f"{STEM}_original", "replay_status": "completed",
             "issues": [{"severity": "info", "message": "minor"},
                        {"severity": "review", "message": "look"}]}])
        text = render_transcript(self.original, None, self.replay)
        self.assertIn("🔎 **Review:** look", text)
        self.assertNotIn("minor", text)
        self.assertNotIn("Replay failed at original sequence 9", text)
        self.assertNotIn("whole run note", text)

    def test_comparison_of_another_replay_is_not_used(self):
        self.add_replay()
        self.reports()
        path = self.workspaces / f"{STEM}_comparison.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        for side, folder in (("original", self.original),
                             ("replayed", self.replay)):
            data[side]["conversations"] = [{"turn_uuids": [
                t["conversation_turn_uuid"]
                for t in ordered_turns(load_chats(folder))]}]
        path.write_text(json.dumps(data), encoding="utf-8")
        text = render_transcript(self.original, None, self.replay)
        self.assertIn("whole run note", text)
        data["replayed"]["conversations"] = [{"turn_uuids": ["other"]}]
        path.write_text(json.dumps(data), encoding="utf-8")
        text = render_transcript(self.original, None, self.replay)
        self.assertIn("Replay historical inspection; saved comparison does "
                      "not match", text)
        self.assertNotIn("whole run note", text)
        self.assertNotIn("sequence 9", text)

    def test_unreadable_reports_are_skipped(self):
        self.add_replay()
        (self.workspaces / f"{STEM}_comparison.json").write_text(
            "{", encoding="utf-8")
        self.write_report("_batch_summary.json", {"not": "a list"})
        text = render_transcript(self.original, None, self.replay)
        self.assertNotIn("Runs: ", text)
        self.assertIn("1 same, 1 different", text)

    def test_stop_without_a_message_and_local_changes(self):
        self.add_replay()
        self.reports()
        self.write_report("_batch_summary.json", [])
        path = self.workspaces / f"{STEM}_comparison.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["replay_execution"]["recorded"]["environment"][
            "git_dirty"] = True
        path.write_text(json.dumps(data), encoding="utf-8")
        text = render_transcript(self.original, None, self.replay)
        self.assertIn("commit 1d0fa6b with local changes · Replay stopped "
                      "at Q03 (historical report)", text)


class TestExport(TranscriptRepository):
    """Pages are written once, checked, and removed when obsolete."""

    def names(self, **options) -> list[str]:
        """Export and return the names of the files that changed."""

        return sorted(path.name for path in export_transcripts(
            self.workspaces, **options))

    def test_write_check_and_index(self):
        page, index = self.page.name, self.index.name
        self.assertEqual(self.names(check=True), sorted([page, index]))
        self.assertFalse(self.page.parent.exists())
        self.assertEqual(self.names(), sorted([page, index]))
        self.assertEqual(self.names(), [])
        self.assertIn(f"| [{STEM}]({page}) | 4 | no replay | | | | |\n",
                      self.index.read_text(encoding="utf-8"))
        self.add_replay()
        self.assertEqual(self.names(check=True), sorted([page, index]))
        self.names()
        self.assertIn(f"| [{STEM}]({page}) | 4 | 1 | 1 | 2 | 1 | |\n",
                      self.index.read_text(encoding="utf-8"))
        self.assertIn(f"[replay](../workspaces/{STEM}_replay/)",
                      self.page.read_text(encoding="utf-8"))

    def test_only_generated_pages_are_removed(self):
        self.names()
        self.page.write_text("edited\n", encoding="utf-8")
        stale = self.page.with_name("800_removed.md")
        stale.write_text(generated_marker() + "\n", encoding="utf-8")
        foreign = self.page.with_name("700_other.md")
        foreign.write_text(generated_marker("other.py") + "\n",
                           encoding="utf-8")
        notes = self.page.with_name("NOTES.md")
        notes.write_text("My notes.\n", encoding="utf-8")
        self.assertEqual(self.names(check=True),
                         ["800_removed.md", self.page.name])
        self.assertTrue(stale.exists())
        # A selected export leaves the other pages alone.
        self.names(stems=[STEM])
        self.assertTrue(stale.exists())
        self.names()
        self.assertFalse(stale.exists())
        self.assertTrue(notes.exists() and foreign.exists())
        self.assertEqual(self.names(check=True), [])

    def test_script_and_folders_of_a_suite(self):
        output, comments = self.root / "pages", self.root / "reviews"
        targets = review_targets(ordered_turns(load_chats(self.original)))
        save_review(comments, STEM, "anna", update_comments(
            {}, targets, {"experiment": "Fine."}), expected={})
        paths = export_transcripts(self.workspaces, output=output,
                                   comments=comments, script="show.py")
        self.assertEqual({path.parent for path in paths}, {output})
        page = (output / self.page.name).read_text(encoding="utf-8")
        self.assertTrue(page.startswith(
            "<!-- Generated by show.py. Do not edit. -->\n"))
        self.assertIn("**anna:** Fine.", page)
        self.assertTrue((output / "COMMENTS.md").read_text(
            encoding="utf-8").startswith(generated_marker("show.py")))
        index = (output / "README.md").read_text(encoding="utf-8")
        self.assertIn("Regenerate with `python show.py`; review changes "
                      "with `git diff pages/`.", index)
        self.names()
        self.assertIn("Regenerate with `python -m "
                      "kilin.system_testing.transcripts`; review changes "
                      "with `git diff transcripts/`.",
                      self.index.read_text(encoding="utf-8"))
        # The command would not find the pages in this folder.
        export_transcripts(self.workspaces, output=output)
        self.assertNotIn("Regenerate", (output / "README.md").read_text(
            encoding="utf-8"))

    def test_command(self):
        def command(*arguments):
            with redirect_stdout(StringIO()) as text:
                status = main(["--workspaces", str(self.workspaces),
                               *arguments])
            return status, text.getvalue()

        status, text = command("--check")
        self.assertEqual(status, 1)
        self.assertIn(f"Out of date: {self.page}\n", text)
        self.assertFalse(self.page.exists())
        status, text = command(STEM)
        self.assertEqual(status, 0)
        self.assertIn(f"Updated: {self.page}\n", text)
        self.assertEqual(command("--check"),
                         (0, "Transcripts are up to date.\n"))
        for arguments, message in (
                (["910_none"], "nothing recorded for: 910_none"),
                (["--workspaces", str(self.root / "no")], "no such folder")):
            with redirect_stderr(StringIO()) as text:
                with self.assertRaises(SystemExit):
                    command(*arguments)
            self.assertIn(message, text.getvalue())

    def test_index_keeps_experiments_that_were_not_selected(self):
        other = self.workspaces / "910_empty_original"
        other.mkdir()
        self.names()
        before = self.index.read_text(encoding="utf-8")
        self.assertIn("[910_empty]", before)
        self.assertEqual(self.names(stems=[STEM]), [])
        self.assertEqual(self.index.read_text(encoding="utf-8"), before)

    def test_errors_are_collected_or_raised(self):
        other = self.workspaces / "910_empty_original"
        (other / "logs" / "traces").mkdir(parents=True)
        self.names()
        (other / "logs" / "traces" / "conversation_bad.json").write_text(
            "{}", encoding="utf-8")
        self.page.unlink()
        with self.assertRaisesRegex(ValueError, "conversation_bad.json"):
            self.names(stems=[STEM, "910_empty"])
        errors = []
        self.assertEqual(self.names(stems=[STEM, "910_empty"],
                                    errors=errors), [self.page.name])
        self.assertEqual([e["experiment"] for e in errors], ["910_empty"])
        # The index still lists the experiment with its saved values.
        self.assertIn("[910_empty]", self.index.read_text(encoding="utf-8"))


class TestCurrentRun(TranscriptRepository):
    """During a run, its own results decide what a page says."""

    def page_of(self, row: dict | None, comparisons=None) -> str:
        """Export with the result row of this run and return the page."""

        self.add_replay()
        export_transcripts(
            self.workspaces, stems=[STEM], comparisons=comparisons,
            results=[] if row is None else [
                {"experiment": f"{STEM}_original", **row}])
        return self.page.read_text(encoding="utf-8")

    def assertReplay(self, text: str, shown: bool) -> None:
        """Check whether the page links and shows the replay."""

        link = f"[replay](../workspaces/{STEM}_replay/)"
        (self.assertIn if shown else self.assertNotIn)(link, text)
        (self.assertNotIn if shown else self.assertIn)("*No replay*", text)

    def test_completed_run_ignores_saved_reports(self):
        self.write_report("_batch_summary.json", [
            {"experiment": f"{STEM}_original", "replay_error": "Old."}])
        (self.workspaces / f"{STEM}_analysis.md").write_text(
            "- REVIEW: Q01: old\n", encoding="utf-8")
        text = self.page_of({
            "replay_status": "completed", "interaction_policy": "strict",
            "replay_execution": {"recorded": {"environment": {
                "kilin_version": "0.1.0b4"}}}, "issues": []})
        self.assertIn("replay KíLín 0.1.0b4 · Replay completed (fresh)",
                      text)
        self.assertIn(f"[analysis (saved)](../workspaces/{STEM}_analysis.md)",
                      text)
        self.assertNotIn("**Review:**", text)
        self.assertNotIn("Old.", text)
        self.assertReplay(text, True)

    def test_diagnostic_and_retained_replays(self):
        text = self.page_of({"replay_status": "completed",
                             "interaction_policy": "diagnostic"})
        self.assertIn("Replay diagnostic (not strict)", text)
        for execution, words in (
            ("complete", "Replay retained (not executed in this "
                         "invocation)\n"),
            ("diagnostic", "invocation); diagnostic, not strict\n")):
            export_transcripts(self.workspaces, stems=[STEM], results=[{
                "experiment": STEM, "replay_status": "retained",
                "execution_status": execution}])
            self.assertIn(words, self.page.read_text(encoding="utf-8"))

    def test_failed_attempt_does_not_show_an_earlier_replay(self):
        text = self.page_of({"replay_status": "error",
                             "replay_error": "New attempt failed",
                             "snapshot": "current"})
        self.assertNotIn("New attempt failed at", text)
        self.assertIn("Replay stopped: New attempt failed", text)
        self.assertReplay(text, False)

    def test_stopped_attempt_shows_the_turns_it_reached(self):
        text = self.page_of({
            "replay_status": "error", "snapshot": "current",
            "replay_error": "Replay failed at original sequence 9",
            "replay_execution": {"status": "error"}})
        self.assertIn("Replay stopped: Replay failed at original "
                      "sequence 9", text)
        self.assertReplay(text, True)

    def test_run_without_replay(self):
        text = self.page_of(None)
        self.assertIn("Replay not requested (historical inspection)", text)
        self.assertReplay(text, False)
        export_transcripts(self.workspaces, stems=[STEM], results=[{
            "experiment": STEM, "replay_status": "not requested",
            "snapshot": "current"}])
        self.assertReplay(self.page.read_text(encoding="utf-8"), True)

    def test_unknown_status_is_shown_as_it_is(self):
        self.assertIn("Replay interrupted", self.page_of(
            {"replay_status": "interrupted"}))

    def test_comparison_of_this_run_maps_turns_and_findings(self):
        self.add_replay()
        first, second = (
            [t["conversation_turn_uuid"] for t in ordered_turns(
                load_chats(path))] for path in (self.original, self.replay))
        done = [{"kind": "ask", "status": "completed"}]
        data = {"original": {"operations": done * 4},
                "replayed": {"operations": done * 2},
                "alignment": {"turn_uuids": {first[1]: second[0],
                                             first[0]: second[1],
                                             "gone": second[0]}}}
        row = {"experiment": f"{STEM}_original", "snapshot": "current",
               "replay_status": "completed", "issue_groups": [
                   {"question_number": 2, "issues": [
                       {"severity": "critical", "message": "Second"}]},
                   {"question_number": 99, "issues": [
                       {"severity": "review", "message": "Nowhere"}]}]}
        export_transcripts(self.workspaces, stems=[STEM], results=[row],
                           comparisons={STEM: data})
        text = self.page.read_text(encoding="utf-8")
        self.assertIn("### Turn 4 · Q04\n", text)
        self.assertIn("| Which method is used? | Generated question 1 |",
                      text)
        before, after = text.split("### Turn 2 · Q02\n")
        self.assertIn("**Review:** Second", after)
        self.assertIn("**Review:** Nowhere", before)
        # A comparison that was saved earlier is not this run's.
        export_transcripts(
            self.workspaces, stems=[STEM], comparisons={STEM: data},
            results=[{**row, "snapshot": "saved"}])
        self.assertIn("| [Turn 1 · Q01](#turn-1--q01) | ✅ same |",
                      self.page.read_text(encoding="utf-8"))


class TestComments(TranscriptRepository):
    """Reviewers' comments appear at the original they were written for."""

    def comment(self, user: str, **texts: str) -> tuple[Path, dict]:
        """Save comments on the experiment (``all``) or turns (``t1`` …)."""

        targets = review_targets(ordered_turns(load_chats(self.original)))
        keys = list(targets)
        comments = update_comments({}, targets, {
            keys[0 if name == "all" else int(name[1:])]: text
            for name, text in texts.items()})
        path = save_review(self.root / "comments", STEM, user, comments,
                           expected={})
        return path, comments

    def test_comments_of_several_reviewers(self):
        path, saved = self.comment(
            "zoe", all="Overall review", t1="First | second\n<b>text</b>",
            t2="Loop question")
        self.comment("anna", t1="Other review")
        before = {p: p.read_bytes() for p in self.root.rglob("*")
                  if p.is_file()}
        export_transcripts(self.workspaces)
        text = self.page.read_text(encoding="utf-8")
        self.assertLess(text.index("Overall review"),
                        text.index("## Chat 1"))
        self.assertIn(
            "| **User comments** | **anna:** Other review<br>**zoe:** "
            "First \\| second<br>&lt;b&gt;text&lt;/b&gt; | — |", text)
        self.assertEqual(text.count("**User comments**"), 4)
        self.assertNotIn("STALE", text)
        self.assertEqual(before, {p: p.read_bytes() for p in before})
        self.add_replay()
        export_transcripts(self.workspaces)
        self.assertNotIn("STALE", self.page.read_text(encoding="utf-8"))
        save_review(path.parent, STEM, "zoe", {}, expected=saved)
        self.assertIn(self.page, export_transcripts(self.workspaces))
        text = self.page.read_text(encoding="utf-8")
        self.assertIn("Other review", text)
        self.assertNotIn("Overall review", text)

    def test_comments_on_changed_and_removed_questions(self):
        path, _ = self.comment("anna", all="Overall", t1="First answer",
                               t2="Second question")
        before = path.read_bytes()
        chats = [replace(chat, turns=tuple(
            {**t, "answer": "New answer"}
            if t["question"] == "Which method is used?" else
            {**t, "question": "Different question"}
            if t["question"] == "Generated question 1" else t
            for t in chat.turns)) for chat in load_chats(self.original)]
        with patch.object(transcripts, "load_chats", return_value=chats):
            text = render_transcript(self.original)
        self.assertIn("**anna (STALE):** Overall", text)
        self.assertIn("| **User comments** | **anna (STALE):** First "
                      "answer |", text)
        shown, historical = text.split("## Historical user comments")
        self.assertNotIn("Second question", shown)
        self.assertIn("**Q02 (saved):** Generated question 1", historical)
        self.assertIn("**anna (STALE):** Second question", historical)
        self.assertEqual(path.read_bytes(), before)

    def test_overview_links_to_each_question(self):
        export_transcripts(self.workspaces)
        self.assertFalse(self.overview.exists())
        self.assertNotIn("COMMENTS.md",
                         self.index.read_text(encoding="utf-8"))
        self.comment("anna", all="Good.", t1="TODO: Cite | page 3.",
                     t2="CHECK: *Rare* word.\nTODO: is no label here.")
        self.comment("zoe", t1="todo: small letters")
        self.add_replay()
        export_transcripts(self.workspaces)
        text = self.overview.read_text(encoding="utf-8")
        page = self.page.name
        self.assertIn("[All transcripts](README.md)\n\n"
                      "1 TODO, 1 CHECK, 2 other. A stale comment", text)
        self.assertEqual(text.split(f"## {STEM}\n\n")[1], (
            "| Question | Comment | Replay |\n| --- | --- | --- |\n"
            f"| [The whole experiment]({page}) | **anna:** Good. | |\n"
            f"| [Turn 1 · Q01]({page}#turn-1--q01): Which method is used? "
            "| **anna:** TODO: Cite \\| page 3.<br>**zoe:** todo: small "
            "letters | ✅ same |\n"
            f"| [Turn 2]({page}#turn-2): Generated question 1 | **anna:** "
            "CHECK: \\*Rare\\* word.<br>TODO: is no label here. "
            "| ⚠️ different |\n"))
        # GitHub makes these anchors from the headings.
        self.assertIn("\n### Turn 1 · Q01\n",
                      self.page.read_text(encoding="utf-8"))
        index = self.index.read_text(encoding="utf-8")
        self.assertIn("turn. [COMMENTS.md](COMMENTS.md) lists", index)
        self.assertIn(f"| [1 TODO, 1 CHECK, 2 other](COMMENTS.md#{STEM}) |",
                      index)

    def test_overview_shows_stale_and_historical_comments(self):
        self.comment("anna_b", t1="TODO: First.", t2="Second.")
        chats = [replace(chat, turns=tuple(
            {**t, "answer": "New answer"}
            if t["question"] == "Which method is used?" else
            {**t, "question": "Different *question*"}
            if t["question"] == "Generated question 1" else t
            for t in chat.turns)) for chat in load_chats(self.original)]
        with patch.object(transcripts, "load_chats", return_value=chats):
            export_transcripts(self.workspaces)
        text = self.overview.read_text(encoding="utf-8")
        self.assertIn("1 TODO, 1 other, 2 stale.", text)
        self.assertIn("| **anna\\_b (STALE):** TODO: First. "
                      "| reference only |", text)
        self.assertIn("| Q02 (saved): Generated question 1 "
                      "| **anna\\_b (STALE):** Second. | |\n", text)

    def test_overview_keeps_experiments_that_were_not_selected(self):
        path, saved = self.comment("anna", t1="TODO: First.")
        other = self.workspaces / "IU910_other_original"
        copytree(self.original, other)
        save_review(path.parent, "IU910_other", "anna", saved, expected={})
        export_transcripts(self.workspaces)
        before = self.overview.read_text(encoding="utf-8")
        self.assertIn("2 TODO.", before)
        # GitHub writes the anchors of headings in small letters.
        self.assertIn("| [1 TODO](COMMENTS.md#iu910_other) |",
                      self.index.read_text(encoding="utf-8"))
        self.assertLess(before.index(f"## {STEM}"),
                        before.index("## IU910_other"))
        self.assertEqual(export_transcripts(self.workspaces, stems=[STEM]),
                         [])
        # The last comment of an experiment is erased.
        save_review(path.parent, STEM, "anna", {}, expected=saved)
        export_transcripts(self.workspaces, stems=[STEM])
        text = self.overview.read_text(encoding="utf-8")
        self.assertNotIn(f"## {STEM}", text)
        self.assertEqual(before.split("## IU910_other")[1],
                         text.split("## IU910_other")[1])
        # A page that cannot be made leaves the saved comments in place.
        (other / "logs" / "traces" / "conversation_bad.json").write_text(
            "{}", encoding="utf-8")
        errors = []
        export_transcripts(self.workspaces, stems=["IU910_other"],
                           errors=errors)
        self.assertEqual(len(errors), 1)
        self.assertEqual(self.overview.read_text(encoding="utf-8"), text)

    def test_overview_goes_with_the_last_comment(self):
        for stems in ([STEM], None):
            with self.subTest(stems=stems):
                path, saved = self.comment("anna", t1="First.")
                export_transcripts(self.workspaces, stems=stems)
                self.assertTrue(self.overview.is_file())
                save_review(path.parent, STEM, "anna", {}, expected=saved)
                for check in (True, False):
                    self.assertIn(self.overview, export_transcripts(
                        self.workspaces, stems=stems, check=check))
                self.assertFalse(self.overview.exists())
                self.assertNotIn("COMMENTS.md",
                                 self.index.read_text(encoding="utf-8"))
        # Somebody's own file with this name is not touched.
        self.overview.write_text("Mine.\n", encoding="utf-8")
        for stems in ([STEM], None):
            self.assertEqual(export_transcripts(self.workspaces,
                                                stems=stems), [])
        self.assertEqual(self.overview.read_text(encoding="utf-8"),
                         "Mine.\n")


class TestText(unittest.TestCase):
    """Text keeps its meaning inside Markdown tables."""

    def test_cells_escape_and_mark_changed_words(self):
        self.assertEqual(transcripts._cell("a | b\n<i>c</i>"),
                         "a \\| b<br>&lt;i&gt;c&lt;/i&gt;")
        self.assertEqual(transcripts._cell("\n"), "—")
        first, second = transcripts._marked_cells(
            "The **sample** was heated to 40 degrees for one hour.",
            "The **sample** was heated to 60 degrees for one hour.")
        self.assertEqual(first, "The \\*\\*sample\\*\\* was heated to "
                                "<del>40</del> degrees for one hour.")
        self.assertIn("<ins>60</ins>", second)
        # Mostly rewritten texts are shown without marks.
        self.assertEqual(transcripts._marked_cells(
            "Alpha beta gamma.", "Delta."), ("Alpha beta gamma.", "Delta."))
        # One unchanged word between two changes joins their marks.
        first, second = transcripts._marked_cells(
            "It took ten and three days in the first study.",
            "It took two and four days in the first study.")
        self.assertEqual(first, "It took <del>ten and three</del> days in "
                                "the first study.")
        self.assertIn("<ins>two and four</ins>", second)

    def test_a_loose_backtick_stays_in_its_line(self):
        cell = transcripts._cell
        self.assertEqual(
            cell("Tea grows on `terraces.\n\nThe `leaf is dried."),
            "Tea grows on \\`terraces.<br><br>The \\`leaf is dried.")
        self.assertEqual(cell("``Green'' and `black` and `white"),
                         "\\`\\`Green'' and `black` and \\`white")
        self.assertEqual(cell("`a`` b  \n``\nc\n``"),
                         "\\`a\\`\\` b<br>\\`\\`<br>c<br>\\`\\`")
        # A changed answer shows all its signs.
        first, second = transcripts._marked_cells(
            "P\\`ere Noir and `Oolong` need four long minutes.",
            "P\\`ere Noir and `Oolong` need five long minutes.")
        self.assertEqual(first, "P\\\\\\`ere Noir and \\`Oolong\\` need "
                                "<del>four</del> long minutes.")
        self.assertIn("<ins>five</ins>", second)

    def test_inline_code_shows_its_signs(self):
        cell = transcripts._cell
        self.assertEqual(cell("If a < b, call `brew(a < b & c | d)`."),
                         "If a &lt; b, call `brew(a < b & c \\| d)`.")
        # Longer marks can hold shorter ones, and need not be a block.
        self.assertEqual(cell("```brew``` is a word\n``a ` b`` or ` c"),
                         "```brew``` is a word<br>``a ` b`` or \\` c")

    def test_a_backslash_undoes_no_escape(self):
        for text, expected in (
            ("Tea \\& milk", "Tea \\\\&amp; milk"),
            ("\\\\<b\\>", "\\\\\\\\&lt;b\\\\&gt;"),
            ("P\\`ere Noir", "P\\\\\\`ere Noir"),
            ("\\`cup`", "\\\\`cup`"),
            ("sugar \\\nmilk", "sugar \\\\<br>milk"),
            # Elsewhere, it is as in any Markdown.
            ("green\\_tea | \\textit \\|",
             "green\\_tea \\| \\textit \\\\|"),
        ):
            with self.subTest(text=text):
                self.assertEqual(transcripts._cell(text), expected)

    def test_blocks_of_code_keep_their_lines(self):
        cell = transcripts._cell
        self.assertEqual(
            cell("Use this:\n\n```python\ndef brew(*cups):  \n"
                 "    return cups[0] | 3\n\nbrew()\n```  \n\nThen taste."),
            "Use this:<pre>`def brew(*cups):`<br>"
            "`    return cups[0] \\| 3`<br><br>`brew()`</pre>Then taste.")
        # The marks of a line are longer than those in it.
        self.assertEqual(cell("```\n`a` & ``b``\n```"),
                         "<pre>``` `a` & ``b`` ```</pre>")
        # In a list, and without an end.
        self.assertEqual(cell("1. Boil\n   ```sh\n   water\n   ```\n2. Pour"),
                         "1. Boil<pre>`   water`</pre>2. Pour")
        self.assertEqual(cell("```\nfirst\nsecond"),
                         "<pre>`first`<br>`second`</pre>")
        self.assertEqual(cell("```\nfirst\n````\nsecond"),
                         "<pre>`first`</pre>second")
        # A block with longer marks holds another one.
        self.assertEqual(cell("````\n```sh\npour\n```\n````\nend"),
                         "<pre>```` ```sh ````<br>`pour`<br>"
                         "```` ``` ````</pre>end")
        # Tags that an answer writes are text.
        self.assertEqual(cell("<pre>\nx\n</pre>"),
                         "&lt;pre&gt;<br>x<br>&lt;/pre&gt;")

    def test_thoughts_are_folded_above_the_answer(self):
        def folded(text):
            return f"<details><summary>Show</summary>{text}</details>"

        first = "<think>Boil it for three long minutes.</think>Green tea."
        for reference, replay, expected in (
            # Without a replay, and without thoughts.
            (first, None, [
                ("Thoughts", folded("Boil it for three long minutes."), "—"),
                ("Answer", "Green tea.", "*No replay*")]),
            ("Green tea.", None, [("Answer", "Green tea.", "*No replay*")]),
            ("Green tea.", "Green tea.",
             [("Answer", "Green tea.", "Green tea.")]),
            # Only what differs is marked.
            (first, first.replace("three", "four"), [
                ("Thoughts ≠",
                 folded("Boil it for <del>three</del> long minutes."),
                 folded("Boil it for <ins>four</ins> long minutes.")),
                ("Answer", "Green tea.", "Green tea.")]),
            (first, first.replace("Green tea.", "Oolong."), [
                ("Thoughts", *[folded("Boil it for three long minutes.")] * 2),
                ("Answer ≠", "Green tea.", "Oolong.")]),
            # A chat template can open the thoughts, and a tool has several.
            ("Well.\n</think>\nTea.", "<think>1</think><think>2</think>Tea.", [
                ("Thoughts ≠", folded("Well."), folded("1<br><br>2")),
                ("Answer", "Tea.", "Tea.")]),
            # Empty thoughts are none.
            ("<think>\n</think>\n\nTea.", None,
             [("Answer", "Tea.", "*No replay*")]),
        ):
            with self.subTest(reference=reference, replay=replay):
                self.assertEqual(transcripts._answer_rows(
                    reference, replay, "*No replay*"), expected)

    def test_quote_and_shorten(self):
        self.assertEqual(transcripts._quote("a\n\nb\n"), "> a\n>\n> b")
        self.assertEqual(transcripts._quote(" \n"), "> *(empty)*")
        self.assertEqual(transcripts._shorten("a  b\nc"), "a b c")
        self.assertEqual(transcripts._shorten("abc def", 5), "abc…")

    def test_location_of_a_passage(self):
        location = transcripts._location
        self.assertEqual(location(
            {"path": "a.pdf", "page": 3, "section": "Methods",
             "kind": "table", "symbol": None, "cell": None,
             "pdf_extraction": {"method": "ocr", "confidence": 0.9}}),
            "`a.pdf`, page 3, Methods, table, extraction: ocr, "
            "confidence: 0.9")
        self.assertEqual(location(
            {"path": "n.ipynb", "cell": 4, "symbol": "fit"}),
            "`n.ipynb`, cell 4, “fit”")

    def test_operations_before_a_question(self):
        ask = {"kind": "ask", "status": "completed"}
        operations = [{"kind": "add_sources"}, ask, {"kind": "new_kind"},
                      {"kind": "ask", "status": "failed"}, ask]
        self.assertEqual(
            transcripts._operations_by_turn(operations, 2),
            (["added sources", "new kind"], ""))
        self.assertIsNone(transcripts._operations_by_turn(operations, 3))

    def test_temperatures_of_a_prompt_size_difference(self):
        def label(*parameters):
            return transcripts._temperature_label(
                *({"parameters": p} for p in parameters))

        cold = {"generation_applied": {"temperature": 0.0}}
        self.assertEqual(label(cold, cold), "T: 0.0")
        self.assertEqual(
            label(cold, {"model_summary": "Model: x (T=0.7)"}),
            "T: 0.0 → 0.7 (configured)")

    def test_incomplete_answers_are_marked(self):
        cut_off = {"status": "incomplete", "reason": "token_limit"}
        partial = {"status": "partial"}
        for parameters, finish in (
            # Cut off while the model wrote, while it was thinking, and
            # before a single word.
            ({"finish_reason": "length", "completion": cut_off,
              "incomplete_answer": "Tea is"}, "length · **incomplete**"),
            ({"finish_reason": "length", "completion": cut_off,
              "incomplete_thinking": "Well"}, "length · **incomplete**"),
            ({"finish_reason": "length", "completion": cut_off},
             "length · **incomplete**"),
            # The answer of a tool, and one whose beginning was kept.
            ({"completion": cut_off}, "**incomplete**"),
            ({"completion": partial, "incomplete_answer": "Tea is Tea is"},
             "**incomplete**"),
            # Whole answers: one step of a tool was cut off and done again,
            # or some of the documents could not be read.
            ({"finish_reason": "stop", "incomplete_thinking": "Well"},
             "stop"),
            ({"completion": partial}, ""),
            ({}, ""),
        ):
            with self.subTest(parameters=parameters):
                cells = transcripts._fact_cells({
                    "answer": "", "evidence": [], "parameters": parameters})
                self.assertEqual(cells["finish"], finish)
                self.assertEqual(cells["intent"], "`unknown`")


class TestReviewFindings(unittest.TestCase):
    """Findings about settings name what changed, not everything equal."""

    def changes(self, first, second):
        return transcripts._review_changes(first, second, "x")

    def test_nested_settings(self):
        self.assertEqual(
            self.changes({"t": 0.0, "keep": 42, "old": None},
                         {"t": 0.3, "keep": 42, "new": False}),
            ["x.new: added False", "x.old: removed None", "x.t: 0.0 → 0.3"])

    def test_long_text(self):
        prefix = "Unchanged instructions. " * 20
        self.assertEqual(self.changes(prefix + "Cite sources.", prefix),
                         ["x: 'Cite sources.' → ''"])

    def test_named_records(self):
        self.assertEqual(
            self.changes([{"id": "a", "v": 1}, {"id": "b", "v": 2}],
                         [{"id": "b", "v": 3}, {"id": "a", "v": 1}]),
            ["x.b.v: 2 → 3", "x: order ['a', 'b'] -> ['b', 'a']"])
        self.assertEqual(self.changes([{"id": "a"}], [{"id": "a", "v": 1}]),
                         ["x.a.v: added 1"])

    def test_ordered_lists(self):
        self.assertEqual(self.changes([1, 2], [1, 3]), ["x[1]: 2 → 3"])
        self.assertEqual(self.changes([1], [1, 2]),
                         ["x[1:1]: [] -> [2] (replay [1:2])"])

    def test_messages(self):
        compact = transcripts._compact_review
        for message in ("ordinary warning", "{'field': 'x'}",
                        "{'original': 1, 'replayed': 2}",
                        "{'field': 'x', 'original': 1, 'replayed': 1}"):
            self.assertEqual(compact(message), message)
        self.assertEqual(
            compact(repr({"sequence": 2, "field": "settings",
                          "original": {"a": 1}, "replayed": {"a": 2}})),
            "settings.a: 1 → 2 ({'sequence': 2})")
        self.assertEqual(
            compact(repr({"field": "a", "original": 1, "replayed": 2})),
            "a: 1 → 2")
        text = compact(repr({
            "scope": "open", "kind": "project_type", "name": "test",
            "status": "changed", "original": {"version": "1"},
            "replayed": {"version": "2"}}))
        self.assertIn("open.project_type.test.version: '1' → '2'", text)
        self.assertIn("'status': 'changed'", text)


if __name__ == "__main__":
    unittest.main()
