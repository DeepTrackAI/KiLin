"""Exercise strict and explicitly authorized diagnostic interactions."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from types import SimpleNamespace
import unittest

from kilin.system_testing._replay_interactions import InteractionReplay


class TestDiagnosticInteractionReplay(unittest.TestCase):
    """Use recorded and live prompts without loading a model."""

    @staticmethod
    def operation(*events):
        """Construct the question event interface used by replay."""
        return SimpleNamespace(matching=lambda *kinds: [
            event for event in events if event.event_type in kinds])

    @staticmethod
    def plan(operation="model", scope="all files"):
        """Create a local or network plan with a known scope."""
        return {"operation": operation, "tool": "find_fact",
                "summary": "Inspect passages", "scope": scope,
                "details": [], "items": 4, "batches": 2,
                "batches_to_run": 2, "quick_items": 1}

    def recorded_plan(self, operation="model", choice="continue"):
        """Return a correlated recorded proposal and approval."""
        proposal = dict(self.plan(operation), interaction_id="plan",
                        asked=True)
        decision = {"interaction_id": "plan", "choice": choice}
        return self.operation(
            SimpleNamespace(event_type="tool.plan.proposed",
                            details=proposal),
            SimpleNamespace(event_type="tool.plan.decided",
                            details=decision),
        )

    def test_strict_unexpected_plan_fails(self):
        """Keep the original fail-fast policy by default."""
        replay = InteractionReplay()
        replay.begin(self.operation())
        replay.observe({"event": "answer_phase", "plan": self.plan()})
        with self.assertRaisesRegex(RuntimeError, "Unexpected interaction"):
            replay.read_command()

    def test_diagnostic_unexpected_plan_records_continue(self):
        """Continue local plans and reset interventions for the next turn."""
        replay = InteractionReplay("diagnostic")
        replay.begin(self.operation())
        prompt = self.plan()
        replay.observe({"event": "answer_phase", "plan": prompt})
        response = replay.read_command()
        replay.finish()
        self.assertEqual(response, {"action": "plan_choice",
                                    "choice": "continue"})
        field, old, new = replay.differences[0]
        self.assertEqual(field, "interaction.diagnostic")
        self.assertEqual(old, [])
        self.assertEqual(new["prompt"], prompt)
        self.assertEqual(new["response"], response)
        replay.begin(self.operation())
        replay.finish()
        self.assertEqual(replay.differences, [])

    def test_changed_scope_discards_remaining_approvals(self):
        """Do not reuse an old approval after a changed local plan."""
        replay = InteractionReplay("diagnostic")
        replay.begin(self.recorded_plan("network"))
        replay.observe({"event": "answer_phase", "plan": self.plan()})
        self.assertEqual(replay.read_command()["choice"], "continue")
        self.assertEqual(len(replay.differences[0][1]), 1)
        replay.observe({"event": "answer_phase",
                        "plan": self.plan("network")})
        with self.assertRaises(RuntimeError):
            replay.read_command()

    def test_changed_plan_keeps_the_quick_answer(self):
        """150 Q1: linked files change the scope, not the user's choice."""
        changed = self.plan(scope="study_a.md (named in the question), "
                                  "with linked supplement.md")
        local, network = "model", "network"
        for operation, recorded, live, expected in (
            (local, "quick", dict(changed, quick_label="Quick"), "quick"),
            # The app shows a plan without a label as "Quick sample".
            (local, "quick", dict(changed, quick_label=""), "quick"),
            (local, "continue", changed, "continue"),
            (local, "quick", dict(changed, tool="batch_review"), "continue"),
            (network, "quick", changed, "continue"),
        ):
            with self.subTest(operation=operation, recorded=recorded,
                              live=live):
                replay = InteractionReplay("diagnostic")
                replay.begin(self.recorded_plan(operation, recorded))
                replay.observe({"event": "answer_phase", "plan": live})
                self.assertEqual(replay.read_command()["choice"], expected)
                replay.finish()
                (field, old, new), = replay.differences
                self.assertEqual(field, "interaction.diagnostic")
                self.assertEqual(len(old), 1)
                self.assertEqual(new["response"]["choice"], expected)
        strict = InteractionReplay()
        strict.begin(self.recorded_plan(choice="quick"))
        strict.observe({"event": "answer_phase", "plan": changed})
        with self.assertRaisesRegex(RuntimeError, "scope or meaning"):
            strict.read_command()

    def test_quick_answer_survives_an_omitted_document_choice(self):
        """The recorded plan counts when the question before it is gone."""
        choice = {"interaction_id": "choice", "asked": True,
                  "question": "Which paper?", "options": ["a.md", "b.md"],
                  "allow_cancel": True}
        plan = self.recorded_plan(choice="quick").matching(
            "tool.plan.proposed", "tool.plan.decided")
        replay = InteractionReplay("diagnostic")
        replay.begin(self.operation(
            SimpleNamespace(event_type="tool.choice.proposed",
                            details=choice),
            SimpleNamespace(event_type="tool.choice.decided",
                            details={"interaction_id": "choice",
                                     "selected_option": "a.md"}),
            *plan,
        ))
        replay.observe({"event": "answer_phase",
                        "plan": self.plan(scope="a.md")})
        self.assertEqual(replay.read_command()["choice"], "quick")
        replay.finish()
        (_, old, _), = replay.differences
        self.assertEqual(len(old), 2)

    def test_recorded_approval_counts_for_the_same_plan(self):
        """Allow other estimates of local work, and no other meaning."""
        for operation, choice, changes, reason in (
            ("model", "continue", {"items": 5, "batches": 3}, None),
            ("model", "continue", {"scope": "one file"}, "plan"),
            ("model", "quick", {"quick_label": "Other"},
             "Quick-plan meaning changed"),
            ("network", "continue", {"items": 5},
             "Network approval scope changed"),
        ):
            with self.subTest(operation=operation, changes=changes):
                replay = InteractionReplay()
                replay.begin(self.recorded_plan(operation, choice))
                replay.observe({"event": "answer_phase",
                                "plan": {**self.plan(operation), **changes}})
                if reason is not None:
                    with self.assertRaisesRegex(RuntimeError, reason):
                        replay.read_command()
                    # A question that failed stays failed.
                    with self.assertRaisesRegex(RuntimeError, reason):
                        replay.finish()
                    continue
                self.assertEqual(replay.read_command(), {
                    "action": "plan_choice", "choice": "continue"})
                replay.finish()
                self.assertEqual(replay.differences, [
                    ("plan.items", 4, 5), ("plan.batches", 2, 3)])

    def test_two_prompts_at_a_time_and_an_unanswered_one(self):
        """Stop where the order of prompts and responses is unclear."""
        replay = InteractionReplay()
        prompt = {"event": "answer_phase", "plan": self.plan()}
        replay.begin(self.recorded_plan())
        replay.observe(prompt)
        with self.assertRaisesRegex(RuntimeError, "not reproduced"):
            replay.finish()
        replay.begin(self.recorded_plan())
        replay.observe(prompt)
        with self.assertRaisesRegex(RuntimeError, "Overlapping"):
            replay.observe(prompt)

    def test_unmatched_network_and_option_remain_strict(self):
        """Never infer network approval or an arbitrary option."""
        for field, prompt in (("plan", self.plan("network")),
                              ("choice", {"options": ["A", "B"]})):
            with self.subTest(field=field):
                replay = InteractionReplay("diagnostic")
                replay.begin(self.operation())
                replay.observe({"event": "answer_phase", field: prompt})
                with self.assertRaises(RuntimeError):
                    replay.read_command()
                self.assertEqual(replay.differences, [])

    def test_unconsumed_responses_are_reported(self):
        """Record an absent historical interaction, not a synthetic reply."""
        replay = InteractionReplay("diagnostic")
        replay.begin(self.recorded_plan())
        replay.finish()
        field, old, new = replay.differences[0]
        self.assertEqual(field, "interaction.diagnostic")
        self.assertEqual(len(old), 1)
        self.assertIsNone(new["response"])
        self.assertEqual(new["kind"], "unconsumed")

    def test_invalid_policy(self):
        """Reject unrecognized policies before any operation."""
        with self.assertRaises(ValueError):
            InteractionReplay("automatic")


class TestRenamedOptionReplay(unittest.TestCase):
    """080 Q1: the recorded paper choice lost its ranking annotation.

    The question and labels are those of the 0.1.0b3 reference of
    080_interactive_tools and of its 82d0b3d replay.
    """

    QUESTION = "Which paper should I summarize?"
    RECORDED = ["tiunn26braph2.pdf (best match for the question)",
                "study_a.txt (matches the question)",
                "patil25deep.pdf (in this project)"]
    LIVE = ["patil25deep.pdf (in this project)",
            "tiunn26braph2.pdf (in this project)",
            "study_a.txt (in this project)"]
    # 080 Q2's recorded Quick plan, used after a choice of the same question.
    PLAN = {"operation": "model", "tool": "find_fact",
            "summary": "Read all 36 passages of tiunn26braph2.pdf to find "
                       "the answer.",
            "scope": "tiunn26braph2.pdf (named in the question)",
            "details": ["Model: Qwen/Qwen3-8B-MLX-4bit"], "items": 36,
            "batches": 2, "batches_to_run": 2, "quick_items": 10,
            "quick_label": "Quick answer",
            "quick_note": "No passage mentions “programming languages”. "
                          "From the 5 best-ranked passages; may miss a fact "
                          "stated elsewhere; may inspect up to 10 passages"}

    @staticmethod
    def operation(*events):
        """Construct the question event interface used by replay."""
        return SimpleNamespace(matching=lambda *kinds: [
            event for event in events if event.event_type in kinds])

    def recorded(self, options=None, selected=None, question=None,
                 plan=False):
        """Return a recorded choice, optionally followed by a Quick plan."""
        options = list(options or self.RECORDED)
        selected = selected or options[0]
        index = options.index(selected)
        events = [
            SimpleNamespace(event_type="tool.choice.proposed", details={
                "interaction_id": "choice",
                "question": question or self.QUESTION, "options": options,
                "asked": True, "allow_cancel": True}),
            SimpleNamespace(event_type="tool.choice.decided", details={
                "interaction_id": "choice", "index": index, "asked": True,
                "response": index, "selected_option": selected}),
        ]
        if plan:
            events += [
                SimpleNamespace(event_type="tool.plan.proposed",
                                details=dict(self.PLAN, asked=True,
                                             interaction_id="plan")),
                SimpleNamespace(event_type="tool.plan.decided", details={
                    "interaction_id": "plan", "choice": "quick"}),
            ]
        return self.operation(*events)

    def ask(self, replay, options, question=None):
        """Show a live option question and return the replayed command."""
        replay.observe({"event": "answer_phase", "choice": {
            "question": question or self.QUESTION, "options": list(options),
            "allow_cancel": True}})
        return replay.read_command()

    def test_diagnostic_selects_the_paper_by_name(self):
        """080 Q1 selects tiunn26braph2.pdf and records an intervention."""
        replay = InteractionReplay("diagnostic")
        replay.begin(self.recorded())
        response = self.ask(replay, self.LIVE)
        replay.finish()
        self.assertEqual(response, {"action": "plan_choice",
                                    "choice": "option:1"})
        interventions = [item for item in replay.differences
                         if item[0] == "interaction.diagnostic"]
        self.assertEqual(len(interventions), 1)
        _, consumed, record = interventions[0]
        self.assertEqual(len(consumed), 1)
        self.assertEqual(consumed[0]["kind"], "tool.choice.proposed")
        self.assertEqual(consumed[0]["decision"]["selected_option"],
                         self.RECORDED[0])
        self.assertEqual(record["kind"], "choice")
        self.assertEqual(record["prompt"]["options"], self.LIVE)
        self.assertEqual(record["response"], response)
        self.assertEqual(
            record["reason"],
            "Option label changed; selected by name: tiunn26braph2.pdf "
            "(best match for the question) → tiunn26braph2.pdf (in this "
            "project).",
        )
        self.assertIn(("choice.options", self.RECORDED, self.LIVE),
                      replay.differences)

    def test_strict_replay_requires_the_exact_label(self):
        """Strict replay keeps stopping at 080 Q1."""
        replay = InteractionReplay()
        replay.begin(self.recorded())
        with self.assertRaisesRegex(RuntimeError,
                                    "Recorded choice is missing or "
                                    "ambiguous"):
            self.ask(replay, self.LIVE)
        self.assertEqual(replay.differences, [])

    def test_exact_labels_need_no_intervention(self):
        """080 Q4's template and a reordered 080 Q1 list match exactly."""
        templates = ["Experimental Protocol Extract (experimental_protocol)",
                     "Popular Science Summary (popular_science_summary)",
                     "Research Briefing (research_briefing)",
                     "Technical Summary (technical_summary)"]
        question = "Which template should the report use?"
        replay = InteractionReplay("diagnostic")
        replay.begin(self.recorded(templates, templates[1], question))
        self.assertEqual(self.ask(replay, templates, question)["choice"],
                         "option:1")
        replay.finish()
        self.assertEqual(replay.differences, [])
        reordered = [self.RECORDED[1], self.RECORDED[0], self.RECORDED[2]]
        replay.begin(self.recorded())
        self.assertEqual(self.ask(replay, reordered)["choice"], "option:1")
        replay.finish()
        self.assertEqual(replay.differences,
                         [("choice.options", self.RECORDED, reordered)])

    def test_missing_or_repeated_names_still_stop(self):
        """No option, or several, with the recorded name is no match."""
        for live in (
            ["patil25deep.pdf (in this project)",
             "study_a.txt (in this project)"],
            ["tiunn26braph2.pdf (in this project)",
             "tiunn26braph2.pdf (used in turn 1)"],
            ["tiunn26braph2.pdf (best match for the question)"] * 2,
        ):
            with self.subTest(live=live):
                replay = InteractionReplay("diagnostic")
                replay.begin(self.recorded())
                with self.assertRaisesRegex(RuntimeError,
                                            "missing or ambiguous"):
                    self.ask(replay, live)
                self.assertEqual(replay.differences, [])

    def test_only_the_last_annotation_is_dropped(self):
        """A year in parentheses belongs to the file name."""
        recorded = ["Smith (2020).pdf (best match for the question)",
                    "Smith (2021).pdf (matches the question)"]
        live = ["Smith (2021).pdf (in this project)",
                "Smith (2020).pdf (in this project)"]
        replay = InteractionReplay("diagnostic")
        replay.begin(self.recorded(recorded))
        self.assertEqual(self.ask(replay, live)["choice"], "option:1")
        replay.begin(self.recorded(recorded))
        with self.assertRaisesRegex(RuntimeError, "missing or ambiguous"):
            self.ask(replay, live[:1])

    def test_later_responses_of_the_question_are_kept(self):
        """A recorded Quick plan after the renamed choice stays Quick."""
        replay = InteractionReplay("diagnostic")
        replay.begin(self.recorded(plan=True))
        self.assertEqual(self.ask(replay, self.LIVE)["choice"], "option:1")
        replay.observe({"event": "answer_phase", "plan": dict(self.PLAN)})
        self.assertEqual(replay.read_command()["choice"], "quick")
        replay.finish()
        self.assertEqual([item[0] for item in replay.differences
                          ].count("interaction.diagnostic"), 1)
