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

    def recorded_plan(self, operation="model"):
        """Return a correlated recorded proposal and approval."""
        proposal = dict(self.plan(operation), interaction_id="plan",
                        asked=True)
        decision = {"interaction_id": "plan", "choice": "continue"}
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
