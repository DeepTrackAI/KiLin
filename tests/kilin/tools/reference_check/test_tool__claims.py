"""Test how the reference check judges what a paper cites its sources for.

Check the plan and its limits, the calls of the model, the second look,
quotes, ratings and counts, with a stand-in model.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import unittest

from tests.kilin.tools._shared._support import chunk
from tests.kilin.tools.reference_check._support import (
    BRAPH,
    ReferenceCheckFixture,
)


class TestClaims(ReferenceCheckFixture):

    def test_claims_are_checked_after_confirmation(self) -> None:
        result, context = self._run((Path("paper.md"), "named", False))
        context.confirm.assert_called_once()
        # [2] is cited twice, [3] once: three claims, one call each, and
        # one call splitting the sentence citing [2, 3] between them.
        self.assertEqual(context.ask_model.call_count, 4)
        self.assertEqual(result.summary["claims_checked"], 3)
        self.assertEqual(
            result.summary["verdicts"],
            {"partly supported": 2, "not supported": 1},
        )
        # The unconfirmed contradiction is listed first, weakened.
        self.assertIn(
            "**1. Not supported** · reference 3 → "
            "`braph2.md`", result.answer
        )
        self.assertIn("2 partly supported · 1 not supported", result.answer)
        self.assertIn("Judged contradicted", result.answer)
        self.assertEqual(len(result.evidence), 0)  # max_listed hides [2].
        report = (
            self.root / result.summary["report"]
        ).read_text(encoding="utf-8")
        self.assertIn("## Claims checked against the cited papers", report)
        self.assertIn(
            "**Verdict:** partly supported · quote found · "
            "★★★☆☆ (50/100) — Names the authors.", report
        )
        self.assertIn("★★★☆☆ (50/100)", report)
        self.assertIn("☆☆☆☆☆ (unrated)", result.answer)
        self.assertEqual(len(result.summary["suitability"]), 3)
        self.assertEqual(
            [rating["stars"] for rating in result.summary["suitability"]],
            [3.0, None, 3.0],
        )
        record = next(
            call.kwargs["data"]
            for call in context.trace.emit.call_args_list
            if call.args[0] == "tool.reference_check.claim"
            and call.kwargs["data"]["reference"] == 2
        )
        self.assertIn("citation_sentence", record)
        self.assertIn("preceding_context", record)
        self.assertIn("following_context", record)
        self.assertIn("retrieval_queries", record)
        self.assertEqual(record["passages"][0]["id"], "b1")
        self.assertIn("quote_passage_id", record)
        self.assertEqual(record["suitability"]["stars"], 3.0)
        self.assertIn("*Preceding context used:*", report)
        self.assertIn("*Evidence retrieval queries:*", report)
        events = [c.args[0] for c in context.trace.emit.call_args_list]
        self.assertEqual(events.count("tool.reference_check.claim"), 3)

    def test_checked_claim_limit_and_actual_model_calls(self) -> None:
        """The claim cap is distinct from invocation counts and retries."""

        result, context = self._run(
            (Path("paper.md"), "named", False),
            max_checked_claims=1, retry_passages=0,
        )
        self.assertEqual(result.summary["claims_checked"], 1)
        self.assertEqual(result.summary["model_calls"], {
            "focusing": 1,
            "initial": 1,
            "second_look": 0,
            "total": 2,
        })
        self.assertEqual(context.ask_model.call_count, 2)
        self.assertIn("2 of 3 claims were not checked", result.answer)
        self.assertIn("**Model requests:** 2 (1 focusing, 1 initial, "
                      "0 second looks)", result.answer)
        self.assertNotIn("model_attempts", result.summary)
        plan = context.confirm.call_args.args[0]
        self.assertEqual(plan.items, 3)
        self.assertEqual(plan.batches_to_run, 2)
        self.assertEqual(plan.batches, 4)
        self.assertEqual(plan.quick_items, 1)
        self.assertEqual(plan.estimated_seconds, plan.quick_seconds)
        report = (self.root / result.summary["report"]).read_text(
            encoding="utf-8"
        )
        self.assertIn("**Model requests:** 2", report)

    def test_generation_attempts_include_recovery_by_stage(self) -> None:
        """Count adapter recovery separately from logical requests."""

        attempts = {"count": 0}

        def answer(system: str, prompt: str, tokens: object) -> str:
            """Simulate one recovery during a focusing request."""

            attempts["count"] += (
                2 if "citing several references" in prompt else 1
            )
            if "citing several references" in prompt:
                return "[2]: BRAPH implements these measures."
            return "VERDICT: not supported\nQUOTE: NONE\nCOMMENT: None."

        result, context = self._run(
            (Path("paper.md"), "named", False),
            ask=answer, model_attempt_count=lambda: attempts["count"],
            max_checked_claims=1, retry_passages=0,
        )
        self.assertEqual(result.summary["model_calls"], {
            "focusing": 1, "initial": 1, "second_look": 0, "total": 2,
        })
        self.assertEqual(result.summary["model_attempts"], {
            "focusing": 2, "initial": 1, "second_look": 0, "total": 3,
        })
        self.assertEqual(context.ask_model.call_count, 2)
        self.assertIn("**Generation attempts:** 3 (2 focusing", result.answer)
        report = (self.root / result.summary["report"]).read_text(
            encoding="utf-8"
        )
        self.assertIn("**Generation attempts:** 3", report)
        claim_events = [
            call.kwargs["data"]
            for call in context.trace.emit.call_args_list
            if call.args[0] == "tool.reference_check.claim"
        ]
        self.assertEqual(claim_events[0]["model_calls"], 2)
        self.assertEqual(claim_events[0]["model_attempts"], 3)

    def test_failed_focusing_attempt_is_still_accounted_for(self) -> None:
        """A failed hint request remains an attempted inference."""

        attempts = {"count": 0}

        def answer(system: str, prompt: str, tokens: object) -> str:
            """Fail focusing, then complete the original verification."""

            attempts["count"] += 1
            if "citing several references" in prompt:
                raise RuntimeError("Focus failed")
            return "VERDICT: not supported\nQUOTE: NONE\nCOMMENT: None."

        result, _ = self._run(
            (Path("paper.md"), "named", False),
            ask=answer, model_attempt_count=lambda: attempts["count"],
            max_checked_claims=1, retry_passages=0,
        )
        self.assertEqual(result.summary["model_attempts"], {
            "focusing": 1, "initial": 1, "second_look": 0, "total": 2,
        })

    def test_claim_cap_also_applies_to_quick_selection(self) -> None:
        """Choosing quick cannot select beyond the configured claim cap."""

        result, _ = self._run(
            (Path("paper.md"), "named", False), choice="quick",
            quick_claims=5, max_checked_claims=1, retry_passages=0,
        )
        self.assertEqual(result.summary["claims_checked"], 1)

    def test_one_claim_can_use_three_counted_model_calls(self) -> None:
        """Focusing, checking and rereading do not consume claim slots."""

        self.chunks[1:2] = [
            chunk(
                f"b{number}",
                ("BRAPH implements these graph measures."
                 if number == 10 else BRAPH if number == 1
                 else f"Unrelated passage {number}."),
                path="braph.md", line=number,
            )
            for number in range(1, 11)
        ]

        def answer(system: str, prompt: str, tokens: object) -> str:
            if "citing several references" in prompt:
                return "[2]: BRAPH implements graph measures."
            if "BRAPH implements these graph measures." in prompt:
                return (
                    "VERDICT: supported\nQUOTE: BRAPH implements these "
                    "graph measures.\nCOMMENT: Direct evidence."
                )
            return "VERDICT: not supported\nQUOTE: NONE\nCOMMENT: None."

        result, context = self._run_model(
            answer, max_checked_claims=1, focus_claims=True,
            passages=6, retry_passages=8,
        )
        self.assertEqual(result.summary["claims_checked"], 1)
        self.assertEqual(result.summary["model_calls"], {
            "focusing": 1,
            "initial": 1,
            "second_look": 1,
            "total": 3,
        })
        self.assertEqual(context.ask_model.call_count, 3)
        events = [
            event.kwargs["data"]
            for event in context.trace.emit.call_args_list
            if event.args[0] == "tool.reference_check.claim"
        ]
        self.assertEqual(events[0]["quote_passage_id"], "b10")
        self.assertEqual(events[0]["verdict_stage"], "second_look")
        self.assertEqual(events[0]["model_calls"], 3)

    def test_claim_rank_queries_are_cached_within_run(self) -> None:
        """Repeated citation queries need only one retrieval per string."""

        _, context = self._run(
            (Path("paper.md"), "named", False), max_listed=5,
        )
        queries = [
            call.args[0] for call in context.rank.call_args_list
        ]
        self.assertTrue(queries)
        self.assertEqual(len(queries), len(set(queries)))

    def test_probable_reference_and_evidence_status_are_reported(
        self,
    ) -> None:
        """A model verdict cannot hide uncertainty in the source file."""

        result, context = self._run(
            (Path("paper.md"), "named", False), max_listed=5,
        )
        probable = next(
            item for item in result.summary["suitability"]
            if item["reference"] == 3
        )
        self.assertEqual(probable["match_status"], "probable")
        self.assertEqual(probable["evidence_status"], "not required")
        self.assertIn("Provisional:", result.answer)
        trace = [
            call.kwargs["data"]
            for call in context.trace.emit.call_args_list
            if call.args[0] == "tool.reference_check.claim"
        ]
        self.assertEqual(
            next(item for item in trace if item["reference"] == 3)
            ["match_status"], "probable",
        )

    def test_display_verdict_counts_match_reports_and_trace(self) -> None:
        """Keep quote validation separate from the model's assessment."""

        for verdict, quote, evidence_status, displayed, rated in (
            ("supported", "Mite Mijalkov, Ehsan Kakaei, Joana B. Pereira",
             "exact", "supported", True),
            ("supported", "Mite Mijalkov Ehsan Kakaei Joana B Pereira",
             "approximate", "supported", True),
            ("partly supported", "Completely fabricated evidence text.",
             "rejected", "to check", False),
            ("supported", "NONE", "missing", "to check", False),
            ("background", "NONE", "missing", "background", False),
        ):
            with self.subTest(verdict=verdict, status=evidence_status):
                def ask_model(system, prompt, tokens):
                    """Supply a checked reply for each cited claim."""
                    return (f"VERDICT: {verdict}\nQUOTE: {quote}\n"
                            "COMMENT: Assess only citation evidence.")

                # All three claims are checked, including the probable
                # reference. The latter has no matching author quote.
                result, context = self._run_model(
                    ask_model, max_listed=5, focus_claims=False,
                    retry_passages=0,
                )
                summary = result.summary
                rows = summary["suitability"]
                records = [
                    call.kwargs["data"]
                    for call in context.trace.emit.call_args_list
                    if call.args[0] == "tool.reference_check.claim"
                ]
                self.assertEqual(len(rows), 3)
                self.assertEqual(summary["verdicts"], {verdict: 3})
                self.assertEqual(sum(summary["display_verdicts"].values()), 3)
                self.assertEqual(
                    sum(summary["evidence_status_counts"].values()), 3
                )
                self.assertEqual(
                    summary["unconfirmed"],
                    summary["display_verdicts"].get("to check", 0),
                )
                for row, record in zip(rows, records):
                    self.assertEqual(row["verdict"], record["verdict"])
                    self.assertEqual(
                        row["display_verdict"], record["display_verdict"]
                    )
                    self.assertEqual(
                        row["evidence_status"], record["evidence_status"]
                    )
                    if row["reference"] == 2:
                        self.assertEqual(
                            row["evidence_status"], evidence_status
                        )
                        self.assertEqual(row["display_verdict"], displayed)
                        self.assertEqual(row["stars"] is not None, rated)
                    self.assertEqual(
                        record["suitability"] is not None,
                        row["stars"] is not None,
                    )
                report = (self.root / summary["report"]).read_text(
                    encoding="utf-8"
                )
                for category, count in summary["display_verdicts"].items():
                    self.assertIn(f"{count} {category}", result.answer)
                    self.assertIn(f"{count} {category}", report)
                if evidence_status == "approximate":
                    self.assertIn("quote close", result.answer)
                    self.assertIn("Quote close:", report)
                self.assertEqual(context.ask_model.call_count, 3)

    def test_all_checked_stars_appear_when_chat_limit_allows(self) -> None:
        result, _ = self._run(
            (Path("paper.md"), "named", False), max_listed=5,
        )
        self.assertIn("★★★☆☆ (50/100)", result.answer)
        self.assertIn("☆☆☆☆☆ (unrated)", result.answer)
        self.assertIn("heuristic", result.answer)

    def test_displayed_scores_match_summary_and_trace(self) -> None:
        result, context = self._run(
            (Path("paper.md"), "named", False), max_listed=5,
        )
        report = (self.root / result.summary["report"]).read_text(
            encoding="utf-8"
        )
        scores = result.summary["suitability"]
        self.assertEqual([item["score"] for item in scores], [50, None, 50])
        claims = [
            call.kwargs["data"] for call in context.trace.emit.call_args_list
            if call.args[0] == "tool.reference_check.claim"
        ]
        for item, record in zip(scores, claims):
            if item["score"] is None:
                self.assertIsNone(record["suitability"])
                continue
            self.assertEqual(item["score"], record["suitability"]["score"])
            suffix = f"({item['score']}/100)"
            self.assertIn(suffix, result.answer)
            self.assertIn(suffix, report)
        self.assertNotIn("(0/100)", result.answer)
        self.assertNotIn("(0/100)", report)
        self.assertEqual(context.ask_model.call_count, 4)

    def test_quoted_passages_are_evidence(self) -> None:
        result, _ = self._run(
            (Path("paper.md"), "named", False), max_listed=5
        )
        self.assertEqual(len(result.evidence), 1)
        self.assertEqual(result.evidence[0]["path"], Path("braph.md"))
        self.assertIn(
            "*The cited paper says:* “Mite Mijalkov, Ehsan Kakaei, Joana B. "
            "Pereira” [1]",
            result.answer,
        )

    def test_cancel_or_disable_verification(self) -> None:
        result, context = self._run(
            (Path("paper.md"), "named", False), choice="cancel"
        )
        context.ask_model.assert_not_called()
        self.assertIn("were not checked (cancelled)", result.answer)
        result, context = self._run(
            (Path("paper.md"), "named", False), verify=False
        )
        context.confirm.assert_not_called()
        context.ask_model.assert_not_called()
        self.assertNotIn("Claims checked", result.answer)

    def test_quick_version_checks_the_first_claims(self) -> None:
        result, context = self._run(
            (Path("paper.md"), "named", False), choice="quick",
            quick_claims=1,
        )
        # The first claim's sentence cites [2, 3]: it is split first.
        self.assertEqual(context.ask_model.call_count, 2)
        self.assertIn("2 of 3 claims were not checked (the quick version)",
                      result.answer)

    def test_sentence_citing_several_references_is_focused(self) -> None:
        prompts: list[str] = []

        def ask_model(system: str, prompt: str, tokens: object) -> str:
            prompts.append(prompt)
            if "citing several references" in prompt:
                return ("[2]: BRAPH implements graph measures.\n"
                        "[3]: BRAPH 2 implements these measures too.")
            return "VERDICT: supported\nQUOTE: NONE\nCOMMENT: Fine."

        _, context = self._run_model(ask_model)
        focus = [p for p in prompts if "citing several references" in p]
        self.assertEqual(len(focus), 1)
        checked = [p for p in prompts if "VERDICT:" in p]
        self.assertTrue(any(
            "BRAPH implements these measures [2, 3]." in p
            for p in checked
        ))
        self.assertFalse(any(
            "BRAPH implements graph measures." in p for p in checked
        ))
        # The hint still affects ranking, but never determines a verdict.
        self.assertIn(
            "BRAPH implements graph measures.",
            [call.args[0] for call in context.rank.call_args_list]
        )
        # The sentence citing only [2] is checked as it is.
        self.assertTrue(any(
            "We followed the protocol of [2]." in p and "rewritten" not in p
            for p in checked
        ))
        # Turned off: no splitting call.
        prompts.clear()
        self._run_model(ask_model, focus_claims=False)
        self.assertFalse(
            any("citing several references" in p for p in prompts)
        )

    def test_second_look_reads_more_passages(self) -> None:
        # The cited paper has ten passages; the answer is in the last.
        self.chunks[1:] = [
            chunk(f"b{n}", f"Passage {n} about brain graphs and networks.\n",
                  path="braph.md", line=n)
            for n in range(1, 10)
        ] + [chunk("b10", "BRAPH implements these graph measures.\n",
                   path="braph.md", line=10)]
        self.chunks[1] = chunk("b1", BRAPH, path="braph.md")
        prompts: list[str] = []

        def ask_model(system: str, prompt: str, tokens: object) -> str:
            prompts.append(prompt)
            if "BRAPH implements these graph measures" in prompt:
                return ("VERDICT: supported\nQUOTE: BRAPH implements these "
                        "graph measures.\nCOMMENT: Stated.")
            return "VERDICT: not supported\nQUOTE: NONE\nCOMMENT: Absent."

        result, _ = self._run_model(
            ask_model, focus_claims=False, passages=6, retry_passages=8,
        )
        supported = [
            item for item in result.summary["suitability"]
            if item["verdict"] == "supported"
        ]
        self.assertEqual(len(supported), 2)
        self.assertIn("second, wider reading", "\n".join(
            (self.root / result.summary["report"]).read_text(
                encoding="utf-8").splitlines()
        ))
        # The accepted second look must be reconstructable from the trace.
        result, context = self._run_model(
            ask_model, focus_claims=False, passages=6, retry_passages=8,
        )
        records = [
            event.kwargs["data"]
            for event in context.trace.emit.call_args_list
            if event.args[0] == "tool.reference_check.claim"
        ]
        traced = [
            entry for entry in records
            if entry["quote_passage_id"] == "b10"
        ]
        self.assertEqual(len(traced), 2)
        for entry in traced:
            ids = {passage["id"] for passage in entry["passages"]}
            self.assertIn("b10", ids)
            self.assertEqual(entry["verdict_stage"], "second_look")
            self.assertEqual(entry["readings"][-1]["stage"], "second_look")
            self.assertIn("b10", entry["readings"][-1]["passage_ids"])
            self.assertEqual(entry["model_calls"], 2)
        usage = result.summary["model_calls"]
        self.assertEqual(usage["focusing"], 0)
        self.assertEqual(usage["initial"], 2)
        self.assertEqual(usage["second_look"], 2)
        self.assertEqual(usage["total"], context.ask_model.call_count)
        plan = context.confirm.call_args.args[0]
        self.assertEqual(plan.batches_to_run, 4)
        self.assertGreater(plan.estimated_seconds, plan.quick_seconds / 2)
        # Without the second look, both stay not supported.
        result, _ = self._run_model(
            ask_model, focus_claims=False, passages=6, retry_passages=0,
        )
        self.assertFalse(any(
            item["verdict"] == "supported"
            for item in result.summary["suitability"]
        ))

    def test_second_look_quote_decides_rated_or_to_check(self) -> None:
        """A recovered verdict keeps its own quote check (issue 133)."""

        self.chunks[1:] = [
            chunk(f"b{n}", f"Passage {n} about brain graphs and networks.\n",
                  path="braph.md", line=n)
            for n in range(1, 10)
        ] + [chunk("b10", "BRAPH implements these graph measures.\n",
                   path="braph.md", line=10)]
        self.chunks[1] = chunk("b1", BRAPH, path="braph.md")
        for quote, unconfirmed in (
            ("BRAPH implements these graph measures.", False),
            ("BRAPH computes every measure of every graph.", True),
        ):
            with self.subTest(quote=quote):

                def ask_model(system: str, prompt: str, tokens: object,
                              quote: str = quote) -> str:
                    if "BRAPH implements these graph measures" in prompt:
                        return (f"VERDICT: supported\nQUOTE: {quote}\n"
                                "COMMENT: Stated.")
                    return ("VERDICT: not supported\nQUOTE: NONE\n"
                            "COMMENT: Absent.")

                result, _ = self._run_model(
                    ask_model, focus_claims=False, passages=6,
                    retry_passages=8,
                )
                # The model's verdict is kept in either case.
                self.assertEqual(result.summary["verdicts"], {"supported": 2})
                rows = result.summary["suitability"]
                self.assertEqual(
                    [row["unconfirmed"] for row in rows], [unconfirmed] * 2
                )
                self.assertEqual(
                    result.summary["unconfirmed"], 2 if unconfirmed else 0
                )
                report = (self.root / result.summary["report"]).read_text(
                    encoding="utf-8"
                )
                if unconfirmed:
                    self.assertEqual(
                        [row["stars"] for row in rows], [None, None]
                    )
                    self.assertIn("**2 claims checked:** 2 to check",
                                  result.answer)
                    self.assertIn("*To check: judged supported",
                                  result.answer)
                    self.assertIn(
                        "**Verdict:** supported · quote not found · "
                        "☆☆☆☆☆ (unrated) · to check", report,
                    )
                else:
                    self.assertTrue(all(row["stars"] for row in rows))
                    self.assertIn("**2 claims checked:** 2 supported",
                                  result.answer)
                    self.assertNotIn("to check", result.answer)
                    self.assertIn(
                        "**Verdict:** supported · quote found · ★", report
                    )


if __name__ == "__main__":
    unittest.main()
