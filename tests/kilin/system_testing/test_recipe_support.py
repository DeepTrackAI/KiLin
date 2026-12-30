"""Verify the steps and checks that recipes have in common, without models.

Small recorder doubles and trace fixtures stand for a recording. They state
their own expectations: nothing is calculated with the code under test. An
error must stop a recipe, and what was not observed must not count as seen.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from kilin.llm import GenerationSettings
from kilin.llm._backends import MLXBackend, TorchBackend
from kilin.system_testing.recipe_support import (
    accept_prompts, answer_call, ask_report, assert_profile,
    check_call_settings, check_generation_defaults, check_report,
    check_router_calls, context_budget_probe, edit_organization,
    model_settings_request, new_chat, note_prompts, relation, role,
    source_hashes,
)


def _event(name, sequence, **details):
    """Construct a chronological trace event."""
    return SimpleNamespace(name=name, sequence=sequence, details=details)


def _operation(*events):
    """Offer events by their name, like a recorded question."""
    return SimpleNamespace(matching=lambda name: [
        item for item in events if item.name == name])


class ProjectFixture(unittest.TestCase):

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.recorder = SimpleNamespace(directory=self.root)


class TestReports(ProjectFixture):

    def _turn(self, path, **changes):
        """Build the saved result of a tool that writes a report."""
        return SimpleNamespace(parameters={"tool": {
            "name": "generate_paper_summary", "saved": path,
            "template": "technical_summary", "valid": True,
            "status": "completed", **changes}})

    def _saved(self, name="first.md"):
        path = self.root / "outputs" / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("A report of this test.\n", encoding="utf-8")
        return path

    def _check(self, turn, label="Q01"):
        return check_report(self.recorder, turn, label, "technical_summary")

    def test_partial_report_cannot_be_overwritten_unnoticed(self):
        path = self._saved()
        notes = self._check(self._turn(
            "outputs/first.md", status="partial", valid=False))
        self.assertTrue(any(note.startswith("REVIEW:") for note in notes))
        self.assertIn("outputs/first.md",
                      self.recorder._checked_report_files)
        path.write_text("Overwritten by a later question.\n",
                        encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "prior output was changed"):
            self._check(self._turn(None), "Q02")

    def test_missing_pdf_does_not_leave_the_markdown_unprotected(self):
        self._saved()
        notes = self._check(self._turn(
            "outputs/first.md", saved_pdf="outputs/absent.pdf"))
        self.assertTrue(any("PDF is missing" in note for note in notes))
        self.assertEqual(set(self.recorder._checked_report_files),
                         {"outputs/first.md"})

    def test_earlier_file_does_not_stand_for_a_missing_report(self):
        self._saved()
        notes = self._check(SimpleNamespace(parameters={}), "Q02")
        self.assertTrue(notes)
        self.assertTrue(all(note.startswith("REVIEW:") for note in notes))
        self.assertEqual(self.recorder._checked_report_files, {})

    def test_one_file_does_not_count_as_two_reports(self):
        self._saved()
        turn = self._turn("outputs/first.md")
        self._check(turn)
        with self.assertRaisesRegex(RuntimeError, "reused an earlier path"):
            self._check(turn, "Q02")

    def test_paths_outside_the_outputs_are_not_followed(self):
        self._saved()
        for path in ("../outside.md", "/outside.md", "sources/first.md",
                     "outputs/../outside.md", "outputs\\first.md"):
            with self.subTest(path=path):
                notes = self._check(self._turn(path))
                self.assertTrue(any(
                    note.startswith("REVIEW:") for note in notes))
                self.assertEqual(self.recorder._checked_report_files, {})

    def test_link_does_not_stand_for_a_report(self):
        outside = self.root / "private.txt"
        outside.write_text("Unrelated file.\n", encoding="utf-8")
        (self.root / "outputs").mkdir()
        try:
            (self.root / "outputs" / "first.md").symlink_to(outside)
        except (NotImplementedError, OSError) as error:
            self.skipTest(f"File links are unavailable: {error}")
        notes = self._check(self._turn("outputs/first.md"))
        self.assertTrue(any(note.startswith("REVIEW:") for note in notes))
        self.assertEqual(self.recorder._checked_report_files, {})

    def test_removed_report_is_an_error(self):
        path = self._saved()
        self._check(self._turn("outputs/first.md"))
        path.unlink()
        with self.assertRaisesRegex(RuntimeError, "prior output was changed"):
            self._check(self._turn(None), "Q02")


class TestReportWarnings(ProjectFixture):

    question = ("The report has the following validation warnings:\n\n"
                "• Synthetic warning\n\n"
                "Save the report despite these warnings?")

    def setUp(self):
        super().setUp()
        (self.root / "outputs").mkdir()
        (self.root / "outputs" / "draft.md").write_text(
            "# Draft\n\n*Validation warning: saved with user approval.*\n\n"
            "- Synthetic warning\n", encoding="utf-8")
        self.commands = []
        self.recorder = SimpleNamespace(
            prompt=None, options={}, responses=[], coverage=[],
            directory=self.root,
            engine=SimpleNamespace(read_command=self._native),
            ask=self._ask)
        self.native = self.recorder.engine.read_command
        self.asked, self.choices = self.question, ["Save report anyway"]

    def _native(self):
        """Give only an answer that the recipe has named before."""
        if self.recorder.options.get(self.question) != "Save report anyway":
            raise RuntimeError("Unapproved choice")
        self.commands.append("option:0")
        return {"action": "plan_choice", "choice": "option:0"}

    def _ask(self, *args, **options):
        """Ask what to do with the warnings, like the tool."""
        self.recorder.prompt = ("choice", {
            "question": self.asked, "options": self.choices})
        self.recorder.engine.read_command()
        return SimpleNamespace(parameters={"tool": {
            "name": "generate_paper_summary", "status": "partial",
            "reason": "report_validation", "valid": False,
            "validation_override": True, "problems": ["Synthetic warning"],
            "saved": "outputs/draft.md"}})

    def test_warnings_are_approved_only_where_the_recipe_says_so(self):
        ask_report(self.recorder, "Q07", "Report", approve_warning=True)
        self.assertEqual(self.commands, ["option:0"])
        self.assertIn("partial report and warnings preserved",
                      self.recorder.coverage[0])
        # An option that is left over from before does not approve either.
        with self.assertRaisesRegex(RuntimeError, "Unapproved choice"):
            ask_report(self.recorder, "Q08", "Report")
        self.assertEqual(len(self.commands), 1)
        self.assertEqual(self.recorder.engine.read_command, self.native)

    def test_other_question_is_not_approved(self):
        self.asked, self.choices = "Authorize network access?", ["Allow"]
        with self.assertRaisesRegex(RuntimeError, "Unapproved choice"):
            ask_report(self.recorder, "Q01", "Report", approve_warning=True)
        self.assertEqual(self.recorder.engine.read_command, self.native)

    def test_report_without_a_warning_is_noted(self):
        self.recorder.ask = lambda *args, **options: SimpleNamespace(
            parameters={})
        ask_report(self.recorder, "Q07", "Report", approve_warning=True)
        self.assertEqual(self.recorder.coverage, [
            "REVIEW: Q07: expected approvable warning not exercised."])

    def test_policy_has_to_be_explicit(self):
        with self.assertRaisesRegex(ValueError, "must be explicit"):
            ask_report(self.recorder, "Q07", "Report", approve_warning=1)


class TestOrganization(ProjectFixture):

    def _recorder(self, *, error=None, mismatched=False):
        """Answer the commands, and keep them in their order."""
        recorder = SimpleNamespace(
            directory=self.root, request_id=0, events=[], requests=[],
            engine=SimpleNamespace(source_organization=Mock()))

        def call(method, request, **options):
            recorder.requests.append(request)
            response = {
                "event": "source_organization",
                "request_id": request["request_id"] + int(mismatched),
                "inspection": {"revision": 4, "sha256": "live-state"}}
            if request["operation"] == "preview":
                response["preview_id"] = "fresh-opaque-token"
            if request["operation"] == "apply" and error:
                response["refresh_error"] = error
            recorder.events = [response]

        recorder.call = call
        return recorder

    def test_change_uses_the_present_revision_and_its_own_preview(self):
        recorder = self._recorder()
        edit_organization(recorder, [role("paper.md", "paper")])
        inspect, preview, apply = recorder.requests
        self.assertEqual([request["request_id"]
                          for request in recorder.requests], [1, 2, 3])
        self.assertEqual(inspect["operation"], "inspect")
        self.assertEqual((preview["revision"], preview["sha256"]),
                         (4, "live-state"))
        self.assertEqual(preview["edits"], [
            {"kind": "role", "path": "paper.md", "role": "paper"}])
        self.assertEqual(apply["preview_id"], "fresh-opaque-token")
        self.assertEqual({request["project"]
                          for request in recorder.requests},
                         {str(self.root)})

    def test_failed_refresh_stops_the_recipe(self):
        with self.assertRaisesRegex(RuntimeError, "index refresh failed"):
            edit_organization(self._recorder(error="index refresh failed"))

    def test_answer_to_another_command_stops_the_recipe(self):
        recorder = self._recorder(mismatched=True)
        with self.assertRaisesRegex(RuntimeError, "semantic response"):
            edit_organization(recorder)
        self.assertEqual(len(recorder.requests), 1)

    def test_relation_names_the_dependent_file_first(self):
        self.assertEqual(relation("si.md", "paper.md", action="unlink"), {
            "kind": "relation", "source": "si.md", "target": "paper.md",
            "relation": "attached_to", "action": "unlink"})


class TestRecording(ProjectFixture):

    def test_new_chat_must_be_another_one(self):
        recorder = SimpleNamespace(
            active_id=lambda: "same", call=Mock(),
            engine=SimpleNamespace(
                create_conversation=Mock(), rename_conversation=Mock(),
                session=SimpleNamespace(turns=[])))
        with self.assertRaisesRegex(RuntimeError, "did not start empty"):
            new_chat(recorder, "Another chat")

    def test_local_prompts_are_accepted_and_listed(self):
        recorder = SimpleNamespace(prompt=None, plans={}, options={},
                                   engine=SimpleNamespace())
        recorder.read_command = lambda: (
            dict(recorder.plans), dict(recorder.options))
        accept_prompts(recorder)
        read = recorder.engine.read_command
        recorder.prompt = ("plan", {"tool": "find_fact"})
        self.assertEqual(read(), ({"find_fact": "continue"}, {}))
        recorder.prompt = ("choice", {"question": "Which file?",
                                      "options": ["a.md", "b.md"]})
        self.assertEqual(read()[1], {"Which file?": "a.md"})
        recorder.results = [
            {"id": "Q01", "responses": []},
            {"id": "Q02", "responses": [("plan", "find_fact", "continue")]}]
        self.assertEqual(note_prompts(recorder), [
            'Q02: plan "find_fact" was answered with "continue".'])

    def test_every_source_file_is_fingerprinted(self):
        folder = self.root / "sources" / "deep"
        folder.mkdir(parents=True)
        (folder / "a.txt").write_bytes(b"abc")
        self.assertEqual(source_hashes(self.root), {
            "deep/a.txt": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb4"
                          "10ff61f20015ad"})


class TestCallSettings(unittest.TestCase):

    def _input(self, temperature=0.6):
        """Describe a call with four saved settings."""
        saved = {"top_p": 0.85, "seed": 42, "repetition_penalty": 1.07,
                 "repetition_context_size": 24}
        data = {
            "backend": "mlx", "thinking": False,
            "resolved_generation": {
                "temperature": temperature, "thinking": False, **saved},
            "generation": {
                "temperature": temperature, "sampling": temperature > 0,
                "repetition_penalty": 1.07, "repetition_context_size": 24},
            "generation_provenance": {
                "inherit_sampling": True, "sampling_mode": False,
                "saved_override_keys": list(saved),
                "sources": dict.fromkeys(saved, "project_override"),
                "standard_temperature": temperature}}
        if temperature > 0:
            data["generation"].update(top_p=0.85, seed=42)
        return data, saved

    def test_only_settings_with_an_effect_reach_the_backend(self):
        for temperature in (0.0, 0.6):
            with self.subTest(temperature=temperature):
                data, saved = self._input(temperature)
                options = {"thinking": False, "temperature": temperature,
                           "overrides": saved}
                check_call_settings(data, standard=temperature, **options)
                wrong = deepcopy(data)
                wrong["generation"].pop("repetition_penalty")
                with self.assertRaisesRegex(
                        RuntimeError, "native parameter activation"):
                    check_call_settings(wrong, **options)
                wrong = deepcopy(data)
                wrong["generation_provenance"]["sources"]["seed"] = "model"
                with self.assertRaisesRegex(
                        RuntimeError, "Missing resolved override"):
                    check_call_settings(wrong, **options)

    def test_seed_without_an_effect_must_not_look_applied(self):
        data, saved = self._input(0.0)
        data["generation"]["seed"] = 42
        with self.assertRaisesRegex(
                RuntimeError, "native parameter activation"):
            check_call_settings(data, thinking=False, temperature=0.0,
                                overrides=saved)

    def test_answer_is_told_from_routing_and_title(self):
        router = _event("llm.call.input", 1, call_id="router")
        prepared = _event("generation.input.prepared", 3)
        answer = _event("llm.call.input", 4, call_id="answer",
                        generation_provenance={"inherit_sampling": True})
        side = _event("llm.call.input", 5, call_id="side",
                      generation_provenance={"inherit_sampling": False})
        output = _event("llm.call.output", 6, call_id="answer")
        wrong = _event("llm.call.output", 7, call_id="side")
        self.assertEqual(answer_call(_operation(
            router, prepared, answer, side, output, wrong)),
            (answer, output))
        with self.assertRaisesRegex(RuntimeError, "ordinary call output"):
            answer_call(_operation(prepared, answer, side, wrong))

    def test_routing_must_not_use_the_settings_of_the_answers(self):
        recorder = SimpleNamespace(coverage=[])
        data, _ = self._input(0.0)
        start = _event("intent.classification.started", 1)
        end = _event("intent.classification.completed", 3)

        def check():
            check_router_calls(recorder, [_operation(
                start, _event("llm.call.input", 2, **data), end)])

        # Temperature zero alone does not show that they are independent.
        with self.assertRaisesRegex(RuntimeError, "Router inherited"):
            check()
        data["generation_provenance"] = {
            "inherit_sampling": False, "sources": {"temperature": "call"}}
        check()
        check_router_calls(recorder, [])
        self.assertEqual(recorder.coverage, [
            "Independent router calls checked: 1.",
            "REVIEW: No native router call observed."])

    def test_saved_settings_of_both_modes(self):
        profile = SimpleNamespace(temperature=0.2, thinking_temperature=1.0,
                                  thinking=False, max_new_tokens=None)
        recorder = SimpleNamespace(engine=SimpleNamespace(
            session=SimpleNamespace(project=SimpleNamespace(
                profile=profile))))
        assert_profile(recorder, 0.2, 1.0, False, None)
        with self.assertRaisesRegex(RuntimeError, "saved generation"):
            assert_profile(recorder, 0.2, 0.2, False, None)


class TestModelSettings(ProjectFixture):

    def test_editor_does_not_change_the_active_model(self):
        for fault, message in ((None, None),
                               ("stale", "settings response"),
                               ("switch", "active runtime")):
            with self.subTest(fault=fault):
                chat = SimpleNamespace(llm=object())
                session = SimpleNamespace(
                    chat_session=chat, project=SimpleNamespace(
                        profile=SimpleNamespace(
                            answer_settings=lambda: {"thinking": False})))
                recorder = SimpleNamespace(
                    directory=self.root, request_id=0, events=[],
                    engine=SimpleNamespace(
                        session=session, model_generation_settings=Mock()))

                def call(method, request, *, expected, fault=fault,
                         chat=chat, recorder=recorder):
                    response = {**request, "event": expected, "saved": True}
                    if fault == "stale":
                        response["request_id"] -= 1
                    if fault == "switch":
                        chat.llm = object()
                    recorder.events = [response]

                recorder.call = call

                def save(recorder=recorder):
                    return model_settings_request(
                        recorder, "group/unloaded", "mlx", False,
                        operation="save", changes={"seed": str(2**63 - 1)})

                if fault is None:
                    self.assertIs(save()["saved"], True)
                else:
                    with self.assertRaisesRegex(RuntimeError, message):
                        save()

    def test_size_of_the_context_is_read_without_generating(self):
        for backend, config, args, expected, origin in (
                ("mlx", {"max_position_embeddings": 512,
                         "text_config": {"max_seq_len": 256}}, {}, 256,
                 "mlx_config.text_config.max_seq_len"),
                ("mlx", {"sliding_window": 128}, {"n_positions": 1024}, 1024,
                 "model.args.n_positions"),
                ("torch", {"text_config": {"n_positions": 256},
                           "max_position_embeddings": 512}, {}, 256,
                 "model.config.text_config.n_positions"),
                ("torch", {"max_position_embeddings": True,
                           "sliding_window": 512}, {}, None, None),
                ("mlx", {"rope_scaling": {"factor": 4}}, {}, None, None)):
            with self.subTest(backend=backend, config=config):
                adapter = MLXBackend if backend == "mlx" else TorchBackend
                runtime = adapter(model_id="group/model")
                runtime.mlx_config = config if backend == "mlx" else None
                runtime.model = SimpleNamespace(
                    config=config, args=SimpleNamespace(**args))
                runtime.generate = Mock()
                llm = SimpleNamespace(
                    backend=backend, _runtime=runtime,
                    settings=GenerationSettings(),
                    validate_generation=Mock())
                capacity, source = context_budget_probe(llm)
                self.assertEqual(capacity, expected)
                accepted = llm.validate_generation.call_args.args[0]
                if expected is None:
                    self.assertIn("explicit maximum output-token limit",
                                  source)
                    self.assertEqual(accepted.max_new_tokens, 8)
                else:
                    self.assertEqual(source, origin)
                    self.assertEqual(accepted.max_new_tokens, capacity + 1)
                runtime.generate.assert_not_called()
                self.assertIsNone(llm.settings.max_new_tokens)


class TestGenerationDefaults(unittest.TestCase):

    def _fixture(self, limit):
        """Describe a call with a setting that KíLín recommends."""
        budget = 100 - 20 if limit is None else limit
        data = {
            "model_id": "group/model", "backend": "mlx", "thinking": False,
            "resolved_revision": "a" * 40, "input_token_count": 20,
            "generation_provenance": {
                "implementation": "example.Family",
                "selection_reason": "matched",
                "thinking_capability": "controllable",
                "inherit_sampling": True, "sampling_mode": False,
                "saved_override_keys": [],
                "native_temperature_override": None,
                "standard_temperature": 0.4,
                "standard_temperature_source": "project",
                "sources": {"top_k": "family_profile",
                            "top_p": "model_native",
                            "temperature": "project",
                            "seed": "backend_default"}},
            "requested_generation": {
                "thinking": False, "temperature": 0.5,
                "max_new_tokens": limit},
            "resolved_generation": {
                "thinking": False, "temperature": 0.5,
                "max_new_tokens": budget, "top_p": 0.8, "top_k": 20,
                "seed": None},
            "generation": {
                "sampling": True, "temperature": 0.5,
                "max_new_tokens": budget, "top_p": 0.8, "top_k": 20}}
        output = {
            "model_id": "group/model", "input_token_count": 20,
            "output_token_count": min(8, budget),
            "output_token_count_source": "generated_tokens",
            "finish_reason": "stop", "thinking_observed": False}

        def parameter(name, kind, effective, recommended, source, active):
            return {"name": name, "kind": kind, "effective": effective,
                    "recommended": recommended, "source": source,
                    "active": active, "supported": True,
                    "overridden": False, "error": None}

        preview = {
            "model_id": "group/model", "backend": "mlx", "thinking": False,
            "loaded": True, "standard_temperature": 0.4,
            "revision": "a" * 40, "implementation": "example.Family",
            "selection_reason": "matched",
            "thinking_capability": "controllable",
            "parameters": [
                parameter("native_temperature", "number", 0.5, 0.7,
                          "project", True),
                parameter("top_k", "integer", "20", "20", "family_profile",
                          True),
                parameter("top_p", "number", 0.8, 0.8, "model_native", True),
                parameter("seed", "integer", None, None, "backend_default",
                          False)]}
        return data, output, preview

    def _check(self, data, output, preview, limit=None, completion=None,
               capacity=100):
        check_generation_defaults(
            data, output, preview, model="group/model", backend="mlx",
            thinking=False, limit=limit, capacity=capacity, standard=0.4,
            completion=completion or {},
            profile_recommendations={"top_k": 20})

    def test_auto_leaves_what_the_prompt_does_not_need(self):
        for limit in (None, 8, 128, 2048):
            with self.subTest(limit=limit):
                data, output, preview = self._fixture(limit)
                self._check(data, output, preview, limit)
                if limit is not None:
                    self._check(data, output, preview, limit, capacity=None)
                data["generation"]["max_new_tokens"] += 1
                with self.assertRaisesRegex(RuntimeError, "token allowance"):
                    self._check(data, output, preview, limit)

    def test_every_wrong_observation_is_refused(self):
        def nested(place, *path, value):
            """Change one value somewhere in a dictionary."""
            for key in path[:-1]:
                place = place[key]
            place[path[-1]] = value

        def recommendation(data, output, preview):
            preview["parameters"][1].update(effective="21", recommended="21")
            data["resolved_generation"]["top_k"] = 21
            data["generation"]["top_k"] = 21

        faults = {
            "model or behavior": (
                lambda d, o, p: nested(o, "model_id", value="group/other"),
                lambda d, o, p: nested(p, "revision", value="b" * 40)),
            "unexpected overrides": (
                lambda d, o, p: nested(
                    d, "generation_provenance", "saved_override_keys",
                    value=["seed"]),
                lambda d, o, p: nested(
                    d, "generation_provenance", "sampling_mode",
                    value=True)),
            "generation settings": (
                lambda d, o, p: nested(
                    d, "generation", "temperature", value=0.7),),
            "resolved default": (
                lambda d, o, p: nested(
                    d, "resolved_generation", "top_k", value=50),),
            "resolved schema": (lambda d, o, p: p["parameters"].pop(),),
            "Profile recommendation": (recommendation,),
            "default provenance": (
                lambda d, o, p: nested(
                    d, "generation_provenance", "sources", "top_k",
                    value="model_native"),),
            "active default": (
                lambda d, o, p: nested(d, "generation", "seed", value=42),),
            "token count exceeds": (
                lambda d, o, p: nested(o, "output_token_count", value=81),),
            "token accounting": (
                lambda d, o, p: nested(o, "input_token_count", value=19),),
            "not kept incomplete": (
                lambda d, o, p: nested(o, "finish_reason",
                                       value="length"),)}
        for message, changes in faults.items():
            for number, change in enumerate(changes):
                with self.subTest(message=message, number=number):
                    data, output, preview = self._fixture(None)
                    change(data, output, preview)
                    with self.assertRaisesRegex(RuntimeError, message):
                        self._check(data, output, preview)
        with self.assertRaisesRegex(RuntimeError, "usable remaining context"):
            self._check(*self._fixture(None), capacity=None)

    def test_answer_that_was_cut_off_counts_as_incomplete(self):
        for reason, saved in (("length", "token_limit"),
                              ("repetition", "repetition")):
            with self.subTest(reason=reason):
                data, output, preview = self._fixture(8)
                output["finish_reason"] = reason
                self._check(data, output, preview, 8,
                            {"status": "incomplete", "reason": saved})
                with self.assertRaisesRegex(RuntimeError,
                                            "not kept incomplete"):
                    self._check(data, output, preview, 8, {
                        "status": "incomplete", "reason": "empty_answer"})
                # What stands before a repetition is shown as an answer.
                partial = {"status": "partial", "reason": saved}
                if reason == "repetition":
                    self._check(data, output, preview, 8, partial)
                    continue
                with self.assertRaisesRegex(RuntimeError,
                                            "not kept incomplete"):
                    self._check(data, output, preview, 8, partial)


if __name__ == "__main__":
    unittest.main()
