"""Run the tutorials on the setup and the models without loading a model.

A test gives a tutorial what it would get from the computer: the result of a
backend, the models in the cache, or the replies of a language model.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch

import kilin

from tests._tutorial_support import run_tutorial, tutorial_root, writing_llm


class TestModelTutorials(unittest.TestCase):
    def setUp(self) -> None:
        """Make a small checkout without any file."""

        self.root = tutorial_root(self.enterContext(TemporaryDirectory()))

    def test_setup(self) -> None:
        with patch(
            "setup.check_setup.check_setup", return_value={"result": 5.0},
        ) as check:
            run = run_tutorial(10, self.root)

        check.assert_called_once_with("auto", a=2, b=3)
        self.assertIn("Checked: 2 + 3 = 5\n", run.output)

    def test_models_are_listed_and_downloaded_only_on_request(self) -> None:
        models = {
            "chat": kilin.DEFAULT_CHAT_MODEL_TORCH,
            "router": kilin.DEFAULT_ROUTER_MODEL_TORCH,
            "embedding": kilin.DEFAULT_EMBEDDING_MODEL_TORCH,
        }
        cached = [{"model_id": models["chat"], "size_bytes": 16_400_000_000}]
        for wanted in ([], ["router", "embedding"]):
            with (
                self.subTest(wanted=wanted),
                patch.object(kilin, "available_models", return_value=cached),
                patch.object(
                    kilin, "model_is_available",
                    side_effect=lambda model: model == models["chat"],
                ),
                patch.object(
                    kilin, "download_model", side_effect="folder of {}".format,
                ) as download,
            ):
                run = run_tutorial(
                    20, self.root,
                    changes={"DOWNLOAD": repr(wanted)} if wanted else None,
                )
                self.assertEqual(run.names["MODELS"], models)
                self.assertEqual(
                    download.mock_calls, [call(models[k]) for k in wanted],
                )
                for purpose, model in models.items():
                    state = "cached" if purpose == "chat" else "missing"
                    self.assertRegex(
                        run.output, rf"(?m)^{purpose} +{state} +{model}$",
                    )
                self.assertEqual(
                    "Download skipped." in run.output, not wanted,
                )

    def test_generation_settings_need_no_model(self) -> None:
        names = run_tutorial(30, self.root).names

        self.assertEqual(names["defaults"].temperature, 0.0)
        self.assertEqual(names["configured"].max_new_tokens, 128)
        self.assertIsNone(names["automatic"].max_new_tokens)
        self.assertIsNone(names["llm"])

    def test_generation_with_a_model(self) -> None:
        run = run_tutorial(
            30, self.root,
            changes={
                "RUN_REAL_MODEL": "True", "RUN_SAMPLING_EXPERIMENTS": "True",
            },
            create_llm=writing_llm(lambda messages, seed: "A short answer."),
        )

        self.assertIn("A short answer.", run.output)
        self.assertIsNone(run.names["llm"])

    def test_a_chat_remembers_its_earlier_messages(self) -> None:
        prompts = []

        def write(messages: list[dict[str, str]], seed: int | None) -> str:
            """Greet the user, then repeat the name."""

            prompts.append(messages)
            return "Hello, Iok-ui!" if len(prompts) == 1 else "Iok-ui"

        with patch.object(kilin, "available_models", return_value=[]):
            run = run_tutorial(
                40, self.root, create_llm=writing_llm(write),
            )

        self.assertEqual(run.names["answer_2"], "Iok-ui")
        self.assertEqual(
            [(item["role"], item["content"]) for item in prompts[1]],
            [
                ("system", "Answer clearly and briefly."),
                ("user", run.names["question_1"]),
                ("assistant", "Hello, Iok-ui!"),
                ("user", run.names["question_2"]),
            ],
        )
        self.assertIsNone(run.names["llm"]._runtime.model)

    def test_a_sweep_is_planned_but_not_run(self) -> None:
        run = run_tutorial(230, self.root)

        self.assertEqual(run.names["planned"], 8)
        self.assertEqual(run.names["BACKEND"], "torch")
        self.assertEqual(
            run.names["OUTPUT"],
            self.root / "sandbox/tutorial_230_generation_sweep",
        )
        self.assertFalse((self.root / "sandbox").exists())

    def test_a_sweep_has_a_new_folder_for_each_run(self) -> None:
        def write(messages: list[dict[str, str]], seed: int | None) -> str:
            """Answer one question right and the other one wrong."""

            right = "23 + 19" in messages[-1]["content"]
            return "<think>Count.</think>" + ("42" if right else "14")

        for name in (
            "tutorial_230_generation_sweep",
            "tutorial_230_generation_sweep_2",
        ):
            run = run_tutorial(
                230, self.root, changes={"RUN_SWEEP": "True"},
                create_llm=writing_llm(write),
            )
            self.assertEqual(run.names["OUTPUT"].name, name)
            for configuration in ("think-06", "think-10"):
                self.assertIn(
                    f"cached, {configuration}: 4 of 4 complete, 0 not run, "
                    "0 repetitions, quality 0.50, ",
                    run.output,
                )
            self.assertNotIn("Not loaded", run.output)

    def test_a_sweep_says_why_a_model_was_not_loaded(self) -> None:
        def create_llm(model_id: str, **_: object) -> object:
            """Fail as a computer without the backend does."""

            raise RuntimeError(f"No backend for {model_id}.")

        run = run_tutorial(
            230, self.root, changes={"RUN_SWEEP": "True"},
            create_llm=create_llm,
        )

        model = kilin.DEFAULT_CHAT_MODEL_TORCH
        self.assertIn(
            f"Status: finished\nNot loaded: cached: No backend for {model}.",
            run.output,
        )
        self.assertIn(
            "0 of 0 complete, 4 not run, 0 repetitions, quality -, "
            "- tokens, - ms",
            run.output,
        )


if __name__ == "__main__":
    unittest.main()
