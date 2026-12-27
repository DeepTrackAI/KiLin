"""Execute the trace tutorial against real workspace and diagnostic files.

Native model loading, vector calculation and token streaming use deterministic
stand-ins. Source preparation, indexing, RAG, conversation checkpointing,
trace publication and notebook readers use the production implementation.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import kilin
from kilin import embeddings, rag
from kilin.conversation_format import validate_conversation_payload
from tests.kilin._llm_fakes import fake_llm


ROOT = Path(__file__).resolve().parents[1]
_RAW = "  Memory capacity quantifies memory in dynamical systems [1].\n"


class TestTraceTutorial(unittest.TestCase):
    """Exercise the notebook with real project and conversation traces."""

    def test_trace_notebook_reads_the_correct_files(self):
        notebook = json.loads((
            ROOT / "tutorials/160_logging_trace.ipynb"
        ).read_text(encoding="utf-8"))
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            root = Path(directory).resolve()
            fixture = Path("tests/fixtures/pdfs/mijalkov25computational.pdf")
            paper = root / fixture
            paper.parent.mkdir(parents=True)
            shutil.copyfile(ROOT / fixture, paper)
            model = root / "embedding-model"
            model.mkdir()
            (model / "model.safetensors").write_bytes(b"fixture")
            namespace = {"root": root, "Path": Path}
            display = Mock()
            notebook_display = SimpleNamespace(
                HTML=str, Markdown=str, display=display,
            )
            native = Mock()
            native.stream_generate.side_effect = lambda *args, **kwargs: (
                iter((SimpleNamespace(text=_RAW, token=70,
                                      finish_reason=None),
                      SimpleNamespace(text="", token=99,
                                      finish_reason="stop")))
            )
            sampling = Mock()
            sampling.make_logits_processors.return_value = []
            # The answer is sampled, so its seed is set in MLX first.
            modules = {"mlx_lm": native, "mlx_lm.sample_utils": sampling,
                       "mlx.core": Mock()}

            def load_embedding(session, source):
                """Supply a tokenizer without touching the model cache."""
                session._model = object()
                session._tokenizer = Mock()
                session._tokenizer.encode.side_effect = (
                    lambda text, **kwargs: list(range(len(text.split())))
                )
                session.device = "fixture"

            def embed(session, texts, **kwargs):
                """Return stable vectors while retaining real trace writers."""
                session._last_embedding_input_token_counts = [
                    len(text.split()) for text in texts
                ]
                return [[1.0, 0.0] for text in texts]

            def load_llm(model_id, **options):
                """Keep the real LLM boundary and replace native execution."""
                self.assertFalse(options.pop("allow_download"))
                llm = fake_llm(model_id, **options)
                tokenizer = llm._runtime.tokenizer
                tokenizer.eos_token_id = 99
                tokenizer.apply_chat_template.side_effect = (
                    lambda messages, tokenize, **kwargs:
                    [4, 5, 6] if tokenize else json.dumps(messages)
                )
                tokenizer.encode.side_effect = (
                    lambda text, **kwargs: list(range(len(text.split())))
                )
                llm._runtime._cjk_token_ids = ()
                return llm

            with (
                patch.dict(os.environ, {"XDG_CACHE_HOME": str(root / "xdg")}),
                patch.dict(sys.modules, {"IPython.display": notebook_display}),
                patch.object(kilin, "choose_backend", return_value="mlx"),
                patch.object(rag, "choose_backend", return_value="mlx"),
                patch.object(embeddings, "choose_backend", return_value="mlx"),
                patch.object(embeddings, "_model_source",
                             return_value=str(model)),
                patch.object(embeddings.EmbeddingSession, "_load_mlx",
                             new=load_embedding),
                patch.object(embeddings.EmbeddingSession, "_embed_mlx",
                             new=embed),
                patch.object(embeddings.EmbeddingSession,
                             "_clear_backend_cache"),
                patch.object(rag, "create_llm", side_effect=load_llm),
                patch("kilin.retrievals.source_cards.generation.create_llm",
                      side_effect=load_llm),
                patch("kilin.llm._backends.import_module",
                      side_effect=modules.__getitem__),
            ):
                try:
                    for cell in notebook["cells"]:
                        if (cell["cell_type"] != "code" or cell["id"] in {
                            "49268919fbad", "10bcd9b83657", "fc93769d3c5d",
                        }):
                            continue
                        with self.subTest(cell=cell["id"]):
                            exec(compile("".join(cell["source"]),
                                         cell["id"], "exec"), namespace)
                finally:
                    self._close_notebook(namespace)

            project_path = namespace["project_trace_path"]
            conversation_path = namespace["conversation_trace_path"]
            self.assertNotEqual(project_path, conversation_path)
            self.assertEqual(project_path.parent, conversation_path.parent)
            self.assertEqual(project_path.name, "project.json")
            self.assertTrue((project_path.parent / ".sequence.json").is_file())
            read = namespace["read_trace"]
            project = read(project_path)
            conversation = read(conversation_path)
            self.assertEqual(project["trace_scope"], "project")
            self.assertEqual(conversation["trace_scope"], "conversation")
            for payload in (project, conversation):
                self.assertEqual(payload["sequence_scope"], "project")
                self.assertFalse(payload["trace_incomplete"])
            for prefix in ("02_project", "03_sources", "04_indexing"):
                key, session = namespace["named_session"](project_path,
                                                         prefix)
                self.assertTrue(session["operations"])
                self.assertIsNotNone(namespace["trace_line"](project_path,
                                                             key))
                with self.assertRaises(KeyError):
                    namespace["named_session"](conversation_path, prefix)
            turn_key, turn = namespace["latest_turn"](conversation_path)
            self.assertEqual(turn_key, "turn_0001")
            stages = turn["stages"]
            self.assertEqual(list(stages), [
                "01_question", "02_embedding", "03_retrieval",
                "04_llm_input", "05_generation",
            ])
            operations = {
                op["event"]["event_type"]: op
                for stage in stages.values()
                for op in stage["operations"].values()
            }
            recorded = operations["llm.call.output"]
            self.assertEqual(recorded["details"]["outcome"], "returned")
            call_id = recorded["details"]["call_id"]
            for event in ("llm.call.input", "llm.call.started",
                          "llm.call.output.tokens"):
                self.assertEqual(operations[event]["details"]["call_id"],
                                 call_id)
            self.assertEqual(recorded["exact_content"][
                "02_raw_generated_text"]["value"], _RAW)
            self.assertEqual(recorded["exact_content"][
                "01_generated_answer"]["value"], _RAW.strip())
            self.assertEqual(operations["llm.call.output.tokens"][
                "exact_content"]["01_output_token_ids"]["value"], [70, 99])
            state = validate_conversation_payload(conversation)
            self.assertEqual(len(state["turns"]), 1)
            evidence = state["turns"][0]["evidence"]
            self.assertTrue(evidence)
            shown = [str(call.args[0]) for call in display.mock_calls
                     if call.args]
            for item in evidence:
                place = (f"page {item['page']}, lines "
                         f"{item['start_line']}-{item['end_line']}")
                self.assertTrue(any(place in text for text in shown), place)
            # The text names these operations: the card of the paper, the
            # seed of the question, and its prompt.
            _, runtime = namespace["named_session"](project_path,
                                                    "06_runtime")
            for names, wanted in (
                (runtime["operations"],
                 ("llm_call_input", "llm_call_output")),
                (stages["01_question"]["operations"],
                 ("turn_seed_resolved", "generation_input_prepared")),
            ):
                for name in wanted:
                    self.assertTrue(any(key.endswith(name) for key in names))
            self.assertEqual(paper.read_bytes(), (ROOT / fixture).read_bytes())
            self.assertTrue(display.called)

    @staticmethod
    def _close_notebook(namespace):
        """Release owned resources if a notebook cell raises early."""
        try:
            if "session" in namespace:
                namespace["session"].close()
        finally:
            if "project_trace" in namespace:
                namespace["project_trace"].close()
