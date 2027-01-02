"""Shared model-free fixtures for managed source synchronization tests."""

from contextlib import contextmanager, ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from kilin import prepare_sources_workspace, rag
from kilin.trace_logging import TraceConfig
from tests.kilin._rag_support import _session
from tests.kilin.retrievals._support import FakeEmbeddings


@contextmanager
def _prepared(*, tracing=False, type_id="code"):
    """Open a model-free session with two manually added source files."""
    with TemporaryDirectory() as temp, ExitStack() as stack:
        root = Path(temp)
        project = prepare_sources_workspace([], type_id, root / "project")
        a = project.source / "alpha.md"
        b = project.source / "beta.md"
        a.write_text("# Alpha\nThe original diffusion result.\n")
        b.write_text("# Beta\nThe unchanged observation.\n")
        embedding = FakeEmbeddings()
        embedding.model_id = "test-model"
        embedding.model_source = "test-source"
        embedding.count_tokens = lambda text: len(text.split())
        embedding.close = Mock()
        chat = _session().chat_session
        for name, response in (
            ("choose_backend", "mlx"), ("create_llm", chat.llm),
            ("ChatSession", chat), ("EmbeddingSession", embedding),
            ("embedding_model_identity", "a" * 64),
        ):
            stack.enter_context(patch.object(rag, name,
                                             return_value=response))
        session = rag.RAGSession(
            project.root, trace=TraceConfig(enabled=tracing),
        )
        try:
            yield session, embedding, a, b
        finally:
            session.close()
