"""Ask every shipped tool one question, without a language model.

``test__repeatability`` starts this module in processes of their own, each with
another hash seed of Python, which changes the order of sets, and compares what
they print. Project, index, session and tools are the real ones. The model is
replaced by a calculation: a reply depends on the complete prompt and, above
temperature zero, on the seed. Any difference between two runs therefore
changes everything that follows from it.

"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, redirect_stdout
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

from kilin import embeddings, rag
from kilin.answering import RouteDecision
from kilin.llm._backends import BackendResult
from kilin.trace_logging import TraceConfig
from kilin.workspace import prepare_sources_workspace
from tests.kilin._llm_fakes import fake_llm

_SOURCES = {
    "paper_a.md": (
        "# Bleaching of a dye during particle tracking (invented)\n\n"
        "## Abstract\n\nWe followed fluorescent particles for 100 seconds and "
        "measured how fast the dye bleaches.\n\n## Methods\n\nTwelve samples "
        "were recorded with a 532 nm laser. Exposures of 10, 25 and 50 ms "
        "were compared.\n\n## Results\n\nThe signal-to-noise ratio was 3.4 "
        "with 25 ms and 4.6 with 50 ms. Longer exposures bleach the dye "
        "faster (Rossi, 2021).\n\n## Limitations\n\nOnly one dye was tested."
        "\n\n## References\n\nRossi, M. (2021). Photobleaching of common "
        "dyes. Journal of Invented Optics, 12, 34-41.\n"
    ),
    "paper_b.md": (
        "# Photobleaching of common dyes (invented)\n\nM. Rossi, Journal of "
        "Invented Optics, 12, 34-41 (2021)\n\n## Abstract\n\nSix dyes were "
        "exposed to light of the same intensity. All of them bleached.\n\n"
        "## Results\n\nDoubling the exposure time doubled the bleaching for "
        "five of the six dyes.\n\n## Limitations\n\nNo particle moved.\n"
    ),
    "draft.md": (
        "# Draft of our manuscript (invented)\n\nThe particles was tracked "
        "with an exposure of 25 ms. Longer exposures bleach the dye faster "
        "(Rossi, 2021).\n\n## References\n\nRossi, M. (2021). Photobleaching "
        "of common dyes. Journal of Invented Optics, 12, 34-41.\n"
    ),
}
# Tool, intent of the literature type, question, and whether the question
# refers to the answer before it.
_QUESTIONS = (
    ("project_inventory", "project_inventory",
     "What files are in this project?", False),
    ("scan_and_list", "mention_listing",
     "List every mention of the word dye.", False),
    ("filter_results", "refine_results",
     "Keep only the ones about bleaching.", True),
    ("batch_classify", "mention_classification",
     "Classify every mention of the word dye as about bleaching or not.",
     False),
    ("find_passages", "topic_listing",
     "Find the passages about bleaching.", False),
    ("find_fact", "fact_finding",
     "Which signal-to-noise ratio was measured with 25 ms?", False),
    ("show_source", "source_context",
     "Show me the passage you cited and explain what it is about.", True),
    ("batch_review", "document_reading",
     "Read paper_a.md completely. Which limitations does it report?", False),
    ("paper_overview", "paper_overview",
     "Give me an overview of paper_b.md.", False),
    ("suggest_reference", "suggest_reference",
     'Which of our papers supports this sentence: "Longer exposures bleach '
     'the dye faster."', False),
    ("reference_check", "reference_check",
     "Check the references of draft.md.", False),
    ("writing_check", "writing_check",
     "Check the grammar of draft.md.", False),
    ("generate_paper_summary", "research_briefing",
     "Write a research briefing of paper_a.md.", False),
    ("project_summary", "templated_project_report",
     "Write a project overview of all documents.", False),
    ("assistant_guide", "assistant_help",
     "What can you do for me?", False),
)


def _reply(prompt: str, digest: bytes) -> str:
    """Calculate a reply in the form that the prompt asks for.

    Parameters
    ----------
    prompt: str
        Complete prompt of the call.
    digest: bytes
        Hash of everything that may influence the reply.

    Returns
    -------
    str
        Text that the asking tool can use.

    """

    fact = f"The signal is {digest[0]} units, reference {digest.hex()[:8]}."
    passages = re.findall(r"(?m)^\[(\d+)\] ", prompt)
    if "You pick search terms" in prompt:
        names = {"categories": ["about bleaching", "something else"]}
        return json.dumps({"terms": ["dye"], "document": None,
                           **(names if '"categories"' in prompt else {})})
    if "You pick the topic of a search" in prompt:
        return json.dumps({"topic": "bleaching", "document": None,
                           "list": "sentences"})
    if "You pick the themes, topics" in prompt:
        return json.dumps({"themes": ["dye"], "terms": ["dye", "laser"],
                           "topics": ["bleaching", "exposure", "signal"]})
    if "You classify passages" in prompt:
        names = re.findall(r"(?m)^- ([^\n:]+)", prompt)
        return json.dumps([
            {"id": int(n), "category": names[digest[int(n)] % len(names)],
             "reason": "calculated"} for n in passages
        ])
    if re.search(r"(sentence|item) numbers only", prompt):
        numbers = re.findall(r"(?m)^(\d+)\. ", prompt)
        return ", ".join(n for n in numbers if digest[int(n) % 32] % 2) or (
            "NONE")
    if "VERDICT:" in prompt:
        verdicts = ("supported", "partly supported", "background")
        return (f"VERDICT: {verdicts[digest[1] % 3]}\n"
                f"QUOTE: NONE\nCOMMENT: {fact}")
    if "ORIGINAL: <the shortest" in prompt:
        return ("ORIGINAL: was tracked\nSUGGESTION: were tracked\n"
                f"REASON: {fact}" if "was tracked" in prompt else "NONE")
    if re.search(r"Write bullet notes with every fact|Write one line for each "
                 r"finding", prompt):
        return "\n".join(f"- {fact} [{n}]" for n in passages) or "NOTHING"
    if "NOTE 1: <facts" in prompt:
        count = len(set(re.findall(r"NOTE (\d+): <facts", prompt)))
        return "\n".join(f"NOTE {n + 1}: {fact}" for n in range(count))
    length = re.search(r"about (\d+) words|\((\d+)-\d+\s*words\)", prompt)
    if length:
        words = int(length[1] or length[2])
        return " ".join([fact] * (1 + words // len(fact.split())))
    cited = passages or re.findall(r"\[(\d+)\]", prompt)
    return f"{fact[:-1]} [{cited[-1]}]." if cited else fact


def _model(calls: list[dict]) -> object:
    """Return a stand-in for ``create_llm`` that records every call.

    Parameters
    ----------
    calls: list[dict]
        Receives prompt, temperature, seed and reply of each call.

    Returns
    -------
    object
        Factory with the arguments of ``create_llm``.

    """

    prompts: list[str] = []

    def tokenize(messages, tokenize, **_options):
        """Give each prompt a number as its first token."""

        text = "\n\n".join(item["content"] for item in messages)
        if not tokenize:
            return text
        prompts.append(text)
        return [len(prompts) - 1, *[0] * (len(text) // 4)]

    def generate(tokens, settings, call):
        """Calculate the reply from the prompt, and from the seed if any."""

        prompt = prompts[tokens[0]]
        seed = dict(settings.sampling).get("seed")
        sampled = settings.temperature > 0
        digest = sha256(f"{prompt}\0{seed if sampled else ''}".encode())
        text = _reply(prompt, digest.digest())
        call.count(0, len(text) // 4)
        if call.token_callback is not None:
            call.token_callback(text)
        calls.append({"prompt": prompt, "sampled": sampled, "seed": seed,
                      "reply": text})
        return BackendResult(text, "stop", len(text) // 4, "fixture")

    def create(model_id, **options):
        """Keep the real LLM boundary and replace the native execution."""

        options.pop("allow_download")
        llm = fake_llm(model_id, **options)
        runtime = llm._runtime
        size = SimpleNamespace(max_position_embeddings=100_000)
        runtime.model = SimpleNamespace(config=size, args=size)
        runtime.tokenizer.apply_chat_template.side_effect = tokenize
        runtime.tokenizer.encode.side_effect = (
            lambda text, **_options: text.split()
        )
        runtime._cjk_token_ids = ()
        runtime.generate = generate
        return llm

    return create


def _embed(_session, texts, **_options) -> list[list[float]]:
    """Count the words of a text in 64 fields chosen by their hash."""

    vectors = []
    for text in texts:
        vector = [0.01] * 64
        for word in re.findall(r"\w+", text.lower()):
            vector[sha256(word.encode()).digest()[0] % 64] += 1
        vectors.append(vector)
    return vectors


def _load_embedding(session, _source) -> None:
    """Supply a tokenizer without touching the model cache."""

    session._model = object()
    session._tokenizer = Mock()
    session._tokenizer.encode.side_effect = (
        lambda text, **_options: text.split()
    )
    session.device = "fixture"


def _answers(folder: Path, seed: int) -> Iterator[tuple[str, dict]]:
    """Ask all questions in one new project.

    Parameters
    ----------
    folder: pathlib.Path
        Empty folder for sources, project and the stand-in model.
    seed: int
        Seed of every turn.

    Yields
    ------
    tuple[str, dict]
        Tool, and all that must repeat: its model calls, answer and files.

    """

    paths = []
    for name, text in _SOURCES.items():
        paths.append(folder / name)
        paths[-1].write_text(text, encoding="utf-8")
    model = folder / "model"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"fixture")
    project = prepare_sources_workspace(
        paths, "literature", folder / "project",
        settings={"temperature": 0.7, "seed": 1, "allow_download": False},
    )
    calls: list[dict] = []
    with ExitStack() as stack:
        for target, name, changes in (
            (rag, "choose_backend", {"return_value": "mlx"}),
            (rag, "create_llm", {"side_effect": _model(calls)}),
            (embeddings, "choose_backend", {"return_value": "mlx"}),
            (embeddings, "_model_source", {"return_value": str(model)}),
            (embeddings.EmbeddingSession, "_load_mlx",
             {"new": _load_embedding}),
            (embeddings.EmbeddingSession, "_embed_mlx", {"new": _embed}),
            (embeddings.EmbeddingSession, "_clear_backend_cache", {}),
        ):
            stack.enter_context(patch.object(target, name, **changes))
        # Without the trace, which would take most of the time.
        session = rag.RAGSession(project.root, trace=TraceConfig(False))
        stack.callback(session.close)
        for tool, intent, question, follows in _QUESTIONS:
            calls.clear()
            known = set(project.root.glob("outputs/**/*"))
            related = (len(session.turns),) if follows else ()
            route = RouteDecision(
                intent, not follows, related_turn_ids=related,
            )
            with patch.object(rag, "route_question", return_value=route):
                session.ask(
                    question, seed=seed,
                    confirm_callback=lambda _plan: "continue",
                    choice_callback=lambda _question, _options: 0,
                )
            turn = session.turns[-1]
            yield tool, {
                "tool": turn.parameters["tool"]["name"],
                "calls": list(calls),
                "answer": turn.answer.replace(str(folder), "<folder>"),
                "random_choices": turn.parameters["random_choices"],
                "files": {
                    path.name: path.read_text(encoding="utf-8")
                    for path in sorted(project.root.glob("outputs/**/*"))
                    if path.is_file() and path not in known
                },
            }


if __name__ == "__main__":
    # Everything else that is printed must not end up in the result.
    with redirect_stdout(sys.stderr):
        found = dict(_answers(Path(sys.argv[1]), int(sys.argv[2])))
    print(json.dumps(found))
