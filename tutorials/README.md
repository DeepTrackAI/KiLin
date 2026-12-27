
# KíLín tutorials: start here

These notebooks explain the local KíLín assistant from model setup to
retrieval-augmented chat and extensions. They are intended for a source
checkout: they import the local `kilin/` package and the repository's
`setup/notebook.py` helper. Each notebook can be opened independently.

## Before opening a notebook

1. Follow the operating-system setup instructions in the [project README](../README.md).
   Use Python 3.12, as required by `pyproject.toml`.
2. Open the notebook in Jupyter from the project checkout. Select the Python
   interpreter in the checkout's `.venv` as its kernel. The initial setup cells
   check the environment; if they request a kernel switch, switch and rerun.
3. Start with [Tutorial 10](./10_setup.ipynb) to check the computing backend.
   Choose `auto`, `mlx` (Apple Silicon), or `torch` where supported.
4. Cache chat and embedding models deliberately. Model IDs depend on the
   selected backend and may require substantial disk space and memory.
   Tutorial 20 explains inspecting and downloading Hugging Face models.

The `prepare_notebook()` helper may invoke `uv sync` or a platform
setup script to repair missing Python dependencies. That step can
require network access even when model downloads are disabled. Install
dependencies before working offline and review setup commands if
automatic package installation is not acceptable.

The notebooks that load models use `ALLOW_DOWNLOAD = False` by default.
Set it to `True` only when you intend to access the network and download
missing weights. The Hugging Face cache is shared outside the checkout.
An already-cached model may still require a substantial first load.
Tutorials 150 and 160 use the download setting saved in each project
profile: newly created tutorial projects disable downloads, while
reopening an existing project preserves its saved setting.

## Tutorials

- [10 · Setup](./10_setup.ipynb): Check the environment and computation backend without loading a model.
- [20 · Hugging Face models](./20_huggingface_models.ipynb): Inspect the model cache and optionally download the chat, router, and embedding models.
- [30 · Independent LLM generation](./30_llm_generation.ipynb): Inspect parameters without loading weights, optionally generate structured results, compare call overrides, and share a loaded LLM between conversations.
- [40 · Model chat](./40_model_chat.ipynb): Give a loaded LLM to a conversation, exchange messages, and close the borrowing conversation and then the separately owned LLM.
- [50 · Repository files](./50_repository_files.ipynb): Select the files KíLín will read from a repository.
- [60 · Source structure](./60_source_structure.ipynb): Read source files, recognize scanned PDF pages locally, and split structural units into searchable chunks with provenance.
- [70 · Embeddings](./70_embeddings.ipynb): Convert chunks and questions into vectors with an embedding model.
- [80 · Semantic retrieval](./80_semantic_retrieval.ipynb): Rank chunks by similarity in meaning.
- [90 · Lexical retrieval](./90_lexical_retrieval.ipynb): Rank chunks by matching words and identifiers without an embedding model.
- [100 · Code-aware retrieval](./100_code_aware_retrieval.ipynb): Find code through symbols and relationships such as calls and imports.
- [110 · Persistent indexes](./110_persistent_indexes.ipynb): Save retrieval indexes and reuse them when their inputs are unchanged.
- [120 · Hybrid ranking](./120_hybrid_ranking.ipynb): Combine semantic, lexical, and code-aware rankings.
- [130 · Retrieval expansion](./130_context_expansion.ipynb): Add context for explicitly named files, functions, and code relationships.
- [140 · Source cards](./140_source_cards.ipynb): Inspect scientific-paper cards, provenance, independent persistence, and four-channel source-first retrieval without loading a model.
- [150 · Project chat](./150_project_chat.ipynb): Prepare or synchronize a project, explicitly resume a saved conversation, and ask questions with citations.
- [160 · Execution traces](./160_logging_trace.ipynb): Inspect project and conversation traces, exact available generation evidence, call outcomes and timings.
- [170 · Project types](./170_project_types.ipynb): Author and validate a JSON user project type, inspect intent routing, and exercise accepted source roles, relationships and scoped views without a model.
- [180 · Conversation memory](./180_conversation_memory.ipynb): Explore project-local indexing, Save/Like/Dislike, exclusion, branch origins, and verified historical recall using a model-free example.
- [190 · Custom tools](./190_create_custom_tool.ipynb): Explore a paper-summary tool and test a user tool package with the public plugin API.
- [200 · Research-assistant capstone](./200_end_to_end_research_assistant.ipynb): Create a literature project from bundled example notes, evaluate offline retrieval and citations, and optionally run a complete RAG session.
- [210 · Develop project types with an LLM](./210_develop_project_types_with_llm.ipynb): Specify, generate, review, validate, and evaluate a JSON project type using a reproducible reference draft.
- [220 · Develop tools with an LLM](./220_develop_tools_with_llm.ipynb): Generate and test a bounded CSV statistics tool and bind it to a project type using only the public plugin API.
- [230 · Evaluate LLM generation](./230_evaluate_llm_generation.ipynb): Plan independent sampling experiments and optionally measure completion, reliability, quality, cost and seed variability.

## Choose a learning path

| Goal | Recommended notebooks | Model needed? |
|---|---|---|
| Verify setup and inspect model availability | [10](./10_setup.ipynb), [20](./20_huggingface_models.ipynb) | No model loaded |
| Learn local file processing and retrieval without a language model | [50](./50_repository_files.ipynb), [60](./60_source_structure.ipynb), [90](./90_lexical_retrieval.ipynb), [100](./100_code_aware_retrieval.ipynb) | No |
| Inspect LLM settings and explore independent generation | [30](./30_llm_generation.ipynb) | No for settings inspection; chat generation optional |
| Experiment with a local chatbot | [30](./30_llm_generation.ipynb), [40](./40_model_chat.ipynb) | Chat |
| Understand semantic retrieval and persistent indexes | [70](./70_embeddings.ipynb), [80](./80_semantic_retrieval.ipynb), [110](./110_persistent_indexes.ipynb) | Embedding |
| Combine evidence and examine retrieval guarantees | [120](./120_hybrid_ranking.ipynb), [130](./130_context_expansion.ipynb) | Embedding |
| Inspect source-card indexing and source-first retrieval | [140](./140_source_cards.ipynb) | No |
| Use the complete project-question-answering workflow | [150](./150_project_chat.ipynb), [160](./160_logging_trace.ipynb) | Chat and embedding |
| Organize manuscripts, supplements and bibliographies | [170, source organization exercise](./170_project_types.ipynb) | No |
| Configure project behavior and conversation memory | [170](./170_project_types.ipynb), [180](./180_conversation_memory.ipynb) | No for the memory exercise (deterministic stand-in vectors) |
| Design tools for research workflows | [190](./190_create_custom_tool.ipynb) | No for the main example; real-model section optional |
| Apply and verify the complete research workflow | [200](./200_end_to_end_research_assistant.ipynb) | No for the core checks; chat and embedding models optional |
| Develop plugins with an LLM | [210](./210_develop_project_types_with_llm.ipynb), [220](./220_develop_tools_with_llm.ipynb) | No for reference checks; external LLM optional |
| Evaluate generation settings | [30](./30_llm_generation.ipynb), [230](./230_evaluate_llm_generation.ipynb) | No for planning; explicit inference optional |

If you only want an introduction to KíLín as an end user, start with 10,
20, and 150, then try the integrated example in 200. The intermediate
notebooks explain the internals; they are not prerequisites for the GUI
or project chat.

## Where the examples get their data

Most tutorials work with the included `kilin/` Python package. The source
code is itself a realistic, reproducible example repository.
Tutorials 160 and 190 use literature PDFs:

- The complete supplementary article corpus, if available, lives under
  `_si_article_/literature_repo/`, with PDF files under `papers/`.
- Populated `_si_article_/code_repo/` and `_si_article_/literature_repo/`
  are intentionally absent from space-saving source ZIP exports. Their
  contents remain part of the full supplementary materials, not mandatory
  dependencies of the tutorial series.
- When a paper is absent from that corpus, Tutorials 160 and 190 use the
  small PDFs provided in `tests/fixtures/pdfs/`. They tell you which file was
  selected. If neither location exists, the notebook raises an informative
  `FileNotFoundError` instead of silently choosing unrelated documents.

Tutorial 170 creates a new uniquely named demonstration workspace
under `sandbox/` for the source organization exercise. Its fictional files
are generated locally; no model is loaded by this exercise. You can reopen
the resulting project in the GUI to inspect the accepted roles and links.

Tutorial 180 uses fictional saved conversation turns and a deterministic
stand-in embedding model; it does not download weights or call an LLM.
Tutorial 200 instead uses four small, fictional Markdown research notes
from `tutorials/data/200_research_pilot/`. Its deterministic steps work
without a language model; the full RAG run is explicitly opt-in. The
fictional measurements must not be cited as research findings.

Tutorials 210 and 220 use reference JSON, a bounded Python CSV tool, and
fictional input in `tutorials/data/210_220_llm_plugins/`. They are
self-contained; using an external LLM is optional. Structural checks use
a temporary plugin store, and lifecycle and trusted execution checks are
explicitly opt-in.

For a real project, replace the example source directory with your own
existing code or literature folder. The original source files are input;
KíLín's managed state is written to a separate project workspace.

## Runtime cost and data safety

Embedding every chunk of a large repository can be slow. The early semantic
example works with a few source files; the advanced retrieval examples
start from the retrieval package and `rag.py`. Broaden `include_paths`
after checking the smaller examples. Some notebooks use embedding batches
to avoid processing the entire corpus in one model call.

Example workspaces and indexes are created below `sandbox/`, not in the
original source directory. Tutorial 150 creates a new managed mirror by
default. To synchronize an existing mirror, set `RESUME_WORKSPACE` and
select its original source directory. Synchronization may replace local
edits to tracked source copies. Reopening a workspace does not resume its
conversation history. To resume a saved chat, also set
`RESUME_CONVERSATION` to its existing `session.conversation_path` (absolute
or relative to that workspace). Leave it as `None` for a new conversation.

Tutorials 160, 180, 190, and 200 automatically choose a new numbered
workspace if an earlier run exists; they do not
recursively delete an earlier one. Tutorials 210 and 220 create a fresh
draft folder under `sandbox/` and run their optional acceptance tests in a
disposable store. Other tutorials may write to documented paths below
`sandbox/`; inspect these paths before changing them. Do not add
`sandbox/`, Hugging Face model caches, or source PDFs to version control.

Traces may contain prompts, retrieved passages, model output, paths, and
other sensitive information. A trace file may also contain the resumable
conversation record. For audit or replay, retain project and conversation
traces, the shared `.sequence.json` counter, configuration and source files
together. Keep workspaces private and review the
[trace-recording guide](../docs/trace_recording.md) before deleting or
sharing them. Disable detailed tracing in Tutorial 150 if not needed.

## After a tutorial

The model-using notebooks include cleanup cells that close owned resources when
executed successfully. A `ChatSession` borrows an LLM: closing that conversation
does not unload the LLM, so its owner closes it after all chats are finished.
If execution is interrupted before cleanup, run the
applicable cleanup cell explicitly or restart the notebook kernel to release
remaining resources. Saved indexes, project files, generated reports, and
cached model weights are separate from the live model session. Deleting an example workspace discards its
saved outputs and any conversation history in it; do so only intentionally.

The [developer documentation](../docs/README.md) explains the core
architecture, configuration precedence, project data ownership, retrieval,
and extension interfaces in greater detail. The [plugin authoring guide](../docs/PLUGIN_AUTHORING.md)
and [copyable examples](../examples/plugins/README.md) cover managed installation
and testing without modifying the host package. Tutorials do not automatically
install plugins in the regular user store; optional disposable-store tests
stage reviewed examples.
