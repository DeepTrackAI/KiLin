# Code example: grading of both answers

Run: code_example_20261225_215137 (KíLín v0.1.0b3, commit 401b778, default settings: routing model Qwen3-4B, temperature 0.2; 45 questions, all sent to code search). First pass by Claude against `code_questions.json`; to be checked by hand.

Each fact, in the order of the question file: **Y** stated correctly (1), **P** partly (0.5), **N** missing (0). *Core* averages only the core facts (`core_facts`); *All* averages every fact. Without retrieval, a generic statement that matches a specific fact counts as partly stated; a restatement of the question does not. Hedged hypotheticals ("such a function might…") are not counted as errors; statements presented as facts about KíLín are.

| Question | Kind | With retrieval | Core | All | Without retrieval | Core | All | Error with retrieval | Error without |
|---|---|---|---|---|---|---|---|---|---|
| routing | mechanism | Y Y P Y N P | 1.00 | 0.67 | N N N P N N | 0.17 | 0.08 | – | Describes KíLín as an NLP framework for chatbots |
| index_reuse | mechanism | Y Y N Y | 0.67 | 0.75 | P N N N | 0.17 | 0.12 | Says changed sources lead to a rebuild; unchanged files keep their chunks and only changed files are embedded | Invents a timestamp check and FAISS/BM25 indexes |
| index_storage | mechanism | P N Y P Y | 0.67 | 0.60 | N N N N N | 0.00 | 0.00 | – | Invents FAISS/HNSW vector databases |
| strip_thinking_callers | dependency | P P P N | 0.38 | 0.38 | N N N N | 0.00 | 0.00 | Lists summarize_answer as a caller; misses history_messages; cites line ranges instead of evidence numbers | Invents generate_answer in a 'kilt' package |
| hybrid_callers | dependency | P Y N Y | 0.50 | 0.62 | N N N N | 0.00 | 0.00 | – | – |
| citation_check | location | Y N N N | 0.33 | 0.25 | P N N N | 0.17 | 0.12 | – | Says the answer is flagged as an error; invents verify_answer and a 'kilian' module |
| chunking | mechanism | P P Y P P | 0.67 | 0.60 | N N N N N | 0.00 | 0.00 | – | – |
| rank_everything_callers | dependency | N Y P | 0.50 | 0.50 | N N N | 0.00 | 0.00 | – | – |
| history_selection | location | P Y P Y | 0.67 | 0.75 | N N N N | 0.00 | 0.00 | – | – |
| conversation_lock | mechanism | Y Y Y N N | 1.00 | 0.60 | N N N N N | 0.00 | 0.00 | – | Says other sessions are blocked until the lock is released (acquisition does not wait) |
| backend_choice | mechanism | Y Y Y Y | 1.00 | 1.00 | N N N P | 0.17 | 0.12 | – | Invents a TensorFlow backend; omits MPS |
| tool_confirmation | mechanism | N P P Y Y | 0.67 | 0.60 | N N N N N | 0.00 | 0.00 | Says needs_confirmation asks when the plan has items | Describes the functions as True/False parameters with yes/no answers |
| ask_choice_callers | dependency | Y N N Y | 0.67 | 0.50 | N N N N | 0.00 | 0.00 | Adds _choose_option (GUI) as a caller; misses choose_document | – |
| readable_trace | mechanism | P N Y N N | 0.75 | 0.30 | N N P N N | 0.25 | 0.10 | – | Says the file is rewritten only when logging completes |
| workspace_sync | mechanism | P P N P P | 0.50 | 0.40 | N N N P N | 0.25 | 0.10 | – | Invents modification-time comparison and scheduled synchronization |
| cached_model_callers | dependency | P P P N P | 0.50 | 0.40 | N N N N N | 0.00 | 0.00 | – | – |
| file_selection | mechanism | P Y Y P Y | 0.67 | 0.80 | N N P N N | 0.17 | 0.10 | Lists .model and .secret as blocked suffixes (not in the skip rules) | Says PDFs, __init__.py and setup.py are excluded |
| query_format | location | Y P P N N | 0.67 | 0.40 | N N N N N | 0.00 | 0.00 | Says the question is formatted with the conversation-memory instruction ('earlier discussions'); that instruction is for history search, the question uses the project type's retrieval instruction | Invents preprocessing (lowercasing, stop words) and BERT |
| conversation_delete | mechanism | Y Y P P P | 1.00 | 0.70 | P N N N N | 0.25 | 0.10 | – | – |
| torch_embedding | mechanism | P Y N Y N | 0.67 | 0.50 | N N N P N | 0.17 | 0.10 | – | Invents an nn.Embedding lookup (initial embedding vectors) |
| notebook_extraction | location | P Y Y P N | 0.75 | 0.60 | N P N N N | 0.25 | 0.10 | – | Calls the package 'kiln' and says it is unrelated to notebooks |
| atomic_files | mechanism | P Y Y Y N | 0.83 | 0.70 | P Y N N N | 0.50 | 0.30 | – | Says atomic_write_text needs an existing target and atomic_create_text may overwrite |
| claim_passages_callers | dependency | Y N Y N | 0.67 | 0.50 | N N N N | 0.00 | 0.00 | – | – |
| model_identity | location | Y Y P Y P | 1.00 | 0.80 | N N N P N | 0.17 | 0.10 | – | Invents name/version metadata and a user notification |
| conversation_branch | mechanism | P Y P Y N | 0.67 | 0.60 | N N N N N | 0.00 | 0.00 | – | – |
| python_units | location | Y P P Y | 0.83 | 0.75 | N N N N | 0.00 | 0.00 | – | – |
| pdf_text | location | Y P P Y P | 0.83 | 0.70 | P N N P N | 0.33 | 0.20 | – | – |
| call_relations | location | N N Y N | 0.33 | 0.25 | P N N N | 0.17 | 0.12 | Says an ambiguous name is resolved to the candidate that best matches the context (it is kept as written) | Describes KíLín as a call-graph visualizer |
| keyword_scoring | location | Y P P P | 0.67 | 0.62 | P N P P | 0.50 | 0.38 | – | – |
| follow_up_query | mechanism | Y Y Y N | 1.00 | 0.75 | N N N N | 0.00 | 0.00 | – | – |
| download_progress | mechanism | Y Y Y N P | 1.00 | 0.70 | N P N N N | 0.25 | 0.10 | – | Invents a ~/.kilin/models download folder |
| reference_matching | mechanism | Y P Y P Y | 0.83 | 0.80 | N N N N N | 0.00 | 0.00 | – | – |
| term_hits_callers | dependency | P N P P N | 0.33 | 0.30 | N N N N N | 0.00 | 0.00 | – | – |
| explicit_imports_callers | dependency | P N Y P | 0.50 | 0.50 | N N N N | 0.00 | 0.00 | – | – |
| extension_callers | dependency | Y Y N Y | 0.67 | 0.75 | N N N N | 0.00 | 0.00 | – | – |
| markdown_sections | location | Y Y Y N | 1.00 | 0.75 | P N P N | 0.50 | 0.25 | – | – |
| matlab_calls | location | Y N P P P | 0.67 | 0.50 | N N N N P | 0.17 | 0.10 | Says Python calls are also found with regular expressions and CALLS_INTO | Says KíLín does not support MATLAB files |
| long_document | mechanism | Y N P N | 0.17 | 0.38 | N N P N | 0.17 | 0.12 | Says the chunks are given most relevant first (they are given in source order) | – |
| exact_mentions | mechanism | N N Y P | 0.50 | 0.38 | N N P N | 0.25 | 0.12 | Says double counting is avoided by sorting matches and bisect (overlapping chunks are avoided by reassembling each unit once) | Invents a sliding-window search |
| answer_streaming | mechanism | Y Y N N | 0.67 | 0.50 | N N N N | 0.00 | 0.00 | – | – |
| superscript_citations | location | P N P P N | 0.50 | 0.30 | P N N N N | 0.25 | 0.10 | Says capitalized words and bylines after the digits mark a citation (bylines are skipped) | Says KíLín uses PyPDF2/pdfplumber and possibly machine learning |
| claim_verdict | mechanism | N Y N P P P | 0.67 | 0.42 | N P N P N N | 0.33 | 0.17 | – | Invents verdicts (refuted, inconclusive) |
| output_saving | mechanism | P Y Y Y P | 1.00 | 0.80 | N N P N N | 0.17 | 0.10 | – | – |
| newest_listed_callers | dependency | N Y P Y | 0.75 | 0.62 | N N N N | 0.00 | 0.00 | – | – |
| workspace_path_callers | dependency | P Y Y N | 1.00 | 0.62 | N N N N | 0.00 | 0.00 | – | – |

## Summary

| | With retrieval | Without retrieval |
|---|---|---|
| Core facts stated (mean) | 0.70 | 0.13 |
| All facts stated (mean) | 0.58 | 0.07 |
| Answers with core score ≥ 0.5 | 40 of 45 | 3 of 45 |
| Answers with every core fact | 10 of 45 | 0 of 45 |
| Answers with a wrong or unsupported statement | 11 of 45 | 22 of 45 |

## By kind

| Kind | n | Core with | All with | Core without | All without | Errors with | Errors without |
|---|---|---|---|---|---|---|---|
| mechanism | 22 | 0.75 | 0.62 | 0.15 | 0.08 | 5 | 14 |
| dependency | 11 | 0.59 | 0.52 | 0.00 | 0.00 | 2 | 1 |
| location | 12 | 0.69 | 0.56 | 0.21 | 0.12 | 4 | 7 |
| all | 45 | 0.70 | 0.58 | 0.13 | 0.07 | 11 | 22 |

## Notes on the gold facts at b3

- `cached_model_callers`: the gold names `ChatSession._load`, which no longer exists. In b3 the callers are `load_backend` and `_inspect_native_sampling` (`kilin/llm/_backends.py`), `describe_llm` (`kilin/llm/_registry.py`) and `_model_source` (`kilin/embeddings.py`). The answer's `describe_llm` is a real caller; graded against the gold, it scores P on fact 1.
- `explicit_imports_callers`: b3 has a third caller, `_selected` in `kilin/source_manifest.py`, which the answer names (not counted as an error).
- `pdf_text`: b3 adds OCR (`OCR_MODE` "auto" by default), so a PDF without a text layer is recognized before the "no extractable text" error. Fact 4 should mention this.
- `workspace_sync`: source synchronization was reworked in b3 (`_source_sync.py`); facts 1, 3 and 5 should be checked against it.

