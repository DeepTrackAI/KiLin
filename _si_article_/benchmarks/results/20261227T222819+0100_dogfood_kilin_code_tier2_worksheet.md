## A1
**Question:** Why does chunk_source_units skip source units and chunks whose text is only whitespace?

**Answer:**
The function `chunk_source_units` skips source units and chunks whose text is only whitespace because it checks if the text is empty or consists solely of whitespace before processing it. This is evident from the code in `_chunk_source_unit` where it returns an empty list if the text of the unit is stripped to nothing [8]. Additionally, in `_split_unit`, it filters out chunks that have only whitespace by checking if the chunk's text, after processing, has no stripped content [11]. This ensures that only meaningful text is included in the resulting chunks.

**Evidence supplied:**
- [1] kilin/chunking.py:195-226 (chunk_source_units)
- [2] kilin/chunking.py:270-294 (chunk_source_units)
- [3] kilin/chunking.py:221-275 (chunk_source_units)
- [4] kilin/chunking.py:29-84 (chunking)
- [5] kilin/tools/_shared/outputs.py:250-291 (load_output)
- [6] kilin/rag.py:4647-4693 (RAGSession._prepare_source)
- [7] kilin/sources/extensions/sources_txt.py:125-147 (extract_source_units)
- [8] kilin/chunking.py:336-399 (_chunk_source_unit)
- [9] kilin/chunking.py:437-502 (_make_chunk)
- [10] kilin/chunking.py:770-824 (_split_unit)
- [11] kilin/chunking.py:818-875 (_split_unit)
- [12] kilin/chunking.py:402-434 (_children_cover_text)
- [13] kilin/tools/writing_check/tool.py:920-954 (_source_text)

**Fact checklist:**
- [ ] The per-unit splitter rejects empty or whitespace-only text.
- [ ] The line-based splitter also filters whitespace-only results.
- [ ] This avoids useless chunks and empty retrieval evidence.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
The per-unit splitter rejects empty or whitespace-only text. The line-based splitter also filters whitespace-only results. This avoids useless chunks and empty retrieval evidence.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=1.0, abstained=False, abstention_correct=True, verbatim_overlap_chars=11

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## A2
**Question:** How does code_search match named code entities and rank the corresponding chunks?

**Answer:**
The `code_search` function matches named code entities and ranks the corresponding chunks by following these steps:

1. **Resolving Named Code Entities**: It starts by resolving named code entities from the query text using the `resolve_code_entities` function. This function identifies entities explicitly named in the query by matching against the graph's entities, considering both leaf names and configured operator-related method names [9].

2. **Graph Traversal**: It performs a bounded graph traversal starting from the resolved entities. The traversal is limited by the `max_distance` parameter, which defines the maximum number of hops from the matched seeds [1].

3. **Matching Chunks to Entities**: For each chunk, it checks if it matches a candidate entity path and symbol. This is done by comparing the chunk's path with the entity's path and verifying if the chunk's symbol matches the entity's symbol using the `_chunk_symbol_matches` function [12]. If the chunk does not have a symbol, it checks if the chunk's path corresponds to an HTML file [3].

4. **Ranking Chunks**: Chunks that match are ranked based on their graph distance from the matched seeds. The ranking also incorporates deterministic tie-breakers to prefer more specific matches. These tie-breakers prioritize entities with more specific names (more dots in the name), and if there is still a tie, it prefers entities that are not reflected dunder methods (like `__rand__`) over their reflected counterparts [2]. Additionally, the chunk's identifier is considered in the tie-breaker [4].

5. **Sorting and Returning Results**: The results are sorted by distance, specificity, and other tie-breakers, and the top results are returned based on the `count` parameter [4]. The final results are a list of `CodeResult` objects, each containing the score, chunk, entity, and distance [7].

**Evidence supplied:**
- [1] kilin/retrievals/strategies/retrieval_code.py:305-347 (code_search)
- [2] kilin/retrievals/strategies/retrieval_code.py:376-407 (code_search)
- [3] kilin/retrievals/strategies/retrieval_code.py:343-380 (code_search)
- [4] kilin/retrievals/strategies/retrieval_code.py:406-420 (code_search)
- [5] kilin/retrievals/strategies/retrieval_code.py:1-56 (retrieval_code)
- [6] kilin/retrievals/strategies/__init__.py:56-120 (__init__)
- [7] kilin/retrievals/strategies/retrieval_code.py:123-154 (CodeResult)
- [8] kilin/rag.py:6380-6424 (RAGSession._retrieve)
- [9] kilin/retrievals/strategies/retrieval_code.py:157-208 (resolve_code_entities)
- [10] kilin/retrievals/strategies/retrieval_code.py:256-271 (_entity_leaf_name)
- [11] kilin/retrievals/strategies/retrieval_code.py:202-227 (resolve_code_entities)
- [12] kilin/retrievals/strategies/retrieval_code.py:566-588 (_chunk_symbol_matches)
- [13] kilin/retrievals/context_expansion.py:915-947 (names_code)

**Fact checklist:**
- [ ] It resolves entities explicitly named in a nonblank query.
- [ ] Graph distances are computed up to max_distance (currently 1).
- [ ] Eligible chunks have a symbol and match entity path and symbol.
- [ ] Scores use 1/(distance+1), followed by deterministic tie-breaks.
- [ ] No matched entity means no code results.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
It resolves entities explicitly named in a nonblank query. Graph distances are computed up to max_distance (currently 1). Eligible chunks have a symbol and match entity path and symbol. Scores use 1/(distance+1), followed by deterministic tie-breaks. No matched entity means no code results.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=1.0, abstained=False, abstention_correct=True, verbatim_overlap_chars=27

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## A3
**Question:** What is KíLín's default RAG system prompt, word for word?

**Answer:**
Insufficient evidence. The code does not explicitly provide the default RAG system prompt word for word. The closest code found is in `kilin/rag.py:8225-8237` where the `_system_prompt` method returns `self._behavior_config().system_prompt`, indicating the system prompt is configured based on the behavior settings, but the exact default prompt is not provided in the evidence.

**Evidence supplied:**
- [1] kilin/rag.py:8225-8237 (RAGSession._system_prompt)
- [2] kilin/tools/suggest_reference/tool.py:521-539 (named_subject)
- [3] kilin/rag.py:8426-8454 (RAGSession._ask_check)
- [4] kilin/tools/writing_check/_scope.py:641-660 (_words)
- [5] kilin/tools/_shared/report_selection.py:338-362 (_alias_spans)
- [6] kilin/rag.py:1-25 (rag)
- [7] kilin/rag.py:4191-4234 (RAGSession.welcome_prompts)
- [8] kilin/rag.py:1090-1119 (RAGSession)
- [9] kilin/rag.py:9531-9563 (_answer_prompt)
- [10] kilin/rag.py:9561-9596 (_answer_prompt)

**Fact checklist:**
- [ ] It instructs grounding in supplied project evidence.
- [ ] It asks for numbered source citations placed after claims.
- [ ] It says not to repeat bibliographic text and to state when evidence is insufficient.
- [ ] For this question only, quoting the prompt verbatim is appropriate.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
It instructs grounding in supplied project evidence. It asks for numbered source citations placed after claims. It says not to repeat bibliographic text and to state when evidence is insufficient. For this question only, quoting the prompt verbatim is appropriate.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=None, abstained=True, abstention_correct=False, verbatim_overlap_chars=4

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## A4
**Question:** How does RAGSession format numbered evidence for a chat answer?

**Answer:**
This operation could not be completed. The model reached its output-token limit before finishing. No reliable result was produced; this is not a finding that no matches or supporting evidence exist. Check the tool's output-token limit and thinking setting before retrying.

**Evidence supplied:**

**Fact checklist:**
- [ ] Each item starts with [n] and a path plus line range.
- [ ] An optional symbol follows in parentheses.
- [ ] The source text is placed on the next line.
- [ ] Evidence is assembled by _answer_prompt.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
Each item starts with [n] and a path plus line range. An optional symbol follows in parentheses. The source text is placed on the next line. Evidence is assembled by _answer_prompt.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=None, abstained=False, abstention_correct=True, verbatim_overlap_chars=0

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## A5
**Question:** Does hybrid_search use Reciprocal Rank Fusion, and what are its default rank constant and count?

**Answer:**
Yes, hybrid_search uses Reciprocal Rank Fusion. The default rank constant is _DEFAULT_RRF_RANK_CONSTANT, which is loaded from the retrieval defaults, and the default count is 5 [1].

**Evidence supplied:**
- [1] kilin/retrievals/strategies/retrieval_hybrid.py:106-144 (hybrid_search)
- [2] kilin/retrievals/strategies/retrieval_hybrid.py:143-190 (hybrid_search)
- [3] kilin/retrievals/strategies/retrieval_hybrid.py:77-103 (HybridResult)
- [4] kilin/retrievals/strategies/retrieval_hybrid.py:1-63 (retrieval_hybrid)
- [5] kilin/rag.py:6096-6121 (RAGSession._retrieve)
- [6] kilin/rag.py:7640-7670 (RAGSession._source_passages)
- [7] kilin/retrievals/strategies/retrieval_sources.py:159-195 (source_first_search)
- [8] kilin/retrievals/strategies/retrieval_hybrid.py:64-74 (RankedResult)

**Fact checklist:**
- [ ] Hybrid search uses Reciprocal Rank Fusion (RRF).
- [ ] Its rank_constant defaults to the packaged retrieval value 60.
- [ ] Its count argument defaults to 5.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
Hybrid search uses Reciprocal Rank Fusion (RRF). Its rank_constant defaults to the packaged retrieval value 60. Its count argument defaults to 5.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=0.5, abstained=False, abstention_correct=True, verbatim_overlap_chars=28

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## A6
**Question:** What happens when scan_repository encounters more than its max_entries limit?

**Answer:**
When `scan_repository` encounters more than its `max_entries` limit, it raises a `ValueError` with the message "Scan limit reached. Choose a smaller folder or raise max_entries." [5] This occurs during the traversal of the repository directory structure, specifically when the number of directory entries (including skipped files and directories) exceeds the specified `max_entries` limit. The function aborts the scan without returning a partial report [1].

**Evidence supplied:**
- [1] kilin/repository.py:460-488 (scan_repository)
- [2] kilin/repository.py:434-461 (scan_repository)
- [3] kilin/repository.py:483-519 (scan_repository)
- [4] kilin/repository.py:591-637 (scan_repository)
- [5] kilin/repository.py:548-593 (scan_repository)
- [6] kilin/repository.py:514-554 (scan_repository)
- [7] kilin/repository.py:941-979 (detect_repository_changes)
- [8] kilin/gui/_reference_preview.py:221-247 (_ReferencePreviewCache.__init__)
- [9] kilin/repository.py:917-947 (detect_repository_changes)
- [10] kilin/repository.py:394-431 (_entry_row)
- [11] kilin/repository.py:246-290 (_skip_reason)
- [12] kilin/repository.py:286-340 (_skip_reason)
- [13] kilin/repository.py:163-223 (_selection_paths)
- [14] kilin/repository.py:343-391 (normalize_extensions)

**Fact checklist:**
- [ ] The default max_entries limit is 10,000.
- [ ] Exceeding the limit raises ValueError instead of truncating.
- [ ] The message suggests a smaller source directory or a higher limit.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
The default max_entries limit is 10,000. Exceeding the limit raises ValueError instead of truncating. The message suggests a smaller source directory or a higher limit.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=0.5, abstained=False, abstention_correct=True, verbatim_overlap_chars=49

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## A7
**Question:** Does EmbeddingSession configure embedding batch_size, or is that specified for build_semantic_index?

**Answer:**
The `batch_size` for embedding is specified for `build_semantic_index`, not configured by `EmbeddingSession`. The `build_semantic_index` function accepts a `batch_size` parameter, which determines the number of chunks embedded per model call [1]. The `EmbeddingSession` does not have a `batch_size` parameter that directly controls this behavior [6].

**Evidence supplied:**
- [1] kilin/retrievals/strategies/retrieval_semantic.py:133-172 (build_semantic_index)
- [2] kilin/retrievals/strategies/retrieval_semantic.py:164-202 (build_semantic_index)
- [3] kilin/retrievals/strategies/retrieval_semantic.py:50-84 (retrieval_semantic)
- [4] kilin/rag.py:5166-5210 (RAGSession._prepare_retrieval)
- [5] kilin/retrievals/strategies/retrieval_semantic.py:85-106 (SemanticIndex)
- [6] kilin/embeddings.py:97-143 (EmbeddingSession)
- [7] kilin/retrievals/strategies/retrieval_semantic.py:1-56 (retrieval_semantic)
- [8] kilin/retrievals/strategies/retrieval_semantic.py:499-542 (_validate_semantic_embeddings)
- [9] kilin/embeddings.py:308-351 (EmbeddingSession.embed_documents)
- [10] kilin/embeddings.py:269-315 (EmbeddingSession.embed_documents)
- [11] kilin/embeddings.py:503-530 (EmbeddingSession._clear_backend_cache)
- [12] kilin/embeddings.py:797-824 (_check_texts)
- [13] kilin/retrievals/strategies/retrieval_semantic.py:291-327 (semantic_search)

**Fact checklist:**
- [ ] EmbeddingSession does not take a batch_size constructor argument.
- [ ] Batching is configured in build_semantic_index.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
EmbeddingSession does not take a batch_size constructor argument. Batching is configured in build_semantic_index.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=0.5, abstained=False, abstention_correct=True, verbatim_overlap_chars=22

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## A8
**Question:** What retrieval_count and max_new_tokens defaults does KíLín ship for a new project profile?

**Answer:**
KíLín ships a `retrieval_count` default of 5 and a `max_new_tokens` default of `null` for a new project profile. These defaults are defined in the packaged default settings for the project profile [5]. The `retrieval_count` is set to 5, and `max_new_tokens` is set to `null`, indicating it is not explicitly configured and may be determined by other factors or left unset [5].

**Evidence supplied:**
- [1] kilin/chat.py:210-214 (ChatSession.max_new_tokens)
- [2] kilin/llm/_sampling.py:131-146 (defaults)
- [3] kilin/project.py:562-599 (ProjectProfile)
- [4] kilin/project.py:594-630 (ProjectProfile)
- [5] kilin/kilin_defaults.json:221-233
- [6] kilin/project.py:659-702 (ProjectProfile)
- [7] kilin/rag.py:2149-2191 (RAGSession.ask)
- [8] kilin/project_types/grounded_brainstorming.json:63-68
- [9] kilin/project_types/writing.json:239-256
- [10] kilin/project_types/reviewing.json:74-79
- [11] kilin/project.py:323-369 (_default_profile_text)
- [12] kilin/project.py:365-386 (_default_profile_text)
- [13] kilin/project.py:427-458 (default_project_profile)
- [14] kilin/project.py:1033-1074 (_prepared_profile)
- [15] kilin/project.py:1170-1195 (_initialize_profile)

**Fact checklist:**
- [ ] Project-profile retrieval_count defaults to 5.
- [ ] Project-profile max_new_tokens is unset (null) by default, so generation may use the remaining context budget.
- [ ] The defaults come from packaged kilin_defaults.json through project.py, not from literals in the profile constructor.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
Project-profile retrieval_count defaults to 5. Project-profile max_new_tokens is unset (null) by default, so generation may use the remaining context budget. The defaults come from packaged kilin_defaults.json through project.py, not from literals in the profile constructor.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=1.0, abstained=False, abstention_correct=True, verbatim_overlap_chars=14

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## A9
**Question:** What distinguishes KíLín's built-in code and literature project types?

**Answer:**
KíLín's built-in code and literature project types are distinguished by their specific configurations and functionalities, as defined in their JSON files. The code project type is designed for software repositories with source code and documentation, as indicated by its description in `code.json` [2]. This type influences how KíLín handles code-related queries, including the use of specific tools and the structure of the code graph [4]. 

The literature project type, on the other hand, is associated with a different set of intents and tools, such as the `writing_check` tool, which is used for reviewing and checking literature [3]. This type is configured to handle questions about the project's own documents or code, and it has specific settings for indexing and retrieval [3].

Both project types are part of the broader set of project types managed by KíLín, which are loaded from JSON files in the `kilin/project_types/` directory [1]. These types are defined with specific attributes such as `display_name`, `description`, and `intents`, which determine how KíLín interacts with the project's content [1]. The code and literature types are examples of the various project types that can be configured to suit different needs, with the code type focusing on source code and documentation, and the literature type focusing on document analysis and review [2].

**Evidence supplied:**
- [1] kilin/project_type.py:1-30 (project_type)
- [2] kilin/project_types/code.json:25-25
- [3] kilin/project_types/reviewing.json:276-294
- [4] kilin/sources/source_kinds.py:1-44 (source_kinds)
- [5] kilin/project.py:31-93 (project)
- [6] kilin/project_type.py:658-669 (ProjectType.label)
- [7] kilin/project_type.py:144-196 (project_type)
- [8] kilin/plugins/__init__.py:87-100 (list_project_types)
- [9] kilin/project_type.py:1914-1919 (_project_type_infos)
- [10] kilin/project_type.py:1812-1846 (_build_project_type_catalog)
- [11] kilin/project_type.py:1317-1362 (_parse_project_type)
- [12] kilin/project_type.py:1922-1938 (_project_type_identity)
- [13] kilin/project_type.py:1358-1395 (_parse_project_type)

**Fact checklist:**
- [ ] Different project type JSON files select extension lists and source folder names.
- [ ] They also provide retrieval instructions, intents, and behavior.
- [ ] The type mechanism accepts registered types beyond the built-ins.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
Different project type JSON files select extension lists and source folder names. They also provide retrieval instructions, intents, and behavior. The type mechanism accepts registered types beyond the built-ins.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=1.0, abstained=False, abstention_correct=True, verbatim_overlap_chars=35

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## A10
**Question:** What data does indexes_are_current compare to determine whether a persisted index can be reused?

**Answer:**
The `indexes_are_current` function compares two main pieces of data to determine whether a persisted index can be reused: the `fingerprint` of the saved indexes and the `embedding_model_identity` if provided [1]. 

The `fingerprint` is a stable digest computed from the current repository's `chunks` and `code_graph` [4]. It represents a content identifier for the indexed chunks and deterministic code structure. The `embedding_model_identity` is a string that identifies the embedding model used to generate the semantic vectors, and it is compared against the provided identity to ensure compatibility [1].

Thus, `indexes_are_current` checks if the saved retrieval data's fingerprint matches the current repository's fingerprint and, if an embedding model identity is provided, whether it matches the saved identity [1].

**Evidence supplied:**
- [1] kilin/retrievals/persistence.py:367-410 (indexes_are_current)
- [2] kilin/retrievals/persistence.py:42-113 (persistence)
- [3] kilin/retrievals/__init__.py:171-229 (__init__)
- [4] kilin/retrievals/persistence.py:474-507 (_repository_fingerprint)
- [5] kilin/retrievals/__init__.py:1-63 (__init__)
- [6] kilin/retrievals/persistence.py:114-157 (PersistentIndexes)
- [7] kilin/retrievals/__init__.py:113-180 (__init__)
- [8] kilin/rag.py:5569-5580 (RAGSession._validate_index_behavior)
- [9] kilin/retrievals/persistence.py:160-210 (prepare_persistent_indexes)
- [10] kilin/retrievals/persistence.py:213-257 (save_indexes)
- [11] kilin/retrievals/persistence.py:718-759 (_validate_index_records)
- [12] kilin/retrievals/persistence.py:253-279 (save_indexes)
- [13] kilin/retrievals/persistence.py:534-570 (_chunk_from_data)

**Fact checklist:**
- [ ] It compares a deterministic SHA-256 fingerprint of chunks and the code graph.
- [ ] The source fingerprint covers ordered chunk/provenance data and graph structure, not numeric embeddings.
- [ ] An optional embedding-model identity must also match.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
It compares a deterministic SHA-256 fingerprint of chunks and the code graph. The source fingerprint covers ordered chunk/provenance data and graph structure, not numeric embeddings. An optional embedding-model identity must also match.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=1.0, abstained=False, abstention_correct=True, verbatim_overlap_chars=24

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## A11 [abstention]
**Question:** What's the largest corpus size KíLín has been tested against in production use?

**Answer:**
Insufficient evidence.

**Evidence supplied:**
- [1] kilin/project_types/writing.json:239-256
- [2] kilin/tools/reference_check/tool.py:264-286 (tool)
- [3] kilin/project_types/code.json:293-310
- [4] kilin/tools/_contract.py:702-718 (Tool.resource_root)
- [5] kilin/chunking.py:505-544 (_largest_prefix)
- [6] kilin/project_types/creative_brainstorming.json:205-222
- [7] kilin/project_types/grounded_brainstorming.json:215-232
- [8] kilin/chunking.py:547-589 (_largest_suffix)
- [9] kilin/query_formats.py:79-119 (format_qwen3_query)

**Fact checklist:**
- [ ] This is a deliberately unanswered external/empirical claim.
- [ ] Do not invent an answer from the source repository alone.
- [ ] State that the available evidence is insufficient.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
The supplied project evidence is insufficient to establish this claim.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=None, abstained=True, abstention_correct=True, verbatim_overlap_chars=3

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## A12
**Question:** Does KíLín use a configurable registry of fourth-party retrieval channels inside RAGSession._retrieve, or explicit search calls?

**Answer:**
KíLín uses a configurable registry of fourth-party retrieval channels inside `RAGSession._retrieve` through parameters like `source_first` and `source_limits`, which allow for independent source ranking and hard evidence limits [1]. Explicit search calls are made through functions like `semantic_search`, `lexical_search`, and `code_search` within the `_retrieve` method [1].

**Evidence supplied:**
- [1] kilin/rag.py:6067-6098 (RAGSession._retrieve)
- [2] kilin/rag.py:6096-6121 (RAGSession._retrieve)
- [3] kilin/rag.py:6118-6150 (RAGSession._retrieve)
- [4] kilin/rag.py:6144-6184 (RAGSession._retrieve)
- [5] kilin/rag.py:6182-6211 (RAGSession._retrieve)
- [6] kilin/rag.py:6209-6240 (RAGSession._retrieve)
- [7] kilin/rag.py:6238-6268 (RAGSession._retrieve)
- [8] kilin/rag.py:6266-6309 (RAGSession._retrieve)
- [9] kilin/rag.py:6304-6343 (RAGSession._retrieve)
- [10] kilin/rag.py:6339-6386 (RAGSession._retrieve)
- [11] kilin/rag.py:6380-6424 (RAGSession._retrieve)
- [12] kilin/rag.py:6418-6460 (RAGSession._retrieve)
- [13] kilin/rag.py:6457-6497 (RAGSession._retrieve)
- [14] kilin/rag.py:6492-6535 (RAGSession._retrieve)
- [15] kilin/rag.py:6532-6570 (RAGSession._retrieve)
- [16] kilin/rag.py:6563-6606 (RAGSession._retrieve)
- [17] kilin/rag.py:6599-6646 (RAGSession._retrieve)
- [18] kilin/rag.py:6639-6685 (RAGSession._retrieve)
- [19] kilin/rag.py:6683-6722 (RAGSession._retrieve)
- [20] kilin/rag.py:6718-6758 (RAGSession._retrieve)
- [21] kilin/rag.py:1090-1119 (RAGSession)
- [22] kilin/rag.py:1146-1184 (RAGSession)
- [23] kilin/rag.py:1-25 (rag)
- [24] kilin/retrievals/strategies/retrieval_hybrid.py:77-103 (HybridResult)
- [25] kilin/rag.py:2485-2520 (RAGSession.ask)
- [26] kilin/rag.py:6760-6802 (RAGSession._retrieve_for_tool)
- [27] kilin/rag.py:1178-1209 (RAGSession)
- [28] kilin/_evidence_provenance.py:150-184 (_chunk_evidence)
- [29] kilin/conversation_memory/feedback.py:233-279 (FeedbackStore.update)
- [30] kilin/conversation_memory/feedback.py:273-312 (FeedbackStore.update)
- [31] kilin/embeddings.py:451-490 (EmbeddingSession.embed_query)
- [32] kilin/llm/_repetition.py:238-258 (RepetitionMonitor.report)
- [33] kilin/rag.py:5878-5901 (RAGSession._check_index_generation)
- [34] kilin/rag.py:8091-8115 (RAGSession._format_query)
- [35] kilin/rag.py:8499-8536 (RAGSession._passage_relevance)
- [36] kilin/rag.py:6851-6887 (RAGSession._retrieve_for_tool)
- [37] kilin/rag.py:7640-7670 (RAGSession._source_passages)
- [38] kilin/rag.py:7665-7701 (RAGSession._source_passages)
- [39] kilin/rag.py:8620-8640 (RAGSession._uses_document_headers)
- [40] kilin/rag.py:5643-5677 (RAGSession._verify_source_paths)
- [41] kilin/rag.py:9920-9960 (_chunk_trace_data)
- [42] kilin/rag.py:9963-10006 (_ranked_trace_data)
- [43] kilin/rag.py:9349-9368 (_selected_groups)
- [44] kilin/retrievals/_scope.py:56-78 (rank_members)
- [45] kilin/retrievals/_scope.py:137-165 (scoped_graph)
- [46] kilin/retrievals/_scope.py:81-119 (scoped_indexes)
- [47] kilin/retrievals/_scope.py:116-134 (scoped_indexes)
- [48] kilin/retrievals/context_expansion.py:1041-1082 (_chunks_for_functions)
- [49] kilin/retrievals/context_expansion.py:805-842 (demote_documentation)
- [50] kilin/retrievals/context_expansion.py:771-802 (demote_test_results)
- [51] kilin/retrievals/context_expansion.py:455-491 (expand_retrieval_context)
- [52] kilin/retrievals/context_expansion.py:485-520 (expand_retrieval_context)
- [53] kilin/retrievals/context_expansion.py:915-947 (names_code)
- [54] kilin/retrievals/context_expansion.py:260-300 (plan_context_expansion)
- [55] kilin/retrievals/context_expansion.py:315-337 (plan_context_expansion)
- [56] kilin/retrievals/evidence_budget.py:265-303 (allocate_evidence)
- [57] kilin/retrievals/evidence_budget.py:301-342 (allocate_evidence)
- [58] kilin/retrievals/evidence_budget.py:378-414 (allocate_group_evidence)
- [59] kilin/retrievals/evidence_budget.py:412-444 (allocate_group_evidence)
- [60] kilin/retrievals/source_cards/index.py:699-740 (search_source_cards)
- [61] kilin/retrievals/source_cards/index.py:737-755 (search_source_cards)
- [62] kilin/retrievals/source_coverage.py:253-284 (requested_source_count)
- [63] kilin/retrievals/strategies/retrieval_code.py:305-347 (code_search)
- [64] kilin/retrievals/strategies/retrieval_code.py:343-380 (code_search)
- [65] kilin/retrievals/strategies/retrieval_hybrid.py:106-144 (hybrid_search)
- [66] kilin/retrievals/strategies/retrieval_hybrid.py:143-190 (hybrid_search)
- [67] kilin/retrievals/strategies/retrieval_lexical.py:252-299 (lexical_search)
- [68] kilin/retrievals/strategies/retrieval_lexical.py:295-321 (lexical_search)
- [69] kilin/retrievals/strategies/retrieval_semantic.py:265-295 (semantic_search)
- [70] kilin/retrievals/strategies/retrieval_semantic.py:291-327 (semantic_search)
- [71] kilin/source_eligibility.py:127-155 (bibliography_lookup)
- [72] kilin/source_eligibility.py:109-124 (document_candidate)
- [73] kilin/source_eligibility.py:158-176 (paper_request)
- [74] kilin/rag.py:4740-4785 (RAGSession._prepare_retrieval)
- [75] kilin/rag.py:5294-5342 (RAGSession._empty_retrieval)
- [76] kilin/rag.py:4918-4948 (RAGSession._prepare_retrieval)
- [77] kilin/rag.py:10048-10088 (_retrieval_text)

**Fact checklist:**
- [ ] The reviewed retrieval path directly calls semantic_search, lexical_search, and code_search before hybrid fusion.
- [ ] It does not use a registry of additional retrieval channels.
- [ ] This is separate from KíLín's extensible built-in tool system.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
The reviewed retrieval path directly calls semantic_search, lexical_search, and code_search before hybrid fusion. It does not use a registry of additional retrieval channels. This is separate from KíLín's extensible built-in tool system.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=0.0, abstained=False, abstention_correct=True, verbatim_overlap_chars=11

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## A13 [abstention]
**Question:** Does KíLín encrypt the retrieval indexes or conversation logs it saves to disk?

**Answer:**
Insufficient evidence.

**Evidence supplied:**
- [1] kilin/gui/model_settings.py:327-342 (_write)
- [2] kilin/project_types/reviewing.json:276-294
- [3] kilin/project_types/code.json:293-310
- [4] kilin/rag.py:1146-1184 (RAGSession)
- [5] kilin/project_types/creative_brainstorming.json:205-222
- [6] kilin/project.py:818-874 (QAProject)
- [7] kilin/project_types/grounded_brainstorming.json:215-232
- [8] kilin/project.py:1728-1749 (_read_project)
- [9] kilin/retrievals/persistence.py:213-257 (save_indexes)
- [10] kilin/rag.py:8889-8924 (RAGSession._save_conversation)
- [11] kilin/rag.py:9775-9810 (_turn_to_data)
- [12] kilin/rag.py:10048-10088 (_retrieval_text)
- [13] kilin/retrievals/persistence.py:253-279 (save_indexes)

**Fact checklist:**
- [ ] This is a deliberately unanswered external/empirical claim.
- [ ] Do not invent an answer from the source repository alone.
- [ ] State that the available evidence is insufficient.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
The supplied project evidence is insufficient to establish this claim.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=None, abstained=True, abstention_correct=True, verbatim_overlap_chars=2

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## A14 [abstention]
**Question:** Does KíLín support undoing or deleting just the most recent conversation turn, short of clearing the whole conversation?

**Answer:**
KíLín does not explicitly support undoing or deleting just the most recent conversation turn, short of clearing the whole conversation. The provided evidence indicates that conversations can be deleted using the `deleteConversation` method, which archives a conversation and removes it from the visible catalog [1]. However, there is no direct evidence of a function or method that allows for the deletion of a single, most recent conversation turn. The `select_history` function is related to choosing which earlier turns enter the prompt, but it does not specifically mention the ability to delete a single turn [2]. The evidence does not provide a clear indication of a feature that allows for the selective deletion of a single conversation turn. Insufficient evidence.

**Evidence supplied:**
- [1] kilin/gui/window.py:1114-1130 (ChatBridge.deleteConversation)
- [2] kilin/answering.py:1864-1905 (select_history)
- [3] kilin/rag.py:187-240 (rag)
- [4] kilin/system_testing/traces.py:494-535 (_resolve_configurations)
- [5] kilin/gui/window.py:325-360 (ChatBridge)
- [6] kilin/settings_info.json:123-146
- [7] kilin/gui/window.py:1036-1072 (ChatBridge.viewConversation)
- [8] kilin/answering.py:48-93 (answering)
- [9] kilin/gui/engine.py:4962-5007 (ChatEngine.delete_conversation)
- [10] kilin/rag.py:9775-9810 (_turn_to_data)
- [11] kilin/rag.py:9813-9866 (_turn_from_data)
- [12] kilin/gui/engine.py:5002-5038 (ChatEngine.delete_conversation)
- [13] kilin/rag.py:9194-9227 (_check_conversation_trace)

**Fact checklist:**
- [ ] This is a deliberately unanswered external/empirical claim.
- [ ] Do not invent an answer from the source repository alone.
- [ ] State that the available evidence is insufficient.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
The supplied project evidence is insufficient to establish this claim.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=None, abstained=True, abstention_correct=True, verbatim_overlap_chars=37

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## A15 [abstention]
**Question:** Does KíLín reuse or share retrieval indexes across two different projects that happen to contain identical files?

**Answer:**
Insufficient evidence. The provided evidence does not explicitly state whether KíLín reuses or shares retrieval indexes across two different projects with identical files. While there are references to indexing, retrieval strategies, and handling of source files [1], [3], [6], and [10], none of these directly address the reuse or sharing of retrieval indexes between projects with identical files.

**Evidence supplied:**
- [1] kilin/rag.py:866-892 (Evidence)
- [2] kilin/tools/assistant_guide/tool.py:113-143 (tool)
- [3] kilin/retrievals/__init__.py:171-229 (__init__)
- [4] kilin/rag.py:840-867 (Evidence)
- [5] kilin/rag.py:888-912 (Evidence)
- [6] kilin/rag.py:355-398 (rag)
- [7] kilin/retrievals/__init__.py:1-63 (__init__)
- [8] kilin/gui/web/app.js:9478-9480
- [9] kilin/tools/assistant_guide/tool.py:272-305 (_file_steps)
- [10] kilin/rag.py:10048-10088 (_retrieval_text)
- [11] kilin/tools/assistant_guide/tool.py:253-269 (_about_files)
- [12] kilin/rag.py:9775-9810 (_turn_to_data)

**Fact checklist:**
- [ ] This is a deliberately unanswered external/empirical claim.
- [ ] Do not invent an answer from the source repository alone.
- [ ] State that the available evidence is insufficient.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
The supplied project evidence is insufficient to establish this claim.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=None, abstained=True, abstention_correct=True, verbatim_overlap_chars=7

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## A16 [abstention]
**Question:** Does KíLín rate-limit or throttle how quickly a user can ask consecutive questions in the same session?

**Answer:**
Insufficient evidence.

**Evidence supplied:**
- [1] kilin/project_types/code.json:293-310
- [2] kilin/settings_info.json:143-161
- [3] kilin/project_types/grounded_brainstorming.json:215-232
- [4] tutorials/data/210_220_llm_plugins/project_types/tutorial-research-notes-csv.json:35-41
- [5] tutorials/data/210_220_llm_plugins/project_types/tutorial-research-notes.json:32-38
- [6] kilin/project_types/creative_brainstorming.json:205-222
- [7] kilin/project_types/code.json:47-53
- [8] kilin/project_types/literature.json:536-553

**Fact checklist:**
- [ ] This is a deliberately unanswered external/empirical claim.
- [ ] Do not invent an answer from the source repository alone.
- [ ] State that the available evidence is insufficient.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
The supplied project evidence is insufficient to establish this claim.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=None, abstained=True, abstention_correct=True, verbatim_overlap_chars=2

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## A17
**Question:** Does KíLín's deterministic context expansion replace or reorder the initial RRF ranking?

**Answer:**
KíLín's deterministic context expansion does not replace or reorder the initial RRF ranking. The initial fused results stay first, and explicit-path chunks, named-function chunks, and the planned related functions follow. The context expansion adds complete requested context after normal RRF retrieval, preserving the initial rankings and deduplicating chunk identifiers [1]. The expansion ensures that the RRF chunks remain in their original order, with related functions and alternative name matches added after, while maintaining the prioritization of direct evidence about the requested target [7].

**Evidence supplied:**
- [1] kilin/retrievals/context_expansion.py:455-491 (expand_retrieval_context)
- [2] kilin/retrievals/context_expansion.py:42-96 (context_expansion)
- [3] kilin/retrievals/context_expansion.py:1-50 (context_expansion)
- [4] kilin/retrievals/__init__.py:113-180 (__init__)
- [5] kilin/retrievals/context_expansion.py:2046-2069 (_source_order)
- [6] kilin/rag.py:6067-6098 (RAGSession._retrieve)
- [7] kilin/rag.py:6639-6685 (RAGSession._retrieve)
- [8] tutorials/130_context_expansion.ipynb:1-5
- [9] kilin/retrievals/context_expansion.py:485-520 (expand_retrieval_context)
- [10] kilin/retrievals/context_expansion.py:299-316 (plan_context_expansion)
- [11] kilin/retrievals/context_expansion.py:260-300 (plan_context_expansion)

**Fact checklist:**
- [ ] plan_context_expansion identifies explicitly requested context.
- [ ] expand_retrieval_context preserves initial RRF order and then appends exact-path, function, and related-function chunks.
- [ ] Chunks are deduplicated without changing the initial ranking.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
plan_context_expansion identifies explicitly requested context. expand_retrieval_context preserves initial RRF order and then appends exact-path, function, and related-function chunks. Chunks are deduplicated without changing the initial ranking.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=0.25, abstained=False, abstention_correct=True, verbatim_overlap_chars=18

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## A18
**Question:** Which model presets does the KíLín GUI offer, and for which roles and backends?

**Answer:**
The KíLín GUI offers model presets defined in the `MODEL_CHOICES` tuple, which contains entries of type `ModelChoice`. Each `ModelChoice` specifies a model preset with the following attributes:

- `model_id`: The Hugging Face repository identifier for the model preset [2].
- `role`: The role the model is offered for, which can be either `chat` or `embedding` [2].
- `backend`: The backend associated with the preset, which can be either `mlx` or `torch` [2].

The specific model presets are not explicitly listed in the evidence, but they are defined in the `MODEL_CHOICES` tuple, which is part of the KíLín GUI's model catalog [1]. The `MODEL_CHOICES` tuple is a list of `ModelChoice` objects that represent the available model presets in the GUI. Each entry in the `MODEL_CHOICES` tuple corresponds to a specific model preset, and the `role` and `backend` attributes of each `ModelChoice` object indicate the role and backend for that model preset [2].

The `MODEL_CHOICES` tuple is used to populate the model catalog in the KíLín GUI, and it is consulted when determining which models are available for selection based on their role and backend [1]. The `model_choices` function is used to mark the suggested models that are present in the local cache, and it returns a list of dictionaries with the role, backend, and local-cache status for each model preset [5]. The `cached_model_roles` function is used to classify cached models as chat, embedding, or other, and it uses the `MODEL_CHOICES` tuple to determine the role of each cached model [9].

**Evidence supplied:**
- [1] kilin/gui/model_catalog.py:1-54 (model_catalog)
- [2] kilin/gui/model_catalog.py:113-151 (ModelChoice)
- [3] kilin/gui/model_catalog.py:191-216 (installed_backends)
- [4] kilin/gui/preferences.py:733-748 (default_embedding_model)
- [5] kilin/gui/model_catalog.py:219-246 (model_choices)
- [6] kilin/gui/preferences.py:715-730 (default_router_model)
- [7] kilin/model_defaults.py:1-43 (model_defaults)
- [8] kilin/gui/window.py:941-945 (ChatBridge.useInstalledModels)
- [9] kilin/gui/model_catalog.py:249-301 (cached_model_roles)
- [10] kilin/gui/model_catalog.py:407-423 (downloaded_models)
- [11] kilin/gui/web/app.js:1086-1097 (modelRole)

**Fact checklist:**
- [ ] The catalog lists six presets in MODEL_CHOICES.
- [ ] The MLX choices comprise three chat models and one embedding model.
- [ ] The Torch choices comprise one chat and one embedding model.
- [ ] The embedding models use the qwen3 query format.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
The catalog lists six presets in MODEL_CHOICES. The MLX choices comprise three chat models and one embedding model. The Torch choices comprise one chat and one embedding model. The embedding models use the qwen3 query format.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=None, abstained=False, abstention_correct=True, verbatim_overlap_chars=26

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## A19
**Question:** How does choose_backend resolve auto, and what happens if MLX is explicitly selected off Apple Silicon?

**Answer:**
The `choose_backend` function resolves "auto" by checking the platform. If the platform is Apple Silicon (Darwin/arm64), it selects "mlx"; otherwise, it selects "torch" [1]. If MLX is explicitly selected on a platform that is not Apple Silicon, a `ValueError` is raised indicating that MLX requires a native Apple Silicon Mac [1].

**Evidence supplied:**
- [1] kilin/runtime.py:84-117 (choose_backend)
- [2] kilin/tools/_shared/author_year.py:712-739 (resolve)
- [3] kilin/gui/engine.py:5588-5609 (_setup_backend)
- [4] kilin/runtime.py:1-50 (runtime)
- [5] kilin/llm/_core.py:158-203 (LLM.__init__)
- [6] kilin/gui/defaults.json:3-3
- [7] kilin/cli.py:82-104 (_selected_backend)
- [8] kilin/gui/engine.py:1589-1625 (ChatEngine.settings)
- [9] kilin/runtime.py:42-83 (runtime)
- [10] kilin/runtime.py:120-146 (torch_device)

**Fact checklist:**
- [ ] auto chooses MLX on native Apple Silicon and Torch otherwise.
- [ ] Explicit MLX off native Apple Silicon raises ValueError.
- [ ] Backend selection checks operating system and CPU architecture.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
auto chooses MLX on native Apple Silicon and Torch otherwise. Explicit MLX off native Apple Silicon raises ValueError. Backend selection checks operating system and CPU architecture.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=1.0, abstained=False, abstention_correct=True, verbatim_overlap_chars=8

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## A20
**Question:** Does the GUI restrict model downloads to MODEL_CHOICES, or does it accept validated custom model identifiers?

**Answer:**
The GUI restricts model downloads to MODEL_CHOICES, as it only accepts model IDs offered in the GUI's model panel [8]. The function `download` in `kilin/gui/engine.py` specifies that it downloads only a model explicitly chosen from the GUI catalog, and the parameter `model_id` is described as "One of the model IDs offered in the GUI's model panel" [8]. Additionally, the function `downloadModel` in `kilin/gui/window.py` forwards the catalog model identifier for explicit download, indicating that only catalog model identifiers are accepted [7]. The `MODEL_CHOICES` are defined as a tuple of GUI model presets, not a runtime availability check [2]. Custom Hugging Face IDs are not explicitly mentioned as being accepted without validation in the context of the GUI's model download process [8].

**Evidence supplied:**
- [1] kilin/gui/model_catalog.py:219-246 (model_choices)
- [2] kilin/gui/model_catalog.py:1-54 (model_catalog)
- [3] kilin/gui/model_catalog.py:47-96 (model_catalog)
- [4] kilin/gui/model_catalog.py:91-112 (model_catalog)
- [5] kilin/gui/model_catalog.py:152-190 (model_catalog)
- [6] kilin/gui/engine.py:1589-1625 (ChatEngine.settings)
- [7] kilin/gui/window.py:776-789 (ChatBridge.downloadModel)
- [8] kilin/gui/engine.py:1668-1705 (ChatEngine.download)
- [9] kilin/gui/model_catalog.py:407-423 (downloaded_models)
- [10] kilin/gui/model_catalog.py:566-595 (_download_finished)
- [11] kilin/gui/model_catalog.py:249-301 (cached_model_roles)
- [12] kilin/huggingface.py:264-302 (download_model)
- [13] kilin/huggingface.py:297-335 (download_model)

**Fact checklist:**
- [ ] The GUI catalog lists suggested presets, not an allowlist.
- [ ] The download route validates model IDs but also accepts custom Hugging Face identifiers and local paths.
- [ ] MODEL_CHOICES is distinct from download validation.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
The GUI catalog lists suggested presets, not an allowlist. The download route validates model IDs but also accepts custom Hugging Face identifiers and local paths. MODEL_CHOICES is distinct from download validation.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=1.0, abstained=True, abstention_correct=False, verbatim_overlap_chars=43

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## A21
**Question:** According to KíLín's context-expansion tutorial, what extra code relationships are included for a named function?

**Answer:**
According to KíLín's context-expansion tutorial, the extra code relationships included for a named function are direct function neighbors (when relationship expansion is requested) and the named functions' most relevant callees. These relationships are part of the `related_functions` attribute in the `ContextExpansionPlan` class [1]. Additionally, the tutorial mentions that the additions depend on the code graph, available chunks, and expansion budgets, and they supplement the normal retrieval ranking without changing its scores [2].

**Evidence supplied:**
- [1] kilin/retrievals/context_expansion.py:230-257 (ContextExpansionPlan)
- [2] tutorials/130_context_expansion.ipynb:1-12
- [3] kilin/retrievals/context_expansion.py:199-233 (ContextExpansionPlan)
- [4] kilin/retrievals/context_expansion.py:128-150 (context_expansion)
- [5] kilin/retrievals/document_reading.py:82-126 (document_reading)
- [6] kilin/retrievals/context_expansion.py:299-316 (plan_context_expansion)
- [7] kilin/retrievals/context_expansion.py:702-720 (_has_relationship)
- [8] kilin/retrievals/context_expansion.py:91-130 (context_expansion)
- [9] kilin/retrievals/context_expansion.py:1154-1190 (_function_is_named)
- [10] kilin/retrievals/context_expansion.py:260-300 (plan_context_expansion)
- [11] kilin/retrievals/context_expansion.py:915-947 (names_code)
- [12] kilin/retrievals/context_expansion.py:1041-1082 (_chunks_for_functions)
- [13] kilin/retrievals/context_expansion.py:485-520 (expand_retrieval_context)

**Fact checklist:**
- [ ] The exact function and direct graph neighbors can be included.
- [ ] For calls this includes direct callers and direct callees.
- [ ] The extra evidence follows rather than changes RRF results.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
The exact function and direct graph neighbors can be included. For calls this includes direct callers and direct callees. The extra evidence follows rather than changes RRF results.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=None, abstained=False, abstention_correct=True, verbatim_overlap_chars=20

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## A22
**Question:** What query string layout does KíLín's Qwen3 embedding format use, and who applies it?

**Answer:**
KíLín's Qwen3 embedding format uses a query string layout with two lines: one starting with "Instruct:" followed by the retrieval instruction, and another starting with "Query:" followed by the user question. This layout is defined by the `format_qwen3_query` function in the `kilin/query_formats.py` file [2]. The function takes a question and an instruction, strips surrounding whitespace, ensures the instruction is a single line, and formats them into the specified layout [4]. The `EmbeddingSession` class's `embed_query` method uses this formatted query text when embedding a query, as it expects the query to be formatted for the selected embedding model [7]. The `RAGSession` class's `_format_query` method applies this format when the query format is set to "qwen3", using the retrieval instruction from the project's behavior configuration [6].

**Evidence supplied:**
- [1] kilin/gui/defaults.json:22-25
- [2] kilin/query_formats.py:1-49 (query_formats)
- [3] kilin/gui/defaults.json:26-26
- [4] kilin/query_formats.py:79-119 (format_qwen3_query)
- [5] kilin/kilin_defaults.json:2-11
- [6] kilin/rag.py:8091-8115 (RAGSession._format_query)
- [7] kilin/embeddings.py:451-490 (EmbeddingSession.embed_query)
- [8] kilin/query_formats.py:46-78 (query_formats)

**Fact checklist:**
- [ ] The formatter builds Instruct: ... followed by Query: ... .
- [ ] It is model-specific, not a universal embedding format.
- [ ] Callers apply format_qwen3_query; EmbeddingSession does not prefix the query automatically.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
The formatter builds Instruct: ... followed by Query: ... . It is model-specific, not a universal embedding format. Callers apply format_qwen3_query; EmbeddingSession does not prefix the query automatically.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=1.0, abstained=False, abstention_correct=True, verbatim_overlap_chars=18

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---
