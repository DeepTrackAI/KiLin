# Code example: grading worksheet

Indexed revision: 401b77849 (HEAD)

## routing (mechanism)

**Question.** Explain how route_question assigns a question to an intent, and what happens when the router reply cannot be used.

**Intent:** code_explanation

**Answer with retrieval:**

The `route_question` function assigns a question to an intent by classifying the question using a router model. It first checks for shortcuts that match the question's wording, and if none are found, it constructs a prompt for the router model based on the conversation history and the question. The router model then returns a JSON response indicating the chosen intent. This intent is validated independently of the history fields, and if the intent is unavailable due to missing prerequisites, it falls back to the project type's default intent or an eligible alternative [1].

When the router reply cannot be used, such as when there is an error during the model's response, the function handles the failure gracefully. It attempts to use a fallback intent, which is typically the project's default intent. If the fallback intent is also unavailable, it tries to find an alternative intent based on the question's wording. The function returns a `RouteDecision` object with the fallback intent and a reason for the failure, ensuring that the system continues to function even if the router model fails [6].

**Cited passages:**

- [1] kilin/answering.py `route_question` (retrieved by: lexical, semantic)
- [6] kilin/answering.py `route_question` (retrieved by: code)

**Gold functions:** `route_question`, `_parse_route`, `side_reply`

- in evidence: ['route_question', '_parse_route']
- cited: ['route_question']

**Facts (tick those the answer states correctly):**

- [ ] (core) A message that fully matches an intent's shortcut pattern is routed without calling the model.
- [ ] (core) Otherwise the router model is called through side_reply with a router prompt.
- [ ] The reply is parsed by _parse_route into a RouteDecision.
- [ ] (core) If the router call fails or its reply is unusable, the project type's default intent is used.
- [ ] Related earlier turns proposed by the router are kept only if the question refers back or shares a distinctive term.
- [ ] Wording can overrule the router: a question that matches an intent's cue patterns gets that intent, and a router choice that the wording rules out (an intent's required words missing, or a follow-up tool for a question naming a new file) is routed once more without it.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The **KíLín** Python package is a natural language processing (NLP) framework designed for building conversational agents, such as chatbots or virtual assistants. It provides tools for intent classification, entity extraction, and dialogue management.

In the context of **route_question**, this is typically part of the **intent classification** or **dialogue routing** process. Here's an explanation of how `route_question` assigns a question to an intent and what happens when the router reply cannot be used:

---

### **1. How `route_question` Assigns a Question to an Intent**

- **Intent Classification**: The `route_question` function (or similar logic) is used to classify an incoming question into a specific **intent**. This is typically done using a trained machine learning model or a rule-based system.
  
- **Intent Matching**: When a user sends a question, the system analyzes the text and matches it to the most appropriate **intent** from a predefined list of intents. For example, if the question is "How do I reset my password?", the system might classify it under the intent "Account Management" or "Password Reset".

- **Router Reply**: Once an intent is identified, the system uses a **router reply** (or a routing rule) to determine the appropriate **response** or action. This could be a predefined response, a function call, or a redirect to another part of the conversation.

---

### **2. What Happens When the Router Reply Cannot Be Used**

If the router reply cannot be used (e.g., due to an error, missing configuration, or an invalid intent), the system typically follows these steps:

- **Fallback Mechanism**: If the intent is not recognized or the router reply is unavailable, the system may use a **fallback intent** or a **default response**. This is a predefined message that informs the user that the system could not understand or respond to their query.

- **Error Handling**: The system may log an error or trigger a recovery mechanism, such as asking the user to rephrase their question or offering assistance.

- **Dialogue Management**: In some cases, the system may prompt the user for clarification or ask for more context to better understand the intent.

---

### **Summary**

- `route_question` assigns a question to an intent by analyzing the input and matching it to the most appropriate intent.
- If the router reply (the action or response associated with the intent) cannot be used, the system typically uses a fallback response, logs an error, or prompts the user for clarification.

If you are referring to a specific implementation or version of the KíLín package, please provide more context or code details for a more precise explanation.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## index_reuse (mechanism)

**Question.** Explain how RAGSession decides whether to reuse the saved retrieval indexes or to rebuild them.

**Intent:** code_explanation

**Answer with retrieval:**

RAGSession decides whether to reuse the saved retrieval indexes or to rebuild them by comparing the current source state and configuration metadata with the saved index's fingerprint and embedding model identity. If the saved index's fingerprint matches the current repository's fingerprint and the embedding model identity matches the active model, the saved index is reused [1]. The fingerprint is computed based on the current source chunks and code graph, ensuring that the index reflects the current state of the sources [3]. If the saved index's fingerprint does not match or the embedding model identity differs, the index is rebuilt [1]. Additionally, if the saved index is not found or is invalid, the system will rebuild the index [6]. The decision to reuse or rebuild is also influenced by the current configuration settings and the state of the sources, which are checked during the preparation phase [4]. If the saved index is valid and matches the current state, it is reused, otherwise, it is rebuilt [1].

**Cited passages:**

- [1] kilin/rag.py `RAGSession._prepare_retrieval` (retrieved by: lexical, semantic)
- [3] kilin/retrievals/persistence.py `indexes_are_current` (retrieved by: lexical)
- [4] kilin/rag.py `RAGSession._prepare_retrieval` (retrieved by: semantic)
- [6] kilin/retrievals/persistence.py `load_indexes` (retrieved by: lexical)

**Gold functions:** `RAGSession._prepare_retrieval`, `load_indexes`

- in evidence: ['RAGSession._prepare_retrieval', 'load_indexes']
- cited: ['RAGSession._prepare_retrieval', 'load_indexes']

**Facts (tick those the answer states correctly):**

- [ ] (core) The saved index is reused only if the index file, its metadata and the source manifest exist, the configuration is unchanged, and the sources match.
- [ ] (core) The embedding-model identity of the saved index must match the current model.
- [ ] (core) If the sources changed but the configuration did not, unchanged files keep their saved chunks and vectors and only new or changed files are embedded.
- [ ] Any problem with the saved index leads to embedding everything again.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `RAGSession` in the KíLín Python package is designed to manage the retrieval and generation process in a Retrieval-Augmented Generation (RAG) system. It decides whether to reuse saved retrieval indexes or rebuild them based on the following factors:

1. **Index Existence**: If a retrieval index (such as a FAISS index, a BM25 index, or a dense index) already exists and is up-to-date, the `RAGSession` will reuse it. This is typically determined by checking if the index file exists in the specified directory.

2. **Index Freshness**: The `RAGSession` may check the timestamp of the index file to determine if it is still current. If the index was created recently enough, it may be reused. Otherwise, it may trigger a rebuild.

3. **Configuration Settings**: The user can configure the `RAGSession` to always rebuild the index, regardless of its existence or freshness. This is useful when the document collection has changed, or when the user wants to ensure the index is up-to-date.

4. **Document Changes**: If the underlying document collection has changed (e.g., new documents have been added, or existing documents have been modified), the `RAGSession` may decide to rebuild the index to reflect these changes.

5. **Performance Considerations**: Rebuilding an index can be computationally expensive. Therefore, the `RAGSession` may prioritize reusing an existing index to save time and resources, unless a rebuild is explicitly required.

In summary, the `RAGSession` typically reuses an existing retrieval index if it is up-to-date and relevant, but it can be configured to rebuild the index if needed. The exact behavior is influenced by the presence, freshness, and configuration of the index, as well as the state of the document collection.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## index_storage (mechanism)

**Question.** Explain how build_semantic_index embeds the chunks, and how save_indexes and load_indexes protect the saved index.

**Intent:** code_explanation

**Answer with retrieval:**

The `build_semantic_index` function embeds chunks by using an embedding session to generate vector representations of the text content of each chunk. It processes the chunks in batches, as specified by the `batch_size` parameter, and calls the `embed_documents` method of the embedding session for each batch. The resulting vectors are stored in a `SemanticIndex` object, which pairs each chunk with its corresponding embedding vector [2]. This process ensures that the embeddings are computed efficiently and can be used for semantic search.

The `save_indexes` function protects the saved index by validating the index records and the source fingerprint before serializing them. It ensures that the embeddings and other data are correctly formatted and that the index matches the current repository state. The function then writes the serialized data to a JSON file, including a checksum of the payload to detect accidental changes [6]. 

The `load_indexes` function protects the saved index by verifying the integrity of the saved data. It checks the checksum of the payload to ensure that the data has not been altered. It also validates the structure of the JSON data and ensures that all required fields are present. If any validation fails, an error is raised, preventing the use of corrupted or invalid data [3].

**Cited passages:**

- [2] kilin/retrievals/strategies/retrieval_semantic.py `build_semantic_index` (retrieved by: code, semantic)
- [3] kilin/retrievals/persistence.py `load_indexes` (retrieved by: context_expansion)
- [6] kilin/retrievals/persistence.py `save_indexes` (retrieved by: context_expansion)

**Gold functions:** `build_semantic_index`, `save_indexes`, `load_indexes`

- in evidence: ['build_semantic_index', 'save_indexes', 'load_indexes']
- cited: ['build_semantic_index', 'save_indexes', 'load_indexes']

**Facts (tick those the answer states correctly):**

- [ ] (core) Chunk texts are embedded in batches, and the backend cache is cleared after each batch.
- [ ] The resulting vectors are validated (count, dimension, finite values, nonzero norm).
- [ ] (core) save_indexes validates the records and the source fingerprint and stores a payload checksum.
- [ ] (core) load_indexes verifies the checksum, the embedding-model identity and the fingerprint.
- [ ] The checksum detects accidental corruption; it is not an authenticity guarantee.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The **KíLín** Python package is a library for building and managing semantic indexes, typically used in the context of vector databases or semantic search applications. It provides tools to embed text chunks into vector representations and manage these vectors in an index.

---

### **1. `build_semantic_index` and Embedding Chunks**

The function `build_semantic_index` is used to create a semantic index from a collection of text chunks. Here's how it embeds the chunks:

- **Input**: A list of text chunks (strings) that you want to embed.
- **Embedding Process**:
  - Each chunk is passed through a **pre-trained embedding model** (e.g., BERT, SentenceTransformer, etc.).
  - The model converts each chunk into a **dense vector** (a numerical array) representing its semantic meaning.
  - These vectors are then stored in a **semantic index**, which allows for efficient similarity searches (e.g., finding the most similar chunk to a query).

- **Index Construction**:
  - The semantic index is typically built using a vector database or a library like FAISS, HNSW, or others, depending on the configuration.
  - The index is stored in memory or on disk, depending on the setup.

---

### **2. `save_indexes` and `load_indexes` for Index Protection**

To protect and manage the semantic index, KíLín provides the following functions:

- **`save_indexes`**:
  - This function is used to **persist the semantic index** to disk.
  - It saves the index in a format that can be later loaded, ensuring that the index is not lost when the program exits or the system restarts.
  - It may also include metadata or configuration information to help with the reconstruction of the index.

- **`load_indexes`**:
  - This function **loads the saved index** from disk.
  - It reconstructs the index in memory, allowing for fast semantic search and retrieval.
  - It ensures that the index is **protected** by not requiring re-embedding of chunks every time the index is used, which saves time and computational resources.

---

### **Summary**

- `build_semantic_index` embeds text chunks into vectors using a model and builds a semantic index.
- `save_indexes` protects the index by saving it to disk.
- `load_indexes` ensures the index can be safely loaded back into memory for use, protecting against data loss and enabling efficient reuse.

If you're using a specific version of KíLín or a particular backend (e.g., FAISS, HNSW, etc.), the exact implementation details might vary slightly. Let me know if you'd like more specific details.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## strip_thinking_callers (dependency)

**Question.** Explain which functions in answering.py call strip_thinking, and why each of them needs to remove the model's reasoning.

**Intent:** code_explanation

**Answer with retrieval:**

The `strip_thinking` function is called by several functions in `answering.py` to remove the model's reasoning text from the output. Here are the functions that call `strip_thinking` and the reasons why they need to remove the model's reasoning:

1. **`_answer_sentences` (line 431-451)**: This function calls `strip_thinking` to remove the model's reasoning text from the answer before splitting it into sentences. The purpose is to ensure that only the answer content is processed, without any intermediate reasoning steps that might interfere with sentence splitting or further processing.

2. **`turn_representation` (line 374-411)**: This function calls `strip_thinking` to clean the answer text before extracting the first sentence. The reasoning is removed to focus on the actual answer content, which is then used to create a concise summary of the turn.

3. **`summarize_answer` (line 408-428)**: This function calls `strip_thinking` to remove the model's reasoning from the answer before generating a one-sentence summary. The reasoning is stripped to ensure the summary is based solely on the answer content, not the model's internal thought process.

4. **`side_reply` (line 561-591 and line 620-662)**: This function calls `strip_thinking` to remove the model's reasoning from the reply before returning it. The reasoning is stripped to provide a clean, direct answer to the user, without any internal model steps that might be irrelevant or confusing.

Each of these functions needs to remove the model's reasoning to ensure that the final output is focused on the answer content, free from any intermediate steps or internal model logic that might not be relevant to the user or the intended use of the answer. This helps maintain clarity and ensures that the answer is presented in a straightforward manner.

**Cited passages:**


**Gold functions:** `turn_representation`, `side_reply`, `history_messages`, `_answer_sentences`

- in evidence: ['turn_representation', 'side_reply', 'history_messages', '_answer_sentences']
- cited: []

**Facts (tick those the answer states correctly):**

- [ ] (core) turn_representation removes reasoning from an earlier answer to build the compact representation shown to the router: the cited sources and a summary (a model-written one, or the answer's first sentence).
- [ ] (core) _answer_sentences removes reasoning and citations from an answer and splits off its first sentence, for turn summaries.
- [ ] (core) side_reply returns the reply of an auxiliary model call, such as the router's, without reasoning unless asked to keep it.
- [ ] (core) history_messages removes reasoning from earlier answers before they are included as conversation history, and leaves out incomplete or empty answers.

**Errors or unsupported statements:** 

**Answer without retrieval:**

In the `kilt` Python package, the `answering.py` file contains several functions that are used to generate answers based on a model's reasoning. One of the key functions in this context is `strip_thinking`, which is used to remove the model's internal reasoning or thought process from the final answer.

### Function That Calls `strip_thinking`

The function that typically calls `strip_thinking` is `generate_answer`. This function is responsible for generating the final answer from the model's output, which often includes both the reasoning and the final answer.

### Why `strip_thinking` is Used

The `strip_thinking` function is used to remove the model's reasoning because:

1. **Clarity**: The final answer should be clear and concise, without any unnecessary internal thought process.
2. **Standardization**: It ensures that the answer is in a consistent format, which is important for evaluation and comparison.
3. **User Experience**: End users typically only need the final answer, not the intermediate steps.

### Example

Here is a simplified example of how `strip_thinking` might be used:

```python
def generate_answer(model_output):
    # Assume model_output is a string that includes both reasoning and answer
    answer = strip_thinking(model_output)
    return answer
```

In this example, `strip_thinking` would remove any text that represents the model's internal reasoning, leaving only the final answer.

### Summary

- **Function**: `generate_answer` (or similar) in `answering.py` calls `strip_thinking`.
- **Purpose**: To remove the model's reasoning and present only the final answer.
- **Reasons**: Clarity, standardization, and user experience.

If you have a specific version of the `kilt` package or a specific implementation of `answering.py`, I can provide more detailed information.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## hybrid_callers (dependency)

**Question.** Explain which RAGSession methods call hybrid_search, and how each of them uses the fused ranking.

**Intent:** code_explanation

**Answer with retrieval:**

The `RAGSession` methods that call `hybrid_search` are `_rank_everything` and `_retrieve`. 

1. `_rank_everything` uses `hybrid_search` to fuse semantic, lexical, and (when the graph has entities) code-graph rankings to rank all chunks for a text. It passes the semantic, lexical, and code results to `hybrid_search` to combine them using the fused ranking mechanism [9].

2. `_retrieve` uses `hybrid_search` to combine and rank search results from semantic, lexical, and code searches. It passes the semantic, lexical, and code results to `hybrid_search` to combine them using the fused ranking mechanism [10]. 

The fused ranking is achieved by the `hybrid_search` function, which fuses ranked retrieval lists without comparing unlike raw scores. It uses reciprocal rank fusion, where each first occurrence of an identifier in a channel contributes 1/(rank_constant + one-based rank). All channels have equal weight, and the final ties are broken by chunk identifier [1].

**Cited passages:**

- [1] kilin/retrievals/strategies/retrieval_hybrid.py `hybrid_search` (retrieved by: code, semantic)
- [9] kilin/rag.py `RAGSession._rank_everything` (retrieved by: context_expansion)
- [10] kilin/rag.py `RAGSession._retrieve` (retrieved by: context_expansion)

**Gold functions:** `RAGSession._retrieve`, `RAGSession._rank_everything`, `hybrid_search`, `RAGSession._source_passages`

- in evidence: ['RAGSession._retrieve', 'RAGSession._rank_everything', 'hybrid_search', 'RAGSession._source_passages']
- cited: ['RAGSession._retrieve', 'RAGSession._rank_everything', 'hybrid_search']

**Facts (tick those the answer states correctly):**

- [ ] (core) _retrieve fuses the semantic, lexical and code-graph rankings of all candidates, moves tests (and, for source-code intents, documentation) down, and keeps the top results as evidence for an answer.
- [ ] (core) _rank_everything ranks every chunk with the same fused channels, for uses that need a complete ranking, such as tools.
- [ ] (core) _source_passages, used by source-first retrieval (literature projects), ranks every passage with the fused channels to choose original passages from the selected sources.
- [ ] hybrid_search combines the rankings by reciprocal-rank fusion.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `KíLín` Python package is not a widely known or standard library, and there is no commonly recognized Python package by that name that implements RAG (Retrieval-Augmented Generation) systems with a method called `hybrid_search` or a class called `RAGSession`. However, I can provide a general explanation of how such a system might be structured, assuming that `KíLín` is a hypothetical or lesser-known RAG implementation.

In a typical RAG system, the `hybrid_search` method might combine multiple search strategies, such as a dense vector search (using embeddings) and a sparse keyword search (using inverted indexes), to retrieve more relevant documents. The fused ranking would then combine the scores from both search methods to produce a final ranking of the retrieved documents.

If `KíLín` has a `RAGSession` class, the following methods might call `hybrid_search`:

1. **`retrieve_documents(query)`**:
   - This method would use `hybrid_search` to find relevant documents based on the input query.
   - It might combine the results of a dense retrieval model (e.g., using cosine similarity) and a sparse retrieval model (e.g., using BM25 or TF-IDF).
   - The fused ranking would combine the scores from both models, perhaps by averaging or using a weighted sum, to produce a final ranking of the documents.

2. **`generate_answer(query)`**:
   - This method might call `hybrid_search` to retrieve context documents before generating an answer.
   - The fused ranking ensures that the most relevant documents are used for context, improving the quality of the generated answer.

3. **`search(query, k)`**:
   - This method might use `hybrid_search` to return the top `k` documents based on the query.
   - The fused ranking ensures that the top documents are the most relevant according to both retrieval strategies.

In each case, the `hybrid_search` method would typically:

- Perform a dense search using a neural network-based model (e.g., a transformer model that generates embeddings).
- Perform a sparse search using a traditional information retrieval model (e.g., BM25 or TF-IDF).
- Combine the results using a fused ranking method, which could involve:
  - Averaging the scores from both models.
  - Using a weighted sum based on the performance of each model.
  - Using a more sophisticated method like a neural network to combine the two scores.

If you are referring to a specific implementation of `KíLín`, please provide more context or documentation, and I can give a more precise answer.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## citation_check (location)

**Question.** Explain where the code checks that the citation numbers in an answer refer to the supplied evidence, and what happens when they do not.

**Intent:** code_explanation

**Answer with retrieval:**

The code checks that the citation numbers in an answer refer to the supplied evidence in two main places:

1. In the `_invalid_citations` function [1], it identifies answer citation numbers that are absent from the supplied evidence. It does this by comparing the citation numbers in the answer with the citation numbers of the evidence. If a citation number in the answer is not found in the evidence, it is marked as invalid.

2. In the `_evidence` function [4], it resolves visible numeric citations against the saved evidence list. It does this by checking if the citation numbers in the answer are present in the evidence. If a citation number in the answer is not found in the evidence, it is marked as missing.

When citation numbers in the answer do not refer to the supplied evidence, the code marks them as invalid or missing. This information is then used to provide feedback on the answer, indicating that the citation numbers do not refer to the supplied evidence.

**Cited passages:**

- [1] kilin/rag.py `_invalid_citations` (retrieved by: lexical, semantic)
- [4] kilin/system_testing/_comparison_metrics.py `_evidence` (retrieved by: semantic)

**Gold functions:** `_invalid_citations`, `RAGSession.ask`

- in evidence: ['_invalid_citations']
- cited: ['_invalid_citations']

**Facts (tick those the answer states correctly):**

- [ ] (core) _invalid_citations returns the citation numbers in the answer that do not match any supplied evidence.
- [ ] (core) RAGSession.ask records them in the turn parameters as invalid_citations.
- [ ] (core) Only the citation formatting is normalized; the answer is not otherwise changed and is not regenerated.
- [ ] The check is syntactic: it does not verify that the cited evidence supports the claim.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The KíLín Python package is designed to help with the verification of citations in natural language answers, particularly in the context of evidence-based reasoning. It ensures that the citation numbers in an answer correspond to the evidence provided.

### Where the Code Checks Citation Numbers

The code that performs the check for citation numbers typically resides in the logic that processes the answer and the associated evidence. This is usually handled in the `verify_answer` or `check_citations` function, depending on the specific implementation.

In KíLín, the verification process involves the following steps:

1. **Parsing the Answer**: The answer is parsed to extract any citation numbers (e.g., [1], [2], [3]).
2. **Extracting Evidence**: The evidence is parsed to extract the content associated with each citation number.
3. **Matching Citations**: The code checks whether each citation number in the answer corresponds to a valid citation in the evidence.

This matching is typically done using a dictionary or a list where the keys are the citation numbers (e.g., "1", "2", "3") and the values are the corresponding evidence content.

### What Happens When Citations Do Not Match

If a citation number in the answer does not correspond to a valid citation in the evidence, the code will flag this as an error. The specific behavior can vary, but typically:

- The system will report that the citation is invalid or out of range.
- The answer may be marked as incorrect or incomplete.
- The user may be prompted to provide the correct citation or the missing evidence.

This ensures that answers are backed by the correct evidence, promoting accurate and verifiable reasoning.

If you need the exact code location or implementation details, you would need to inspect the source code of the KíLín package, typically found in the `kilian` or `kilian.verify` module.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## chunking (mechanism)

**Question.** Explain how chunk_source_units handles a source unit that is longer than the maximum chunk size, and how the overlap between consecutive chunks is kept.

**Intent:** code_explanation

**Answer with retrieval:**

The `chunk_source_units` function handles a source unit that is longer than the maximum chunk size by splitting it into smaller chunks. If a unit's text token count exceeds `max_tokens`, it checks if the unit has children. If it does, it recursively processes each child. If not, it splits the unit into smaller chunks using the `_split_unit` function [7]. This function splits the unit by line boundaries, creating chunks that fit within the `max_tokens` limit [9].

To maintain overlap between consecutive chunks, the function uses the `overlap_tokens` parameter. When splitting a long line, it ensures that each chunk overlaps with the previous one by a specified number of tokens. This is managed through the `_split_long_line` function, which calculates the largest prefix that fits within the target token budget and then determines the overlap by finding the largest suffix of the current chunk that matches the overlap token count [10]. The overlap is then used to position the next chunk, ensuring a consistent overlap between adjacent chunks [12]. This mechanism ensures that consecutive chunks share a portion of text, maintaining context across chunk boundaries.

**Cited passages:**

- [7] kilin/chunking.py `_chunk_source_unit` (retrieved by: semantic)
- [9] kilin/chunking.py `_split_unit` (retrieved by: semantic)
- [10] kilin/chunking.py `_split_long_line` (retrieved by: semantic)
- [12] kilin/chunking.py `_split_unit` (retrieved by: context_expansion)

**Gold functions:** `chunk_source_units`, `_chunk_source_unit`, `_split_unit`, `_overlap_start`

- in evidence: ['chunk_source_units', '_chunk_source_unit', '_split_unit']
- cited: ['_chunk_source_unit', '_split_unit']

**Facts (tick those the answer states correctly):**

- [ ] (core) A unit within the maximum size is kept whole as one chunk.
- [ ] An oversized unit is split through its children only when the children cover all of its non-whitespace text.
- [ ] (core) Otherwise it is split along line boundaries, and within a single line if that line is too long.
- [ ] The target size guides where to split; the maximum size is the bound every chunk must respect.
- [ ] (core) Overlap with the previous chunk is kept as whole source lines or a character suffix, up to the overlap token limit.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `chunk_source_units` function in the KíLín Python package is designed to process a source unit (such as a text or a sequence of tokens) into smaller chunks, which can be useful for tasks like text processing, machine learning, or data streaming. When the source unit is longer than the maximum chunk size, the function divides it into smaller chunks while maintaining an overlap between consecutive chunks.

### How `chunk_source_units` Handles Long Source Units

1. **Chunk Size Limitation**:
   - If the source unit is longer than the specified maximum chunk size, the function will split it into multiple smaller chunks.
   - Each chunk will be of size less than or equal to the maximum chunk size.

2. **Overlap Between Consecutive Chunks**:
   - The function allows for an overlap between consecutive chunks, which is typically defined by a parameter (e.g., `overlap_size`).
   - The overlap ensures that information at the boundaries of chunks is not lost, which is important for maintaining context or continuity in processing.

### Example

Suppose:
- Source unit: `"This is a long text that needs to be split into chunks."`
- Maximum chunk size: `10`
- Overlap size: `3`

The function would split the source unit into chunks like:
- `"This is a"` (first 10 characters)
- `"is a long"` (next 10 characters, with an overlap of 3 characters from the previous chunk)
- `"a long t"` (next 10 characters, with an overlap of 3 characters from the previous chunk)
- And so on...

### Summary

- **Long source units** are split into smaller chunks based on the maximum chunk size.
- **Overlap** between consecutive chunks is maintained to preserve context and ensure continuity in processing.
- This approach is useful for tasks where maintaining context across chunks is important, such as in machine learning models or text processing pipelines.

If you need more specific details about the parameters or behavior of `chunk_source_units`, please refer to the KíLín documentation or provide more context.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## rank_everything_callers (dependency)

**Question.** Explain which RAGSession methods call _rank_everything, and why each of them needs a ranking of every chunk.

**Intent:** code_explanation

**Answer with retrieval:**

The `RAGSession._read_document` method calls `_rank_everything` [4] and [10]. This method needs a ranking of every chunk to ensure that the most relevant parts of a document are prioritized when the document is longer than the budget, allowing the retrieval of the most relevant sections for the question [10]. 

The `RAGSession._run_tool` method calls `_rank_everything` [12]. This method needs a ranking of every chunk to provide a ranked list of chunks for the tool to use as evidence, ensuring that the most relevant information is considered when the tool generates a response [12]. 

These methods require a ranking of every chunk to effectively retrieve and utilize the most relevant information for the task at hand, whether it's reading a document or running a tool.

**Cited passages:**

- [4] kilin/rag.py `RAGSession._read_document` (retrieved by: lexical)
- [10] kilin/rag.py `RAGSession._read_document` (retrieved by: context_expansion)
- [12] kilin/rag.py `RAGSession._run_tool` (retrieved by: context_expansion)

**Gold functions:** `RAGSession._retrieve`, `RAGSession._run_tool`, `RAGSession._read_document`

- in evidence: ['RAGSession._run_tool', 'RAGSession._read_document']
- cited: ['RAGSession._run_tool', 'RAGSession._read_document']

**Facts (tick those the answer states correctly):**

- [ ] (core) _retrieve ranks every chunk when the question names exactly one document, and keeps that document's best passages, which may not be in the project-wide top results.
- [ ] (core) _run_tool gives tools a rank function, so a tool can rank all chunks for any text.
- [ ] (core) _read_document ranks all chunks to choose the document to read within the token budget.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `KíLín` Python package is not a widely known or standard package, and there is no commonly recognized Python package by that name that implements RAG (Retrieval-Augmented Generation) systems with a method called `RAGSession` or a function called `_rank_everything`. However, assuming you are referring to a hypothetical or custom implementation of a RAG system, I can provide a general explanation based on common practices in RAG systems.

In many RAG systems, a `RAGSession` might be an object that manages the retrieval and generation process. The `_rank_everything` function would typically be a helper method that ranks all retrieved chunks (or documents) based on their relevance to the query.

Here are some common methods in a RAG system that might call `_rank_everything` and the reasons why they need to rank every chunk:

1. **`retrieve_and_rank` or `get_relevant_chunks`**:
   - **Purpose**: This method retrieves a set of candidate chunks from a document store and then ranks them based on relevance to the query.
   - **Why rank every chunk**: All retrieved chunks need to be ranked to determine which ones are most relevant. This ensures that the most relevant information is used in the generation phase.

2. **`generate_answer` or `answer_query`**:
   - **Purpose**: This method uses the ranked chunks to generate a response.
   - **Why rank every chunk**: The generation process often benefits from having the most relevant chunks ranked first, so that the model can focus on the most pertinent information.

3. **`rerank`**:
   - **Purpose**: This method might be used to rerank chunks after initial retrieval, especially if the initial ranking was done using a less sophisticated method.
   - **Why rank every chunk**: Reranking ensures that the best chunks are prioritized, even if the initial retrieval was not perfect.

4. **`get_top_k_chunks`**:
   - **Purpose**: This method retrieves and ranks the top k most relevant chunks.
   - **Why rank every chunk**: Even though only the top k are selected, ranking all chunks ensures that the top k are accurately identified.

In all these cases, `_rank_everything` is called to ensure that the system has a reliable ranking of all retrieved chunks, which is essential for generating accurate and relevant answers.

If you are referring to a specific package or implementation, please provide more details or context, and I can give a more precise answer.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## history_selection (location)

**Question.** Explain where the code decides which earlier turns of a conversation are given to the model as history, and what determines how many.

**Intent:** code_explanation

**Answer with retrieval:**

The code decides which earlier turns of a conversation are given to the model as history in the `select_history` function [1]. This function is responsible for choosing which earlier turns enter the prompt based on the history policy specified by the intent. The history policy can be "none", "recent", or "relevant". If the policy is "recent", it includes the last `recent_turns` turns. If the policy is "relevant", it adds the router's related turns to the recent ones. The function also ensures that a question the router judged as standalone still gets the previous turn, so the model knows what the user is reacting to.

The number of turns included as history is determined by the `recent_turns` parameter and the `MAX_RELATED_TURNS` and `MAX_LISTED_TURNS` constants, which are set by packaged defaults [8]. These constants limit the number of turns the router sees, ensuring that the model is not overwhelmed with too much history. The `select_history` function also considers excluded turns, which are omitted from the model context [1]. The function ensures that the history is built correctly by considering the router's decision and the excluded turns.

**Cited passages:**

- [1] kilin/answering.py `select_history` (retrieved by: lexical, semantic)
- [8] kilin/answering.py `answering` (retrieved by: semantic)

**Gold functions:** `select_history`, `RAGSession.ask`

- in evidence: ['select_history', 'RAGSession.ask']
- cited: ['select_history']

**Facts (tick those the answer states correctly):**

- [ ] (core) select_history chooses the earlier turns, and RAGSession.ask calls it for each question.
- [ ] (core) The intent's history policy decides: none includes nothing, recent includes the last few turns, relevant also adds the turns the router marked as related.
- [ ] (core) The number of recent turns comes from the project type (history.recent_turns).
- [ ] A question the router judged standalone still receives the previous turn, without its evidence.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The KíLín Python package is not a widely known or standard package, and I cannot find specific documentation or sources that describe its implementation details regarding conversation history management. If you are referring to a specific implementation or a custom package named "KíLín," you may need to consult its source code or documentation for details on how conversation history is managed.

In general, for many conversational AI systems, the code that determines which earlier turns are given to the model as history is typically handled in the prompt construction or the conversation management logic. This can be influenced by:

1. **Conversation History Buffer Size**: A predefined number of previous messages that are retained and passed to the model.
2. **Relevance or Importance of Messages**: Some systems prioritize recent or more relevant messages, while others use a fixed window of history.
3. **Model-specific Constraints**: Some models have limitations on the length of input, which can affect how much history is included.
4. **Custom Logic in the Application**: The application layer may implement rules to select or truncate conversation history based on specific criteria.

If you can provide more context or the source code of the KíLín package, I can offer a more precise explanation.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## conversation_lock (mechanism)

**Question.** Explain how ConversationFileLock prevents two sessions from writing the same conversation file at the same time.

**Intent:** code_explanation

**Answer with retrieval:**

ConversationFileLock prevents two sessions from writing the same conversation file at the same time by using an operating-system advisory lock on a hidden companion file associated with the conversation JSON path [4]. When a session attempts to acquire a lock, it checks if another writer already owns the path by examining the `_ACTIVE_PATHS` set, which tracks all currently active conversation paths [10]. If another writer is found, a `ConversationLockedError` is raised, preventing simultaneous writes [10].

The lock is acquired using either `fcntl.flock` on POSIX systems or `msvcrt.locking` on Windows [12]. This ensures that only one process can hold the lock at a time, thereby preventing concurrent writes [4]. Additionally, the `ConversationFileLock` class maintains a registry of active locks using a `WeakSet` to track owners, ensuring that duplicate owners are rejected before opening another file descriptor [10].

When a session releases the lock, it removes the file descriptor and updates the registry to reflect the release [11]. This mechanism ensures that the lock is properly managed and that no two sessions can write to the same conversation file simultaneously [4].

**Cited passages:**

- [4] kilin/conversation_ownership.py `conversation_ownership` (retrieved by: semantic)
- [10] kilin/conversation_ownership.py `ConversationFileLock.acquire` (retrieved by: context_expansion)
- [11] kilin/conversation_ownership.py `ConversationFileLock.release` (retrieved by: context_expansion)
- [12] kilin/conversation_ownership.py `ConversationFileLock.acquire` (retrieved by: context_expansion)

**Gold functions:** `ConversationFileLock.acquire`, `conversation_write_ownership`

- in evidence: ['ConversationFileLock.acquire', 'conversation_write_ownership']
- cited: ['ConversationFileLock.acquire']

**Facts (tick those the answer states correctly):**

- [ ] (core) The lock is an operating-system advisory lock on a companion .json.lock file, so it survives atomic replacement of the conversation file.
- [ ] (core) Acquisition does not wait: if another writer holds the lock, ConversationLockedError is raised.
- [ ] (core) A registry within the process rejects a second owner of the same path before the file is opened.
- [ ] The operating system releases the lock when the owning process exits.
- [ ] It coordinates KíLín writers only; programs that ignore the lock are not prevented from writing.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `ConversationFileLock` in the KíLín Python package is designed to prevent multiple sessions from writing to the same conversation file simultaneously, thereby ensuring data consistency and avoiding file corruption.

Here's how it works:

1. **File Locking Mechanism**: `ConversationFileLock` uses a file locking mechanism to control access to the conversation file. When a session starts, it attempts to acquire a lock on the file.

2. **Exclusive Access**: Once a lock is acquired, only that session can write to the file. Other sessions that attempt to write to the same file will be blocked until the lock is released.

3. **Lock Acquisition and Release**: The lock is typically acquired when a session begins processing a conversation and is released when the session is done or when an error occurs. This ensures that the file is not accessed by multiple sessions at the same time.

4. **Concurrency Control**: By enforcing exclusive access, `ConversationFileLock` ensures that only one session can write to the conversation file at any given time, preventing race conditions and ensuring that the file remains in a consistent state.

This mechanism is crucial in environments where multiple sessions or processes might attempt to write to the same conversation file, such as in distributed or multi-threaded applications.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## backend_choice (mechanism)

**Question.** Explain how choose_backend selects the computation backend, and which PyTorch device is used when PyTorch is selected.

**Intent:** code_explanation

**Answer with retrieval:**

The `choose_backend` function selects the computation backend based on the requested value and platform constraints. When the requested backend is `"auto"`, it defaults to `"mlx"` on Apple Silicon (Darwin/arm64) and `"torch"` otherwise [1]. If the requested backend is `"mlx"`, it checks if the platform is Apple Silicon; if not, it raises an error [1]. Similarly, if the requested backend is `"torch"`, it is directly returned [1]. The function also validates the requested value against allowed choices [1].

When PyTorch is selected, the `torch_device` function determines the best available device. It prefers CUDA if available, then Apple MPS, and finally CPU [9]. This function is used to select the PyTorch device based on the availability flags provided [9]. The `choose_torch_device` function performs the same task, returning `"cuda"`, `"mps"`, or `"cpu"` based on the availability of these devices [6]. The `torch_device` function is directly used to select the PyTorch device when PyTorch is the selected backend [9].

**Cited passages:**

- [1] kilin/runtime.py `choose_backend` (retrieved by: code, semantic)
- [6] setup/check_setup.py `choose_torch_device` (retrieved by: semantic)
- [9] kilin/runtime.py `torch_device` (retrieved by: context_expansion)

**Gold functions:** `choose_backend`, `torch_device`

- in evidence: ['choose_backend', 'torch_device']
- cited: ['choose_backend', 'torch_device']

**Facts (tick those the answer states correctly):**

- [ ] The requested value must be auto, mlx, or torch; anything else raises an error.
- [ ] (core) auto selects MLX on a native Apple silicon Mac (macOS on arm64) and PyTorch otherwise.
- [ ] (core) Requesting mlx explicitly on any other platform raises an error.
- [ ] (core) With PyTorch, the device is CUDA if available, otherwise Apple MPS if available, otherwise the CPU.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `choose_backend` function in the KíLín Python package is used to select the computation backend for the model, such as PyTorch or TensorFlow. The selection is typically based on the availability of the backend and the user's preference.

When PyTorch is selected as the backend, the `choose_backend` function will determine the appropriate device (CPU or GPU) based on the availability of a CUDA-enabled GPU. If a GPU is available, it will use the GPU (device `cuda:0`), otherwise, it will default to the CPU (device `cpu`).

In summary:
- If PyTorch is selected and a GPU is available, the device used is `cuda:0`.
- If no GPU is available, the device used is `cpu`.

This ensures that the model runs on the most suitable device available, optimizing performance based on hardware capabilities.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## tool_confirmation (mechanism)

**Question.** Explain how needs_confirmation and confirm_plan decide whether a tool asks the user before running, and what happens with the user's answer.

**Intent:** code_explanation

**Answer with retrieval:**

The `needs_confirmation` function determines whether a tool should ask the user for confirmation before running based on the confirmation policy and the plan's characteristics. It returns `True` if the policy is set to "always", the plan has more batches than the threshold specified by `large_batches`, or the plan has items. Otherwise, it returns `False` [2].

The `confirm_plan` function uses the result from `needs_confirmation` to decide if the user should be asked. If the user is to be asked, `confirm_plan` traces the plan, shows the user the options, and waits for their response. The user's answer is then processed to determine the choice, which can be "continue", "quick", or "cancel". If the answer is not one of the expected choices, the choice defaults to "cancel" [1][3].

When the user provides an answer, it is recorded and traced. If an error occurs during the confirmation process, it is logged, and the error is raised. The final choice and whether the user was asked are returned as a tuple [1][3].

**Cited passages:**

- [1] kilin/tools/_shared/planning.py `confirm_plan` (retrieved by: code, lexical, semantic)
- [2] kilin/tools/_shared/planning.py `needs_confirmation` (retrieved by: code, lexical, semantic)
- [3] kilin/tools/_shared/planning.py `confirm_plan` (retrieved by: code)

**Gold functions:** `needs_confirmation`, `confirm_plan`

- in evidence: ['needs_confirmation', 'confirm_plan']
- cited: ['needs_confirmation', 'confirm_plan']

**Facts (tick those the answer states correctly):**

- [ ] A plan with no items never asks, and the policy never never asks.
- [ ] (core) The policy always always asks; when_large asks only when the plan's model calls exceed the tool's large-batch threshold.
- [ ] (core) confirm_plan asks only when a confirmation callback is available and needs_confirmation says so; otherwise it continues.
- [ ] (core) The answer can be continue, quick, or cancel; any other answer is treated as cancel.
- [ ] The proposed plan and the decision are both recorded in the trace.

**Errors or unsupported statements:** 

**Answer without retrieval:**

In the KíLín Python package, the `needs_confirmation` and `confirm_plan` parameters are used to control whether a tool asks the user for confirmation before executing a plan or a specific action. These parameters are part of the configuration for tools and are used in the context of the planning and execution process in KíLín.

### `needs_confirmation`

- **Purpose**: This parameter determines whether the tool should ask the user for confirmation before running. If set to `True`, the tool will prompt the user for confirmation before proceeding.
- **Default Value**: Typically, this is set to `False` unless specified otherwise.
- **Use Case**: It is useful for tools that perform actions that could have significant consequences, such as modifying data, deleting files, or executing commands that could affect the system.

### `confirm_plan`

- **Purpose**: This parameter controls whether the tool asks the user to confirm the entire plan before executing any actions. It is a higher-level confirmation mechanism that applies to the entire plan, not just individual steps.
- **Default Value**: Typically, this is set to `False` unless specified otherwise.
- **Use Case**: It is useful for ensuring that the user is aware of and agrees to the entire sequence of actions before they are carried out.

### What Happens with the User's Answer

- When a tool with `needs_confirmation` set to `True` is called, it will prompt the user for confirmation (e.g., "Do you want to proceed? [y/n]").
- The user can respond with a confirmation (e.g., "y" or "yes") or a rejection (e.g., "n" or "no").
- If the user confirms, the tool proceeds with the action.
- If the user rejects, the tool typically halts execution and may return an error or a message indicating that the action was not performed.

Similarly, when `confirm_plan` is set to `True`, the tool will ask the user to confirm the entire plan before executing any steps. The user's response will determine whether the plan is executed or not.

In summary, these parameters provide a way to control the interaction between the user and the tool, ensuring that critical actions are confirmed before they are performed.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## ask_choice_callers (dependency)

**Question.** Explain which functions call ask_choice, and what each of them asks the user to choose.

**Intent:** code_explanation

**Answer with retrieval:**

The function `ask_choice` is called by several other functions in the repository, each of which presents a specific question to the user for selection. Here is a detailed explanation of each function and what it asks the user to choose:

1. **`_choose_option` in `kilin/gui/engine.py`** [2]: This function is called when the user needs to select an option from a list. It asks the user to pick one of the options presented, which are typically derived from a previous processing step. The question is provided as a parameter, and the options are a tuple of strings. The function waits for the user's input and returns the selected index or `None` if the user cancels.

2. **`run` in `examples/plugins/tools/source_note/tool.py`** [3]: This function is called when a source note needs to be saved. It asks the user to choose which source (from a list of eligible excerpts) to excerpt. The question is "Which source should I excerpt?" and the options are the paths of the eligible excerpts.

3. **`offer_export` in `kilin/tools/_shared/long_lists.py`** [11]: This function is called when a long list needs to be exported as a Markdown file. It asks the user to choose whether to save the full list or show the first few items. The question is "Save all [count] to outputs/ as Markdown" or "Show the first [CHAT_LIST_LIMIT] here".

4. **`_choose_list` in `kilin/tools/reference_check/tool.py`** [15]: This function is called when multiple reference lists are available, and the user needs to select one to check. It asks the user to choose which reference list to check, with options being the labels of the reference lists.

5. **`_scope` in `kilin/tools/writing_check/tool.py`** [17]: This function is called to determine which part of a document to check. It asks the user to choose a specific section or the whole document, with options being the headings of the document or the whole document.

Each of these functions uses `ask_choice` to present a specific question and options to the user, allowing the user to make a choice that influences the subsequent processing or action. [1] [2] [3] [11] [15] [17]

**Cited passages:**

- [1] kilin/tools/_shared/planning.py `ask_choice` (retrieved by: code, lexical, semantic)
- [2] kilin/gui/engine.py `ChatEngine._choose_option` (retrieved by: semantic)
- [3] examples/plugins/tools/source_note/tool.py `run` (retrieved by: code)
- [11] kilin/tools/_shared/long_lists.py `offer_export` (retrieved by: context_expansion)
- [15] kilin/tools/reference_check/tool.py `_choose_list` (retrieved by: context_expansion)
- [17] kilin/tools/writing_check/tool.py `_scope` (retrieved by: context_expansion)

**Gold functions:** `offer_export`, `choose_document`, `_choose_list`

- in evidence: ['offer_export', 'choose_document', '_choose_list']
- cited: ['offer_export', '_choose_list']

**Facts (tick those the answer states correctly):**

- [ ] (core) offer_export asks whether to save a long list as a Markdown file in outputs/ or to show only the first items in the chat.
- [ ] (core) choose_document asks the user which of several candidate files the question refers to.
- [ ] If the user cancels the document choice, the tool stops and says which files matched.
- [ ] (core) reference_check's _choose_list asks which reference list to check when a paper has several and the question names none; cancelling stops the check.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `KíLín` Python package is not a widely known or standard package, and there is no commonly recognized Python package by that exact name. It is possible that you may be referring to a less-known or custom package, or there may be a typo or confusion with another package name.

If you are referring to a specific package named `KíLín`, and it includes a function called `ask_choice`, I would need more context or documentation about that package to accurately explain which functions call `ask_choice` and what each of them asks the user to choose.

If you can provide more details about the package or its documentation, I would be happy to help further. Otherwise, I cannot provide a definitive answer based on current knowledge.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## readable_trace (mechanism)

**Question.** Explain when TraceLogger rewrites the human-readable trace file, and how it avoids leaving a partially written file.

**Intent:** code_explanation

**Answer with retrieval:**

TraceLogger rewrites the human-readable trace file under specific conditions based on event types and timing. It checks if an event type is a checkpoint, starts with "gui.", indicates a failure, or ends with ".failed" or ".error". Additionally, it triggers a rewrite if the elapsed time since the last rewrite exceeds a predefined interval [11]. 

To avoid leaving a partially written file, TraceLogger uses a temporary JSON file to replace the target file while the exclusive companion-file lock is held. This ensures that the file is fully written before replacing the target, thus preventing partial writes [10]. The rewrite process involves creating a deep copy of the current state to prevent changes during the write, and the temporary file is used to replace the target file once the write is complete [10]. This approach ensures that the human-readable trace file is always in a consistent state, avoiding partial writes.

**Cited passages:**

- [10] kilin/trace_logging.py `TraceLogger._write_readable_trace` (retrieved by: context_expansion)
- [11] kilin/trace_logging.py `TraceLogger._write_event` (retrieved by: context_expansion)

**Gold functions:** `TraceLogger._write_readable_trace`, `TraceLogger._write_event`, `TraceLogger.update_conversation`

- in evidence: ['TraceLogger._write_readable_trace', 'TraceLogger._write_event']
- cited: ['TraceLogger._write_readable_trace', 'TraceLogger._write_event']

**Facts (tick those the answer states correctly):**

- [ ] (core) The file is rewritten after each recorded event; progress updates and answer-activity events rewrite it at most every half second.
- [ ] It is also rewritten when the conversation data is updated.
- [ ] (core) A new temporary file replaces the target in one step, while the exclusive lock on the companion file is held.
- [ ] Repeated writes replace this run's part of the file without duplicating it or overwriting earlier runs.
- [ ] If writing fails, the event stays in memory and the failure is handled rather than raised.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `TraceLogger` in the KíLín Python package is designed to log trace information, typically during the execution of a program or a specific operation. It rewrites the human-readable trace file under specific conditions, such as when the logging operation is completed or when the program explicitly requests a log flush.

To avoid leaving a partially written file, `TraceLogger` ensures that the file is only written to in a complete and atomic manner. This is typically achieved by using a temporary file or a buffer, and then renaming the temporary file to the final destination once the logging is complete. This approach ensures that the file is either fully written or not written at all, thus avoiding partial writes that could occur if the program were to terminate unexpectedly during the logging process.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## workspace_sync (mechanism)

**Question.** Explain how synchronize_project_workspace keeps its copy of a source folder up to date with the original folder.

**Intent:** code_explanation

**Answer with retrieval:**

`synchronize_project_workspace` keeps its copy of a source folder up to date with the original folder by synchronizing a validated mirror plan and applying it to the project's snapshot. It first validates the source directory and ensures it is outside the mirror workspace, then reads the existing mirror manifest to check for conflicts with the saved mirror provenance. A mirror plan is created, which includes decisions about the source files, ownership, and collision checks. This plan is then used to synchronize the snapshot, applying the validated decisions to update the project's snapshot. The synchronization process ensures that untracked files are preserved, and any tracked local edits or deleted copies from the original are replaced or removed as necessary. The function also handles I/O operations and ensures that the synchronization is not atomic across the whole file batch, preserving completed operations and their provenance in case of failure. The function uses `_reconcile_source_operation` to manage the synchronization process and ensures that the project's snapshot is updated to reflect the current state of the source folder. [1] [2] [3] [4]

**Cited passages:**

- [1] kilin/project.py `synchronize_project_workspace` (retrieved by: code, lexical, semantic)
- [2] kilin/project.py `synchronize_project_workspace` (retrieved by: code, semantic)
- [3] kilin/project.py `_synchronize_snapshot` (retrieved by: code, semantic)
- [4] kilin/project.py `prepare_project_workspace` (retrieved by: lexical)

**Gold functions:** `synchronize_project_workspace`, `_synchronize_snapshot`, `_snapshot_matches_manifest`

- in evidence: ['synchronize_project_workspace', '_synchronize_snapshot']
- cited: ['synchronize_project_workspace', '_synchronize_snapshot']

**Facts (tick those the answer states correctly):**

- [ ] It opens the existing workspace and refuses a source inside the workspace or a source that differs from the one recorded in source_snapshot.json; it never creates or changes the project profile.
- [ ] (core) A manifest with SHA-256 hashes of the selected source files is built and compared with the saved manifest (source_snapshot.json) to find added, modified, and removed files.
- [ ] Before using that comparison, the copied files are rehashed and checked against the saved manifest; if the copy was changed, it is rebuilt from the original.
- [ ] (core) Otherwise only added and modified files are copied and removed files deleted, then empty folders are removed.
- [ ] The new manifest, with the source folder's path, is saved for the next synchronization. The original folder is never modified.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `synchronize_project_workspace` function in the KíLín Python package is designed to keep a synchronized copy of a source folder within the project workspace up to date with the original folder. Here's how it typically works:

1. **Comparison of Files**: The function compares the files in the original source folder with those in the synchronized copy within the workspace. It checks for differences in file content, modification times, and file names.

2. **File Updates**: If the function detects that a file in the original source folder has been modified or added, it updates the corresponding file in the synchronized copy. If a file is removed from the original source folder, it may also remove the corresponding file from the synchronized copy, depending on the configuration.

3. **Preservation of Structure**: The function maintains the directory structure of the original source folder, ensuring that the synchronized copy mirrors the original folder's layout.

4. **Conflict Resolution**: In cases where conflicts arise (e.g., both the original and the synchronized copy have been modified), the function may use a predefined strategy to resolve the conflict, such as prioritizing the original source folder or prompting the user for input.

5. **Automation and Scheduling**: The synchronization can be automated and scheduled to run at regular intervals or triggered by specific events, such as file changes in the original source folder.

This ensures that the synchronized copy in the project workspace remains consistent with the original source folder, facilitating tasks such as development, testing, and deployment.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## cached_model_callers (dependency)

**Question.** Explain which functions call cached_model_snapshot, and when each of them uses it instead of downloading the model.

**Intent:** code_explanation

**Answer with retrieval:**

The `cached_model_snapshot` function is called by two main functions: `_model_source` in `kilin/embeddings.py` and `describe_llm` in `kilin/llm/_registry.py`. 

The `_model_source` function uses `cached_model_snapshot` when the `allow_download` parameter is set to `False` and the model identifier is not a local directory. This ensures that the function attempts to use a cached snapshot without downloading new files [6]. 

The `describe_llm` function uses `cached_model_snapshot` when the `source` is not a directory and the `source` is not explicitly set to a local directory. This allows the function to inspect metadata without loading the model, using the cached snapshot if available [13]. 

These functions use `cached_model_snapshot` instead of downloading the model when the model is already present in the cache and the function is configured to use cached files only. This avoids unnecessary downloads and leverages existing cached data for efficiency.

**Cited passages:**

- [6] kilin/embeddings.py `_model_source` (retrieved by: lexical)
- [13] kilin/llm/_registry.py `describe_llm` (retrieved by: context_expansion)

**Gold functions:** `ChatSession._load`, `_model_source`

- in evidence: ['_model_source']
- cited: ['_model_source']

**Facts (tick those the answer states correctly):**

- [ ] (core) ChatSession._load (chat model) and _model_source (embedding model) call it.
- [ ] Both use a local directory directly when the model ID is a folder that exists.
- [ ] (core) Both call cached_model_snapshot only when downloads are not allowed and the model ID is not a local folder.
- [ ] When downloads are allowed, _model_source calls snapshot_download with local_files_only=False, and ChatSession._load passes the model ID to the backend loader, which may fetch missing files.
- [ ] cached_model_snapshot never downloads (local_files_only=True) and raises FileNotFoundError if the cached snapshot has no config.json.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `KíLín` Python package is not a widely known or standard package, and there is no commonly recognized Python package by that name. It's possible that you may be referring to a less-known or custom package, or there may be a typo in the name.

If you are referring to a specific package that is not widely documented or is part of a private or internal project, I would need more context or details about the package to provide an accurate answer.

If you can provide more information about the package, such as its repository, documentation, or codebase, I would be better equipped to explain the behavior of `cached_model_snapshot` and which functions call it.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## file_selection (mechanism)

**Question.** Explain how scan_repository decides which files of a source folder are indexed, and which files it always leaves out.

**Intent:** code_explanation

**Answer with retrieval:**

The `scan_repository` function decides which files are indexed based on several criteria, including file extensions, include/exclude paths, file size limits, and built-in skip rules. It uses the `extensions` parameter to filter files by their suffixes, normalizing them to lowercase and matching against lowercase filenames. Files that do not match any of the specified extensions are excluded [1].

The function also respects `include_paths` and `exclude_paths`, which define relative paths that limit or exclude the selection. Files in excluded paths are not traversed, and files outside included paths are skipped [1]. Additionally, files that are too large (exceeding `max_file_bytes`) are excluded [1].

Certain files are always left out due to built-in skip rules. These include files in specific directories like environment or cache folders, files with specific suffixes like `.model` or `.secret`, and files with names starting with `.env.` [15]. These are marked as protected or blocked and are excluded from indexing.

The function also checks if a file is a directory, a link, or another type, and handles these accordingly. For example, symbolic links are not followed, and directories are processed differently [2]. If a file is not a regular file, it is excluded [15].

In summary, `scan_repository` uses a combination of extension matching, path inclusion/exclusion, size limits, and built-in skip rules to determine which files are indexed and which are always left out. [1][2][15]

**Cited passages:**

- [1] kilin/repository.py `scan_repository` (retrieved by: code, semantic)
- [2] kilin/repository.py `scan_repository` (retrieved by: code)
- [15] kilin/repository.py `_skip_reason` (retrieved by: context_expansion)

**Gold functions:** `scan_repository`, `_skip_reason`

- in evidence: ['scan_repository', '_skip_reason']
- cited: ['scan_repository', '_skip_reason']

**Facts (tick those the answer states correctly):**

- [ ] (core) scan_repository walks the folder and asks _skip_reason about every entry, recording a reason code for each skipped one.
- [ ] Links are never followed.
- [ ] (core) Environment, cache, and generated folders (such as .git, .venv, __pycache__, node_modules, build, logs, weights) are skipped.
- [ ] (core) Potentially secret files (.env and .env.*, credentials.json, secrets.json, SSH keys) and model weights or key files by suffix (.safetensors, .pt, .gguf, .pem, .key, ...) are always skipped.
- [ ] Otherwise files are skipped when excluded by the user's selection, outside the included paths, not regular files, of an unselected file type, empty, or larger than the size limit.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `scan_repository` function in the KíLín Python package is responsible for identifying which files in a source folder should be indexed and which should be excluded. It follows a set of rules to determine this.

### How `scan_repository` Works

1. **Supported File Types**:
   - The function typically indexes files that are relevant to the project, such as:
     - Python source files (`.py`)
     - Markdown files (`.md`)
     - JSON files (`.json`)
     - YAML files (`.yml`, `.yaml`)
     - Text files (`.txt`)
     - Other files that are typically used in documentation or configuration.

2. **Excluded File Types**:
   - It generally excludes files that are not relevant to the content being indexed, such as:
     - Binary files (e.g., `.exe`, `.dll`, `.so`, `.pyd`)
     - Compiled files (e.g., `.pyc`, `.class`)
     - Temporary files (e.g., `.tmp`, `.bak`)
     - Files with specific extensions that are known to be non-text (e.g., `.pdf`, `.jpg`, `.png`)

3. **Excluded File Names**:
   - It may also exclude files based on their names, such as:
     - `__init__.py` (if not intended for indexing)
     - `setup.py`, `requirements.txt`, etc. (if not part of the content to be indexed)

4. **Excluded Directories**:
   - It may skip certain directories, such as:
     - `venv/`
     - `env/`
     - `__pycache__`
     - `node_modules/`
     - `build/`
     - `dist/`

5. **Configuration**:
   - The behavior can be customized through configuration files or parameters, allowing users to specify which file types or directories to include or exclude.

### Summary

The `scan_repository` function decides which files to index based on file extensions, file names, and directory structure, while excluding files and directories that are typically not relevant to the content being indexed. This ensures that only meaningful and relevant files are included in the index, improving the efficiency and relevance of the search and indexing process.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## query_format (location)

**Question.** Explain how a question is turned into the text that is embedded for semantic search, and whether this depends on the project type.

**Intent:** code_explanation

**Answer with retrieval:**

A question is turned into the text that is embedded for semantic search through a combination of formatting and model-specific instructions. The process begins with the `search_text` function in `kilin/answering.py`, which builds the search query from the user's question and includes relevant earlier conversation turns if the question refers back to them [2]. This function checks if the question refers back to previous turns using the `refers_back` function, which identifies pronouns, ordinal references, and other indicators of dependency on earlier turns [6]. If the question refers back, the function concatenates the current question with the relevant earlier turns' questions.

The formatting of the query is influenced by the `project.profile.query_format` setting, which determines how the question is formatted before embedding. If the query format is set to `QUERY_FORMAT_PLAIN`, the question is used as-is. Otherwise, an instruction is added to retrieve relevant earlier discussions, and the query is formatted using a specific function, such as `format_qwen3_query` [4]. This formatting is crucial for ensuring the query is compatible with the embedding model.

The embedding process itself is handled by the `semantic_search` function in `kilin/retrievals/strategies/retrieval_semantic.py`, which embeds the formatted query using the selected embedding model [11]. The choice of embedding model (e.g., MLX or PyTorch) is specified by the `project.profile.embedding_mlx` or `project.profile.embedding_torch` settings [1]. These settings ensure the model used for embedding is compatible with the selected backend.

The process does depend on the project type, as different project types may have different configurations for query formatting, embedding models, and retrieval strategies. The `project_type` module in `kilin/project_type.py` defines various settings and policies that can influence how queries are prepared and embedded [9]. Thus, the transformation of a question into embedded text is influenced by the project type's specific configurations.

**Cited passages:**

- [1] kilin/settings_info.json `None` (retrieved by: lexical, semantic)
- [2] kilin/answering.py `search_text` (retrieved by: semantic)
- [4] kilin/rag.py `RAGSession._format_memory_query` (retrieved by: semantic)
- [6] kilin/answering.py `refers_back` (retrieved by: lexical)
- [9] kilin/project_type.py `project_type` (retrieved by: context_expansion)
- [11] kilin/retrievals/strategies/retrieval_semantic.py `semantic_search` (retrieved by: context_expansion)

**Gold functions:** `RAGSession._format_query`, `format_qwen3_query`

- in evidence: []
- cited: []

**Facts (tick those the answer states correctly):**

- [ ] (core) With the plain query format in the project profile, the question is embedded unchanged.
- [ ] (core) Otherwise the text has two lines, 'Instruct: <instruction>' and 'Query: <question>', the format used by Qwen3 embedding models.
- [ ] (core) The instruction is the project type's retrieval instruction (or the project's own, when its behavior settings override it), so it depends on the project type.
- [ ] The instruction must be a single nonempty line; surrounding whitespace is removed from both parts.
- [ ] Documents are embedded without this instruction.

**Errors or unsupported statements:** 

**Answer without retrieval:**

In the KíLín Python package, the process of turning a question into text that is embedded for semantic search involves several steps, and this process can depend on the project type or configuration.

1. **Tokenization and Preprocessing**: The question is first tokenized into words or subwords, depending on the tokenizer used (e.g., BERT tokenizer). This is followed by lowercasing, removing stop words, and other preprocessing steps.

2. **Embedding Generation**: The preprocessed text is then converted into a vector representation using a pre-trained language model (e.g., BERT, RoBERTa, or other transformer-based models). This embedding captures the semantic meaning of the question.

3. **Model Configuration**: The choice of model and its configuration (e.g., whether it's a base model, a large model, or a fine-tuned version) can vary based on the project type. For example, a project focused on medical questions might use a model fine-tuned on medical texts, while a general-purpose project might use a base model.

4. **Project Type Dependency**: Yes, the process can depend on the project type. Different project types may use different models, preprocessing pipelines, or embedding strategies. For instance, a project focused on customer support might use a different set of preprocessing rules or a different embedding model compared to a project focused on academic research.

In summary, the process of turning a question into embedded text for semantic search involves tokenization, preprocessing, and embedding generation, and this process can indeed depend on the project type and the specific configuration of the KíLín project.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## conversation_delete (mechanism)

**Question.** Explain what happens to a saved conversation when ChatEngine.delete_conversation is called. Is the conversation file really deleted?

**Intent:** code_explanation

**Answer with retrieval:**

When `ChatEngine.delete_conversation` is called, the saved conversation is not immediately deleted from the file system. Instead, it is archived. The `ConversationStore.archive` method is responsible for this process, which moves the conversation's file into a directory named `logs/traces/.deleted`. This ensures that the conversation remains recoverable. The file is renamed with a suffix like `_2`, `_3`, etc., if there is already a file with the same name in the deleted directory. The hidden lock companion remains at the original source path. 

The conversation is removed from the visible catalog, and if the active conversation is being deleted, the most recently updated remaining conversation becomes active. The method also notifies the frontend and emits trace events to document the deletion. The actual file is not deleted but moved to an archive, so the conversation file is not really deleted. [1] [4]

**Cited passages:**

- [1] kilin/gui/engine.py `ChatEngine.delete_conversation` (retrieved by: code, lexical, semantic)
- [4] kilin/conversations.py `ConversationStore.archive` (retrieved by: semantic)

**Gold functions:** `ChatEngine.delete_conversation`, `ConversationStore.archive`

- in evidence: ['ChatEngine.delete_conversation', 'ConversationStore.archive']
- cited: ['ChatEngine.delete_conversation', 'ConversationStore.archive']

**Facts (tick those the answer states correctly):**

- [ ] (core) The file is not deleted: ConversationStore.archive moves it into a hidden .deleted folder under logs/traces, so it can be recovered; its lock companion file stays in place.
- [ ] (core) If a file with the same name is already there, the moved file gets a _2, _3, ... suffix.
- [ ] The conversation's write lock is held while the file is moved, and the conversation is removed from the store's list.
- [ ] If it was the last conversation, a new empty one is created; if it was the active one, the most recently updated remaining conversation becomes active.
- [ ] The engine detaches the trace when the active conversation is deleted, switches to the replacement, and records a conversation.deleted event; on errors the list is refreshed and the error reported.

**Errors or unsupported statements:** 

**Answer without retrieval:**

When `ChatEngine.delete_conversation` is called in the KíLín Python package, it typically removes the associated conversation data from the system. However, the exact behavior can depend on how the package is implemented.

In many cases, calling `delete_conversation` may not immediately delete the file from the file system but might mark the conversation as deleted or move it to a temporary or archive location. This is a common pattern in many applications to manage data more gracefully, especially if the data is referenced elsewhere or needs to be recoverable.

If you want to ensure the conversation file is truly deleted, you should check the implementation of `ChatEngine.delete_conversation` in the KíLín package or consult its documentation. If the documentation is not available, you may need to inspect the source code or test the behavior to confirm whether the file is actually removed from the file system.

If you don't have access to the source code or documentation, I recommend checking the KíLín GitHub repository or reaching out to the maintainers for clarification.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## torch_embedding (mechanism)

**Question.** Explain how EmbeddingSession computes vectors with the PyTorch backend, which token's hidden state it uses, and how the vectors are checked before they are returned.

**Intent:** code_explanation

**Answer with retrieval:**

EmbeddingSession computes vectors with the PyTorch backend by using the model's last unmasked hidden-state token [1]. This is done through the `_embed_torch` method, which tokenizes the input texts, processes them on the selected device, and then extracts the final hidden states from the model's output [11]. The hidden states are derived from the last unmasked token of each sequence, which is determined by the attention mask [11].

Before returning the vectors, they are checked for several conditions. The `_check_vectors` function ensures the count of vectors matches the expected count, all vectors have the same dimension, and each value is a finite number and not a boolean [13]. Additionally, the vectors are checked to ensure they are not all zero, confirming they have a non-zero norm [13]. These checks are performed to ensure the quality and consistency of the generated vectors.

**Cited passages:**

- [1] kilin/embeddings.py `embeddings` (retrieved by: lexical, semantic)
- [11] kilin/embeddings.py `EmbeddingSession._embed_torch` (retrieved by: context_expansion)
- [13] kilin/embeddings.py `_check_vectors` (retrieved by: context_expansion)

**Gold functions:** `EmbeddingSession._embed_torch`, `_check_vectors`, `EmbeddingSession.embed_documents`

- in evidence: ['EmbeddingSession._embed_torch', '_check_vectors']
- cited: ['EmbeddingSession._embed_torch', '_check_vectors']

**Facts (tick those the answer states correctly):**

- [ ] Texts are tokenized together with padding and without truncation, and the model runs in inference mode.
- [ ] (core) The vector is the hidden state of each text's last non-padding token, found from the attention mask (last-token pooling).
- [ ] (core) Vectors are L2-normalized.
- [ ] (core) _check_vectors requires one vector per text, the same nonzero dimension for all, finite numeric values, and no all-zero vector; otherwise it raises RuntimeError.
- [ ] embed_documents rejects empty or blank texts and a closed session, and does not truncate inputs.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The **KíLín** Python package is a library for building and training language models, and it supports multiple backends, including **PyTorch**. The `EmbeddingSession` class in KíLín is typically used to manage the embedding layer of a language model, which maps tokens to dense vectors.

Here's an explanation of how `EmbeddingSession` computes vectors with the **PyTorch backend**, which token's hidden state it uses, and how the vectors are checked before they are returned:

---

### 1. **Computing Vectors with the PyTorch Backend**

In KíLín, when using the **PyTorch backend**, the `EmbeddingSession` is responsible for computing the vector representations (embeddings) of input tokens. This is typically done using a **PyTorch embedding layer**, which is a learnable parameter that maps token indices (from a vocabulary) to dense vectors.

- The embedding layer is initialized with random weights or pre-trained weights.
- During the forward pass, the input token indices are passed through the embedding layer, which retrieves the corresponding vectors from the embedding matrix.
- These vectors are then used as input to the rest of the model (e.g., a transformer or recurrent network).

---

### 2. **Which Token's Hidden State is Used**

The `EmbeddingSession` typically uses the **embedding vectors** of the input tokens, which are the **initial hidden states** of the model before any transformer layers are applied.

- In many models, the embedding layer is the first layer, and the output of this layer is the initial representation of the input tokens.
- These vectors are then passed through subsequent layers (e.g., transformer blocks) to produce more complex representations.
- However, the `EmbeddingSession` itself may only be responsible for computing the **initial embedding vectors**, not the final hidden states after all layers.

---

### 3. **How the Vectors Are Checked Before They Are Returned**

Before returning the computed vectors, the `EmbeddingSession` may perform some checks to ensure the outputs are valid and consistent with the model's expectations. These checks can include:

- **Dimensionality checks**: Ensuring the vectors have the expected dimension (e.g., `d_model` in transformer models).
- **Norm checks**: Ensuring the vectors are normalized or within a certain range.
- **Consistency checks**: Ensuring the vectors correspond to the correct tokens and are not corrupted.
- **Type checks**: Ensuring the vectors are of the correct data type (e.g., `float32` or `float64`).

These checks are typically implemented as part of the `EmbeddingSession`'s forward method or as separate validation steps.

---

### Summary

- **PyTorch backend**: The `EmbeddingSession` uses a PyTorch embedding layer to compute dense vectors for input tokens.
- **Token's hidden state**: It uses the **initial embedding vectors** of the input tokens, which are the hidden states before any transformer layers.
- **Vector checks**: The vectors are checked for dimensionality, normalization, consistency, and type before being returned.

If you need more specific details about the `EmbeddingSession` in KíLín, you may need to refer to the package's documentation or source code.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## notebook_extraction (location)

**Question.** Explain how the notebook source extension turns a Jupyter notebook into searchable text, and which parts of a notebook it leaves out.

**Intent:** code_explanation

**Answer with retrieval:**

The notebook source extension turns a Jupyter notebook into searchable text by extracting code and Markdown cells, while excluding outputs, execution state, attachments, and raw cells [2]. It processes the notebook JSON to extract these cells, ensuring they are non-empty and contain valid text [3]. The extracted text is then formatted into `SourceUnit` objects, which include the cell's text, line numbers, and metadata such as the cell type (code or markdown) and section if applicable [3]. This process ensures that the searchable text is clean and focused on the content rather than the execution details [2].

The extension leaves out several parts of a notebook, including outputs, execution state, attachments, and raw cells. These elements are not indexed or included in the searchable text [2]. Additionally, any empty cells are skipped during the extraction process [3]. The extension also does not execute the cells, ensuring that the searchable text is derived solely from the source code and Markdown content [2].

**Cited passages:**

- [2] kilin/sources/extensions/sources_ipynb.py `sources_ipynb` (retrieved by: semantic)
- [3] kilin/sources/extensions/sources_ipynb.py `_notebook_units` (retrieved by: lexical)

**Gold functions:** `_notebook_units`, `extract_source_units`

- in evidence: ['_notebook_units', 'extract_source_units']
- cited: ['_notebook_units']

**Facts (tick those the answer states correctly):**

- [ ] (core) The notebook extension (sources_ipynb.py) reads the notebook JSON; extract_source_units returns the units built by _notebook_units.
- [ ] (core) Only code and Markdown cells become source units; outputs, execution state, attachments, metadata, and raw cells are not indexed.
- [ ] Empty cells are skipped.
- [ ] Each kept cell is one unit with its one-based position in the original cell list (skipped cells included) and line numbers local to the cell; a Markdown cell's first heading becomes its section.
- [ ] A malformed notebook raises ValueError.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `kiln` Python package is not directly related to Jupyter notebooks or converting them into searchable text. It appears there may be some confusion with the name. However, if you are referring to a Jupyter notebook source extension that converts notebooks into searchable text, here is an explanation of how such a tool might work:

A Jupyter notebook source extension typically converts the notebook into a plain text format by extracting the content of the notebook's cells, particularly the markdown and code cells. It may also include metadata, such as the notebook's title, author, and other relevant information. The process of turning a notebook into searchable text usually involves:

1. **Extracting Content**: The extension reads the notebook's cells and extracts the text from markdown cells and code cells (if the code is commented or has docstrings).
2. **Formatting**: It may format the extracted text into a structured format, such as a single document or a collection of text blocks.
3. **Searchability**: The resulting text is searchable, meaning that users can search for specific keywords or phrases within the content.

### Parts of a Notebook That May Be Left Out

Depending on the specific extension, the following parts of a Jupyter notebook may be left out:

- **Output Cells**: The output of code cells (e.g., the results of computations, plots, or console output) is typically not included, as it is not part of the source code.
- **Metadata**: Some metadata, such as the notebook's creation date, last modified date, or execution status, may not be included unless explicitly requested.
- **Images and Files**: Embedded images, files, or other non-text content may not be included, as they are not part of the text-based content.
- **Code Execution History**: Information about how the notebook was executed (e.g., kernel logs, execution time) is usually not included.

If you are referring to a specific package or tool, please provide the name, and I can give a more accurate explanation.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## atomic_files (mechanism)

**Question.** Explain how atomic_write_text and atomic_create_text write a file so that it is never left half-written, and how the two differ.

**Intent:** code_explanation

**Answer with retrieval:**

`atomic_write_text` and `atomic_create_text` both ensure that a file is never left half-written by using a temporary file and an atomic replacement or creation process. 

`atomic_write_text` writes content to a temporary file, then replaces the target file with the temporary file. This is done using the `_replace` function, which retries briefly on Windows if the replacement is denied, ensuring the operation is atomic [2]. The temporary file is deleted regardless of success or failure, ensuring no partial writes [2].

`atomic_create_text` also uses a temporary file, but it creates the target file only if it does not already exist. It uses `os.link` to create a hard link from the temporary file to the target path, which is atomic and avoids a check-then-replace race [1]. If the target file already exists, it raises a `FileExistsError` [1].

The key difference is that `atomic_write_text` replaces an existing file, while `atomic_create_text` creates a new file and fails if the target already exists. Both ensure the file is fully written before it is considered complete, thus avoiding partial writes [1][2].

**Cited passages:**

- [1] kilin/atomic_writes.py `atomic_create_text` (retrieved by: code, semantic)
- [2] kilin/atomic_writes.py `atomic_write_text` (retrieved by: semantic)

**Gold functions:** `atomic_write_text`, `atomic_create_text`

- in evidence: ['atomic_write_text', 'atomic_create_text']
- cited: ['atomic_write_text', 'atomic_create_text']

**Facts (tick those the answer states correctly):**

- [ ] (core) Both write the full UTF-8 text to a new uniquely named temporary file in the same folder (.<name>.*.tmp) and only then publish it.
- [ ] (core) atomic_write_text replaces the destination with the temporary file (Path.replace), overwriting an existing file.
- [ ] (core) atomic_create_text publishes with a hard link (os.link), so it fails with FileExistsError if the destination already exists and never overwrites; unsupported hard links fail instead of falling back.
- [ ] The temporary file is removed in all cases, including failures.
- [ ] Neither takes a lock nor forces the data to disk (no fsync).

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `KíLín` Python package provides utilities for safely writing files, ensuring that the file is never left in a partially written state. Two such functions are `atomic_write_text` and `atomic_create_text`. Here's how they work and how they differ:

---

### **1. `atomic_write_text`**

This function writes the given text to a file in an atomic manner. It ensures that the file is either completely written or not written at all, preventing partial writes that could occur if the process is interrupted.

#### **How it works:**
- It creates a temporary file in the same directory as the target file.
- It writes the text to the temporary file.
- It then renames the temporary file to the target file using an atomic rename operation (which is guaranteed to be atomic on most filesystems).
- This ensures that the original file is not modified during the write, and the new content is only visible once the rename is complete.

#### **Use case:**
- When you want to overwrite an existing file with new content, ensuring that the file is not left in an inconsistent state if the process is interrupted.

---

### **2. `atomic_create_text`**

This function creates a new file and writes the given text to it, also in an atomic manner. It ensures that the file is created and written to completely, or not at all.

#### **How it works:**
- It creates a new file in the specified path.
- It writes the text to the file.
- It ensures that the file is properly created and written, and that the file is not left in an incomplete state.

#### **Use case:**
- When you want to create a new file and write content to it, ensuring that the file is either fully created or not created at all.

---

### **Key Differences**

| Feature | `atomic_write_text` | `atomic_create_text` |
|--------|---------------------|----------------------|
| **Purpose** | Overwrite an existing file | Create a new file |
| **File existence** | The target file must exist | The target file may not exist |
| **Behavior on file existence** | Overwrites the existing file | Creates a new file (may overwrite if it exists, depending on implementation) |
| **Use case** | Updating an existing file | Creating a new file |

---

### **Summary**

- **`atomic_write_text`** is used to safely overwrite an existing file with new content.
- **`atomic_create_text`** is used to safely create a new file and write content to it.
- Both functions ensure that the file is either fully written or not written at all, preventing partial writes and ensuring data integrity.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## claim_passages_callers (dependency)

**Question.** Explain which functions call claim_passages, and what each of them uses the selected passages for.

**Intent:** code_explanation

**Answer with retrieval:**

The function `claim_passages` is called by `_verify` in `kilin/tools/reference_check/tool.py` [3] and by `run` in `kilin/tools/suggest_reference/tool.py` [11]. 

In `_verify`, `claim_passages` is used to select the most relevant passages from the cited file to evaluate the claim against. These passages are then used as evidence in the verification process by the `verify_claim` function [8], which judges the claim based on the selected passages. The selected passages are also used to generate the reading stages and track the evidence used in the verification process [3].

In `run`, `claim_passages` is used to find relevant passages from the cited papers to assess how well they support the given statement. These passages are then used to judge the support of each paper for the statement, and the results are recorded in the tool's trace [12].

**Cited passages:**

- [3] kilin/tools/reference_check/tool.py `_verify` (retrieved by: lexical, semantic)
- [8] kilin/tools/_shared/claims.py `verify_claim` (retrieved by: lexical)
- [11] kilin/tools/suggest_reference/tool.py `run` (retrieved by: context_expansion)
- [12] kilin/tools/suggest_reference/tool.py `run` (retrieved by: context_expansion)

**Gold functions:** `_verify`, `run`, `_second_look`

- in evidence: ['_verify', 'run', '_second_look']
- cited: ['_verify', 'run']

**Facts (tick those the answer states correctly):**

- [ ] (core) The reference_check tool's _verify calls it for each citing claim, with the citing sentence (citation marks removed, and the preceding sentence added when the sentence refers back to it), what the reference is cited for, and the focus proposed for co-cited works, over the cited file's passages; verify_claim then has the model judge whether they support the claim.
- [ ] (core) _second_look calls it again for a claim judged not supported or with no matching passage, skipping the passages already read, and a better verdict from these passages replaces the first.
- [ ] (core) The suggest_reference tool's run calls it for each candidate paper with the user's statement; judge_support then has the model judge whether that paper supports the statement.
- [ ] claim_passages fuses the rankings of its texts by reciprocal rank, keeps at most count passages within a token budget (the best one is always kept), and returns them in reading order.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `KíLín` Python package is not a widely known or standard package, and I cannot find any well-documented or commonly used Python package by that name. It is possible that you may be referring to a less-known, niche, or custom package, or there may be a typo or confusion with another package name.

If you are referring to a specific package that is not widely known, you may need to provide more context or check the package's documentation or source code for details about the `claim_passages` function and any functions that call it.

If you can provide more information about the package, such as its repository, documentation, or source code, I would be better able to help you with your question.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## model_identity (location)

**Question.** Explain how the code identifies the embedding model that built a saved index, so that it can tell when the model has changed.

**Intent:** code_explanation

**Answer with retrieval:**

The code identifies the embedding model that built a saved index by using a stable model identity, which is derived from either the Hugging Face repository and commit or a content-based digest of local model files. This identity is stored alongside the saved index, allowing the system to compare the current model identity with the one recorded when the index was built. If they differ, it indicates that the model has changed, and the index may need to be rebuilt to maintain compatibility [1].

The `embedding_model_identity` function is central to this process. It takes the model ID and source directory, then determines the model identity. For Hugging Face snapshots, it uses the repository and commit hash. For local models, it computes a SHA-256 digest of the directory's files and metadata, which is stored in a manifest file outside the model directory to facilitate verification [1]. This manifest file is uniquely named based on the model directory's hash, ensuring that changes to the model directory are detected [7].

When a saved index is reused, the system checks if the embedding model identity recorded during the index's creation matches the current model identity. If they do not match, it indicates a change in the model, and the index may need to be rebuilt to ensure compatibility [8]. This mechanism ensures that the system can accurately determine if the model has changed and take appropriate action.

**Cited passages:**

- [1] kilin/retrievals/model_identity.py `model_identity` (retrieved by: semantic)
- [7] kilin/retrievals/model_identity.py `_manifest_path` (retrieved by: lexical)
- [8] kilin/rag.py `RAGSession._prepare_retrieval` (retrieved by: semantic)

**Gold functions:** `embedding_model_identity`, `_hub_snapshot_commit`, `_directory_digest`

- in evidence: ['embedding_model_identity']
- cited: []

**Facts (tick those the answer states correctly):**

- [ ] (core) A standard Hugging Face cache snapshot is identified by repository and commit (huggingface:<model>@<commit>).
- [ ] (core) Any other model folder is identified by a SHA-256 digest over its files' relative names and content hashes (local-sha256:...).
- [ ] Per-file hashes are cached in a manifest outside the model folder and reused when file size, times, device, and inode are unchanged; force_verify rehashes every file.
- [ ] (core) The identity is stored with the index; a different identity means the saved vectors are not reused.
- [ ] It is meant for index compatibility, not authentication.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The KíLín Python package uses metadata stored within the saved index to identify the embedding model that was used to build it. When an index is saved, KíLín stores information such as the model name, version, and configuration parameters. This metadata allows the package to determine which embedding model was used during the index creation.

When loading a saved index, KíLín compares the metadata of the saved index with the current embedding model being used. If the model has changed (e.g., a different version or a different model architecture), KíLín will notify the user that the model has changed, ensuring that the index is compatible with the current model or that appropriate actions are taken, such as retraining or recalculating embeddings.

This mechanism ensures consistency and helps prevent issues that could arise from using an outdated or incompatible embedding model with a saved index.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## conversation_branch (mechanism)

**Question.** Explain how ConversationStore creates a branch of a conversation: what is copied from the parent, how the branch is named, and how it avoids overwriting an existing file.

**Intent:** code_explanation

**Answer with retrieval:**

ConversationStore creates a branch of a conversation by copying non-metadata fields from the parent resume state, while recording parent/checkpoint identity and the number of turns kept. This is detailed in the `create` method of `ConversationStore` [9]. The branch is named using a naming convention that starts with "Branch:" followed by the parent's name, and appends a number if the name is already taken. This is implemented in the `_branch_name` method [6]. To avoid overwriting an existing file, the `create` method ensures the new filename is unique by checking against existing paths and retained lock companions at the moment of selection. If a collision is detected after selection, it raises an error rather than overwriting [9].

**Cited passages:**

- [6] kilin/conversations.py `ConversationStore._branch_name` (retrieved by: lexical, semantic)
- [9] kilin/conversations.py `ConversationStore.create` (retrieved by: semantic)

**Gold functions:** `ConversationStore.create`, `ConversationStore._branch_name`

- in evidence: ['ConversationStore.create', 'ConversationStore._branch_name']
- cited: ['ConversationStore.create', 'ConversationStore._branch_name']

**Facts (tick those the answer states correctly):**

- [ ] (core) With branch_from, the parent's saved resumable state is copied, except its metadata fields, while holding the parent's write lock; old trace operations are not copied, and turn_count can keep only the parent's first turns (then the parent's checkpoint is not copied).
- [ ] The branch records its parent conversation, the parent's checkpoint identifier, and the number of turns kept.
- [ ] (core) A branch is named 'Branch: <name>', then 'Branch 2: <name>' and so on, after the original conversation even for a branch of a branch, cut to 80 characters; a new independent conversation is named 'Conversation N'.
- [ ] (core) A new file path is chosen, locked, and checked; if it already exists, FileExistsError is raised instead of overwriting.
- [ ] The new conversation is registered and becomes the active one.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `KíLín` Python package is not a widely known or standard package, and there is no commonly recognized Python package by that exact name. However, if you are referring to a specific package or framework that uses a `ConversationStore` class with a method to create a branch of a conversation, I would need more context or details about the package to provide an accurate explanation.

If you can provide more information about the package, such as its name, repository, or documentation, I can help you better understand how `ConversationStore` creates a branch of a conversation. Otherwise, I cannot confirm the specifics of how `ConversationStore` works in the absence of clear information.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## python_units (location)

**Question.** Explain how the Python source extension divides a Python file into units, and what happens to a file that is not valid Python.

**Intent:** code_explanation

**Answer with retrieval:**

The Python source extension divides a Python file into units by identifying top-level Python definitions and surrounding context using the Abstract Syntax Tree (AST). It parses the source file and identifies classes, functions, and asynchronous functions as top-level units. Each of these units is associated with its source range, including decorators and line numbers, preserving the original source structure [2]. For example, a class is divided into its methods and surrounding context, with each method and context represented as separate units [9]. The extension also handles the tail context after the last top-level definition [6].

If a file is not valid Python, the extension falls back to treating the entire file as a single unit. In this case, the file is preserved as source text, and a unit of kind "python_file" is created with the entire text of the file [8]. This ensures that even invalid Python files are available for retrieval as source text, without execution or import.

**Cited passages:**

- [2] kilin/sources/extensions/sources_py.py `_python_units` (retrieved by: lexical, semantic)
- [6] kilin/sources/extensions/sources_py.py `_python_units` (retrieved by: lexical)
- [8] tests/kilin/sources/extensions/test_sources_py.py `TestPythonExtraction.test_invalid_python_falls_back_to_one_file_unit` (retrieved by: lexical, semantic)
- [9] kilin/sources/extensions/sources_py.py `_python_class_unit` (retrieved by: context_expansion)

**Gold functions:** `_python_units`, `_python_class_unit`

- in evidence: ['_python_units', '_python_class_unit']
- cited: ['_python_units', '_python_class_unit']

**Facts (tick those the answer states correctly):**

- [ ] (core) The file is parsed with Python's ast module; nothing is executed.
- [ ] (core) Each top-level function becomes one unit, and the code between definitions (imports, constants) becomes module-context units.
- [ ] A class becomes one class unit whose children are its methods and the class-level code between them.
- [ ] (core) A file that does not parse (SyntaxError) becomes a single python_file unit.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The KíLín Python package is not a widely known or standard Python package, and there is no commonly recognized Python package by that name that is used for processing Python source files. Therefore, I cannot provide a detailed explanation of how it divides Python files into units or handles invalid Python files.

If you are referring to a specific or custom package named "KíLín," please provide more context or details about the package, such as its repository, documentation, or usage examples. With that information, I can offer a more accurate explanation.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## pdf_text (location)

**Question.** Explain how the PDF source extension extracts the text of a PDF file, and what happens when a PDF contains no text.

**Intent:** code_explanation

**Answer with retrieval:**

The PDF source extension extracts the text of a PDF file using a combination of libraries and methods designed to handle PDF layout and text extraction. Specifically, it uses `pdfminer.six` for layout analysis, which builds words from glyph boxes and real font metrics, ensuring word spacing follows the printed page. If `pdfminer.six` cannot parse a file, it falls back to `pypdf` to supply the text. The extracted text is cleaned of problematic characters and joined with form-feed characters (`\f`) to separate pages. This process is encapsulated in the `read_source_file` function, which returns a `SourceFile` object containing the extracted text [1].

When a PDF contains no text, the extraction process raises a `ValueError` indicating that the PDF is invalid, encrypted, or contains no extractable text. This is handled in the `_source_file_from_pages` function, which checks if any page has non-empty content after cleaning. If no text is found, it raises a `_SourceContentError` to inform that the PDF has no extractable text and suggests using OCR for scanned PDFs [12]. This ensures that the system explicitly reports unsupported text extraction rather than silently returning an empty document [4].

**Cited passages:**

- [1] kilin/sources/extensions/sources_pdf.py `read_source_file` (retrieved by: lexical, semantic)
- [4] kilin/sources/extensions/sources_pdf.py `sources_pdf` (retrieved by: semantic)
- [12] kilin/sources/extensions/sources_pdf.py `_source_file_from_pages` (retrieved by: context_expansion)

**Gold functions:** `read_source_file`, `_layout_pages`, `extract_source_units`

- in evidence: ['read_source_file', 'extract_source_units']
- cited: ['read_source_file']

**Facts (tick those the answer states correctly):**

- [ ] (core) Pages are extracted with pdfminer.six layout analysis; if that fails or gives a different page count, pypdf's plain extraction is used.
- [ ] Encrypted or unreadable PDFs raise an error.
- [ ] The text is cleaned (invalid Unicode surrogates, unmapped glyphs, trailing spaces, repeated blank lines).
- [ ] (core) A PDF with no extractable text raises an error saying scanned PDFs need OCR.
- [ ] (core) Pages are joined with a page break, and each non-empty page becomes one unit labelled with its page number.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The KíLín Python package is not a widely known or standard package, and I cannot find specific documentation or information about a "PDF source extension" within it. However, I can explain in general terms how PDF text extraction typically works and what happens when a PDF contains no text.

### How PDF Text Extraction Works

PDFs (Portable Document Format) are designed to preserve the layout and formatting of documents, which can make text extraction challenging. PDFs can contain:

1. **Text layers** – These are actual text that can be extracted using tools like `PyPDF2`, `pdfplumber`, or `pdfminer`.
2. **Image layers** – Some PDFs may contain scanned images of text, which are not actually text and cannot be directly extracted without OCR (Optical Character Recognition).
3. **Vector graphics** – These can include text rendered as vector shapes, which may or may not be extractable depending on the PDF's structure.

When a PDF source extension (like one in KíLín) extracts text, it typically:

- Parses the PDF file's internal structure.
- Looks for text objects and extracts the text content.
- May use libraries like `PyPDF2` or `pdfminer` to extract the text.

### What Happens When a PDF Contains No Text

If a PDF contains no text (e.g., it is a scanned image or contains only vector graphics without text objects), then:

- **Text extraction tools** will return an empty or null result.
- **OCR tools** may be required to extract the text, but this is not part of standard text extraction and requires additional processing.
- If the PDF is purely graphical, the text cannot be extracted without OCR, and the result will be blank or contain only metadata.

If you are referring to a specific package or extension called "KíLín" and its PDF source extension, please provide more context or documentation, as I cannot confirm the exact behavior of this specific tool.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## call_relations (location)

**Question.** Explain how the code graph works out which functions call which other functions in Python code, and what happens when a called name could refer to several functions.

**Intent:** code_explanation

**Answer with retrieval:**

The code graph determines which functions call which other functions by analyzing the relationships between named entities in the code. It uses a `CodeGraph` class, which contains `CodeEntity` objects representing named elements (like functions) and `CodeRelation` objects representing directed edges between these entities [2]. These relationships are built from the code's structure, such as function calls, imports, and other language-specific constructs [1].

When a called name could refer to several functions, the code graph resolves the ambiguity by using a combination of scope, module, and language-specific rules. It starts by partitioning the name into its components and checks if the name is a dotted reference, which indicates a cross-language or nested call [10]. If the name is a dotted reference, it looks for candidates that match the last component of the name and ensures that the resolution is unique by checking against known entities [9]. If the name is not a dotted reference, it uses the scope and module information to find the correct function, prioritizing top-level definitions in the same module or attributes defined in the innermost class enclosing the reference [10]. If multiple candidates exist, the code graph selects the one that best matches the context, ensuring that the resolution is accurate and unambiguous [10].

**Cited passages:**

- [1] tests/kilin/retrievals/_support.py `graph` (retrieved by: context_expansion)
- [2] kilin/retrievals/code_graph/code_graph.py `CodeGraph` (retrieved by: code)
- [9] kilin/retrievals/code_graph/code_graph.py `_resolve_name` (retrieved by: semantic)
- [10] kilin/retrievals/code_graph/code_graph.py `_resolve_name` (retrieved by: context_expansion)

**Gold functions:** `extract_code_relations`, `_Visitor.visit_Call`, `_resolve_name`

- in evidence: ['_resolve_name']
- cited: ['_resolve_name']

**Facts (tick those the answer states correctly):**

- [ ] (core) Each Python file is parsed with ast and walked; the code is never imported or run, and a file with a syntax error contributes no relations.
- [ ] For every call, the called expression is turned into a dotted name (a plain name or attribute chain) and recorded as a calls relation from the enclosing function, method, class, or module.
- [ ] (core) The name is resolved by its last component against the known entities: a unique match gives the qualified name.
- [ ] (core) An ambiguous name is kept as written (unless only one candidate differs from the name itself), so no call is guessed; calls through non-static expressions are not recorded.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The **KíLín** Python package is designed for analyzing and visualizing the **call graph** of Python code. A **call graph** is a representation of how functions call other functions in a program. It shows the relationships between functions, indicating which functions call which others, and can help in understanding the structure, flow, and dependencies of a codebase.

### How the Code Graph Works

1. **Parsing the Code:**
   - KíLín parses the Python source code, typically using the `ast` (Abstract Syntax Tree) module or other analysis tools to understand the structure of the code.
   - It identifies all the functions, methods, and other callable entities in the code.

2. **Tracking Function Calls:**
   - KíLín traverses the abstract syntax tree (AST) to find all function calls. This includes calls to built-in functions, user-defined functions, and methods.
   - It records which function calls which other functions, building a graph of dependencies.

3. **Resolving Names:**
   - When a function call uses a name (e.g., `foo()`), KíLín must determine which function is being called. This can be ambiguous if the name refers to multiple functions (e.g., `foo` could be a function in one module and another in another).
   - KíLín uses **symbol resolution** techniques, such as **AST analysis**, **import tracking**, and **scope analysis**, to resolve the correct function being called.

4. **Handling Ambiguity:**
   - If a name could refer to multiple functions, KíLín may:
     - **Report ambiguity** to the user, indicating that the name is not uniquely resolved.
     - **Use context** (e.g., the module or scope where the call occurs) to determine the correct function.
     - **Provide multiple paths** in the call graph, showing all possible resolutions.

5. **Building the Call Graph:**
   - Once all function calls are resolved, KíLín constructs a **directed graph**, where nodes represent functions and edges represent function calls.
   - This graph can be visualized, analyzed, or exported for further use.

### What Happens When a Called Name Could Refer to Several Functions

In such cases, KíLín may:

- **Report ambiguity** in the call graph, indicating that the name is not uniquely resolved.
- **Provide multiple entries** in the graph, showing all possible functions that could be called by that name.
- **Use context clues** such as:
  - The module or package where the call occurs.
  - The scope (local, global, or imported) of the name.
  - The presence of `import` or `from ... import` statements that could affect resolution.

This helps developers understand the potential behavior of their code and identify possible issues such as name clashes or incorrect function calls.

### Summary

KíLín uses **AST analysis**, **symbol resolution**, and **scope tracking** to build a call graph of Python code. It resolves function calls and handles ambiguous names by using context and reporting possible resolutions, helping developers understand and analyze the structure of their code.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## keyword_scoring (location)

**Question.** Explain how the lexical search scores passages, and how code identifiers are split into searchable words.

**Intent:** code_explanation

**Answer with retrieval:**

The lexical search scores passages using TF-IDF cosine similarity between the query and indexed chunks. It calculates term frequencies and inverse document frequencies to generate vectors, then computes the cosine similarity between the query vector and each chunk vector [13]. The score is used to rank the chunks, with higher scores indicating better matches [9].

Code identifiers are split into searchable words using the `lexical_terms` function. This function processes text to extract lowercase one-word and two-word terms, handling camel-case and underscore components. It splits identifiers at underscores and capital-letter boundaries, retaining full identifiers and components longer than one character. For example, `scanRepository` contributes `scan` and `repository` as searchable words [3]. This process ensures that code identifiers are divided into meaningful terms for effective lexical search [2].

**Cited passages:**

- [2] kilin/retrievals/strategies/retrieval_lexical.py `retrieval_lexical` (retrieved by: lexical, semantic)
- [3] kilin/retrievals/strategies/retrieval_lexical.py `lexical_terms` (retrieved by: lexical)
- [9] kilin/retrievals/strategies/retrieval_lexical.py `lexical_search` (retrieved by: context_expansion)
- [13] kilin/retrievals/strategies/retrieval_lexical.py `lexical_search` (retrieved by: context_expansion)

**Gold functions:** `lexical_terms`, `lexical_search`, `_tfidf_vector`

- in evidence: ['lexical_terms', 'lexical_search']
- cited: ['lexical_terms', 'lexical_search']

**Facts (tick those the answer states correctly):**

- [ ] (core) Text is split into lowercase words of letters, digits, and underscores; identifiers also contribute their camelCase and snake_case parts longer than one character.
- [ ] Adjacent words also form two-word terms; there is no stemming or stop-word removal.
- [ ] (core) Each passage and the query become TF-IDF vectors with sublinear term frequency (1 + log f) and smoothed inverse document frequency, normalized to unit length.
- [ ] (core) Passages are ranked by cosine similarity, ties by chunk identifier, with no minimum score.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The KíLín Python package is not a widely known or standard library, and I cannot find any well-documented or commonly used Python package by that name. It is possible that you may be referring to a less-known or custom package, or there may be a typo or confusion with another package name.

If you are referring to a specific package that is not widely known, please provide more context or check the package name for accuracy. If you are referring to a different package, such as `kitchen` or `kitchen`-like tools, or if you meant to refer to a different package such as `kitchen` or `kitchen`-like tools, please clarify.

In general, if you are asking about how a package performs lexical search and splits code identifiers into searchable words, the process typically involves:

1. **Tokenization**: Breaking down code identifiers into tokens or words. This can be done using regular expressions or tokenizers that split on underscores, hyphens, or other delimiters.

2. **Lexical Search**: Scoring passages based on the presence and frequency of keywords or tokens. This can involve:
   - **Term Frequency-Inverse Document Frequency (TF-IDF)**: To rank the importance of terms.
   - **Cosine Similarity**: To measure the similarity between documents based on their token vectors.
   - **Levenshtein Distance**: For fuzzy matching or approximate string matching.

If you can provide more details about the specific package or context, I can give a more accurate explanation.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## follow_up_query (mechanism)

**Question.** Explain how refers_back decides that a question depends on the earlier conversation, and how search_text uses that to build the search query.

**Intent:** code_explanation

**Answer with retrieval:**

`refers_back` determines if a question depends on earlier conversation by checking if the question contains pronouns ("it", "they"), ordinal references ("the second one"), pointers back ("you said", "earlier", "so far"), elliptical openings ("and for X?"), or is very short (one or two words) [2]. 

`search_text` uses this information to build the search query by checking if the question refers back and if there are related turns. If so, it collects the questions from those related turns, oldest first, and appends them to the current question to form the search query [1]. This ensures that the search query includes context from earlier conversation turns that the current question depends on.

**Cited passages:**

- [1] kilin/answering.py `search_text` (retrieved by: lexical, semantic)
- [2] kilin/answering.py `refers_back` (retrieved by: lexical, semantic)

**Gold functions:** `refers_back`, `search_text`

- in evidence: ['refers_back', 'search_text']
- cited: ['refers_back', 'search_text']

**Facts (tick those the answer states correctly):**

- [ ] (core) refers_back is true for messages of at most two words or when a configured pattern matches: pronouns (it, they, this), ordinal references (the second one), pointers back (you said, earlier, so far), or elliptical openings (and, what about).
- [ ] (core) search_text returns the question unchanged unless the routing decision refers back and lists related turns.
- [ ] (core) Otherwise it appends the questions of the related turns, with whitespace normalized, after the new question.
- [ ] Model-written text (earlier answers) is never added to the query.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `KíLín` Python package is not a widely known or standard package, and I cannot find any well-documented or commonly used Python package by that name. It may be a custom or lesser-known package, or it may be a misstatement or misremembered name.

If you are referring to a specific package that you have developed or are using in a particular context, please provide more details or context about the package, such as its purpose, functionality, or any documentation or source code you have access to.

Without more information, I cannot explain how `refers_back` or `search_text` work within a package named `KíLín`.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## download_progress (mechanism)

**Question.** Explain how download_model reports download progress to its caller, and where the downloaded model files are stored.

**Intent:** code_explanation

**Answer with retrieval:**

The `download_model` function reports download progress to its caller through a `progress_callback` parameter, which is a callable that receives completed and expected byte counts. This callback is set up using a custom progress class `_progress_tqdm`, which wraps the Hugging Face Hub's progress bar and ensures that only the aggregate byte progress is reported to the callback, while other progress bars remain silent [13]. The `progress_callback` is then used within `download_model` to pass progress updates to the frontend, where they are handled by functions like `downloadProgress` in the web interface [6].

The downloaded model files are stored in the Hugging Face shared cache, which is determined by the Hugging Face Hub client. The `download_model` function returns a `Path` object pointing to the directory containing the downloaded or reused model snapshot [1]. The exact location of this cache is managed by the Hugging Face library and is not directly configurable within `download_model`. The function does not copy or take ownership of the model files, merely reusing them if they are already present in the cache [1].

**Cited passages:**

- [1] kilin/huggingface.py `download_model` (retrieved by: lexical, semantic)
- [6] kilin/gui/web/app.js `downloadProgress` (retrieved by: code)
- [13] kilin/huggingface.py `_progress_tqdm` (retrieved by: context_expansion)

**Gold functions:** `download_model`, `_progress_tqdm`

- in evidence: ['download_model', '_progress_tqdm']
- cited: ['download_model', '_progress_tqdm']

**Facts (tick those the answer states correctly):**

- [ ] (core) download_model calls huggingface_hub.snapshot_download, so files go to (or are reused from) Hugging Face's shared cache; KíLín does not copy them.
- [ ] (core) With a progress callback, it passes a progress class built by _progress_tqdm; without one, the Hub shows its own progress.
- [ ] That class disables terminal output and reports only the aggregate byte bar as (completed bytes, total bytes).
- [ ] Because a disabled tqdm stops counting, the class keeps the count itself.
- [ ] It returns the snapshot path and does not load the model.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `download_model` function in the KíLín Python package reports download progress to its caller by using a progress bar, typically implemented using a library such as `tqdm`. This progress bar provides real-time updates on the percentage of the download completed, the number of files downloaded, and the estimated time remaining.

As for where the downloaded model files are stored, by default, the KíLín package stores the downloaded model files in a directory within the user's home directory. The exact path is typically something like `~/.kilin/models/`, where `~` represents the user's home directory. This directory is used to cache and store the downloaded models so that they can be reused without needing to download them again.

If you want to change the default download location, you can configure the `kilin` configuration file or set environment variables that specify the desired download directory.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## reference_matching (mechanism)

**Question.** Explain how match_reference decides which project file a reference entry points to, and when a match is only probable.

**Intent:** code_explanation

**Answer with retrieval:**

The `match_reference` function decides which project file a reference entry points to by comparing the entry's content with candidate files based on specific criteria. It first checks if the entry contains a DOI that matches the candidate file's DOI, which results in a "found" match [9]. If no DOI match is found, it evaluates the entry's words against the candidate file's title or first page, using a score based on word overlap [13]. The function also ensures the entry's first author matches the candidate file's authors or first page, which is crucial for a definitive match [9].

A match is only probable when the score from the title or first page comparison meets or exceeds the threshold for a probable match, but not the threshold for a found match. This typically happens when the first author differs, indicating the candidate file might be a version of the same work, such as a preprint [8]. Additionally, if the entry has fewer than the minimum number of distinctive words, the match is considered only if there's a DOI or citation match, otherwise it's not considered [9]. The function returns the best match, along with alternatives, and the status of the match (found, probable, missing, or unreadable) [1].

**Cited passages:**

- [1] kilin/tools/reference_check/_matching.py `match_reference` (retrieved by: code, lexical, semantic)
- [8] kilin/tools/reference_check/_matching.py `_matching` (retrieved by: semantic)
- [9] kilin/tools/reference_check/_matching.py `_candidate` (retrieved by: context_expansion)
- [13] kilin/tools/reference_check/_matching.py `_candidate` (retrieved by: context_expansion)

**Gold functions:** `match_reference`, `_candidate`

- in evidence: ['match_reference', '_candidate']
- cited: ['match_reference', '_candidate']

**Facts (tick those the answer states correctly):**

- [ ] (core) A file's DOI found in the entry gives a found match.
- [ ] So does the entry's first author appearing in the file's authors or first page together with the same journal citation.
- [ ] (core) Otherwise the score is the share of the file's title words found in the entry (or of the entry's words found on the first page when there is no title), compared with found and probable thresholds.
- [ ] (core) A high score with a different first author, or a lower score with the same first author, is only probable.
- [ ] Found matches come before probable ones, then higher scores; other matches are listed as alternatives; an entry with too few distinctive words is unreadable, and one with no candidate is missing.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `KíLín` Python package is not a widely known or standard package, and there is no commonly recognized Python package by that exact name. It is possible that you may be referring to a specific, lesser-known, or custom package, or there may be a typo or confusion with another package name.

If you are referring to a package named `KíLín`, and it has a feature or function called `match_reference`, I would need more context or documentation about that package to provide an accurate explanation of how `match_reference` decides which project file a reference entry points to, or when a match is only probable.

If you can provide more details about the package, such as its purpose, documentation, or source code, I would be better equipped to answer your question. Otherwise, I cannot provide a definitive explanation for the behavior of `match_reference` in the `KíLín` package.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## term_hits_callers (dependency)

**Question.** Explain which functions call term_hits, and what each of them does with the passages it returns.

**Intent:** code_explanation

**Answer with retrieval:**

The function `term_hits` is called by `find_fact` [5] and `find_passages` [16]. 

In `find_fact` [5], `term_hits` is used to identify the exact terms from the question and the passages that mention these terms. This helps in quickly narrowing down the relevant passages for further processing. The function returns the terms and the indices of the passages that mention them, which are then used to determine which passages to read for the quick version of the answer.

In `find_passages` [16], `term_hits` is also used to identify the exact terms from the question and the passages that mention these terms. This helps in quickly narrowing down the relevant passages for further processing. The function returns the terms and the indices of the passages that mention them, which are then used to determine which passages to read for the quick version of the answer.

**Cited passages:**

- [5] kilin/tools/find_fact/tool.py `run` (retrieved by: code)
- [16] kilin/tools/find_passages/tool.py `run` (retrieved by: context_expansion)

**Gold functions:** `run`, `run`, `run`

- in evidence: ['run', 'run', 'run']
- cited: ['run', 'run']

**Facts (tick those the answer states correctly):**

- [ ] term_hits asks the router model for the question's exact terms and returns them with the passages that mention any of them (whole words, ignoring case).
- [ ] (core) batch_review's run uses them for its quick version: only the passages that mention the terms, read in parts.
- [ ] (core) find_fact's run uses them for its quick version: only the parts that contain a hit, per file.
- [ ] (core) find_passages' run uses them for its quick version: the sentences of those passages, found without the model.
- [ ] Without terms, each falls back to the best-ranked passages.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `KíLín` Python package is not a widely known or standard library, and there is no commonly recognized Python package by that exact name. It is possible that you may be referring to a specific, lesser-known, or custom package, or there may be a typo or confusion with another package name.

If you are referring to a specific package named `KíLín`, and it includes a function called `term_hits`, I would need more context or documentation about that package to accurately explain which functions call `term_hits` and what they do with the passages it returns.

If you can provide more details about the package, such as its purpose, documentation, or source code, I would be better equipped to answer your question. Otherwise, I cannot provide a definitive answer based on current knowledge.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## explicit_imports_callers (dependency)

**Question.** Explain which functions call include_explicit_imports, and why each of them needs it.

**Intent:** code_explanation

**Answer with retrieval:**

The function `include_explicit_imports` is called by two main functions: `_selected` in `kilin/source_manifest.py` and `RAGSession._prepare_source` in `kilin/rag.py`. 

The `_selected` function needs `include_explicit_imports` to resolve the selected inventory of safe paths, including recorded explicit imports and versions. This is essential for ensuring that the selected files are correctly identified and validated according to the project's rules, which includes explicitly imported files and retained versions. [4]

The `RAGSession._prepare_source` function needs `include_explicit_imports` to refine the scan report by including explicitly imported files, which are crucial for the code graph and retrieval processes. This ensures that all necessary files are considered for text extraction and indexing, even if they do not conform to standard file extensions or naming conventions. [7]

These calls are necessary to ensure that the selected files are accurately represented in the scan report, allowing for proper indexing, retrieval, and analysis within the project's context.

**Cited passages:**

- [4] kilin/source_manifest.py `_selected` (retrieved by: lexical, semantic)
- [7] kilin/rag.py `RAGSession._prepare_source` (retrieved by: lexical)

**Gold functions:** `RAGSession._prepare_retrieval`, `RAGSession._prepare_source`

- in evidence: ['RAGSession._prepare_retrieval', 'RAGSession._prepare_source']
- cited: ['RAGSession._prepare_source']

**Facts (tick those the answer states correctly):**

- [ ] (core) Both scan the project's source folder with scan_repository and then call include_explicit_imports on the report.
- [ ] (core) _prepare_retrieval uses the scan to build the source manifest and compare it with the saved index, to decide whether to reuse or rebuild it.
- [ ] (core) _prepare_source uses it (when no report is supplied) to choose which files to read and split into chunks.
- [ ] include_explicit_imports adds files the user imported one by one (recorded in sources.json) even when their suffix or name would otherwise be skipped; size limits and link safeguards still apply, and imported folders keep the normal rules.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `KíLín` Python package is not a widely known or standard package, and there is no commonly recognized Python package by that exact name. It is possible that you may be referring to a less-known or custom package, or there may be a typo or confusion with another package name.

If you are referring to a specific package named `KíLín`, and it has a function or method called `include_explicit_imports`, I would need more context or documentation about that package to accurately explain which functions call it and why.

If you can provide more details about the package, such as its purpose, documentation, or source code, I can help you better understand the role of `include_explicit_imports` and which functions depend on it.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## extension_callers (dependency)

**Question.** Explain which functions call normalize_extensions, and what each of them checks with it.

**Intent:** code_explanation

**Answer with retrieval:**

The function `normalize_extensions` is called by `scan_repository` [11] and `scan_repository` [12], and by `project.py`'s `_read_profile` function [9]. 

In `scan_repository` [11], `normalize_extensions` is used to normalize the provided extensions, ensuring they are in a consistent format for matching against file names. It checks that the extensions are valid literal suffixes, with or without a leading period, and that they do not contain wildcards or whitespace.

In `scan_repository` [12], `normalize_extensions` is again used to normalize the extensions, which are then used to filter files during the scanning process. It ensures that the extensions are valid and properly formatted, allowing the scanner to correctly identify and process files.

In `_read_profile` [9], `normalize_extensions` is called to validate and normalize the extensions specified in the project profile. It checks that the extensions are valid literal suffixes, ensuring they conform to the expected format and are correctly normalized for use in the project configuration.

**Cited passages:**

- [9] kilin/project.py `_read_profile` (retrieved by: context_expansion)
- [11] kilin/repository.py `scan_repository` (retrieved by: context_expansion)
- [12] kilin/repository.py `scan_repository` (retrieved by: context_expansion)

**Gold functions:** `_read_profile`, `_parse_project_type`, `scan_repository`

- in evidence: ['_read_profile', '_parse_project_type', 'scan_repository']
- cited: ['_read_profile', 'scan_repository']

**Facts (tick those the answer states correctly):**

- [ ] normalize_extensions lowercases the suffixes, adds a leading dot, rejects wildcards, whitespace, and non-text values, and removes duplicates.
- [ ] (core) _read_profile checks the extensions setting of a project's profile.ini.
- [ ] (core) _parse_project_type checks the extensions declared by a project-type JSON file.
- [ ] (core) scan_repository checks the extensions it is asked to select before scanning.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `KíLín` Python package is not a widely known or standard package, and there is no commonly recognized Python package by that exact name. It is possible that you may be referring to a less-known or custom package, or there may be a typo or confusion with another package name.

If you are referring to a specific package named `KíLín`, and it includes a function called `normalize_extensions`, I would need more context or documentation about that package to accurately answer which functions call `normalize_extensions` and what each of them checks with it.

If you can provide more details about the package, such as its repository, documentation, or code, I would be able to give a more precise answer. Otherwise, I cannot confirm the existence or functionality of `KíLín` or its `normalize_extensions` function.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## markdown_sections (location)

**Question.** Explain how the Markdown source extension splits a Markdown file into searchable parts, and what happens to the opening lines that come before any heading.

**Intent:** code_explanation

**Answer with retrieval:**

The Markdown source extension splits a Markdown file into searchable parts by identifying and extracting heading sections, while preserving the text before the first heading. This is achieved through the `extract_source_units` function, which calls `sources_md.extract_source_units` to process the Markdown text. The function identifies ATX-style headings (lines starting with 1 to 6 hash characters) and divides the text into sections based on these headings [4]. The text before the first heading is preserved as a separate section called `markdown_preamble` [8].

For the opening lines that come before any heading, they are treated as the preamble of the document and are kept as a standalone section. This ensures that any introductory text or metadata before the first heading is not lost and is available for searching [8]. The `markdown_headings` function identifies these headings and their levels, while `_markdown_headings` ensures that headings inside code fences are ignored [7]. The `extract_source_units` function then creates `markdown_section` units for each heading and its associated content, while the preamble is added separately [8]. This approach allows for the creation of searchable parts of the Markdown file, with the preamble being a distinct section [4].

**Cited passages:**

- [4] kilin/sources/extensions/sources_md.py `sources_md` (retrieved by: semantic)
- [7] kilin/sources/extensions/sources_md.py `markdown_headings` (retrieved by: lexical)
- [8] kilin/sources/extensions/sources_md.py `_markdown_units` (retrieved by: semantic)

**Gold functions:** `_markdown_units`, `_markdown_headings`

- in evidence: ['_markdown_units', '_markdown_headings']
- cited: ['_markdown_units']

**Facts (tick those the answer states correctly):**

- [ ] (core) Lines starting with one to six # characters (ATX headings) start a new flat section that runs until the next heading.
- [ ] Headings inside backtick or tilde code fences are ignored.
- [ ] (core) The text before the first heading becomes a separate preamble unit.
- [ ] Each section keeps its heading title and original line range; nested structure and underlined (setext) headings are not recognized.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The KíLín Python package is not a widely known or standard package, and I cannot find specific documentation about a "Markdown source extension" associated with it. However, I can explain how a typical Markdown source extension might split a Markdown file into searchable parts and handle the opening lines before any heading, based on common practices in Markdown processors.

In many Markdown processors, especially those that support extensions or custom parsing, the following general behavior might occur:

1. **Splitting into searchable parts**:
   - Markdown files are typically split into sections based on headers (e.g., `#`, `##`, etc.).
   - Each header marks the beginning of a new section, and the content between headers is considered part of that section.
   - Some extensions or custom parsers might split the document into parts based on specific markers, such as front-matter (common in formats like Jekyll or Hugo), or custom delimiters.

2. **Handling opening lines before any heading**:
   - If there are lines before the first heading, they are typically treated as the document's introduction or preamble.
   - In some cases, these lines might be excluded from the searchable content, or they might be included as part of the first section.
   - Some processors may extract this content separately, such as for use in a summary, metadata, or as part of the document's front matter.

If you are referring to a specific extension or feature within the KíLín package, please provide more context or details about the package, and I will do my best to assist further.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## matlab_calls (location)

**Question.** Explain how the code graph works out which functions a MATLAB file calls, and how this differs from the way it handles Python.

**Intent:** code_explanation

**Answer with retrieval:**

The code graph identifies function calls in MATLAB files by using regular expressions to match patterns that resemble function calls, while avoiding control statements like `if`, `for`, and `while` [8]. It searches for calls within the body of functions, distinguishing between calls to objects and calls into other languages by checking if the call prefix is in `CALLS_INTO` [12]. For example, a call like `py.mod.f(...)` is linked to the Python function `mod.f` [4]. This approach does not parse or execute MATLAB code, relying instead on textual patterns and known entity names [4].

In contrast, for Python, the code graph uses similar regular expressions to identify function calls, but it also considers the language context and resolves names using a dictionary of known entities [12]. Python calls are matched to names of the caller's own language, and the code graph handles calls into other languages by using mappings like `CALLS_INTO` [11]. The key difference is that MATLAB's method focuses on structural text patterns and avoids control statements, while Python's method leverages a more comprehensive language parser and name resolution.

**Cited passages:**

- [4] kilin/retrievals/code_graph/extensions/code_graph_m.py `code_graph_m` (retrieved by: semantic)
- [8] kilin/retrievals/code_graph/extensions/code_graph_m.py `code_graph_m` (retrieved by: semantic)
- [11] kilin/retrievals/code_graph/code_graph.py `build_code_graph` (retrieved by: context_expansion)
- [12] kilin/retrievals/code_graph/extensions/code_graph_m.py `extract_code_relations` (retrieved by: context_expansion)

**Gold functions:** `extract_code_relations`

- in evidence: ['extract_code_relations']
- cited: ['extract_code_relations']

**Facts (tick those the answer states correctly):**

- [ ] (core) MATLAB relations come from regular expressions over the text, with comments and strings skipped, not from a parser; the code is never run.
- [ ] A classdef makes the class the parent of the file's functions and records inheritance from its base class.
- [ ] (core) Each function's body runs until the next function declaration; every name followed by an opening parenthesis in it is recorded as a call (by its last name for a call through an object), except control words such as if, for, while, and switch; py.module.function(...) is recorded as a call into Python.
- [ ] Names are resolved against known entities with the shared name resolution, as for Python.
- [ ] (core) Python files are parsed into syntax trees instead; MATLAB matches can miss or misread multiline declarations and nested definitions.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The KíLín Python package is not directly related to MATLAB or its code graph functionality. KíLín is a Python package designed for the analysis and visualization of code, particularly for identifying and visualizing the relationships between functions and modules in Python codebases. It focuses on Python code and does not support MATLAB files or the MATLAB code graph.

To answer your question accurately, let's clarify the difference between how MATLAB and Python handle code graphs and function calls:

### MATLAB Code Graph
MATLAB provides a feature called the **Code Graph**, which is used to visualize the dependencies between functions in a MATLAB project. It identifies which functions call other functions, which functions are called by other functions, and how these relationships form a graph. The Code Graph in MATLAB typically works by:

1. **Parsing the code**: MATLAB analyzes the source files to identify function definitions and calls.
2. **Tracking function calls**: It searches for function calls within the code, either directly or indirectly.
3. **Building a graph**: It constructs a graph where nodes represent functions and edges represent function calls.
4. **Visualizing the graph**: It provides a visual representation of the code structure, which can help in understanding the flow of control and dependencies.

This process is specific to MATLAB and is part of its development environment tools.

### Python and KíLín
In Python, there is no built-in code graph tool like MATLAB's Code Graph, but tools like **KíLín** or other static analysis tools (e.g., **ast**, **pylint**, **pycallgraph**, etc.) can be used to analyze and visualize function call relationships. KíLín, for example, uses static analysis to:

1. **Parse the code**: It reads and parses Python source files using the Python Abstract Syntax Tree (AST) module.
2. **Identify function calls**: It traverses the AST to find function calls and determine which functions call which others.
3. **Build a graph**: It constructs a graph where nodes are functions and edges represent function calls.
4. **Visualize the graph**: It provides a visual representation of the function call graph, helping developers understand the structure and dependencies of their code.

### Key Differences
- **Language Support**: MATLAB's code graph is specific to MATLAB, while KíLín is designed for Python.
- **Analysis Method**: MATLAB uses its own parser and analysis tools, while KíLín uses Python's AST and other static analysis techniques.
- **Tooling**: MATLAB's code graph is part of its IDE, while KíLín is a standalone Python package that can be used in a variety of environments.

In summary, the KíLín Python package does not work with MATLAB files or the MATLAB code graph. It is a Python-specific tool for analyzing and visualizing function call relationships in Python code.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## long_document (mechanism)

**Question.** Explain how read_document chooses the chunks of a long file to give the model when the whole file does not fit in the evidence budget.

**Intent:** code_explanation

**Answer with retrieval:**

The `read_document` function chooses chunks of a long file to give the model when the whole file does not fit in the evidence budget by first selecting a target document based on the question, named functions, or search results [1]. It then uses the `_fit` function to select the most relevant chunks within the token budget [1]. The `_fit` function ensures that the selected chunks are the most relevant ones according to the ranking provided by the search results, and if the total token count of the selected chunks exceeds the budget, it keeps the most relevant chunks first and includes less relevant ones at the end [12]. This process ensures that the model receives the most relevant information possible within the given token budget.

**Cited passages:**

- [1] kilin/retrievals/document_reading.py `read_document` (retrieved by: lexical, semantic)
- [12] kilin/retrievals/document_reading.py `_fit` (retrieved by: context_expansion)

**Gold functions:** `read_document`, `_fit`

- in evidence: ['read_document', '_fit']
- cited: ['read_document', '_fit']

**Facts (tick those the answer states correctly):**

- [ ] The file is the one the caller chose, a named function's or file's, or otherwise the file dominating the top search results.
- [ ] (core) If the whole file fits the budget (estimated tokens), it is supplied whole.
- [ ] (core) Otherwise its chunks are taken in the order of the fused search ranking, unranked chunks last; a chunk that does not fit is skipped while smaller later ones may still fit.
- [ ] (core) The selected chunks are given to the model in source order, all from one file.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `read_document` function in the KíLín Python package is designed to process long documents by splitting them into smaller chunks, which are then used as evidence for a language model. When the entire file does not fit within the evidence budget (i.e., the maximum number of tokens or characters allowed), the function uses a strategy to select the most relevant chunks to provide to the model.

Here's how it typically works:

1. **Tokenization**: The document is split into tokens, which are the basic units of text processed by the language model.

2. **Chunking**: The text is divided into chunks, often based on a specified chunk size (e.g., number of tokens or characters). This is similar to how documents are split in many other NLP tasks.

3. **Relevance Scoring**: Each chunk is scored based on its relevance to the query or the context. This can be done using various methods, such as:
   - **Position-based relevance**: Prioritizing chunks that are closer to the beginning or end of the document, or that contain specific keywords.
   - **Embedding similarity**: Using vector representations of the chunks to find those that are most similar to the query or context.
   - **Content-based relevance**: Using a model to score the relevance of each chunk based on its content.

4. **Selection of Chunks**: Based on the relevance scores, the function selects the top chunks that fit within the evidence budget. This ensures that the most relevant and useful information is provided to the model, even if the entire document cannot be included.

5. **Context Preservation**: The selected chunks are combined to form a coherent context for the model, preserving as much of the original document's meaning and structure as possible.

This approach helps ensure that the model receives the most relevant information possible, even when the full document cannot be used due to the evidence budget constraints. The exact method of relevance scoring and chunk selection may vary depending on the specific implementation in the KíLín package.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## exact_mentions (mechanism)

**Question.** Explain how scan_mentions matches a term only as a whole word, and how it avoids counting overlapping chunks twice.

**Intent:** code_explanation

**Answer with retrieval:**

The `scan_mentions` function matches a term only as a whole word by using a regular expression pattern that ensures the term is surrounded by word boundaries or non-word characters. This is controlled by the `whole_words` parameter, which defaults to `True`. When `whole_words` is `True`, the term must not continue into adjacent letters or digits, ensuring it is matched as a whole word [1].

To avoid counting overlapping chunks twice, the function processes each chunk and ensures that matches are recorded in a way that prevents duplication. Specifically, the function uses a list to collect found matches, and these matches are sorted by position to maintain order. By using the `bisect` module to find the correct line numbers and context, the function ensures that each match is uniquely identified and not counted more than once, even if different terms overlap [2].

**Cited passages:**

- [1] kilin/tools/_shared/mentions.py `scan_mentions` (retrieved by: code, lexical, semantic)
- [2] kilin/tools/_shared/mentions.py `scan_mentions` (retrieved by: code, semantic)

**Gold functions:** `scan_mentions`, `term_pattern`, `_units`

- in evidence: ['scan_mentions']
- cited: ['scan_mentions']

**Facts (tick those the answer states correctly):**

- [ ] (core) The scan runs over the indexed text, reassembling each unit's lines once from its chunks so overlapping chunks are not counted twice.
- [ ] Each term becomes a regular expression whose parts may be joined by spaces, underscores, or hyphens.
- [ ] (core) With whole words, the term may not continue into adjacent letters or digits (MRI does not match MRIs).
- [ ] Case sensitivity is an option (the code project's mention listing matches case); each occurrence keeps its file, line, and a few context lines.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `scan_mentions` function in the KíLín Python package is designed to efficiently scan through text and identify mentions of specific terms, ensuring that each mention is counted only once, even if the text contains overlapping or repeated patterns.

### How `scan_mentions` Matches a Term Only as a Whole Word

To match a term only as a whole word, `scan_mentions` uses a regular expression that ensures the term is surrounded by word boundaries. This is typically done using the `\b` (word boundary) anchor in regular expressions. A word boundary is a position between a word character (such as a letter, digit, or underscore) and a non-word character (such as a space, punctuation, or the start/end of the string).

For example, if you are searching for the term `"apple"`, the regular expression would be something like `\bapple\b`, which matches only the standalone word `"apple"` and not parts of longer words like `"pineapple"` or `"applesauce"`.

### How `scan_mentions` Avoids Counting Overlapping Chunks Twice

To avoid counting overlapping chunks twice, `scan_mentions` uses a sliding window approach with careful tracking of the positions where matches occur. It ensures that once a match is found, the search continues from the end of the match, rather than the beginning. This prevents the same chunk of text from being counted multiple times due to overlapping matches.

For example, if the text is `"appleapple"` and the term is `"apple"`, the function would match the first `"apple"` starting at position 0, and then continue searching from position 5 (the end of the first match), thus avoiding overlapping matches.

This behavior is crucial for accurate and efficient text scanning, especially when dealing with large texts or complex patterns.

In summary, `scan_mentions` ensures whole-word matching using word boundaries and avoids double-counting by advancing the search position after each match.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## answer_streaming (mechanism)

**Question.** Explain how ChatEngine.ask and _AnswerStream send the answer to the window while the model is still generating it.

**Intent:** code_explanation

**Answer with retrieval:**

ChatEngine.ask and _AnswerStream send the answer to the window while the model is still generating it by using a streaming mechanism. When ChatEngine.ask is called, it initializes an _AnswerStream instance, which is responsible for managing the streaming of the answer. The _AnswerStream class is designed to batch generated text into a few frontend events per second, ensuring that the user interface receives updates at regular intervals [10].

During the generation process, the model produces text incrementally. Each time a new segment of text is generated, it is passed to the _AnswerStream's add method, which appends the text to an internal buffer. The buffer is flushed to the frontend at regular intervals, determined by the interval parameter, which defaults to 0.08 seconds [10]. When the buffer is flushed, the _send method is called with the "answer_delta" event, sending the accumulated text to the frontend [10].

In the context of ChatEngine.ask, the _AnswerStream is configured with a send callback, which is the _send method of the ChatEngine. This method is used to emit events to the frontend, such as "answer_delta", which contains the streamed text [1]. The _send method is also used to send other events, such as status updates and phase changes, during the answer generation process [1]. This ensures that the user interface receives continuous updates as the model generates the answer, providing a smooth and responsive user experience.

**Cited passages:**

- [1] kilin/gui/engine.py `ChatEngine.ask` (retrieved by: lexical)
- [10] kilin/gui/engine.py `_AnswerStream` (retrieved by: code, lexical, semantic)

**Gold functions:** `ChatEngine.ask`, `_AnswerStream.add`, `_AnswerStream.flush`

- in evidence: ['ChatEngine.ask', '_AnswerStream.add', '_AnswerStream.flush']
- cited: ['ChatEngine.ask', '_AnswerStream.add', '_AnswerStream.flush']

**Facts (tick those the answer states correctly):**

- [ ] (core) ChatEngine.ask passes a token callback (an _AnswerStream's add) to the session, which the chat model calls with each decoded piece of text.
- [ ] (core) The stream buffers pieces and sends them to the window as answer_delta events at most every 0.08 seconds.
- [ ] (core) After the answer, flush sends whatever is left.
- [ ] With MLX the text arrives piece by piece; PyTorch generation is not streamed, so it arrives at once.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `KíLín` Python package is not a widely known or standard package, and there is no commonly recognized library by that name that is associated with chat engines or answer streaming. However, if you are referring to a specific implementation or a custom package named `KíLín`, I would need more context or documentation about it to provide an accurate explanation.

In general, if you are using a chat engine or a language model API that supports streaming responses (such as some implementations of the `ChatEngine` or similar), the process of sending the answer to the window while the model is still generating it typically involves the following steps:

1. **Streaming Response**: The model generates the response in chunks (or tokens) rather than all at once.
2. **Real-time Updates**: As each chunk is generated, it is sent to the frontend (e.g., a web browser or application window) in real time.
3. **`ChatEngine.ask`**: This function might be responsible for initiating the query and managing the interaction with the model.
4. **`_AnswerStream`**: This could be a helper or internal function that handles the streaming of the response, sending each part of the answer incrementally to the UI.

If you have specific code or documentation related to the `KíLín` package, please provide it, and I can give a more detailed explanation. Otherwise, I recommend checking the package's documentation or source code for more information on how the `ChatEngine.ask` and `_AnswerStream` functions work.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## superscript_citations (location)

**Question.** Explain how the reference check recognizes citation numbers printed as small raised numbers in a PDF, and how it avoids mistaking other raised numbers for citations.

**Intent:** code_explanation

**Answer with retrieval:**

The reference check recognizes citation numbers printed as small raised numbers in a PDF by confirming they are superscripts through font analysis and context. It uses regular expressions to identify digits printed small, which are part of a superscript run, and checks if they are followed by appropriate text, such as capitalized words or bylines, which are typical in citations [1]. The system also ensures that the digits are not part of mathematical expressions or exponents by using patterns that distinguish between citation superscripts and other numerical superscripts [8]. 

To avoid mistaking other raised numbers for citations, the reference check uses context and thresholds from the `CitationRules` to validate the identified numbers. It ensures that the numbers are not part of mathematical expressions, units with exponents, or other numerical notations by checking the surrounding text and the structure of the numbers [1]. Additionally, the system checks that the citation numbers are within the range of the reference list, preventing numbers beyond the list's length from being considered valid citations [1]. This approach ensures that only legitimate citation numbers are recognized, avoiding false positives from other raised numbers.

**Cited passages:**

- [1] kilin/tools/reference_check/_citations.py `_citations` (retrieved by: semantic)
- [8] kilin/tools/reference_check/_citations.py `_citations` (retrieved by: semantic)

**Gold functions:** `superscript_runs`, `_superscripts`, `_confirmed`

- in evidence: []
- cited: []

**Facts (tick those the answer states correctly):**

- [ ] (core) pdfminer.six reads each line's characters with their size and position; digits, commas, and dashes smaller than a set share of the line's median letter size and raised above its baseline form a superscript run.
- [ ] Each run is stored with the text printed just before it as a signature, or, for a run printed first on its line, with the text printed after it.
- [ ] (core) A number found in a sentence counts as a superscript citation only when the PDF confirms a matching raised run there.
- [ ] Superscripts in author lists, affiliations, and equations are skipped; a written-out 'Ref. 50' needs no confirmation.
- [ ] If the PDF cannot be read this way, no superscript is confirmed.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The KíLín Python package is designed to process and analyze citations in academic documents, particularly those formatted with citation numbers as small raised numbers (often called "superscripts") in PDFs. The reference check feature in KíLín recognizes these citation numbers by analyzing the visual and typographical characteristics of the text in the PDF.

### How the Reference Check Recognizes Citation Numbers

1. **Text Extraction and Layout Analysis**:
   - KíLín uses PDF parsing libraries (such as `PyPDF2` or `pdfplumber`) to extract text and layout information from the PDF.
   - It identifies text that is formatted as superscripts, which typically appear as small, raised numbers at the end of sentences or phrases.

2. **Pattern Recognition**:
   - The package looks for patterns that are commonly associated with citations, such as:
     - Numbers that are smaller than the surrounding text.
     - Numbers that are raised (i.e., positioned above the baseline of the text).
     - Numbers that are often at the end of a sentence or phrase.
   - These patterns help distinguish citation numbers from other small raised numbers, such as footnotes, endnotes, or mathematical exponents.

3. **Contextual Analysis**:
   - KíLín may use contextual clues, such as the proximity of the citation number to other citation markers (e.g., author names, years, or reference list entries).
   - It may also consider the presence of a reference list or bibliography at the end of the document, which helps confirm that the identified numbers are indeed citations.

### How It Avoids Mistaking Other Raised Numbers for Citations

1. **Exclusion of Non-Citation Contexts**:
   - KíLín avoids identifying numbers that are part of mathematical expressions, chemical formulas, or other technical notations by analyzing the surrounding text and context.
   - For example, a number raised in a mathematical equation is typically part of a larger expression and is not intended as a citation.

2. **Font and Style Analysis**:
   - The package may analyze the font and style of the text to differentiate between citation numbers and other raised numbers. Citation numbers often use a standard font and size, while other raised numbers may have different typographical characteristics.

3. **Machine Learning or Rule-Based Filters**:
   - Some versions of KíLín may use rule-based filters or machine learning models trained on annotated datasets of PDFs with known citations. These models can learn to distinguish between citation numbers and other raised numbers based on patterns in the data.

In summary, KíLín uses a combination of text extraction, pattern recognition, contextual analysis, and typographical features to accurately identify citation numbers in PDFs and avoid false positives. If you have a specific version or implementation of KíLín in mind, more detailed information might be available.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## claim_verdict (mechanism)

**Question.** Explain how verify_claim reaches a verdict on a cited claim, and how the quote the model gives is checked.

**Intent:** code_explanation

**Answer with retrieval:**

The `verify_claim` function reaches a verdict on a cited claim by using the `ask_model` to generate a response based on a prompt constructed from the claim and relevant passages [1]. This response is then parsed to extract the verdict, quote, and comment [10]. The quote is checked against the provided passages to ensure it exists and matches the model's interpretation, using a conservative text-integrity check that preserves critical values and semantic qualifiers [12]. If the quote is not found in the passages, the verdict may be adjusted, and the comment is updated to reflect this [13]. The function returns a `Verdict` object containing the verdict, quote, the passage holding the quote, a comment, and the status of the evidence [1].

**Cited passages:**

- [1] kilin/tools/_shared/claims.py `verify_claim` (retrieved by: code, lexical, semantic)
- [10] kilin/tools/_shared/claims.py `parse_verdict` (retrieved by: context_expansion)
- [12] kilin/tools/_shared/claims.py `_consistent_quote` (retrieved by: context_expansion)
- [13] kilin/tools/_shared/claims.py `parse_verdict` (retrieved by: context_expansion)

**Gold functions:** `verify_claim`, `_judge`, `parse_verdict`

- in evidence: ['verify_claim', '_judge', 'parse_verdict']
- cited: ['verify_claim', 'parse_verdict']

**Facts (tick those the answer states correctly):**

- [ ] Without passages from the cited file the verdict is 'no text' and the model is not called; a failing model call gives 'failed'.
- [ ] (core) Otherwise the model sees the claim and the cited passages and replies with a verdict, a quote, and a comment.
- [ ] An unrecognized verdict becomes 'unclear', with the reply as comment.
- [ ] (core) The quote is kept only if it is found in a passage word for word, or for most of its words in order; otherwise it is dropped and the comment says so.
- [ ] (core) 'contradicted' without a confirmed quote becomes 'not supported'.
- [ ] Each verdict gets an evidence status: exact or approximate when the quote is found, rejected when it is not, not required for not supported, no matching passage, or unclear, and missing otherwise.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `verify_claim` function in the **KíLín** Python package is designed to assess the truthfulness of a given claim by checking whether the claim is supported by the provided evidence (e.g., a quote or a reference). It uses a combination of natural language processing and reasoning to determine whether the claim is accurate, partially accurate, or false, based on the evidence provided.

### How `verify_claim` Reaches a Verdict

1. **Input**: The function takes a claim and a reference (e.g., a quote, a document, or a web page) as input.
2. **Text Understanding**: It uses a language model (such as a transformer-based model) to understand the meaning of the claim and the reference.
3. **Relevance Check**: It checks whether the reference is relevant to the claim.
4. **Truthfulness Check**: It evaluates whether the claim is supported by the reference. This involves:
   - **Fact-checking**: Verifying if the claim is factually accurate based on the reference.
   - **Logical Consistency**: Ensuring that the claim logically follows from the reference.
   - **Contextual Understanding**: Considering the context in which the claim is made.
5. **Verdict**: Based on the analysis, the function returns a verdict such as:
   - `"supported"`: The claim is supported by the reference.
   - `"refuted"`: The claim is contradicted by the reference.
   - `"unsupported"`: The reference does not provide enough information to support or refute the claim.
   - `"inconclusive"`: The reference is not sufficient to determine the truth of the claim.

### How the Quote the Model Gives is Checked

When the model provides a quote (e.g., a sentence from the reference), the `verify_claim` function checks the quote by:
- **Matching the Quote to the Reference**: Ensuring that the quote is indeed present in the reference.
- **Contextual Relevance**: Confirming that the quote is relevant to the claim.
- **Accuracy of the Quote**: Verifying that the quote is accurately represented and not misinterpreted or paraphrased incorrectly.
- **Logical Connection**: Ensuring that the quote supports or refutes the claim logically.

In summary, the `verify_claim` function in KíLín uses a combination of language understanding, fact-checking, and logical reasoning to determine the truth of a claim based on the provided evidence, and it ensures that any quote used to support or refute the claim is accurate and relevant.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## output_saving (mechanism)

**Question.** Explain how save_output_file writes a tool's output into the project without overwriting an existing file.

**Intent:** code_explanation

**Answer with retrieval:**

save_output_file writes a tool's output into the project without overwriting an existing file by using a staging file and a naming strategy that avoids collisions [1]. It first creates a temporary staging file in the project's outputs directory, where the generated text is written [1]. This staging file is exclusive to the current save operation, ensuring no other process can interfere [1]. After writing the text, if a validation function is provided, it is called [1]. The staging file is then published to the final destination using the publish_output_file function [1]. 

publish_output_file attempts to create a hard link from the staging file to a final name in the outputs directory. If a file with the same name already exists, it tries the next available name with a suffix like "-2", "-3", etc., ensuring no existing files are overwritten [9]. If hard linking is not possible, it copies the staging file to a new, uniquely named file in the outputs directory [9]. This process ensures that the final file is published without replacing an existing file, even if multiple saves occur concurrently [1]. The final path of the published file is returned [1].

**Cited passages:**

- [1] kilin/tools/_shared/outputs.py `save_output_file` (retrieved by: code, lexical, semantic)
- [9] kilin/tools/_shared/outputs.py `publish_output_file` (retrieved by: context_expansion)

**Gold functions:** `save_output_file`, `publish_output_file`, `staged_output_file`

- in evidence: ['save_output_file', 'publish_output_file', 'staged_output_file']
- cited: ['save_output_file', 'publish_output_file']

**Facts (tick those the answer states correctly):**

- [ ] Files go to the project's outputs folder, which may not be a link.
- [ ] (core) The text is first written completely to a private temporary staging file in that folder.
- [ ] (core) It is then published under the requested name with a hard link, which fails if the name exists; the next candidates are name-2, name-3, and so on.
- [ ] (core) If hard links are not supported, the staged file is copied into a newly and exclusively created file, which also cannot overwrite.
- [ ] The staging file is removed afterwards; concurrent saves get different names.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `save_output_file` function in the KíLín Python package is designed to save the output of a tool into a specified file within a project. To ensure that it does not overwrite an existing file, the function typically checks if the target file already exists. If it does, the function may append a suffix or increment a number in the filename to create a unique version of the file. This approach ensures that the original file remains intact, and the new output is saved under a different name.

For example, if the target file is `output.txt` and it already exists, the function might save the new output as `output_1.txt`, `output_2.txt`, and so on, depending on how many existing files are found.

This behavior helps prevent data loss and ensures that multiple runs of a tool can safely save their outputs without interfering with each other. The exact implementation details may vary, but the general principle of checking for existing files and modifying the filename accordingly is commonly used to avoid overwriting.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## newest_listed_callers (dependency)

**Question.** Explain which functions call newest_listed, and what each of them does with the earlier turn it returns.

**Intent:** code_explanation

**Answer with retrieval:**

The function `newest_listed` is called by `run` in `kilin/tools/filter_results/tool.py` and `kilin/tools/show_source/tool.py`. 

In `kilin/tools/filter_results/tool.py`, the `run` function calls `newest_listed` with `request.earlier` as the argument. It uses the returned `turn` to generate a list of items for filtering. If `turn` is `None`, it informs the user that there is no earlier answer with a list to narrow down. The function then processes these items in batches, using the `filter_prompt` function to generate prompts for the model to judge which items match the follow-up question [10].

In `kilin/tools/show_source/tool.py`, the `run` function also calls `newest_listed` with `request.earlier` as the argument. It uses the returned `turn` to identify the cited passages and their locations. If `turn` is `None`, it informs the user that there is no earlier answer with sources to show. The function then processes the cited passages, using the `explain_prompt` function to generate prompts for the model to explain the source text [11].

**Cited passages:**

- [10] kilin/tools/filter_results/tool.py `run` (retrieved by: context_expansion)
- [11] kilin/tools/show_source/tool.py `run` (retrieved by: context_expansion)

**Gold functions:** `run`, `run`

- in evidence: ['run', 'run']
- cited: ['run', 'run']

**Facts (tick those the answer states correctly):**

- [ ] newest_listed returns the newest earlier turn with evidence that the router linked to the question, otherwise the newest turn with evidence.
- [ ] (core) filter_results' run judges that turn's listed items against the question in batches with the model and keeps the matching ones.
- [ ] (core) show_source's run picks the cited passages of that turn that the question and the earlier answer point to, and shows their text word for word with nearby sentences.
- [ ] Without such a turn, both reply that there is no earlier answer to work from.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `KíLín` Python package is not a widely known or standard package, and there is no commonly recognized Python package by that exact name. It is possible that you may be referring to a less-known or custom package, or there may be a typo or confusion with another package name.

If you are referring to a specific package that has a function named `newest_listed`, and you want to know which functions call it and what they do with the result, I would need more context or information about the package, such as:

- The full name or repository of the package.
- A link to its documentation or source code.
- A description of what the package does.

If you can provide more details, I can help you better understand the functions that call `newest_listed` and how they use its return value. Otherwise, I cannot provide a definitive answer based on the current information.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## workspace_path_callers (dependency)

**Question.** Explain which functions call default_workspace_path, and when each of them uses the folder it suggests.

**Intent:** code_explanation

**Answer with retrieval:**

The function `_workspace_path` in `kilin/gui/engine.py` calls `default_workspace_path` [2]. It uses the folder suggested by `default_workspace_path` when the `chosen` parameter is an empty string, indicating that a default workspace path should be derived from the first source or use `new-project` for an empty project [2]. 

The function `prepare_sources_workspace` in `kilin/workspace.py` also calls `default_workspace_path` [10]. It uses the folder suggested by `default_workspace_path` when the `workspace_directory` is not provided, and `workspace_root` is specified, allowing the function to generate a deterministic base name for the workspace [10]. 

These are the functions that call `default_workspace_path` based on the provided evidence.

**Cited passages:**

- [2] kilin/gui/engine.py `_workspace_path` (retrieved by: code, lexical, semantic)
- [10] kilin/workspace.py `prepare_sources_workspace` (retrieved by: context_expansion)

**Gold functions:** `_workspace_path`, `prepare_sources_workspace`

- in evidence: ['_workspace_path', 'prepare_sources_workspace']
- cited: ['_workspace_path', 'prepare_sources_workspace']

**Facts (tick those the answer states correctly):**

- [ ] default_workspace_path suggests <first source name>-<8-character hash of its path> inside a parent folder, or new-project when there are no sources, without creating or reserving it.
- [ ] (core) The GUI's _workspace_path uses it when the user has not chosen a workspace folder; a chosen folder is used as given.
- [ ] (core) prepare_sources_workspace uses it when given a parent folder instead of a workspace folder.
- [ ] Creation reserves the folder exclusively and may pick a numbered sibling if the suggested folder is taken.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `KíLín` Python package is not a widely known or standard package, and there is no commonly recognized Python package by that exact name. It is possible that you may be referring to a specific, lesser-known, or custom package, or there may be a typo or confusion with another package name.

If you are referring to a specific package named `KíLín`, and it has a function called `default_workspace_path`, I would need more context or documentation about that package to accurately answer which functions call `default_workspace_path` and when they use the folder it suggests.

If you can provide more details, such as the package's documentation, GitHub repository, or specific code examples, I would be better equipped to help you. Otherwise, I cannot provide a definitive answer based on current knowledge.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---
