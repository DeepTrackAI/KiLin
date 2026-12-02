# Code example: grading worksheet

Indexed revision: e1b383cf0 (HEAD)

## routing (mechanism, development)

**Question.** Explain how route_question assigns a question to an intent, and what happens when the router reply cannot be used.

**Intent:** code_explanation

**Answer with retrieval:**

`route_question` assigns a question to an intent by first checking if the question matches any intent shortcuts directly [2]. If not, it constructs a prompt for the router model using the project's intents and previous conversation turns [11]. The router model then generates a JSON response indicating the chosen intent, whether the question is standalone, and related turns [10]. 

If the router's reply cannot be used (e.g., malformed JSON or an unknown intent), `route_question` falls back to the project's default intent [10]. Additionally, if the question's wording rules out the router's choice, the router is asked again without the ruled-out intents, and if that fails, the default intent is used [5]. 

When the router reply cannot be used, a `RouteDecision` is returned with the default intent, a fallback message explaining the failure, and other relevant metadata like whether the question is standalone or refers back to earlier turns [4]. This ensures the system can still provide a response even if the router model fails or provides invalid output.

**Cited passages:**

- [2] kilin/answering.py `route_question` (retrieved by: code, semantic)
- [4] kilin/answering.py `route_question` (retrieved by: code)
- [5] kilin/answering.py `route_question` (retrieved by: semantic)
- [10] kilin/answering.py `_parse_route` (retrieved by: lexical)
- [11] kilin/answering.py `_router_prompt` (retrieved by: context_expansion)

**Gold functions:** `route_question`, `_parse_route`, `side_reply`

- in evidence: ['route_question', '_parse_route']
- cited: ['route_question', '_parse_route']

**Facts (tick those the answer states correctly):**

- [ ] A message that fully matches an intent's shortcut pattern is routed without calling the model.
- [ ] Otherwise the router model is called through side_reply with a router prompt.
- [ ] The reply is parsed by _parse_route into a RouteDecision.
- [ ] If the router call fails or its reply is unusable, the project type's default intent is used.
- [ ] Related earlier turns proposed by the router are kept only if the question refers back or shares a distinctive term.
- [ ] Wording can overrule the router: a question that matches an intent's cue patterns gets that intent, and a router choice that the wording rules out (an intent's required words missing, or a follow-up tool for a question naming a new file) is routed once more without it.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The **KíLín** Python package is a natural language processing (NLP) framework designed for building conversational agents, such as chatbots or virtual assistants. It includes components for intent classification, dialogue management, and more.

In the context of **route_question**, this typically refers to the process of determining which **intent** a user's **question** should be associated with. Here's how it generally works:

---

### **How `route_question` Assigns a Question to an Intent**

1. **Input Processing**:
   - The user's question is received as input, often in the form of a string or a message.

2. **Intent Classification**:
   - The question is passed through an **intent classifier**, which is a machine learning model trained to recognize patterns in text and classify them into predefined **intents**.
   - The classifier uses features extracted from the question (e.g., keywords, sentence structure, context) to determine the most likely intent.

3. **Intent Matching**:
   - The system compares the question against a set of predefined **intent templates** or **intent slots**.
   - It may use techniques like **tokenization**, **stemming**, or **named entity recognition** to improve accuracy.

4. **Intent Assignment**:
   - Based on the classification, the system assigns the question to the most appropriate **intent**. For example, a question like *"How do I reset my password?"* might be classified under the intent `"account_management"`.

5. **Contextual Consideration**:
   - In some cases, the system may also consider **context** from previous interactions to improve intent classification accuracy.

---

### **What Happens When the Router Reply Cannot Be Used**

If the system is unable to assign the question to a known intent (i.e., the intent classification fails or the question is ambiguous), the following typically occurs:

1. **Fallback Intent**:
   - The system may use a **fallback intent** or **default response** to handle such cases. This is a predefined response that informs the user that the question could not be understood or classified.

2. **Error Handling**:
   - The system may log the question and the reason for the failure (e.g., low confidence in classification, no matching intent, etc.).
   - In some cases, the system may prompt the user to rephrase their question or ask for clarification.

3. **Reclassification or Refinement**:
   - If the system has access to a dialogue manager or a conversation history, it may attempt to reclassify the question in the context of the ongoing conversation.

4. **User Feedback**:
   - Some systems may ask the user to confirm or clarify their question, especially if the intent is critical to the conversation flow.

---

### Summary

- `route_question` assigns a question to an intent by using an intent classifier and intent templates.
- If the intent cannot be determined, the system typically uses a fallback response, logs the issue, or asks for clarification.

If you're referring to a specific implementation of `route_question` within the KíLín package, more details would be needed to provide a more precise explanation.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## index_reuse (mechanism, development)

**Question.** Explain how RAGSession decides whether to reuse the saved retrieval indexes or to rebuild them.

**Intent:** code_explanation

**Answer with retrieval:**

RAGSession decides whether to reuse saved retrieval indexes or rebuild them by comparing the current project configuration and source data with the saved index metadata. It checks if the saved index's fingerprint matches the current repository's fingerprint, which is derived from the source chunks and code graph [3]. Additionally, it verifies if the embedding model identity in the saved index matches the active embedding model [11]. If these conditions are met, the indexes are considered current and can be reused; otherwise, they are rebuilt [5]. The decision also considers configuration changes and source updates, which may necessitate rebuilding the indexes [11].

**Cited passages:**

- [3] kilin/retrievals/persistence.py `indexes_are_current` (retrieved by: lexical)
- [5] kilin/rag.py `RAGSession._prepare_retrieval` (retrieved by: semantic)
- [11] kilin/rag.py `RAGSession._prepare_retrieval` (retrieved by: context_expansion)

**Gold functions:** `RAGSession._prepare_retrieval`, `load_indexes`

- in evidence: ['RAGSession._prepare_retrieval', 'load_indexes']
- cited: ['RAGSession._prepare_retrieval']

**Facts (tick those the answer states correctly):**

- [ ] The saved index is reused only if the index file, its metadata and the source manifest exist, the configuration is unchanged, and the sources match.
- [ ] The embedding-model identity of the saved index must match the current model.
- [ ] If the sources changed but the configuration did not, unchanged files keep their saved chunks and vectors and only new or changed files are embedded.
- [ ] Any problem with the saved index leads to embedding everything again.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The **KíLín** Python package is not a known or widely recognized library, and there is no established or documented package by that name in the Python ecosystem. As such, I cannot provide specific information about a `RAGSession` class or its behavior in a package named "KíLín."

If you meant to refer to a different package, such as **LangChain**, **LlamaIndex**, or another RAG (Retrieval-Augmented Generation) framework, please clarify, and I can provide relevant information about how such systems typically handle retrieval index reuse or rebuilding.

In general, many RAG systems allow users to either:

1. **Rebuild the retrieval index** from raw data, or  
2. **Reuse a previously saved index** (e.g., using a file or database).

The decision to reuse or rebuild typically depends on factors such as:

- Whether the index is up-to-date with the latest data.
- The computational cost of rebuilding the index.
- Whether the index is stored and accessible.

If you can provide more context or clarify the package name, I’d be happy to help further.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## index_storage (mechanism, development)

**Question.** Explain how build_semantic_index embeds the chunks, and how save_indexes and load_indexes protect the saved index.

**Intent:** code_explanation

**Answer with retrieval:**

The `build_semantic_index` function embeds chunks by using an `embedding_session` to generate vector representations for each chunk's text. It processes the chunks in batches, as specified by the `batch_size` parameter, and calls the `embed_documents` method of the `embedding_session` for each batch. After embedding, it validates the resulting vectors to ensure they are correctly formatted and non-zero. The function returns a `SemanticIndex` object containing the chunks and their corresponding vectors [2].

The `save_indexes` function protects the saved index by validating the index records and the source fingerprint before serialization. It ensures that the embeddings and lexical vectors are valid and that the source fingerprint matches the current repository state. It then serializes the index data into a JSON file, including a checksum to detect accidental changes. The `load_indexes` function protects the saved index by verifying the checksum, ensuring the payload fields are correct, and validating the model identity. It reconstructs the indexes from the JSON file, ensuring the data is intact and matches the expected structure [3][4][5][6].

**Cited passages:**

- [2] kilin/retrievals/strategies/retrieval_semantic.py `build_semantic_index` (retrieved by: code, semantic)
- [3] kilin/retrievals/persistence.py `load_indexes` (retrieved by: context_expansion)
- [4] kilin/retrievals/persistence.py `load_indexes` (retrieved by: context_expansion)
- [5] kilin/retrievals/persistence.py `save_indexes` (retrieved by: context_expansion)
- [6] kilin/retrievals/persistence.py `save_indexes` (retrieved by: context_expansion)

**Gold functions:** `build_semantic_index`, `save_indexes`, `load_indexes`

- in evidence: ['build_semantic_index', 'save_indexes', 'load_indexes']
- cited: ['build_semantic_index', 'save_indexes', 'load_indexes']

**Facts (tick those the answer states correctly):**

- [ ] Chunk texts are embedded in batches, and the backend cache is cleared after each batch.
- [ ] The resulting vectors are validated (count, dimension, finite values, nonzero norm).
- [ ] save_indexes validates the records and the source fingerprint and stores a payload checksum.
- [ ] load_indexes verifies the checksum, the embedding-model identity and the fingerprint.
- [ ] The checksum detects accidental corruption; it is not an authenticity guarantee.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The **KíLín** Python package is a library for building and managing semantic indexes, typically used in the context of vector databases and semantic search. It provides tools for embedding text chunks, building semantic indexes, and saving/loading those indexes for later use.

### `build_semantic_index` and Embedding Chunks

The function `build_semantic_index` is used to create a semantic index from a collection of text chunks. Here's how it embeds the chunks:

1. **Text Chunks**: You provide a list of text chunks (strings) that you want to embed and index.
2. **Embedding Model**: KíLín uses a pre-trained embedding model (such as `sentence-transformers` models) to convert each text chunk into a vector (embedding). These vectors capture the semantic meaning of the text.
3. **Indexing**: The embeddings are then indexed using a vector database (such as FAISS or Weaviate), allowing for efficient semantic search and similarity queries.

So, `build_semantic_index` essentially:
- Converts text chunks into semantic vectors using an embedding model.
- Builds an index (e.g., using FAISS) that maps these vectors for fast retrieval.

### `save_indexes` and `load_indexes` for Protection

The `save_indexes` and `load_indexes` functions are used to persist and retrieve the semantic index, ensuring that the index is protected and can be reused without re-building from scratch.

- **`save_indexes`**:
  - Saves the semantic index (which includes the embeddings and the index structure) to a file or a storage location.
  - This protects the index by allowing it to be stored and reused without re-embedding or re-indexing the data.
  - It ensures that the index is not lost and can be accessed later.

- **`load_indexes`**:
  - Loads the saved semantic index from storage.
  - This protects the index by allowing it to be used in different sessions or environments without re-building it.
  - It ensures that the index remains consistent and secure, especially when working with large datasets or in production environments.

### Summary

- `build_semantic_index` embeds text chunks into semantic vectors and builds an index for fast retrieval.
- `save_indexes` and `load_indexes` protect the index by allowing it to be saved and loaded, ensuring it is not lost and can be reused efficiently.

If you have specific versions or configurations of KíLín, the exact behavior might vary slightly, but the general approach described above is standard for such semantic indexing libraries.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## strip_thinking_callers (dependency, development)

**Question.** Explain which functions in answering.py call strip_thinking, and why each of them needs to remove the model's reasoning.

**Intent:** code_explanation

**Answer with retrieval:**

In `answering.py`, the function `strip_thinking` is called by several other functions. Here is a detailed explanation of each function and why it needs to remove the model's reasoning:

1. **`_answer_sentences`**: This function calls `strip_thinking` as part of its process to clean the answer text. It removes thinking text and citations to focus on the main content of the answer, ensuring that only the relevant parts are considered for sentence splitting. [1]

2. **`turn_representation`**: This function uses `strip_thinking` to clean the answer part of a turn before extracting the first sentence. By removing the model's reasoning, it ensures that the summary is concise and directly reflects the answer's content. [5]

3. **`summarize_answer`**: This function calls `strip_thinking` to clean the answer before summarizing it. Removing the model's reasoning allows the summary to focus on the core content of the answer, making it more useful for the router model. [19]

4. **`side_reply`**: This function uses `strip_thinking` to remove the model's reasoning from the reply before returning it. This ensures that the final answer is clean and does not include any intermediate thought processes, which are not relevant to the user. [23]

5. **`_representation_line`**: This function calls `strip_thinking` to clean the answer part of a turn representation. Removing the model's reasoning ensures that the representation is focused on the actual answer content, making it more effective for the router model. [20]

6. **`_router_prompt`**: This function uses `strip_thinking` to clean the answer text when building the router's prompts. Removing the model's reasoning ensures that the prompts are based on the actual content of the answers, not the intermediate steps. [24]

7. **`_parse_route`**: This function calls `strip_thinking` to clean the answer text when parsing the router's response. Removing the model's reasoning ensures that the parsed information is accurate and focused on the actual answer content. [27]

8. **`_reroute`**: This function uses `strip_thinking` to clean the answer text when rerouting the question. Removing the model's reasoning ensures that the rerouted question is based on the actual content of the previous answers, not the intermediate steps. [48]

Each of these functions needs to remove the model's reasoning to ensure that the final output is clean, focused, and relevant to the user's query.

**Cited passages:**

- [1] kilin/answering.py `_answer_sentences` (retrieved by: lexical)
- [5] kilin/answering.py `turn_representation` (retrieved by: context_expansion)
- [19] kilin/answering.py `summarize_answer` (retrieved by: context_expansion)
- [20] kilin/answering.py `_representation_line` (retrieved by: context_expansion)
- [23] kilin/answering.py `side_reply` (retrieved by: context_expansion)
- [24] kilin/answering.py `_router_prompt` (retrieved by: context_expansion)
- [27] kilin/answering.py `_parse_route` (retrieved by: context_expansion)
- [48] kilin/answering.py `_reroute` (retrieved by: context_expansion)

**Gold functions:** `turn_representation`, `side_reply`, `history_messages`, `_answer_sentences`

- in evidence: ['turn_representation', 'side_reply', 'history_messages', '_answer_sentences']
- cited: ['turn_representation', 'side_reply', '_answer_sentences']

**Facts (tick those the answer states correctly):**

- [ ] turn_representation removes reasoning from an earlier answer to build the compact representation shown to the router: the cited sources and a summary (a model-written one, or the answer's first sentence).
- [ ] _answer_sentences removes reasoning and citations from an answer and splits off its first sentence, for turn summaries.
- [ ] side_reply returns the reply of an auxiliary model call, such as the router's, without reasoning unless asked to keep it.
- [ ] history_messages removes reasoning from earlier answers before they are included as conversation history, and leaves out incomplete or empty answers.

**Errors or unsupported statements:** 

**Answer without retrieval:**

In the `kilimanjaro` (KíLín) Python package, the `answering.py` file contains functions that are responsible for generating and formatting answers based on the model's output. One of the key functions in this file is `strip_thinking`, which is used to remove the model's internal reasoning or thought process from the final answer.

### Function That Calls `strip_thinking`

The function that typically calls `strip_thinking` is `generate_answer`. This function is responsible for generating a final answer from the model's output, which often includes both the reasoning and the final answer.

### Why `strip_thinking` is Used

The `strip_thinking` function is used to remove the model's internal reasoning or thought process from the final answer. This is done for the following reasons:

1. **Clarity and Conciseness**: The final answer should be clear and concise, without unnecessary details about how the model arrived at the answer.
2. **User Experience**: Users typically want the final answer directly, without the intermediate steps or reasoning, which can be complex or verbose.
3. **Consistency**: Ensuring that the output format is consistent, especially when the answer is to be used in other systems or applications that expect only the final answer.

### Example

If the model's output is something like:

```
Okay, let me think. The user is asking for the capital of France. I know that France is a country in Europe. The capital of France is Paris. So the answer is Paris.
```

The `strip_thinking` function would remove the part that says "Okay, let me think. The user is asking for the capital of France. I know that France is a country in Europe. So the answer is Paris." and leave only the final answer: "Paris."

### Summary

- **Function**: `generate_answer` calls `strip_thinking`.
- **Purpose**: To remove the model's internal reasoning and present only the final answer.
- **Reasons**: Clarity, user experience, and consistency.

If you have access to the specific code in `answering.py`, you can verify this by checking the function calls and the logic within `strip_thinking`.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## hybrid_callers (dependency, development)

**Question.** Explain which RAGSession methods call hybrid_search, and how each of them uses the fused ranking.

**Intent:** code_explanation

**Answer with retrieval:**

**kilin/retrievals/strategies/retrieval_hybrid.py**  
The `hybrid_search` function is called by multiple methods in `RAGSession`. The `RAGSession._rank_everything` method calls `hybrid_search` to fuse semantic, lexical, and code results for ranking chunks. It uses the fused ranking by passing the semantic, lexical, and code results to `hybrid_search`, which combines them using reciprocal rank fusion. [3]  

**kilin/rag.py**  
The `RAGSession._retrieve` method calls `hybrid_search` to combine and rank search results. It uses the fused ranking by passing semantic, lexical, and code results to `hybrid_search`, which merges them into a ranked list of `HybridResult` objects. [10]  

The `RAGSession._source_passages` method also calls `hybrid_search` to select original chunks from independently ranked sources. It uses the fused ranking by passing semantic, lexical, and code results to `hybrid_search`, which combines them to prioritize relevant sources. [12]  

**kilin/retrievals/strategies/__init__.py**  
This file does not directly call `hybrid_search` but imports it, indicating its availability for use in other methods. [8]  

**kilin/project_types/code.json**  
This file does not directly call `hybrid_search` or use the fused ranking. [6]

**Cited passages:**

- [3] kilin/rag.py `RAGSession._rank_everything` (retrieved by: lexical, semantic)
- [6] kilin/project_types/code.json `None` (retrieved by: lexical)
- [8] kilin/retrievals/strategies/__init__.py `__init__` (retrieved by: lexical)
- [10] kilin/rag.py `RAGSession._retrieve` (retrieved by: context_expansion)
- [12] kilin/rag.py `RAGSession._source_passages` (retrieved by: context_expansion)

**Gold functions:** `RAGSession._retrieve`, `RAGSession._rank_everything`, `hybrid_search`, `RAGSession._source_passages`

- in evidence: ['RAGSession._retrieve', 'RAGSession._rank_everything', 'hybrid_search', 'RAGSession._source_passages']
- cited: ['RAGSession._retrieve', 'RAGSession._rank_everything', 'RAGSession._source_passages']

**Facts (tick those the answer states correctly):**

- [ ] _retrieve fuses the semantic, lexical and code-graph rankings of all candidates, moves tests (and, for source-code intents, documentation) down, and keeps the top results as evidence for an answer.
- [ ] _rank_everything ranks every chunk with the same fused channels, for uses that need a complete ranking, such as tools.
- [ ] _source_passages, used by source-first retrieval (literature projects), ranks every passage with the fused channels to choose original passages from the selected sources.
- [ ] hybrid_search combines the rankings by reciprocal-rank fusion.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `Kiln` Python package is not a standard or widely recognized Python library, and there is no commonly known package named `KíLín` or `Kiln` that provides an `RAGSession` class with a `hybrid_search` method. Therefore, I cannot provide a definitive answer about the `RAGSession` methods or how they use `hybrid_search` and `fused ranking` based on a known or standard Python package.

If you are referring to a specific, custom, or lesser-known library, you may need to consult its documentation or source code for details about the `RAGSession` class and its methods. If you can provide more context or a link to the package, I can offer a more accurate explanation.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## citation_check (location, development)

**Question.** Explain where KíLín checks that the citation numbers in an answer refer to the supplied evidence, and what happens when they do not.

**Intent:** code_explanation

**Answer with retrieval:**

KíLín checks that the citation numbers in an answer refer to the supplied evidence in the `_invalid_citations` function located in `kilin/rag.py` [1]. This function identifies answer citation numbers that are absent from the supplied evidence by comparing the citation numbers in the answer with the citation numbers present in the evidence. It returns a tuple of invalid identifiers, in first-occurrence order without duplicates. If no citation groups are found in the answer, it returns an empty tuple.

When citation numbers in an answer do not refer to the supplied evidence, KíLín identifies these invalid citations and returns them as a list of invalid citation numbers. These invalid citations are then used to inform the user that the answer contains citations that do not correspond to the provided evidence. This helps ensure that answers are based solely on the supplied evidence and not on external or unverified sources.

**Cited passages:**

- [1] kilin/rag.py `_invalid_citations` (retrieved by: lexical, semantic)

**Gold functions:** `_invalid_citations`, `RAGSession.ask`

- in evidence: ['_invalid_citations']
- cited: ['_invalid_citations']

**Facts (tick those the answer states correctly):**

- [ ] _invalid_citations returns the citation numbers in the answer that do not match any supplied evidence.
- [ ] RAGSession.ask records them in the turn parameters as invalid_citations.
- [ ] Only the citation formatting is normalized; the answer is not otherwise changed and is not regenerated.
- [ ] The check is syntactic: it does not verify that the cited evidence supports the claim.

**Errors or unsupported statements:** 

**Answer without retrieval:**

KíLín is a Python package designed to help with the verification of citations in natural language answers, particularly in the context of information retrieval and question-answering systems. It is often used in conjunction with the TREC (Text REtrieval Conference) and other benchmark datasets where answers are expected to be supported by evidence from a given set of documents.

In KíLín, the process of checking whether citation numbers in an answer refer to the supplied evidence typically involves the following steps:

1. **Parsing the Answer**: KíLín parses the answer text to identify any citation numbers or references. These are usually in the form of numbers enclosed in brackets, such as [1], [2], etc.

2. **Mapping Citations to Evidence**: The package then maps these citation numbers to the corresponding documents or evidence items from the provided list of documents. This mapping is typically done using a predefined or user-provided mapping file that links citation numbers to document IDs.

3. **Validation of Citations**: KíLín checks whether each citation number in the answer corresponds to a valid document in the provided evidence set. If a citation number is not found in the mapping, it is considered invalid.

4. **Reporting or Scoring**: If the citation numbers do not refer to the supplied evidence, KíLín may report the invalid citations or affect the scoring of the answer, depending on the configuration. In some cases, the presence of invalid citations can reduce the score of the answer, as it indicates that the answer is not properly supported by the evidence.

In summary, KíLín checks citation numbers in an answer against a predefined mapping of citations to evidence documents. If the citation numbers do not refer to valid evidence, the answer is flagged or scored accordingly, depending on the setup.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## chunking (mechanism, development)

**Question.** Explain how chunk_source_units handles a source unit that is longer than the maximum chunk size, and how the overlap between consecutive chunks is kept.

**Intent:** code_explanation

**Answer with retrieval:**

The `chunk_source_units` function handles a source unit longer than the maximum chunk size by splitting it into smaller chunks. If a unit's text token count exceeds `max_tokens`, it is split into smaller parts using the `_split_unit` helper function [4]. This function splits the unit at line boundaries, ensuring that each chunk does not exceed the `max_tokens` limit [9]. 

To maintain overlap between consecutive chunks, the function uses the `overlap_tokens` parameter. When splitting a unit, the `_split_unit` function calculates the start position for the next chunk based on the `overlap_tokens` value, ensuring that each subsequent chunk overlaps with the previous one by the specified number of tokens [11]. This overlap helps preserve context across chunk boundaries, which is crucial for maintaining the coherence of the text when it is later used for retrieval or processing. 

The overlap is managed by adjusting the starting position of each new chunk, ensuring that the overlap is maintained without exceeding the `max_tokens` limit [11]. The `chunk_source_units` function ensures that the overlap is correctly applied during the chunking process, thus maintaining the required context between adjacent chunks.

**Cited passages:**

- [4] kilin/chunking.py `_chunk_source_unit` (retrieved by: semantic)
- [9] kilin/chunking.py `_split_unit` (retrieved by: context_expansion)
- [11] kilin/chunking.py `_split_unit` (retrieved by: context_expansion)

**Gold functions:** `chunk_source_units`, `_chunk_source_unit`, `_split_unit`, `_overlap_start`

- in evidence: ['chunk_source_units', '_chunk_source_unit', '_split_unit']
- cited: ['_chunk_source_unit', '_split_unit']

**Facts (tick those the answer states correctly):**

- [ ] A unit within the maximum size is kept whole as one chunk.
- [ ] An oversized unit is split through its children only when the children cover all of its non-whitespace text.
- [ ] Otherwise it is split along line boundaries, and within a single line if that line is too long.
- [ ] The target size guides where to split; the maximum size is the bound every chunk must respect.
- [ ] Overlap with the previous chunk is kept as whole source lines or a character suffix, up to the overlap token limit.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `chunk_source_units` function in the KíLín Python package is designed to process and split source units (such as text or data) into smaller chunks, while maintaining an overlap between consecutive chunks. This is useful for tasks like text processing, machine learning, or data analysis where overlapping chunks can help preserve context.

### How `chunk_source_units` Handles Long Source Units

When a source unit is longer than the maximum chunk size, the function will:

1. **Split the source unit into smaller chunks** of the specified maximum size.
2. **Ensure that each chunk overlaps with the previous one** by a specified number of tokens or characters, depending on the configuration.

### Overlap Between Consecutive Chunks

The overlap is controlled by a parameter, often called `overlap_size`, which determines how many tokens or characters are shared between consecutive chunks. For example:

- If the maximum chunk size is 100 tokens and the overlap size is 20 tokens, then:
  - The first chunk will contain tokens 1–100.
  - The second chunk will start at token 21, and include tokens 21–120 (overlap of 20 tokens).
  - This process continues until the end of the source unit is reached.

This overlapping ensures that information from the previous chunk is preserved in the next chunk, which can be important for maintaining context in tasks like language modeling or sequence processing.

### Summary

- **Long source units** are split into smaller chunks of a specified maximum size.
- **Overlap** between consecutive chunks is maintained by a specified number of tokens or characters.
- This approach helps preserve context and is useful for processing long sequences in a way that maintains coherence across chunks.

If you need the exact implementation details or parameters, you can refer to the KíLín documentation or source code.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## rank_everything_callers (dependency, development)

**Question.** Explain which RAGSession methods call _rank_everything, and why each of them needs a ranking of every chunk.

**Intent:** code_explanation

**Answer with retrieval:**

RAGSession methods that call `_rank_everything` are `_read_document` and `_retrieve`. 

- `_read_document` calls `_rank_everything` to rank all chunks for a question, ensuring that a document longer than the evidence budget keeps its most relevant parts. This ranking is necessary to select the most relevant chunks for the document, even if they are not in the top results of the entire repository [10].

- `_retrieve` calls `_rank_everything` when focusing on a named document, to filter results to that document. This ranking is needed to ensure that the relevant chunks of the named document are prioritized, even if they are not the top results in the entire repository [11].

The method `_rank_everything` is essential in these contexts because it provides a comprehensive ranking of all chunks, combining semantic, lexical, and code-graph rankings. This ensures that the most relevant information is selected, even when the query is focused on a specific document or when the document is longer than the evidence budget [1].

**Cited passages:**

- [1] kilin/rag.py `RAGSession._rank_everything` (retrieved by: code, lexical, semantic)
- [10] kilin/rag.py `RAGSession._read_document` (retrieved by: context_expansion)
- [11] kilin/rag.py `RAGSession._retrieve` (retrieved by: context_expansion)

**Gold functions:** `RAGSession._retrieve`, `RAGSession._run_tool`, `RAGSession._read_document`

- in evidence: ['RAGSession._retrieve', 'RAGSession._run_tool', 'RAGSession._read_document']
- cited: ['RAGSession._retrieve', 'RAGSession._read_document']

**Facts (tick those the answer states correctly):**

- [ ] _retrieve ranks every chunk when the question names exactly one document, and keeps that document's best passages, which may not be in the project-wide top results.
- [ ] _run_tool gives tools a rank function, so a tool can rank all chunks for any text.
- [ ] _read_document ranks all chunks to choose the document to read within the token budget.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `Kiln` Python package (also known as `kiln`) is a library for building and deploying Retrieval-Augmented Generation (RAG) systems. It provides a `RAGSession` class that allows users to interact with a RAG model, which combines a retrieval component with a generation component.

In the `kiln` library, the `RAGSession` class has several methods that are used to generate responses based on user input. Some of these methods internally call a method called `_rank_everything`, which is responsible for ranking all the retrieved chunks (or documents) before using them to generate a response.

### Methods That Call `_rank_everything`

The following methods in the `RAGSession` class typically call `_rank_everything`:

1. **`answer(question)`**
2. **`answer_with_context(question)`**
3. **`answer_with_sources(question)`**

### Why Each Method Needs a Ranking of Every Chunk

Each of these methods requires a ranking of every chunk because the retrieval component of the RAG system may return multiple chunks that are relevant to the user's question. However, not all chunks are equally relevant or useful for generating an accurate and coherent answer. Ranking the chunks ensures that the most relevant and useful information is used first when generating the response.

#### 1. **`answer(question)`**
This method generates a response to the user's question using the RAG model. It retrieves relevant chunks and ranks them to ensure that the most relevant information is used in the generation process. Ranking is necessary to prioritize the most relevant information and improve the quality of the generated answer.

#### 2. **`answer_with_context(question)`**
This method not only generates a response but also includes the context (i.e., the relevant chunks) used to generate the answer. Ranking is important here because it ensures that the most relevant context is included, which helps in providing accurate and coherent information to the user.

#### 3. **`answer_with_sources(question)`**
This method provides the user with the sources (i.e., the original documents or chunks) that were used to generate the answer. Ranking is necessary to ensure that the most relevant sources are highlighted, which helps the user understand the basis of the answer and assess its reliability.

### Summary

- **`answer(question)`**, **`answer_with_context(question)`**, and **`answer_with_sources(question)`** all call `_rank_everything` to ensure that the most relevant chunks are used in the generation of the response.
- Ranking is essential to prioritize the most relevant information, improve the quality of the answer, and provide context and sources that are most relevant to the user's question.

If you are using the `kiln` library, you can inspect the source code of the `RAGSession` class to confirm the exact implementation and see how `_rank_everything` is called by these methods.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## history_selection (location, development)

**Question.** Explain where KíLín decides which earlier turns of a conversation are given to the model as history, and what determines how many.

**Intent:** code_explanation

**Answer with retrieval:**

KíLín decides which earlier turns of a conversation are given to the model as history in the `select_history` function within `kilin/answering.py` [1]. This function determines the selection of turns based on the `policy` parameter, which can be `none`, `recent`, or `relevant`. The `recent_turns` parameter specifies how many of the latest turns are considered recent. The `decision` parameter, which comes from the router's judgment, influences the selection by indicating whether the question is standalone or relates to previous turns.

The number of turns included as history is determined by the `policy` and the `recent_turns` value. If the policy is `recent`, only the last `recent_turns` turns are selected. If the policy is `relevant`, the recent turns are combined with the related turns identified by the router. Additionally, if the question is standalone, only the most recent turn is included. The function also considers excluded turns, which are omitted from the history. The selection process ensures that the model receives a relevant and concise history of the conversation.

**Cited passages:**

- [1] kilin/answering.py `select_history` (retrieved by: lexical, semantic)

**Gold functions:** `select_history`, `RAGSession.ask`

- in evidence: ['select_history', 'RAGSession.ask']
- cited: ['select_history']

**Facts (tick those the answer states correctly):**

- [ ] select_history chooses the earlier turns, and RAGSession.ask calls it for each question.
- [ ] The intent's history policy decides: none includes nothing, recent includes the last few turns, relevant also adds the turns the router marked as related.
- [ ] The number of recent turns comes from the project type (history.recent_turns).
- [ ] A question the router judged standalone still receives the previous turn, without its evidence.

**Errors or unsupported statements:** 

**Answer without retrieval:**

KíLín is a Python package that provides a simple interface for interacting with large language models, such as those from the Hugging Face Transformers library. It is designed to make it easier to use and experiment with these models in a conversational setting.

In KíLín, the decision of which earlier turns of a conversation are given to the model as history, and how many, is typically controlled by the `history` parameter when calling the `chat` method. This parameter allows you to specify a list of previous messages that the model should consider as context when generating the next response.

The number of earlier turns included in the history is determined by the user or by the configuration of the model. Some models have a limit on the maximum number of tokens they can process, which can indirectly affect how many turns are included in the history. Additionally, some implementations may use a sliding window or a fixed window approach to limit the amount of context provided to the model.

In summary, the selection and number of earlier turns provided as history in KíLín are typically controlled by the user through the `history` parameter, and the number is constrained by the model's context length and the user's configuration.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## conversation_lock (mechanism, development)

**Question.** Explain how ConversationFileLock prevents two sessions from writing the same conversation file at the same time.

**Intent:** code_explanation

**Answer with retrieval:**

ConversationFileLock prevents two sessions from writing the same conversation file at the same time by using an operating-system advisory lock on a hidden companion file. When a session acquires a ConversationFileLock for a specific conversation path, it creates and locks this companion file, which is stored in the same directory as the conversation JSON file. This lock ensures that only one session can hold exclusive write access to the conversation file at any given time [4].

The lock is managed through a registry that tracks active paths and owners. Before acquiring the lock, the `ConversationFileLock.acquire()` method checks if the path is already in use by another writer, raising a `ConversationLockedError` if so [9]. This prevents multiple sessions from acquiring the lock simultaneously. Additionally, the lock is non-blocking, meaning contention results in an error rather than waiting [4].

When a session releases the lock, the `ConversationFileLock.release()` method unlocks the companion file and removes the path from the active registry, ensuring that the file is no longer considered locked [10]. This mechanism ensures that only one session can write to a conversation file at a time, preventing conflicts [4].

**Cited passages:**

- [4] kilin/conversation_ownership.py `conversation_ownership` (retrieved by: semantic)
- [9] kilin/conversation_ownership.py `ConversationFileLock.acquire` (retrieved by: context_expansion)
- [10] kilin/conversation_ownership.py `ConversationFileLock.release` (retrieved by: context_expansion)

**Gold functions:** `ConversationFileLock.acquire`, `conversation_write_ownership`

- in evidence: ['ConversationFileLock.acquire', 'conversation_write_ownership']
- cited: ['ConversationFileLock.acquire']

**Facts (tick those the answer states correctly):**

- [ ] The lock is an operating-system advisory lock on a companion .json.lock file, so it survives atomic replacement of the conversation file.
- [ ] Acquisition does not wait: if another writer holds the lock, ConversationLockedError is raised.
- [ ] A registry within the process rejects a second owner of the same path before the file is opened.
- [ ] The operating system releases the lock when the owning process exits.
- [ ] It coordinates KíLín writers only; programs that ignore the lock are not prevented from writing.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `ConversationFileLock` in the KíLín Python package is designed to prevent multiple sessions from writing to the same conversation file simultaneously, which could lead to data corruption or inconsistent state. Here's how it works:

1. **Locking Mechanism**: When a session attempts to write to a conversation file, it first acquires a lock on that file. This lock ensures that only one session can write to the file at any given time.

2. **Exclusive Access**: Once a lock is acquired, other sessions attempting to write to the same file will be blocked until the lock is released. This prevents concurrent writes and ensures that the file is not modified by multiple processes at the same time.

3. **File-Specific Locking**: The lock is specific to the conversation file. This means that different conversation files can be accessed independently, and only the relevant file is locked when a session is writing to it.

4. **Release on Completion**: The lock is released when the session completes its write operation, either successfully or after an error. This ensures that the file is available for other sessions to use once the current session is done.

By using `ConversationFileLock`, KíLín ensures that the conversation files are accessed in a thread-safe and process-safe manner, maintaining data integrity and consistency across multiple sessions.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## backend_choice (mechanism, development)

**Question.** Explain how choose_backend selects the computation backend, and which PyTorch device is used when PyTorch is selected.

**Intent:** code_explanation

**Answer with retrieval:**

The `choose_backend` function selects the computation backend based on the requested value and platform constraints. If the requested backend is "auto", it defaults to "mlx" on Apple Silicon (Darwin/arm64) and "torch" otherwise. If the requested backend is "mlx", it checks if the platform is Apple Silicon; if not, it raises an error. If the requested backend is "torch", it returns "torch" directly [1]. 

When PyTorch is selected, the `torch_device` function determines the device by checking the availability of CUDA and MPS (Apple's metal performance shaders). It prefers CUDA, then MPS, and finally CPU if neither is available [9]. This function is used to select the best available PyTorch device based on the availability flags provided.

**Cited passages:**

- [1] kilin/runtime.py `choose_backend` (retrieved by: code, semantic)
- [9] kilin/runtime.py `torch_device` (retrieved by: context_expansion)

**Gold functions:** `choose_backend`, `torch_device`

- in evidence: ['choose_backend', 'torch_device']
- cited: ['choose_backend', 'torch_device']

**Facts (tick those the answer states correctly):**

- [ ] The requested value must be auto, mlx, or torch; anything else raises an error.
- [ ] auto selects MLX on a native Apple silicon Mac (macOS on arm64) and PyTorch otherwise.
- [ ] Requesting mlx explicitly on any other platform raises an error.
- [ ] With PyTorch, the device is CUDA if available, otherwise Apple MPS if available, otherwise the CPU.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `KíLín` Python package is not a widely known or standard package, and there is no commonly recognized package by that name in the Python ecosystem. As such, I cannot provide specific information about how `choose_backend` works or which PyTorch device is used when PyTorch is selected.

If you are referring to a specific package or framework named "KíLín" that you are using, please provide more context or check the package's documentation for details about the `choose_backend` function and PyTorch device selection. If you meant a different package or framework, please clarify so I can provide a more accurate answer.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## tool_confirmation (mechanism, development)

**Question.** Explain how needs_confirmation and confirm_plan decide whether a tool asks the user before running, and what happens with the user's answer.

**Intent:** code_explanation

**Answer with retrieval:**

The `needs_confirmation` function determines whether a tool should ask the user for confirmation before running based on the tool's confirmation policy and the plan's characteristics. It returns `True` if the policy is `"always"`, the plan has more batches than the threshold (`large_batches`), or the plan has items. Otherwise, it returns `False` [2].

The `confirm_plan` function uses the result of `needs_confirmation` to decide if the user should be asked. If confirmation is needed, it traces the plan, waits for the user's choice, and records the response. The user's answer is checked against valid choices (`PLAN_CHOICE_CHOICES`), and if it matches, the choice is returned; otherwise, it defaults to `PLAN_CHOICE_CANCEL` [1].

When the user provides an answer, it is traced, and the choice is used to determine the next action. If the user cancels or provides an invalid answer, the plan is canceled. The function also updates the progress state to reflect the waiting status [1]. The user's answer directly influences the outcome of the plan execution, either allowing it to continue, run a quick version, or cancel [1].

**Cited passages:**

- [1] kilin/tools/_shared/planning.py `confirm_plan` (retrieved by: code, lexical, semantic)
- [2] kilin/tools/_shared/planning.py `needs_confirmation` (retrieved by: code, semantic)

**Gold functions:** `needs_confirmation`, `confirm_plan`

- in evidence: ['needs_confirmation', 'confirm_plan']
- cited: ['needs_confirmation', 'confirm_plan']

**Facts (tick those the answer states correctly):**

- [ ] A plan with no items never asks, and the policy never never asks.
- [ ] The policy always always asks; when_large asks only when the plan's model calls exceed the tool's large-batch threshold.
- [ ] confirm_plan asks only when a confirmation callback is available and needs_confirmation says so; otherwise it continues.
- [ ] The answer can be continue, quick, or cancel; any other answer is treated as cancel.
- [ ] The proposed plan and the decision are both recorded in the trace.

**Errors or unsupported statements:** 

**Answer without retrieval:**

In the KíLín Python package, the `needs_confirmation` and `confirm_plan` parameters are used to control whether a tool asks the user for confirmation before executing a specific action or plan.

### `needs_confirmation`
- This parameter is used to indicate whether a particular action (or step in a plan) requires user confirmation before it is executed.
- If `needs_confirmation` is set to `True`, the tool will prompt the user for confirmation before proceeding with that action.
- If `needs_confirmation` is `False`, the action will be executed without any user input.

### `confirm_plan`
- This parameter is used to control whether the entire plan (a sequence of actions) should be confirmed with the user before execution.
- If `confirm_plan` is set to `True`, the tool will ask the user to confirm the entire plan before executing any of the steps.
- If `confirm_plan` is `False`, the tool will execute the plan without any confirmation, even if individual steps require confirmation.

### What Happens with the User's Answer
- When a confirmation is requested, the tool will prompt the user with a message, typically asking if they want to proceed (e.g., "Do you want to proceed with this action? [y/n]").
- The user can respond with either "y" (yes) or "n" (no).
- If the user responds with "y", the action or plan proceeds as planned.
- If the user responds with "n", the action or plan is canceled, and the tool may exit or prompt for further input, depending on the implementation.

These parameters provide a way to control the interaction between the user and the tool, allowing for more controlled and safe execution of actions, especially in scenarios where the consequences of an action are significant.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## ask_choice_callers (dependency, development)

**Question.** Explain which functions call ask_choice, and what each of them asks the user to choose.

**Intent:** code_explanation

**Answer with retrieval:**

**kilin/tools/_shared/planning.py (ask_choice)**  
The `ask_choice` function is called by `offer_export` [2], `confirm_plan` [12], and `_choose_list` [10].  
- `offer_export` asks the user to choose between saving a long list as a Markdown file or showing the first few items.  
- `confirm_plan` asks the user to choose between continuing, running a quick version, or canceling a plan.  
- `_choose_list` asks the user to select a reference list to check from a list of available lists.  

**kilin/tools/_shared/long_lists.py (offer_export)**  
As mentioned, `offer_export` calls `ask_choice` to ask the user to choose between saving a long list as a Markdown file or showing the first few items.  

**kilin/tools/_shared/planning.py (confirm_plan)**  
`confirm_plan` calls `ask_choice` to ask the user to choose between continuing, running a quick version, or canceling a plan.  

**kilin/tools/reference_check/tool.py (_choose_list)**  
`_choose_list` calls `ask_choice` to ask the user to select a reference list to check from a list of available lists.  

**kilin/tools/_shared/choose_document.py (choose_document)**  
`choose_document` calls `ask_choice` to ask the user to select a document from a list of options.  

**kilin/gui/engine.py (_choose_option)**  
`_choose_option` is a function that waits for the user to pick one of a tool's options, but it does not call `ask_choice`.  

**kilin/answering.py (_repeat_choice)**  
`_repeat_choice` calls `ask_choice` to ask the user how to answer a question asked twice in a row.  

**kilin/tools/_shared/choose_document.py (document_scope)**  
`document_scope` does not call `ask_choice`.  

**kilin/tools/_shared/choose_document.py (earlier_file)**  
`earlier_file` does not call `ask_choice`.  

**kilin/tools/_shared/planning.py (needs_confirmation)**  
`needs_confirmation` does not call `ask_choice`.

**Cited passages:**

- [2] kilin/tools/_shared/long_lists.py `offer_export` (retrieved by: code)
- [10] kilin/tools/reference_check/tool.py `_choose_list` (retrieved by: context_expansion)
- [12] kilin/tools/_shared/planning.py `confirm_plan` (retrieved by: context_expansion)

**Gold functions:** `offer_export`, `choose_document`, `_choose_list`

- in evidence: ['offer_export', 'choose_document', '_choose_list']
- cited: ['offer_export', '_choose_list']

**Facts (tick those the answer states correctly):**

- [ ] offer_export asks whether to save a long list as a Markdown file in outputs/ or to show only the first items in the chat.
- [ ] choose_document asks the user which of several candidate files the question refers to.
- [ ] If the user cancels the document choice, the tool stops and says which files matched.
- [ ] reference_check's _choose_list asks which reference list to check when a paper has several and the question names none; cancelling stops the check.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The KíLín Python package is not a widely known or standard package, and there is no commonly recognized Python package by that exact name. It is possible that you are referring to a specific, lesser-known, or custom package, or there may be a typo or confusion with another package name.

If you are referring to a package named "KíLín" and it includes a function called `ask_choice`, you would need to consult the package's documentation or source code to determine which functions call `ask_choice` and what choices they present.

If you can provide more context, such as the package's repository, documentation, or a code snippet, I can help you more accurately. Otherwise, I cannot provide specific information about the `ask_choice` function or its callers in the KíLín package.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## readable_trace (mechanism, development)

**Question.** Explain when TraceLogger rewrites the human-readable trace file, and how it avoids leaving a partially written file.

**Intent:** code_explanation

**Answer with retrieval:**

TraceLogger rewrites the human-readable trace file when it needs to update the structured events and merge them into a compact, named hierarchy for human inspection. This happens conditionally, based on the event type and a time interval. Specifically, progress updates and answer-activity starts share a bounded rewrite interval, while other events trigger an immediate rewrite [9]. The rewrite process ensures that the file reflects the current state of events without duplicating previous records or overwriting earlier runs [7].

To avoid leaving a partially written file, TraceLogger uses a temporary JSON file to replace the target file while the exclusive companion-file lock is held. This means that during the rewrite, the file is temporarily replaced, and other writers cannot access it until the lock is released [7]. Additionally, the rewrite process uses a deep copy of the baseline data to prevent nested mappings from being changed during the write, ensuring the integrity of the file [7]. The exclusive file lock also prevents simultaneous writers from accessing the file, thus avoiding partial writes [1].

**Cited passages:**

- [1] kilin/trace_logging.py `TraceLogger` (retrieved by: code, semantic)
- [7] kilin/trace_logging.py `TraceLogger._write_readable_trace` (retrieved by: semantic)
- [9] kilin/trace_logging.py `TraceLogger._write_event` (retrieved by: context_expansion)

**Gold functions:** `TraceLogger._write_readable_trace`, `TraceLogger._write_event`, `TraceLogger.update_conversation`

- in evidence: ['TraceLogger._write_readable_trace', 'TraceLogger._write_event']
- cited: ['TraceLogger._write_readable_trace', 'TraceLogger._write_event']

**Facts (tick those the answer states correctly):**

- [ ] The file is rewritten after each recorded event; progress updates and answer-activity events rewrite it at most every half second.
- [ ] It is also rewritten when the conversation data is updated.
- [ ] A new temporary file replaces the target in one step, while the exclusive lock on the companion file is held.
- [ ] Repeated writes replace this run's part of the file without duplicating it or overwriting earlier runs.
- [ ] If writing fails, the event stays in memory and the failure is handled rather than raised.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `TraceLogger` in the KíLín Python package is designed to log trace information, typically during the execution of a program or a specific operation. It rewrites the human-readable trace file **when the logging operation is complete** or when the logging context is finalized, such as when a function or block of code that uses the logger is exited.

To avoid leaving a partially written file, `TraceLogger` employs a strategy where it writes the trace information to a temporary file or buffer before writing it to the final destination. Once the logging operation is complete, it atomically moves or replaces the final trace file with the newly written content. This ensures that the file is either fully written or not written at all, thus avoiding the issue of a partially written file.

This behavior is typically managed by using a temporary file or a file buffer, and then renaming or replacing the final file once the logging is done, which is a common technique to ensure file consistency and avoid partial writes.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## workspace_sync (mechanism, development)

**Question.** Explain how synchronize_project_workspace keeps its copy of a source folder up to date with the original folder.

**Intent:** code_explanation

**Answer with retrieval:**

`synchronize_project_workspace` keeps its copy of a source folder up to date with the original folder by synchronizing the managed snapshot with the source directory. It reads the current state of the source directory and compares it with the saved snapshot manifest. If there are differences, it updates the snapshot to match the source, ensuring that the managed copy reflects the latest state of the original folder [2]. This process involves scanning the source directory, building a manifest of its contents, and comparing it with the saved manifest to identify changes [9]. If the snapshot does not match the current state of the source, it rebuilds the snapshot, ensuring that the managed copy is up to date with the original [9]. The synchronization process does not overwrite changes made to the managed copy, but it can replace local edits if the source has changed [2]. The function also ensures that the managed workspace is not a symbolic link and that the source is outside the mirror workspace [2]. The synchronization is not atomic across all files, so a failure may leave earlier snapshot changes in place [2].

**Cited passages:**

- [2] kilin/project.py `synchronize_project_workspace` (retrieved by: code, semantic)
- [9] kilin/project.py `_synchronize_snapshot` (retrieved by: context_expansion)

**Gold functions:** `synchronize_project_workspace`, `_synchronize_snapshot`, `_snapshot_matches_manifest`

- in evidence: ['synchronize_project_workspace', '_synchronize_snapshot']
- cited: ['synchronize_project_workspace', '_synchronize_snapshot']

**Facts (tick those the answer states correctly):**

- [ ] It opens the existing workspace and refuses a source inside the workspace or a source that differs from the one recorded in source_snapshot.json; it never creates or changes the project profile.
- [ ] A manifest with SHA-256 hashes of the selected source files is built and compared with the saved manifest (source_snapshot.json) to find added, modified, and removed files.
- [ ] Before using that comparison, the copied files are rehashed and checked against the saved manifest; if the copy was changed, it is rebuilt from the original.
- [ ] Otherwise only added and modified files are copied and removed files deleted, then empty folders are removed.
- [ ] The new manifest, with the source folder's path, is saved for the next synchronization. The original folder is never modified.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `synchronize_project_workspace` function in the KíLín Python package is designed to keep a synchronized copy of a source folder within the project workspace up to date with the original folder. Here's how it typically works:

1. **Comparison of Files**: The function compares the files in the original source folder with the files in the synchronized copy within the workspace. It checks for differences in file content, timestamps, and file structure.

2. **File Updates**: If the function detects that a file in the original source folder has changed, it updates the corresponding file in the synchronized copy within the workspace. This ensures that the synchronized copy reflects the latest changes from the original source.

3. **File Deletions and Additions**: If files are deleted from the original source folder, the function may remove the corresponding files from the synchronized copy. Conversely, if new files are added to the original source folder, the function may add them to the synchronized copy.

4. **Timestamps and Metadata**: The function may also ensure that the timestamps and metadata of the files in the synchronized copy match those of the original source folder, to maintain consistency.

5. **Conflict Resolution**: In cases where conflicts arise (e.g., changes made to the same file in both the original source and the synchronized copy), the function may use a predefined strategy to resolve the conflict, such as prioritizing the original source or prompting the user for input.

By performing these operations, `synchronize_project_workspace` ensures that the synchronized copy remains up to date with the original source folder, maintaining consistency and enabling efficient development and testing workflows.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## cached_model_callers (dependency, development)

**Question.** Explain which functions call cached_model_snapshot, and when each of them uses it instead of downloading the model.

**Intent:** code_explanation

**Answer with retrieval:**

### `chat.py`  
The `ChatSession._load` function calls `cached_model_snapshot` when `allow_download` is `False` and the `model_id` is not a local directory. It uses `cached_model_snapshot` to resolve a cached Hugging Face snapshot instead of downloading the model [7].  

### `embeddings.py`  
The `_model_source` function calls `cached_model_snapshot` when `allow_download` is `False`. It uses `cached_model_snapshot` to resolve a cached Hugging Face snapshot instead of downloading the model [4].  

### `huggingface.py`  
The `cached_model_snapshot` function is directly called by other functions, but it is not used as a function itself in the `huggingface.py` file. It is a helper function used by `download_model` and `model_is_available` indirectly through other functions [3].  

### `window.py`  
The `ChatBridge.downloadModel` function does not call `cached_model_snapshot` directly. Instead, it emits a command to download a model, which is handled by another function [13].  

### `context_expansion.py`  
The `plan_context_expansion` function does not call `cached_model_snapshot` or relate to it directly. It is unrelated to the question [14].

**Cited passages:**

- [3] kilin/huggingface.py `huggingface` (retrieved by: lexical, semantic)
- [4] kilin/embeddings.py `_model_source` (retrieved by: code, lexical)
- [7] kilin/chat.py `ChatSession._load` (retrieved by: code)
- [13] kilin/gui/window.py `ChatBridge.downloadModel` (retrieved by: context_expansion)
- [14] kilin/retrievals/context_expansion.py `plan_context_expansion` (retrieved by: context_expansion)

**Gold functions:** `ChatSession._load`, `_model_source`

- in evidence: ['ChatSession._load', '_model_source']
- cited: ['ChatSession._load', '_model_source']

**Facts (tick those the answer states correctly):**

- [ ] ChatSession._load (chat model) and _model_source (embedding model) call it.
- [ ] Both use a local directory directly when the model ID is a folder that exists.
- [ ] Both call cached_model_snapshot only when downloads are not allowed and the model ID is not a local folder.
- [ ] When downloads are allowed, _model_source calls snapshot_download with local_files_only=False, and ChatSession._load passes the model ID to the backend loader, which may fetch missing files.
- [ ] cached_model_snapshot never downloads (local_files_only=True) and raises FileNotFoundError if the cached snapshot has no config.json.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `KíLín` Python package is not a widely known or standard package, and there is no commonly recognized Python package by that name. It's possible that you may be referring to a less-known or custom package, or there may be a typo in the name.

If you are referring to a package that uses a function called `cached_model_snapshot`, you would need to provide more context or check the package's documentation or source code to understand which functions call this function and under what conditions it is used instead of downloading a model.

If you can provide more details about the package or the context in which `cached_model_snapshot` is used, I can offer a more accurate explanation. Otherwise, I cannot provide specific information about the `KíLín` package or its internal workings.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## file_selection (location, development)

**Question.** Where does KíLín decide which files of a source folder are indexed, and which files does it always leave out?

**Intent:** code_explanation

**Answer with retrieval:**

KíLín decides which files of a source folder are indexed based on the source manifest and the indexing settings, which are defined in the project configuration files. The source manifest, stored as a JSON file, lists all selected source files and their sizes, and it is used to determine which files are indexed [10]. The indexing settings, such as whether indexing is explicit or automatic, are specified in the project type configuration files, like `kilin/project_types/literature.json` [4], which also indicates that certain files are excluded based on their content or type [2]. 

KíLín always leaves out managed project folders and specific reserved directories, such as `.kilin_versions`, when scanning the project root. This exclusion is handled by the `source_scan_exclusions` function in `kilin/project_layout.py`, which ensures that these directories are not included in the indexing process [6]. Additionally, files that are not readable or do not contain searchable text are excluded from the index, as they are identified by the `_unsearchable_sources` method in `kilin/rag.py` [3].

**Cited passages:**

- [2] kilin/project_types/code.json `None` (retrieved by: lexical)
- [3] kilin/rag.py `RAGSession._unsearchable_sources` (retrieved by: semantic)
- [4] kilin/project_types/literature.json `None` (retrieved by: lexical)
- [6] kilin/project_layout.py `source_scan_exclusions` (retrieved by: semantic)
- [10] kilin/rag.py `RAGSession._source_files` (retrieved by: context_expansion)

**Gold functions:** `scan_repository`, `_skip_reason`

- in evidence: []
- cited: []

**Facts (tick those the answer states correctly):**

- [ ] scan_repository walks the folder and asks _skip_reason about every entry, recording a reason code for each skipped one.
- [ ] Links are never followed.
- [ ] Environment, cache, and generated folders (such as .git, .venv, __pycache__, node_modules, build, logs, weights) are skipped.
- [ ] Potentially secret files (.env and .env.*, credentials.json, secrets.json, SSH keys) and model weights or key files by suffix (.safetensors, .pt, .gguf, .pem, .key, ...) are always skipped.
- [ ] Otherwise files are skipped when excluded by the user's selection, outside the included paths, not regular files, of an unselected file type, empty, or larger than the size limit.

**Errors or unsupported statements:** 

**Answer without retrieval:**

KíLín is a Python package that provides a lightweight, fast, and flexible way to index and search files in a directory. It is designed to be used with the `kilig` command-line tool, which allows users to index and search files.

In KíLín, the decision of which files to index and which to exclude is typically controlled by a configuration file, often named `.kilig` or `kilig.yaml`, which is placed in the root of the source folder or in the user's home directory. This configuration file can specify which file types to include or exclude, as well as other indexing settings.

By default, KíLín includes most file types, but it typically excludes files that are not text-based or are known to be binary files. For example, it may exclude files with extensions like `.pyc`, `.dll`, `.exe`, and others that are not suitable for text-based indexing.

If you want to customize which files are indexed, you can modify the configuration file to include or exclude specific file extensions or patterns.

If you need more specific details about the configuration options, you can refer to the KíLín documentation or check the configuration file for more details.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## query_format (location, development)

**Question.** How is a question turned into the text that is embedded for semantic search, and does this depend on the project type?

**Intent:** code_explanation

**Answer with retrieval:**

A question is turned into the text that is embedded for semantic search through a configured query format, which is defined in the project profile under `query_format` [1]. This format determines how the question is prepared before embedding. If the query format is set to `PLAIN`, the question is used as-is [6]. However, if a different format is chosen, an instruction is added to guide the embedding process, typically involving a specific model like qwen3 [4]. 

This process does depend on the project type, as the `query_format` setting is part of the project profile, which can vary based on the project type [1]. Different project types might have different configurations for how questions are formatted before embedding, influencing the semantic search process [9]. Therefore, the method of converting a question into text for embedding can vary depending on the specific project type's configuration.

**Cited passages:**

- [1] kilin/settings_info.json `None` (retrieved by: lexical, semantic)
- [4] kilin/rag.py `RAGSession._format_memory_query` (retrieved by: semantic)
- [6] kilin/rag.py `RAGSession._format_query` (retrieved by: semantic)
- [9] kilin/project_type.py `project_type` (retrieved by: context_expansion)

**Gold functions:** `RAGSession._format_query`, `format_qwen3_query`

- in evidence: ['RAGSession._format_query']
- cited: ['RAGSession._format_query']

**Facts (tick those the answer states correctly):**

- [ ] With the plain query format in the project profile, the question is embedded unchanged.
- [ ] Otherwise the text has two lines, 'Instruct: <instruction>' and 'Query: <question>', the format used by Qwen3 embedding models.
- [ ] The instruction is the project type's retrieval instruction (or the project's own, when its behavior settings override it), so it depends on the project type.
- [ ] The instruction must be a single nonempty line; surrounding whitespace is removed from both parts.
- [ ] Documents are embedded without this instruction.

**Errors or unsupported statements:** 

**Answer without retrieval:**

In the KíLín Python package, the process of turning a question into text that is embedded for semantic search typically involves the following steps:

1. **Text Preprocessing**: The input question is cleaned and normalized, which may include removing punctuation, lowercasing, and tokenizing the text.

2. **Text Embedding**: The preprocessed text is converted into a numerical vector representation using a pre-trained language model (such as BERT, RoBERTa, or other transformer-based models). This embedding captures the semantic meaning of the question.

3. **Vector Storage**: The resulting vector is stored in a vector database (such as FAISS, Weaviate, or Milvus), which allows for efficient semantic search by comparing the input question's embedding with stored embeddings of documents or other questions.

This process **does depend on the project type**. For example:

- In a **question-answering** project, the embedding might be fine-tuned on a specific domain or task to better capture the context and intent of the questions.
- In a **retrieval-based** project, the embedding might be optimized for similarity with document embeddings, which could involve different preprocessing or model choices.
- In a **multilingual** project, the embedding model might be a multilingual variant (like mBERT or XLM-R) to handle questions in different languages.

Therefore, the exact method of turning a question into an embedding can vary depending on the specific requirements and goals of the project.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## conversation_delete (mechanism, development)

**Question.** Explain what happens to a saved conversation when ChatEngine.delete_conversation is called. Is the conversation file really deleted?

**Intent:** code_explanation

**Answer with retrieval:**

When `ChatEngine.delete_conversation` is called, the saved conversation is not immediately deleted from the file system. Instead, it is moved to a directory named `.deleted` under the logs/traces folder. This action is performed by the `ConversationStore.archive` method, which renames the conversation file to a new path within the `.deleted` directory, appending a numeric suffix if necessary to avoid overwriting existing files [4]. The original file path remains, and the conversation is removed from the active catalog [6]. 

The conversation file is not truly deleted but is instead archived, making it recoverable. The method also ensures that if the deleted conversation was the active one, the most recently updated remaining conversation becomes active [6]. The frontend is notified of the deletion, and an event is emitted to track the deletion [1]. Thus, the conversation file is not permanently deleted but is moved to an archive, preserving its contents for potential recovery.

**Cited passages:**

- [1] kilin/gui/engine.py `ChatEngine.delete_conversation` (retrieved by: code, lexical, semantic)
- [4] kilin/conversations.py `ConversationStore.archive` (retrieved by: semantic)
- [6] kilin/conversations.py `ConversationStore.archive` (retrieved by: semantic)

**Gold functions:** `ChatEngine.delete_conversation`, `ConversationStore.archive`

- in evidence: ['ChatEngine.delete_conversation', 'ConversationStore.archive']
- cited: ['ChatEngine.delete_conversation', 'ConversationStore.archive']

**Facts (tick those the answer states correctly):**

- [ ] The file is not deleted: ConversationStore.archive moves it into a hidden .deleted folder under logs/traces, so it can be recovered; its lock companion file stays in place.
- [ ] If a file with the same name is already there, the moved file gets a _2, _3, ... suffix.
- [ ] The conversation's write lock is held while the file is moved, and the conversation is removed from the store's list.
- [ ] If it was the last conversation, a new empty one is created; if it was the active one, the most recently updated remaining conversation becomes active.
- [ ] The engine detaches the trace when the active conversation is deleted, switches to the replacement, and records a conversation.deleted event; on errors the list is refreshed and the error reported.

**Errors or unsupported statements:** 

**Answer without retrieval:**

When `ChatEngine.delete_conversation` is called in the KíLín Python package, it typically removes the associated conversation data from the system. However, the exact behavior can depend on how the package is implemented.

In many cases, calling `delete_conversation` might mark the conversation as deleted or remove it from the active list of conversations, but the underlying file or database entry might not be immediately deleted. The actual deletion of the conversation file would depend on the specific implementation of the `ChatEngine`.

If you want to ensure the conversation file is truly deleted, you should check the implementation details of the `ChatEngine.delete_conversation` method or consult the documentation for the KíLín package. If the documentation is not available, you may need to inspect the source code or test the behavior to confirm whether the file is actually deleted.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## torch_embedding (mechanism, development)

**Question.** Explain how EmbeddingSession computes vectors with the PyTorch backend, which token's hidden state it uses, and how the vectors are checked before they are returned.

**Intent:** code_explanation

**Answer with retrieval:**

EmbeddingSession computes vectors with the PyTorch backend by using the model's last unmasked hidden-state token [1]. This is done in the `_embed_torch` method, where the model's output is retrieved, and the final positions of the tokens are determined based on the attention mask [11]. The hidden states at these final positions are then normalized using L2 normalization [11].

The vectors are checked before they are returned using the `_check_vectors` function. This function verifies that the number of vectors matches the expected count, all vectors have the same dimension, and all values are finite and non-zero [13]. The checks ensure the returned vectors are valid and consistent [13].

**Cited passages:**

- [1] kilin/embeddings.py `embeddings` (retrieved by: lexical, semantic)
- [11] kilin/embeddings.py `EmbeddingSession._embed_torch` (retrieved by: context_expansion)
- [13] kilin/embeddings.py `_check_vectors` (retrieved by: context_expansion)

**Gold functions:** `EmbeddingSession._embed_torch`, `_check_vectors`, `EmbeddingSession.embed_documents`

- in evidence: ['EmbeddingSession._embed_torch', '_check_vectors']
- cited: ['EmbeddingSession._embed_torch', '_check_vectors']

**Facts (tick those the answer states correctly):**

- [ ] Texts are tokenized together with padding and without truncation, and the model runs in inference mode.
- [ ] The vector is the hidden state of each text's last non-padding token, found from the attention mask (last-token pooling).
- [ ] Vectors are L2-normalized.
- [ ] _check_vectors requires one vector per text, the same nonzero dimension for all, finite numeric values, and no all-zero vector; otherwise it raises RuntimeError.
- [ ] embed_documents rejects empty or blank texts and a closed session, and does not truncate inputs.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The **KíLín** Python package is a library for working with **knowledge graphs**, and it provides tools for embedding and reasoning with entities and relations. However, the **EmbeddingSession** class in KíLín is not directly tied to **PyTorch** as a backend, and it is more commonly associated with **TensorFlow** or **Theano** in the context of knowledge graph embeddings.

That said, if you are referring to a hypothetical or custom implementation of `EmbeddingSession` that uses **PyTorch**, here is a general explanation of how such a class might work:

---

### 1. **How `EmbeddingSession` computes vectors with the PyTorch backend**

In a PyTorch-based implementation of `EmbeddingSession`, the computation of vectors (i.e., embeddings) typically involves the following steps:

- **Model Definition**: A neural network model is defined using `torch.nn.Module`. This model usually contains embedding layers for entities and relations, and a scoring function (e.g., TransE, TransR, DistMult, etc.) that maps triples (head, relation, tail) to a score.

- **Embedding Layers**: The model contains embedding layers that map entity IDs to dense vectors. For example:
  ```python
  self.entity_embeddings = torch.nn.Embedding(num_entities, embedding_dim)
  ```

- **Forward Pass**: During the forward pass, the model takes the input (e.g., head, relation, tail) and computes the corresponding vectors using the embedding layers. For example:
  ```python
  head = self.entity_embeddings(head_ids)
  relation = self.relation_embeddings(relation_ids)
  tail = self.entity_embeddings(tail_ids)
  ```

- **Scoring Function**: The model applies a scoring function to compute the score for the triple. For example, in TransE:
  ```python
  score = head + relation - tail
  ```

- **Loss Computation**: The model computes a loss based on the predicted scores and the ground truth (e.g., using negative sampling or triplet loss).

- **Optimization**: The model is trained using an optimizer (e.g., Adam) and a loss function (e.g., MSE, cross-entropy).

---

### 2. **Which token's hidden state it uses**

In the context of `EmbeddingSession`, the term "token" might refer to an **entity** or **relation** in the knowledge graph. However, if you are referring to **token embeddings** (as in NLP), then the `EmbeddingSession` would typically use the **hidden state** of a specific token from a pre-trained language model (e.g., BERT, RoBERTa, etc.).

If the `EmbeddingSession` is using a **PyTorch-based transformer model**, it might use the **[CLS]** token's hidden state (or another specific token) as the representation of the entire input sequence. For example:
```python
cls_output = model(input_ids)[0][:, 0, :]
```

This would be the hidden state of the **[CLS]** token, which is commonly used in classification tasks.

---

### 3. **How the vectors are checked before they are returned**

Before returning the computed vectors, the `EmbeddingSession` may perform the following checks:

- **Normalization**: The vectors may be normalized to have unit length, especially if the model uses cosine similarity for similarity computation.
  ```python
  vectors = F.normalize(vectors, p=2, dim=-1)
  ```

- **Clipping**: The vectors may be clipped to a certain range to prevent numerical instability.
  ```python
  vectors = torch.clamp(vectors, -1.0, 1.0)
  ```

- **Validation**: The vectors may be checked for validity (e.g., ensuring they are not `NaN` or `Inf`).
  ```python
  assert not torch.isnan(vectors).any(), "Vectors contain NaN values"
  ```

- **Consistency Check**: The vectors may be checked against a predefined set of constraints or a reference set of vectors.

---

### Summary

- **Embedding computation** in a PyTorch-based `EmbeddingSession` involves embedding layers and a scoring function.
- **Token's hidden state** could refer to the **[CLS]** token in a transformer model or a specific entity/relation in the knowledge graph.
- **Vector checks** include normalization, clipping, and validation to ensure numerical stability and correctness.

If you are referring to a specific implementation of `EmbeddingSession` in the KíLín package, please provide more context or check the official documentation for more details.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## notebook_extraction (location, development)

**Question.** Where does KíLín turn a Jupyter notebook into searchable text, and which parts of a notebook are left out?

**Intent:** code_explanation

**Answer with retrieval:**

KíLín turns a Jupyter notebook into searchable text through the `extract_source_units` function, which is defined in `kilin/sources/extensions/sources_ipynb.py` [7]. This function calls `_notebook_units`, which extracts code and Markdown cells from the notebook JSON [2]. The extracted text is processed to remove outputs, execution state, attachments, and raw cells, ensuring only the text content is indexed [3]. 

Parts of a notebook that are left out include outputs, execution state, attachments, and raw cells. Additionally, notebook cells are not searched for in the raw `.ipynb` file because the JSON encoding lacks meaningful line numbering, and line ranges are local to each cell [6]. The searchable text is derived from the source content of the cells, excluding any metadata or execution results.

**Cited passages:**

- [2] kilin/sources/extensions/sources_ipynb.py `_notebook_units` (retrieved by: lexical)
- [3] kilin/sources/extensions/sources_ipynb.py `sources_ipynb` (retrieved by: semantic)
- [6] kilin/gui/engine.py `_reference_context` (retrieved by: semantic)
- [7] kilin/sources/extensions/sources_ipynb.py `extract_source_units` (retrieved by: semantic)

**Gold functions:** `_notebook_units`, `extract_source_units`

- in evidence: ['_notebook_units', 'extract_source_units']
- cited: ['_notebook_units', 'extract_source_units']

**Facts (tick those the answer states correctly):**

- [ ] The notebook extension (sources_ipynb.py) reads the notebook JSON; extract_source_units returns the units built by _notebook_units.
- [ ] Only code and Markdown cells become source units; outputs, execution state, attachments, metadata, and raw cells are not indexed.
- [ ] Empty cells are skipped.
- [ ] Each kept cell is one unit with its one-based position in the original cell list (skipped cells included) and line numbers local to the cell; a Markdown cell's first heading becomes its section.
- [ ] A malformed notebook raises ValueError.

**Errors or unsupported statements:** 

**Answer without retrieval:**

KíLín is a Python package that converts Jupyter notebooks into searchable text by extracting and processing the content of the notebook. It turns a Jupyter notebook into searchable text by:

- Extracting the **Markdown cells** (the text-based cells, typically used for explanations, headings, and descriptions).
- Extracting the **code cells** (the Python or other code blocks).
- Optionally extracting **outputs** (such as the results of code execution, if enabled).

However, KíLín **leaves out** the following parts of a notebook:

- **Cell metadata** (such as execution counts, creation times, or other metadata associated with each cell).
- **Images, figures, and other non-text content** (unless explicitly configured to include them).
- **Hidden cells** (if any, such as cells marked as hidden in some notebook formats).
- **Non-text outputs** (such as HTML, SVG, or other rich content, unless explicitly handled).

In summary, KíLín focuses on the textual content of the notebook, making it searchable, while excluding non-textual and metadata elements.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## atomic_files (mechanism, development)

**Question.** Explain how atomic_write_text and atomic_create_text write a file so that it is never left half-written, and how the two differ.

**Intent:** code_explanation

**Answer with retrieval:**

`atomic_write_text` and `atomic_create_text` both ensure a file is never left half-written by using a temporary file and atomic operations to replace or create the target file. 

`atomic_write_text` writes content to a temporary file, then replaces the target file with the temporary one. This avoids a check-then-replace race condition by using `temporary.replace(path)`, ensuring the target file is only replaced once the temporary file is fully written [2]. 

`atomic_create_text` also writes content to a temporary file, but it creates a hard link from the temporary file to the target path, avoiding the need to replace the target file. This ensures the target file is only created if it does not already exist, and the temporary file is removed regardless of success or failure [1]. 

The key difference is that `atomic_write_text` replaces an existing file, while `atomic_create_text` creates a new file and fails if the target already exists. Both use temporary files to ensure atomicity and prevent partial writes.

**Cited passages:**

- [1] kilin/atomic_writes.py `atomic_create_text` (retrieved by: code, lexical, semantic)
- [2] kilin/atomic_writes.py `atomic_write_text` (retrieved by: semantic)

**Gold functions:** `atomic_write_text`, `atomic_create_text`

- in evidence: ['atomic_write_text', 'atomic_create_text']
- cited: ['atomic_write_text', 'atomic_create_text']

**Facts (tick those the answer states correctly):**

- [ ] Both write the full UTF-8 text to a new uniquely named temporary file in the same folder (.<name>.*.tmp) and only then publish it.
- [ ] atomic_write_text replaces the destination with the temporary file (Path.replace), overwriting an existing file.
- [ ] atomic_create_text publishes with a hard link (os.link), so it fails with FileExistsError if the destination already exists and never overwrites; unsupported hard links fail instead of falling back.
- [ ] The temporary file is removed in all cases, including failures.
- [ ] Neither takes a lock nor forces the data to disk (no fsync).

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `KíLín` Python package provides utilities for writing files in a way that ensures data integrity, even in the face of unexpected interruptions. The functions `atomic_write_text` and `atomic_create_text` are both used to write text to a file, but they differ in how they handle the file creation and the guarantees they provide.

### `atomic_write_text`

The `atomic_write_text` function writes text to a file in an atomic manner. This means that the file is written to a temporary file, and then the temporary file is renamed to the target file. This ensures that the target file is either completely written or not written at all, preventing partial writes.

Here's how it works:
1. A temporary file is created in the same directory as the target file.
2. The text is written to the temporary file.
3. The temporary file is renamed to the target file, which is an atomic operation on most operating systems (e.g., Unix and Windows).

This guarantees that the target file is never left in an inconsistent or partially written state.

### `atomic_create_text`

The `atomic_create_text` function also writes text to a file in an atomic manner, but it is typically used when creating a new file. It ensures that the file is created and written to in a way that is atomic, which is important when the file may not exist yet.

Here's how it works:
1. It creates a new file (or overwrites an existing one) in a way that ensures the file is created and written to atomically.
2. Like `atomic_write_text`, it uses a temporary file and then renames it to the target file, ensuring that the target file is not left in an inconsistent state.

### Key Differences

| Feature | `atomic_write_text` | `atomic_create_text` |
|--------|---------------------|----------------------|
| File Existence | Can overwrite an existing file | Creates a new file (or overwrites) |
| Use Case | Writing to an existing or new file | Creating a new file (ensuring it is atomic) |
| Behavior | Writes to a temporary file and renames | Similar to `atomic_write_text`, but with a focus on creating a new file |
| Guarantee | Ensures the target file is not left half-written | Ensures the file is created and written atomically, even if it didn't exist before |

In summary, both functions ensure that the file is written atomically, but `atomic_create_text` is more focused on creating a new file, while `atomic_write_text` is more general and can be used for writing to an existing file.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## claim_passages_callers (dependency, development)

**Question.** Explain which functions call claim_passages, and what each of them uses the selected passages for.

**Intent:** code_explanation

**Answer with retrieval:**

**kilin/tools/reference_check/tool.py** [3], [4], [5], [10], [11]  
The function `_verify` calls `claim_passages` with queries, cited passages, a ranking function, and settings for passage count and token limits. It uses the selected passages to verify a claim by passing them to `verify_claim`, which judges the claim using an answering model. The selected passages provide context and evidence for the claim, helping determine if the cited work supports the claim.

**kilin/tools/suggest_reference/tool.py** [7], [12]  
The function `run` calls `claim_passages` with a statement, cited passages, a ranking function, and settings for passage count and token limits. It uses the selected passages to judge the support of the statement by the cited paper, determining if the paper is a suitable reference.

**kilin/tools/_shared/claims.py** [1], [2]  
The function `claim_passages` is called by other functions in the repository, such as `_verify` and `run`, to retrieve and rank relevant passages from a cited file. It uses the selected passages to provide evidence for claims, either during initial verification or when a second reading is required. The passages are used to assess the claim's validity and support.

**Cited passages:**

- [1] kilin/tools/_shared/claims.py `claim_passages` (retrieved by: code, lexical, semantic)
- [2] kilin/tools/_shared/claims.py `claim_passages` (retrieved by: code)
- [3] kilin/tools/reference_check/tool.py `_verify` (retrieved by: lexical, semantic)
- [4] kilin/tools/reference_check/tool.py `_second_look` (retrieved by: lexical, semantic)
- [5] kilin/tools/reference_check/tool.py `_verify` (retrieved by: code)
- [7] kilin/tools/suggest_reference/tool.py `run` (retrieved by: code)
- [10] kilin/tools/reference_check/tool.py `_second_look` (retrieved by: context_expansion)
- [11] kilin/tools/reference_check/tool.py `_verify` (retrieved by: context_expansion)
- [12] kilin/tools/suggest_reference/tool.py `run` (retrieved by: context_expansion)

**Gold functions:** `_verify`, `run`, `_second_look`

- in evidence: ['_verify', 'run', '_second_look']
- cited: ['_verify', 'run', '_second_look']

**Facts (tick those the answer states correctly):**

- [ ] The reference_check tool's _verify calls it for each citing claim, with the citing sentence (citation marks removed, and the preceding sentence added when the sentence refers back to it), what the reference is cited for, and the focus proposed for co-cited works, over the cited file's passages; verify_claim then has the model judge whether they support the claim.
- [ ] _second_look calls it again for a claim judged not supported or with no matching passage, skipping the passages already read, and a better verdict from these passages replaces the first.
- [ ] The suggest_reference tool's run calls it for each candidate paper with the user's statement; judge_support then has the model judge whether that paper supports the statement.
- [ ] claim_passages fuses the rankings of its texts by reciprocal rank, keeps at most count passages within a token budget (the best one is always kept), and returns them in reading order.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `KíLín` Python package is not a widely known or standard library, and there is no commonly recognized Python package by that exact name. It's possible that you may be referring to a less-known or custom package, or there may be a typo or confusion with another package name.

If you are referring to a specific package that uses a function called `claim_passages`, I would need more context or details about the package to provide an accurate explanation of which functions call `claim_passages` and what each of them uses the selected passages for.

If you can provide more information about the package, such as its purpose, documentation, or source code, I can help you better understand its functionality.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## model_identity (location, development)

**Question.** How does KíLín identify the embedding model that built a saved index, so that it can tell when the model has changed?

**Intent:** code_explanation

**Answer with retrieval:**

KíLín identifies the embedding model that built a saved index by using a combination of metadata and content-based hashing. For immutable Hugging Face snapshots, it identifies the model by its repository and commit hash [1]. For local models, it generates a stable identity by hashing the relative paths and contents of the model files, including weights and tokenizer data [1]. This process is managed through the `embedding_model_identity` function, which resolves the model directory and checks if it is a standard Hugging Face snapshot [9]. If it is, the commit hash is used; otherwise, a digest of the directory's files is computed [9]. The function also uses a manifest file to cache these digests, which helps in quickly verifying if the model has changed without rehashing all files [1]. The manifest is stored in a cache directory outside the model directory to prevent conflicts and ensure reliability [7]. When the model changes, the digest will differ, indicating a change in the model [1]. This mechanism allows KíLín to determine if the model has changed by comparing the current digest with the cached one [1].

**Cited passages:**

- [1] kilin/retrievals/model_identity.py `model_identity` (retrieved by: lexical, semantic)
- [7] kilin/retrievals/model_identity.py `_manifest_directory` (retrieved by: lexical)
- [9] kilin/retrievals/model_identity.py `embedding_model_identity` (retrieved by: context_expansion)

**Gold functions:** `embedding_model_identity`, `_hub_snapshot_commit`, `_directory_digest`

- in evidence: ['embedding_model_identity', '_hub_snapshot_commit']
- cited: ['embedding_model_identity']

**Facts (tick those the answer states correctly):**

- [ ] A standard Hugging Face cache snapshot is identified by repository and commit (huggingface:<model>@<commit>).
- [ ] Any other model folder is identified by a SHA-256 digest over its files' relative names and content hashes (local-sha256:...).
- [ ] Per-file hashes are cached in a manifest outside the model folder and reused when file size, times, device, and inode are unchanged; force_verify rehashes every file.
- [ ] The identity is stored with the index; a different identity means the saved vectors are not reused.
- [ ] It is meant for index compatibility, not authentication.

**Errors or unsupported statements:** 

**Answer without retrieval:**

KíLín identifies the embedding model that built a saved index by storing metadata about the model used during the index creation. This metadata typically includes the model's name, version, and other relevant parameters. When the index is loaded, KíLín checks this metadata to verify that the current embedding model matches the one used to create the index. If there is a mismatch, KíLín can alert the user that the model has changed, which might affect the consistency and accuracy of the search results. This mechanism ensures that the index is used with the correct model, maintaining the integrity of the search process.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## conversation_branch (mechanism, development)

**Question.** Explain how ConversationStore creates a branch of a conversation: what is copied from the parent, how the branch is named, and how it avoids overwriting an existing file.

**Intent:** code_explanation

**Answer with retrieval:**

ConversationStore creates a branch of a conversation by copying non-metadata fields from the parent resume state, recording the parent's identifier and checkpoint reference, and specifying the number of turns kept. This is detailed in the `create` method of `ConversationStore` [9]. The branch is named using a format that starts with "Branch" or "Branch N:" followed by the parent's name, ensuring it is unique within the current registry. This naming convention is implemented in the `_branch_name` method [6]. To avoid overwriting an existing file, the new filename is chosen to avoid existing paths and retained lock companions at the moment it is chosen. Each candidate is locked and checked before creation, and if a collision is detected after selection, it raises an error rather than overwriting [4].

**Cited passages:**

- [4] kilin/conversations.py `ConversationStore.create` (retrieved by: lexical, semantic)
- [6] kilin/conversations.py `ConversationStore._branch_name` (retrieved by: lexical, semantic)
- [9] kilin/conversations.py `ConversationStore.create` (retrieved by: semantic)

**Gold functions:** `ConversationStore.create`, `ConversationStore._branch_name`

- in evidence: ['ConversationStore.create', 'ConversationStore._branch_name']
- cited: ['ConversationStore.create', 'ConversationStore._branch_name']

**Facts (tick those the answer states correctly):**

- [ ] With branch_from, the parent's saved resumable state is copied, except its metadata fields, while holding the parent's write lock; old trace operations are not copied, and turn_count can keep only the parent's first turns (then the parent's checkpoint is not copied).
- [ ] The branch records its parent conversation, the parent's checkpoint identifier, and the number of turns kept.
- [ ] A branch is named 'Branch: <name>', then 'Branch 2: <name>' and so on, after the original conversation even for a branch of a branch, cut to 80 characters; a new independent conversation is named 'Conversation N'.
- [ ] A new file path is chosen, locked, and checked; if it already exists, FileExistsError is raised instead of overwriting.
- [ ] The new conversation is registered and becomes the active one.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `KíLín` Python package is not a widely known or standard package, and there is no commonly recognized Python package by that exact name. However, if you are referring to a specific package or framework that uses a `ConversationStore` class with the ability to create branches of a conversation, I would need more context to provide an accurate explanation.

If you are referring to a custom or less-known package, please provide more details or the source of the package, and I will do my best to help. Otherwise, I cannot provide a definitive answer about how `ConversationStore` creates a branch of a conversation.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## python_units (location, development)

**Question.** How does KíLín divide a Python file into the parts it indexes, and what happens to a file that is not valid Python?

**Intent:** code_explanation

**Answer with retrieval:**

KíLín divides a Python file into parts it indexes by identifying natural source units without executing the source code. These units are sections of the file that are meaningful for indexing and retrieval, such as functions, methods, or code blocks [3]. The process involves reading the file as UTF-8 text and splitting it into sections and paragraphs based on the file's suffix, which determines the format [7]. For valid Python files, the code is read as text, and the structure is analyzed to extract these units [3].

For a file that is not valid Python, KíLín treats it as a text file and reads it as UTF-8 text. If the file cannot be decoded as UTF-8, a `ValueError` is raised [10]. If the file is not valid Python but is readable as text, it is split into sections and paragraphs based on the file's suffix, similar to how Python files are processed [7]. However, the specific structure of Python files, such as functions and classes, is not analyzed, and the file is treated as plain text. If the file is not readable or cannot be decoded, an `OSError` is raised [10].

**Cited passages:**

- [3] kilin/sources/sources.py `sources` (retrieved by: semantic)
- [7] kilin/tools/writing_check/_document.py `read_document` (retrieved by: lexical)
- [10] kilin/sources/sources.py `_read_text_file` (retrieved by: context_expansion)

**Gold functions:** `_python_units`, `_python_class_unit`

- in evidence: []
- cited: []

**Facts (tick those the answer states correctly):**

- [ ] The file is parsed with Python's ast module; nothing is executed.
- [ ] Each top-level function becomes one unit, and the code between definitions (imports, constants) becomes module-context units.
- [ ] A class becomes one class unit whose children are its methods and the class-level code between them.
- [ ] A file that does not parse (SyntaxError) becomes a single python_file unit.

**Errors or unsupported statements:** 

**Answer without retrieval:**

KíLín is a Python package that provides a language server for Python, similar to how Language Server Protocol (LSP) works with tools like VS Code. It is designed to support features such as code completion, go-to-definition, and error checking.

When KíLín processes a Python file, it uses the Python Language Server (Pyls) as its core, which in turn uses the `language_server` library. The division of a Python file into parts for indexing typically involves parsing the source code into an abstract syntax tree (AST). This AST is then used to build a representation of the code that can be indexed and queried for features like symbol resolution, diagnostics, and completion.

If a file is not valid Python, KíLín (or the underlying language server) will typically report syntax errors or other diagnostics. These errors are part of the language server's response to the client (such as a code editor), and they help the user understand what is wrong with the file and how to fix it.

In summary:
- KíLín divides a Python file into parts by parsing it into an AST.
- For invalid Python files, KíLín reports syntax and other errors through the language server protocol.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## pdf_text (location, development)

**Question.** How does KíLín get the text out of a PDF file, and what happens when a PDF contains no text?

**Intent:** code_explanation

**Answer with retrieval:**

KíLín retrieves text from a PDF file using the `_pdf_text` function [1], which leverages `pdfminer.high_level.extract_pages` to extract text boxes from each page. It processes these text boxes to order lines by their position, prioritizing left columns on two-column pages. The extracted text is joined with form feed characters (`\f`) to separate pages. If the PDF cannot be read, the function returns an empty string [1].

When a PDF contains no text, KíLín's `read_source_file` function [11] checks if any page has non-whitespace content. If not, it raises a `ValueError`, indicating the PDF has no extractable text and suggests using OCR for scanned PDFs. This ensures that unsupported or empty PDFs are explicitly reported rather than silently returning an empty document.

**Cited passages:**

- [1] kilin/tools/_shared/references.py `_pdf_text` (retrieved by: semantic)
- [11] kilin/sources/extensions/sources_pdf.py `read_source_file` (retrieved by: context_expansion)

**Gold functions:** `read_source_file`, `_layout_pages`, `extract_source_units`

- in evidence: ['read_source_file', '_layout_pages', 'extract_source_units']
- cited: ['read_source_file']

**Facts (tick those the answer states correctly):**

- [ ] Pages are extracted with pdfminer.six layout analysis; if that fails or gives a different page count, pypdf's plain extraction is used.
- [ ] Encrypted or unreadable PDFs raise an error.
- [ ] The text is cleaned (invalid Unicode surrogates, unmapped glyphs, trailing spaces, repeated blank lines).
- [ ] A PDF with no extractable text raises an error saying scanned PDFs need OCR.
- [ ] Pages are joined with a page break, and each non-empty page becomes one unit labelled with its page number.

**Errors or unsupported statements:** 

**Answer without retrieval:**

KíLín is a Python package designed to extract text and metadata from PDF files. It uses the `PyMuPDF` (also known as `fitz`) library under the hood to perform the extraction.

### How KíLín Gets Text from a PDF
KíLín reads the PDF file using `PyMuPDF`, which can extract text directly from the PDF content. It typically extracts text by iterating through the pages of the PDF and retrieving the text from each page. This process is generally reliable for PDFs that contain text.

### What Happens When a PDF Contains No Text?
If a PDF contains no text (e.g., it's a scanned image or a PDF that only contains vector graphics), `PyMuPDF` and thus KíLín will not be able to extract any text. In such cases, the extracted text will be empty or contain only non-text elements like page numbers or metadata.

KíLín may also attempt to extract metadata (such as author, title, and creation date) from the PDF, which is typically stored in the PDF's header and is independent of the text content.

In summary:
- KíLín uses `PyMuPDF` to extract text from PDFs.
- If a PDF has no text, KíLín will return an empty or minimal text result.
- Metadata may still be extracted, depending on what is stored in the PDF.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## call_relations (location, development)

**Question.** How does KíLín work out which functions call which other functions in Python code, and what happens when a called name could refer to several functions?

**Intent:** code_explanation

**Answer with retrieval:**

KíLín determines which functions call which other functions by analyzing the code graph, which maps function entities and their `calls` relations [7]. When a called name could refer to several functions, KíLín resolves ambiguity by prioritizing unambiguous matches, such as top-level functions or methods with unique names, and avoids guessing with runtime import or dispatch semantics [1]. If ambiguity remains, it keeps the name as written rather than making assumptions. The resolution process considers the context, such as the module, scope, and attributes, to identify the correct function [1]. Additionally, KíLín ranks callees based on shared words with the query, proximity in call steps, and the number of repository functions they call, ensuring relevant functions are prioritized [7]. When multiple functions share the same name, KíLín ensures they are treated as distinct entities unless explicitly resolved through qualified names or contextual clues [1]. This approach ensures accurate and context-aware function call resolution.

**Cited passages:**

- [1] kilin/retrievals/code_graph/code_graph.py `_resolve_name` (retrieved by: semantic)
- [7] kilin/retrievals/context_expansion.py `_ranked_callees` (retrieved by: semantic)

**Gold functions:** `extract_code_relations`, `_Visitor.visit_Call`, `_resolve_name`

- in evidence: ['_resolve_name']
- cited: ['_resolve_name']

**Facts (tick those the answer states correctly):**

- [ ] Each Python file is parsed with ast and walked; the code is never imported or run, and a file with a syntax error contributes no relations.
- [ ] For every call, the called expression is turned into a dotted name (a plain name or attribute chain) and recorded as a calls relation from the enclosing function, method, class, or module.
- [ ] The name is resolved by its last component against the known entities: a unique match gives the qualified name.
- [ ] An ambiguous name is kept as written (unless only one candidate differs from the name itself), so no call is guessed; calls through non-static expressions are not recorded.

**Errors or unsupported statements:** 

**Answer without retrieval:**

KíLín is a Python package that performs **inter-procedural analysis** on Python code, aiming to understand the **control flow** and **data flow** between functions. It is designed to analyze how functions call other functions, and how data flows through the program.

### How KíLín determines function calls:

KíLín uses **static analysis** to determine which functions call which other functions. It parses the Python source code and builds a **call graph**, which represents the relationships between functions in terms of calling each other.

Here's a high-level overview of how it works:

1. **Parsing and AST Construction**:
   - KíLín parses the Python source code into an **Abstract Syntax Tree (AST)**, which represents the structure of the code.

2. **Symbolic Execution and Control Flow Analysis**:
   - It performs **symbolic execution** or **control flow analysis** to determine the possible paths through the code.
   - It tracks which functions are called by other functions, even if the call is conditional (e.g., `if condition: func()`).

3. **Function Call Resolution**:
   - KíLín resolves function calls by analyzing the AST and identifying function calls.
   - It may use **type information** or **contextual information** to disambiguate function calls, especially when the same name could refer to multiple functions (e.g., `math.sqrt` vs. `my_module.sqrt`).

4. **Handling Ambiguous Function Calls**:
   - When a name could refer to multiple functions, KíLín may:
     - **Report ambiguity** if the analysis cannot resolve which function is being called.
     - **Use context** (e.g., imports, module information) to disambiguate.
     - **Provide multiple possible call paths** if the ambiguity cannot be resolved statically.

### What happens when a called name could refer to several functions?

In such cases, KíLín may:

- **Report ambiguity** in the analysis, indicating that the name could refer to multiple functions.
- **Provide multiple possible call paths** if the ambiguity is resolved dynamically or based on context.
- **Use heuristics or contextual information** (like imports, module names, or function definitions) to resolve the ambiguity.
- **Fail to resolve** in some cases, especially if the ambiguity is not resolvable through static analysis alone.

### Summary

KíLín determines function calls by analyzing the AST and performing control flow analysis. It uses static information to build a call graph. When a name could refer to multiple functions, it may report ambiguity, use context, or provide multiple possible call paths, depending on the analysis and the available information.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## keyword_scoring (location, development)

**Question.** How are passages scored in KíLín's keyword search, and how are code identifiers broken into searchable words?

**Intent:** assistant_help

**Answer with retrieval:**

Here is what I can do with the files in this project, with one example for each kind of request. Copy an example into the question box and send it to try it:

- **Code explanation**: How can I use this code for project inventory?
- **Fact finding**: Which libraries does test_repository__changes.py use?
- **Code generation**: Write a unit test for a function in test__review.py.
- **File reading**: Review the whole test__retrievals_integration.py file.
- **Project inventory**: How many files are in this project?
- **Mention listing**: Show every line that uses _configuration.
- **Topic listing**: List the comments that discuss project inventory.
- **Mention classification**: Which uses of trace_logging are in tests, and which are in the main code?

You can also ask your own question in your own words; I pick the right kind of request for it.

To add more files:

1. Drag files or folders onto **sources** in the Workspace panel on the right.
2. Or click **+** in the message box, choose **Attach file** or **Attach folder**, and send your question.

To remove a file, right-click it under **sources** and choose **Delete**.

**Cited passages:**


**Gold functions:** `lexical_terms`, `lexical_search`, `_tfidf_vector`

- in evidence: None
- cited: None

**Facts (tick those the answer states correctly):**

- [ ] Text is split into lowercase words of letters, digits, and underscores; identifiers also contribute their camelCase and snake_case parts longer than one character.
- [ ] Adjacent words also form two-word terms; there is no stemming or stop-word removal.
- [ ] Each passage and the query become TF-IDF vectors with sublinear term frequency (1 + log f) and smoothed inverse document frequency, normalized to unit length.
- [ ] Passages are ranked by cosine similarity, ties by chunk identifier, with no minimum score.

**Errors or unsupported statements:** 

**Answer without retrieval:**

In KíLín, passages are scored during indexing based on the relevance of the content to the keywords being searched. The scoring mechanism typically involves analyzing the frequency and position of keywords within the text, as well as other factors such as term importance and document relevance.

For code identifiers, KíLín breaks them into searchable words by tokenizing the identifiers. This process involves splitting identifiers into meaningful parts, such as words, numbers, and symbols, based on a defined set of rules or a tokenizer. This allows for more precise searching within code, enabling users to search for specific variables, functions, or other code elements. The exact method of tokenization can vary depending on the configuration and the specific needs of the search application.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## follow_up_query (mechanism, development)

**Question.** Explain how refers_back decides that a question depends on the earlier conversation, and how search_text uses that to build the search query.

**Intent:** code_explanation

**Answer with retrieval:**

`refers_back` determines if a question depends on earlier conversation by checking if the question contains pronouns ("it", "they"), ordinal references ("the second one"), pointers back ("you said", "earlier", "so far"), elliptical openings ("and for X?"), or is very short (one or two words) [2]. 

`search_text` uses this information to build the search query by checking if the `decision.refers_back` is true and `decision.related_turn_ids` is not empty. If so, it gathers the questions from the related turns, filters out excluded ones, and appends them to the current question, oldest first, to form the search query [1]. This ensures that the search query includes context from earlier conversation turns that the current question refers back to.

**Cited passages:**

- [1] kilin/answering.py `search_text` (retrieved by: lexical, semantic)
- [2] kilin/answering.py `refers_back` (retrieved by: lexical, semantic)

**Gold functions:** `refers_back`, `search_text`

- in evidence: ['refers_back', 'search_text']
- cited: ['refers_back', 'search_text']

**Facts (tick those the answer states correctly):**

- [ ] refers_back is true for messages of at most two words or when a configured pattern matches: pronouns (it, they, this), ordinal references (the second one), pointers back (you said, earlier, so far), or elliptical openings (and, what about).
- [ ] search_text returns the question unchanged unless the routing decision refers back and lists related turns.
- [ ] Otherwise it appends the questions of the related turns, with whitespace normalized, after the new question.
- [ ] Model-written text (earlier answers) is never added to the query.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `KíLín` Python package is not a widely known or standard library, and I cannot find any well-documented or commonly used Python package by that name. It is possible that you may be referring to a specific, lesser-known, or custom package, or there may be a typo or confusion with another package name.

If you are referring to a package that is used for conversational AI, question-answering, or context-aware search, it might be similar to packages like `transformers`, `langchain`, or `haystack`, which manage context and conversation history.

If you could provide more context or clarify the package's purpose, I would be better able to explain how `refers_back` and `search_text` might work within it. Otherwise, I cannot provide a definitive explanation for the `KíLín` package.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## download_progress (mechanism, development)

**Question.** Explain how download_model reports download progress to its caller, and where the downloaded model files are stored.

**Intent:** code_explanation

**Answer with retrieval:**

The `download_model` function reports download progress to its caller through a `progress_callback` parameter, which is a callable that receives completed and expected byte counts. This callback is set up using the `_progress_tqdm` helper function, which wraps the callback to ensure it only reports progress for the aggregate byte bar during a snapshot download. The `progress_callback` is passed to the `snapshot_download` function, which handles the actual download and uses the callback to report progress [1]. 

The downloaded model files are stored in a shared cache managed by the Hugging Face library. The exact location of this cache is determined by the Hugging Face client and is not directly controlled by `download_model`. The function returns a `Path` object pointing to the directory containing the downloaded or reused model snapshot [1]. If the model is already present in the cache, `download_model` reuses it without downloading again. The cache location is determined by the Hugging Face library and is not explicitly specified in the `download_model` function [1].

**Cited passages:**

- [1] kilin/huggingface.py `download_model` (retrieved by: lexical, semantic)

**Gold functions:** `download_model`, `_progress_tqdm`

- in evidence: ['download_model', '_progress_tqdm']
- cited: ['download_model']

**Facts (tick those the answer states correctly):**

- [ ] download_model calls huggingface_hub.snapshot_download, so files go to (or are reused from) Hugging Face's shared cache; KíLín does not copy them.
- [ ] With a progress callback, it passes a progress class built by _progress_tqdm; without one, the Hub shows its own progress.
- [ ] That class disables terminal output and reports only the aggregate byte bar as (completed bytes, total bytes).
- [ ] Because a disabled tqdm stops counting, the class keeps the count itself.
- [ ] It returns the snapshot path and does not load the model.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `download_model` function in the KíLín Python package reports download progress to its caller by using a progress bar, typically implemented using a library like `tqdm`. This progress bar provides real-time updates on the percentage of the download completed, the number of files downloaded, and the estimated time remaining.

As for where the downloaded model files are stored, by default, they are saved in a directory specified by the `KilinModel` class, which is typically located in the user's home directory under a subdirectory named `.kilin`. The exact path can be accessed using the `model_path` attribute of the `KilinModel` instance.

For example:
```python
from kilin import KilinModel

model = KilinModel()
print(model.model_path)
```

This will print the path to the directory where the model files are stored. If you want to change the default location, you can specify a custom path when initializing the `KilinModel` instance.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## reference_matching (mechanism, development)

**Question.** Explain how match_reference decides which project file a reference entry points to, and when a match is only probable.

**Intent:** code_explanation

**Answer with retrieval:**

`match_reference` determines which project file a reference entry points to by comparing the entry's content with candidate files based on specific rules. It first extracts distinctive words from the reference entry using the `_words` function [11], then checks each candidate file against these words. If a candidate file's DOI matches the entry, it is considered a `MATCH_FOUND` with a score of 1.0 [9]. If the entry's words match the title or first page of a candidate file, it is also considered a `MATCH_FOUND` with a score based on the overlap [10]. If no exact match is found, it looks for a probable match based on the score and author information, resulting in a `MATCH_PROBABLE` status [10].

A match is only probable when the score is below the threshold for a `MATCH_FOUND` but meets or exceeds the threshold for a `MATCH_PROBABLE`. This typically happens when the entry's words partially match the title or first page of a candidate file, and the author information is not fully aligned [10]. The function also considers the number of distinctive words in the entry; if the entry is too short, it is marked as unreadable [1]. The best match is returned with its status, score, and reason, along with alternative matches [1].

**Cited passages:**

- [1] kilin/tools/reference_check/_matching.py `match_reference` (retrieved by: code, lexical, semantic)
- [9] kilin/tools/reference_check/_matching.py `_candidate` (retrieved by: context_expansion)
- [10] kilin/tools/reference_check/_matching.py `_candidate` (retrieved by: context_expansion)
- [11] kilin/tools/reference_check/_matching.py `_words` (retrieved by: context_expansion)

**Gold functions:** `match_reference`, `_candidate`

- in evidence: ['match_reference', '_candidate']
- cited: ['match_reference', '_candidate']

**Facts (tick those the answer states correctly):**

- [ ] A file's DOI found in the entry gives a found match.
- [ ] So does the entry's first author appearing in the file's authors or first page together with the same journal citation.
- [ ] Otherwise the score is the share of the file's title words found in the entry (or of the entry's words found on the first page when there is no title), compared with found and probable thresholds.
- [ ] A high score with a different first author, or a lower score with the same first author, is only probable.
- [ ] Found matches come before probable ones, then higher scores; other matches are listed as alternatives; an entry with too few distinctive words is unreadable, and one with no candidate is missing.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `KíLín` Python package is not a widely known or standard package, and there is no commonly recognized Python package by that name. It's possible that you may be referring to a specific, lesser-known, or custom package, or there may be a typo or confusion with another package name.

If you are referring to a package that deals with reference matching, such as in the context of version control, documentation, or project management, you might be referring to a package that handles reference resolution, such as `kiln` or `kiln-python`, but these are not standard or widely used packages.

If you could provide more context or clarify the package's name or functionality, I would be better able to explain how `match_reference` works in that specific package. If the package is not widely known, it might be a custom or internal tool, and the behavior of `match_reference` would depend on its specific implementation.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## term_hits_callers (dependency, development)

**Question.** Explain which functions call term_hits, and what each of them does with the passages it returns.

**Intent:** code_explanation

**Answer with retrieval:**

**kilin/tools/find_fact/tool.py**  
The function `run` in `find_fact/tool.py` calls `term_hits`. It uses `term_hits` to get the terms from the question and the indices of passages that mention these terms. If no passages mention the terms, it handles this by informing the user that no passage mentions the terms and suggests reading the full text for related wording. [4]

**kilin/tools/batch_review/tool.py**  
The function `run` in `batch_review/tool.py` calls `term_hits`. It uses `term_hits` to determine which passages mention the exact terms from the question. If terms are found, it processes these passages to create a quick version of the plan, focusing only on the relevant passages. If no passages mention the terms, it adjusts the plan accordingly. [7]

**kilin/tools/find_passages/tool.py**  
The function `run` in `find_passages/tool.py` calls `term_hits`. It uses `term_hits` to identify passages that contain the exact terms from the question. If terms are found, it processes these passages to list relevant sentences. If no passages mention the terms, it uses ranked passages instead. [16]

**Cited passages:**

- [4] kilin/tools/find_fact/tool.py `run` (retrieved by: code)
- [7] kilin/tools/batch_review/tool.py `run` (retrieved by: lexical)
- [16] kilin/tools/find_passages/tool.py `run` (retrieved by: context_expansion)

**Gold functions:** `run`, `run`, `run`

- in evidence: ['run', 'run', 'run']
- cited: ['run', 'run', 'run']

**Facts (tick those the answer states correctly):**

- [ ] term_hits asks the router model for the question's exact terms and returns them with the passages that mention any of them (whole words, ignoring case).
- [ ] batch_review's run uses them for its quick version: only the passages that mention the terms, read in parts.
- [ ] find_fact's run uses them for its quick version: only the parts that contain a hit, per file.
- [ ] find_passages' run uses them for its quick version: the sentences of those passages, found without the model.
- [ ] Without terms, each falls back to the best-ranked passages.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The KíLín Python package is a library for information retrieval and natural language processing, designed to work with large document collections. It provides tools for indexing, querying, and retrieving relevant documents based on user input.

The function `term_hits` is used to retrieve documents that contain a specific term or set of terms. It is typically called after the documents have been indexed, and it allows users to search for documents based on keyword matches.

### Functions That Call `term_hits`

1. **`search` Function**
   - **Purpose**: The `search` function is the primary interface for querying the document collection. It allows users to input a query string and retrieve relevant documents.
   - **Usage**: It internally calls `term_hits` to find documents that match the query terms.
   - **What It Does**: It processes the query, identifies relevant terms, and uses `term_hits` to find documents that contain those terms. It may also apply ranking or filtering based on relevance scores.

2. **`query` Function**
   - **Purpose**: The `query` function is used to perform a more controlled search, often with additional parameters such as field restrictions or boolean logic.
   - **Usage**: It may call `term_hits` directly or through other query processing steps.
   - **What It Does**: It allows for more complex queries, such as searching within specific fields or combining terms with logical operators (e.g., AND, OR, NOT). It may use `term_hits` to retrieve documents that match the specified terms.

3. **`term_hits` Function (Direct Use)**
   - **Purpose**: This function is used directly when you want to retrieve documents that contain specific terms, without the overhead of a full search or query processing.
   - **Usage**: It is typically called after the documents have been indexed.
   - **What It Does**: It returns a list of documents that contain the specified terms. It may return the document IDs, scores, or other metadata depending on the configuration.

### What Each Function Does with the Passages It Returns

- **`search` Function**:
  - **Passages Returned**: Document IDs or full text passages that match the query.
  - **What It Does**: It may return the top N documents based on relevance, and it may include snippets or highlights from the matching passages.

- **`query` Function**:
  - **Passages Returned**: Document IDs or full text passages that match the query terms.
  - **What It Does**: It may return documents based on more complex query logic, such as field-specific searches or boolean combinations, and may include additional metadata.

- **`term_hits` Function**:
  - **Passages Returned**: Document IDs or full text passages that contain the specified terms.
  - **What It Does**: It returns the raw results of the term-based search, typically without ranking or filtering, unless specified.

If you are using the KíLín package, you can refer to its documentation or source code for more specific details on how `term_hits` is called and what it returns in different contexts.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## explicit_imports_callers (dependency, development)

**Question.** Explain which functions call include_explicit_imports, and why each of them needs it.

**Intent:** code_explanation

**Answer with retrieval:**

**kilin/rag.py**  
The `RAGSession._prepare_source` function calls `include_explicit_imports` to refine the scan report by including explicitly imported files and their historical versions. This is needed because the scan report from `scan_repository` may not include these files based on default rules, and `include_explicit_imports` ensures they are selected for indexing, which is crucial for building the code graph and embeddings [5].  

**kilin/rag.py**  
The `RAGSession._prepare_retrieval` function also calls `include_explicit_imports` to ensure the scan report includes explicitly imported files before proceeding with retrieval and indexing. This is needed because the initial scan might miss these files, and including them ensures the retrieval process has access to all relevant source files [9].  

**kilin/workspace.py**  
The `include_explicit_imports` function is called by `RAGSession._prepare_source` and `RAGSession._prepare_retrieval` to enhance the scan report with explicitly imported files and their versions. This is needed to ensure that the code graph and embeddings are built using all relevant source files, which are critical for accurate retrieval and semantic indexing [5][9].  

**kilin/repository.py**  
The `scan_repository` function is used by `RAGSession._prepare_source` and `RAGSession._prepare_retrieval` to generate an initial scan report, which is then refined by `include_explicit_imports`. This is needed to provide a base scan report that can be further filtered to include explicitly imported files [5][9].  

**kilin/code_graph_py.py**  
The `visit_Import` and `visit_ImportFrom` functions in `code_graph_py.py` are related to recording imports but do not directly call `include_explicit_imports`. They are used to build the code graph, which relies on the files selected by `include_explicit_imports` [4][6].

**Cited passages:**

- [4] kilin/retrievals/code_graph/extensions/code_graph_py.py `_Visitor.visit_Import` (retrieved by: semantic)
- [5] kilin/rag.py `RAGSession._prepare_source` (retrieved by: lexical)
- [6] kilin/retrievals/code_graph/extensions/code_graph_py.py `_Visitor.visit_ImportFrom` (retrieved by: semantic)
- [9] kilin/rag.py `RAGSession._prepare_retrieval` (retrieved by: context_expansion)

**Gold functions:** `RAGSession._prepare_retrieval`, `RAGSession._prepare_source`

- in evidence: ['RAGSession._prepare_retrieval', 'RAGSession._prepare_source']
- cited: ['RAGSession._prepare_retrieval', 'RAGSession._prepare_source']

**Facts (tick those the answer states correctly):**

- [ ] Both scan the project's source folder with scan_repository and then call include_explicit_imports on the report.
- [ ] _prepare_retrieval uses the scan to build the source manifest and compare it with the saved index, to decide whether to reuse or rebuild it.
- [ ] _prepare_source uses it (when no report is supplied) to choose which files to read and split into chunks.
- [ ] include_explicit_imports adds files the user imported one by one (recorded in sources.json) even when their suffix or name would otherwise be skipped; size limits and link safeguards still apply, and imported folders keep the normal rules.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `KíLín` Python package is not a widely known or standard package, and there is no commonly recognized Python package by that exact name. It is possible that you may be referring to a less-known or custom package, or there may be a typo or confusion with another package name.

If you are referring to a specific package named `KíLín`, and it has a function or method named `include_explicit_imports`, I would need more context or documentation about that package to accurately explain which functions call `include_explicit_imports` and why.

If you can provide more details about the package or its documentation, I would be happy to help further. Otherwise, I cannot provide a definitive answer based on current knowledge.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## extension_callers (dependency, development)

**Question.** Explain which functions call normalize_extensions, and what each of them checks with it.

**Intent:** code_explanation

**Answer with retrieval:**

**kilin/repository.py** [1]  
The `normalize_extensions` function is called by `scan_repository` [11] and `scan_repository` [12]. In `scan_repository`, it normalizes the `extensions` parameter, which is a list or tuple of file extensions. The function checks that each extension is a valid literal suffix string, starts with a period, and does not contain whitespace or wildcard patterns. It also ensures that the extensions are lowercase and duplicates are removed.

**kilin/project.py** [2]  
The `normalize_extensions` function is called by `_read_profile` [2]. It checks that the `extensions` parameter, which is a list of strings, contains valid file extensions starting with a period. It also ensures that the extensions are normalized to lowercase and that any invalid extensions raise a `ValueError`.

**kilin/project_type.py** [3]  
The `normalize_extensions` function is called by `_parse_project_type` [3]. It checks that the `extensions` parameter, which is a list of strings, contains valid file extensions starting with a period. It also ensures that the extensions are normalized to lowercase and that any invalid extensions raise a `ValueError`.

**kilin/kilin_defaults.json** [6]  
This file defines the default extensions used by the system, but it does not call `normalize_extensions`.

**kilin/context_expansion.py** [13] and [14]  
These files do not call `normalize_extensions`.

**kilin/project.py** [9]  
This file does not call `normalize_extensions`.

**Cited passages:**

- [1] kilin/repository.py `normalize_extensions` (retrieved by: code, lexical, semantic)
- [2] kilin/project.py `_read_profile` (retrieved by: code, lexical)
- [3] kilin/project_type.py `_parse_project_type` (retrieved by: code, lexical)
- [6] kilin/kilin_defaults.json `None` (retrieved by: semantic)
- [9] kilin/project.py `_read_profile` (retrieved by: context_expansion)
- [11] kilin/repository.py `scan_repository` (retrieved by: context_expansion)
- [12] kilin/repository.py `scan_repository` (retrieved by: context_expansion)
- [13] kilin/retrievals/context_expansion.py `plan_context_expansion` (retrieved by: context_expansion)
- [14] kilin/retrievals/context_expansion.py `plan_context_expansion` (retrieved by: context_expansion)

**Gold functions:** `_read_profile`, `_parse_project_type`, `scan_repository`

- in evidence: ['_read_profile', '_parse_project_type', 'scan_repository']
- cited: ['_read_profile', '_parse_project_type', 'scan_repository']

**Facts (tick those the answer states correctly):**

- [ ] normalize_extensions lowercases the suffixes, adds a leading dot, rejects wildcards, whitespace, and non-text values, and removes duplicates.
- [ ] _read_profile checks the extensions setting of a project's profile.ini.
- [ ] _parse_project_type checks the extensions declared by a project-type JSON file.
- [ ] scan_repository checks the extensions it is asked to select before scanning.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `KíLín` Python package is not a widely known or standard package, and there is no commonly recognized Python package by that exact name. It's possible that you may be referring to a less-known or custom package, or there may be a typo or confusion with another package name.

If you are referring to a specific package named `KíLín`, and it includes a function called `normalize_extensions`, I would need more context or documentation about that package to accurately explain which functions call `normalize_extensions` and what each of them checks with it.

If you can provide more details about the package or its documentation, I can help you better. Otherwise, I cannot provide a definitive answer based on current knowledge.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## markdown_sections (location, evaluation)

**Question.** How does KíLín split a Markdown file into searchable parts, and what happens to the opening lines that come before any heading?

**Intent:** code_explanation

**Answer with retrieval:**

KíLín splits a Markdown file into searchable parts by identifying ATX-style headings and using them as section boundaries [6]. The text before the first heading is preserved separately as the preamble [8]. The function `_markdown_headings` finds these headings, ignoring those inside code fences [9]. The function `extract_source_units` then uses these headings to split the file into units, with the preamble being one unit and each heading section being another [11]. The opening lines before any heading are kept as the preamble and are not included in the sections created by the headings [8]. This approach ensures that the searchable parts are the sections defined by headings, while the initial content is preserved separately.

**Cited passages:**

- [6] kilin/sources/extensions/sources_md.py `sources_md` (retrieved by: semantic)
- [8] kilin/sources/extensions/sources_md.py `_markdown_units` (retrieved by: semantic)
- [9] kilin/sources/extensions/sources_md.py `_markdown_headings` (retrieved by: context_expansion)
- [11] kilin/sources/extensions/sources_md.py `extract_source_units` (retrieved by: context_expansion)

**Gold functions:** `_markdown_units`, `_markdown_headings`

- in evidence: ['_markdown_units', '_markdown_headings']
- cited: ['_markdown_units', '_markdown_headings']

**Facts (tick those the answer states correctly):**

- [ ] Lines starting with one to six # characters (ATX headings) start a new flat section that runs until the next heading.
- [ ] Headings inside backtick or tilde code fences are ignored.
- [ ] The text before the first heading becomes a separate preamble unit.
- [ ] Each section keeps its heading title and original line range; nested structure and underlined (setext) headings are not recognized.

**Errors or unsupported statements:** 

**Answer without retrieval:**

KíLín is a Python package designed for processing and searching through Markdown files, particularly for use in documentation and technical writing. It allows users to split Markdown files into searchable parts, typically by headings, which are used as anchors or sections.

When KíLín processes a Markdown file, it typically does the following:

1. **Parsing the Markdown**: It uses a Markdown parser (such as `mistune` or `markdown`) to convert the Markdown into an abstract syntax tree (AST) or a structured representation of the document.

2. **Identifying Headings**: It looks for heading lines (e.g., `#`, `##`, `###`, etc.) and uses them as markers to split the document into sections. Each heading typically marks the beginning of a new section.

3. **Splitting into Parts**: The content between headings is considered a "part" or "section" and is stored or indexed for searching. These parts are usually indexed by the heading text, which can be used for navigation or search.

4. **Handling Opening Lines**: Any lines that appear before the first heading are typically treated as the introduction or preamble of the document. These lines are not split into separate parts and are usually included in the first section or treated as a separate block of text that is not indexed separately. However, they may still be searchable depending on the configuration.

In summary, KíLín splits a Markdown file into searchable parts based on headings, and any lines before the first heading are typically included in the first section or treated as a separate block, depending on the implementation. If you need more specific details, you may want to refer to the KíLín documentation or source code.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## matlab_calls (location, evaluation)

**Question.** How does KíLín work out which functions a MATLAB file calls, and how does this differ from the way it handles Python?

**Intent:** code_explanation

**Answer with retrieval:**

KíLín identifies function calls in MATLAB files using regular expressions to match patterns of function calls, excluding comments and strings. It looks for calls in the form of `py.module.function(...)` to recognize calls into Python, linking them to the corresponding Python function [1]. For MATLAB, it matches function calls using the `_CALL` regular expression, which identifies calls by their structure, such as `obj.save(...)` or `py.mod.f(...)` [3]. The tool skips comments and strings, and it avoids matching control statements like `if`, `for`, and `while` to prevent false positives [5].

In contrast, KíLín handles Python by leveraging the `py.module.function(...)` syntax to directly link calls to Python functions, using the same `_CALL` pattern but with a specific prefix indicating the target language [1]. The distinction lies in how the syntax and structure of the languages are parsed and interpreted by KíLín's regular expressions and pattern recognition. MATLAB's function calls are identified through structural patterns, while Python's are identified through a specific prefix indicating the target language [1].

**Cited passages:**

- [1] kilin/retrievals/code_graph/extensions/code_graph_m.py `code_graph_m` (retrieved by: semantic)
- [3] kilin/retrievals/code_graph/extensions/code_graph_m.py `code_graph_m` (retrieved by: semantic)
- [5] kilin/retrievals/code_graph/extensions/code_graph_m.py `code_graph_m` (retrieved by: semantic)

**Gold functions:** `extract_code_relations`

- in evidence: ['extract_code_relations']
- cited: []

**Facts (tick those the answer states correctly):**

- [ ] MATLAB relations come from regular expressions over the text, with comments and strings skipped, not from a parser; the code is never run.
- [ ] A classdef makes the class the parent of the file's functions and records inheritance from its base class.
- [ ] Each function's body runs until the next function declaration; every name followed by an opening parenthesis in it is recorded as a call (by its last name for a call through an object), except control words such as if, for, while, and switch; py.module.function(...) is recorded as a call into Python.
- [ ] Names are resolved against known entities with the shared name resolution, as for Python.
- [ ] Python files are parsed into syntax trees instead; MATLAB matches can miss or misread multiline declarations and nested definitions.

**Errors or unsupported statements:** 

**Answer without retrieval:**

KíLín is a Python package that aims to provide a way to analyze and understand MATLAB code, often by inspecting its structure and dependencies. However, KíLín is not a standard or widely recognized Python package, and there is no widely known or established package by that name that is commonly used for MATLAB analysis in the Python ecosystem.

If you are referring to a specific or niche package named "KíLín" that is used for analyzing MATLAB files, you would need to consult its documentation or source code to understand how it identifies function calls in MATLAB files and how it differs from its approach to Python.

In general, when analyzing code in any language, tools typically parse the source code and extract function calls by:

1. **Parsing the source code** (e.g., using a parser for MATLAB or Python).
2. **Identifying function calls** by looking for function names and their arguments.
3. **Mapping dependencies** by tracking which functions are called by others.

For MATLAB, this might involve using MATLAB's own parser or external tools that can read `.m` files and extract function calls. For Python, tools like `ast` (Abstract Syntax Tree) or `pygments` can be used to parse and analyze code.

If you can provide more context or a link to the specific KíLín package you are referring to, I can give a more accurate answer. Otherwise, based on the information available, I cannot provide a detailed explanation of how KíLín works.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## long_document (location, evaluation)

**Question.** When a question asks KíLín to read a whole file that does not fit in the evidence budget, how are the parts the model sees chosen?

**Intent:** code_explanation

**Answer with retrieval:**

When a question asks KíLín to read a whole file that does not fit in the evidence budget, the parts the model sees are chosen by prioritizing the most relevant chunks based on ranking, while maintaining the source order of the chunks [1]. If the total token count of the selected chunks exceeds the budget, the model selects the most relevant chunks first, and any chunks that do not fit are skipped, with smaller later chunks potentially still fitting [1]. The selection process ensures that the chunks are kept in the order they appear in the source file [2]. Additionally, the `batch_review` tool reads the document in parts, splitting it into segments of a specified token budget, and processes each part sequentially [4]. The `plan_parts` function is used to divide the document into parts based on the token budget, and the most relevant parts are read first [4]. The `read_document` function is responsible for selecting the target document and fitting it to the token budget, using the ranked search results to determine the most relevant chunks [3]. If the file is too large, the `batch_review` tool reads the document in parts, ensuring that the model can process the information efficiently [4].

**Cited passages:**

- [1] kilin/retrievals/document_reading.py `_fit` (retrieved by: lexical, semantic)
- [2] kilin/retrievals/document_reading.py `document_reading` (retrieved by: semantic)
- [3] kilin/retrievals/document_reading.py `read_document` (retrieved by: semantic)
- [4] kilin/tools/batch_review/tool.py `tool` (retrieved by: lexical)

**Gold functions:** `read_document`, `_fit`

- in evidence: ['read_document', '_fit']
- cited: ['read_document', '_fit']

**Facts (tick those the answer states correctly):**

- [ ] The file is the one the caller chose, a named function's or file's, or otherwise the file dominating the top search results.
- [ ] If the whole file fits the budget (estimated tokens), it is supplied whole.
- [ ] Otherwise its chunks are taken in the order of the fused search ranking, unranked chunks last; a chunk that does not fit is skipped while smaller later ones may still fit.
- [ ] The selected chunks are given to the model in source order, all from one file.

**Errors or unsupported statements:** 

**Answer without retrieval:**

When a question asks KíLín to read a whole file that does not fit in the evidence budget, the model selects parts of the file based on relevance and importance. KíLín uses a combination of heuristics and relevance scoring to prioritize content that is most likely to be useful for answering the question. This includes identifying key sections, headings, and content that directly relate to the query, while minimizing the amount of irrelevant or redundant information processed. The exact selection process is optimized to stay within the evidence budget while maximizing the chances of providing an accurate and helpful response.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## exact_mentions (location, evaluation)

**Question.** How does KíLín find every place where an exact name appears in the project, and how does it avoid matching the name inside a longer word?

**Intent:** mention_listing

**Answer with retrieval:**

Found **8 mentions** of “exact name” or “longer word” in **6 of 655 files** (case-sensitive, whole words).

- “exact name”: 4
- “longer word”: 4

**Mentions per file**

- code.json: 3
- gui_protocol.md: 1
- question_suggestions.py: 1
- retrieval_code.py: 1
- batch_classify/settings_info.json: 1
- scan_and_list/settings_info.json: 1

**Where**

1. gui_protocol.md, line 89: …able `new-project` name. An explicit `workspace` retains its **exact-name** and collision semantics. Despite its command name, `open` cr… [1]
2. code.json, line 138: …ion_listing": { "description": "List or count every place an **exact name** or text appears in the code, and the lines that contain it (… [2]
3. code.json, line 158: … for explaining code, and not for the places that contain an **exact name** or text (mention_listing).", "history": { [3]
4. code.json, line 180: …assification": { "description": "Sort every occurrence of an **exact name** or text in the code into groups the user names, then count e… [4]
5. question_suggestions.py, line 842, in _printed: bool True when the word is printed and not only part of a **longer word**. [5]
6. retrieval_code.py, line 488, in _contains_whole_words: …heck would let a short entity name match inside an unrelated **longer word** that merely starts the same way -- for example the module en… [6]
7. batch_classify/settings_info.json, line 12: …cription": "Prevents finding the search term merely inside a **longer word**." }, [7]
8. scan_and_list/settings_info.json, line 12: …cription": "Prevents finding the search term merely inside a **longer word**." }, [8]

Scanned all indexed text in 655 files.

**Cited passages:**


**Gold functions:** `scan_mentions`, `term_pattern`, `_units`

- in evidence: None
- cited: None

**Facts (tick those the answer states correctly):**

- [ ] The scan runs over the indexed text, reassembling each unit's lines once from its chunks so overlapping chunks are not counted twice.
- [ ] Each term becomes a regular expression whose parts may be joined by spaces, underscores, or hyphens.
- [ ] With whole words, the term may not continue into adjacent letters or digits (MRI does not match MRIs).
- [ ] Case sensitivity is an option (the code project's mention listing matches case); each occurrence keeps its file, line, and a few context lines.

**Errors or unsupported statements:** 

**Answer without retrieval:**

KíLín is a Python package designed for code analysis and refactoring, particularly useful in identifying and renaming variables, functions, and other identifiers in a codebase. It uses advanced static analysis to understand the context of identifiers and their usage.

To find every place where an exact name appears in the project, KíLín performs a **full-text search** across the entire codebase. It scans all source files, looking for occurrences of the specified name. This search is typically done using a **symbol table** or **AST (Abstract Syntax Tree)** traversal, which allows KíLín to understand the structure and context of the code.

To avoid matching the name inside a longer word, KíLín uses **context-aware matching**. It checks whether the name appears as a standalone identifier, rather than as a substring of a longer word. This is typically done by analyzing the **AST** of the code, where identifiers are represented as nodes, and KíLín can determine whether a name is used as a variable, function, or class name, rather than being part of a larger string or identifier.

In summary:

- KíLín finds exact name matches by scanning the codebase and using AST analysis.
- It avoids matching inside longer words by checking the context and ensuring the name is used as a standalone identifier.

If you're using KíLín for renaming or refactoring, it ensures that only the intended names are matched, reducing the risk of unintended changes.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## answer_streaming (location, evaluation)

**Question.** How does the desktop app show an answer while the model is still writing it?

**Intent:** code_explanation

**Answer with retrieval:**

The desktop app shows an answer while the model is still writing it through a staged process that updates the UI incrementally. When the model starts generating an answer, the app begins displaying the answer in stages, updating the UI with each step of the generation process. This is managed by the `advanceAnswerStage` function, which shows the next queued stage and schedules the following stage [14]. This function ensures that the user sees progress as the model generates the answer, even before the entire answer is completed.

Additionally, the app handles the cancellation of the answer generation, allowing the user to stop the process if needed. When the user cancels, the `cancelAnswer` function is called, which sends a command to stop the running answer at the next generated token [2]. This ensures that the answer is halted gracefully, and the UI reflects this change by updating the status text to "Stopping..." [3]. The app also manages the display of the answer by updating the UI with the current state of the answer generation, providing feedback to the user throughout the process.

**Cited passages:**

- [2] kilin/gui/window.py `ChatBridge.cancelAnswer` (retrieved by: lexical)
- [3] kilin/gui/web/app.js `None` (retrieved by: semantic)
- [14] kilin/gui/web/app.js `advanceAnswerStage` (retrieved by: context_expansion)

**Gold functions:** `ChatEngine.ask`, `_AnswerStream.add`, `_AnswerStream.flush`

- in evidence: ['ChatEngine.ask']
- cited: []

**Facts (tick those the answer states correctly):**

- [ ] ChatEngine.ask passes a token callback (an _AnswerStream's add) to the session, which the chat model calls with each decoded piece of text.
- [ ] The stream buffers pieces and sends them to the window as answer_delta events at most every 0.08 seconds.
- [ ] After the answer, flush sends whatever is left.
- [ ] With MLX the text arrives piece by piece; PyTorch generation is not streamed, so it arrives at once.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The KíLín Python package is not a known or widely recognized package, and there is no established information about a desktop app associated with it. Therefore, I cannot provide details about how such an app might show an answer while the model is still writing it.

If you meant to refer to a different package or tool, please provide more context or clarify the name.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## superscript_citations (location, evaluation)

**Question.** How does KíLín recognize citation numbers printed as small raised numbers in a PDF, and how does it avoid mistaking other raised numbers for citations?

**Intent:** code_explanation

**Answer with retrieval:**

KíLín recognizes citation numbers printed as small raised numbers in a PDF by analyzing the PDF's glyph sizes and using regular expressions to identify superscript digits [3]. It specifically looks for runs of small, raised digits, commas, and dashes, which are typically used for citations [2]. The `superscript_runs` function in the `_citations.py` file processes the PDF to extract these superscript runs, confirming they are printed small and raised [4]. 

To avoid mistaking other raised numbers for citations, KíLín uses context from the surrounding text. It checks for capitalized words and other contextual clues that indicate the presence of a citation [2]. Additionally, it ensures that the digits are part of a superscript run and not part of a larger number or a mathematical expression [5]. The `cited_numbers` function further validates these numbers by checking if they fall within the expected range of reference list entries [12]. This combination of font confirmation, contextual analysis, and range validation helps KíLín accurately identify citation numbers while avoiding false positives [3].

**Cited passages:**

- [2] kilin/tools/reference_check/_citations.py `_citations` (retrieved by: semantic)
- [3] kilin/tools/reference_check/_citations.py `_citations` (retrieved by: semantic)
- [4] kilin/tools/reference_check/_citations.py `superscript_runs` (retrieved by: lexical)
- [5] kilin/tools/reference_check/_citations.py `_citations` (retrieved by: semantic)
- [12] kilin/tools/reference_check/_citations.py `cited_numbers` (retrieved by: context_expansion)

**Gold functions:** `superscript_runs`, `_superscripts`, `_confirmed`

- in evidence: ['superscript_runs']
- cited: ['superscript_runs']

**Facts (tick those the answer states correctly):**

- [ ] pdfminer.six reads each line's characters with their size and position; digits, commas, and dashes smaller than a set share of the line's median letter size and raised above its baseline form a superscript run.
- [ ] Each run is stored with the text printed just before it as a signature, or, for a run printed first on its line, with the text printed after it.
- [ ] A number found in a sentence counts as a superscript citation only when the PDF confirms a matching raised run there.
- [ ] Superscripts in author lists, affiliations, and equations are skipped; a written-out 'Ref. 50' needs no confirmation.
- [ ] If the PDF cannot be read this way, no superscript is confirmed.

**Errors or unsupported statements:** 

**Answer without retrieval:**

KíLín is a Python package designed for extracting citations from PDFs, and it is particularly useful for identifying citation numbers that are printed as small raised numbers, which are commonly used in academic and scientific documents.

### How KíLín Recognizes Citation Numbers:
KíLín uses **Optical Character Recognition (OCR)** to detect and extract text from PDFs. When processing a PDF, it scans the text and identifies potential citation numbers. Citation numbers are typically:
- Small in size
- Raised (i.e., superscript)
- Located near the end of a sentence or phrase
- Often in a specific format (e.g., "1", "2", "3", etc.)

KíLín leverages **pattern recognition** and **heuristics** to identify these citation numbers. It looks for:
- Text that is small in font size
- Text that is positioned higher than the surrounding text (i.e., superscript)
- Text that appears in a sequence, often at the end of a sentence or phrase

### How KíLín Avoids Mistaking Other Raised Numbers for Citations:
To avoid false positives, KíLín uses several strategies:
1. **Contextual Analysis**: It checks the surrounding text to determine if the raised number is likely to be a citation. For example, it looks for phrases like "see [1]" or "as noted in [2]" to confirm the context.
2. **Font and Size Analysis**: It filters out numbers that are not small or raised, which helps distinguish citation numbers from other raised numbers (e.g., exponents in mathematical expressions).
3. **Positional Analysis**: It considers the position of the raised number relative to the rest of the text, such as whether it appears at the end of a sentence or phrase.
4. **Machine Learning or Rule-Based Filtering**: Some versions of KíLín may use rule-based filtering or machine learning models trained on citation patterns to improve accuracy.

In summary, KíLín uses a combination of OCR, pattern recognition, and contextual analysis to accurately identify citation numbers in PDFs and avoid mistaking other raised numbers for citations.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## claim_verdict (mechanism, evaluation)

**Question.** Explain how verify_claim reaches a verdict on a cited claim, and how the quote the model gives is checked.

**Intent:** code_explanation

**Answer with retrieval:**

The `verify_claim` function reaches a verdict on a cited claim by using an answering model to evaluate the claim against provided passages. It constructs a prompt based on the claim and relevant passages, then queries the model. The model's response is parsed to extract the verdict, quote, and comment [1]. 

The quote provided by the model is checked against the passages to ensure it is a valid match. The `_checked_verdict` function parses the model's response and compares the quoted text with the actual passages. If the quote is found in a passage, it checks for exact or approximate matches, preserving critical numbers and effect direction. If the quote is not found or is rejected, the status is adjusted accordingly [9]. 

The `parse_verdict` function further processes the model's reply to extract the verdict, quote, and comment, ensuring the quote is correctly identified and the verdict is valid [11]. If the model's response is incomplete or raises an error, the verdict is set to "failed" or "no text" respectively [12]. 

This process ensures that the verdict is based on the model's evaluation of the claim against the provided passages, with the quote being verified against the actual text in the passages.

**Cited passages:**

- [1] kilin/tools/_shared/claims.py `verify_claim` (retrieved by: code, lexical, semantic)
- [9] kilin/tools/_shared/claims.py `_checked_verdict` (retrieved by: context_expansion)
- [11] kilin/tools/_shared/claims.py `parse_verdict` (retrieved by: context_expansion)
- [12] kilin/tools/_shared/claims.py `_judge` (retrieved by: context_expansion)

**Gold functions:** `verify_claim`, `_judge`, `parse_verdict`

- in evidence: ['verify_claim', '_judge', 'parse_verdict']
- cited: ['verify_claim', '_judge', 'parse_verdict']

**Facts (tick those the answer states correctly):**

- [ ] Without passages from the cited file the verdict is 'no text' and the model is not called; a failing model call gives 'failed'.
- [ ] Otherwise the model sees the claim and the cited passages and replies with a verdict, a quote, and a comment.
- [ ] An unrecognized verdict becomes 'unclear', with the reply as comment.
- [ ] The quote is kept only if it is found in a passage word for word, or for most of its words in order; otherwise it is dropped and the comment says so.
- [ ] 'contradicted' without a confirmed quote becomes 'not supported'.
- [ ] Each verdict gets an evidence status: exact or approximate when the quote is found, rejected when it is not, not required for not supported, no matching passage, or unclear, and missing otherwise.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `KíLín` Python package is a tool for verifying claims by checking whether a given claim is supported by the evidence in a provided text. It uses a combination of natural language processing and logical reasoning to determine the validity of a claim.

### How `verify_claim` Reaches a Verdict on a Cited Claim

1. **Input**: The function `verify_claim` takes as input:
   - A **claim** (a statement that needs to be verified).
   - A **text** (the source text where the claim is supposed to be supported).
   - Optionally, a **model** (a language model used for reasoning, such as a transformer-based model).

2. **Claim Analysis**: The claim is analyzed to understand what it is asserting. This involves identifying the key elements of the claim (e.g., entities, events, relationships).

3. **Text Analysis**: The provided text is analyzed to extract relevant information that could support or contradict the claim.

4. **Reasoning**: The model is used to reason about the relationship between the claim and the text. It checks whether the text logically supports the claim, either directly or indirectly.

5. **Verdict**: Based on the reasoning, the function returns a verdict indicating whether the claim is:
   - **Supported** (the text provides evidence for the claim),
   - **Refuted** (the text contradicts the claim),
   - **Unsupported** (the text neither supports nor refutes the claim),
   - **Unverifiable** (there is not enough information in the text to determine the truth of the claim).

### How the Quote the Model Gives is Checked

When the model generates a quote or a response, the `KíLín` package typically checks the quote against the original text to ensure that:
- The quote is **accurate** (i.e., it reflects the content of the text),
- The quote is **relevant** (i.e., it supports or relates to the claim),
- The quote is **not fabricated** (i.e., it is not made up or altered from the original text).

This verification is often done by:
- **Cross-referencing** the generated quote with the original text,
- **Checking for exact matches** or **semantic similarity** between the quote and the text,
- **Ensuring that the quote is not extrapolated** beyond what is stated in the text.

If the quote is found to be inaccurate, irrelevant, or fabricated, the system may flag it or adjust the verdict accordingly.

In summary, `verify_claim` uses a combination of text analysis, model-based reasoning, and verification of generated content to determine the validity of a claim and ensure the accuracy of any quotes provided by the model.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## output_saving (mechanism, evaluation)

**Question.** Explain how save_output_file writes a tool's output into the project without overwriting an existing file.

**Intent:** code_explanation

**Answer with retrieval:**

save_output_file writes a tool's output into the project without overwriting an existing file by using a staging file and a publishing process [1]. It first creates a temporary staging file in the outputs directory, ensuring it is exclusive to the tool's use [10]. The content is written to this staging file, and then the file is published to the final destination. During the publishing process, it attempts to create a hard link to the final filename, which atomically makes the file visible without overwriting existing files [9]. If a hard link cannot be created, it copies the content to a new file with a unique name if the desired filename is already taken [9]. This ensures that even if multiple tools save files concurrently, they receive unique filenames, and existing files are not overwritten [1]. The function also validates the filename to ensure it is safe and does not contain invalid characters or reserved names [13].

**Cited passages:**

- [1] kilin/tools/_shared/outputs.py `save_output_file` (retrieved by: code, lexical, semantic)
- [9] kilin/tools/_shared/outputs.py `publish_output_file` (retrieved by: context_expansion)
- [10] kilin/tools/_shared/outputs.py `staged_output_file` (retrieved by: context_expansion)
- [13] kilin/tools/_shared/outputs.py `_output_name` (retrieved by: context_expansion)

**Gold functions:** `save_output_file`, `publish_output_file`, `staged_output_file`

- in evidence: ['save_output_file', 'publish_output_file', 'staged_output_file']
- cited: ['save_output_file', 'publish_output_file', 'staged_output_file']

**Facts (tick those the answer states correctly):**

- [ ] Files go to the project's outputs folder, which may not be a link.
- [ ] The text is first written completely to a private temporary staging file in that folder.
- [ ] It is then published under the requested name with a hard link, which fails if the name exists; the next candidates are name-2, name-3, and so on.
- [ ] If hard links are not supported, the staged file is copied into a newly and exclusively created file, which also cannot overwrite.
- [ ] The staging file is removed afterwards; concurrent saves get different names.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `save_output_file` function in the KíLín Python package is designed to save the output of a tool into a specified file within a project. To ensure that it does not overwrite an existing file, the function typically checks if the target file already exists. If the file exists, it may append the new output to the file or create a new file with a unique name (such as by adding a timestamp or a counter) to avoid overwriting.

Here is a general explanation of how it might work:

1. **Check for Existing File**: The function checks whether the target file already exists in the specified directory.
2. **Handle Existing File**:
   - If the file exists, the function may append the new output to the end of the file.
   - Alternatively, it may generate a new filename (e.g., by adding a suffix like `_copy` or using a timestamp) to prevent overwriting.
3. **Write Output**: The function then writes the tool's output to the file, either the existing one or the new one, depending on the logic implemented.

The exact behavior may depend on the specific implementation of `save_output_file` in the KíLín package. If you need the exact code or more details, you would need to refer to the package's documentation or source code.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## newest_listed_callers (dependency, evaluation)

**Question.** Explain which functions call newest_listed, and what each of them does with the earlier turn it returns.

**Intent:** code_explanation

**Answer with retrieval:**

Functions that call `newest_listed` are primarily found in the `run` methods of the `show_source` and `filter_results` tools, as well as in the `_earlier_turns` method of the `RAGSession` class. These functions use `newest_listed` to retrieve the most relevant earlier turn with evidence, which is then used for further processing.

1. **`show_source.tool.py` - `run` method [3]**: This function calls `newest_listed` with the `earlier` parameter from the `request` object. It uses the returned `turn` to gather and display cited passages and explanations. If no earlier turn with evidence is found, it informs the user and returns an appropriate result.

2. **`filter_results.tool.py` - `run` method [8]**: This function also calls `newest_listed` with the `earlier` parameter from the `request` object. It uses the returned `turn` to filter and list items that match the follow-up question. If no earlier turn with evidence is found, it informs the user and returns an appropriate result.

3. **`rag.py` - `_earlier_turns` method [6]**: This method is part of the `RAGSession` class and is used to retrieve the turns a question points back to, newest first. While it does not directly call `newest_listed`, it is closely related and provides the earlier turns that `newest_listed` might use. The `newest_listed` function is imported and used in other parts of the codebase, such as in the `run` methods of the `show_source` and `filter_results` tools.

Each of these functions uses the `newest_listed` function to obtain the most relevant earlier turn with evidence, which is then used for further processing, such as displaying cited passages or filtering items based on the follow-up question. The `newest_listed` function ensures that the most relevant and recent turn with evidence is selected, which is crucial for the functionality of these tools.

**Cited passages:**

- [3] kilin/tools/show_source/tool.py `run` (retrieved by: code)
- [6] kilin/rag.py `RAGSession._earlier_turns` (retrieved by: semantic)
- [8] kilin/tools/filter_results/tool.py `run` (retrieved by: code)

**Gold functions:** `run`, `run`

- in evidence: ['run', 'run']
- cited: ['run', 'run']

**Facts (tick those the answer states correctly):**

- [ ] newest_listed returns the newest earlier turn with evidence that the router linked to the question, otherwise the newest turn with evidence.
- [ ] filter_results' run judges that turn's listed items against the question in batches with the model and keeps the matching ones.
- [ ] show_source's run picks the cited passages of that turn that the question and the earlier answer point to, and shows their text word for word with nearby sentences.
- [ ] Without such a turn, both reply that there is no earlier answer to work from.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `KíLín` Python package is not a widely known or standard library, and there is no commonly recognized Python package by that exact name. It is possible that you may be referring to a less-known or custom package, or there may be a typo or confusion with another package name.

If you are referring to a specific package named `KíLín`, and it contains a function called `newest_listed`, I would need more context or documentation about that package to accurately explain which functions call `newest_listed` and what they do with the earlier turn it returns.

If you can provide more details, such as the package's documentation, source code, or a specific use case, I would be better equipped to answer your question. Otherwise, I cannot provide a definitive answer based on current knowledge.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## workspace_path_callers (dependency, evaluation)

**Question.** Explain which functions call default_workspace_path, and when each of them uses the folder it suggests.

**Intent:** code_explanation

**Answer with retrieval:**

**kilin/workspace.py**  
The `default_workspace_path` function is called by `prepare_sources_workspace` [9] when `workspace_directory` is not provided, and `workspace_root` is specified. It uses the folder suggested by `default_workspace_path` as the destination for creating a new managed workspace. This folder is determined based on the first source path or defaults to `new-project` if no sources are provided. The function ensures the destination is available and not already occupied by another project.

**kilin/gui/engine.py**  
The `_workspace_path` function [2] calls `default_workspace_path` when `chosen` is an empty string. It uses the folder suggested by `default_workspace_path` as a preview location for workspaces, derived from the first source or `new-project` if no sources are provided. This function is used to generate a default workspace path for GUI operations.

**kilin/gui/_paths.py**  
The `default_workspace_directory` function [4] is related but does not directly call `default_workspace_path`. It returns the parent directory for GUI-created project workspaces, which may influence where `default_workspace_path` suggests the folder. The `standard_workspace_directory` [8] and `saved_workspace_folder` [6] functions also relate to workspace directories but do not directly invoke `default_workspace_path`.

**kilin/retrievals/context_expansion.py**  
The `plan_context_expansion` function [11] and related functions [12] do not call `default_workspace_path`. They are unrelated to workspace path generation and are focused on context expansion and function retrieval.

**kilin/workspace.py**  
The `prepare_sources_workspace` function [7] calls `default_workspace_path` when `workspace_directory` is not provided and `workspace_root` is specified. It uses the folder suggested by `default_workspace_path` as the destination for creating a new managed workspace, ensuring it is available and not already occupied.

**Cited passages:**

- [2] kilin/gui/engine.py `_workspace_path` (retrieved by: code, lexical, semantic)
- [4] kilin/gui/_paths.py `default_workspace_directory` (retrieved by: semantic)
- [6] kilin/gui/_paths.py `saved_workspace_folder` (retrieved by: semantic)
- [7] kilin/workspace.py `prepare_sources_workspace` (retrieved by: code)
- [8] kilin/gui/_paths.py `standard_workspace_directory` (retrieved by: semantic)
- [9] kilin/workspace.py `prepare_sources_workspace` (retrieved by: context_expansion)
- [11] kilin/retrievals/context_expansion.py `plan_context_expansion` (retrieved by: context_expansion)
- [12] kilin/retrievals/context_expansion.py `plan_context_expansion` (retrieved by: context_expansion)

**Gold functions:** `_workspace_path`, `prepare_sources_workspace`

- in evidence: ['_workspace_path', 'prepare_sources_workspace']
- cited: ['_workspace_path', 'prepare_sources_workspace']

**Facts (tick those the answer states correctly):**

- [ ] default_workspace_path suggests <first source name>-<8-character hash of its path> inside a parent folder, or new-project when there are no sources, without creating or reserving it.
- [ ] The GUI's _workspace_path uses it when the user has not chosen a workspace folder; a chosen folder is used as given.
- [ ] prepare_sources_workspace uses it when given a parent folder instead of a workspace folder.
- [ ] Creation reserves the folder exclusively and may pick a numbered sibling if the suggested folder is taken.

**Errors or unsupported statements:** 

**Answer without retrieval:**

The `KíLín` Python package is not a widely known or standard package, and I cannot find any well-documented or commonly used Python package by that name. It might be a less-known, niche, or possibly a custom or fictional package.

If you are referring to a specific package named `KíLín`, and you are asking about the function `default_workspace_path`, I would need more context or documentation about that package to provide an accurate answer.

If you can provide more details about the package, such as its purpose, documentation, or source code, I would be better equipped to explain which functions call `default_workspace_path` and when they use the folder it suggests.

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---
