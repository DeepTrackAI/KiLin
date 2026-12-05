# Model backends, loading and session lifetimes

## Components and dependency boundaries

KíLín supports optional **MLX** and **PyTorch/Transformers** model sessions.
The common public interfaces are `ChatSession` and `EmbeddingSession`.
Neither is loaded merely by importing `kilin`; backend imports occur when
a session is instantiated. `kilin.runtime` resolves backend/device names,
`kilin.huggingface` inspects/downloads the model cache, and
`kilin.model_defaults` loads packaged starting model IDs. The optional GUI
presents suggested models through `gui/model_catalog.py`.

| Component | Responsibility |
| --- | --- |
| `runtime.choose_backend()` | Resolve `auto`, `mlx` or `torch` using operating system and architecture. |
| `runtime.torch_device()` | Select CUDA, then MPS, then CPU from caller-supplied availability flags. |
| `huggingface.available_models()` | Inventory model repositories and cached revisions (not runtime compatibility). |
| `huggingface.cached_model_snapshot()` | Resolve a local snapshot containing `config.json`, without downloading. |
| `huggingface.download_model()` | Explicitly fetch permitted model files, with progress integration. |
| `EmbeddingSession` | Load embedding tokenizer/model, count text tokens, create query/document vectors. |
| `ChatSession` | Load causal LM and tokenizer, format history, generate, retain/reset messages. |
| `RAGSession` | Own/reuse the chat, embedding and possible separate router sessions for one project. |

The locked dependency bounds and extras live in
[`pyproject.toml`](../pyproject.toml): Python `>=3.12,<3.13`, common NumPy/
PDF/Hugging Face dependencies, platform-conditional `mlx` and general
`torch` extras, and separate `gui` extras. Backend support is conditional on
working native packages and compatible model weights, not merely a matching
platform string.

![RAGSession owns embedding and chat sessions, optionally a router, and reuses loaded models across conversation switches and acknowledged cancellation; close or forced process termination releases them.](figures/model-lifetimes.svg)

*Figure: Live model sessions are distinct from persisted project state; backend policies and subprocess lifetime determine what can be reused.*

## Backend resolution

With `auto`, KíLín chooses MLX on native Darwin/arm64 and PyTorch otherwise.
For GUI setup, the preference saved in the user's `preferences.json` chooses
which backend's required models are checked, downloaded, or replaced by
cached alternatives. Explicit `mlx` and `torch` selections never fall back to
the platform's automatic choice. The Qt bridge refreshes readiness after a
successful preference write; a failed write leaves the previous choice in
effect and is reported to the page. Missing runtime packages keep readiness
false even if every model ID appears cached.
An explicit MLX request outside that platform is rejected. MLX also checks
that Metal is available when loading the chat model. PyTorch probes device
availability and follows CUDA -> MPS -> CPU, then moves the loaded model to
that device and sets evaluation mode. These are selection rules, not claims
of deterministic output across hardware or backends.

**Backend policy belongs to the project profile** once a project has been
created. GUI launch arguments controlling dependency preparation do not
override the saved project's backend. `gui/model_settings.py` maintains
per-backend effort levels; PyTorch currently uses a single chat-model
session and does not implement MLX-style runtime effort-level model
switching in the answering path. Do not assume two model families offer
identical streaming or thinking controls.

## Model identity, caching and network behavior

A model identifier may denote an existing local directory or a Hugging Face
repository. With `allow_download=False`, resolution stays offline; the core's
`cached_model_snapshot()` checks for `config.json` but does not certify all
weights or tokenizer assets. A later backend load can reject missing files.
With downloading allowed, backend loaders or an explicit download command may
access remote repositories. Cache inventory alone does not prove that
backend dependencies, architecture or quantization are usable.

### Lightweight GUI cache readiness

For setup and model selection, `gui.model_catalog.downloaded_models()`
filters cached repositories by inspecting local snapshots. At least one
revision must have a nonempty, valid JSON `config.json`, recognized nonempty
tokenizer files, and a supported weight representation. Tokenizers may use
`tokenizer.json`, a SentencePiece model, `vocab.txt`, a `.tiktoken` file, or
both `vocab.json` and `merges.txt`. Indexed safetensors and PyTorch `.bin`
checkpoints require every listed shard to exist and be nonempty. Numbered
checkpoint shards without their index are not considered complete.

The check uses directory listings, file sizes and small configuration/index
JSON files. It **does not** read model weights or tokenizer vocabularies,
compute hashes, contact the Hub, instantiate a tokenizer, or load a model.
It is therefore suitable for repeated readiness checks, but can miss an
unusual valid file layout or accept files whose contents are incompatible
or corrupt. The check establishes that at least one cached revision meets
these rules, not that the revision subsequently selected by the backend
will load successfully. The GUI's `cached`/`downloaded` labels mean
*locally complete by these supported-file rules*, not *verified loadable*.
The backend loader remains responsible for loadability. This is distinct
from the core's less restrictive `cached_model_snapshot()` lookup.

`ChatSession` supplies `trust_remote_code=False` through `tokenizer_config`
to `mlx_lm.load()` for MLX, and explicitly to both tokenizer and causal
language model loaders for PyTorch. These are useful precautions, **not**
a security isolation guarantee. A model snapshot may still contain untrusted
or malformed files, and a user may explicitly choose paths outside the
standard cache. `revision` may be supplied to identify a model revision;
separate code in `retrievals/model_identity.py` records the identity of the
embedding model used when building an index. Avoid reusing vectors across
an unnoticed embedding-model change.

Model **IDs** in packaged `DEFAULT_MODELS` are recommended starting values,
not a frozen allowlist. See [Package defaults](package_defaults.md) for
exact default IDs and validation.

### GUI chat-template thinking probe

`gui.model_catalog.thinking_switches()` examines the cached default
revision (`refs/main`), or the sole cached snapshot when no default
reference exists. An ambiguous or unavailable revision yields an unknown
result rather than using an arbitrary older template.
It renders the template once with `enable_thinking=True` and once with
`enable_thinking=False`, using one short sample prompt and a Jinja sandbox.
It does not load a tokenizer or model, run inference, or use a model-name
heuristic. A `True` result means that the two rendered prompts differ; a
`False` result means they are identical for this test. If no template can
be rendered successfully, the result is unknown. Neither result verifies
the behavior of every revision, reasoning capability, or runtime
compatibility.

The model dropdown labels checked outcomes *thinking switch detected* or
*no template switch detected*; unchecked models have no mark. The composer
shows On/Off only for a detected difference, otherwise *No switch detected*
or *Unknown*, with the saved request and a reminder that actual output
may differ. The Answers checkbox remains a project-wide request, not a
verified mode or a guarantee; switching models never overwrites it.

The packaged MLX Instant preset uses `mlx-community/Qwen3-1.7B-4bit-DWQ`.
Its published tokenizer template (revision
`4062440d03a3125266530b744e2e0e1226dcd899`) includes the conditional empty
thinking block for `enable_thinking=False`. The previous Instant preset,
`Qwen/Qwen3-1.7B-MLX-4bit`, has a published template that ignores the
switch. This comparison is a template inspection, not native inference
validation. Existing saved effort levels and preferences are not migrated;
users can download and select the replacement in the model settings.
Cached model files are never edited by this change.

## Chat generation lifecycle

`ChatSession(model_id, *, backend, thinking, temperature, max_new_tokens,
system_prompt, allow_download, revision, trace, block_unrequested_cjk)`
constructs a model session and records its effective settings.
`configure_generation()` validates updates to `thinking`, `temperature` and
`max_new_tokens` before applying any values; unsupported fields are rejected.
Settings persist on the loaded session until changed.

`reply(message, *, max_new_tokens, thinking, trace_turn_id, token_callback,
language_context)` validates the request, renders the chat template,
generates an answer, and commits the messages only on success. The optional
`thinking` argument defaults to `None` (inherit the session setting); an
explicit boolean applies only to this reply, including when generation
fails. Both prompt rendering and tokenization receive the resolved
`enable_thinking` value. This does not mutate `ChatSession.thinking`,
reload a model, or guarantee control over an unsupported template.

RAG passes an explicit intent override through this interface; see
[Per-intent thinking policy](configuration.md#per-intent-thinking-policy).
Tracing records the resolved thinking request, timing, token statistics,
and the requested/effective CJK token policy. `llm.call.output` additionally
records `thinking_observed`, whether nonempty text was found inside
recognized thinking delimiters (including implicit template-opened
thinking). This is a textual observation, not proof of the model's
internal reasoning or compliance with the request. It does not change
sampling, prompts or completion validation.

### Context, history and streaming

A tokenizer template, model context length, thinking tags, EOS behavior and
backend streaming granularity can vary across models. The generation
budget is the explicit per-reply `max_new_tokens`, the session's configured
`max_new_tokens`, or the remaining model context if neither is supplied,
in that order. Automatic budgeting subtracts the actual rendered prompt
length from the reported context size. MLX uses the configuration returned
by its loader for the loaded snapshot, with runtime model arguments as a
fallback; Torch uses the loaded model's configuration. Both prefer a nested
`text_config` when it provides a usable size and recognize the fields
`max_position_embeddings`, `n_positions`, `max_seq_len`,
`max_sequence_length` and `seq_length` in that order. Only positive,
non-Boolean integer values are accepted. Tokenizer truncation limits,
sliding attention windows and RoPE scaling are not treated as independent
context sizes. If no supported field reports a usable size, select an
explicit maximum output-token limit instead of Auto. Automatic mode also
fails clearly if the prompt already fills or exceeds the reported context.
An explicit cap limits generation but does not increase
the model's context window. KíLín does not automatically reduce an
explicit budget to the remaining context; backend context constraints
still apply.
`reset()` clears conversational messages while preserving the loaded model;
`restore_history()` replaces messages with validated records; `close()`
releases model/tokenizer references and requests backend cache cleanup.

**Streaming distinction:** MLX supports tokenwise incremental callbacks.
The current PyTorch path is blocking, so its first delivered text is not an
independent backend first-token timestamp. The GUI can further reveal a
completed answer over time as a presentation effect; do not treat that as
evidence of live model token generation. See [Performance](performance.md)
for which timings can actually be measured.

### Best-effort suppression of unsolicited CJK output

Suppression is enabled by default. It aims to prevent unsolicited Chinese,
Japanese, or Korean script in answers, not to prevent legitimate multilingual
requests. Only **original user messages** authorize output, by using script
characters or positively asking for them. Later explicit negative requests
or switches to English take precedence over earlier authorization. Ordinary
mentions such as "Explain Japanese culture" or "avoid Korean text" do not
authorize CJK output. Pinyin and romaji requests do not request Han or kana.
The detector is a deterministic heuristic for common English directives,
not a complete multilingual intent parser. The mask treats the supported
scripts as a group, not as independently enforceable language preferences.

For direct chat, `language_context=None` uses user-role history and the
current message, excluding system and assistant content. For constructed
prompts, supply the original user messages explicitly, in chronological
order, ending with the current question. An empty sequence grants no script
permission. RAG supplies selected earlier user questions and the original
current question, not evidence, resolved guidance, or generated wrappers.
Tool answer adapters do the same; internal side requests default to no
user authorization. No extra model call is made to decide this policy.

```python
answer = chat.reply(
    prompt_with_retrieved_material,
    language_context=(original_question,),
)
```

Tokens whose individual decoded text contains covered characters are
suppressed with an MLX logits processor or PyTorch `suppress_tokens`.
The cached scan runs once per loaded tokenizer on the first blocked reply.
It may add cold latency and does not cover characters assembled across
multiple byte-level tokens. A tokenizer without a usable vocabulary cannot
provide this suppression. This is **best-effort**, not an absolute guarantee
about generated language. Special tokens, general punctuation, and fullwidth
Latin letters are not suppressed.

The curated ranges follow Unicode 17.0's Han ideographs (including extensions
A-J and compatibility ideographs), kana and supplementary/halfwidth kana,
Hangul syllables and Jamo, Bopomofo, and CJK radicals. They are fixed code-point
ranges, including reserved positions within those ranges, not an exhaustive
Unicode script-property classifier. The reference block definitions are in
[Unicode 17.0 Blocks.txt](https://www.unicode.org/Public/17.0.0/ucd/Blocks.txt).

The input trace reports `cjk_blocking_requested`, `cjk_tokens_blocked`
(whether any standalone token IDs were selected), and
`cjk_suppressed_token_count`. These describe the mask, not proof that no CJK
character can appear. `ChatSession(block_unrequested_cjk=False)`, or
`block_unrequested_cjk = false` in a project's `[generation]` section,
disables suppression. The packaged default initializes new profiles;
existing profiles must contain an explicit `block_unrequested_cjk` setting.
An incomplete profile is rejected rather than repaired automatically.

## Embeddings and retrieval

`EmbeddingSession` owns the embedding model and its tokenizer and provides
`count_tokens()`, `embed_documents()` and `embed_query()`. Document vectors
and query vectors must originate from compatible model identity/formatting.
The embedding API normalizes vectors and validates shapes. Retrieval uses
the vectors in its semantic channel; other channels (lexical/code) are
model-independent. Indexing uses the **embedding** tokenizer for chunk
boundaries; it does not necessarily match the chat model's tokens.

Embedding-query formatting is selected through `query_formats.py` and saved
in `profile.ini`. The `Qwen3` formatter does not imply all models require
the same prefix or instruction; changing format affects search quality and
may require controlled evaluation.

## Router and loaded-session reuse

`RAGSession` normally holds an answering chat session, embedding session and
possibly a separate router session. The core loads the selected router ID
from the project's `[router]` section (separately for MLX and PyTorch).
When absent, it uses the packaged `DEFAULT_ROUTER_MODEL_*` for the selected
backend, unless an initial choice is supplied to `read_router_model()`. An
explicit `RAGSession(router_model=...)` overrides that choice for the
session without changing `profile.ini`. Core callers do not need the GUI
to read or update router configuration: use
`kilin.read_router_model()` / `kilin.write_router_model()`.

When `router_model` equals the answering model ID, the answering session
also handles router calls. Otherwise, a separate router session is loaded
lazily when first needed and reused. It can increase model-loading latency
and memory use. Router side calls are kept distinct from committed chat
history. `router_reply()` exposes a controlled auxiliary model call (for
example a conversation title).

Switching an active conversation keeps the project indexes and compatible
loaded sessions. Switching a chat model has backend-specific constraints;
`RAGSession.use_chat_model()` explicitly rejects unsupported switching
situations rather than promising transparent hot swapping. The Qt window
owns the engine subprocess. An acknowledged answer cancellation retains
its project and loaded models; forceful Stop, including cancellation timeout
fallback, terminates the process and loses those live sessions. See the
[GUI Stop contract](gui_protocol.md#errors-stop-and-restart) for the grace
period, terminal events and restart behavior.

## Dedicated source-card generation model

The core owns the independent `[source_card_generation]` settings in each
project's `profile.ini`, with backend-specific `mlx`/`torch` identifiers.
The packaged defaults select Qwen3-8B (MLX 4-bit / PyTorch), not the router's
Qwen3-4B. `kilin.read_source_card_generation_settings()` and
`kilin.write_source_card_generation_settings()` validate and persist these
settings without importing or initializing the GUI. The generation model
never inherits the active answering model or its temperature, thinking, or
output-token settings. There is no implicit fallback to another model.

`SourceCardGenerator`, from `kilin.retrievals.source_cards`, uses a separate
`ChatSession`. It loads on its first `generate()` request and reuses the
model across a `with` block. `close()` releases the session on normal or
exceptional exit; no dedicated model is loaded when there are no pending
cards. The adapter uses established completion validation and temporary
message handling, without changing conversational state.

The project-wide `allow_download` setting is passed to this generator;
source-card settings do not grant permission to download additional models.
The scientific-paper kind uses the configured input-token budget for
the whole prompt, while the adapter enforces the output cap. The
indexing coordinator prepares cards on project opening, releasing any
card-generation model before loading the answering model. During an active
session, reconciliation requiring card inference releases the interactive
answering model and any separate router while the card model is in use.
The answering model, eligible history, generation settings and token
totals are restored afterwards; a separate router is reloaded lazily on
its next use. Reconciliation that requires no card-generation inference
retains the interactive models. Default literature retrieval uses
`source_first` and cites original source chunks, never generated card text.

## Failure and cleanup

Missing model cache entries, unsupported native backends, incompatible
transformer files, tokenizer failures and out-of-memory errors may abort
construction or generation. `RAGSession` attempts to close partially
constructed models, owned trace logger and lock on failure. It attempts
all owned cleanup operations on normal close, even when one cleanup step
fails. A model close is not a guarantee that OS/GPU memory has immediately
returned to the same baseline.

Do not add silent downloads, unbounded retries or implicit model changes in
an effort to make errors disappear. Users must retain explicit control over
network access and model choice; see [Security](security.md).

## Validation and tests

### Change impact

Separating model identity, loaded session state and saved project settings
allows conversation switches without rebuilding the whole project. A new
backend or generation control must preserve temporary reply overrides,
restored side-call histories, explicit download policy and cleanup on partial
initialization; it must not silently alter the user's saved configuration.

Review chat rendering, tokenization, completion metadata and callbacks
together. Embedding changes also require the
[index-identity contract](retrieval_pipeline.md#index-persistence-and-identity),
while tool generation policy belongs to
[Tool packages](tool_packages.md#generation-settings-for-tools). Compare both
supported backends rather than assuming identical streaming or template
support.

### Regression coverage

Relevant suites cover `runtime`, `huggingface`, `chat`, `embeddings`, `rag`,
`model_defaults` and GUI model settings/catalogs. Test substitutes cannot
prove that native MLX and PyTorch models load or produce equivalent results.
Real model trials should record exact model revision, device, backend,
profile and tracing state. Performance and backend compatibility must be
confirmed separately on the target macOS/Python 3.12 environment.

## Related

[Configuration](configuration.md),
[Retrieval pipeline](retrieval_pipeline.md),
[Answering pipeline](answering_pipeline.md),
[GUI architecture](gui_architecture.md).
