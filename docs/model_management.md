# Model backends, loading and session lifetimes

## Components and dependency boundaries

KíLín supports optional **MLX** and **PyTorch/Transformers** model sessions.
The public language-model interface is `LLM`, created with `create_llm()`.
`ChatSession` adds conversation history while borrowing an existing LLM;
`EmbeddingSession` independently owns an embedding runtime. Importing
`kilin`, inspecting an LLM parameter schema, or describing locally available
model metadata does not load model weights. Backend imports occur when an
LLM or embedding session is loaded. `kilin.runtime` resolves backend names,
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
| `LLM` / `create_llm()` | Own causal-LM weights and tokenizer; resolve each call's configuration and return a structured result. |
| `GenericLLM` | Use the selected backend and the model's chat template when no reliable specialization matches. |
| `describe_llm()` | Inspect local model metadata and parameter definitions without downloading or loading weights. |
| `ChatSession` | Retain/reset conversation messages and own conversation settings while borrowing an LLM. |
| `RAGSession` | Own/reuse the answering, embedding and possible separate router resources for one project. |

The locked dependency bounds and extras live in
[`pyproject.toml`](../pyproject.toml): Python `>=3.12,<3.13`, common NumPy/
PDF/Hugging Face dependencies, platform-conditional `mlx` and general
`torch` extras, and separate `gui` extras. Backend support is conditional on
working native packages and compatible model weights, not merely a matching
platform string.

![RAGSession owns embedding and LLM resources; ChatSession borrows an LLM and keeps separate history. Models are reused across conversation switches and acknowledged cancellation; owner cleanup or process termination releases them.](figures/model-lifetimes.svg)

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
per-backend effort levels; PyTorch uses a single chat-model session, without
the switching between the models of MLX effort levels while answering. Do not
assume two model families offer identical streaming or thinking controls.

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

The LLM backend loader supplies `trust_remote_code=False` through `tokenizer_config`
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
The shared renderer belongs to the core LLM implementation; Jinja2 is a
core dependency so metadata-only inspection also works without the GUI
or a model backend. It does not load a tokenizer or model, run inference,
or use a model-name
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

The packaged MLX Instant preset uses `mlx-community/Qwen3-1.7B-4bit-DWQ`,
because its published tokenizer template (revision
`4062440d03a3125266530b744e2e0e1226dcd899`) includes the conditional empty
thinking block for `enable_thinking=False`. The template of
`Qwen/Qwen3-1.7B-MLX-4bit` ignores the switch. This compares the templates,
not generated text. Effort levels that a user has saved keep their models.

## Independent LLM generation

`create_llm(model_id, *, backend, thinking, temperature, max_new_tokens,
allow_download, revision, trace, block_unrequested_cjk, registry,
**sampling)` loads one
runtime and selects its behavior class from the available model signature.
The default registry uses `GenericLLM` when no reliable specialization
matches. A generic selection does not conceal a failed model load or make an
unsupported architecture compatible with a backend.

`GenerationSettings` is an immutable set of configured defaults. Its
`updated(mapping)` method returns a validated replacement without changing the
original; unsupported fields fail explicitly. `llm.configure_generation()`
replaces the instance defaults. `llm.generate(messages, settings=...)` resolves
a separate configuration for that call without changing those defaults.
Messages, trace destination, callbacks, cancellation, and user-language context
belong to the individual call. An LLM does not retain conversation history.

```python
import kilin

llm = kilin.create_llm(
    "/path/to/cached/compatible/model",
    backend="auto",
    allow_download=False,
    max_new_tokens=256,
)
try:
    result = llm.generate(
        [{"role": "user", "content": "Explain Brownian motion briefly."}],
        settings={"temperature": 0.6},
    )
    print(result.text)
    print(result.finish_reason, result.output_token_count)
    print(result.resolved_settings.to_dict())
finally:
    llm.close()
```

The path and temperature are illustrative, not model recommendations.
`GenerationResult` retains raw text, returned text, finish information,
available token counts, requested/resolved settings, and thinking observations.
A result can represent an incomplete answer: a length finish or an unclosed
thinking block must still be checked by a consumer that requires complete
output. A template-supplied thinking opener remains available through
`prompt_opens_thinking`. Cancellation propagates explicitly rather than
becoming a successful result. Token counts may be unavailable on interrupted
backend paths; an unavailable value is not zero.
`LLM.count_text_tokens(text)` counts the tokens of a text with the loaded
tokenizer, without inference. For a generated text this is an estimate, not
the exact number of the original token IDs.

The core settings are:

| Parameter | Instance default | Meaning and validation |
| --- | --- | --- |
| `thinking` | `False` | Boolean request passed to a compatible chat template; it does not prove the model obeys that request. |
| `temperature` | `0.0` | Finite nonnegative native temperature. At zero, the model always takes the most probable token. |
| `max_new_tokens` | `None` | Auto: remaining context after prompt tokenization. A positive non-Boolean integer sets an explicit output cap. |
| `block_unrequested_cjk` | `True` | [Best-effort suppression](#best-effort-suppression-of-unsolicited-cjk-output) of unsolicited CJK output. |

These defaults are the low-level Python defaults, not a project's saved
generation settings. `GenericLLM.parameter_schema()` describes these fields
without loading a model. `describe_llm(model_id, backend=..., revision=...)`
adds locally available signature and selection information. Missing metadata
produces a conservative generic/unknown description; it never downloads a
model merely for inspection. Loading selects against the actual runtime
signature, so its result can be more specific than a preliminary description.

### Native sampling settings

The standalone LLM API exposes native sampling controls. Inspect the
backend-specific schema with `GenericLLM.parameter_schema("mlx")` or
`GenericLLM.parameter_schema("torch")`, or the loaded LLM's
`descriptor.parameters`. The schema describes backend defaults, not model
recommendations or explicitly configured overrides. Its bounds are inclusive
unless `minimum_exclusive` is true. The loaded model may impose additional
constraints (for example, a known MLX vocabulary size bounds top-k).

| Parameter | MLX default | Torch default | Validation and meaning |
| --- | --- | --- | --- |
| `top_p` | `0.0` | `1.0` | Probability mass in [0, 1]; MLX treats both 0 and 1 as neutral. |
| `top_k` | `0` | `50` | Nonnegative integer; 0 disables it. A nonzero MLX value must be smaller than the known vocabulary size. |
| `min_p` | `0.0` | `None` | Relative probability in [0, 1]; 0 is neutral. Torch also accepts None to disable it. |
| `repetition_penalty` | `1.0` | `1.0` | Sign-aware multiplicative factor. MLX accepts zero or a positive value; Torch requires a positive value. One is neutral, as is zero on MLX. |
| `repetition_context_size` | `20` | Unsupported | Positive integer, recent tokens considered for the repetition penalty. |
| `presence_penalty` | `0.0` | Unsupported | Finite signed additive penalty per token present in the context. |
| `presence_context_size` | `20` | Unsupported | Positive integer, recent tokens considered for the presence penalty. |
| `frequency_penalty` | `0.0` | Unsupported | Finite signed additive penalty per token occurrence in the context. |
| `frequency_context_size` | `20` | Unsupported | Positive integer, recent tokens considered for the frequency penalty. |
| `seed` | `None` | `None` | Optional nonnegative integer up to 2^63 - 1; None uses ordinary backend randomness. The turns of a project always supply one: see [Seeds of projects and turns](#seeds-of-projects-and-turns). |

These are native controls, not a guarantee of identical distributions across
backends. In particular, filter order and penalty history differ. The MLX
repetition default is represented as the neutral factor one, with no processor
installed. Torch can bound top-k internally by the vocabulary. No unsupported
penalty is approximated by a different algorithm. Unsupported explicit settings
and invalid types or ranges raise `ValueError`, including inactive settings.

For ordinary generation, the resolution order is backend defaults, valid
model-native recommendations, applicable family and exact-model profiles,
explicit LLM instance overrides, saved project overrides (for project-bound
conversations), and explicit per-call overrides. See
[Model profiles and project overrides](#model-profiles-and-project-overrides)
for the separate project temperature and thinking policies. Model-native
inspection uses the loaded local directory or exact cached revision; it does
not download a separate configuration. Only the managed advanced parameters
are imported, never temperature, thinking, output limit, sampling activation,
or seed. Native null recommendations are treated as absent. Invalid or
unsupported recommendations are ignored with diagnostics. For Torch, the
loaded generation configuration is also inspected; unrelated native options,
including EOS, cache handling, and `return_dict_in_generate`, are retained.
The adapter extracts generated IDs from the sequence tensor in either native
return form; requesting structured results does not change the KíLín result
interface. Where explicit file provenance is unavailable, nondefault loaded
values are labeled `loaded_native` rather than `model_native`.

```python
# With an already loaded, compatible LLM:
llm.configure_generation({"top_p": 0.9, "top_k": 20})
result = llm.generate(
    [{"role": "user", "content": "Give one Brownian-motion example."}],
    settings={"temperature": 0.6, "seed": 42},
)
print(dict(llm.descriptor.native_recommendations))  # In the model's files.
print(llm.settings.to_dict())            # Sparse explicit overrides + core.
print(result.requested_settings.to_dict())
print(result.resolved_settings.to_dict())
print(dict(result.settings_sources))     # Origins of resolved settings.
print(dict(result.applied_settings))     # Active native managed controls.
print(result.sampling_diagnostics)
```

A supplied `GenerationSettings` is a complete requested snapshot; a mapping
is a sparse override. `GenerationSettings(sampling={"top_p": 0.9})` and
`settings.updated({"top_p": 0.9})` both retain immutable sparse sampling
values. `ChatSession` snapshots its borrowed LLM's overrides when constructed;
later instance edits affect new conversations and direct calls, not existing
conversation snapshots. Project-bound conversations additionally resolve saved
model/backend/mode overrides at call time.

Temperature zero disables stochastic filtering and seed application, not
nonneutral logits penalties or the language safeguard. Penalty context sizes
are active only with the corresponding penalty. Resolved but inactive values
remain visible and validated. A fixed seed initializes the random sequence
once per sampling call. MLX uses a private key sequence with its native filters
and categorical primitive. Torch temporarily saves and restores the CPU and
selected accelerator RNG states, including on exceptions, and serializes
KíLín Torch generation while doing so. Other libraries' concurrent RNG use
is outside that guard. A seed improves reproducibility in an equivalent
execution environment; it does not guarantee identical results across devices,
versions, revisions, or nondeterministic kernels.

Ordinary answers and inherited tool calls retain the conversation's sampling
settings. Independent side calls and source-card generation explicitly exclude
inherited advanced overrides; their MLX policy uses backend defaults,
and Torch retains its native model recommendations. This policy controls
sampling inheritance; each caller still supplies its output allowance,
thinking request, cancellation and completion policy.

An application can supply an `LLMRegistry` and register a subclass whose
`matches(signature)` class method recognizes its supported behavior. Multiple
matching classes must not make selection depend on registration order. Model
selection, supported backend execution, and explicit settings validation are
separate steps. The registry is a Python extension point, not a plugin
installation or discovery service.

Shared LLM use is sequential. Overlapping generation calls are rejected rather
than promising thread-safe tokenizer, detokenizer, backend, or RNG behavior.
Closing the LLM releases its runtime references and requests backend cleanup;
it does not close caller-owned trace sinks or delete cached model files.

### Seeds of projects and turns

Above temperature zero, the backend draws each token at random. In a project,
the seed of this drawing is never left to chance: every turn has one seed, and
it decides every random choice of the turn. It is saved with the answer as
`parameters.seed`. Asking the same question again with that seed repeats the
answer, as long as the model reads the same: the chat before the question, the
sources and the settings must not have changed. Where the
[conversation memory](conversation_memory.md) is on, it must not have changed
either. It also finds later messages and those of other chats, so the same
question can get another answer some time later.

The seed of a turn is the first of these that exists:

1. **Set for the turn:** `RAGSession.ask(..., seed=...)`, or **Seed, next
   question** in the menu of the question box. It counts for that question
   only. A replay hands over the seed that was saved with the original answer.
2. **Set for the model:** `seed` in the project's
   [model settings](#model-profiles-and-project-overrides), for the thinking
   mode of the answer. Every turn then starts from the same seed.
3. **Calculated:** the first 32 bits of the SHA-256 hash of
   `project seed/chat number/turn number`, such as `42/1/1`. Every project gets
   a random [seed of its own](project_workspaces.md#the-projects-seed) when it
   is created, and every chat a
   [number](conversation_ownership.md#registration-fields). The turn number is
   the position of the question in the chat, from 1. File names, times and
   random identifiers have no part in it.
4. **Drawn at random:** only in a project from an earlier version that was not
   given a seed. The desktop app gives it one with its next question.

It is settled once, after the question was routed, and `turn.seed.resolved`
records it with its origin. After that only the seed itself counts, whatever
it came from.

A turn can sample several calls, for example in a tool. The first one uses the
turn's seed and each further one the next number; the same seed for all of
them would make their choices alike. `parameters.sampled_calls` is their
number. Calls at temperature zero (routing, checks, most tool calls that read
documents) use no seed and are not counted. A call that brings its own `seed`
keeps it.

A tool can also choose something at random without a model, such as the example
questions of `assistant_guide`. It draws from `ToolContext.rng`, a generator
that starts from the turn's seed, and `parameters.random_choices` tells whether
it did. An empty chat shows other suggestions each time, without a seed.

A [regenerated answer](answering_pipeline.md#regenerating-the-last-answer) is a
new turn with the next number, so it gets another calculated seed. A seed that
is set for the model is left out then, because it would repeat the answer.

For example, in the first chat of a project with the seed 42:

```text
                         project/chat/turn    seed of the turn

question 1                    42/1/1   ──►   4272641287 ─┬─ first sampled call
                                                         ├─ second one: + 1
                                                         └─ choices of a tool
question 2                    42/1/2   ──►    364848741
question 2, regenerated       42/1/3   ──►   4273736760
```

A stopped or failed question saves no turn. Asked again, it is still the same
turn of the chat and gets the same seed. In the app, a seed that was typed for
it returns to its field together with the question.

The answer's details in the app show the seed only if it had an effect: a call
was sampled, or a tool chose at random. Seeds that KíLín draws or calculates
have at most ten digits; every value up to 2^63 - 1 can be set.

A seed is no guarantee across devices, versions of the backend or revisions of
the model: the same seed selects the same random numbers, but the
probabilities they are applied to can differ slightly.

## Chat generation lifecycle

`ChatSession(llm, *, system_prompt, trace)` borrows an existing LLM and creates
its own history and a snapshot of its generation defaults. It does not load a
second copy of the model. Each session can update its own generation settings
without changing another session or the LLM defaults.

```python
llm = kilin.create_llm(
    "/path/to/cached/compatible/model", allow_download=False,
)
first = kilin.ChatSession(llm, system_prompt="Answer briefly.")
second = kilin.ChatSession(llm, system_prompt="Explain your terminology.")
try:
    answer = first.reply("What is Brownian motion?")
    # The second conversation has not received the first one's messages.
    print(second.messages)
finally:
    first.close()
    second.close()
    llm.close()  # The owner closes it after all borrowers are finished.
```

`reply()` returns the text only. It passes the session's history and
the new message to the LLM and commits a nonblank reply to that history.
Per-call `thinking` and `temperature` overrides do not mutate saved session
settings. Omitting `max_new_tokens` inherits the session setting; explicitly
passing `None` requests Auto for that reply. Both prompt rendering and
tokenization receive the resolved thinking request. This does not guarantee
control over an unsupported template.

Final output tracing follows history commitment for returned results: a final
trace failure may raise after the messages have been retained. A terminal
observation is also recorded when native generation, validation, or a caller
callback raises. Raw decoded text, normalized reply, available native IDs and
token usage remain separate from committed history. Torch accounts for returned
tokens even on Stop; MLX retains its yielded fragments and IDs. RAG separately
validates completion and restores its committed history when an answer is
incomplete or cancelled. See
[trace recording](trace_recording.md#model-call-observations-and-outcomes) for
exact outcome and partial-coverage semantics.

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
budget is the explicitly supplied per-call `max_new_tokens` or the configured
setting when the call omits it. A resolved `None` requests Auto. Automatic
budgeting subtracts the actual rendered prompt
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
`ChatSession.reset()` clears conversational messages while preserving the
borrowed LLM; `restore_history()` replaces messages with validated records.
Closing a borrowing chat wrapper does not close its LLM. The caller that
created the LLM closes it after all borrowers have finished.

**Streaming distinction:** MLX supports tokenwise incremental callbacks. The
PyTorch path delivers the complete text at once, so its first delivered text
says nothing about the time of the first token. The GUI can further reveal a
completed answer over time as a presentation effect; do not treat that as
evidence of live model token generation. See [Performance](performance.md) for
which timings can actually be measured.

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
On PyTorch, the per-call mask is combined with the model's native suppression
list without modifying that list. If the call adds no exclusions, the native
configuration is inherited unchanged.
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
character can appear. `create_llm(block_unrequested_cjk=False)`, a validated
per-call setting, or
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

Short judgements about what a message wants, such as
[a second opinion](answering_pipeline.md#a-second-opinion-on-reports) on the
router's choice, go to the larger of the two models. So does the question whether
[the document of the last answer](retrieval_pipeline.md#the-document-of-the-last-answer)
is enough. `model_size()` in `kilin/model_settings.py` reads the size from the
name: 8 billion parameters for "Qwen3-8B". If one of the names does not tell it,
the answering model judges.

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

`SourceCardGenerator`, from `kilin.retrievals.source_cards`, owns a separate
LLM. It loads on its first `generate()` request and reuses the
model across a `with` block. `close()` releases that runtime on normal or
exceptional exit; no dedicated model is loaded when there are no pending
cards. The adapter calls `LLM.generate()` with explicit messages and applies
the established completion validation without creating conversation history.
Its optional `llm_factory` injection follows the same ownership contract.

Above temperature zero (the default is zero), every card is sampled with the
[project's seed](project_workspaces.md#the-projects-seed). The same file then
gives the same card again, whatever other cards are generated. A new project
seed counts for the cards that are generated afterwards; it does not make saved
cards outdated.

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

The tests of `LLM` are in `tests/kilin/llm/`, with a file for each module. Those
of the modules around it are named after them: `runtime`, `huggingface`, `chat`,
`embeddings`, `rag`, `model_defaults` and the model settings and catalog of the
app. Test substitutes cannot
prove that native MLX and PyTorch models load or produce equivalent results.
Real model trials should record exact model revision, device, backend,
profile and tracing state. Performance and backend compatibility must be
confirmed separately on the target macOS/Python 3.12 environment.

## Model profiles and project overrides

The default registry selects `Qwen3LLM` or `Qwen38LLM` from corroborated
model metadata, otherwise `GenericLLM`. Explicit custom registries retain
unique-match selection. Qwen3.8 identity must accompany its compatible
architecture, which is shared with Qwen3.5. `describe_llm` reads locally
available metadata without downloading or loading weights; its findings
are rechecked when actual weights and the tokenizer load. A sandboxed
chat-template probe establishes whether the thinking switch changes the
prompt, not whether the generated answer contains reasoning. Uncertain
capabilities remain unknown.

The profiles have their place in the
[order of the sampling settings](#native-sampling-settings): after what the
model's own files recommend, and before everything that is set by hand. The
Qwen family sampling profiles use documented mode-specific
recommendations from the [Qwen3](https://huggingface.co/Qwen/Qwen3-8B) and
[Qwen3.8](https://huggingface.co/Qwen/Qwen3.8-27B) model cards. Profiles do
not replace project temperature, thinking, or token allowance. Published
native temperatures are advisory descriptor metadata only. Unknown
thinking capability does not activate a mode-specific recommendation.
Independent internal calls leave the profiles out.

Project `profile.ini` stores `temperature` for nonthinking answers and
`thinking_temperature` for thinking answers. Both use the standard 0–2
scale, which is that of the native temperatures. Thinking
starts off, thinking temperature starts at 1.0, and the shared output
allowance defaults to Auto. The project's `seed` is not a sampling setting of
the calls itself; [the seeds of the turns](#seeds-of-projects-and-turns) are
calculated from it. Historical turns never replace current project
preferences on reopen. A fixed-mode model selects its supported mode;
unknown capability uses the requested preference.

The optional `llm_settings.json` file belongs to the individual project and
stores only explicit overrides, keyed by stable model identifier, backend,
and thinking mode. The same record is revalidated against each loaded
revision. Unsupported saved parameters remain preserved and inactive;
invalid supported values raise an error until corrected or reset. Native
temperature overrides bypass the standard mapping only for that record;
an explicit call temperature takes precedence. Saving an empty record
resets it to inherited defaults. No download or model load is necessary.

```python
import kilin

kilin.write_llm_overrides(
    project.root, model_id, "mlx", True,
    {"top_p": 0.95, "seed": 42},
)
values = kilin.read_llm_overrides(project.root, model_id, "mlx", True)
kilin.write_llm_overrides(project.root, model_id, "mlx", True, {})
```

Trace snapshots record the standard temperature, the applied native
value, effective sampling mode, saved override keys and parameter origins.
The standalone LLM API accepts native temperatures. Use
`ChatSession.reply(..., native_temperature=...)` for an explicit native
call override, mutually exclusive with its standard `temperature` argument
in project-bound conversations. Pass `sampling={"top_p": 0.9}` to override
advanced native values for a single conversation call.

The Settings → Models panel exposes these settings using the same semantic
parameter schema and native/profile default resolver used during inference.
Select an answer model, backend and thinking mode independently of the
active chat. Opening the editor reads only cached metadata or an existing
matching runtime; it never loads weights or downloads files. Missing
metadata is provisional, and loaded-model constraints are revalidated
before inference.

```python
values = kilin.read_llm_overrides(project.root, model_id, "mlx", True)
preview = kilin.inspect_llm_settings(model_id, "mlx", True, 1.0, values)
for row in preview["parameters"]:
    print(row["name"], row.get("source"), row.get("activity"))
```

The preview reports the model identity, known revision, implementation,
thinking capability, inherited and recommended values, override presence,
and conditional activity. Unsupported saved entries remain inspectable and
removable; invalid entries must be corrected or reset. Preview activity is
not a claim that a particular inference used those values. Integer inputs
and bounds use decimal strings in the editor schema to preserve exact
64-bit seeds across the web bridge.

Only explicit edits are staged. **Save model settings** validates the whole
sparse record and checks its revision under the project write lock. Reset
removes override keys rather than copying inherited values. Other models,
backends and modes remain unchanged. Before project creation the same
editor stages a validated draft for the next new project. These choices do
not change the application-wide model catalog or independent internal-call
policies. The quick menu retains thinking, active standard temperature and
maximum output tokens, with a shortcut to Models settings. The standard
temperature control is disabled for an active native-temperature override.

Saved answers expose their recorded applied settings and provenance in the
answer timeline. All calls retain their complete requested, resolved and
applied configuration in trace files; the timeline does not attempt to
reconstruct settings that were not recorded. Large integers that cannot be
represented exactly in JavaScript are referred to the trace rather than
rounded.

## Repetition detection

`detect_repetition_thinking` and `detect_repetition_answer` (both default
true) are Boolean LLM controls, not native sampling penalties. Configure them
in Settings → Models or through explicit instance/call overrides. Neither
native generation metadata nor sampling temperature activates or deactivates
the detector. The default depends on the kind of call:

| Call | Thinking | Answer |
| --- | --- | --- |
| Answer or request of a tool: `ChatSession.reply`, `ChatSession.generate`, `LLM.generate` | On | On |
| Independent internal call, such as the router: `inherit_sampling=False` | Off | Off |

An explicit value, true or false, applies to direct answers and tool calls
alike. A tool whose replies repeat themselves rightly, such as one label for
each of forty places in `batch_classify`, declares
[`repetitive_replies`](PLUGIN_API.md#descriptor-and-settings). Answer detection
is then off for its own requests, whatever the setting says.

The shared `LLM.repetition_policy` checks a 512-token rolling window within
each phase every 64 tokens. It computes the fraction of window tokens covered
by token sequences that occur repeatedly. Generation stops when this fraction
reaches the threshold of the phase in three successive windows (earliest 640
phase tokens):

| Phase | Sequences that count | Threshold |
| --- | --- | --- |
| Thinking (`patterns`, `density`) | 3, 8 or 16 tokens, at least 4, 3 or 2 times | 0.65 |
| Outside identifiable thinking (`answer_patterns`, `answer_density`) | 16 tokens, at least twice | 0.9 |

A complete answer can repeat its wording on purpose. Tables, JSON and numbered
lines share short sequences, so outside thinking only whole passages count.
The values were chosen on outputs of the Qwen models behind the five MLX
effort levels. Stopped with the evidence of each phase:

| Outputs | As thinking | As an answer |
| --- | --- | --- |
| 1,983 calls of the system tests, one of them a loop | The loop, a table, and 80 numbered lines that were asked for | The loop |
| 132 answers to long writing questions, seven of them loops | 7 loops, 8 finished answers | 6 loops, 5 finished answers |
| 20 synthetic tables, number lists, JSON, code and similar texts | 12 | None |

The five finished answers give the same sentence, or the same list of almost
all passages, for item after item. The missed loop describes the 48 passages
one by one in changing words. A loop of very short numbered lines is missed as
well. The values for thinking are initial heuristics. None of them is a model
profile; each LLM class may specialize the policy. The window and counters are
reset at each delimiter, and only generated tokens enter the detector.

Thinking detection requires reliable dedicated `<think>` and `</think>`
added-token IDs and either an observed opener in generated tokens or a
rendered prompt ending with an opener. Unknown phase formats are not silently
inferred from the requested mode. Answer detection also monitors output whose
phase is unknown. No arbitrary semantic repetition can be guaranteed to be
detected. A Torch call decoding multiple sequences disables the detector.

`GenerationResult.repetition` and the output trace report the observed
phase, policy, window counts, density and availability. The distinct
`repetition` finish reason is an incomplete response. `ChatSession.reply`
retains `last_result` but raises `IncompleteModelResponse` without committing
its text to history. Direct `LLM.generate` returns the structured incomplete
result. Model resources and configured settings remain unchanged. No retry,
parameter adjustment, or extra model inference is triggered. A chat shows
[what stands before the repetition](answering_pipeline.md#repetition-terminated-generation).

## Related

[Configuration](configuration.md),
[Retrieval pipeline](retrieval_pipeline.md),
[Answering pipeline](answering_pipeline.md),
[GUI architecture](gui_architecture.md),
[Independent generation sweeps](system_testing.md#independent-generation-sweeps)
to compare the settings of the generation.
