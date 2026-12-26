# batch_review

This package owns the `batch_review` registered tool. Its `defaults.json` is independent of `kilin_defaults.json`. Project-type intent settings override packaged `SETTINGS` values; saved project-specific overrides take precedence for exposed settings. See the [configuration policy](../../../docs/configuration.md#tool-configuration-and-resources). Other sections are internal execution parameters. Packaged values are validated on import.

Independent document discovery excludes bibliography containers. Explicit
lookup of a named bibliography remains possible as a physical-file operation.

## Defaults

### `SETTINGS`

- `PART_TOKENS` (default `6000`): Estimated tokens of document per part (1000-16000). Allowed range: 1000–16000.
- `MAX_MODEL_CALLS` (default `20`): Most part calls one answer may make (1-200); later parts are reported as not read. Allowed range: 1–200.
- `CONFIRMATION` (default `"when_large"`): When to ask before running. Allowed values: always, when_large, never.
- `LARGE_BATCHES` (default `3`): With ``when_large``, plans with more parts than this ask first (0-100). Allowed range: 0–100.

### `ESTIMATES`

- `ANSWER_REPLY_TOKENS` (default `512`): expected reply tokens for
  duration estimates only; never a generation cap. Range: 1-131072.
- `NOTE_REPLY_TOKENS` (default `256`): expected reply tokens for
  duration estimates only; never a generation cap. Range: 1-131072.

- `PROMPT_TOKENS_PER_SECOND` (default `700.0`): Estimated prompt-processing throughput, tokens per second; planning only. Allowed range: 0.001–1000000000.0.
- `REPLY_TOKENS_PER_SECOND` (default `25.0`): Estimated model generation throughput, tokens per second; planning only. Allowed range: 0.001–1000000000.0.
- `CALL_SECONDS` (default `1.0`): Fixed per-call overhead, seconds, for planning estimates. Allowed range: 0–1000000000.0.
- `PROMPT_OVERHEAD_TOKENS` (default `300`): Prompt overhead tokens used by this tool during execution. Allowed range: 0–100000.


## Model completion

Model calls must finish with usable final text. A token-limit stop, unfinished
thinking block or missing final answer makes the operation incomplete; it is
not a zero-match result. The coordinator saves an explicit failure notice
and completion metadata without adding retries. Internal parsers never
receive thinking text.


## Generation settings

Output allowances come from the active session, including per-question GUI
or API settings. They are ceilings for each model call, not target lengths
or a total budget for a multi-call tool. Prose length is controlled by the
prompt or report template; input passage budgets remain separate.

`MODEL_CALLS` contains one key: `THINKING` (packaged value `"off"`).
It accepts `inherit`, `on`, or `off` for internal `context.ask_model` calls.
It never infers thinking from a token count. `context.write` always inherits
main-session thinking. Router calls remain nonthinking and separately bounded.

Thinking requests use the user's full allowance. Only nonthinking requests
may use an explicit smaller cap, never exceeding the user's maximum.
Changing `THINKING` to `inherit` resets this tool to the main setting; `on`
forces thinking and bypasses local short-response caps. Restart after editing
cached defaults. See the [shared policy](../../../docs/configuration.md#internal-tool-thinking)
for precedence, output-limit exceptions, and configuration validation.

## Partial completion

Independent reading parts continue after incomplete model results. Failed
parts are omitted from notes rather than represented as `NOTHING`; the final
synthesis receives a coverage warning. Useful completed work is returned with
`status: partial` and `incomplete_items`. No usable notes means an incomplete
result without synthesis. The shared internal adapter may retry unfinished,
length-limited thinking once without thinking; final `write` is not retried.
A part whose notes reach the output limit is read again
[in halves](../../../docs/answering_pipeline.md#reading-a-document-part-again-in-halves)
before it counts as failed. A note that cites a PDF page instead of a passage
number is credited to
[the passages on that page](../../../docs/answering_pipeline.md#pdf-pages-cited-in-reading-notes).
A note that cites the passage next to the right one is
[corrected](../../../docs/answering_pipeline.md#notes-that-cite-the-passage-next-to-the-right-one).

### Source organization settings

- `TARGET_ROLES` (`target_roles`, default `[]`): eligible anchor roles.
- `EVIDENCE_ROLES` (`evidence_roles`, default `[]`): eligible related roles.
- `RELATED_EVIDENCE` (`related_evidence`, default `[]`): accepted relation
  identifiers to expand. Empty disables expansion. Empty role lists impose
  no extra role restriction. Project overrides retain their precedence.

Only original indexed passages of the chosen target and explicitly permitted
related evidence are used. Bibliography links are not scientific evidence.
Coverage identifies each physical member; unindexed or omitted material is
not negative evidence.

Reading parts never mix physical members. The anchor is read first, then
related members in relative-path order, each in indexed passage order.
`max_model_calls` limits planned reading-part calls across the group; final
synthesis/section calls and existing bounded recovery are separate.

Quick reads return only completed original passage citations, with their
original numbering. The coverage report distinguishes capped, unindexed,
missing and completed members.

## Behavioral instructions

The final synthesis opts into the effective project and intent instructions.
The intermediate cited notes and document and term selection remain isolated:
project instructions shape the answer, not what is noted.

Only final prose opts into conditional instructions, counting physical
sources represented by validated cited notes from completed reads. Indexed excerpts
and notes cannot establish exhaustive coverage of the originals.
Technical citation instructions and validation remain unchanged.
If the answer has no citation but names one, such as "Citation: 10", the number
is [put in brackets](../../../docs/answering_pipeline.md#citations-written-as-words).
