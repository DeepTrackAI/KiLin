# Code example: first-pass grading

Run: code_example_20261201_222555 (commit e1b383cf0, router Qwen3-8B, temperature 0.2). Graded by Claude against the facts in code_questions.json; to be checked by hand.

Y = stated correctly, P = partly, N = missing. Score = (Y + P/2) / facts.

## Development

| Question | Intent | Facts (Y/P/N) | Score | Errors or unsupported statements |
|---|---|---|---|---|
| routing | code_explanation | Y P P Y N P | 0.58 |  |
| index_reuse | code_explanation | P Y N N | 0.38 | Says the decision compares the index fingerprint with the repository's; the reuse check compares the source manifest and settings (the fingerprint is checked when saving). |
| index_storage | code_explanation | P P Y P Y | 0.70 |  |
| strip_thinking_callers | code_explanation | P Y Y N | 0.62 | Lists five functions that do not call strip_thinking (summarize_answer, _representation_line, _router_prompt, _parse_route, _reroute); misses history_messages. |
| hybrid_callers | code_explanation | P P Y Y | 0.75 |  |
| citation_check | code_explanation | Y N N N | 0.25 | Says invalid citations are used to inform the user; they are only recorded in the turn's parameters. |
| chunking | code_explanation | N N P P P | 0.30 |  |
| rank_everything_callers | code_explanation | Y N Y | 0.67 |  |
| history_selection | code_explanation | P Y P P | 0.62 |  |
| conversation_lock | code_explanation | P Y Y N N | 0.50 |  |
| backend_choice | code_explanation | N Y Y Y | 0.75 |  |
| tool_confirmation | code_explanation | N P N Y Y | 0.50 | Says needs_confirmation asks when 'the plan has items'; a plan with no items never asks, and otherwise the policy decides. |
| ask_choice_callers | code_explanation | Y Y N Y | 0.75 | Adds two callers that do not call ask_choice (confirm_plan, _repeat_choice). |
| readable_trace | code_explanation | Y N Y Y N | 0.60 |  |
| workspace_sync | code_explanation | P P Y N N | 0.40 | Says synchronization 'does not overwrite changes made to the managed copy, but it can replace local edits' (contradictory). |
| cached_model_callers | code_explanation | Y P Y N N | 0.50 | Says download_model and model_is_available use cached_model_snapshot indirectly (unsupported). |
| file_selection | code_explanation | N N N N N | 0.00 | Wrong place: credits the source manifest, project-type files and source_scan_exclusions; scan_repository and _skip_reason were not retrieved. |
| query_format | code_explanation | Y P N N N | 0.30 | Says the format depends on the project type because query_format is in the profile; it depends on it through the type's retrieval instruction. |
| conversation_delete | code_explanation | Y Y P P P | 0.70 |  |
| torch_embedding | code_explanation | N Y Y Y N | 0.60 |  |
| notebook_extraction | code_explanation | Y Y N N N | 0.40 |  |
| atomic_files | code_explanation | Y Y Y Y N | 0.80 |  |
| claim_passages_callers | code_explanation | P P Y P | 0.62 |  |
| model_identity | code_explanation | Y Y P P N | 0.60 |  |
| conversation_branch | code_explanation | P Y P Y N | 0.60 |  |
| python_units | code_explanation | P N N N | 0.12 | Says a file that is not valid Python is read as plain text and split into sections; it becomes one python_file unit (Python-unit code was not retrieved). |
| pdf_text | code_explanation | P N N Y P | 0.40 | Describes reference_check's _pdf_text helper (which returns '' on failure) as the indexing reader. |
| call_relations | code_explanation | N N P Y | 0.38 |  |
| keyword_scoring | assistant_help | N N N N | 0.00 | Routed to assistant_help: the reply lists example questions. |
| follow_up_query | code_explanation | Y Y Y N | 0.75 |  |
| download_progress | code_explanation | Y P P N P | 0.50 | Says the callback is passed to snapshot_download; a tqdm class built from it is. |
| reference_matching | code_explanation | Y N P P P | 0.50 |  |
| term_hits_callers | code_explanation | P Y P Y P | 0.70 |  |
| explicit_imports_callers | code_explanation | Y P P P | 0.62 | Mentions 'historical versions' of imported files (unsupported). |
| extension_callers | code_explanation | Y P P Y | 0.75 |  |

Mean score 0.52 over 35 questions; 0.54 over the 34 routed to code_explanation. Answers with an error or unsupported statement: 14.

## Evaluation

| Question | Intent | Facts (Y/P/N) | Score | Errors or unsupported statements |
|---|---|---|---|---|
| markdown_sections | code_explanation | Y Y Y N | 0.75 |  |
| matlab_calls | code_explanation | Y N P N N | 0.30 | Says Python calls are found through the py. prefix; Python is parsed with ast (the prefix marks MATLAB calls into Python). |
| long_document | code_explanation | P N Y P | 0.50 | Mixes in batch_review's part-by-part reading, a different tool. |
| exact_mentions | mention_listing | N N N N | 0.00 | Routed to mention_listing: lists 8 mentions of 'exact name' and 'longer word'. |
| answer_streaming | code_explanation | N N N N | 0.00 | Describes the frontend's answer stages (advanceAnswerStage) and cancelling; not the token stream. |
| superscript_citations | code_explanation | P N P N N | 0.20 | Says it checks capitalized words and the reference-number range (unsupported). |
| claim_verdict | code_explanation | P Y N P N P | 0.42 | Says an error gives 'no text'; 'no text' is for a file without passages. |
| output_saving | code_explanation | P Y P P P | 0.60 |  |
| newest_listed_callers | code_explanation | P P P Y | 0.62 |  |
| workspace_path_callers | code_explanation | P Y Y P | 0.75 |  |

Mean score 0.41 over 10 questions; 0.46 over the 9 routed to code_explanation. Answers with an error or unsupported statement: 6.

