# Code example: grading worksheet

Indexed revision: 954314fd7 (954314fd7)

## download_progress (mechanism)

**Question.** Explain how download_model reports download progress to its caller, and where the downloaded model files are stored.

**Intent:** code_explanation

**Answer with retrieval:**

The `download_model` function reports download progress to its caller by using a `progress_callback` parameter, which is a callable that receives completed and expected byte counts. This callback is set up using a custom progress class `_progress_tqdm` that wraps the Hugging Face Hub's progress bar, ensuring that only the aggregate byte progress is reported to the callback [13]. The progress is further managed by a `heartbeat` function that periodically sends progress updates to the frontend [10]. 

The downloaded model files are stored in the Hugging Face shared cache, determined by the Hugging Face client. The `download_model` function returns a `Path` object pointing to the directory containing the downloaded or reused model snapshot [1]. The actual storage location is managed by the Hugging Face Hub, and KíLín does not copy or take ownership of the model files [1].

**Cited passages:**

- [1] kilin/huggingface.py `download_model` (retrieved by: lexical, semantic)
- [10] kilin/gui/engine.py `ChatEngine._download_with_progress` (retrieved by: context_expansion)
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

(none)

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---

## output_saving (mechanism)

**Question.** Explain how save_output_file writes a tool's output into the project without overwriting an existing file.

**Intent:** code_explanation

**Answer with retrieval:**

save_output_file writes a tool's output into the project without overwriting an existing file by using a staging file and a publishing process [1]. It first creates a temporary staging file in the project's outputs directory, where the generated text is written [1]. This staging file is exclusive to the current save operation, ensuring no conflicts with other processes [1]. Once the text is written to the staging file, the function attempts to publish the file by creating a hard link to the desired final name [1]. If a file with the same name already exists, it tries the next available name with a numbered suffix (e.g., -2, -3) to avoid overwriting [1]. If hard linking is not possible, it copies the content to a new file with a unique name [1]. This ensures that the output is saved under a unique name without replacing existing files, and the final file is only visible after the publishing process is complete [1].

**Cited passages:**

- [1] kilin/tools/_shared/outputs.py `save_output_file` (retrieved by: code, lexical, semantic)

**Gold functions:** `save_output_file`, `publish_output_file`, `staged_output_file`

- in evidence: ['save_output_file', 'publish_output_file', 'staged_output_file']
- cited: ['save_output_file']

**Facts (tick those the answer states correctly):**

- [ ] Files go to the project's outputs folder, which may not be a link.
- [ ] (core) The text is first written completely to a private temporary staging file in that folder.
- [ ] (core) It is then published under the requested name with a hard link, which fails if the name exists; the next candidates are name-2, name-3, and so on.
- [ ] (core) If hard links are not supported, the staged file is copied into a newly and exclusively created file, which also cannot overwrite.
- [ ] The staging file is removed afterwards; concurrent saves get different names.

**Errors or unsupported statements:** 

**Answer without retrieval:**

(none)

**Without retrieval, the model:** [ ] says it does not know  [ ] invents details  [ ] other: 

---
