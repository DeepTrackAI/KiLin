"""Steps and checks that the recipes of a suite have in common.

A recipe is the notebook that records one experiment. It talks to KíLín
through ``generation.Recorder``. The functions here are the steps that many
recipes need, such as a chat with a name or a role for a document, and checks
of what must hold whatever the models write. A check that fails stops the
recording. What depends on a model is noted instead, for people to read.

Key Features
------------
- Every step is a command of KíLín's engine, so it becomes part of the
  recording and can be replayed.
- Checks read the saved settings, the trace and the files, not the answers.
- Notes that begin with ``REVIEW:`` name what a run did not show.

Module Structure
----------------
- ``new_chat``

    Begin a chat with a name.

- ``inspect_organization``, ``edit_organization``, ``reconcile_organization``

    Roles of documents and relations between them; ``role`` and ``relation``
    describe one change.

- ``accept_prompts``, ``note_prompts``

    Accept what a tool asks before it starts, and list it afterwards.

- ``ask_report``, ``check_report``

    Ask for a report, and check its files.

- ``source_hashes``, ``assert_profile``

    The files and the saved settings of the project.

- ``answer_call``, ``check_call_settings``, ``check_router_calls``

    The recorded model calls and their settings.

- ``model_settings_request``, ``context_budget_probe``,
  ``check_generation_defaults``

    The settings editor for a model, and the settings that a model brings.

Examples
--------
>>> from kilin.system_testing.recipe_support import relation
>>> edit = relation("supplement.md", "paper.md", "supplement_to")
>>> edit["action"], edit["relation"]
('link', 'supplement_to')

"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kilin._paths import is_linked

if TYPE_CHECKING:
    from kilin.llm import LLM

    from .generation import Recorder
    from .timeline import TimelineOperation
    from .traces import TraceEvent

__all__ = [
    "accept_prompts", "answer_call", "ask_report", "assert_profile",
    "check_call_settings", "check_generation_defaults", "check_report",
    "check_router_calls", "context_budget_probe", "edit_organization",
    "inspect_organization", "model_settings_request", "new_chat",
    "note_prompts", "reconcile_organization", "relation", "role",
    "source_hashes",
]


def new_chat(recorder: Recorder, title: str) -> str:
    """Begin a chat with a name, with two recorded commands.

    Parameters
    ----------
    recorder: Recorder
        Recorder with an open project.
    title: str
        Name of the chat.

    Returns
    -------
    str
        Identity of the new chat.

    Raises
    ------
    RuntimeError
        If the new chat is not empty.

    """
    previous = recorder.active_id()
    recorder.call(recorder.engine.create_conversation,
                  expected="conversation_opened")
    identifier = recorder.active_id()
    if identifier == previous or recorder.engine.session.turns:
        raise RuntimeError("A new conversation did not start empty.")
    recorder.call(recorder.engine.rename_conversation, identifier, title,
                  expected="conversations")
    return identifier


def _organization(recorder: Recorder, operation: str,
                  **fields: Any) -> dict:
    """Send one command about the organization of the sources.

    Parameters
    ----------
    recorder: Recorder
        Recorder with an open project.
    operation: str
        Operation of the engine, such as ``inspect`` or ``apply``.
    **fields: Any
        Its further fields.

    Returns
    -------
    dict
        The answer to exactly this command.

    Raises
    ------
    RuntimeError
        If the answer is missing or reports an error.

    """
    recorder.request_id += 1
    request = {
        "operation": operation,
        "project": str(recorder.directory),
        "request_id": recorder.request_id,
        **fields,
    }
    recorder.call(recorder.engine.source_organization, request,
                  expected="source_organization")
    responses = [event for event in recorder.events
                 if event["event"] == "source_organization"
                 and event.get("request_id") == request["request_id"]]
    if len(responses) != 1:
        raise RuntimeError("Missing or duplicated semantic response.")
    response = responses[0]
    for field in ("error", "trace_error", "refresh_error"):
        if response.get(field):
            raise RuntimeError(f"{operation}: {response[field]}")
    return response


def inspect_organization(recorder: Recorder) -> dict:
    """Read the organization of the sources with one recorded command.

    Parameters
    ----------
    recorder: Recorder
        Recorder with an open project.

    Returns
    -------
    dict
        Roles, relations and revision, as the engine reports them.

    """
    return _organization(recorder, "inspect")["inspection"]


def edit_organization(recorder: Recorder, edits: tuple | list = (),
                      **options: Any) -> dict:
    """Change the organization of the sources, as the app does.

    These are three recorded commands: inspect, preview and apply.

    Parameters
    ----------
    recorder: Recorder
        Recorder with an open project.
    edits: tuple | list, optional
        Changes from ``role`` and ``relation``. Defaults to none.
    **options: Any
        Options of the preview, such as a declaration for the project.

    Returns
    -------
    dict
        The organization afterwards.

    """
    before = inspect_organization(recorder)
    preview = _organization(
        recorder, "preview", revision=before["revision"],
        sha256=before["sha256"], edits=list(edits), **options,
    )
    result = _organization(recorder, "apply",
                           preview_id=preview["preview_id"])
    return result["inspection"]


def reconcile_organization(recorder: Recorder) -> dict:
    """Let KíLín look for relations between the sources again.

    Parameters
    ----------
    recorder: Recorder
        Recorder with an open project.

    Returns
    -------
    dict
        The answer of the engine: the organization and what was found.

    """
    return _organization(recorder, "reconcile")


def role(path: str, value: str | None) -> dict:
    """Describe the change of a role.

    Parameters
    ----------
    path: str
        Source file, relative to the folder of the sources.
    value: str | None
        New role. None takes back what the user has set.

    Returns
    -------
    dict
        A change for ``edit_organization``.

    """
    return {"kind": "role", "path": path, "role": value}


def relation(source: str, target: str, kind: str = "attached_to",
             action: str = "link") -> dict:
    """Describe the change of a relation between two files.

    Parameters
    ----------
    source: str
        The dependent file, such as a supplement.
    target: str
        The file that it belongs to.
    kind: str, optional
        Kind of the relation. Defaults to ``attached_to``.
    action: str, optional
        ``link``, ``unlink`` or ``restore_suppression``. Defaults to
        ``link``.

    Returns
    -------
    dict
        A change for ``edit_organization``.

    """
    return {"kind": "relation", "source": source, "target": target,
            "relation": kind, "action": action}


def source_hashes(directory: Path) -> dict[str, str]:
    """Fingerprint the source files of a project.

    Parameters
    ----------
    directory: pathlib.Path
        Folder of the project.

    Returns
    -------
    dict[str, str]
        SHA-256 of each file by its path in the folder of the sources.

    """
    root = Path(directory) / "sources"
    return {
        path.relative_to(root).as_posix(): sha256(
            path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*")) if path.is_file()
    }


def _output_file(directory: Path, relative: Any) -> Path | None:
    """Find a file that a tool has written.

    Parameters
    ----------
    directory: pathlib.Path
        Folder of the project.
    relative: Any
        Path from the saved result of the tool. It is not trusted.

    Returns
    -------
    pathlib.Path | None
        The file. None if there is none, or if the path leaves the folder
        ``outputs`` or uses a link.

    """
    if not isinstance(relative, str):
        return None
    path = Path(relative)
    if (path.is_absolute() or len(path.parts) < 2
            or path.parts[0] != "outputs" or ".." in path.parts
            or "\\" in relative):
        return None
    location = Path(directory)
    for part in path.parts:
        location = location / part
        if is_linked(location):
            return None
    return location if location.is_file() else None


def check_report(recorder: Recorder, turn: Any, label: str,
                 template: str, tool: str = "generate_paper_summary") -> list:
    """Check a report, and that all earlier ones are still as they were.

    Parameters
    ----------
    recorder: Recorder
        Recorder with an open project. It keeps the list of the reports.
    turn: Any
        Turn that ``Recorder.ask`` returned.
    label: str
        Label of the question.
    template: str
        Name of the template that the report should have.
    tool: str, optional
        Tool that should write it. Defaults to ``generate_paper_summary``.

    Returns
    -------
    list[str]
        Notes for ``Recorder.coverage``. A report that is missing or not
        complete is something to review.

    Raises
    ------
    RuntimeError
        If an earlier report has changed, or if this one has its name.

    """
    from .generation import check_output

    previous = getattr(recorder, "_checked_report_files", {})
    for relative, digest in previous.items():
        path = _output_file(recorder.directory, relative)
        if (path is None or
                sha256(path.read_bytes()).hexdigest() != digest):
            raise RuntimeError(f"A prior output was changed: {relative}")
    summary = turn.parameters.get("tool")
    field = "report" if tool == "project_summary" else "saved"
    saved = summary.get(field) if isinstance(summary, dict) else None
    expected = saved if isinstance(saved, str) else "outputs/missing.md"
    notes = check_output(
        recorder.directory, summary, label=label, tool=tool, field=field,
        expected=expected, template=template, require_valid=True,
    )
    # Partial outputs remain useful evidence and must also be preserved.
    if isinstance(summary, dict) and summary.get("name") == tool:
        for relative in (saved, summary.get("saved_pdf")):
            path = _output_file(recorder.directory, relative)
            if path is None:
                continue
            if relative in previous:
                raise RuntimeError(
                    f"A new report reused an earlier path: {relative}"
                )
            previous[relative] = sha256(path.read_bytes()).hexdigest()
    recorder._checked_report_files = previous
    return notes


def accept_prompts(recorder: Recorder) -> None:
    """Accept every local plan and the first of several options.

    Use this only in a recipe whose questions reach a tool or not depending
    on the routing model, so that its prompts cannot be named in advance.
    The recorder still refuses a plan that leaves the computer. The choices
    are part of the recording, and a replay repeats them.

    Parameters
    ----------
    recorder: Recorder
        Recorder before its first command.

    """
    native = recorder.read_command

    def read_command() -> dict:
        """Name the pending answer, then let the recorder give it.

        Returns
        -------
        dict
            Answer for the engine.

        """
        kind, prompt = recorder.prompt or (None, {})
        if kind == "plan":
            recorder.plans.setdefault(prompt.get("tool"), "continue")
        elif kind == "choice" and prompt.get("options"):
            recorder.options.setdefault(prompt.get("question"),
                                        prompt["options"][0])
        return native()

    recorder.engine.read_command = read_command


def note_prompts(recorder: Recorder) -> list[str]:
    """List the plans and options that were accepted.

    Parameters
    ----------
    recorder: Recorder
        Closed recorder.

    Returns
    -------
    list[str]
        One note for each of them, with the label of its question.

    """
    notes = []
    for row in recorder.results:
        for kind, asked, answer in row["responses"]:
            text = " ".join(str(asked).split())[:90]
            notes.append(f'{row["id"]}: {kind} "{text}" was answered '
                         f'with "{answer}".')
    return notes


def assert_profile(recorder: Recorder, nonthinking: float, thinking: float,
                   mode: bool, limit: int | None) -> None:
    """Require certain saved settings of the project.

    Parameters
    ----------
    recorder: Recorder
        Recorder with an open project.
    nonthinking: float
        Temperature without thinking.
    thinking: float
        Temperature with thinking.
    mode: bool
        Whether thinking is on.
    limit: int | None
        Most tokens of an answer. None stands for Auto.

    Raises
    ------
    RuntimeError
        If one of them differs.

    """
    profile = recorder.engine.session.project.profile
    actual = (profile.temperature, profile.thinking_temperature,
              profile.thinking, profile.max_new_tokens)
    if actual != (nonthinking, thinking, mode, limit):
        raise RuntimeError(f"Unexpected saved generation settings: {actual}")


def answer_call(
    operation: TimelineOperation,
) -> tuple[TraceEvent, TraceEvent]:
    """Find the model call that wrote a direct answer.

    Parameters
    ----------
    operation: TimelineOperation
        Validated question.

    Returns
    -------
    tuple[TraceEvent, TraceEvent]
        Its input and its output, not those of the routing or of a title.

    Raises
    ------
    RuntimeError
        If there is not exactly one.

    """
    prepared = operation.matching("generation.input.prepared")
    if len(prepared) != 1:
        raise RuntimeError("Expected one ordinary answer preparation.")
    candidates = [event for event in operation.matching("llm.call.input")
                  if event.sequence > prepared[0].sequence
                  and event.details.get("generation_provenance", {}).get(
                      "inherit_sampling") is True]
    if len(candidates) != 1:
        raise RuntimeError("Expected one ordinary inherited answer call.")
    event = candidates[0]
    call_id = event.details["call_id"]
    outputs = [output for output in operation.matching("llm.call.output")
               if output.details.get("call_id") == call_id
               and output.sequence > event.sequence]
    if len(outputs) != 1:
        raise RuntimeError("Missing or duplicated ordinary call output.")
    return event, outputs[0]


def check_call_settings(data: dict, *, thinking: bool, temperature: float,
                        overrides: dict | None = None,
                        standard: float | None = None) -> None:
    """Check the settings with which a model was called.

    The recipe states what it expects. It is not calculated again with the
    code that is being tested.

    Parameters
    ----------
    data: dict
        Recorded input of the call.
    thinking: bool
        Whether thinking should be on.
    temperature: float
        Temperature that the backend should get.
    overrides: dict | None, optional
        Exactly the settings that the project has saved for this model and
        mode. Defaults to None, which checks only thinking and temperature,
        for example of the routing.
    standard: float | None, optional
        Temperature of the project from which that of the model follows.
        Defaults to None, which does not check it.

    Raises
    ------
    RuntimeError
        If a setting differs, or if one reached the backend that has no
        effect there.

    """
    applied = data["generation"]
    resolved = data["resolved_generation"]
    provenance = data["generation_provenance"]
    if (data["thinking"] is not thinking
            or resolved["thinking"] is not thinking
            or applied["temperature"] != temperature
            or resolved["temperature"] != temperature
            or applied["sampling"] is not (temperature > 0)):
        raise RuntimeError("Unexpected effective generation settings.")
    if standard is not None and (
            provenance.get("standard_temperature") != standard):
        raise RuntimeError("Wrong project temperature for requested mode.")
    if overrides is None:
        return
    if (provenance.get("sampling_mode") is not thinking
            or provenance.get("inherit_sampling") is not True
            or set(provenance.get("saved_override_keys", ())) !=
            set(overrides)):
        raise RuntimeError("Wrong saved sampling record for this model/mode.")
    if (provenance.get("native_temperature_override") !=
            overrides.get("native_temperature")):
        raise RuntimeError("Unexpected native-temperature override.")
    if "native_temperature" in overrides and (
            provenance["sources"].get("temperature") != "project_override"):
        raise RuntimeError("Missing native-temperature override provenance.")
    for key, value in overrides.items():
        if key == "native_temperature":
            continue
        if (resolved.get(key) != value or
                provenance["sources"].get(key) != "project_override"):
            raise RuntimeError(f"Missing resolved override: {key}")
        if key in ("top_p", "top_k", "min_p", "seed"):
            # These recipes set nonneutral filters, except for greedy calls.
            active = temperature > 0 and value is not None
            if key == "top_p":
                active = active and value != 1 and not (
                    data["backend"] == "mlx" and value == 0)
            elif key != "seed":
                active = active and value != 0
        elif key.endswith("_context_size"):
            penalty = key.replace("_context_size", "_penalty")
            neutral = (None, 0, 1) if penalty == "repetition_penalty" else (
                None, 0)
            active = resolved.get(penalty) not in neutral
        elif key.endswith("_penalty"):
            neutral = (None, 0, 1) if key == "repetition_penalty" else (
                None, 0)
            active = value not in neutral
        else:
            raise RuntimeError(f"Unhandled recipe sampling check: {key}")
        if ((active and applied.get(key) != value)
                or (not active and key in applied)):
            raise RuntimeError(f"Wrong native parameter activation: {key}")


def check_router_calls(
    recorder: Recorder, operations: Iterable[TimelineOperation],
) -> None:
    """Check that the routing does not use the settings of the answers.

    Parameters
    ----------
    recorder: Recorder
        Closed recorder. It gets a note about how many calls were checked.
    operations: Iterable[TimelineOperation]
        Validated questions.

    Raises
    ------
    RuntimeError
        If a call of the routing has a setting of the project.

    """
    count = 0
    for op in operations:
        starts = op.matching("intent.classification.started")
        ends = op.matching("intent.classification.completed")
        for event in op.matching("llm.call.input"):
            if not any(start.sequence < event.sequence < end.sequence
                       for start in starts for end in ends):
                continue
            data = event.details
            provenance = data["generation_provenance"]
            if (provenance.get("inherit_sampling") is not False
                    or "project_override" in provenance["sources"].values()):
                raise RuntimeError(
                    "Router inherited answer sampling settings.")
            check_call_settings(data, thinking=False, temperature=0.)
            count += 1
    if count:
        recorder.coverage.append(
            f"Independent router calls checked: {count}."
        )
    else:
        recorder.coverage.append("REVIEW: No native router call observed.")


def model_settings_request(recorder: Recorder, model: str, backend: str,
                           thinking: bool, *, operation: str = "inspect",
                           **fields: Any) -> dict:
    """Read or save the settings of a model, as its editor in the app does.

    Parameters
    ----------
    recorder: Recorder
        Recorder with an open project.
    model: str
        Model whose settings are edited. It need not be the active one.
    backend: str
        Its backend.
    thinking: bool
        Whether the settings for thinking are meant.
    operation: str, optional
        ``inspect`` or ``save``. Defaults to ``inspect``.
    **fields: Any
        For ``save``, the revision and the changes.

    Returns
    -------
    dict
        The answer to exactly this command.

    Raises
    ------
    RuntimeError
        If the command failed, or if it changed the active model or the
        settings of the project.

    """
    session = recorder.engine.session
    chat = session.chat_session
    runtime = chat.llm
    profile = session.project.profile.answer_settings()
    recorder.request_id += 1
    request = {"project": str(recorder.directory),
               "request_id": recorder.request_id, "model_id": model,
               "backend": backend, "thinking": thinking,
               "operation": operation, **fields}
    recorder.call(recorder.engine.model_generation_settings, request,
                  expected="model_generation_settings")
    matches = [event for event in recorder.events
               if event["event"] == "model_generation_settings" and all(
                   event.get(key) == request[key] for key in (
                       "project", "request_id", "model_id", "backend",
                       "thinking", "operation"))]
    if len(matches) != 1:
        raise RuntimeError("Missing or duplicated model settings response.")
    response = matches[0]
    if response.get("error") or response.get("saved") is not (
            operation == "save"):
        raise RuntimeError(f"Unsuccessful model settings {operation}.")
    if (recorder.engine.session is not session or
            session.chat_session is not chat or chat.llm is not runtime or
            session.project.profile.answer_settings() != profile):
        raise RuntimeError("Model settings editor changed the active runtime.")
    return response


def context_budget_probe(llm: LLM) -> tuple[int | None, str]:
    """Compare how many tokens fit into a model with what it declares.

    Parameters
    ----------
    llm: LLM
        Loaded model.

    Returns
    -------
    tuple[int | None, str]
        Declared size of the context and the field that has it. None and
        KíLín's explanation if the model declares no size.

    Raises
    ------
    RuntimeError
        If KíLín calculates another size, or goes on when nothing is left.

    Notes
    -----
    The configuration of the loaded model is read directly, in the documented
    order of its fields, so that KíLín's own calculation is checked by
    something else. Nothing is generated. A limit above the size is accepted
    as a setting, not reduced.

    """

    def value(config: object, field: str) -> object:
        """Read a field of a configuration.

        Parameters
        ----------
        config: object
            Mapping or object of the backend.
        field: str
            Name of the field.

        Returns
        -------
        object
            Its value, or None.

        """
        if isinstance(config, Mapping):
            return config.get(field)
        return getattr(config, field, None)

    runtime = llm._runtime
    model = runtime.model
    if llm.backend == "mlx":
        configs = [("mlx_config", runtime.mlx_config),
                   ("model.args", getattr(model, "args", None))]
    else:
        configs = [("model.config", getattr(model, "config", None))]
    capacity, origin = None, ""
    for name, config in configs:
        candidates = [(f"{name}.text_config", value(config, "text_config")),
                      (name, config)]
        for path, candidate in candidates:
            for field in ("max_position_embeddings", "n_positions",
                          "max_seq_len", "max_sequence_length", "seq_length"):
                size = value(candidate, field)
                if (isinstance(size, int) and not isinstance(size, bool)
                        and size > 0):
                    capacity, origin = size, f"{path}.{field}"
                    break
            if capacity is not None:
                break
        if capacity is not None:
            break
    if capacity is None:
        try:
            runtime.remaining_context(0)
        except ValueError as error:
            if "explicit maximum output-token limit" not in str(error):
                raise
            # An explicit limit is the documented alternative to Auto.
            explicit = llm.settings.updated({"max_new_tokens": 8})
            llm.validate_generation(explicit)
            return None, str(error)
        raise RuntimeError("Auto accepted missing context metadata.")
    if (runtime.remaining_context(0) != capacity or
            runtime.remaining_context(capacity - 1) != 1):
        raise RuntimeError("Auto differs from declared context capacity.")
    for prompt in (capacity, capacity + 1):
        try:
            runtime.remaining_context(prompt)
        except ValueError as error:
            if "filled the model context" not in str(error):
                raise
        else:
            raise RuntimeError("Auto accepted an exhausted context.")
    excessive = llm.settings.updated({"max_new_tokens": capacity + 1})
    llm.validate_generation(excessive)
    if excessive.max_new_tokens != capacity + 1:
        raise RuntimeError("Explicit excessive allowance was clamped.")
    return capacity, origin


def check_generation_defaults(data: dict, output: dict, preview: dict, *,
                              model: str, backend: str, thinking: bool,
                              limit: int | None, capacity: int | None,
                              standard: float, completion: dict,
                              profile_recommendations: dict) -> None:
    """Compare a recorded answer with the settings that its model brings.

    Parameters
    ----------
    data: dict
        Recorded input of the call that wrote the answer.
    output: dict
        Its recorded output.
    preview: dict
        What the settings editor shows for this model and mode in a project
        without settings of its own for it.
    model: str
        Model that should have answered.
    backend: str
        Its backend.
    thinking: bool
        Whether thinking was asked for. A model can ignore that.
    limit: int | None
        Most tokens that were asked for. None stands for Auto.
    capacity: int | None
        Size of the context, from ``context_budget_probe``.
    standard: float
        Temperature of the project for this mode.
    completion: dict
        Whether the saved answer is complete.
    profile_recommendations: dict
        Settings that KíLín recommends for this model.

    Raises
    ------
    RuntimeError
        If the model, a setting, its origin or the number of tokens differs,
        or if an answer that was cut off counts as complete.

    Notes
    -----
    Editor and generation find the defaults with the same code, so their
    agreement does not prove that these are good. Which model answered, how
    many tokens were left and what reached the backend is checked
    independently of that.

    """
    provenance = data["generation_provenance"]
    capability = preview["thinking_capability"]
    mode = (True if capability == "always_thinking" else
            False if capability == "nonthinking_only" else thinking)
    if ((data["model_id"], data["backend"], output["model_id"]) !=
            (model, backend, model) or
            (preview["model_id"], preview["backend"], preview["thinking"]) !=
            (model, backend, mode) or preview["loaded"] is not True or
            preview["revision"] != data.get("resolved_revision") or
            any(preview[key] != provenance.get(key) for key in (
                "implementation", "selection_reason", "thinking_capability"))):
        raise RuntimeError("Wrong loaded model or behavior selection.")
    if (provenance.get("inherit_sampling") is not True or
            provenance.get("sampling_mode") is not mode or
            provenance.get("saved_override_keys") != [] or
            provenance.get("native_temperature_override") is not None or
            "project_override" in provenance["sources"].values() or
            preview["standard_temperature"] != standard or
            provenance.get("standard_temperature_source") != "project" or
            provenance["sources"].get("temperature") != "project"):
        raise RuntimeError("Default generation used unexpected overrides.")
    rows = {row["name"]: row for row in preview["parameters"]}
    if (len(rows) != len(preview["parameters"]) or
            "native_temperature" not in rows):
        raise RuntimeError("Missing or duplicated model preview parameter.")
    temperature = rows["native_temperature"]["effective"]
    check_call_settings(data, thinking=thinking, temperature=temperature,
                        standard=standard)
    requested = data["requested_generation"]
    resolved = data["resolved_generation"]
    applied = data["generation"]
    expected_rows = (resolved.keys() - {
        "thinking", "temperature", "max_new_tokens",
    }) | {"native_temperature"}
    if rows.keys() != expected_rows:
        raise RuntimeError("Model preview and resolved schema differ.")
    if (requested["thinking"] is not thinking or
            requested["temperature"] != temperature or
            requested["max_new_tokens"] != limit):
        raise RuntimeError("Requested generation differs from recipe.")
    prompt = data["input_token_count"]
    if type(prompt) is not int or prompt < 1:
        raise RuntimeError("Invalid actual prompt-token count.")
    if output["input_token_count"] != prompt:
        raise RuntimeError("Input and output token accounting differ.")
    if limit is None and (capacity is None or capacity <= prompt):
        raise RuntimeError("Auto lacks a usable remaining context.")
    budget = capacity - prompt if limit is None else limit
    if (type(resolved["max_new_tokens"]) is not int or
            resolved["max_new_tokens"] != budget or
            type(applied["max_new_tokens"]) is not int or
            applied["max_new_tokens"] != budget):
        raise RuntimeError("Resolved or applied token allowance differs.")
    for key, row in rows.items():
        if row.get("error") or row.get("overridden") or not row["supported"]:
            raise RuntimeError(f"Invalid inherited parameter: {key}")
        if key == "native_temperature":
            continue
        value = row["effective"]
        # Integer editor values are decimal strings for lossless transport.
        if row["kind"] == "integer" and value is not None:
            value = int(value)
        if key == "seed" and value is None and resolved.get(key) is not None:
            # KíLín gives every sampled answer a seed of its turn. That is no
            # model default, so the editor does not show it.
            if (type(resolved[key]) is not int or resolved[key] < 0
                    or temperature <= 0
                    or applied.get(key) != resolved[key]
                    or provenance["sources"].get(key) in (
                        None, "backend_default", "project_override")):
                raise RuntimeError("Unexpected or unused turn seed.")
            continue
        if key not in resolved or resolved[key] != value:
            raise RuntimeError(f"Wrong resolved default: {key}")
        if row["source"] in ("family_profile", "model_profile",
                             "backend_default", "model_native",
                             "loaded_native"):
            if provenance["sources"].get(key) != row["source"]:
                raise RuntimeError(f"Wrong default provenance: {key}")
        if row["source"] in ("family_profile", "model_profile"):
            if (row["effective"] != row["recommended"] or
                    key not in profile_recommendations or
                    value != profile_recommendations[key]):
                raise RuntimeError(f"Profile recommendation not used: {key}")
        if (key == "block_unrequested_cjk" or
                key.startswith("detect_repetition_")):
            # These safeguards depend on language/phase and reliable markers.
            continue
        if ((row["active"] and applied.get(key) != value) or
                (not row["active"] and key in applied)):
            raise RuntimeError(f"Wrong active default: {key}")
    if output.get("output_token_count_source") in (
            "generated_tokens", "generated_token_ids"):
        count = output["output_token_count"]
        if type(count) is not int or not 0 <= count <= budget:
            raise RuntimeError("Native token count exceeds the allowance.")
    reason = output.get("finish_reason")
    if reason in ("length", "repetition"):
        expected = "token_limit" if reason == "length" else "repetition"
        # What stands before a repetition is shown as a partial answer.
        allowed = (("incomplete",) if reason == "length"
                   else ("incomplete", "partial"))
        if (completion.get("status") not in allowed or
                completion.get("reason") != expected):
            raise RuntimeError("Native interruption was not kept incomplete.")
    if type(output.get("thinking_observed")) is not bool:
        raise RuntimeError("Missing observed thinking state.")


def _check_warning_report(summary: Mapping, directory: Path,
                          label: str) -> None:
    """Check a report that the user saved in spite of warnings.

    Parameters
    ----------
    summary: Mapping
        Saved result of the tool.
    directory: pathlib.Path
        Folder of the project.
    label: str
        Label of the question.

    Raises
    ------
    RuntimeError
        If it does not count as partial, or if one of its problems is not
        named in the report.

    """
    if (summary.get("name") != "generate_paper_summary"
            or summary.get("validation_override") is not True
            or summary.get("status") != "partial"
            or summary.get("reason") != "report_validation"
            or summary.get("valid") is not False):
        raise RuntimeError(f"{label}: approved report not marked partial "
                           "and invalid.")
    problems = summary.get("problems")
    if (not isinstance(problems, list) or not problems
            or not all(isinstance(problem, str) and problem.strip()
                       for problem in problems)):
        raise RuntimeError(f"{label}: approved report lost its warnings.")
    path = _output_file(directory, summary.get("saved"))
    if path is None or path.suffix != ".md":
        raise RuntimeError(f"{label}: approved Markdown report missing.")
    text = path.read_text(encoding="utf-8")
    if ("Validation warning:" not in text
            or any(problem not in text for problem in problems)):
        raise RuntimeError(f"{label}: saved report concealed warnings.")


def ask_report(recorder: Recorder, *args: Any,
               approve_warning: bool = False, **kwargs: Any) -> Any:
    """Ask for a report, and say whether it is saved in spite of warnings.

    KíLín asks what to do with a report that did not pass all its checks.
    Only a recipe that tests this approves it. Otherwise the recorder
    refuses, and the recording stops.

    Parameters
    ----------
    recorder: Recorder
        Recorder with an open project.
    *args: Any
        Label, question and further arguments of ``Recorder.ask``.
    approve_warning: bool, optional
        Whether to save the report. Defaults to False.
    **kwargs: Any
        Options of ``Recorder.ask``.

    Returns
    -------
    Any
        The new turn.

    Raises
    ------
    ValueError
        If ``approve_warning`` is neither True nor False.

    """
    if type(approve_warning) is not bool:
        raise ValueError("Report warning policy must be explicit.")
    previous: Callable[[], dict] = recorder.engine.read_command
    observed = False

    def read_command() -> dict:
        """Approve the warnings, or leave the answer to the recorder.

        Returns
        -------
        dict
            Answer for the engine.

        """
        nonlocal observed
        prompt = recorder.prompt
        if prompt is not None and prompt[0] == "choice":
            question = prompt[1].get("question", "")
            options = prompt[1].get("options")
            if (isinstance(question, str)
                    and question.startswith(
                        "The report has the following validation warnings:"
                        "\n\n")
                    and question.endswith(
                        "\n\nSave the report despite these warnings?")
                    and list(options or ()) == ["Save report anyway"]):
                if approve_warning:
                    observed = True
                    recorder.options[question] = "Save report anyway"
                else:
                    # Even a stale scripted option must not approve a
                    # warning outside the dedicated approval scenario.
                    recorder.options.pop(question, None)
        return previous()

    recorder.engine.read_command = read_command
    try:
        turn = recorder.ask(*args, **kwargs)
    finally:
        recorder.engine.read_command = previous
    label = args[0]
    if observed:
        summary = turn.parameters.get("tool") or {}
        _check_warning_report(summary, recorder.directory, label)
        recorder.coverage.append(
            f"{label}: validation warning explicitly approved; "
            "partial report and warnings preserved."
        )
    elif approve_warning:
        recorder.coverage.append(
            f"REVIEW: {label}: expected approvable warning not exercised."
        )
    return turn
