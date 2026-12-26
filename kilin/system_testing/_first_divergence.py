"""Locate the first observed difference in an aligned system-test replay.

The diagnostic reuses the recorded comparison observations, including
plugin provenance. It neither infers causality nor treats unavailable
observations as equal.

Key Features
------------
- Locate observed differences in the original recording's sequence order.
- Identify changed recorded plugin identities at their observed boundaries.
- Keep unavailable observations and unlocalized differences explicit.
- Identify later changed questions without asserting causal relationships.

Module Structure
----------------
- ``_sequence`` locates one event occurrence in a recorded operation.
- ``operation_divergence`` compares observations within aligned operations.
- ``first_divergence`` summarizes the earliest located difference and
  subsequent changed questions across the comparison.

Examples
--------
>>> from kilin.system_testing._first_divergence import first_divergence
>>> first_divergence([], "partial")["status"]
'unavailable'
>>> first_divergence([], "complete")["first"] is None
True

"""

__all__ = []


def _sequence(operation, event_type, occurrence=1):
    """Return the sequence of a recorded event occurrence, if available.

    Parameters
    ----------
    operation: TimelineOperation
        Recorded operation containing the candidate events.
    event_type: str
        Type of event to locate.
    occurrence: int, optional
        One-based occurrence among matching events. Defaults to one.

    Returns
    -------
    int or None
        Recorded event sequence, or None when the occurrence is absent.

    """
    events = operation.matching(event_type)
    if 0 < occurrence <= len(events):
        return events[occurrence - 1].sequence
    return None


def operation_divergence(row, original, replayed):
    """Locate comparable differences within one aligned operation.

    Parameters
    ----------
    row : dict
        Existing operation comparison, including plugin identities, model calls
        and context.
    original: TimelineOperation
        Aligned operation from the original recording.
    replayed: TimelineOperation
        Corresponding replayed operation, in its own sequence namespace.

    Returns
    -------
    dict
        Earliest observed difference in original event order, unlocalized
        differences, and the number of unavailable observations. A sequence
        in one recording is never compared numerically with the other.

    """
    differences = []
    unavailable = 0

    def observe(equal, category, stage, a, b, detail=None):
        """Retain differences and count unavailable observations.

        Parameters
        ----------
        equal: bool or None
            Comparison result; None indicates an unavailable observation.
        category: str
            Diagnostic classification of an observed difference.
        stage: str
            Recorded event or model-call stage associated with the result.
        a: int or None
            Sequence in the original recording, if known.
        b: int or None
            Corresponding sequence in the replayed recording, if known.
        detail: str or int or None, optional
            Comparison field, occurrence number, or explanatory detail.

        """
        nonlocal unavailable
        if equal is None:
            unavailable += 1
        elif equal is False:
            differences.append({
                "category": category, "stage": stage,
                "original_sequence": a, "replayed_sequence": b,
                "detail": detail,
            })

    def event(equal, category, stage, occurrence=1, detail=None):
        """Locate a difference at its recorded event occurrence.

        Parameters
        ----------
        equal: bool or None
            Comparison result; None indicates an unavailable observation.
        category: str
            Diagnostic classification of an observed difference.
        stage: str
            Event type used to locate the observation in both recordings.
        occurrence: int, optional
            One-based occurrence among matching events. Defaults to one.
        detail: str or int or None, optional
            Comparison field, occurrence number, or explanatory detail.

        """
        observe(equal, category, stage,
                _sequence(original, stage, occurrence),
                _sequence(replayed, stage, occurrence), detail)

    for difference in row.get("settings_differences", []):
        field = difference.get("field", "")
        for prefix, stage in (
            ("configuration", "gui.project.configuration.effective"),
            ("question.resolved", "gui.question.settings.resolved"),
            ("question.effective", "turn.settings.snapshot"),
        ):
            if field == prefix or field.startswith(prefix + "."):
                event(False, "effective_settings", stage, detail=field)
                break

    # Plugin observations are paired by scope, kind and name, not merely
    # by the ordinal of their event type. Use their captured sequences.
    # A missing or invalid identity cannot establish an implementation
    # change; a one-sided observation may instead reflect changed routing.
    plugin_stages = {
        "open": "gui.project.configuration.effective",
        "turn": "turn.settings.snapshot",
        "execution": "tool.run.started",
    }
    for item in row.get("plugin_provenance", []):
        equal = {"equal": True, "changed": False}.get(item["status"])
        observe(equal, "plugin_identity", plugin_stages[item["scope"]],
                (item["original"] or {}).get("sequence"),
                (item["replayed"] or {}).get("sequence"),
                f"{item['kind']}: {item['name']}")

    for item in row.get("source_organization", []):
        observe(item["equal"], "source_organization", item["event_type"],
                (item["original"] or {}).get("sequence"),
                (item["replayed"] or {}).get("sequence"), item["occurrence"])

    for item in row.get("context", []):
        stage = item["event_type"]
        fields = ["identity_equal", "fingerprints_equal",
                  "priorities_equal", "historical_lookup_equal",
                  "enabled_equal"]
        # Floating-point scores alone are not changes in selected context.
        for field in fields:
            if field in item:
                event(item[field], "context", stage, item["occurrence"],
                      field)
    for item in row.get("rankings", []):
        a, b = item.get("original"), item.get("replayed")
        equal = a == b if a is not None and b is not None else None
        event(equal, "retrieval_ranking", item["event_type"],
              item["occurrence"])

    calls = row.get("model_calls")
    if calls is None:
        unavailable += 1
    for call in calls or []:
        a, b = call.get("original"), call.get("replayed")
        stage = call["stage"]
        if a is None or b is None:
            observe(False, "unmatched_model_call", stage,
                    (a or {}).get("input_sequence"),
                    (b or {}).get("input_sequence"), call["occurrence"])
            unavailable += 1
            continue
        flags = call.get("inference", {})
        for field, category in (("model_equal", "model_identity"),
                                ("settings_equal", "model_settings"),
                                ("rendered_prompt_equal", "model_prompt"),
                                ("input_token_count_equal", "input_tokens")):
            detail = field
            if (field == "rendered_prompt_equal" and
                    flags.get("normalized_structured_prompt_equal") is True):
                detail = "normalized structured prompts equal"
            observe(flags.get(field), category, stage,
                    a.get("input_sequence"), b.get("input_sequence"), detail)
        category = flags.get("conditional_category")
        output = {
            "zero_temperature": "zero_temperature_output",
            "nonzero_temperature": "nonzero_temperature_output",
        }.get(category, "output_with_unverified_or_changed_inputs")
        observe(flags.get("output_equal"), output, stage,
                a.get("output_sequence"), b.get("output_sequence"))
        observe(flags.get("finish_reason_equal"), "finish_reason", stage,
                a.get("output_sequence"), b.get("output_sequence"))

    regeneration = row.get("regeneration")
    if regeneration is not None:
        event(regeneration["equal"], "regeneration",
              "turn.regeneration.started")
    question = row.get("question")
    if question is not None:
        for field, stage in (("intent", "intent.classification.decided"),
                             ("retrieval_mode", "retrieval.plan")):
            pair = question.get(field, {})
            a, b = pair.get("original"), pair.get("replayed")
            equal = a == b if a is not None and b is not None else None
            event(equal, field, stage)
        evidence = question.get("evidence") or {}
        a, b = evidence.get("original"), evidence.get("replayed")
        equal = a == b if a is not None and b is not None else None
        event(equal, "evidence", "evidence.finalized")
        tool = question.get("tool_comparison") or {}
        if tool:
            event(tool.get("functional_equal"), "tool_result",
                  "gui.question.saved")
        event((question.get("answer") or {}).get("normalized_equal"),
              "saved_answer", "gui.question.saved")

    located = [item for item in differences
               if item["original_sequence"] is not None]
    unlocalized = [item for item in differences
                   if item["original_sequence"] is None]
    first = min(located, key=lambda item: item["original_sequence"],
                default=None)
    return {"first": first, "unlocalized": unlocalized,
            "unavailable_observations": unavailable}


def first_divergence(operations, alignment):
    """Summarize the earliest observed difference across aligned operations.

    Parameters
    ----------
    operations : list of dict
        Aligned operation comparisons in original command order.
    alignment : str
        Workspace alignment status.

    Returns
    -------
    dict
        Earliest located observation and later changed question numbers.
        Unlocalized differences and missing coverage remain explicit.

    Notes
    -----
    Later changes may be downstream effects, but the diagnostic does not
    establish that relationship. It does not inspect unmatched commands,
    generated titles outside commands, timing, or final file inventories.

    """
    first = None
    later = []
    question_number = 0
    unlocalized = 0
    unavailable = 0
    for row in operations:
        is_question = isinstance(row.get("question"), dict)
        question_number += int(is_question)
        diagnostic = row.get("divergence")
        if diagnostic is None:
            unavailable += 1
            continue
        unlocalized += len(diagnostic["unlocalized"])
        unavailable += diagnostic["unavailable_observations"]
        item = diagnostic["first"]
        if item is not None and first is None:
            first = {**item, "operation_sequence": row["original_sequence"],
                     "question_number": question_number if is_question
                     else None}
        elif is_question and (item is not None or diagnostic["unlocalized"]):
            later.append(question_number)
    if first is not None or unlocalized:
        status = "observed"
    elif unavailable or alignment != "complete":
        status = "unavailable"
    else:
        status = "not_observed"
    return {"status": status, "alignment": alignment, "first": first,
            "later_changed_questions": later,
            "unlocalized_differences": unlocalized,
            "unavailable_observations": unavailable}
