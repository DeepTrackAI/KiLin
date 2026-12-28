"""Validate tutorial drafts in a disposable, process-local plugin store.

Run the structural check without importing a candidate Python package. Use
``--verify`` only after reviewing the draft; with a tool, the separate
``--trusted`` flag explicitly authorizes Python execution. The lifecycle
check stages, activates, exercises, and removes plugins in fresh processes.
No models are loaded. This is isolation from the normal plugin store, not
an operating-system security sandbox.

"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from unittest.mock import Mock

if TYPE_CHECKING:
    from kilin.project_type import ProjectType
    from kilin.tools import ToolResult

__all__ = ["main"]

ROOT = Path(__file__).resolve().parents[3]
TYPE_ID = "tutorial-research-notes"
CSV_TYPE_ID = "tutorial-research-notes-csv"
TOOL_ID = "tutorial_csv_stats"


def _child(
    phase: str, root: Path, candidate: Path, tool: Path | None,
) -> None:
    """Run one lifecycle phase in a fresh interpreter.

    Parameters
    ----------
    phase: str
        Structural check, stage, exercise, or removal check.
    root: pathlib.Path
        Temporary store and workspace parent shared by the child processes.
    candidate: pathlib.Path
        Project-type draft, outside the active store.
    tool: pathlib.Path | None
        Optional reviewed tool package.

    Raises
    ------
    RuntimeError
        If a child fails its checks.

    """
    env = dict(
        os.environ, PYTHONPATH=str(ROOT),
        KILIN_PLUGINS_DIR=str(root / "plugins"),
        KILIN_PREFERENCES_FILE=str(root / "preferences.json"),
        KILIN_WORKSPACES_DIR=str(root / "workspaces"),
        HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
        TRANSFORMERS_OFFLINE="1",
    )
    command = [sys.executable, "-B", str(Path(__file__).resolve()),
               "--phase", phase, "--root", str(root), str(candidate)]
    if tool is not None:
        command.extend(("--tool", str(tool)))
        if phase != "structure":
            command.append("--trusted")
    result = subprocess.run(
        command, cwd=root, env=env, capture_output=True, text=True,
        encoding="utf-8", timeout=180, check=False,
    )
    if result.stdout:
        print(result.stdout, end="")
    if result.returncode:
        raise RuntimeError(f"{phase}:\n{result.stderr}")


def _structure(candidate: Path, tool: Path | None) -> None:
    """Check the documented schemas without importing candidate Python.

    Parameters
    ----------
    candidate: pathlib.Path
        Project-type draft.
    tool: pathlib.Path | None
        Optional tool package.

    """
    from kilin import plugins

    info = plugins.validate_project_type(candidate, bind_tools=False)
    if info.error is not None or info.bound:
        raise ValueError(f"Project-type structure: {info.error or info}")
    print("Project-type structure: PASS")
    print("Required tools:", info.required_tools)
    if tool is not None:
        checked = plugins.validate_tool(tool)
        if checked.error is not None or checked.runtime_checked:
            raise ValueError(f"Tool structure: {checked.error or checked}")
        print("Tool structure: PASS (candidate Python not imported)")


def _stage(candidate: Path, tool: Path | None) -> None:
    """Queue reviewed drafts for activation in the next child.

    Parameters
    ----------
    candidate: pathlib.Path
        Validated project-type draft.
    tool: pathlib.Path | None
        Optional explicitly trusted tool package.

    """
    from kilin import plugins

    _structure(candidate, tool)
    if tool is not None:
        info = plugins.validate_tool(tool, trusted=True)
        assert info.available and info.runtime_checked, info
        assert info.api_version == 1, info
        print("Trusted validation: PASS", info.version)
        assert plugins.install_tool(tool, trusted=True).action == "install"
    assert plugins.install_project_type(candidate).action == "install"
    assert len(plugins.pending_changes()) == (2 if tool else 1)
    print("Queued reviewed drafts in the temporary store.")


def _unexpected(*args: object, **kwargs: object) -> None:
    """Reject any model, retrieval or writing service call in this test.

    Raises
    ------
    AssertionError
        Always: these services are forbidden in the deterministic trial.

    """
    raise AssertionError("Unexpected retrieval, model or output-write call")


def _check_routes(config: ProjectType, *, with_tool: bool) -> None:
    """Test the actual host's shortcut routing without a model.

    Parameters
    ----------
    config: kilin.project_type.ProjectType
        Activated project-type definition.
    with_tool: bool
        Whether to test the additional CSV shortcut.

    """
    from kilin.answering import route_question

    cases = {
        "Summarize the recorded evidence.": "evidence",
        "Propose testable hypotheses!": "hypotheses",
    }
    if with_tool:
        cases["Summarize CSV measurements.csv"] = "statistics"
    for question, expected in cases.items():
        # A None model is intentional: shortcuts must return before using it.
        decision = route_question(None, config, [], question)
        assert decision.intent == expected, decision
        assert decision.shortcut is not None, decision
        assert decision.standalone, decision
        print(f"Route: {question!r} -> {expected}")


def _check_tool(workspace: Path, config: ProjectType) -> None:
    """Exercise the bound tool through the public host execution contract.

    Parameters
    ----------
    workspace: pathlib.Path
        Disposable initialized workspace.
    config: kilin.project_type.ProjectType
        Activated definition with its CSV intent and validated settings.

    """
    from kilin.tools import (
        CodeGraph, ToolContext, ToolRequest, registered_tools, run_tool,
    )

    use = config.intents["statistics"].tool
    assert use is not None and use.name == TOOL_ID
    assert use.settings.max_rows == 1000
    tool = registered_tools()[TOOL_ID]
    assert tool.parse_settings({}, TOOL_ID).max_rows == 1000
    assert tool.parse_settings({"max_rows": 1}, TOOL_ID).max_rows == 1
    assert tool.parse_settings({"max_rows": 10000}, TOOL_ID).max_rows == 10000
    for data in ({"max_rows": True}, {"max_rows": 0},
                 {"max_rows": 10001}, {"max_rows": 1.5}, {"unknown": 1}):
        try:
            tool.parse_settings(data, TOOL_ID)
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError(f"Accepted invalid settings: {data}")
    context = ToolContext(
        project_root=workspace, chunks=(), graph=CodeGraph((), ()),
        rank=_unexpected, retrieval_count=1, unsearchable=lambda paths: [],
        source_files=dict, ask_router=_unexpected, ask_model=_unexpected,
        write=_unexpected, model_id="offline-tutorial", progress=Mock(),
        done=Mock(), confirm=None, trace=Mock(), trace_turn_id="tutorial",
        source_root=workspace / "sources", source_view=_unexpected,
    )
    folder = workspace / "outputs"
    folder.mkdir(exist_ok=True)
    fixture = Path(__file__).parent / "fixtures" / "measurements.csv"
    original = fixture.read_bytes()
    csv_path = folder / "measurements.csv"
    csv_path.write_bytes(original)

    def execute(question: str) -> ToolResult:
        """Run a request through the registered intent's tool.

        Parameters
        ----------
        question: str
            Exact user command, including deliberately invalid test inputs.

        Returns
        -------
        ToolResult
            Result returned through the host registry.

        """
        return run_tool(use, ToolRequest(question, question), context)

    result = execute("summarize csv measurements.csv")
    expected = {
        "filename": "measurements.csv", "sha256": sha256(original).hexdigest(),
        "count": 3, "mean": 2.0, "minimum": 1.0, "maximum": 3.0,
        "sample_std": 1.0,
    }
    assert result.summary == expected, result
    assert result.evidence == () and not result.streamed, result
    json.dumps(result.summary, allow_nan=False)
    assert execute("summarize csv measurements.csv").summary == expected

    (folder / "single.csv").write_bytes(b"value\n7\n")
    singleton = execute("summarize csv single.csv")
    assert singleton.summary["sample_std"] is None, singleton
    assert singleton.summary["count"] == 1, singleton
    invalid_files = {
        "empty.csv": b"value\n", "bad_header.csv": b"other\n1\n",
        "missing_value.csv": b"value\n\n", "two_columns.csv": b"value\n1,2\n",
        "nan.csv": b"value\nnan\n", "huge.csv": b"value\n1e101\n",
        "invalid_utf8.csv": b"value\n\xff\n", "bad_csv.csv": b'value\n"1\n',
        "too_many.csv": b"value\n" + b"1\n" * (use.settings.max_rows + 1),
        "too_large.csv": b"a" * (1024 * 1024 + 1),
    }
    for name, data in invalid_files.items():
        (folder / name).write_bytes(data)
    invalid_questions = [f"summarize csv {name}" for name in invalid_files]
    invalid_questions.extend((
        "summarize csv absent.csv", "summarize csv ../measurements.csv",
        f"summarize csv {csv_path}", "summarize csv sub/measurements.csv",
        "summarize csv measurements.csv.",
    ))
    # Symlink creation may be disallowed by Windows account policy.
    alias = folder / "alias.csv"
    try:
        alias.symlink_to(csv_path)
    except (OSError, NotImplementedError):
        print("Symlink rejection check skipped: creation unavailable.")
    else:
        invalid_questions.append("summarize csv alias.csv")
    before = {path.name for path in folder.iterdir()}
    for question in invalid_questions:
        rejected = execute(question)
        assert rejected.summary == {"status": "incomplete"}, rejected
        assert rejected.evidence == (), rejected
    assert {path.name for path in folder.iterdir()} == before
    assert csv_path.read_bytes() == original
    print("CSV execution, settings, rejection and repeat checks: PASS")
    print("Expected summary:", expected)


def _exercise(root: Path, candidate: Path, tool: Path | None) -> None:
    """Verify binding, routes, execution and deferred removal.

    Parameters
    ----------
    root: pathlib.Path
        Temporary store and workspace parent.
    candidate: pathlib.Path
        Installed project-type draft.
    tool: pathlib.Path | None
        Optional installed tool package.

    """
    import kilin
    from kilin import plugins

    assert candidate.stem in kilin.project_type_ids()
    assert not plugins.pending_changes()
    info = plugins.validate_project_type(candidate)
    assert info.available and info.bound, info
    assert info.required_tools == ((TOOL_ID,) if tool else ()), info
    config = kilin.project_type(candidate.stem)
    organization = config.source_organization
    assert set(organization.roles) == {"notes", "data", "supporting"}
    assert organization.default_role == "notes"
    assert organization.relation_ids == ("attached_to", "related_to")
    assert not organization.automatic_rules
    for intent in config.intents.values():
        expected = ("attached_to",) if intent.tool is None else ()
        assert tuple(intent.related_evidence) == expected, intent
        assert not intent.related_lookup, intent
    print("Source organization:", organization.default_role)
    _check_routes(config, with_tool=tool is not None)
    workspace = root / "workspace"
    kilin.initialize_project(workspace, candidate.stem)
    if tool is not None:
        _check_tool(workspace, config)
    assert plugins.uninstall_project_type(candidate.stem).action == "remove"
    if tool is not None:
        assert plugins.uninstall_tool(tool.name).action == "remove"
    assert candidate.stem in kilin.project_type_ids()
    print("Removal queued; current catalog remains unchanged.")


def _removed(root: Path, candidate: Path, tool: Path | None) -> None:
    """Confirm removal activation leaves workspace data intact.

    Parameters
    ----------
    root: pathlib.Path
        Temporary store and workspace parent.
    candidate: pathlib.Path
        Removed project-type draft.
    tool: pathlib.Path | None
        Optional removed tool package.

    """
    import kilin
    from kilin import plugins
    from kilin.tools import registered_tools

    assert candidate.stem not in kilin.project_type_ids()
    assert not plugins.pending_changes()
    assert not plugins.list_installed_plugins()
    assert (root / "workspace" / "profile.ini").is_file()
    if tool is not None:
        assert tool.name not in registered_tools()
        original = root / "workspace" / "outputs" / "measurements.csv"
        fixture = Path(__file__).parent / "fixtures" / "measurements.csv"
        assert original.read_bytes() == fixture.read_bytes()
    print("Removal and workspace preservation: PASS")


def main() -> None:
    """Run a structural check or an explicitly authorized offline trial."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--tool", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--trusted", action="store_true")
    parser.add_argument("--phase", choices=("structure", "stage", "exercise",
                                            "removed"))
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    candidate = args.candidate.resolve()
    tool = args.tool.resolve() if args.tool is not None else None
    if args.phase is not None:
        # Child dispatch is private to the runner; verify its store override.
        root = args.root.resolve() if args.root is not None else None
        if (root is None or os.environ.get("KILIN_PLUGINS_DIR")
                != str(root / "plugins")):
            parser.error("The child requires its isolated plugin directory.")
        if tool is not None and args.phase != "structure" and not args.trusted:
            parser.error("The tool trial requires explicit trust.")
        if args.phase == "structure":
            _structure(candidate, tool)
        elif args.phase == "stage":
            _stage(candidate, tool)
        elif args.phase == "exercise":
            _exercise(root, candidate, tool)
        else:
            _removed(root, candidate, tool)
        return
    if args.verify:
        expected = CSV_TYPE_ID if tool is not None else TYPE_ID
        if candidate.stem != expected or (tool and tool.name != TOOL_ID):
            parser.error("Verification requires the tutorial IDs.")
        if tool is not None and not args.trusted:
            parser.error("Review the Python package, then pass --trusted.")
    phases = (
        ("stage", "exercise", "removed") if args.verify else ("structure",)
    )
    with TemporaryDirectory(prefix="kilin-llm-tutorial-") as temporary:
        root = Path(temporary).resolve()
        for phase in phases:
            _child(phase, root, candidate, tool)
    print("Tutorial draft verification: PASS" if args.verify
          else "Structural verification: PASS")


if __name__ == "__main__":
    main()
