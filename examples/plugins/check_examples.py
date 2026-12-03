"""Exercise the authoring examples in disposable, independent runtimes.

Run with an installed KíLín interpreter, with no models or GUI. A parent
copies the reviewed examples and starts a fresh process for every activation
boundary; it never touches the user's plugin store or workspace.

"""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from unittest.mock import Mock


EXAMPLES = Path(__file__).resolve().parent
TOOLS = ("repeat_question", "source_note", "word_count")
TYPES = ("repetition", "source-notes", "output-word-count")


def _child(phase: str, root: Path) -> None:
    """Run a phase outside the checkout with a private plugin store.

    Parameters
    ----------
    phase: str
        Lifecycle phase dispatched by this script in the child.
    root: pathlib.Path
        Temporary root shared by the independent processes.

    """

    options = ["-I"] if sys.flags.isolated else []
    env = dict(os.environ, KILIN_PLUGINS_DIR=str(root / "plugins"),
               KILIN_PREFERENCES_FILE=str(root / "preferences.json"),
               KILIN_WORKSPACES_DIR=str(root / "workspaces"),
               HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    result = subprocess.run(
        [sys.executable, *options, "-B", str(Path(__file__).resolve()),
         phase, str(root)],
        cwd=root, env=env, capture_output=True, text=True, encoding="utf-8",
        timeout=120, check=False,
    )
    if result.returncode:
        raise RuntimeError(f"{phase}:\n{result.stdout}\n{result.stderr}")


def _stage(root: Path) -> None:
    """Validate complete source drafts and queue their installation."""

    from kilin import plugins

    for name in TOOLS:
        path = root / "drafts" / "tools" / name
        structural = plugins.validate_tool(path)
        assert structural.error is None, structural
        assert not structural.runtime_checked
        verified = plugins.validate_tool(path, trusted=True)
        assert verified.available and verified.runtime_checked, verified
        assert verified.api_version == 1 and verified.version == "0.1.0"
        change = plugins.install_tool(path, trusted=True)
        assert change.sha256 == verified.sha256, change
    for name in TYPES:
        path = root / "drafts" / "project_types" / (name + ".json")
        checked = plugins.validate_project_type(path, bind_tools=False)
        assert checked.error is None and not checked.bound, checked
        assert plugins.install_project_type(path).action == "install"
    assert len(plugins.pending_changes()) == 6
    assert not plugins.list_installed_plugins()


def _context(root: Path, chunks=(), inventory=None, choose=None):
    """Provide controlled host services and forbid all model calls."""

    from hashlib import sha256
    from kilin import open_project, inspect_source_manifest
    from kilin.tools import (
        CodeGraph, ToolContext, ToolSourceServices, SourceInventory,
        SourceFileState, resolve_source_view, read_source_bytes,
    )

    def unused(*args, **kwargs):
        """Reject calls not required by these deterministic examples."""
        raise AssertionError("Unexpected retrieval or model call")

    # A controlled host implements the same public resolver contract as RAG.
    # Inventory-only examples intentionally leave unrelated services unused.
    def bind(policy, scope):
        """Resolve selected physical identities without model services."""
        project = open_project(root)
        inspection = inspect_source_manifest(project)
        states = SourceInventory(tuple(
            SourceFileState(path, sha256((project.source / path)
                                       .read_bytes()).hexdigest(),
                            any(c.path == path for c in chunks))
            for path in inventory or {}
        ), "a" * 64)
        view = resolve_source_view(inspection, states, policy, scope)
        allowed = set(view.lookup if policy.purpose == "lookup"
                      else view.evidence)
        return ToolSourceServices(
            view, tuple(c for c in chunks if c.path in allowed),
            unused, unused, unused,
            lambda path: read_source_bytes(root, project.source, view, path),
            lambda: None,
        )

    return ToolContext(
        project_root=root, chunks=chunks, graph=CodeGraph((), ()),
        rank=unused, retrieval_count=1, unsearchable=lambda paths: [],
        source_files=lambda: dict(inventory or {}), ask_router=unused,
        ask_model=unused, write=unused, model_id="deterministic-test",
        progress=Mock(), done=Mock(), confirm=None, trace=Mock(),
        trace_turn_id="example-turn", choose=choose,
        source_root=root / "sources", source_view=bind,
    )


def _repeat(expected: str) -> None:
    """Execute the currently registered repetition plugin."""

    import kilin
    from kilin.tools import ToolRequest, run_tool

    use = kilin.project_type("repetition").intents["repeat"].tool
    result = run_tool(use, ToolRequest("hello", "hello"), None)
    assert result.answer == expected, result
    assert result.evidence == () and result.summary == {"count": 2}


def _notes(root: Path) -> None:
    """Verify settings, exact evidence, resource copying and choice records."""

    import kilin
    from kilin.tool_settings import save_tool_settings, with_project_settings
    from kilin.tools import Chunk, ToolRequest, run_tool

    workspace = root / "notes"
    kilin.initialize_project(workspace, "source-notes")
    guide = workspace / "templates/source_note/source_note_guide.md"
    original = (EXAMPLES / "tools/source_note/templates/source_note_guide.md")
    assert guide.read_bytes() == original.read_bytes()
    guide.write_text("User-edited guide.\n", encoding="utf-8")
    chunks = tuple(
        Chunk(name, Path(name), text, 1, 1, "text", None, None)
        for name, text in (("b.txt", "Exact second excerpt."),
                           ("a.txt", "Exact first excerpt."),
                           ("stale.txt", "Unselected stale excerpt."))
    )
    inventory = {chunk.path: len(chunk.text) for chunk in chunks[:2]}
    for chunk in chunks[:2]:
        (workspace / "sources" / chunk.path).write_text(
            chunk.text, encoding="utf-8"
        )
    project = kilin.open_project(workspace)
    kilin.apply_source_manifest(
        project, kilin.preview_source_manifest(project),
    )
    choose = Mock(return_value=1)
    context = _context(workspace, chunks, inventory, choose)
    use = kilin.project_type("source-notes").intents["note"].tool
    assert use.settings.max_options == 3
    assert kilin.get_tool_settings_info("source_note")["max_options"]
    request = ToolRequest("Save a note", "Save a note")
    result = run_tool(use, request, context)
    choose.assert_called_once_with("Which source should I excerpt?",
                                   ("a.txt", "b.txt"))
    assert result.evidence[0]["path"] == Path("b.txt")
    assert result.evidence[0]["text"] == chunks[0].text
    assert result.evidence[0]["start_line"] == 1
    assert result.evidence[0]["end_line"] == 1
    saved = workspace / result.summary["saved"]
    first_bytes = saved.read_bytes()
    assert chunks[0].text in saved.read_text(encoding="utf-8")
    assert b"stale" not in first_bytes
    events = {call.args[0]: call.kwargs["data"]
              for call in context.trace.emit.call_args_list}
    proposed = events["tool.choice.proposed"]
    decided = events["tool.choice.decided"]
    assert proposed["interaction_id"] == decided["interaction_id"]
    assert decided["selected_option"] == "b.txt"
    assert decided["asked"]
    again = run_tool(use, request, context)
    assert again.summary["saved"] != result.summary["saved"]
    assert saved.read_bytes() == first_bytes
    before = set((workspace / "outputs").iterdir())
    for absent in (replace(context, choose=None),
                   replace(context, choose=lambda *args: None)):
        rejected = run_tool(use, request, absent)
        assert rejected.summary["saved"] is None, rejected
        assert rejected.evidence == ()
        assert set((workspace / "outputs").iterdir()) == before
    empty = root / "empty-notes"
    kilin.initialize_project(empty, "source-notes")
    rejected = run_tool(use, request, _context(empty, (), {}))
    assert rejected.summary["saved"] is None, rejected
    assert rejected.evidence == ()
    assert not list((empty / "outputs").iterdir())

    def wrong_view(policy, scope):
        """Return a different scope, which the consumer must reject."""
        from kilin.tools import SourceScope

        return context.source_view(policy, SourceScope("restricted"))

    try:
        run_tool(use, request, replace(context, source_view=wrong_view))
    except RuntimeError as error:
        assert "different policy or scope" in str(error)
    else:
        raise AssertionError("Mismatched scope was accepted")
    try:
        run_tool(use, request, replace(context, source_view=None))
    except RuntimeError as error:
        assert "requires ToolContext.source_view" in str(error)
    else:
        raise AssertionError("Missing scoped service widened the view")
    save_tool_settings(workspace, "source_note", {"max_options": 1})
    use = with_project_settings(workspace, use)
    assert use.settings.max_options == 1
    picked = run_tool(use, request, replace(context, choose=None))
    assert picked.summary["source"] == "a.txt"
    assert guide.read_text(encoding="utf-8") == "User-edited guide.\n"


def _word_count(root: Path) -> None:
    """Run the tutorial tool against ordinary and rejected inputs."""

    import kilin
    from kilin.tools import ToolRequest, run_tool

    workspace = root / "counts"
    kilin.initialize_project(workspace, "output-word-count")
    folder = workspace / "outputs"
    folder.mkdir(exist_ok=True)
    report = folder / "report.md"
    report.write_text("alpha beta Alpha", encoding="utf-8")
    use = kilin.project_type("output-word-count").intents["count"].tool
    context = _context(workspace)
    result = run_tool(use, ToolRequest("report.md", "report.md"), context)
    assert result.summary["count"] == 3
    assert list(map(tuple, result.summary["top"])) == [
        ("alpha", 2), ("beta", 1),
    ]
    assert result.evidence == ()
    for question in ("../report.md", str(report), "missing.md"):
        rejected = run_tool(use, ToolRequest(question, question), context)
        assert not rejected.summary, rejected
    large = folder / "large.md"
    large.write_bytes(b"a" * (1024 * 1024 + 1))
    rejected = run_tool(use, ToolRequest("large.md", "large.md"), context)
    assert not rejected.summary
    assert report.read_text(encoding="utf-8") == "alpha beta Alpha"


def _exercise(root: Path) -> None:
    """Check activated examples and queue a replacement while active."""

    import kilin
    from kilin import plugins
    from kilin.tools import registered_tools

    assert set(TYPES) <= set(kilin.project_type_ids())
    assert not plugins.pending_changes()
    assert len(plugins.list_installed_plugins()) == 6
    for name in TYPES:
        path = root / "drafts/project_types" / (name + ".json")
        checked = plugins.validate_project_type(path)
        assert checked.available and checked.bound, checked
    for name in TOOLS:
        tool = registered_tools()[name]
        try:
            tool.parse_settings({"unknown": True}, name)
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError(f"Accepted unknown setting: {name}")
    _repeat("hello\nhello")
    _notes(root)
    _word_count(root)
    draft = root / "drafts/tools/repeat_question"
    source = draft / "__init__.py"
    text = source.read_text(encoding="utf-8")
    text = text.replace('version="0.1.0"', 'version="0.2.0"')
    text = text.replace(r'answer="\n".join', 'answer=" | ".join')
    source.write_text(text, encoding="utf-8")
    previous = next(x for x in plugins.list_tools()
                    if x.name == "repeat_question")
    change = plugins.update_tool(draft, trusted=True)
    assert change.sha256 != previous.sha256
    _repeat("hello\nhello")
    _child("old", root)


def _updated(root: Path) -> None:
    """Observe activation of the replacement and queue all removals."""

    from kilin import plugins

    _repeat("hello | hello")
    info = next(x for x in plugins.list_tools()
                if x.name == "repeat_question")
    assert info.version == "0.2.0"
    for name in TOOLS:
        assert plugins.uninstall_tool(name).action == "remove"
    for name in TYPES:
        assert plugins.uninstall_project_type(name).action == "remove"
    assert len(plugins.pending_changes()) == 6
    _repeat("hello | hello")


def _removed(root: Path) -> None:
    """Verify unavailable types and unchanged workspace data after removal."""

    import kilin
    from kilin import plugins

    assert not (set(TYPES) & set(kilin.project_type_ids()))
    assert not plugins.list_installed_plugins()
    assert not plugins.pending_changes()
    workspace = root / "notes"
    assert (workspace / "profile.ini").is_file()
    assert len(list((workspace / "outputs").glob("source_note*.md"))) == 3
    assert (workspace / "templates/source_note"
            / "source_note_guide.md").read_text(
        encoding="utf-8"
    ) == "User-edited guide.\n"
    assert (root / "counts/outputs/report.md").read_text(
        encoding="utf-8"
    ) == "alpha beta Alpha"
    try:
        kilin.open_project(workspace)
    except ValueError:
        pass
    else:
        raise AssertionError("Opened a project with an unavailable type")


def check_source_archive(archive_path: Path) -> None:
    """Check that the sdist carries the complete reviewed authoring pack.

    Parameters
    ----------
    archive_path: pathlib.Path
        Built source distribution to compare with checkout files.

    """

    repository = EXAMPLES.parents[1]
    files = [path for path in EXAMPLES.rglob("*") if path.is_file()
             and path.suffix in (".py", ".md", ".json")
             and "__pycache__" not in path.parts]
    files.extend(repository / "docs" / name for name in (
        "PLUGIN_API.md", "PLUGIN_AUTHORING.md", "PROJECT_TYPE_SCHEMA.md",
    ))
    with tarfile.open(archive_path, "r:gz") as archive:
        members = {member.name.split("/", 1)[1]: member
                   for member in archive.getmembers()
                   if member.isfile() and "/" in member.name}
        for path in sorted(files):
            name = path.relative_to(repository).as_posix()
            assert name in members, f"Missing source archive file: {name}"
            stream = archive.extractfile(members[name])
            assert stream is not None
            with stream:
                assert stream.read() == path.read_bytes(), name
    print("Verified source distribution authoring files.")


def main() -> None:
    """Run the complete offline acceptance scenario in a temporary store."""

    with TemporaryDirectory(prefix="kilin-plugin-examples-") as temporary:
        root = Path(temporary).resolve()
        for kind in ("tools", "project_types"):
            shutil.copytree(EXAMPLES / kind, root / "drafts" / kind,
                            ignore=shutil.ignore_patterns("__pycache__",
                                                          "*.pyc"))
        for phase in ("stage", "exercise", "updated", "removed"):
            _child(phase, root)
    print("Verified example plugin lifecycle and deterministic execution.")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    elif len(sys.argv) == 3 and sys.argv[1] == "--sdist":
        check_source_archive(Path(sys.argv[2]))
    else:
        phase, root = sys.argv[1:]
        if sys.flags.isolated:
            import kilin

            installed = Path(kilin.__file__).resolve()
            assert installed.is_relative_to(Path(sys.prefix).resolve())
        if phase == "old":
            _repeat("hello\nhello")
        else:
            {"stage": _stage, "exercise": _exercise, "updated": _updated,
             "removed": _removed}[phase](Path(root))
