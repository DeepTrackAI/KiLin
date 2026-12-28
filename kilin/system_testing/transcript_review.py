"""Show a form in a notebook to comment on recorded answers.

A reviewer enters a name, chooses an experiment and reads its transcript.
Beside it there is one field for the whole experiment and one for each turn.
Saving writes ``comments/<experiment>_<name>.json`` and the transcript with
the new comments. No model runs, and no workspace is changed.

Key Features
------------
- A comment whose answer has changed is marked as stale. It stays so until
  the reviewer edits it or confirms it again.
- Comments on questions that no longer exist can still be read and erased.
- Nothing is saved if the reference or the file of comments has changed since
  the form was opened.

Module Structure
----------------
- ``TranscriptReview``

    The form.

Notes
-----
The form needs ``ipywidgets``. A source checkout has it in its dependency group
``dev``; the package does not install it.

Examples
--------
>>> from kilin.system_testing.suite import load_suite
>>> from kilin.system_testing.transcript_review import TranscriptReview
>>> # TranscriptReview(load_suite()).form  # the last line of a cell

"""

from __future__ import annotations

from collections.abc import Mapping
from html import escape
import re
from typing import TYPE_CHECKING

from ._experiment_files import ExperimentFiles, references
from .transcript_comments import (
    Target, load_reviews, review_targets, save_review, update_comments,
    usernames,
)
from .transcripts import (
    export_transcripts, load_chats, ordered_turns, render_transcript,
)

if TYPE_CHECKING:
    import ipywidgets as widgets

    from .suite import Suite

__all__ = ["TranscriptReview"]


class TranscriptReview:
    """A form for the comments of one reviewer on one experiment.

    Parameters
    ----------
    suite: Suite
        The suite with the recorded experiments.

    Attributes
    ----------
    form: ipywidgets.VBox
        The whole form, to be displayed.
    username: ipywidgets.Combobox
        Name of the reviewer.
    experiment: ipywidgets.Dropdown
        Experiment to comment on.
    load: ipywidgets.Button
        Opens the review.
    status: ipywidgets.HTML
        What happened last.
    body: ipywidgets.VBox
        The opened review.

    """

    def __init__(self, suite: Suite) -> None:
        """Create the form with the experiments that are recorded.

        Parameters
        ----------
        suite: Suite
            The suite with the recorded experiments.

        """

        import ipywidgets as widgets

        self._widgets = widgets
        self._workspaces = suite.workspaces
        self._comments = suite.root / "comments"
        stems = [name for name, path in references(suite.workspaces).items()
                 if path.is_dir()]
        self.username = widgets.Combobox(
            description="Username:", options=usernames(self._comments),
            placeholder="Enter or select username", ensure_option=False)
        self.experiment = widgets.Dropdown(
            description="Experiment:", options=stems,
            layout=widgets.Layout(width="auto"))
        self.load = widgets.Button(description="Load review",
                                   disabled=not stems)
        self.status = widgets.HTML(
            value="" if stems else "Nothing is recorded yet.")
        self.body = widgets.VBox()
        self.form = widgets.VBox([self.username, self.experiment, self.load,
                                  self.status, self.body])
        self.load.on_click(lambda _button: self._open())
        # What the opened review shows and was made from.
        self._targets: dict[str, Target] = {}
        self._saved: dict[str, dict] = {}
        self._fields: dict = {}
        self._confirmations: dict = {}

    @property
    def _files(self) -> ExperimentFiles:
        """Return the files of the chosen experiment.

        Returns
        -------
        ExperimentFiles
            Their paths.

        """

        return ExperimentFiles(self._workspaces, self.experiment.value)

    def _current_targets(self) -> dict[str, Target]:
        """Find what can be commented on.

        Returns
        -------
        dict[str, Target]
            The experiment and its turns, as in the transcript.

        Raises
        ------
        ValueError
            If the reference has been removed.

        """

        original = self._files.original
        if not original.is_dir():
            raise ValueError("The reference is no longer there.")
        return review_targets(ordered_turns(load_chats(original)))

    def _page(self) -> str:
        """Render the transcript without writing it.

        Returns
        -------
        str
            Markdown page.

        """

        files = self._files
        return render_transcript(
            files.original, files.recipe,
            files.replay if files.replay.is_dir() else None)

    def _open(self) -> None:
        """Show the transcript and the saved comments of the reviewer."""

        from IPython.display import Markdown, display

        user, stem = self.username.value.strip(), self.experiment.value
        if not re.fullmatch(r"[a-z0-9_-]+", user):
            self.status.value = ("Use lowercase letters, digits, underscores "
                                 "or hyphens.")
            return
        try:
            self._targets = self._current_targets()
            self._saved = load_reviews(self._comments, stem).get(user, {})
            page = self._page()
        except Exception as error:
            self.status.value = escape(str(error))
            return
        widgets = self._widgets
        preview = widgets.Output()
        with preview:
            display(Markdown(page))
        save = widgets.Button(description="Save comments",
                              button_style="success")
        close = widgets.Button(description="Close review (discard drafts)",
                               layout=widgets.Layout(width="auto"))
        feedback = widgets.HTML()
        save.on_click(lambda _button: self._save(user, feedback))
        close.on_click(lambda _button: self._close())
        tabs = widgets.Tab(children=[preview, widgets.VBox(
            [*self._rows(), save, feedback])])
        tabs.set_title(0, "Transcript (all reviewers)")
        tabs.set_title(1, "Your comments")
        self.body.children = (close, tabs)
        self._lock(True)
        self.status.value = f"Reviewing {escape(stem)} as {escape(user)}."

    def _rows(self) -> list:
        """Create a title and a field for each possible comment.

        Returns
        -------
        list
            Widgets from top to bottom. Stale comments also have a box to
            confirm them.

        """

        widgets, rows = self._widgets, []
        self._fields, self._confirmations = {}, {}
        for key in (*self._targets,
                    *sorted(self._saved.keys() - self._targets.keys())):
            target, record = self._targets.get(key), self._saved.get(key, {})
            stale = bool(record) and (
                target is None
                or record["original_sha256"] != target.original_sha256)
            rows.append(widgets.HTML(value="<b>" + escape(
                self._label(key, target, record, stale)) + "</b>"))
            self._fields[key] = widgets.Textarea(
                value=record.get("text", ""), placeholder="Enter comment",
                layout=widgets.Layout(width="100%", height="85px"))
            rows.append(self._fields[key])
            if stale and target is not None:
                self._confirmations[key] = widgets.Checkbox(
                    description="Reconfirm against the current original",
                    indent=False)
                rows.append(self._confirmations[key])
        return rows

    @staticmethod
    def _label(key: str, target: Target | None, record: Mapping,
               stale: bool) -> str:
        """Write the title of a field.

        Parameters
        ----------
        key: str
            What it comments on.
        target: Target | None
            The same as it is now. None if it no longer exists.
        record: Mapping
            Saved comment, which may be empty.
        stale: bool
            Whether the answer has changed since.

        Returns
        -------
        str
            Plain text.

        """

        if key == "experiment":
            text = "Experiment-level comment"
        elif target is None:
            text = f"{record['question_id']} (saved): {record['question']}"
        else:
            text = f"Turn {int(target.question_id[1:])}: {target.question}"
        return (text + " — STALE" * stale
                + " (question no longer present)" * (target is None))

    def _save(self, user: str, feedback: widgets.HTML) -> None:
        """Save the comments of this review, and write the transcript.

        Parameters
        ----------
        user: str
            Name of the reviewer.
        feedback: widgets.HTML
            Place for an error, beside the button.

        """

        stem = self.experiment.value
        try:
            if self._current_targets() != self._targets:
                raise ValueError("The reference has changed. Close the "
                                 "review and load it again.")
            updated = update_comments(
                self._saved, self._targets,
                {key: field.value for key, field in self._fields.items()},
                (key for key, box in self._confirmations.items()
                 if box.value))
            save_review(self._comments, stem, user, updated,
                        expected=self._saved)
            self._saved = updated
        except Exception as error:
            feedback.value = escape(str(error))
            return
        # The comments are safe now, also if the page cannot be written.
        try:
            export_transcripts(self._workspaces, stems=[stem])
            self.username.options = usernames(self._comments)
        except Exception as error:
            feedback.value = ("Comments saved, but not the transcript: "
                              + escape(str(error)))
            return
        # Confirmed comments are no longer stale.
        self._open()
        self.status.value = f"Saved comments for {escape(user)}."

    def _close(self) -> None:
        """Close the review without saving."""

        self.body.children = ()
        self._lock(False)
        self.status.value = "Review closed."

    def _lock(self, locked: bool) -> None:
        """Lock the choice of the reviewer and the experiment.

        Parameters
        ----------
        locked: bool
            Whether a review is open.

        """

        for widget in (self.username, self.experiment, self.load):
            widget.disabled = locked
