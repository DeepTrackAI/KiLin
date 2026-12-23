"""Test the comments of reviewers on recorded answers."""

# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin.system_testing import transcript_comments
from kilin.system_testing.transcript_comments import (
    load_reviews, review_targets, save_review, update_comments, usernames,
)


STEM = "010_hello_world"


def targets_of(*pairs: tuple[str, str]) -> dict:
    """Build the targets of a recording from its questions and answers."""

    return review_targets({"question": q, "answer": a} for q, a in pairs)


class TestTargets(unittest.TestCase):
    """A target depends on the recorded question and answer only."""

    def test_equal_questions_are_counted(self):
        targets = targets_of(("Question", "Answer"), ("Question", "Other"))
        first, second = list(targets)[1:]
        self.assertTrue(first.endswith(":1") and second.endswith(":2"))
        self.assertEqual(review_targets([
            {"question": "Question", "answer": "Answer", "timestamp": "new"},
            {"question": "Question", "answer": "Other"}]), targets)

    def test_other_turns_do_not_change_a_target(self):
        targets = targets_of(("Question", "Answer"), ("Question", "Other"))
        first, second = list(targets)[1:]
        inserted = targets_of(("New", "Yes"), ("Question", "Answer"),
                              ("Question", "Other"))
        self.assertEqual(targets[first].original_sha256,
                         inserted[first].original_sha256)
        self.assertEqual(inserted[first].question_id, "Q02")
        self.assertNotEqual(targets["experiment"], inserted["experiment"])
        changed = targets_of(("Question", "Changed"), ("Question", "Other"))
        self.assertNotEqual(targets[first].original_sha256,
                            changed[first].original_sha256)
        self.assertEqual(targets[second], changed[second])


class TestUpdates(unittest.TestCase):
    """Edits keep what a comment was written for until it is confirmed."""

    def test_add_edit_reconfirm_and_erase(self):
        targets = targets_of(("Question", "Answer"), ("Gone later", "Yes"))
        key, gone = list(targets)[1:]
        saved = update_comments({}, targets, {
            "experiment": "Overall", key: "Old answer", gone: "Historical"})
        changed = targets_of(("Question", "New answer"), ("Added", "No"))
        added = list(changed)[2]
        updated = update_comments(saved, changed, {
            key: "Old answer", "experiment": "Overall", added: "New"})
        self.assertEqual({k: updated[k] for k in saved}, saved)
        self.assertIn(added, updated)

        confirmed = update_comments(updated, changed, {}, [key])
        self.assertEqual(confirmed[key]["text"], "Old answer")
        self.assertEqual(confirmed[key]["original_sha256"],
                         changed[key].original_sha256)
        edited = update_comments(confirmed, changed, {
            "experiment": "Revised", gone: "Revised historical"})
        self.assertEqual(edited["experiment"]["original_sha256"],
                         changed["experiment"].original_sha256)
        self.assertEqual(edited[gone]["original_sha256"],
                         saved[gone]["original_sha256"])
        self.assertEqual(edited[gone]["text"], "Revised historical")
        with self.assertRaisesRegex(ValueError, "missing original question"):
            update_comments(edited, changed, {}, [gone])
        self.assertEqual(update_comments(
            edited, changed, dict.fromkeys(edited, "  ")), {})

    def test_unchanged_text_is_not_confirmed(self):
        targets = targets_of(("Question", "Answer"))
        key = list(targets)[1]
        saved = update_comments({}, targets, {key: "Review"})
        saved[key]["text"] = " Review "
        changed = targets_of(("Question", "New answer"))
        self.assertEqual(update_comments(saved, changed, {key: " Review "}),
                         saved)

    def test_unknown_target(self):
        with self.assertRaisesRegex(ValueError, "Unknown comment target"):
            update_comments({}, targets_of(), {"0" * 64 + ":1": "Text"})


class TestFiles(unittest.TestCase):
    """Each reviewer has one file for each experiment."""

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name).resolve() / "comments"

    def test_reviewers_are_independent(self):
        self.assertEqual(load_reviews(self.folder, STEM), {})
        self.assertEqual(usernames(self.folder), [])
        comments = update_comments({}, targets_of(("Hello", "World")),
                                   {"experiment": "Ångström"})
        path = save_review(self.folder, STEM, "giovanni", comments,
                           expected={})
        self.assertEqual(path.name, "010_hello_world_giovanni.json")
        before = path.read_bytes()
        self.assertEqual(json.loads(before)["comments"], comments)
        self.assertIn("Ångström", before.decode("utf-8"))
        save_review(self.folder, STEM, "giovanni", comments,
                    expected=comments)
        self.assertEqual(path.read_bytes(), before)

        save_review(self.folder, STEM, "anna", comments, expected={})
        self.assertEqual(usernames(self.folder), ["anna", "giovanni"])
        self.assertEqual(list(load_reviews(self.folder, STEM)),
                         ["anna", "giovanni"])
        with self.assertRaisesRegex(ValueError, "changed since loading"):
            save_review(self.folder, STEM, "giovanni", {}, expected={})
        self.assertEqual(path.read_bytes(), before)
        save_review(self.folder, STEM, "giovanni", {}, expected=comments)
        self.assertFalse(path.exists())
        self.assertEqual(load_reviews(self.folder, STEM), {"anna": comments})
        self.assertFalse(list(self.folder.glob(".review-*")))

    def test_an_interrupted_save_leaves_the_file_as_it_was(self):
        comments = update_comments({}, targets_of(), {"experiment": "One"})
        path = save_review(self.folder, STEM, "anna", comments, expected={})
        before = path.read_bytes()
        other = update_comments({}, targets_of(), {"experiment": "Two"})
        with patch.object(transcript_comments.json, "dump",
                          side_effect=OSError("disk full")), \
                self.assertRaisesRegex(OSError, "disk full"):
            save_review(self.folder, STEM, "anna", other, expected=comments)
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(list(self.folder.iterdir()), [path])

    def test_invalid_names(self):
        for name in ("../elsewhere", "A Name", "", "a/b", "👋", None):
            with self.subTest(name=name), \
                    self.assertRaisesRegex(ValueError, "Invalid username"):
                save_review(self.folder, STEM, name, {}, expected={})
        with self.assertRaisesRegex(ValueError, "Invalid experiment"):
            load_reviews(self.folder, "a/b")

    def test_malformed_files_are_named_and_kept(self):
        self.folder.mkdir()
        path = self.folder / f"{STEM}_anna.json"
        good = {"text": "Fine.", "original_sha256": "0" * 64}
        key = list(targets_of(("Q", "A")))[1]
        question = {**good, "question": "Q", "question_id": "Q01"}

        def content(comments, user="anna"):
            return json.dumps({"experiment": STEM, "username": user,
                               "comments": comments})

        for text, message in (
            ("{", "Expecting property name"),
            ('{"username": "anna", "username": "b"}', "Duplicate JSON key"),
            ('{"username": "anna"}', "Expected experiment, username"),
            (content({}, user="other"), "does not match reviewer"),
            (content([]), "Expected a comments object"),
            (content({"bad": good}), "Invalid question key"),
            (content({"experiment": {**good, "text": " "}}),
             "Invalid comment record"),
            (content({"experiment": {**good, "original_sha256": "x"}}),
             "Invalid comment record"),
            (content({key: good}), "Invalid comment record"),
            (content({key: {**question, "question": "Other"}}),
             "Inconsistent question identity"),
            (content({key: {**question, "question_id": "one"}}),
             "Inconsistent question identity"),
        ):
            with self.subTest(message=message, text=text[:60]):
                path.write_text(text, encoding="utf-8")
                before = path.read_bytes()
                for call in (
                    lambda: load_reviews(self.folder, STEM),
                    lambda: save_review(self.folder, STEM, "anna", {},
                                        expected={})):
                    with self.assertRaisesRegex(ValueError, message) as e:
                        call()
                    self.assertIn(path.name, str(e.exception))
                self.assertEqual(path.read_bytes(), before)

    def test_longer_experiment_names_are_kept_apart(self):
        comments = update_comments({}, targets_of(), {"experiment": "OK"})
        save_review(self.folder, STEM + "_long", "anna", comments,
                    expected={})
        self.assertEqual(load_reviews(self.folder, STEM), {})
        with self.assertRaisesRegex(ValueError, "filename collision"):
            save_review(self.folder, STEM, "long_anna", comments,
                        expected={})

    def test_only_a_real_folder_with_real_files(self):
        self.folder.write_text("no folder", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Expected comments dir"):
            load_reviews(self.folder, STEM)
        self.folder.unlink()
        self.folder.mkdir()
        (self.folder / f"{STEM}_anna.json").mkdir()
        with self.assertRaisesRegex(ValueError, "regular JSON file"):
            load_reviews(self.folder, STEM)
        link = self.folder.with_name("linked")
        try:
            link.symlink_to(self.folder, target_is_directory=True)
        except OSError:
            self.skipTest("Symbolic links are not permitted here.")
        with self.assertRaisesRegex(ValueError, "Linked comments path"):
            load_reviews(link, STEM)


if __name__ == "__main__":
    unittest.main()
