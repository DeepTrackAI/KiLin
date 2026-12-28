"""Exercise the lists of saved projects, which need no finished setup."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import unittest

from tests.kilin.gui._page_support import PageFixture

_PROJECTS = r"""
const project = (name, type_id) => ({ name, type_id, available: true,
  project: `/projects/${name}` });
const projects = [project("Papers", "literature"), project("Scripts", "code")];
const list = () => at("saved-projects").querySelector(".saved-project-list");
send("settings", E.settings);
send("projects", { projects });
"""


class TestSavedProjectsInThePage(PageFixture):

    def test_project_opens_without_the_models_of_new_ones(self) -> None:
        self.page(_PROJECTS + r"""
kilinReady = false;
const [papers, scripts] = list().querySelectorAll("button");
click(papers);
assert.deepEqual(asked("resumeProject"), [["/projects/Papers"]]);
// Nothing else can be opened meanwhile.
click(scripts);
assert.deepEqual(asked("resumeProject"), []);
send("opened", { ...E.opened, project: "/projects/Papers" });
send("projects", { projects });
setBusy(false);
// In the sidebar, the open project is not opened again.
page.querySelectorAll(".project-item").forEach((item) => click(item));
assert.deepEqual(asked("resumeProject"), [["/projects/Scripts"]]);
assert.equal(shown("models-panel"), false);
""")

    def test_type_of_a_new_project_does_not_hide_the_others(self) -> None:
        self.page(_PROJECTS + r"""
asked("requestSettings");
enter("type-id", at("type-id").options.at(-1).value);
assert.equal(asked("requestSettings").length, 1);
send("projects", { projects });
assert.ok(shown("saved-projects"));
send("projects", { projects: [] });
assert.equal(shown("saved-projects"), false);
""")

    def test_list_stays_where_it_was_scrolled_to(self) -> None:
        self.page(_PROJECTS + r"""
const before = list();
before.scrollTop = 120;
// The same projects again: nothing is drawn.
send("projects", { projects: structuredClone(projects) });
assert.equal(list(), before);
send("projects", { projects: [...projects, project("More", "code")] });
assert.notEqual(list(), before);
assert.deepEqual([list().querySelectorAll("button").length,
  list().scrollTop], [3, 120]);
""")

    def test_failed_switch_shows_no_project_that_is_closed(self) -> None:
        self.page(r"""
send("opened", E.opened);
send("error", { message: "Invalid profile.", resume_released: false });
assert.match(text("error"), /Invalid profile/);
assert.ok(ready && !shown("setup"));
// The open project was closed already when the other one failed.
send("error", { message: "No model.", resume_released: true });
assert.match(text("error"), /No model/);
assert.ok(!ready && !busy && shown("setup"));
assert.equal(asked("closeProject").length, 1);
assert.deepEqual([openProjectPath, memoryMessagePage], ["", null]);
""")


if __name__ == "__main__":
    unittest.main()
