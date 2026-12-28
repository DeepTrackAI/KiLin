"""Exercise what the page says about files after a stopped preparation."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import unittest

from tests.kilin.gui._page_support import PageFixture


class TestStoppedPreparationInThePage(PageFixture):

    def test_folders_that_were_kept_are_named(self) -> None:
        self.page(r"""
const projects = () => asked("listSavedProjects").length;
send("opened", E.opened);
projects();
send("stopped", { preserved_projects: ["/w/first <b>", "/w/second"] });
assert.ok(shown("setup"));
assert.match(text("error"),
  /^Project files were kept at: \/w\/first <b>, \/w\/second\. /);
assert.equal(at("error").querySelector("b"), null);
assert.equal(projects(), 1);
// The engine removes only empty folders; there is nothing to say then.
click("open-models");
send("opened", E.opened);
projects();
send("stopped", { removed_projects: ["/w/empty"] });
assert.equal(shown("error"), false);
assert.equal(projects(), 1);
""")


if __name__ == "__main__":
    unittest.main()
