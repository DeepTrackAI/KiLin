"""Exercise the choice of the computation backend and the rest of the setup."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import unittest

from tests.kilin.gui._page_support import PageFixture

_READINESS = {
    "backend": "mlx", "ready": True, "environment_ready": True,
    "unavailable_reason": "", "required_models": ["m"], "missing_models": [],
    "cached_models": ["m"], "replacements": {}, "can_use_installed": False,
    "projects_folder": "/Projects", "folder_confirmed": True,
    "terms": "As is.", "terms_version": "v1", "terms_accepted": True}
_SETUP = r"""
const readiness = (fields) => send("readiness", { ...READY, ...fields });
const summary = () => ["readiness-status", "readiness-summary"].map(text);
send("settings", E.settings);
"""


class TestSetupInThePage(PageFixture):

    def test_backend_is_the_one_that_was_saved(self) -> None:
        self.page(_SETUP + r"""
readiness({});
assert.ok(kilinReady);
enter("backend", "torch");
assert.deepEqual(asked("setBackendPreference"), [["torch"]]);
send("backend_preference_saved", { backend: "torch" });
// Whether KíLín is ready was found out for the other backend.
assert.equal(kilinReady, false);
assert.equal(text("readiness-status"), "Checking");
enter("backend", "mlx");
const failed = { backend: "mlx", message: "The disk is full." };
send("backend_preference_failed", failed);
assert.equal(at("backend").value, "torch");
assert.match(text("error"), /The disk is full/);
// A failure that is reported late leaves a newer choice alone.
enter("backend", "auto");
send("backend_preference_failed", failed);
assert.equal(at("backend").value, "auto");
""", READY=_READINESS)

    def test_backend_that_cannot_run_here_is_explained(self) -> None:
        self.page(_SETUP + r"""
const unavailable_reason = "`mlx` requires a native Apple Silicon Mac.";
readiness({ ready: false, environment_ready: false, unavailable_reason,
  required_models: [], cached_models: [] });
assert.equal(kilinReady, false);
assert.deepEqual(summary(), ["1 missing", unavailable_reason]);
assert.ok(text("readiness-steps").startsWith(unavailable_reason));
""", READY=_READINESS)

    def test_folder_and_terms_are_needed_besides_the_models(self) -> None:
        self.page(_SETUP + r"""
const steps = () => at("readiness-steps").children.map((step) => text(step));
const missing = { folder_confirmed: false, terms_accepted: false };
readiness(missing);
assert.equal(kilinReady, false);
assert.deepEqual(steps().slice(2), ["Confirm the projects folder below",
  "Accept the terms of use"]);
assert.deepEqual(summary(), ["2 missing", "Confirm the projects folder and "
  + "accept the terms of use to finish setup."]);
// The terms come first, in the welcome dialog.
assert.ok(at("welcome").open);
assert.match(text("welcome"), /As is\./);
enter("terms-agree", true);
click("accept-terms");
assert.deepEqual(asked("acceptTerms"), [["v1"]]);
// Only the window can say that it has saved them.
readiness({ ...missing, terms_accepted: true });
assert.ok(at("welcome").open);
send("terms_acceptance_saved", { version: "v1" });
readiness({ ...missing, terms_accepted: true });
assert.ok(!at("welcome").open);
assert.deepEqual(summary(), ["1 missing",
  "Confirm the projects folder to finish setup."]);
assert.ok(shown("models-panel") && at("first-run-setup").open);
// The last step ends the setup and closes Settings, once.
readiness({});
assert.ok(kilinReady);
assert.deepEqual([steps()[2], ...summary()],
  ["Projects folder: /Projects", "Ready", "KíLín is ready."]);
assert.ok(!shown("models-panel") && !at("first-run-setup").open);
click("open-models");
readiness({});
assert.ok(shown("models-panel"));
""", READY=_READINESS)

    def test_backend_of_a_project_is_no_preference(self) -> None:
        self.page(r"""
send("opened", E.opened);
enter("backend", "torch");
assert.deepEqual(asked("setBackendPreference"), []);
""")


if __name__ == "__main__":
    unittest.main()
