"""Exercise the advice to install the packages of the chosen backend."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import unittest

from tests.kilin.gui._page_support import PageFixture


class TestInstallationInThePage(PageFixture):

    def test_command_belongs_to_the_backend(self) -> None:
        self.page(r"""
const install_commands = { mlx: "uv pip install 'kilin[app,mlx]'",
  torch: "uv pip install 'kilin[app,torch]'" };
const settings = (backend, installed) => send("settings", { ...E.settings,
  backend, installed_backends: { mlx: installed, torch: installed } });
settings("mlx", false);
send("readiness", { backend: "mlx", ready: false, environment_ready: false,
  required_models: [], cached_models: [], missing_models: [],
  replacements: {}, install_commands });
click("open-models");
click('.settings-tab[data-tab="models"]');
for (const [backend, other] of [["mlx", "torch"], ["torch", "mlx"]]) {
  settings(backend, false);
  assert.ok(text("models-backend").includes(install_commands[backend]));
  assert.ok(!text("models-backend").includes(`app,${other}`));
}
settings("torch", true);
assert.equal(shown("models-backend"), false);
""")


if __name__ == "__main__":
    unittest.main()
