"""Verify native release automation without publishing GitHub assets.

The publishing step is exercised with a local fake ``gh`` executable;
no test accesses GitHub, PyPI, or native installer build services.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
RELEASE = (WORKFLOWS / "native_release.yml").read_text(encoding="utf-8")
MACOS = (WORKFLOWS / "macos_app.yml").read_text(encoding="utf-8")
WINDOWS = (WORKFLOWS / "windows_app.yml").read_text(encoding="utf-8")


def _step_script(name: str) -> str:
    """Extract one YAML literal shell script for isolated testing.

    Parameters
    ----------
    name : str
        Display name of the shell-script workflow step.

    Returns
    -------
    str
        De-indented source of its shell script.

    """

    marker = f"      - name: {name}\n"
    remainder = RELEASE.split(marker, 1)[1]
    remainder = remainder.split("        run: |\n", 1)[1]
    lines = []
    for line in remainder.splitlines(keepends=True):
        if not line.strip():
            lines.append("\n")
            continue
        if not line.startswith("          "):
            break
        lines.append(line[10:])
    return "".join(lines)


class TestNativeReleaseWorkflow(unittest.TestCase):
    """Enforce trigger, permission, and publication safety contracts.

    """

    def test_release_is_tag_triggered_and_not_path_filtered(self):
        self.assertIn('  push:\n    tags:\n      - "v*"', RELEASE)
        self.assertNotIn("  release:", RELEASE)
        self.assertNotIn("    paths:", RELEASE)
        self.assertNotIn("workflow_dispatch:", RELEASE)

    def test_both_native_checks_gate_release_publication(self):
        self.assertIn("uses: ./.github/workflows/macos_app.yml", RELEASE)
        self.assertIn("uses: ./.github/workflows/windows_app.yml", RELEASE)
        self.assertIn("needs: [validate, macos, windows]", RELEASE)
        self.assertIn("python -m setup.generate_pypi_readme --check", RELEASE)
        self.assertIn("name: kilin-macos-adhoc-development", RELEASE)
        self.assertIn("name: kilin-windows-unsigned-development", RELEASE)

    def test_publication_alone_has_write_permission(self):
        self.assertEqual(RELEASE.count("contents: write"), 1)
        self.assertEqual(RELEASE.count("contents: read"), 3)
        self.assertIn("  group: kilin-native-release-", RELEASE)
        self.assertIn("  cancel-in-progress: false", RELEASE)

    def test_reusable_builds_preserve_existing_smoke_triggers(self):
        for name, source in (("macos", MACOS), ("windows", WINDOWS)):
            with self.subTest(platform=name):
                self.assertIn("  workflow_call:\n", source)
                self.assertIn("  workflow_dispatch:\n", source)
                self.assertIn("    branches: [main, develop]", source)
                self.assertIn("    paths:\n", source)
                self.assertIn("contents: read", source)
        self.assertIn("group: kilin-macos-app-", MACOS)
        self.assertIn("group: kilin-windows-app-", WINDOWS)
        self.assertIn("startsWith(github.ref, 'refs/tags/v')", MACOS)
        self.assertIn("name: kilin-macos-adhoc-development", MACOS)
        self.assertIn("name: kilin-windows-unsigned-development", WINDOWS)

    def test_native_smoke_requires_exact_release_identity(self):
        self.assertIn("check_macos_app.sh --wheel", MACOS)
        self.assertIn(r'-I "$env:GITHUB_WORKSPACE\tests\setup'
                      r'\check_windows_runtime.py"', WINDOWS)
        self.assertIn(r'"$runtime" "$env:GITHUB_WORKSPACE\pyproject.toml"',
                      WINDOWS)
        self.assertIn('throw "Installed runtime verification failed."',
                      WINDOWS)

    def test_documented_publication_order_matches_tag_workflow(self):
        development = (ROOT / "docs/development.md").read_text(
            encoding="utf-8",
        )
        self.assertIn("A `v*` tag push starts `native_release.yml`",
                      development)
        procedure = development.split("### Public prerelease sequence", 1)[1]
        tag_approval = procedure.index("Obtain explicit release approval")
        tag = procedure.index("Push the matching annotated")
        native = procedure.index("Verify both native jobs succeeded")
        approval = procedure.index("with explicit publication approval")
        pypi = procedure.index("uv publish dist/")
        self.assertLess(tag_approval, tag)
        self.assertLess(tag, native)
        self.assertLess(native, approval)
        self.assertLess(approval, pypi)

    def test_tag_must_match_manifest_and_release_stage(self):
        source = _step_script("Match tag to the version in pyproject.toml")
        python = source.split("python - <<'PYTHON'\n", 1)[1]
        python = python.rsplit("\nPYTHON", 1)[0]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / "outputs.txt"
            for version, tag, expected in (
                ("0.1.0b1", "v0.1.0b1", "true"),
                ("0.1.0b2", "v0.1.0b2", "true"),
                ("0.1.0rc1", "v0.1.0rc1", "true"),
                ("0.1.0rc2", "v0.1.0rc2", "true"),
                ("0.1.0b999", "v0.1.0b999", "true"),
                ("0.1.0rc999", "v0.1.0rc999", "true"),
                ("10.20.30", "v10.20.30", "false"),
                ("0.1.0", "v0.1.0", "false"),
            ):
                with self.subTest(version=version):
                    output.write_text("", encoding="utf-8")
                    (root / "pyproject.toml").write_text(
                        f'[project]\nversion = "{version}"\n',
                        encoding="utf-8",
                    )
                    env = dict(os.environ, RELEASE_TAG=tag)
                    env["GITHUB_OUTPUT"] = str(output)
                    result = subprocess.run(
                        [sys.executable, "-c", python],
                        cwd=root, env=env, capture_output=True,
                        text=True, check=False,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(
                        output.read_text(encoding="utf-8"),
                        f"version={version}\nprerelease={expected}\n",
                    )

    def test_incorrect_or_unsupported_tags_fail_closed(self):
        source = _step_script("Match tag to the version in pyproject.toml")
        python = source.split("python - <<'PYTHON'\n", 1)[1]
        python = python.rsplit("\nPYTHON", 1)[0]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for version, tag in (
                ("0.1.0b1", "v0.1.0b2"),
                ("0.1.0b1", "v0.1.0"),
                ("0.1.0.dev1", "v0.1.0.dev1"),
                ("0.1.0b1", "v0.1.0b1-extra"),
                ("00.1.0", "v00.1.0"),
                ("0.01.0", "v0.01.0"),
                ("0.1.00", "v0.1.00"),
                ("0.1.0b0", "v0.1.0b0"),
                ("0.1.0rc0", "v0.1.0rc0"),
                ("0.1.0b02", "v0.1.0b02"),
                ("0.1.0rc02", "v0.1.0rc02"),
                ("0.1.0b1000", "v0.1.0b1000"),
                ("0.1.0rc1000", "v0.1.0rc1000"),
                ("0.1.0B2", "v0.1.0B2"),
                ("0.1.0RC2", "v0.1.0RC2"),
                ("0.1.0b\u0662", "v0.1.0b\u0662"),
            ):
                with self.subTest(version=version, tag=tag):
                    (root / "pyproject.toml").write_text(
                        f'[project]\nversion = "{version}"\n',
                        encoding="utf-8",
                    )
                    env = dict(os.environ, RELEASE_TAG=tag)
                    env["GITHUB_OUTPUT"] = str(root / "outputs.txt")
                    result = subprocess.run(
                        [sys.executable, "-c", python],
                        cwd=root, env=env, capture_output=True,
                        text=True, check=False,
                    )
                    self.assertNotEqual(result.returncode, 0)

    @unittest.skipUnless(
        os.name == "posix" and shutil.which("bash"),
        "Shell syntax validation requires Bash",
    )
    def test_embedded_shell_steps_have_valid_syntax(self):
        for name in (
            "Match tag to the version in pyproject.toml",
            "Record validated source commit",
            "Prepare versioned assets and checksums",
            "Create release or attach assets to an existing release",
        ):
            with self.subTest(step=name):
                result = subprocess.run(
                    ["bash", "-n"], input=_step_script(name),
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(
        sys.platform.startswith("linux") and shutil.which("bash"),
        "Release packaging is executed on an Ubuntu runner",
    )
    def test_checksums_describe_both_versioned_artifacts(self):
        script = _step_script("Prepare versioned assets and checksums")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            macos = root / "release-assets" / "macos" / "KíLín.dmg"
            windows = (
                root / "release-assets" / "windows"
                / "KiLin-Setup-0.1.0b1.exe"
            )
            macos.parent.mkdir(parents=True)
            windows.parent.mkdir(parents=True)
            macos.write_bytes(b"macos development binary")
            windows.write_bytes(b"windows development binary")
            env = dict(os.environ, RELEASE_VERSION="0.1.0b1")
            result = subprocess.run(
                ["bash", "-c", script], cwd=root, env=env,
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            expected = "".join(
                f"{hashlib.sha256(content).hexdigest()}  {name}\n"
                for name, content in (
                    ("KiLin-0.1.0b1-macos-arm64.dmg",
                     b"macos development binary"),
                    ("KiLin-Setup-0.1.0b1.exe",
                     b"windows development binary"),
                )
            )
            actual = (
                root / "release-assets" / "SHA256SUMS.txt"
            ).read_text(encoding="utf-8")
            self.assertEqual(actual, expected)

    def test_publish_uses_validated_source_commit(self):
        """Bind publication to the checkout used for native builds."""

        self.assertIn("commit: ${{ steps.commit.outputs.sha }}", RELEASE)
        self.assertIn(
            "RELEASE_COMMIT: ${{ needs.validate.outputs.commit }}", RELEASE,
        )
        self.assertIn("git rev-parse --verify HEAD^{commit}", RELEASE)

    @staticmethod
    def _publish_fixture(root, version, responses):
        """Execute the publication script against explicit API responses.

        Every unrecognized CLI invocation fails. No real release service
        or inherited credentials are used.

        """

        script = _step_script(
            "Create release or attach assets to an existing release"
        )
        executable = root / "gh"
        executable.write_text(
            f"#!{sys.executable}\n"
            "import json\nimport os\nimport sys\n"
            "from pathlib import Path\n"
            "args = sys.argv[1:]\n"
            "with open(os.environ['GH_LOG'], 'a') as stream:\n"
            "    stream.write(json.dumps(args) + '\\n')\n"
            "if args[0] == 'api':\n"
            "    responses = json.loads(Path(os.environ['GH_RESPONSES'])"
            ".read_text(encoding='utf-8'))\n"
            "    response = responses[args[-1]]\n"
            "    if response is None:\n"
            "        sys.exit(1)\n"
            "    if 'per_page=100' in args[-1]:\n"
            "        assert args[1:3] == ['--paginate', '--slurp']\n"
            "    print(json.dumps(response))\n"
            "elif args[:2] not in (['release', 'create'], "
            "['release', 'upload']):\n"
            "    sys.exit(2)\n",
            encoding="utf-8",
        )
        executable.chmod(0o755)
        log = root / "gh.log"
        log.write_text("", encoding="utf-8")
        payload = root / "responses.json"
        payload.write_text(json.dumps(responses), encoding="utf-8")
        env = dict(
            os.environ,
            PATH=str(root) + os.pathsep + os.environ["PATH"],
            GH_LOG=str(log),
            GH_RESPONSES=str(payload),
            GH_TOKEN="test-only-token",
            GH_REPO="DeepTrackAI/KiLin",
            RELEASE_TAG="v" + version,
            RELEASE_VERSION=version,
            RELEASE_COMMIT="a" * 40,
            IS_PRERELEASE=("true" if "b" in version or "rc" in version
                           else "false"),
        )
        result = subprocess.run(
            ["bash", "-c", script], cwd=root, env=env,
            capture_output=True, text=True, encoding="utf-8",
            check=False, timeout=30,
        )
        calls = [json.loads(line) for line in log.read_text(
            encoding="utf-8"
        ).splitlines()]
        return result, calls

    @unittest.skipUnless(
        os.name == "posix" and shutil.which("bash")
        and shutil.which("python3"),
        "The isolated GitHub CLI stub requires a POSIX shell and Python",
    )
    def test_publish_flags_and_existing_release_safety(self):
        repo = "repos/DeepTrackAI/KiLin"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for version, existing in (
                ("0.1.0b1", "0"),
                ("0.1.0", "0"),
                ("0.1.0b1", "1"),
                ("0.1.0rc1", "0"),
            ):
                with self.subTest(version=version, existing=existing):
                    tag = "v" + version
                    prerelease = "b" in version or "rc" in version
                    release = {"tag_name": tag, "id": 9,
                               "prerelease": prerelease, "draft": True}
                    list_path = f"{repo}/releases?per_page=100"
                    asset_path = f"{repo}/releases/9/assets?per_page=100"
                    tag_path = f"{repo}/git/ref/tags/{tag}"
                    annotated = "b" * 40
                    object_path = f"{repo}/git/tags/{annotated}"
                    responses = {
                        list_path: [[{"tag_name": "v0.0.1"}],
                                    [release] if existing == "1" else []],
                        asset_path: [[{"name": "unrelated.txt"}], []],
                        tag_path: {"object": {"type": "tag",
                                              "sha": annotated}},
                        object_path: {"object": {"type": "commit",
                                                 "sha": "a" * 40}},
                    }
                    result, calls = self._publish_fixture(
                        root, version, responses,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    expected = [list_path]
                    if existing == "1":
                        expected.append(asset_path)
                    expected.extend([tag_path, object_path])
                    self.assertEqual([call[-1] for call in calls[:-1]],
                                     expected)
                    self.assertTrue(all(call[0] == "api"
                                        for call in calls[:-1]))
                    self.assertEqual(len(calls), len(expected) + 1)
                    command = calls[-1]
                    self.assertEqual(command[0], "release")
                    self.assertEqual(
                        command[1], "upload" if existing == "1"
                        else "create",
                    )
                    self.assertIn("SHA256SUMS.txt", " ".join(command))
                    self.assertNotIn("--clobber", command)
                    if existing == "0":
                        self.assertIn("--verify-tag", command)
                        self.assertEqual(
                            "--prerelease" in command, prerelease,
                        )

    @unittest.skipUnless(
        os.name == "posix" and shutil.which("bash")
        and shutil.which("python3"),
        "The isolated GitHub CLI stub requires a POSIX shell and Python",
    )
    def test_publication_preflight_rejects_conflicts(self):
        """Stop before any mutation on mismatched tags or release data."""

        repo = "repos/DeepTrackAI/KiLin"
        list_path = f"{repo}/releases?per_page=100"
        asset_path = f"{repo}/releases/9/assets?per_page=100"
        tag_path = f"{repo}/git/ref/tags/v0.1.0b2"
        release = {"tag_name": "v0.1.0b2", "id": 9, "prerelease": True}
        responses = {
            list_path: [[release]],
            asset_path: [[]],
            tag_path: {"object": {"type": "commit", "sha": "a" * 40}},
        }
        cases = (
            (list_path, [[dict(release, prerelease=False)]],
             "classification differs"),
            (list_path, [[dict(release, immutable=True)]], "immutable"),
            (list_path, [[release], [release]], "Multiple releases"),
            (list_path, None, "returned non-zero exit status"),
            (asset_path, None, "returned non-zero exit status"),
            (asset_path, [[{"name": "unrelated.txt"}],
                          [{"name": "SHA256SUMS.txt"}]],
             "Release assets already exist: SHA256SUMS.txt"),
            (asset_path, [[{"name": "KiLin-Setup-0.1.0b2.exe"},
                           {"name": "KiLin-0.1.0b2-macos-arm64.dmg"}]],
             "Release assets already exist"),
            (tag_path, {"object": {"type": "commit", "sha": "c" * 40}},
             "no longer identifies built commit"),
            (tag_path, {"object": {"type": "blob", "sha": "a" * 40}},
             "does not identify a commit"),
            (tag_path, None, "returned non-zero exit status"),
        )
        with tempfile.TemporaryDirectory() as folder:
            for path, value, diagnostic in cases:
                with self.subTest(path=path, diagnostic=diagnostic):
                    result, calls = self._publish_fixture(
                        Path(folder), "0.1.0b2", {**responses, path: value},
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(diagnostic, result.stderr)
                    self.assertTrue(calls)
                    self.assertTrue(all(call[0] == "api" for call in calls))

    @unittest.skipUnless(
        os.name == "posix" and shutil.which("bash")
        and shutil.which("python3"),
        "The isolated GitHub CLI stub requires a POSIX shell and Python",
    )
    def test_publication_accepts_lightweight_tag(self):
        """Verify a matching direct commit ref without tag-object reads."""

        repo = "repos/DeepTrackAI/KiLin"
        with tempfile.TemporaryDirectory() as folder:
            result, calls = self._publish_fixture(
                Path(folder), "0.1.0b2", {
                    f"{repo}/releases?per_page=100": [[]],
                    f"{repo}/git/ref/tags/v0.1.0b2": {
                        "object": {"type": "commit", "sha": "a" * 40},
                    },
                },
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[-1][:2], ["release", "create"])


if __name__ == "__main__":
    unittest.main()
