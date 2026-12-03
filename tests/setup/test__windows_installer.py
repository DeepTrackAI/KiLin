"""Test the Windows installer's script and build contract.

Inno Setup and Windows are not needed: the checks read the installer script
and run the build script only where PowerShell exists. The real build,
silent installation and uninstallation run in the Windows CI workflow.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "setup/windows/kilin.iss"
BUILDER = ROOT / "setup/windows/build_installer.ps1"
POWERSHELL = shutil.which("pwsh") or shutil.which("powershell")


class TestInstallerScript(unittest.TestCase):
    """Keep the promises the installer makes to users."""

    def setUp(self) -> None:
        """Read the Inno Setup script as Inno Setup does (UTF-8 with BOM)."""

        raw = SCRIPT.read_bytes()
        self.assertTrue(raw.startswith(b"\xef\xbb\xbf"), "Inno needs a BOM")
        self.script = raw.decode("utf-8-sig").replace("\r\n", "\n")

    def test_installs_per_user_without_administrator_rights(self) -> None:
        for line in (
            "PrivilegesRequired=lowest",
            r"DefaultDirName={localappdata}\Programs\KiLin",
            "ArchitecturesAllowed=x64compatible",
        ):
            with self.subTest(line=line):
                self.assertIn(line, self.script)

    def test_runtime_is_versioned_and_picks_the_gpu_build(self) -> None:
        self.assertIn(r"{localappdata}\kilin\runtime", self.script)
        self.assertIn(r"RuntimeRoot() + '\{#AppVersion}'", self.script)
        self.assertIn("venv --python 3.12", self.script)
        self.assertIn("pip install --torch-backend auto", self.script)
        self.assertIn("'kilin[app]=={#AppVersion}'", self.script)

    def test_uv_runs_without_setups_redirection_guard(self) -> None:
        # Programs Setup starts inherit RedirectionGuard, which blocks the
        # folder link uv makes for Python with error 448.
        self.assertIn("RedirectionGuard=no", self.script)
        self.assertIn("PrivilegesRequired=lowest", self.script)

    def test_progress_page_follows_downloads_and_keeps_the_log(self) -> None:
        for text in (
            "CreateOutputProgressPage(",
            "ExecAndLogOutput(",
            "SaveStringToFile(InstallLog",
            "Pos('Downloading ', Line) = 1",
            "Pos('Downloaded ', Line) = 1",
            "' left'",
            "SetTimer(0, 0, 1000",
            "TNewMemo.Create(ProgressPage)",
            "external 'GetIfTable@iphlpapi.dll stdcall'",
            "Logged := 'Downloaded ' + Names[I]",
            "'downloaded'",
            "'downloading'",
        ):
            with self.subTest(text=text):
                self.assertIn(text, self.script)

    def test_finish_page_offers_the_install_log(self) -> None:
        section = self.script.split("[Run]")[1].split("[UninstallDelete]")[0]
        log = r"{localappdata}\kilin\runtime\install.log"
        self.assertIn(f'Filename: "{log}"', section)
        self.assertIn("postinstall shellexec", section)

    def test_earlier_installation_can_be_reinstalled_or_removed(self) -> None:
        start = self.script.index("function InitializeSetup")
        body = self.script[start:self.script.index("end;\n\n", start)]
        app_id = self.script.split("AppId={{")[1].split("}")[0]
        self.assertIn(f"Uninstall\\{{{app_id}}}_is1", self.script)
        for text in (
            "WizardSilent()",
            "'UninstallString'",
            "CompareVersions('{#AppVersion}', Version)",
            "Reinstall KíLín",
            "Upgrade to KíLín",
            "Remove KíLín",
        ):
            with self.subTest(text=text):
                self.assertIn(text, body)

    def test_version_comparison_recognizes_beta_rc_and_stable(
        self,
    ) -> None:
        """Protect the Inno Setup phase ordering and numeric components.

        Native installer runs still need to exercise actual upgrade dialogs.

        """

        for contract in (
            "function VersionSuffix(Part: String): String;",
            "function PhaseRank(Suffix: String): Integer;",
            "function PhaseNumber(Suffix: String): Integer;",
            "for I := 1 to 3 do",
            "Result := PartNumber(PartA) - PartNumber(PartB);",
            "Result := PhaseRank(SuffixA) - PhaseRank(SuffixB);",
            "Result := PhaseNumber(SuffixA) - PhaseNumber(SuffixB);",
            "if Suffix = '' then Result := 3",
            "Copy(Suffix, 1, 2) = 'rc' then Result := 2",
            "Copy(Suffix, 1, 1) = 'b' then Result := 1",
            "Copy(Suffix, 1, 1) = 'a' then Result := 0",
        ):
            with self.subTest(contract=contract):
                self.assertIn(contract, self.script)

    def test_failure_stops_setup_before_files_are_copied(self) -> None:
        start = self.script.index("function PrepareToInstall")
        body = self.script[start:self.script.index("end;\n\n", start)]
        self.assertIn("Result := 'KíLín could not be installed.", body)
        self.assertIn("if not RollbackRuntime() then", body)
        rollback = self.script.split("function RollbackRuntime()")[1]
        rollback = rollback.split("procedure CommitRuntime()")[0]
        self.assertIn("DelTree(Runtime, True, True, True)", rollback)
        self.assertIn("Result := RestoreRuntime(Runtime)", rollback)

    def test_reinstall_preserves_runtime_before_starting_uv(self) -> None:
        body = self.script.split("function PrepareToInstall(")[1]
        body = body.split("procedure DeinitializeSetup()")[0]
        self.assertIn("SetupMutex=KiLinSetup-", self.script)
        self.assertIn("Result := Runtime + '.rollback';", self.script)
        restore = body.index("if not RestoreRuntime(Runtime) then")
        preserve = body.index("if not RenameFile(Runtime, Backup) then")
        pending = body.index("RuntimePending := True;")
        install = body.index("RunUv(Uv, 'venv")
        self.assertLess(restore, preserve)
        self.assertLess(preserve, pending)
        self.assertLess(pending, install)
        self.assertNotIn("DelTree(Runtime,", body)
        self.assertIn("Could not preserve the previous runtime", body)

    def test_rollback_keeps_backup_if_restore_cannot_finish(self) -> None:
        restore = self.script.split("function RestoreRuntime(")[1]
        restore = restore.split("function RollbackRuntime()")[0]
        self.assertIn("if not DirExists(Backup) then Exit;", restore)
        remove = "if not DelTree(Runtime, True, True, True) then Exit;"
        self.assertIn(remove, restore)
        self.assertLess(restore.index(remove),
                        restore.index("RenameFile(Backup, Runtime)"))
        self.assertNotIn("DelTree(Backup", restore)
        rollback = self.script.split("function RollbackRuntime()")[1]
        rollback = rollback.split("procedure CommitRuntime()")[0]
        self.assertIn("if not RuntimePending then Exit;", rollback)
        self.assertIn("if Result then\n    RuntimePending := False", rollback)
        self.assertIn("Runtime rollback incomplete", rollback)
        deinit = self.script.split("procedure DeinitializeSetup()")[1]
        deinit = deinit.split("procedure CurStepChanged(")[0]
        self.assertIn("if RuntimePending then\n    RollbackRuntime();", deinit)

    def test_backup_is_retired_only_after_successful_setup(self) -> None:
        commit = self.script.split("procedure CommitRuntime()")[1]
        commit = commit.split("function Spec(")[0]
        self.assertIn("RuntimePending := False;", commit)
        self.assertIn("RenameFile(Backup, Runtime + '.retired')", commit)
        self.assertNotIn("DelTree(Backup", commit)
        cleanup = self.script.split("procedure CurStepChanged(")[1]
        self.assertLess(cleanup.index("if CurStep <> ssPostInstall then"),
                        cleanup.index("CommitRuntime();"))
        self.assertLess(cleanup.index("CommitRuntime();"),
                        cleanup.index("DelTree("))
        self.assertIn("ExtractFileExt(Found.Name)) <> '.rollback'", cleanup)

    def test_repair_variables_match_the_application(self) -> None:
        from kilin.gui._paths import APP_INSTALL_SPEC, APP_INSTALL_UV

        for name in (APP_INSTALL_UV, APP_INSTALL_SPEC):
            with self.subTest(name=name):
                self.assertIn(f'ValueName: "{name}"', self.script)
        self.assertEqual(self.script.count("uninsdeletevalue"), 2)

    def test_uninstall_keeps_projects_and_preferences(self) -> None:
        section = self.script.split("[UninstallDelete]")[1].split("[Code]")[0]
        removed = [
            line for line in section.splitlines() if line.startswith("Type:")
        ]
        self.assertEqual(
            removed,
            [r'Type: filesandordirs; Name: "{localappdata}\kilin\runtime"'],
        )

    def test_only_directives_start_with_a_hash(self) -> None:
        # The preprocessor reads every line starting with "#", indented or
        # not, as a directive: a line such as "#13#10 + ..." fails the build.
        directives = ("#if", "#else", "#endif", "#error", "#define")
        for number, line in enumerate(self.script.splitlines(), start=1):
            if line.lstrip().startswith("#"):
                with self.subTest(line=number):
                    self.assertTrue(line.lstrip().startswith(directives))

    def test_icon_exists(self) -> None:
        self.assertTrue((SCRIPT.parent / "kilin.ico").is_file())

    def test_terms_are_left_to_the_application(self) -> None:
        # As on macOS, the welcome dialog asks for the terms of use once.
        self.assertNotIn("LicenseFile=", self.script)
        self.assertTrue((ROOT / "kilin/gui/terms.txt").is_file())

    def test_builder_canonical_version_pattern(self) -> None:
        """Check the builder's explicit, case-sensitive ASCII syntax."""

        source = BUILDER.read_text(encoding="utf-8")
        pattern = re.search(r"^\$releasePattern = '([^']+)'$", source,
                            re.MULTILINE)
        self.assertIsNotNone(pattern)
        # .NET's strict end-of-string anchor is \z. Python's fullmatch
        # imposes the same requirement independently of its anchor syntax.
        regex = pattern.group(1).removesuffix(r"\z")
        self.assertIn("-cnotmatch $releasePattern", source)
        self.assertTrue(pattern.group(1).endswith(r"\z"))
        for version in ("0.1.0", "0.1.0b1", "0.1.0b999", "0.1.0rc1",
                        "0.1.0rc999", "10.20.30"):
            with self.subTest(version=version):
                self.assertIsNotNone(re.fullmatch(regex, version))
        for version in ("0.1.0b0", "0.1.0rc0", "0.1.0b02", "0.1.0rc02",
                        "00.1.0", "0.01.0", "0.1.00", "0.1.0b1000",
                        "0.1.0rc1000", "0.1.0B2", "0.1.0RC2",
                        "0.1.0b\u0662", "0.1.0.dev1", "0.1.0\n"):
            with self.subTest(version=version):
                self.assertIsNone(re.fullmatch(regex, version))


@unittest.skipUnless(POWERSHELL, "PowerShell is not available.")
class TestInstallerBuilder(unittest.TestCase):

    @unittest.skipIf(os.name == "nt", "Checks the refusal on other systems.")
    def test_builder_refuses_other_systems(self) -> None:
        result = subprocess.run(
            [str(POWERSHELL), "-NoProfile", "-File", str(BUILDER)],
            cwd=ROOT,
            env={**os.environ, "OS": "NotWindows"},
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Build the Windows installer on Windows", result.stderr)

    def test_builder_validates_before_touching_staging(self) -> None:
        """Exercise the actual PowerShell entry point without build tools."""

        with TemporaryDirectory() as folder:
            root = Path(folder)
            builder = root / "setup" / "windows" / BUILDER.name
            builder.parent.mkdir(parents=True)
            shutil.copyfile(BUILDER, builder)
            manifest = root / "pyproject.toml"
            stage = root / "dist" / ".kilin-windows"
            stage.mkdir(parents=True)
            sentinel = stage / "preserve.txt"
            for version, valid in (
                ("0.1.0b0", False), ("0.1.0b02", False),
                ("0.1.0rc1000", False), ("00.1.0", False),
                ("0.1.0B2", False), ("0.1.0", True),
                ("0.1.0b999", True), ("0.1.0rc999", True),
            ):
                with self.subTest(version=version):
                    stage.mkdir(parents=True, exist_ok=True)
                    sentinel.write_bytes(b"existing staging")
                    manifest.write_text(
                        f'[project]\nversion = "{version}"\n',
                        encoding="utf-8",
                    )
                    result = subprocess.run(
                        [str(POWERSHELL), "-NoProfile", "-ExecutionPolicy",
                         "Bypass", "-File", str(builder)],
                        cwd=root, env={**os.environ, "OS": "Windows_NT",
                                      "UV_BINARY": str(root / "missing-uv")},
                        capture_output=True, text=True, errors="replace",
                        timeout=30, check=False,
                    )
                    self.assertNotEqual(result.returncode, 0)
                    if valid:
                        self.assertIn("uv is needed", result.stderr)
                    else:
                        self.assertIn("Unsupported KiLin release version",
                                      result.stderr)
                        self.assertEqual(sentinel.read_bytes(),
                                         b"existing staging")


if __name__ == "__main__":
    unittest.main()
