# Building and validating KíLín for macOS and Windows

The authoritative [versioning policy](versioning.md) defines version
ownership, compatibility, and contributor obligations.

## Scope and limitations

The macOS application is an Apple Silicon launcher containing `uv`, a
shell entry point, and optionally a wheel from this checkout. On first
launch, it downloads Python 3.12 and installs KíLín's dependencies.
Model downloads are separate, user-initiated operations. The runtime
and project data are not bundled into the disk image.

The Python package is distributed separately through PyPI. Each `v*`
release tag also starts `.github/workflows/native_release.yml`, which
builds the corresponding macOS DMG and Windows installer from that exact
tag and attaches both to its GitHub Release after native CI checks pass.
These **experimental** installers are not signed public-production builds:
macOS uses ad-hoc signing rather than Developer ID signing and is **not
notarized**; Windows is unsigned. Gatekeeper or SmartScreen may block
ordinary installation. No signing credentials are used by this workflow.

The release sequence is `0.1.0b1` → `0.1.0b2` → `0.1.0b3` → `0.1.0b4` →
`0.1.0rc1` → `0.1.0`, with matching immutable Git tags. Installer specs must
match the exact PyPI version. On macOS, `CFBundleShortVersionString` uses the
numeric base (`0.1.0` for all six), while `CFBundleVersion` distinguishes the
release stages: `0.1.1001`, `0.1.1002`, `0.1.1003`, `0.1.1004`, `0.1.2001`,
and `0.1.3000`, respectively.
Later patch numbers occupy higher ranges.
On Windows, update comparisons use the semantic order beta < RC < stable.

To build from the published PyPI version or from a checkout wheel:

```sh
bash setup/macos/build_app.sh
bash setup/macos/build_app.sh --wheel
```

Both commands write `dist/KíLín.app` and `dist/KíLín.dmg`. They
preserve previous outputs until the replacement succeeds. Use
`KILIN_SKIP_FINDER_LAYOUT=1` in unattended builds to avoid Finder
permission prompts; the resulting DMG has the standard layout.

## Native development and CI verification

On an Apple Silicon Mac with Xcode command-line tools, `uv`, and Python
3.12:

```sh
python -m pytest -q
python -m tests
KILIN_SKIP_FINDER_LAYOUT=1 bash setup/macos/build_app.sh --wheel
bash tests/setup/check_macos_app.sh --wheel
```

The checker examines the generated application and disk image: bundled
`uv` architecture, expanded launcher, Info.plist, ad-hoc code signature,
DMG integrity, and the application and Applications shortcut in the
mounted image. It verifies both exact bundle version strings against
`pyproject.toml`, checks the expanded launcher installation source, and
compares the mounted application's plist, launcher and uv with the build.
It verifies the ad-hoc code signature of both the built and mounted app.
For a bundled wheel it verifies the filename, internal name/version metadata
and the SHA-256 checksum from the launcher in both copies. Use `--wheel`
for a checkout-wheel build to reject a missing wheel; omit it to check a
PyPI-pinned build. The checker requires Python 3.12 or later. It does
**not** install Python packages, exercise the real GUI, or establish
Gatekeeper acceptance.

The `.github/workflows/macos_app.yml` workflow performs this native
build and inspection on an Apple Silicon runner, plus the deterministic
launcher, updater, backend-repair and builder tests. It uses no Apple
Developer credentials and does not notarize or publish on its own.
Branch/PR runs remain path-filtered; manual execution remains available.
Tag releases reuse these checks without path filtering. Because skipped
path-filtered jobs may remain pending as required checks, do not make
this workflow an unconditional branch-protection requirement.
A manually downloaded CI image is a **development artifact**, not a
validated public release.

## Upgrading from beta 3

Before upgrading, close KíLín and back up the complete managed projects
folder and user plugin folder, as for beta 2 below. No settings, custom
project types or tools need changes: project-type schema generation 2 and
the Python tool API generation 1 are unchanged.

Code projects rebuild their code graph once, on first use, because its
format changed: files that share a module name are now kept apart.
Reference checks list a supported verdict whose quote was not found, was
too short to check, or was not given as unrated and to check, rather than
as a rated suggestion; review anything that reads these results. On Linux and macOS, source files whose names contain a backslash
or begin with a drive letter (such as `c:notes.md`) are skipped and listed
with their reason, rather than stopping the scan.

From beta 2, also follow the steps below.

## Upgrading from beta 2

Before upgrading, close KíLín and back up the complete managed projects
folder and user plugin folder. Retain the previous backups until you have
opened representative projects, verified their sources and conversation
history, and successfully answered a question in the new version.

Custom project types must be reviewed against
[project-type schema generation 2](PROJECT_TYPE_SCHEMA.md) before changing
their declared generation. In particular, `conversation_memory.max_hits`
now counts turns, with up to two eligible messages each. Adjust its value
if needed to retain a comparable memory budget. The Python tool API stays
at generation 1. Remove the obsolete `candidates: mentions` key from
custom `batch_classify` tool settings and any saved project profile
overrides; mention scanning is now the sole candidate-selection mechanism.
Do not modify historical project creation records or traces. Unsupported
custom definitions are reported rather than silently migrated.

For Apple Silicon, test both a clean and an upgraded runtime on macOS 14.
Confirm that the pinned OpenCV builds import, local scanned-PDF OCR works,
and an MLX model can answer. The smoke checker inspects installer integrity
but does not perform those runtime checks.

## Manual acceptance for trusted testers

Test a locally built DMG on a real Apple Silicon Mac, preferably from a
fresh user account. macOS may block the app because it is not Developer
ID signed or notarized. If the source is trusted, open the app once,
close the warning, then click **Open Anyway** for KíLín in **System
Settings → Privacy & Security** and confirm; this allows only that app.
Never advise disabling Gatekeeper or removing quarantine
indiscriminately. The Windows equivalent, **More info → Run anyway**, is
described under [Windows installer](#windows-installer).

The public beta still includes the desktop's invitation-passkey prompt.
Before distributing a native build, confirm its behavior on a fresh user
account and communicate passkeys separately to the intended testers.
The prompt is local to the client; it is not an access restriction for
public Python source code or a security boundary.

Before sharing with trusted testers:

1. Check the package version, authors, and licence with the release
   metadata tests and installed-wheel verification in
   [Development](development.md).
2. Verify the copied `.app` and mounted DMG against the native checker.
   Record the macOS version, architecture, build command, and hash of
   the supplied artifact.
3. On a fresh user account, check the GUI passkey prompt before the main
   window. Incorrect input must stay in the dialog; Quit must close the
   application. Correct input must open the GUI and persist across restarts.
   Then check first-launch installation, network failures, and the welcome
   dialog's terms acceptance and retry behavior.
4. Test the explicitly confirmed projects folder, synchronization
   warning, alternative folders, and discovery of earlier projects.
   Confirm no existing data is moved without user action.
5. Verify MLX and PyTorch repair guidance in the app-managed runtime,
   including when `pip` is unavailable. Test an explicit model download
   and a basic model answer when hardware and weights are available.
6. Upgrade from an earlier build using the versioned runtime layout; check
   activation of the new runtime, preservation of the previous one,
   interrupted installation recovery, and that failed updates do not
   silently run an old release. Verify that an obsolete `runtime/app`
   installation is left untouched and never selected.
7. Stop and reopen a saved project; verify conversations, checkpoints,
   traces, and project files survive the upgrade.

These remain manual checks until real GUI and backend integration tests
are available in the native environment. Passing the CI smoke check
does not guarantee that an unnotarized app will open without a macOS
security prompt on other machines.

## Windows installer

`setup/windows/kilin.iss` is an Inno Setup script for 64-bit Windows; on
Windows, with uv 0.8 or later and Inno Setup 6, build it with:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File setup\windows\build_installer.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File setup\windows\build_installer.ps1 -Wheel
```

Both write `dist\KiLin-Setup-<version>.exe`. The first installs the
matching version from PyPI; `-Wheel` bundles a wheel of this checkout.
The installer holds only uv, an icon and the optional wheel:

- It installs for the current user, without administrator rights, into
  `%LOCALAPPDATA%\Programs\KiLin`.
- Before copying any file, uv downloads Python 3.12 and installs
  `kilin[app]` into `%LOCALAPPDATA%\kilin\runtime\<version>`, with
  `--torch-backend auto`: the CUDA build of PyTorch for an NVIDIA GPU, the
  CPU build otherwise (PyPI alone has only the CPU build on Windows). A
  failure stops Setup with a message and the log
  `%LOCALAPPDATA%\kilin\runtime\install.log`; an earlier version is
  untouched. During a same-version reinstall, Setup first renames the old
  runtime to `<version>.rollback` and installs the replacement at the
  original path (Python virtual environments contain absolute paths).
  On a failed installation or cancellation before Setup finishes installing
  its files, the previous runtime is restored at that path. After a
  successful installation, Setup renames the backup to `<version>.retired`
  before cleanup. If the rename fails, the intact backup is kept instead.
  Other versions' runtimes and retired directories are removed when
  possible; intact rollback directories are not recursively deleted.
- There is no licence page. As on macOS, the welcome dialog shows the
  terms of use on first launch and records their acceptance.
- The Start-menu shortcut opens `kilin-gui.exe` without a console window.
- `KILIN_APP_UV` and `KILIN_APP_SPEC` are set in the user environment so
  the application's backend-repair commands use the same uv and build, as
  the macOS launcher does.
- Uninstalling removes the program and the runtime, and keeps projects
  and preferences.

If KíLín is already installed, Setup first compares versions and offers
to upgrade (a newer installer), reinstall (the same version, for example
to repair it) or install the older version, or to remove KíLín.

Close KíLín and any other process using its runtime before installing or
repairing it. A named mutex serializes instances of the updated Setup
within the same Windows session.
If Windows prevents moving the existing runtime, Setup stops without
removing it. If Setup is forcibly terminated during a reinstall, or a
locked file prevents rollback, the intact `<version>.rollback` directory
is retained; rerun the same-version installer after closing the application
to recover it. Do not delete that directory manually. The shortcut may be
unusable until recovery finishes. A complete replacement requires room for
both runtimes during the installation. Failure or cancellation can still
leave Python downloads or a partial cache, but does not intentionally
modify projects, preferences or user plugins.

While uv installs, a progress page shows the percentage, the size
downloaded and an estimate of the time left, above a list of the large
downloads, such as PyTorch, each marked downloading or downloaded, newest
first. uv only reports when a file starts and ends, so the progress
follows the bytes the busiest network interface receives; other traffic
at the same time makes it run slightly ahead. The first install takes
several minutes.

On the last page, **Show the install log** opens `install.log`. It lists
each large download as `Downloaded torch (2.4 GiB)`, then the installed
packages and their versions as lines starting with `+`.

**The installer is not code-signed.** Windows SmartScreen shows "Windows
protected your PC" for it; testers who trust the build choose **More
info → Run anyway**. Signing for public release needs a code-signing
certificate (or a signing service such as Azure Trusted Signing), a
separate decision like Apple notarization.

The `.github/workflows/windows_app.yml` workflow builds the installer with
a checkout wheel on a Windows runner, installs it silently, checks the
runtime using its own Python in isolated mode (`-I`), verifies the import
origin and exact application/distribution/manifest version agreement,
imports the GUI and backend dependencies, checks the shortcut and repair
variables, forces a same-version reinstall to fail without network access
or cached packages, verifies rollback after both ordinary failure and a
simulated interrupted reinstall, then reinstalls successfully and uninstalls.
Every run uploads the unsigned installer as an Actions artifact. Release-tag
runs additionally use this validated artifact in the GitHub Release.
Before relying on a build, also test on a real Windows PC: first install,
update over an earlier version, a failed same-version reinstall and
recovery, an NVIDIA computer, a model download and a basic answer.

## Automatic native release assets

Push an annotated tag matching the version in `pyproject.toml`, such as
`v0.1.0b4`, after validating the tagged commit. The tag workflow checks
the generated PyPI README and calls both reusable platform workflows.
It packages `KiLin-<version>-macos-arm64.dmg`,
`KiLin-Setup-<version>.exe`, and `SHA256SUMS.txt` for that same tag.
Beta (`b`) and release-candidate (`rc`) tags create GitHub prereleases;
stable tags create ordinary releases. The publisher creates the GitHub
Release only after **both** platform jobs succeed, or attaches to a
pre-existing release without replacing any asset. The tag validator and
both native builders enforce the canonical version syntax in the
[versioning policy](versioning.md#application-version). Before uploading,
the publisher checks that the tag still resolves to the validated source
commit, the existing release (if any) has the matching prerelease status,
and none of the three intended asset names is already present. API errors
stop publication rather than being treated as absence. Existing assets must
be dealt with explicitly; reruns do not silently replace binaries. The
preflight is not an atomic transaction with GitHub: do not concurrently
change a tag, release, or its assets.

The publishing job alone receives `contents: write` permission. Native
build/test jobs run read-only and upload temporary Actions artifacts.
No PyPI publication, Apple Developer signing or Windows code signing is
performed. If either native workflow fails, no new GitHub Release is
created. Push tags using a maintainer credential rather than from another
workflow using `GITHUB_TOKEN`, as GitHub does not trigger new workflows
from most such token-authenticated events. If the release already exists
as a draft, attaching assets does not automatically publish that draft.
Published immutable releases cannot accept further assets; create the
tag before publishing a release manually. See the
[public prerelease procedure](development.md#public-prerelease-sequence).
Verify both native jobs, the published native asset names and checksums
before explicitly approving and separately publishing the reviewed wheel
and source distribution to PyPI.

## Native signing and notarization (deferred)

We are deliberately **not implementing notarization** or a credentialed
Developer ID release process. Public distribution with the usual
Gatekeeper experience would require separate decisions and access to an
Apple Developer Program account. No developer credentials or
notarization commands are needed for the documented build and
verification workflow.

Before publishing a source/PyPI release, validate the generated
`README.pypi.md` against `README.md` and `pyproject.toml`. The repository
README uses relative paths; the PyPI version must link to the same
immutable release tag, including raw logo images. Validate the exact
tagged source and artwork rights before upload. Follow the
[README publication contract](readme_publication.md) and the
[release checklist](development.md#public-prerelease-sequence).


## Plugin acceptance before release

Run both complete repository test runners and the distribution workflow at
the exact release head. The distribution check verifies the source authoring
pack and executes it through the isolated installed wheel. The native smoke
workflows exercise platform lifecycle behavior; the Windows installer also
checks that user plugin files survive reinstall and uninstall. The macOS
launcher upgrade regression checks user plugin preservation separately from
runtime installation. On each supported native platform, additionally open
Settings > Plugins, validate and install a trusted example, close all runtimes,
restart, verify availability, then update and remove it. Verify saved
workspaces and user plugins survive application upgrades/removal. See
[plugin authoring](PLUGIN_AUTHORING.md). Native dialog and real-model checks
are not established by the model-free checker alone.

## Related

[Development](development.md), [README publication](readme_publication.md),
[GUI architecture](gui_architecture.md),
[Configuration](configuration.md), [Security](security.md).
