# Installers for macOS and Windows

For people who build, check or publish the installers: what they contain, what
they do on a user's computer, and what to test before a release. The steps of a
release, from the version number to PyPI, are in
[Development](development.md#public-prerelease-sequence), the rules for version
numbers in the [versioning policy](versioning.md). Users find what they need in
the [README](../README.md#installation) and in [Upgrading](upgrading.md).

## Both installers at a glance

| | macOS | Windows |
| --- | --- | --- |
| Needs | Apple Silicon, macOS 14 or later | 64-bit Windows 10 or 11 |
| File of a release | `KiLin-<version>-macos-arm64.dmg` | `KiLin-Setup-<version>.exe` |
| Contains | `uv`, a launcher and the icon; optionally a wheel of the checkout | `uv` and an icon; optionally a wheel of the checkout |
| Python 3.12 and `kilin[app]` are installed | When the app is started for the first time | While Setup runs |
| Backend | MLX | PyTorch, for CUDA or CPU as `uv` detects |
| The runtime is in | `~/Library/Application Support/kilin/runtime/` | `%LOCALAPPDATA%\kilin\runtime\` |
| Signed | Ad hoc, not notarized | No |
| Built by | `setup/macos/build_app.sh` | `setup/windows/build_installer.ps1` |
| Checked on GitHub by | `macos_app.yml` | `windows_app.yml` |

Neither contains the runtime, a model or data of a project. Models are
downloaded later, when the user asks for them. The Python package on PyPI is
published separately. The installers of a release carry the wheel of their tag;
one without a wheel installs exactly its own version from PyPI.

**Both are experimental.** They are not signed for the public, so Gatekeeper or
SmartScreen may block them; [Signing](#signing) tells why.

### Version numbers in the installers

The version in `pyproject.toml` decides; an installer names exactly this one.
macOS accepts only numbers in its own two fields:

| Field | Value | For `0.1.0b4` |
| --- | --- | --- |
| `CFBundleShortVersionString` | The version without its stage | `0.1.0` |
| `CFBundleVersion` | The same, with the last number replaced by patch × 10000 + 1000 + n for beta n, + 2000 + n for release candidate n, + 3000 for a stable version | `0.1.1004` |

So every later release has a higher number. The Windows installer compares the
versions themselves: beta before release candidate before stable.

## macOS application

### Build the macOS application

On an Apple Silicon Mac with the Xcode command-line tools, `uv` and Python 3.12:

```sh
bash setup/macos/build_app.sh
bash setup/macos/build_app.sh --wheel
```

The first app installs KíLín from PyPI, the second one from a wheel of this
checkout that it carries. Both commands write `dist/KíLín.app` and
`dist/KíLín.dmg`.

- **`uv`:** the builder follows symbolic links such as Homebrew's, checks that
  the target is an Apple Silicon program, and bundles that. `UV_BINARY` names
  another one, instead of the one in `PATH`.
- **Earlier outputs** stay until the new ones are complete. The builder works in
  a private temporary folder in `dist/`, removes it after success and after
  handled failures, and puts the previous app and DMG back after an ordinary
  error. An interruption during the last two renames is not covered, so keep
  release files elsewhere too.
- **Other files:** `dist/kilin-*.whl` and the folder `build/` of the checkout are
  not touched, although the packaging backend may use `build/` for its own
  files. With `--wheel`, the wheel goes into the app and not into `dist/`.
- **Finder** may ask for permission to arrange the window of the DMG. Without
  it, the DMG has the standard layout. Set `KILIN_SKIP_FINDER_LAYOUT=1` where
  nobody can answer.

### What the launcher installs

On first launch, the app installs Python 3.12 and `kilin[app]` into `runtime/`,
with the log `install.log`, and removes its own download cache afterwards.
Removing `runtime/` removes the environments of the app, but no projects or
preferences, which are beside it.

```text
runtime/
├─ active                  one line: releases/<release-id>
├─ install.log
├─ .install.lock           stays; the system locks it, not its existence
└─ releases/
   └─ <release-id>/        a virtual environment, complete with .installed
```

`<release-id>` is the SHA-256 digest of the complete requirement and of the
checksum of the bundled wheel, if there is one. So a wheel that was built again
with the same version but other bytes gets a folder of its own. An environment
is never renamed, because its scripts contain absolute paths.

**A release becomes active in one step.** The launcher checks the entry points
of `kilin-gui` and Python and the metadata of the installed package, writes
`.installed`, and only then replaces the file `active` atomically. A crash
before that leaves the previous release active; a crash after it, the new one.
The next start builds an incomplete, inactive folder of the requested release
again, and uses one that is complete but not active yet. Without a file `active`,
it installs or reuses the requested release. It reuses a release only with the
exact identifier, `.installed`, and executable entry points for Python and the
app. While it installs, macOS shows its messages as notifications and alerts.

### Updates, failures and locks on macOS

- **A failed update** keeps the working release and its selection, but a newer
  app **never starts the older release without saying so.** It reports the
  failure, to be corrected and tried again.
- **Earlier releases stay on the disk,** because another process may still use
  one. Environments with models' backends are large; remember this when you
  update often or rebuild wheels.
- **One installation at a time:** `lockf` of the system holds
  `runtime/.install.lock`, and the kernel frees it when the installer ends, also
  after a crash. **Do not delete this file** to clear an installation that
  hangs. Another start waits up to five minutes and then reports an error;
  `KILIN_INSTALL_LOCK_TIMEOUT` sets 0 to 600 seconds. If the folder or the lock
  file cannot be created, the launcher stops with an error and does not call
  `uv`.
- **Links:** the managed runtime, `releases/`, the folder of a release, its
  `bin`, the script of the app and the marker must not be symbolic links, nor
  the lock, the log, the Python installation and the cache before they are
  written. The Python of an environment may be a link, and so may folders above
  the runtime. This protects the managed entries, not against programs that
  change files at the same time.
- **Folders of older apps:** `runtime/app` is neither used nor removed. A file
  `active` with `app` or other invalid content is refused and not changed: stop
  older apps, and look at it before you try again. A folder `runtime/.installing`
  is not removed, because an old installer could still run; remove it by hand
  only after all older apps are closed. It has nothing to do with
  `.install.lock`.

### Check the macOS application

```sh
python -m pytest -q
python -m tests
KILIN_SKIP_FINDER_LAYOUT=1 bash setup/macos/build_app.sh --wheel
bash tests/setup/check_macos_app.sh --wheel
```

The checker needs Python 3.12 or later. Leave out `--wheel` for an app that
installs from PyPI; with it, an app without a wheel is refused. It checks

- in the app and in the mounted image: the architecture of `uv`, the launcher
  with its installation source, `Info.plist` with both version fields against
  `pyproject.toml`, and the ad-hoc signature; the image has the same launcher,
  `Info.plist` and `uv` as the build;
- in the image: that it is intact, and has the app and the shortcut to
  Applications;
- of a bundled wheel: its file name, the name and version inside, and the
  checksum in the launcher, in both copies.

It does **not** install a Python package, open the app, or show that Gatekeeper
accepts it.

`macos_app.yml` builds and checks the app in the same way on an Apple Silicon
runner, and runs the tests of the launcher, the updater, the repair of a backend
and the builder. These tests use temporary copies, with `osascript` replaced, so
that they open no dialogs and need no desktop. They do not replace a test of the
real app with the system's `lockf` on a Mac. A disk image that is downloaded
from a run is a **development artifact**, not a release.

## Windows installer

### Build the Windows installer

`setup/windows/kilin.iss` is a script for Inno Setup. On Windows, with uv 0.8 or
later and Inno Setup 6:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File setup\windows\build_installer.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File setup\windows\build_installer.ps1 -Wheel
```

Both write `dist\KiLin-Setup-<version>.exe`. The first one installs KíLín from
PyPI, the second one from a wheel of this checkout that it carries.

### What Setup installs

- The program goes into `%LOCALAPPDATA%\Programs\KiLin`, for the current user and
  without administrator rights.
- **Before it copies a file,** `uv` downloads Python 3.12 and installs
  `kilin[app]` into `%LOCALAPPDATA%\kilin\runtime\<version>`. With
  `--torch-backend auto`, an NVIDIA GPU gets the CUDA build of PyTorch and every
  other computer the CPU build; PyPI alone has only the CPU build for Windows.
- The shortcut in the Start menu opens `kilin-gui.exe` without a console window.
- `KILIN_APP_UV` and `KILIN_APP_SPEC` are set for the user, so that KíLín's
  commands for repairing a backend use the same `uv` and the same build. The
  macOS launcher does this too.
- There is no licence page. As on macOS, the welcome dialog shows the terms of
  use when KíLín starts for the first time, and records the agreement.
- Uninstalling removes the program and the runtime, and keeps projects and
  preferences.

While `uv` installs, a page shows the percentage, the size downloaded and an
estimate of the time left, above a list of the large downloads such as PyTorch,
newest first. `uv` reports only the start and the end of a file, so the progress
follows the bytes that the busiest network interface receives, and other traffic
makes it run slightly ahead. The first installation takes several minutes. On
the last page, **Show the install log** opens `install.log`: each large download
as `Downloaded torch (2.4 GiB)`, then the installed packages with their
versions, in lines that begin with `+`.

### Updates, failures and locks on Windows

If KíLín is installed already, Setup compares the versions and offers to upgrade,
to reinstall the same version, for example to repair it, to install the older
version, or to remove KíLín. Close KíLín and everything else that uses its
runtime first.

- **A failure** stops Setup with a message and the log
  `%LOCALAPPDATA%\kilin\runtime\install.log`. An earlier version is untouched.
- **The same version again:** Setup renames the runtime to `<version>.rollback`
  and installs the new one in its place, because environments contain absolute
  paths. This needs room for both. If the installation fails or is cancelled
  before Setup has installed its files, the previous runtime goes back. After
  success, Setup renames the backup to `<version>.retired` and then removes it;
  if the renaming fails, the intact backup stays.
- **Runtimes of other versions** and retired folders are removed if possible. An
  intact `.rollback` folder is never emptied.
- **If Setup is ended by force** while it reinstalls, or a locked file prevents
  the way back, `<version>.rollback` stays. Close KíLín and run the installer of
  the same version again to get it back. Do not delete this folder by hand. The
  shortcut may not work until then.
- **If Windows does not let Setup move the runtime,** Setup stops and removes
  nothing.
- **One Setup at a time:** a named mutex lets only one run in a Windows session.
- A failure or cancellation can leave Python downloads or a part of the cache,
  but does not change projects, preferences or the user's plugins on purpose.

### Check the Windows installer

`windows_app.yml` builds the installer with a wheel of the checkout on a Windows
runner, and then

1. installs it silently, and checks the runtime with its own Python in isolated
   mode (`-I`): where KíLín is imported from, that application, package and
   manifest have the same version, and that the app and the backend can be
   imported;
2. checks the shortcut and both variables;
3. lets a reinstallation of the same version fail, without network and without
   cached packages, and checks the way back after an ordinary failure and after
   one that was interrupted;
4. reinstalls with success, and uninstalls.

Every run keeps the unsigned installer as an artifact.

## Automatic native release assets

An annotated tag `v<version>` that matches `pyproject.toml` starts
`native_release.yml`. It checks the generated PyPI README, runs both workflows
above for exactly this tag, without a filter for paths, and packs both installers
and `SHA256SUMS.txt`.

- **The GitHub release is created only after both jobs have succeeded.** Tags
  with `b` or `rc` make a prerelease, stable tags an ordinary release.
- **Nothing is replaced.** If the release exists already, the files are attached
  to it. Before that, the workflow checks that the tag still names the commit
  that was built, that the release has the matching prerelease status, and that
  none of the three names is there. An error of the API stops it and does not
  count as "not there". Whoever repeats a run has to deal with existing files
  first.
- **This check and the upload are not one step** for GitHub: do not change the
  tag, the release or its files meanwhile.
- The tag check and both builders accept only the versions of the
  [versioning policy](versioning.md#application-version).
- Only the publishing job may write (`contents: write`). The jobs that build and
  test may only read, and pass their files on as temporary artifacts.
- Nothing is sent to PyPI, and nothing is signed for Apple or Windows.

Push the tag with a maintainer's credential: GitHub starts no workflow for most
events that come from another workflow with `GITHUB_TOKEN`. Attaching files does
not publish a draft, and a published immutable release accepts no more files, so
create the tag before you publish a release by hand.

Both platform workflows also run for pull requests and pushes, but only if
certain paths change, and can be started by hand. A run that is skipped for its
paths can stay pending as a required check, so do not require them for every
branch.

Look at both jobs, the names of the files and the checksums before you approve
and publish the reviewed wheel and source distribution on PyPI, as in the
[procedure](development.md#public-prerelease-sequence).

## Manual acceptance

GitHub cannot test the real app with a model. These checks need real computers.

### On macOS

Test a locally built DMG on an Apple Silicon Mac, best with a fresh user account.
macOS may block the app. If you trust the source, open it once, close the
warning, click **Open Anyway** for KíLín in **System Settings → Privacy &
Security**, and confirm; this allows only this app. Never advise anybody to
switch Gatekeeper off or to remove quarantine from everything.

1. Check version, authors and licence with the tests of the release metadata and
   of the installed wheel in [Development](development.md).
2. Check the copied app and the mounted DMG with the
   [checker](#check-the-macos-application). Note the version of macOS, the
   architecture, the build command and the hash of the file.
3. **Passkey:** it is asked for before the main window. A wrong one stays in the
   dialog, Quit closes KíLín, the right one opens the app and holds after a
   restart. Give passkeys to testers separately. The question is local: it is
   neither an access control for the public source code nor a security boundary.
4. **First launch:** the installation, a missing network, and the welcome dialog
   with its terms and another try.
5. **Projects folder:** the confirmed one, the warning about synchronization,
   other folders, and earlier projects that are found. No data moves without the
   user.
6. **Backends:** the advice for repairing MLX and PyTorch, also without `pip`.
   Download a model and get a simple answer.
7. **Update from an earlier build** with the versioned runtime: the new runtime
   becomes active, the previous one stays, an interrupted installation recovers,
   and a failed update does not start an old release without saying so. A folder
   `runtime/app` is not touched and never chosen.
8. **A saved project** opens again: chats, checkpoints, traces and files are
   there, as [Upgrading](upgrading.md) promises.
9. **A new and an updated runtime on macOS 14:** the pinned OpenCV builds can be
   imported, a scanned PDF is recognized locally, and an MLX model answers.

A build that passes on GitHub can still show a security warning on another Mac.

### On Windows

SmartScreen shows "Windows protected your PC"; testers who trust the build choose
**More info → Run anyway**. Test on a real computer: a first installation, an
update over an earlier version, a failed reinstallation of the same version and
its recovery, a computer with an NVIDIA GPU, a model download and a simple
answer.

### Plugins

Run both complete test runners and the package workflow at the exact commit of
the release. The package check runs the examples for plugin authors through the
installed wheel; the Windows workflow also checks that the user's plugins stay
after reinstalling and uninstalling, and the tests of the macOS launcher that
they stay after an update.

On each platform, also open **Settings → Plugins**, check and install a trusted
example, close every KíLín, start it again and use the example, then update and
remove it. Saved projects and the user's plugins have to survive an update and
the removal of KíLín. See [Plugin authoring](PLUGIN_AUTHORING.md). The checker
without a model does not cover the native dialogs and real models.

## Signing

**KíLín is not notarized, and has no Developer ID release, on purpose.** Opening
the app without a warning would need an account in the Apple Developer Program,
and a decision of its own. For Windows, the same holds for a certificate or a
service such as Azure Trusted Signing. No credentials are needed or used to
build, check and publish as described here.

## Related

[Upgrading](upgrading.md), [Development](development.md),
[Versioning](versioning.md), [README publication](readme_publication.md),
[GUI architecture](gui_architecture.md),
[Configuration](configuration.md), [Security](security.md).
