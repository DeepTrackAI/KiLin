<!-- Generated from README.md by setup/generate_pypi_readme.py; do not edit. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)"
            srcset="https://raw.githubusercontent.com/DeepTrackAI/KiLin/v0.1.0b3/assets/brand/11-lockup-horizontal-dark.svg">
    <img src="https://raw.githubusercontent.com/DeepTrackAI/KiLin/v0.1.0b3/assets/brand/10-lockup-horizontal-light.svg"
         alt="KíLín mosaic qilin mascot and wordmark" width="620">
  </picture>
</p>

<p align="center"><strong>Your AI. Your Knowledge. Your Control.</strong></p>

<p align="center">
  <a href="https://github.com/DeepTrackAI/KiLin/releases/tag/v0.1.0b3">
    <img src="https://img.shields.io/badge/release-0.1.0b3%20beta-orange"
         alt="0.1.0b3 beta release"></a>
  <img src="https://img.shields.io/badge/Python-3.12-blue"
       alt="Python 3.12">
  <a href="https://github.com/DeepTrackAI/KiLin/blob/v0.1.0b3/LICENSE">
    <img src="https://img.shields.io/badge/license-Apache--2.0-blue"
         alt="Apache License 2.0"></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#getting-started">Getting started</a> ·
  <a href="#tutorials-and-documentation">Documentation</a> ·
  <a href="#citation">Citation</a> ·
  <a href="#license-and-attribution">License</a>
</p>

## Overview

**KíLín** is a local, extensible AI assistant for scientific, technical,
and general knowledge work. It combines locally run language models,
project-specific sources, retrieval-augmented generation (RAG), configurable
tools, and persistent conversations. Users control their models, projects,
and data without depending on a remote AI service for every answer.

KíLín provides six built-in project types for code, literature, writing,
grounded brainstorming, creative brainstorming, and researcher-directed
reviewing. Source-grounded responses reference project files for independent
inspection. Projects can organize selected files by role and relationship,
while citations retain their original physical source locations.

**Version `0.1.0b3` (beta):** This is the third public beta.
Backward compatibility of public interfaces and saved project
formats is not guaranteed before the stable release.

**Upgrading from beta 2:** Back up your managed projects and user plugins
before updating. Review custom project-type definitions against
[schema generation 2](https://github.com/DeepTrackAI/KiLin/blob/v0.1.0b3/docs/PROJECT_TYPE_SCHEMA.md); memory `max_hits`
now counts turns, not individual messages. Remove the obsolete
`candidates: mentions` setting from custom `batch_classify` configurations
and saved tool overrides. See the 
[upgrade guidance](https://github.com/DeepTrackAI/KiLin/blob/v0.1.0b3/docs/release.md#upgrading-from-beta-2).

<p align="center">
  <a href="https://play.ki.se/media/t/0_vkyrp51c">
    <img src="https://raw.githubusercontent.com/DeepTrackAI/KiLin/v0.1.0b3/assets/demo/kilin_demo_poster.jpg"
         alt="Watch the KíLín demo video (6 min)" width="640"></a>
</p>

## Installation

**KíLín `0.1.0b3` requires Python 3.12.** The supported setup targets are
native Apple Silicon macOS and Linux (x86-64 or ARM64). Windows x64 support
is experimental; Intel macOS and Rosetta are not supported by the current
setup. Language model inference runs locally. Package and model downloads
require network access unless previously cached.

### Python package

Once this version is available on PyPI, install the GUI and its model
backend in a Python 3.12 environment:

```sh
python -m pip install "kilin[app]==0.1.0b3"
kilin-gui
```

The `app` extra installs the graphical interface and the platform-default
computation backend (MLX on supported Apple Silicon Macs, PyTorch elsewhere).
The core package (`kilin==0.1.0b3`) includes local PDF recognition (OCR)
and its pinned recognition weights, but neither an LLM backend nor the
GUI. No separate OCR extra is needed. The `mlx` and `torch` extras select
a backend explicitly, and the `gui` extra adds the graphical interface
without either backend. See the
[model-management guide](https://github.com/DeepTrackAI/KiLin/blob/v0.1.0b3/docs/model_management.md) for backend selection.

### Experimental desktop installers

Obtain the experimental desktop installers from the
[v0.1.0b3 GitHub release](https://github.com/DeepTrackAI/KiLin/releases/tag/v0.1.0b3)
when its assets are available. Choose `KiLin-0.1.0b3-macos-arm64.dmg` for
Apple Silicon Macs (macOS 14+) or `KiLin-Setup-0.1.0b3.exe` for 64-bit
Windows 10 or 11. Both installers are built from the tagged source.

The macOS launcher installs Python 3.12 and dependencies on first launch;
the Windows installer installs them during setup. The Windows installer
uses uv's automatic PyTorch backend selection for CUDA or CPU. The pip
command above does not perform this automatic selection. OCR is installed
with the core package; language and embedding model weights are obtained
separately when requested. **Neither installer is a
production-signed build:** the macOS app is ad-hoc signed and not
notarized, while the Windows EXE is unsigned. Gatekeeper or Windows SmartScreen may display
security warnings or block installation. Verify the downloaded files
against the release checksums and read the
[native installer guidance](https://github.com/DeepTrackAI/KiLin/blob/v0.1.0b3/docs/release.md) before using them.

If the operating system displays a security warning for a verified,
trusted installer:

- **macOS:** open KíLín once and close the warning. Then open **System
  Settings → Privacy & Security**, scroll to **Security**, click **Open
  Anyway** next to the message about KíLín, and confirm. macOS remembers
  the choice for this app.
- **Windows:** when SmartScreen shows "Windows protected your PC", click
  **More info**, then **Run anyway**.

Do this only for an installer from the official KíLín repository on
GitHub or from the KíLín team.

## Getting started

Launch the installed desktop app, or run `kilin-gui` from the installed
Python environment. The GUI requires a **beta invitation passkey** on
first launch for each user account. Contact the project maintainers to
obtain one. This is a local client-side check, not a security boundary;
the open-source Python API does not require a passkey.

1. Review and accept the terms of use.
2. Confirm the folder where KíLín will store managed projects.
3. In Settings, select the backend and models for new projects and use
   the Download buttons for missing models. GUI project preparation does
   not automatically download model weights.
4. Create a project of the appropriate type, with or without sources, or
   resume a saved project using its own saved backend and model settings.
5. Ask a question, inspect the retrieved evidence, and save useful
   conversations.

Use **Organize sources** in Workspace to assign roles and relate supporting
files to their parent documents. Review the proposed changes before applying
them. For existing workspaces with missing semantic metadata, initialize it
explicitly through the editor; see [Accepted source organization](https://github.com/DeepTrackAI/KiLin/blob/v0.1.0b3/docs/source_manifest.md).
See the [GUI guide](https://github.com/DeepTrackAI/KiLin/blob/v0.1.0b3/kilin/gui/README.md) for details.

Check the application version with `kilin --version` or inspect the full
component inventory with `kilin --versions` (`--versions --json` for
structured output). In the desktop app, open **Settings → Versions**.
The report may contain local paths and plugin diagnostics. Review it
before sharing. See the [versioning policy](https://github.com/DeepTrackAI/KiLin/blob/v0.1.0b3/docs/versioning.md).

To run KíLín from a source checkout, on macOS or Linux:

```sh
sh setup/setup.sh
uv run kilin --gui
```

On Windows, perform development setup with PowerShell:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File setup/setup.ps1
```

The normal checkout launch (`uv run kilin --gui`) synchronizes required
packages after a repository update, including OCR. No additional OCR
installation command is needed. If setup has installed uv and the current
terminal cannot find it, open a new terminal or use the full-path launch
command printed by the setup script. Run the launch command from the
checkout root. Select the checkout's `.venv` Python
kernel when following the tutorials. The
[development guide](https://github.com/DeepTrackAI/KiLin/blob/v0.1.0b3/docs/development.md)
covers setup, dependency and test requirements.

## Tutorials and documentation

KíLín includes **23 progressive Jupyter notebooks** covering models,
source processing, semantic/lexical/code retrieval, indexing, project chat,
diagnostic traces, project types and source organization, conversation
memory, custom tools, an end-to-end research assistant, and LLM-assisted
plugin development, independent LLM generation, and generation evaluation.

Begin with the
[complete tutorial guide](https://github.com/DeepTrackAI/KiLin/blob/v0.1.0b3/tutorials/README.md),
or start directly with
[10 — Setup](https://github.com/DeepTrackAI/KiLin/blob/v0.1.0b3/tutorials/10_setup.ipynb),
[20 — Hugging Face models](https://github.com/DeepTrackAI/KiLin/blob/v0.1.0b3/tutorials/20_huggingface_models.ipynb),
and [150 — Project chat](https://github.com/DeepTrackAI/KiLin/blob/v0.1.0b3/tutorials/150_project_chat.ipynb).
Some notebooks need previously downloaded models; others work offline with
bundled examples.

The [technical documentation](https://github.com/DeepTrackAI/KiLin/blob/v0.1.0b3/docs/README.md)
explains the architecture, configuration, sources, retrieval, model
management, tools, GUI, testing, and release procedures. In particular,
see [workspace ownership](https://github.com/DeepTrackAI/KiLin/blob/v0.1.0b3/docs/project_workspaces.md),
[conversation memory](https://github.com/DeepTrackAI/KiLin/blob/v0.1.0b3/docs/conversation_memory.md),
and [extension interfaces](https://github.com/DeepTrackAI/KiLin/blob/v0.1.0b3/docs/extension_interfaces.md).

## Privacy and limitations

KíLín is designed for local control, but local model execution does not
make installation and all optional actions offline. The optional
[reference lookup](https://github.com/DeepTrackAI/KiLin/blob/v0.1.0b3/kilin/tools/reference_check/README.md) sends selected
bibliographic information to Crossref or OpenAlex only after explicit user
authorization. Choose a projects folder that is not cloud-synchronized when
working with sensitive data; KíLín does not control synchronization by
services such as iCloud or OneDrive.

Conversations, source snapshots, and diagnostic traces may contain sensitive
material. KíLín does not provide encrypted workspaces, an execution
sandbox, or guaranteed scientific correctness. Never share a workspace or
trace archive assuming it has been anonymized.

Read the
[security notes](https://github.com/DeepTrackAI/KiLin/blob/v0.1.0b3/docs/security.md)
and [trace-recording guide](https://github.com/DeepTrackAI/KiLin/blob/v0.1.0b3/docs/trace_recording.md)
for the implemented guarantees and limitations.

## Development

Development tests and formatting checks from the checkout include:

```sh
uv run --no-sync python -m tests
uv run --no-sync black --check kilin setup tests
uv run --no-sync ruff check kilin setup tests
```

Use the [development guide](https://github.com/DeepTrackAI/KiLin/blob/v0.1.0b3/docs/development.md)
for the complete test matrix, style conventions, and release validation.
The [README publication guide](https://github.com/DeepTrackAI/KiLin/blob/v0.1.0b3/docs/readme_publication.md) explains how
branch-relative GitHub links become tag-pinned links in PyPI metadata.
Contributions and issue reports can be filed at
[DeepTrackAI/KiLin](https://github.com/DeepTrackAI/KiLin).

## Citation

If KíLín contributes to your research, please cite the **specific version**
used. The [CITATION.cff](https://github.com/DeepTrackAI/KiLin/blob/v0.1.0b3/CITATION.cff)
file provides version-specific software citation metadata for Io̍k-uí
Tiunn, Joana B. Pereira, Carlo Manzo, and Giovanni Volpe.

## License and attribution

KíLín's software is available under the
[Apache License 2.0](https://github.com/DeepTrackAI/KiLin/blob/v0.1.0b3/LICENSE).
The KíLín name, wordmark, logos, mascot, and other brand artwork have
[separate branding terms](https://github.com/DeepTrackAI/KiLin/blob/v0.1.0b3/kilin/gui/icons/BRAND_LICENSE.md).
They may accompany authentic, unmodified KíLín releases, while modified
software must not imply official endorsement. See the
[brand-asset notes](https://github.com/DeepTrackAI/KiLin/blob/v0.1.0b3/assets/brand/README.md)
for the current artwork and its use.
Bundled KaTeX assets retain their
[third-party license](https://github.com/DeepTrackAI/KiLin/blob/v0.1.0b3/kilin/gui/web/katex/LICENSE).
