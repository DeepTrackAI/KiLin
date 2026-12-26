"""Test reading, checking, and changing the settings of a project.

Exercise real profile files in temporary folders: every field with its
limits, changes that are saved completely or not at all, and the seed that
every project has.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import asdict, replace
import unittest
from unittest.mock import MagicMock, patch

from kilin import project
from kilin.defaults import load_defaults_section
from kilin.workspace import prepare_sources_workspace

from tests.kilin._project_support import ProjectFixture


class TestProjectProfileValidation(ProjectFixture):
    """Check every INI field and the important numeric boundary rules."""

    def test_default_template_round_trip(self) -> None:
        """Parse the canonical INI format without changing its contents."""

        for type_id in project.project_type_ids():
            with self.subTest(type_id=type_id):
                root = self._profile(f"roundtrip-{type_id}", type_id=type_id)
                parsed = project.open_project(root)
                default = project.default_project_profile(type_id)
                # Only the seed is the project's own.
                self.assertIsNone(default.seed)
                self.assertIsInstance(parsed.profile.seed, int)
                self.assertEqual(
                    asdict(replace(parsed.profile, seed=None)),
                    asdict(default),
                )

    def test_direct_profile_cannot_select_another_source(self) -> None:
        """Direct core callers obey the same fixed source-name contract."""

        default = project.default_project_profile("code")
        with self.assertRaisesRegex(ValueError, "project.source"):
            replace(default, source="repository")

    def test_direct_profile_requires_explicit_cjk_setting(self) -> None:
        """Require the CJK field when constructing profiles directly."""

        settings = asdict(project.default_project_profile("code"))
        del settings["block_unrequested_cjk"]
        with self.assertRaisesRegex(TypeError, "block_unrequested_cjk"):
            project.ProjectProfile(**settings)
        for value in (False, True):
            with self.subTest(value=value):
                profile = project.ProjectProfile(
                    **settings, block_unrequested_cjk=value,
                )
                self.assertIs(profile.block_unrequested_cjk, value)

    def test_direct_profile_requires_explicit_thinking_temperature(
        self,
    ) -> None:
        """Require the thinking temperature even in direct construction."""

        settings = asdict(project.default_project_profile("code"))
        del settings["thinking_temperature"]
        with self.assertRaisesRegex(TypeError, "thinking_temperature"):
            project.ProjectProfile(**settings)
        for value in (0.0, 1.25, 2.0):
            with self.subTest(value=value):
                profile = project.ProjectProfile(
                    **settings, thinking_temperature=value,
                )
                self.assertEqual(profile.thinking_temperature, value)

    def test_missing_required_sections_and_options(self) -> None:
        """Identify missing INI keys using section-qualified errors."""

        for index, (section, option) in enumerate((
            ("project", "type_id"),
            ("project", "source"),
            ("project", "extensions"),
            ("project", "max_file_bytes"),
            ("models", "backend"),
            ("models", "query_format"),
            ("models", "allow_download"),
            ("models", "chat_torch"),
            ("models", "chat_mlx"),
            ("models", "embedding_torch"),
            ("models", "embedding_mlx"),
            ("chunking", "target_tokens"),
            ("chunking", "max_tokens"),
            ("chunking", "overlap_tokens"),
            ("retrieval", "count"),
            ("generation", "thinking"),
            ("generation", "temperature"),
            ("generation", "thinking_temperature"),
            ("generation", "max_new_tokens"),
            ("generation", "block_unrequested_cjk"),
        )):
            with self.subTest(section=section, option=option):
                root = self._profile(f"missing{index}")
                self._edit(root, section, option, None)
                with self.assertRaisesRegex(
                    ValueError, rf"{section}\.{option}"
                ):
                    project.open_project(root)

    def test_empty_required_settings_are_rejected(self) -> None:
        """Reject blank settings instead of applying implicit values."""

        for index, (section, option) in enumerate((
            ("project", "source"),
            ("models", "chat_torch"),
            ("models", "backend"),
            ("generation", "temperature"),
        )):
            root = self._profile(f"blank{index}")
            self._edit(root, section, option, "   ")
            with self.assertRaisesRegex(ValueError, "empty"):
                project.open_project(root)

    def test_invalid_kind_backend_query_format_and_extensions(
        self,
    ) -> None:
        """Reject unsupported modes and malformed source suffix lists."""

        for index, (section, option, value, error) in enumerate((
            ("project", "type_id", "something_else", "project.type_id"),
            ("models", "backend", "cuda", "models.backend"),
            ("models", "query_format", "raw", "models.query_format"),
            ("project", "extensions", "py", "project.extensions"),
            ("project", "extensions", ",, ", "project.extensions"),
        )):
            root = self._profile(f"mode{index}")
            self._edit(root, section, option, value)
            with self.assertRaisesRegex(ValueError, error):
                project.open_project(root)

    def test_extensions_are_normalized_on_read(self) -> None:
        """Strip whitespace and lowercase each configured source suffix."""

        root = self._profile("extensions")
        self._edit(root, "project", "extensions", " .PY, .Md,, ")
        self.assertEqual(
            project.open_project(root).profile.extensions,
            (".py", ".md"),
        )

    def test_invalid_chunk_sizing_rules(self) -> None:
        """Require positive chunks and bounded overlap."""

        target = load_defaults_section("PROJECT_PROFILE")["TARGET_TOKENS"]
        cases = (
            ("target_tokens", "0", "positive"),
            ("max_tokens", "0", "positive"),
            ("overlap_tokens", "-1", "cannot be negative"),
            ("target_tokens", "invalid", "whole number"),
            ("max_tokens", "1", "reach target_tokens"),
            ("overlap_tokens", str(target), "below target_tokens"),
        )
        for index, (option, value, error) in enumerate(cases):
            with self.subTest(option=option, value=value):
                root = self._profile(f"chunk{index}")
                self._edit(root, "chunking", option, value)
                with self.assertRaisesRegex(ValueError, error):
                    project.open_project(root)

    def test_invalid_positive_integer_fields(self) -> None:
        """Reject zero, negative, or nonnumeric positive settings."""

        for index, (section, option, value, error) in enumerate((
            ("project", "max_file_bytes", "0", "positive"),
            ("project", "max_file_bytes", "NaN", "whole number"),
            ("retrieval", "count", "-1", "positive"),
            ("retrieval", "count", "1.5", "whole number"),
        )):
            root = self._profile(f"integer{index}")
            self._edit(root, section, option, value)
            with self.assertRaisesRegex(ValueError, error):
                project.open_project(root)

    def test_boolean_settings_use_configparser_spellings(self) -> None:
        """Accept canonical booleans and reject arbitrary text."""

        root = self._profile("booleans")
        self._edit(root, "models", "allow_download", "off")
        self._edit(root, "generation", "thinking", "yes")
        parsed = project.open_project(root).profile
        self.assertFalse(parsed.allow_download)
        self.assertTrue(parsed.thinking)
        for index, option in enumerate(("thinking", "allow_download")):
            root = self._profile(f"badbool{index}")
            section = "generation" if option == "thinking" else "models"
            self._edit(root, section, option, "possibly")
            with self.assertRaisesRegex(ValueError, "true or false"):
                project.open_project(root)

    def test_cjk_blocking_setting_is_required(self) -> None:
        """Keep explicit true and false values; reject an absent flag."""

        root = self._profile("cjk")
        text = (root / "profile.ini").read_text(encoding="utf-8")
        self.assertIn("block_unrequested_cjk = true", text)
        self.assertTrue(
            project.open_project(root).profile.block_unrequested_cjk
        )
        self._edit(root, "generation", "block_unrequested_cjk", "false")
        self.assertFalse(
            project.open_project(root).profile.block_unrequested_cjk
        )
        self._edit(root, "generation", "block_unrequested_cjk", None)
        path = root / "profile.ini"
        before = path.read_bytes()
        for read in (
            lambda: project.open_project(root),
            lambda: project._read_project(root, require_registered_type=False),
            lambda: project.configure_project(root, {"temperature": 0.4}),
        ):
            with self.subTest(read=read):
                with self.assertRaisesRegex(
                    ValueError, "generation.block_unrequested_cjk",
                ):
                    read()
                self.assertEqual(path.read_bytes(), before)
        self._edit(root, "generation", "block_unrequested_cjk", "possibly")
        with self.assertRaisesRegex(ValueError, "true or false"):
            project.open_project(root)

    def test_generation_temperature_boundaries(self) -> None:
        """Allow zero/positive temperatures and reject negative/invalid."""

        for index, temperature in enumerate(("0", "0.125", "2")):
            root = self._profile(f"tempvalid{index}")
            self._edit(root, "generation", "temperature", temperature)
            self.assertEqual(
                project.open_project(root).profile.temperature,
                float(temperature),
            )
        for index, (value, error) in enumerate((
            ("-0.1", "cannot be negative"),
            ("oops", "must be a number"),
        )):
            root = self._profile(f"tempbad{index}")
            self._edit(root, "generation", "temperature", value)
            with self.assertRaisesRegex(ValueError, error):
                project.open_project(root)

    def test_nonfinite_temperature_is_rejected(self) -> None:
        """Reject NaN and infinity before initializing a chat backend."""

        for index, value in enumerate((
            "nan", "NaN", "inf", "+Infinity", "-inf",
        )):
            with self.subTest(value=value):
                root = self._profile(f"nonfinite-temperature{index}")
                self._edit(root, "generation", "temperature", value)
                with self.assertRaisesRegex(ValueError, "must be finite"):
                    project.open_project(root)

    def test_invalid_extension_is_rejected_on_profile_read(self) -> None:
        """Validate literal suffixes before repository scanning."""

        for index, extension in enumerate((
            ".py*", ".pdf?", ".py/file", ".py file", ".py!",
        )):
            with self.subTest(extension=extension):
                root = self._profile(f"bad-extension{index}")
                self._edit(root, "project", "extensions", extension)
                with self.assertRaisesRegex(ValueError, "extensions"):
                    project.open_project(root)

    def test_profile_extensions_normalize_and_deduplicate(self) -> None:
        """Profiles use the same normalized suffixes as project types."""

        root = self._profile("duplicate-extensions")
        self._edit(root, "project", "extensions", ".PY, .py, .tar.GZ")
        self.assertEqual(
            project.open_project(root).profile.extensions,
            (".py", ".tar.gz"),
        )

    def test_max_new_tokens_accepts_none_or_positive_integer(self) -> None:
        """Parse optional generation limits without negative values."""

        for index, (raw, expected) in enumerate((
            ("none", None), ("NONE", None), ("32", 32),
        )):
            root = self._profile(f"tokensvalid{index}")
            self._edit(root, "generation", "max_new_tokens", raw)
            self.assertEqual(
                project.open_project(root).profile.max_new_tokens,
                expected,
            )
        for index, raw in enumerate(("0", "-1", "oops")):
            root = self._profile(f"tokensbad{index}")
            self._edit(root, "generation", "max_new_tokens", raw)
            with self.assertRaisesRegex(ValueError, "positive or none"):
                project.open_project(root)

    def test_both_temperatures_end_at_two(self) -> None:
        """Accept the largest value, and name the setting beyond it."""

        for name in ("temperature", "thinking_temperature"):
            with self.subTest(name=name):
                root = self._profile(f"largest-{name}")
                self._edit(root, "generation", name, "2")
                self.assertEqual(
                    getattr(project.open_project(root).profile, name), 2,
                )
                self._edit(root, "generation", name, "2.01")
                with self.assertRaisesRegex(
                    ValueError, f"generation.{name} must not exceed 2",
                ):
                    project.open_project(root)

    def test_direct_profile_checks_the_pdf_policy(self) -> None:
        """Construction refuses what the profile would refuse."""

        default = project.default_project_profile("literature")
        self.assertEqual(replace(default, ocr_mode="off").ocr_mode, "off")
        with self.assertRaisesRegex(ValueError, "off, auto, or force"):
            replace(default, ocr_mode="always")

    def test_reading_without_the_catalog_checks_the_name_of_the_type(
        self,
    ) -> None:
        """An unknown type can be listed, but not one with a wrong name."""

        root = self._profile("unknown-type")
        self._edit(root, "project", "type_id", "not_installed")
        with self.assertRaisesRegex(ValueError, "type_id"):
            project.open_project(root)
        saved = project._read_project(root, require_registered_type=False)
        self.assertEqual(saved.profile.type_id, "not_installed")
        self._edit(root, "project", "type_id", "Not valid")
        with self.assertRaisesRegex(ValueError, "Invalid project.type_id"):
            project._read_project(root, require_registered_type=False)


class TestConfigureProject(ProjectFixture):
    """Test validated updates, preservation, tracing, and failed writes."""

    def test_configure_valid_settings_persists_and_preserves_source(
        self,
    ) -> None:
        """Round-trip editable settings without changing source ownership."""

        root = self._profile("configure")
        before = project.open_project(root)
        configured = project.configure_project(root, {
            "extensions": [".TXT", ".MD"],
            "max_file_bytes": 12345,
            "backend": "torch",
            "allow_download": False,
            "query_format": "plain",
            "target_tokens": 100,
            "max_tokens": 250,
            "overlap_tokens": 20,
            "retrieval_count": 9,
            "thinking": True,
            "temperature": 0.4,
            "max_new_tokens": None,
        })
        self.assertEqual(configured.source, before.source)
        self.assertEqual(configured.profile.extensions,
                         (".txt", ".md"))
        self.assertEqual(configured.profile.max_file_bytes, 12345)
        self.assertEqual(configured.profile.backend, "torch")
        self.assertFalse(configured.profile.allow_download)
        self.assertEqual(configured.profile.query_format, "plain")
        self.assertEqual(configured.profile.target_tokens, 100)
        self.assertEqual(configured.profile.max_tokens, 250)
        self.assertEqual(configured.profile.overlap_tokens, 20)
        self.assertEqual(configured.profile.retrieval_count, 9)
        self.assertTrue(configured.profile.thinking)
        self.assertEqual(configured.profile.temperature, 0.4)
        self.assertIsNone(configured.profile.max_new_tokens)
        self.assertEqual(project.open_project(root), configured)
        self.assertFalse((root / "profile.ini.tmp").exists())

    def test_configure_all_model_choices(self) -> None:
        """Persist backend-specific model IDs without rewriting other keys."""

        root = self._profile("models")
        overrides = {
            "chat_mlx": "local/chat-mlx",
            "chat_torch": "local/chat-torch",
            "embedding_mlx": "local/embed-mlx",
            "embedding_torch": "local/embed-torch",
        }
        expected = project.configure_project(root, overrides).profile
        for key, value in overrides.items():
            with self.subTest(key=key):
                self.assertEqual(getattr(expected, key), value)
        self.assertEqual(
            expected.chat_model("mlx"), "local/chat-mlx"
        )
        self.assertEqual(
            expected.embedding_model("torch"), "local/embed-torch"
        )

    def test_configure_rejects_unknown_settings_without_writing(
        self,
    ) -> None:
        """Refuse unexpected options, including source and project type."""

        root = self._profile("unknown")
        before = (root / "profile.ini").read_bytes()
        for key in ("source", "type_id", "not_a_setting"):
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, "Unknown"):
                    project.configure_project(root, {key: "new"})
                self.assertEqual(
                    (root / "profile.ini").read_bytes(), before
                )

    def test_configure_invalid_settings_are_atomic(self) -> None:
        """Reject unsupported values before replacing a valid INI file."""

        root = self._profile("invalid-settings")
        before = (root / "profile.ini").read_bytes()
        for settings in (
            {"retrieval_count": 0},
            {"backend": "invalid"},
            {"target_tokens": 500, "max_tokens": 10},
            {"extensions": ["missing-dot"]},
            {"extensions": [".py*"]},
            {"temperature": -1},
            {"temperature": float("nan")},
            {"temperature": float("inf")},
            {"max_new_tokens": "unexpected"},
            {"thinking": "maybe"},
        ):
            with self.subTest(settings=settings):
                with self.assertRaises(ValueError):
                    project.configure_project(root, settings)
                self.assertEqual(
                    (root / "profile.ini").read_bytes(), before
                )

    def test_configure_empty_update_preserves_profile_values(self) -> None:
        """A no-op configuration remains valid and preserves settings."""

        root = self._profile("empty-update")
        before = project.open_project(root).profile
        updated = project.configure_project(root, {})
        self.assertEqual(updated.profile, before)

    def test_configure_emits_requested_saved_and_change_events(self) -> None:
        """Notify the caller-supplied trace sink of configuration updates."""

        root = self._profile("tracing")
        logger = MagicMock()
        configured = project.configure_project(
            root, {"retrieval_count": 8}, trace=logger
        )
        self.assertEqual(configured.profile.retrieval_count, 8)
        self.assertEqual(logger.emit.call_count, 2)
        self.assertEqual(
            [call.args[0] for call in logger.emit.call_args_list],
            ["project.configuration.requested",
             "project.configuration.saved"],
        )
        logger.settings_changed.assert_called_once()
        self.assertEqual(
            logger.settings_changed.call_args.args[0],
            "project.settings.changed",
        )

    def test_configure_trace_errors_do_not_claim_atomic_rollback(
        self,
    ) -> None:
        """A late trace failure does not revert already saved settings."""

        root = self._profile("trace-failure")
        logger = MagicMock()
        logger.settings_changed.side_effect = RuntimeError("trace error")
        with self.assertRaisesRegex(RuntimeError, "trace error"):
            project.configure_project(
                root, {"retrieval_count": 12}, trace=logger
            )
        self.assertEqual(
            project.open_project(root).profile.retrieval_count, 12
        )

    def test_configure_failure_before_write_keeps_profile(
        self,
    ) -> None:
        """Validation failure emits no success events and leaves INI."""

        root = self._profile("invalid-trace")
        initial = (root / "profile.ini").read_bytes()
        logger = MagicMock()
        with self.assertRaises(ValueError):
            project.configure_project(
                root, {"max_file_bytes": "unknown"}, trace=logger
            )
        self.assertEqual(
            (root / "profile.ini").read_bytes(), initial
        )
        logger.settings_changed.assert_not_called()
        self.assertEqual(logger.emit.call_count, 1)

    def test_a_percent_sign_is_ordinary_text(self) -> None:
        """A local model can be in a folder such as ``100% local``."""

        models = {
            name: str(self._folder(f"100% local/{name}"))
            for name in ("chat_mlx", "chat_torch", "embedding_mlx",
                         "embedding_torch")
        }
        root = self._profile()
        for name, model in models.items():
            with self.subTest(name=name):
                configured = project.configure_project(root, {name: model})
                self.assertEqual(getattr(configured.profile, name), model)
        # The same text in a new project, and written into the file by hand.
        created = prepare_sources_workspace(
            [], "code", self.root / "created", settings=models,
        )
        self.assertEqual(created.profile.chat_mlx, models["chat_mlx"])
        self.assertIn(f"chat_mlx = {models['chat_mlx']}\n",
                      (created.root / "profile.ini").read_text("utf-8"))
        self._edit(root, "models", "chat_torch", "/models/%(name)s 5%")
        self.assertEqual(project.open_project(root).profile.chat_torch,
                         "/models/%(name)s 5%")


class TestProjectSeed(ProjectFixture):
    """Give every project a seed, and keep it until somebody changes it."""

    def test_every_way_of_creating_a_project_draws_a_seed(self) -> None:
        source = self._folder("original")
        (source / "a.py").write_text("A = 1\n", encoding="utf-8")
        with patch.object(project, "new_seed", side_effect=[11, 12, 13]):
            created = project.initialize_project(self.root / "new", "code")
            mirrored = project.prepare_project_workspace(
                source, "code", self._folder("mirrors"),
            )
            imported = prepare_sources_workspace(
                [str(source)], "code", self.root / "imported",
            )
        self.assertEqual([item.profile.seed for item in (
            created, mirrored, imported,
        )], [11, 12, 13])
        self.assertIn("seed = 11", (
            created.root / "profile.ini"
        ).read_text(encoding="utf-8"))
        self.assertEqual(project.open_project(created.root).profile.seed, 11)

    def test_given_seed_is_kept(self) -> None:
        for number, value in enumerate((0, "42", 2**63 - 1)):
            with self.subTest(value=value):
                created = prepare_sources_workspace(
                    [], "writing", self.root / f"given-{number}",
                    settings={"seed": value},
                )
                self.assertEqual(created.profile.seed, int(value))

    def test_empty_setting_draws_a_new_seed(self) -> None:
        root = self._profile()
        self.assertEqual(
            project.configure_project(root, {"seed": 5}).profile.seed, 5,
        )
        for value in ("", "none", None):
            with self.subTest(value=value), patch.object(
                project, "new_seed", return_value=77,
            ):
                changed = project.configure_project(root, {"seed": value})
                self.assertEqual(changed.profile.seed, 77)
            project.configure_project(root, {"seed": 5})

    def test_older_project_opens_without_a_seed_and_unchanged(self) -> None:
        root = self._profile()
        self._edit(root, "generation", "seed", None)
        before = (root / "profile.ini").read_bytes()
        self.assertIsNone(project.open_project(root).profile.seed)
        self.assertEqual((root / "profile.ini").read_bytes(), before)
        # Another setting does not draw one either.
        changed = project.configure_project(root, {"temperature": 0.5})
        self.assertIsNone(changed.profile.seed)

    def test_invalid_seeds_name_the_setting_and_the_range(self) -> None:
        root = self._profile()
        before = (root / "profile.ini").read_bytes()
        for value in (-1, 1.5, "abc", 2**63):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    ValueError, "generation.seed is invalid.*from 0 to",
                ):
                    project.configure_project(root, {"seed": value})
        self.assertEqual((root / "profile.ini").read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
