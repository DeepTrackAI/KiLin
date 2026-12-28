"""Verify deterministic behavior selection and metadata-only inspection.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin.llm import (
    GenericLLM,
    LLMRegistry,
    ModelSignature,
    create_llm,
    describe_llm,
)
from tests.kilin._llm_fakes import fake_llm


class ExampleFamily(GenericLLM):
    """Recognize explicit architecture metadata for registry tests."""

    @classmethod
    def matches(cls, signature):
        return signature.model_type == "example_family"


class TestLLMRegistry(unittest.TestCase):
    """Require a unique match and preserve errors rather than hiding them."""

    def test_suggestive_model_name_alone_does_not_match(self):
        registry = LLMRegistry()
        registry.register(ExampleFamily)
        signature = ModelSignature("example_family/suggestive-name", "torch")
        self.assertEqual(
            registry.select(signature), (GenericLLM, "generic_no_match")
        )

    def test_unique_signature_selects_family(self):
        registry = LLMRegistry()
        registry.register(ExampleFamily)
        signature = ModelSignature(
            "group/model", "torch", model_type="example_family"
        )
        self.assertEqual(
            registry.select(signature), (ExampleFamily, "matched")
        )

    def test_ambiguous_selection_is_independent_of_registration_order(self):
        class AnotherFamily(ExampleFamily):
            pass

        signature = ModelSignature(
            "group/model", "torch", model_type="example_family"
        )
        for order in (
            (ExampleFamily, AnotherFamily), (AnotherFamily, ExampleFamily)
        ):
            registry = LLMRegistry()
            for implementation in order:
                registry.register(implementation)
            self.assertEqual(
                registry.select(signature), (GenericLLM, "generic_ambiguous")
            )

    def test_invalid_and_duplicate_registrations_are_rejected(self):
        registry = LLMRegistry()
        for implementation in (object, GenericLLM, "ExampleFamily", None):
            with self.subTest(implementation=implementation):
                with self.assertRaises(ValueError):
                    registry.register(implementation)
        with self.assertRaisesRegex(ValueError, "ModelSignature"):
            registry.select("group/model")
        with self.assertRaisesRegex(ValueError, "LLMRegistry or None"):
            describe_llm("group/model", backend="torch", registry=[registry])
        with self.assertRaisesRegex(ValueError, "Enter a Hugging Face"):
            describe_llm(" ", backend="torch")
        registry.register(ExampleFamily)
        with self.assertRaises(ValueError):
            registry.register(ExampleFamily)

    def test_matcher_errors_and_invalid_results_propagate(self):
        class InvalidFamily(GenericLLM):
            @classmethod
            def matches(cls, signature):
                return "yes"

        registry = LLMRegistry()
        registry.register(InvalidFamily)
        signature = ModelSignature("group/model", "torch")
        with self.assertRaisesRegex(ValueError, "must return bool"):
            registry.select(signature)
        with patch.object(InvalidFamily, "matches", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                registry.select(signature)

    def test_factory_selects_loaded_metadata_and_reuses_one_runtime(self):
        runtime = fake_llm()._runtime
        runtime.model.config.model_type = "example_family"
        registry = LLMRegistry()
        registry.register(ExampleFamily)
        with (
            patch("kilin.llm._registry.load_backend", return_value=runtime)
            as load,
            patch("kilin.llm._core.load_backend") as duplicate_load,
        ):
            llm = create_llm(
                "group/model", backend="torch", registry=registry,
                temperature=0.4, max_new_tokens=12,
            )
        load.assert_called_once()
        duplicate_load.assert_not_called()
        self.assertIsInstance(llm, ExampleFamily)
        self.assertIs(llm._runtime, runtime)
        self.assertEqual(llm.selection_reason, "matched")
        self.assertEqual(llm.settings.temperature, 0.4)
        self.assertEqual(llm.settings.max_new_tokens, 12)

    def test_factory_does_not_fallback_after_backend_failure(self):
        with patch(
            "kilin.llm._registry.load_backend",
            side_effect=RuntimeError("unsupported architecture"),
        ) as load:
            with self.assertRaisesRegex(RuntimeError, "unsupported"):
                create_llm("group/model", backend="torch")
        load.assert_called_once()

    def test_constructor_failure_cleans_factory_owned_runtime(self):
        class BrokenFamily(ExampleFamily):
            def __init__(self, *args, **kwargs):
                raise ValueError("invalid selected configuration")

        runtime = fake_llm()._runtime
        runtime.model.config.model_type = "example_family"
        registry = LLMRegistry()
        registry.register(BrokenFamily)
        with patch("kilin.llm._registry.load_backend", return_value=runtime):
            with self.assertRaisesRegex(ValueError, "selected configuration"):
                create_llm("group/model", backend="torch", registry=registry)
            runtime.close.assert_called_once()
            self.assertTrue(runtime.closed)
            runtime = fake_llm()._runtime
            runtime.model.config.model_type = "example_family"
            runtime.close.side_effect = RuntimeError("busy")
            with patch("kilin.llm._registry.load_backend",
                       return_value=runtime):
                with self.assertRaises(ValueError) as caught:
                    create_llm("group/model", backend="torch",
                               registry=registry)
        self.assertEqual(caught.exception.__notes__,
                         ["Model cleanup also failed: busy"])

    def test_factory_validates_generation_settings_before_model_loading(self):
        with patch("kilin.llm._registry.load_backend") as load:
            with self.assertRaises(ValueError):
                create_llm("group/model", temperature=float("nan"))
        load.assert_not_called()


class TestModelDescription(unittest.TestCase):
    """Inspect exact available metadata without native imports or downloads."""

    def test_unavailable_model_description_is_generic_and_model_free(self):
        with (
            patch(
                "kilin.llm._registry.cached_model_snapshot",
                side_effect=FileNotFoundError,
            ),
            patch("kilin.llm._registry.load_backend") as load,
        ):
            descriptor = describe_llm("group/unavailable", backend="torch")
        load.assert_not_called()
        self.assertEqual(descriptor.selection_reason, "generic_no_match")
        self.assertIsNone(descriptor.signature.model_type)
        self.assertIsNone(descriptor.signature.resolved_revision)
        self.assertEqual(descriptor.thinking_capability, "unknown")
        self.assertEqual(
            descriptor.parameters, GenericLLM.parameter_schema("torch")
        )

    def test_description_uses_requested_snapshot_and_template_file(self):
        registry = LLMRegistry()
        registry.register(ExampleFamily)
        with TemporaryDirectory() as temporary:
            commit = "a" * 40
            source = Path(temporary) / "snapshots" / commit
            source.mkdir(parents=True)
            (source / "config.json").write_text(json.dumps({
                "model_type": "example_family", "architectures": ["Example"],
            }))
            (source / "tokenizer_config.json").write_text(json.dumps({
                "chat_template": "outdated inline template",
            }))
            (source / "chat_template.jinja").write_text("selected template")
            with patch(
                "kilin.llm._registry.cached_model_snapshot",
                return_value=source,
            ) as cached:
                descriptor = describe_llm(
                    "group/model", backend="torch", revision="v2",
                    registry=registry,
                )
        cached.assert_called_once_with("group/model", revision="v2")
        self.assertEqual(descriptor.selection_reason, "matched")
        self.assertEqual(
            descriptor.signature.chat_template, "selected template"
        )
        self.assertEqual(descriptor.signature.resolved_revision, commit)
        self.assertEqual(descriptor.signature.requested_revision, "v2")

    def test_only_a_commit_is_a_resolved_revision(self):
        with TemporaryDirectory() as temporary:
            source = Path(temporary) / "snapshots" / "main"
            source.mkdir(parents=True)
            with patch("kilin.llm._registry.cached_model_snapshot",
                       return_value=source):
                descriptor = describe_llm("group/model", backend="torch")
        self.assertIsNone(descriptor.signature.resolved_revision)

    def test_malformed_optional_metadata_does_not_invent_capabilities(self):
        with TemporaryDirectory() as temporary:
            source = Path(temporary)
            (source / "config.json").write_text("{invalid")
            (source / "tokenizer_config.json").write_text("[]")
            descriptor = describe_llm(str(source), backend="torch")
        self.assertEqual(descriptor.selection_reason, "generic_no_match")
        self.assertIsNone(descriptor.signature.model_type)
        self.assertEqual(descriptor.thinking_capability, "unknown")


if __name__ == "__main__":
    unittest.main()
