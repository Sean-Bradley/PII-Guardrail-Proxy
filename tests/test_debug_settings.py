import asyncio
import contextlib
import io
import json
import os
import re
import sys
import tempfile
import types
import unittest
from collections import Counter
from pathlib import Path


_test_environment = tempfile.TemporaryDirectory()
_root = Path(_test_environment.name)
_startup_config = _root / "startup-config.json"
_startup_config.write_text(
    json.dumps(
        {
            "VLLM_BASE_URL": "http://localhost:8000/v1",
            "VLLM_API_KEY": "test-upstream-key",
            "PROXY_API_KEY": "a" * 64,
            "DEBUG_LOG_DOWNSTREAM_REQUESTS": True,
            "DEBUG_LOG_CLIENT_RESPONSES": False,
            "checks": {},
            "gliner2_labels": {},
        }
    ),
    encoding="utf-8",
)
os.environ["UI_CONFIG_FILE"] = str(_startup_config)
os.environ["AUDIT_LOG_FILE"] = str(_root / "audit.jsonl")

gliner_stub = types.ModuleType("gliner2")


class StubGLiNER2:
    @staticmethod
    def from_pretrained(*_args, **_kwargs):
        return object()


gliner_stub.GLiNER2 = StubGLiNER2
sys.modules["gliner2"] = gliner_stub

import main


class DebugSettingsTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.config_path = Path(self.temp_dir.name) / "ui-config.json"
        self.config_path.write_text(
            json.dumps(
                {
                    "DEBUG_LOG_DOWNSTREAM_REQUESTS": True,
                    "DEBUG_LOG_CLIENT_RESPONSES": False,
                    "checks": {},
                }
            ),
            encoding="utf-8",
        )
        previous_path = main.UI_CONFIG_FILE
        main.UI_CONFIG_FILE = self.config_path
        self.addCleanup(setattr, main, "UI_CONFIG_FILE", previous_path)

    def test_debug_options_are_hidden_from_ui_config(self):
        config = main.read_ui_config()

        self.assertNotIn("DEBUG_LOG_DOWNSTREAM_REQUESTS", config)
        self.assertNotIn("DEBUG_LOG_CLIENT_RESPONSES", config)

    def test_ui_save_cannot_change_debug_options(self):
        main.save_ui_config(
            {
                "DEBUG_LOG_DOWNSTREAM_REQUESTS": False,
                "DEBUG_LOG_CLIENT_RESPONSES": True,
                "checks": {},
            }
        )

        saved = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.assertIs(saved["DEBUG_LOG_DOWNSTREAM_REQUESTS"], True)
        self.assertIs(saved["DEBUG_LOG_CLIENT_RESPONSES"], False)

    def test_ui_config_removes_gliner2_priorities(self):
        config = json.loads(self.config_path.read_text(encoding="utf-8"))
        config["gliner2_labels"] = {
            "person": {"enabled": True, "priority": 100},
            "email": {"enabled": False, "priority": 50},
        }
        self.config_path.write_text(json.dumps(config), encoding="utf-8")

        main.save_ui_config(config)

        saved = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.assertEqual(
            saved["gliner2_labels"],
            {"person": {"enabled": True}, "email": {"enabled": False}},
        )
        self.assertEqual(
            main.compile_gliner2_labels(
                {"gliner2_labels": {"person": {"enabled": True}}}
            ),
            {"person": {"enabled": True}},
        )

    def test_add_regex_check_saves_and_rejects_duplicate_name(self):
        class RequestBody:
            def __init__(self, body):
                self.body = body

            async def stream(self):
                yield self.body

        previous_checks = main.ACTIVE_REDACTION_CHECKS
        previous_auth = main.check_ui_auth
        self.addCleanup(setattr, main, "ACTIVE_REDACTION_CHECKS", previous_checks)
        self.addCleanup(setattr, main, "check_ui_auth", previous_auth)
        main.check_ui_auth = lambda _request: None
        payload = {
            "name": "custom_number",
            "regex": r"\d{4}",
            "enabled": True,
        }

        response = asyncio.run(
            main.add_ui_regex_check(
                RequestBody(json.dumps(payload).encode("utf-8"))
            )
        )

        self.assertEqual(response.status_code, 200)
        saved = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.assertEqual(
            saved["checks"]["custom_number"],
            {"enabled": True, "regex": r"\d{4}"},
        )
        self.assertIn(
            "custom_number", [check[0] for check in main.ACTIVE_REDACTION_CHECKS]
        )

        with self.assertRaises(main.HTTPException) as raised:
            asyncio.run(
                main.add_ui_regex_check(
                    RequestBody(json.dumps(payload).encode("utf-8"))
                )
            )
        self.assertEqual(raised.exception.status_code, 409)

        delete_response = asyncio.run(
            main.delete_ui_regex_check(
                RequestBody(json.dumps({"name": "custom_number"}).encode("utf-8"))
            )
        )
        self.assertEqual(delete_response.status_code, 200)
        saved = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.assertNotIn("custom_number", saved["checks"])
        self.assertNotIn(
            "custom_number", [check[0] for check in main.ACTIVE_REDACTION_CHECKS]
        )

        recreate_response = asyncio.run(
            main.add_ui_regex_check(
                RequestBody(json.dumps(payload).encode("utf-8"))
            )
        )
        self.assertEqual(recreate_response.status_code, 200)

    def test_add_gliner2_label_saves_rejects_duplicate_and_allows_reuse(self):
        class RequestBody:
            def __init__(self, body):
                self.body = body

            async def stream(self):
                yield self.body

        previous_labels = main.ACTIVE_GLINER2_LABELS
        previous_auth = main.check_ui_auth
        self.addCleanup(setattr, main, "ACTIVE_GLINER2_LABELS", previous_labels)
        self.addCleanup(setattr, main, "check_ui_auth", previous_auth)
        main.check_ui_auth = lambda _request: None
        payload = {"name": "custom_identifier", "enabled": True}

        response = asyncio.run(
            main.add_ui_gliner2_label(
                RequestBody(json.dumps(payload).encode("utf-8"))
            )
        )

        self.assertEqual(response.status_code, 200)
        saved = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.assertEqual(
            saved["gliner2_labels"]["custom_identifier"], {"enabled": True}
        )
        self.assertEqual(
            main.ACTIVE_GLINER2_LABELS["custom_identifier"], {"enabled": True}
        )

        with self.assertRaises(main.HTTPException) as raised:
            asyncio.run(
                main.add_ui_gliner2_label(
                    RequestBody(json.dumps(payload).encode("utf-8"))
                )
            )
        self.assertEqual(raised.exception.status_code, 409)

        delete_response = asyncio.run(
            main.delete_ui_gliner2_label(
                RequestBody(json.dumps({"name": "custom_identifier"}).encode("utf-8"))
            )
        )
        self.assertEqual(delete_response.status_code, 200)
        saved = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.assertNotIn("custom_identifier", saved["gliner2_labels"])
        self.assertNotIn("custom_identifier", main.ACTIVE_GLINER2_LABELS)

        recreate_response = asyncio.run(
            main.add_ui_gliner2_label(
                RequestBody(json.dumps(payload).encode("utf-8"))
            )
        )
        self.assertEqual(recreate_response.status_code, 200)

    def test_check_key_is_used_as_token_label(self):
        previous_checks = main.ACTIVE_REDACTION_CHECKS
        self.addCleanup(setattr, main, "ACTIVE_REDACTION_CHECKS", previous_checks)
        main.ACTIVE_REDACTION_CHECKS = main.compile_redaction_checks(
            {
                "checks": {
                    "credit_card_pan": {
                        "enabled": True,
                        "regex": r"\d{4}",
                    }
                }
            }
        )

        tokenized, counts = main.tokenize_text("Card 1234", main.TokenVault())

        self.assertRegex(tokenized, r"\[CREDIT_CARD_PAN_[A-Za-z0-9_-]{22}\]")
        self.assertEqual(counts, {"credit_card_pan": 1})

    def test_tokenization_test_uses_transient_regex_settings(self):
        class RequestBody:
            def __init__(self, body):
                self.body = body

            async def stream(self):
                yield self.body

        previous_auth = main.check_ui_auth
        self.addCleanup(setattr, main, "check_ui_auth", previous_auth)
        main.check_ui_auth = lambda _request: None

        response = asyncio.run(
            main.tokenize_test(
                RequestBody(
                    json.dumps(
                        {
                            "text": "Reference 1234",
                            "checks": {
                                "sample_number": {
                                    "enabled": True,
                                    "regex": r"\d{4}",
                                }
                            },
                            "gliner2_labels": {},
                        }
                    ).encode("utf-8")
                )
            )
        )

        tokenized = json.loads(response.body)["tokenized"]
        self.assertRegex(tokenized, r"Reference \[SAMPLE_NUMBER_[A-Za-z0-9_-]{22}\]")

    def test_gliner2_runs_before_regex_checks(self):
        class StubModel:
            def __init__(self):
                self.seen_text = None

            def extract_entities(self, text, _labels, **_kwargs):
                self.seen_text = text
                return {
                    "entities": {
                        "person": [
                            {"start": 5, "end": 10, "confidence": 0.95}
                        ]
                    }
                }

        previous_model = main.model
        previous_labels = main.ACTIVE_GLINER2_LABELS
        previous_checks = main.ACTIVE_REDACTION_CHECKS
        self.addCleanup(setattr, main, "model", previous_model)
        self.addCleanup(setattr, main, "ACTIVE_GLINER2_LABELS", previous_labels)
        self.addCleanup(setattr, main, "ACTIVE_REDACTION_CHECKS", previous_checks)
        model = StubModel()
        main.model = model
        main.ACTIVE_GLINER2_LABELS = {"person": {"enabled": True}}
        main.ACTIVE_REDACTION_CHECKS = [("number", re.compile("1234"))]
        vault = main.TokenVault()

        tokenized, counts = main.tokenize_text("Name Alice 1234", vault)
        restored, restore_counts = vault.restore_text(tokenized)

        self.assertEqual(model.seen_text, "Name Alice 1234")
        self.assertEqual(restored, "Name Alice 1234")
        self.assertEqual(counts, {"person": 1, "number": 1})
        self.assertEqual(restore_counts, {"person": 1, "number": 1})

    def test_gliner2_overlapping_spans_use_confidence_without_priority(self):
        class OverlappingModel:
            @staticmethod
            def extract_entities(text, _labels, **_kwargs):
                return {
                    "entities": {
                        "person": [
                            {
                                "start": 0,
                                "end": len(text),
                                "confidence": 0.8,
                            }
                        ],
                        "full_name": [
                            {
                                "start": 6,
                                "end": len(text),
                                "confidence": 0.9,
                            }
                        ],
                    }
                }

        labels = main.compile_gliner2_labels(
            {
                "gliner2_labels": {
                    "person": {"enabled": True},
                    "full_name": {"enabled": True},
                }
            }
        )
        counts = Counter()
        vault = main.TokenVault()
        tokenized = main.tokenize_pii(
            "Alice Smith", OverlappingModel(), labels, vault, counts=counts
        )

        restored, restore_counts = vault.restore_text(tokenized)
        self.assertEqual(restored, "Alice Smith")
        self.assertEqual(counts, {"full_name": 1})
        self.assertEqual(restore_counts, {"full_name": 1})

    def test_gliner2_redacts_repeated_exact_entity_mentions(self):
        class FirstOccurrenceModel:
            @staticmethod
            def extract_entities(text, _labels, **_kwargs):
                start = text.index("Sean Bradley")
                return {
                    "entities": {
                        "full_name": [
                            {
                                "start": start,
                                "end": start + len("Sean Bradley"),
                                "confidence": 0.95,
                            }
                        ]
                    }
                }

        text = "Sean Bradley CV.docx; Sean Bradley CV.docx; Sean Bradleyson"
        counts = Counter()
        vault = main.TokenVault()
        tokenized = main.tokenize_pii(
            text,
            FirstOccurrenceModel(),
            {"full_name": {"enabled": True}},
            vault,
            counts=counts,
        )
        restored, restore_counts = vault.restore_text(tokenized)

        self.assertNotIn("Sean Bradley CV.docx", tokenized)
        self.assertIn("Sean Bradleyson", tokenized)
        self.assertEqual(tokenized.count("[FULL_NAME_"), 2)
        self.assertEqual(counts, {"full_name": 2})
        self.assertEqual(restored, text)
        self.assertEqual(restore_counts, {"full_name": 2})

    def test_debug_payload_is_written_to_stdout(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            main.debug_log_downstream_request(b'{"messages":[]}')

        self.assertIn('{"messages":[]}', output.getvalue())

    def test_client_response_logging_obeys_its_own_flag(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            main.debug_log_client_response(b'{"choices":[]}')
        self.assertEqual(output.getvalue(), "")

        previous_value = main.DEBUG_LOG_CLIENT_RESPONSES
        self.addCleanup(
            setattr, main, "DEBUG_LOG_CLIENT_RESPONSES", previous_value
        )
        main.DEBUG_LOG_CLIENT_RESPONSES = True
        with contextlib.redirect_stdout(output):
            main.debug_log_client_response(b'{"choices":[]}')
        self.assertIn('{"choices":[]}', output.getvalue())

    def test_chat_tokenization_changes_message_content_and_nested_document_context(self):
        previous_checks = main.ACTIVE_REDACTION_CHECKS
        self.addCleanup(setattr, main, "ACTIVE_REDACTION_CHECKS", previous_checks)
        main.ACTIVE_REDACTION_CHECKS = [
            ("model_tag", re.compile("gpt-4"))
        ]
        payload = {
            "model": "gpt-4",
            "other": "gpt-4",
            "messages": [
                {
                    "role": "user",
                    "name": "gpt-4",
                    "content": [{"type": "text", "text": "use gpt-4"}],
                    "documentContext": [
                        {
                            "filename": "gpt-4.docx",
                            "text": "patient gpt-4",
                        }
                    ],
                }
            ],
        }

        tokenized, counts = main.tokenize_chat_messages(payload, main.TokenVault())

        self.assertEqual(tokenized["model"], "gpt-4")
        self.assertEqual(tokenized["other"], "gpt-4")
        self.assertEqual(tokenized["messages"][0]["role"], "user")
        self.assertEqual(tokenized["messages"][0]["name"], "gpt-4")
        self.assertEqual(tokenized["messages"][0]["content"][0]["type"], "text")
        self.assertNotEqual(
            tokenized["messages"][0]["content"][0]["text"], "use gpt-4"
        )
        self.assertNotEqual(
            tokenized["messages"][0]["documentContext"][0]["filename"],
            "gpt-4.docx",
        )
        self.assertNotEqual(
            tokenized["messages"][0]["documentContext"][0]["text"], "patient gpt-4"
        )
        self.assertEqual(payload["messages"][0]["content"][0]["text"], "use gpt-4")
        self.assertEqual(
            payload["messages"][0]["documentContext"][0]["filename"], "gpt-4.docx"
        )
        self.assertEqual(
            payload["messages"][0]["documentContext"][0]["text"], "patient gpt-4"
        )
        self.assertEqual(counts, {"model_tag": 2, "attachment_filename": 1})

    def test_document_context_is_tokenized_without_messages(self):
        previous_checks = main.ACTIVE_REDACTION_CHECKS
        self.addCleanup(setattr, main, "ACTIVE_REDACTION_CHECKS", previous_checks)
        main.ACTIVE_REDACTION_CHECKS = [("model_tag", re.compile("gpt-4"))]
        payload = {"documentContext": {"text": "patient gpt-4"}}

        tokenized, counts = main.tokenize_chat_messages(payload, main.TokenVault())

        self.assertNotEqual(tokenized["documentContext"]["text"], "patient gpt-4")
        self.assertEqual(payload["documentContext"]["text"], "patient gpt-4")
        self.assertEqual(counts, {"model_tag": 1})

    def test_bracketed_attachment_filename_is_redacted(self):
        tokenized, counts = main.tokenize_text(
            "Attachment: [Alex Smith CV.docx]",
            main.TokenVault(),
            redaction_checks=[],
            gliner2_labels={},
        )

        self.assertNotIn("Alex Smith CV.docx", tokenized)
        self.assertRegex(tokenized, r"\[ATTACHMENT_FILENAME_[A-Za-z0-9_-]{22}\]")
        self.assertEqual(counts, {"attachment_filename": 1})


if __name__ == "__main__":
    unittest.main()
