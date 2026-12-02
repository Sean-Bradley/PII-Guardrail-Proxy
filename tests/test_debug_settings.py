import asyncio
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
            "VLLM_API_KEY": "",
            "PROXY_API_KEY": "",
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

    def test_removed_debug_options_are_hidden_from_ui_config(self):
        config = main.read_ui_config()

        self.assertNotIn("DEBUG_LOG_DOWNSTREAM_REQUESTS", config)
        self.assertNotIn("DEBUG_LOG_CLIENT_RESPONSES", config)

    def test_empty_upstream_api_key_is_allowed_and_not_forwarded(self):
        self.assertEqual(main.VLLM_API_KEY, "")
        headers = main.upstream_headers({"authorization": "Bearer client-key"})
        self.assertNotIn("Authorization", headers)

    def test_empty_proxy_api_key_rejects_proxy_requests_with_service_unavailable(self):
        self.assertEqual(main.PROXY_API_KEY, "")
        with self.assertRaises(main.HTTPException) as raised:
            main.check_proxy_auth("Bearer any-token")

        self.assertEqual(raised.exception.status_code, 503)
        self.assertIn("Generate and save a key", raised.exception.detail)

    def test_saving_proxy_key_enables_proxy_authentication(self):
        class RequestBody:
            def __init__(self, body):
                self.body = body

            async def stream(self):
                yield self.body

        previous_key = main.PROXY_API_KEY
        previous_auth = main.check_ui_auth
        self.addCleanup(setattr, main, "PROXY_API_KEY", previous_key)
        self.addCleanup(setattr, main, "check_ui_auth", previous_auth)
        main.check_ui_auth = lambda _request: None
        new_key = "a" * 64

        response = asyncio.run(
            main.put_ui_proxy_key(
                RequestBody(
                    json.dumps({"PROXY_API_KEY": new_key}).encode("utf-8")
                )
            )
        )

        self.assertEqual(response.status_code, 200)
        main.check_proxy_auth(f"Bearer {new_key}")

    def test_ui_config_accepts_empty_upstream_api_key(self):
        class RequestBody:
            def __init__(self, body):
                self.body = body

            async def stream(self):
                yield self.body

        previous_values = {
            name: getattr(main, name)
            for name in (
                "VLLM_BASE_URL",
                "VLLM_API_KEY",
                "ACTIVE_REDACTION_CHECKS",
                "ACTIVE_GLINER2_LABELS",
                "ACTIVE_SAFETY_CHECKS",
                "check_ui_auth",
            )
        }
        for name, value in previous_values.items():
            self.addCleanup(setattr, main, name, value)
        main.check_ui_auth = lambda _request: None
        payload = {
            "VLLM_BASE_URL": "http://localhost:8000/v1",
            "VLLM_API_KEY": "",
            "checks": {},
        }

        response = asyncio.run(
            main.put_ui_config(RequestBody(json.dumps(payload).encode("utf-8")))
        )

        self.assertEqual(response.status_code, 200)
        saved = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["VLLM_API_KEY"], "")

    def test_saving_vllm_api_key_updates_only_the_key(self):
        class RequestBody:
            def __init__(self, body):
                self.body = body

            async def stream(self):
                yield self.body

        previous_key = main.VLLM_API_KEY
        previous_auth = main.check_ui_auth
        self.addCleanup(setattr, main, "VLLM_API_KEY", previous_key)
        self.addCleanup(setattr, main, "check_ui_auth", previous_auth)
        main.check_ui_auth = lambda _request: None
        main.save_ui_config({"checks": {}, "unrelated_setting": "keep"})

        response = asyncio.run(
            main.put_ui_vllm_api_key(
                RequestBody(
                    json.dumps({"VLLM_API_KEY": "  upstream-secret  "}).encode(
                        "utf-8"
                    )
                )
            )
        )

        self.assertEqual(response.status_code, 200)
        saved = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["VLLM_API_KEY"], "upstream-secret")
        self.assertEqual(saved["unrelated_setting"], "keep")
        self.assertEqual(main.VLLM_API_KEY, "upstream-secret")

    def test_ui_save_removes_legacy_debug_options(self):
        main.save_ui_config(
            {
                "DEBUG_LOG_DOWNSTREAM_REQUESTS": False,
                "DEBUG_LOG_CLIENT_RESPONSES": True,
                "checks": {},
            }
        )

        saved = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.assertNotIn("DEBUG_LOG_DOWNSTREAM_REQUESTS", saved)
        self.assertNotIn("DEBUG_LOG_CLIENT_RESPONSES", saved)

    def test_ui_chat_logs_are_bounded_and_clearable(self):
        class Request:
            headers = {}

        previous_logs = list(main.CHAT_LOGS)
        previous_auth = main.check_ui_auth
        previous_version = main.CHAT_LOG_VERSION

        def restore_logs():
            main.CHAT_LOGS.clear()
            main.CHAT_LOGS.extend(previous_logs)

        self.addCleanup(restore_logs)
        self.addCleanup(setattr, main, "check_ui_auth", previous_auth)
        self.addCleanup(setattr, main, "CHAT_LOG_VERSION", previous_version)
        main.check_ui_auth = lambda _request: None
        main.CHAT_LOGS.clear()
        for log_id in range(12):
            main.CHAT_LOGS.append({"id": log_id})

        response = asyncio.run(main.get_ui_logs(Request()))
        self.assertEqual(
            [entry["id"] for entry in json.loads(response.body)["logs"]],
            list(range(11, 1, -1)),
        )
        unchanged_request = Request()
        unchanged_request.headers = {"if-none-match": response.headers["etag"]}
        unchanged = asyncio.run(main.get_ui_logs(unchanged_request))
        self.assertEqual(unchanged.status_code, 304)

        asyncio.run(main.clear_ui_logs(Request()))
        self.assertEqual(list(main.CHAT_LOGS), [])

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

    def test_gliner2_large_text_aggregates_chunk_relative_spans(self):
        target = "07700 900899"

        class ChunkAwareModel:
            def __init__(self):
                self.seen_texts = []

            def extract_entities(self, text, _labels, **_kwargs):
                self.seen_texts.append(text)
                start = text.find(target)
                if start == -1:
                    return {"entities": {}}
                return {
                    "entities": {
                        "phone_number": [
                            {
                                "start": start,
                                "end": start + len(target),
                                "confidence": 0.99,
                            }
                        ]
                    }
                }

        text = ("patient " * 163) + target + " " + ("notes " * 20)
        model = ChunkAwareModel()
        vault = main.TokenVault()
        counts = Counter()

        tokenized = main.tokenize_pii(
            text,
            model,
            {"phone_number": {"enabled": True}},
            vault,
            counts=counts,
        )
        restored, restore_counts = vault.restore_text(tokenized)

        self.assertEqual(len(model.seen_texts), 2)
        self.assertNotIn(target, tokenized)
        self.assertEqual(restored, text)
        self.assertEqual(counts, {"phone_number": 1})
        self.assertEqual(restore_counts, {"phone_number": 1})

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

    def test_safety_checks_default_enabled_and_can_be_disabled_individually(self):
        active = main.compile_safety_checks(
            {"safety_checks": {"prompt_safety": {"enabled": False}}}
        )

        self.assertNotIn("prompt_safety", active)
        self.assertIn("prompt_toxicity", active)
        self.assertEqual(
            active["prompt_toxicity"]["multi_label"],
            True,
        )
        self.assertIn("response_safety", active)

    def test_prompt_moderation_uses_raw_user_content_and_prompt_tasks(self):
        class SafetyModel:
            def __init__(self):
                self.call = None

            def classify_text(self, text, schema, **kwargs):
                self.call = (text, schema, kwargs)
                return {"prompt_safety": "unsafe"}

        previous_model = main.model
        self.addCleanup(setattr, main, "model", previous_model)
        safety_model = SafetyModel()
        main.model = safety_model
        checks = main.compile_safety_checks(
            {
                "safety_checks": {
                    "prompt_safety": {"enabled": True},
                    "prompt_toxicity": {"enabled": False},
                    "jailbreak_detection": {"enabled": True},
                    "response_safety": {"enabled": True},
                }
            }
        )
        payload = {
            "messages": [
                {"role": "system", "content": "system instruction"},
                {"role": "user", "content": "Call alice@example.com"},
            ]
        }

        prompt_text = main.moderate_prompt(payload, checks)

        self.assertEqual(prompt_text, "Call alice@example.com")
        self.assertEqual(safety_model.call[0], prompt_text)
        self.assertEqual(
            set(safety_model.call[1]),
            {"prompt_safety", "jailbreak_detection"},
        )
        self.assertEqual(safety_model.call[2], {"threshold": 0.5})

    def test_response_moderation_uses_response_tasks_and_prompt_context(self):
        class SafetyModel:
            def __init__(self):
                self.calls = []

            def classify_text(self, text, schema, **kwargs):
                self.calls.append((text, schema, kwargs))
                return {"response_refusal": "compliance"}

        previous_model = main.model
        self.addCleanup(setattr, main, "model", previous_model)
        safety_model = SafetyModel()
        main.model = safety_model
        checks = main.compile_safety_checks(
            {
                "safety_checks": {
                    "prompt_safety": {"enabled": True},
                    "response_safety": {"enabled": False},
                    "response_toxicity": {"enabled": False},
                    "response_refusal": {"enabled": True},
                }
            }
        )

        main.moderate_response_payload(
            {
                "choices": [
                    {"message": {"content": [{"type": "text", "text": "Answer"}]}}
                ]
            },
            "Original prompt",
            checks,
        )

        self.assertEqual(len(safety_model.calls), 1)
        self.assertEqual(
            safety_model.calls[0][0],
            "Prompt: Original prompt\nResponse: Answer",
        )
        self.assertEqual(set(safety_model.calls[0][1]), {"response_refusal"})
        self.assertEqual(safety_model.calls[0][2], {"threshold": 0.5})

    def test_streamed_response_is_moderated_with_prompt_context(self):
        class SafetyModel:
            def __init__(self):
                self.calls = []

            def classify_text(self, text, schema, **kwargs):
                self.calls.append((text, schema, kwargs))
                return {"response_safety": "safe"}

        class StreamResponse:
            async def aiter_bytes(self):
                yield (
                    b'data: {"choices":[{"index":0,"delta":{"content":"Generated answer"},'
                    b'"finish_reason":null}]}\n\n'
                )
                yield (
                    b'data: {"choices":[{"index":0,"delta":{},'
                    b'"finish_reason":"stop"}]}\n\n'
                )
                yield b"data: [DONE]\n\n"

        previous_model = main.model
        self.addCleanup(setattr, main, "model", previous_model)
        safety_model = SafetyModel()
        main.model = safety_model
        checks = main.compile_safety_checks(
            {
                "safety_checks": {
                    "response_safety": {"enabled": True},
                    "response_toxicity": {"enabled": False},
                    "response_refusal": {"enabled": False},
                }
            }
        )

        async def collect_stream():
            return [
                chunk
                async for chunk in main.stream_chat_completion(
                    StreamResponse(),
                    main.TokenVault(),
                    "Original prompt",
                    checks,
                )
            ]

        output = asyncio.run(collect_stream())

        self.assertIn(b"Generated answer", b"".join(output))
        self.assertEqual(
            safety_model.calls[0][0],
            "Prompt: Original prompt\nResponse: Generated answer",
        )
        self.assertEqual(set(safety_model.calls[0][1]), {"response_safety"})

    def test_stream_log_captures_assembled_text_before_token_restoration(self):
        token_vault = main.TokenVault()
        token = token_vault.tokenize("alice@example.com", "email")

        class StreamResponse:
            async def aiter_bytes(self):
                event = {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": f"Contact {token}"},
                            "finish_reason": None,
                        }
                    ]
                }
                yield f"data: {json.dumps(event)}\n\n".encode("utf-8")
                yield b'data: {"choices":[{"index":0,"delta":{},'
                yield b'"finish_reason":"stop"}]}\n\n'
                yield b"data: [DONE]\n\n"

        response_capture = {}

        async def collect_stream():
            return [
                chunk
                async for chunk in main.stream_chat_completion(
                    StreamResponse(),
                    token_vault,
                    safety_checks={},
                    response_capture=response_capture,
                )
            ]

        output = asyncio.run(collect_stream())
        self.assertIn(token, response_capture["choices"][0]["content"])
        self.assertIn(b"alice@example.com", b"".join(output))

    def test_response_log_contains_text_checked_before_token_restoration(self):
        token = "[EMAIL_pseudotoken]"
        payload = {
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "content": f"Contact {token}",
                        "tool_calls": [
                            {
                                "index": 0,
                                "function": {
                                    "arguments": f'{{"email":"{token}"}}'
                                },
                            }
                        ],
                    },
                }
            ]
        }

        self.assertEqual(
            main.response_texts_for_log(payload),
            {
                "choices": [
                    {
                        "index": 0,
                        "content": f"Contact {token}",
                        "tool_call_arguments": [
                            {
                                "index": 0,
                                "arguments": f'{{"email":"{token}"}}',
                            }
                        ],
                    }
                ]
            },
        )
        logged_response = main.response_texts_for_log(
            payload,
            [
                {
                    "index": 0,
                    "content": [{"start": 8, "end": 13, "label": "email"}],
                    "tool_call_arguments": [
                        {
                            "index": 0,
                            "spans": [{"start": 10, "end": 15, "label": "email"}],
                        }
                    ],
                }
            ],
        )
        self.assertEqual(
            logged_response["choices"][0]["__pii_guardrail_content_spans"],
            [{"start": 8, "end": 13, "label": "email"}],
        )
        self.assertEqual(
            logged_response["choices"][0]["tool_call_arguments"][0][
                "__pii_guardrail_spans"
            ],
            [{"start": 10, "end": 15, "label": "email"}],
        )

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

    def test_tokenization_test_runs_enabled_prompt_and_response_safety_checks(self):
        class SafetyModel:
            def __init__(self):
                self.calls = []

            def classify_text(self, text, schema, **kwargs):
                self.calls.append((text, schema, kwargs))
                return {name: "unsafe" for name in schema}

        class TestRequest:
            def __init__(self, body):
                self.body = body

            async def stream(self):
                yield self.body

        safety_model = SafetyModel()
        previous_model = main.model
        previous_auth = main.check_ui_auth
        self.addCleanup(setattr, main, "model", previous_model)
        self.addCleanup(setattr, main, "check_ui_auth", previous_auth)
        main.model = safety_model
        main.check_ui_auth = lambda _request: None
        payload = {
            "text": "Call alice@example.com",
            "checks": {
                "email": {
                    "enabled": True,
                    "regex": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
                }
            },
            "gliner2_labels": {},
            "safety_checks": {
                "prompt_safety": {"enabled": True},
                "prompt_toxicity": {"enabled": False},
                "jailbreak_detection": {"enabled": False},
                "response_safety": {"enabled": True},
                "response_toxicity": {"enabled": False},
                "response_refusal": {"enabled": False},
            },
        }

        response = asyncio.run(
            main.tokenize_test(TestRequest(json.dumps(payload).encode("utf-8")))
        )
        result = json.loads(response.body)

        self.assertNotIn("alice@example.com", result["tokenized"])
        self.assertEqual(
            result["safety"],
            {"prompt_safety": "unsafe", "response_safety": "unsafe"},
        )
        self.assertEqual(
            [set(call[1]) for call in safety_model.calls],
            [{"prompt_safety"}, {"response_safety"}],
        )
        self.assertEqual(safety_model.calls[0][0], "Call alice@example.com")
        self.assertEqual(
            safety_model.calls[1][0], "Response: Call alice@example.com"
        )

    def test_response_pii_is_counted_without_changing_response_content(self):
        previous_checks = main.ACTIVE_REDACTION_CHECKS
        previous_labels = main.ACTIVE_GLINER2_LABELS
        previous_audit = main.audit_redactions
        self.addCleanup(setattr, main, "ACTIVE_REDACTION_CHECKS", previous_checks)
        self.addCleanup(setattr, main, "ACTIVE_GLINER2_LABELS", previous_labels)
        self.addCleanup(setattr, main, "audit_redactions", previous_audit)
        main.ACTIVE_REDACTION_CHECKS = [
            ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"))
        ]
        main.ACTIVE_GLINER2_LABELS = {}
        audit_records = []
        main.audit_redactions = lambda direction, counts: audit_records.append(
            (direction, counts.copy())
        )
        response = {
            "choices": [
                {
                    "message": {
                        "content": "Contact alice@example.com",
                        "tool_calls": [
                            {
                                "function": {
                                    "arguments": '{"email":"bob@example.com"}'
                                }
                            }
                        ],
                    }
                }
            ]
        }

        response_spans = main.audit_response_pii_payload(response)

        self.assertEqual(
            response["choices"][0]["message"]["content"],
            "Contact alice@example.com",
        )
        self.assertEqual(
            response["choices"][0]["message"]["tool_calls"][0]["function"][
                "arguments"
            ],
            '{"email":"bob@example.com"}',
        )
        self.assertEqual(
            audit_records,
            [
                ("inbound", Counter({"email": 1})),
                ("inbound", Counter({"email": 1})),
            ],
        )
        self.assertEqual(
            response_spans,
            [
                {
                    "index": 0,
                    "content": [{"start": 8, "end": 25, "label": "email"}],
                    "tool_call_arguments": [
                        {
                            "index": 0,
                            "spans": [{"start": 10, "end": 25, "label": "email"}],
                        }
                    ],
                }
            ],
        )

    def test_response_pii_spans_include_gliner_and_regex_detections(self):
        class SpanModel:
            @staticmethod
            def extract_entities(text, _labels, **_kwargs):
                start = text.find("Alice")
                return {
                    "entities": {
                        "person": (
                            [{"start": start, "end": start + 5, "confidence": 0.9}]
                            if start >= 0
                            else []
                        )
                    }
                }

        previous_model = main.model
        previous_checks = main.ACTIVE_REDACTION_CHECKS
        previous_labels = main.ACTIVE_GLINER2_LABELS
        previous_audit = main.audit_redactions
        self.addCleanup(setattr, main, "model", previous_model)
        self.addCleanup(setattr, main, "ACTIVE_REDACTION_CHECKS", previous_checks)
        self.addCleanup(setattr, main, "ACTIVE_GLINER2_LABELS", previous_labels)
        self.addCleanup(setattr, main, "audit_redactions", previous_audit)
        main.model = SpanModel()
        main.ACTIVE_REDACTION_CHECKS = [
            ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"))
        ]
        main.ACTIVE_GLINER2_LABELS = {"person": {}}
        main.audit_redactions = lambda _direction, _counts: None

        spans = main.audit_response_pii("Call Alice at alice@example.com.")

        self.assertEqual(
            spans,
            [
                {"start": 5, "end": 10, "label": "person"},
                {"start": 14, "end": 31, "label": "email"},
            ],
        )

    def test_streamed_response_pii_is_counted(self):
        class StreamResponse:
            async def aiter_bytes(self):
                yield (
                    b'data: {"choices":[{"index":0,"delta":{"content":'
                    b'"Contact alice@example.com "},"finish_reason":null}]}\n\n'
                )
                yield (
                    b'data: {"choices":[{"index":0,"delta":{"tool_calls":['
                    b'{"index":0,"function":{"arguments":"{\\"email\\":'
                    b'\\"bob@example.com\\"}"}}]},"finish_reason":null}]}\n\n'
                )
                yield b"data: [DONE]\n\n"

        previous_checks = main.ACTIVE_REDACTION_CHECKS
        previous_labels = main.ACTIVE_GLINER2_LABELS
        previous_audit = main.audit_redactions
        self.addCleanup(setattr, main, "ACTIVE_REDACTION_CHECKS", previous_checks)
        self.addCleanup(setattr, main, "ACTIVE_GLINER2_LABELS", previous_labels)
        self.addCleanup(setattr, main, "audit_redactions", previous_audit)
        main.ACTIVE_REDACTION_CHECKS = [
            ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"))
        ]
        main.ACTIVE_GLINER2_LABELS = {}
        audit_records = []
        main.audit_redactions = lambda direction, counts: audit_records.append(
            (direction, counts.copy())
        )

        async def collect_stream():
            return [
                chunk
                async for chunk in main.stream_chat_completion(
                    StreamResponse(),
                    main.TokenVault(),
                    "Prompt",
                    {},
                    response_capture,
                )
            ]

        response_capture = {}
        output = asyncio.run(collect_stream())

        self.assertIn(b"alice@example.com", b"".join(output))
        self.assertIn(b"bob@example.com", b"".join(output))
        self.assertEqual(
            audit_records,
            [
                ("inbound", Counter({"email": 1})),
                ("inbound", Counter({"email": 1})),
            ],
        )
        self.assertEqual(
            response_capture["choices"],
            [
                {
                    "index": 0,
                    "content": "Contact alice@example.com ",
                    "__pii_guardrail_content_spans": [
                        {"start": 8, "end": 25, "label": "email"}
                    ],
                    "tool_call_arguments": [
                        {
                            "index": 0,
                            "arguments": '{"email":"bob@example.com"}',
                            "__pii_guardrail_spans": [
                                {"start": 10, "end": 25, "label": "email"}
                            ],
                        }
                    ],
                }
            ],
        )

    def test_stats_map_legacy_request_counts_and_ignore_response_restorations(self):
        audit_path = Path(self.temp_dir.name) / "audit.jsonl"
        audit_path.write_text(
            "\n".join(
                [
                    json.dumps(
                        {"direction": "inbound", "reason": "email", "count": 2}
                    ),
                    json.dumps(
                        {"direction": "outbound", "reason": "email", "count": 3}
                    ),
                    json.dumps(
                        {
                            "event": "pii_detection",
                            "direction": "outbound",
                            "reason": "phone",
                            "count": 4,
                        }
                    ),
                    json.dumps(
                        {
                            "event": "pii_detection",
                            "direction": "inbound",
                            "reason": "person",
                            "count": 1,
                        }
                    ),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        previous_audit_path = main.AUDIT_LOG_FILE
        previous_auth = main.check_ui_auth
        self.addCleanup(setattr, main, "AUDIT_LOG_FILE", previous_audit_path)
        self.addCleanup(setattr, main, "check_ui_auth", previous_auth)
        main.AUDIT_LOG_FILE = str(audit_path)
        main.check_ui_auth = lambda _request: None

        response = asyncio.run(main.get_ui_stats(None))
        stats = json.loads(response.body)

        self.assertEqual(stats["redactions"], 7)
        self.assertEqual(stats["outbound"], 6)
        self.assertEqual(stats["inbound"], 1)
        self.assertEqual(stats["reasons"], {"email": 2, "phone": 4, "person": 1})


if __name__ == "__main__":
    unittest.main()
