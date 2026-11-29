import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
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


if __name__ == "__main__":
    unittest.main()
