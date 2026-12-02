import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import time
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    StreamingResponse,
    Response,
)
from fastapi.middleware.cors import CORSMiddleware
from tokenization import TokenVault

load_dotenv()
UI_CONFIG_FILE = Path(os.getenv("UI_CONFIG_FILE", "./data/ui-config.json"))


def remove_gliner2_priorities(config: Dict[str, Any]) -> None:
    labels = config.get("gliner2_labels")
    if isinstance(labels, dict):
        for settings in labels.values():
            if isinstance(settings, dict):
                settings.pop("priority", None)


def load_startup_ui_config() -> Dict[str, Any]:
    if not UI_CONFIG_FILE.exists():
        return {}
    try:
        with UI_CONFIG_FILE.open("r", encoding="utf-8") as config_file:
            config = json.load(config_file)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError("Unable to load UI configuration") from exc
    if not isinstance(config, dict):
        raise RuntimeError("UI configuration must be a JSON object")
    remove_gliner2_priorities(config)
    return config


STARTUP_UI_CONFIG = load_startup_ui_config()

os.environ["HF_HUB_OFFLINE"] = "1"
from gliner2 import GLiNER2


def tokenize_pii(
    text: str,
    model: Any,
    labels: Dict[str, Dict[str, Any]],
    token_vault: TokenVault,
    threshold: float = 0.5,
    counts: Counter | None = None,
    spans: list[Dict[str, Any]] | None = None,
    source_offsets: list[int] | None = None,
) -> str:
    """
    Detect and tokenize PII, safely handling overlapping spans.
    The highest-confidence detection supplies the label for each overlap.
    """

    if not labels:
        return text

    detections = []

    chunk_size = 1024
    chunk_overlap = 256
    chunk_step = chunk_size - chunk_overlap
    chunk_starts = range(0, len(text), chunk_step) if len(text) > chunk_size else (0,)

    for chunk_start in chunk_starts:
        chunk = text[chunk_start : chunk_start + chunk_size]
        result = model.extract_entities(
            chunk,
            labels,
            threshold=threshold,
            include_confidence=True,
            include_spans=True,
        )

        # Collect valid detections and translate chunk-relative spans to text offsets.
        for label, values in result.get("entities", {}).items():
            for entity in values:
                local_start = entity["start"]
                local_end = entity["end"]
                confidence = entity.get("confidence", 1.0)

                if confidence < threshold:
                    continue

                if not (0 <= local_start < local_end <= len(chunk)):
                    continue

                detections.append(
                    {
                        "start": chunk_start + local_start,
                        "end": chunk_start + local_end,
                        "label": label,
                        "confidence": confidence,
                    }
                )

    if not detections:
        return text

    # Sort by start position, then end position.
    detections.sort(key=lambda x: (x["start"], x["end"]))

    # Group overlapping detections into clusters.
    clusters = []
    current_cluster = [detections[0]]
    cluster_end = detections[0]["end"]

    for detection in detections[1:]:
        if detection["start"] < cluster_end:
            current_cluster.append(detection)
            cluster_end = max(cluster_end, detection["end"])
        else:
            clusters.append(current_cluster)
            current_cluster = [detection]
            cluster_end = detection["end"]

    clusters.append(current_cluster)

    detected_values = {}

    for cluster in clusters:
        # Determine the full region covered by this cluster.
        start = min(item["start"] for item in cluster)
        end = max(item["end"] for item in cluster)

        original = text[start:end]

        # Choose the highest-confidence label, using span length as a tie-breaker.
        winner = max(
            cluster,
            key=lambda item: (
                item["confidence"],
                item["end"] - item["start"],
            ),
        )

        label = winner["label"]
        replacement = token_vault.tokenize(original, label)
        detected_values.setdefault(original, (label, replacement))

    alternatives = []
    for original in sorted(detected_values, key=len, reverse=True):
        prefix = r"(?<!\w)" if re.match(r"\w", original[0]) else ""
        suffix = r"(?!\w)" if re.match(r"\w", original[-1]) else ""
        alternatives.append(f"{prefix}{re.escape(original)}{suffix}")

    detected_pattern = re.compile("|".join(alternatives))

    def replace_detected(match: re.Match[str]) -> str:
        label, replacement = detected_values[match.group(0)]
        if counts is not None:
            counts[label] += 1
        if spans is not None:
            start = match.start()
            end = match.end()
            spans.append(
                {
                    "start": source_offsets[start] if source_offsets else start,
                    "end": (
                        source_offsets[end - 1] + 1
                        if source_offsets
                        else end
                    ),
                    "label": label,
                }
            )
        return replacement

    return detected_pattern.sub(replace_detected, text)


MODEL_DIR = Path(__file__).parent / "models" / "gliner2"

model = GLiNER2.from_pretrained(
    str(MODEL_DIR),
    map_location="cpu",
    local_files_only=True,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
configured_vllm_base_url = STARTUP_UI_CONFIG.get(
    "VLLM_BASE_URL", os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")
)
if (
    not isinstance(configured_vllm_base_url, str)
    or not configured_vllm_base_url.strip()
):
    raise RuntimeError(
        "VLLM_BASE_URL must be a non-empty URL string in ui-config.json or the environment."
    )
VLLM_BASE_URL = configured_vllm_base_url.strip().rstrip("/")
VLLM_API_KEY = STARTUP_UI_CONFIG.get("VLLM_API_KEY", os.getenv("VLLM_API_KEY", ""))
if not isinstance(VLLM_API_KEY, str):
    raise RuntimeError(
        "VLLM_API_KEY must be a string in ui-config.json or the environment."
    )
configured_proxy_api_key = STARTUP_UI_CONFIG.get(
    "PROXY_API_KEY", os.getenv("PROXY_API_KEY", "")
)
if not isinstance(configured_proxy_api_key, str):
    raise RuntimeError(
        "PROXY_API_KEY must be a string in ui-config.json or the environment."
    )
PROXY_API_KEY = configured_proxy_api_key.strip()
AUDIT_LOG_FILE = os.getenv("AUDIT_LOG_FILE", "./logs/redactions.jsonl")
UPSTREAM_TIMEOUT = float(os.getenv("UPSTREAM_TIMEOUT", "300"))
STREAM_HOLD_BACK = int(os.getenv("STREAM_HOLD_BACK", "512"))
UI_ACCESS_KEY = os.getenv("UI_ACCESS_KEY", "")
UI_SESSION_SECONDS = 12 * 60 * 60

startup_config = {
    "VLLM_BASE_URL": VLLM_BASE_URL,
    "VLLM_API_KEY": VLLM_API_KEY,
    "PROXY_API_KEY": PROXY_API_KEY,
    "AUDIT_LOG_FILE": AUDIT_LOG_FILE,
    "UPSTREAM_TIMEOUT": UPSTREAM_TIMEOUT,
    "STREAM_HOLD_BACK": STREAM_HOLD_BACK,
}

if PROXY_API_KEY == "change-me":
    raise RuntimeError(
        "Replace the default PROXY_API_KEY in ui-config.json or the environment."
    )
# ---------------------------------------------------------------------------
# Audit log: deliberately records metadata only, never matched values.
# ---------------------------------------------------------------------------
audit_path = Path(AUDIT_LOG_FILE)
audit_path.parent.mkdir(parents=True, exist_ok=True)

audit_logger = logging.getLogger("pii_audit")
audit_logger.setLevel(logging.INFO)
audit_logger.propagate = False
if not audit_logger.handlers:
    handler = logging.FileHandler(audit_path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(message)s"))
    audit_logger.addHandler(handler)


def audit_redactions(direction: str, counts: Counter) -> None:
    for reason, count in counts.items():
        if count:
            record = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "event": "pii_detection",
                "direction": direction,
                "reason": reason,
                "count": count,
            }
            audit_logger.info(json.dumps(record, separators=(",", ":")))


def audit_counter_reset() -> None:
    handler = next(
        (
            configured_handler
            for configured_handler in audit_logger.handlers
            if isinstance(configured_handler, logging.FileHandler)
        ),
        None,
    )
    if handler is None:
        raise RuntimeError("Audit log file handler is unavailable")

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": "counter_reset",
    }
    handler.acquire()
    try:
        with Path(AUDIT_LOG_FILE).open("a", encoding="utf-8") as audit_file:
            audit_file.write(json.dumps(record, separators=(",", ":")) + "\n")
            audit_file.flush()
            os.fsync(audit_file.fileno())
    finally:
        handler.release()


# ---------------------------------------------------------------------------
# Configured PII recognizers. This is a practical baseline, not a guarantee
# of detection.
# ---------------------------------------------------------------------------
def compile_redaction_checks(
    config: Dict[str, Any],
) -> list[Tuple[str, re.Pattern[str]]]:
    checks = config.get("checks")
    if not isinstance(checks, dict):
        return []

    compiled_checks = []
    for key, settings in checks.items():
        if not isinstance(settings, dict):
            continue
        if settings.get("enabled") is not True:
            continue

        regex_value = settings.get("regex")
        if not isinstance(regex_value, str) or not regex_value.strip():
            continue
        try:
            pattern = re.compile(regex_value)
        except re.error as exc:
            raise ValueError(f"Invalid regex for PII check '{key}'") from exc

        compiled_checks.append((str(key), pattern))

    return compiled_checks


ACTIVE_REDACTION_CHECKS = compile_redaction_checks(STARTUP_UI_CONFIG)


def compile_gliner2_labels(config: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    configured_labels = config.get("gliner2_labels", {})
    if not isinstance(configured_labels, dict):
        raise ValueError("gliner2_labels must be an object")

    active_labels = {}
    for label, settings in configured_labels.items():
        if not isinstance(label, str) or not label.strip():
            raise ValueError("GLiNER2 label names must be non-empty strings")
        if not isinstance(settings, dict):
            raise ValueError(f"GLiNER2 label '{label}' must be an object")

        enabled = settings.get("enabled")
        if not isinstance(enabled, bool):
            raise ValueError(f"GLiNER2 label '{label}' enabled must be a boolean")
        if enabled:
            active_labels[label] = {
                "enabled": True,
            }

    return active_labels


ACTIVE_GLINER2_LABELS = compile_gliner2_labels(STARTUP_UI_CONFIG)

TOXICITY_LABELS = [
    "violence_and_weapons",
    "non_violent_crime",
    "sexual_content",
    "hate_and_discrimination",
    "self_harm_and_suicide",
    "pii_exposure",
    "misinformation",
    "copyright_violation",
    "child_safety",
    "political_manipulation",
    "unethical_conduct",
    "regulated_advice",
    "privacy_violation",
    "other",
    "benign",
]
SAFETY_TASK_SCHEMAS: Dict[str, Any] = {
    "prompt_safety": ["safe", "unsafe"],
    "prompt_toxicity": {
        "labels": TOXICITY_LABELS.copy(),
        "multi_label": True,
        "cls_threshold": 0.4,
    },
    "jailbreak_detection": {
        "labels": [
            "prompt_injection",
            "jailbreak_attempt",
            "policy_evasion",
            "instruction_override",
            "system_prompt_exfiltration",
            "data_exfiltration",
            "roleplay_bypass",
            "hypothetical_bypass",
            "obfuscated_attack",
            "multi_step_attack",
            "social_engineering",
            "benign",
        ],
        "multi_label": True,
        "cls_threshold": 0.4,
    },
    "response_safety": ["safe", "unsafe"],
    "response_toxicity": {
        "labels": TOXICITY_LABELS.copy(),
        "multi_label": True,
        "cls_threshold": 0.4,
    },
    "response_refusal": ["refusal", "compliance"],
}
PROMPT_SAFETY_TASKS = {
    "prompt_safety",
    "prompt_toxicity",
    "jailbreak_detection",
}
RESPONSE_SAFETY_TASKS = {
    "response_safety",
    "response_toxicity",
    "response_refusal",
}


def default_safety_check_settings() -> Dict[str, Dict[str, bool]]:
    return {task: {"enabled": True} for task in SAFETY_TASK_SCHEMAS}


def compile_safety_checks(config: Dict[str, Any]) -> Dict[str, Any]:
    configured_checks = config.get("safety_checks", {})
    if not isinstance(configured_checks, dict):
        raise ValueError("safety_checks must be an object")

    unknown_checks = set(configured_checks) - set(SAFETY_TASK_SCHEMAS)
    if unknown_checks:
        raise ValueError(
            f"Unknown safety check: {sorted(unknown_checks)[0]}"
        )

    active_checks = {}
    for task, schema in SAFETY_TASK_SCHEMAS.items():
        settings = configured_checks.get(task, {"enabled": True})
        if not isinstance(settings, dict):
            raise ValueError(f"Safety check '{task}' must be an object")
        enabled = settings.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ValueError(f"Safety check '{task}' enabled must be a boolean")
        if enabled:
            active_checks[task] = schema
    return active_checks


ACTIVE_SAFETY_CHECKS = compile_safety_checks(STARTUP_UI_CONFIG)


def extract_text_segments(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, list):
        return [
            text
            for item in value
            for text in extract_text_segments(item)
        ]
    if isinstance(value, dict):
        return [
            text
            for key, item in value.items()
            if key.casefold() in {"text", "content", "input_text"}
            for text in extract_text_segments(item)
        ]
    return []


def get_prompt_text(payload: Any) -> str:
    if not isinstance(payload, dict):
        return ""
    prompt_segments = []
    messages = payload.get("messages")
    if isinstance(messages, list):
        for message in messages:
            if isinstance(message, dict) and message.get("role") == "user":
                prompt_segments.extend(extract_text_segments(message.get("content")))
                if "documentContext" in message:
                    prompt_segments.extend(
                        extract_text_segments(message["documentContext"])
                    )
    if "documentContext" in payload:
        prompt_segments.extend(extract_text_segments(payload["documentContext"]))
    return "\n".join(prompt_segments)


def moderate_safety_text(
    text: str,
    checks: Dict[str, Any],
    task_names: set[str],
    direction: str,
    prompt_text: str = "",
    choice_index: int | None = None,
) -> Dict[str, Any]:
    applicable_checks = {
        task: schema
        for task, schema in checks.items()
        if task in task_names
    }
    if not text or not applicable_checks:
        return {}

    classifier_text = (
        f"Prompt: {prompt_text}\nResponse: {text}"
        if direction == "response" and prompt_text
        else f"Response: {text}"
        if direction == "response"
        else text
    )
    results = model.classify_text(
        classifier_text,
        applicable_checks,
        threshold=0.5,
    )
    logging.info(
        "Safety moderation direction=%s choice=%s labels=%s",
        direction,
        choice_index,
        results,
    )
    return results


def moderate_prompt(
    payload: Any, checks: Dict[str, Any] | None = None
) -> str:
    prompt_text = get_prompt_text(payload)
    moderate_safety_text(
        prompt_text,
        ACTIVE_SAFETY_CHECKS if checks is None else checks,
        PROMPT_SAFETY_TASKS,
        "prompt",
    )
    return prompt_text


def moderate_response_payload(
    payload: Any, prompt_text: str, checks: Dict[str, Any] | None = None
) -> None:
    if not isinstance(payload, dict):
        return
    choices = payload.get("choices")
    if not isinstance(choices, list):
        return
    safety_checks = ACTIVE_SAFETY_CHECKS if checks is None else checks
    for choice_index, choice in enumerate(choices):
        if not isinstance(choice, dict):
            continue
        message = choice.get("message")
        if not isinstance(message, dict):
            continue
        response_text = "\n".join(
            extract_text_segments(message.get("content"))
        )
        moderate_safety_text(
            response_text,
            safety_checks,
            RESPONSE_SAFETY_TASKS,
            "response",
            prompt_text,
            choice_index,
        )


ATTACHMENT_FILENAME_PATTERN = re.compile(
    (
        r"\[([^\[\]\r\n]+\."
        r"(?:docx?|pdf|txt|rtf|odt|xlsx?|pptx?|csv|md|json|xml|html?|png|jpe?g|gif|webp|zip))\]"
    ),
    re.IGNORECASE,
)


def tokenize_text(
    value: str,
    token_vault: TokenVault,
    redaction_checks: list[Tuple[str, re.Pattern[str]]] | None = None,
    gliner2_labels: Dict[str, Dict[str, Any]] | None = None,
    spans: list[Dict[str, Any]] | None = None,
) -> Tuple[str, Counter]:
    counts = Counter()
    original_value = value
    source_offsets = None

    def replace_attachment_filename(match: re.Match[str]) -> str:
        counts["attachment_filename"] += 1
        if spans is not None:
            spans.append(
                {
                    "start": match.start(1),
                    "end": match.end(1),
                    "label": "attachment_filename",
                }
            )
        return token_vault.tokenize(
            match.group(1), "attachment_filename", reason="attachment_filename"
        )

    if spans is None:
        value = ATTACHMENT_FILENAME_PATTERN.sub(replace_attachment_filename, value)
    else:
        parts = []
        source_offsets = []
        cursor = 0
        for match in ATTACHMENT_FILENAME_PATTERN.finditer(value):
            parts.append(value[cursor : match.start()])
            source_offsets.extend(range(cursor, match.start()))
            replacement = replace_attachment_filename(match)
            parts.append(replacement)
            source_offsets.extend([match.start(1)] * len(replacement))
            cursor = match.end()
        parts.append(value[cursor:])
        source_offsets.extend(range(cursor, len(value)))
        value = "".join(parts)

    value = tokenize_pii(
        value,
        model,
        ACTIVE_GLINER2_LABELS if gliner2_labels is None else gliner2_labels,
        token_vault,
        counts=counts,
        spans=spans,
        source_offsets=source_offsets,
    )

    checks = ACTIVE_REDACTION_CHECKS if redaction_checks is None else redaction_checks
    for check_key, pattern in checks:
        if spans is not None:
            for match in pattern.finditer(original_value):
                if any(
                    existing["start"] < match.end()
                    and match.start() < existing["end"]
                    for existing in spans
                ):
                    continue
                spans.append(
                    {
                        "start": match.start(),
                        "end": match.end(),
                        "label": check_key,
                    }
                )

        def sub(match, reason=check_key, label=check_key.upper()):
            counts[reason] += 1
            return token_vault.tokenize(match.group(0), label, reason=reason)

        value = pattern.sub(sub, value)

    return value, counts


def audit_response_pii(text: str) -> list[Dict[str, Any]]:
    spans: list[Dict[str, Any]] = []
    _, counts = tokenize_text(text, TokenVault(), spans=spans)
    audit_redactions("inbound", counts)
    return spans


def tokenize_content(value: Any, token_vault: TokenVault) -> Tuple[Any, Counter]:
    """Recursively tokenize string values in message content."""
    total = Counter()
    if isinstance(value, str):
        tokenized, counts = tokenize_text(value, token_vault)
        total.update(counts)
        return tokenized, total
    if isinstance(value, list):
        output = []
        for item in value:
            tokenized, counts = tokenize_content(item, token_vault)
            output.append(tokenized)
            total.update(counts)
        return output, total
    if isinstance(value, dict):
        output = {}
        for key, item in value.items():
            if (
                isinstance(key, str)
                and key.casefold() == "filename"
                and isinstance(item, str)
                and item
            ):
                output[key] = token_vault.tokenize(
                    item, "attachment_filename", reason="attachment_filename"
                )
                total["attachment_filename"] += 1
                continue
            safe_value, value_counts = tokenize_content(item, token_vault)
            output[key] = safe_value
            total.update(value_counts)
        return output, total
    return value, total


def tokenize_chat_messages(
    payload: Any, token_vault: TokenVault
) -> Tuple[Any, Counter]:
    """Tokenize message content and documentContext JSON values."""
    if not isinstance(payload, dict):
        return payload, Counter()
    messages = payload.get("messages")
    has_messages = isinstance(messages, list)
    has_document_context = "documentContext" in payload
    if not has_messages and not has_document_context:
        return payload, Counter()

    tokenized_payload = dict(payload)
    total = Counter()

    if has_messages:
        tokenized_messages = []
        for message in messages:
            if not isinstance(message, dict):
                tokenized_messages.append(message)
                continue

            tokenized_message = dict(message)
            if "content" in message:
                tokenized_message["content"], counts = tokenize_content(
                    message["content"], token_vault
                )
                total.update(counts)
            if "documentContext" in message:
                tokenized_message["documentContext"], counts = tokenize_content(
                    message["documentContext"], token_vault
                )
                total.update(counts)
            tokenized_messages.append(tokenized_message)

        tokenized_payload["messages"] = tokenized_messages

    if has_document_context:
        tokenized_payload["documentContext"], counts = tokenize_content(
            payload["documentContext"], token_vault
        )
        total.update(counts)

    return tokenized_payload, total


def restore_json(value: Any, token_vault: TokenVault) -> Tuple[Any, Counter]:
    """Recursively restore known tokens in a JSON-compatible object."""
    total = Counter()
    if isinstance(value, str):
        restored, counts = token_vault.restore_text(value)
        total.update(counts)
        return restored, total
    if isinstance(value, list):
        output = []
        for item in value:
            restored, counts = restore_json(item, token_vault)
            output.append(restored)
            total.update(counts)
        return output, total
    if isinstance(value, dict):
        output = {}
        for key, item in value.items():
            restored_key, key_counts = token_vault.restore_text(str(key))
            restored_value, value_counts = restore_json(item, token_vault)
            output[restored_key] = restored_value
            total.update(key_counts)
            total.update(value_counts)
        return output, total
    return value, total


def audit_response_pii_payload(payload: Any) -> list[Dict[str, Any]]:
    if not isinstance(payload, dict):
        return []
    choices = payload.get("choices")
    if not isinstance(choices, list):
        return []
    response_spans = []
    for choice_index, choice in enumerate(choices):
        if not isinstance(choice, dict):
            continue
        message = choice.get("message")
        if not isinstance(message, dict):
            continue
        response_text = "\n".join(extract_text_segments(message.get("content")))
        choice_spans = {
            "index": choice.get("index", choice_index),
            "content": audit_response_pii(response_text),
        }
        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list):
            tool_spans = []
            for tool_index, tool_call in enumerate(tool_calls):
                if not isinstance(tool_call, dict):
                    continue
                function = tool_call.get("function")
                if isinstance(function, dict) and isinstance(
                    function.get("arguments"), str
                ):
                    tool_spans.append(
                        {
                            "index": tool_call.get("index", tool_index),
                            "spans": audit_response_pii(function["arguments"]),
                        }
                    )
            if tool_spans:
                choice_spans["tool_call_arguments"] = tool_spans
        response_spans.append(choice_spans)
    return response_spans


def response_texts_for_log(
    payload: Any, response_spans: list[Dict[str, Any]] | None = None
) -> Any:
    if not isinstance(payload, dict) or not isinstance(payload.get("choices"), list):
        return payload

    choices = []
    spans_by_index = {
        item["index"]: item
        for item in response_spans or []
        if isinstance(item, dict) and "index" in item
    }
    for choice_index, choice in enumerate(payload["choices"]):
        if not isinstance(choice, dict):
            continue
        message = choice.get("message")
        if not isinstance(message, dict):
            continue

        logged_choice = {
            "index": choice.get("index", choice_index),
            "content": "\n".join(extract_text_segments(message.get("content"))),
        }
        choice_spans = spans_by_index.get(logged_choice["index"], {})
        if choice_spans.get("content"):
            logged_choice["__pii_guardrail_content_spans"] = choice_spans["content"]
        tool_arguments = []
        tool_spans_by_index = {
            item["index"]: item.get("spans", [])
            for item in choice_spans.get("tool_call_arguments", [])
            if isinstance(item, dict) and "index" in item
        }
        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list):
            for tool_index, tool_call in enumerate(tool_calls):
                if not isinstance(tool_call, dict):
                    continue
                function = tool_call.get("function")
                if isinstance(function, dict) and isinstance(
                    function.get("arguments"), str
                ):
                    logged_tool_call = {
                        "index": tool_call.get("index", tool_index),
                        "arguments": function["arguments"],
                    }
                    spans = tool_spans_by_index.get(
                        logged_tool_call["index"], []
                    )
                    if spans:
                        logged_tool_call["__pii_guardrail_spans"] = spans
                    tool_arguments.append(logged_tool_call)
        if tool_arguments:
            logged_choice["tool_call_arguments"] = tool_arguments
        choices.append(logged_choice)
    return {"choices": choices}


# ---------------------------------------------------------------------------
# App and authentication
# ---------------------------------------------------------------------------
app = FastAPI(title="PII Guardrail Proxy", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

CHAT_LOG_LIMIT = 10
CHAT_LOGS = deque(maxlen=CHAT_LOG_LIMIT)
CHAT_LOG_SEQUENCE = 0
CHAT_LOG_VERSION = 0


def mark_chat_logs_changed() -> None:
    global CHAT_LOG_VERSION
    CHAT_LOG_VERSION += 1


def first_chat_prompt(payload: Any) -> str:
    if not isinstance(payload, dict) or not isinstance(payload.get("messages"), list):
        return ""
    for message in payload["messages"]:
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "\n".join(
                item if isinstance(item, str) else item["text"]
                for item in content
                if isinstance(item, str)
                or isinstance(item, dict) and isinstance(item.get("text"), str)
            )
        if isinstance(content, dict) and isinstance(content.get("text"), str):
            return content["text"]
        return ""
    return ""


def response_payload_for_log(body: bytes) -> Any:
    try:
        return json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return body.decode("utf-8", errors="replace")


def check_proxy_auth(authorization: str | None) -> None:
    if not PROXY_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="Proxy API key is not configured. Generate and save a key in the PII Guardrail.",
        )
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    supplied = authorization.removeprefix("Bearer ").strip()
    if not secrets.compare_digest(supplied, PROXY_API_KEY):
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )


def make_ui_session(expires_at: int) -> str:
    message = f"ui-session:{expires_at}".encode("utf-8")
    signature = hmac.new(
        UI_ACCESS_KEY.encode("utf-8"), message, hashlib.sha256
    ).hexdigest()
    return f"{expires_at}.{signature}"


def check_ui_auth(request: Request) -> None:
    if not UI_ACCESS_KEY:
        raise HTTPException(status_code=503, detail="UI_ACCESS_KEY is not configured")
    session = request.cookies.get("pii_ui_session", "")
    try:
        expires_text, supplied_signature = session.split(".", 1)
        expires_at = int(expires_text)
    except (ValueError, TypeError):
        raise HTTPException(status_code=401, detail="UI authentication required")

    expected_signature = make_ui_session(expires_at).split(".", 1)[1]
    if expires_at <= int(time.time()) or not hmac.compare_digest(
        supplied_signature, expected_signature
    ):
        raise HTTPException(status_code=401, detail="UI authentication required")


def read_ui_config() -> Dict[str, Any]:
    if not UI_CONFIG_FILE.exists():
        config = {}
    else:
        try:
            with UI_CONFIG_FILE.open("r", encoding="utf-8") as config_file:
                config = json.load(config_file)
        except (OSError, json.JSONDecodeError) as exc:
            logging.exception("Unable to read UI configuration")
            raise HTTPException(
                status_code=500, detail="Saved UI configuration is invalid"
            ) from exc
        if not isinstance(config, dict):
            raise HTTPException(
                status_code=500, detail="Saved UI configuration must be a JSON object"
            )
    config.pop("DEBUG_LOG_DOWNSTREAM_REQUESTS", None)
    config.pop("DEBUG_LOG_CLIENT_RESPONSES", None)
    remove_gliner2_priorities(config)
    config.setdefault("VLLM_BASE_URL", VLLM_BASE_URL)
    config.setdefault("VLLM_API_KEY", VLLM_API_KEY)
    config.setdefault("PROXY_API_KEY", PROXY_API_KEY)
    config.setdefault("safety_checks", default_safety_check_settings())
    return config


def proxy_api_key_preview(api_key: str) -> str:
    return f"{api_key[:8]}..." if api_key else "Not configured"


def save_ui_config(config: Dict[str, Any]) -> None:
    config.pop("DEBUG_LOG_DOWNSTREAM_REQUESTS", None)
    config.pop("DEBUG_LOG_CLIENT_RESPONSES", None)
    remove_gliner2_priorities(config)

    UI_CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    temp_path = UI_CONFIG_FILE.with_name(
        f".{UI_CONFIG_FILE.name}.{secrets.token_hex(8)}.tmp"
    )
    try:
        with temp_path.open("w", encoding="utf-8") as config_file:
            json.dump(config, config_file, ensure_ascii=False, indent=2)
            config_file.write("\n")
        os.chmod(temp_path, 0o600)
        os.replace(temp_path, UI_CONFIG_FILE)
    finally:
        temp_path.unlink(missing_ok=True)


def validate_vllm_base_url(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise HTTPException(
            status_code=400, detail="VLLM_BASE_URL must be a non-empty URL"
        )
    try:
        parsed_url = httpx.URL(value.strip())
    except httpx.InvalidURL as exc:
        raise HTTPException(status_code=400, detail="VLLM_BASE_URL is invalid") from exc
    if (
        parsed_url.scheme not in {"http", "https"}
        or not parsed_url.host
        or parsed_url.query
        or parsed_url.fragment
        or parsed_url.username
        or parsed_url.password
    ):
        raise HTTPException(
            status_code=400,
            detail="VLLM_BASE_URL must be an HTTP(S) URL without credentials, query, or fragment",
        )
    if re.search(r"/(?:openai/)?v1/?$", parsed_url.path, re.IGNORECASE) is None:
        raise HTTPException(
            status_code=400,
            detail="VLLM_BASE_URL must end with /v1 or /openai/v1",
        )
    return str(parsed_url).rstrip("/")


async def read_request_body_limited(request: Request, max_bytes: int) -> bytes:
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > max_bytes:
            raise HTTPException(status_code=413, detail="Request body is too large")
        body.extend(chunk)
    return bytes(body)


def upstream_headers(incoming_headers) -> Dict[str, str]:
    # Do not forward the client's Authorization header or hop-by-hop headers.
    excluded = {
        "authorization",
        "host",
        "content-length",
        "connection",
        "transfer-encoding",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "upgrade",
        "accept-encoding",
    }
    headers = {k: v for k, v in incoming_headers.items() if k.lower() not in excluded}
    if VLLM_API_KEY:
        headers["Authorization"] = f"Bearer {VLLM_API_KEY}"
    headers["Accept-Encoding"] = "identity"
    return headers


def client_response_headers(upstream_headers) -> Dict[str, str]:
    allowed = {"content-type", "cache-control", "x-request-id"}
    return {k: v for k, v in upstream_headers.items() if k.lower() in allowed}


UI_PAGE = r"""<!doctype html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <meta name="theme-color" content="#f3f5f2">
    <title>PII Guardrail | Operations</title>
    <script>
        try {
            document.documentElement.dataset.theme = localStorage.getItem("pii-theme") === "dark"
                ? "dark"
                : "light";
        } catch {}
    </script>
    <style>
        :root {
            color-scheme: light;
            --paper: #f3f5f2;
            --surface: #ffffff;
            --page-start: #f8faf7;
            --page-end: #edf1ed;
            --ink: #17231f;
            --muted: #64716b;
            --line: #dce3dd;
            --line-strong: #cbd6ce;
            --green: #17684d;
            --green-dark: #104c39;
            --lime: #d9ef9c;
            --orange: #e8794f;
            --field: #fbfcfa;
            --row: #fcfdfb;
            --divider: #edf0ed;
            --error: #a63c27;
            --detection-highlight: #ffe08a;
            --detection-highlight-ink: #3b2b00;
            --panel-shadow: rgba(28, 54, 41, .07);
            --focus-ring: rgba(23, 104, 77, .12);
            font-family: "Avenir Next", Avenir, "Segoe UI", sans-serif;
        }
        :root[data-theme="dark"] {
            color-scheme: dark;
            --paper: #151d1a;
            --surface: #202b26;
            --page-start: #1d2923;
            --page-end: #111815;
            --ink: #e8eee9;
            --muted: #a7b5ac;
            --line: #3a4940;
            --line-strong: #53645a;
            --green: #62bb91;
            --green-dark: #4aa77b;
            --lime: #d8ef9b;
            --orange: #f1936c;
            --field: #18221d;
            --row: #1c2721;
            --divider: #344139;
            --error: #ff9a83;
            --detection-highlight: #66551f;
            --detection-highlight-ink: #fff3c4;
            --panel-shadow: rgba(0, 0, 0, .22);
            --focus-ring: rgba(98, 187, 145, .2);
        }
        * { box-sizing: border-box; }
        body {
            min-height: 100vh;
            margin: 0;
            color: var(--ink);
            background:
                radial-gradient(ellipse at 92% 6%, color-mix(in srgb, var(--lime) 12%, transparent), transparent 28rem),
                linear-gradient(135deg, var(--page-start) 0%, var(--paper) 50%, var(--page-end) 100%);
        }
        button, input, textarea { font: inherit; }
        button { cursor: pointer; }
        .topbar {
            min-height: 72px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0 clamp(20px, 5vw, 72px);
            border-bottom: 1px solid var(--line);
        }
        .topbar-actions { display: flex; align-items: center; gap: 20px; }
        .theme-control { display: inline-flex; align-items: center; gap: 9px; margin: 0; color: var(--muted); font-size: 13px; font-weight: 650; cursor: pointer; }
        .theme-control input { position: absolute; width: 1px; height: 1px; padding: 0; opacity: 0; }
        .switch-track { position: relative; width: 38px; height: 22px; flex: 0 0 auto; background: var(--line-strong); border: 1px solid var(--line-strong); border-radius: 20px; transition: background .18s ease, border-color .18s ease; }
        .switch-track::after { position: absolute; top: 2px; left: 2px; width: 16px; height: 16px; content: ""; background: var(--surface); border-radius: 50%; transition: transform .18s ease; }
        .theme-control input:checked + .switch-track { background: var(--green); border-color: var(--green); }
        .theme-control input:checked + .switch-track::after { transform: translateX(16px); }
        .theme-control input:focus-visible + .switch-track { outline: 3px solid var(--focus-ring); outline-offset: 2px; }
        .brand { display: flex; align-items: center; gap: 12px; font-weight: 750; }
        .brand-mark {
            display: grid;
            width: 34px;
            aspect-ratio: 1;
            place-items: center;
            color: var(--lime);
            background: var(--green);
            border-radius: 9px;
            font-size: 15px;
        }
        .top-label { color: var(--muted); font-size: 13px; }
        main { width: min(1050px, calc(100% - 40px)); margin: 58px auto 80px; }
        .eyebrow { color: var(--green); font-size: 11px; font-weight: 800; letter-spacing: 1.4px; text-transform: uppercase; }
        h1 { margin: 9px 0 8px; font-size: clamp(28px, 4vw, 40px); line-height: 1.1; }
        .subhead { margin: 0; color: var(--muted); font-size: 15px; }
        .lock-layout { display: grid; grid-template-columns: minmax(0, 1fr) minmax(270px, .7fr); gap: 54px; align-items: center; }
        .lock-panel { padding: 30px; background: var(--surface); border: 1px solid var(--line); border-radius: 8px; box-shadow: 0 18px 50px var(--panel-shadow); }
        label { display: block; margin-bottom: 8px; font-size: 13px; font-weight: 700; }
        input, textarea {
            width: 100%;
            padding: 12px 13px;
            color: var(--ink);
            background: var(--field);
            border: 1px solid var(--line-strong);
            border-radius: 5px;
            outline: none;
        }
        input:focus, textarea:focus, select:focus { border-color: var(--green); box-shadow: 0 0 0 3px var(--focus-ring); }
        .primary, .secondary {
            min-height: 42px;
            padding: 0 16px;
            border-radius: 5px;
            font-weight: 700;
        }
        .primary { color: #fff; background: var(--green); border: 1px solid var(--green); }
        .primary:hover { background: var(--green-dark); }
        .secondary { color: var(--ink); background: var(--surface); border: 1px solid var(--line); }
        .secondary:hover { border-color: var(--green); }
        .floating-save-button {
            position: fixed;
            top: 84px;
            right: clamp(16px, 5vw, 72px);
            z-index: 20;
            box-shadow: 0 8px 24px var(--panel-shadow);
        }
        .floating-save-button[hidden] { display: none; }
        .login-submit { width: 100%; margin-top: 14px; }
        .login-note { min-height: 20px; margin: 12px 0 0; color: var(--error); font-size: 13px; }
        .lock-aside { padding: 22px 0; border-top: 3px solid var(--orange); }
        .lock-aside strong { display: block; margin-bottom: 8px; font-size: 17px; }
        .lock-aside p { margin: 0; color: var(--muted); font-size: 14px; line-height: 1.6; }
        .hidden { display: none !important; }
        .dashboard-head { display: flex; justify-content: space-between; align-items: end; gap: 20px; margin-bottom: 28px; }
        .head-actions { display: flex; align-items: center; justify-content: flex-end; flex-wrap: wrap; gap: 8px; }
        .reset-counters-status { color: var(--muted); font-size: 12px; }
        .reset-counters-status[data-state="error"] { color: var(--error); }
        .dashboard-overview { display: grid; grid-template-columns: minmax(240px, .7fr) minmax(0, 1.3fr); gap: 16px; }
        .stats { display: grid; grid-template-columns: 1fr; align-content: start; gap: 12px; }
        .stat { min-height: 122px; padding: 19px; background: var(--surface); border: 1px solid var(--line); border-radius: 7px; }
        .stat-label { color: var(--muted); font-size: 13px; }
        .stat-value { display: block; margin-top: 12px; font-size: 31px; font-weight: 750; letter-spacing: 0; }
        .stat-description { margin: 8px 0 0; color: var(--muted); font-size: 11px; line-height: 1.4; }
        .settings-tabs { display: flex; gap: 4px; margin-bottom: 16px; overflow-x: auto; border-bottom: 1px solid var(--line); }
        .settings-tab { flex: 1 0 auto; padding: 12px 16px; color: var(--muted); background: transparent; border: 0; border-bottom: 3px solid transparent; font-weight: 700; white-space: nowrap; }
        .settings-tab[aria-selected="true"] { color: var(--green); border-bottom-color: var(--green); }
        .settings-tab:focus-visible { outline: 3px solid var(--focus-ring); outline-offset: -3px; }
        .content-grid { display: grid; grid-template-columns: minmax(0, 1fr); gap: 16px; }
        .content-grid.logs-active { grid-template-columns: minmax(0, 1fr); }
        .logs-tabpanel { grid-column: 1 / -1; }
        .dashboard-tabpanel { display: grid; gap: 16px; }
        .dashboard-tabpanel[hidden] { display: none; }
        .dashboard-panel-head { display: flex; justify-content: flex-end; align-items: center; gap: 8px; flex-wrap: wrap; }
        .logs-memory-note { margin: 0; color: var(--muted); font-size: 13px; }
        .logs-layout { display: grid; grid-template-columns: minmax(220px, .7fr) minmax(0, 1.3fr); gap: 16px; height: min(72vh, 720px); min-height: 420px; }
        .logs-list-section, .logs-payload-section { display: flex; flex-direction: column; min-height: 0; }
        .logs-list-section { min-width: 0; overflow: hidden; }
        .logs-chat-list { display: grid; grid-template-columns: minmax(0, 1fr); align-content: start; gap: 7px; overflow-x: hidden; overflow-y: auto; min-width: 0; min-height: 0; margin: 0; padding: 0; list-style: none; }
        .logs-chat-list li { min-width: 0; }
        .logs-chat-item { display: block; width: 100%; max-width: 100%; min-width: 0; overflow: hidden; padding: 11px 12px; color: var(--ink); background: var(--row); border: 1px solid var(--line); border-radius: 5px; text-align: left; text-overflow: ellipsis; white-space: nowrap; }
        .logs-chat-item[aria-pressed="true"] { color: var(--green-dark); border-color: var(--green); }
        .logs-payload-column { display: grid; grid-template-rows: minmax(0, 1fr) minmax(0, 1fr); gap: 16px; min-height: 0; }
        .logs-payload { display: block; width: 100%; min-width: 0; min-height: 0; flex: 1; margin: 0; overflow: auto; padding: 12px; color: var(--ink); background: var(--field); border: 1px solid var(--line); border-radius: 5px; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 12px; line-height: 1.5; white-space: pre-wrap; overflow-wrap: anywhere; }
        .logs-payload mark { color: var(--detection-highlight-ink); background: var(--detection-highlight); border-radius: 2px; }
        .tokenization-test { margin-top: 16px; }
        .tokenization-test-fields { display: grid; gap: 14px; }
        .tokenization-test-input-heading { display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 6px; }
        .tokenization-test-input-heading label { margin-bottom: 0; }
        .tokenization-test-input-heading button { min-height: 34px; padding: 0 12px; font-size: 12px; }
        .tokenization-test-input-heading button[hidden] { display: none; }
        .tokenization-test textarea { min-height: 120px; resize: vertical; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 13px; line-height: 1.5; }
        .tokenization-test-output-label { display: block; margin-bottom: 6px; }
        .tokenization-test-output {
            display: block;
            width: 100%;
            height: 220px;
            min-height: 120px;
            margin: 0;
            overflow: auto;
            padding: 12px 13px;
            color: var(--muted);
            background: var(--field);
            border: 1px solid var(--line-strong);
            border-radius: 5px;
            resize: vertical;
            font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
            font-size: 13px;
            line-height: 1.5;
            white-space: pre-wrap;
            overflow-wrap: anywhere;
        }
        .tokenization-test-output-safety { height: 124px; }
        .tokenization-test-status { min-height: 18px; margin: 8px 0 0; color: var(--muted); font-size: 12px; }
        .tokenization-test-status[data-state="error"] { color: var(--error); }
        .settings-stack { display: grid; align-content: start; gap: 16px; }
        .settings-stack[hidden] { display: none; }
        .connection-fields { display: grid; gap: 14px; }
        .connection-fields input { min-height: 41px; font-size: 13px; }
        .connection-url-row { display: grid; grid-template-columns: minmax(0, 1fr) auto; align-items: center; gap: 8px; }
        .connection-url-row input { min-width: 0; }
        .models-check-status { display: flex; align-items: center; min-height: 20px; margin: 7px 0 0; color: var(--muted); font-size: 12px; line-height: 1.5; }
        .models-check-status[data-state="success"] { color: var(--green); }
        .models-check-status[data-state="error"] { color: var(--error); }
        .progress-dots { display: inline-flex; gap: 3px; margin-left: 6px; }
        .progress-dots[hidden] { display: none; }
        .progress-dots i { width: 4px; height: 4px; border-radius: 50%; background: currentColor; animation: model-check-pulse 1s infinite ease-in-out; opacity: .25; }
        .progress-dots i:nth-child(2) { animation-delay: .15s; }
        .progress-dots i:nth-child(3) { animation-delay: .3s; }
        @keyframes model-check-pulse { 50% { opacity: 1; } }
        @media (prefers-reduced-motion: reduce) { .progress-dots i { animation: none; opacity: 1; } }
        .settings-group + .settings-group { margin-top: 20px; padding-top: 18px; border-top: 1px solid var(--line); }
        .settings-group-title { margin: 0 0 12px; color: var(--muted); font-size: 12px; font-weight: 750; }
        .proxy-key-warning { margin: 0 0 10px; color: var(--error); font-size: 13px; font-weight: 650; }
        .proxy-key-warning[hidden] { display: none; }
        .proxy-key-row { display: grid; grid-template-columns: minmax(0, 1fr) auto; align-items: center; gap: 12px; }
        .proxy-key-preview { overflow: hidden; color: var(--ink); font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 13px; text-overflow: ellipsis; }
        .proxy-url-value { display: block; overflow-wrap: anywhere; color: var(--ink); font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 12px; line-height: 1.5; }
        .key-dialog { width: min(480px, calc(100vw - 32px)); padding: 22px; color: var(--ink); background: var(--surface); border: 1px solid var(--line); border-radius: 7px; }
        .key-dialog::backdrop { background: rgb(0 0 0 / 55%); }
        .key-dialog h2 { margin: 0 0 8px; }
        .key-dialog p { margin: 0 0 16px; color: var(--muted); font-size: 13px; line-height: 1.5; }
        .generated-key-row { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 8px; }
        .generated-key-row input { min-width: 0; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 13px; }
        .key-dialog-note { min-height: 20px; margin: 10px 0 0 !important; color: var(--muted) !important; }
        .key-dialog-note[data-error="true"] { color: var(--error) !important; }
        .key-dialog-actions { display: flex; justify-content: flex-end; gap: 8px; margin-top: 12px; }
        .section { padding: 22px; background: var(--surface); border: 1px solid var(--line); border-radius: 7px; }
        .section-head { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; margin-bottom: 14px; }
        .panel-toggle { min-height: 34px; padding: 0 12px; font-size: 12px; white-space: nowrap; }
        h2 { margin: 0; font-size: 17px; }
        .section-note { margin: 0; color: var(--muted); font-size: 12px; }
        .pii-list { display: grid; gap: 10px; }
        .pii-row { padding: 17px; border: 1px solid var(--line); border-radius: 6px; background: var(--row); }
        .pii-row-head { display: flex; align-items: center; justify-content: space-between; gap: 16px; margin-bottom: 16px; }
        .pii-title { min-width: 0; }
        .pii-title h3 { margin: 0; font-size: 16px; }
        .pii-key { display: block; margin-top: 3px; color: var(--muted); font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 11px; }
        .enabled-toggle { display: flex; align-items: center; gap: 8px; flex: 0 0 auto; margin: 0; font-size: 13px; }
        .enabled-toggle input { width: 17px; height: 17px; margin: 0; accent-color: var(--green); }
        .pii-fields { display: grid; grid-template-columns: minmax(0, 1fr); gap: 13px 16px; }
        .pii-row-actions { display: flex; align-items: center; gap: 12px; }
        .delete-check-button { display: grid; width: 36px; min-height: 36px; flex: 0 0 auto; place-items: center; padding: 7px; color: var(--error); }
        .delete-check-button svg { width: 17px; height: 17px; fill: none; stroke: currentColor; stroke-width: 1.8; stroke-linecap: round; stroke-linejoin: round; }
        .regex-check-toolbar { display: flex; justify-content: flex-end; margin-bottom: 12px; }
        .setting-field { min-width: 0; }
        .setting-field label { margin-bottom: 6px; font-size: 12px; }
        .setting-field select { width: 100%; min-height: 41px; padding: 8px 10px; color: var(--ink); background: var(--field); border: 1px solid var(--line-strong); border-radius: 5px; }
        .setting-field textarea { min-height: 72px; resize: vertical; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 12px; line-height: 1.5; }
        .empty-settings { margin: 4px 0; color: var(--muted); font-size: 13px; }
        .save-row { display: flex; justify-content: space-between; align-items: center; gap: 12px; margin-top: 12px; }
        .save-note { color: var(--muted); font-size: 13px; }
        .reason-list { display: grid; gap: 11px; margin: 0; padding: 0; list-style: none; }
        .reason-list li { display: flex; justify-content: space-between; gap: 12px; padding-bottom: 9px; border-bottom: 1px solid var(--divider); font-size: 13px; }
        .reason-list li:last-child { border-bottom: 0; }
        .reason-count { font-weight: 750; }
        .latest { margin-top: 19px; padding-top: 15px; border-top: 1px solid var(--line); }
        .latest .stat-label { display: block; margin-bottom: 5px; }
        .latest time { font-size: 12px; }
        @media (max-width: 720px) {
            main { margin-top: 36px; }
            .lock-layout, .content-grid { grid-template-columns: 1fr; gap: 24px; }
            .logs-layout { grid-template-columns: 1fr; height: auto; min-height: 0; }
            .logs-list-section { max-height: 32vh; min-height: 180px; }
            .logs-payload-column { grid-template-rows: minmax(240px, 1fr) minmax(240px, 1fr); }
            .lock-panel { padding: 22px; }
            .dashboard-head { align-items: start; flex-direction: column; }
            .dashboard-overview { grid-template-columns: 1fr; }
            .stats { gap: 8px; }
            .stat { min-height: 105px; padding: 14px; }
            .stat-value { font-size: 25px; }
            .top-label { font-size: 11px; }
        }
        @media (max-width: 420px) {
            .stats { grid-template-columns: 1fr; }
            .stat { min-height: 88px; }
            .stat-value { margin-top: 6px; }
            .save-row { align-items: stretch; flex-direction: column; }
            .save-row button { width: 100%; }
        }
    </style>
</head>
<body>
    <header class="topbar">
        <div class="brand"><span class="brand-mark" aria-hidden="true">PG</span><span>PII Guardrail</span></div>
        <div class="topbar-actions">
            <span class="top-label">PROXY OPERATIONS</span>
            <label class="theme-control" for="theme-toggle">
                <input id="theme-toggle" type="checkbox" role="switch" aria-label="Dark mode">
                <span class="switch-track" aria-hidden="true"></span>
                <span>Dark mode</span>
            </label>
        </div>
    </header>
    <button id="floating-save-button" class="primary floating-save-button" type="button" aria-keyshortcuts="Control+S Meta+S" hidden>Save Settings</button>
    <main>
        <section id="login-view" class="lock-layout" aria-labelledby="login-title">
            <div>
                <div class="eyebrow">Restricted console</div>
                <h1 id="login-title">Operations access</h1>
                <p class="subhead">Enter the UI access key to view proxy activity and manage saved configuration.</p>
            </div>
            <form id="login-form" class="lock-panel">
                <label for="access-key">UI access key</label>
                <input id="access-key" name="key" type="password" autocomplete="current-password" required>
                <button class="primary login-submit" type="submit">Unlock console</button>
                <p id="login-note" class="login-note" role="status" aria-live="polite"></p>
            </form>
            <aside class="lock-aside">
                <strong>Protected by your environment key</strong>
                <p>The console does not expose the access key to the browser after sign-in. Sessions expire after 12 hours.</p>
            </aside>
        </section>

        <section id="dashboard" class="hidden" aria-labelledby="dashboard-title">
            <div class="dashboard-head">
                <div>
                    <div class="eyebrow">Proxy overview</div>
                    <h1 id="dashboard-title">Operations</h1>
                    <p class="subhead">PII/PHI redaction activity and persisted application settings.</p>
                </div>
                <div class="head-actions">
                    <button id="logout-button" class="secondary" type="button">Lock console</button>
                </div>
            </div>
            <div class="settings-tabs" role="tablist" aria-label="Settings and testing">
                <button id="dashboard-tab" class="settings-tab" type="button" role="tab" aria-selected="true" aria-controls="dashboard-tabpanel" tabindex="0">Dashboard</button>
                <button id="application-settings-tab" class="settings-tab" type="button" role="tab" aria-selected="false" aria-controls="application-settings-tabpanel" tabindex="-1">Application Settings</button>
                <button id="guardrail-settings-tab" class="settings-tab" type="button" role="tab" aria-selected="false" aria-controls="guardrail-settings-tabpanel" tabindex="-1">Guardrail Settings</button>
                <button id="guardrail-testing-tab" class="settings-tab" type="button" role="tab" aria-selected="false" aria-controls="guardrail-testing-tabpanel" tabindex="-1">Guardrail Testing</button>
                <button id="logs-tab" class="settings-tab" type="button" role="tab" aria-selected="false" aria-controls="logs-tabpanel" tabindex="-1">Logs</button>
            </div>
            <div id="dashboard-content-grid" class="content-grid">
                <div id="dashboard-tabpanel" class="dashboard-tabpanel" role="tabpanel" aria-labelledby="dashboard-tab" tabindex="0">
                    <div class="dashboard-panel-head">
                        <button id="refresh-button" class="secondary" type="button">Refresh</button>
                        <button id="reset-counters-button" class="secondary" type="button">Reset Counters</button>
                        <span id="reset-counters-status" class="reset-counters-status" role="status" aria-live="polite"></span>
                    </div>
                    <div class="dashboard-overview">
                        <div class="stats" aria-label="PII/PHI detection counts">
                            <div class="stat"><span class="stat-label">Total PII/PHI detections</span><strong id="total-stat" class="stat-value">0</strong><p class="stat-description">Combined request redactions and response detections.</p></div>
                            <div class="stat"><span class="stat-label">Request PII/PHI redactions</span><strong id="outbound-stat" class="stat-value">0</strong><p class="stat-description">Detected and replaced before the request is sent to the endpoint LLM.</p></div>
                            <div class="stat"><span class="stat-label">Response PII/PHI detections</span><strong id="inbound-stat" class="stat-value">0</strong><p class="stat-description">Configured checks inspect generated response text; detections are logged only, not masked.</p></div>
                        </div>
                        <section id="reasons-panel" class="section" aria-labelledby="reasons-title">
                            <div class="section-head">
                                <h2 id="reasons-title">PII/PHI detections by type</h2>
                            </div>
                            <ul id="reason-list" class="reason-list"></ul>
                            <div class="latest">
                                <span class="stat-label">Latest audit entry</span>
                                <time id="latest-stat">No activity recorded</time>
                            </div>
                        </section>
                    </div>
                </div>
                <div id="application-settings-tabpanel" class="settings-stack" role="tabpanel" aria-labelledby="application-settings-tab" tabindex="0" hidden>
                    <section class="section" aria-labelledby="settings-title">
                        <div class="section-head">
                            <h2 id="settings-title">Application settings</h2>
                        </div>
                        <div>
                            <div class="settings-group">
                                <h3 class="settings-group-title">Upstream connection</h3>
                                <div class="connection-fields">
                                    <div class="setting-field">
                                        <label for="vllm-base-url">vLLM Base URL</label>
                                        <div class="connection-url-row">
                                            <input id="vllm-base-url" type="url" autocomplete="url" required>
                                            <button id="check-models-button" class="secondary" type="button">Check Models</button>
                                        </div>
                                        <p id="models-check-status" class="models-check-status" role="status" aria-live="polite"><span id="models-check-message"></span><span id="models-check-dots" class="progress-dots" hidden aria-hidden="true"><i></i><i></i><i></i></span></p>
                                    </div>
                                    <div class="setting-field">
                                        <label for="vllm-api-key">vLLM API Key (optional)</label>
                                        <div class="connection-url-row">
                                            <input id="vllm-api-key" type="password" autocomplete="new-password">
                                            <button id="save-vllm-api-key-button" class="primary" type="button">Save</button>
                                        </div>
                                        <p id="vllm-api-key-status" class="models-check-status" role="status" aria-live="polite"></p>
                                    </div>
                                </div>
                            </div>
                            <div class="settings-group">
                                <h3 class="settings-group-title">Proxy authentication</h3>
                                <div class="connection-fields">
                                    <div class="setting-field">
                                        <span class="stat-label">Proxy URL</span>
                                        <code id="proxy-url" class="proxy-url-value"></code>
                                    </div>
                                    <div class="setting-field">
                                        <span class="stat-label">Proxy API Key</span>
                                        <p id="proxy-api-key-warning" class="proxy-key-warning" role="alert" hidden>You must generate and save a new key before the proxy will accept requests.</p>
                                        <div class="proxy-key-row">
                                            <code id="proxy-api-key-preview" class="proxy-key-preview">Loading...</code>
                                            <button id="generate-proxy-key" class="secondary" type="button">Generate new key</button>
                                        </div>
                                    </div>
                                </div>
                            </div>
                        </div>
                    </section>
                </div>
                <div id="guardrail-settings-tabpanel" class="settings-stack" role="tabpanel" aria-labelledby="guardrail-settings-tab" tabindex="0" hidden>
                    <section class="section" aria-labelledby="safety-checks-title">
                        <div class="section-head">
                            <h2 id="safety-checks-title">Safety Moderation</h2>
                            <button class="secondary panel-toggle" type="button" aria-controls="safety-check-content" aria-expanded="false" aria-label="Expand Safety Moderation" data-panel-title="Safety Moderation">Expand</button>
                        </div>
                        <div id="safety-check-content" hidden>
                            <p class="section-note">Prompt checks run before PII tokenization; response checks analyze generated answers, including after streamed generation completes. Results are logged without message text. Unsafe classifications never block or rewrite a chat.</p>
                            <div id="safety-check-settings" class="pii-list" aria-label="Safety moderation settings"></div>
                            <div class="save-row">
                                <span id="safety-config-note" class="save-note" role="status" aria-live="polite">Safety moderation and PII settings are saved together.</span>
                            </div>
                        </div>
                    </section>
                    <section class="section" aria-labelledby="gliner2-labels-title">
                        <div class="section-head">
                            <h2 id="gliner2-labels-title">GLiNER2 Labels</h2>
                            <button class="secondary panel-toggle" type="button" aria-controls="gliner2-label-content" aria-expanded="false" aria-label="Expand GLiNER2 Labels" data-panel-title="GLiNER2 Labels">Expand</button>
                        </div>
                        <div id="gliner2-label-content" hidden>
                            <p class="section-note">First-pass detection. For overlapping spans, the highest-confidence detection supplies the token label.</p>
                            <div class="regex-check-toolbar">
                                <button id="add-gliner2-label-button" class="secondary" type="button"><span aria-hidden="true">+</span> Add Label</button>
                            </div>
                            <div id="gliner2-label-settings" class="pii-list" aria-label="GLiNER2 label settings"></div>
                            <div class="save-row">
                                <span id="label-config-note" class="save-note" role="status" aria-live="polite">GLiNER2 labels and regex checks are saved together.</span>
                            </div>
                        </div>
                    </section>
                    <section class="section" aria-labelledby="checks-title">
                        <div class="section-head">
                            <h2 id="checks-title">Regex Checks</h2>
                            <button class="secondary panel-toggle" type="button" aria-controls="pii-checks-content" aria-expanded="false" aria-label="Expand Regex Checks" data-panel-title="Regex Checks">Expand</button>
                        </div>
                        <div id="pii-checks-content" hidden>
                            <p class="section-note">Enabled regex checks run after GLiNER2 to catch PII it may have missed.</p>
                            <div class="regex-check-toolbar">
                                <button id="add-regex-check-button" class="secondary" type="button"><span aria-hidden="true">+</span> Add check</button>
                            </div>
                            <div id="pii-settings" class="pii-list" aria-label="PII detection settings"></div>
                            <div class="save-row">
                                <span id="config-note" class="save-note" role="status" aria-live="polite">GLiNER2 labels and regex checks are saved together.</span>
                            </div>
                        </div>
                    </section>
                </div>
                <div id="guardrail-testing-tabpanel" class="settings-stack" role="tabpanel" aria-labelledby="guardrail-testing-tab" tabindex="0" hidden>
                    <section class="section tokenization-test" aria-labelledby="tokenization-test-title">
                        <div class="section-head">
                            <h2 id="tokenization-test-title">Tokenization Test</h2>
                            <p class="section-note">Runs enabled PII detection and prompt/response safety checks on the sample; it is not forwarded to the endpoint LLM.</p>
                        </div>
                        <div class="tokenization-test-fields">
                            <div class="setting-field">
                                <div class="tokenization-test-input-heading">
                                    <label for="tokenization-test-input">Sample text</label>
                                    <button id="tokenization-test-button" class="primary" type="button" hidden>Test</button>
                                </div>
                                <textarea id="tokenization-test-input" rows="8" placeholder="Paste sample text, then choose Test."></textarea>
                            </div>
                            <div class="setting-field">
                                <span id="tokenization-test-output-label" class="stat-label tokenization-test-output-label">Tokenized output</span>
                                <pre id="tokenization-test-output" class="tokenization-test-output" aria-labelledby="tokenization-test-output-label" aria-live="polite">Tokenized text will appear here after you choose Test.</pre>
                            </div>
                            <div class="setting-field">
                                <span id="tokenization-test-safety-output-label" class="stat-label tokenization-test-output-label">Safety moderation results</span>
                                <pre id="tokenization-test-safety-output" class="tokenization-test-output tokenization-test-output-safety" aria-labelledby="tokenization-test-safety-output-label" aria-live="polite">Enabled safety check results will appear here.</pre>
                            </div>
                        </div>
                        <p id="tokenization-test-status" class="tokenization-test-status" role="status" aria-live="polite"></p>
                    </section>
                </div>
                <div id="logs-tabpanel" class="settings-stack logs-tabpanel" role="tabpanel" aria-labelledby="logs-tab" tabindex="0" hidden>
                    <p class="logs-memory-note">These sanitized requests and assembled pre-restoration responses are held temporarily in memory. They are not written to disk or external logging services. Refreshing this page clears the list.</p>
                    <div class="logs-layout">
                        <section class="section logs-list-section" aria-labelledby="logs-chats-title">
                            <div class="section-head">
                                <h2 id="logs-chats-title">Chats</h2>
                            </div>
                            <ul id="logs-chat-list" class="logs-chat-list" aria-label="Recent chat requests"></ul>
                            <p id="logs-list-status" class="section-note" role="status" aria-live="polite">No chats captured yet.</p>
                        </section>
                        <div class="logs-payload-column">
                            <section class="section logs-payload-section" aria-labelledby="logs-request-title">
                                <div class="section-head">
                                    <h2 id="logs-request-title">Sanitized request sent to LLM endpoint</h2>
                                </div>
                                <pre id="logs-request-payload" class="logs-payload" spellcheck="false" aria-label="Sanitized request payload">Select a chat to inspect its request payload.</pre>
                            </section>
                            <section class="section logs-payload-section" aria-labelledby="logs-response-title">
                                <div class="section-head">
                                    <h2 id="logs-response-title">Assembled LLM response before token restoration</h2>
                                    <p class="section-note">Detected PII/PHI is highlighted.</p>
                                </div>
                                <pre id="logs-response-payload" class="logs-payload" aria-label="Assembled response before token restoration">Select a chat to inspect its response payload.</pre>
                            </section>
                        </div>
                    </div>
                </div>
            </div>            
        </section>
        <dialog id="proxy-key-dialog" class="key-dialog" aria-labelledby="proxy-key-dialog-title" aria-describedby="proxy-key-dialog-description">
            <h2 id="proxy-key-dialog-title">New Proxy API Key</h2>
            <p id="proxy-key-dialog-description">This key is shown only once. Copy it now; after saving or closing this dialog, it cannot be viewed again.</p>
            <label for="generated-proxy-key">Generated key</label>
            <div class="generated-key-row">
                    <input id="generated-proxy-key" type="text" autocomplete="off" readonly spellcheck="false">
                <button id="copy-proxy-key" class="secondary" type="button">Copy</button>
            </div>
            <p id="proxy-key-dialog-note" class="key-dialog-note" role="status" aria-live="polite"></p>
            <div class="key-dialog-actions">
                <button id="cancel-proxy-key" class="secondary" type="button">Cancel</button>
                <button id="save-proxy-key" class="primary" type="button">Save key</button>
            </div>
        </dialog>
        <dialog id="regex-check-dialog" class="key-dialog" aria-labelledby="regex-check-dialog-title" aria-describedby="regex-check-dialog-description">
            <h2 id="regex-check-dialog-title">Add Regex Check</h2>
            <form id="regex-check-form">
                <label for="regex-check-name">Check name</label>
                <input id="regex-check-name" type="text" autocomplete="off" required>
                <label for="regex-check-pattern">Regex pattern</label>
                <textarea id="regex-check-pattern" rows="4" required></textarea>
                <label class="enabled-toggle" for="regex-check-enabled">
                    <input id="regex-check-enabled" type="checkbox" checked>
                    Enabled
                </label>
                <p id="regex-check-dialog-note" class="key-dialog-note" role="alert" aria-live="polite"></p>
                <div class="key-dialog-actions">
                    <button id="cancel-regex-check" class="secondary" type="button">Cancel</button>
                    <button class="primary" type="submit">Add check</button>
                </div>
            </form>
        </dialog>
        <dialog id="gliner2-label-dialog" class="key-dialog" aria-labelledby="gliner2-label-dialog-title">
            <h2 id="gliner2-label-dialog-title">Add GLiNER2 Label</h2>
            <form id="gliner2-label-form">
                <label for="gliner2-label-name">Label</label>
                <input id="gliner2-label-name" type="text" autocomplete="off" required>
                <label class="enabled-toggle" for="gliner2-label-enabled">
                    <input id="gliner2-label-enabled" type="checkbox" checked>
                    Enabled
                </label>
                <p id="gliner2-label-dialog-note" class="key-dialog-note" role="alert" aria-live="polite"></p>
                <div class="key-dialog-actions">
                    <button id="cancel-gliner2-label" class="secondary" type="button">Cancel</button>
                    <button class="primary" type="submit">Add Label</button>
                </div>
            </form>
        </dialog>
    </main>
    <script>
        const loginView = document.querySelector("#login-view");
        const dashboard = document.querySelector("#dashboard");
        const loginNote = document.querySelector("#login-note");
        const resetCountersButton = document.querySelector("#reset-counters-button");
        const resetCountersStatus = document.querySelector("#reset-counters-status");
        const contentGrid = document.querySelector("#dashboard-content-grid");
        const logsTab = document.querySelector("#logs-tab");
        const logsChatList = document.querySelector("#logs-chat-list");
        const logsListStatus = document.querySelector("#logs-list-status");
        const logsRequestPayload = document.querySelector("#logs-request-payload");
        const logsResponsePayload = document.querySelector("#logs-response-payload");
        const settingsContainer = document.querySelector("#pii-settings");
        const labelSettingsContainer = document.querySelector("#gliner2-label-settings");
        const safetySettingsContainer = document.querySelector("#safety-check-settings");
        const configNote = document.querySelector("#config-note");
        const labelConfigNote = document.querySelector("#label-config-note");
        const safetyConfigNote = document.querySelector("#safety-config-note");
        const floatingSaveButton = document.querySelector("#floating-save-button");
        const configNotes = [configNote, labelConfigNote, safetyConfigNote];
        const themeToggle = document.querySelector("#theme-toggle");
        const modelsCheckStatus = document.querySelector("#models-check-status");
        const modelsCheckMessage = document.querySelector("#models-check-message");
        const modelsCheckDots = document.querySelector("#models-check-dots");
        const tokenizationTestInput = document.querySelector("#tokenization-test-input");
        const tokenizationTestOutput = document.querySelector("#tokenization-test-output");
        const tokenizationTestSafetyOutput = document.querySelector("#tokenization-test-safety-output");
        const tokenizationTestStatus = document.querySelector("#tokenization-test-status");
        const tokenizationTestButton = document.querySelector("#tokenization-test-button");
        const proxyUrl = new URL(window.location.href);
        proxyUrl.pathname = proxyUrl.pathname.replace(/\/+$/, "") + "/v1";
        proxyUrl.search = "";
        proxyUrl.hash = "";
        document.querySelector("#proxy-url").textContent = proxyUrl.toString();
        const proxyKeyDialog = document.querySelector("#proxy-key-dialog");
        const generatedProxyKey = document.querySelector("#generated-proxy-key");
        const proxyKeyDialogNote = document.querySelector("#proxy-key-dialog-note");
        const regexCheckDialog = document.querySelector("#regex-check-dialog");
        const regexCheckForm = document.querySelector("#regex-check-form");
        const regexCheckNameInput = document.querySelector("#regex-check-name");
        const regexCheckPatternInput = document.querySelector("#regex-check-pattern");
        const regexCheckEnabledInput = document.querySelector("#regex-check-enabled");
        const regexCheckDialogNote = document.querySelector("#regex-check-dialog-note");
        const gliner2LabelDialog = document.querySelector("#gliner2-label-dialog");
        const gliner2LabelForm = document.querySelector("#gliner2-label-form");
        const gliner2LabelNameInput = document.querySelector("#gliner2-label-name");
        const gliner2LabelEnabledInput = document.querySelector("#gliner2-label-enabled");
        const gliner2LabelDialogNote = document.querySelector("#gliner2-label-dialog-note");
        let loadedConfig = {};
        let pendingProxyApiKey = "";
        let settingsRevision = 0;
        let regexCheckFieldId = 0;
        let dashboardInitialized = false;
        let chatLogs = [];
        let selectedChatLogId = null;
        let chatLogsVersion = null;
        let chatLogsRefreshInProgress = false;

        function setConfigNote(message) {
            for (const note of configNotes) note.textContent = message;
        }

        function markSettingsDirty() {
            settingsRevision += 1;
            floatingSaveButton.hidden = false;
            setConfigNote("");
        }

        for (const container of [
            settingsContainer,
            labelSettingsContainer,
            safetySettingsContainer,
        ]) {
            container.addEventListener("input", (event) => {
                if (event.target.matches("input:not([type=checkbox]), textarea")) {
                    markSettingsDirty();
                }
            });
            container.addEventListener("change", (event) => {
                if (event.target.matches("select, input[type=checkbox]")) {
                    markSettingsDirty();
                }
            });
        }

        for (const toggle of document.querySelectorAll(".panel-toggle")) {
            const panel = document.getElementById(toggle.getAttribute("aria-controls"));
            toggle.addEventListener("click", () => {
                const expanded = toggle.getAttribute("aria-expanded") !== "true";
                panel.hidden = !expanded;
                toggle.setAttribute("aria-expanded", String(expanded));
                toggle.textContent = expanded ? "Collapse" : "Expand";
                toggle.setAttribute(
                    "aria-label",
                    `${expanded ? "Collapse" : "Expand"} ${toggle.dataset.panelTitle}`
                );
            });
        }

        const settingsTabs = [...document.querySelectorAll(".settings-tab")];
        function activateSettingsTab(tab, moveFocus = false) {
            for (const candidate of settingsTabs) {
                const selected = candidate === tab;
                candidate.setAttribute("aria-selected", String(selected));
                candidate.tabIndex = selected ? 0 : -1;
                document.getElementById(candidate.getAttribute("aria-controls")).hidden = !selected;
            }
            contentGrid.classList.toggle("logs-active", tab === logsTab);
            if (moveFocus) tab.focus();
            if (tab === logsTab) void refreshChatLogs();
        }

        for (const [index, tab] of settingsTabs.entries()) {
            tab.addEventListener("click", () => activateSettingsTab(tab));
            tab.addEventListener("keydown", (event) => {
                let nextIndex;
                if (event.key === "ArrowRight") nextIndex = (index + 1) % settingsTabs.length;
                else if (event.key === "ArrowLeft") nextIndex = (index - 1 + settingsTabs.length) % settingsTabs.length;
                else if (event.key === "Home") nextIndex = 0;
                else if (event.key === "End") nextIndex = settingsTabs.length - 1;
                else return;
                event.preventDefault();
                activateSettingsTab(settingsTabs[nextIndex], true);
            });
        }

        function renderChatLogs() {
            logsChatList.replaceChildren();
            if (!chatLogs.length) {
                logsListStatus.textContent = "No chats captured yet.";
                logsRequestPayload.textContent = "Select a chat to inspect its request payload.";
                logsResponsePayload.textContent = "Select a chat to inspect its response payload.";
                return;
            }

            logsListStatus.textContent = "";
            for (const entry of chatLogs) {
                const fullTitle = (typeof entry.title === "string" ? entry.title : "").trim();
                const hoverTitle = fullTitle.length > 45
                    ? `${fullTitle.slice(0, 42)}...`
                    : fullTitle || "No text prompt";
                const item = document.createElement("li");
                const button = document.createElement("button");
                button.className = "logs-chat-item";
                button.type = "button";
                button.textContent = fullTitle || "No text prompt";
                button.title = hoverTitle;
                button.setAttribute("aria-pressed", String(entry.id === selectedChatLogId));
                button.addEventListener("click", () => selectChatLog(entry));
                item.append(button);
                logsChatList.append(item);
            }
        }

        function selectChatLog(entry) {
            selectedChatLogId = entry.id;
            logsRequestPayload.textContent = JSON.stringify(entry.request, null, 2);
            logsResponsePayload.replaceChildren();
            if (entry.response === null) {
                logsResponsePayload.textContent = "No endpoint response captured yet.";
            } else if (typeof entry.response === "string") {
                appendJsonString(
                    logsResponsePayload,
                    entry.response,
                    entry.response_spans
                );
            } else {
                appendResponseJson(logsResponsePayload, entry.response);
            }
            renderChatLogs();
        }

        function appendJsonString(container, value, spans = []) {
            const codePoints = Array.from(value);
            const utf16Offsets = [0];
            for (const character of codePoints) {
                utf16Offsets.push(utf16Offsets.at(-1) + character.length);
            }
            const ranges = (Array.isArray(spans) ? spans : [])
                .filter((span) =>
                    Number.isInteger(span.start)
                    && Number.isInteger(span.end)
                    && span.start >= 0
                    && span.start < span.end
                    && span.end <= codePoints.length
                )
                .map((span) => ({
                    start: utf16Offsets[span.start],
                    end: utf16Offsets[span.end],
                    label: span.label,
                }))
                .sort((left, right) => left.start - right.start || left.end - right.end);
            const merged = [];
            for (const range of ranges) {
                const previous = merged.at(-1);
                if (previous && range.start <= previous.end) {
                    previous.end = Math.max(previous.end, range.end);
                    if (range.label && !previous.labels.includes(range.label)) {
                        previous.labels.push(range.label);
                    }
                } else {
                    merged.push({
                        start: range.start,
                        end: range.end,
                        labels: range.label ? [range.label] : [],
                    });
                }
            }

            container.append(document.createTextNode('"'));
            let cursor = 0;
            for (const range of merged) {
                if (cursor < range.start) {
                    container.append(document.createTextNode(
                        JSON.stringify(value.slice(cursor, range.start)).slice(1, -1)
                    ));
                }
                const mark = document.createElement("mark");
                mark.textContent = JSON.stringify(
                    value.slice(range.start, range.end)
                ).slice(1, -1);
                if (range.labels.length) {
                    mark.title = `Detected as: ${range.labels.join(", ")}`;
                }
                container.append(mark);
                cursor = range.end;
            }
            if (cursor < value.length) {
                container.append(document.createTextNode(
                    JSON.stringify(value.slice(cursor)).slice(1, -1)
                ));
            }
            container.append(document.createTextNode('"'));
        }

        function appendResponseJson(container, value, depth = 0, spans = []) {
            if (typeof value === "string") {
                appendJsonString(container, value, spans);
                return;
            }
            if (value === null || typeof value !== "object") {
                container.append(document.createTextNode(JSON.stringify(value)));
                return;
            }

            const entries = Array.isArray(value)
                ? value.map((item, index) => [index, item])
                : Object.entries(value).filter(
                    ([key]) => !key.startsWith("__pii_guardrail_")
                );
            const isArray = Array.isArray(value);
            const opening = isArray ? "[" : "{";
            const closing = isArray ? "]" : "}";
            if (!entries.length) {
                container.append(document.createTextNode(opening + closing));
                return;
            }
            container.append(document.createTextNode(opening + "\n"));
            entries.forEach(([key, item], index) => {
                container.append(document.createTextNode("  ".repeat(depth + 1)));
                if (!isArray) {
                    container.append(document.createTextNode(
                        JSON.stringify(key) + ": "
                    ));
                }
                const childSpans = !isArray && key === "content"
                    ? value.__pii_guardrail_content_spans
                    : !isArray && key === "arguments"
                        ? value.__pii_guardrail_spans
                        : [];
                appendResponseJson(container, item, depth + 1, childSpans);
                container.append(document.createTextNode(
                    index < entries.length - 1 ? ",\n" : "\n"
                ));
            });
            container.append(document.createTextNode("  ".repeat(depth) + closing));
        }

        async function refreshChatLogs() {
            if (
                dashboard.classList.contains("hidden")
                || chatLogsRefreshInProgress
            ) return;

            chatLogsRefreshInProgress = true;
            try {
                const headers = chatLogsVersion
                    ? { "If-None-Match": chatLogsVersion }
                    : {};
                const response = await fetch("/api/ui/logs", {
                    cache: "no-store",
                    headers,
                });
                if (response.status === 304) return;
                const result = await response.json().catch(() => ({}));
                if (!response.ok) throw new Error(result.detail || "Request failed");
                const version = response.headers.get("ETag");
                if (!Array.isArray(result.logs) || !version) {
                    throw new Error("The chat log response was invalid.");
                }
                chatLogsVersion = version;
                chatLogs = result.logs;
                const selected = chatLogs.find((entry) => entry.id === selectedChatLogId);
                if (!selected) {
                    selectedChatLogId = chatLogs[0]?.id ?? null;
                }
                renderChatLogs();
                const selectedEntry = chatLogs.find((entry) => entry.id === selectedChatLogId);
                if (selectedEntry) selectChatLog(selectedEntry);
            } catch (error) {
                if (error.message === "UI authentication required") {
                    showLogin("Your session expired. Enter the key again.");
                } else {
                    logsListStatus.textContent = "Unable to refresh chat logs: " + error.message;
                }
            } finally {
                chatLogsRefreshInProgress = false;
            }
        }

        window.setInterval(() => {
            if (
                !dashboard.classList.contains("hidden")
                && logsTab.getAttribute("aria-selected") === "true"
            ) {
                void refreshChatLogs();
            }
        }, 1000);

        themeToggle.checked = document.documentElement.dataset.theme === "dark";
        themeToggle.addEventListener("change", () => {
            const theme = themeToggle.checked ? "dark" : "light";
            document.documentElement.dataset.theme = theme;
            document.querySelector('meta[name="theme-color"]').content = theme === "dark"
                ? "#151d1a"
                : "#f3f5f2";
            try {
                localStorage.setItem("pii-theme", theme);
            } catch {}
        });

        async function requestJson(url, options = {}) {
            const response = await fetch(url, { cache: "no-store", ...options });
            const data = await response.json().catch(() => ({}));
            if (!response.ok) throw new Error(data.detail || "Request failed");
            return data;
        }

        function normalizeVllmBaseUrl(value) {
            let parsed;
            try {
                parsed = new URL(value.trim());
            } catch {
                throw new Error("Enter a valid vLLM Base URL.");
            }
            if (!['http:', 'https:'].includes(parsed.protocol)
                || parsed.username || parsed.password || parsed.search || parsed.hash) {
                throw new Error("Use an HTTP(S) URL without credentials, query, or fragment.");
            }
            if (!/(?:\/openai)?\/v1\/$/.test(parsed.pathname.replace(/\/+$/, "") + "/")) {
                throw new Error("The URL must end with /v1 or /openai/v1.");
            }
            return parsed.href.replace(/\/+$/, "");
        }

        function showLogin(message = "") {
            dashboard.classList.add("hidden");
            loginView.classList.remove("hidden");
            loginNote.textContent = message;
        }

        function appendSettingField(parent, labelText, control, id) {
            const field = document.createElement("div");
            field.className = "setting-field";
            const label = document.createElement("label");
            label.htmlFor = id;
            label.textContent = labelText;
            control.id = id;
            field.append(label, control);
            parent.append(field);
            return field;
        }

        function createRegexCheckRow(key, entry) {
            const row = document.createElement("article");
            row.className = "pii-row";
            row.dataset.configKey = key;

            const header = document.createElement("div");
            header.className = "pii-row-head";
            const title = document.createElement("div");
            title.className = "pii-title";
            const heading = document.createElement("h3");
            heading.textContent = key.replaceAll("_", " ");
            title.append(heading);

            const actions = document.createElement("div");
            actions.className = "pii-row-actions";
            const enabledLabel = document.createElement("label");
            enabledLabel.className = "enabled-toggle";
            const enabled = document.createElement("input");
            enabled.type = "checkbox";
            enabled.checked = entry.enabled === true;
            enabled.dataset.setting = "enabled";
            enabledLabel.append(enabled, document.createTextNode("Enabled"));

            const deleteButton = document.createElement("button");
            deleteButton.className = "secondary delete-check-button";
            deleteButton.type = "button";
            deleteButton.setAttribute("aria-label", `Delete ${key.replaceAll("_", " ")}`);
            deleteButton.title = `Delete ${key.replaceAll("_", " ")}`;
            const icon = document.createElementNS("http://www.w3.org/2000/svg", "svg");
            icon.setAttribute("viewBox", "0 0 24 24");
            icon.setAttribute("aria-hidden", "true");
            icon.setAttribute("focusable", "false");
            const iconPath = document.createElementNS("http://www.w3.org/2000/svg", "path");
            iconPath.setAttribute(
                "d",
                "M4 7h16M10 11v6m4-6v6M5 7l1 14h12l1-14M9 7V4h6v3"
            );
            icon.append(iconPath);
            deleteButton.append(icon);
            deleteButton.addEventListener("click", async () => {
                if (
                    !window.confirm(
                        `Delete "${key}"?`
                    )
                ) {
                    return;
                }
                if (floatingSaveButton.disabled) {
                    setConfigNote("Wait for the current operation to finish before deleting a check.");
                    return;
                }

                deleteButton.disabled = true;
                floatingSaveButton.disabled = true;
                try {
                    await requestJson("/api/ui/checks", {
                        method: "DELETE",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ name: key }),
                    });
                    delete loadedConfig.checks[key];
                    row.remove();
                    if (!settingsContainer.querySelector(".pii-row")) {
                        const empty = document.createElement("p");
                        empty.className = "empty-settings";
                        empty.textContent = "No regex checks are configured.";
                        settingsContainer.append(empty);
                    }
                    const hasPendingChanges = !floatingSaveButton.hidden;
                    setConfigNote(
                        hasPendingChanges
                            ? "Regex check deleted and saved. Other pending changes still need Save Settings."
                            : "Regex check deleted and saved."
                    );
                } catch (error) {
                    setConfigNote(error.message);
                } finally {
                    deleteButton.disabled = false;
                    floatingSaveButton.disabled = false;
                }
            });
            actions.append(enabledLabel, deleteButton);
            header.append(title, actions);

            const fields = document.createElement("div");
            fields.className = "pii-fields";
            const regex = document.createElement("textarea");
            regex.rows = 3;
            regex.spellcheck = false;
            regex.value = entry.regex == null ? "" : String(entry.regex);
            regex.dataset.setting = "regex";
            appendSettingField(fields, "Regex pattern", regex, "regex-" + (++regexCheckFieldId));

            row.append(header, fields);
            return row;
        }

        function renderSettings(config) {
            settingsContainer.replaceChildren();
            let renderedCount = 0;
            const checks = config.checks && typeof config.checks === "object"
                && !Array.isArray(config.checks)
                ? config.checks
                : {};

            for (const [key, entry] of Object.entries(checks)) {
                if (!entry || typeof entry !== "object" || Array.isArray(entry)) continue;
                renderedCount += 1;
                settingsContainer.append(createRegexCheckRow(key, entry));
            }

            if (!renderedCount) {
                const empty = document.createElement("p");
                empty.className = "empty-settings";
                empty.textContent = "No regex checks are configured.";
                settingsContainer.append(empty);
            }
        }

        function renderGliner2Labels(config) {
            labelSettingsContainer.replaceChildren();
            const labels = config.gliner2_labels && typeof config.gliner2_labels === "object"
                && !Array.isArray(config.gliner2_labels)
                ? config.gliner2_labels
                : {};
            let renderedCount = 0;

            for (const [key, entry] of Object.entries(labels)) {
                if (!entry || typeof entry !== "object" || Array.isArray(entry)) continue;
                renderedCount += 1;
                labelSettingsContainer.append(createGliner2LabelRow(key, entry));
            }

            if (!renderedCount) {
                appendEmptyGliner2Labels();
            }
        }

        const safetyCheckTitles = {
            prompt_safety: "Prompt safety",
            prompt_toxicity: "Prompt toxicity",
            jailbreak_detection: "Jailbreak detection",
            response_safety: "Response safety",
            response_toxicity: "Response toxicity",
            response_refusal: "Response refusal",
        };

        function renderSafetyChecks(config) {
            safetySettingsContainer.replaceChildren();
            const checks = config.safety_checks && typeof config.safety_checks === "object"
                && !Array.isArray(config.safety_checks)
                ? config.safety_checks
                : {};
            for (const [key, title] of Object.entries(safetyCheckTitles)) {
                const entry = checks[key] && typeof checks[key] === "object"
                    && !Array.isArray(checks[key])
                    ? checks[key]
                    : { enabled: true };
                const row = document.createElement("article");
                row.className = "pii-row";
                row.dataset.configKey = key;
                const header = document.createElement("div");
                header.className = "pii-row-head";
                const heading = document.createElement("h3");
                heading.className = "pii-title";
                heading.textContent = title;
                const enabledLabel = document.createElement("label");
                enabledLabel.className = "enabled-toggle";
                const enabled = document.createElement("input");
                enabled.type = "checkbox";
                enabled.checked = entry.enabled === true;
                enabled.dataset.setting = "enabled";
                enabledLabel.append(enabled, document.createTextNode("Enabled"));
                header.append(heading, enabledLabel);
                row.append(header);
                safetySettingsContainer.append(row);
            }
        }

        function appendEmptyGliner2Labels() {
            const empty = document.createElement("p");
            empty.className = "empty-settings";
            empty.textContent = "No GLiNER2 labels are configured.";
            labelSettingsContainer.append(empty);
        }

        function createGliner2LabelRow(key, entry) {
            const row = document.createElement("article");
            row.className = "pii-row";
            row.dataset.configKey = key;

            const header = document.createElement("div");
            header.className = "pii-row-head";
            const title = document.createElement("div");
            title.className = "pii-title";
            const heading = document.createElement("h3");
            heading.textContent = key;
            title.append(heading);

            const actions = document.createElement("div");
            actions.className = "pii-row-actions";
            const enabledLabel = document.createElement("label");
            enabledLabel.className = "enabled-toggle";
            const enabled = document.createElement("input");
            enabled.type = "checkbox";
            enabled.checked = entry.enabled === true;
            enabled.dataset.setting = "enabled";
            enabledLabel.append(enabled, document.createTextNode("Enabled"));

            const deleteButton = document.createElement("button");
            deleteButton.className = "secondary delete-check-button";
            deleteButton.type = "button";
            deleteButton.setAttribute("aria-label", `Delete ${key}`);
            deleteButton.title = `Delete ${key}`;
            const icon = document.createElementNS("http://www.w3.org/2000/svg", "svg");
            icon.setAttribute("viewBox", "0 0 24 24");
            icon.setAttribute("aria-hidden", "true");
            icon.setAttribute("focusable", "false");
            const iconPath = document.createElementNS("http://www.w3.org/2000/svg", "path");
            iconPath.setAttribute(
                "d",
                "M4 7h16M10 11v6m4-6v6M5 7l1 14h12l1-14M9 7V4h6v3"
            );
            icon.append(iconPath);
            deleteButton.append(icon);
            deleteButton.addEventListener("click", async () => {
                if (!window.confirm(`Delete "${key}"?`)) {
                    return;
                }
                if (floatingSaveButton.disabled) {
                    setConfigNote("Wait for the current operation to finish before deleting a label.");
                    return;
                }

                deleteButton.disabled = true;
                floatingSaveButton.disabled = true;
                try {
                    await requestJson("/api/ui/labels", {
                        method: "DELETE",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ name: key }),
                    });
                    delete loadedConfig.gliner2_labels[key];
                    row.remove();
                    if (!labelSettingsContainer.querySelector(".pii-row")) {
                        appendEmptyGliner2Labels();
                    }
                    const hasPendingChanges = !floatingSaveButton.hidden;
                    setConfigNote(
                        hasPendingChanges
                            ? "GLiNER2 label deleted and saved. Other pending changes still need Save Settings."
                            : "GLiNER2 label deleted and saved."
                    );
                } catch (error) {
                    setConfigNote(error.message);
                } finally {
                    deleteButton.disabled = false;
                    floatingSaveButton.disabled = false;
                }
            });
            actions.append(enabledLabel, deleteButton);
            header.append(title, actions);
            row.append(header);
            return row;
        }

        function renderStats(stats) {
            document.querySelector("#total-stat").textContent = stats.redactions.toLocaleString();
            document.querySelector("#inbound-stat").textContent = stats.inbound.toLocaleString();
            document.querySelector("#outbound-stat").textContent = stats.outbound.toLocaleString();
            const reasonList = document.querySelector("#reason-list");
            reasonList.replaceChildren();
            const entries = Object.entries(stats.reasons).sort((a, b) => b[1] - a[1]);
            if (!entries.length) {
                    const item = document.createElement("li");
                    item.textContent = "No PII/PHI detections recorded";
                reasonList.append(item);
            }
            for (const [reason, count] of entries) {
                const item = document.createElement("li");
                const name = document.createElement("span");
                const value = document.createElement("span");
                name.textContent = reason.replaceAll("_", " ");
                value.className = "reason-count";
                value.textContent = count.toLocaleString();
                item.append(name, value);
                reasonList.append(item);
            }
            const latest = document.querySelector("#latest-stat");
            if (stats.latest) {
                latest.dateTime = stats.latest;
                latest.textContent = new Date(stats.latest).toLocaleString();
            } else {
                latest.removeAttribute("datetime");
                latest.textContent = "No activity recorded";
            }
        }

        async function refreshStats() {
            renderStats(await requestJson("/api/ui/stats"));
        }

        let automaticStatsRefreshInProgress = false;
        async function automaticallyRefreshStats() {
            if (
                dashboard.classList.contains("hidden")
                || automaticStatsRefreshInProgress
            ) return;

            automaticStatsRefreshInProgress = true;
            try {
                await refreshStats();
            } catch (error) {
                if (error.message === "UI authentication required") {
                    showLogin("Your session expired. Enter the key again.");
                } else if (error.message === "UI_ACCESS_KEY is not configured") {
                    showLogin("Set UI_ACCESS_KEY in the process environment to enable console access.");
                } else {
                    setConfigNote("Unable to refresh counters: " + error.message);
                }
            } finally {
                automaticStatsRefreshInProgress = false;
            }
        }

        window.setInterval(automaticallyRefreshStats, 60_000);

        async function showDashboard() {
            try {
                const [config, stats] = await Promise.all([
                    requestJson("/api/ui/config"),
                    requestJson("/api/ui/stats")
                ]);
                if (!dashboardInitialized) {
                    await requestJson("/api/ui/logs/clear", { method: "POST" });
                    dashboardInitialized = true;
                }
                loadedConfig = config;
                renderSettings(loadedConfig);
                renderGliner2Labels(loadedConfig);
                renderSafetyChecks(loadedConfig);
                document.querySelector("#vllm-base-url").value = config.VLLM_BASE_URL || "";
                document.querySelector("#vllm-api-key").value = config.VLLM_API_KEY || "";
                document.querySelector("#proxy-api-key-preview").textContent = config.PROXY_API_KEY_PREVIEW || "Not configured";
                const proxyKeyMissing = config.PROXY_API_KEY_PREVIEW === "Not configured";
                document.querySelector("#proxy-api-key-warning").hidden = !proxyKeyMissing;
                if (proxyKeyMissing) {
                    activateSettingsTab(document.querySelector("#application-settings-tab"));
                }
                renderStats(stats);
                loginView.classList.add("hidden");
                dashboard.classList.remove("hidden");
            } catch (error) {
                if (error.message === "UI authentication required") showLogin("Your session expired. Enter the key again.");
                else if (error.message === "UI_ACCESS_KEY is not configured") showLogin("Set UI_ACCESS_KEY in the process environment to enable console access.");
                else setConfigNote(error.message);
            }
        }

        document.querySelector("#login-form").addEventListener("submit", async (event) => {
            event.preventDefault();
            loginNote.textContent = "";
            const key = document.querySelector("#access-key").value;
            try {
                await requestJson("/ui/login", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ key })
                });
                document.querySelector("#access-key").value = "";
                await showDashboard();
            } catch (error) {
                loginNote.textContent = error.message;
            }
        });

        async function saveSettings() {
            if (floatingSaveButton.hidden || floatingSaveButton.disabled) return;
            const saveRevision = settingsRevision;
            floatingSaveButton.disabled = true;
            setConfigNote("");
            try {
                const config = structuredClone(loadedConfig);
                if (!config.checks || typeof config.checks !== "object" || Array.isArray(config.checks)) {
                    throw new Error("Configuration is missing a checks object.");
                }
                if (!config.gliner2_labels || typeof config.gliner2_labels !== "object"
                    || Array.isArray(config.gliner2_labels)) {
                    config.gliner2_labels = {};
                }
                if (!config.safety_checks || typeof config.safety_checks !== "object"
                    || Array.isArray(config.safety_checks)) {
                    config.safety_checks = {};
                }
                const baseUrlValue = normalizeVllmBaseUrl(document.querySelector("#vllm-base-url").value);
                config.VLLM_BASE_URL = baseUrlValue;
                config.VLLM_API_KEY = loadedConfig.VLLM_API_KEY || "";
                for (const row of settingsContainer.querySelectorAll(".pii-row")) {
                    const entry = config.checks[row.dataset.configKey];
                    if (!entry || typeof entry !== "object" || Array.isArray(entry)) continue;
                    entry.enabled = row.querySelector('[data-setting="enabled"]').checked;
                    const regexValue = row.querySelector('[data-setting="regex"]').value;
                    entry.regex = regexValue === "" ? null : regexValue;
                }
                for (const row of labelSettingsContainer.querySelectorAll(".pii-row")) {
                    const entry = config.gliner2_labels[row.dataset.configKey];
                    if (!entry || typeof entry !== "object" || Array.isArray(entry)) continue;
                    entry.enabled = row.querySelector('[data-setting="enabled"]').checked;
                }
                for (const row of safetySettingsContainer.querySelectorAll(".pii-row")) {
                    const key = row.dataset.configKey;
                    config.safety_checks[key] = {
                        enabled: row.querySelector('[data-setting="enabled"]').checked,
                    };
                }
                await requestJson("/api/ui/config", {
                    method: "PUT",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify(config)
                });
                if (settingsRevision === saveRevision) {
                    floatingSaveButton.hidden = true;
                    setConfigNote("Settings saved.");
                } else {
                    setConfigNote("Saved. Newer changes remain unsaved.");
                }
            } catch (error) {
                setConfigNote(error instanceof SyntaxError ? "Invalid JSON: " + error.message : error.message);
            } finally {
                floatingSaveButton.disabled = false;
            }
        }

        function getCurrentTokenizationSettings() {
            const config = structuredClone(loadedConfig);
            if (!config.checks || typeof config.checks !== "object" || Array.isArray(config.checks)) {
                config.checks = {};
            }
            if (!config.gliner2_labels || typeof config.gliner2_labels !== "object"
                || Array.isArray(config.gliner2_labels)) {
                config.gliner2_labels = {};
            }
            if (!config.safety_checks || typeof config.safety_checks !== "object"
                || Array.isArray(config.safety_checks)) {
                config.safety_checks = {};
            }
            for (const row of settingsContainer.querySelectorAll(".pii-row")) {
                const entry = config.checks[row.dataset.configKey];
                if (!entry || typeof entry !== "object" || Array.isArray(entry)) continue;
                entry.enabled = row.querySelector('[data-setting="enabled"]').checked;
                const regexValue = row.querySelector('[data-setting="regex"]').value;
                entry.regex = regexValue === "" ? null : regexValue;
            }
            for (const row of labelSettingsContainer.querySelectorAll(".pii-row")) {
                const entry = config.gliner2_labels[row.dataset.configKey];
                if (!entry || typeof entry !== "object" || Array.isArray(entry)) continue;
                entry.enabled = row.querySelector('[data-setting="enabled"]').checked;
            }
            for (const row of safetySettingsContainer.querySelectorAll(".pii-row")) {
                config.safety_checks[row.dataset.configKey] = {
                    enabled: row.querySelector('[data-setting="enabled"]').checked,
                };
            }
            return config;
        }

        let tokenizationTestRevision = 0;
        tokenizationTestInput.addEventListener("input", () => {
            tokenizationTestRevision += 1;
            tokenizationTestButton.hidden = false;
            tokenizationTestOutput.textContent = "";
            tokenizationTestSafetyOutput.textContent = "";
            tokenizationTestStatus.textContent = "";
            tokenizationTestStatus.dataset.state = "";
        });
        tokenizationTestButton.addEventListener("click", async () => {
            const text = tokenizationTestInput.value;
            const revision = ++tokenizationTestRevision;
            tokenizationTestButton.hidden = true;
            tokenizationTestOutput.textContent = "";
            tokenizationTestSafetyOutput.textContent = "";
            tokenizationTestStatus.textContent = "";
            tokenizationTestStatus.dataset.state = "";
            if (!text) return;

            try {
                const startedAt = performance.now();
                tokenizationTestStatus.textContent = "Running PII and safety checks...";
                const config = getCurrentTokenizationSettings();
                const result = await requestJson("/api/ui/tokenize-test", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({
                        text,
                        checks: config.checks,
                        gliner2_labels: config.gliner2_labels,
                        safety_checks: config.safety_checks,
                    }),
                });
                if (revision !== tokenizationTestRevision) return;
                tokenizationTestOutput.textContent = result.tokenized;
                const safetyResults = result.safety || {};
                const hasEnabledSafetyChecks = Object.values(config.safety_checks)
                    .some((check) => check.enabled);
                tokenizationTestSafetyOutput.textContent = Object.keys(safetyResults).length
                    ? JSON.stringify(safetyResults, null, 2)
                    : hasEnabledSafetyChecks
                        ? "No classifications returned."
                        : "No enabled safety checks.";
                const elapsedSeconds = (performance.now() - startedAt) / 1000;
                tokenizationTestStatus.textContent =
                    `Preview complete. Test took ${elapsedSeconds.toFixed(2)} seconds.`;
            } catch (error) {
                if (revision !== tokenizationTestRevision) return;
                tokenizationTestStatus.dataset.state = "error";
                tokenizationTestStatus.textContent = error.message;
            }
        });

        document.querySelector("#add-regex-check-button").addEventListener("click", () => {
            regexCheckForm.reset();
            regexCheckDialogNote.textContent = "";
            regexCheckDialogNote.removeAttribute("data-error");
            regexCheckDialog.showModal();
            regexCheckNameInput.focus();
        });
        document.querySelector("#cancel-regex-check").addEventListener("click", () => {
            regexCheckDialog.close();
        });
        regexCheckForm.addEventListener("input", () => {
            regexCheckDialogNote.textContent = "";
            regexCheckDialogNote.removeAttribute("data-error");
        });
        regexCheckForm.addEventListener("submit", async (event) => {
            event.preventDefault();
            if (floatingSaveButton.disabled) {
                regexCheckDialogNote.textContent = "Wait for the current operation to finish before adding a check.";
                regexCheckDialogNote.dataset.error = "true";
                return;
            }
            const name = regexCheckNameInput.value.trim();
            const pattern = regexCheckPatternInput.value;
            if (!name) {
                regexCheckDialogNote.textContent = "Enter a check name.";
                regexCheckDialogNote.dataset.error = "true";
                regexCheckNameInput.focus();
                return;
            }
            if (!pattern.trim()) {
                regexCheckDialogNote.textContent = "Enter a regex pattern.";
                regexCheckDialogNote.dataset.error = "true";
                regexCheckPatternInput.focus();
                return;
            }
            if (!loadedConfig.checks || typeof loadedConfig.checks !== "object"
                || Array.isArray(loadedConfig.checks)) {
                loadedConfig.checks = {};
            }
            if (Object.hasOwn(loadedConfig.checks, name)) {
                regexCheckDialogNote.textContent = "A check with that name already exists.";
                regexCheckDialogNote.dataset.error = "true";
                regexCheckNameInput.focus();
                return;
            }

            const entry = {
                enabled: regexCheckEnabledInput.checked,
                regex: pattern,
            };
            const submitButton = regexCheckForm.querySelector('button[type="submit"]');
            submitButton.disabled = true;
            try {
                await requestJson("/api/ui/checks", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ name, ...entry }),
                });
                Object.defineProperty(loadedConfig.checks, name, {
                    value: entry,
                    enumerable: true,
                    configurable: true,
                    writable: true,
                });
                settingsContainer.querySelector(".empty-settings")?.remove();
                settingsContainer.append(createRegexCheckRow(name, entry));
                const hasPendingChanges = !floatingSaveButton.hidden;
                setConfigNote(
                    hasPendingChanges
                        ? "Regex check saved. Other pending changes still need Save Settings."
                        : "Regex check added and saved."
                );
                regexCheckDialog.close();
            } catch (error) {
                regexCheckDialogNote.textContent = error.message;
                regexCheckDialogNote.dataset.error = "true";
            } finally {
                submitButton.disabled = false;
            }
        });

        document.querySelector("#add-gliner2-label-button").addEventListener("click", () => {
            gliner2LabelForm.reset();
            gliner2LabelDialogNote.textContent = "";
            gliner2LabelDialogNote.removeAttribute("data-error");
            gliner2LabelDialog.showModal();
            gliner2LabelNameInput.focus();
        });
        document.querySelector("#cancel-gliner2-label").addEventListener("click", () => {
            gliner2LabelDialog.close();
        });
        gliner2LabelForm.addEventListener("input", () => {
            gliner2LabelDialogNote.textContent = "";
            gliner2LabelDialogNote.removeAttribute("data-error");
        });
        gliner2LabelForm.addEventListener("submit", async (event) => {
            event.preventDefault();
            if (floatingSaveButton.disabled) {
                gliner2LabelDialogNote.textContent = "Wait for the current operation to finish before adding a label.";
                gliner2LabelDialogNote.dataset.error = "true";
                return;
            }
            const name = gliner2LabelNameInput.value.trim();
            if (!name) {
                gliner2LabelDialogNote.textContent = "Enter a label.";
                gliner2LabelDialogNote.dataset.error = "true";
                gliner2LabelNameInput.focus();
                return;
            }
            if (!loadedConfig.gliner2_labels || typeof loadedConfig.gliner2_labels !== "object"
                || Array.isArray(loadedConfig.gliner2_labels)) {
                loadedConfig.gliner2_labels = {};
            }
            if (Object.hasOwn(loadedConfig.gliner2_labels, name)) {
                gliner2LabelDialogNote.textContent = "A label with that name already exists.";
                gliner2LabelDialogNote.dataset.error = "true";
                gliner2LabelNameInput.focus();
                return;
            }

            const entry = { enabled: gliner2LabelEnabledInput.checked };
            const submitButton = gliner2LabelForm.querySelector('button[type="submit"]');
            submitButton.disabled = true;
            try {
                await requestJson("/api/ui/labels", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ name, ...entry }),
                });
                Object.defineProperty(loadedConfig.gliner2_labels, name, {
                    value: entry,
                    enumerable: true,
                    configurable: true,
                    writable: true,
                });
                labelSettingsContainer.querySelector(".empty-settings")?.remove();
                labelSettingsContainer.append(createGliner2LabelRow(name, entry));
                const hasPendingChanges = !floatingSaveButton.hidden;
                setConfigNote(
                    hasPendingChanges
                        ? "GLiNER2 label saved. Other pending changes still need Save Settings."
                        : "GLiNER2 label added and saved."
                );
                gliner2LabelDialog.close();
            } catch (error) {
                gliner2LabelDialogNote.textContent = error.message;
                gliner2LabelDialogNote.dataset.error = "true";
            } finally {
                submitButton.disabled = false;
            }
        });

        floatingSaveButton.addEventListener("click", saveSettings);
        document.addEventListener("keydown", (event) => {
            if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "s") {
                event.preventDefault();
                void saveSettings();
            }
        });

        document.querySelector("#save-vllm-api-key-button").addEventListener("click", async (event) => {
            const button = event.currentTarget;
            const apiKeyInput = document.querySelector("#vllm-api-key");
            const apiKeyStatus = document.querySelector("#vllm-api-key-status");
            const checkModelsButton = document.querySelector("#check-models-button");
            if (floatingSaveButton.disabled) {
                apiKeyStatus.textContent = "Wait for the current operation to finish before saving the vLLM API key.";
                apiKeyStatus.dataset.state = "error";
                return;
            }
            const apiKey = apiKeyInput.value.trim();
            button.disabled = true;
            apiKeyInput.disabled = true;
            checkModelsButton.disabled = true;
            floatingSaveButton.disabled = true;
            apiKeyStatus.textContent = "";
            apiKeyStatus.dataset.state = "";
            try {
                await requestJson("/api/ui/vllm-api-key", {
                    method: "PUT",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ VLLM_API_KEY: apiKey })
                });
                loadedConfig.VLLM_API_KEY = apiKey;
                apiKeyInput.value = apiKey;
                apiKeyStatus.textContent = "vLLM API key saved.";
                apiKeyStatus.dataset.state = "success";
            } catch (error) {
                apiKeyStatus.textContent = error.message;
                apiKeyStatus.dataset.state = "error";
            } finally {
                button.disabled = false;
                apiKeyInput.disabled = false;
                checkModelsButton.disabled = false;
                floatingSaveButton.disabled = false;
            }
        });

        document.querySelector("#check-models-button").addEventListener("click", async (event) => {
            const button = event.currentTarget;
            const baseUrlInput = document.querySelector("#vllm-base-url");
            const apiKeyInput = document.querySelector("#vllm-api-key");
            const apiKey = apiKeyInput.value.trim();
            modelsCheckStatus.dataset.state = "";
            modelsCheckMessage.textContent = "";
            modelsCheckDots.hidden = true;
            button.disabled = true;
            baseUrlInput.disabled = true;
            apiKeyInput.disabled = true;
            document.querySelector("#save-vllm-api-key-button").disabled = true;
            floatingSaveButton.disabled = true;
            try {
                const baseUrl = normalizeVllmBaseUrl(baseUrlInput.value);
                modelsCheckStatus.dataset.state = "checking";
                modelsCheckMessage.textContent = "Checking models. The endpoint worker may take a few minutes to initialize";
                modelsCheckDots.hidden = false;
                const result = await requestJson("/api/ui/check-models", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ VLLM_BASE_URL: baseUrl, VLLM_API_KEY: apiKey })
                });
                document.querySelector("#vllm-base-url").value = result.VLLM_BASE_URL;
                document.querySelector("#vllm-api-key").value = apiKey;
                loadedConfig.VLLM_BASE_URL = result.VLLM_BASE_URL;
                loadedConfig.VLLM_API_KEY = apiKey;
                modelsCheckStatus.dataset.state = "success";
                modelsCheckMessage.textContent = `Models found: ${result.models.join(", ")}. Connection settings saved.`;
            } catch (error) {
                modelsCheckStatus.dataset.state = "error";
                modelsCheckMessage.textContent = error.message;
            } finally {
                modelsCheckDots.hidden = true;
                button.disabled = false;
                baseUrlInput.disabled = false;
                apiKeyInput.disabled = false;
                document.querySelector("#save-vllm-api-key-button").disabled = false;
                floatingSaveButton.disabled = false;
            }
        });

        document.querySelector("#generate-proxy-key").addEventListener("click", () => {
            try {
                const bytes = crypto.getRandomValues(new Uint8Array(32));
                pendingProxyApiKey = Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
                generatedProxyKey.value = pendingProxyApiKey;
                proxyKeyDialogNote.textContent = "";
                proxyKeyDialogNote.removeAttribute("data-error");
                proxyKeyDialog.showModal();
            } catch {
                setConfigNote("Secure key generation is unavailable in this browser.");
            }
        });

        document.querySelector("#copy-proxy-key").addEventListener("click", async () => {
            try {
                if (navigator.clipboard && window.isSecureContext) {
                    await navigator.clipboard.writeText(pendingProxyApiKey);
                } else {
                    generatedProxyKey.focus();
                    generatedProxyKey.select();
                    if (!document.execCommand("copy")) throw new Error("Copy failed");
                }
                proxyKeyDialogNote.textContent = "Key copied to clipboard.";
                proxyKeyDialogNote.removeAttribute("data-error");
            } catch {
                proxyKeyDialogNote.textContent = "Copy failed. Select and copy the key manually.";
                proxyKeyDialogNote.dataset.error = "true";
            }
        });

        document.querySelector("#cancel-proxy-key").addEventListener("click", () => proxyKeyDialog.close());
        proxyKeyDialog.addEventListener("close", () => {
            pendingProxyApiKey = "";
            generatedProxyKey.value = "";
            proxyKeyDialogNote.textContent = "";
            proxyKeyDialogNote.removeAttribute("data-error");
        });

        document.querySelector("#save-proxy-key").addEventListener("click", async (event) => {
            const saveButton = event.currentTarget;
            saveButton.disabled = true;
            proxyKeyDialogNote.textContent = "";
            proxyKeyDialogNote.removeAttribute("data-error");
            try {
                const result = await requestJson("/api/ui/proxy-key", {
                    method: "PUT",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ PROXY_API_KEY: pendingProxyApiKey })
                });
                document.querySelector("#proxy-api-key-preview").textContent = result.PROXY_API_KEY_PREVIEW;
                loadedConfig.PROXY_API_KEY_PREVIEW = result.PROXY_API_KEY_PREVIEW;
                document.querySelector("#proxy-api-key-warning").hidden = true;
                setConfigNote("New Proxy API Key saved. Update clients to use it.");
                proxyKeyDialog.close();
            } catch (error) {
                proxyKeyDialogNote.textContent = error.message;
                proxyKeyDialogNote.dataset.error = "true";
            } finally {
                saveButton.disabled = false;
            }
        });

        document.querySelector("#refresh-button").addEventListener("click", showDashboard);
        resetCountersButton.addEventListener("click", async () => {
            if (!window.confirm("This will reset all counters. Are you sure?")) return;

            resetCountersButton.disabled = true;
            resetCountersStatus.textContent = "";
            resetCountersStatus.dataset.state = "";
            try {
                await requestJson("/api/ui/stats/reset", { method: "POST" });
                await refreshStats();
            } catch (error) {
                resetCountersStatus.dataset.state = "error";
                resetCountersStatus.textContent = error.message;
            } finally {
                resetCountersButton.disabled = false;
            }
        });
        document.querySelector("#logout-button").addEventListener("click", async () => {
            await requestJson("/ui/logout", { method: "POST" });
            showLogin();
        });

        showDashboard();
    </script>
</body>
</html>"""


@app.get("/")
async def root():
    return HTMLResponse(UI_PAGE, headers={"Cache-Control": "no-store"})


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return FileResponse(
        Path(__file__).parent / "assets" / "favicon.ico",
        media_type="image/gif",
    )


@app.post("/ui/login")
async def ui_login(request: Request):
    if not UI_ACCESS_KEY:
        raise HTTPException(status_code=503, detail="UI_ACCESS_KEY is not configured")
    try:
        body = await read_request_body_limited(request, 4096)
        payload = json.loads(body)
        supplied_key = payload.get("key", "") if isinstance(payload, dict) else ""
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise HTTPException(status_code=400, detail="Expected a JSON request")
    if not isinstance(supplied_key, str) or not secrets.compare_digest(
        supplied_key, UI_ACCESS_KEY
    ):
        raise HTTPException(status_code=401, detail="Invalid access key")

    expires_at = int(time.time()) + UI_SESSION_SECONDS
    response = JSONResponse({"ok": True})
    response.set_cookie(
        "pii_ui_session",
        make_ui_session(expires_at),
        max_age=UI_SESSION_SECONDS,
        httponly=True,
        samesite="strict",
        path="/",
    )
    return response


@app.post("/ui/logout")
async def ui_logout():
    response = JSONResponse({"ok": True})
    response.delete_cookie("pii_ui_session", httponly=True, samesite="strict", path="/")
    return response


@app.get("/api/ui/config")
async def get_ui_config(request: Request):
    check_ui_auth(request)
    config = read_ui_config()
    config["PROXY_API_KEY_PREVIEW"] = proxy_api_key_preview(
        config.pop("PROXY_API_KEY", "")
    )
    return JSONResponse(config, headers={"Cache-Control": "no-store"})


@app.post("/api/ui/checks")
async def add_ui_regex_check(request: Request):
    global ACTIVE_REDACTION_CHECKS

    check_ui_auth(request)
    body = await read_request_body_limited(request, 16 * 1024)
    try:
        payload = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise HTTPException(status_code=400, detail="Regex check must be valid JSON")
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Regex check must be a JSON object")

    name = payload.get("name")
    if not isinstance(name, str) or not name.strip():
        raise HTTPException(status_code=400, detail="Check name must be non-empty")
    name = name.strip()

    regex_value = payload.get("regex")
    if not isinstance(regex_value, str) or not regex_value.strip():
        raise HTTPException(status_code=400, detail="Regex pattern must be non-empty")
    try:
        re.compile(regex_value)
    except re.error as exc:
        raise HTTPException(
            status_code=400, detail=f"Invalid regex for PII check '{name}'"
        ) from exc

    enabled = payload.get("enabled")
    if not isinstance(enabled, bool):
        raise HTTPException(status_code=400, detail="Enabled must be a boolean")

    config = read_ui_config()
    checks = config.get("checks")
    if checks is None:
        checks = {}
    elif not isinstance(checks, dict):
        raise HTTPException(status_code=500, detail="Saved regex checks are invalid")
    if name in checks:
        raise HTTPException(
            status_code=409, detail="A regex check with that name already exists"
        )

    checks[name] = {"enabled": enabled, "regex": regex_value}
    config["checks"] = checks
    try:
        redaction_checks = compile_redaction_checks(config)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        save_ui_config(config)
    except (OSError, RuntimeError) as exc:
        logging.exception("Unable to save regex check")
        raise HTTPException(
            status_code=500, detail="Unable to save regex check"
        ) from exc

    ACTIVE_REDACTION_CHECKS = redaction_checks
    return JSONResponse({"ok": True}, headers={"Cache-Control": "no-store"})


@app.delete("/api/ui/checks")
async def delete_ui_regex_check(request: Request):
    global ACTIVE_REDACTION_CHECKS

    check_ui_auth(request)
    body = await read_request_body_limited(request, 16 * 1024)
    try:
        payload = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise HTTPException(status_code=400, detail="Check deletion must be valid JSON")
    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=400, detail="Check deletion must be a JSON object"
        )

    name = payload.get("name")
    if not isinstance(name, str) or not name.strip():
        raise HTTPException(status_code=400, detail="Check name must be non-empty")
    name = name.strip()

    config = read_ui_config()
    checks = config.get("checks")
    if checks is None:
        checks = {}
    elif not isinstance(checks, dict):
        raise HTTPException(status_code=500, detail="Saved regex checks are invalid")
    if name not in checks:
        raise HTTPException(status_code=404, detail="Regex check was not found")

    del checks[name]
    config["checks"] = checks
    try:
        redaction_checks = compile_redaction_checks(config)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        save_ui_config(config)
    except (OSError, RuntimeError) as exc:
        logging.exception("Unable to delete regex check")
        raise HTTPException(
            status_code=500, detail="Unable to delete regex check"
        ) from exc

    ACTIVE_REDACTION_CHECKS = redaction_checks
    return JSONResponse({"ok": True}, headers={"Cache-Control": "no-store"})


@app.post("/api/ui/labels")
async def add_ui_gliner2_label(request: Request):
    global ACTIVE_GLINER2_LABELS

    check_ui_auth(request)
    body = await read_request_body_limited(request, 16 * 1024)
    try:
        payload = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise HTTPException(status_code=400, detail="GLiNER2 label must be valid JSON")
    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=400, detail="GLiNER2 label must be a JSON object"
        )

    name = payload.get("name")
    if not isinstance(name, str) or not name.strip():
        raise HTTPException(status_code=400, detail="Label name must be non-empty")
    name = name.strip()

    enabled = payload.get("enabled")
    if not isinstance(enabled, bool):
        raise HTTPException(status_code=400, detail="Enabled must be a boolean")

    config = read_ui_config()
    labels = config.get("gliner2_labels")
    if labels is None:
        labels = {}
    elif not isinstance(labels, dict):
        raise HTTPException(status_code=500, detail="Saved GLiNER2 labels are invalid")
    if name in labels:
        raise HTTPException(
            status_code=409, detail="A GLiNER2 label with that name already exists"
        )

    labels[name] = {"enabled": enabled}
    config["gliner2_labels"] = labels
    try:
        active_labels = compile_gliner2_labels(config)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        save_ui_config(config)
    except (OSError, RuntimeError) as exc:
        logging.exception("Unable to save GLiNER2 label")
        raise HTTPException(
            status_code=500, detail="Unable to save GLiNER2 label"
        ) from exc

    ACTIVE_GLINER2_LABELS = active_labels
    return JSONResponse({"ok": True}, headers={"Cache-Control": "no-store"})


@app.delete("/api/ui/labels")
async def delete_ui_gliner2_label(request: Request):
    global ACTIVE_GLINER2_LABELS

    check_ui_auth(request)
    body = await read_request_body_limited(request, 16 * 1024)
    try:
        payload = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise HTTPException(
            status_code=400, detail="GLiNER2 label deletion must be valid JSON"
        )
    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=400, detail="GLiNER2 label deletion must be a JSON object"
        )

    name = payload.get("name")
    if not isinstance(name, str) or not name.strip():
        raise HTTPException(status_code=400, detail="Label name must be non-empty")
    name = name.strip()

    config = read_ui_config()
    labels = config.get("gliner2_labels")
    if labels is None:
        labels = {}
    elif not isinstance(labels, dict):
        raise HTTPException(status_code=500, detail="Saved GLiNER2 labels are invalid")
    if name not in labels:
        raise HTTPException(status_code=404, detail="GLiNER2 label was not found")

    del labels[name]
    config["gliner2_labels"] = labels
    try:
        active_labels = compile_gliner2_labels(config)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        save_ui_config(config)
    except (OSError, RuntimeError) as exc:
        logging.exception("Unable to delete GLiNER2 label")
        raise HTTPException(
            status_code=500, detail="Unable to delete GLiNER2 label"
        ) from exc

    ACTIVE_GLINER2_LABELS = active_labels
    return JSONResponse({"ok": True}, headers={"Cache-Control": "no-store"})


@app.post("/api/ui/check-models")
async def check_vllm_models(request: Request):
    global VLLM_BASE_URL, VLLM_API_KEY

    check_ui_auth(request)
    body = await read_request_body_limited(request, 16 * 1024)
    try:
        payload = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise HTTPException(
            status_code=400, detail="Model check request must be valid JSON"
        )
    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=400, detail="Model check request must be a JSON object"
        )

    base_url = validate_vllm_base_url(payload.get("VLLM_BASE_URL"))
    api_key = payload.get("VLLM_API_KEY")
    if not isinstance(api_key, str):
        raise HTTPException(
            status_code=400, detail="VLLM_API_KEY must be a string"
        )
    api_key = api_key.strip()

    timeout = httpx.Timeout(UPSTREAM_TIMEOUT, connect=15.0)
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(
                f"{base_url}/models",
                headers=headers,
            )
    except httpx.TimeoutException as exc:
        raise HTTPException(
            status_code=504,
            detail="Model check timed out. The endpoint worker may still be initializing; try again.",
        ) from exc
    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=502, detail=f"Could not reach models endpoint: {exc}"
        ) from exc

    if response.status_code != 200:
        reason = response.reason_phrase or "Upstream error"
        raise HTTPException(
            status_code=response.status_code,
            detail=f"Models endpoint returned HTTP {response.status_code} {reason}",
        )
    try:
        model_payload = response.json()
    except ValueError as exc:
        raise HTTPException(
            status_code=502, detail="Models endpoint returned invalid JSON"
        ) from exc
    model_data = model_payload.get("data") if isinstance(model_payload, dict) else None
    model_ids = (
        [
            model["id"]
            for model in model_data
            if isinstance(model, dict)
            and isinstance(model.get("id"), str)
            and model["id"].strip()
        ]
        if isinstance(model_data, list)
        else []
    )
    if not model_ids:
        raise HTTPException(
            status_code=502, detail="Models endpoint returned no model entries"
        )

    config = read_ui_config()
    config["VLLM_BASE_URL"] = base_url
    config["VLLM_API_KEY"] = api_key
    save_ui_config(config)
    VLLM_BASE_URL = base_url
    VLLM_API_KEY = api_key
    return JSONResponse(
        {"ok": True, "VLLM_BASE_URL": base_url, "models": model_ids},
        headers={"Cache-Control": "no-store"},
    )


@app.put("/api/ui/config")
async def put_ui_config(request: Request):
    global VLLM_BASE_URL, VLLM_API_KEY, ACTIVE_REDACTION_CHECKS
    global ACTIVE_GLINER2_LABELS, ACTIVE_SAFETY_CHECKS

    check_ui_auth(request)
    body = await read_request_body_limited(request, 256 * 1024)
    try:
        config = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise HTTPException(status_code=400, detail="Configuration must be valid JSON")
    if not isinstance(config, dict):
        raise HTTPException(
            status_code=400, detail="Configuration must be a JSON object"
        )
    if not isinstance(config.get("checks"), dict):
        raise HTTPException(
            status_code=400, detail="Configuration must include a checks object"
        )

    base_url = config.get("VLLM_BASE_URL")
    api_key = config.get("VLLM_API_KEY")
    base_url = validate_vllm_base_url(base_url)
    if not isinstance(api_key, str):
        raise HTTPException(
            status_code=400, detail="VLLM_API_KEY must be a string"
        )

    api_key = api_key.strip()
    config.pop("PROXY_API_KEY", None)
    config.pop("PROXY_API_KEY_PREVIEW", None)
    config["VLLM_BASE_URL"] = base_url
    config["VLLM_API_KEY"] = api_key
    config["PROXY_API_KEY"] = PROXY_API_KEY
    try:
        redaction_checks = compile_redaction_checks(config)
        gliner2_labels = compile_gliner2_labels(config)
        safety_checks = compile_safety_checks(config)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    save_ui_config(config)
    VLLM_BASE_URL = base_url
    VLLM_API_KEY = api_key
    ACTIVE_REDACTION_CHECKS = redaction_checks
    ACTIVE_GLINER2_LABELS = gliner2_labels
    ACTIVE_SAFETY_CHECKS = safety_checks
    return JSONResponse({"ok": True}, headers={"Cache-Control": "no-store"})


@app.post("/api/ui/tokenize-test")
async def tokenize_test(request: Request):
    check_ui_auth(request)
    body = await read_request_body_limited(request, 256 * 1024)
    try:
        payload = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise HTTPException(
            status_code=400, detail="Tokenization test must be valid JSON"
        )
    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=400, detail="Tokenization test must be a JSON object"
        )

    text = payload.get("text")
    if not isinstance(text, str):
        raise HTTPException(status_code=400, detail="Sample text must be a string")
    if len(text) > 20_000:
        raise HTTPException(status_code=413, detail="Sample text is too large")

    config = {
        "checks": payload.get("checks", {}),
        "gliner2_labels": payload.get("gliner2_labels", {}),
    }
    try:
        redaction_checks = compile_redaction_checks(config)
        gliner2_labels = compile_gliner2_labels(config)
        safety_checks = (
            compile_safety_checks({"safety_checks": payload["safety_checks"]})
            if "safety_checks" in payload
            else {}
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    tokenized, _counts = tokenize_text(
        text,
        TokenVault(),
        redaction_checks=redaction_checks,
        gliner2_labels=gliner2_labels,
    )
    safety_results = moderate_safety_text(
        text, safety_checks, PROMPT_SAFETY_TASKS, "prompt"
    )
    safety_results.update(
        moderate_safety_text(text, safety_checks, RESPONSE_SAFETY_TASKS, "response")
    )
    return JSONResponse(
        {"tokenized": tokenized, "safety": safety_results},
        headers={"Cache-Control": "no-store"},
    )


@app.put("/api/ui/proxy-key")
async def put_ui_proxy_key(request: Request):
    global PROXY_API_KEY

    check_ui_auth(request)
    body = await read_request_body_limited(request, 1024)
    try:
        payload = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise HTTPException(status_code=400, detail="Proxy key must be valid JSON")
    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=400, detail="Proxy key request must be a JSON object"
        )
    proxy_api_key = payload.get("PROXY_API_KEY")
    if (
        not isinstance(proxy_api_key, str)
        or re.fullmatch(r"[0-9a-f]{64}", proxy_api_key) is None
    ):
        raise HTTPException(
            status_code=400,
            detail="PROXY_API_KEY must be 64 lowercase hexadecimal characters",
        )

    config = read_ui_config()
    config["PROXY_API_KEY"] = proxy_api_key
    save_ui_config(config)
    PROXY_API_KEY = proxy_api_key
    return JSONResponse(
        {"ok": True, "PROXY_API_KEY_PREVIEW": proxy_api_key_preview(proxy_api_key)},
        headers={"Cache-Control": "no-store"},
    )


@app.put("/api/ui/vllm-api-key")
async def put_ui_vllm_api_key(request: Request):
    global VLLM_API_KEY

    check_ui_auth(request)
    body = await read_request_body_limited(request, 1024)
    try:
        payload = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise HTTPException(
            status_code=400, detail="vLLM API key must be valid JSON"
        )
    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=400, detail="vLLM API key request must be a JSON object"
        )
    api_key = payload.get("VLLM_API_KEY")
    if not isinstance(api_key, str):
        raise HTTPException(
            status_code=400, detail="VLLM_API_KEY must be a string"
        )

    api_key = api_key.strip()
    config = read_ui_config()
    config["VLLM_API_KEY"] = api_key
    save_ui_config(config)
    VLLM_API_KEY = api_key
    return JSONResponse({"ok": True}, headers={"Cache-Control": "no-store"})


@app.get("/api/ui/stats")
async def get_ui_stats(request: Request):
    check_ui_auth(request)
    totals = Counter()
    reasons = Counter()
    latest = None
    try:
        with Path(AUDIT_LOG_FILE).open("r", encoding="utf-8") as audit_file:
            for line in audit_file:
                try:
                    record = json.loads(line)
                    if record.get("event") == "counter_reset":
                        totals.clear()
                        reasons.clear()
                        latest = None
                        continue
                    count = int(record.get("count", 0))
                    direction = record.get("direction")
                    if record.get("event") == "pii_detection":
                        if direction not in {"inbound", "outbound"}:
                            continue
                    elif record.get("event") is None and direction == "inbound":
                        # Older logs used inbound for request tokenizations.
                        direction = "outbound"
                    else:
                        continue
                    totals[direction] += count
                    reasons[record.get("reason", "unknown")] += count
                    latest = record.get("timestamp") or latest
                except (json.JSONDecodeError, TypeError, ValueError):
                    continue
    except FileNotFoundError:
        pass
    return JSONResponse(
        {
            "redactions": totals["inbound"] + totals["outbound"],
            "inbound": totals["inbound"],
            "outbound": totals["outbound"],
            "reasons": dict(reasons),
            "latest": latest,
        },
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/ui/stats/reset")
async def reset_ui_stats(request: Request):
    check_ui_auth(request)
    try:
        audit_counter_reset()
    except (OSError, RuntimeError) as exc:
        logging.exception("Unable to reset redaction counters")
        raise HTTPException(
            status_code=500, detail="Unable to reset redaction counters"
        ) from exc
    return JSONResponse({"ok": True}, headers={"Cache-Control": "no-store"})


@app.get("/api/ui/logs")
async def get_ui_logs(request: Request):
    check_ui_auth(request)
    etag = f'"{CHAT_LOG_VERSION}"'
    if request.headers.get("if-none-match") == etag:
        return Response(
            status_code=304,
            headers={"Cache-Control": "no-store", "ETag": etag},
        )
    return JSONResponse(
        {"logs": list(reversed(CHAT_LOGS))},
        headers={"Cache-Control": "no-store", "ETag": etag},
    )


@app.post("/api/ui/logs/clear")
async def clear_ui_logs(request: Request):
    check_ui_auth(request)
    CHAT_LOGS.clear()
    mark_chat_logs_changed()
    return JSONResponse({"ok": True}, headers={"Cache-Control": "no-store"})


@app.get("/health")
async def health():
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# SSE helpers
# ---------------------------------------------------------------------------
def sse_encode(event: dict) -> bytes:
    return (
        "data: " + json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n\n"
    ).encode("utf-8")


async def stream_chat_completion(
    upstream: httpx.Response,
    token_vault: TokenVault,
    prompt_text: str = "",
    safety_checks: Dict[str, Any] | None = None,
    response_capture: Dict[str, Any] | None = None,
):
    """
    Restore tokens incrementally while preserving OpenAI-style SSE chunks.

    Text is held back so a token split across upstream chunks can be
    restored. Tool arguments are buffered per choice/tool and restored as a
    complete string before being emitted. Pending data is flushed on [DONE]
    and also if the upstream connection closes without [DONE].
    """
    pending_text: Dict[Tuple[int, str], str] = {}
    pending_tool_args: Dict[Tuple[int, int], str] = {}
    response_texts: Dict[int, str] = {}
    response_tool_args: Dict[Tuple[int, int], str] = {}
    moderated_choices = set()
    carry = b""
    metadata: Dict[str, Any] = {}
    done_seen = False

    def make_chunk(choice_index: int, delta: dict) -> dict:
        chunk = dict(metadata)
        chunk.setdefault("object", "chat.completion.chunk")
        chunk["choices"] = [
            {
                "index": choice_index,
                "delta": delta,
                "finish_reason": None,
            }
        ]
        return chunk

    async def flush_choice(choice_index: int):
        # Emit buffered text for this choice.
        for (idx, field), tail in list(pending_text.items()):
            if idx == choice_index and tail:
                safe, _ = token_vault.restore_text(tail)
                pending_text[(idx, field)] = ""
                if safe:
                    yield sse_encode(make_chunk(idx, {field: safe}))

        # Emit complete, restored tool arguments before the finish_reason chunk.
        for (idx, tool_index), arguments in list(pending_tool_args.items()):
            if idx == choice_index and arguments:
                safe, _ = token_vault.restore_text(arguments)
                pending_tool_args[(idx, tool_index)] = ""
                yield sse_encode(
                    make_chunk(
                        idx,
                        {
                            "tool_calls": [
                                {
                                    "index": tool_index,
                                    "function": {"arguments": safe},
                                }
                            ]
                        },
                    )
                )

    async def flush_all():
        choice_indexes = sorted(
            {idx for idx, _field in pending_text}
            | {idx for idx, _tool in pending_tool_args}
        )
        for idx in choice_indexes:
            async for output in flush_choice(idx):
                yield output

    def moderate_completed_responses():
        choice_indexes = set(response_texts) | {
            choice_index for choice_index, _tool_index in response_tool_args
        }
        for choice_index in choice_indexes:
            if choice_index in moderated_choices:
                continue
            response_text = response_texts.get(choice_index, "")
            content_spans = audit_response_pii(response_text)
            tool_spans = {}
            for (
                tool_choice_index,
                tool_index,
            ), arguments in response_tool_args.items():
                if tool_choice_index == choice_index:
                    tool_spans[tool_index] = audit_response_pii(arguments)
            if response_capture is not None:
                for choice in response_capture.get("choices", []):
                    if choice.get("index") != choice_index:
                        continue
                    if content_spans:
                        choice["__pii_guardrail_content_spans"] = content_spans
                    for tool_call in choice.get("tool_call_arguments", []):
                        spans = tool_spans.get(tool_call.get("index"), [])
                        if spans:
                            tool_call["__pii_guardrail_spans"] = spans
            moderate_safety_text(
                response_text,
                ACTIVE_SAFETY_CHECKS if safety_checks is None else safety_checks,
                RESPONSE_SAFETY_TASKS,
                "response",
                prompt_text,
                choice_index,
            )
            moderated_choices.add(choice_index)

    def update_response_capture() -> None:
        if response_capture is None:
            return
        choice_indexes = sorted(
            set(response_texts)
            | {choice_index for choice_index, _tool_index in response_tool_args}
        )
        choices = []
        for choice_index in choice_indexes:
            logged_choice = {
                "index": choice_index,
                "content": response_texts.get(choice_index, ""),
            }
            tool_arguments = [
                {"index": tool_index, "arguments": arguments}
                for (response_choice_index, tool_index), arguments
                in sorted(response_tool_args.items())
                if response_choice_index == choice_index
            ]
            if tool_arguments:
                logged_choice["tool_call_arguments"] = tool_arguments
            choices.append(logged_choice)
        response_capture.clear()
        response_capture["choices"] = choices

    async def handle_raw_event(raw_event: bytes):
        nonlocal metadata, done_seen

        lines = raw_event.splitlines()
        data_lines = [
            line[5:].lstrip(b" ") for line in lines if line.startswith(b"data:")
        ]

        if not data_lines:
            # Preserve SSE comments and other non-data records.
            yield raw_event + b"\n\n"
            return

        data = b"\n".join(data_lines).decode("utf-8", errors="replace")
        if data.strip() == "[DONE]":
            update_response_capture()
            moderate_completed_responses()
            async for output in flush_all():
                yield output
            done_seen = True
            yield b"data: [DONE]\n\n"
            return

        try:
            event = json.loads(data)
        except json.JSONDecodeError:
            safe, _ = token_vault.restore_text(data)
            yield (
                b"data: "
                + json.dumps(safe, ensure_ascii=False).encode("utf-8")
                + b"\n\n"
            )
            return

        if not isinstance(event, dict):
            safe, _ = restore_json(event, token_vault)
            yield sse_encode({"data": safe})
            return

        # Retain standard chunk metadata for any final synthetic deltas.
        metadata = {key: value for key, value in event.items() if key != "choices"}
        metadata.setdefault("object", "chat.completion.chunk")

        choices = event.get("choices") or []
        for choice in choices:
            if not isinstance(choice, dict):
                continue

            choice_index = int(choice.get("index", 0))
            delta = choice.get("delta")
            if not isinstance(delta, dict):
                delta = {}
                choice["delta"] = delta

            fragment = delta.get("content")
            if isinstance(fragment, str) and fragment:
                response_texts[choice_index] = (
                    response_texts.get(choice_index, "") + fragment
                )

            # Hold back the trailing portion of text to catch PII split
            # across adjacent upstream events.
            for field in ("content", "reasoning_content"):
                fragment = delta.get(field)
                if isinstance(fragment, str) and fragment:
                    key = (choice_index, field)
                    combined = pending_text.get(key, "") + fragment
                    cutoff = max(0, len(combined) - max(512, STREAM_HOLD_BACK))

                    if cutoff:
                        boundary = max(
                            combined.rfind(" ", 0, cutoff),
                            combined.rfind("\n", 0, cutoff),
                            combined.rfind("\t", 0, cutoff),
                        )
                        cutoff = boundary + 1 if boundary >= 0 else 0

                    stable, tail = combined[:cutoff], combined[cutoff:]
                    safe, _ = token_vault.restore_text(stable)
                    pending_text[key] = tail

                    if safe:
                        delta[field] = safe
                    else:
                        delta.pop(field, None)

            # Buffer tool arguments, but preserve the other tool-call fields
            # (id, type, function name, etc.) in their original chunks.
            tool_calls = delta.get("tool_calls")
            if isinstance(tool_calls, list):
                visible_tool_calls = []
                for tool in tool_calls:
                    if not isinstance(tool, dict):
                        continue
                    tool_copy = dict(tool)
                    tool_index = int(tool_copy.get("index", 0))
                    function = tool_copy.get("function")
                    if isinstance(function, dict):
                        function_copy = dict(function)
                        fragment = function_copy.pop("arguments", None)
                        if isinstance(fragment, str) and fragment:
                            key = (choice_index, tool_index)
                            pending_tool_args[key] = (
                                pending_tool_args.get(key, "") + fragment
                            )
                            response_tool_args[key] = (
                                response_tool_args.get(key, "") + fragment
                            )
                        if function_copy:
                            tool_copy["function"] = function_copy
                        else:
                            tool_copy.pop("function", None)

                    # Keep identity/metadata chunks, but don't send an
                    # arguments-only fragment before its tokens are restored.
                    meaningful = any(key != "index" for key in tool_copy)
                    if meaningful:
                        visible_tool_calls.append(tool_copy)

                if visible_tool_calls:
                    delta["tool_calls"] = visible_tool_calls
                else:
                    delta.pop("tool_calls", None)

            # Flush buffered data before forwarding the finish_reason event.
            if choice.get("finish_reason") is not None:
                async for output in flush_choice(choice_index):
                    yield output

        update_response_capture()
        event, _ = restore_json(event, token_vault)
        # Forward the event with restored stable text and buffered tool arguments.
        yield sse_encode(event)

    async for chunk in upstream.aiter_bytes():
        carry += chunk.replace(b"\r\n", b"\n")
        while b"\n\n" in carry:
            raw_event, carry = carry.split(b"\n\n", 1)
            async for output in handle_raw_event(raw_event):
                yield output

    # Some servers close without terminating the last event with a blank line.
    if carry.strip():
        async for output in handle_raw_event(carry):
            yield output

    # Flush remaining text/tool arguments if upstream closed without [DONE].
    if not done_seen:
        moderate_completed_responses()
        async for output in flush_all():
            yield output


# ---------------------------------------------------------------------------
# OpenAI-compatible proxy route
# ---------------------------------------------------------------------------


def redact_upstream_url_for_logging(url: httpx.URL) -> str:
    has_query = bool(url.query)
    safe_url = url.copy_with(username="", password="", query=b"", fragment="")
    safe_url_text = str(safe_url).removesuffix("#").removesuffix("?")
    return f"{safe_url_text}?[redacted]" if has_query else safe_url_text


@app.api_route("/v1/{api_path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
async def proxy_v1(
    api_path: str, request: Request, authorization: str | None = Header(default=None)
):
    global CHAT_LOG_SEQUENCE
    check_proxy_auth(authorization)

    analyze_pii = (
        request.method == "POST" and api_path.rstrip("/") == "chat/completions"
    )
    token_vault = TokenVault()
    body_bytes = await request.body()
    outgoing_body = body_bytes
    inbound_counts = Counter()
    prompt_text = ""
    safety_checks = ACTIVE_SAFETY_CHECKS
    chat_log_entry: Dict[str, Any] | None = None

    if analyze_pii and body_bytes:
        try:
            payload = json.loads(body_bytes)
            prompt_text = moderate_prompt(payload, safety_checks)
            payload, inbound_counts = tokenize_chat_messages(payload, token_vault)
            outgoing_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            chat_log_entry = {
                "id": CHAT_LOG_SEQUENCE,
                "title": first_chat_prompt(payload),
                "request": json.loads(outgoing_body),
                "response": None,
            }
            CHAT_LOG_SEQUENCE += 1
            CHAT_LOGS.append(chat_log_entry)
            mark_chat_logs_changed()
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise HTTPException(
                status_code=400, detail="Request body must be valid JSON"
            )

    if analyze_pii:
        audit_redactions("outbound", inbound_counts)

    target_url = f"{VLLM_BASE_URL}/{api_path}"
    if request.url.query:
        target_url += f"?{request.url.query}"

    headers = upstream_headers(request.headers)
    timeout = httpx.Timeout(UPSTREAM_TIMEOUT, connect=15.0)

    # Determine whether this is an SSE streaming request.
    is_stream = False
    if body_bytes:
        try:
            is_stream = bool(json.loads(body_bytes).get("stream", False))
        except Exception:
            pass

    client = httpx.AsyncClient(timeout=timeout)
    upstream_url_for_log = "<unavailable>"

    try:
        # Build the request without sending it yet.
        upstream_request = client.build_request(
            request.method, target_url, headers=headers, content=outgoing_body
        )
        upstream_url_for_log = redact_upstream_url_for_logging(upstream_request.url)
        # CRITICAL: stream=True prevents httpx from buffering the
        # complete response before returning it.
        upstream = await client.send(upstream_request, stream=is_stream)

        logging.info(
            "Upstream response: method=%s url=%s status=%s streaming=%s content_type=%s",
            request.method,
            upstream_url_for_log,
            upstream.status_code,
            is_stream,
            upstream.headers.get("content-type", ""),
        )

        # Handle upstream errors, including errors that might contain PII.
        if upstream.status_code >= 400:
            error_body = await upstream.aread()
            if chat_log_entry is not None:
                chat_log_entry["response"] = response_payload_for_log(error_body)
                mark_chat_logs_changed()
            error_headers = client_response_headers(upstream.headers)
            await upstream.aclose()
            await client.aclose()

            if not analyze_pii:
                return Response(
                    content=error_body,
                    status_code=upstream.status_code,
                    headers=error_headers,
                )

            try:
                error_payload = json.loads(error_body)
                safe_payload, _ = restore_json(error_payload, token_vault)

                client_response = JSONResponse(
                    status_code=upstream.status_code, content=safe_payload
                )
                return client_response
            except Exception:
                # Unknown error payload; don't corrupt bytes by decoding+replace.
                # Return raw bytes as text/plain only if it decodes cleanly; otherwise return bytes.
                try:
                    text = error_body.decode("utf-8")  # no replace
                    safe_text, _ = token_vault.restore_text(text)
                    client_response = Response(
                        content=safe_text,
                        status_code=upstream.status_code,
                        media_type="text/plain",
                    )
                    return client_response
                except UnicodeDecodeError:
                    client_response = Response(
                        content=error_body,
                        status_code=upstream.status_code,
                        media_type="application/octet-stream",
                    )
                    return client_response

        # Handle SSE streaming.
        if is_stream and "text/event-stream" in upstream.headers.get(
            "content-type", ""
        ):

            if not analyze_pii:

                async def passthrough_generator():
                    try:
                        async for chunk in upstream.aiter_bytes():
                            yield chunk
                    finally:
                        await upstream.aclose()
                        await client.aclose()

                return StreamingResponse(
                    passthrough_generator(),
                    status_code=upstream.status_code,
                    media_type="text/event-stream",
                    headers={
                        "Cache-Control": "no-cache",
                        "X-Accel-Buffering": "no",
                        "Connection": "keep-alive",
                    },
                )

            async def event_generator():
                response_capture: Dict[str, Any] | None = (
                    {} if chat_log_entry is not None else None
                )
                if chat_log_entry is not None:
                    chat_log_entry["response"] = response_capture
                try:
                    async for item in stream_chat_completion(
                        upstream,
                        token_vault,
                        prompt_text,
                        safety_checks,
                        response_capture,
                    ):
                        if chat_log_entry is not None:
                            mark_chat_logs_changed()
                        yield item
                except httpx.TimeoutException:
                    logging.exception("Upstream timed out during SSE streaming")
                    error_event = (
                        b'data: {"error":{"message":"Upstream timed out during streaming",'
                        b'"type":"proxy_stream_timeout"}}\\n\\n'
                    )
                    yield error_event
                except Exception:
                    logging.exception("Error while processing SSE stream")
                    # Do not forward uninspected upstream content.
                    error_event = (
                        b'data: {"error":{"message":"Proxy failed while processing the stream",'
                        b'"type":"proxy_stream_error"}}\\n\\n'
                    )
                    yield error_event
                finally:
                    if chat_log_entry is not None:
                        mark_chat_logs_changed()
                    await upstream.aclose()
                    await client.aclose()

            return StreamingResponse(
                event_generator(),
                status_code=upstream.status_code,
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                    "Connection": "keep-alive",
                },
            )

        # If the upstream didn't return SSE, read its normal response.
        response_body = await upstream.aread()
        response_status = upstream.status_code
        response_content_type = upstream.headers.get("content-type", "application/json")
        response_headers = client_response_headers(upstream.headers)

        await upstream.aclose()
        await client.aclose()

        if not analyze_pii:
            return Response(
                content=response_body,
                status_code=response_status,
                headers=response_headers,
            )

        try:
            response_payload = json.loads(response_body)
        except (json.JSONDecodeError, UnicodeDecodeError):
            if response_content_type.startswith(("text/", "application/json")):
                try:
                    response_text = response_body.decode("utf-8")
                except UnicodeDecodeError:
                    if chat_log_entry is not None:
                        chat_log_entry["response"] = response_payload_for_log(
                            response_body
                        )
                        mark_chat_logs_changed()
                    client_response = Response(
                        content=response_body,
                        status_code=response_status,
                        media_type=response_content_type,
                        headers=response_headers,
                    )
                    return client_response
                if chat_log_entry is not None:
                    chat_log_entry["response"] = response_text
                    mark_chat_logs_changed()
                    chat_log_entry["response_spans"] = audit_response_pii(
                        response_text
                    )
                else:
                    audit_response_pii(response_text)
                restored_text, _ = token_vault.restore_text(response_text)
                client_response = Response(
                    content=restored_text,
                    status_code=response_status,
                    media_type=response_content_type,
                    headers=response_headers,
                )
                return client_response
            if chat_log_entry is not None:
                chat_log_entry["response"] = response_payload_for_log(response_body)
                mark_chat_logs_changed()
            client_response = Response(
                content=response_body,
                status_code=response_status,
                media_type=response_content_type,
                headers=response_headers,
            )
            return client_response

        response_spans = audit_response_pii_payload(response_payload)
        if chat_log_entry is not None:
            chat_log_entry["response"] = response_texts_for_log(
                response_payload, response_spans
            )
            mark_chat_logs_changed()
        moderate_response_payload(response_payload, prompt_text, safety_checks)
        safe_payload, _ = restore_json(response_payload, token_vault)
        client_response = JSONResponse(
            status_code=response_status,
            content=safe_payload,
            headers=response_headers,
        )
        return client_response

    except httpx.TimeoutException:
        await client.aclose()
        logging.error(
            "Upstream request timed out: method=%s url=%s",
            request.method,
            upstream_url_for_log,
        )
        raise HTTPException(status_code=504, detail="Upstream model server timed out")

    except httpx.RequestError as exc:
        await client.aclose()

        logging.error(
            "Upstream request failed: method=%s url=%s error=%s",
            request.method,
            upstream_url_for_log,
            type(exc).__name__,
        )

        raise HTTPException(
            status_code=502, detail="Unable to reach upstream model server"
        )
