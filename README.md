# PII Guardrail Proxy for vLLM + RAG System

A FastAPI proxy for OpenAI-compatible vLLM APIs. It has a client-facing bearer token,
a separate upstream bearer token, reversible request-scoped PII tokenization,
metadata-only audit logs, and SSE support for chat completions.

## Files

- `main.py` — proxy implementation
- `requirements.txt` — Python dependencies
- `.env` — local configuration (replace the example secrets)
- `Dockerfile` — container build

## Run with Docker

```bash
cp .env .env.local  # optional; edit .env directly if preferred
docker build -t pii-guardrail-proxy .
docker run -d --name pii-guardrail-proxy --env-file .env -p 8080:8080 pii-guardrail-proxy
```

If vLLM is running on the Docker host, `host.docker.internal` works on Docker Desktop.
On Linux, add `--add-host=host.docker.internal:host-gateway` to `docker run`, or set
`VLLM_BASE_URL` in `data/ui-config.json` to a reachable address on your Docker network.

## Configure the client UI

Set its OpenAI-compatible base URL to:

`http://<proxy-host>:8080/v1`

Set its API key / bearer token to the Proxy API Key configured in the Operations UI.

The proxy authenticates that token, then replaces the Authorization header with the
`VLLM_API_KEY` from `data/ui-config.json` for upstream requests. `VLLM_API_KEY` is
optional; when empty, the proxy does not send an upstream Authorization header. The
proxy key is also stored in `data/ui-config.json`; `PROXY_API_KEY` from the process
environment is used only as a startup fallback when the JSON value is absent, to
support migration.

## Operations UI

Open `http://<proxy-host>:8080/` to access the proxy operations console. Set a
separate, strong `UI_ACCESS_KEY` in `.env` or the process environment to unlock it.
The console uses an HttpOnly session cookie that expires after 12 hours. If the key
is unset, UI API access is disabled.

If `PROXY_API_KEY` is blank or missing, the application still starts, but proxy
requests receive HTTP 503 until a key is generated and saved. After unlocking the
Operations UI, Application settings opens automatically with a warning; select
**Generate new key** and save it before configuring clients. Otherwise, provide a
strong `PROXY_API_KEY` in `data/ui-config.json` or use the existing environment
variable as a migration fallback.

The console shows aggregate tokenization counts from the audit log and provides controls
for the upstream URL/key, client-facing Proxy API Key, GLiNER2 labels, and regex PII
checks. GLiNER2 analyzes text first, followed by enabled regex checks.
GLiNER2 labels can be enabled or disabled.
GLiNER2 labels and regex checks can be added or deleted, with those changes saved
immediately to `ui-config.json`.
Edits to existing checks and other settings still require Save Settings.
Settings are persisted to `UI_CONFIG_FILE`,
which defaults to `./data/ui-config.json` relative to the process working directory.
The file contains the upstream and proxy API keys, so keep it private. In Docker, mount
`/app/data` to persist settings across container replacement, for example:

```bash
docker run -d --name pii-guardrail-proxy --env-file .env \
   -p 8080:8080 -v pii-guardrail-data:/app/data \
   pii-guardrail-proxy
```

The vLLM Base URL must end in `/v1` or `/openai/v1` (for example, RunPod's
`https://api.runpod.ai/v2/<endpoint-id>/openai/v1`). **Check Models** tests the
`/models` endpoint using the entered bearer token, if provided. A cold provider
worker may take several minutes to respond; a successful check saves the tested URL
and key automatically.

Saving settings applies the upstream URL and API keys immediately and persists them
for future starts. PII check settings take effect immediately and persist for future
starts. The API accepts a JSON object up to 256 KB.

### Safety moderation

The Safety Moderation panel exposes the model's prompt safety, prompt toxicity,
jailbreak detection, response safety, response toxicity, and response refusal
classifiers. All six checks are enabled by default and can be toggled separately.
Prompt checks run on raw user messages before PII tokenization; response checks
run on generated answers before token restoration. Multi-label toxicity and
jailbreak results use the model README's `0.4` classification threshold.

Moderation is observational: it records classifier labels in the proxy's
application logs, does not log the prompt or response text, and does not block or
rewrite a chat based on their classifications. Prompt checks use raw user
messages before tokenization. Response checks analyze the original downstream
answer; streamed answers are checked once generation completes, after some
content may already have reached the client. This is a useful starting point for
measuring false positives and latency. If you later choose to block, begin with a
prompt-side policy; blocking or replacing unsafe streamed answers requires
buffering the response before sending it.

The Tokenization Test runs enabled prompt and response safety checks against the
sample and shows their classifications alongside the tokenized preview. The sample
is processed locally and is not forwarded to the endpoint LLM.

## Debug payload logging

For temporary troubleshooting, manually add or edit either or both top-level
booleans in `data/ui-config.json` (keep the rest of the configuration):

```json
{
  "DEBUG_LOG_DOWNSTREAM_REQUESTS": true,
  "DEBUG_LOG_CLIENT_RESPONSES": true
}
```

Restart the proxy after editing. The first option prints the request body sent to
the downstream LLM after tokenization. The second prints the response body sent to
the client after token restoration; for streaming responses, it prints each outgoing
SSE chunk. These options are intentionally omitted from the Operations UI and ignored
when settings are saved there, so they can only be changed by manually editing the
file.

**Warning:** debug output can contain prompts, raw PII, and model responses. Protect
stdout/container logs accordingly and turn both options off when troubleshooting is
complete.

## Tests

The unit tests use Python's standard-library `unittest` runner and do not require a
separate test dependency:

```bash
python -m unittest discover -s tests -v
```

## Example request

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer replace-this-with-a-long-random-secret" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "your-model",
    "messages": [
      {"role": "user", "content": "Email me at alice@example.com"}
    ],
    "stream": true
  }'
```

## Audit log

PII/PHI detections create JSONL records like:

```json
{"timestamp":"2026-11-23T12:00:00+00:00","event":"pii_detection","direction":"outbound","reason":"email","count":1}
```

`outbound` counts request values detected and replaced before forwarding to the
endpoint LLM. `inbound` counts PII/PHI detected in generated response text and
tool-call arguments. Response detections are for monitoring only; this proxy does
not mask them. The matched text and generated token are never included. By default,
the log file is `./logs/redactions.jsonl` relative to the process working directory
(`/app/logs/redactions.jsonl` inside the container); mount `/app/logs` to persist it.

**Reset Counters** starts a new statistics baseline without deleting prior audit
records. The reset marker and subsequent detections remain in the JSONL log.
Legacy request records (`direction: "inbound"`) are included as request
redactions; older response-token restoration records are not included as response
detections.

## Important security and production notes

1. **Detection is not perfect.** Enabled GLiNER2 labels and regex checks with a
   non-empty `regex` in `data/ui-config.json` inspect request text. Detected values
   are replaced with cryptographically random tokens before forwarding; returned
   request tokens are restored in the model response. Separately, generated
   response text and tool-call arguments are checked for monitoring; detected
   response values are counted but not masked. Repeated request values share a
   token within one request, including the full message history the client resends;
   each request gets a fresh token namespace. The token map exists only while that
   request is being processed and is not persisted. These checks may miss PII or
   obfuscated text. Test both passes against your data and consider Microsoft
   Presidio plus suitable recognizers for a production deployment. GLiNER2 runs
   before the regex checks; when it reports overlapping spans, the highest-confidence
   detection supplies the token label.
2. **PII analysis scope and RAG.** PII detection/tokenization is applied only to
   `/v1/chat/completions`; other v1 routes such as `/v1/models` pass through unchanged.
   Chat request JSON fields are inspected recursively, including messages and tool
   payloads. If your RAG system retrieves documents outside this request path (for
   example, a separate vector database or direct retrieval service), put equivalent
   controls on that path too. Chat responses from vLLM have tokens restored on the way back.
3. **Streaming behavior.** Text and reasoning deltas are held back by a rolling window
   so tokens split across SSE chunks can be restored. Tool-call arguments are buffered
   until the choice finishes. This adds latency and can delay tool-call argument
   delivery. Tune `STREAM_HOLD_BACK` after testing; keep it larger than the longest
   generated token.
4. The proxy handles OpenAI-compatible JSON endpoints under `/v1/`. It does not proxy
   multipart uploads or arbitrary binary request bodies.
5. Use TLS between the client and proxy, restrict network access, rotate both tokens,
   and protect the audit log. Consider log rotation and centralized access controls.
6. For stronger assurance, add rate limiting, request-size limits, structured metrics,
   automated tests, and a fail-closed policy for upstream/inspection errors.
7. Ensure reverse proxies do not buffer SSE responses. The response includes
   `X-Accel-Buffering: no`.
