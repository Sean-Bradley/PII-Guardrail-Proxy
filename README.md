# PII Guardrail Proxy for vLLM + RAG System

A PII/PHI stripping proxy for OpenAI-compatible LLM endpoints. It has a client-facing bearer token,
a separate upstream bearer token, reversible request-scoped PII tokenization,
metadata-only audit logs, and SSE support for chat completions.

## Video Tutorial

[![Build Your Own AI Assistant with RunPod & vLLM](assets/IMMsjdNCo6VAw.png)](https://youtu.be/XOpLCi5MgLc)
[https://youtu.be/NtcheEus-Fc](https://youtu.be/XOpLCi5MgLc)

## Getting Started

### 1. Create a serverless/public endpoint
In [Runpod](https://get.runpod.io/sbcode), create a custom serverless endpoint, or use one of the already created public endpoints.

### 2. Get Endpoint API Key

Generate and copy your API key somewhere safe for later.

![alt text](assets/{9F56C0DA-A8BF-4093-90A1-4A60A3A5BE03}.png)

> Note that if you created your API key in the `Runpod` --> `Secrets` --> `ApI Keys` manually, then enable `read` and `write` for serverless endpoints.

### 3. Get Endpoint URL

Your serverless or public endpoint will have a URL in the form of `https://api.runpod.ai/v2/XXXXXXXXXXXXXX/runsync`. 

You will see it in the `url` value in the sample API code.

Replace the `/runsync` with `/openai/v1`. 

```diff
- https://api.runpod.ai/v2/XXXXXXXXXXXXXX/runsync
+ https://api.runpod.ai/v2/XXXXXXXXXXXXXX/openai/v1
```

### 4. Create PII Guardrail Proxy Pod

Create a new PII Guardrail Proxy Pod in Runpod. 

Visit [https://console.runpod.io/hub/template/htof5xqalh](https://console.runpod.io/hub/template/htof5xqalh) and press the `Configure Pod` button.

The workload should show the PII Guardrail Proxy.

![alt text](assets/{79731E6B-8EB8-42BD-BBEC-9DDE9F4E13B8}.png)

Press the `Set Overrides`, scroll down to `Environment variables`. 

And change the value of `UI_ACCESS_KEY` to some random password. You will need this to access the PII Guardrail Proxy UI later.

![alt text](assets/{87C62FD1-FB11-406E-8D47-B83FDEAE0104}.png)

Select a `Region` that matches your data compliance needs.

Seclect a `CPU` --> `5GHz` (minimum 2vCPU), `Compute Optimized`.

Press `Deploy Pod`. 

It will take a few minutes to start the first time. 

Once started, go to the connect tab, and press the `pii-guardrail` link. 

![alt text](assets/{1A5DC77D-CD93-4863-9462-5D02283FEA07}.png)

The URL in your browser is your PII Proxy UI. 

You will need to use your `UI_ACCESS_KEY` to enter.

### 5. Configure Proxy --> Serverless

Copy your corrected endpoint URL from step 3 above, and your generated API key from step 2 into the `Application settings` form.
   
![alt text](assets/{12A215E5-7EAA-4D2F-B418-D9ED2D7E6DCB}.png)

Press "Save" and then "Check Models". 

You should see a response indicating the model name configured at your endpoint.

![alt text](assets/{6727FD0A-95DD-4C8C-B3E3-B7827448C6B9}.png)

> Note that it can take several minutes for a serverless endpoint to respond while it downloads your chosen LLM model from huggingface. To prevent a serverless endpoint from going back into `idle` state, which will cause the download to happen again each time you wake it, edit it and set its `Active workers` to minimum `1`.

### 6. Configure LLM Chat Client --> Proxy

The proxy is now connected to your serverless endpoint. 

Now set-up the LLM Chat Client. 

You can use [https://chat.sbcode.net](https://chat.sbcode.net) or run it locally either through a local webserver, or the desktop client. 

Visit [https://github.com/Sean-Bradley/SBCODE-Chat-Client](https://github.com/Sean-Bradley/SBCODE-Chat-Client) for more info.

Open the settigs tab. 

You will need the openai compatible URL of your PII proxy and a seperated API key. 

![alt text](assets/{BA15F304-F639-4F09-AB86-51EF3A6B5576}.png)

You can get these from the PII Guardrail Application settings form. 

The `Proxy URL` is presented to you already, and you should generate, copy & save a new key.

![alt text](assets/{D7AE03D5-7073-4947-BCAB-350B8E2F4B09}.png)

Add these values to the Chat UI and press `Detect Models`

![alt text](assets/{4F67F9D3-B36B-4CE3-B99C-004C8ABFF157}.png)

If you configured everything correctly, your chats should now have any detected PII/PHI redacted. 

> Note that readaction is not a 100% guarantee, you may have to tweak settings to closer match your use cases and data.

![Example of Chat redaction](assets/{8502986B-15EE-46E1-B8F3-9F2C2935EF1A}.png)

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
Each GLiNER2 label and regex check can use **Redaction** (the default, `0`) to
replace detected values with `[REDACTED]` without restoring them, or
**Pseudonymisation** (`1`) to replace them with reversible tokens.
Edits to existing checks and label settings are saved automatically to
`ui-config.json` as well.
The Logs tab displays the sanitized request payload and the assembled response text
before token restoration for the 10 most recent chat-completion requests. Response
text and tool-call arguments are logged for inspection but are not checked for PII.
These entries are kept in process memory only, served to the authenticated UI, and
cleared when the dashboard is loaded or the browser page is refreshed.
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
for future starts. Guardrail settings save automatically as you edit, take effect
immediately, and persist for future starts. The API accepts a JSON object up to 256 KB.

The Tokenization Test runs enabled PII checks against the sample. The sample is
processed locally and is not forwarded to the endpoint LLM.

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
endpoint LLM. Generated response text and tool-call arguments are not scanned or
counted. By default, the log file is `./logs/redactions.jsonl` relative to the
process working directory (`/app/logs/redactions.jsonl` inside the container); mount
`/app/logs` to persist it.

**Reset Counters** starts a new statistics baseline without deleting prior audit
records. The reset marker and subsequent detections remain in the JSONL log.
Legacy request records (`direction: "inbound"`) are included as request redactions.
Historical response detection records are ignored.

## Important security and production notes

1. **Detection is not perfect.** Enabled GLiNER2 labels and regex checks with a
   non-empty `regex` in `data/ui-config.json` inspect request text. Depending on
   each check's redaction option, detected values are replaced with `[REDACTED]`
   and are not restored, or replaced with cryptographically random tokens that are
   restored in the model response. Responses are not scanned for PII. Repeated
   pseudonymised request values share a token within one request, including the full
   message history the client resends;
   each request gets a fresh token namespace. The token map exists only while that
   request is being processed and is not persisted. These checks may miss PII or
   obfuscated text. Test the request checks against your data and consider Microsoft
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
