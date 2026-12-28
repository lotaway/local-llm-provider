# Local LLM Provider

This is use for [Meta Note](https://github.com/lotaway/meta-note.git) Client, as a local LLM to provide code completion and chat, agent(edit,apply) ability.

## Directory Structure

```
local-llm-provider
├── agents                     Agents: planning, routing, verification, error handling
│   └── task_agents            Task-specific agents
├── controllers                FastAPI controllers (LLM/RAG/files)
├── file_loaders               External data loaders (ChatGPT, DeepSeek)
├── globals                    Package init and global config
├── model_convert              Model conversion scripts (GGUF/ONNX)
├── model_providers            Model providers & inference engines (transformers, llama.cpp, ComfyUI, POE)
├── repositories               Data access (MongoDB, Neo4j)
├── retrievers                 RAG retrievers (ES, hybrid, graph, reranker)
├── routers                    API routers & versioning
├── schemas                    Structured data models (graphs, etc.)
├── scripts                    Init scripts / SQL
├── services                   Services (graph extraction)
├── skills                     MCP skills and registry
├── tests                      Test suites and verification samples
├── utils                      Utilities (scheduler, content types, cancellation)
├── models                     Local models (optional)
├── main.py                    Server entry point
├── rag.py                     RAG pipeline: indexing/search
├── auth.py                    Auth helpers
├── permission_manager.py      Permission management
├── constants.py               Constants
├── manifest.json              MCP/provider manifest
├── Dockerfile                 Docker build
├── docker-compose.env.yml     Docker Compose env
├── docker-compose-elasticsearch-init.sh  Elasticsearch init script
├── .env.example               Environment variables example
├── start.sh / build.sh / deploy.sh  Start/build/deploy scripts
├── HARDWARE.md / RAG_MIGRATION.md / LICENSE  Docs
```

## Agent Orchestration

Every Run enters the same main-Agent orchestration lifecycle. The main Agent plans the request and either answers directly, asks for clarification, or delegates work to registered child-Agent capabilities.

- Long-running work such as builds, tests, parsing and batch processing is delegated to child Tasks. A single indivisible long-running operation is still delegated as one Task.
- Independent Tasks run concurrently; dependent Tasks follow the DAG dependency graph.
- Child Agents receive only their task input, read-only context and successful dependency outputs. They cannot finalize the Run or write the final Conversation message.
- The main Agent owns Run state, budgets, deadlines, Pending/resume, recovery, result validation, aggregation and the final response.
- Missing capabilities, invalid plans, permission failures and incompatible recovery checkpoints fail explicitly. The runtime does not silently fall back to a legacy single-agent execution path.
- Task and LLM concurrency limits are server-owned. Saturated capacity queues work; clients cannot override the limits.

The Agent Host API, lifecycle states, Pending decisions, Client Execution, recovery and deployment instructions are documented in the sections below.

## RAG Architecture

The system uses **MongoDB as Source of Truth** with unified storage for documents and chunks.

```
                    ┌─────────────┐
                    │   MongoDB   │
                    │ (事实源)    │
                    │ documents   │
                    │ chunks      │
                    └──────┬──────┘
                           │
           ┌───────────────┼───────────────┐
           │               │               │
           ▼               ▼               ▼
    ┌─────────────┐ ┌─────────────┐ ┌─────────────┐
    │   Milvus    │ │Elasticsearch│ │   Neo4j     │
    │ chunk向量   │ │  全文索引   │ │ 结构索引    │
    │ chunk文本   │ │  chunk文本  │ │ (仅存ID)    │
    └─────────────┘ └─────────────┘ └─────────────┘
           │               │               │
           └───────────────┼───────────────┘
                           │
                    通过 chunk_id / doc_id 关联
```

### Data Flow
1. Load documents from `DATA_PATH` (default: `./docs`, a runtime document directory rather than repository documentation)
2. Split into chunks and save to MongoDB
3. Generate embeddings → Milvus
4. Index full-text → Elasticsearch
5. Extract graph → Neo4j (entities & relations)

### Supported Formats
`.txt`, `.md`, `.pdf`, `.docx`, `.pptx`, `.xlsx`, `.csv`, `.json` (incl. ChatGPT/DeepSeek), code files (`.py`, `.java`, etc.)

## Usage

### Download Models

Download the openai standard model from [Hugging Face](https://huggingface.co) and put it into the `model` directory.

Change the `model_name` in `model_provider.py` to the downloaded model name.

Run the `main.py` file to start the server.

Install Vscode Continue Plugin and connect to the server.

### Install Requirements

For a standard installation, use the dependencies declared in
`pyproject.toml`:

```bash
pip install -e .
```

The base dependencies include `sentence-transformers`, which can install or
upgrade PyTorch during dependency resolution. If you need to preserve an
already installed host-specific PyTorch build (ROCm, CUDA or CPU), install
that build first and use the optional protected installer:

```bash
bash scripts/install-with-torch-protection.sh
```

The protected installer pins the installed `torch`, `torchaudio` and
`torchvision` versions during dependency resolution, then verifies that
they remain unchanged. It is not required when replacing the existing
PyTorch build is acceptable.

### StyleTTS2 Voice Engine

The TTS adapter uses the vendored StyleTTS2 checkout under
`third_party/StyleTTS2`. The setup script initializes the submodule, installs
the runtime dependencies and verifies the model imports:

```bash
mamba activate py313
bash scripts/setup_styletts2.sh
```

To re-run only the diagnostics:

```bash
bash scripts/setup_styletts2.sh --check-only
```

PyTorch/torchaudio are intentionally **not** part of the `tts` extra. Install
the ROCm/CUDA/CPU build that matches your host first; the setup script then
installs only the remaining `[tts]` dependencies from `pyproject.toml` and
never resolves or upgrades torch. This keeps an existing `torch+rocm`
installation intact.

If you prefer pip directly, install torch/torchaudio first and then run
`pip install -e ".[tts]"`. Do not add torch/torchaudio to the extra or to a
separate requirements file, otherwise pip may replace the accelerator build
with the default PyPI wheel. `vector-quantize-pytorch` still requires
`torch>=2.4` transitively; if your ROCm/CUDA build is older, pip may try to
upgrade it. The setup script avoids this by pinning the installed torch build
through a pip constraint.

The adapter loads the bundled espeak-ng through `espeakng-loader`, so a
system-wide `espeak-ng` install is not required. `ffmpeg` is only needed for
non-WAV reference audio in `POST /tts/clone`.

Finally, download the desired pretrained weights into `models/tts/`
(LJSpeech for a single speaker or LibriTTS for multi-speaker cloning). The
setup checker also honours `TTS_MODEL_DIR` and `TTS_MODEL_CHECKPOINT` when the
weights live elsewhere.

## GitHub MCP Authorization

This project uses standard GitHub OAuth (Authorization Code + PKCE) for GitHub MCP access. PAT is not the target flow.

1. Register a GitHub OAuth App in [GitHub Developer Settings](https://github.com/settings/developers).
2. Set the callback URL, for example `http://localhost:8434/auth/github/callback`.
3. Configure `.env`:

```env
GITHUB_CLIENT_ID=<client-id>
GITHUB_CLIENT_SECRET=<client-secret>
GITHUB_BASE_URL=https://github.com
```

4. Configure MCP connection in `LLP_MCP_CONNECTIONS_FILE` with `auth: github`, `scopes`, and `redirect_uri`.
5. When authorization is required, the agent returns a HITL pending payload with `authorize_url`. The Host/client should open the URL after user confirmation. Set `LLP_AUTH_OPEN_BROWSER=true` only for trusted local desktop sessions where the server may open the browser itself.

See [EXTERNAL_AUTH.md](EXTERNAL_AUTH.md) for endpoint details, device flow, GitHub App installation tokens, and provider extension.

## Figma OAuth and REST API

Figma account access uses a private OAuth app with Authorization Code + PKCE. Configure `FIGMA_CLIENT_ID`, `FIGMA_CLIENT_SECRET`, `FIGMA_REDIRECT_URI`, and the exact space-separated `FIGMA_ALLOWED_SCOPES` allowlist. No PAT or plan access token is used. The shared `/auth/figma/*` routes handle authorization, refresh, status, and local revoke. Device flow and installation tokens are unsupported.

The `task_figma` agent calls fixed Figma REST endpoints through the shared callable tool registry; it does not create an MCP server or a separate Agent Runtime. See [EXTERNAL_AUTH.md](EXTERNAL_AUTH.md) for configuration, available REST tools, and HITL decision semantics.

## MCP Run Scope

Each Agent Run receives its own MCP connection registry and transport instances. MCP tools are registered with a Server namespace to prevent same-name tools from different Servers from colliding. Tool calls revalidate the connection state, registration identity, input schema, current Run authorization, and permission policy.

MCP connection, transport, and child-process objects are runtime resources only. They are not stored in Conversation, Session Summary, or Run snapshots. Run completion, failure, cancellation, initialization rollback, and host shutdown close the resources; asynchronous transports are awaited during asynchronous cleanup. Tool calls with potentially side-effecting behavior are not automatically retried after transport failures because the remote outcome may be unknown.

## Agent / Client Integration

`local-llm-provider` exposes an Agent Host Adapter for desktop/web clients (for example `meta-note`). The server runs the agent; the client owns HITL UI, browser-open confirmation, and decision submission.

### Auth

- All `/v1/*` endpoints require `Authorization: Bearer <ADMIN_TOKEN>`.
- `/auth/{provider}/callback`, `/auth/{provider}/device`, and `/auth/{provider}/device/poll` are public.
- Optional revocable client credentials can be configured via `LLP_CLIENT_CREDENTIALS_FILE` (JSON list with `id`, `token`, `revoked`).
- Other `/auth/*` endpoints require the same admin token.
- Local single-user clients should keep the token in OS secure storage and inject it from a trusted backend/main process. Renderer code must not hold or log the token.

### Agent API

| Method | Path | Purpose |
|---|---|---|
| POST | `/v1/agents/runs` | Create and execute an agent run |
| GET | `/v1/agents/runs/{run_id}` | Query run status and pending action |
| POST | `/v1/agents/runs/{run_id}/decisions` | Submit a HITL decision |
| POST | `/v1/agents/runs/{run_id}/client-results` | Submit local client execution result |
| GET | `/v1/agents/sessions/{session_id}/status` | Query latest run status for a session |

Create run request:

```json
{
  "query": "user task",
  "session_id": "optional-session-id",
  "idempotency_key": "optional-stable-request-key",
  "client_capabilities": ["filesystem", "shell"],
  "background": false,
  "context": {}
}
```

Set `background=true` for async execution; poll `GET /v1/agents/runs/{run_id}` for status.

Decision request:

```json
{
  "session_id": "session-id",
  "pending_id": "pending-id",
  "decision": "approve|reject|authorization_completed|cancel|mark_completed|confirm_retry",
  "feedback": "optional",
  "data": {}
}
```

Client execution result request:

```json
{
  "session_id": "session-id",
  "execution_id": "execution-id",
  "success": true,
  "data": {},
  "error": ""
}
```

### HITL Flow

When a run returns `status=waiting_human`, inspect `pending`:

- `tool_approval` and `operation_approval`: show tool/task/arguments/safety and operation details. Submit `approve` or `reject` with the same `session_id` and `pending_id`.
- `mcp_auth_required`: show provider/scopes and `authorize_url`. Open the URL only after user confirmation and URL validation. After browser authorization, submit `authorization_completed`. This confirms identity only: reads resume through normal execution; writes create a separate `operation_approval` pending.
- Figma REST authorization uses `kind=mcp_auth_required`, `action=provider_auth_required`, and `provider=figma`; it uses REST transport and audit events, not MCP tool execution.
- `write_outcome_confirmation`: use `mark_completed` only after verifying the write succeeded, `confirm_retry` only after verifying it did not occur, or `cancel` to stop. A retry creates a new operation approval and never executes immediately.

Rules:

- Use `pending_id` as the decision key. Do not use OAuth `state` as the pending key.
- Repeated decisions for the same `pending_id` are idempotent; do not retry tool execution blindly on `409`.
- Validate `authorize_url` before opening: `https` only, no embedded credentials, no `javascript/file/data` URLs, and domain allowlist/confirmation.
- Browser opening is disabled on the server by default; clients should handle it.

### Client Execution Flow

When a run returns `status=waiting_client`, inspect `pending_client_execution`:

- Server returns a structured request with `run_id`, `session_id`, `client_id`, `owner_id`, `task_id`, `execution_id/pending_id`, `tool`, `arguments`, `required_capability`, `expires_at`, and `execution_location=client`.
- The client registers declared capabilities via `POST /v1/agents/clients/register` and periodically calls `POST /v1/agents/clients/heartbeat`. Registration is bound to the authenticated client identity and its authorized capabilities; expired heartbeats require re-registration. The client executes locally only if the capability remains registered and authorized and user policy allows it.
- Submit the result to `/v1/agents/runs/{run_id}/client-results` with the same `session_id` and `execution_id`.
- Result submission is idempotent for the same `execution_id`; mismatched Run, Session, owner, client, task, or expired execution is rejected. Capability revocation and client disconnection are checked again before accepting a result.
- Local user-machine actions (local file/dir create/check, local process/app/desktop operations) are `client_only` and must not be executed by the server.

Server-owned local IO (RAG index storage under server `DATA_PATH`, skill registry scanning, voice temp/ffmpeg processing) is server-internal and must not be used as a path for user-local file/dir requests.

### Pending State Machine

- `waiting_human`: only `pending_human` is active. Resolve with `/decisions`; the decision must match the pending kind:
  - `mcp_auth_required`: `authorization_completed|reject|cancel`
  - `operation_approval` / `tool_approval`: `approve|reject|cancel`
  - `write_outcome_confirmation`: `mark_completed|confirm_retry|cancel`
- Unknown decision values return HTTP 422; a globally valid decision incompatible with the current pending kind returns HTTP 409.
- `waiting_client`: only `pending_client_execution` is active. Resolve with `/client-results` (success/error). Failed/cancelled results resume the run with an error input.
- Pending payloads include `status`, `expires_at`, and `resume_strategy`. Human pending actions expire after ten minutes. Client execution pending defaults to fifteen minutes and can be configured with `CLIENT_EXECUTION_PENDING_TTL_SECONDS`; client heartbeat expiry defaults to ninety seconds and can be configured with `CLIENT_HEARTBEAT_TIMEOUT_SECONDS`. Both client lifecycle values are bounded server-side.

### OAuth Status

```http
GET /auth/{provider}/status
Authorization: Bearer <ADMIN_TOKEN>
```

Returns auth metadata such as `connected`, `expired`, or `missing` without exposing access tokens.

## Voice ASR (VibeVoice) Integration

This project integrates VibeVoice‑ASR via environment variables. You need a local checkout of the official repository and point the paths accordingly.

- Environment variables
  - `VIBEVOICE_DIR`: absolute path to VibeVoice repo (e.g. `/opt/VibeVoice`)
  - `VIBEVOICE_MODEL`: ASR model id (default `microsoft/VibeVoice-ASR`)
  - `VIBEVOICE_SCRIPT`: path to `demo/vibevoice_asr_inference_from_file.py` under `VIBEVOICE_DIR`

Example `.env`:

```env
VIBEVOICE_DIR=/opt/VibeVoice
VIBEVOICE_MODEL=microsoft/VibeVoice-ASR
VIBEVOICE_SCRIPT=/opt/VibeVoice/demo/vibevoice_asr_inference_from_file.py
```

Install VibeVoice:

```bash
git clone https://github.com/microsoft/VibeVoice.git
cd VibeVoice
pip install -e .
```

API endpoints (versioned under `/v1`):
- `POST /v1/voice/to/text`
  - Upload whole audio: form-data `audio=@file`
  - Streaming session: form-data `session_id=abc`, `stream=true` (SSE subscription)
  - Chunk upload: form-data `session_id=abc`, `chunk=@part.raw`
- `POST /v1/voice/chat/completions`
  - Upload short audio (<1min): form-data `audio=@file`, optional `model`, `stream`
  - Transcribes with VibeVoice then forwards to chat completions

## AMD ROCm / WSL Setup

### Overview

This project runs under WSL2 with AMD GPUs via the [ROCDXG (librocdxg)](https://github.com/ROCm/librocdxg) solution — a user-mode library that bridges the Linux ROCm runtime and the Windows GPU driver stack through Microsoft's DXCore interface (`/dev/dxg`). It replaces the legacy roc4wsl packaging model and is loosely coupled from both ROCm releases and Windows driver versions.

### Initial Environment Setup

#### 1. Windows Side

1. Install the compatible AMD Adrenalin driver from [AMD Drivers](https://www.amd.com/en/support/download/drivers.html) (minimum version recommended by the ROCDXG compatibility matrix).
2. Install WSL2 (Ubuntu 24.04 or 22.04). See [Microsoft WSL docs](https://learn.microsoft.com/en-us/windows/wsl/install).
3. Install the [Windows SDK](https://developer.microsoft.com/en-us/windows/downloads/windows-sdk/) (needed for librocdxg build).

#### 2. WSL Side — Install ROCm + librocdxg

```bash
# Install ROCm packages (follow official quick-start)
# https://rocm.docs.amd.com/projects/install-on-linux/en/latest/install/quick-start.html

# Build and install librocdxg
git clone https://github.com/ROCm/librocdxg.git
cd librocdxg

export win_sdk='/mnt/c/Program Files (x86)/Windows Kits/10/Include/10.0.28000.0/'
mkdir -p build && cd build
cmake .. -DWIN_SDK="${win_sdk}/shared"
make
sudo make install
cd ../..

# Verify GPU detection
rocminfo
# Expected: Agent with Name: gfx1100 (RX 7900 XTX)
```

#### 3. WSL Side — Environment Variables

Add these to `~/.bashrc`:

```bash
export ROCM_HOME=/opt/rocm
export HIP_PATH=$ROCM_HOME
export PATH=$ROCM_HOME/bin:$PATH
export LD_LIBRARY_PATH=$ROCM_HOME/lib:$ROCM_HOME/lib64:$LD_LIBRARY_PATH
export HSA_ENABLE_DXG_DETECTION=1   # Required for ROCDXG
export HSA_ENABLE_SDMA=0
```

#### 4. Create Conda Environment & Install PyTorch

```bash
mamba create -n ai python=3.12.12
mamba activate ai

# Install PyTorch ROCm version (match your ROCm version)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm10.0
```

### Updating Environment

Updating the Windows AMD driver may change the bundled ROCm version (e.g., 7.x → 10.1). This breaks the dependency chain:

```
Windows Driver → ROCm Userspace Libs (/opt/rocm) → librocdxg → PyTorch ROCm → bitsandbytes
```

Each layer is compiled/linked against a specific ROCm version. A mismatch at any layer breaks GPU compute.

**1. Check the new bundled ROCm version**

If skipped: `rocminfo` fails to detect the GPU — the userspace libs (`libhip`, `librocblas`, etc.) mismatch the kernel driver.

**2. Update ROCm packages in WSL**

```bash
sudo apt update && sudo apt upgrade rocm-*
```

Or reinstall following the [ROCm Installation Quick Start](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/install/quick-start.html).

If skipped: Same as step 1 — GPU undetectable.

**3. Rebuild librocdxg**

```bash
cd librocdxg && git pull
mkdir -p build && cd build
cmake .. -DWIN_SDK="${win_sdk}/shared"
make && sudo make install
```

If skipped: HSA runtime can't find the DXG device → `torch.cuda.is_available()` returns `False`.

**4. Update PyTorch ROCm**

Use below command or follow the [guide](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/reference/system-requirements.html):

```bash
pip uninstall -y torch torchvision torchaudio
pip3 install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm10.0
```

If skipped: PyTorch is linked against old HIP libraries; loading GPU kernels causes segfaults or `undefined symbol` errors.

**5. Rebuild bitsandbytes**

See "About bitsandbytes → Build for Linux ROCm" below.

If skipped: The old `libbitsandbytes_rocm{old}.so` looks for `libhipblas.so.2` but the new ROCm ships `libhipblas.so.3` → `OSError: cannot open shared object file` (the error you hit before).

### About bitsandbytes

AMD ROCm requires building bitsandbytes from source to match the exact ROCm version.

#### Build for Linux ROCm

```bash
mamba activate ai
cd /home/{user}/bitsandbytes

# Set ROCm environment
export ROCM_HOME=/opt/rocm
export HIP_PATH=$ROCM_HOME
export PATH=$ROCM_HOME/bin:$PATH
export LD_LIBRARY_PATH=$ROCM_HOME/lib:$ROCM_HOME/lib64:$LD_LIBRARY_PATH

# Install build dependencies
pip install scikit-build-core setuptools wheel build

# Build and install
CMAKE_ARGS="-DCOMPUTE_BACKEND=hip" pip install . --no-build-isolation
```

After a successful build you'll see:
```
[100%] Linking CXX shared library bitsandbytes/libbitsandbytes_rocm{version}.so
[100%] Built target bitsandbytes
```

The compiled `.so` and all Python modules are automatically installed to the current conda environment's `site-packages`.

> **Note**: `pip install . --no-build-isolation` reuses the current environment's build deps. If you skip `--no-build-isolation`, pip will temporarily install isolated build deps which also works but takes slightly longer.

#### Known Build Issue — hsa-runtime64

If cmake fails with:
```
CMake Error: The imported target "hsa-runtime64::hsa-runtime64" references the file
  "/opt/rocm/lib/libhsa-runtime64.so.1.15.60400" but this file does not exist.
```

Fix with a symlink:
```bash
cd /opt/rocm/lib/
ln -s libhsa-runtime64.so.1.14 libhsa-runtime64.so.1.15.60400
```

See [ROCm#3606](https://github.com/ROCm/ROCm/issues/3606) for details.

### Alternative: Windows without WSL

- **ZLuda**: Install CUDA PyTorch (`pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128`). Note: ZLuda does not support bitsandbytes.
- **DirectML**: `pip install torch-directml`
- **Native Windows ROCm**: After ROCm 7.0/10.0, AMD provides native Windows ROCm. See [ROCm on Windows](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/windows/install-pytorch.html).

## For Multiple Mac (Apple silicon) devices

You can use [exo](https://github.com/exo-explore/exo) to start the mac device as node, multiple devices as clusters, and let data flow between them to use both gpu.

# Problem

if have problem with:

```bash
from .CrossEncoder import CrossEncoder
File "{user}\miniforge3\envs\python3.12\Lib\site-packages\sentence_transformers\cross_encoder\CrossEncoder.py", line 1, in <module>
    from transformers import (
ImportError: cannot import name 'PreTrainedModel' from 'transformers'
```

Try to update/lowversion transformers and sentence_transformers, or use hack in file `sentence_transformers\cross_encoder\CrossEncoder.py` before `from transformers import [xxx]`

```python
import transformers
if not hasattr(transformers, "PreTrainedModel"):
    from transformers.modeling_utils import PreTrainedModel
    transformers.PreTrainedModel = PreTrainedModel

if not hasattr(transformers, "PreTrainedTokenizer"):
    from transformers.tokenization_utils import PreTrainedTokenizer
    transformers.PreTrainedTokenizer = PreTrainedTokenizer
```

## Dependency install order (torch / bitsandbytes)

`bitsandbytes` is no longer a base dependency. It lives in the
`[quantization]` extra because its transitive `torch>=2.3` requirement can make
pip replace a host-specific ROCm/CUDA wheel with the default PyPI build.

1. Install the host PyTorch build first (ROCm / CUDA / CPU); see HARDWARE.md.
2. Verify it and pin its exact versions:
   `python scripts/check_torch_build.py --constraints /tmp/torch-constraints.txt`
3. Install through the guarded entry point:
   `bash scripts/install-with-torch-protection.sh` or `bash scripts/install-with-torch-protection.sh tts,quantization`
   (writes a temp constraints file, runs
   `pip install -c <tmp> -e ".[...]"`, then re-verifies the pinned versions
   with `check_torch_build.py --expect <tmp>`).

`scripts/setup_styletts2.sh` uses the same constraints generator, so TTS extras
cannot silently upgrade torch either. CI applies the same constraint file.

and `python scripts/todo_guard.py --check` (checked TODO references resolve).
The CI job additionally asserts those referenced tests are green in the JUnit report.


## Development and Operations

### Python environment

Install project dependencies through the standard package metadata:

```bash
pip install -e .
```

If the environment already has a ROCm, CUDA or CPU PyTorch build that must
remain unchanged, install that build first and use the protected installer:

```bash
bash scripts/install-with-torch-protection.sh
```

For TTS, initialize the bundled StyleTTS2 dependency and install its runtime requirements after activating the intended Python environment:

```bash
mamba activate py313
bash scripts/setup_styletts2.sh
```

To run only the StyleTTS2 environment diagnostics:

```bash
bash scripts/setup_styletts2.sh --check-only
```

### Third-party services

All third-party infrastructure used by this repository is declared in `docker-compose.env.yml`. Do not create separate Redis, MongoDB, Milvus, Elasticsearch or Neo4j containers for development or tests.

Start only Redis when running Redis-specific tests:

```bash
docker compose -f docker-compose.env.yml up -d redis
```

Start the common data services when required by the selected feature:

```bash
docker compose -f docker-compose.env.yml up -d mongodb redis elasticsearch neo4j milvus
```

Docker Compose starts Milvus dependencies such as etcd and MinIO through its declared dependency graph. Optional model-serving services use the `rocm`, `cuda` or `cpu` profiles in the same Compose file. On macOS, run Apple Metal model servers natively rather than expecting Docker Desktop to expose Metal acceleration.

Configure the project connection variables in `.env`. The Redis password defaults to `123123` in the Compose file; if it is overridden, use the same password in `REDIS_URL`. Existing Compose services should be reused rather than starting duplicate instances.

### Start the Agent Host

Configure the model provider, model identifier, `ADMIN_TOKEN`, database URLs and other required settings in `.env`. Install the project dependencies, then start the FastAPI application:

```bash
python main.py
```

The default local API origin is `http://127.0.0.1:8434`. Check process liveness and Conversation Store readiness with:

- `GET /health/live`
- `GET /health/ready`

Readiness checks the Conversation Store and does not invoke an LLM.

### Automated tests

Install test dependencies using the standard optional dependency group:

```bash
pip install -e ".[test]"
```

This may resolve or upgrade PyTorch through the base dependencies. To preserve
an already installed ROCm, CUDA or CPU PyTorch build, use the protected installer:

```bash
bash scripts/install-with-torch-protection.sh test
```

Run the complete test suite from the repository root:

```bash
pytest
```

Pytest discovers test modules and cases under `tests/` automatically. Test categories use registered markers:

```bash
pytest -m unit
pytest -m integration
pytest -m "agent or llm"
pytest -m gpu
```

The default command runs all discovered tests. The test setup loads the project `.env` before collection. Tests that require unavailable optional dependencies, a local model, a supported accelerator or explicitly configured external services report `SKIPPED` with a reason. Tests never start or create duplicate infrastructure; use the existing services declared in `docker-compose.env.yml`.

Each run prints verbose case results, live application logs, skip reasons and the slowest tests. It also writes `reports/pytest.log`, `reports/pytest-report.html` and `reports/junit.xml`. The HTML report is suitable for local inspection, while JUnit XML can be consumed by CI or other report tools.

The real-model Agent test uses `LocalLLModel` and `RuntimeFactory.create_with_all_agents()`. It verifies real model loading, multi-task delegation, child-task completion and final aggregation. Accelerator checks use the backend supported by the selected inference engine rather than assuming ROCm, CUDA or MPS.

`python scripts/test_agent.py` remains as a compatibility alias for `pytest`; it does not implement a separate test-discovery or scheduling path. Tests are run manually and do not require GitHub Actions or a self-hosted GPU runner.

### Agent API and lifecycle

All `/v1/agents/*` endpoints require an authenticated Bearer token. The authenticated client identity determines Session ownership.

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/v1/agents/sessions` | Create a Session |
| GET | `/v1/agents/sessions` | List owned Sessions |
| GET | `/v1/agents/sessions/{session_id}` | Read a Session |
| POST | `/v1/agents/sessions/{session_id}/archive` | Archive a Session |
| DELETE | `/v1/agents/sessions/{session_id}` | Start Session deletion |
| GET | `/v1/agents/sessions/{session_id}/messages` | Read Conversation history |
| POST | `/v1/agents/runs` | Create a Run |
| GET | `/v1/agents/runs/{run_id}` | Read Run state |
| GET | `/v1/agents/runs/{run_id}/events` | Read Run lifecycle events |
| GET | `/v1/agents/runs/{run_id}/context` | Read safe context projection |
| POST | `/v1/agents/runs/{run_id}/decisions` | Resolve a human Pending action |
| POST | `/v1/agents/runs/{run_id}/client-results` | Submit a Client Execution result |
| POST | `/v1/agents/runs/{run_id}/cancel` | Cancel a Run |
| GET | `/v1/agents/metrics` | Read admin-only aggregate metrics |

A Run request uses `query` or `messages`, with optional `session_id`, `idempotency_key`, `context`, `client_capabilities`, `context_policy`, `orchestration_policy` and `background`. There is no client-selectable starting Agent or single-agent execution mode.

Omitting `session_id` creates or resolves the Session associated with the authenticated owner and idempotency key. Supplying a Session ID requires an active Session owned by the caller. Reuse the same idempotency key when retrying the same logical request.

Run states such as `queued`, `running`, `waiting_human` and `waiting_client` are non-terminal. A waiting Run remains active in its Session. Only the main Agent commits the final assistant Conversation message after required Tasks and result aggregation complete.

When a Run is `waiting_human`, submit a decision using the current `pending_id`. The decision must match the Pending kind. Repeated identical decisions are idempotent; do not blindly retry tool execution after a conflict.

When a Run is `waiting_client`, execute the requested action only on the authorized client and submit its result with the matching `execution_id`. Client capabilities must be registered and remain active. The server does not execute client-only local filesystem, process or desktop actions.

### Run Store and multi-instance deployment

The default file Run Store is intended for a single-process deployment. Production deployments must enable durable Run persistence and select a compatible shared backend. Redis-backed multi-instance operation additionally requires shared Run snapshots, active-Run admission, resource locks, global concurrency, idempotency reservations, Client Registry and owner-worker routing.

Each Host instance must run one application process, use a unique `AGENT_HOST_WORKER_ID`, publish its direct `AGENT_HOST_PUBLIC_URL`, and share a strong `AGENT_HOST_INTERNAL_TOKEN` with peer instances. Do not use a load-balancer URL as the worker's public URL. Use HTTPS or a trusted private network for Host-to-Host traffic.

Do not assume that Redis ContextStorage alone makes a deployment multi-instance safe. Live Runtime instances and asyncio Tasks remain process-local. A replacement Host may recover only compatible orchestration checkpoints; unsupported or uncertain non-idempotent operations fail closed and require reconciliation.

### Concurrency and observability

The main server-side controls are:

- `AGENT_ORCHESTRATION_MAX_PARALLEL_TASKS`: concurrent child Tasks per Run.
- `AGENT_ORCHESTRATION_MAX_PARALLEL_PER_AGENT`: concurrent Tasks per Agent.
- `MAX_AGENT_TASK_CONCURRENCY_GLOBAL`: global child Task capacity.
- `MAX_LLM_CONCURRENCY_PER_RUN` and `MAX_LLM_CONCURRENCY_GLOBAL`: model request capacity.
- `GLOBAL_CONCURRENCY_BACKEND`: process-local memory or shared Redis capacity.

Capacity limits are configured by the server, not by Run requests. Saturated capacity queues work. Resource locks represent mutual exclusion and fencing; they are not GPU, CPU or memory monitoring.

Use `session_id`, `run_id` and `task_id` to correlate logs and events. The admin-only metrics endpoint exposes bounded aggregate counters, not prompts, credentials or raw tool arguments. Task lifecycle events include queue waits, execution, retries, Pending, completion and failure.

### Data ownership and recovery

MongoDB is the authoritative store for Sessions, committed Conversation messages, summaries and memory records. The Agent Run Store owns Run identity, idempotency, Pending actions and recovery checkpoints. ContextStorage contains Run-scoped execution snapshots and does not replace the Run Store. Milvus, Elasticsearch and Neo4j are derived retrieval indexes and can be rebuilt from authoritative records.

Conversation history is append-only. Summaries and long-term memory are derived context and never replace original messages. MCP registries, transports, subprocesses, live clients and asyncio Tasks are recreated after recovery; they are not restored from serialized state.

For backup and restore, back up the Conversation database, Run Store and selected ContextStorage backend independently with a common timestamp. Restore them from a compatible point, verify readiness and worker ownership, and rebuild derived indexes if needed. Reconcile uncertain external writes against the authoritative provider before retrying.

### Configuration reference

`.env.example` is the source of truth for environment variable names and defaults. Keep deployment-specific values in `.env`; do not add client-facing controls for server-owned orchestration or concurrency policy.