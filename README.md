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
1. Load documents from `DATA_PATH` (default: `./docs`)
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

Install the PyTorch build for your host first (see HARDWARE.md), then use the
guarded installer so pip cannot replace it with the default PyPI wheel:

```bash
bash scripts/install.sh
```

Plain `pip install -e .` (or `uv pip install -e .`) skips the pin and may
silently replace a ROCm/CUDA `torch` build with the PyPI default.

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

## Multi-Agent Orchestration

Run-scoped multi-Agent orchestration is available behind `AGENT_MULTI_AGENT_ORCHESTRATION_ENABLED` and is disabled by default. When enabled, the Planner can decompose a request into a validated task DAG; registered Task Agents execute independent tasks concurrently, dependent tasks consume structured upstream results, and the Orchestrator aggregates one final Run answer. Pending approvals and client execution resume only their matching task.

The feature uses the existing Agent Registry, LLM budget, tool authorization, PermissionManager, HITL, MCP lifecycle, Conversation Service and Run persistence. It does not create child Sessions or independent top-level Runs. Configure task, concurrency, replan, deadline and tool-call limits in `.env.example`.

See [Multi-Agent Orchestration](docs/multi-agent-orchestration.md) for lifecycle, state mapping, recovery, event APIs, security boundaries, configuration and rollout procedures. Task status and events are available at `GET /v1/agents/runs/{run_id}/tasks`, `GET /v1/agents/runs/{run_id}/events` and `GET /v1/agents/runs/{run_id}/events/stream`.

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
  "start_agent": "qa",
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
   `bash scripts/install.sh` or `EXTRAS=tts,quantization bash scripts/install.sh`
   (writes a temp constraints file, runs
   `pip install -c <tmp> -e ".[...]"`, then re-verifies the pinned versions
   with `check_torch_build.py --expect <tmp>`).

`scripts/setup_styletts2.sh` uses the same constraints generator, so TTS extras
cannot silently upgrade torch either. CI applies the same constraint file.

and `python scripts/todo_guard.py --check` (checked TODO references resolve).
The CI job additionally asserts those referenced tests are green in the JUnit report.
