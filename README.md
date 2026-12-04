# PLE custom OpenAI harness

This repository starts from the PLE benchmark's `sample_submissions/custom-openai` harness. It keeps the proven agent loop, task tools, MCP support, context compaction, retries, and deadline handling, and adds a provider router for native Anthropic and Gemini APIs alongside the existing OpenAI-compatible client.

```text
serve.py                 WebSocket task entrypoint and agent orchestration
taskbridge.py            PLE task protocol and container-tool transport
config.py                Model/provider selection from kit environment values
providers/
  anthropic.py           Claude Messages API, signed-thinking replay, caching
  gemini.py              Gemini generateContent, function tools and signatures
  common.py              Shared provider response and error normalization
hf_stream.py             Optional Hugging Face dataset record streaming
submission.yaml          Competition model and container commands
requirements.txt         Core harness dependencies
requirements-hf.txt      Optional Hugging Face datasets dependency
Dockerfile               Docker image for local harness testing
docker-compose.yml       Docker Compose for harness + MCP servers
test_local.py            Local test script for Docker-based testing
ple-harness-research.ipynb
                          API inference and optional Kaggle-to-VM PLE evaluation
ple-kaggle-vm-runner.ipynb
                          Standalone Kaggle SSH controller for Docker/PLE evaluation
Makefile                 Common Docker operations
MCP_GUIDE.md             MCP access and integration guide
.env.example             Example environment variables
```

`taskbridge.py` remains the isolated PLE task-protocol layer; the optional
`hf_stream.py` utility is separate and does not change how evaluation tasks are
received. It yields Hugging Face dataset records incrementally:

```python
from hf_stream import stream_dataset

for row in stream_dataset("organization/dataset", split="train"):
    process(row)
```

Set `HF_TOKEN` in the environment to access gated or private datasets, or pass
`token=` to `stream_dataset`. Public datasets can be read without a token.
Install the optional dependency with `pip install -r requirements-hf.txt`;
standard harness installs do not include the Hugging Face datasets package.

## Set up the benchmark

Run evaluation in **WSL 2**, with both repositories stored in the Linux filesystem (for example, under `~/src`), not under `/mnt/c`. The PLE kit requires Docker, `uv`, Harbor 0.20.0 with WebSocket support, and access to its gated Hugging Face dev dataset.

```bash
mkdir -p ~/src
cd ~/src
git clone https://github.com/google-research/ple.git
# Clone this submission repository here once it is pushed to your GitHub account.
git clone <your-submission-repository-url> ple-custom-openai

uv tool install harbor==0.20.0 --with websockets
cd ~/src/ple
```

Accept access to [`google/physical-engineerings-last-exam`](https://huggingface.co/datasets/google/physical-engineerings-last-exam) and configure a Hugging Face read token if prompted. For `google-cloud` models, authenticate to Google Cloud and start the PLE model proxy as described in [`docs/models.md`](https://github.com/google-research/ple/blob/main/docs/models.md#running-google-cloud-models-on-your-machine). Put `MODEL_PROXY_URL`, `MODEL_PROXY_KEY`, and `HF_TOKEN` in an env file outside the submission repository (for example `~/src/local.env`); never commit credentials.

The current `submission.yaml` selects `google-cloud/gpt-oss-120b`, which is eligible for competition submissions. To see the current supported model IDs, run `uv run python -m kit models` from the PLE repository. Local model identifiers such as `openai/<model>`, `anthropic/<model>`, `gemini/<model>`, and `openai-compatible/<model>` are useful for development, but only supported `google-cloud/<id>` models are eligible for submission.

The kit passes model settings into the container; the harness does not read a repository `.env` file. Keep credentials in an external env file used with `--env-file`. To try another local provider, temporarily set its `model_api` in `submission.yaml` and use the matching key variable (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, or `MODEL_API_KEY` for OpenAI-compatible services). Restore a supported `google-cloud/<id>` entry before final evaluation. Do not commit keys or put them in `submission.yaml`.

For host-mode debugging with NVIDIA NIM, set `model_api` to an `openai-compatible/<model>` identifier. `MODEL_BASE_URL` or `OPENAI_BASE_URL` takes precedence; otherwise, `NVIDIA_BASE_URL` is used, or NIM's `https://integrate.api.nvidia.com/v1` default when the external local key file contains `NVIDIA_KEY`. If `MODEL_API_KEY` and `OPENAI_API_KEY` are unset, `config.py` can read `NVIDIA_KEY` from `~/.config/ple/key.json` (or the path in `PLE_LOCAL_KEYS_FILE`). Keep that file outside the repository. This fallback is for local host runs; `kit check` and `eval/run.py` run the harness in a container, so pass `MODEL_API_KEY` through an external `--env-file` instead. Set `HF_TOKEN` in the host environment for access to the gated development dataset.

## Validate and iterate

Set `ENTRY` to the path of this repository in WSL. Run these commands from `~/src/ple`:

```bash
ENTRY=~/src/ple-custom-openai
uv run python -m kit validate "$ENTRY"
uv run python -m kit check "$ENTRY" --env-file ~/src/local.env
```

`kit check` builds the entry, starts it in Docker, runs smoke checks (including cancellation), and checks its artifacts. Use `--rebuild` after changing build/install configuration. For build or runtime failures, inspect the kit's cache under `~/.cache/pele/`.

The adapter is selected from `MODEL_API`: Anthropic-prefixed models and `google-cloud/claude-*` use Anthropic Messages; Gemini-prefixed models and `google-cloud/gemini-*` use Gemini's native API; OpenAI, OpenAI-compatible, and other Google Cloud models use the existing OpenAI Chat Completions/Responses path. Keep the provider's native key and base URL in the kit-provided environment. The native adapters preserve signed Claude thinking and Gemini thought signatures across tool turns, and normalize usage and retryable API errors for the shared agent loop.

The agent can execute up to eight tool calls concurrently while preserving their response order. It retains a pinned deliverable/facts checklist across compaction, nudges repeated failing tool calls to change strategy, and—when more than four minutes remain beyond the wrap-up margin—runs a deterministic file-format audit followed by a fresh-context review and one possible repair pass.

Then run one known task at a time before attempting the full set:

```bash
uv run python eval/run.py "$ENTRY" --env-file ~/src/local.env --tasks data-center-site-model
uv run python eval/run.py "$ENTRY" --env-file ~/src/local.env --tasks engineers-estimate-check
```

The first is programmatically graded; the second is rubric-graded and needs a judge. Configure `JUDGE_BASE_URL`/`JUDGE_API_KEY` in the external env file, or use the model proxy as the judge. Re-grade judge failures without repeating agent work with `uv run python eval/run.py --regrade runs/<run-name> --env-file ~/src/local.env`.

After representative tasks work, run the full dev set with `uv run python eval/run.py "$ENTRY" --env-file ~/src/local.env`. This can take substantial time and compute; `eval/README.md` documents resource requirements and options such as `--trials`. Check exported files with `uv run python -m kit artifacts "$ENTRY"` and optionally run offline grading with `uv run python eval/run.py --artifacts "$ENTRY" --env-file ~/src/local.env`.

Commit the final harness and generated `artifacts/` together. Re-run `uv run python -m kit check "$ENTRY" --env-file ~/src/local.env`; only a clean check using a supported `google-cloud/<id>` model can report **ready to submit**.

## Before changing the harness

- Keep all API credentials out of `submission.yaml`, the repository, and generated artifacts. The sample `.gitignore` excludes `*.env`.
- Preserve the protocol behavior in `taskbridge.py` and the `serve.py` completion/cancellation handling.
- Stream model output, respect `limits.agent_timeout_sec`, and avoid retrying invalid (`400`) requests. The sample already implements streaming, retries, and context management.
- Use only tools that execute inside the task container; provider-hosted tools are not allowed by the competition rules.
- Read the current PLE [`evaluation guide`](https://github.com/google-research/ple/blob/main/eval/README.md), [`model guide`](https://github.com/google-research/ple/blob/main/docs/models.md), and [`artifact rules`](https://github.com/google-research/ple/blob/main/docs/artifacts.md) before changing evaluation or submission assumptions.

## Local Development with Docker

This repository includes Docker support for local testing without the full PLE kit:

### Quick Start

```bash
# Copy environment template and configure
cp .env.example .env
# Edit .env with your MODEL_BASE_URL and MODEL_API_KEY

# Build and start harness
make build
make up

# Run a test task
make test

# View logs
make logs

# Stop when done
make down
```

### Using MCP Servers Locally

The harness supports MCP (Model Context Protocol) servers through the PLE task protocol. See [MCP_GUIDE.md](MCP_GUIDE.md) for details.

To add MCP servers for local testing, uncomment and configure them in `docker-compose.yml`:

```yaml
services:
  mcp-openproject:
    image: ghcr.io/openproject/mcp:latest
    environment:
      - OPENPROJECT_URL=http://host.docker.internal:8080
      - OPENPROJECT_API_KEY=${OPENPROJECT_API_KEY}
    networks:
      - ple-network
```

Then start with:
```bash
docker compose up -d mcp-openproject
make up
```

### Running PLE evaluation from Kaggle

Kaggle should act as an SSH controller, not as the Docker host. The
The `ple-harness-research.ipynb` and `ple-kaggle-vm-runner.ipynb` notebooks
run Docker, Harbor, `kit check`, and `eval/run.py` on a Linux VM you control,
then pull run outputs back to `/kaggle/working`. This keeps Docker Compose networking, dynamic localhost
ports, and host-path mounts on the same machine; setting `DOCKER_HOST=ssh://...`
in Kaggle does not make those VM-local ports or paths local to Kaggle.

Provision the VM with Docker Engine and Compose v2, `uv`, Harbor 0.20.0 with
WebSocket support, `git`, `tmux`, and the PLE repository. Configure Kaggle
Secrets for `VM_HOST`, `VM_USER`, `VM_SSH_KEY`, `VM_KNOWN_HOSTS`, `HF_TOKEN`,
`MODEL_PROXY_URL`, and `MODEL_PROXY_KEY`. Add `JUDGE_BASE_URL` and
`JUDGE_API_KEY` when needed. `VM_KNOWN_HOSTS` must contain the VM's
independently verified host-key entry; the notebook enforces strict host-key
checking. Use a dedicated, least-privilege SSH account and do not expose the
Docker socket or daemon to the public internet.

Set the repository URL and pushed ref in the notebook, then run its preflight,
`kit check`, and pilot cells in order. The full evaluation cell is opt-in and
only launches after a successful pilot; it omits `--tasks` to run the full dev
set through `eval/run.py`. Optional cells also support
`eval/run.py --regrade` for an existing run and `eval/run.py --artifacts` for
official artifact grading. Jobs run in detached `tmux` sessions so they
survive Kaggle disconnects. The env file is transferred with mode 600 outside
the git checkouts, and `kit artifacts` runs on the VM before retrieval.
Kaggle Internet access must be enabled for SSH and repository access. This
workflow does not make Kaggle's direct notebook MCP attempts reachable; it runs
the official evaluator and its task containers on the VM instead. A direct
Kaggle run that reports “inference only” is not an official PLEBench grade;
use the `eval/run.py` cells for official checks and grading.

### Running Tests

```bash
# Basic test
python test_local.py --task "List files in /app"

# Custom model
python test_local.py --task "Your task" --model "openai-compatible/gpt-4o" --base-url "https://api.openai.com/v1" --api-key "sk-..."

# Keep containers running for debugging
python test_local.py --task "Your task" --no-cleanup
```
