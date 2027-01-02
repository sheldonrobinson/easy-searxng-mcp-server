# Local(Hosted) SearXNG MCP Server



<!-- mcp-name: io.github.sheldonrobinson/easy-searxng-mcp-server -->



This project implements an MCP (Model Context Protocol) server for SearXNG integration,

providing web search functionality for AI agents.



## Purpose



This server is developed to serve as a dedicated, open, and reliable metasearch

solution for AI agents. Its goal is to provide a strong, high-quality search

backend that can replace or supplement commercial search APIs like Tavily, Bing

Search, and Brave Search.



## Features



- **MCP Compliance**: Implements the MCP protocol for search operations.

- **SearXNG Integration**: Uses the `searxng` Python library to interact with

  SearXNG instances.

- **Dual Search Methods**:

  - `search`: Basic search via SearXNG client.

  - `web_search`: Full-featured web search with categories, engines, language,

    time range, safe search, and result limits.

- **LLM Search Adapter**: Provides a Tavily-compatible interface plus

  unified search capabilities (search, extract, answer, videos, images,

  places, news) using SearXNG as the backend fallback (`SearXAdapter`).

- **Web Content Extraction**: Uses Trafilatura for HTML article extraction and

  optional Xberg document-intelligence conversion for supported documents and HTML fallback.

- **Smart VectorRAG Reranking**: Optional `--smart` semantic reranking with

  local CTranslate2 Hugging Face models or OpenAI-compatible embeddings.

- **OpenAI Inference Provider**: LLM-assisted features (crawl, map, research,

  highlights, legal) use OpenAI Chat Completions (default model

  `gpt-6-luna`) when `OPENAI_API_KEY` is set and usable, otherwise the local

  CTranslate2 model; see `INFERENCE_PROVIDER`.

- **Embedded SearXNG**: Optional embedded local SearXNG web app via

  `--embedded` — starts SearXNG in-process (background thread) and connects

  through `HttpSearchAdapter` on localhost. No separate server required.

- **Dual Transport Support**:

  - **stdio**: MCP over Standard Input/Output (default).

  - **streamable-http**: MCP over Streamable HTTP (Starlette + uvicorn).

- **PEP 8 compliant**: Code follows Python's style guide.

- **RealPython Project Layout**: Source code is organised under the `src`

  directory.



## Directory Structure



```

easy-searxng-mcp-server/

├── src/

│   ├── __init__.py

│   ├── main.py                 # Core server implementation

│   ├── common/

│   │   ├── __init__.py

│   │   └── config.py           # Configuration and logging

│   ├── shared/

│   │   ├── __init__.py

│   │   └── types.py            # Shared data types (TavilyResult, etc.)

│   ├── llm_search/

│   │   ├── __init__.py

│   │   ├── adapter.py          # LLM search adapter (SearXNG backend)

│   │   └── settings/

│   │       ├── __init__.py

│   │       └── tavily_defaults.yml

│   ├── runner/

│   │   ├── __init__.py

│   │   ├── simplexng.py        # Embedded SearXNG server

│   │   └── settings/

│   │       ├── __init__.py

│   │       └── settings_template.yml

│   └── mcp_server/

│       ├── __init__.py

│       └── server.py           # MCP server with web_search tool

├── pyproject.toml              # Project configuration and dependencies

├── server_entry.sh             # Entry script

└── README.md                   # This file

```



## Usage



### Via uvx (recommended)



```bash

uvx --from easy-searxng-mcp-server easy-searxng-mcp-server [OPTIONS]

```



### Direct execution from source



```bash

cd <path-to-source>

./server_entry.sh [OPTIONS]

```



### Supported Options



| Flag | Description |

| :--- | :--- |

| `--version` | Print the package version and exit. The version is also included in `-h`/`--help` output. |

| `--transport` | MCP transport: `stdio` (default) or `streamable-http`. |

| `--embedded` | Start the SearXNG web app in-process on localhost, then connect via HttpSearchAdapter. No separate server required. |

| `--http` | Connect to a remote SearXNG instance via HTTP (requires `--searxng-url` or `SEARXNG_URL` env var; defaults to `https://searx.party/`). |

| `--searxng-url` | URL of the remote SearXNG instance (e.g., `http://127.0.0.1:11888`; default: `https://searx.party/`), or `auto` to select an instance automatically (see below). Comma-separated list of URLs builds a fallback / load-balancing pool. |
| `--searxng-top-n` | Maximum number of SearXNG instances in the fallback / load-balancing pool (default: 3, or `SEARXNG_TOP_N` env var). Queries are round-robined across the pool and failed instances are skipped on HTTP 429 / bot-limiter / service-denial errors. |

| `PROFILE` | Preset profile (lite/pro/ultra/cloud) that sets embedding model, ASR model, diarization segmentation, embedding dimension, and inference model. Default: lite. Overridden by individual CLI options. |
| `--host` | Host to bind for streamable-http transport (default: 127.0.0.1). |

| `--port` | Port to bind for streamable-http transport (default: 8000). |

| `--sxng-port` | Port for embedded SearXNG server (default: 11888). |

| `--sxng-host` | Host for embedded SearXNG server (default: 127.0.0.1). |

| `--profile` | Select a preset profile (lite/pro/ultra/cloud) that configures embedding, ASR, diarization, and inference models together. The `cloud` profile configures OpenAI inference + Jina embeddings + cloud STT (no local models). Default: lite. Overrides individual model options and env vars. |
| `--inference-model` | Consolidated inference model (env: INFERENCE_MODEL): the OpenAI model id for the OpenAI provider, or the Hugging Face repo of the local CTranslate2 model (default repo: `jncraton/SmolLM2-135M-Instruct-ct2-int8`; default OpenAI model: `gpt-6-luna`). Under `--inference-provider=auto` the value is applied to whichever backend wins the probe. (Legacy `OPENAI_INFERENCE_MODEL` / `--openai-inference-model` are no longer read.) |

| `--inference-model-dir` | Local directory holding the inference model files; overrides the repo (env: INFERENCE_MODEL_DIR). |
| `--inference-device` | Device for inference model (default: auto; env: INFERENCE_DEVICE). `auto` selects CUDA when usable and falls back to CPU (with a stderr warning) when the CUDA 12 runtime libraries are missing. |
| `--inference-compute-type` | Compute type for inference model (default: auto; env: INFERENCE_COMPUTE_TYPE). |

| `--inference-provider` | Inference backend for LLM-assisted features: `auto` (default; OpenAI when `OPENAI_API_KEY` is set and usable, otherwise local), `openai`, or `local` (env: INFERENCE_PROVIDER). |

| `--openai-base-url` | Base URL for the OpenAI API (env: OPENAI_BASE_URL; default: https://api.openai.com/v1). Shared by the OpenAI inference provider and the `EMBEDDINGS_URL=openai` embeddings alias (`{base}/embeddings`). |
| `--smart` | Enable VectorRAG reranking with local CTranslate2 embeddings, or remote embeddings when a URL is configured. |

| `--enable-bypass` | Enable automatic Anubis anti-bot challenge solving. When an Anubis-protected instance is encountered, the server attempts to solve the proof-of-work challenge and retries the request. Requires `pwsolve` (Windows) or `libanubis-solver` (Linux/macOS), with an inline Python fallback. Disabled by default. |

| `--embeddings-url` | OpenAI-compatible embeddings endpoint URL (e.g. `https://api.jina.ai/v1/embeddings`). Use `openai` for the OpenAI-compatible endpoint derived from `OPENAI_BASE_URL` (`{OPENAI_BASE_URL}/embeddings`; default `https://api.openai.com/v1/embeddings`). Env var: `EMBEDDINGS_URL` (`openai` aliases the endpoint derived from `OPENAI_BASE_URL`). Bearer token: an explicitly configured full-URL endpoint requires `JINA_API_KEY` (the OpenAI key is never sent to it); the `openai` alias and the built-in default use `JINA_API_KEY` when set (a separate token for embeddings), else `OPENAI_API_KEY`. When unset: the OpenAI-compatible endpoint when the inference provider is OpenAI, otherwise local CTranslate2. |

| `--embeddings-model` | Remote model name (e.g. `jina-embeddings-v5.1-omni-nano`) or local pre-converted CTranslate2 Hugging Face slug. |

| `--embeddings-dim` | Requested/expected embedding dimension (default: 384). |



> Note: `--embedded` is the recommended way to run locally. It starts the

> SearXNG web app in-process and connects automatically. Using

> `--searxng-url=http://127.0.0.1:11888` achieves the same result

> but requires you to start the SearXNG server separately.



### Remote SearXNG requirements



A remote instance must permit automated search requests. The client prefers

JSON output and also supports results rendered with SearXNG's simple HTML

theme. If an instance rejects JSON with SearXNG's standard `403 Forbidden`

response because JSON is disabled, the client retries once as an equivalent

browser-style HTML search. To enable JSON explicitly, use:



```yaml

search:

  formats:

    - html

    - json

```



The MCP `safe_search` argument is forwarded to SearXNG as `safesearch`.

Browser access alone does not guarantee unattended access: Anubis or similar

anti-bot systems can return an HTML challenge with HTTP 200, and a

rate-limited instance can return HTTP 429 or silently redirect `/search` to

the instance homepage (which the client detects and reports as rate

limiting). Automatic Anubis challenge solving is disabled by

default; pass `enable-bypass` to opt in. When enabled and the client detects an

Anubis challenge, it attempts to solve it locally and retries the request with

the resulting cookie.

The solver is platform-native: `pwsolve` on Windows and `libanubis-solver` on

Linux and macOS accelerate the proof-of-work step, with a small dependency-free

inline nibble-PoW flow as a fallback. If the challenge cannot be solved or the

retry still returns the challenge, the error message explains the instance blocks

unattended access. Rate-limited (HTTP 429) requests are never retried. Choose

an instance that permits automated access or use `--embedded`.



### Automatic instance selection (`--searxng-url auto`)



Pass `--searxng-url auto` (or set `SEARXNG_URL=auto`) to let the server pick a

SearXNG instance for you:



1. **Local first.** If a SearXNG server answers on the default runner port

   (`http://127.0.0.1:11888` or `http://localhost:11888`), it is used and the

   public registry is never consulted.

2. **Remote selection from https://searx.space/.** The public instance registry

   (`searx.space/data/instances.json`, cached for one hour) is filtered and

   ranked, and candidates are probed in rank order until one conforms:



   - **Accessible.** A fast `GET /healthz` pre-check rules out dead hosts, then

     a real `search?q=...` probe (JSON first, HTML `theme=simple` fallback)

     must return actual results.

   - **Conforming to the passed options.** Anubis-protected instances are only

     eligible when `--enable-bypass` is passed; instances gated by other

     captchas (quick-check, Portico) are never eligible.

   - **Same region.** Your region is resolved from system settings first — on

     Windows the `DeviceRegion` GeoID under

     `HKLM\SOFTWARE\Microsoft\Windows\CurrentVersion\Control Panel` (converted

     to an ISO-3166 country code with `GetGeoInfoW`), elsewhere your timezone —

     with a public IP geolocation service only as a fallback. Instance

     countries come from their registry IPs.

   - **Best quality, then closest.** Remaining candidates are ranked by the

     registry quality grade (`http.grade`), then measured TCP-connect latency,

     then the registry's median search timing and score.



Selection runs in the background after the MCP transport starts, so the

handshake completes immediately instead of waiting on registry fetches and

instance probing. Early searches wait for the selection to finish; if no

instance conforms (for example, every same-region host requires Anubis

bypass but `--enable-bypass` was not passed), the first search fails with an

error explaining the conformance options.



Example:



```

easy-searxng-mcp-server --searxng-url auto --enable-bypass

```



### VectorRAG (Optional)



Pass `--smart` to rerank search results by semantic similarity using zvec.

Install the `embeddings` extra (or the `all` extra for every optional feature):



```bash

uvx --from "easy-searxng-mcp-server[embeddings]" easy-searxng-mcp-server --embedded --smart

```



Without `EMBEDDINGS_URL`, the embeddings backend depends on the inference

provider: when the effective inference backend is OpenAI, the

OpenAI-compatible endpoint derived from `OPENAI_BASE_URL` (or the default

OpenAI API) is used with `OPENAI_API_KEY`; otherwise smart mode uses a

local CTranslate2 encoder. The

default is `keisuke-miyako/all-MiniLM-L12-v2-ct2-int8`; override it with a

Hugging Face slug for any compatible, pre-converted encoder repository that

includes its tokenizer files. The model is downloaded into the Hugging Face

cache on first use, so initial use requires network access unless it is already

cached. Runtime model conversion and PyTorch are not required.



Examples of compatible 384-dimensional models include:



- `keisuke-miyako/all-MiniLM-L12-v2-ct2-int8` (mean pooling)

- `jncraton/bge-small-en-ct2-int8` (CLS pooling)

- `jncraton/granite-embedding-107m-multilingual-ct2-int8` (CLS pooling)



`EMBEDDINGS_POOLING=auto` recognizes those families. Set it to `mean` or `cls`

for another model when needed. Local vectors are L2-normalized. A local model's

actual output size must match `EMBEDDINGS_DIM` (384 by default).



| Env Var | Default | Description |

| :--- | :--- | :--- |

| `EMBEDDINGS_URL` | unset (local CTranslate2; the OpenAI-compatible endpoint when the inference provider is OpenAI) | OpenAI-compatible embeddings endpoint for reranking; a full `/embeddings` URL is used as-is (e.g. `https://api.jina.ai/v1/embeddings` with `JINA_API_KEY`), otherwise the client appends `/embeddings`; `openai` resolves to `{OPENAI_BASE_URL}/embeddings` (default `https://api.openai.com/v1/embeddings`); uses `JINA_API_KEY` as Bearer token for an explicitly configured full-URL endpoint (required; the OpenAI key is never sent to it); the `openai` alias and the built-in default use `JINA_API_KEY` when set, else `OPENAI_API_KEY` |
| `JINA_API_KEY` | unset | Bearer token for an explicitly configured full-URL embeddings endpoint (required; e.g. the Jina endpoint); also used for the `openai` alias and the built-in default when set (a separate token for embeddings) |

| `EMBEDDINGS_MODEL` | `keisuke-miyako/all-MiniLM-L12-v2-ct2-int8` locally; server-selected remotely | Remote model name (any model the endpoint serves, e.g. `jina-embeddings-v5.1-omni-nano`) or local pre-converted Hugging Face slug |

| `EMBEDDINGS_DIM` | `384` | Remote requested dimension or local required output dimension |

| `EMBEDDINGS_POOLING` | `auto` | Local pooling: `auto`, `mean`, or `cls` |

| `OPENAI_API_KEY` | empty string | Bearer token for the OpenAI inference provider and for OpenAI-compatible embeddings (the `openai` alias and the built-in default) when `JINA_API_KEY` is unset; enables the OpenAI inference provider (default model `gpt-6-luna`) for LLM-assisted features when usable |

| `RERANK_TOP_K` | `5` | Number of top results after reranking |



Remote OpenAI example:



```bash

export EMBEDDINGS_URL=openai

export EMBEDDINGS_MODEL=text-embedding-3-small

export OPENAI_API_KEY=your-api-key

uvx --from "easy-searxng-mcp-server[embeddings]" easy-searxng-mcp-server --embedded --smart

```



The `openai` alias resolves to `{OPENAI_BASE_URL}/embeddings` and uses the

same `OPENAI_BASE_URL` and `OPENAI_API_KEY` as the OpenAI inference provider

(`INFERENCE_PROVIDER=openai`, or `auto` with a usable key), so one gateway

and one key serve both embeddings and LLM-assisted features. For a gateway:



```bash

export OPENAI_BASE_URL=http://localhost:8080/v1

export OPENAI_API_KEY=your-api-key

export EMBEDDINGS_URL=openai

export EMBEDDINGS_MODEL=text-embedding-3-small

# Inference provider (model for the gateway's chat endpoint):

export INFERENCE_PROVIDER=openai

export INFERENCE_MODEL=gpt-6-luna

```



Note the official OpenAI embeddings API requires `EMBEDDINGS_MODEL` (it has

no server-side default); pass e.g. `text-embedding-3-small`.


Jina embeddings (preferred remote path):


```bash

export EMBEDDINGS_URL=https://api.jina.ai/v1/embeddings

export JINA_API_KEY=your-jina-api-key

export EMBEDDINGS_MODEL=jina-embeddings-v5.1-omni-nano

export EMBEDDINGS_DIM=768

```


`JINA_API_KEY` is used as the bearer token (required; the

OpenAI key is never sent to a custom endpoint) for an explicitly

configured full-URL endpoint; endpoint resolution order is config/CLI

> `EMBEDDINGS_URL` (including the `openai` alias) > the OpenAI-compatible

endpoint derived from `OPENAI_BASE_URL` (or the default OpenAI API) when

the effective inference backend is OpenAI > local CTranslate2. The

bearer token follows the endpoint: an explicitly configured

full-URL endpoint requires `JINA_API_KEY` (the OpenAI key is never sent

to it); the `openai` alias and the built-in default use `JINA_API_KEY`

when set (a separate token for embeddings), else `OPENAI_API_KEY`.

Jina's `/v1/embeddings` API is OpenAI-compatible, so no other

configuration is required.

or as a one-command profile (no local models at all):

```bash

export OPENAI_API_KEY=sk-proj-xxxx

export JINA_API_KEY=jina_xxxx

uvx easy-searxng-mcp-server --profile cloud

```


or set `PROFILE=cloud`. The `cloud` profile presets `INFERENCE_PROVIDER=openai`, `INFERENCE_MODEL=gpt-6-luna`, `EMBEDDINGS_URL=https://api.jina.ai/v1/embeddings`, `EMBEDDINGS_MODEL=jina-embeddings-v5.1-omni-nano`, `EMBEDDINGS_DIM=768`, and `ASR_PROVIDER=openai`; provider keys stay in the environment (`OPENAI_API_KEY`, `JINA_API_KEY` - required for the profile's Jina embeddings endpoint - plus the STT keys) - the profile bakes no secrets, and the post-install script skips model downloads for `cloud`. See [Cloud speech-to-text](#cloud-speech-to-text-asr_provider).



For another OpenAI-compatible server, either a base URL or a full embeddings

path works; the client does not append `/embeddings` twice:



```bash

export EMBEDDINGS_URL=http://localhost:8080/v1

export EMBEDDINGS_MODEL=text-embedding-3-small

uvx --from "easy-searxng-mcp-server[embeddings]" easy-searxng-mcp-server --embedded --smart

```



For compatibility with earlier releases, configuring `EMBEDDINGS_URL` also

enables remote reranking without `--smart`. Local reranking requires `--smart`.

If embedding or reranking fails, the adapter logs a warning and returns the

original SearXNG ranking.



### Examples



**Embedded SearXNG with stdio transport (recommended for local use):**

```bash

./server_entry.sh --embedded --transport stdio

```

Then enter MCP requests in JSON format:

```json

{"method": "search", "query": "python programming"}

```



**Embedded SearXNG with streamable-http transport:**

```bash

./server_entry.sh --embedded --transport streamable-http --host 127.0.0.1 --port 8000

```

MCP endpoint: `http://127.0.0.1:8000/mcp`



**Web Search with parameters:**

```json

{

  "method": "web_search",

  "query": "artificial intelligence",

  "categories": ["general", "news"],

  "engines": ["google", "bing", "duckduckgo"],

  "language": "en",

  "max_results": 10,

  "time_range": "week",

  "safe_search": 1

}

```



**Remote Mode with streamable-http:**

```bash

export SEARXNG_URL="http://your-searxng-instance:8080"

./server_entry.sh --transport streamable-http --host 0.0.0.0 --port 8000

```



Or with explicit URL:

```bash

./server_entry.sh --searxng-url "http://your-searxng-instance:8080" --transport streamable-http

```



### Environment Variables



| Variable | Description |

| :--- | :--- |

| `SEARXNG_URL` | URL of the remote SearXNG instance (default: `https://searx.party/`). Comma-separated list builds a fallback / load-balancing pool. |
| `SEARXNG_TOP_N` | Maximum pool size for SearXNG instances (default: 3). CLI flag `--searxng-top-n` overrides. |

| `TAVILY_API_KEY` | Tavily API key for unified search API |

| `BRAVE_API_KEY` | Brave Search API key for unified search API |

| `EXA_API_KEY` | Exa API key for unified search API |

| `TAVILY_TIMEOUT` | SearX adapter (Tavily-compatible) HTTP timeout (default: 10). |

| `TAVILY_USER_AGENT` | User agent for SearX adapter (Tavily-compatible). |

| `TAVILY_MAX_RESULTS` | Max results for SearX adapter (Tavily-compatible) (default: 10). |

| `TAVILY_CONTENT_LENGTH` | Content length for SearX adapter (Tavily-compatible) (default: 2500). |

| `INFERENCE_MODEL` | unset | Consolidated inference model; interpreted per active backend (OpenAI model id, or local CTranslate2 Hugging Face repo slug). Legacy `OPENAI_INFERENCE_MODEL` is no longer read; set `INFERENCE_MODEL`. |

| `INFERENCE_MODEL_DIR` | Local directory for cached inference model. |
| `INFERENCE_DEVICE` | Device for inference model (default: `auto`; falls back to CPU when the CUDA 12 runtime is missing). |
| `INFERENCE_COMPUTE_TYPE` | Compute type for inference model (default: `auto`). |

| `INFERENCE_PROVIDER` | `auto` | Inference backend for LLM-assisted features: `auto` (OpenAI when `OPENAI_API_KEY` is set and usable, otherwise local), `openai` (force OpenAI), `local` (force local CTranslate2). |

| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | Base URL shared by the OpenAI inference provider and the `EMBEDDINGS_URL=openai` alias (useful for OpenAI-compatible gateways). |
| `OPENAI_USER_AGENT` | Chrome browser UA | `User-Agent` sent to the OpenAI-compatible endpoint (inference and embeddings); override if your gateway or WAF requires a different signature. |

| `ASR_PROVIDER` | unset | Speech-to-text backend: `lite`/`pro`/`ultra` force the sherpa-onnx ASR preset of that profile, `local` is an alias for the `pro` preset, `openai`/`elevenlabs`/`rewind`/`openrouter` select a cloud STT provider (uploads the file instead of running a local model). Unset keeps the classic profile/environment resolution. CLI: `--asr-provider`. |

| `ASR_MODEL` | provider default / preset repo | Interpreted per active backend: for cloud providers (`ASR_PROVIDER=openai|elevenlabs|rewind|openrouter`), the model id (`gpt-transcribe` / `scribe_v2` / `fish-audio/transcribe-2-pro:free`; rewind takes no model); for local backends (`ASR_PROVIDER=local|lite|pro|ultra`), a Hugging Face repo slug (default: `csukuangfj2/sherpa-onnx-x-asr-zipformer-transducer-zh-en-punct-int8-2026-06-03`). Legacy `SHERPA_ASR_MODEL_REPO` is no longer read. CLI: `--asr-model`. |

| `STT_TRANSCRIBE_URL` | provider default | Endpoint override for cloud STT; used as-is. `openai` with a custom URL requires `STT_API_KEY` (the OpenAI key is never sent to a custom endpoint); `openai` aliases the default transcription endpoint. When `STT_API_KEY` is set, it is used for the default/openai-alias endpoint (a separate token for transcription). CLI: `--stt-transcribe-url`. |

| `STT_API_KEY` | unset | Cross-cutting override for the cloud STT credential. `openai`: required with a custom `STT_TRANSCRIBE_URL`; used for the default/openai-alias endpoint when set (a separate token for transcription), else `OPENAI_API_KEY`. `elevenlabs`/`rewind`/`openrouter`: used when set, else the provider's own key. Never sent to the OpenAI chat endpoint. Local backends need no key. |

| `ELEVENLABS_API_KEY` | unset | Bearer token (`xi-api-key` header) for `ASR_PROVIDER=elevenlabs`. Never used for any other provider. |

| `REWIND_API_KEY` | unset | Bearer token for `ASR_PROVIDER=rewind`. Never used for any other provider. |

| `OPENROUTER_API_KEY` | unset | Bearer token for `ASR_PROVIDER=openrouter`. Never used for any other provider. |



> When a profile is selected (default: `lite`), the profile's inference model

> overrides these variables unless the matching CLI option is given explicitly

> (precedence: CLI > profile > environment > built-in default).



### Unified Search API (Tavily / Brave / Exa)



The server exposes a generic, provider-agnostic search API that consolidates

equivalent functionality across [Tavily](https://tavily.com/),

[Brave Search](https://brave.com/search/api/), and [Exa](https://exa.ai/).

Similar endpoints are unified under a single MCP tool, with automatic provider

selection based on configured API keys.



#### Provider environment variables



| Variable | Provider | Description |

| :--- | :--- | :--- |

| `TAVILY_API_KEY` | Tavily | API key for Tavily search/extract/crawl/map/research |

| `BRAVE_API_KEY` | Brave Search | API key for Brave search/answers/llm-context/videos/images/places/news |

| `EXA_API_KEY` | Exa | API key for Exa search/contents/answer/deep-search/highlights/news/legal |



Set at least one of these to enable the corresponding provider. When multiple

keys are configured, the router auto-selects the first available provider that

supports the requested operation. Pass `provider` in the tool arguments to force

a specific backend.



#### Unified MCP tools



| Tool | Consolidates | Providers | Required params |

| :--- | :--- | :--- | :--- |

| `unified_search` | Tavily.search / Brave.search / Exa.search | tavily, brave, exa | `query` |

| `unified_extract` | Tavily.extract / Exa.contents | tavily, exa | `urls` |

| `unified_answer` | Brave.answers / Exa.answer / Tavily.include_answer | brave, exa, tavily | `query` |

| `unified_crawl` | Tavily.crawl | tavily | `url` |

| `unified_map` | Tavily.map | tavily | `url` |

| `unified_videos` | Brave.videos | brave | `query` |

| `unified_images` | Brave.images | brave | `query` |

| `unified_places` | Brave.places | brave | `query` |

| `unified_research` | Tavily.research / Exa.deep-search | tavily, exa | `query` |

| `unified_research_status` | Tavily research task status | tavily | `task_id` |

| `unified_highlights` | Brave.llm-context / Exa.highlights | brave, exa | `query` or `urls` |

| `unified_news` | Brave.news / Exa.news | brave, exa | `query` |

| `unified_legal` | Exa legal & public records | exa | `query` |



#### Examples



**Unified web search (auto-selects provider):**



```json

{

  "method": "tools/call",

  "name": "unified_search",

  "arguments": {

    "query": "climate change policy 2026",

    "max_results": 10,

    "time_range": "month",

    "provider": "auto"

  }

}

```



**Force a specific provider (Tavily):**



```json

{

  "method": "tools/call",

  "name": "unified_search",

  "arguments": {

    "query": "quantum computing",

    "provider": "tavily",

    "search_depth": "advanced",

    "include_answer": true

  }

}

```



**Deep research (Tavily.research = Exa.deep-search):**



```json

{

  "method": "tools/call",

  "name": "unified_research",

  "arguments": {

    "query": "impact of AI on healthcare",

    "provider": "auto",

    "max_results": 10,

    "search_depth": "advanced"

  }

}

```



Returns a `task_id`; poll with `unified_research_status`:



```json

{

  "method": "tools/call",

  "name": "unified_research_status",

  "arguments": {

    "task_id": "task_abc123",

    "provider": "tavily"

  }

}

```



**Highlights / LLM context (Brave.llm-context = Exa.highlights):**



```json

{

  "method": "tools/call",

  "name": "unified_highlights",

  "arguments": {

    "query": "renewable energy subsidies",

    "provider": "brave",

    "max_results": 5

  }

}

```



Or provide URLs for context extraction:



```json

{

  "method": "tools/call",

  "name": "unified_highlights",

  "arguments": {

    "urls": ["https://example.com/article1", "https://example.com/article2"],

    "provider": "brave",

    "include_raw_content": true

  }

}

```



**News search (Brave.news = Exa.news):**



```json

{

  "method": "tools/call",

  "name": "unified_news",

  "arguments": {

    "query": "AI regulation",

    "provider": "exa",

    "time_range": "week",

    "max_results": 10

  }

}

```



**Legal & public records (Exa only):**



```json

{

  "method": "tools/call",

  "name": "unified_legal",

  "arguments": {

    "query": "supreme court patent ruling",

    "provider": "exa",

    "max_results": 5

  }

}

```



**Page extraction (Tavily.extract = Exa.contents):**



```json

{

  "method": "tools/call",

  "name": "unified_extract",

  "arguments": {

    "urls": ["https://example.com/page1", "https://example.com/page2"],

    "provider": "auto",

    "include_raw_content": true

  }

}

```



**Question answering (Brave.answers = Exa.answer):**



```json

{

  "method": "tools/call",

  "name": "unified_answer",

  "arguments": {

    "query": "What is the capital of France?",

    "provider": "auto",

    "max_results": 5

  }

}

```



#### Provider capability matrix



| Capability | Tavily | Brave | Exa | SearXNG (LLM-assisted) |

| :---: | :---: | :---: | :---: | :---: |

| search | YES | YES | YES | YES |

| extract / contents | YES | NO | YES | YES |

| answer | YES (include_answer) | YES | YES | YES |

| crawl | YES | NO | NO | YES (LLM) |

| map | YES | NO | NO | YES (LLM) |

| videos | NO | YES | NO | YES |

| images | NO | YES | NO | YES |

| places | NO | YES | NO | YES |

| research / deep-search | YES | NO | YES | YES (LLM) |

| research status | YES | NO | NO | YES (LLM) |

| highlights / llm-context | NO | YES | YES | YES (LLM) |

| news | NO | YES | YES | YES |

| legal & public records | NO | NO | YES | YES (LLM) |



#### Implementation notes



- **Provider auto-selection**: When `provider` is omitted or `"auto"`, the router

  selects the first available provider (by API key) that supports the requested

  operation, in the order: Tavily → Brave → Exa.

- **Exa deep-search**: Exa does not have a separate deep-search endpoint; the

  router maps `unified_research` to Exa's `/search` with `type=neural` and

  `useAutoprompt=true`, which is Exa's deep research mode.

- **Brave llm-context**: Maps to Brave's `GET /llm/context` endpoint, returning

  rich, citation-ready context for an LLM.

- **Exa legal/news**: Maps to Exa's `/search` with `type=legal` or `type=news`

  respectively.



### SearXNG LLM Assistance



SearXNG does not natively support crawl, map, research, research_status,

highlights, or legal. These capabilities are provided through LLM assistance.

The inference backend is selected once per process: when `OPENAI_API_KEY` is

set and usable, LLM assistance runs on OpenAI Chat Completions (default model

`gpt-6-luna`; see the backend selection notes below). Otherwise the local

CTranslate2-quantized inference model is used, selected per profile

(see `--profile`):


| Profile | Inference model (from profile-model-matrix) |

| :--- | :--- |

| lite | [jncraton/SmolLM2-135M-Instruct-ct2-int8](https://huggingface.co/jncraton/SmolLM2-135M-Instruct-ct2-int8) |

| pro | [jncraton/Qwen3.5-0.8B-ct2-int8](https://huggingface.co/jncraton/Qwen3.5-0.8B-ct2-int8) |

| ultra | [jncraton/Qwen3.5-4B-ct2-int8](https://huggingface.co/jncraton/Qwen3.5-4B-ct2-int8) |

| cloud | `gpt-6-luna` (OpenAI inference provider) |

**Inference backend selection**


The backend is resolved at first use, once per process (see

`INFERENCE_PROVIDER`; also `--inference-provider`):


- `auto` (default): when `OPENAI_API_KEY` is set, probe with a cached

  1-token chat-completion (`POST {OPENAI_BASE_URL}/chat/completions`

  with `max_completion_tokens=1` against `INFERENCE_MODEL`);

  on success use OpenAI, otherwise fall back to the local model with a

  stderr warning naming the probe failure. The single call validates

  authentication, model access, and the route in one shot (some

  gateways expose no single-model `/models/{model}` route), and the

  result is cached for the lifetime of the process.

- `openai`: force OpenAI. The probe still runs and a warning is logged on

  failure, but calls go to OpenAI so configuration errors surface loudly

  instead of being masked by a local fallback.

- `local`: force the local CTranslate2 model.


Override the model with `INFERENCE_MODEL` (interpreted per active backend; default `gpt-6-luna`) and

the endpoint with `OPENAI_BASE_URL` (default `https://api.openai.com/v1`;

useful for OpenAI-compatible gateways). The same `OPENAI_BASE_URL` and

`OPENAI_API_KEY` are shared with the `EMBEDDINGS_URL=openai` embeddings

path. Both paths send a browser `User-Agent` by default (override with

`OPENAI_USER_AGENT`); some gateways/WAFs ban the default library

signature. Sampling parameters are left to the

server-side model defaults unless a call site sets them explicitly. The

OpenAI path uses only the standard library; the `[llm]` extra is required

for the local fallback.



| Capability | How the inference LLM helps |

| :--- | :--- |

| crawl | Fetches pages, then LLM summarizes each page's content |

| map | Discovers site URLs, then LLM organizes them into a hierarchical sitemap |

| research | Runs multiple search angles, then LLM synthesizes findings into a report |

| research_status | Polls in-memory task store for async research progress |

| highlights | Searches/fetches content, then LLM extracts key insights with citations |

| legal | Searches legal domains, then LLM summarizes findings with case/statute citations |



Install:

```bash

pip install 'easy-searxng-mcp-server[llm]'

```



Or via uvx:

```bash

uvx --from "easy-searxng-mcp-server[llm]" easy-searxng-mcp-server

```



When the local backend is active, the model is downloaded from Hugging Face on first use and cached locally.

Set `INFERENCE_MODEL` to override the model on either backend (interpreted per active backend). All LLM-assisted

capabilities gracefully degrade (return partial results or raise

`SearchError`) if the inference model is unavailable.


> Known issues (verified 2027-01-01, through the server code path):
>
> - `jncraton/SmolLM2-135M-Instruct-ct2-int8` (lite): verified working on
>   CPU. The export ships a GPT-2-style `tokenizer.json` and a SmolLM2 chat
>   template, so the server serves it through the generic `<|im_start|>`
>   chat path: the upstream default system message is prepended and the
>   card-recommended sampling is used (`temperature=0.2, top_p=0.9`). It
>   follows short instructions and grounds answers in provided context
>   (grounded-QA prompt: `The Eiffel Tower is 330 meters tall, making it
>   the tallest structure in Paris.`), producing coherent English with
>   clean `<|im_end|>` stops. It is a 135M-parameter model: keep prompts
>   short and expect limited multi-step reasoning, and verify longer
>   answers.
> - `jncraton/Qwen3.5-4B-ct2-int8` (ultra): verified through the Qwen3.5
>   chat path (non-thinking mode, card defaults `temperature=0.7,
>   top_p=0.80, top_k=20`) on CPU (~4.2GB int8 export; `device=auto` fell
>   back to CPU on a machine without CUDA 12 runtime libraries). Answers
>   the grounded-QA prompt correctly (`The capital of France is
>   **Paris**.`) and produces coherent summaries with no reasoning traces,
>   thinking markers or template scaffolding in the output.
> - `jncraton/Qwen3.5-0.8B-ct2-int8` (pro): verified through the Qwen3.5
>   chat path (non-thinking mode, card defaults `temperature=1.0,
>   top_p=1.00, top_k=20`) on CPU (~787MB int8 export). Answers the
>   grounded-QA prompt correctly (`The capital of France is Paris.`) and
>   produces coherent summaries with no reasoning traces in the output
>   (sampling is stochastic, so wording varies run to run). The 0.8B is a
>   reasoning model that drifts into non-terminating thinking loops in
>   thinking mode (a caveat documented on its card); when an unterminated
>   reasoning trace is produced, the server returns an empty string rather
>   than leaking the reasoning into tool output.
>
On machines with a GPU visible but no CUDA 12 runtime libraries

> (e.g. missing `cublas64_12.dll`), `device=auto` logs a stderr warning and

> falls back to CPU automatically; set `INFERENCE_DEVICE=cuda` or `cpu` to

> control the backend explicitly.

>

> All three profiles pass end-to-end transcription and inference checks

> (the lite profile is the fastest; the ultra profile needs ~6GB of

> model downloads and is the slowest to decode).



## Crawled Content and Supported File Formats



When result crawling is enabled, the server uses

[Trafilatura](https://pypi.org/project/trafilatura/) to extract the main text

from HTML pages. [Xberg](https://pypi.org/project/xberg/) is the

fallback document-intelligence engine and converts supported non-HTML documents

when the `xberg` extra is installed. BeautifulSoup remains a final HTML fallback.

Responses that cannot be converted return the search snippet without failing

the overall search.



The following Xberg format extras are available:



| Extra | Installation | Description |

| :--- | :--- | :--- |

| `[xberg]` | `pip install 'easy-searxng-mcp-server[xberg]'` | Document-intelligence conversion (PDF, Office, images, 134+ formats) |

| `[audio-transcription]` | `pip install 'easy-searxng-mcp-server[audio-transcription]'` | Audio/video transcription (wav, mp3, m4a, ogg, webm, mp4, avi, mov, mkv) using sherpa-onnx with a profile-selectable ASR. Cloud STT providers (`ASR_PROVIDER=openai|elevenlabs|rewind|openrouter`) need no extra and no local models |

| `[document-intelligence]` | `pip install 'easy-searxng-mcp-server[document-intelligence]'` | Xberg document extraction with OCR, layout, tables, and code intelligence |

| `[llm]` | `pip install 'easy-searxng-mcp-server[llm]'` | Local-LLM assistance for SearXNG capabilities (crawl, map, research, highlights, legal) via ctranslate2 + huggingface-hub + tokenizers. With a usable OPENAI_API_KEY the OpenAI inference provider is used instead and needs no extra. |

| `[video-platforms]` | `pip install 'easy-searxng-mcp-server[video-platforms]'` | YouTube/Dailymotion video transcript retrieval via youtube-transcript-api, yt-dlp, and dailymotionx |

| `[all-formats]` | `pip install 'easy-searxng-mcp-server[all-formats]'` | All format support: Xberg + profile-selectable sherpa-onnx ASR + video platforms |



To install all optional dependencies:

```bash

pip install 'easy-searxng-mcp-server[all-formats]'

```



Or via uvx:

```bash

uvx --from "easy-searxng-mcp-server[all-formats]" easy-searxng-mcp-server

```



Audio/video transcription uses [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) running an int8 ONNX export for automatic speech recognition (ASR), selected by the active profile (lite: X-ASR zipformer int8, ~176MB; pro: Parakeet TDT 0.6b ultra int8, ~672MB; ultra: Whisper large-v3 int8, ~1.8GB; override with `--asr-model`/`ASR_MODEL`) — no PyTorch or NeMo toolkit required. Video files (MP4, AVI, MOV, MKV, WebM) are processed by extracting the audio track with [MoviePy](https://github.com/Zulko/moviepy) before transcription, following the pattern from [mcp-youtube-transcript](https://github.com/jkawamoto/mcp-youtube-transcript). Audio transcription runs fully offline once the ASR model is present. The model is resolved in order: (1) a locally cached directory via `SHERPA_ASR_MODEL_DIR`, (2) the profile-appropriate bundled `models/models--...` directory, which is downloaded by the post-install script or, on first use, at runtime from Hugging Face — so the first transcription may require network access. Supported languages depend on the selected model (X-ASR is zh-en; Whisper large-v3 is multilingual and auto-detects the input language), and sherpa-onnx resamples input audio to 16kHz internally. Video audio is extracted as 16kHz mono WAV (ffmpeg when available, MoviePy fallback with automatic downmix).



#### Speaker diarization



Transcription can additionally label **who spoke when** (speaker

diarization). It is opt-in because it adds a one-time ~34MB model

download and extra processing per file:



```bash

# Enable diarization for every transcription

set SHERPA_ASR_DIARIZE=1        # Linux/macOS: export SHERPA_ASR_DIARIZE=1



# Optionally force the number of speakers (default: auto-detect)

set SHERPA_ASR_NUM_SPEAKERS=2

```



Diarization combines the [pyannote segmentation 3.0 ONNX export]

(https://huggingface.co/csukuangfj/sherpa-onnx-pyannote-segmentation-3-0)

(speech regions) with the 3D-Speaker CAM++ speaker embedding model (200k

speakers, trained on Chinese + English speech) from the

[welcomyou/campplus-3dspeaker-200k-onnx repo]

(https://huggingface.co/welcomyou/campplus-3dspeaker-200k-onnx) (per-region

speaker vectors, clustered with sherpa-onnx FastClustering). The default

embedding model is a raw ONNX export, so before first use the server

appends the metadata records sherpa-onnx requires to identify it (an

idempotent, append-only in-place edit; models that already carry

metadata are left untouched). Both are

resolved in order: (1) exact file paths via `SHERPA_ASR_DIARIZE_SEGMENTATION_MODEL`

and `SHERPA_ASR_DIARIZE_EMBEDDING_MODEL`, (2) directory overrides via

`SHERPA_ASR_DIARIZE_SEGMENTATION_DIR` / `SHERPA_ASR_DIARIZE_EMBEDDING_DIR`,

(3) the bundled `models/models--csukuangfj--...` directories, which the

post-install script downloads or which download on first use at runtime.

The source repos and file names are configurable as well (see

[Model selection](#model-selection-cli-options-and-environment-variables)).



When enabled, transcripts are rendered as speaker turns using the ASR

model's token-level timestamps:



```text

### Audio Transcript (diarized):

[00:02 - 00:06] SPEAKER_0: A pencil with black lead writes best. The lamp shone with a steady green flame.

[00:09 - 00:15] SPEAKER_1: Clothes and lodging are free to new men. The glow deepened in the eyes of the sweet girl.

```



If the ASR result carries no token timestamps, the output falls back to

the plain transcript followed by a `Speaker timeline:` section with the

detected speech regions, so diarization never loses the transcript text.

Diarization also applies to YouTube/Dailymotion fallback transcription

and works with audio or video input; input at a non-16kHz sample rate is

resampled (ffmpeg when available, linear interpolation otherwise) because

the diarization pipeline, unlike the ASR model, does not resample

internally.



#### Model selection (CLI options and environment variables)



The speech transcription, speaker segmentation, and speaker

recognition (embedding) models can be swapped without code changes.

Every setting is available both as a command-line option (highest

precedence) and as an environment variable; unset values fall back to

the environment and then to the built-in defaults. Custom Hugging Face

repos are downloaded on first use into their own

`models/models--<owner>--<name>` cache directory.



| Purpose | CLI option | Environment variable | Default |

| --- | --- | --- | --- |

| Transcription model dir | `--asr-model-dir` | `SHERPA_ASR_MODEL_DIR` | bundled cache dir |
| Transcription model kind | `--asr-model-type` | `SHERPA_ASR_MODEL_TYPE` | auto-detect from repo |

| STT backend | `--asr-provider` | `ASR_PROVIDER` | unset (classic sherpa-onnx resolution) |

| STT model / local repo override | `--asr-model` | `ASR_MODEL` | cloud: provider default; local: preset repo |

| STT endpoint override | `--stt-transcribe-url` | `STT_TRANSCRIBE_URL` | provider default |

> The previous `--diar-*` flag names are accepted as deprecated aliases; they set the same options with the same `SHERPA_ASR_DIARIZE_*` environment variables.

| Segmentation model file | `--diarize-segmentation-model` | `SHERPA_ASR_DIARIZE_SEGMENTATION_MODEL` | downloaded from the repo |

| Segmentation model dir | `--diarize-segmentation-dir` | `SHERPA_ASR_DIARIZE_SEGMENTATION_DIR` | bundled cache dir |

| Segmentation model repo | `--diarize-segmentation-repo` | `SHERPA_ASR_DIARIZE_SEGMENTATION_REPO` | `csukuangfj/sherpa-onnx-pyannote-segmentation-3-0` |

| Segmentation repo file | `--diarize-segmentation-file` | `SHERPA_ASR_DIARIZE_SEGMENTATION_FILE` | `model.onnx` |

| Embedding model file | `--diarize-embedding-model` | `SHERPA_ASR_DIARIZE_EMBEDDING_MODEL` | downloaded from the repo |

| Embedding model dir | `--diarize-embedding-dir` | `SHERPA_ASR_DIARIZE_EMBEDDING_DIR` | bundled cache dir |

| Embedding model repo | `--diarize-embedding-repo` | `SHERPA_ASR_DIARIZE_EMBEDDING_REPO` | `welcomyou/campplus-3dspeaker-200k-onnx` |

| Embedding repo file | `--diarize-embedding-file` | `SHERPA_ASR_DIARIZE_EMBEDDING_FILE` | `campplus_cn_en_common_200k.onnx` |



The transcription backend is selected with `--asr-model-type` (`transducer` | `nemo_transducer` | `cohere_transcribe` | `whisper`). When unset, the kind is inferred from the configured repo: NeMo Parakeet TDT exports load as `nemo_transducer` (the pro profile), X-ASR exports load as a plain `transducer` (the built-in default and the lite profile), Cohere Transcribe exports load via `from_cohere_transcribe`, and Whisper exports load via `from_whisper`. The `lite`/`pro`/`ultra` profiles select the matching kind automatically. The Cohere backend also honors `SHERPA_ASR_LANGUAGE` (`en` by default; pass a 14-language code such as `zh` to select another language, or use the `language` parameter of the transcription tool). sherpa-onnx 2.0.4 rejects `auto` for this backend. The Whisper backend defaults to multilingual auto-detect; pass a language code via `SHERPA_ASR_LANGUAGE` or the `language` tool parameter to pin the decoder language.


For example, to run transcription with a different Parakeet export and

diarize with a NeMo TitaNet embedding:



```bash

easy-searxng-mcp-server --searxng-url auto \

  --asr-model csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8 \

  --diarize-embedding-repo csukuangfj/speaker-embedding-models \

  --diarize-embedding-file nemo_en_titanet_small.onnx

```



Local files take precedence over downloads: point

`--diarize-segmentation-model` / `--diarize-embedding-model` at an `.onnx`

file (or `--asr-model-dir` / `--diarize-*-dir` at a directory) to run

fully offline without touching Hugging Face. Transcription model repos

are downloaded with encoder/decoder/joiner/tokens glob patterns (cohere-encoder/cohere-decoder for the Cohere backend, large-v3-encoder.int8/large-v3-decoder.int8/large-v3-tokens for the Whisper backend), so

both int8 and fp32 exports work; local directories are also located

by glob, keeping fp32 and int8 layouts interchangeable.

Verified (2027-01-01): the ultra profile's Whisper large-v3 ASR model downloads (int8 exports, ~1.8GB) and transcribes correctly with sherpa-onnx 2.0.4 - both bundled test utterances matched the reference transcripts exactly (case-insensitive). The lite (X-ASR) and pro (Parakeet TDT Ultra) profiles transcribe correctly as well.





#### Cloud speech-to-text (ASR_PROVIDER)


Instead of the local sherpa-onnx backends, transcription can be served by a cloud STT provider selected with `ASR_PROVIDER` (CLI: `--asr-provider`; env: `ASR_PROVIDER`):


| Provider | Default endpoint | Auth | Default model |

| --- | --- | --- | --- |

| `openai` | `{OPENAI_BASE_URL}/audio/transcriptions` (`https://api.openai.com/v1/audio/transcriptions`); `STT_TRANSCRIBE_URL=openai` aliases the default | `STT_API_KEY` when set (any endpoint), else `OPENAI_API_KEY`; a custom endpoint requires `STT_API_KEY` | `gpt-transcribe` (`ASR_MODEL`) |

| `elevenlabs` | `https://api.elevenlabs.io/v1/speech-to-text` | `ELEVENLABS_API_KEY` (`xi-api-key` header) | `scribe_v2` (`ASR_MODEL`) |

| `rewind` | `https://api.rewind.ai/v1/stt/` | `REWIND_API_KEY` | none (not sent) |

| `openrouter` | `https://openrouter.ai/api/v1/audio/transcriptions` | `OPENROUTER_API_KEY` | `fish-audio/transcribe-2-pro:free` (`ASR_MODEL`) |


`ASR_MODEL` overrides the model id for cloud providers; blank keeps the provider default. `STT_TRANSCRIBE_URL` overrides the endpoint (used as-is).


Local backends: `ASR_PROVIDER=lite|pro|ultra` force the sherpa-onnx preset of that profile (repo + model type), independent of the `--profile` selection; `local` is an alias for the `pro` preset. When a local provider is selected (flag or env), `ASR_MODEL` (or `--asr-model`) is interpreted as a Hugging Face repo slug outranking the preset repo (CLI wins over the env var); local backends need no API keys. Unset `ASR_PROVIDER` keeps the classic profile/environment resolution: the selected profile pins the ASR repo and model type (`SHERPA_ASR_MODEL_DIR` and `SHERPA_ASR_LANGUAGE` are still honored). `ASR_PROVIDER` from the environment pins the local backend preset, outranking the profile's ASR selection. A stale `SHERPA_ASR_MODEL_REPO` in the environment is no longer read; a one-time migration warning is printed at startup.


Key isolation (do not leak API keys):


- `openai` sends `OPENAI_API_KEY` to the default endpoint only when `STT_API_KEY` is not set. `STT_API_KEY` is used for the default (or `openai` alias) endpoint when set (a separate token for transcription); a custom `STT_TRANSCRIBE_URL` requires `STT_API_KEY` - the OpenAI key is never sent to a custom endpoint.

- `elevenlabs` / `rewind` / `openrouter` use `STT_API_KEY` if set, else their own key.

- `STT_API_KEY` is the only key that may be used with any STT endpoint, and it is never sent to the OpenAI chat endpoint.


Notes:


- Speaker diarization is local-only; the cloud path logs a warning and continues without speaker labels (`SHERPA_ASR_DIARIZE=1` applies to the local backends).

- Video files are reduced to audio the same way as the local path; audio containers are uploaded as-is.

- The cloud path needs no sherpa-onnx installation and no model downloads.

- Uploads use the `requests` package (a core dependency).


### YouTube and Dailymotion video transcription



When crawling a search result whose URL points to a YouTube or Dailymotion video, the server retrieves the video transcript instead of the page HTML. YouTube transcripts are fetched with [youtube-transcript-api](https://pypi.org/project/youtube-transcript-api/) (no API key or headless browser required), falling back to downloading the audio with [yt-dlp](https://pypi.org/project/yt-dlp/) and transcribing it with the configured speech backend (sherpa-onnx by default, or a cloud provider when `ASR_PROVIDER` is set). Dailymotion transcripts use [dailymotionx](https://pypi.org/project/dailymotionx/) where available, with dailymotionx + configured speech backend fallback.



This follows the pattern from [mcp-youtube-transcript](https://github.com/jkawamoto/mcp-youtube-transcript). Install the `video-platforms` (or `all-formats`) extra to enable it:



```bash

pip install 'easy-searxng-mcp-server[video-platforms]'

```



Supported YouTube URL forms: `youtube.com/watch?v=ID`, `youtu.be/ID`, `youtube.com/embed/ID`, `youtube.com/v/ID`.

Supported Dailymotion URL forms: `dailymotion.com/video/ID`, `dai.ly/ID`.



## Dependencies



- Python 3.8+

- `searxng` - Core SearXNG client and MCP server

- `uvicorn`, `starlette`, `sse-starlette`, `anyio` - Streamable HTTP transport

- `flask`, `waitress` - Web server for embedded mode

- `aiohttp` - Asynchronous HTTP fetching for the SearX adapter

- `trafilatura` - Main-text extraction from crawled HTML

- `beautifulsoup4` - Final fallback for HTML extraction

- `xberg` (optional) - Document-intelligence conversion for documents and HTML (134+ formats)

- `sherpa-onnx` (optional) - Offline ONNX speech recognition (profile-selectable: X-ASR zh-en for lite, Parakeet TDT Ultra for pro, Whisper large-v3 for ultra) for audio/video transcription, plus speaker diarization

- `moviepy` (optional) - Video audio track extraction for video transcription

- `youtube-transcript-api` (optional) - YouTube transcript retrieval without an API key

- `yt-dlp` (optional) - Audio/video downloader used as YouTube/Dailymotion fallback

- `dailymotionx` (optional) - Dailymotion video downloader used as fallback (Python 3.10+)

- `ctranslate2`, `huggingface-hub`, `transformers` (optional) - Local smart embeddings

- `pydantic` - Data validation

- `pyyaml`, `platformdirs` - Configuration

- `mcp-utils`, `strif`, `queuelib` - MCP and queue utilities

- `requests` - HTTP for the cloud STT providers (multipart upload / JSON)



Install with:

```bash

pip install -r requirements.txt

```



## MCP Tools



### `web_search`



Performs a web search using SearXNG with customizable parameters.



**Parameters:**

- `query` (required): Search query string

- `categories`: Search categories (e.g., `["general", "news"]`)

- `engines`: Search engines (e.g., `["google", "bing", "duckduckgo"]`)

- `language`: Language code (default: `"auto"`)

- `max_results`: Maximum results (default: 5, range: 1-50)

- `time_range`: Time filter (`day`, `week`, `month`, `year`, `all`)

- `safe_search`: Safe search level (0=normal, 1=moderate, 2=strict)



## Development



The project follows PEP 8 guidelines and the RealPython project layout

with source code in the `src` directory.

