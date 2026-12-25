# chinchilla-brain-flash-rag-mcp

`chinchilla-brain-flash-rag-mcp` is a portable, stdio MCP server and command-line tool for
retrieval over local documents and, optionally, image files. It combines
semantic search with BM25 keyword search in LanceDB, and uses an external HTTPS
embedding endpoint (OpenAI, Azure OpenAI, Azure AI Foundry, Cohere v2, or any
OpenAI-compatible service) to turn text into vectors. Multimodal embedding
models such as Cohere Embed V5 on Azure AI Foundry can index images into the
same search space when image indexing is enabled.

It is intentionally usable from any MCP-compatible harness: it speaks MCP over
stdio, reads ordinary JSON configuration, and can be installed as a normal
Python package from PyPI.

## Features

- Recursively indexes `.md`, `.markdown`, `.txt`, and `.pdf` files.
- Optional image indexing for `.jpg`, `.jpeg`, `.png`, `.webp`, `.gif`, `.bmp`,
  `.tif`, and `.tiff` files, enabled by a configuration flag. Images are
  downscaled and re-encoded as JPEG before embedding; original files are never
  modified.
- Markdown-aware chunking with section breadcrumbs, 512-token chunks, and
  overlap by default.
- Configurable document roots, including multiple directories.
- OpenAI-compatible, Azure OpenAI, Azure AI Foundry, and Cohere v2 embedding
  providers.
- Hybrid vector + BM25 retrieval, plus a vector-only mode.
- Incremental manifest-based refresh using SHA-256 file hashes.
- Optional automatic first-search indexing and non-blocking background
  pre-search freshness refresh in the MCP server.
- Local, persistent LanceDB storage; vectors and index metadata live inside
  the data directory.
- MCP tools: `search`, `index`, `refresh`, `status`, `report`,
  `check_freshness`, and `config_help`.
- On-demand configuration documentation from both the `config_help` MCP tool
  and the `config-docs` CLI command, available before any config file exists.
- A `config-init` command that writes the packaged starter configuration and
  creates a starter `documents/` directory.
- The same operations are available from the CLI.

## Installation

Requirements: Python 3.11 or newer.

```bash
# Run without installing globally
uvx chinchilla-brain-flash-rag-mcp --help

# Install as a command
uv tool install chinchilla-brain-flash-rag-mcp

# Or install into the current environment
pip install chinchilla-brain-flash-rag-mcp
```

For local development and publishing see [Development](#development).

## Quick start

1. Print the complete configuration guide. This works before any config file
   exists and lists the required values and provider examples:

   ```bash
   chinchilla-brain-flash-rag-mcp config-docs
   ```

2. Create a starter configuration and the default `documents/` directory:

   ```bash
   chinchilla-brain-flash-rag-mcp config-init --config config.json
   # Edit config.json: directories, provider, endpoint, model, API key source
   ```

   The starter is also available as `config.example.json` in the source
   checkout, and is bundled inside the installed Python package.

3. Provide the API key. The example configuration uses `api_key_env`, which
   names an environment variable instead of storing the secret in the file:

   ```bash
   export OPENAI_API_KEY="sk-..."
   ```

   You can alternatively put `"api_key": "sk-..."` in `config.json`. Do not
   commit a configuration file containing a secret.

4. Build the index:

   ```bash
   chinchilla-brain-flash-rag-mcp --config config.json index
   ```

5. Search:

   ```bash
   chinchilla-brain-flash-rag-mcp --config config.json search "How does authentication work?" --top-k 5
   ```

6. Run the MCP server over stdio (this is the default command):

   ```bash
   chinchilla-brain-flash-rag-mcp --config config.json serve
   ```

The paths in `config.json` are resolved relative to the folder containing that
file, not the current working directory. This makes it safe to pass an
absolute configuration path from an MCP harness.

## MCP configuration

The server communicates with MCP over stdio. It supports both the classic
`initialize` handshake and the modern `server/discover` (2026-07-28) flow, so
current and older MCP clients can negotiate a compatible protocol version.
A generic harness entry looks like this:

```json
{
  "mcpServers": {
    "chinchilla-brain-flash-rag-mcp": {
      "command": "uvx",
      "args": [
        "chinchilla-brain-flash-rag-mcp",
        "--config",
        "/absolute/path/to/config.json",
        "serve"
      ],
      "env": {
        "OPENAI_API_KEY": "<from your harness secret store>"
      }
    }
  }
}
```

If the package is installed in a particular environment, use that environment's
`chinchilla-brain-flash-rag-mcp` executable directly. For example:

```json
{
  "command": "/path/to/venv/bin/chinchilla-brain-flash-rag-mcp",
  "args": ["--config", "/absolute/path/to/config.json"]
}
```

The `serve` command is optional because stdio serving is the default. Keep
diagnostics on stderr; never write extra output to stdout while serving MCP.

The `env` block is illustrative; use your harness's secret mechanism. The
variable name passed to the server must match the configuration's
`api_key_env` value. While the server is connected, the model can call the
`config_help` MCP tool to retrieve the same configuration guide as
`config-docs`, including required values, provider examples, defaults, and
harness notes.

Harnesses that namespace MCP tools expose the server's tools as
`mcp__<serverName>__<tool>`. With the `serverName` used in the DSH example
below, the configuration guide is available as
`mcp__chinchilla-brain-flash-rag-mcp__config_help`.

For DeepSeek Harness, add an `@deepseek-ai/dsh-mcp-client` row through a
configuration-only bundle (or the experimental Connectors tab when it is
enabled). DSH scrubs ambient credentials for stdio servers, so explicitly
pass the variable named by `api_key_env` in the server row. This example reads
it from the DSH host environment with the YAML `!!js` expression syntax, so
the secret does not have to be copied into the patch file:

```yaml
- insert:
    - id: mcp-chinchilla-brain-flash-rag-mcp
      name: '@deepseek-ai/dsh-mcp-client'
      config:
        serverName: chinchilla-brain-flash-rag-mcp
        transport: stdio
        command: uvx
        args: ['chinchilla-brain-flash-rag-mcp', '--config', '/absolute/path/to/config.json', 'serve']
        env:
          OPENAI_API_KEY: !!js process.env.OPENAI_API_KEY
```

This example assumes `uvx` is on the DSH process's `PATH`. If it is not, use the
absolute path to `uvx` while keeping the same args, or use the absolute path to
the installed `chinchilla-brain-flash-rag-mcp` executable and pass `--config`
as its arg (the fallback shown above). If the DSH host itself does not inherit
`OPENAI_API_KEY` (for example, when the key is kept in a local `.env` file),
either start DSH with that variable exported or use the credential
provider/wrapper mechanism to provide it. A configuration-only DSH bundle can
hold this Cordis patch. The installed package's MCP server exposes `config_help`
with this same uvx-based DSH example, so a connected agent can pull the
configuration instructions directly instead of relying on a separate document.

## Configuration

The configuration file is JSON. Unknown keys are rejected, which catches typos
early. Relative paths are resolved against the directory containing the
configuration file. Run `chinchilla-brain-flash-rag-mcp config-docs`, or call
the MCP tool `config_help` while connected, for the complete field-by-field
guide with provider examples; the tables below summarize the same settings.

Minimal example:

```json
{
  "directories": ["./documents"],
  "data_dir": "./.chinchilla-brain-flash-rag-mcp",
  "provider": "openai_compatible",
  "endpoint": "https://embeddings.example.com/v1",
  "model": "my-embedding-model",
  "api_key_env": "EMBEDDING_API_KEY"
}
```

### Main settings

| Key | Default | Description |
| --- | --- | --- |
| `directories` | required | A folder, or a list of folders, scanned recursively. Each entry can be a string or `{ "name": "...", "path": "..." }`. Multiple roots are supported. Folders must not be nested or duplicated. |
| `directory` | — | Legacy alias for a single folder. Use `directories` for new configuration. |
| `data_dir` | `.chinchilla-brain-flash-rag-mcp` | Local index, manifest, and metadata directory. It must not be inside a source directory. |
| `provider` | inferred | `openai`, `openai_compatible`, `azure_openai`, `azure_foundry`, or `cohere`. If omitted, it is inferred from `endpoint`; provider aliases such as `azure`, `foundry`, and `cohere_foundry` are accepted. |
| `endpoint` | OpenAI default for `openai` | Provider base URL or an already-complete embeddings URL. HTTPS is required; plain HTTP is only accepted for loopback hosts. |
| `model` | required | Embedding model name. For Azure OpenAI, this is also the default deployment name when `deployment` is omitted. |
| `api_key` | required unless `api_key_env` | API key stored directly in the configuration. |
| `api_key_env` | — | Name of an environment variable containing the API key. Set exactly one of `api_key` and `api_key_env`. |
| `deployment` | `model` for Azure OpenAI | Azure OpenAI deployment name. |
| `api_version` | provider default | Azure API version. Defaults: `2024-10-21` for Azure OpenAI, `2024-05-01-preview` for Azure Foundry. Not used by Cohere v2. |
| `dimensions` | model default | Requested embedding dimensions, when supported by the provider/model. The index records the resulting dimension and rejects a mismatch later. |

Azure route notes:

- Azure OpenAI with `endpoint` like `https://<resource>.openai.azure.com` and
  `deployment` set resolves to
  `/openai/deployments/<deployment>/embeddings?api-version=...`.
- Azure Foundry with `endpoint` like
  `https://<resource>.services.ai.azure.com` resolves to
  `/models/embeddings?api-version=...`.
- If you already provide a complete `/embeddings` URL, it is used as-is (with
  an API version added for Azure routes where applicable).

Cohere v2 route notes:

- Cohere v2 with `endpoint` like `https://<resource>.services.ai.azure.com`
  resolves to `/providers/cohere/v2/embed`. A base ending in
  `/providers/cohere` or `/providers/cohere/v2` is extended to the same route,
  and a complete `/providers/cohere/v2/embed` URL is used as-is.
- The hosted Cohere API (`https://api.cohere.com`) resolves to `/v2/embed`.
- Indexed text is sent as `texts` with `input_type: "search_document"`;
  searches use `input_type: "search_query"`. Indexed images are sent through
  `inputs` with an image content block. The client requests
  `embedding_types: ["float"]` and sends `output_dimension` when `dimensions`
  is set.

### Image indexing

Image indexing is opt-in. Set `index_images` to `true` and use an embedding
model/endpoint that accepts image embeddings. Cohere v2 accepts text and images
on the same `/providers/cohere/v2/embed` route, so a Cohere image endpoint is
derived automatically. The legacy Azure AI Foundry model-inference route still
mirrors `/models/embeddings` to `/models/images/embeddings` for the
`azure_foundry` provider.

Example using Cohere Embed V5 Fast on Azure AI Foundry:

```json
{
  "directories": ["./documents"],
  "data_dir": "./.chinchilla-brain-flash-rag-mcp",
  "provider": "cohere",
  "endpoint": "https://<resource>.services.ai.azure.com",
  "model": "Cohere-Embed-V5-Fast",
  "api_key_env": "AZURE_FOUNDRY_API_KEY",
  "index_images": true,
  "image_max_dimension": 1024,
  "image_jpeg_quality": 85,
  "max_file_bytes": 2097152,
  "image_max_file_bytes": 20971520
}
```

Use the model/deployment name shown by your Foundry deployment. Cohere Embed V5
supports multiple Matryoshka output dimensions; set `dimensions` to a value
accepted by your model, or omit it to use the deployment default. If your
deployment exposes a custom URL, set `image_endpoint` explicitly.

What the indexer does with images:

1. Detects image files by extension when `index_images` is `true`.
2. Decodes the file locally and rejects invalid or unreadable images.
   Animated GIFs and multi-page TIFFs use their first frame.
3. Applies EXIF orientation, converts to RGB (compositing transparency over
   white), and scales the image down so its longest side is at most
   `image_max_dimension` (1024 pixels by default).
4. Re-encodes the reduced image as JPEG at `image_jpeg_quality` (85 by default)
   and, if needed, lowers quality or size further to stay below the 5 MB
   per-image provider limit.
5. Embeds the reduced JPEG and stores its vector, original orientation-aware
   width/height, and a text label (`Image: <file>`) in LanceDB. The original
   image file is left untouched.

Image results are searchable with the same text queries as document chunks and
are returned by hybrid and vector-only search. The image payload sent to the
embedding provider is the reduced JPEG, not the original high-resolution file.
The source image's SHA-256 hash still controls incremental refresh, so replacing
an image with different content re-embeds it.

Image files count against `image_max_file_bytes` (20 MiB by default), not
`max_file_bytes`. PDFs remain text-only; images embedded inside a PDF are not
extracted.

### Optional controls

| Key | Default | Description |
| --- | --- | --- |
| `chunk_max_tokens` | `512` | Maximum chunk size in `cl100k_base` tokens. |
| `chunk_overlap_tokens` | `64` | Overlap between chunks. Must be smaller than `chunk_max_tokens`. |
| `embed_batch_size` | `64` | Number of chunks sent to the embedding endpoint per request (1–2048). |
| `max_file_bytes` | `2097152` | Skip text/PDF files larger than 2 MiB. |
| `index_images` | `false` | Include supported image files in the index. Requires `cohere`, `azure_foundry` with a `/models/embeddings` route, or an explicit `image_endpoint`. |
| `image_endpoint` | derived | Complete URL for the image-embedding route. `cohere` uses the same route as text; `azure_foundry` with a `/models/embeddings` route defaults to `/models/images/embeddings` with the same API version. |
| `image_max_file_bytes` | `20971520` | Skip image files larger than 20 MiB. |
| `image_max_dimension` | `1024` | Maximum width/height of the JPEG sent for embedding (128–4096). |
| `image_jpeg_quality` | `85` | JPEG quality used when re-encoding reduced images (1–95). |
| `auto_index` | `false` | Build the index automatically if a search runs before one exists. |
| `auto_refresh_max_age_days` | `7` | During a pre-search freshness check, refresh when the index is older than this many days. |
| `auto_refresh_check_interval_hours` | `24` | Minimum interval between automatic pre-search freshness checks. Use `0` to check on every search. |
| `auto_refresh_background` | `true` | Run an automatic pre-search refresh in a background worker in the MCP server. Searches use the current snapshot immediately; set `false` to wait for the refresh before returning. CLI searches stay synchronous. |
| `request_timeout_secs` | `120` | Per-request HTTP timeout. |
| `max_retries` | `3` | Number of retries for retryable HTTP statuses and network errors. |
| `vector_index` | `flat` | `flat` (exact brute-force search), `ivf_pq`, or `hnsw_sq`. The approximate indexes are created only once the table has at least 256 chunks. |

Automatic freshness checks are recorded in the data directory. If a refresh
attempt fails, the check marker remains recorded so a broken endpoint is not
retried on every single search. The explicit `check_freshness` tool and
`check-freshness` CLI command ignore that interval and refresh whenever the
index is older than the requested maximum age.

With `auto_refresh_background` enabled, an MCP search that finds a stale index
starts one refresh worker and immediately searches the current LanceDB
snapshot. Queries are not blocked while the refresh runs, but results can be
stale until it finishes. The `status` tool reports `freshness.refreshing` and
`freshness.last_error` while and after a background refresh. Builds and
refreshes are serialized by an OS-level write lock, so multiple server
processes sharing one data directory do not rewrite it concurrently. Explicit
`refresh`, `check_freshness`, CLI searches, and the initial `auto_index` build
remain synchronous.

### Multiple document roots

```json
{
  "directories": [
    { "name": "handbook", "path": "../team-handbook" },
    { "name": "runbooks", "path": "/srv/runbooks" }
  ],
  "data_dir": "./.chinchilla-brain-flash-rag-mcp",
  "model": "text-embedding-3-small",
  "provider": "openai",
  "api_key_env": "OPENAI_API_KEY"
}
```

Search results use `root-name/relative/path` file identifiers. The optional
`path` filter on `search` accepts a document-relative prefix, such as
`handbook/onboarding.md` or `runbooks/`, and also accepts an absolute path
inside a configured root.

## MCP tools

| Tool | Arguments | Purpose |
| --- | --- | --- |
| `search` | `query` (required), `top_k` (1–100, default 5), `path`, `vector_only` | Hybrid semantic + BM25 search by default. `path` limits results to a file or directory prefix. May auto-index or start a background auto-refresh according to configuration. |
| `index` | `rebuild` (default false) | Build the index from configured directories, including images when `index_images` is enabled. `rebuild=true` discards the existing index first. |
| `refresh` | — | Incrementally add, update, and remove changed files, including images when enabled. |
| `status` | — | Report initialization, model, counts, freshness metadata, and resolved configuration summary. Does not create an index. |
| `report` | — | Per-directory/per-file statistics plus files discovered but not indexed, with reasons. |
| `check_freshness` | `max_age_days` (default 3, 0 < value ≤ 3650) | Refresh incrementally when the index is older than the threshold. |
| `config_help` | — | Return the complete Markdown configuration guide: required values, credentials, provider examples, optional settings and defaults, image indexing, and harness/DSH notes. |

Search results contain `file`, `section`, `page`, character offsets `start` and
`end`, `text`, and `type` (`text` or `image`). PDF chunks include their page
number. Image results have an empty section, `page=null`, `start=0`, `end=0`,
a label such as `Image: documents/diagram.png`, and additional `width` and
`height` fields with the original orientation-aware image dimensions.

## CLI

```text
chinchilla-brain-flash-rag-mcp [--config PATH] [command]
```

Without a command, the server runs in stdio mode. The configuration path can
also be set with the `CHINCHILLA_BRAIN_FLASH_RAG_MCP_CONFIG` environment variable.

| Command | Purpose |
| --- | --- |
| `serve` | Run the MCP server over stdio (default). |
| `index [--rebuild] [--json]` | Build the index. Aliases: `init`, `db-init`. |
| `refresh [--json]` | Incrementally refresh the index. Alias: `db-refresh`. |
| `search QUERY [--top-k N] [--path PREFIX] [--vector-only] [--json]` | Search the index. Alias: `query`. |
| `status [--json]` | Show index status. Alias: `db-status`. |
| `report [--json]` | Show per-file statistics and unindexed files. Alias: `db-report`. |
| `check-freshness [--max-age-days N] [--json]` | Refresh when stale. Aliases: `db-fresh`, `freshness`. |
| `config` | Print the resolved configuration with the API key redacted. |
| `config-init [--force]` | Write the packaged starter `config.json` and create a starter `documents/` directory. Does not require an existing config. Refuses to overwrite without `--force`. |
| `config-docs [--json]` | Print the complete configuration guide as Markdown or structured JSON. Does not require an existing config. |

Examples:

```bash
# Status before the first build is safe and does not create a database
chinchilla-brain-flash-rag-mcp --config /etc/chinchilla-brain-flash-rag-mcp/config.json status

# Search with JSON output for scripting
chinchilla-brain-flash-rag-mcp --config /etc/chinchilla-brain-flash-rag-mcp/config.json search "release checklist" --top-k 3 --json

# Refresh only the changed files
chinchilla-brain-flash-rag-mcp --config /etc/chinchilla-brain-flash-rag-mcp/config.json refresh
```

Exit codes are `0` on success, `2` for "index not initialized" or "already
initialized", and `1` for other configuration, embedding, or filesystem
errors.

## Index behavior

- Supported files: `.md`, `.markdown`, `.txt`, and `.pdf`; image files are
  included only when `index_images` is enabled.
- Hidden directories, common junk directories (such as `.git`, `node_modules`,
  and virtual environments), symlinks, and the data directory are skipped.
- Markdown is split into sections using heading breadcrumbs. Text chunks are
  packed by paragraph with token overlap; headings and fences are respected
  while chunking.
- PDFs are extracted page by page. Pages without extractable text are skipped.
- Images are validated, resized to at most `image_max_dimension`, and
  re-encoded as JPEG before embedding. Unreadable images are reported as
  skipped.
- A manifest records each file's SHA-256 hash so unchanged files are not
  re-embedded.
- The embedding model and dimension are stored in index metadata. Searching
  with a different model, or with changed dimensions, is rejected with a clear
  error until the index is rebuilt.
- Embedding requests batch chunks and retry retryable HTTP statuses
  (`408`, `425`, `429`, `500`, `502`, `503`, `504`) and network errors with
  backoff.
- The default `flat` vector index performs exact search. `ivf_pq` and
  `hnsw_sq` are available for larger collections.

## Development

This repository uses [uv](https://docs.astral.sh/uv/):

```bash
uv sync --dev
uv run pytest
uv run ruff check .
uv run chinchilla-brain-flash-rag-mcp --help
uv build
```

The wheel and source distribution are written to `dist/`.

### Publishing to PyPI

The repository includes `.github/workflows/publish.yml`, which builds and
tests the package and then uploads it to PyPI with the
`pypa/gh-action-pypi-publish` action. Authentication uses PyPI trusted
publishing through GitHub Actions OIDC, so no PyPI API token or repository
secret is required.

One-time repository setup:

1. On PyPI, add a trusted publisher (or pending publisher for a new project)
   for the `chinchilla-brain-flash-rag-mcp` project with:
   - Git repository: `DavidCastilloAlvarado/chinchilla-brain-flash-rag-mcp`
   - Workflow name: `publish.yml`
   - Environment name: `production`
2. Make sure the GitHub repository has an environment named `production`.
   The workflow's `publish` job uses this environment and requests the
   `id-token: write` permission needed for OIDC.
3. Publish by pushing a version tag (for example,
   `git tag v0.1.2 && git push origin v0.1.2`), by creating a GitHub release
   for such a tag, or by running the workflow manually. The workflow checks
   the tests, builds the distributions, and publishes them.

No `PYPI_API_TOKEN` repository secret is needed. If one was created earlier,
it can be removed.

The package version is read from `src/chinchilla_brain_flash_rag_mcp/__init__.py`, so bump
`__version__` before publishing a new release.

## License

MIT. See [LICENSE](LICENSE).
