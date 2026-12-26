# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Local-first desktop RAG app (README and docs are in English). Three runtime layers:

- `apps/desktop/src` — React 19 + TypeScript + Vite UI (TanStack Router/Query, Tailwind 4, shadcn/radix).
- `apps/desktop/src-tauri` — Rust Tauri 2 shell. Spawns/supervises the Python sidecar (`sidecars.rs`), holds the session token and sidecar URL (the webview never sees them), proxies HTTP/SSE (`proxy.rs`), stores connection secrets in the OS keychain (`keychain.rs`).
- `core/ragcore` — Python 3.13 FastAPI sidecar, localhost only, Bearer-token auth (everything except `/health` and OpenAPI).

UI calls go `lib/ipc.ts` → Tauri commands → Rust proxy → FastAPI. Don't have the frontend call the sidecar directly; `bun run dev` alone therefore can't exercise the API.

Full diagrams (runtime boundaries, ingestion, query/SSE): `docs/architecture.md`. Roadmap: `plan/ibid-build-plan.md`.

## Commands

Python (from repo root, uv workspace; ruff line-length 100):

```bash
uv sync
uv run pytest -v                                # excludes requires_models by default
uv run pytest core/ragcore/tests/test_query.py::test_name -v   # single test
uv run pytest -v -m requires_models             # needs llama-server on 8770 (embed) / 8771 (rerank)
uv run ruff check .
uv run --directory core/ragcore ragcore serve --port 8765      # API only; docs at /docs
uv run ragcore index ./fixtures/docs --data-dir /tmp/rc        # real backend, headless; needs serve-models.sh
uv run ragcore ask "what does reranking do" --data-dir /tmp/rc # prints answer + validated [doc_id:page] citations
uv run ragcore eval eval/golden/base.jsonl --corpus fixtures/docs   # recall@k/MRR/nDCG in a scratch index; --gate fails below eval/golden/base.baseline.json
uv run ragcore eval eval/golden/brain.jsonl --corpus fixtures/brain   # global coverage + router accuracy; --gate vs brain.baseline.json
```

Bare `serve` defaults to `--backend stub` (dev runs only). The shell passes `--backend real`, and ragcore starts/restarts the embedder and reranker llama-servers itself, so the shell supervises only ragcore. `index`/`ask` always use the real backend.

Frontend / shell (from `apps/desktop`):

```bash
bun install
bun tauri dev          # full app; debug shell runs ragcore via uv on a random port
bun run test           # vitest (a single file: bunx vitest run src/lib/ipc.test.ts)
bun run typecheck
bun run build          # tsc --noEmit && vite build
bun run gen:types      # regenerate src/lib/api-types.ts from a running sidecar on :8765
cd src-tauri && cargo test --lib
```

Other scripts: `scripts/fetch-models.sh` + `scripts/dev/serve-models.sh` (EmbeddingGemma embedder + Qwen3 reranker via llama-server), `scripts/build-sidecar.sh` (PyInstaller onedir → `src-tauri/binaries/ragcore/ragcore`), `scripts/install-local.sh`.

`scripts/check-licenses.py` + `apps/desktop/src-tauri/deny.toml` are the license guard (CI fails on GPL/AGPL/SSPL).

**After every change, run `scripts/install-local.sh`** (builds the app and swaps it into /Applications; data in `~/.ibid` and keychain are untouched). Do not cut a release unless asked.

Releases: pushing a `v*` tag triggers `.github/workflows/release.yml`; the version comes from the tag and is stamped into `src-tauri/Cargo.toml` (the single version source; `tauri.conf.json` inherits it). `scripts/next-version.sh` computes the next patch.

## Sidecar architecture (core/ragcore/src/ragcore)

- `backend.py` composes a `Backend` from ports (`ports.py`: store, answer engine, jobs, model hub) for the process lifetime. `config.backend` is `"stub"` (default: in-memory fixture corpus, keyword retrieval, scripted answers in `stub/`) or `"real"` (`store/lance.py` + `store/meta.py`: LanceDB vectors + SQLite metadata, embeddings via `models/embed.py`). API routes (`api/routes/`) depend only on the ports, so adapters swap without route changes.
- `model_servers.py`: owns the embedder/reranker llama-servers (install on user request, watchdog restart every 5 s). `local_llm.py`: built-in Qwen3-1.7B answer model, started on first use, stopped after 60 s idle.
- `brain/`: doc cards (`cards.py`, written in `RealStore._write`), numpy topic tree (`cluster.py`), `Brain` per RealStore (`topics.py`: assignment, auto recluster at 15% churn), router (`route.py`), global context (`answer.py`). `/brain/topics`, `/brain/recluster`; `QueryRequest.topic_id` scopes a global answer.
- `watch.py`: watchdog observer; rescans a watched source 2 s after its files settle (real backend only).
- Ingestion: `ingest/walk.py` (scan/filter) → `parse.py` (Markdown, TXT, PDF with RapidOCR for pages without a text layer, PPTX, DOCX, HTML, CSV; sets `lang` via py3langid) → `chunk.py` (page-safe overlapping windows with section context). Page numbers and chunk offsets exist to support citation validation. PDF pages that are only a click-step of the next page (≥90% word overlap) are blanked, not dropped, so page numbers stay true.
- `api/routes/conversions.py` (`POST /conversions/slides`, SSE): LLM turns indexed slide decks into Markdown chapters in `<data_dir>/global-files/`, a watched global source. Long decks go in batches of ≤15 slides, never cut inside a run of same-titled slides; later batches are told which sections earlier ones wrote. Reconverting a deck overwrites its chapter; a fresh conversion un-removes its path from `removed_paths`.
- `book.py` + `api/routes/books.py` (`POST /books`): ordered Markdown documents → LaTeX (`book` class; text escaped, only math passes raw, and math that could read/write files or define commands is printed as code) → PDF via Tectonic in `<data_dir>/books/<title>/`. Local PNG/JPEG/PDF images inside a chapter's own folder are copied to `images/` there and included; any other image prints its alt text. Tectonic comes from PATH, else is downloaded once to `<data_dir>/tectonic/` (pinned version + SHA-256, macOS only) and runs with `--untrusted`.
- Document rename: `PATCH /documents/{id}` stores the title override in `<data_dir>/titles.json` (`StorePort.rename_document`); it survives re-ingest, and `query.retitled` applies it to retrieved chunks, whose index rows keep the old title.
- `citations.py`: a citation not pointing at a retrieved passage is discarded — preserve this invariant when touching answer streaming.
- Generative model is never configured by env vars: the user creates/activates a Connection (OpenRouter/OpenAI/Anthropic/OpenAI-compatible) in Settings. OpenAI-compatible uses `/chat/completions` streaming; Anthropic uses native `/v1/messages`. No active connection → `/query` uses the scripted stub and slide conversion returns 409. API keys live in the keychain (Rust) and only in memory in ragcore. Connection test probes OpenRouter's `/key` (its `/models` is public, so can't catch a bad key); testing a saved connection reuses its stored key.
- `tests/conftest.py` and `models/fakes.py` provide fakes so tests don't need live models.

## Frontend layout

`src/features/<area>` (chat, library, reader, converter, book, topics, models, settings, logs, diagnostics, eval, onboarding) holds screens; library sort/filter is client-side over the loaded page (`library/rows.ts`); `book` opens/reveals the PDF via the opener plugin, scoped to `$HOME/.ibid/books/**` in `capabilities/default.json`. The window's native drag-drop is off (`dragDropEnabled: false`, it swallowed in-page drags on macOS), so `main.tsx` blocks file drops from navigating the webview; `src/routes` is TanStack file-based routing (`routeTree.gen.ts` is generated by the Vite plugin); `src/lib/queries.ts` wraps React Query around `ipc.ts`; `src/lib/api-types.ts` is generated from OpenAPI (see `gen:types`). Path alias `@` → `src`.

## graphify

- **graphify** (`~/.claude/skills/graphify/SKILL.md`) - any input to knowledge graph. Trigger: `/graphify`
When the user types `/graphify`, use the installed graphify skill before doing anything else. `graphify-out/` holds the existing graph for this repo; treat codebase/architecture questions as a graphify query first.
