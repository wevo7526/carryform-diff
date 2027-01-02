# Changelog

All notable changes to `carryform-diff` are documented in this file.

## [0.2.0.dev0] - Unreleased

- Added `carryform-brain-validate`, a standalone checker for the [open Brain export format](docs/BRAIN_EXPORT.md).

### Added
- **Hardware offload & quantized KV cache:** `--device auto|cpu|metal|cuda`, `--gpu-layers`, `--kv-type q8|f16|q4` (50% lower KV cache memory with `q8` + flash attention), and configurable `--max-output-tokens`.
- **Prefix KV cache reuse & cached GBNF compilation:** Reuses llama.cpp's KV prefix cache across repeated system prompts and demonstrations, cutting warm case generation latency by 3.4x to 4.7x on CPU while preserving exact deterministic output.
- **Expanded model catalog & chat templates:** Added verified `granite33-2b-q4` (IBM Granite 3.3 2B Instruct, Apache-2.0) alongside Ai2 OLMo 2 targets, plus chat templates (`olmo`, `granite`, `chatml`, `llama3`, `gemma`, `mistral`) and provenance metadata. Unverified catalog entries are explicitly flagged unavailable until locally SHA-256 pinned.
- **Loopback OpenAI-compatible runtime backend:** `--backend openai-compat --endpoint http://127.0.0.1:... --model-name ...` for testing existing Ollama, `llama-server`, vLLM, or LM Studio instances strictly on loopback, with explicit unpinned-weight warnings.
- **Richer JSON Schema & multi-tool / multi-turn support:** Added `integer`, `number` (min/max), constrained `string` (`maxLength`/`pattern`/`format: date`), optional/nullable fields, bounded string/enum arrays, multi-tool routing (2 to 16 tools), and multi-turn `messages` across Anthropic, OpenAI/Azure, Bedrock, and Vertex adapters.
- **Log import, interactive review & loopback shadow proxy:** Added `carryform-diff import` (auto-detects Anthropic, OpenAI, LiteLLM, Helicone, Langfuse, and directory dumps with secret scrubbing), `carryform-diff review`, and `carryform-diff proxy` (strictly `127.0.0.1`).
- **Offline HTML & Markdown Migration Readiness Reports:** Added `--html` and `--md` to `replay`, `optimize`, and standalone diffing with Carryform brand styling, `@media print` PDF export, and a user-parameterized cost worksheet.
- **Signed bundle handoff:** Added `carryform-diff export-bundle` (`carryform.diff-bundle/1`, excluding GGUF weights, with SHA-256 manifest and optional Ed25519 signing) and `handoff` for Carryform Platform ingestion.
- **Fast zero-dependency comparator & `bench` command:** Structural exact-type comparison achieves ~900,000 fields/sec with ~0.1 MiB Python heap while keeping zero runtime dependencies.

## [0.1.0] - 2026-12-30

### Added
- Standalone zero-dependency JSONL field comparator (`carryform_diff.py`) counting `kept`, `lost`, `fixed`, and `missed` fields without letting gains cancel losses.
