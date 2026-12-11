# Oryon Ultra — `v1.0.0-ultra` Changelog

Target Silicon: **Qualcomm Snapdragon 8 Elite (`SM8750`, 3nm)** — Oryon V2 Prime/Performance CPU (`+neon,+dotprod`), Adreno 830 GPU (Vulkan 1.3), Hexagon HTP V79 NPU (LiteRT-LM 0.18.1 / QNN 2.51).

---

## Highlights Across Phases 0–9

### Phase 0 — Security, Runtime & Native Stability Hardening
- **Accessibility Trust Boundaries**: Fail-closed `PinnedUiTarget` (`packageName` + `viewIdResourceName` + `bounds`) verification in `OryonAccessibilityService`, focused `TYPE_APPLICATION` window selection, `UntrustedObservationSanitizer` data-only isolation blocks, and narrowed `file_paths.xml` (`shared_media/`).
- **Lifecycle & Streaming Concurrency**: Non-blocking LiteRT cancellation executor with `AtomicReference<Conversation?>`, safe `releaseActiveRuntimeAsync` UI reset, serialized `ChatSessionStore` writes, balanced-brace tool stripping restricted to Agent turns, and off-main-thread `LocalAudioRecorder` cleanup.
- **Rust Native Correctness**: Pinned `ash::Entry` drop ordering before `libvulkan.so` unload, exact GGML `f16_le` subnormals + `Q4_K`/`Q6_K` dequantization, NaN-safe Q8 KV-cache scaling, GGUF BPE pair merges + `<0xXX>` byte fallback, and CheckJNI exception clearing.

### Phases 1–2 — Tier-0 Neural OS Router & Self-Compiling Macros
- Zero-token `/slash` and English / Hinglish / Hindi Devanagari deterministic command routing (`NeuralOsRouter`, `SlashCommandRegistry`, strict `LanguageMirrorDetector`).
- Compiled multi-step workflow macros (`WorkflowStore`, `WorkflowExecutor`) and predictive idle context prefill (`PredictivePrefillController`).

### Phases 3–4 — Encrypted Second Brain, Dual-Eyes SoM & Edge MCP Server
- On-device vector + temporal `SecondBrainRepository` protected by `MemoryPrivacyFilter` (no passwords/OTP/UPI/API keys).
- Dual-Eyes Set-of-Mark capture (`/eyes`) with automatic redaction of sensitive screen bounds.
- Live `TriSiliconHudPill` telemetry and authenticated local OpenAI-compatible HTTP + MCP server (`LocalEdgeServer`).

### Phase 5, 5B & PQC Hardening — Post-Quantum Vault & Adaptive Silicon Conductors
- Hardware-keystore-sealed **ML-KEM-768 + HKDF-SHA3-256 + AES-256-GCM** (`ORYONPQ1`) fail-closed envelope storage (`OryonPqcCrypto`) across chat sessions, workflows, memories, knowledge packs, and skills.
- `ThermalSiliconConductor` dynamic headroom gating, `AdaptiveThinkingEscalator`, and calibrated local `OryonDecisionEngine` (`/decide`).

### Phases 6–7 — Infinite Context, Offline Knowledge Packs & Live Voice
- `InfiniteContextManager` rolling conversation compaction preventing context overflow.
- PQC-encrypted Offline Knowledge Packs (`/docs`, `@docs` retrieval via `DocumentPackRepository`).
- 100% offline **Oryon Live** voice loop (`OryonOfflineStt`, `OryonOfflineTts`, `StreamingSentenceBuffer`, `AdaptiveEnergyVad`) and Audio Scribe (`/scribe`).

### Phases 8 & 8B — Live Vision Check, Model/Skill Governance & Autonomous UI Agent
- Bounded cold-start `PendingUtteranceQueue` preventing initial TTS sentence drops.
- Thermal- and frame-rate-guarded camera inspection (`/scan [receipt|whiteboard]`, `CameraFrameBudgetGuard`, `VisionPromptBuilder`).
- Strict Hugging Face URL & `oryon://import?...` QR validator (`/import`, `ModelUrlValidator` preserving RFC-3986 `rawPath` escapes, SHA-256 constant-time verification, 65% RAM ceiling check).
- Risk-scanned portable `.oryon-skill.json` packs (`/skills`, `OryonSkillScanner`, PQC vault).
- Autonomous multi-step foreground UI agent (`/do <task>` / `/do stop`, `AutonomousTaskRunner`, `UiTreePruner`, `StuckLoopDetector`, `TYPE_ACCESSIBILITY_OVERLAY` non-focus-stealing control pill, and hard payment/checkout handoff via `CheckoutPaymentGuard`).

### Phase 9 (`v1.0.0-ultra`) — Persistent Vulkan Buffers, Hot-Swappable LoRA, `sm8750` Flavor & Sustained Benchmarks
- **`rust-core/src/vulkan_gpu.rs`**: Replaced per-matvec host weight memcpy and 7x K-quant F32 heap bloat with `PersistentBufferRegistry` (`DEVICE_LOCAL` / Adreno UMA persistent `VkBuffer`s up to 3 GiB LRU), packed `Q8_0` / `Q4_0` / `F32` SPIR-V routing via `GpuDispatchPolicy`, `K-quant` delegation to ARM64 NEON `vdotq_s32`, and reusable `VkCommandBuffer` + `VkFence`.
- **`rust-core/src/lora.rs`**: Hot-swappable `ORYLORA1` LoRA cartridge format with zero-allocation `apply_delta` on attention `q_proj` / `v_proj` / `o_proj`, JNI bindings (`nativeLoadLora` / `nativeUnloadLora`), and `/lora [status|unload|<path>]`.
- **Lean `sm8750` Build Flavor & CI**: `versionName = "1.0.0-ultra"` (`versionCode = 2`), `universal` + `.sm8750` product flavors, cross-check `aarch64-linux-android` in `.github/workflows/build-apk.yml`, and dedicated `oryon-ultra-sm8750-apk` artifact upload.
- **Sustained Benchmark Harness (`SiliconBenchmarkHarness`)**: Tracks p50/p95 TTFT, peak vs. final-30% sustained decode tok/s retention, thermal throttle percentage, RSS, and ML-KEM-768 encrypt latency (`/bench [run|status]`).
