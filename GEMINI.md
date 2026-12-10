# GEMINI.md — Oryon AI (`Aryan63-Prime/Oryon`)

## Project Overview
Oryon AI is a standalone, 100% offline Android Edge AI & Phone Agent platform (`arm64-v8a`, Jetpack Compose + Rust JNI + LiteRT-LM + Hexagon V79 NPU) engineered specifically for flagship Snapdragon silicon—starting with the **iQOO 13 (Qualcomm Snapdragon 8 Elite / SM8750, 12 GB LPDDR5X Ultra, UFS 4.1)**.

Its goal is **Oryon Ultra**: an offline-first mobile intelligence OS that outperforms cloud-tethered assistants on latency, privacy, and hardware control through heterogeneous compute (NPU + GPU + CPU), zero-token decision gating, self-compiling phone routines, and encrypted local multimodal memory.

## Target Hardware & Silicon Constraints
- **SoC**: Qualcomm Snapdragon 8 Elite (`SM8750`, 3nm)
  - **CPU**: 2× 4.32 GHz Oryon V2 Prime + 6× 3.53 GHz Oryon V2 Performance (`aarch64`, `+neon,+dotprod,+i8mm,+fp16`)
  - **GPU**: Adreno 830 (`1.1 GHz`, Vulkan 1.3, 12 MB GMEM)
  - **NPU**: Qualcomm Hexagon HTP **V79** (Scalar + 1024-bit HVX + 2D HMX + VTCM SRAM)
- **RAM Budget**: 12 GB LPDDR5X Ultra (~7–8 GB safe free budget under Android 15).
  - Always use `mmap` for `.gguf` weights, quantized `Q8_0` KV-cache, persistent NPU compile cache (`litert_npu_cache`), and `android:largeHeap="true"`.
  - Never load two multi-GB generative decoders simultaneously into RAM. Pair one primary NPU decoder (Gemma-4-E2B / E4B) with lightweight CPU/GPU specialists (EmbeddingGemma 2, single-pass router, or LoRA adapters).

## Repository Architecture
- `rust-core/`: Native Rust shared library (`liboryon_lm.so`, compiled via `cargo-ndk` for `arm64-v8a`).
  - Handles `.gguf` (v2/v3: `Q4_K`, `Q6_K`, `Q4_0`, `Q8_0`, `F16`, `F32`) and `.bin` (`ORYN`) models on **CPU (ARM64 NEON)** and **GPU (Adreno 830 Vulkan)**.
  - Keep Rust dependencies minimal and pure-Rust (no heavy C/C++ build-time SDKs like `shaderc`).
  - Future home of the encrypted HNSW local vector index (Phase 3).
- `app/`: Android Jetpack Compose Material 3 app (`com.oryon.ai`, `minSdk = 29`, `targetSdk = 35`, `abiFilters += "arm64-v8a"`).
  - `OryonEngine.kt`: JNI bridge to `liboryon_lm.so`.
  - `NpuLiteRtEngine.kt`: LiteRT-LM `0.18.1` runtime wrapper for `.litertlm` AOT-compiled models on Hexagon V79 NPU with NPU → GPU → CPU fallback, `BenchmarkInfo`, `ThinkingConfig`, and `OryonPhoneTools` binding.
  - `agent/AgentModels.kt`: Data models for `PendingPhoneAction`, `VerifiedChangeRecord`, `AgentStepUpdate`, and `AgentExecutionListener`.
  - `agent/OryonAccessibilityService.kt`: Privacy-hardened screen snapshot reader (max 40 indexed nodes; strictly redacts `isPassword`, password `inputType`, and API 34+ `isAccessibilityDataSensitive` nodes) and UI action executor.
  - `agent/OryonPhoneTools.kt`: Verified local phone tools (`toggle_flashlight`, `set_alarm`, `set_do_not_disturb`, `prepare_sms_draft`, `open_app`, `read_active_screen`, `get_device_status`, `calculate_math`) with risk confirmation gating and reversible undo receipts.
  - `ChatSessionStore.kt`: Persistent chat sessions and `VerifiedChangeRecord` receipts.
  - `ui/components/OryonChatComponents.kt`: Chat bubbles, live Agent execution rail, `VerifiedChangesCard` with inline Undo pills, `ProcessTextQuickStrip`, and `Chat | Agent` mode switcher.
  - `ui/sheets/OryonModals.kt`: Silicon Controls sheet, Confirm Phone Action sheet, and Accessibility onboarding sheet.
  - `ui/screens/ActivityAndComfortScreens.kt`: Activity history with inline Undo and Comfort & Access settings.
  - `MainActivity.kt`: Top-level state orchestration, `ACTION_PROCESS_TEXT` capture, and lifecycle refresh.
- `.github/workflows/build-apk.yml`: Automated ARM64 Rust + Gradle debug APK build.

## Oryon Ultra — 4-Phase Frontier Roadmap
- **Phase 1 — Single-Pass Neural OS Router & Slash (`/`) Commands**: Zero-token / single-pass intent classification, calibrated risk gating (`Boolean` / `Choice` / `Score`), instant `/` slash command bar, and strict user-language mirroring (English, Hindi, Hinglish).
- **Phase 2 — Self-Compiling Workflows & Predictive Zero-TTFT Prefill**: Distill verified multi-step NPU agent traces into `<100 ms` deterministic local action graphs (0 LLM tokens on repeat runs) and speculatively prefill system/screen context while typing.
- **Phase 3 — Encrypted Multimodal "Second Brain"**: Rust-backed hardware-keystore-encrypted HNSW vector + temporal graph indexing screenshots, receipts, filtered notifications, and chat history via EmbeddingGemma 2.
- **Phase 4 — Dual-Eyes Visual Grounding, Tri-Silicon Pipeline & Local MCP Bridge**: Set-of-Mark visual fallback for non-accessible UIs, simultaneous NPU/GPU/CPU scheduling with `ThermalManager` headroom elasticity, and an mTLS-authenticated local OpenAI/MCP server over USB-C/LAN.

## Mandatory Engineering & Safety Rules
1. **Kotlin & LiteRT-LM Version Alignment**:
   - `com.google.ai.edge.litertlm:litertlm-android:0.18.1` requires **Kotlin Gradle Plugin `2.3+`** (e.g., `2.3.21`). Never downgrade Kotlin below `2.3` when using `0.18.x`.
   - Core NPU dependencies:
     - `com.google.ai.edge.litertlm:litertlm-android:0.18.1`
     - `com.google.ai.edge.litert:litert-npu-runtime-qualcomm:2.3.0`
     - `com.qualcomm.qti:qnn-runtime:2.51.0`
   - Keep `packaging { jniLibs { useLegacyPackaging = true } }` so `.so` libraries extract into `context.applicationInfo.nativeLibraryDir`.
   - Any optional ML Kit GenAI dependency (e.g., `com.google.mlkit:genai-decision:1.0.0-alpha1`) MUST gracefully degrade to local LiteRT-LM / deterministic routing on ROMs without Android AICore or Gemini Nano 4—never crash or hard-require AICore.
2. **LiteRT-LM Lifecycle & Concurrency Safety**:
   - Always call `Engine(config).initialize()` off the main thread.
   - Drive `Engine` and `Conversation` from a **single dedicated single-thread executor**.
   - Never call `close()` twice on `Engine` or `Conversation`, and never bundle multi-GB `.litertlm` files inside `app/src/main/assets/`.
3. **Language Mirroring Rule (Anti-Hinglish Bleed)**:
   - Oryon must always reply in the exact language/script of the user's latest turn.
   - Never hardcode Hinglish or Hindi responses when the user writes in English. Understand English, Hindi, and Hinglish commands seamlessly in the router, but generate confirmations and chat replies in the user's active turn language.
4. **Agent Safety, Privacy & Reversibility**:
   - Never execute `EXTERNAL` or `DESTRUCTIVE` actions (sending SMS, modifying external accounts, deleting data, payments) without explicit user approval via `ConfirmPhoneActionSheetContent` and a `PendingPhoneAction` gate.
   - Never read or pass password fields, OTP/banking notifications, or API 34+ `isAccessibilityDataSensitive` UI nodes into any model prompt or vector index.
   - Every reversible state change (flashlight, DND, alarm) must emit a `VerifiedChangeRecord` with a working Undo handler.
5. **Zero-Regression Rust Rules**:
   - Never break `.gguf` (`mmap`, `Q4_K`, `Q6_K`, `Q4_0`, `Q8_0`) or `.bin` (`ORYN`) loading.
   - Never add `unsafe` blocks without documented safety invariants; keep `cargo test --locked` and `cargo check --locked` warning-free.
6. **Verification Gate Before Completing Any PR**:
   - Run `cd rust-core && cargo test --locked && cargo check --locked`.
   - Run `./gradlew testDebugUnitTest assembleDebug --no-daemon` (and `cargo ndk -t arm64-v8a -o ../app/src/main/jniLibs build --release` when Rust files change).
   - Run `git diff --check` to ensure zero whitespace or merge-conflict markers.
