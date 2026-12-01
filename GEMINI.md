# GEMINI.md — Oryon AI (`Aryan63-Prime/Oryon`)

## Project Overview
Oryon AI is a standalone, offline Android LLM app (`arm64-v8a`, Jetpack Compose + Rust JNI + LiteRT-LM) built and tuned specifically for the **iQOO 13 (Qualcomm Snapdragon 8 Elite / SM8750, 12 GB LPDDR5X Ultra, UFS 4.1)**.

## Target Hardware & Performance Constraints
- **SoC**: Qualcomm Snapdragon 8 Elite (`SM8750`, 3nm)
  - **CPU**: 2× 4.32 GHz Oryon V2 Prime + 6× 3.53 GHz Oryon V2 Performance (`aarch64`, `+neon,+dotprod,+i8mm,+fp16`)
  - **GPU**: Adreno 830 (`1.1 GHz`, Vulkan 1.3, 12 MB GMEM)
  - **NPU**: Qualcomm Hexagon HTP **V79** (Scalar + 1024-bit HVX + 2D HMX + VTCM SRAM)
- **RAM Budget**: 12 GB LPDDR5X Ultra (~7–8 GB safe free budget under Android 15). Always use `mmap` for `.gguf` weights, quantized `Q8_0` KV-cache, and `android:largeHeap="true"`.

## Repository Architecture
- `rust-core/`: Native Rust shared library (`liboryon_lm.so`, compiled via `cargo-ndk` for `arm64-v8a`).
  - Handles `.gguf` (v2/v3: `Q4_K`, `Q6_K`, `Q4_0`, `Q8_0`, `F16`, `F32`) and `.bin` (`ORYN`) models on **CPU (ARM64 NEON)** and **GPU (Adreno 830 Vulkan)**.
  - Keep Rust dependencies minimal and pure-Rust (no heavy C/C++ build-time SDKs like `shaderc`).
- `app/`: Android Jetpack Compose Material 3 app (`com.oryon.ai`, `minSdk = 29`, `targetSdk = 35`, `abiFilters += "arm64-v8a"`).
  - `OryonEngine.kt`: JNI bridge to `liboryon_lm.so`.
  - `NpuLiteRtEngine.kt`: Kotlin LiteRT-LM wrapper for `.litertlm` AOT-compiled models on the Hexagon V79 NPU.
  - `MainActivity.kt`: Dark-mode streaming chat UI, CPU/GPU/NPU backend chips, thread/temperature controls, Stop/Clear Chat, and Android SAF model picker.
- `.github/workflows/build-apk.yml`: Automated ARM64 Rust + Gradle debug APK build.

## Mandatory Rules for Agent Changes
1. **Kotlin & LiteRT-LM Version Alignment**:
   - `com.google.ai.edge.litertlm:litertlm-android:0.18.1` requires **Kotlin Gradle Plugin `2.3+`** (e.g., `2.3.21`). Never downgrade Kotlin below `2.3` when using `0.18.x`.
   - Use Google Maven / Maven Central NPU artifacts:
     - `com.google.ai.edge.litertlm:litertlm-android:0.18.1`
     - `com.google.ai.edge.litert:litert-npu-runtime-qualcomm:2.3.0`
     - `com.qualcomm.qti:qnn-runtime:2.51.0`
   - Keep `packaging { jniLibs { useLegacyPackaging = true } }` so `.so` libraries extract into `context.applicationInfo.nativeLibraryDir`.
2. **LiteRT-LM Lifecycle Safety**:
   - Always call `Engine(config).initialize()` off the main thread.
   - Drive `Engine` and `Conversation` from a **single dedicated single-thread executor**.
   - Never call `close()` twice on `Engine` or `Conversation`, and never bundle multi-GB `.litertlm` files inside `app/src/main/assets/`.
3. **Zero-Regression Rust Rules**:
   - Never break `.gguf` (`mmap`, `Q4_K`, `Q6_K`, `Q4_0`, `Q8_0`) or `.bin` (`ORYN`) loading.
   - Never add `unsafe` blocks without clear invariants; keep `cargo test` and `cargo check` warning-free.
4. **Verification Gate Before Finishing Any PR**:
   - Run `cd rust-core && cargo test && cargo check`.
   - Ensure `cargo ndk -t arm64-v8a -o ../app/src/main/jniLibs build --release` and `gradle assembleDebug` succeed cleanly (or verify via `.github/workflows/build-apk.yml`).
   - Run `git diff --check` to ensure zero whitespace/conflict issues.
