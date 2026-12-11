use crate::config::MAX_SEQ_LEN;
use crate::gguf::load_gguf;
use crate::lora::LoraCartridgeManager;
use crate::model::{RunState, Transformer};
use crate::npu_qnn::{probe_hardware, qnn_status};
use crate::sampler::{Sampler, SamplerConfig};
use crate::tokenizer::{BpeTokenizer, MAX_TOKEN_BYTES};
use crate::vulkan_gpu::VulkanGpu;
use jni::objects::{JClass, JObject, JString, JValue};
use jni::sys::{jboolean, jfloat, jint, jlong, jstring, JNI_FALSE, JNI_TRUE};
use jni::JNIEnv;
use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const MAX_GEN_BYTES: usize = 1024 * 1024;
const STOP_MARKER_TAIL_CAP: usize = 64;

struct EngineHandle {
    model: Transformer,
    tokenizer: BpeTokenizer,
    state: RunState,
    backend_info: String,
    backend_mode: i32,
    active_backend: String,
    gpu: VulkanGpu,
    native_lib_dir: String,
    last_tokens: Vec<u32>,
}

fn compute_kv_reuse_prefix(prev: &[u32], next: &[u32], max_seq_len: usize) -> usize {
    if prev.is_empty() || next.len() <= 1 || next.len() >= max_seq_len {
        return 0;
    }
    let limit = prev.len().min(next.len() - 1);
    let mut common = 0usize;
    while common < limit && prev[common] == next[common] {
        common += 1;
    }
    common
}

fn reset_run_state(state: &mut RunState) {
    state.x.fill(0.0);
    state.xb.fill(0.0);
    state.xb2.fill(0.0);
    state.q.fill(0.0);
    state.k.fill(0.0);
    state.v.fill(0.0);
    state.att.fill(0.0);
    state.hb.fill(0.0);
    state.hb2.fill(0.0);
    state.logits.fill(0.0);
    state.key_cache.fill(0);
    state.key_cache_scales.fill(1.0);
    state.value_cache.fill(0);
    state.value_cache_scales.fill(1.0);
}

#[derive(Clone)]
struct EngineSlot {
    engine: Arc<Mutex<EngineHandle>>,
    cancelled: Arc<AtomicBool>,
}

static HANDLE_TABLE: OnceLock<Mutex<HashMap<jlong, EngineSlot>>> = OnceLock::new();
static NEXT_HANDLE_ID: AtomicI64 = AtomicI64::new(1);
static LORA_MANAGER: OnceLock<LoraCartridgeManager> = OnceLock::new();

fn lora_manager() -> &'static LoraCartridgeManager {
    LORA_MANAGER.get_or_init(LoraCartridgeManager::new)
}

fn handle_table() -> &'static Mutex<HashMap<jlong, EngineSlot>> {
    HANDLE_TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn insert_handle(handle: EngineHandle) -> jlong {
    let id = NEXT_HANDLE_ID.fetch_add(1, Ordering::Relaxed);
    let slot = EngineSlot {
        engine: Arc::new(Mutex::new(handle)),
        cancelled: Arc::new(AtomicBool::new(false)),
    };
    if let Ok(mut map) = handle_table().lock() {
        map.insert(id, slot);
        id
    } else {
        0
    }
}

fn get_slot(handle: jlong) -> Option<EngineSlot> {
    if handle <= 0 {
        return None;
    }
    handle_table().lock().ok()?.get(&handle).cloned()
}

fn remove_slot(handle: jlong) -> Option<EngineSlot> {
    if handle <= 0 {
        return None;
    }
    handle_table().lock().ok()?.remove(&handle)
}

fn clear_pending_jni_exception(env: &mut JNIEnv) {
    if env.exception_check().unwrap_or(false) {
        let _ = env.exception_clear();
    }
}

fn jstring_or_empty(env: &mut JNIEnv, text: &str) -> jstring {
    clear_pending_jni_exception(env);
    match env.new_string(text) {
        Ok(s) => s.into_raw(),
        Err(_) => {
            clear_pending_jni_exception(env);
            env.new_string("")
                .map(|s| s.into_raw())
                .unwrap_or(std::ptr::null_mut())
        }
    }
}

fn now_seed() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(42)
}

#[no_mangle]
pub extern "system" fn Java_com_oryon_ai_OryonEngine_nativeProbeHardware(
    mut env: JNIEnv,
    _class: JClass,
    native_lib_dir: JString,
) -> jstring {
    let text = catch_unwind(AssertUnwindSafe(|| {
        let dir: String = env
            .get_string(&native_lib_dir)
            .map(|s| s.into())
            .unwrap_or_else(|_| String::new());
        clear_pending_jni_exception(&mut env);
        probe_hardware(&dir).active_backend.to_string()
    }))
    .unwrap_or_else(|_| "CPU: ARM64 NEON".to_string());
    jstring_or_empty(&mut env, &text)
}

#[no_mangle]
pub extern "system" fn Java_com_oryon_ai_OryonEngine_nativeLoadModel(
    mut env: JNIEnv,
    _class: JClass,
    model_path: JString,
    tokenizer_path: JString,
    native_lib_dir: JString,
    max_ctx: jint,
) -> jlong {
    catch_unwind(AssertUnwindSafe(|| {
        let m_path: String = match env.get_string(&model_path) {
            Ok(s) => s.into(),
            Err(_) => {
                clear_pending_jni_exception(&mut env);
                return 0;
            }
        };
        let t_path: String = env
            .get_string(&tokenizer_path)
            .map(|s| s.into())
            .unwrap_or_default();
        clear_pending_jni_exception(&mut env);
        let lib_dir: String = env
            .get_string(&native_lib_dir)
            .map(|s| s.into())
            .unwrap_or_default();
        clear_pending_jni_exception(&mut env);

        let safe_max_ctx = if max_ctx <= 0 {
            256
        } else {
            (max_ctx as usize).clamp(1, MAX_SEQ_LEN)
        };

        let loaded = if m_path.to_lowercase().ends_with(".gguf") {
            load_gguf(&m_path, safe_max_ctx)
        } else {
            Transformer::load_oryn_with_cap(&m_path, safe_max_ctx).and_then(|m| {
                let tok = BpeTokenizer::load(&t_path)?;
                tok.validate_for_vocab_size(m.config.vocab_size)?;
                Ok((m, tok))
            })
        };

        match loaded {
            Ok((model, tokenizer)) => {
                let state = match RunState::try_new(&model.config) {
                    Ok(s) => s,
                    Err(_) => return 0,
                };
                let _hw = probe_hardware(&lib_dir);
                let gpu = VulkanGpu::probe();
                let active_backend = if gpu.available {
                    format!("GPU: {} (Vulkan)", gpu.name)
                } else {
                    "CPU: ARM64 NEON (6 threads)".to_string()
                };
                let info = format!(
                    "{:.2}M | {} | {:.1} MB RAM | {}",
                    model.config.param_count() as f64 / 1e6,
                    model.config.quant_type.name(),
                    model.estimated_ram_mb(),
                    active_backend
                );
                insert_handle(EngineHandle {
                    model,
                    tokenizer,
                    state,
                    backend_info: info,
                    backend_mode: 0,
                    active_backend,
                    gpu,
                    native_lib_dir: lib_dir,
                    last_tokens: Vec::new(),
                })
            }
            Err(_) => 0,
        }
    }))
    .unwrap_or(0)
}

#[no_mangle]
pub extern "system" fn Java_com_oryon_ai_OryonEngine_nativeModelInfo(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
) -> jstring {
    catch_unwind(AssertUnwindSafe(|| {
        clear_pending_jni_exception(&mut env);
        let Some(slot) = get_slot(handle) else {
            return std::ptr::null_mut();
        };
        let Ok(eng) = slot.engine.lock() else {
            return std::ptr::null_mut();
        };
        env.new_string(&eng.backend_info)
            .map(|s| s.into_raw())
            .unwrap_or_else(|_| {
                clear_pending_jni_exception(&mut env);
                std::ptr::null_mut()
            })
    }))
    .unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub extern "system" fn Java_com_oryon_ai_OryonEngine_nativeSetBackend(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
    mode: jint,
) -> jstring {
    let status = catch_unwind(AssertUnwindSafe(|| {
        let Some(slot) = get_slot(handle) else {
            return "CPU: ARM64 NEON (6 threads)".to_string();
        };
        let Ok(mut eng) = slot.engine.lock() else {
            return "CPU: ARM64 NEON (6 threads)".to_string();
        };
        let status = match mode {
            1 => "CPU: ARM64 NEON (6 threads)".to_string(),
            2 => {
                if eng.gpu.available {
                    format!("GPU: {} (Vulkan)", eng.gpu.gpu_name())
                } else {
                    "CPU: ARM64 NEON (Vulkan unavailable)".to_string()
                }
            }
            3 => {
                let (ok, qnn) = qnn_status(&eng.native_lib_dir);
                if ok {
                    qnn.to_string()
                } else {
                    format!("CPU: ARM64 NEON ({}; fallback)", qnn)
                }
            }
            _ => {
                if eng.gpu.available {
                    format!("GPU: {} (Vulkan)", eng.gpu.gpu_name())
                } else {
                    "CPU: ARM64 NEON (6 threads)".to_string()
                }
            }
        };
        eng.backend_mode = mode;
        eng.active_backend = status.clone();
        eng.backend_info = eng
            .backend_info
            .rsplit_once(" | ")
            .map(|(prefix, _)| format!("{} | {}", prefix, status))
            .unwrap_or_else(|| status.clone());
        status
    }))
    .unwrap_or_else(|_| "CPU: ARM64 NEON (6 threads)".to_string());
    jstring_or_empty(&mut env, &status)
}

#[no_mangle]
pub extern "system" fn Java_com_oryon_ai_OryonEngine_nativeCancelGeneration(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if let Some(slot) = get_slot(handle) {
            slot.cancelled.store(true, Ordering::Release);
        }
    }));
}

#[no_mangle]
pub extern "system" fn Java_com_oryon_ai_OryonEngine_nativeGenerate(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
    prompt: JString,
    max_tokens: jint,
    threads: jint,
    temperature: jfloat,
    min_p: jfloat,
    callback: JObject,
) -> jstring {
    let result_text = catch_unwind(AssertUnwindSafe(|| -> Option<String> {
        let Some(slot) = get_slot(handle) else {
            return None;
        };
        let Ok(mut eng_guard) = slot.engine.lock() else {
            return None;
        };
        let eng = &mut *eng_guard;
        let prompt_str: String = match env.get_string(&prompt) {
            Ok(s) => s.into(),
            Err(_) => {
                clear_pending_jni_exception(&mut env);
                return None;
            }
        };

        let n_threads = if threads <= 0 { 1 } else { (threads as usize).clamp(1, 8) };
        let max_gen = if max_tokens <= 0 { 1 } else { (max_tokens as usize).clamp(1, 1024) };
        let prompt_tokens = eng.tokenizer.encode(&prompt_str, eng.model.config.add_bos);
        let vocab_cap = eng
            .model
            .config
            .vocab_size
            .min(eng.model.token_embedding.rows());
        let max_pos = eng
            .model
            .config
            .max_seq_len
            .min(prompt_tokens.len().saturating_add(max_gen));

        let mut sampler = Sampler::new(
            SamplerConfig {
                temperature,
                min_p,
                ..Default::default()
            },
            now_seed(),
        );

        let mut history = Vec::with_capacity(max_pos);
        let raw_reuse = compute_kv_reuse_prefix(
            &eng.last_tokens,
            &prompt_tokens,
            eng.model.config.max_seq_len,
        );
        let reuse = if raw_reuse > 0
            && raw_reuse < max_pos
            && prompt_tokens[..raw_reuse].iter().all(|&t| (t as usize) < vocab_cap)
        {
            raw_reuse
        } else {
            0
        };
        eng.last_tokens.clear();
        if reuse == 0 {
            reset_run_state(&mut eng.state);
        } else {
            history.extend_from_slice(&prompt_tokens[..reuse]);
        }

        let mut pos = reuse;
        let mut gpu_executed = false;
        let mut prefill_aborted = false;
        let mut callback_failed = false;
        slot.cancelled.store(false, Ordering::Release);
        let active_lora = lora_manager().active_adapter();

        let expected_prefill_end = prompt_tokens.len().min(max_pos).min(eng.model.config.max_seq_len);
        for &pt in &prompt_tokens[reuse..] {
            let pt_idx = pt as usize;
            if pos >= max_pos
                || pos >= eng.model.config.max_seq_len
                || pt_idx >= vocab_cap
                || slot.cancelled.load(Ordering::Acquire)
            {
                prefill_aborted = pos < expected_prefill_end;
                break;
            }
            if eng.backend_mode == 2 {
                eng.model.forward_with_lora(
                    pt_idx,
                    pos,
                    &mut eng.state,
                    n_threads,
                    Some(&mut eng.gpu),
                    &mut gpu_executed,
                    active_lora.as_deref(),
                );
            } else {
                eng.model.forward_with_lora(
                    pt_idx,
                    pos,
                    &mut eng.state,
                    n_threads,
                    None,
                    &mut gpu_executed,
                    active_lora.as_deref(),
                );
            }
            history.push(pt);
            pos += 1;
        }

        let t0 = Instant::now();
        let mut generated = 0usize;
        let mut total_bytes = 0usize;
        let mut tail_out = String::with_capacity(STOP_MARKER_TAIL_CAP);

        while !prefill_aborted
            && generated < max_gen
            && pos < max_pos
            && pos < eng.model.config.max_seq_len
            && total_bytes < MAX_GEN_BYTES
        {
            if slot.cancelled.load(Ordering::Acquire) {
                break;
            }
            let next_tok = sampler.sample(&mut eng.state.logits, &history);
            let next_idx = next_tok as usize;
            if next_tok == eng.tokenizer.eos_id || next_idx >= vocab_cap {
                break;
            }
            let mut piece = eng.tokenizer.decode_token(next_tok);
            if piece.len() > MAX_TOKEN_BYTES {
                piece.truncate(MAX_TOKEN_BYTES);
                while !piece.is_char_boundary(piece.len()) && !piece.is_empty() {
                    piece.pop();
                }
            }
            let remaining_budget = MAX_GEN_BYTES.saturating_sub(total_bytes);
            if piece.len() > remaining_budget {
                piece.truncate(remaining_budget);
                while !piece.is_char_boundary(piece.len()) && !piece.is_empty() {
                    piece.pop();
                }
            }
            total_bytes = total_bytes.saturating_add(piece.len());
            tail_out.push_str(&piece);
            if tail_out.len() > STOP_MARKER_TAIL_CAP {
                let mut trim_from = tail_out.len() - STOP_MARKER_TAIL_CAP;
                while !tail_out.is_char_boundary(trim_from) && trim_from < tail_out.len() {
                    trim_from += 1;
                }
                tail_out.drain(..trim_from);
            }

            // Release the local JString reference immediately on every token and bail on Java exceptions.
            let callback_ok = env
                .with_local_frame(16, |env| -> jni::errors::Result<()> {
                    let jpiece = env.new_string(&piece)?;
                    env.call_method(
                        &callback,
                        "onToken",
                        "(Ljava/lang/String;)V",
                        &[JValue::Object(&jpiece)],
                    )?;
                    Ok(())
                })
                .is_ok()
                && !env.exception_check().unwrap_or(true);
            if !callback_ok {
                clear_pending_jni_exception(&mut env);
                callback_failed = true;
                break;
            }

            if tail_out.ends_with("\n\nQ:") || tail_out.ends_with("<|im_end|>") {
                break;
            }

            history.push(next_tok);
            if eng.backend_mode == 2 {
                eng.model.forward_with_lora(
                    next_idx,
                    pos,
                    &mut eng.state,
                    n_threads,
                    Some(&mut eng.gpu),
                    &mut gpu_executed,
                    active_lora.as_deref(),
                );
            } else {
                eng.model.forward_with_lora(
                    next_idx,
                    pos,
                    &mut eng.state,
                    n_threads,
                    None,
                    &mut gpu_executed,
                    active_lora.as_deref(),
                );
            }
            pos += 1;
            generated += 1;
        }

        let secs = t0.elapsed().as_secs_f64().max(1e-6);
        let cancelled = slot.cancelled.load(Ordering::Acquire);
        if prefill_aborted || callback_failed {
            eng.last_tokens.clear();
            reset_run_state(&mut eng.state);
        } else {
            eng.last_tokens = history;
        }
        let displayed_backend = if eng.backend_mode == 2 && gpu_executed {
            format!("GPU: {} (Vulkan)", eng.gpu.gpu_name())
        } else if eng.backend_mode == 2 {
            "CPU: ARM64 NEON (Vulkan unavailable)".to_string()
        } else {
            eng.active_backend.clone()
        };
        Some(format!(
            "{} tokens | {:.1} tok/s | {}{}",
            generated,
            generated as f64 / secs,
            displayed_backend,
            if cancelled { " | cancelled" } else { "" }
        ))
    }));

    clear_pending_jni_exception(&mut env);
    match result_text {
        Ok(Some(stats)) => env
            .new_string(stats)
            .map(|s| s.into_raw())
            .unwrap_or_else(|_| {
                clear_pending_jni_exception(&mut env);
                std::ptr::null_mut()
            }),
        Ok(None) => std::ptr::null_mut(),
        Err(_) => env
            .new_string("0 tokens | error: native panic recovered")
            .map(|s| s.into_raw())
            .unwrap_or_else(|_| {
                clear_pending_jni_exception(&mut env);
                std::ptr::null_mut()
            }),
    }
}

#[no_mangle]
pub extern "system" fn Java_com_oryon_ai_OryonEngine_nativeResetState(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let Some(slot) = get_slot(handle) else {
            return;
        };
        slot.cancelled.store(true, Ordering::Release);
        if let Ok(mut eng) = slot.engine.lock() {
            eng.last_tokens.clear();
            reset_run_state(&mut eng.state);
        };
    }));
}

#[no_mangle]
pub extern "system" fn Java_com_oryon_ai_OryonEngine_nativeRelease(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        drop(remove_slot(handle));
    }));
}

#[no_mangle]
pub extern "system" fn Java_com_oryon_ai_OryonEngine_nativeLoadLora(
    mut env: JNIEnv,
    _class: JClass,
    path: JString,
) -> jboolean {
    let ok = catch_unwind(AssertUnwindSafe(|| -> bool {
        let p: String = match env.get_string(&path) {
            Ok(s) => s.into(),
            Err(_) => {
                clear_pending_jni_exception(&mut env);
                return false;
            }
        };
        lora_manager().load_from_file(&p).is_ok()
    }))
    .unwrap_or(false);
    clear_pending_jni_exception(&mut env);
    if ok { JNI_TRUE } else { JNI_FALSE }
}

#[no_mangle]
pub extern "system" fn Java_com_oryon_ai_OryonEngine_nativeUnloadLora(
    _env: JNIEnv,
    _class: JClass,
) -> jboolean {
    let unloaded = catch_unwind(AssertUnwindSafe(|| lora_manager().unload())).unwrap_or(false);
    if unloaded { JNI_TRUE } else { JNI_FALSE }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{ModelConfig, QuantType};
    use crate::model::LayerWeights;
    use crate::quant::WeightMatrix;

    fn dummy_engine() -> EngineHandle {
        let cfg = ModelConfig {
            quant_type: QuantType::F32,
            vocab_size: 4,
            dim: 4,
            hidden_dim: 4,
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 2,
            max_seq_len: 8,
            rope_theta: 10000.0,
            rms_eps: 1e-5,
            tied_embeddings: true,
            add_bos: false,
            head_dim_override: None,
        };
        let state = RunState::try_new(&cfg).unwrap();
        let eye = |r: usize, c: usize| WeightMatrix::F32 {
            rows: r,
            cols: c,
            data: vec![0.0; r * c],
        };
        let model = Transformer {
            config: cfg,
            token_embedding: eye(4, 4),
            layers: vec![LayerWeights {
                attn_norm: vec![1.0; 4],
                wq: eye(4, 4),
                wk: eye(4, 4),
                wv: eye(4, 4),
                wo: eye(4, 4),
                ffn_norm: vec![1.0; 4],
                w_gate: eye(4, 4),
                w_up: eye(4, 4),
                w_down: eye(4, 4),
            }],
            final_norm: vec![1.0; 4],
            lm_head: None,
        };
        let tokenizer = BpeTokenizer::from_gguf_vocab(vec![b"a".to_vec(); 4], 0, 1);
        EngineHandle {
            model,
            tokenizer,
            state,
            backend_info: "test".to_string(),
            backend_mode: 1,
            active_backend: "CPU".to_string(),
            gpu: VulkanGpu::probe(),
            native_lib_dir: String::new(),
            last_tokens: Vec::new(),
        }
    }

    #[test]
    fn handle_table_double_release_and_concurrent_borrow_safe() {
        let id = insert_handle(dummy_engine());
        assert!(id > 0);
        let borrowed = get_slot(id).expect("slot present");
        let _guard = borrowed.engine.lock().unwrap();
        // Removing while borrowed only drops after guard is released; second removal is a no-op.
        let removed_first = remove_slot(id);
        assert!(removed_first.is_some());
        assert!(remove_slot(id).is_none());
        assert!(get_slot(id).is_none());
    }

    #[test]
    fn kv_reuse_prefix_handles_empty_identical_divergent_and_overflow() {
        assert_eq!(compute_kv_reuse_prefix(&[], &[1, 2, 3], 128), 0);
        assert_eq!(compute_kv_reuse_prefix(&[1, 2, 3], &[1], 128), 0);
        assert_eq!(compute_kv_reuse_prefix(&[1, 2, 3, 4], &[1, 2, 3, 4, 5], 128), 4);
        assert_eq!(compute_kv_reuse_prefix(&[1, 2, 3, 4], &[1, 2, 3, 4], 128), 3);
        assert_eq!(compute_kv_reuse_prefix(&[1, 2, 9, 4], &[1, 2, 3, 4, 5], 128), 2);
        assert_eq!(compute_kv_reuse_prefix(&[1, 2, 3], &[1, 2, 3, 4], 4), 0);
    }
}
