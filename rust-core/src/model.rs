use crate::config::{ModelConfig, QuantType};
use crate::lora::LoraAdapter;
use crate::quant::WeightMatrix;
use crate::vulkan_gpu::VulkanGpu;
use crate::tensor::{apply_rope_head, rms_norm, silu, softmax_inplace};
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;

pub struct LayerWeights {
    pub attn_norm: Vec<f32>,
    pub wq: WeightMatrix,
    pub wk: WeightMatrix,
    pub wv: WeightMatrix,
    pub wo: WeightMatrix,
    pub ffn_norm: Vec<f32>,
    pub w_gate: WeightMatrix,
    pub w_up: WeightMatrix,
    pub w_down: WeightMatrix,
}

pub struct Transformer {
    pub config: ModelConfig,
    pub token_embedding: WeightMatrix,
    pub layers: Vec<LayerWeights>,
    pub final_norm: Vec<f32>,
    pub lm_head: Option<WeightMatrix>,
}

pub struct RunState {
    pub x: Vec<f32>,
    pub xb: Vec<f32>,
    pub xb2: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub att: Vec<f32>,
    pub hb: Vec<f32>,
    pub hb2: Vec<f32>,
    pub logits: Vec<f32>,
    pub key_cache: Vec<i8>,
    pub key_cache_scales: Vec<f32>,
    pub value_cache: Vec<i8>,
    pub value_cache_scales: Vec<f32>,
}

impl RunState {
    pub fn try_new(cfg: &ModelConfig) -> io::Result<Self> {
        cfg.checked_runstate_bytes()?;
        let q_dim = cfg.q_dim();
        let xb_dim = cfg.dim.max(q_dim);
        let kv_dim = cfg.kv_dim();
        let cache_size = cfg.n_layers * cfg.max_seq_len * kv_dim;
        let kv_blocks_per_pos = kv_dim.div_ceil(32);
        let scale_size = cfg.n_layers * cfg.max_seq_len * kv_blocks_per_pos;
        Ok(Self {
            x: vec![0.0; cfg.dim],
            xb: vec![0.0; xb_dim],
            xb2: vec![0.0; cfg.dim],
            q: vec![0.0; q_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            att: vec![0.0; cfg.n_heads * cfg.max_seq_len],
            hb: vec![0.0; cfg.hidden_dim],
            hb2: vec![0.0; cfg.hidden_dim],
            logits: vec![0.0; cfg.vocab_size],
            key_cache: vec![0; cache_size],
            key_cache_scales: vec![1.0; scale_size],
            value_cache: vec![0; cache_size],
            value_cache_scales: vec![1.0; scale_size],
        })
    }

    pub fn new(cfg: &ModelConfig) -> Self {
        Self::try_new(cfg).expect("RunState config exceeded memory bounds")
    }
}

impl Transformer {
    pub fn forward(&self, token: usize, pos: usize, state: &mut RunState, n_threads: usize,
        gpu: Option<&mut VulkanGpu>, gpu_executed: &mut bool) {
        self.forward_with_lora(token, pos, state, n_threads, gpu, gpu_executed, None);
    }

    pub fn forward_with_lora(
        &self,
        token: usize,
        pos: usize,
        state: &mut RunState,
        n_threads: usize,
        mut gpu: Option<&mut VulkanGpu>,
        gpu_executed: &mut bool,
        lora: Option<&LoraAdapter>,
    ) {
        let cfg = &self.config;
        let kv_dim = cfg.kv_dim();
        let q_dim = cfg.q_dim();
        let head_dim = if cfg.n_heads > 0 { cfg.head_dim() } else { 0 };
        let kv_mul = if cfg.n_kv_heads > 0 { cfg.n_heads / cfg.n_kv_heads } else { 0 };
        if token >= cfg.vocab_size
            || token >= self.token_embedding.rows()
            || pos >= cfg.max_seq_len
            || cfg.vocab_size == 0
            || cfg.dim == 0
            || q_dim == 0
            || kv_dim == 0
            || head_dim == 0
            || kv_mul == 0
            || self.layers.len() < cfg.n_layers
            || self.final_norm.len() < cfg.dim
            || state.x.len() < cfg.dim
            || state.xb.len() < cfg.dim.max(q_dim)
            || state.xb2.len() < cfg.dim
            || state.q.len() < q_dim
            || state.k.len() < kv_dim
            || state.v.len() < kv_dim
            || state.hb.len() < cfg.hidden_dim
            || state.hb2.len() < cfg.hidden_dim
            || state.logits.len() < cfg.vocab_size
            || state.att.len() < cfg.n_heads.saturating_mul(cfg.max_seq_len)
        {
            state.logits.fill(0.0);
            return;
        }
        let dim = cfg.dim;
        let kv_blocks_per_pos = kv_dim.div_ceil(32);
        let inv_sqrt_hd = 1.0 / (head_dim as f32).sqrt();
        let mut lora_scratch = [0.0f32; 128];

        self.token_embedding.dequantize_row(token, &mut state.x);

        for l in 0..cfg.n_layers {
            let layer = &self.layers[l];

            rms_norm(&mut state.xb[..dim], &state.x, &layer.attn_norm, cfg.rms_eps);
            if let Some(gpu) = gpu.as_deref_mut() {
                if gpu.dispatch_matvec(&layer.wq, &state.xb[..dim], &mut state.q) {
                    *gpu_executed = true;
                } else {
                    layer.wq.matvec(&state.xb[..dim], &mut state.q, n_threads);
                }
            } else {
                layer.wq.matvec(&state.xb[..dim], &mut state.q, n_threads);
            }
            if let Some(adapter) = lora {
                apply_layer_lora(adapter, l, "q_proj", &state.xb[..dim], &mut state.q, &mut lora_scratch);
            }
            if let Some(gpu) = gpu.as_deref_mut() {
                if !gpu.dispatch_matvec(&layer.wk, &state.xb[..dim], &mut state.k) {
                    layer.wk.matvec(&state.xb[..dim], &mut state.k, n_threads);
                } else {
                    *gpu_executed = true;
                }
                if !gpu.dispatch_matvec(&layer.wv, &state.xb[..dim], &mut state.v) {
                    layer.wv.matvec(&state.xb[..dim], &mut state.v, n_threads);
                } else {
                    *gpu_executed = true;
                }
            } else {
                layer.wk.matvec(&state.xb[..dim], &mut state.k, n_threads);
                layer.wv.matvec(&state.xb[..dim], &mut state.v, n_threads);
            }
            if let Some(adapter) = lora {
                apply_layer_lora(adapter, l, "v_proj", &state.xb[..dim], &mut state.v, &mut lora_scratch);
            }

            for h in 0..cfg.n_heads {
                let q_head = &mut state.q[h * head_dim..(h + 1) * head_dim];
                apply_rope_head(q_head, pos, head_dim, cfg.rope_theta);
            }
            for h in 0..cfg.n_kv_heads {
                let k_head = &mut state.k[h * head_dim..(h + 1) * head_dim];
                apply_rope_head(k_head, pos, head_dim, cfg.rope_theta);
            }

            let loff = l * cfg.max_seq_len * kv_dim;
            let scale_loff = l * cfg.max_seq_len * kv_blocks_per_pos;
            let val_pos_off = loff + pos * kv_dim;
            let scale_pos_off = scale_loff + pos * kv_blocks_per_pos;
            quantize_q8_cache(&state.k, &mut state.key_cache, &mut state.key_cache_scales, val_pos_off, scale_pos_off);
            quantize_q8_cache(&state.v, &mut state.value_cache, &mut state.value_cache_scales, val_pos_off, scale_pos_off);

            state.xb[..q_dim].fill(0.0);
            for h in 0..cfg.n_heads {
                let q_head = &state.q[h * head_dim..(h + 1) * head_dim];
                let att_slice = &mut state.att[h * cfg.max_seq_len..h * cfg.max_seq_len + pos + 1];
                let kv_h = h / kv_mul;

                for t in 0..=pos {
                    let k_off = loff + t * kv_dim + kv_h * head_dim;
                    let k_scale_base = scale_loff + t * kv_blocks_per_pos;
                    let mut score = 0.0f32;
                    for i in 0..head_dim {
                        let pos_elem = kv_h * head_dim + i;
                        let k_val = dequant_q8_cache(&state.key_cache, &state.key_cache_scales, k_off + i, k_scale_base + pos_elem / 32);
                        score += q_head[i] * k_val;
                    }
                    att_slice[t] = score * inv_sqrt_hd;
                }

                softmax_inplace(att_slice);

                let out_head = &mut state.xb[h * head_dim..(h + 1) * head_dim];
                for t in 0..=pos {
                    let a = att_slice[t];
                    let v_off = loff + t * kv_dim + kv_h * head_dim;
                    let v_scale_base = scale_loff + t * kv_blocks_per_pos;
                    for i in 0..head_dim {
                        let pos_elem = kv_h * head_dim + i;
                        out_head[i] += a * dequant_q8_cache(&state.value_cache, &state.value_cache_scales, v_off + i, v_scale_base + pos_elem / 32);
                    }
                }
            }

            if let Some(gpu) = gpu.as_deref_mut() {
                if !gpu.dispatch_matvec(&layer.wo, &state.xb[..q_dim], &mut state.xb2) {
                    layer.wo.matvec(&state.xb[..q_dim], &mut state.xb2, n_threads);
                } else { *gpu_executed = true; }
            } else { layer.wo.matvec(&state.xb[..q_dim], &mut state.xb2, n_threads); }
            if let Some(adapter) = lora {
                apply_layer_lora(adapter, l, "o_proj", &state.xb[..q_dim], &mut state.xb2, &mut lora_scratch);
            }
            for i in 0..dim {
                state.x[i] += state.xb2[i];
            }

            rms_norm(&mut state.xb[..dim], &state.x, &layer.ffn_norm, cfg.rms_eps);
            if let Some(gpu) = gpu.as_deref_mut() {
                if !gpu.dispatch_matvec(&layer.w_gate, &state.xb[..dim], &mut state.hb) {
                    layer.w_gate.matvec(&state.xb[..dim], &mut state.hb, n_threads);
                } else { *gpu_executed = true; }
                if !gpu.dispatch_matvec(&layer.w_up, &state.xb[..dim], &mut state.hb2) {
                    layer.w_up.matvec(&state.xb[..dim], &mut state.hb2, n_threads);
                } else { *gpu_executed = true; }
            } else {
                layer.w_gate.matvec(&state.xb[..dim], &mut state.hb, n_threads);
                layer.w_up.matvec(&state.xb[..dim], &mut state.hb2, n_threads);
            }
            for i in 0..cfg.hidden_dim {
                state.hb[i] = silu(state.hb[i]) * state.hb2[i];
            }
            if let Some(gpu) = gpu.as_deref_mut() {
                if !gpu.dispatch_matvec(&layer.w_down, &state.hb, &mut state.xb2) {
                    layer.w_down.matvec(&state.hb, &mut state.xb2, n_threads);
                } else { *gpu_executed = true; }
            } else { layer.w_down.matvec(&state.hb, &mut state.xb2, n_threads); }
            for i in 0..dim {
                state.x[i] += state.xb2[i];
            }
        }

        rms_norm(&mut state.xb[..dim], &state.x, &self.final_norm, cfg.rms_eps);
        match &self.lm_head {
            Some(head) => dispatch_one(head, &state.xb[..dim], &mut state.logits, n_threads, gpu.as_deref_mut(), gpu_executed),
            None => dispatch_one(&self.token_embedding, &state.xb[..dim], &mut state.logits, n_threads, gpu.as_deref_mut(), gpu_executed),
        }
    }

    pub fn load_oryn<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        Self::load_oryn_with_cap(path, crate::config::MAX_SEQ_LEN)
    }

    pub fn load_oryn_with_cap<P: AsRef<Path>>(path: P, max_seq_cap: usize) -> io::Result<Self> {
        let file = File::open(path)?;
        let file_len = usize::try_from(file.metadata()?.len()).unwrap_or(usize::MAX);
        if file_len < crate::config::HEADER_SIZE {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "ORYN checkpoint truncated",
            ));
        }
        let mut r = BufReader::new(file);
        let config = ModelConfig::read_from_with_cap(&mut r, max_seq_cap)?;

        let q = config.quant_type;
        let dim = config.dim;
        let kv_dim = config.kv_dim();
        let hidden = config.hidden_dim;

        let mut remaining = file_len - crate::config::HEADER_SIZE;
        let expect_matrix = |rem: &mut usize, rows: usize, cols: usize| -> io::Result<()> {
            let total = rows.checked_mul(cols).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "ORYN tensor dimensions overflow")
            })?;
            let needed = match q {
                QuantType::F32 => total.checked_mul(4),
                QuantType::Q8_0 => (total / 32).checked_mul(4 + 32),
                QuantType::Q4_0 => (total / 32).checked_mul(4 + 16),
                QuantType::Q4_K | QuantType::Q6_K => None,
            }
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "ORYN tensor byte size overflow"))?;
            if needed > *rem {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "ORYN tensor extends past end of file",
                ));
            }
            *rem -= needed;
            Ok(())
        };
        let expect_f32_vec = |rem: &mut usize, len: usize| -> io::Result<()> {
            let needed = len.checked_mul(4).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "ORYN norm vector size overflow")
            })?;
            if needed > *rem {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "ORYN norm vector extends past end of file",
                ));
            }
            *rem -= needed;
            Ok(())
        };

        expect_matrix(&mut remaining, config.vocab_size, dim)?;
        let token_embedding = WeightMatrix::read_from(&mut r, config.vocab_size, dim, q)?;
        let mut layers = Vec::with_capacity(config.n_layers);
        for _ in 0..config.n_layers {
            expect_f32_vec(&mut remaining, dim)?;
            let attn_norm = read_f32_vec(&mut r, dim)?;
            expect_matrix(&mut remaining, dim, dim)?;
            let wq = WeightMatrix::read_from(&mut r, dim, dim, q)?;
            expect_matrix(&mut remaining, kv_dim, dim)?;
            let wk = WeightMatrix::read_from(&mut r, kv_dim, dim, q)?;
            expect_matrix(&mut remaining, kv_dim, dim)?;
            let wv = WeightMatrix::read_from(&mut r, kv_dim, dim, q)?;
            expect_matrix(&mut remaining, dim, dim)?;
            let wo = WeightMatrix::read_from(&mut r, dim, dim, q)?;
            expect_f32_vec(&mut remaining, dim)?;
            let ffn_norm = read_f32_vec(&mut r, dim)?;
            expect_matrix(&mut remaining, hidden, dim)?;
            let w_gate = WeightMatrix::read_from(&mut r, hidden, dim, q)?;
            expect_matrix(&mut remaining, hidden, dim)?;
            let w_up = WeightMatrix::read_from(&mut r, hidden, dim, q)?;
            expect_matrix(&mut remaining, dim, hidden)?;
            let w_down = WeightMatrix::read_from(&mut r, dim, hidden, q)?;
            layers.push(LayerWeights {
                attn_norm,
                wq,
                wk,
                wv,
                wo,
                ffn_norm,
                w_gate,
                w_up,
                w_down,
            });
        }
        expect_f32_vec(&mut remaining, dim)?;
        let final_norm = read_f32_vec(&mut r, dim)?;
        let lm_head = if config.tied_embeddings {
            None
        } else {
            expect_matrix(&mut remaining, config.vocab_size, dim)?;
            Some(WeightMatrix::read_from(&mut r, config.vocab_size, dim, q)?)
        };

        Ok(Self {
            config,
            token_embedding,
            layers,
            final_norm,
            lm_head,
        })
    }

    pub fn estimated_ram_mb(&self) -> f64 {
        let bytes_per_weight = match self.config.quant_type {
            QuantType::F32 => 4.0,
            QuantType::Q8_0 => 1.125,
            QuantType::Q4_0 => 0.625,
            QuantType::Q4_K => 0.5625,
            QuantType::Q6_K => 0.8203125,
        };
        let weight_bytes = (self.config.param_count() as f64) * bytes_per_weight;
        let kv_bytes = (2.0 * self.config.n_layers as f64 * self.config.max_seq_len as f64 * self.config.kv_dim() as f64)
            * (1.0 + 4.0 / 32.0);
        (weight_bytes + kv_bytes) / (1024.0 * 1024.0)
    }
}

fn read_f32_vec<R: Read>(r: &mut R, len: usize) -> io::Result<Vec<f32>> {
    let byte_len = len
        .checked_mul(4)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "f32 vec size overflow"))?;
    let mut raw = vec![0u8; byte_len];
    r.read_exact(&mut raw)?;
    Ok(raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

fn quantize_q8_cache(
    src: &[f32],
    dst: &mut [i8],
    scales: &mut [f32],
    val_offset: usize,
    scale_offset: usize,
) {
    for (block_index, block) in src.chunks(32).enumerate() {
        let mut max_abs = 0.0f32;
        for &v in block {
            if v.is_finite() {
                max_abs = max_abs.max(v.abs());
            }
        }
        let scale = if max_abs.is_finite() && max_abs > 0.0 {
            max_abs / 127.0
        } else {
            1.0
        };
        let cache_block = scale_offset + block_index;
        if cache_block < scales.len() {
            scales[cache_block] = scale;
        }
        for (i, &v) in block.iter().enumerate() {
            let index = val_offset + block_index * 32 + i;
            if index < dst.len() {
                let safe_v = if v.is_finite() { v } else { 0.0 };
                dst[index] = (safe_v / scale).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }
}

fn dequant_q8_cache(cache: &[i8], scales: &[f32], index: usize, scale_block: usize) -> f32 {
    let scale = scales
        .get(scale_block)
        .copied()
        .filter(|s| s.is_finite())
        .unwrap_or(1.0);
    cache.get(index).map(|&v| v as f32 * scale).unwrap_or(0.0)
}

fn apply_layer_lora(
    adapter: &LoraAdapter,
    layer_idx: usize,
    proj: &str,
    input: &[f32],
    output: &mut [f32],
    scratch: &mut [f32; 128],
) {
    use std::io::Write;
    let mut key_buf = [0u8; 48];
    let mut cursor = &mut key_buf[..];
    if write!(cursor, "layers.{layer_idx}.{proj}").is_err() {
        return;
    }
    let rem = cursor.len();
    let written = 48 - rem;
    if let Ok(key) = std::str::from_utf8(&key_buf[..written]) {
        adapter.apply_delta(key, input, output, scratch);
    }
}

fn dispatch_one(
    matrix: &WeightMatrix,
    input: &[f32],
    output: &mut [f32],
    threads: usize,
    gpu: Option<&mut VulkanGpu>,
    gpu_executed: &mut bool,
) {
    if let Some(gpu) = gpu {
        if gpu.dispatch_matvec(matrix, input, output) {
            *gpu_executed = true;
            return;
        }
    }
    matrix.matvec(input, output, threads);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::BpeTokenizer;
    use std::path::Path;

    #[test]
    fn bundled_micro_oryn_model_loads_and_runs_forward() {
        let model_path = Path::new("../app/src/main/assets/oryon_micro_q8.bin");
        let tok_path = Path::new("../app/src/main/assets/tokenizer.bin");
        if !model_path.exists() || !tok_path.exists() {
            return;
        }
        let model = Transformer::load_oryn_with_cap(model_path, 256).expect("micro model loads");
        let tok = BpeTokenizer::load(tok_path).expect("tokenizer loads");
        tok.validate_for_vocab_size(model.config.vocab_size)
            .expect("vocab aligns with model");
        let mut state = RunState::try_new(&model.config).expect("RunState allocates");
        let ids = tok.encode("hello", model.config.add_bos);
        assert!(!ids.is_empty());
        let mut gpu_exec = false;
        for (pos, &id) in ids.iter().enumerate() {
            model.forward(id as usize, pos, &mut state, 1, None, &mut gpu_exec);
        }
        assert!(state.logits.iter().all(|v| v.is_finite()));
        // OOB token id must not panic
        model.forward(usize::MAX / 2, 0, &mut state, 1, None, &mut gpu_exec);
    }

    #[test]
    fn kv_cache_scale_blocks_do_not_overlap_when_kv_dim_not_mult_32() {
        let cfg = ModelConfig {
            quant_type: QuantType::F32,
            vocab_size: 8,
            dim: 8,
            hidden_dim: 8,
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 1, // kv_dim = 4 (< 32)
            max_seq_len: 4,
            rope_theta: 10000.0,
            rms_eps: 1e-5,
            tied_embeddings: true,
            add_bos: false,
            head_dim_override: None,
        };
        let mut st = RunState::try_new(&cfg).unwrap();
        let kv0 = [127.0f32, 0.0, 0.0, 0.0];
        let kv1 = [1.0f32, 0.0, 0.0, 0.0];
        let kv_dim = cfg.kv_dim();
        let blocks_per_pos = kv_dim.div_ceil(32);
        quantize_q8_cache(&kv0, &mut st.key_cache, &mut st.key_cache_scales, 0, 0);
        quantize_q8_cache(&kv1, &mut st.key_cache, &mut st.key_cache_scales, kv_dim, blocks_per_pos);
        let d0 = dequant_q8_cache(&st.key_cache, &st.key_cache_scales, 0, 0);
        let d1 = dequant_q8_cache(&st.key_cache, &st.key_cache_scales, kv_dim, blocks_per_pos);
        assert!((d0 - 127.0).abs() < 1e-2, "pos 0 clobbered: got {}", d0);
        assert!((d1 - 1.0).abs() < 1e-2, "pos 1 wrong: got {}", d1);
    }

    #[test]
    fn kv_cache_sanitizes_inf_and_nan_without_producing_nan() {
        let mut cache = vec![0i8; 32];
        let mut scales = vec![1.0f32; 1];
        let src = [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 2.0, -2.0];
        quantize_q8_cache(&src, &mut cache, &mut scales, 0, 0);
        assert!(scales[0].is_finite());
        for i in 0..src.len() {
            let v = dequant_q8_cache(&cache, &scales, i, 0);
            assert!(v.is_finite(), "element {} produced non-finite {}", i, v);
        }
        assert_eq!(dequant_q8_cache(&cache, &scales, 0, 0), 0.0);
        assert!((dequant_q8_cache(&cache, &scales, 3, 0) - 2.0).abs() < 0.05);
    }

    #[test]
    fn forward_safely_zeroes_logits_when_token_or_pos_out_of_bounds() {
        let model_path = Path::new("../app/src/main/assets/oryon_micro_q8.bin");
        if !model_path.exists() {
            return;
        }
        let model = Transformer::load_oryn_with_cap(model_path, 64).expect("micro model loads");
        let mut st = RunState::try_new(&model.config).expect("RunState allocates");
        st.logits.fill(1.0);
        let mut gpu_exec = false;
        model.forward(model.config.vocab_size, 0, &mut st, 1, None, &mut gpu_exec);
        assert!(st.logits.iter().all(|&v| v == 0.0));

        st.logits.fill(1.0);
        model.forward(0, model.config.max_seq_len, &mut st, 1, None, &mut gpu_exec);
        assert!(st.logits.iter().all(|&v| v == 0.0));
    }
}
