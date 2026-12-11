use std::collections::HashMap;
use std::fs;
use std::sync::{Arc, RwLock};

pub const LORA_MAGIC: &[u8; 8] = b"ORYLORA1";
pub const LORA_VERSION: u32 = 1;
pub const MAX_LORA_RANK: u32 = 128;
pub const MAX_LORA_LAYERS: u32 = 512;
const MAX_LORA_DIM: u32 = 65_536;
const MAX_LORA_FILE_BYTES: u64 = 512 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct LoraLayer {
    pub in_dim: usize,
    pub out_dim: usize,
    pub a_weights: Vec<f32>,
    pub b_weights: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct LoraSummary {
    pub path: String,
    pub rank: u32,
    pub alpha: f32,
    pub layers: usize,
}

#[derive(Debug, Clone)]
pub struct LoraAdapter {
    rank: usize,
    alpha: f32,
    layers: HashMap<String, LoraLayer>,
    layer_order: Vec<String>,
}

impl LoraAdapter {
    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn alpha(&self) -> f32 {
        self.alpha
    }

    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    pub fn layer(&self, key: &str) -> Option<&LoraLayer> {
        self.layers.get(key)
    }

    pub fn new(rank: usize, alpha: f32, entries: Vec<(String, LoraLayer)>) -> Result<Self, String> {
        if rank == 0 || rank > MAX_LORA_RANK as usize {
            return Err(format!("Invalid LoRA rank {rank} (expected 1..={MAX_LORA_RANK})"));
        }
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(format!("Invalid LoRA alpha {alpha}"));
        }
        if entries.len() > MAX_LORA_LAYERS as usize {
            return Err(format!("Too many LoRA layers (max {MAX_LORA_LAYERS})"));
        }
        let mut layers = HashMap::with_capacity(entries.len());
        let mut layer_order = Vec::with_capacity(entries.len());
        for (name, layer) in entries {
            if name.is_empty() || name.len() > 256 {
                return Err("LoRA layer name must be 1..=256 bytes".to_string());
            }
            if layer.in_dim == 0 || layer.out_dim == 0 {
                return Err(format!("Zero dimension in LoRA layer '{name}'"));
            }
            if layer.a_weights.len() != rank * layer.in_dim {
                return Err(format!("Matrix A length mismatch in LoRA layer '{name}'"));
            }
            if layer.b_weights.len() != layer.out_dim * rank {
                return Err(format!("Matrix B length mismatch in LoRA layer '{name}'"));
            }
            if !layers.contains_key(&name) {
                layer_order.push(name.clone());
            }
            layers.insert(name, layer);
        }
        Ok(Self {
            rank,
            alpha,
            layers,
            layer_order,
        })
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 24 {
            return Err("LoRA cartridge truncated before 24-byte header".to_string());
        }
        if &bytes[0..8] != LORA_MAGIC {
            return Err("Invalid LoRA magic (expected ORYLORA1)".to_string());
        }
        let version = read_u32_le(bytes, 8)?;
        if version != LORA_VERSION {
            return Err(format!("Unsupported LoRA version {version}"));
        }
        let rank = read_u32_le(bytes, 12)?;
        if rank == 0 || rank > MAX_LORA_RANK {
            return Err(format!("Invalid LoRA rank {rank} (expected 1..={MAX_LORA_RANK})"));
        }
        let alpha = read_f32_le(bytes, 16)?;
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(format!("Invalid LoRA alpha {alpha}"));
        }
        let num_layers = read_u32_le(bytes, 20)?;
        if num_layers > MAX_LORA_LAYERS {
            return Err(format!("Too many LoRA layers {num_layers} (max {MAX_LORA_LAYERS})"));
        }

        let mut offset = 24usize;
        let mut entries = Vec::with_capacity(num_layers as usize);
        let rank_usize = rank as usize;

        for _ in 0..num_layers {
            let name_len = read_u16_le(bytes, offset)? as usize;
            offset += 2;
            if name_len == 0 || name_len > 256 || offset.checked_add(name_len).is_none_or(|e| e > bytes.len()) {
                return Err("Invalid or truncated LoRA layer name".to_string());
            }
            let name = std::str::from_utf8(&bytes[offset..offset + name_len])
                .map_err(|_| "Non-UTF8 LoRA layer name".to_string())?
                .to_string();
            offset += name_len;

            let in_dim = read_u32_le(bytes, offset)?;
            let out_dim = read_u32_le(bytes, offset + 4)?;
            offset += 8;
            if in_dim == 0 || in_dim > MAX_LORA_DIM || out_dim == 0 || out_dim > MAX_LORA_DIM {
                return Err(format!("Out-of-bounds LoRA dims {in_dim}x{out_dim} on '{name}'"));
            }
            let in_usize = in_dim as usize;
            let out_usize = out_dim as usize;

            let a_elems = rank_usize
                .checked_mul(in_usize)
                .ok_or_else(|| "LoRA A dims overflow".to_string())?;
            let b_elems = out_usize
                .checked_mul(rank_usize)
                .ok_or_else(|| "LoRA B dims overflow".to_string())?;
            let a_bytes = a_elems
                .checked_mul(4)
                .ok_or_else(|| "LoRA A byte size overflow".to_string())?;
            let b_bytes = b_elems
                .checked_mul(4)
                .ok_or_else(|| "LoRA B byte size overflow".to_string())?;
            let needed = a_bytes
                .checked_add(b_bytes)
                .ok_or_else(|| "LoRA layer byte size overflow".to_string())?;
            if offset.checked_add(needed).is_none_or(|e| e > bytes.len()) {
                return Err(format!("Truncated LoRA weights for layer '{name}'"));
            }

            let a_weights = read_f32_slice(&bytes[offset..offset + a_bytes])?;
            offset += a_bytes;
            let b_weights = read_f32_slice(&bytes[offset..offset + b_bytes])?;
            offset += b_bytes;

            entries.push((
                name,
                LoraLayer {
                    in_dim: in_usize,
                    out_dim: out_usize,
                    a_weights,
                    b_weights,
                },
            ));
        }

        Self::new(rank_usize, alpha, entries)
    }

    pub fn load_file(path: &str) -> Result<Self, String> {
        let trimmed = path.trim();
        if trimmed.is_empty() {
            return Err("Empty LoRA file path".to_string());
        }
        let meta = fs::metadata(trimmed).map_err(|e| format!("Cannot stat LoRA file: {e}"))?;
        if meta.len() > MAX_LORA_FILE_BYTES {
            return Err(format!("LoRA file exceeds {} MiB limit", MAX_LORA_FILE_BYTES / (1024 * 1024)));
        }
        let raw = fs::read(trimmed).map_err(|e| format!("Cannot read LoRA file: {e}"))?;
        Self::from_bytes(&raw)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut total = 24usize;
        for key in &self.layer_order {
            if let Some(layer) = self.layers.get(key) {
                total = total
                    .saturating_add(2 + key.len() + 8)
                    .saturating_add(layer.a_weights.len().saturating_mul(4))
                    .saturating_add(layer.b_weights.len().saturating_mul(4));
            }
        }
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(LORA_MAGIC);
        out.extend_from_slice(&LORA_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.rank as u32).to_le_bytes());
        out.extend_from_slice(&self.alpha.to_le_bytes());
        out.extend_from_slice(&(self.layer_order.len() as u32).to_le_bytes());

        for key in &self.layer_order {
            let Some(layer) = self.layers.get(key) else { continue; };
            out.extend_from_slice(&(key.len() as u16).to_le_bytes());
            out.extend_from_slice(key.as_bytes());
            out.extend_from_slice(&(layer.in_dim as u32).to_le_bytes());
            out.extend_from_slice(&(layer.out_dim as u32).to_le_bytes());
            for &v in &layer.a_weights {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &layer.b_weights {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    /// Zero-allocation hot-path residual update:
    /// `output += (alpha / rank) * B * (A * input)`.
    #[inline]
    pub fn apply_delta(&self, layer_key: &str, input: &[f32], output: &mut [f32], scratch: &mut [f32]) {
        let Some(layer) = self.layers.get(layer_key) else {
            return;
        };
        if self.rank == 0
            || input.len() != layer.in_dim
            || output.len() != layer.out_dim
            || scratch.len() < self.rank
        {
            return;
        }
        let r_dim = self.rank;
        let in_dim = layer.in_dim;
        let scale = self.alpha / (r_dim as f32);

        for (r, slot) in scratch[..r_dim].iter_mut().enumerate() {
            let row_a = &layer.a_weights[r * in_dim..(r + 1) * in_dim];
            let mut sum = 0.0f32;
            for i in 0..in_dim {
                sum += row_a[i] * input[i];
            }
            *slot = sum;
        }

        for (o, out_elem) in output.iter_mut().enumerate() {
            let row_b = &layer.b_weights[o * r_dim..(o + 1) * r_dim];
            let mut sum = 0.0f32;
            for r in 0..r_dim {
                sum += row_b[r] * scratch[r];
            }
            *out_elem += scale * sum;
        }
    }
}

/// Thread-safe hot-swappable active LoRA adapter registry that preserves loaded base weights
/// and KV-cache state across swaps.
pub struct LoraCartridgeManager {
    active: RwLock<Option<(LoraSummary, Arc<LoraAdapter>)>>,
}

impl Default for LoraCartridgeManager {
    fn default() -> Self {
        Self::new()
    }
}

impl LoraCartridgeManager {
    pub fn new() -> Self {
        Self {
            active: RwLock::new(None),
        }
    }

    pub fn load_from_file(&self, path: &str) -> Result<LoraSummary, String> {
        let adapter = Arc::new(LoraAdapter::load_file(path)?);
        let summary = LoraSummary {
            path: path.trim().to_string(),
            rank: adapter.rank() as u32,
            alpha: adapter.alpha(),
            layers: adapter.layer_count(),
        };
        let mut guard = self
            .active
            .write()
            .map_err(|_| "LoRA manager lock poisoned".to_string())?;
        *guard = Some((summary.clone(), adapter));
        Ok(summary)
    }

    pub fn set_adapter_for_test(&self, summary: LoraSummary, adapter: LoraAdapter) -> bool {
        if let Ok(mut guard) = self.active.write() {
            *guard = Some((summary, Arc::new(adapter)));
            true
        } else {
            false
        }
    }

    pub fn unload(&self) -> bool {
        match self.active.write() {
            Ok(mut guard) => guard.take().is_some(),
            Err(_) => false,
        }
    }

    pub fn active_adapter(&self) -> Option<Arc<LoraAdapter>> {
        self.active.read().ok().and_then(|g| g.as_ref().map(|(_, a)| Arc::clone(a)))
    }

    pub fn active_summary(&self) -> Option<LoraSummary> {
        self.active.read().ok().and_then(|g| g.as_ref().map(|(s, _)| s.clone()))
    }
}

fn read_u16_le(bytes: &[u8], off: usize) -> Result<u16, String> {
    let slice = bytes
        .get(off..off + 2)
        .ok_or_else(|| "Unexpected EOF reading u16".to_string())?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32, String> {
    let slice = bytes
        .get(off..off + 4)
        .ok_or_else(|| "Unexpected EOF reading u32".to_string())?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_f32_le(bytes: &[u8], off: usize) -> Result<f32, String> {
    let slice = bytes
        .get(off..off + 4)
        .ok_or_else(|| "Unexpected EOF reading f32".to_string())?;
    Ok(f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_f32_slice(raw: &[u8]) -> Result<Vec<f32>, String> {
    let mut out = Vec::with_capacity(raw.len() / 4);
    for chunk in raw.chunks_exact(4) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if !v.is_finite() {
            return Err("Non-finite float encountered in LoRA weights".to_string());
        }
        out.push(v);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn lora_round_trip_exact_math_and_missing_layer_noop() {
        // rank=2, alpha=4.0 => scale = 2.0, in_dim=3, out_dim=2
        // A = [[1, 0, -1], [0, 2, 1]] (2x3)
        // B = [[0.5, 1.0], [-1.0, 0.25]] (2x2)
        // x = [2.0, 3.0, 4.0] => h = [1*2 + 0*3 - 1*4, 0*2 + 2*3 + 1*4] = [-2.0, 10.0]
        // B*h = [0.5*(-2)+1.0*10, -1.0*(-2)+0.25*10] = [9.0, 4.5]
        // delta = 2.0 * [9.0, 4.5] = [18.0, 9.0]
        let layer = LoraLayer {
            in_dim: 3,
            out_dim: 2,
            a_weights: vec![1.0, 0.0, -1.0, 0.0, 2.0, 1.0],
            b_weights: vec![0.5, 1.0, -1.0, 0.25],
        };
        let adapter = LoraAdapter::new(2, 4.0, vec![("layers.0.q_proj".to_string(), layer)]).unwrap();
        let encoded = adapter.to_bytes();
        assert_eq!(&encoded[0..8], LORA_MAGIC);
        let decoded = LoraAdapter::from_bytes(&encoded).unwrap();
        assert_eq!(decoded.rank(), 2);
        assert_eq!(decoded.layer_count(), 1);

        let input = [2.0f32, 3.0, 4.0];
        let mut output = [1.0f32, -2.0];
        let mut scratch = [0.0f32; 128];
        decoded.apply_delta("layers.0.q_proj", &input, &mut output, &mut scratch);
        assert!((output[0] - 19.0).abs() < 1e-5, "got {}", output[0]);
        assert!((output[1] - 7.0).abs() < 1e-5, "got {}", output[1]);

        // Missing key or wrong dimensions must silently no-op
        decoded.apply_delta("layers.0.v_proj", &input, &mut output, &mut scratch);
        decoded.apply_delta("layers.0.q_proj", &[1.0, 2.0], &mut output, &mut scratch);
        assert!((output[0] - 19.0).abs() < 1e-5);
        assert!((output[1] - 7.0).abs() < 1e-5);
    }

    #[test]
    fn lora_rejects_bad_magic_rank_and_truncation() {
        assert!(LoraAdapter::from_bytes(b"BADMAGIC\x01\x00\x00\x00\x01\x00\x00\x00\x00\x00\x80\x3f\x00\x00\x00\x00").is_err());

        let mut bad_rank = Vec::new();
        bad_rank.extend_from_slice(LORA_MAGIC);
        bad_rank.extend_from_slice(&1u32.to_le_bytes());
        bad_rank.extend_from_slice(&0u32.to_le_bytes()); // rank 0 invalid
        bad_rank.extend_from_slice(&1.0f32.to_le_bytes());
        bad_rank.extend_from_slice(&0u32.to_le_bytes());
        assert!(LoraAdapter::from_bytes(&bad_rank).is_err());

        let layer = LoraLayer {
            in_dim: 2,
            out_dim: 2,
            a_weights: vec![1.0, 2.0],
            b_weights: vec![3.0, 4.0],
        };
        let valid = LoraAdapter::new(1, 2.0, vec![("layers.0.o_proj".to_string(), layer)])
            .unwrap()
            .to_bytes();
        assert!(LoraAdapter::from_bytes(&valid[..valid.len() - 4]).is_err());
    }

    #[test]
    fn lora_manager_hot_swaps_and_unloads_from_file() {
        let mgr = LoraCartridgeManager::new();
        assert!(mgr.active_adapter().is_none());

        let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let tmp_path = std::env::temp_dir().join(format!("oryon_test_{nonce}.oryon-lora"));
        let layer = LoraLayer {
            in_dim: 2,
            out_dim: 2,
            a_weights: vec![0.25, 0.5],
            b_weights: vec![1.0, -1.0],
        };
        let bytes = LoraAdapter::new(1, 2.0, vec![("layers.0.q_proj".to_string(), layer)])
            .unwrap()
            .to_bytes();
        fs::write(&tmp_path, &bytes).unwrap();

        let summary = mgr.load_from_file(tmp_path.to_str().unwrap()).unwrap();
        let _ = fs::remove_file(&tmp_path);
        assert_eq!(summary.rank, 1);
        assert_eq!(summary.layers, 1);
        assert!(mgr.active_adapter().is_some());

        assert!(mgr.unload());
        assert!(mgr.active_adapter().is_none());
        assert!(!mgr.unload());
    }
}
