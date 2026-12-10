use std::io::{self, Read};

pub const MAGIC: &[u8; 4] = b"ORYN";
pub const VERSION: u32 = 1;
pub const HEADER_SIZE: usize = 64;

pub const MAX_VOCAB_SIZE: usize = 2_000_000;
pub const MAX_DIM: usize = 65_536;
pub const MAX_HIDDEN_DIM: usize = 262_144;
pub const MAX_LAYERS: usize = 256;
pub const MAX_SEQ_LEN: usize = 131_072;
/// Cap pre-allocated RunState activation + KV-cache memory at 4 GiB to stay inside SM8750's 12 GB RAM budget.
pub const MAX_RUNSTATE_BYTES: usize = 4 * 1024 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
#[repr(u32)]
pub enum QuantType {
    F32 = 0,
    Q8_0 = 1,
    Q4_0 = 2,
    Q4_K = 3,
    Q6_K = 4,
}

impl QuantType {
    pub fn from_u32(v: u32) -> io::Result<Self> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::Q8_0),
            2 => Ok(Self::Q4_0),
            3 => Ok(Self::Q4_K),
            4 => Ok(Self::Q6_K),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unsupported quant type id: {}", v),
            )),
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::Q8_0 => "Q8_0",
            Self::Q4_0 => "Q4_0",
            Self::Q4_K => "Q4_K",
            Self::Q6_K => "Q6_K",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub quant_type: QuantType,
    pub vocab_size: usize,
    pub dim: usize,
    pub hidden_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub tied_embeddings: bool,
    pub add_bos: bool,
    pub head_dim_override: Option<usize>,
}

impl ModelConfig {
    pub fn head_dim(&self) -> usize {
        self.head_dim_override.unwrap_or_else(|| self.dim / self.n_heads)
    }

    pub fn q_dim(&self) -> usize {
        self.n_heads.saturating_mul(self.head_dim())
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads.saturating_mul(self.head_dim())
    }

    pub fn validate(&self) -> io::Result<()> {
        if self.vocab_size == 0 || self.vocab_size > MAX_VOCAB_SIZE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid vocabulary size",
            ));
        }
        if self.dim == 0
            || self.dim > MAX_DIM
            || self.hidden_dim == 0
            || self.hidden_dim > MAX_HIDDEN_DIM
            || self.n_layers == 0
            || self.n_layers > MAX_LAYERS
            || self.n_heads == 0
            || self.n_kv_heads == 0
            || self.max_seq_len == 0
            || self.max_seq_len > MAX_SEQ_LEN
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Model dimensions, layer counts, head counts, or context length out of bounds",
            ));
        }
        if self.n_heads % self.n_kv_heads != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid GQA head configuration",
            ));
        }
        let head_dim = match self.head_dim_override {
            Some(hd) => {
                if hd == 0 || hd > MAX_DIM {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Invalid key_length head_dim",
                    ));
                }
                hd
            }
            None => {
                if self.dim % self.n_heads != 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Invalid GQA head configuration",
                    ));
                }
                self.dim / self.n_heads
            }
        };
        let q_dim = self
            .n_heads
            .checked_mul(head_dim)
            .filter(|&q| q > 0 && q <= MAX_DIM * 2)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Attention q_dim out of bounds"))?;
        if head_dim < 2 || head_dim % 2 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "head_dim must be an even integer >= 2 for RoPE",
            ));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0
            || !self.rms_eps.is_finite() || self.rms_eps <= 0.0
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "rope_theta and rms_eps must be finite positive numbers",
            ));
        }
        if self.quant_type != QuantType::F32
            && (self.dim % 32 != 0 || self.hidden_dim % 32 != 0 || q_dim % 32 != 0)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Quantized models require dim, q_dim, and hidden_dim to be multiples of 32",
            ));
        }
        self.checked_runstate_bytes()?;
        Ok(())
    }

    pub fn checked_runstate_bytes(&self) -> io::Result<usize> {
        let q_dim = self.q_dim();
        let xb_dim = self.dim.max(q_dim);
        let kv_dim = self.kv_dim();
        let kv_elems = self
            .n_layers
            .checked_mul(self.max_seq_len)
            .and_then(|v| v.checked_mul(kv_dim))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "KV cache size overflow"))?;
        let kv_blocks_per_pos = kv_dim.div_ceil(32);
        let scale_elems = self
            .n_layers
            .checked_mul(self.max_seq_len)
            .and_then(|v| v.checked_mul(kv_blocks_per_pos))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "KV scale size overflow"))?;
        let att_elems = self
            .n_heads
            .checked_mul(self.max_seq_len)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Attention buffer size overflow"))?;
        let f32_elems = self
            .dim
            .checked_mul(2)
            .and_then(|v| v.checked_add(xb_dim))
            .and_then(|v| v.checked_add(q_dim))
            .and_then(|v| v.checked_add(kv_dim.checked_mul(2)?))
            .and_then(|v| v.checked_add(att_elems))
            .and_then(|v| v.checked_add(self.hidden_dim.checked_mul(2)?))
            .and_then(|v| v.checked_add(self.vocab_size))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "RunState size overflow"))?;
        let kv_bytes = kv_elems
            .checked_mul(2)
            .and_then(|v| v.checked_add(scale_elems.checked_mul(8)?))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "KV cache byte overflow"))?;
        let total = f32_elems
            .checked_mul(4)
            .and_then(|v| v.checked_add(kv_bytes))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "RunState byte overflow"))?;
        if total > MAX_RUNSTATE_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Model RunState memory requirement exceeds 4 GiB safety budget",
            ));
        }
        Ok(total)
    }

    pub fn read_from<R: Read>(r: &mut R) -> io::Result<Self> {
        Self::read_from_with_cap(r, 0)
    }

    pub fn read_from_with_cap<R: Read>(r: &mut R, max_seq_cap: usize) -> io::Result<Self> {
        let mut buf = [0u8; HEADER_SIZE];
        r.read_exact(&mut buf)?;
        if &buf[0..4] != MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid checkpoint magic (expected ORYN)",
            ));
        }
        let version = u32::from_le_bytes(buf[4..8].try_into().unwrap());
        if version != VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unsupported checkpoint version: {}", version),
            ));
        }
        let raw_seq = u32::from_le_bytes(buf[36..40].try_into().unwrap()) as usize;
        let capped_seq = if max_seq_cap > 0 {
            raw_seq.min(max_seq_cap)
        } else {
            raw_seq
        };
        let cfg = Self {
            quant_type: QuantType::from_u32(u32::from_le_bytes(buf[8..12].try_into().unwrap()))?,
            vocab_size: u32::from_le_bytes(buf[12..16].try_into().unwrap()) as usize,
            dim: u32::from_le_bytes(buf[16..20].try_into().unwrap()) as usize,
            hidden_dim: u32::from_le_bytes(buf[20..24].try_into().unwrap()) as usize,
            n_layers: u32::from_le_bytes(buf[24..28].try_into().unwrap()) as usize,
            n_heads: u32::from_le_bytes(buf[28..32].try_into().unwrap()) as usize,
            n_kv_heads: u32::from_le_bytes(buf[32..36].try_into().unwrap()) as usize,
            max_seq_len: capped_seq,
            rope_theta: f32::from_le_bytes(buf[40..44].try_into().unwrap()),
            rms_eps: f32::from_le_bytes(buf[44..48].try_into().unwrap()),
            tied_embeddings: u32::from_le_bytes(buf[48..52].try_into().unwrap()) != 0,
            add_bos: false,
            head_dim_override: None,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn param_count(&self) -> usize {
        let emb = self.vocab_size.saturating_mul(self.dim);
        let qd = self.q_dim().saturating_mul(self.dim);
        let kvd = self.kv_dim().saturating_mul(self.dim);
        let hd = self.hidden_dim.saturating_mul(self.dim);
        let per_layer = self
            .dim
            .saturating_add(qd)
            .saturating_add(kvd)
            .saturating_add(kvd)
            .saturating_add(qd)
            .saturating_add(self.dim)
            .saturating_add(hd)
            .saturating_add(hd)
            .saturating_add(hd);
        let lm_head = if self.tied_embeddings { 0 } else { emb };
        emb.saturating_add(self.n_layers.saturating_mul(per_layer))
            .saturating_add(self.dim)
            .saturating_add(lm_head)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_base() -> ModelConfig {
        ModelConfig {
            quant_type: QuantType::Q8_0,
            vocab_size: 384,
            dim: 64,
            hidden_dim: 128,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            max_seq_len: 256,
            rope_theta: 10000.0,
            rms_eps: 1e-5,
            tied_embeddings: true,
            add_bos: false,
            head_dim_override: None,
        }
    }

    #[test]
    fn validate_rejects_zero_vocab_bad_floats_and_oom_seq() {
        let mut c = valid_base();
        c.vocab_size = 0;
        assert!(c.validate().is_err());

        c = valid_base();
        c.rms_eps = f32::NAN;
        assert!(c.validate().is_err());

        c = valid_base();
        c.rope_theta = 0.0;
        assert!(c.validate().is_err());

        c = valid_base();
        c.n_layers = 64;
        c.dim = 4096;
        c.n_heads = 32;
        c.n_kv_heads = 32;
        c.hidden_dim = 8192;
        c.max_seq_len = 131072; // Exceeds 4 GiB RunState budget
        assert!(c.validate().is_err());
    }

    #[test]
    fn read_from_with_cap_clamps_before_runstate_budget_validation() {
        let mut hdr = vec![0u8; HEADER_SIZE];
        hdr[0..4].copy_from_slice(MAGIC);
        hdr[4..8].copy_from_slice(&VERSION.to_le_bytes());
        hdr[8..12].copy_from_slice(&1u32.to_le_bytes()); // Q8_0
        hdr[12..16].copy_from_slice(&384u32.to_le_bytes()); // vocab
        hdr[16..20].copy_from_slice(&4096u32.to_le_bytes()); // dim
        hdr[20..24].copy_from_slice(&8192u32.to_le_bytes()); // hidden
        hdr[24..28].copy_from_slice(&64u32.to_le_bytes()); // n_layers
        hdr[28..32].copy_from_slice(&32u32.to_le_bytes()); // n_heads
        hdr[32..36].copy_from_slice(&32u32.to_le_bytes()); // n_kv_heads
        hdr[36..40].copy_from_slice(&131072u32.to_le_bytes()); // raw seq > 4 GiB
        hdr[40..44].copy_from_slice(&10000.0f32.to_le_bytes());
        hdr[44..48].copy_from_slice(&1e-5f32.to_le_bytes());
        hdr[48..52].copy_from_slice(&1u32.to_le_bytes());

        assert!(ModelConfig::read_from(&mut &hdr[..]).is_err());
        let capped = ModelConfig::read_from_with_cap(&mut &hdr[..], 256).expect("capped header succeeds");
        assert_eq!(capped.max_seq_len, 256);
    }
}
