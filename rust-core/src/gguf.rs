//! Zero-dependency GGUF v2/v3 loader supporting F32, F16, Q8_0, and Q4_0 tensors
//! plus embedded tokenizer vocabulary for Llama-3 / Qwen2.5 / SmolLM2 models.

use crate::config::{ModelConfig, QuantType, MAX_DIM, MAX_LAYERS, MAX_SEQ_LEN, MAX_VOCAB_SIZE};
use crate::model::{LayerWeights, Transformer};
use crate::quant::{WeightMatrix, BLOCK_SIZE};
use crate::tokenizer::{BpeTokenizer, MAX_TOKEN_BYTES};
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;
use memmap2::Mmap;
use std::io::Cursor;
use std::sync::Arc;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGML_TYPE_F32: u32 = 0;
const GGML_TYPE_F16: u32 = 1;
const GGML_TYPE_Q4_0: u32 = 2;
const GGML_TYPE_Q8_0: u32 = 8;
const GGML_TYPE_Q4_K: u32 = 12;
const GGML_TYPE_Q6_K: u32 = 14;

const MAX_GGUF_STR_LEN: usize = 16 * 1024 * 1024;
const MAX_GGUF_KEY_LEN: usize = 4096;
const MAX_GGUF_ARRAY_DEPTH: usize = 4;
const MAX_GGUF_DIMS: usize = 8;
const MAX_GGUF_ALIGNMENT: u64 = 1 << 20;

enum GgufVal {
    U32(u32),
    I32(i32),
    F32(f32),
    F64(f64),
    Bool(bool),
    Str(String),
    StrArray(Vec<String>),
    Other,
}

struct TensorInfo {
    dims: Vec<usize>,
    ggml_type: u32,
    offset: u64,
}

fn remaining_bytes(r: &Cursor<&[u8]>, total_len: usize) -> usize {
    let pos = usize::try_from(r.position()).unwrap_or(total_len);
    total_len.saturating_sub(pos)
}

pub fn load_gguf<P: AsRef<Path>>(path: P, max_seq_cap: usize) -> io::Result<(Transformer, BpeTokenizer)> {
    let file = File::open(path)?;
    let mmap = Arc::new(unsafe { Mmap::map(&file)? });
    let mmap_len = mmap.len();
    if mmap_len < 24 {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "GGUF header truncated (< 24 bytes)",
        ));
    }
    let mut r = Cursor::new(&mmap[..]);
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != GGUF_MAGIC {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "Not a GGUF file"));
    }
    let version = read_u32(&mut r)?;
    if version < 2 || version > 3 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Unsupported GGUF version: {}", version),
        ));
    }
    let tensor_count_u64 = read_u64(&mut r)?;
    let kv_count_u64 = read_u64(&mut r)?;
    let rem = remaining_bytes(&r, mmap_len);
    let kv_count = usize::try_from(kv_count_u64)
        .ok()
        .filter(|&c| c <= rem / 12)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "GGUF kv_count exceeds file size"))?;

    let mut meta: HashMap<String, GgufVal> = HashMap::with_capacity(kv_count.min(4096));
    for _ in 0..kv_count {
        let key = read_gguf_string(&mut r, MAX_GGUF_KEY_LEN, mmap_len)?;
        let vtype = read_u32(&mut r)?;
        let val = read_gguf_val(&mut r, vtype, mmap_len, 0)?;
        meta.insert(key, val);
    }

    let rem_tensors = remaining_bytes(&r, mmap_len);
    let tensor_count = usize::try_from(tensor_count_u64)
        .ok()
        .filter(|&c| c <= rem_tensors / 24)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "GGUF tensor_count exceeds file size"))?;

    let mut tensors: HashMap<String, TensorInfo> = HashMap::with_capacity(tensor_count.min(16384));
    for _ in 0..tensor_count {
        let name = read_gguf_string(&mut r, MAX_GGUF_KEY_LEN, mmap_len)?;
        let n_dims = read_u32(&mut r)? as usize;
        if n_dims == 0 || n_dims > MAX_GGUF_DIMS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Invalid tensor rank {} for {}", n_dims, name),
            ));
        }
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            let d = usize::try_from(read_u64(&mut r)?).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, format!("Tensor dim overflow for {}", name))
            })?;
            dims.push(d);
        }
        let ggml_type = read_u32(&mut r)?;
        let offset = read_u64(&mut r)?;
        tensors.insert(name, TensorInfo { dims, ggml_type, offset });
    }

    let alignment = get_u32(&meta, "general.alignment").unwrap_or(32) as u64;
    if alignment == 0 || alignment > MAX_GGUF_ALIGNMENT || !alignment.is_power_of_two() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Invalid GGUF alignment: {}", alignment),
        ));
    }
    let cur_pos = r.stream_position()?;
    let data_start = cur_pos
        .checked_add(alignment - 1)
        .map(|v| (v / alignment) * alignment)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "GGUF data_start overflow"))?;

    let arch = get_str(&meta, "general.architecture").unwrap_or("llama").to_string();
    let dim = get_u32(&meta, &format!("{}.embedding_length", arch))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Missing embedding_length"))? as usize;
    let hidden_dim = get_u32(&meta, &format!("{}.feed_forward_length", arch))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Missing feed_forward_length"))? as usize;
    let n_layers = get_u32(&meta, &format!("{}.block_count", arch))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Missing block_count"))? as usize;
    let n_heads = get_u32(&meta, &format!("{}.attention.head_count", arch))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Missing head_count"))? as usize;
    let n_kv_heads = get_u32(&meta, &format!("{}.attention.head_count_kv", arch))
        .unwrap_or(n_heads as u32) as usize;
    let head_dim_override = get_u32(&meta, &format!("{}.attention.key_length", arch))
        .map(|v| v as usize);
    let rope_theta = get_f32(&meta, &format!("{}.rope.freq_base", arch)).unwrap_or(10000.0);
    let rms_eps = get_f32(&meta, &format!("{}.attention.layer_norm_rms_epsilon", arch)).unwrap_or(1e-5);
    let ctx_len = get_u32(&meta, &format!("{}.context_length", arch)).unwrap_or(2048) as usize;
    let cap = max_seq_cap.clamp(1, MAX_SEQ_LEN);
    let max_seq_len = ctx_len.min(cap).max(1);

    if n_layers == 0 || n_layers > MAX_LAYERS || dim == 0 || dim > MAX_DIM {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "GGUF layer count or embedding_length out of bounds",
        ));
    }

    let vocab_tokens: Vec<Vec<u8>> = match meta.get("tokenizer.ggml.tokens") {
        Some(GgufVal::StrArray(arr)) => {
            if arr.is_empty() || arr.len() > MAX_VOCAB_SIZE {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "GGUF tokenizer.ggml.tokens empty or exceeds max vocab",
                ));
            }
            arr.iter()
                .map(|s| {
                    let b = s.as_bytes();
                    b[..b.len().min(MAX_TOKEN_BYTES)].to_vec()
                })
                .collect()
        }
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "GGUF missing tokenizer.ggml.tokens",
            ))
        }
    };
    let vocab_size = vocab_tokens.len();
    let bos_id = get_u32(&meta, "tokenizer.ggml.bos_token_id")
        .unwrap_or_else(|| if vocab_size > 1 { 1 } else { 0 });
    let eos_id = get_u32(&meta, "tokenizer.ggml.eos_token_id")
        .unwrap_or_else(|| if vocab_size > 2 { 2 } else { (vocab_size - 1) as u32 });
    if (bos_id as usize) >= vocab_size || (eos_id as usize) >= vocab_size {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "GGUF bos_token_id or eos_token_id out of vocabulary bounds",
        ));
    }
    let tokenizer_merges: &[String] = match meta.get("tokenizer.ggml.merges") {
        Some(GgufVal::StrArray(arr)) => arr.as_slice(),
        _ => &[],
    };
    let tokenizer_model = get_str(&meta, "tokenizer.ggml.model");
    let unk_id = get_u32(&meta, "tokenizer.ggml.unknown_token_id");
    let add_bos = get_bool(&meta, "tokenizer.ggml.add_bos_token").unwrap_or(true);
    let tokenizer = BpeTokenizer::from_gguf_metadata(
        vocab_tokens,
        tokenizer_merges,
        tokenizer_model,
        bos_id,
        eos_id,
        unk_id,
    );

    let token_embedding = read_weight_matrix(
        &mut r,
        &tensors,
        data_start,
        mmap_len,
        "token_embd.weight",
        vocab_size,
        dim,
        &mmap,
    )?;
    let primary_quant = match &token_embedding {
        WeightMatrix::Q4_0 { .. } => QuantType::Q4_0,
        WeightMatrix::Q8_0 { .. } => QuantType::Q8_0,
        WeightMatrix::F32 { .. } => QuantType::F32,
        WeightMatrix::Q4_K { .. } => QuantType::Q4_K,
        WeightMatrix::Q6_K { .. } => QuantType::Q6_K,
        WeightMatrix::F32Mmap { .. } => QuantType::F32,
        WeightMatrix::Q4KMmap { .. } => QuantType::Q4_K,
        WeightMatrix::Q6KMmap { .. } => QuantType::Q6_K,
    };

    // Validate model configuration before reading all layer tensors and allocating weights.
    let tied_embeddings = !tensors.contains_key("output.weight");
    let config = ModelConfig {
        quant_type: primary_quant,
        vocab_size,
        dim,
        hidden_dim,
        n_layers,
        n_heads,
        n_kv_heads,
        head_dim_override,
        max_seq_len,
        rope_theta,
        rms_eps,
        tied_embeddings,
        add_bos,
    };
    config.validate()?;
    tokenizer.validate_for_vocab_size(vocab_size)?;

    let q_dim = config.q_dim();
    let kv_dim = config.kv_dim();
    let mut layers = Vec::with_capacity(n_layers);
    for l in 0..n_layers {
        let p = format!("blk.{}", l);
        layers.push(LayerWeights {
            attn_norm: read_norm_vec(&mut r, &tensors, data_start, mmap_len, &format!("{}.attn_norm.weight", p), dim)?,
            wq: read_weight_matrix(&mut r, &tensors, data_start, mmap_len, &format!("{}.attn_q.weight", p), q_dim, dim, &mmap)?,
            wk: read_weight_matrix(&mut r, &tensors, data_start, mmap_len, &format!("{}.attn_k.weight", p), kv_dim, dim, &mmap)?,
            wv: read_weight_matrix(&mut r, &tensors, data_start, mmap_len, &format!("{}.attn_v.weight", p), kv_dim, dim, &mmap)?,
            wo: read_weight_matrix(&mut r, &tensors, data_start, mmap_len, &format!("{}.attn_output.weight", p), dim, q_dim, &mmap)?,
            ffn_norm: read_norm_vec(&mut r, &tensors, data_start, mmap_len, &format!("{}.ffn_norm.weight", p), dim)?,
            w_gate: read_weight_matrix(&mut r, &tensors, data_start, mmap_len, &format!("{}.ffn_gate.weight", p), hidden_dim, dim, &mmap)?,
            w_up: read_weight_matrix(&mut r, &tensors, data_start, mmap_len, &format!("{}.ffn_up.weight", p), hidden_dim, dim, &mmap)?,
            w_down: read_weight_matrix(&mut r, &tensors, data_start, mmap_len, &format!("{}.ffn_down.weight", p), dim, hidden_dim, &mmap)?,
        });
    }

    let final_norm = read_norm_vec(&mut r, &tensors, data_start, mmap_len, "output_norm.weight", dim)?;
    let lm_head = if !tied_embeddings {
        Some(read_weight_matrix(
            &mut r,
            &tensors,
            data_start,
            mmap_len,
            "output.weight",
            vocab_size,
            dim,
            &mmap,
        )?)
    } else {
        None
    };

    Ok((
        Transformer {
            config,
            token_embedding,
            layers,
            final_norm,
            lm_head,
        },
        tokenizer,
    ))
}

fn checked_tensor_range(
    data_start: u64,
    offset: u64,
    byte_len: usize,
    mmap_len: usize,
    name: &str,
) -> io::Result<usize> {
    let abs_start = data_start
        .checked_add(offset)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("Offset overflow for {}", name)))?;
    let byte_len_u64 = u64::try_from(byte_len)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, format!("Byte size overflow for {}", name)))?;
    let abs_end = abs_start
        .checked_add(byte_len_u64)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("Tensor end overflow for {}", name)))?;
    if abs_end > mmap_len as u64 {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!("Tensor {} extends past EOF ({} > {})", name, abs_end, mmap_len),
        ));
    }
    usize::try_from(abs_start)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, format!("Address overflow for {}", name)))
}

fn read_norm_vec(
    r: &mut Cursor<&[u8]>,
    tensors: &HashMap<String, TensorInfo>,
    data_start: u64,
    mmap_len: usize,
    name: &str,
    expected_len: usize,
) -> io::Result<Vec<f32>> {
    let info = tensors.get(name).ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, format!("Missing tensor: {}", name))
    })?;
    let mut n = 1usize;
    for &d in &info.dims {
        n = n.checked_mul(d).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, format!("Norm dim overflow for {}", name))
        })?;
    }
    if n != expected_len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Norm tensor {} length {} != expected {}", name, n, expected_len),
        ));
    }
    let elem_bytes = match info.ggml_type {
        GGML_TYPE_F32 => 4usize,
        GGML_TYPE_F16 => 2usize,
        t => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unsupported norm tensor type {} for {}", t, name),
            ))
        }
    };
    let byte_len = n
        .checked_mul(elem_bytes)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("Norm byte size overflow for {}", name)))?;
    let abs_start = checked_tensor_range(data_start, info.offset, byte_len, mmap_len, name)?;
    r.seek(SeekFrom::Start(abs_start as u64))?;
    let mut raw = vec![0u8; byte_len];
    r.read_exact(&mut raw)?;
    match info.ggml_type {
        GGML_TYPE_F32 => Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()),
        GGML_TYPE_F16 => Ok(raw
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
            .collect()),
        _ => unreachable!(),
    }
}

fn read_weight_matrix(
    r: &mut Cursor<&[u8]>,
    tensors: &HashMap<String, TensorInfo>,
    data_start: u64,
    mmap_len: usize,
    name: &str,
    expected_rows: usize,
    expected_cols: usize,
    mmap: &Arc<Mmap>,
) -> io::Result<WeightMatrix> {
    let info = tensors.get(name).ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, format!("Missing tensor: {}", name))
    })?;
    if info.dims.len() != 2 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Expected 2D tensor for {}", name),
        ));
    }
    // GGUF stores dims in column-major order: dims[0] = cols (inner), dims[1] = rows (outer)
    let cols = info.dims[0];
    let rows = info.dims[1];
    if rows != expected_rows || cols != expected_cols || rows == 0 || cols == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "Tensor {} shape ({}, {}) != expected ({}, {})",
                name, rows, cols, expected_rows, expected_cols
            ),
        ));
    }
    let total = rows
        .checked_mul(cols)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("Tensor size overflow for {}", name)))?;

    let byte_len = match info.ggml_type {
        GGML_TYPE_F32 => total.checked_mul(4),
        GGML_TYPE_F16 => total.checked_mul(2),
        GGML_TYPE_Q8_0 => {
            if cols % BLOCK_SIZE != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Q8_0 tensor cols must be a multiple of 32: {}", name),
                ));
            }
            (total / BLOCK_SIZE).checked_mul(2 + BLOCK_SIZE)
        }
        GGML_TYPE_Q4_0 => {
            if cols % BLOCK_SIZE != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Q4_0 tensor cols must be a multiple of 32: {}", name),
                ));
            }
            (total / BLOCK_SIZE).checked_mul(2 + BLOCK_SIZE / 2)
        }
        GGML_TYPE_Q4_K => {
            if cols % 256 != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Q4_K tensor cols must be a multiple of 256: {}", name),
                ));
            }
            (total / 256).checked_mul(144)
        }
        GGML_TYPE_Q6_K => {
            if cols % 256 != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Q6_K tensor cols must be a multiple of 256: {}", name),
                ));
            }
            (total / 256).checked_mul(210)
        }
        t => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "GGUF quant type {} for {} not yet supported (use Q4_0, Q8_0, F16, or F32 GGUF)",
                    t, name
                ),
            ))
        }
    }
    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("Byte size overflow for {}", name)))?;

    let abs_start = checked_tensor_range(data_start, info.offset, byte_len, mmap_len, name)?;
    r.seek(SeekFrom::Start(abs_start as u64))?;

    match info.ggml_type {
        GGML_TYPE_F32 => {
            Ok(WeightMatrix::F32Mmap {
                rows,
                cols,
                mmap: Arc::clone(mmap),
                offset: abs_start,
            })
        }
        GGML_TYPE_F16 => {
            let mut raw = vec![0u8; byte_len];
            r.read_exact(&mut raw)?;
            let data = raw
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
                .collect();
            Ok(WeightMatrix::F32 { rows, cols, data })
        }
        GGML_TYPE_Q8_0 => {
            // GGUF Q8_0 block: 2-byte f16 scale + 32 x i8 = 34 bytes
            let n_blocks = total / BLOCK_SIZE;
            let mut scales = Vec::with_capacity(n_blocks);
            let mut quants = Vec::with_capacity(total);
            let mut buf = [0u8; 2 + BLOCK_SIZE];
            for _ in 0..n_blocks {
                r.read_exact(&mut buf)?;
                let d = f16_to_f32(u16::from_le_bytes([buf[0], buf[1]]));
                scales.push(d);
                for &b in &buf[2..] {
                    quants.push(b as i8);
                }
            }
            Ok(WeightMatrix::Q8_0 {
                rows,
                cols,
                scales,
                quants,
            })
        }
        GGML_TYPE_Q4_0 => {
            // GGUF Q4_0 block: 2-byte f16 scale + 16 packed bytes = 18 bytes.
            // Note: GGUF stores nibbles split-half (low nibbles = 0..16, high nibbles = 16..32),
            // so we repack into our interleaved even/odd layout for fast SIMD matvec.
            let n_blocks = total / BLOCK_SIZE;
            let mut scales = Vec::with_capacity(n_blocks);
            let mut packed = Vec::with_capacity(total / 2);
            let mut buf = [0u8; 2 + BLOCK_SIZE / 2];
            for _ in 0..n_blocks {
                r.read_exact(&mut buf)?;
                let d = f16_to_f32(u16::from_le_bytes([buf[0], buf[1]]));
                scales.push(d);
                let mut unp = [0u8; BLOCK_SIZE];
                for i in 0..16 {
                    let b = buf[2 + i];
                    unp[i] = b & 0x0F;
                    unp[i + 16] = (b >> 4) & 0x0F;
                }
                for i in 0..16 {
                    packed.push((unp[2 * i] & 0x0F) | ((unp[2 * i + 1] & 0x0F) << 4));
                }
            }
            Ok(WeightMatrix::Q4_0 {
                rows,
                cols,
                scales,
                packed,
            })
        }
        GGML_TYPE_Q4_K => {
            Ok(WeightMatrix::Q4KMmap {
                rows,
                cols,
                mmap: Arc::clone(mmap),
                offset: abs_start,
            })
        }
        GGML_TYPE_Q6_K => {
            Ok(WeightMatrix::Q6KMmap {
                rows,
                cols,
                mmap: Arc::clone(mmap),
                offset: abs_start,
            })
        }
        _ => unreachable!(),
    }
}

#[inline]
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let frac = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut f = frac;
            let mut e: i32 = -14;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (f << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_gguf_string(r: &mut Cursor<&[u8]>, max_len: usize, mmap_len: usize) -> io::Result<String> {
    let raw_len = read_u64(r)?;
    let rem = remaining_bytes(r, mmap_len);
    let len = usize::try_from(raw_len)
        .ok()
        .filter(|&l| l <= max_len && l <= rem)
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "GGUF string length exceeds cap or file bounds",
            )
        })?;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn read_gguf_val(r: &mut Cursor<&[u8]>, vtype: u32, mmap_len: usize, depth: usize) -> io::Result<GgufVal> {
    if depth > MAX_GGUF_ARRAY_DEPTH {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "GGUF metadata array nesting depth exceeded",
        ));
    }
    match vtype {
        0 | 1 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b)?;
            Ok(GgufVal::Other)
        }
        2 | 3 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            Ok(GgufVal::Other)
        }
        4 => Ok(GgufVal::U32(read_u32(r)?)),
        5 => Ok(GgufVal::I32(read_u32(r)? as i32)),
        6 => Ok(GgufVal::F32(f32::from_bits(read_u32(r)?))),
        7 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b)?;
            Ok(GgufVal::Bool(b[0] != 0))
        }
        8 => Ok(GgufVal::Str(read_gguf_string(r, MAX_GGUF_STR_LEN, mmap_len)?)),
        9 => {
            let elem_type = read_u32(r)?;
            let raw_count = read_u64(r)?;
            let rem = remaining_bytes(r, mmap_len);
            let min_elem = if elem_type == 8 { 8usize } else { 1usize };
            let count = usize::try_from(raw_count)
                .ok()
                .filter(|&c| c <= rem / min_elem)
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "GGUF array count exceeds remaining file bytes",
                    )
                })?;
            if elem_type == 8 {
                let mut arr = Vec::with_capacity(count.min(MAX_VOCAB_SIZE));
                for _ in 0..count {
                    arr.push(read_gguf_string(r, MAX_GGUF_STR_LEN, mmap_len)?);
                }
                Ok(GgufVal::StrArray(arr))
            } else {
                for _ in 0..count {
                    let _ = read_gguf_val(r, elem_type, mmap_len, depth + 1)?;
                }
                Ok(GgufVal::Other)
            }
        }
        10 | 11 => {
            let _ = read_u64(r)?;
            Ok(GgufVal::Other)
        }
        12 => {
            let bits = read_u64(r)?;
            Ok(GgufVal::F64(f64::from_bits(bits)))
        }
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Unknown GGUF metadata type: {}", vtype),
        )),
    }
}

fn get_u32(m: &HashMap<String, GgufVal>, k: &str) -> Option<u32> {
    match m.get(k) {
        Some(GgufVal::U32(v)) => Some(*v),
        Some(GgufVal::I32(v)) if *v >= 0 => Some(*v as u32),
        _ => None,
    }
}

fn get_f32(m: &HashMap<String, GgufVal>, k: &str) -> Option<f32> {
    match m.get(k) {
        Some(GgufVal::F32(v)) if v.is_finite() => Some(*v),
        Some(GgufVal::F64(v)) if v.is_finite() && (*v as f32).is_finite() => Some(*v as f32),
        _ => None,
    }
}

fn get_bool(m: &HashMap<String, GgufVal>, k: &str) -> Option<bool> {
    match m.get(k) {
        Some(GgufVal::Bool(v)) => Some(*v),
        _ => None,
    }
}

fn get_str<'a>(m: &'a HashMap<String, GgufVal>, k: &str) -> Option<&'a str> {
    match m.get(k) {
        Some(GgufVal::Str(s)) => Some(s.as_str()),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_temp_gguf(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!("oryon_test_{}_{}.gguf", name, std::process::id()));
        let mut f = File::create(&p).unwrap();
        f.write_all(bytes).unwrap();
        p
    }

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn rejects_nested_arrays_beyond_depth_cap() {
        // GGUF v3 header + 1 KV holding 6 nested array headers (depth > 4)
        let mut raw = Vec::new();
        raw.extend_from_slice(b"GGUF");
        raw.extend_from_slice(&3u32.to_le_bytes());
        raw.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        raw.extend_from_slice(&1u64.to_le_bytes()); // kv_count
        push_str(&mut raw, "test.nested");
        raw.extend_from_slice(&9u32.to_le_bytes()); // array vtype
        for _ in 0..5 {
            raw.extend_from_slice(&9u32.to_le_bytes()); // elem_type = array
            raw.extend_from_slice(&1u64.to_le_bytes()); // count = 1
        }
        raw.extend_from_slice(&4u32.to_le_bytes()); // leaf u32
        raw.extend_from_slice(&1u64.to_le_bytes());
        raw.extend_from_slice(&7u32.to_le_bytes());
        let p = write_temp_gguf("nested", &raw);
        let res = load_gguf(&p, 256);
        let _ = std::fs::remove_file(&p);
        assert!(res.is_err());
    }

    #[test]
    fn rejects_zero_alignment_and_huge_kv_count() {
        let mut raw = Vec::new();
        raw.extend_from_slice(b"GGUF");
        raw.extend_from_slice(&3u32.to_le_bytes());
        raw.extend_from_slice(&0u64.to_le_bytes());
        raw.extend_from_slice(&u64::MAX.to_le_bytes());
        let p = write_temp_gguf("huge_kv", &raw);
        let res = load_gguf(&p, 256);
        let _ = std::fs::remove_file(&p);
        assert!(res.is_err());

        // Minimal header with alignment = 0 as I32
        let mut z = Vec::new();
        z.extend_from_slice(b"GGUF");
        z.extend_from_slice(&3u32.to_le_bytes());
        z.extend_from_slice(&0u64.to_le_bytes());
        z.extend_from_slice(&1u64.to_le_bytes());
        push_str(&mut z, "general.alignment");
        z.extend_from_slice(&5u32.to_le_bytes()); // I32
        z.extend_from_slice(&0i32.to_le_bytes());
        let pz = write_temp_gguf("zero_align", &z);
        let res_z = load_gguf(&pz, 256);
        let _ = std::fs::remove_file(&pz);
        assert!(res_z.is_err());
    }

    #[test]
    fn negative_i32_rejected_by_get_u32() {
        let mut m = HashMap::new();
        m.insert("neg".to_string(), GgufVal::I32(-5));
        m.insert("pos".to_string(), GgufVal::I32(32));
        assert_eq!(get_u32(&m, "neg"), None);
        assert_eq!(get_u32(&m, "pos"), Some(32));
    }

    #[test]
    fn loads_valid_f32_mmap_gguf_and_rejects_oob_offset() {
        let build_gguf = |bad_offset: Option<u64>| -> Vec<u8> {
            // dim=2, n_heads=1, head_dim=2, kv_dim=2, hidden=2, n_layers=1, vocab=2
            let mut hdr = Vec::new();
            hdr.extend_from_slice(b"GGUF");
            hdr.extend_from_slice(&3u32.to_le_bytes());
            // Tensors: token_embd(2x2), output_norm(2), blk.0.* (attn_norm(2), wq, wk, wv, wo, ffn_norm(2), w_gate, w_up, w_down) = 11 tensors
            let t_names = [
                ("token_embd.weight", vec![2u64, 2u64], 4 * 4),
                ("output_norm.weight", vec![2u64], 2 * 4),
                ("blk.0.attn_norm.weight", vec![2u64], 2 * 4),
                ("blk.0.attn_q.weight", vec![2u64, 2u64], 4 * 4),
                ("blk.0.attn_k.weight", vec![2u64, 2u64], 4 * 4),
                ("blk.0.attn_v.weight", vec![2u64, 2u64], 4 * 4),
                ("blk.0.attn_output.weight", vec![2u64, 2u64], 4 * 4),
                ("blk.0.ffn_norm.weight", vec![2u64], 2 * 4),
                ("blk.0.ffn_gate.weight", vec![2u64, 2u64], 4 * 4),
                ("blk.0.ffn_up.weight", vec![2u64, 2u64], 4 * 4),
                ("blk.0.ffn_down.weight", vec![2u64, 2u64], 4 * 4),
            ];
            hdr.extend_from_slice(&(t_names.len() as u64).to_le_bytes());
            hdr.extend_from_slice(&10u64.to_le_bytes()); // kv_count
            let push_u32_kv = |b: &mut Vec<u8>, k: &str, v: u32| {
                push_str(b, k);
                b.extend_from_slice(&4u32.to_le_bytes());
                b.extend_from_slice(&v.to_le_bytes());
            };
            push_str(&mut hdr, "general.architecture");
            hdr.extend_from_slice(&8u32.to_le_bytes());
            push_str(&mut hdr, "llama");
            push_u32_kv(&mut hdr, "llama.embedding_length", 2);
            push_u32_kv(&mut hdr, "llama.feed_forward_length", 2);
            push_u32_kv(&mut hdr, "llama.block_count", 1);
            push_u32_kv(&mut hdr, "llama.attention.head_count", 1);
            push_u32_kv(&mut hdr, "llama.attention.head_count_kv", 1);
            push_u32_kv(&mut hdr, "llama.context_length", 16);
            push_u32_kv(&mut hdr, "tokenizer.ggml.bos_token_id", 0);
            push_u32_kv(&mut hdr, "tokenizer.ggml.eos_token_id", 1);
            push_str(&mut hdr, "tokenizer.ggml.tokens");
            hdr.extend_from_slice(&9u32.to_le_bytes()); // array
            hdr.extend_from_slice(&8u32.to_le_bytes()); // str
            hdr.extend_from_slice(&2u64.to_le_bytes());
            push_str(&mut hdr, "a");
            push_str(&mut hdr, "b");

            let mut off = 0u64;
            for (idx, (tname, dims, size)) in t_names.iter().enumerate() {
                push_str(&mut hdr, tname);
                hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                for &d in dims {
                    hdr.extend_from_slice(&d.to_le_bytes());
                }
                hdr.extend_from_slice(&GGML_TYPE_F32.to_le_bytes());
                let used_off = if idx == 0 { bad_offset.unwrap_or(off) } else { off };
                hdr.extend_from_slice(&used_off.to_le_bytes());
                off += *size as u64;
            }
            while hdr.len() % 32 != 0 {
                hdr.push(0);
            }
            hdr.extend(vec![0u8; off as usize]);
            hdr
        };

        let p_ok = write_temp_gguf("ok_f32", &build_gguf(None));
        let ok = load_gguf(&p_ok, 16);
        let _ = std::fs::remove_file(&p_ok);
        assert!(ok.is_ok(), "Valid minimal F32 GGUF failed: {:?}", ok.err());

        let p_oob = write_temp_gguf("oob_f32", &build_gguf(Some(1024 * 1024)));
        let oob = load_gguf(&p_oob, 16);
        let _ = std::fs::remove_file(&p_oob);
        assert!(oob.is_err());

        let p_trunc = write_temp_gguf("trunc_hdr", b"GGUF\x03\x00\x00\x00");
        let trunc = load_gguf(&p_trunc, 16);
        let _ = std::fs::remove_file(&p_trunc);
        assert!(trunc.is_err());
    }

    #[test]
    fn loads_f64_metadata_key_length_and_gguf_merges_end_to_end() {
        // dim=2, n_heads=2, n_kv_heads=1, key_length=2 => q_dim=4 (!= dim), kv_dim=2, hidden=2, vocab=8
        let t_names = [
            ("token_embd.weight", vec![2u64, 8u64], 16 * 4),
            ("output_norm.weight", vec![2u64], 2 * 4),
            ("blk.0.attn_norm.weight", vec![2u64], 2 * 4),
            ("blk.0.attn_q.weight", vec![2u64, 4u64], 8 * 4),
            ("blk.0.attn_k.weight", vec![2u64, 2u64], 4 * 4),
            ("blk.0.attn_v.weight", vec![2u64, 2u64], 4 * 4),
            ("blk.0.attn_output.weight", vec![4u64, 2u64], 8 * 4),
            ("blk.0.ffn_norm.weight", vec![2u64], 2 * 4),
            ("blk.0.ffn_gate.weight", vec![2u64, 2u64], 4 * 4),
            ("blk.0.ffn_up.weight", vec![2u64, 2u64], 4 * 4),
            ("blk.0.ffn_down.weight", vec![2u64, 2u64], 4 * 4),
        ];
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&(t_names.len() as u64).to_le_bytes());
        hdr.extend_from_slice(&15u64.to_le_bytes()); // kv_count

        let push_u32_kv = |b: &mut Vec<u8>, k: &str, v: u32| {
            push_str(b, k);
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        };
        let push_f64_kv = |b: &mut Vec<u8>, k: &str, v: f64| {
            push_str(b, k);
            b.extend_from_slice(&12u32.to_le_bytes());
            b.extend_from_slice(&v.to_bits().to_le_bytes());
        };
        let push_str_kv = |b: &mut Vec<u8>, k: &str, v: &str| {
            push_str(b, k);
            b.extend_from_slice(&8u32.to_le_bytes());
            push_str(b, v);
        };

        push_str_kv(&mut hdr, "general.architecture", "gemma3");
        push_u32_kv(&mut hdr, "gemma3.embedding_length", 2);
        push_u32_kv(&mut hdr, "gemma3.feed_forward_length", 2);
        push_u32_kv(&mut hdr, "gemma3.block_count", 1);
        push_u32_kv(&mut hdr, "gemma3.attention.head_count", 2);
        push_u32_kv(&mut hdr, "gemma3.attention.head_count_kv", 1);
        push_u32_kv(&mut hdr, "gemma3.attention.key_length", 2);
        push_f64_kv(&mut hdr, "gemma3.rope.freq_base", 1_000_000.0);
        push_f64_kv(&mut hdr, "gemma3.attention.layer_norm_rms_epsilon", 1e-6);
        push_u32_kv(&mut hdr, "gemma3.context_length", 16);
        push_u32_kv(&mut hdr, "tokenizer.ggml.bos_token_id", 1);
        push_u32_kv(&mut hdr, "tokenizer.ggml.eos_token_id", 2);
        push_u32_kv(&mut hdr, "tokenizer.ggml.unknown_token_id", 0);
        push_str(&mut hdr, "tokenizer.ggml.tokens");
        hdr.extend_from_slice(&9u32.to_le_bytes());
        hdr.extend_from_slice(&8u32.to_le_bytes());
        hdr.extend_from_slice(&8u64.to_le_bytes());
        for tok in ["<unk>", "<bos>", "<eos>", "a", "b", "ab", "<0x0A>", "<0xE0>"] {
            push_str(&mut hdr, tok);
        }
        push_str(&mut hdr, "tokenizer.ggml.merges");
        hdr.extend_from_slice(&9u32.to_le_bytes());
        hdr.extend_from_slice(&8u32.to_le_bytes());
        hdr.extend_from_slice(&1u64.to_le_bytes());
        push_str(&mut hdr, "a b");

        let mut off = 0u64;
        for (tname, dims, size) in &t_names {
            push_str(&mut hdr, tname);
            hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                hdr.extend_from_slice(&d.to_le_bytes());
            }
            hdr.extend_from_slice(&GGML_TYPE_F32.to_le_bytes());
            hdr.extend_from_slice(&off.to_le_bytes());
            off += *size as u64;
        }
        while hdr.len() % 32 != 0 {
            hdr.push(0);
        }
        hdr.extend(vec![0u8; off as usize]);

        let p = write_temp_gguf("f64_keylen_merges", &hdr);
        let res = load_gguf(&p, 16);
        let _ = std::fs::remove_file(&p);
        let (model, tok) = res.expect("F64 metadata + key_length + merges GGUF should load");
        assert_eq!(model.config.head_dim_override, Some(2));
        assert_eq!(model.config.q_dim(), 4);
        assert!((model.config.rope_theta - 1_000_000.0).abs() < 1.0);
        assert!((model.config.rms_eps - 1e-6).abs() < 1e-9);
        assert_eq!(tok.encode("ab\n", true), vec![1, 5, 6]);
    }
}
