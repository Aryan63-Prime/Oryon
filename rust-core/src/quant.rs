use crate::config::QuantType;
use std::io::{self, Read};
use std::thread;
use std::sync::Arc;
use memmap2::Mmap;

pub const BLOCK_SIZE: usize = 32;

/// Raised thread threshold (256 rows) avoids OS thread-spawn overhead on small matrices
/// while still saturating all 6 big Oryon V2 cores on 1B–7B models.
const PARALLEL_ROW_THRESHOLD: usize = 256;

#[derive(Clone)]
#[allow(non_camel_case_types)]
pub enum WeightMatrix {
    F32 {
        rows: usize,
        cols: usize,
        data: Vec<f32>,
    },
    Q8_0 {
        rows: usize,
        cols: usize,
        scales: Vec<f32>,
        quants: Vec<i8>,
    },
    Q4_0 {
        rows: usize,
        cols: usize,
        scales: Vec<f32>,
        packed: Vec<u8>,
    },
    Q4_K {
        rows: usize,
        cols: usize,
        blocks: Vec<u8>,
    },
    Q6_K {
        rows: usize,
        cols: usize,
        blocks: Vec<u8>,
    },
    F32Mmap {
        rows: usize,
        cols: usize,
        mmap: Arc<Mmap>,
        offset: usize,
    },
    Q4KMmap {
        rows: usize,
        cols: usize,
        mmap: Arc<Mmap>,
        offset: usize,
    },
    Q6KMmap {
        rows: usize,
        cols: usize,
        mmap: Arc<Mmap>,
        offset: usize,
    },
}

impl WeightMatrix {
    pub fn rows(&self) -> usize {
        match self {
            Self::F32 { rows, .. } | Self::Q8_0 { rows, .. } | Self::Q4_0 { rows, .. }
            | Self::Q4_K { rows, .. } | Self::Q6_K { rows, .. }
            | Self::F32Mmap { rows, .. } | Self::Q4KMmap { rows, .. } | Self::Q6KMmap { rows, .. } => *rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Self::F32 { cols, .. } | Self::Q8_0 { cols, .. } | Self::Q4_0 { cols, .. }
            | Self::Q4_K { cols, .. } | Self::Q6_K { cols, .. }
            | Self::F32Mmap { cols, .. } | Self::Q4KMmap { cols, .. } | Self::Q6KMmap { cols, .. } => *cols,
        }
    }

    pub fn dequantize_row(&self, row: usize, out: &mut [f32]) {
        let cols = self.cols();
        if cols == 0 || row >= self.rows() || out.len() != cols {
            out.fill(0.0);
            return;
        }
        match self {
            Self::F32 { data, .. } => {
                if let Some(slice) = row.checked_mul(cols).and_then(|s| s.checked_add(cols).and_then(|e| data.get(s..e))) {
                    out.copy_from_slice(slice);
                } else {
                    out.fill(0.0);
                }
            }
            Self::Q8_0 { scales, quants, .. } => {
                if cols % BLOCK_SIZE != 0 {
                    out.fill(0.0);
                    return;
                }
                let blocks_per_row = cols / BLOCK_SIZE;
                let Some(b0) = row.checked_mul(blocks_per_row) else { out.fill(0.0); return; };
                for b in 0..blocks_per_row {
                    let Some(&scale) = scales.get(b0 + b) else { out.fill(0.0); return; };
                    let q_start = (b0 + b) * BLOCK_SIZE;
                    let Some(q_slice) = quants.get(q_start..q_start + BLOCK_SIZE) else { out.fill(0.0); return; };
                    let dst = &mut out[b * BLOCK_SIZE..(b + 1) * BLOCK_SIZE];
                    for i in 0..BLOCK_SIZE {
                        dst[i] = (q_slice[i] as f32) * scale;
                    }
                }
            }
            Self::Q4_0 { scales, packed, .. } => {
                if cols % BLOCK_SIZE != 0 {
                    out.fill(0.0);
                    return;
                }
                let blocks_per_row = cols / BLOCK_SIZE;
                let Some(b0) = row.checked_mul(blocks_per_row) else { out.fill(0.0); return; };
                for b in 0..blocks_per_row {
                    let Some(&scale) = scales.get(b0 + b) else { out.fill(0.0); return; };
                    let p_start = (b0 + b) * (BLOCK_SIZE / 2);
                    let Some(p_slice) = packed.get(p_start..p_start + (BLOCK_SIZE / 2)) else { out.fill(0.0); return; };
                    let dst = &mut out[b * BLOCK_SIZE..(b + 1) * BLOCK_SIZE];
                    for i in 0..(BLOCK_SIZE / 2) {
                        let byte = p_slice[i];
                        dst[2 * i] = ((byte & 0x0F) as i32 - 8) as f32 * scale;
                        dst[2 * i + 1] = (((byte >> 4) & 0x0F) as i32 - 8) as f32 * scale;
                    }
                }
            }
            Self::Q4_K { blocks, .. } => dequant_q4_k_row(cols, row, blocks, out),
            Self::Q6_K { blocks, .. } => dequant_q6_k_row(cols, row, blocks, out),
            Self::F32Mmap { mmap, offset, .. } => {
                let Some(row_bytes) = cols.checked_mul(4) else { out.fill(0.0); return; };
                let Some(start) = row.checked_mul(row_bytes).and_then(|d| offset.checked_add(d)) else {
                    out.fill(0.0);
                    return;
                };
                if let Some(bytes) = start.checked_add(row_bytes).and_then(|end| mmap.get(start..end)) {
                    for i in 0..cols {
                        out[i] = f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
                    }
                } else {
                    out.fill(0.0);
                }
            }
            Self::Q4KMmap { mmap, offset, .. } => {
                if cols % QK_K != 0 { out.fill(0.0); return; }
                let row_bytes = (cols / QK_K) * BLOCK_Q4_K;
                if let Some(slice) = row.checked_mul(row_bytes)
                    .and_then(|d| offset.checked_add(d))
                    .and_then(|s| s.checked_add(row_bytes).and_then(|e| mmap.get(s..e)))
                {
                    dequant_q4_k_row(cols, 0, slice, out);
                } else {
                    out.fill(0.0);
                }
            }
            Self::Q6KMmap { mmap, offset, .. } => {
                if cols % QK_K != 0 { out.fill(0.0); return; }
                let row_bytes = (cols / QK_K) * BLOCK_Q6_K;
                if let Some(slice) = row.checked_mul(row_bytes)
                    .and_then(|d| offset.checked_add(d))
                    .and_then(|s| s.checked_add(row_bytes).and_then(|e| mmap.get(s..e)))
                {
                    dequant_q6_k_row(cols, 0, slice, out);
                } else {
                    out.fill(0.0);
                }
            }
        }
    }

    pub fn matvec(&self, x: &[f32], out: &mut [f32], n_threads: usize) {
        let rows = self.rows();
        let cols = self.cols();
        if rows == 0 || cols == 0 || x.len() != cols || out.len() != rows {
            out.fill(0.0);
            return;
        }
        let use_threads = if rows < PARALLEL_ROW_THRESHOLD {
            1
        } else {
            n_threads.max(1).min(rows)
        };

        match self {
            Self::F32 { data, .. } => {
                if data.len() < rows.saturating_mul(cols) {
                    out.fill(0.0);
                    return;
                }
                parallel_rows(out, use_threads, |r| dot_f32(&data[r * cols..(r + 1) * cols], x));
            }
            Self::Q4_K { blocks, .. } => {
                if cols % QK_K != 0 || blocks.len() < rows.saturating_mul((cols / QK_K) * BLOCK_Q4_K) {
                    out.fill(0.0);
                    return;
                }
                parallel_rows_with_scratch(out, use_threads, cols, |r, row_buf| {
                    dequant_q4_k_row(cols, r, blocks, row_buf);
                    dot_f32(row_buf, x)
                });
            }
            Self::Q6_K { blocks, .. } => {
                if cols % QK_K != 0 || blocks.len() < rows.saturating_mul((cols / QK_K) * BLOCK_Q6_K) {
                    out.fill(0.0);
                    return;
                }
                parallel_rows_with_scratch(out, use_threads, cols, |r, row_buf| {
                    dequant_q6_k_row(cols, r, blocks, row_buf);
                    dot_f32(row_buf, x)
                });
            }
            Self::F32Mmap { mmap, offset, .. } => {
                let Some(row_bytes) = cols.checked_mul(4) else { out.fill(0.0); return; };
                let Some(end) = rows.checked_mul(row_bytes).and_then(|tot| offset.checked_add(tot)) else {
                    out.fill(0.0);
                    return;
                };
                if end > mmap.len() {
                    out.fill(0.0);
                    return;
                }
                parallel_rows(out, use_threads, |r| {
                    let s = offset + r * row_bytes;
                    let bytes = &mmap[s..s + row_bytes];
                    let mut sum = 0.0f32;
                    for i in 0..cols {
                        let w = f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
                        sum += w * x[i];
                    }
                    sum
                });
            }
            Self::Q4KMmap { mmap, offset, .. } => {
                if cols % QK_K != 0 {
                    out.fill(0.0);
                    return;
                }
                let row_bytes = (cols / QK_K) * BLOCK_Q4_K;
                let Some(end) = rows.checked_mul(row_bytes).and_then(|tot| offset.checked_add(tot)) else {
                    out.fill(0.0);
                    return;
                };
                if end > mmap.len() {
                    out.fill(0.0);
                    return;
                }
                parallel_rows_with_scratch(out, use_threads, cols, |r, row_buf| {
                    let s = offset + r * row_bytes;
                    let slice = &mmap[s..s + row_bytes];
                    dequant_q4_k_row(cols, 0, slice, row_buf);
                    dot_f32(row_buf, x)
                });
            }
            Self::Q6KMmap { mmap, offset, .. } => {
                if cols % QK_K != 0 {
                    out.fill(0.0);
                    return;
                }
                let row_bytes = (cols / QK_K) * BLOCK_Q6_K;
                let Some(end) = rows.checked_mul(row_bytes).and_then(|tot| offset.checked_add(tot)) else {
                    out.fill(0.0);
                    return;
                };
                if end > mmap.len() {
                    out.fill(0.0);
                    return;
                }
                parallel_rows_with_scratch(out, use_threads, cols, |r, row_buf| {
                    let s = offset + r * row_bytes;
                    let slice = &mmap[s..s + row_bytes];
                    dequant_q6_k_row(cols, 0, slice, row_buf);
                    dot_f32(row_buf, x)
                });
            }
            Self::Q8_0 { scales, quants, .. } => {
                if cols % BLOCK_SIZE != 0 {
                    out.fill(0.0);
                    return;
                }
                let blocks_per_row = cols / BLOCK_SIZE;
                if scales.len() < rows.saturating_mul(blocks_per_row) || quants.len() < rows.saturating_mul(cols) {
                    out.fill(0.0);
                    return;
                }
                let (x_scales, x_quants) = quantize_vec_q8(x);
                if use_threads == 1 {
                    for r in 0..rows {
                        out[r] = dot_q8_row(
                            &scales[r * blocks_per_row..(r + 1) * blocks_per_row],
                            &quants[r * cols..(r + 1) * cols],
                            &x_scales,
                            &x_quants,
                        );
                    }
                } else {
                    let chunk = (rows + use_threads - 1) / use_threads;
                    let xs_ref = &x_scales;
                    let xq_ref = &x_quants;
                    thread::scope(|s| {
                        for (t, out_chunk) in out.chunks_mut(chunk).enumerate() {
                            let r_start = t * chunk;
                            s.spawn(move || {
                                for (i, o) in out_chunk.iter_mut().enumerate() {
                                    let r = r_start + i;
                                    *o = dot_q8_row(
                                        &scales[r * blocks_per_row..(r + 1) * blocks_per_row],
                                        &quants[r * cols..(r + 1) * cols],
                                        xs_ref,
                                        xq_ref,
                                    );
                                }
                            });
                        }
                    });
                }
            }
            Self::Q4_0 { scales, packed, .. } => {
                if cols % BLOCK_SIZE != 0 {
                    out.fill(0.0);
                    return;
                }
                let blocks_per_row = cols / BLOCK_SIZE;
                let bytes_per_row = cols / 2;
                if scales.len() < rows.saturating_mul(blocks_per_row) || packed.len() < rows.saturating_mul(bytes_per_row) {
                    out.fill(0.0);
                    return;
                }
                let (x_scales, x_quants) = quantize_vec_q8(x);
                if use_threads == 1 {
                    for r in 0..rows {
                        out[r] = dot_q4_row(
                            &scales[r * blocks_per_row..(r + 1) * blocks_per_row],
                            &packed[r * bytes_per_row..(r + 1) * bytes_per_row],
                            &x_scales,
                            &x_quants,
                        );
                    }
                } else {
                    let chunk = (rows + use_threads - 1) / use_threads;
                    let xs_ref = &x_scales;
                    let xq_ref = &x_quants;
                    thread::scope(|s| {
                        for (t, out_chunk) in out.chunks_mut(chunk).enumerate() {
                            let r_start = t * chunk;
                            s.spawn(move || {
                                for (i, o) in out_chunk.iter_mut().enumerate() {
                                    let r = r_start + i;
                                    *o = dot_q4_row(
                                        &scales[r * blocks_per_row..(r + 1) * blocks_per_row],
                                        &packed[r * bytes_per_row..(r + 1) * bytes_per_row],
                                        xs_ref,
                                        xq_ref,
                                    );
                                }
                            });
                        }
                    });
                }
            }
        }
    }

    pub fn read_from<R: Read>(
        r: &mut R,
        rows: usize,
        cols: usize,
        qtype: QuantType,
    ) -> io::Result<Self> {
        let total = rows.checked_mul(cols).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "Matrix dimensions overflow usize")
        })?;
        if rows == 0 || cols == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Matrix rows and cols must be > 0",
            ));
        }
        match qtype {
            QuantType::F32 => {
                let byte_len = total.checked_mul(4).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "F32 matrix byte size overflow")
                })?;
                if byte_len > crate::config::MAX_RUNSTATE_BYTES {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "F32 matrix exceeds maximum allowed allocation size",
                    ));
                }
                let mut raw = vec![0u8; byte_len];
                r.read_exact(&mut raw)?;
                let data = raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                Ok(Self::F32 { rows, cols, data })
            }
            QuantType::Q8_0 => {
                if cols % BLOCK_SIZE != 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Q8_0 cols must be a multiple of 32",
                    ));
                }
                let n_blocks = total / BLOCK_SIZE;
                let byte_len = n_blocks.checked_mul(4 + BLOCK_SIZE).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "Q8_0 matrix byte size overflow")
                })?;
                if byte_len > crate::config::MAX_RUNSTATE_BYTES {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Q8_0 matrix exceeds maximum allowed allocation size",
                    ));
                }
                let mut scales = Vec::with_capacity(n_blocks);
                let mut quants = Vec::with_capacity(total);
                let mut block_buf = [0u8; 4 + BLOCK_SIZE];
                for _ in 0..n_blocks {
                    r.read_exact(&mut block_buf)?;
                    scales.push(f32::from_le_bytes(block_buf[0..4].try_into().unwrap()));
                    for &b in &block_buf[4..] {
                        quants.push(b as i8);
                    }
                }
                Ok(Self::Q8_0 {
                    rows,
                    cols,
                    scales,
                    quants,
                })
            }
            QuantType::Q4_0 => {
                if cols % BLOCK_SIZE != 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Q4_0 cols must be a multiple of 32",
                    ));
                }
                let n_blocks = total / BLOCK_SIZE;
                let byte_len = n_blocks.checked_mul(4 + BLOCK_SIZE / 2).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "Q4_0 matrix byte size overflow")
                })?;
                if byte_len > crate::config::MAX_RUNSTATE_BYTES {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Q4_0 matrix exceeds maximum allowed allocation size",
                    ));
                }
                let mut scales = Vec::with_capacity(n_blocks);
                let mut packed = Vec::with_capacity(total / 2);
                let mut block_buf = [0u8; 4 + BLOCK_SIZE / 2];
                for _ in 0..n_blocks {
                    r.read_exact(&mut block_buf)?;
                    scales.push(f32::from_le_bytes(block_buf[0..4].try_into().unwrap()));
                    packed.extend_from_slice(&block_buf[4..]);
                }
                Ok(Self::Q4_0 {
                    rows,
                    cols,
                    scales,
                    packed,
                })
            }
            QuantType::Q4_K | QuantType::Q6_K => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "K-quant ORYN checkpoints are not supported",
            )),
        }
    }
}

#[inline]
fn dot_i8_scalar(a: &[i8], b: &[i8]) -> i32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x as i32) * (y as i32))
        .sum()
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot_i8_aarch64_dotprod(a: &[i8], b: &[i8]) -> i32 {
    use core::arch::aarch64::{vaddvq_s32, vdotq_s32, vdupq_n_s32, vld1q_s8};
    let n = a.len().min(b.len());
    let mut acc = vdupq_n_s32(0);
    let mut i = 0usize;
    while i + 16 <= n {
        let va = vld1q_s8(a.as_ptr().add(i));
        let vb = vld1q_s8(b.as_ptr().add(i));
        acc = vdotq_s32(acc, va, vb);
        i += 16;
    }
    let mut sum = vaddvq_s32(acc);
    while i < n {
        sum += (a[i] as i32) * (b[i] as i32);
        i += 1;
    }
    sum
}

#[inline]
fn dot_i8_fast(a: &[i8], b: &[i8]) -> i32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { dot_i8_aarch64_dotprod(a, b) };
        }
    }
    dot_i8_scalar(a, b)
}

fn quantize_vec_q8(x: &[f32]) -> (Vec<f32>, Vec<i8>) {
    let n_blocks = x.len().div_ceil(BLOCK_SIZE);
    let mut scales = Vec::with_capacity(n_blocks);
    let mut quants = Vec::with_capacity(x.len());
    for block in x.chunks(BLOCK_SIZE) {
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
        scales.push(scale);
        for &v in block {
            let safe_v = if v.is_finite() { v } else { 0.0 };
            quants.push((safe_v / scale).round().clamp(-127.0, 127.0) as i8);
        }
    }
    (scales, quants)
}

fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn dot_q8_row(w_scales: &[f32], w_quants: &[i8], x_scales: &[f32], x_quants: &[i8]) -> f32 {
    let mut acc = 0.0f32;
    for b in 0..w_scales.len() {
        let ws = &w_quants[b * BLOCK_SIZE..(b + 1) * BLOCK_SIZE];
        let xs = &x_quants[b * BLOCK_SIZE..(b + 1) * BLOCK_SIZE];
        acc += dot_i8_fast(ws, xs) as f32 * w_scales[b] * x_scales[b];
    }
    acc
}

fn dot_q4_row(w_scales: &[f32], w_packed: &[u8], x_scales: &[f32], x_quants: &[i8]) -> f32 {
    let mut acc = 0.0f32;
    let mut wq = [0i8; BLOCK_SIZE];
    for b in 0..w_scales.len() {
        let wp = &w_packed[b * 16..(b + 1) * 16];
        let xs = &x_quants[b * BLOCK_SIZE..(b + 1) * BLOCK_SIZE];
        for i in 0..16 {
            wq[2 * i] = (wp[i] & 15) as i8 - 8;
            wq[2 * i + 1] = (wp[i] >> 4) as i8 - 8;
        }
        acc += dot_i8_fast(&wq, xs) as f32 * w_scales[b] * x_scales[b];
    }
    acc
}

const QK_K: usize = 256;
const BLOCK_Q4_K: usize = 144;
const BLOCK_Q6_K: usize = 210;

#[inline]
pub fn f16_le(bytes: &[u8]) -> f32 {
    if bytes.len() < 2 {
        return 0.0;
    }
    let bits = u16::from_le_bytes([bytes[0], bytes[1]]);
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let mant = (bits & 0x03FF) as u32;
    let val = if exp == 0 {
        if mant == 0 {
            0.0f32
        } else {
            // Subnormal IEEE 754 binary16: 2^-14 * (mant / 1024)
            (mant as f32) * (2.0f32).powi(-24)
        }
    } else if exp == 31 {
        if mant == 0 { f32::INFINITY } else { f32::NAN }
    } else {
        (1.0f32 + (mant as f32) / 1024.0f32) * (2.0f32).powi(exp - 15)
    };
    if sign == 1 { -val } else { val }
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

fn dequant_q4_k_row(cols: usize, row: usize, blocks: &[u8], out: &mut [f32]) {
    if cols == 0 || cols % QK_K != 0 || out.len() != cols {
        out.fill(0.0);
        return;
    }
    let super_blocks = cols / QK_K;
    let Some(row_bytes) = super_blocks.checked_mul(BLOCK_Q4_K) else {
        out.fill(0.0);
        return;
    };
    let Some(row_slice) = row
        .checked_mul(row_bytes)
        .and_then(|start| start.checked_add(row_bytes).and_then(|end| blocks.get(start..end)))
    else {
        out.fill(0.0);
        return;
    };

    for sb in 0..super_blocks {
        let blk = &row_slice[sb * BLOCK_Q4_K..(sb + 1) * BLOCK_Q4_K];
        let d = f16_le(&blk[0..2]);
        let dmin = f16_le(&blk[2..4]);
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let y = &mut out[sb * QK_K..(sb + 1) * QK_K];

        let mut is = 0usize;
        for chunk in 0..4 {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = d * (sc1 as f32);
            let dm1 = dmin * (m1 as f32);
            let d2 = d * (sc2 as f32);
            let dm2 = dmin * (m2 as f32);

            let q = &qs[chunk * 32..(chunk + 1) * 32];
            let base = chunk * 64;
            for l in 0..32 {
                y[base + l] = d1 * ((q[l] & 0x0F) as f32) - dm1;
                y[base + 32 + l] = d2 * ((q[l] >> 4) as f32) - dm2;
            }
            is += 2;
        }
    }
}

fn dequant_q6_k_row(cols: usize, row: usize, blocks: &[u8], out: &mut [f32]) {
    if cols == 0 || cols % QK_K != 0 || out.len() != cols {
        out.fill(0.0);
        return;
    }
    let super_blocks = cols / QK_K;
    let Some(row_bytes) = super_blocks.checked_mul(BLOCK_Q6_K) else {
        out.fill(0.0);
        return;
    };
    let Some(row_slice) = row
        .checked_mul(row_bytes)
        .and_then(|start| start.checked_add(row_bytes).and_then(|end| blocks.get(start..end)))
    else {
        out.fill(0.0);
        return;
    };

    for sb in 0..super_blocks {
        let blk = &row_slice[sb * BLOCK_Q6_K..(sb + 1) * BLOCK_Q6_K];
        let ql_all = &blk[0..128];
        let qh_all = &blk[128..192];
        let sc_all = &blk[192..208];
        let d = f16_le(&blk[208..210]);
        let y_all = &mut out[sb * QK_K..(sb + 1) * QK_K];

        for half in 0..2 {
            let ql = &ql_all[half * 64..(half + 1) * 64];
            let qh = &qh_all[half * 32..(half + 1) * 32];
            let sc = &sc_all[half * 8..(half + 1) * 8];
            let y = &mut y_all[half * 128..(half + 1) * 128];

            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) as i32 - 32;
                let q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;

                y[l] = d * (sc[is] as i8 as f32) * (q1 as f32);
                y[l + 32] = d * (sc[is + 2] as i8 as f32) * (q2 as f32);
                y[l + 64] = d * (sc[is + 4] as i8 as f32) * (q3 as f32);
                y[l + 96] = d * (sc[is + 6] as i8 as f32) * (q4 as f32);
            }
        }
    }
}

#[cfg(test)]
mod k_quant_tests {
    use super::*;

    fn f32_to_f16_ieee(val: f32) -> u16 {
        let bits = val.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32 - 127;
        let mant = bits & 0x007F_FFFF;
        if exp > 15 {
            sign | 0x7C00
        } else if exp < -24 {
            sign
        } else if exp < -14 {
            let full_mant = (0x0080_0000 | mant) >> ((-14 - exp) + 13);
            sign | (full_mant as u16)
        } else {
            let e16 = ((exp + 15) as u16) << 10;
            let m16 = (mant >> 13) as u16;
            sign | e16 | m16
        }
    }

    #[test]
    fn f16_le_decodes_normals_and_subnormals() {
        assert!((f16_le(&0x3C00u16.to_le_bytes()) - 1.0).abs() < 1e-6);
        assert!((f16_le(&0xBC00u16.to_le_bytes()) + 1.0).abs() < 1e-6);
        // Smallest positive IEEE 754 binary16 subnormal: 2^-24
        let sub_expected = 2.0f32.powi(-24);
        assert!((f16_le(&0x0001u16.to_le_bytes()) - sub_expected).abs() < 1e-10);
        // Larger subnormal: mant=512 -> 2^-15
        assert!((f16_le(&0x0200u16.to_le_bytes()) - 2.0f32.powi(-15)).abs() < 1e-8);
    }

    #[test]
    fn q4_k_dequant_matches_ggml_high_bits_and_split_nibbles() {
        let mut block = vec![0u8; BLOCK_Q4_K];
        block[0..2].copy_from_slice(&f32_to_f16_ieee(1.0).to_le_bytes()); // d = 1.0
        block[2..4].copy_from_slice(&f32_to_f16_ieee(0.5).to_le_bytes()); // dmin = 0.5
        // Set upper 2 bits in scales[0..8] and low/high nibbles in scales[8..12] so j >= 4 scales & mins are exercised:
        // j=0: sc=2, m=3; j=4: sc = (scales[8]&0xF) | ((scales[0]>>6)<<4) = 1 | (1<<4) = 17,
        //                     m  = (scales[8]>>4)  | ((scales[4]>>6)<<4) = 2 | (3<<4) = 50.
        block[4] = 2 | (1 << 6);   // scales[0]: j=0 sc=2, high2 for sc[4]=1
        block[8] = 3 | (3 << 6);   // scales[4]: j=0 m=3, high2 for m[4]=3
        block[12] = 1 | (2 << 4);  // scales[8]: low4 for sc[4]=1, high4 for m[4]=2
        // First 32 bytes of qs -> chunk 0: low nibble = 5 (elems 0..31), high nibble = 9 (elems 32..63)
        for b in &mut block[16..48] {
            *b = 0x95;
        }
        // Third 32 bytes of qs -> chunk 2 (j=4, j=5): low nibble = 4 (elems 128..159), high nibble = 0 (elems 160..191)
        for b in &mut block[80..112] {
            *b = 0x04;
        }
        let matrix = WeightMatrix::Q4_K { rows: 1, cols: 256, blocks: block };
        let mut deq = vec![0.0f32; 256];
        matrix.dequantize_row(0, &mut deq);

        // Chunk 0 low (j=0): 1.0 * 2 * 5 - 0.5 * 3 = 8.5
        assert!((deq[0] - 8.5).abs() < 1e-4);
        assert!((deq[31] - 8.5).abs() < 1e-4);
        // Chunk 0 high (j=1): sc=0, m=0 -> 0.0
        assert!((deq[32] - 0.0).abs() < 1e-4);
        // Chunk 2 low (j=4): sc=17, m=50, q=4 -> 1.0 * 17 * 4 - 0.5 * 50 = 43.0
        assert!((deq[128] - 43.0).abs() < 1e-4);
        assert!((deq[159] - 43.0).abs() < 1e-4);

        let mut x = vec![0.0f32; 256];
        x[0] = 1.0;
        x[128] = 1.0;
        let mut out = vec![0.0f32; 1];
        matrix.matvec(&x, &mut out, 1);
        assert!((out[0] - 51.5).abs() < 0.2);
    }

    #[test]
    fn q6_k_dequant_matches_ggml_two_halves_and_qh_bits() {
        let mut block = vec![0u8; BLOCK_Q6_K];
        block[208..210].copy_from_slice(&f32_to_f16_ieee(1.0).to_le_bytes()); // d = 1.0
        // First half scales: sc[0] = 2, sc[2] = -3, sc[4] = 1, sc[6] = 4
        block[192] = 2u8;
        block[194] = (-3i8) as u8;
        block[196] = 1u8;
        block[198] = 4u8;
        // Second half scales: sc[8 + 0] = 5 (distinct from sc[0]=2)
        block[200] = 5u8;

        // First half l=0: ql[0] = 0x53 (q1 low=3, q3 low=5), ql[32] = 0x24 (q2 low=4, q4 low=2)
        block[0] = 0x53;
        block[32] = 0x24;
        // qh[0]: bits 0..1=2 (q1+=32 -> 35-32=3), bits 2..3=1 (q2+=16 -> 20-32=-12),
        //        bits 4..5=3 (q3+=48 -> 53-32=21), bits 6..7=2 (q4+=32 -> 34-32=2)
        block[128] = (2 << 0) | (1 << 2) | (3 << 4) | (2 << 6);

        // Second half l=0 (half=1 -> ql_all[64], qh_all[32]):
        block[64] = 0x04; // low nibble = 4 -> q1 = 4 + (2<<4) - 32 = 36 - 32 = 4
        block[160] = 2;   // qh bits 0..1 = 2

        let matrix = WeightMatrix::Q6_K { rows: 1, cols: 256, blocks: block };
        let mut deq = vec![0.0f32; 256];
        matrix.dequantize_row(0, &mut deq);

        assert!((deq[0] - 6.0).abs() < 1e-4);   // sc[0]=2 * 3 = 6
        assert!((deq[32] - 36.0).abs() < 1e-4); // sc[2]=-3 * -12 = 36
        assert!((deq[64] - 21.0).abs() < 1e-4); // sc[4]=1 * 21 = 21
        assert!((deq[96] - 8.0).abs() < 1e-4);  // sc[6]=4 * 2 = 8
        assert!((deq[128] - 20.0).abs() < 1e-4);// sc[8]=5 * 4 = 20

        let mut x = vec![0.0f32; 256];
        x[0] = 1.0;
        x[128] = 1.0;
        let mut out = vec![0.0f32; 1];
        matrix.matvec(&x, &mut out, 1);
        assert!((out[0] - 26.0).abs() < 0.2);
    }

    #[test]
    fn undersized_k_quant_dequantize_row_zeroes_without_panic() {
        let matrix = WeightMatrix::Q4_K { rows: 1, cols: 256, blocks: vec![0u8; 8] };
        let mut out = vec![1.0f32; 256];
        matrix.dequantize_row(0, &mut out);
        assert!(out.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn parallel_q4_k_and_q6_k_matvec_matches_single_thread_parity() {
        let rows = 300usize;
        let cols = 256usize;
        let x: Vec<f32> = (0..cols).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();

        // Populate deterministic pseudo-random Q4_K blocks across all 300 rows (> PARALLEL_ROW_THRESHOLD).
        let mut q4k_blocks = vec![0u8; rows * BLOCK_Q4_K];
        for r in 0..rows {
            let blk = &mut q4k_blocks[r * BLOCK_Q4_K..(r + 1) * BLOCK_Q4_K];
            blk[0..2].copy_from_slice(&f32_to_f16_ieee(0.5 + (r % 5) as f32 * 0.1).to_le_bytes());
            blk[2..4].copy_from_slice(&f32_to_f16_ieee(0.25).to_le_bytes());
            for j in 4..16 {
                blk[j] = ((r * 7 + j * 13) & 0xFF) as u8;
            }
            for j in 16..BLOCK_Q4_K {
                blk[j] = ((r * 11 + j * 3) & 0xFF) as u8;
            }
        }
        let m4 = WeightMatrix::Q4_K { rows, cols, blocks: q4k_blocks };
        let mut out_q4k_1t = vec![0.0f32; rows];
        let mut out_q4k_4t = vec![0.0f32; rows];
        m4.matvec(&x, &mut out_q4k_1t, 1);
        m4.matvec(&x, &mut out_q4k_4t, 4);
        for r in 0..rows {
            assert!(
                (out_q4k_1t[r] - out_q4k_4t[r]).abs() < 1e-5,
                "Q4_K parity mismatch at row {r}: 1t={} vs 4t={}",
                out_q4k_1t[r],
                out_q4k_4t[r]
            );
        }

        // Same multi-thread parity verification for Q6_K.
        let mut q6k_blocks = vec![0u8; rows * BLOCK_Q6_K];
        for r in 0..rows {
            let blk = &mut q6k_blocks[r * BLOCK_Q6_K..(r + 1) * BLOCK_Q6_K];
            for j in 0..208 {
                blk[j] = ((r * 13 + j * 5) & 0xFF) as u8;
            }
            blk[208..210].copy_from_slice(&f32_to_f16_ieee(0.75 + (r % 3) as f32 * 0.25).to_le_bytes());
        }
        let m6 = WeightMatrix::Q6_K { rows, cols, blocks: q6k_blocks };
        let mut out_q6k_1t = vec![0.0f32; rows];
        let mut out_q6k_4t = vec![0.0f32; rows];
        m6.matvec(&x, &mut out_q6k_1t, 1);
        m6.matvec(&x, &mut out_q6k_4t, 4);
        for r in 0..rows {
            assert!(
                (out_q6k_1t[r] - out_q6k_4t[r]).abs() < 1e-5,
                "Q6_K parity mismatch at row {r}: 1t={} vs 4t={}",
                out_q6k_1t[r],
                out_q6k_4t[r]
            );
        }
    }

    #[test]
    fn dot_i8_fast_matches_scalar_across_lengths_and_signs() {
        for len in [32usize, 64usize, 128usize] {
            let a: Vec<i8> = (0..len)
                .map(|i| (((i * 17 + 5) % 255) as i32 - 127) as i8)
                .collect();
            let b: Vec<i8> = (0..len)
                .map(|i| (((i * 31 + 19) % 255) as i32 - 127) as i8)
                .collect();
            assert_eq!(dot_i8_fast(&a, &b), dot_i8_scalar(&a, &b));
        }
    }
}

fn parallel_rows<F>(out: &mut [f32], use_threads: usize, row_fn: F)
where
    F: Fn(usize) -> f32 + Sync,
{
    let n = out.len();
    if use_threads <= 1 || n < 64 {
        for (r, slot) in out.iter_mut().enumerate() {
            *slot = row_fn(r);
        }
        return;
    }
    let threads = use_threads.min(n);
    let chunk = (n + threads - 1) / threads;
    thread::scope(|s| {
        for (t, slice) in out.chunks_mut(chunk).enumerate() {
            let row_start = t * chunk;
            let row_fn_ref = &row_fn;
            s.spawn(move || {
                for (i, slot) in slice.iter_mut().enumerate() {
                    *slot = row_fn_ref(row_start + i);
                }
            });
        }
    });
}

fn parallel_rows_with_scratch<F>(out: &mut [f32], use_threads: usize, cols: usize, row_fn: F)
where
    F: Fn(usize, &mut [f32]) -> f32 + Sync,
{
    let n = out.len();
    if use_threads <= 1 || n < 64 {
        let mut scratch = vec![0.0f32; cols];
        for (r, slot) in out.iter_mut().enumerate() {
            *slot = row_fn(r, &mut scratch);
        }
        return;
    }
    let threads = use_threads.min(n);
    let chunk = (n + threads - 1) / threads;
    thread::scope(|s| {
        for (t, slice) in out.chunks_mut(chunk).enumerate() {
            let row_start = t * chunk;
            let row_fn_ref = &row_fn;
            s.spawn(move || {
                let mut scratch = vec![0.0f32; cols];
                for (i, slot) in slice.iter_mut().enumerate() {
                    *slot = row_fn_ref(row_start + i, &mut scratch);
                }
            });
        }
    });
}
