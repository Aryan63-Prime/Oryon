#[inline]
pub fn rms_norm(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    let n = x.len().min(out.len()).min(weight.len());
    if n == 0 {
        return;
    }
    let mut ss = 0.0f32;
    for &v in &x[..n] {
        ss += v * v;
    }
    let safe_eps = if eps.is_finite() && eps > 0.0 { eps } else { 1e-5 };
    let mean_sq = ss / n as f32;
    let inv_rms = if mean_sq.is_finite() {
        let denom = (mean_sq + safe_eps).sqrt();
        if denom.is_finite() && denom > 0.0 { 1.0 / denom } else { 0.0 }
    } else {
        0.0
    };
    for i in 0..n {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

#[inline]
pub fn softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let mut max_val = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v.is_finite() && v > max_val {
            max_val = v;
        }
    }
    if !max_val.is_finite() {
        let uniform = 1.0 / x.len() as f32;
        x.fill(uniform);
        return;
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        let p = if v.is_finite() { (*v - max_val).exp() } else { 0.0 };
        *v = p;
        sum += p;
    }
    if sum > 0.0 && sum.is_finite() {
        let inv = 1.0 / sum;
        for v in x.iter_mut() {
            *v *= inv;
        }
    } else {
        let uniform = 1.0 / x.len() as f32;
        x.fill(uniform);
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub fn apply_rope_head(vec: &mut [f32], pos: usize, head_dim: usize, rope_theta: f32) {
    let half = head_dim / 2;
    let pos_f = pos as f32;
    for i in 0..half {
        let freq = 1.0 / rope_theta.powf((2 * i) as f32 / head_dim as f32);
        let angle = pos_f * freq;
        let (sin_a, cos_a) = angle.sin_cos();
        let x0 = vec[i];
        let x1 = vec[i + half];
        vec[i] = x0 * cos_a - x1 * sin_a;
        vec[i + half] = x0 * sin_a + x1 * cos_a;
    }
}
