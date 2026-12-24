//! Native pure-Rust evaluator for `eg2-walkneg-head.onnx` (eliminating `onnxruntime` from `Eg2Cpu`).
//!
//! Reads the 9 f32 initializers directly from the ONNX protobuf wire format (zero protobuf/ORT deps),
//! deduplicates repeated `(read, question)` pairs (as in `stateful.py`'s batched Noul scoring), and
//! runs the 4 tiny linear layers through `simd::gemm_serial`.

use crate::simd::{gemm_serial, softmax};
use anyhow::{Context, Result, bail};
use std::collections::HashMap;
use std::path::Path;

const DIM: usize = 768;

fn read_varint(buf: &[u8], i: &mut usize) -> Result<u64> {
    let mut res = 0u64;
    let mut shift = 0u32;
    loop {
        let &b = buf.get(*i).context("truncated varint")?;
        *i += 1;
        res |= ((b & 0x7f) as u64) << shift;
        if b & 0x80 == 0 {
            return Ok(res);
        }
        shift += 7;
        if shift >= 64 {
            bail!("varint overflow");
        }
    }
}

fn parse_fields(buf: &[u8]) -> Result<Vec<(u32, u8, &[u8], u64)>> {
    let mut i = 0;
    let mut out = Vec::new();
    while i < buf.len() {
        let tag = read_varint(buf, &mut i)?;
        let fn_num = (tag >> 3) as u32;
        let wt = (tag & 7) as u8;
        match wt {
            0 => {
                let v = read_varint(buf, &mut i)?;
                out.push((fn_num, wt, &[][..], v));
            }
            1 => {
                let s = buf.get(i..i + 8).context("truncated fixed64")?;
                i += 8;
                out.push((fn_num, wt, s, 0));
            }
            2 => {
                let ln = read_varint(buf, &mut i)? as usize;
                let s = buf.get(i..i + ln).context("truncated len-delimited")?;
                i += ln;
                out.push((fn_num, wt, s, 0));
            }
            5 => {
                let s = buf.get(i..i + 4).context("truncated fixed32")?;
                i += 4;
                out.push((fn_num, wt, s, 0));
            }
            _ => bail!("unsupported wire type {wt}"),
        }
    }
    Ok(out)
}

#[inline(always)]
fn gelu_erf_scalar(x: f32) -> f32 {
    // Abramowitz-Stegun 7.1.26 erf approximation (max abs err < 1.5e-7)
    let z = x * std::f32::consts::FRAC_1_SQRT_2;
    let sign = if z < 0.0 { -1.0f32 } else { 1.0f32 };
    let ax = z.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    let erf = sign * (1.0 - poly * (-ax * ax).exp());
    0.5 * x * (1.0 + erf)
}

/// Pure-Rust scoring head matching `eg2-walkneg-head.onnx` to `< 1e-6` max abs error.
pub struct ScoringHead {
    scale: f32,
    /// `[512, 2304]` row-major (B for `A B^T`)
    f0_w: Vec<f32>,
    f0_b: Vec<f32>,
    /// `[768, 512]` row-major
    f2_w: Vec<f32>,
    f2_b: Vec<f32>,
    /// `[512, 2304]` row-major (transposed from ONNX's `[2304, 512]`)
    m0_w: Vec<f32>,
    m0_b: Vec<f32>,
    /// `[512]`
    m2_w: Vec<f32>,
    m2_b: f32,
}

impl ScoringHead {
    pub fn load_onnx(path: &Path) -> Result<Self> {
        let raw = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
        let mut tensors: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
        for (fn_num, wt, slice, _) in parse_fields(&raw)? {
            if fn_num == 7 && wt == 2 {
                for (gfn, gwt, gslice, _) in parse_fields(slice)? {
                    if gfn == 5 && gwt == 2 {
                        let mut name = String::new();
                        let mut dims = Vec::new();
                        let mut raw_f = Vec::new();
                        for (tfn, twt, tslice, tv) in parse_fields(gslice)? {
                            match (tfn, twt) {
                                (1, 0) => dims.push(tv as usize),
                                (8, 2) => name = std::str::from_utf8(tslice)?.to_string(),
                                (9, 2) => raw_f.extend_from_slice(tslice),
                                _ => {}
                            }
                        }
                        if !name.is_empty() && !raw_f.is_empty() {
                            let vals: Vec<f32> = raw_f
                                .chunks_exact(4)
                                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                                .collect();
                            tensors.insert(name, (dims, vals));
                        }
                    }
                }
            }
        }
        let mut get = |k: &str| -> Result<Vec<f32>> {
            tensors.remove(k).map(|(_, v)| v).with_context(|| format!("missing head tensor {k}"))
        };
        let scale = get("hd.scale")?[0];
        let f0_w = get("hd.field.0.weight")?;
        let f0_b = get("hd.field.0.bias")?;
        let f2_w = get("hd.field.2.weight")?;
        let f2_b = get("hd.field.2.bias")?;
        let m0_raw = get("onnx::MatMul_67")?; // [2304, 512] -> transpose to [512, 2304]
        let mut m0_w = vec![0.0f32; 512 * (3 * DIM)];
        for r in 0..(3 * DIM) {
            for c in 0..512 {
                m0_w[c * (3 * DIM) + r] = m0_raw[r * 512 + c];
            }
        }
        let m0_b = get("hd.mlp.0.bias")?;
        let m2_w = get("onnx::MatMul_68")?;
        let m2_b = get("hd.mlp.2.bias")?[0];
        Ok(Self { scale, f0_w, f0_b, f2_w, f2_b, m0_w, m0_b, m2_w, m2_b })
    }

    fn compute_field(&self, read: &[f32], question: &[f32], out_r: &mut [f32]) {
        let mut x = [0.0f32; 3 * DIM];
        for j in 0..DIM {
            let r = read[j];
            let q = question[j];
            x[j] = r;
            x[DIM + j] = q;
            x[2 * DIM + j] = r * q;
        }
        let mut h = [0.0f32; 512];
        gemm_serial(1, 512, 3 * DIM, &x, 3 * DIM, &self.f0_w, 3 * DIM, &mut h, 512, false);
        for j in 0..512 {
            h[j] = gelu_erf_scalar(h[j] + self.f0_b[j]);
        }
        let mut delta = [0.0f32; DIM];
        gemm_serial(1, DIM, 512, &h, 512, &self.f2_w, 512, &mut delta, DIM, false);
        let mut ss = 0.0f32;
        for j in 0..DIM {
            let v = read[j] + delta[j] + self.f2_b[j];
            out_r[j] = v;
            ss += v * v;
        }
        let inv = 1.0 / ss.sqrt().max(1e-12);
        for v in out_r.iter_mut() {
            *v *= inv;
        }
    }

    /// Evaluate batched scoring:
    /// - `read`: `[b, 768]`, `question`: `[b, 768]`, `answers`: `[b, k, 768]`, `mask`: `[b, k]`.
    /// Returns `[b, k]` softmax probabilities.
    pub fn score(&self, read: &[f32], question: &[f32], answers: &[f32], mask: &[bool], b: usize, k: usize) -> Vec<f32> {
        assert_eq!(read.len(), b * DIM);
        assert_eq!(question.len(), b * DIM);
        assert_eq!(answers.len(), b * k * DIM);
        assert_eq!(mask.len(), b * k);

        // Deduplicate identical (read, question) pairs across batch (e.g. stateful.py Noul B=12)
        let same_rq = b > 1
            && (1..b).all(|i| {
                read[i * DIM..(i + 1) * DIM] == read[0..DIM]
                    && question[i * DIM..(i + 1) * DIM] == question[0..DIM]
            });

        let mut r_all = vec![0.0f32; b * DIM];
        if same_rq {
            let mut r0 = [0.0f32; DIM];
            self.compute_field(&read[0..DIM], &question[0..DIM], &mut r0);
            for i in 0..b {
                r_all[i * DIM..(i + 1) * DIM].copy_from_slice(&r0);
            }
        } else {
            for i in 0..b {
                self.compute_field(
                    &read[i * DIM..(i + 1) * DIM],
                    &question[i * DIM..(i + 1) * DIM],
                    &mut r_all[i * DIM..(i + 1) * DIM],
                );
            }
        }

        let bk = b * k;
        let mut xa = vec![0.0f32; bk * 3 * DIM];
        let mut dots = vec![0.0f32; bk];
        for bi in 0..b {
            let r = &r_all[bi * DIM..(bi + 1) * DIM];
            for ki in 0..k {
                let row_idx = bi * k + ki;
                let ans = &answers[row_idx * DIM..(row_idx + 1) * DIM];
                let dst = &mut xa[row_idx * 3 * DIM..(row_idx + 1) * 3 * DIM];
                let mut d = 0.0f32;
                for j in 0..DIM {
                    let rv = r[j];
                    let av = ans[j];
                    let p = rv * av;
                    d += p;
                    dst[j] = rv;
                    dst[DIM + j] = av;
                    dst[2 * DIM + j] = p;
                }
                dots[row_idx] = d * self.scale;
            }
        }

        let mut ha = vec![0.0f32; bk * 512];
        gemm_serial(bk, 512, 3 * DIM, &xa, 3 * DIM, &self.m0_w, 3 * DIM, &mut ha, 512, false);
        let mut probs = vec![0.0f32; bk];
        for row_idx in 0..bk {
            let hr = &ha[row_idx * 512..(row_idx + 1) * 512];
            let mut ml = self.m2_b;
            for j in 0..512 {
                ml += gelu_erf_scalar(hr[j] + self.m0_b[j]) * self.m2_w[j];
            }
            probs[row_idx] = if mask[row_idx] { dots[row_idx] + ml } else { -1e9 };
        }
        for bi in 0..b {
            softmax(&mut probs[bi * k..(bi + 1) * k]);
        }
        probs
    }
}

/// Linear token-classification head (e.g., `768 -> 27` BIO PII/secret tagger from `head.safetensors`).
pub struct TokenHead {
    pub num_tags: usize,
    pub in_dim: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl TokenHead {
    /// Load `weight` (`[num_tags, in_dim]`) and `bias` (`[num_tags]`) from a safetensors file.
    pub fn load(path: &Path) -> Result<Self> {
        let st = crate::tensors::SafetensorsFile::open(path)?;
        let w_shape = st.shape_of("weight").context("head.safetensors missing 'weight'")?;
        anyhow::ensure!(w_shape.len() == 2, "weight must be 2D, got {w_shape:?}");
        let (num_tags, in_dim) = (w_shape[0], w_shape[1]);
        anyhow::ensure!(in_dim > 0, "weight in_dim must be > 0");
        let weight = st.weights_f32("weight", &[num_tags, in_dim])?;
        let bias = st.weights_f32("bias", &[num_tags])?;
        Ok(Self { num_tags, in_dim, weight, bias })
    }

    /// Compute `[t, num_tags]` logits from `[t, in_dim]` per-token hidden states.
    pub fn logits(&self, token_hidden: &[f32]) -> Vec<f32> {
        assert!(self.in_dim > 0, "TokenHead in_dim must be > 0");
        assert_eq!(
            self.bias.len(),
            self.num_tags,
            "TokenHead bias length {} must match num_tags {}",
            self.bias.len(),
            self.num_tags
        );
        assert!(
            token_hidden.len().is_multiple_of(self.in_dim),
            "token_hidden length must be a multiple of {}",
            self.in_dim
        );
        let t = token_hidden.len() / self.in_dim;
        let mut out = vec![0.0f32; t * self.num_tags];
        if t == 0 || self.num_tags == 0 {
            return out;
        }
        gemm_serial(
            t,
            self.num_tags,
            self.in_dim,
            token_hidden,
            self.in_dim,
            &self.weight,
            self.in_dim,
            &mut out,
            self.num_tags,
            false,
        );
        for dst in out.chunks_exact_mut(self.num_tags) {
            for (o, &b) in dst.iter_mut().zip(self.bias.iter()) {
                *o += b;
            }
        }
        out
    }

    /// Compute `[t]` argmax tag indices directly from `[t, in_dim]` per-token hidden states.
    pub fn argmax(&self, token_hidden: &[f32]) -> Vec<u32> {
        assert!(self.in_dim > 0, "TokenHead in_dim must be > 0");
        assert_eq!(
            self.bias.len(),
            self.num_tags,
            "TokenHead bias length {} must match num_tags {}",
            self.bias.len(),
            self.num_tags
        );
        assert!(
            token_hidden.len().is_multiple_of(self.in_dim),
            "token_hidden length must be a multiple of {}",
            self.in_dim
        );
        let t = token_hidden.len() / self.in_dim;
        if t == 0 {
            return Vec::new();
        }
        if self.num_tags == 0 {
            return vec![0; t];
        }
        const BLOCK_T: usize = 32;
        let block_rows = t.min(BLOCK_T);
        let mut scratch = vec![0.0f32; block_rows * self.num_tags];
        let mut tags = Vec::with_capacity(t);

        for chunk in token_hidden.chunks(BLOCK_T * self.in_dim) {
            let rows = chunk.len() / self.in_dim;
            let buf = &mut scratch[..rows * self.num_tags];
            gemm_serial(
                rows,
                self.num_tags,
                self.in_dim,
                chunk,
                self.in_dim,
                &self.weight,
                self.in_dim,
                buf,
                self.num_tags,
                false,
            );
            for row_logits in buf.chunks_exact(self.num_tags) {
                let mut best_c = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                for (c, (&v, &b)) in row_logits.iter().zip(self.bias.iter()).enumerate() {
                    let acc = v + b;
                    if acc > best_v {
                        best_v = acc;
                        best_c = c;
                    }
                }
                tags.push(best_c as u32);
            }
        }
        tags
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    fn make_synthetic_head(num_tags: usize, in_dim: usize) -> TokenHead {
        let mut s: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_f32 = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((s >> 40) as f32) / ((1u64 << 24) as f32)) - 0.5
        };
        let weight = (0..num_tags * in_dim).map(|_| next_f32()).collect();
        let bias = (0..num_tags).map(|_| next_f32() * 0.1).collect();
        TokenHead { num_tags, in_dim, weight, bias }
    }

    fn make_synthetic_hidden(t_len: usize, in_dim: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(t_len * in_dim);
        for t in 0..t_len {
            for k in 0..in_dim {
                let m = ((t * 31 + k * 17) % 997) as f32;
                out.push((m - 498.0) * 0.001);
            }
        }
        out
    }

    fn logits_scalar_ref(head: &TokenHead, token_hidden: &[f32]) -> Vec<f32> {
        let t = token_hidden.len() / head.in_dim;
        if head.num_tags == 0 {
            return Vec::new();
        }
        let mut out = vec![0.0f32; t * head.num_tags];
        for (row, dst) in token_hidden.chunks_exact(head.in_dim).zip(out.chunks_exact_mut(head.num_tags)) {
            for (c, o) in dst.iter_mut().enumerate() {
                let w = &head.weight[c * head.in_dim..(c + 1) * head.in_dim];
                let mut acc = head.bias[c];
                for (&x, &wc) in row.iter().zip(w.iter()) {
                    acc += x * wc;
                }
                *o = acc;
            }
        }
        out
    }

    fn argmax_scalar_ref(head: &TokenHead, token_hidden: &[f32]) -> Vec<u32> {
        let t = token_hidden.len() / head.in_dim;
        if head.num_tags == 0 {
            return vec![0; t];
        }
        let logits = logits_scalar_ref(head, token_hidden);
        logits
            .chunks_exact(head.num_tags)
            .map(|row| {
                let mut best_c = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                for (c, &v) in row.iter().enumerate() {
                    if v > best_v {
                        best_v = v;
                        best_c = c;
                    }
                }
                best_c as u32
            })
            .collect()
    }

    #[test]
    fn token_head_vectorized_matches_scalar_reference() {
        for &(t_len, in_dim, num_tags) in &[
            (0, 13, 5),
            (3, 13, 0),
            (1, 13, 5),
            (7, 31, 9),
            (15, 65, 11),
            (37, 128, 27),
            (512, 768, 27),
        ] {
            let head = make_synthetic_head(num_tags, in_dim);
            let hidden = make_synthetic_hidden(t_len, in_dim);

            let ref_logits = logits_scalar_ref(&head, &hidden);
            let got_logits = head.logits(&hidden);
            assert_eq!(ref_logits.len(), got_logits.len());
            let max_diff = ref_logits
                .iter()
                .zip(got_logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "shape ({t_len}, {in_dim}, {num_tags}): max_abs_diff={max_diff} >= 1e-5"
            );

            let ref_tags = argmax_scalar_ref(&head, &hidden);
            let got_tags = head.argmax(&hidden);
            assert_eq!(ref_tags, got_tags, "argmax mismatch for shape ({t_len}, {in_dim}, {num_tags})");
        }
    }

    #[test]
    #[ignore]
    fn bench_token_head_512x768x27() {
        let head = make_synthetic_head(27, 768);
        let hidden = make_synthetic_hidden(512, 768);

        // Warmup
        for _ in 0..50 {
            black_box(head.logits(black_box(&hidden)));
            black_box(head.argmax(black_box(&hidden)));
        }

        let iters = 1000u32;
        let t0 = Instant::now();
        for _ in 0..iters {
            black_box(head.logits(black_box(&hidden)));
        }
        let logits_us = t0.elapsed().as_secs_f64() * 1e6 / f64::from(iters);

        let t1 = Instant::now();
        for _ in 0..iters {
            black_box(head.argmax(black_box(&hidden)));
        }
        let argmax_us = t1.elapsed().as_secs_f64() * 1e6 / f64::from(iters);

        println!(
            "TokenHead (T=512, in_dim=768, num_tags=27, isa={:?}): logits={logits_us:.2} us, argmax={argmax_us:.2} us",
            crate::simd::isa()
        );
    }
}
