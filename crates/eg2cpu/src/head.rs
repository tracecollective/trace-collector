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
        let weight = st.weights_f32("weight", &[num_tags, in_dim])?;
        let bias = st.weights_f32("bias", &[num_tags])?;
        Ok(Self { num_tags, in_dim, weight, bias })
    }

    /// Compute `[t, num_tags]` logits from `[t, in_dim]` per-token hidden states.
    pub fn logits(&self, token_hidden: &[f32]) -> Vec<f32> {
        assert!(token_hidden.len().is_multiple_of(self.in_dim), "token_hidden length must be a multiple of {}", self.in_dim);
        let t = token_hidden.len() / self.in_dim;
        let mut out = vec![0.0f32; t * self.num_tags];
        for (row, dst) in token_hidden.chunks_exact(self.in_dim).zip(out.chunks_exact_mut(self.num_tags)) {
            for (c, o) in dst.iter_mut().enumerate() {
                let w = &self.weight[c * self.in_dim..(c + 1) * self.in_dim];
                let mut acc = self.bias[c];
                for (&x, &wc) in row.iter().zip(w.iter()) {
                    acc += x * wc;
                }
                *o = acc;
            }
        }
        out
    }

    /// Compute `[t]` argmax tag indices directly from `[t, in_dim]` per-token hidden states.
    pub fn argmax(&self, token_hidden: &[f32]) -> Vec<u32> {
        assert!(token_hidden.len().is_multiple_of(self.in_dim), "token_hidden length must be a multiple of {}", self.in_dim);
        let t = token_hidden.len() / self.in_dim;
        let mut tags = Vec::with_capacity(t);
        for row in token_hidden.chunks_exact(self.in_dim) {
            let mut best_c = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for c in 0..self.num_tags {
                let w = &self.weight[c * self.in_dim..(c + 1) * self.in_dim];
                let mut acc = self.bias[c];
                for (&x, &wc) in row.iter().zip(w.iter()) {
                    acc += x * wc;
                }
                if acc > best_v {
                    best_v = acc;
                    best_c = c;
                }
            }
            tags.push(best_c as u32);
        }
        tags
    }
}
