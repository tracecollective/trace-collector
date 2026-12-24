//! Quantized packed weight formats (`EG2_WEIGHTS=int8|int8_pc|q4`) and exact-i32 SIMD GEMM kernels.
//!
//! - `Int8Packed` (`int8_pc`): per-output-channel symmetric int8 (`[-127, 127]`), panel layout `[panel][k/4][col][4]`.
//! - `Int8G64Packed` (`int8` / `int8_g64`): group-64 symmetric int8 with compact bf16 scales + i16 sums,
//!   eliminating post-GELU activation outlier clipping across K=2048 (`cos > 0.9992` on 24L & L8 centered).
//! - `Q4G32Packed` (`q4`): group-32 symmetric 4-bit nibble-packed weights (`[-7, +7]` biased +8), unpacked in
//!   3 SIMD ops straight into AVX512-VNNI `vpdpbusd` or ARM64 NEON `SDOT`.
#![allow(unsafe_op_in_unsafe_fn)]
#![allow(clippy::needless_range_loop)]

use crate::simd::{Isa, MAX_PANEL, SendPtr, Split, bf16_to_f32, isa};
use rayon::prelude::*;
use std::cell::RefCell;
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightMode {
    Bf16,
    Int8,
    Int8G64,
    Q4,
}

pub fn weight_mode() -> WeightMode {
    static MODE: OnceLock<WeightMode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("EG2_WEIGHTS").as_deref() {
        Ok("bf16") | Ok("f16") => WeightMode::Bf16,
        Ok("int8_pc") => WeightMode::Int8,
        Ok("q4") | Ok("int4") | Ok("i4") => WeightMode::Q4,
        // Default to INT8-G64 (also selected explicitly by "int8" | "i8" | "int8_g64").
        _ => WeightMode::Int8G64,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Int8Backend {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512Vnni,
    #[cfg(target_arch = "aarch64")]
    NeonSdot,
}

pub(crate) fn int8_backend() -> Int8Backend {
    static BACKEND: OnceLock<Int8Backend> = OnceLock::new();
    *BACKEND.get_or_init(|| {
        let cur_isa = isa();
        #[cfg(target_arch = "x86_64")]
        {
            if cur_isa == Isa::Avx512
                && is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vnni")
            {
                return Int8Backend::Avx512Vnni;
            }
            if matches!(cur_isa, Isa::Avx512 | Isa::Avx2)
                && is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("fma")
            {
                return Int8Backend::Avx2;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if cur_isa == Isa::Neon && std::arch::is_aarch64_feature_detected!("dotprod") {
                return Int8Backend::NeonSdot;
            }
        }
        let _ = cur_isa;
        Int8Backend::Scalar
    })
}

impl Int8Backend {
    pub(crate) fn nrw(self) -> usize {
        match self {
            Int8Backend::Scalar => 4,
            #[cfg(target_arch = "x86_64")]
            Int8Backend::Avx2 => 16,
            #[cfg(target_arch = "x86_64")]
            Int8Backend::Avx512Vnni => 32,
            #[cfg(target_arch = "aarch64")]
            Int8Backend::NeonSdot => 16,
        }
    }

    pub(crate) fn needs_u8_shift(self) -> bool {
        #[cfg(target_arch = "x86_64")]
        if self == Int8Backend::Avx512Vnni {
            return true;
        }
        false
    }
}

#[inline(always)]
fn f32_to_bf16_bits(x: f32) -> u16 {
    let u = x.to_bits();
    ((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16
}

fn with_aq<R>(bytes_len: usize, scales_len: usize, f: impl FnOnce(&mut [u8], &mut [f32]) -> R) -> R {
    thread_local! {
        static AQ_BUF: RefCell<(Vec<u8>, Vec<f32>)> = const { RefCell::new((Vec::new(), Vec::new())) };
    }
    let (mut buf, mut sc) = AQ_BUF.take();
    buf.clear();
    buf.resize(bytes_len, 0);
    sc.clear();
    sc.resize(scales_len, 0.0);
    let r = f(&mut buf, &mut sc);
    AQ_BUF.set((buf, sc));
    r
}

// ---------------------------------------------------------------- Per-Channel INT8

pub(crate) struct Int8Packed {
    pub n: usize,
    pub k: usize,
    pub k4: usize,
    pub nrw: usize,
    pub backend: Int8Backend,
    pub data: Vec<i8>,
    pub scales: Vec<f32>,
    pub bias128: Vec<i32>,
}

impl Int8Packed {
    pub(crate) fn from_bf16_le_bytes(b: &[u8], n: usize, k: usize) -> Self {
        assert_eq!(b.len(), 2 * n * k);
        Self::pack_with_backend(n, k, int8_backend(), |c, kk| {
            let idx = (c * k + kk) * 2;
            bf16_to_f32(u16::from_le_bytes([b[idx], b[idx + 1]]))
        })
    }

    pub(crate) fn pack_with_backend(
        n: usize, k: usize, backend: Int8Backend, at: impl Fn(usize, usize) -> f32 + Sync,
    ) -> Self {
        let nrw = backend.nrw();
        assert!(nrw <= MAX_PANEL);
        let panels = n.div_ceil(nrw);
        let k4 = k.div_ceil(4);
        let plen = k4 * nrw * 4;
        let mut data = vec![0i8; panels * plen];
        let mut scales = vec![0.0f32; panels * nrw];
        let mut bias128 = vec![0i32; panels * nrw];

        data.par_chunks_mut(plen)
            .zip(scales.par_chunks_mut(nrw))
            .zip(bias128.par_chunks_mut(nrw))
            .enumerate()
            .for_each(|(p, ((dst, sc_out), b_out))| {
                let cols = nrw.min(n - p * nrw);
                for col in 0..cols {
                    let c = p * nrw + col;
                    let mut amax = 0.0f32;
                    for kk in 0..k {
                        let v = at(c, kk).abs();
                        if v > amax {
                            amax = v;
                        }
                    }
                    let (scale, inv) = if amax > 0.0 { (amax / 127.0, 127.0 / amax) } else { (1.0, 0.0) };
                    sc_out[col] = scale;
                    let mut sum: i32 = 0;
                    for kk in 0..k {
                        let q = (at(c, kk) * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
                        sum += q as i32;
                        dst[(kk / 4) * nrw * 4 + col * 4 + (kk % 4)] = q;
                    }
                    b_out[col] = sum * 128;
                }
            });

        Self { n, k, k4, nrw, backend, data, scales, bias128 }
    }
}

fn quantize_rows_scalar(
    m: usize, k: usize, kp: usize, a: &[f32], lda: usize, dst: &mut [u8], scales: &mut [f32], shift_u8: bool,
) {
    let pad_val = if shift_u8 { 128u8 } else { 0u8 };
    for r in 0..m {
        let src = &a[r * lda..r * lda + k];
        let out = &mut dst[r * kp..r * kp + kp];
        let mut amax = 0.0f32;
        for &v in src {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let (scale, inv) = if amax > 0.0 { (amax / 127.0, 127.0 / amax) } else { (1.0, 0.0) };
        scales[r] = scale;
        if shift_u8 {
            for j in 0..k {
                out[j] = ((src[j] * inv).round_ties_even().clamp(-127.0, 127.0) as i32 + 128) as u8;
            }
        } else {
            for j in 0..k {
                out[j] = ((src[j] * inv).round_ties_even().clamp(-127.0, 127.0) as i8) as u8;
            }
        }
        for j in k..kp {
            out[j] = pad_val;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn quantize_rows_avx512_u8(
    m: usize, k: usize, kp: usize, a: *const f32, lda: usize, dst: *mut u8, scales: *mut f32,
) {
    use std::arch::x86_64::*;
    let sign_mask = _mm512_set1_epi32(0x7fff_ffff);
    let vmin = _mm512_set1_ps(-127.0);
    let vmax = _mm512_set1_ps(127.0);
    let v128 = _mm512_set1_epi32(128);
    let full = k / 16 * 16;

    for r in 0..m {
        let src = a.add(r * lda);
        let out = dst.add(r * kp);
        let mut mv = _mm512_setzero_ps();
        let mut j = 0;
        while j < full {
            let x = _mm512_loadu_ps(src.add(j));
            let ax = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x), sign_mask));
            mv = _mm512_max_ps(mv, ax);
            j += 16;
        }
        let mut amax = _mm512_reduce_max_ps(mv);
        for jj in full..k {
            let av = (*src.add(jj)).abs();
            if av > amax {
                amax = av;
            }
        }
        let (scale, inv) = if amax > 0.0 { (amax / 127.0, 127.0 / amax) } else { (1.0, 0.0) };
        *scales.add(r) = scale;
        let vinv = _mm512_set1_ps(inv);
        j = 0;
        while j < full {
            let x = _mm512_mul_ps(_mm512_loadu_ps(src.add(j)), vinv);
            let xr = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(x);
            let xc = _mm512_min_ps(_mm512_max_ps(xr, vmin), vmax);
            let qi = _mm512_add_epi32(_mm512_cvtps_epi32(xc), v128);
            _mm_storeu_si128(out.add(j) as *mut __m128i, _mm512_cvtusepi32_epi8(qi));
            j += 16;
        }
        for jj in full..k {
            *out.add(jj) = ((*src.add(jj) * inv).round_ties_even().clamp(-127.0, 127.0) as i32 + 128) as u8;
        }
        for jj in k..kp {
            *out.add(jj) = 128u8;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512_vnni {
    use super::MAX_PANEL;
    use std::arch::x86_64::*;

    pub(super) const NRW: usize = 32;

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn tile<const MR: usize>(
        k4: usize, a: *const u8, kp: usize, a_scales: *const f32, panel: *const i8,
        w_scales: *const f32, bias128: *const i32, c: *mut f32, ldc: usize, ncols: usize,
    ) {
        let mut acc = [[_mm512_setzero_si512(); 2]; MR];
        for q in 0..k4 {
            let bp = panel.add(q * NRW * 4);
            let b0 = _mm512_loadu_si512(bp as *const __m512i);
            let b1 = _mm512_loadu_si512(bp.add(64) as *const __m512i);
            for i in 0..MR {
                let av = _mm512_set1_epi32(*(a.add(i * kp + q * 4) as *const i32));
                acc[i][0] = _mm512_dpbusd_epi32(acc[i][0], av, b0);
                acc[i][1] = _mm512_dpbusd_epi32(acc[i][1], av, b1);
            }
        }
        let bias0 = _mm512_loadu_si512(bias128 as *const __m512i);
        let bias1 = _mm512_loadu_si512(bias128.add(16) as *const __m512i);
        let ws0 = _mm512_loadu_ps(w_scales);
        let ws1 = _mm512_loadu_ps(w_scales.add(16));
        if ncols == NRW {
            for i in 0..MR {
                let sa = _mm512_set1_ps(*a_scales.add(i));
                let v0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(acc[i][0], bias0)), _mm512_mul_ps(sa, ws0));
                let v1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(acc[i][1], bias1)), _mm512_mul_ps(sa, ws1));
                _mm512_storeu_ps(c.add(i * ldc), v0);
                _mm512_storeu_ps(c.add(i * ldc + 16), v1);
            }
        } else {
            let mut tmp = [0.0f32; MAX_PANEL];
            for i in 0..MR {
                let sa = _mm512_set1_ps(*a_scales.add(i));
                let v0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(acc[i][0], bias0)), _mm512_mul_ps(sa, ws0));
                let v1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(acc[i][1], bias1)), _mm512_mul_ps(sa, ws1));
                _mm512_storeu_ps(tmp.as_mut_ptr(), v0);
                _mm512_storeu_ps(tmp.as_mut_ptr().add(16), v1);
                std::ptr::copy_nonoverlapping(tmp.as_ptr(), c.add(i * ldc), ncols);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn gemm_block(
        m: usize, k4: usize, a: *const u8, kp: usize, a_scales: *const f32,
        w: *const i8, w_scales: *const f32, bias128: *const i32,
        np: usize, ncols: usize, c: *mut f32, ldc: usize,
    ) {
        let pstride = k4 * NRW * 4;
        for pi in 0..np {
            let panel = w.add(pi * pstride);
            let ws = w_scales.add(pi * NRW);
            let bs = bias128.add(pi * NRW);
            let nc = (ncols - pi * NRW).min(NRW);
            let cc = c.add(pi * NRW);
            let mut i = 0;
            while i + 12 <= m {
                tile::<12>(k4, a.add(i * kp), kp, a_scales.add(i), panel, ws, bs, cc.add(i * ldc), ldc, nc);
                i += 12;
            }
            while i + 8 <= m {
                tile::<8>(k4, a.add(i * kp), kp, a_scales.add(i), panel, ws, bs, cc.add(i * ldc), ldc, nc);
                i += 8;
            }
            while i + 4 <= m {
                tile::<4>(k4, a.add(i * kp), kp, a_scales.add(i), panel, ws, bs, cc.add(i * ldc), ldc, nc);
                i += 4;
            }
            while i + 2 <= m {
                tile::<2>(k4, a.add(i * kp), kp, a_scales.add(i), panel, ws, bs, cc.add(i * ldc), ldc, nc);
                i += 2;
            }
            while i < m {
                tile::<1>(k4, a.add(i * kp), kp, a_scales.add(i), panel, ws, bs, cc.add(i * ldc), ldc, nc);
                i += 1;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2_i8 {
    use super::MAX_PANEL;
    use std::arch::x86_64::*;

    pub(super) const NRW: usize = 16;

    #[inline(always)]
    unsafe fn dp4_exact(acc: __m256i, a16: __m256i, b_bytes: __m256i) -> __m256i {
        let b_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(b_bytes));
        let b_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(b_bytes));
        let p_lo = _mm256_madd_epi16(a16, b_lo);
        let p_hi = _mm256_madd_epi16(a16, b_hi);
        let h = _mm256_hadd_epi32(p_lo, p_hi);
        let ord = _mm256_permute4x64_epi64::<0b11_01_10_00>(h);
        _mm256_add_epi32(acc, ord)
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn tile<const MR: usize>(
        k4: usize, a: *const i8, kp: usize, a_scales: *const f32, panel: *const i8,
        w_scales: *const f32, c: *mut f32, ldc: usize, ncols: usize,
    ) {
        let mut acc = [[_mm256_setzero_si256(); 2]; MR];
        for q in 0..k4 {
            let bp = panel.add(q * NRW * 4);
            let b0 = _mm256_loadu_si256(bp as *const __m256i);
            let b1 = _mm256_loadu_si256(bp.add(32) as *const __m256i);
            for i in 0..MR {
                let a4 = _mm_set1_epi32(*(a.add(i * kp + q * 4) as *const i32));
                let a16 = _mm256_cvtepi8_epi16(a4);
                acc[i][0] = dp4_exact(acc[i][0], a16, b0);
                acc[i][1] = dp4_exact(acc[i][1], a16, b1);
            }
        }
        let ws0 = _mm256_loadu_ps(w_scales);
        let ws1 = _mm256_loadu_ps(w_scales.add(8));
        if ncols == NRW {
            for i in 0..MR {
                let sa = _mm256_set1_ps(*a_scales.add(i));
                _mm256_storeu_ps(c.add(i * ldc), _mm256_mul_ps(_mm256_cvtepi32_ps(acc[i][0]), _mm256_mul_ps(sa, ws0)));
                _mm256_storeu_ps(c.add(i * ldc + 8), _mm256_mul_ps(_mm256_cvtepi32_ps(acc[i][1]), _mm256_mul_ps(sa, ws1)));
            }
        } else {
            let mut tmp = [0.0f32; MAX_PANEL];
            for i in 0..MR {
                let sa = _mm256_set1_ps(*a_scales.add(i));
                _mm256_storeu_ps(tmp.as_mut_ptr(), _mm256_mul_ps(_mm256_cvtepi32_ps(acc[i][0]), _mm256_mul_ps(sa, ws0)));
                _mm256_storeu_ps(tmp.as_mut_ptr().add(8), _mm256_mul_ps(_mm256_cvtepi32_ps(acc[i][1]), _mm256_mul_ps(sa, ws1)));
                std::ptr::copy_nonoverlapping(tmp.as_ptr(), c.add(i * ldc), ncols);
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn gemm_block(
        m: usize, k4: usize, a: *const i8, kp: usize, a_scales: *const f32,
        w: *const i8, w_scales: *const f32, np: usize, ncols: usize, c: *mut f32, ldc: usize,
    ) {
        let pstride = k4 * NRW * 4;
        for pi in 0..np {
            let panel = w.add(pi * pstride);
            let ws = w_scales.add(pi * NRW);
            let nc = (ncols - pi * NRW).min(NRW);
            let cc = c.add(pi * NRW);
            let mut i = 0;
            while i + 4 <= m {
                tile::<4>(k4, a.add(i * kp), kp, a_scales.add(i), panel, ws, cc.add(i * ldc), ldc, nc);
                i += 4;
            }
            while i < m {
                tile::<1>(k4, a.add(i * kp), kp, a_scales.add(i), panel, ws, cc.add(i * ldc), ldc, nc);
                i += 1;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn sdot_s32(mut acc: std::arch::aarch64::int32x4_t, a: std::arch::aarch64::int8x16_t, b: std::arch::aarch64::int8x16_t) -> std::arch::aarch64::int32x4_t {
    std::arch::asm!(
        "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
        acc = inout(vreg) acc,
        a = in(vreg) a,
        b = in(vreg) b,
        options(pure, nomem, nostack, preserves_flags),
    );
    acc
}

#[cfg(target_arch = "aarch64")]
mod neon_sdot {
    use super::{MAX_PANEL, sdot_s32};
    use std::arch::aarch64::*;

    pub(super) const NRW: usize = 16;

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn tile<const MR: usize>(
        k4: usize, a: *const i8, kp: usize, a_scales: *const f32, panel: *const i8,
        w_scales: *const f32, c: *mut f32, ldc: usize, ncols: usize,
    ) {
        let mut acc = [[vdupq_n_s32(0); 4]; MR];
        for q in 0..k4 {
            let bp = panel.add(q * NRW * 4);
            let b0 = vld1q_s8(bp);
            let b1 = vld1q_s8(bp.add(16));
            let b2 = vld1q_s8(bp.add(32));
            let b3 = vld1q_s8(bp.add(48));
            for i in 0..MR {
                let av = vreinterpretq_s8_s32(vdupq_n_s32(*(a.add(i * kp + q * 4) as *const i32)));
                acc[i][0] = sdot_s32(acc[i][0], av, b0);
                acc[i][1] = sdot_s32(acc[i][1], av, b1);
                acc[i][2] = sdot_s32(acc[i][2], av, b2);
                acc[i][3] = sdot_s32(acc[i][3], av, b3);
            }
        }
        let ws0 = vld1q_f32(w_scales);
        let ws1 = vld1q_f32(w_scales.add(4));
        let ws2 = vld1q_f32(w_scales.add(8));
        let ws3 = vld1q_f32(w_scales.add(12));
        if ncols == NRW {
            for i in 0..MR {
                let sa = vdupq_n_f32(*a_scales.add(i));
                vst1q_f32(c.add(i * ldc), vmulq_f32(vcvtq_f32_s32(acc[i][0]), vmulq_f32(sa, ws0)));
                vst1q_f32(c.add(i * ldc + 4), vmulq_f32(vcvtq_f32_s32(acc[i][1]), vmulq_f32(sa, ws1)));
                vst1q_f32(c.add(i * ldc + 8), vmulq_f32(vcvtq_f32_s32(acc[i][2]), vmulq_f32(sa, ws2)));
                vst1q_f32(c.add(i * ldc + 12), vmulq_f32(vcvtq_f32_s32(acc[i][3]), vmulq_f32(sa, ws3)));
            }
        } else {
            let mut tmp = [0.0f32; MAX_PANEL];
            for i in 0..MR {
                let sa = vdupq_n_f32(*a_scales.add(i));
                vst1q_f32(tmp.as_mut_ptr(), vmulq_f32(vcvtq_f32_s32(acc[i][0]), vmulq_f32(sa, ws0)));
                vst1q_f32(tmp.as_mut_ptr().add(4), vmulq_f32(vcvtq_f32_s32(acc[i][1]), vmulq_f32(sa, ws1)));
                vst1q_f32(tmp.as_mut_ptr().add(8), vmulq_f32(vcvtq_f32_s32(acc[i][2]), vmulq_f32(sa, ws2)));
                vst1q_f32(tmp.as_mut_ptr().add(12), vmulq_f32(vcvtq_f32_s32(acc[i][3]), vmulq_f32(sa, ws3)));
                std::ptr::copy_nonoverlapping(tmp.as_ptr(), c.add(i * ldc), ncols);
            }
        }
    }

    #[target_feature(enable = "neon,dotprod")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn gemm_block(
        m: usize, k4: usize, a: *const i8, kp: usize, a_scales: *const f32,
        w: *const i8, w_scales: *const f32, np: usize, ncols: usize, c: *mut f32, ldc: usize,
    ) {
        let pstride = k4 * NRW * 4;
        for pi in 0..np {
            let panel = w.add(pi * pstride);
            let ws = w_scales.add(pi * NRW);
            let nc = (ncols - pi * NRW).min(NRW);
            let cc = c.add(pi * NRW);
            let mut i = 0;
            while i + 4 <= m {
                tile::<4>(k4, a.add(i * kp), kp, a_scales.add(i), panel, ws, cc.add(i * ldc), ldc, nc);
                i += 4;
            }
            while i + 2 <= m {
                tile::<2>(k4, a.add(i * kp), kp, a_scales.add(i), panel, ws, cc.add(i * ldc), ldc, nc);
                i += 2;
            }
            while i < m {
                tile::<1>(k4, a.add(i * kp), kp, a_scales.add(i), panel, ws, cc.add(i * ldc), ldc, nc);
                i += 1;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn gemm_block_scalar(
    m: usize, k4: usize, nrw: usize, a: *const i8, kp: usize, a_scales: *const f32,
    w: *const i8, w_scales: *const f32, np: usize, ncols: usize, c: *mut f32, ldc: usize,
) {
    let pstride = k4 * nrw * 4;
    for pi in 0..np {
        let panel = w.add(pi * pstride);
        let ws = w_scales.add(pi * nrw);
        let nc = (ncols - pi * nrw).min(nrw);
        let cc = c.add(pi * nrw);
        for i in 0..m {
            let sa = *a_scales.add(i);
            let arow = a.add(i * kp);
            for col in 0..nc {
                let mut acc: i32 = 0;
                for q in 0..k4 {
                    let wp = panel.add(q * nrw * 4 + col * 4);
                    let ap = arow.add(q * 4);
                    acc += (*ap as i32) * (*wp as i32)
                        + (*ap.add(1) as i32) * (*wp.add(1) as i32)
                        + (*ap.add(2) as i32) * (*wp.add(2) as i32)
                        + (*ap.add(3) as i32) * (*wp.add(3) as i32);
                }
                *cc.add(i * ldc + col) = (acc as f32) * (sa * *ws.add(col));
            }
        }
    }
}

pub(crate) fn gemm_int8(m: usize, a: &[f32], lda: usize, w: &Int8Packed, c: &mut [f32], ldc: usize) {
    let (n, k, k4, nrw) = (w.n, w.k, w.k4, w.nrw);
    let kp = k4 * 4;
    let shift_u8 = w.backend.needs_u8_shift();
    let split = Split::balanced_int8(m, n, k, nrw, 64);

    with_aq(m * kp, m, |aq, a_scales| {
        #[cfg(target_arch = "x86_64")]
        if shift_u8 && is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
            unsafe { quantize_rows_avx512_u8(m, k, kp, a.as_ptr(), lda, aq.as_mut_ptr(), a_scales.as_mut_ptr()) };
        } else {
            quantize_rows_scalar(m, k, kp, a, lda, aq, a_scales, shift_u8);
        }
        #[cfg(not(target_arch = "x86_64"))]
        quantize_rows_scalar(m, k, kp, a, lda, aq, a_scales, shift_u8);

        let ap = SendPtr(aq.as_ptr() as *mut u8);
        let asp = SendPtr(a_scales.as_ptr() as *mut f32);
        let wp = SendPtr(w.data.as_ptr() as *mut i8);
        let wsp = SendPtr(w.scales.as_ptr() as *mut f32);
        let bsp = SendPtr(w.bias128.as_ptr() as *mut i32);
        let cp = SendPtr(c.as_mut_ptr());
        let backend = w.backend;
        let pstride = k4 * nrw * 4;

        split.run(|t| {
            let (ap, asp, wp, wsp, bsp, cp) = (ap, asp, wp, wsp, bsp, cp);
            unsafe {
                let ab = ap.0.add(t.i0 * kp);
                let asb = asp.0.add(t.i0);
                let wb = wp.0.add(t.p0 * pstride);
                let wsb = wsp.0.add(t.p0 * nrw);
                let bsb = bsp.0.add(t.p0 * nrw);
                let cb = cp.0.add(t.i0 * ldc + t.j0);
                match backend {
                    #[cfg(target_arch = "x86_64")]
                    Int8Backend::Avx512Vnni => {
                        avx512_vnni::gemm_block(t.rows, k4, ab, kp, asb, wb, wsb, bsb, t.np, t.ncols, cb, ldc);
                    }
                    #[cfg(target_arch = "x86_64")]
                    Int8Backend::Avx2 => {
                        avx2_i8::gemm_block(t.rows, k4, ab as *const i8, kp, asb, wb, wsb, t.np, t.ncols, cb, ldc);
                    }
                    #[cfg(target_arch = "aarch64")]
                    Int8Backend::NeonSdot => {
                        neon_sdot::gemm_block(t.rows, k4, ab as *const i8, kp, asb, wb, wsb, t.np, t.ncols, cb, ldc);
                    }
                    Int8Backend::Scalar => {
                        gemm_block_scalar(t.rows, k4, nrw, ab as *const i8, kp, asb, wb, wsb, t.np, t.ncols, cb, ldc);
                    }
                }
            }
        });
    });
}

// ---------------------------------------------------------------- Group-64 INT8 (compact bf16 scales + i16 sums)

pub(crate) const G64: usize = 64;
const G64_K4: usize = G64 / 4;

pub(crate) struct Int8G64Packed {
    pub n: usize,
    pub k: usize,
    pub ng: usize,
    pub nrw: usize,
    pub backend: Int8Backend,
    pub data: Vec<i8>,
    pub scales_bf16: Vec<u16>,
    pub sums: Vec<i16>,
}

impl Int8G64Packed {
    pub(crate) fn from_bf16_le_bytes(b: &[u8], n: usize, k: usize) -> Self {
        assert_eq!(b.len(), 2 * n * k);
        Self::pack_with_backend(n, k, int8_backend(), |c, kk| {
            let idx = (c * k + kk) * 2;
            bf16_to_f32(u16::from_le_bytes([b[idx], b[idx + 1]]))
        })
    }

    pub(crate) fn pack_with_backend(
        n: usize, k: usize, backend: Int8Backend, at: impl Fn(usize, usize) -> f32 + Sync,
    ) -> Self {
        let nrw = backend.nrw();
        assert!(nrw <= MAX_PANEL);
        let panels = n.div_ceil(nrw);
        let ng = k.div_ceil(G64);
        let plen = ng * G64 * nrw;
        let splen = ng * nrw;
        let mut data = vec![0i8; panels * plen];
        let mut scales_bf16 = vec![0u16; panels * splen];
        let mut sums = vec![0i16; panels * splen];

        data.par_chunks_mut(plen)
            .zip(scales_bf16.par_chunks_mut(splen))
            .zip(sums.par_chunks_mut(splen))
            .enumerate()
            .for_each(|(p, ((dst, sc_out), sum_out))| {
                let cols = nrw.min(n - p * nrw);
                for g in 0..ng {
                    let k0 = g * G64;
                    let k1 = (k0 + G64).min(k);
                    let g_dst = &mut dst[g * G64 * nrw..(g + 1) * G64 * nrw];
                    let g_sc = &mut sc_out[g * nrw..(g + 1) * nrw];
                    let g_sum = &mut sum_out[g * nrw..(g + 1) * nrw];
                    for col in 0..cols {
                        let c = p * nrw + col;
                        let mut amax = 0.0f32;
                        for kk in k0..k1 {
                            let v = at(c, kk).abs();
                            if v > amax {
                                amax = v;
                            }
                        }
                        let (scale, inv) = if amax > 0.0 { (amax / 127.0, 127.0 / amax) } else { (1.0, 0.0) };
                        g_sc[col] = f32_to_bf16_bits(scale);
                        let mut sum: i16 = 0;
                        for kk in k0..k1 {
                            let q = (at(c, kk) * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
                            sum += q as i16;
                            let off = kk - k0;
                            g_dst[(off / 4) * nrw * 4 + col * 4 + (off % 4)] = q;
                        }
                        g_sum[col] = sum;
                    }
                }
            });

        Self { n, k, ng, nrw, backend, data, scales_bf16, sums }
    }
}

fn quantize_rows_g64_scalar(
    m: usize, k: usize, ng: usize, a: &[f32], lda: usize, dst: &mut [u8], scales: &mut [f32], shift_u8: bool,
) {
    let kp = ng * G64;
    let pad_val = if shift_u8 { 128u8 } else { 0u8 };
    for r in 0..m {
        let src = &a[r * lda..r * lda + k];
        let out = &mut dst[r * kp..(r + 1) * kp];
        let sc = &mut scales[r * ng..(r + 1) * ng];
        for g in 0..ng {
            let k0 = g * G64;
            let k1 = (k0 + G64).min(k);
            let mut amax = 0.0f32;
            for kk in k0..k1 {
                let av = src[kk].abs();
                if av > amax {
                    amax = av;
                }
            }
            let (scale, inv) = if amax > 0.0 { (amax / 127.0, 127.0 / amax) } else { (1.0, 0.0) };
            sc[g] = scale;
            if shift_u8 {
                for kk in k0..k1 {
                    out[kk] = ((src[kk] * inv).round_ties_even().clamp(-127.0, 127.0) as i32 + 128) as u8;
                }
            } else {
                for kk in k0..k1 {
                    out[kk] = ((src[kk] * inv).round_ties_even().clamp(-127.0, 127.0) as i8) as u8;
                }
            }
            for kk in k1..k0 + G64 {
                out[kk] = pad_val;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn quantize_rows_g64_avx512_u8(
    m: usize, k: usize, ng: usize, a: *const f32, lda: usize, dst: *mut u8, scales: *mut f32,
) {
    use std::arch::x86_64::*;
    let kp = ng * G64;
    let sign_mask = _mm512_set1_epi32(0x7fff_ffff);
    let vmin = _mm512_set1_ps(-127.0);
    let vmax = _mm512_set1_ps(127.0);
    let v128 = _mm512_set1_epi32(128);
    let full_g = k / G64;

    for r in 0..m {
        let src = a.add(r * lda);
        let out = dst.add(r * kp);
        let sc = scales.add(r * ng);
        for g in 0..full_g {
            let s = src.add(g * G64);
            let o = out.add(g * G64);
            let x0 = _mm512_loadu_ps(s);
            let x1 = _mm512_loadu_ps(s.add(16));
            let x2 = _mm512_loadu_ps(s.add(32));
            let x3 = _mm512_loadu_ps(s.add(48));
            let m0 = _mm512_max_ps(
                _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x0), sign_mask)),
                _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x1), sign_mask)),
            );
            let m1 = _mm512_max_ps(
                _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x2), sign_mask)),
                _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x3), sign_mask)),
            );
            let amax = _mm512_reduce_max_ps(_mm512_max_ps(m0, m1));
            let (scale, inv) = if amax > 0.0 { (amax / 127.0, 127.0 / amax) } else { (1.0, 0.0) };
            *sc.add(g) = scale;
            let vinv = _mm512_set1_ps(inv);
            for (idx, x) in [(0, x0), (16, x1), (32, x2), (48, x3)] {
                let xr = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm512_mul_ps(x, vinv));
                let xc = _mm512_min_ps(_mm512_max_ps(xr, vmin), vmax);
                let qi = _mm512_add_epi32(_mm512_cvtps_epi32(xc), v128);
                _mm_storeu_si128(o.add(idx) as *mut __m128i, _mm512_cvtusepi32_epi8(qi));
            }
        }
        for g in full_g..ng {
            let k0 = g * G64;
            let k1 = (k0 + G64).min(k);
            let mut amax = 0.0f32;
            for kk in k0..k1 {
                let av = (*src.add(kk)).abs();
                if av > amax {
                    amax = av;
                }
            }
            let (scale, inv) = if amax > 0.0 { (amax / 127.0, 127.0 / amax) } else { (1.0, 0.0) };
            *sc.add(g) = scale;
            for kk in k0..k1 {
                *out.add(kk) = ((*src.add(kk) * inv).round_ties_even().clamp(-127.0, 127.0) as i32 + 128) as u8;
            }
            for kk in k1..k0 + G64 {
                *out.add(kk) = 128u8;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512_vnni_g64 {
    use super::{G64, G64_K4, MAX_PANEL};
    use std::arch::x86_64::*;

    const NRW: usize = 32;

    #[inline(always)]
    unsafe fn load_bf16_16(p: *const u16) -> __m512 {
        let h = _mm256_loadu_si256(p as *const __m256i);
        _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(h)))
    }

    #[inline(always)]
    unsafe fn load_bias128_16(p: *const i16) -> __m512i {
        let h = _mm256_loadu_si256(p as *const __m256i);
        _mm512_slli_epi32::<7>(_mm512_cvtepi16_epi32(h))
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn tile<const MR: usize>(
        ng: usize, a: *const u8, kp: usize, a_scales: *const f32,
        panel: *const i8, w_scales: *const u16, sums: *const i16,
        c: *mut f32, ldc: usize, ncols: usize,
    ) {
        let mut facc = [[_mm512_setzero_ps(); 2]; MR];
        for g in 0..ng {
            let mut iacc = [[_mm512_setzero_si512(); 2]; MR];
            let g_panel = panel.add(g * G64 * NRW);
            for q in 0..G64_K4 {
                let bp = g_panel.add(q * NRW * 4);
                let b0 = _mm512_loadu_si512(bp as *const __m512i);
                let b1 = _mm512_loadu_si512(bp.add(64) as *const __m512i);
                let a_off = g * G64 + q * 4;
                for i in 0..MR {
                    let av = _mm512_set1_epi32(*(a.add(i * kp + a_off) as *const i32));
                    iacc[i][0] = _mm512_dpbusd_epi32(iacc[i][0], av, b0);
                    iacc[i][1] = _mm512_dpbusd_epi32(iacc[i][1], av, b1);
                }
            }
            let bias0 = load_bias128_16(sums.add(g * NRW));
            let bias1 = load_bias128_16(sums.add(g * NRW + 16));
            let ws0 = load_bf16_16(w_scales.add(g * NRW));
            let ws1 = load_bf16_16(w_scales.add(g * NRW + 16));
            for i in 0..MR {
                let sa = _mm512_set1_ps(*a_scales.add(i * ng + g));
                let s0 = _mm512_mul_ps(sa, ws0);
                let s1 = _mm512_mul_ps(sa, ws1);
                let f0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(iacc[i][0], bias0));
                let f1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(iacc[i][1], bias1));
                facc[i][0] = _mm512_fmadd_ps(f0, s0, facc[i][0]);
                facc[i][1] = _mm512_fmadd_ps(f1, s1, facc[i][1]);
            }
        }
        if ncols == NRW {
            for i in 0..MR {
                _mm512_storeu_ps(c.add(i * ldc), facc[i][0]);
                _mm512_storeu_ps(c.add(i * ldc + 16), facc[i][1]);
            }
        } else {
            let mut tmp = [0.0f32; MAX_PANEL];
            for i in 0..MR {
                _mm512_storeu_ps(tmp.as_mut_ptr(), facc[i][0]);
                _mm512_storeu_ps(tmp.as_mut_ptr().add(16), facc[i][1]);
                std::ptr::copy_nonoverlapping(tmp.as_ptr(), c.add(i * ldc), ncols);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn gemm_block(
        m: usize, ng: usize, a: *const u8, kp: usize, a_scales: *const f32,
        w: *const i8, w_scales: *const u16, sums: *const i16,
        np: usize, ncols: usize, c: *mut f32, ldc: usize,
    ) {
        let pstride = ng * G64 * NRW;
        let sstride = ng * NRW;
        for pi in 0..np {
            let panel = w.add(pi * pstride);
            let ws = w_scales.add(pi * sstride);
            let bs = sums.add(pi * sstride);
            let nc = (ncols - pi * NRW).min(NRW);
            let cc = c.add(pi * NRW);
            let mut i = 0;
            while i + 8 <= m {
                tile::<8>(ng, a.add(i * kp), kp, a_scales.add(i * ng), panel, ws, bs, cc.add(i * ldc), ldc, nc);
                i += 8;
            }
            while i + 4 <= m {
                tile::<4>(ng, a.add(i * kp), kp, a_scales.add(i * ng), panel, ws, bs, cc.add(i * ldc), ldc, nc);
                i += 4;
            }
            while i + 2 <= m {
                tile::<2>(ng, a.add(i * kp), kp, a_scales.add(i * ng), panel, ws, bs, cc.add(i * ldc), ldc, nc);
                i += 2;
            }
            while i < m {
                tile::<1>(ng, a.add(i * kp), kp, a_scales.add(i * ng), panel, ws, bs, cc.add(i * ldc), ldc, nc);
                i += 1;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon_sdot_g64 {
    use super::{G64, G64_K4, MAX_PANEL, sdot_s32};
    use std::arch::aarch64::*;

    const NRW: usize = 16;

    #[inline(always)]
    unsafe fn load_bf16_4(p: *const u16) -> float32x4_t {
        vreinterpretq_f32_u32(vshll_n_u16::<16>(vld1_u16(p)))
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn tile<const MR: usize>(
        ng: usize, a: *const i8, kp: usize, a_scales: *const f32,
        panel: *const i8, w_scales: *const u16, c: *mut f32, ldc: usize, ncols: usize,
    ) {
        let mut facc = [[vdupq_n_f32(0.0); 4]; MR];
        for g in 0..ng {
            let mut iacc = [[vdupq_n_s32(0); 4]; MR];
            let g_panel = panel.add(g * G64 * NRW);
            for q in 0..G64_K4 {
                let bp = g_panel.add(q * NRW * 4);
                let b0 = vld1q_s8(bp);
                let b1 = vld1q_s8(bp.add(16));
                let b2 = vld1q_s8(bp.add(32));
                let b3 = vld1q_s8(bp.add(48));
                let a_off = g * G64 + q * 4;
                for i in 0..MR {
                    let av = vreinterpretq_s8_s32(vdupq_n_s32(*(a.add(i * kp + a_off) as *const i32)));
                    iacc[i][0] = sdot_s32(iacc[i][0], av, b0);
                    iacc[i][1] = sdot_s32(iacc[i][1], av, b1);
                    iacc[i][2] = sdot_s32(iacc[i][2], av, b2);
                    iacc[i][3] = sdot_s32(iacc[i][3], av, b3);
                }
            }
            let ws0 = load_bf16_4(w_scales.add(g * NRW));
            let ws1 = load_bf16_4(w_scales.add(g * NRW + 4));
            let ws2 = load_bf16_4(w_scales.add(g * NRW + 8));
            let ws3 = load_bf16_4(w_scales.add(g * NRW + 12));
            for i in 0..MR {
                let sa = vdupq_n_f32(*a_scales.add(i * ng + g));
                facc[i][0] = vfmaq_f32(facc[i][0], vcvtq_f32_s32(iacc[i][0]), vmulq_f32(sa, ws0));
                facc[i][1] = vfmaq_f32(facc[i][1], vcvtq_f32_s32(iacc[i][1]), vmulq_f32(sa, ws1));
                facc[i][2] = vfmaq_f32(facc[i][2], vcvtq_f32_s32(iacc[i][2]), vmulq_f32(sa, ws2));
                facc[i][3] = vfmaq_f32(facc[i][3], vcvtq_f32_s32(iacc[i][3]), vmulq_f32(sa, ws3));
            }
        }
        if ncols == NRW {
            for i in 0..MR {
                vst1q_f32(c.add(i * ldc), facc[i][0]);
                vst1q_f32(c.add(i * ldc + 4), facc[i][1]);
                vst1q_f32(c.add(i * ldc + 8), facc[i][2]);
                vst1q_f32(c.add(i * ldc + 12), facc[i][3]);
            }
        } else {
            let mut tmp = [0.0f32; MAX_PANEL];
            for i in 0..MR {
                vst1q_f32(tmp.as_mut_ptr(), facc[i][0]);
                vst1q_f32(tmp.as_mut_ptr().add(4), facc[i][1]);
                vst1q_f32(tmp.as_mut_ptr().add(8), facc[i][2]);
                vst1q_f32(tmp.as_mut_ptr().add(12), facc[i][3]);
                std::ptr::copy_nonoverlapping(tmp.as_ptr(), c.add(i * ldc), ncols);
            }
        }
    }

    #[target_feature(enable = "neon,dotprod")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn gemm_block(
        m: usize, ng: usize, a: *const i8, kp: usize, a_scales: *const f32,
        w: *const i8, w_scales: *const u16, np: usize, ncols: usize, c: *mut f32, ldc: usize,
    ) {
        let pstride = ng * G64 * NRW;
        let sstride = ng * NRW;
        for pi in 0..np {
            let panel = w.add(pi * pstride);
            let ws = w_scales.add(pi * sstride);
            let nc = (ncols - pi * NRW).min(NRW);
            let cc = c.add(pi * NRW);
            let mut i = 0;
            while i + 4 <= m {
                tile::<4>(ng, a.add(i * kp), kp, a_scales.add(i * ng), panel, ws, cc.add(i * ldc), ldc, nc);
                i += 4;
            }
            while i + 2 <= m {
                tile::<2>(ng, a.add(i * kp), kp, a_scales.add(i * ng), panel, ws, cc.add(i * ldc), ldc, nc);
                i += 2;
            }
            while i < m {
                tile::<1>(ng, a.add(i * kp), kp, a_scales.add(i * ng), panel, ws, cc.add(i * ldc), ldc, nc);
                i += 1;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn gemm_block_g64_scalar(
    m: usize, ng: usize, nrw: usize, a: *const i8, kp: usize, a_scales: *const f32,
    w: *const i8, w_scales: *const u16, np: usize, ncols: usize, c: *mut f32, ldc: usize,
) {
    let pstride = ng * G64 * nrw;
    let sstride = ng * nrw;
    for pi in 0..np {
        let panel = w.add(pi * pstride);
        let ws = w_scales.add(pi * sstride);
        let nc = (ncols - pi * nrw).min(nrw);
        let cc = c.add(pi * nrw);
        for i in 0..m {
            let arow = a.add(i * kp);
            for col in 0..nc {
                let mut facc = 0.0f32;
                for g in 0..ng {
                    let g_panel = panel.add(g * G64 * nrw);
                    let mut iacc: i32 = 0;
                    for q in 0..G64_K4 {
                        let wp = g_panel.add(q * nrw * 4 + col * 4);
                        let ap = arow.add(g * G64 + q * 4);
                        iacc += (*ap as i32) * (*wp as i32)
                            + (*ap.add(1) as i32) * (*wp.add(1) as i32)
                            + (*ap.add(2) as i32) * (*wp.add(2) as i32)
                            + (*ap.add(3) as i32) * (*wp.add(3) as i32);
                    }
                    let sc = (*a_scales.add(i * ng + g)) * bf16_to_f32(*ws.add(g * nrw + col));
                    facc = (iacc as f32).mul_add(sc, facc);
                }
                *cc.add(i * ldc + col) = facc;
            }
        }
    }
}

pub(crate) fn gemm_int8_g64(m: usize, a: &[f32], lda: usize, w: &Int8G64Packed, c: &mut [f32], ldc: usize) {
    let (n, k, ng, nrw) = (w.n, w.k, w.ng, w.nrw);
    let kp = ng * G64;
    let shift_u8 = w.backend.needs_u8_shift();
    let split = Split::balanced_int8(m, n, k, nrw, 64);

    with_aq(m * kp, m * ng, |aq, a_scales| {
        #[cfg(target_arch = "x86_64")]
        if shift_u8 && is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
            unsafe { quantize_rows_g64_avx512_u8(m, k, ng, a.as_ptr(), lda, aq.as_mut_ptr(), a_scales.as_mut_ptr()) };
        } else {
            quantize_rows_g64_scalar(m, k, ng, a, lda, aq, a_scales, shift_u8);
        }
        #[cfg(not(target_arch = "x86_64"))]
        quantize_rows_g64_scalar(m, k, ng, a, lda, aq, a_scales, shift_u8);

        let ap = SendPtr(aq.as_ptr() as *mut u8);
        let asp = SendPtr(a_scales.as_ptr() as *mut f32);
        let wp = SendPtr(w.data.as_ptr() as *mut i8);
        let wsp = SendPtr(w.scales_bf16.as_ptr() as *mut u16);
        let bsp = SendPtr(w.sums.as_ptr() as *mut i16);
        let cp = SendPtr(c.as_mut_ptr());
        let backend = w.backend;
        let pstride = ng * G64 * nrw;
        let sstride = ng * nrw;

        split.run(|t| {
            let (ap, asp, wp, wsp, bsp, cp) = (ap, asp, wp, wsp, bsp, cp);
            unsafe {
                let ab = ap.0.add(t.i0 * kp);
                let asb = asp.0.add(t.i0 * ng);
                let wb = wp.0.add(t.p0 * pstride);
                let wsb = wsp.0.add(t.p0 * sstride);
                let bsb = bsp.0.add(t.p0 * sstride);
                let cb = cp.0.add(t.i0 * ldc + t.j0);
                match backend {
                    #[cfg(target_arch = "x86_64")]
                    Int8Backend::Avx512Vnni => {
                        avx512_vnni_g64::gemm_block(t.rows, ng, ab, kp, asb, wb, wsb, bsb, t.np, t.ncols, cb, ldc);
                    }
                    #[cfg(target_arch = "aarch64")]
                    Int8Backend::NeonSdot => {
                        neon_sdot_g64::gemm_block(t.rows, ng, ab as *const i8, kp, asb, wb, wsb, t.np, t.ncols, cb, ldc);
                    }
                    _ => {
                        gemm_block_g64_scalar(t.rows, ng, nrw, ab as *const i8, kp, asb, wb, wsb, t.np, t.ncols, cb, ldc);
                    }
                }
            }
        });
    });
}

// ---------------------------------------------------------------- Group-32 Symmetric Q4

pub(crate) const G32: usize = 32;

pub(crate) struct Q4G32Packed {
    pub n: usize,
    pub k: usize,
    pub ng: usize,
    pub nrw: usize,
    pub backend: Int8Backend,
    pub data: Vec<u8>,
    pub scales_bf16: Vec<u16>,
    pub sums: Vec<i16>,
}

impl Q4G32Packed {
    pub(crate) fn from_bf16_le_bytes(b: &[u8], n: usize, k: usize) -> Self {
        assert_eq!(b.len(), 2 * n * k);
        Self::pack_with_backend(n, k, int8_backend(), |c, kk| {
            let idx = (c * k + kk) * 2;
            bf16_to_f32(u16::from_le_bytes([b[idx], b[idx + 1]]))
        })
    }

    pub(crate) fn pack_with_backend(
        n: usize, k: usize, backend: Int8Backend, at: impl Fn(usize, usize) -> f32 + Sync,
    ) -> Self {
        let nrw = backend.nrw();
        assert!(nrw <= MAX_PANEL);
        let panels = n.div_ceil(nrw);
        let ng = k.div_ceil(G32);
        let gbytes = 16 * nrw;
        let plen = ng * gbytes;
        let splen = ng * nrw;
        let mut data = vec![0x88u8; panels * plen];
        let mut scales_bf16 = vec![0u16; panels * splen];
        let mut sums = vec![0i16; panels * splen];

        data.par_chunks_mut(plen)
            .zip(scales_bf16.par_chunks_mut(splen))
            .zip(sums.par_chunks_mut(splen))
            .enumerate()
            .for_each(|(p, ((dst, sc_out), sum_out))| {
                let cols = nrw.min(n - p * nrw);
                for g in 0..ng {
                    let k0 = g * G32;
                    let k1 = (k0 + G32).min(k);
                    let g_dst = &mut dst[g * gbytes..(g + 1) * gbytes];
                    let g_sc = &mut sc_out[g * nrw..(g + 1) * nrw];
                    let g_sum = &mut sum_out[g * nrw..(g + 1) * nrw];
                    for col in 0..cols {
                        let c = p * nrw + col;
                        let mut amax = 0.0f32;
                        for kk in k0..k1 {
                            let v = at(c, kk).abs();
                            if v > amax {
                                amax = v;
                            }
                        }
                        let (scale, inv) = if amax > 0.0 { (amax / 7.0, 7.0 / amax) } else { (1.0, 0.0) };
                        g_sc[col] = f32_to_bf16_bits(scale);
                        let mut qv = [0i8; G32];
                        let mut sum: i16 = 0;
                        for kk in k0..k1 {
                            let q = (at(c, kk) * inv).round_ties_even().clamp(-7.0, 7.0) as i8;
                            qv[kk - k0] = q;
                            sum += q as i16;
                        }
                        g_sum[col] = sum;
                        for q in 0..4 {
                            let base = q * nrw * 4 + col * 4;
                            for b in 0..4 {
                                let lo = (qv[q * 4 + b] + 8) as u8;
                                let hi = (qv[16 + q * 4 + b] + 8) as u8;
                                g_dst[base + b] = lo | (hi << 4);
                            }
                        }
                    }
                }
            });

        Self { n, k, ng, nrw, backend, data, scales_bf16, sums }
    }
}

fn quantize_rows_g32_scalar(
    m: usize, k: usize, ng: usize, a: &[f32], lda: usize, dst: &mut [u8], scales: &mut [f32], shift_u8: bool,
) {
    let kp = ng * G32;
    let pad_val = if shift_u8 { 128u8 } else { 0u8 };
    for r in 0..m {
        let src = &a[r * lda..r * lda + k];
        let out = &mut dst[r * kp..(r + 1) * kp];
        let sc = &mut scales[r * ng..(r + 1) * ng];
        for g in 0..ng {
            let k0 = g * G32;
            let k1 = (k0 + G32).min(k);
            let mut amax = 0.0f32;
            for kk in k0..k1 {
                let av = src[kk].abs();
                if av > amax {
                    amax = av;
                }
            }
            let (scale, inv) = if amax > 0.0 { (amax / 127.0, 127.0 / amax) } else { (1.0, 0.0) };
            sc[g] = scale;
            if shift_u8 {
                for kk in k0..k1 {
                    out[kk] = ((src[kk] * inv).round_ties_even().clamp(-127.0, 127.0) as i32 + 128) as u8;
                }
            } else {
                for kk in k0..k1 {
                    out[kk] = ((src[kk] * inv).round_ties_even().clamp(-127.0, 127.0) as i8) as u8;
                }
            }
            for kk in k1..k0 + G32 {
                out[kk] = pad_val;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn quantize_rows_g32_avx512_u8(
    m: usize, k: usize, ng: usize, a: *const f32, lda: usize, dst: *mut u8, scales: *mut f32,
) {
    use std::arch::x86_64::*;
    let kp = ng * G32;
    let sign_mask = _mm512_set1_epi32(0x7fff_ffff);
    let vmin = _mm512_set1_ps(-127.0);
    let vmax = _mm512_set1_ps(127.0);
    let v128 = _mm512_set1_epi32(128);
    let full_g = k / G32;

    for r in 0..m {
        let src = a.add(r * lda);
        let out = dst.add(r * kp);
        let sc = scales.add(r * ng);
        for g in 0..full_g {
            let s = src.add(g * G32);
            let o = out.add(g * G32);
            let x0 = _mm512_loadu_ps(s);
            let x1 = _mm512_loadu_ps(s.add(16));
            let m0 = _mm512_max_ps(
                _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x0), sign_mask)),
                _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x1), sign_mask)),
            );
            let amax = _mm512_reduce_max_ps(m0);
            let (scale, inv) = if amax > 0.0 { (amax / 127.0, 127.0 / amax) } else { (1.0, 0.0) };
            *sc.add(g) = scale;
            let vinv = _mm512_set1_ps(inv);
            for (idx, x) in [(0, x0), (16, x1)] {
                let xr = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm512_mul_ps(x, vinv));
                let xc = _mm512_min_ps(_mm512_max_ps(xr, vmin), vmax);
                let qi = _mm512_add_epi32(_mm512_cvtps_epi32(xc), v128);
                _mm_storeu_si128(o.add(idx) as *mut __m128i, _mm512_cvtusepi32_epi8(qi));
            }
        }
        for g in full_g..ng {
            let k0 = g * G32;
            let k1 = (k0 + G32).min(k);
            let mut amax = 0.0f32;
            for kk in k0..k1 {
                let av = (*src.add(kk)).abs();
                if av > amax {
                    amax = av;
                }
            }
            let (scale, inv) = if amax > 0.0 { (amax / 127.0, 127.0 / amax) } else { (1.0, 0.0) };
            *sc.add(g) = scale;
            for kk in k0..k1 {
                *out.add(kk) = ((*src.add(kk) * inv).round_ties_even().clamp(-127.0, 127.0) as i32 + 128) as u8;
            }
            for kk in k1..k0 + G32 {
                *out.add(kk) = 128u8;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512_vnni_q4 {
    use super::{G32, MAX_PANEL};
    use std::arch::x86_64::*;

    const NRW: usize = 32;

    #[inline(always)]
    unsafe fn load_bf16_16(p: *const u16) -> __m512 {
        let h = _mm256_loadu_si256(p as *const __m256i);
        _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(h)))
    }

    #[inline(always)]
    unsafe fn load_bias128_16(p: *const i16) -> __m512i {
        let h = _mm256_loadu_si256(p as *const __m256i);
        _mm512_slli_epi32::<7>(_mm512_cvtepi16_epi32(h))
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn tile<const MR: usize>(
        ng: usize, a: *const u8, kp: usize, a_scales: *const f32,
        panel: *const u8, w_scales: *const u16, sums: *const i16,
        c: *mut f32, ldc: usize, ncols: usize,
    ) {
        let mask0f = _mm512_set1_epi8(0x0f);
        let v8 = _mm512_set1_epi8(8);
        let mut facc = [[_mm512_setzero_ps(); 2]; MR];
        for g in 0..ng {
            let mut iacc = [[_mm512_setzero_si512(); 2]; MR];
            let g_panel = panel.add(g * 16 * NRW);
            for q in 0..4 {
                let bp = g_panel.add(q * NRW * 4);
                let p0 = _mm512_loadu_si512(bp as *const __m512i);
                let p1 = _mm512_loadu_si512(bp.add(64) as *const __m512i);
                let b0_lo = _mm512_sub_epi8(_mm512_and_si512(p0, mask0f), v8);
                let b1_lo = _mm512_sub_epi8(_mm512_and_si512(p1, mask0f), v8);
                let b0_hi = _mm512_sub_epi8(_mm512_and_si512(_mm512_srli_epi16::<4>(p0), mask0f), v8);
                let b1_hi = _mm512_sub_epi8(_mm512_and_si512(_mm512_srli_epi16::<4>(p1), mask0f), v8);
                let a_lo_off = g * G32 + q * 4;
                let a_hi_off = g * G32 + 16 + q * 4;
                for i in 0..MR {
                    let av_lo = _mm512_set1_epi32(*(a.add(i * kp + a_lo_off) as *const i32));
                    let av_hi = _mm512_set1_epi32(*(a.add(i * kp + a_hi_off) as *const i32));
                    iacc[i][0] = _mm512_dpbusd_epi32(iacc[i][0], av_lo, b0_lo);
                    iacc[i][1] = _mm512_dpbusd_epi32(iacc[i][1], av_lo, b1_lo);
                    iacc[i][0] = _mm512_dpbusd_epi32(iacc[i][0], av_hi, b0_hi);
                    iacc[i][1] = _mm512_dpbusd_epi32(iacc[i][1], av_hi, b1_hi);
                }
            }
            let bias0 = load_bias128_16(sums.add(g * NRW));
            let bias1 = load_bias128_16(sums.add(g * NRW + 16));
            let ws0 = load_bf16_16(w_scales.add(g * NRW));
            let ws1 = load_bf16_16(w_scales.add(g * NRW + 16));
            for i in 0..MR {
                let sa = _mm512_set1_ps(*a_scales.add(i * ng + g));
                let s0 = _mm512_mul_ps(sa, ws0);
                let s1 = _mm512_mul_ps(sa, ws1);
                let f0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(iacc[i][0], bias0));
                let f1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(iacc[i][1], bias1));
                facc[i][0] = _mm512_fmadd_ps(f0, s0, facc[i][0]);
                facc[i][1] = _mm512_fmadd_ps(f1, s1, facc[i][1]);
            }
        }
        if ncols == NRW {
            for i in 0..MR {
                _mm512_storeu_ps(c.add(i * ldc), facc[i][0]);
                _mm512_storeu_ps(c.add(i * ldc + 16), facc[i][1]);
            }
        } else {
            let mut tmp = [0.0f32; MAX_PANEL];
            for i in 0..MR {
                _mm512_storeu_ps(tmp.as_mut_ptr(), facc[i][0]);
                _mm512_storeu_ps(tmp.as_mut_ptr().add(16), facc[i][1]);
                std::ptr::copy_nonoverlapping(tmp.as_ptr(), c.add(i * ldc), ncols);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn gemm_block(
        m: usize, ng: usize, a: *const u8, kp: usize, a_scales: *const f32,
        w: *const u8, w_scales: *const u16, sums: *const i16,
        np: usize, ncols: usize, c: *mut f32, ldc: usize,
    ) {
        let pstride = ng * 16 * NRW;
        let sstride = ng * NRW;
        for pi in 0..np {
            let panel = w.add(pi * pstride);
            let ws = w_scales.add(pi * sstride);
            let bs = sums.add(pi * sstride);
            let nc = (ncols - pi * NRW).min(NRW);
            let cc = c.add(pi * NRW);
            let mut i = 0;
            while i + 8 <= m {
                tile::<8>(ng, a.add(i * kp), kp, a_scales.add(i * ng), panel, ws, bs, cc.add(i * ldc), ldc, nc);
                i += 8;
            }
            while i + 4 <= m {
                tile::<4>(ng, a.add(i * kp), kp, a_scales.add(i * ng), panel, ws, bs, cc.add(i * ldc), ldc, nc);
                i += 4;
            }
            while i + 2 <= m {
                tile::<2>(ng, a.add(i * kp), kp, a_scales.add(i * ng), panel, ws, bs, cc.add(i * ldc), ldc, nc);
                i += 2;
            }
            while i < m {
                tile::<1>(ng, a.add(i * kp), kp, a_scales.add(i * ng), panel, ws, bs, cc.add(i * ldc), ldc, nc);
                i += 1;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon_sdot_q4 {
    use super::{G32, MAX_PANEL, sdot_s32};
    use std::arch::aarch64::*;

    const NRW: usize = 16;

    #[inline(always)]
    unsafe fn load_bf16_4(p: *const u16) -> float32x4_t {
        vreinterpretq_f32_u32(vshll_n_u16::<16>(vld1_u16(p)))
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn tile<const MR: usize>(
        ng: usize, a: *const i8, kp: usize, a_scales: *const f32,
        panel: *const u8, w_scales: *const u16, c: *mut f32, ldc: usize, ncols: usize,
    ) {
        let mask0f = vdupq_n_u8(0x0f);
        let v8 = vdupq_n_s8(8);
        let mut facc = [[vdupq_n_f32(0.0); 4]; MR];
        for g in 0..ng {
            let mut iacc = [[vdupq_n_s32(0); 4]; MR];
            let g_panel = panel.add(g * 16 * NRW);
            for q in 0..4 {
                let bp = g_panel.add(q * NRW * 4);
                let p0 = vld1q_u8(bp);
                let p1 = vld1q_u8(bp.add(16));
                let p2 = vld1q_u8(bp.add(32));
                let p3 = vld1q_u8(bp.add(48));
                let b_lo = [
                    vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p0, mask0f)), v8),
                    vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p1, mask0f)), v8),
                    vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p2, mask0f)), v8),
                    vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p3, mask0f)), v8),
                ];
                let b_hi = [
                    vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(p0)), v8),
                    vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(p1)), v8),
                    vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(p2)), v8),
                    vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(p3)), v8),
                ];
                let a_lo_off = g * G32 + q * 4;
                let a_hi_off = g * G32 + 16 + q * 4;
                for i in 0..MR {
                    let av_lo = vreinterpretq_s8_s32(vdupq_n_s32(*(a.add(i * kp + a_lo_off) as *const i32)));
                    let av_hi = vreinterpretq_s8_s32(vdupq_n_s32(*(a.add(i * kp + a_hi_off) as *const i32)));
                    for j in 0..4 {
                        iacc[i][j] = sdot_s32(iacc[i][j], av_lo, b_lo[j]);
                        iacc[i][j] = sdot_s32(iacc[i][j], av_hi, b_hi[j]);
                    }
                }
            }
            let ws0 = load_bf16_4(w_scales.add(g * NRW));
            let ws1 = load_bf16_4(w_scales.add(g * NRW + 4));
            let ws2 = load_bf16_4(w_scales.add(g * NRW + 8));
            let ws3 = load_bf16_4(w_scales.add(g * NRW + 12));
            for i in 0..MR {
                let sa = vdupq_n_f32(*a_scales.add(i * ng + g));
                facc[i][0] = vfmaq_f32(facc[i][0], vcvtq_f32_s32(iacc[i][0]), vmulq_f32(sa, ws0));
                facc[i][1] = vfmaq_f32(facc[i][1], vcvtq_f32_s32(iacc[i][1]), vmulq_f32(sa, ws1));
                facc[i][2] = vfmaq_f32(facc[i][2], vcvtq_f32_s32(iacc[i][2]), vmulq_f32(sa, ws2));
                facc[i][3] = vfmaq_f32(facc[i][3], vcvtq_f32_s32(iacc[i][3]), vmulq_f32(sa, ws3));
            }
        }
        if ncols == NRW {
            for i in 0..MR {
                vst1q_f32(c.add(i * ldc), facc[i][0]);
                vst1q_f32(c.add(i * ldc + 4), facc[i][1]);
                vst1q_f32(c.add(i * ldc + 8), facc[i][2]);
                vst1q_f32(c.add(i * ldc + 12), facc[i][3]);
            }
        } else {
            let mut tmp = [0.0f32; MAX_PANEL];
            for i in 0..MR {
                vst1q_f32(tmp.as_mut_ptr(), facc[i][0]);
                vst1q_f32(tmp.as_mut_ptr().add(4), facc[i][1]);
                vst1q_f32(tmp.as_mut_ptr().add(8), facc[i][2]);
                vst1q_f32(tmp.as_mut_ptr().add(12), facc[i][3]);
                std::ptr::copy_nonoverlapping(tmp.as_ptr(), c.add(i * ldc), ncols);
            }
        }
    }

    #[target_feature(enable = "neon,dotprod")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn gemm_block(
        m: usize, ng: usize, a: *const i8, kp: usize, a_scales: *const f32,
        w: *const u8, w_scales: *const u16, np: usize, ncols: usize, c: *mut f32, ldc: usize,
    ) {
        let pstride = ng * 16 * NRW;
        let sstride = ng * NRW;
        for pi in 0..np {
            let panel = w.add(pi * pstride);
            let ws = w_scales.add(pi * sstride);
            let nc = (ncols - pi * NRW).min(NRW);
            let cc = c.add(pi * NRW);
            let mut i = 0;
            while i + 4 <= m {
                tile::<4>(ng, a.add(i * kp), kp, a_scales.add(i * ng), panel, ws, cc.add(i * ldc), ldc, nc);
                i += 4;
            }
            while i + 2 <= m {
                tile::<2>(ng, a.add(i * kp), kp, a_scales.add(i * ng), panel, ws, cc.add(i * ldc), ldc, nc);
                i += 2;
            }
            while i < m {
                tile::<1>(ng, a.add(i * kp), kp, a_scales.add(i * ng), panel, ws, cc.add(i * ldc), ldc, nc);
                i += 1;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn gemm_block_q4_scalar(
    m: usize, ng: usize, nrw: usize, a: *const i8, kp: usize, a_scales: *const f32,
    w: *const u8, w_scales: *const u16, np: usize, ncols: usize, c: *mut f32, ldc: usize,
) {
    let pstride = ng * 16 * nrw;
    let sstride = ng * nrw;
    for pi in 0..np {
        let panel = w.add(pi * pstride);
        let ws = w_scales.add(pi * sstride);
        let nc = (ncols - pi * nrw).min(nrw);
        let cc = c.add(pi * nrw);
        for i in 0..m {
            let arow = a.add(i * kp);
            for col in 0..nc {
                let mut facc = 0.0f32;
                for g in 0..ng {
                    let g_panel = panel.add(g * 16 * nrw);
                    let mut iacc: i32 = 0;
                    for q in 0..4 {
                        let wp = g_panel.add(q * nrw * 4 + col * 4);
                        let ap_lo = arow.add(g * G32 + q * 4);
                        let ap_hi = arow.add(g * G32 + 16 + q * 4);
                        for b in 0..4 {
                            let packed = *wp.add(b);
                            let w_lo = (packed & 0x0f) as i32 - 8;
                            let w_hi = (packed >> 4) as i32 - 8;
                            iacc += (*ap_lo.add(b) as i32) * w_lo + (*ap_hi.add(b) as i32) * w_hi;
                        }
                    }
                    let sc = (*a_scales.add(i * ng + g)) * bf16_to_f32(*ws.add(g * nrw + col));
                    facc = (iacc as f32).mul_add(sc, facc);
                }
                *cc.add(i * ldc + col) = facc;
            }
        }
    }
}

pub(crate) fn gemm_q4_g32(m: usize, a: &[f32], lda: usize, w: &Q4G32Packed, c: &mut [f32], ldc: usize) {
    let (n, k, ng, nrw) = (w.n, w.k, w.ng, w.nrw);
    let kp = ng * G32;
    let shift_u8 = w.backend.needs_u8_shift();
    let split = Split::balanced_int8(m, n, k, nrw, 64);

    with_aq(m * kp, m * ng, |aq, a_scales| {
        #[cfg(target_arch = "x86_64")]
        if shift_u8 && is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
            unsafe { quantize_rows_g32_avx512_u8(m, k, ng, a.as_ptr(), lda, aq.as_mut_ptr(), a_scales.as_mut_ptr()) };
        } else {
            quantize_rows_g32_scalar(m, k, ng, a, lda, aq, a_scales, shift_u8);
        }
        #[cfg(not(target_arch = "x86_64"))]
        quantize_rows_g32_scalar(m, k, ng, a, lda, aq, a_scales, shift_u8);

        let ap = SendPtr(aq.as_ptr() as *mut u8);
        let asp = SendPtr(a_scales.as_ptr() as *mut f32);
        let wp = SendPtr(w.data.as_ptr() as *mut u8);
        let wsp = SendPtr(w.scales_bf16.as_ptr() as *mut u16);
        let bsp = SendPtr(w.sums.as_ptr() as *mut i16);
        let cp = SendPtr(c.as_mut_ptr());
        let backend = w.backend;
        let pstride = ng * 16 * nrw;
        let sstride = ng * nrw;

        split.run(|t| {
            let (ap, asp, wp, wsp, bsp, cp) = (ap, asp, wp, wsp, bsp, cp);
            unsafe {
                let ab = ap.0.add(t.i0 * kp);
                let asb = asp.0.add(t.i0 * ng);
                let wb = wp.0.add(t.p0 * pstride);
                let wsb = wsp.0.add(t.p0 * sstride);
                let bsb = bsp.0.add(t.p0 * sstride);
                let cb = cp.0.add(t.i0 * ldc + t.j0);
                match backend {
                    #[cfg(target_arch = "x86_64")]
                    Int8Backend::Avx512Vnni => {
                        avx512_vnni_q4::gemm_block(t.rows, ng, ab, kp, asb, wb, wsb, bsb, t.np, t.ncols, cb, ldc);
                    }
                    #[cfg(target_arch = "aarch64")]
                    Int8Backend::NeonSdot => {
                        neon_sdot_q4::gemm_block(t.rows, ng, ab as *const i8, kp, asb, wb, wsb, t.np, t.ncols, cb, ldc);
                    }
                    _ => {
                        gemm_block_q4_scalar(t.rows, ng, nrw, ab as *const i8, kp, asb, wb, wsb, t.np, t.ncols, cb, ldc);
                    }
                }
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rnd(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            })
            .collect()
    }

    #[test]
    fn int8_simd_matches_scalar_exact_i32() {
        let mut backends = vec![Int8Backend::Scalar];
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                backends.push(Int8Backend::Avx2);
            }
            if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vnni") {
                backends.push(Int8Backend::Avx512Vnni);
            }
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            backends.push(Int8Backend::NeonSdot);
        }

        for &(m, n, k) in &[(1, 1, 1), (5, 7, 13), (16, 64, 512), (25, 131, 257), (33, 512, 2048)] {
            let a = rnd(m * k, 11);
            let w = rnd(n * k, 22);
            let w_scalar = Int8Packed::pack_with_backend(n, k, Int8Backend::Scalar, |c, kk| w[c * k + kk]);
            let mut want = vec![0.0f32; m * n];
            gemm_int8(m, &a, k, &w_scalar, &mut want, n);

            for &bk in &backends {
                let wb = Int8Packed::pack_with_backend(n, k, bk, |c, kk| w[c * k + kk]);
                let mut got = vec![f32::NAN; m * n];
                gemm_int8(m, &a, k, &wb, &mut got, n);
                let max_err = got.iter().zip(&want).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
                assert!(max_err == 0.0, "{bk:?} {m}x{n}x{k}: max_err={max_err}");
            }
        }
    }

    #[test]
    fn int8_k2048_extreme_no_overflow() {
        let (m, n, k) = (4, 64, 2048);
        for &(a_val, w_val) in &[(1.0f32, 1.0f32), (-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0)] {
            let a = vec![a_val; m * k];
            let w_scalar = Int8Packed::pack_with_backend(n, k, Int8Backend::Scalar, |_, _| w_val);
            let w_active = Int8Packed::pack_with_backend(n, k, int8_backend(), |_, _| w_val);
            let mut want = vec![0.0f32; m * n];
            let mut got = vec![0.0f32; m * n];
            gemm_int8(m, &a, k, &w_scalar, &mut want, n);
            gemm_int8(m, &a, k, &w_active, &mut got, n);
            let expected = (k as f32) * a_val * w_val;
            for (&g, &w) in got.iter().zip(&want) {
                assert_eq!(g, w, "SIMD != scalar at extreme K=2048");
                assert!((g - expected).abs() < 1e-2, "overflow or scale error: got {g}, expected {expected}");
            }
        }
    }

    #[test]
    fn int8_g64_and_q4_g32_simd_match_scalar() {
        let bk = int8_backend();
        for &(m, n, k) in &[(1, 1, 1), (5, 7, 33), (16, 64, 512), (25, 131, 257), (17, 512, 2048)] {
            let a = rnd(m * k, 31);
            let w = rnd(n * k, 42);
            let ws = Int8G64Packed::pack_with_backend(n, k, Int8Backend::Scalar, |c, kk| w[c * k + kk]);
            let wb = Int8G64Packed::pack_with_backend(n, k, bk, |c, kk| w[c * k + kk]);
            let (mut want, mut got) = (vec![0.0f32; m * n], vec![f32::NAN; m * n]);
            gemm_int8_g64(m, &a, k, &ws, &mut want, n);
            gemm_int8_g64(m, &a, k, &wb, &mut got, n);
            let err = got.iter().zip(&want).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            assert!(err < 1e-4, "int8_g64 {bk:?} {m}x{n}x{k}: err={err}");

            let qs = Q4G32Packed::pack_with_backend(n, k, Int8Backend::Scalar, |c, kk| w[c * k + kk]);
            let qb = Q4G32Packed::pack_with_backend(n, k, bk, |c, kk| w[c * k + kk]);
            want.fill(0.0);
            got.fill(f32::NAN);
            gemm_q4_g32(m, &a, k, &qs, &mut want, n);
            gemm_q4_g32(m, &a, k, &qb, &mut got, n);
            let err4 = got.iter().zip(&want).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            assert!(err4 < 1e-4, "q4_g32 {bk:?} {m}x{n}x{k}: err={err4}");
        }
    }
}
