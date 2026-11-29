// SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
//! Complete CELT frame decoder (RFC 6716 Section 4.3, RFC 8251 Sections 8–10).
//!
//! Bit-exact allocation, recursive PVQ shape decoding, anti-collapse,
//! denormalization, inverse MDCT, pitch post-filter, and de-emphasis follow
//! RFC 6716 Appendix A and RFC 8251.
//
// Copyright 1994-2012 IETF Trust, Xiph.Org Foundation, CSIRO, Jean-Marc Valin,
//                     Timothy B. Terriberry, Gregory Maxwell. All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// - Redistributions of source code must retain the above copyright notice,
//   this list of conditions and the following disclaimer.
//
// - Redistributions in binary form must reproduce the above copyright notice,
//   this list of conditions and the following disclaimer in the documentation
//   and/or other materials provided with the distribution.
//
// - Neither the name of Internet Society, IETF or IETF Trust, nor the names of
//   specific contributors, may be used to endorse or promote products derived
//   from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS ``AS IS''
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_4};

use super::{
    BAND_COUNT, CeltFrameSize,
    energy::{self, EnergyBand},
    header,
    mdct::{self, DEEMPHASIS_ALPHA, OVERLAP},
    mode_data::{ALLOC_VECTORS, CACHE_BITS, CACHE_INDEX, CAPS, EBANDS, LOG_N400, LOG2_FRAC},
    pvq,
};
use crate::opus::{MAX_FRAME_BYTES, OpusError, RangeDecoder, range::ilog};

const BITRES: i32 = 3;
const ALLOC_STEPS: i32 = 6;
const FINE_OFFSET: i32 = 21;
const QTHETA_OFFSET: i32 = 4;
const QTHETA_OFFSET_TWOPHASE: i32 = 16;
const MAX_FINE_BITS: i32 = 8;
const LOG_MAX_PSEUDO: usize = 6;
const DECODE_BUFFER_SIZE: usize = 2048;
const MAX_PERIOD: usize = 1024;
const COMBFILTER_MINPERIOD: usize = 15;
const SHORT_MDCT_SIZE: usize = 120;

const ORDERY_TABLE: [usize; 30] = [
    1, 0, // N=2
    3, 0, 2, 1, // N=4
    7, 0, 4, 3, 6, 1, 5, 2, // N=8
    15, 0, 8, 7, 12, 3, 11, 4, 14, 1, 9, 6, 13, 2, 10, 5, // N=16
];

const BIT_INTERLEAVE_TABLE: [u32; 16] = [0, 1, 1, 1, 2, 3, 3, 3, 2, 3, 3, 3, 2, 3, 3, 3];
const BIT_DEINTERLEAVE_TABLE: [u32; 16] = [
    0x00, 0x03, 0x0c, 0x0f, 0x30, 0x33, 0x3c, 0x3f, 0xc0, 0xc3, 0xcc, 0xcf, 0xf0, 0xf3, 0xfc, 0xff,
];

const EXP2_TABLE8: [i32; 8] = [16384, 17866, 19483, 21247, 23170, 25267, 27554, 30048];

const COMB_GAINS: [[f64; 3]; 3] = [
    [0.3066406250, 0.2170410156, 0.1296386719],
    [0.4638671875, 0.2680664062, 0.0],
    [0.7998046875, 0.1000976562, 0.0],
];

#[inline]
const fn frac_mul16(a: i32, b: i32) -> i32 {
    (16384 + a * b) >> 15
}

#[inline]
const fn celt_lcg_rand(seed: u32) -> u32 {
    seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223)
}

#[inline]
const fn bitexact_cos(x: i32) -> i32 {
    let tmp = (4096 + x * x) >> 13;
    let x2 = (32767 - tmp) + frac_mul16(tmp, -7651 + frac_mul16(tmp, 8277 + frac_mul16(-626, tmp)));
    1 + x2
}

#[inline]
fn bitexact_log2tan(mut isin: i32, mut icos: i32) -> i32 {
    let lc = ilog(icos as u32) as i32;
    let ls = ilog(isin as u32) as i32;
    icos <<= 15 - lc;
    isin <<= 15 - ls;
    (ls - lc) * (1 << 11) + frac_mul16(isin, frac_mul16(isin, -2597) + 7932)
        - frac_mul16(icos, frac_mul16(icos, -2597) + 7932)
}

#[inline]
fn isqrt32(mut val: u32) -> u32 {
    if val == 0 {
        return 0;
    }
    let mut g = 0u32;
    let mut bshift = ((ilog(val) as i32) - 1) >> 1;
    let mut b = 1u32 << bshift;
    while bshift >= 0 {
        let t = ((g << 1) + b) << bshift;
        if t <= val {
            g += b;
            val -= t;
        }
        b >>= 1;
        bshift -= 1;
    }
    g
}

#[inline]
const fn get_pulses(i: usize) -> u32 {
    if i < 8 {
        i as u32
    } else {
        ((8 + (i & 7)) << ((i >> 3) - 1)) as u32
    }
}

fn pulse_cache_slice(band: usize, lm: i32) -> &'static [u8] {
    let idx = CACHE_INDEX[((lm + 1) as usize) * BAND_COUNT + band];
    if idx < 0 {
        &[0]
    } else {
        &CACHE_BITS[idx as usize..]
    }
}

fn bits2pulses(band: usize, lm: i32, bits: i32) -> usize {
    let cache = pulse_cache_slice(band, lm);
    let mut lo = 0usize;
    let mut hi = usize::from(cache[0]);
    let target = bits - 1;
    for _ in 0..LOG_MAX_PSEUDO {
        let mid = (lo + hi + 1) >> 1;
        if i32::from(cache[mid]) >= target {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let lo_val = if lo == 0 { -1 } else { i32::from(cache[lo]) };
    if target - lo_val <= i32::from(cache[hi]) - target {
        lo
    } else {
        hi
    }
}

fn pulses2bits(band: usize, lm: i32, pulses: usize) -> i32 {
    if pulses == 0 {
        0
    } else {
        let cache = pulse_cache_slice(band, lm);
        i32::from(cache[pulses]) + 1
    }
}

fn compute_qn(n: usize, b: i32, offset: i32, pulse_cap: i32, stereo: bool) -> i32 {
    let mut n2 = 2 * n as i32 - 1;
    if stereo && n == 2 {
        n2 -= 1;
    }
    let mut qb = (b - pulse_cap - (4 << BITRES)).min((b + n2 * offset) / n2);
    qb = qb.min(8 << BITRES);
    if qb < (1 << (BITRES - 1)) {
        1
    } else {
        let qn = EXP2_TABLE8[(qb & 7) as usize] >> (14 - (qb >> BITRES));
        ((qn + 1) >> 1) << 1
    }
}

fn init_caps(lm: usize, c: usize) -> [i32; BAND_COUNT] {
    let mut cap = [0i32; BAND_COUNT];
    let row = BAND_COUNT * (2 * lm + (c - 1));
    for (i, slot) in cap.iter_mut().enumerate() {
        let n = (EBANDS[i + 1] - EBANDS[i]) << lm;
        *slot = ((i32::from(CAPS[row + i]) + 64) * (c as i32) * (n as i32)) >> 2;
    }
    cap
}

struct AllocResult {
    coded_bands: usize,
    pulses: [i32; BAND_COUNT],
    ebits: [i32; BAND_COUNT],
    fine_priority: [bool; BAND_COUNT],
    intensity: usize,
    dual_stereo: bool,
    balance: i32,
}

#[allow(clippy::too_many_arguments)]
fn compute_allocation_decode(
    start: usize,
    end: usize,
    offsets: &[i32; BAND_COUNT],
    cap: &[i32; BAND_COUNT],
    alloc_trim: i32,
    mut total: i32,
    c: usize,
    lm: usize,
    dec: &mut RangeDecoder<'_>,
) -> Result<AllocResult, OpusError> {
    total = total.max(0);
    let mut skip_start = start;
    let skip_rsv = if total >= (1 << BITRES) {
        1 << BITRES
    } else {
        0
    };
    total -= skip_rsv;

    let mut intensity_rsv = 0i32;
    let mut dual_stereo_rsv = 0i32;
    if c == 2 {
        intensity_rsv = i32::from(LOG2_FRAC[end - start]);
        if intensity_rsv > total {
            intensity_rsv = 0;
        } else {
            total -= intensity_rsv;
            dual_stereo_rsv = if total >= (1 << BITRES) {
                1 << BITRES
            } else {
                0
            };
            total -= dual_stereo_rsv;
        }
    }

    let mut thresh = [0i32; BAND_COUNT];
    let mut trim_offset = [0i32; BAND_COUNT];
    let ci = c as i32;
    for j in start..end {
        let width = (EBANDS[j + 1] - EBANDS[j]) as i32;
        thresh[j] = (ci << BITRES).max(((3 * width) << (lm as i32 + BITRES)) >> 4);
        trim_offset[j] = (ci
            * width
            * (alloc_trim - 5 - lm as i32)
            * (end - j - 1) as i32
            * (1 << (lm as i32 + BITRES)))
            >> 6;
        if (width << lm) == 1 {
            trim_offset[j] -= ci << BITRES;
        }
    }

    let mut lo = 1i32;
    let mut hi = (ALLOC_VECTORS.len() - 1) as i32;
    while lo <= hi {
        let mut done = false;
        let mut psum = 0i32;
        let mid = (lo + hi) >> 1;
        for j in (start..end).rev() {
            let n = (EBANDS[j + 1] - EBANDS[j]) as i32;
            let mut bitsj = ((ci * n * i32::from(ALLOC_VECTORS[mid as usize][j])) << lm) >> 2;
            if bitsj > 0 {
                bitsj = (bitsj + trim_offset[j]).max(0);
            }
            bitsj += offsets[j];
            if bitsj >= thresh[j] || done {
                done = true;
                psum += bitsj.min(cap[j]);
            } else if bitsj >= (ci << BITRES) {
                psum += ci << BITRES;
            }
        }
        if psum > total {
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
    }
    let hi_row = lo as usize;
    let lo_row = (lo - 1) as usize;

    let mut bits1 = [0i32; BAND_COUNT];
    let mut bits2 = [0i32; BAND_COUNT];
    for j in start..end {
        let n = (EBANDS[j + 1] - EBANDS[j]) as i32;
        let mut bits1j = ((ci * n * i32::from(ALLOC_VECTORS[lo_row][j])) << lm) >> 2;
        let mut bits2j = if hi_row >= ALLOC_VECTORS.len() {
            cap[j]
        } else {
            ((ci * n * i32::from(ALLOC_VECTORS[hi_row][j])) << lm) >> 2
        };
        if bits1j > 0 {
            bits1j = (bits1j + trim_offset[j]).max(0);
        }
        if bits2j > 0 {
            bits2j = (bits2j + trim_offset[j]).max(0);
        }
        if lo_row > 0 {
            bits1j += offsets[j];
        }
        bits2j += offsets[j];
        if offsets[j] > 0 {
            skip_start = j;
        }
        bits2j = (bits2j - bits1j).max(0);
        bits1[j] = bits1j;
        bits2[j] = bits2j;
    }

    // interp_bits2pulses
    let alloc_floor = ci << BITRES;
    let stereo = usize::from(c > 1);
    let log_m = (lm as i32) << BITRES;
    let mut ilo = 0i32;
    let mut ihi = 1 << ALLOC_STEPS;
    for _ in 0..ALLOC_STEPS {
        let mid = (ilo + ihi) >> 1;
        let mut psum = 0i32;
        let mut done = false;
        for j in (start..end).rev() {
            let tmp = bits1[j] + ((mid * bits2[j]) >> ALLOC_STEPS);
            if tmp >= thresh[j] || done {
                done = true;
                psum += tmp.min(cap[j]);
            } else if tmp >= alloc_floor {
                psum += alloc_floor;
            }
        }
        if psum > total {
            ihi = mid;
        } else {
            ilo = mid;
        }
    }

    let mut bits = [0i32; BAND_COUNT];
    let mut psum = 0i32;
    let mut done = false;
    for j in (start..end).rev() {
        let mut tmp = bits1[j] + ((ilo * bits2[j]) >> ALLOC_STEPS);
        if tmp < thresh[j] && !done {
            if tmp >= alloc_floor {
                tmp = alloc_floor;
            } else {
                tmp = 0;
            }
        } else {
            done = true;
        }
        tmp = tmp.min(cap[j]);
        bits[j] = tmp;
        psum += tmp;
    }

    let mut coded_bands = end;
    loop {
        let j = coded_bands - 1;
        if j <= skip_start {
            total += skip_rsv;
            break;
        }
        let mut left = total - psum;
        let span = (EBANDS[coded_bands] - EBANDS[start]) as i32;
        let percoeff = left / span;
        left -= span * percoeff;
        let rem = (left - (EBANDS[j] - EBANDS[start]) as i32).max(0);
        let bw = (EBANDS[coded_bands] - EBANDS[j]) as i32;
        let mut band_bits = bits[j] + percoeff * bw + rem;
        if band_bits >= thresh[j].max(alloc_floor + (1 << BITRES)) {
            if dec.decode_bit_logp(1)? {
                break;
            }
            psum += 1 << BITRES;
            band_bits -= 1 << BITRES;
        }
        psum -= bits[j] + intensity_rsv;
        if intensity_rsv > 0 {
            intensity_rsv = i32::from(LOG2_FRAC[j - start]);
        }
        psum += intensity_rsv;
        if band_bits >= alloc_floor {
            psum += alloc_floor;
            bits[j] = alloc_floor;
        } else {
            bits[j] = 0;
        }
        coded_bands -= 1;
    }

    let intensity = if intensity_rsv > 0 {
        start + dec.decode_uint((coded_bands + 1 - start) as u32)? as usize
    } else {
        0
    };
    if intensity <= start {
        total += dual_stereo_rsv;
        dual_stereo_rsv = 0;
    }
    let dual_stereo = if dual_stereo_rsv > 0 {
        dec.decode_bit_logp(1)?
    } else {
        false
    };

    let mut left = total - psum;
    let span = (EBANDS[coded_bands] - EBANDS[start]) as i32;
    let percoeff = left / span;
    left -= span * percoeff;
    for j in start..coded_bands {
        bits[j] += percoeff * (EBANDS[j + 1] - EBANDS[j]) as i32;
    }
    for j in start..coded_bands {
        let tmp = left.min((EBANDS[j + 1] - EBANDS[j]) as i32);
        bits[j] += tmp;
        left -= tmp;
    }

    let mut ebits = [0i32; BAND_COUNT];
    let mut fine_priority = [false; BAND_COUNT];
    let mut balance = 0i32;
    for j in start..coded_bands {
        let n0 = (EBANDS[j + 1] - EBANDS[j]) as i32;
        let n = n0 << lm;
        bits[j] += balance;
        let mut excess;
        if n > 1 {
            excess = (bits[j] - cap[j]).max(0);
            bits[j] -= excess;
            let den = ci * n + i32::from(c == 2 && n > 2 && !dual_stereo && j < intensity);
            let nc_log_n = den * (i32::from(LOG_N400[j]) + log_m);
            let mut offset = (nc_log_n >> 1) - den * FINE_OFFSET;
            if n == 2 {
                offset += den << (BITRES - 2);
            }
            if bits[j] + offset < (den * 2) << BITRES {
                offset += nc_log_n >> 2;
            } else if bits[j] + offset < (den * 3) << BITRES {
                offset += nc_log_n >> 3;
            }
            ebits[j] = ((bits[j] + offset + (den << (BITRES - 1))) / (den << BITRES)).max(0);
            if ci * ebits[j] > (bits[j] >> BITRES) {
                ebits[j] = bits[j] >> stereo >> BITRES;
            }
            ebits[j] = ebits[j].min(MAX_FINE_BITS);
            fine_priority[j] = ebits[j] * (den << BITRES) >= bits[j] + offset;
            bits[j] -= (ci * ebits[j]) << BITRES;
        } else {
            excess = (bits[j] - (ci << BITRES)).max(0);
            bits[j] -= excess;
            ebits[j] = 0;
            fine_priority[j] = true;
        }
        if excess > 0 {
            let extra_fine = (excess >> (stereo as i32 + BITRES)).min(MAX_FINE_BITS - ebits[j]);
            ebits[j] += extra_fine;
            let extra_bits = (extra_fine * ci) << BITRES;
            fine_priority[j] = extra_bits >= excess - balance;
            excess -= extra_bits;
        }
        balance = excess;
    }

    for j in coded_bands..end {
        ebits[j] = bits[j] >> stereo >> BITRES;
        bits[j] = 0;
        fine_priority[j] = ebits[j] < 1;
    }

    Ok(AllocResult {
        coded_bands,
        pulses: bits,
        ebits,
        fine_priority,
        intensity,
        dual_stereo,
        balance,
    })
}

fn haar1(x: &mut [f64], n0: usize, stride: usize) {
    let half = n0 >> 1;
    for i in 0..stride {
        for j in 0..half {
            let a = FRAC_1_SQRT_2 * x[stride * 2 * j + i];
            let b = FRAC_1_SQRT_2 * x[stride * (2 * j + 1) + i];
            x[stride * 2 * j + i] = a + b;
            x[stride * (2 * j + 1) + i] = a - b;
        }
    }
}

fn deinterleave_hadamard(x: &mut [f64], n0: usize, stride: usize, hadamard: bool) {
    let n = n0 * stride;
    let mut tmp = vec![0.0; n];
    if hadamard {
        let ordery = &ORDERY_TABLE[stride - 2..];
        for i in 0..stride {
            for j in 0..n0 {
                tmp[ordery[i] * n0 + j] = x[j * stride + i];
            }
        }
    } else {
        for i in 0..stride {
            for j in 0..n0 {
                tmp[i * n0 + j] = x[j * stride + i];
            }
        }
    }
    x[..n].copy_from_slice(&tmp);
}

fn interleave_hadamard(x: &mut [f64], n0: usize, stride: usize, hadamard: bool) {
    let n = n0 * stride;
    let mut tmp = vec![0.0; n];
    if hadamard {
        let ordery = &ORDERY_TABLE[stride - 2..];
        for i in 0..stride {
            for j in 0..n0 {
                tmp[j * stride + i] = x[ordery[i] * n0 + j];
            }
        }
    } else {
        for i in 0..stride {
            for j in 0..n0 {
                tmp[j * stride + i] = x[i * n0 + j];
            }
        }
    }
    x[..n].copy_from_slice(&tmp);
}

fn renormalise_vector(x: &mut [f64], gain: f64) {
    let energy: f64 = 1e-15 + x.iter().map(|v| v * v).sum::<f64>();
    let g = gain / energy.sqrt();
    for v in x {
        *v *= g;
    }
}

fn exp_rotation_1(x: &mut [f64], stride: usize, c: f64, s: f64) {
    let len = x.len();
    if len <= stride {
        return;
    }
    for i in 0..len - stride {
        let x1 = x[i];
        let x2 = x[i + stride];
        x[i + stride] = c * x2 + s * x1;
        x[i] = c * x1 - s * x2;
    }
    if len > 2 * stride {
        for i in (0..len - 2 * stride).rev() {
            let x1 = x[i];
            let x2 = x[i + stride];
            x[i + stride] = c * x2 + s * x1;
            x[i] = c * x1 - s * x2;
        }
    }
}

fn exp_rotation(x: &mut [f64], blocks: usize, k: u32, spread: u8) {
    if spread == 0 || 2 * k >= x.len() as u32 {
        return;
    }
    let factor = match spread {
        1 => 15.0,
        2 => 10.0,
        3 => 5.0,
        _ => return,
    };
    let n = x.len() as f64;
    let gain = n / (n + factor * f64::from(k));
    let theta = FRAC_PI_4 * gain * gain;
    let (s, c) = theta.sin_cos();
    let stride2 = if x.len() >= 8 * blocks {
        let mut s2 = 1usize;
        while (s2 * s2 + s2) * blocks + (blocks >> 2) < x.len() {
            s2 += 1;
        }
        s2
    } else {
        0
    };
    let block_len = x.len() / blocks;
    for chunk in x.chunks_exact_mut(block_len) {
        if stride2 > 0 {
            exp_rotation_1(chunk, stride2, s, c);
        }
        exp_rotation_1(chunk, 1, c, s);
    }
}

fn stereo_merge(x: &mut [f64], y: &mut [f64], mid: f64) {
    let mut xp = 0.0;
    let mut side = 0.0;
    for (&xv, &yv) in x.iter().zip(y.iter()) {
        xp += xv * yv;
        side += yv * yv;
    }
    xp *= mid;
    let mid2 = mid;
    let el = mid2 * mid2 + side - 2.0 * xp;
    let er = mid2 * mid2 + side + 2.0 * xp;
    if er < 6e-4 || el < 6e-4 {
        y.copy_from_slice(x);
        return;
    }
    let lgain = 1.0 / el.sqrt();
    let rgain = 1.0 / er.sqrt();
    for (xv, yv) in x.iter_mut().zip(y.iter_mut()) {
        let l = mid * *xv;
        let r = *yv;
        *xv = lgain * (l - r);
        *yv = rgain * (l + r);
    }
}

#[allow(clippy::too_many_arguments)]
fn quant_band_decode(
    band: usize,
    x: &mut [f64],
    mut y: Option<&mut [f64]>,
    mut b: i32,
    spread: u8,
    mut blocks: usize,
    intensity: usize,
    mut tf_change: i32,
    lowband: Option<&[f64]>,
    dec: &mut RangeDecoder<'_>,
    remaining_bits: &mut i32,
    mut lm: i32,
    mut lowband_out: Option<&mut [f64]>,
    level: usize,
    seed: &mut u32,
    gain: f64,
    mut fill: u32,
) -> Result<u32, OpusError> {
    let mut n = x.len();
    let n0 = n;
    let mut n_b = n / blocks;
    let mut n_b0 = n_b;
    let mut b0 = blocks;
    let long_blocks = b0 == 1;
    let mut time_divide = 0usize;
    let mut recombine = 0usize;
    let mut inv = false;
    let stereo = y.is_some();
    let mut split = stereo;
    let mut cm = 0u32;

    // Special case for N == 1.
    if n == 1 {
        let mut sign = false;
        if *remaining_bits >= (1 << BITRES) {
            sign = dec.decode_raw_bits(1)? != 0;
            *remaining_bits -= 1 << BITRES;
        }
        x[0] = if sign { -1.0 } else { 1.0 };
        if let Some(yv) = y.as_deref_mut() {
            let mut ysign = false;
            if *remaining_bits >= (1 << BITRES) {
                ysign = dec.decode_raw_bits(1)? != 0;
                *remaining_bits -= 1 << BITRES;
            }
            yv[0] = if ysign { -1.0 } else { 1.0 };
        }
        if let Some(out) = lowband_out {
            out[0] = x[0];
        }
        return Ok(1);
    }

    let mut lowband_buf: Vec<f64>;
    let mut lowband_slice = lowband;

    if !stereo && level == 0 {
        if tf_change > 0 {
            recombine = tf_change as usize;
        }
        if let Some(lb) = lowband_slice
            && (recombine > 0 || (n_b & 1 == 0 && tf_change < 0) || b0 > 1)
        {
            lowband_buf = lb[..n].to_vec();
            for k in 0..recombine {
                haar1(&mut lowband_buf, n >> k, 1 << k);
                fill = BIT_INTERLEAVE_TABLE[(fill & 0xf) as usize]
                    | (BIT_INTERLEAVE_TABLE[((fill >> 4) & 0xf) as usize] << 2);
            }
            blocks >>= recombine;
            n_b <<= recombine;
            while (n_b & 1) == 0 && tf_change < 0 {
                haar1(&mut lowband_buf, n_b, blocks);
                fill |= fill << blocks;
                blocks <<= 1;
                n_b >>= 1;
                time_divide += 1;
                tf_change += 1;
            }
            b0 = blocks;
            n_b0 = n_b;
            if b0 > 1 {
                deinterleave_hadamard(
                    &mut lowband_buf,
                    n_b >> recombine,
                    b0 << recombine,
                    long_blocks,
                );
            }
            lowband_slice = Some(&lowband_buf);
        } else {
            for _ in 0..recombine {
                fill = BIT_INTERLEAVE_TABLE[(fill & 0xf) as usize]
                    | (BIT_INTERLEAVE_TABLE[((fill >> 4) & 0xf) as usize] << 2);
            }
            blocks >>= recombine;
            n_b <<= recombine;
            while (n_b & 1) == 0 && tf_change < 0 {
                fill |= fill << blocks;
                blocks <<= 1;
                n_b >>= 1;
                time_divide += 1;
                tf_change += 1;
            }
            b0 = blocks;
            n_b0 = n_b;
        }
    }

    let cache = pulse_cache_slice(band, lm);
    let mono_split =
        !stereo && lm != -1 && b > i32::from(cache[usize::from(cache[0])]) + 12 && n > 2;
    if mono_split {
        n >>= 1;
        split = true;
        lm -= 1;
        if blocks == 1 {
            fill = (fill & 1) | (fill << 1);
        }
        blocks = (blocks + 1) >> 1;
    }

    let mut mid = 0.0f64;

    if split {
        let pulse_cap = i32::from(LOG_N400[band]) + lm * (1 << BITRES);
        let offset = (pulse_cap >> 1)
            - if stereo && n == 2 {
                QTHETA_OFFSET_TWOPHASE
            } else {
                QTHETA_OFFSET
            };
        let mut qn = compute_qn(n, b, offset, pulse_cap, stereo);
        if stereo && band >= intensity {
            qn = 1;
        }
        let tell = dec.tell_frac() as i32;
        let itheta: i32 = if qn != 1 {
            let raw_itheta: i32 = if stereo && n > 2 {
                let p0 = 3;
                let x0 = qn / 2;
                let ft = p0 * (x0 + 1) + x0;
                let fs = dec.decode_cumulative(ft as u32)? as i32;
                let val = if fs < (x0 + 1) * p0 {
                    fs / p0
                } else {
                    x0 + 1 + (fs - (x0 + 1) * p0)
                };
                let fl = if val <= x0 {
                    p0 * val
                } else {
                    (val - 1 - x0) + (x0 + 1) * p0
                };
                let fh = if val <= x0 {
                    p0 * (val + 1)
                } else {
                    (val - x0) + (x0 + 1) * p0
                };
                dec.update(fl as u32, fh as u32, ft as u32)?;
                val
            } else if b0 > 1 || stereo {
                dec.decode_uint((qn + 1) as u32)? as i32
            } else {
                let ft = ((qn >> 1) + 1) * ((qn >> 1) + 1);
                let fm = dec.decode_cumulative(ft as u32)? as i32;
                let (val, fs, fl) = if fm < (((qn >> 1) * ((qn >> 1) + 1)) >> 1) {
                    let v = (isqrt32(8 * fm as u32 + 1) as i32 - 1) >> 1;
                    (v, v + 1, (v * (v + 1)) >> 1)
                } else {
                    let v = (2 * (qn + 1) - isqrt32(8 * (ft - fm - 1) as u32 + 1) as i32) >> 1;
                    (v, qn + 1 - v, ft - (((qn + 1 - v) * (qn + 2 - v)) >> 1))
                };
                dec.update(fl as u32, (fl + fs) as u32, ft as u32)?;
                val
            };
            raw_itheta * 16384 / qn
        } else {
            if stereo && b > (2 << BITRES) && *remaining_bits > (2 << BITRES) {
                inv = dec.decode_bit_logp(2)?;
            }
            0
        };

        let qalloc = dec.tell_frac() as i32 - tell;
        b -= qalloc;
        let orig_fill = fill;

        let (imid, iside, mut delta) = if itheta == 0 {
            fill &= (1u32 << blocks) - 1;
            (32767, 0, -16384)
        } else if itheta == 16384 {
            fill &= ((1u32 << blocks) - 1) << blocks;
            (0, 32767, 16384)
        } else {
            let im = bitexact_cos(itheta);
            let is = bitexact_cos(16384 - itheta);
            let d = frac_mul16((n as i32 - 1) << 7, bitexact_log2tan(is, im));
            (im, is, d)
        };
        mid = f64::from(imid) / 32768.0;
        let side = f64::from(iside) / 32768.0;

        if n == 2 && stereo {
            let yv = y.as_deref_mut().expect("stereo has Y");
            let sbits = if itheta != 0 && itheta != 16384 {
                1 << BITRES
            } else {
                0
            };
            let mbits = b - sbits;
            let swap = itheta > 8192;
            *remaining_bits -= qalloc + sbits;
            let sign = if sbits > 0 {
                if dec.decode_raw_bits(1)? != 0 {
                    -1.0
                } else {
                    1.0
                }
            } else {
                1.0
            };
            if swap {
                cm = quant_band_decode(
                    band,
                    yv,
                    None,
                    mbits,
                    spread,
                    blocks,
                    intensity,
                    tf_change,
                    lowband_slice,
                    dec,
                    remaining_bits,
                    lm,
                    lowband_out.as_deref_mut(),
                    level,
                    seed,
                    gain,
                    orig_fill,
                )?;
                x[0] = -sign * yv[1];
                x[1] = sign * yv[0];
            } else {
                cm = quant_band_decode(
                    band,
                    x,
                    None,
                    mbits,
                    spread,
                    blocks,
                    intensity,
                    tf_change,
                    lowband_slice,
                    dec,
                    remaining_bits,
                    lm,
                    lowband_out.as_deref_mut(),
                    level,
                    seed,
                    gain,
                    orig_fill,
                )?;
                yv[0] = -sign * x[1];
                yv[1] = sign * x[0];
            }
            x[0] *= mid;
            x[1] *= mid;
            yv[0] *= side;
            yv[1] *= side;
            let t0 = x[0];
            x[0] = t0 - yv[0];
            yv[0] += t0;
            let t1 = x[1];
            x[1] = t1 - yv[1];
            yv[1] += t1;
        } else {
            if b0 > 1 && !stereo && (itheta & 0x3fff) != 0 {
                if itheta > 8192 {
                    delta -= delta >> (4 - lm);
                } else {
                    delta = (delta + ((n as i32) << BITRES >> (5 - lm))).min(0);
                }
            }
            let mut mbits = ((b - delta) / 2).clamp(0, b);
            let mut sbits = b - mbits;
            *remaining_bits -= qalloc;

            let next_lowband2 = if !stereo {
                lowband_slice.map(|lb| &lb[n..])
            } else {
                None
            };
            let next_level = if stereo { level } else { level + 1 };
            let shift_cm = if stereo { 0 } else { b0 >> 1 };
            let gain_m = if stereo { 1.0 } else { gain * mid };
            let gain_s = gain * side;

            let (x_part, y_part): (&mut [f64], &mut [f64]) = if stereo {
                (x, y.as_deref_mut().expect("stereo has Y"))
            } else {
                x.split_at_mut(n)
            };

            let rebalance_start = *remaining_bits;
            if mbits >= sbits {
                cm = quant_band_decode(
                    band,
                    x_part,
                    None,
                    mbits,
                    spread,
                    blocks,
                    intensity,
                    tf_change,
                    lowband_slice,
                    dec,
                    remaining_bits,
                    lm,
                    if stereo {
                        lowband_out.as_deref_mut()
                    } else {
                        None
                    },
                    next_level,
                    seed,
                    gain_m,
                    fill,
                )?;
                let rebalance = mbits - (rebalance_start - *remaining_bits);
                if rebalance > (3 << BITRES) && itheta != 0 {
                    sbits += rebalance - (3 << BITRES);
                }
                let cm2 = quant_band_decode(
                    band,
                    y_part,
                    None,
                    sbits,
                    spread,
                    blocks,
                    intensity,
                    tf_change,
                    next_lowband2,
                    dec,
                    remaining_bits,
                    lm,
                    None,
                    next_level,
                    seed,
                    gain_s,
                    fill >> blocks,
                )?;
                cm |= cm2 << shift_cm;
            } else {
                let cm2 = quant_band_decode(
                    band,
                    y_part,
                    None,
                    sbits,
                    spread,
                    blocks,
                    intensity,
                    tf_change,
                    next_lowband2,
                    dec,
                    remaining_bits,
                    lm,
                    None,
                    next_level,
                    seed,
                    gain_s,
                    fill >> blocks,
                )?;
                cm = cm2 << shift_cm;
                let rebalance = sbits - (rebalance_start - *remaining_bits);
                if rebalance > (3 << BITRES) && itheta != 16384 {
                    mbits += rebalance - (3 << BITRES);
                }
                cm |= quant_band_decode(
                    band,
                    x_part,
                    None,
                    mbits,
                    spread,
                    blocks,
                    intensity,
                    tf_change,
                    lowband_slice,
                    dec,
                    remaining_bits,
                    lm,
                    if stereo {
                        lowband_out.as_deref_mut()
                    } else {
                        None
                    },
                    next_level,
                    seed,
                    gain_m,
                    fill,
                )?;
            }
        }
    } else {
        // Unsplit leaf.
        let mut q = bits2pulses(band, lm, b);
        let mut curr_bits = pulses2bits(band, lm, q);
        *remaining_bits -= curr_bits;
        while *remaining_bits < 0 && q > 0 {
            *remaining_bits += curr_bits;
            q -= 1;
            curr_bits = pulses2bits(band, lm, q);
            *remaining_bits -= curr_bits;
        }
        if q != 0 {
            let k = get_pulses(q);
            let iy = pvq::decode_pulses(dec, n, k)?;
            let ryy: f64 = iy.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let g = gain / ryy.sqrt();
            for (dst, &src) in x.iter_mut().zip(&iy) {
                *dst = f64::from(src) * g;
            }
            exp_rotation(x, blocks, k, spread);
            let width = n / blocks;
            let mut mask = 0u32;
            for (blk, chunk) in iy.chunks_exact(width).enumerate() {
                if chunk.iter().any(|&v| v != 0) {
                    mask |= 1u32 << blk;
                }
            }
            cm = mask;
        } else {
            let cm_mask = (1u32 << blocks) - 1;
            fill &= cm_mask;
            if fill == 0 {
                x.fill(0.0);
            } else {
                if let Some(lb) = lowband_slice {
                    for (dst, &src) in x.iter_mut().zip(&lb[..n]) {
                        *seed = celt_lcg_rand(*seed);
                        let delta = if (*seed & 0x8000) != 0 {
                            1.0 / 256.0
                        } else {
                            -1.0 / 256.0
                        };
                        *dst = src + delta;
                    }
                    cm = fill;
                } else {
                    for dst in x.iter_mut() {
                        *seed = celt_lcg_rand(*seed);
                        *dst = f64::from((*seed as i32) >> 20);
                    }
                    cm = cm_mask;
                }
                renormalise_vector(x, gain);
            }
        }
    }

    // Resynthesis post-processing.
    if stereo {
        let yv = y.expect("stereo has Y");
        if n != 2 {
            stereo_merge(x, yv, mid);
        }
        if inv {
            for v in yv.iter_mut() {
                *v = -*v;
            }
        }
    } else if level == 0 {
        if b0 > 1 {
            interleave_hadamard(x, n_b >> recombine, b0 << recombine, long_blocks);
        }
        let mut cur_nb = n_b0;
        let mut cur_b = b0;
        for _ in 0..time_divide {
            cur_b >>= 1;
            cur_nb <<= 1;
            cm |= cm >> cur_b;
            haar1(x, cur_nb, cur_b);
        }
        for k in 0..recombine {
            cm = BIT_DEINTERLEAVE_TABLE[(cm & 0xf) as usize];
            haar1(x, n0 >> k, 1 << k);
        }
        cur_b <<= recombine;
        if let Some(out) = lowband_out {
            let scale = (n0 as f64).sqrt();
            for (dst, &src) in out.iter_mut().zip(x.iter()) {
                *dst = scale * src;
            }
        }
        cm &= (1u32 << cur_b) - 1;
    }

    Ok(cm)
}

#[allow(clippy::too_many_arguments)]
fn quant_all_bands_decode(
    start: usize,
    end: usize,
    x_left: &mut [f64],
    mut x_right: Option<&mut [f64]>,
    collapse_masks: &mut [u8],
    pulses: &[i32; BAND_COUNT],
    short_blocks: bool,
    spread: u8,
    mut dual_stereo: bool,
    intensity: usize,
    tf_res: &[i8; BAND_COUNT],
    total_bits: i32,
    mut balance: i32,
    dec: &mut RangeDecoder<'_>,
    lm: usize,
    coded_bands: usize,
    seed: &mut u32,
) -> Result<(), OpusError> {
    let m = 1usize << lm;
    let b_blocks = if short_blocks { m } else { 1 };
    let c = if x_right.is_some() { 2 } else { 1 };
    let total_bins = m * EBANDS[BAND_COUNT];
    let mut norm = vec![0.0f64; total_bins];
    let mut norm2 = vec![0.0f64; if c == 2 { total_bins } else { 0 }];

    let mut lowband_offset = 0usize;
    let mut update_lowband = true;

    for i in start..end {
        let start_bin = m * EBANDS[i];
        let n = m * (EBANDS[i + 1] - EBANDS[i]);
        let tell = dec.tell_frac() as i32;
        if i != start {
            balance -= tell;
        }
        let mut remaining_bits = total_bits - tell - 1;
        let b = if i < coded_bands {
            let curr_balance = balance / (coded_bands - i).min(3) as i32;
            (pulses[i] + curr_balance)
                .min(remaining_bits + 1)
                .clamp(0, 16383)
        } else {
            0
        };

        // RFC 8251 Section 9: allow folding on band start+1 in hybrid mode.
        if (m * EBANDS[i] >= m * EBANDS[start] + n || i == start + 1)
            && (update_lowband || lowband_offset == 0)
        {
            lowband_offset = i;
        }

        if i == start + 1 {
            let n1 = m * (EBANDS[start + 1] - EBANDS[start]);
            let n2 = m * (EBANDS[start + 2] - EBANDS[start + 1]);
            if n2 > n1 {
                let offset = m * EBANDS[start];
                let src_start = offset + 2 * n1 - n2;
                let dst_start = offset + n1;
                let count = n2 - n1;
                norm.copy_within(src_start..src_start + count, dst_start);
                if c == 2 {
                    norm2.copy_within(src_start..src_start + count, dst_start);
                }
            }
        }

        let tf_change = i32::from(tf_res[i]);
        let mut effective_lowband: Option<usize> = None;
        let (mut x_cm, mut y_cm): (u32, u32);
        if lowband_offset != 0 && (spread != 3 || b_blocks > 1 || tf_change < 0) {
            let eff = (m * EBANDS[lowband_offset])
                .saturating_sub(n)
                .max(m * EBANDS[start]);
            effective_lowband = Some(eff);
            let mut fold_start = lowband_offset;
            while fold_start > 0 {
                fold_start -= 1;
                if m * EBANDS[fold_start] <= eff {
                    break;
                }
            }
            let mut fold_end = lowband_offset - 1;
            while fold_end + 1 < i && m * EBANDS[fold_end + 1] < eff + n {
                fold_end += 1;
            }
            fold_end = (fold_end + 1).min(i);
            x_cm = 0;
            y_cm = 0;
            for fold_i in fold_start..fold_end {
                x_cm |= u32::from(collapse_masks[fold_i * c]);
                y_cm |= u32::from(collapse_masks[fold_i * c + c - 1]);
            }
        } else {
            x_cm = (1u32 << b_blocks) - 1;
            y_cm = x_cm;
        }

        if dual_stereo && i == intensity {
            dual_stereo = false;
            for j in m * EBANDS[start]..m * EBANDS[i] {
                norm[j] = 0.5 * (norm[j] + norm2[j]);
            }
        }

        let mut band_out_l = vec![0.0; n];
        let mut band_out_r = vec![0.0; if dual_stereo { n } else { 0 }];

        if dual_stereo {
            let lb_l = effective_lowband.map(|off| &norm[off..off + n]);
            let lb_r = effective_lowband.map(|off| &norm2[off..off + n]);
            x_cm = quant_band_decode(
                i,
                &mut x_left[start_bin..start_bin + n],
                None,
                b / 2,
                spread,
                b_blocks,
                intensity,
                tf_change,
                lb_l,
                dec,
                &mut remaining_bits,
                lm as i32,
                Some(&mut band_out_l),
                0,
                seed,
                1.0,
                x_cm,
            )?;
            let yr = x_right.as_deref_mut().expect("dual stereo requires right");
            y_cm = quant_band_decode(
                i,
                &mut yr[start_bin..start_bin + n],
                None,
                b / 2,
                spread,
                b_blocks,
                intensity,
                tf_change,
                lb_r,
                dec,
                &mut remaining_bits,
                lm as i32,
                Some(&mut band_out_r),
                0,
                seed,
                1.0,
                y_cm,
            )?;
            norm[start_bin..start_bin + n].copy_from_slice(&band_out_l);
            norm2[start_bin..start_bin + n].copy_from_slice(&band_out_r);
        } else {
            let lb_l = effective_lowband.map(|off| &norm[off..off + n]);
            let y_slice = x_right
                .as_deref_mut()
                .map(|yr| &mut yr[start_bin..start_bin + n]);
            x_cm = quant_band_decode(
                i,
                &mut x_left[start_bin..start_bin + n],
                y_slice,
                b,
                spread,
                b_blocks,
                intensity,
                tf_change,
                lb_l,
                dec,
                &mut remaining_bits,
                lm as i32,
                Some(&mut band_out_l),
                0,
                seed,
                1.0,
                x_cm | y_cm,
            )?;
            y_cm = x_cm;
            norm[start_bin..start_bin + n].copy_from_slice(&band_out_l);
        }

        collapse_masks[i * c] = x_cm as u8;
        collapse_masks[i * c + c - 1] = y_cm as u8;
        balance += pulses[i] + tell;
        update_lowband = b > ((n as i32) << BITRES);
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn apply_anti_collapse(
    x: &mut [Vec<f64>; 2],
    collapse_masks: &[u8],
    lm: usize,
    c: usize,
    start: usize,
    end: usize,
    old_band_e: &[[f64; BAND_COUNT]; 2],
    old_log_e: &[[f64; BAND_COUNT]; 2],
    old_log_e2: &[[f64; BAND_COUNT]; 2],
    pulses: &[i32; BAND_COUNT],
    mut seed: u32,
) {
    let m = 1usize << lm;
    for i in start..end {
        let n0 = EBANDS[i + 1] - EBANDS[i];
        let depth = (1 + pulses[i]) / ((n0 << lm) as i32);
        let thresh = 0.5 * (-0.125 * f64::from(depth)).exp2();
        let sqrt_1 = 1.0 / ((n0 << lm) as f64).sqrt();
        for ch in 0..c {
            let mut prev1 = old_log_e[ch][i];
            let mut prev2 = old_log_e2[ch][i];
            if c == 1 {
                prev1 = prev1.max(old_log_e[1][i]);
                prev2 = prev2.max(old_log_e2[1][i]);
            }
            let ediff = (old_band_e[ch][i] - prev1.min(prev2)).max(0.0);
            let mut r = 2.0 * (-ediff).exp2();
            if lm == 3 {
                r *= std::f64::consts::SQRT_2;
            }
            r = r.min(thresh) * sqrt_1;
            let base = EBANDS[i] << lm;
            let mut renormalize = false;
            for k in 0..m {
                if (collapse_masks[i * c + ch] & (1u8 << k)) == 0 {
                    for j in 0..n0 {
                        seed = celt_lcg_rand(seed);
                        x[ch][base + (j << lm) + k] = if (seed & 0x8000) != 0 { r } else { -r };
                    }
                    renormalize = true;
                }
            }
            if renormalize {
                renormalise_vector(&mut x[ch][base..base + (n0 << lm)], 1.0);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct CombFilterParams {
    t0: usize,
    t1: usize,
    g0: f64,
    g1: f64,
    tapset0: u8,
    tapset1: u8,
}

fn comb_filter(
    buf: &mut [f64],
    base: usize,
    n: usize,
    p: CombFilterParams,
    window: &[f64; OVERLAP],
) {
    let g00 = p.g0 * COMB_GAINS[usize::from(p.tapset0)][0];
    let g01 = p.g0 * COMB_GAINS[usize::from(p.tapset0)][1];
    let g02 = p.g0 * COMB_GAINS[usize::from(p.tapset0)][2];
    let g10 = p.g1 * COMB_GAINS[usize::from(p.tapset1)][0];
    let g11 = p.g1 * COMB_GAINS[usize::from(p.tapset1)][1];
    let g12 = p.g1 * COMB_GAINS[usize::from(p.tapset1)][2];

    let ov = OVERLAP.min(n);
    for (i, &w) in window.iter().enumerate().take(ov) {
        let f = w * w;
        let f0 = 1.0 - f;
        let idx = base + i;
        let val = buf[idx]
            + (f0 * g00) * buf[idx - p.t0]
            + (f0 * g01) * (buf[idx - p.t0 - 1] + buf[idx - p.t0 + 1])
            + (f0 * g02) * (buf[idx - p.t0 - 2] + buf[idx - p.t0 + 2])
            + (f * g10) * buf[idx - p.t1]
            + (f * g11) * (buf[idx - p.t1 - 1] + buf[idx - p.t1 + 1])
            + (f * g12) * (buf[idx - p.t1 - 2] + buf[idx - p.t1 + 2]);
        buf[idx] = val;
    }
    for i in ov..n {
        let idx = base + i;
        let val = buf[idx]
            + g10 * buf[idx - p.t1]
            + g11 * (buf[idx - p.t1 - 1] + buf[idx - p.t1 + 1])
            + g12 * (buf[idx - p.t1 - 2] + buf[idx - p.t1 + 2]);
        buf[idx] = val;
    }
}

/// Stateful CELT decoder supporting 2.5, 5, 10, and 20 ms frames at 8/12/16/24/48 kHz.
#[derive(Debug, Clone)]
pub struct CeltDecoder {
    downsample: usize,
    output_channels: usize,
    decode_mem: [Vec<f64>; 2],
    old_band_e: [[f64; BAND_COUNT]; 2],
    old_log_e: [[f64; BAND_COUNT]; 2],
    old_log_e2: [[f64; BAND_COUNT]; 2],
    background_log_e: [[f64; BAND_COUNT]; 2],
    deemph_mem: [f64; 2],
    postfilter_period: usize,
    postfilter_period_old: usize,
    postfilter_gain: f64,
    postfilter_gain_old: f64,
    postfilter_tapset: u8,
    postfilter_tapset_old: u8,
    rng: u32,
    loss_count: u32,
    window: [f64; OVERLAP],
}

impl CeltDecoder {
    /// Creates a new CELT decoder for the given output rate (8/12/16/24/48 kHz)
    /// and channel count (1 or 2).
    pub fn new(output_rate: u32, output_channels: usize) -> Result<Self, OpusError> {
        if !matches!(output_rate, 8_000 | 12_000 | 16_000 | 24_000 | 48_000) {
            return Err(OpusError::Malformed(
                "CELT output rate must be 8, 12, 16, 24, or 48 kHz",
            ));
        }
        if output_channels != 1 && output_channels != 2 {
            return Err(OpusError::Malformed("CELT output must be mono or stereo"));
        }
        let mut window = [0.0; OVERLAP];
        for (i, w) in window.iter_mut().enumerate() {
            *w = mdct::overlap_window(i).unwrap_or(0.0);
        }
        let mut dec = Self {
            downsample: (48_000 / output_rate) as usize,
            output_channels,
            decode_mem: [
                vec![0.0; DECODE_BUFFER_SIZE + OVERLAP],
                vec![0.0; DECODE_BUFFER_SIZE + OVERLAP],
            ],
            old_band_e: [[0.0; BAND_COUNT]; 2],
            old_log_e: [[-28.0; BAND_COUNT]; 2],
            old_log_e2: [[-28.0; BAND_COUNT]; 2],
            background_log_e: [[0.0; BAND_COUNT]; 2],
            deemph_mem: [0.0; 2],
            postfilter_period: COMBFILTER_MINPERIOD,
            postfilter_period_old: COMBFILTER_MINPERIOD,
            postfilter_gain: 0.0,
            postfilter_gain_old: 0.0,
            postfilter_tapset: 0,
            postfilter_tapset_old: 0,
            rng: 0,
            loss_count: 0,
            window,
        };
        dec.reset();
        Ok(dec)
    }

    /// Resets all synthesis, energy, overlap, and post-filter state.
    pub fn reset(&mut self) {
        for mem in &mut self.decode_mem {
            mem.fill(0.0);
        }
        self.old_band_e = [[0.0; BAND_COUNT]; 2];
        self.old_log_e = [[-28.0; BAND_COUNT]; 2];
        self.old_log_e2 = [[-28.0; BAND_COUNT]; 2];
        self.background_log_e = [[0.0; BAND_COUNT]; 2];
        self.deemph_mem = [0.0; 2];
        self.postfilter_period = COMBFILTER_MINPERIOD;
        self.postfilter_period_old = COMBFILTER_MINPERIOD;
        self.postfilter_gain = 0.0;
        self.postfilter_gain_old = 0.0;
        self.postfilter_tapset = 0;
        self.postfilter_tapset_old = 0;
        self.rng = 0;
        self.loss_count = 0;
    }

    /// Decodes one CELT frame from an existing [`RangeDecoder`] into interleaved
    /// floating-point samples scaled to `[-32768.0, 32767.0]`.
    ///
    /// Returns the number of samples per channel written (`frame_size_48k / downsample`).
    #[allow(clippy::too_many_arguments)]
    pub fn decode_frame_with_ec(
        &mut self,
        dec: &mut RangeDecoder<'_>,
        frame_bytes: usize,
        frame_size: CeltFrameSize,
        start_band: usize,
        end_band: usize,
        stream_channels: usize,
        out_pcm: &mut [f64],
    ) -> Result<usize, OpusError> {
        if frame_bytes > MAX_FRAME_BYTES
            || !(1..=2).contains(&stream_channels)
            || start_band >= end_band
            || end_band > BAND_COUNT
        {
            return Err(OpusError::Malformed("invalid CELT frame parameters"));
        }
        let lm = frame_size.lm() as usize;
        let m = 1usize << lm;
        let n = frame_size.samples();
        let out_samples = n / self.downsample;
        if out_pcm.len() < out_samples * self.output_channels {
            return Err(OpusError::OutputTooSmall {
                needed: out_samples * self.output_channels,
                available: out_pcm.len(),
            });
        }

        if frame_bytes <= 1 {
            return self.conceal_frame(frame_size, start_band, end_band, out_pcm);
        }

        let c = stream_channels;
        if c == 1 {
            for i in 0..BAND_COUNT {
                self.old_band_e[0][i] = self.old_band_e[0][i].max(self.old_band_e[1][i]);
            }
        }

        let total_bits_i32 = (frame_bytes * 8) as i32;
        let mut tell = dec.tell() as i32;
        let silence = if tell >= total_bits_i32 {
            true
        } else if tell == 1 {
            dec.decode_bit_logp(15)?
        } else {
            false
        };
        if silence {
            let delta = (total_bits_i32 - dec.tell() as i32).max(0) as u32;
            dec.advance_nbits_total(delta);
            tell = total_bits_i32;
        }

        let mut postfilter_gain = 0.0;
        let mut postfilter_pitch = 0usize;
        let mut postfilter_tapset = 0u8;
        if start_band == 0 && tell + 16 <= total_bits_i32 {
            if dec.decode_bit_logp(1)? {
                let octave = dec.decode_uint(6)?;
                postfilter_pitch = ((16 << octave) + dec.decode_raw_bits(4 + octave)? - 1) as usize;
                let qg = dec.decode_raw_bits(3)?;
                if (dec.tell() as i32) + 2 <= total_bits_i32 {
                    postfilter_tapset = dec.decode_icdf(&[2, 1, 0], 2)?;
                }
                postfilter_gain = 0.09375 * f64::from(qg + 1);
            }
            tell = dec.tell() as i32;
        }

        let is_transient = if lm > 0 && tell + 3 <= total_bits_i32 {
            let flag = dec.decode_bit_logp(3)?;
            tell = dec.tell() as i32;
            flag
        } else {
            false
        };

        let intra = tell + 3 <= total_bits_i32 && dec.decode_bit_logp(3)?;

        // Coarse energy.
        let mut prev_e = [[0.0; 2]; BAND_COUNT];
        for i in 0..BAND_COUNT {
            prev_e[i][0] = self.old_band_e[0][i];
            prev_e[i][1] = self.old_band_e[1][i];
        }
        let coarse = energy::decode_coarse(
            dec,
            frame_size,
            frame_bytes,
            intra,
            c,
            start_band..end_band,
            &prev_e,
        )?;
        for i in start_band..end_band {
            for ch in 0..c {
                self.old_band_e[ch][i] = coarse.bands[i].log_gains[ch];
            }
        }

        // Time-frequency resolution & spread.
        let tf_spread = header::decode_tf_and_spread(
            dec,
            frame_size,
            frame_bytes,
            start_band,
            end_band,
            is_transient,
        )?;

        // Dynamic allocation (band boosts) & trim.
        let cap = init_caps(lm, c);
        let mut dynalloc_logp = 6u32;
        let mut total_bits_q3 = (frame_bytes as i32) << (3 + BITRES);
        let mut tell_frac = dec.tell_frac() as i32;
        let mut offsets = [0i32; BAND_COUNT];
        for i in start_band..end_band {
            let width = (c * (EBANDS[i + 1] - EBANDS[i])) << lm;
            let quanta = ((width as i32) << BITRES).min((6 << BITRES).max(width as i32));
            let mut loop_logp = dynalloc_logp;
            let mut boost = 0i32;
            while tell_frac + ((loop_logp as i32) << BITRES) < total_bits_q3 && boost < cap[i] {
                let flag = dec.decode_bit_logp(loop_logp)?;
                tell_frac = dec.tell_frac() as i32;
                if !flag {
                    break;
                }
                boost += quanta;
                total_bits_q3 -= quanta;
                loop_logp = 1;
            }
            offsets[i] = boost;
            if boost > 0 {
                dynalloc_logp = dynalloc_logp.saturating_sub(1).max(2);
            }
        }

        let alloc_trim = if tell_frac + (6 << BITRES) <= total_bits_q3 {
            i32::from(dec.decode_icdf(&[126, 124, 119, 109, 87, 41, 19, 9, 4, 2, 0], 7)?)
        } else {
            5
        };

        let mut bits = ((frame_bytes as i32 * 8) << BITRES) - dec.tell_frac() as i32 - 1;
        let anti_collapse_rsv = if is_transient && lm >= 2 && bits >= ((lm as i32 + 2) << BITRES) {
            1 << BITRES
        } else {
            0
        };
        bits -= anti_collapse_rsv;

        let alloc = compute_allocation_decode(
            start_band, end_band, &offsets, &cap, alloc_trim, bits, c, lm, dec,
        )?;

        // Fine energy.
        let mut energy_bands = [EnergyBand {
            log_gains: [0.0; 2],
            fine_bits: 0,
            low_priority: false,
        }; BAND_COUNT];
        for i in start_band..end_band {
            energy_bands[i] = EnergyBand {
                log_gains: [self.old_band_e[0][i], self.old_band_e[1][i]],
                fine_bits: alloc.ebits[i] as u8,
                low_priority: alloc.fine_priority[i],
            };
        }
        let avail_fine = (frame_bytes as u32 * 8).saturating_sub(dec.tell());
        let fine_slice = &mut energy_bands[start_band..end_band];
        // Consume allocated fine bits directly; raw bits zero-fill if exhausted.
        for band in fine_slice.iter_mut() {
            if band.fine_bits > 0 {
                for ch in 0..c {
                    let val = dec.decode_raw_bits(u32::from(band.fine_bits))?;
                    band.log_gains[ch] += energy::fine_delta(band.fine_bits, val)?;
                }
            }
        }
        let _ = avail_fine;

        // Band shapes.
        let mut x = [vec![0.0; n], vec![0.0; n]];
        let mut collapse_masks = [0u8; 2 * BAND_COUNT];
        let (x_l, x_r) = x.split_at_mut(1);
        quant_all_bands_decode(
            start_band,
            end_band,
            &mut x_l[0],
            if c == 2 { Some(&mut x_r[0]) } else { None },
            &mut collapse_masks,
            &alloc.pulses,
            is_transient,
            tf_spread.spread,
            alloc.dual_stereo,
            alloc.intensity,
            &tf_spread.changes,
            (frame_bytes as i32) * (8 << BITRES) - anti_collapse_rsv,
            alloc.balance,
            dec,
            lm,
            alloc.coded_bands,
            &mut self.rng,
        )?;

        let anti_collapse_on = if anti_collapse_rsv > 0 {
            dec.decode_raw_bits(1)? != 0
        } else {
            false
        };

        // Final fine energy refinement.
        let rem_bits = (frame_bytes as i32 * 8 - dec.tell() as i32).max(0) as u32;
        energy::decode_final(
            dec,
            &mut energy_bands[start_band..end_band],
            c,
            rem_bits,
            MAX_FINE_BITS as u8,
        )?;
        for i in start_band..end_band {
            for ch in 0..c {
                self.old_band_e[ch][i] = energy_bands[i].log_gains[ch];
            }
        }

        if anti_collapse_on {
            apply_anti_collapse(
                &mut x,
                &collapse_masks,
                lm,
                c,
                start_band,
                end_band,
                &self.old_band_e,
                &self.old_log_e,
                &self.old_log_e2,
                &alloc.pulses,
                self.rng,
            );
        }

        // Convert log energies to linear amplitudes (RFC 8251 §8 cap at 32).
        let mut band_e = [[0.0; BAND_COUNT]; 2];
        if silence {
            for band_e in self.old_band_e.iter_mut().take(c) {
                band_e.fill(-28.0);
            }
        } else {
            for ch in 0..c {
                for i in start_band..end_band {
                    band_e[ch][i] = energy::linear_amplitude(i, self.old_band_e[ch][i])?;
                }
            }
        }

        // Denormalise bands.
        let mut freq = [vec![0.0; n], vec![0.0; n]];
        let bound = (m * EBANDS[end_band]).min(if self.downsample != 1 {
            n / self.downsample
        } else {
            n
        });
        for ch in 0..c {
            for i in start_band..end_band {
                let g = band_e[ch][i];
                let b_start = m * EBANDS[i];
                let b_end = (m * EBANDS[i + 1]).min(bound);
                for j in b_start..b_end {
                    freq[ch][j] = x[ch][j] * g;
                }
            }
        }

        self.synthesize_and_output(
            frame_size,
            is_transient,
            c,
            &mut freq,
            postfilter_pitch,
            postfilter_gain,
            postfilter_tapset,
            out_pcm,
        )?;

        if c == 1 {
            self.old_band_e[1] = self.old_band_e[0];
        }
        if !is_transient {
            self.old_log_e2 = self.old_log_e;
            self.old_log_e = self.old_band_e;
            for ch in 0..2 {
                for i in 0..BAND_COUNT {
                    self.background_log_e[ch][i] = (self.background_log_e[ch][i]
                        + m as f64 * 0.001)
                        .min(self.old_band_e[ch][i]);
                }
            }
        } else {
            for ch in 0..2 {
                for i in 0..BAND_COUNT {
                    self.old_log_e[ch][i] = self.old_log_e[ch][i].min(self.old_band_e[ch][i]);
                }
            }
        }
        for ch in 0..2 {
            for i in 0..start_band {
                self.old_band_e[ch][i] = 0.0;
                self.old_log_e[ch][i] = -28.0;
                self.old_log_e2[ch][i] = -28.0;
            }
            for i in end_band..BAND_COUNT {
                self.old_band_e[ch][i] = 0.0;
                self.old_log_e[ch][i] = -28.0;
                self.old_log_e2[ch][i] = -28.0;
            }
        }
        self.rng = dec.range();
        self.loss_count = 0;

        Ok(out_samples)
    }

    /// Conceals a lost CELT frame using energy-decaying noise synthesis.
    pub fn conceal_frame(
        &mut self,
        frame_size: CeltFrameSize,
        start_band: usize,
        end_band: usize,
        out_pcm: &mut [f64],
    ) -> Result<usize, OpusError> {
        let lm = frame_size.lm() as usize;
        let m = 1usize << lm;
        let n = frame_size.samples();
        let out_samples = n / self.downsample;
        if out_pcm.len() < out_samples * self.output_channels {
            return Err(OpusError::OutputTooSmall {
                needed: out_samples * self.output_channels,
                available: out_pcm.len(),
            });
        }
        let cc = self.output_channels;
        let decay = if self.loss_count == 0 { 0.5 } else { 1.5 };
        for band_e in self.old_band_e.iter_mut().take(cc) {
            for e in band_e.iter_mut() {
                *e = (*e - decay).max(-28.0);
            }
        }
        let mut freq = [vec![0.0; n], vec![0.0; n]];
        let bound = (m * EBANDS[end_band]).min(if self.downsample != 1 {
            n / self.downsample
        } else {
            n
        });
        for ch in 0..cc {
            for i in start_band..end_band {
                let b_start = m * EBANDS[i];
                let b_end = (m * EBANDS[i + 1]).min(bound);
                let len = b_end.saturating_sub(b_start);
                if len == 0 {
                    continue;
                }
                let mut band_x = vec![0.0; len];
                for v in &mut band_x {
                    self.rng = celt_lcg_rand(self.rng);
                    *v = f64::from((self.rng as i32) >> 20);
                }
                renormalise_vector(&mut band_x, 1.0);
                let g = energy::linear_amplitude(i, self.old_band_e[ch][i])?;
                for (dst, &src) in freq[ch][b_start..b_end].iter_mut().zip(&band_x) {
                    *dst = src * g;
                }
            }
        }

        self.synthesize_and_output(frame_size, false, cc, &mut freq, 0, 0.0, 0, out_pcm)?;
        self.loss_count = self.loss_count.saturating_add(1);
        Ok(out_samples)
    }

    #[allow(clippy::too_many_arguments)]
    fn synthesize_and_output(
        &mut self,
        frame_size: CeltFrameSize,
        is_transient: bool,
        stream_channels: usize,
        freq: &mut [Vec<f64>; 2],
        postfilter_pitch: usize,
        postfilter_gain: f64,
        postfilter_tapset: u8,
        out_pcm: &mut [f64],
    ) -> Result<(), OpusError> {
        let lm = frame_size.lm() as usize;
        let n = frame_size.samples();
        let cc = self.output_channels;

        if cc == 2 && stream_channels == 1 {
            let (f0, f1) = freq.split_at_mut(1);
            f1[0].copy_from_slice(&f0[0]);
        } else if cc == 1 && stream_channels == 2 {
            let (f0, f1) = freq.split_at_mut(1);
            for (l, &r) in f0[0].iter_mut().zip(&f1[0]) {
                *l = 0.5 * (*l + r);
            }
        }

        // Shift decode_mem left by N samples.
        for mem in self.decode_mem.iter_mut().take(cc) {
            mem.copy_within(n..DECODE_BUFFER_SIZE, 0);
        }

        let out_syn_base = DECODE_BUFFER_SIZE - n;
        let overlap_base = DECODE_BUFFER_SIZE;

        // Compute inverse MDCTs and overlap-add into decode_mem.
        for ch in 0..cc {
            let mut x_buf = vec![0.0f64; n + OVERLAP];
            if is_transient {
                let blocks = 1usize << lm;
                let mut short_in = [0.0f64; SHORT_MDCT_SIZE];
                for b in 0..blocks {
                    for (k, slot) in short_in.iter_mut().enumerate() {
                        *slot = freq[ch][k * blocks + b];
                    }
                    let time = mdct::inverse_fast(CeltFrameSize::Samples120, &short_in, 1.0)?;
                    for i in 0..SHORT_MDCT_SIZE + OVERLAP {
                        let w = if i < OVERLAP {
                            self.window[i]
                        } else {
                            self.window[SHORT_MDCT_SIZE + OVERLAP - 1 - i]
                        };
                        x_buf[b * SHORT_MDCT_SIZE + i] += time[i] * w;
                    }
                }
            } else {
                let time = mdct::inverse_fast(frame_size, &freq[ch], 1.0)?;
                let pad = (n - OVERLAP) / 2;
                for i in 0..n + OVERLAP {
                    let w = if i < OVERLAP {
                        self.window[i]
                    } else if i >= n {
                        self.window[n + OVERLAP - 1 - i]
                    } else {
                        1.0
                    };
                    x_buf[i] = time[pad + i] * w;
                }
            }
            for j in 0..OVERLAP {
                self.decode_mem[ch][out_syn_base + j] =
                    x_buf[j] + self.decode_mem[ch][overlap_base + j];
            }
            self.decode_mem[ch][(OVERLAP + out_syn_base)..(n + out_syn_base)]
                .copy_from_slice(&x_buf[OVERLAP..n]);
            self.decode_mem[ch][overlap_base..(OVERLAP + overlap_base)]
                .copy_from_slice(&x_buf[n..(OVERLAP + n)]);
        }

        // Pitch post-filter (comb filter).
        self.postfilter_period = self.postfilter_period.max(COMBFILTER_MINPERIOD);
        self.postfilter_period_old = self.postfilter_period_old.max(COMBFILTER_MINPERIOD);
        let pitch_clamped = postfilter_pitch.clamp(COMBFILTER_MINPERIOD, MAX_PERIOD);
        let first_comb = CombFilterParams {
            t0: self.postfilter_period_old,
            t1: self.postfilter_period,
            g0: self.postfilter_gain_old,
            g1: self.postfilter_gain,
            tapset0: self.postfilter_tapset_old,
            tapset1: self.postfilter_tapset,
        };
        let second_comb = CombFilterParams {
            t0: self.postfilter_period,
            t1: pitch_clamped,
            g0: self.postfilter_gain,
            g1: postfilter_gain,
            tapset0: self.postfilter_tapset,
            tapset1: postfilter_tapset,
        };
        for mem in self.decode_mem.iter_mut().take(cc) {
            comb_filter(mem, out_syn_base, SHORT_MDCT_SIZE, first_comb, &self.window);
            if lm != 0 {
                comb_filter(
                    mem,
                    out_syn_base + SHORT_MDCT_SIZE,
                    n - SHORT_MDCT_SIZE,
                    second_comb,
                    &self.window,
                );
            }
        }
        self.postfilter_period_old = self.postfilter_period;
        self.postfilter_gain_old = self.postfilter_gain;
        self.postfilter_tapset_old = self.postfilter_tapset;
        self.postfilter_period = pitch_clamped;
        self.postfilter_gain = postfilter_gain;
        self.postfilter_tapset = postfilter_tapset;
        if lm != 0 {
            self.postfilter_period_old = self.postfilter_period;
            self.postfilter_gain_old = self.postfilter_gain;
            self.postfilter_tapset_old = self.postfilter_tapset;
        }

        // De-emphasis and optional downsampling.
        for ch in 0..cc {
            let mut mem = self.deemph_mem[ch];
            let mut count = 0usize;
            let mut out_idx = ch;
            for j in 0..n {
                let sample = self.decode_mem[ch][out_syn_base + j];
                let tmp = sample + mem;
                mem = DEEMPHASIS_ALPHA * tmp;
                if count == 0 {
                    out_pcm[out_idx] = tmp;
                }
                count += 1;
                if count == self.downsample {
                    out_idx += cc;
                    count = 0;
                }
            }
            self.deemph_mem[ch] = mem;
        }

        Ok(())
    }
}
