// SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
//! Complete CELT frame encoder (RFC 6716 Section 5.3).
//!
//! Produces RFC 6716-compliant Opus CELT packets at 48 kHz (2.5, 5, 10, or
//! 20 ms; mono or stereo; NB/WB/SWB/FB) using the normative mode data and
//! allocation rules of RFC 6716 Appendix A.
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

use std::f64::consts::FRAC_1_SQRT_2;

use super::{
    BAND_COUNT, CeltFrameSize,
    energy::{self, INTRA_BETA},
    mdct::{self, DEEMPHASIS_ALPHA, OVERLAP},
    mode_data::{
        ALLOC_VECTORS, BETA_COEF_Q15, CACHE_BITS, CACHE_INDEX, CAPS, COARSE_MODELS, EBANDS,
        ENERGY_MEAN_Q4, LOG_N400, LOG2_FRAC, PRED_COEF_Q15, SMALL_ENERGY_ICDF, TF_SELECT,
    },
    pvq,
};
use crate::opus::{MAX_FRAME_BYTES, OpusBandwidth, OpusError, RangeEncoder, range::ilog};

const BITRES: i32 = 3;
const ALLOC_STEPS: i32 = 6;
const FINE_OFFSET: i32 = 21;
const QTHETA_OFFSET: i32 = 4;
const QTHETA_OFFSET_TWOPHASE: i32 = 16;
const MAX_FINE_BITS: i32 = 8;
const LOG_MAX_PSEUDO: usize = 6;
const EXP2_TABLE8: [i32; 8] = [16384, 17866, 19483, 21247, 23170, 25267, 27554, 30048];

#[inline]
const fn frac_mul16(a: i32, b: i32) -> i32 {
    (16384 + a * b) >> 15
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

fn encode_laplace(
    enc: &mut RangeEncoder,
    val: &mut i32,
    zero_q15: u32,
    decay_q14: u32,
) -> Result<(), OpusError> {
    const TOTAL: u32 = 32768;
    const TAIL_RESERVE: u32 = 32;
    if *val == 0 {
        return enc.encode_interval(0, zero_q15, TOTAL);
    }
    let sign = *val > 0;
    let target_mag = val.unsigned_abs();
    let mut lo = zero_q15;
    let mut mass = (((TOTAL - TAIL_RESERVE - zero_q15) * (16384 - decay_q14)) >> 15) + 1;
    let mut mag = 1u32;
    while mag < target_mag && lo + 2 * mass < TOTAL {
        lo += 2 * mass;
        if mass > 1 {
            mass = ((2 * (mass - 1) * decay_q14) >> 15) + 1;
        }
        mag += 1;
    }
    // Clamp magnitude if it reaches the tail boundary.
    if lo + 2 * mass > TOTAL {
        // Use the last representable symbol.
        let avail = TOTAL - lo;
        mass = (avail / 2).max(1);
    }
    let final_mag = mag as i32;
    *val = if sign { final_mag } else { -final_mag };
    if sign {
        lo += mass;
    }
    let hi = (lo + mass).min(TOTAL);
    enc.encode_interval(lo, hi, TOTAL)
}

struct EncAllocResult {
    coded_bands: usize,
    pulses: [i32; BAND_COUNT],
    ebits: [i32; BAND_COUNT],
    fine_priority: [bool; BAND_COUNT],
    intensity: usize,
    balance: i32,
}

#[allow(clippy::too_many_arguments)]
fn compute_allocation_encode(
    start: usize,
    end: usize,
    offsets: &[i32; BAND_COUNT],
    cap: &[i32; BAND_COUNT],
    alloc_trim: i32,
    mut total: i32,
    c: usize,
    lm: usize,
    enc: &mut RangeEncoder,
) -> Result<EncAllocResult, OpusError> {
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
            if band_bits > ((9 * bw) << (lm as i32 + BITRES)) >> 4 {
                enc.encode_bit_logp(true, 1)?;
                break;
            }
            enc.encode_bit_logp(false, 1)?;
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
        // Keep full stereo (no intensity) up to coded_bands.
        enc.encode_uint(
            (coded_bands - start) as u32,
            (coded_bands + 1 - start) as u32,
        )?;
        coded_bands
    } else {
        0
    };
    if intensity <= start {
        total += dual_stereo_rsv;
        dual_stereo_rsv = 0;
    }
    let dual_stereo = if dual_stereo_rsv > 0 {
        enc.encode_bit_logp(false, 1)?;
        false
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

    Ok(EncAllocResult {
        coded_bands,
        pulses: bits,
        ebits,
        fine_priority,
        intensity,
        balance,
    })
}

fn stereo_itheta(x: &[f64], y: &[f64], stereo: bool) -> i32 {
    let mut emid = 1e-15f64;
    let mut eside = 1e-15f64;
    if stereo {
        for (&l, &r) in x.iter().zip(y) {
            let m = l + r;
            let s = l - r;
            emid += m * m;
            eside += s * s;
        }
    } else {
        for (&a, &b) in x.iter().zip(y) {
            emid += a * a;
            eside += b * b;
        }
    }
    let angle = eside.sqrt().atan2(emid.sqrt());
    ((angle / std::f64::consts::FRAC_PI_2) * 16384.0)
        .round()
        .clamp(0.0, 16384.0) as i32
}

#[allow(clippy::too_many_arguments)]
fn quant_band_encode(
    band: usize,
    x: &mut [f64],
    mut y: Option<&mut [f64]>,
    mut b: i32,
    intensity: usize,
    enc: &mut RangeEncoder,
    remaining_bits: &mut i32,
    mut lm: i32,
) -> Result<(), OpusError> {
    let mut n = x.len();
    let stereo = y.is_some();
    let mut split = stereo;

    if n == 1 {
        if *remaining_bits >= (1 << BITRES) {
            enc.encode_raw_bits(u32::from(x[0] < 0.0), 1)?;
            *remaining_bits -= 1 << BITRES;
        }
        if let Some(yv) = y.as_deref()
            && *remaining_bits >= (1 << BITRES)
        {
            enc.encode_raw_bits(u32::from(yv[0] < 0.0), 1)?;
            *remaining_bits -= 1 << BITRES;
        }
        return Ok(());
    }

    let cache = pulse_cache_slice(band, lm);
    let mono_split =
        !stereo && lm != -1 && b > i32::from(cache[usize::from(cache[0])]) + 12 && n > 2;
    if mono_split {
        n >>= 1;
        split = true;
        lm -= 1;
    }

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
        let mut itheta = if stereo {
            stereo_itheta(x, y.as_deref().expect("stereo has Y"), true)
        } else {
            stereo_itheta(&x[..n], &x[n..], false)
        };
        let tell = enc.tell_frac() as i32;
        if qn != 1 {
            let mut q_itheta = (itheta * qn + 8192) >> 14;
            q_itheta = q_itheta.clamp(0, qn);
            if stereo && n > 2 {
                let p0 = 3;
                let x0 = qn / 2;
                let ft = p0 * (x0 + 1) + x0;
                let fl = if q_itheta <= x0 {
                    p0 * q_itheta
                } else {
                    (q_itheta - 1 - x0) + (x0 + 1) * p0
                };
                let fh = if q_itheta <= x0 {
                    p0 * (q_itheta + 1)
                } else {
                    (q_itheta - x0) + (x0 + 1) * p0
                };
                enc.encode_interval(fl as u32, fh as u32, ft as u32)?;
            } else if stereo {
                enc.encode_uint(q_itheta as u32, (qn + 1) as u32)?;
            } else {
                let ft = ((qn >> 1) + 1) * ((qn >> 1) + 1);
                let (fs, fl) = if q_itheta <= (qn >> 1) {
                    (q_itheta + 1, (q_itheta * (q_itheta + 1)) >> 1)
                } else {
                    (
                        qn + 1 - q_itheta,
                        ft - (((qn + 1 - q_itheta) * (qn + 2 - q_itheta)) >> 1),
                    )
                };
                enc.encode_interval(fl as u32, (fl + fs) as u32, ft as u32)?;
            }
            itheta = q_itheta * 16384 / qn;
            if stereo {
                let yv = y.as_deref_mut().expect("stereo has Y");
                if itheta == 0 {
                    for (l, &r) in x.iter_mut().zip(yv.iter()) {
                        *l = FRAC_1_SQRT_2 * (*l + r);
                    }
                } else {
                    for (l, r) in x.iter_mut().zip(yv.iter_mut()) {
                        let lv = FRAC_1_SQRT_2 * *l;
                        let rv = FRAC_1_SQRT_2 * *r;
                        *l = lv + rv;
                        *r = rv - lv;
                    }
                }
            }
        } else if stereo {
            let inv = itheta > 8192;
            let yv = y.as_deref_mut().expect("stereo has Y");
            if inv {
                for r in yv.iter_mut() {
                    *r = -*r;
                }
            }
            for (l, &r) in x.iter_mut().zip(yv.iter()) {
                *l = FRAC_1_SQRT_2 * (*l + r);
            }
            if b > (2 << BITRES) && *remaining_bits > (2 << BITRES) {
                enc.encode_bit_logp(inv, 2)?;
            }
            itheta = 0;
        }

        let qalloc = enc.tell_frac() as i32 - tell;
        b -= qalloc;
        let delta = if itheta == 0 {
            -16384
        } else if itheta == 16384 {
            16384
        } else {
            let im = bitexact_cos(itheta);
            let is = bitexact_cos(16384 - itheta);
            frac_mul16((n as i32 - 1) << 7, bitexact_log2tan(is, im))
        };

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
            if sbits > 0 {
                let sign = if swap {
                    yv[0] * x[1] - yv[1] * x[0] < 0.0
                } else {
                    x[0] * yv[1] - x[1] * yv[0] < 0.0
                };
                enc.encode_raw_bits(u32::from(sign), 1)?;
            }
            if swap {
                quant_band_encode(band, yv, None, mbits, intensity, enc, remaining_bits, lm)?;
            } else {
                quant_band_encode(band, x, None, mbits, intensity, enc, remaining_bits, lm)?;
            }
        } else {
            let mut mbits = ((b - delta) / 2).clamp(0, b);
            let mut sbits = b - mbits;
            *remaining_bits -= qalloc;

            let (x_part, y_part): (&mut [f64], &mut [f64]) = if stereo {
                (x, y.expect("stereo has Y"))
            } else {
                x.split_at_mut(n)
            };

            let rebalance_start = *remaining_bits;
            if mbits >= sbits {
                quant_band_encode(
                    band,
                    x_part,
                    None,
                    mbits,
                    intensity,
                    enc,
                    remaining_bits,
                    lm,
                )?;
                let rebalance = mbits - (rebalance_start - *remaining_bits);
                if rebalance > (3 << BITRES) && itheta != 0 {
                    sbits += rebalance - (3 << BITRES);
                }
                quant_band_encode(
                    band,
                    y_part,
                    None,
                    sbits,
                    intensity,
                    enc,
                    remaining_bits,
                    lm,
                )?;
            } else {
                quant_band_encode(
                    band,
                    y_part,
                    None,
                    sbits,
                    intensity,
                    enc,
                    remaining_bits,
                    lm,
                )?;
                let rebalance = sbits - (rebalance_start - *remaining_bits);
                if rebalance > (3 << BITRES) && itheta != 16384 {
                    mbits += rebalance - (3 << BITRES);
                }
                quant_band_encode(
                    band,
                    x_part,
                    None,
                    mbits,
                    intensity,
                    enc,
                    remaining_bits,
                    lm,
                )?;
            }
        }
    } else {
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
            let iy = pvq::quantize_vector(x, k)?;
            let (index, size) = pvq::rank(&iy)?;
            if size > 1 {
                enc.encode_uint(index, size)?;
            }
        }
    }
    Ok(())
}

/// Stateful 48 kHz CELT-only Opus encoder supporting 2.5, 5, 10, and 20 ms
/// frames in mono or stereo across all CELT bandwidths (NB, WB, SWB, FB).
#[derive(Debug, Clone)]
pub struct CeltEncoder {
    channels: usize,
    frame_size: CeltFrameSize,
    bandwidth: OpusBandwidth,
    preemph_mem: [f64; 2],
    overlap_mem: [[f64; OVERLAP]; 2],
    old_band_e: [[f64; BAND_COUNT]; 2],
    window: Vec<f64>,
    last_range: u32,
}

impl CeltEncoder {
    /// Creates a new 48 kHz CELT encoder.
    ///
    /// `channels` must be 1 or 2; `bandwidth` must be `Narrowband`, `Wideband`,
    /// `SuperWideband`, or `Fullband`.
    pub fn new(
        channels: usize,
        frame_size: CeltFrameSize,
        bandwidth: OpusBandwidth,
    ) -> Result<Self, OpusError> {
        if channels != 1 && channels != 2 {
            return Err(OpusError::Malformed(
                "CELT encoder supports 1 or 2 channels",
            ));
        }
        if bandwidth == OpusBandwidth::Mediumband {
            return Err(OpusError::Malformed(
                "CELT does not support mediumband; use NB, WB, SWB, or FB",
            ));
        }
        Ok(Self {
            channels,
            frame_size,
            bandwidth,
            preemph_mem: [0.0; 2],
            overlap_mem: [[0.0; OVERLAP]; 2],
            old_band_e: [[0.0; BAND_COUNT]; 2],
            window: mdct::low_overlap_window(frame_size),
            last_range: 0,
        })
    }

    /// Number of input samples per channel required by [`Self::encode_packet`].
    #[must_use]
    pub const fn frame_samples(&self) -> usize {
        self.frame_size.samples()
    }

    /// Range encoder final state from the last encoded frame.
    #[must_use]
    pub const fn last_range(&self) -> u32 {
        self.last_range
    }

    fn toc_byte(&self) -> u8 {
        let bw_base = match self.bandwidth {
            OpusBandwidth::Narrowband => 16u8,
            OpusBandwidth::Wideband => 20,
            OpusBandwidth::SuperWideband => 24,
            OpusBandwidth::Fullband => 28,
            OpusBandwidth::Mediumband => 20,
        };
        let cfg = bw_base + self.frame_size.lm() as u8;
        (cfg << 3) | (((self.channels - 1) as u8) << 2)
    }

    fn end_band(&self) -> usize {
        match self.bandwidth {
            OpusBandwidth::Narrowband => 13,
            OpusBandwidth::Wideband | OpusBandwidth::Mediumband => 17,
            OpusBandwidth::SuperWideband => 19,
            OpusBandwidth::Fullband => 21,
        }
    }

    /// Encodes one interleaved signed 16-bit 48 kHz PCM frame into a complete
    /// single-frame Opus packet of `packet_bytes` (including the 1-byte TOC).
    pub fn encode_packet(
        &mut self,
        pcm: &[i16],
        packet_bytes: usize,
    ) -> Result<Vec<u8>, OpusError> {
        let n = self.frame_size.samples();
        let c = self.channels;
        if pcm.len() != n * c {
            return Err(OpusError::Malformed("unexpected PCM length for CELT frame"));
        }
        if !(3..=MAX_FRAME_BYTES + 1).contains(&packet_bytes) {
            return Err(OpusError::RangeEncoder(
                "CELT packet budget must be between 3 and 1276 bytes",
            ));
        }
        let frame_bytes = packet_bytes - 1;
        let lm = self.frame_size.lm() as usize;
        let m = 1usize << lm;
        let end_band = self.end_band();

        // 1. Pre-emphasis and forward MDCT with low-overlap window.
        let pad = (n - OVERLAP) / 2;
        let mut freq = [vec![0.0; n], vec![0.0; n]];
        let mut next_preemph = self.preemph_mem;
        let mut next_overlap = self.overlap_mem;
        for ch in 0..c {
            let mut pre = Vec::with_capacity(n);
            let mut mem = next_preemph[ch];
            for i in 0..n {
                let s = f64::from(pcm[i * c + ch]);
                pre.push(s - DEEMPHASIS_ALPHA * mem);
                mem = s;
            }
            next_preemph[ch] = mem;

            let mut windowed = vec![0.0; 2 * n];
            for i in 0..OVERLAP {
                windowed[pad + i] = next_overlap[ch][i] * self.window[pad + i];
            }
            for i in 0..n {
                windowed[pad + OVERLAP + i] = pre[i] * self.window[pad + OVERLAP + i];
            }
            next_overlap[ch].copy_from_slice(&pre[n - OVERLAP..]);
            freq[ch] = mdct::forward_fast(self.frame_size, &windowed, 2.0 / n as f64)?;
        }

        // 2. Band energies and normalized shapes.
        let mut raw_log_e = [[-28.0; BAND_COUNT]; 2];
        let mut x = [vec![0.0; n], vec![0.0; n]];
        for ch in 0..c {
            for b in 0..end_band {
                let s = m * EBANDS[b];
                let e = m * EBANDS[b + 1];
                let energy: f64 = freq[ch][s..e].iter().map(|v| v * v).sum();
                let amp = energy.sqrt();
                let mean = f64::from(ENERGY_MEAN_Q4[b]) / 16.0;
                raw_log_e[ch][b] = if amp > 1e-12 {
                    (amp.log2() - mean).clamp(-28.0, 32.0 - mean)
                } else {
                    -28.0
                };
                if amp > 1e-12 {
                    for j in s..e {
                        x[ch][j] = freq[ch][j] / amp;
                    }
                }
            }
        }

        let mut enc = RangeEncoder::new(frame_bytes)?;
        let total_bits = frame_bytes * 8;
        let is_silent = raw_log_e[..c]
            .iter()
            .all(|ch_e| ch_e[..end_band].iter().all(|&e| e <= -27.5));

        // 3. Header flags.
        if enc.tell() == 1 && enc.tell() < total_bits {
            enc.encode_bit_logp(is_silent, 15)?;
        }
        if is_silent {
            self.preemph_mem = next_preemph;
            self.overlap_mem = next_overlap;
            for band_e in &mut self.old_band_e {
                band_e.fill(-28.0);
            }
            self.last_range = enc.range();
            let mut packet = Vec::with_capacity(packet_bytes);
            packet.push(self.toc_byte());
            packet.extend_from_slice(&enc.finish()?);
            return Ok(packet);
        }

        // Postfilter off.
        if enc.tell() + 16 <= total_bits {
            enc.encode_bit_logp(false, 1)?;
        }
        // Non-transient.
        if lm > 0 && enc.tell() + 3 <= total_bits {
            enc.encode_bit_logp(false, 3)?;
        }
        // Inter energy prediction.
        let intra = false;
        if enc.tell() + 3 <= total_bits {
            enc.encode_bit_logp(intra, 3)?;
        }

        // 4. Coarse energy encoding.
        let alpha = if intra {
            0.0
        } else {
            f64::from(PRED_COEF_Q15[lm]) / 32768.0
        };
        let beta = if intra {
            INTRA_BETA
        } else {
            f64::from(BETA_COEF_Q15[lm]) / 32768.0
        };
        let mut next_old_e = self.old_band_e;
        let mut carry = [0.0; 2];
        for b in 0..end_band {
            let model = ((lm * 2 + usize::from(intra)) * BAND_COUNT + b) * 2;
            let zero = u32::from(COARSE_MODELS[model]) << 7;
            let decay = u32::from(COARSE_MODELS[model + 1]) << 6;
            for ch in 0..c {
                let old = next_old_e[ch][b].max(-9.0);
                let pred = alpha * old + carry[ch];
                let mut qi = (raw_log_e[ch][b] - pred).round() as i32;
                let remaining = total_bits.saturating_sub(enc.tell());
                if remaining >= 15 {
                    encode_laplace(&mut enc, &mut qi, zero, decay)?;
                } else if remaining >= 2 {
                    qi = qi.clamp(-1, 1);
                    let sym = match qi {
                        0 => 0,
                        -1 => 1,
                        _ => 2,
                    };
                    enc.encode_icdf(sym, &SMALL_ENERGY_ICDF, 2)?;
                } else if remaining >= 1 {
                    let neg = qi < 0;
                    qi = -i32::from(neg);
                    enc.encode_bit_logp(neg, 1)?;
                } else {
                    qi = -1;
                }
                let q = f64::from(qi);
                next_old_e[ch][b] = (pred + q).max(-28.0);
                carry[ch] += (1.0 - beta) * q;
            }
        }

        // 5. TF flags (all 0) & spread (SPREAD_NONE = 0, matches no rotation in quant_band_encode).
        let mut tf_logp = 4u32;
        let reserve = lm != 0 && enc.tell() + (tf_logp as usize) < total_bits;
        let tf_budget = total_bits - usize::from(reserve);
        for _ in 0..end_band {
            if enc.tell() + tf_logp as usize <= tf_budget {
                enc.encode_bit_logp(false, tf_logp)?;
            }
            tf_logp = 5;
        }
        let row = lm * 8;
        if reserve && TF_SELECT[row] != TF_SELECT[row + 2] {
            enc.encode_bit_logp(false, 1)?;
        }
        if enc.tell() + 4 <= total_bits {
            // SPREAD_NONE = symbol 0 in {7,2,21,2}/32 -> icdf [25, 23, 2, 0].
            enc.encode_icdf(0, &[25, 23, 2, 0], 5)?;
        }

        // 6. Dynamic allocation (all 0 boosts) & default trim = 5.
        let cap = init_caps(lm, c);
        let total_bits_q3 = (frame_bytes as i32) << (3 + BITRES);
        let offsets = [0i32; BAND_COUNT];
        for &cap_i in &cap[..end_band] {
            if (enc.tell_frac() as i32) + (6 << BITRES) < total_bits_q3 && 0 < cap_i {
                enc.encode_bit_logp(false, 6)?;
            }
        }
        let alloc_trim = 5i32;
        if (enc.tell_frac() as i32) + (6 << BITRES) <= total_bits_q3 {
            enc.encode_icdf(5, &[126, 124, 119, 109, 87, 41, 19, 9, 4, 2, 0], 7)?;
        }

        // 7. Bit allocation.
        let bits = ((frame_bytes as i32 * 8) << BITRES) - enc.tell_frac() as i32 - 1;
        let alloc = compute_allocation_encode(
            0, end_band, &offsets, &cap, alloc_trim, bits, c, lm, &mut enc,
        )?;

        // 8. Fine energy encoding.
        let mut fine_bits_used = [0u8; BAND_COUNT];
        for b in 0..end_band {
            let fb = alloc.ebits[b] as u8;
            fine_bits_used[b] = fb;
            if fb > 0 {
                let scale = (1u32 << fb) as f64;
                for ch in 0..c {
                    let err = raw_log_e[ch][b] - next_old_e[ch][b];
                    let q = ((err + 0.5) * scale)
                        .floor()
                        .clamp(0.0, (1u32 << fb) as f64 - 1.0) as u32;
                    enc.encode_raw_bits(q, u32::from(fb))?;
                    next_old_e[ch][b] += energy::fine_delta(fb, q)?;
                }
            }
        }

        // 9. Shape encoding.
        let total_shape_bits = (frame_bytes as i32) * (8 << BITRES);
        let mut balance = alloc.balance;
        let (x_l, x_r) = x.split_at_mut(1);
        for i in 0..end_band {
            let start_bin = m * EBANDS[i];
            let width = m * (EBANDS[i + 1] - EBANDS[i]);
            let tell = enc.tell_frac() as i32;
            if i != 0 {
                balance -= tell;
            }
            let mut remaining_bits = total_shape_bits - tell - 1;
            let b = if i < alloc.coded_bands {
                let curr_balance = balance / (alloc.coded_bands - i).min(3) as i32;
                (alloc.pulses[i] + curr_balance)
                    .min(remaining_bits + 1)
                    .clamp(0, 16383)
            } else {
                0
            };
            let y_slice = if c == 2 {
                Some(&mut x_r[0][start_bin..start_bin + width])
            } else {
                None
            };
            quant_band_encode(
                i,
                &mut x_l[0][start_bin..start_bin + width],
                y_slice,
                b,
                alloc.intensity,
                &mut enc,
                &mut remaining_bits,
                lm as i32,
            )?;
            balance += alloc.pulses[i] + tell;
        }

        // 10. Final fine energy refinement.
        let mut rem_bits = total_bits.saturating_sub(enc.tell());
        for prio in [false, true] {
            for b in 0..end_band {
                if rem_bits < c {
                    break;
                }
                if alloc.fine_priority[b] != prio || fine_bits_used[b] >= MAX_FINE_BITS as u8 {
                    continue;
                }
                for ch in 0..c {
                    let high = raw_log_e[ch][b] >= next_old_e[ch][b];
                    enc.encode_raw_bits(u32::from(high), 1)?;
                    next_old_e[ch][b] += energy::final_delta(fine_bits_used[b], high)?;
                }
                fine_bits_used[b] += 1;
                rem_bits -= c;
            }
        }

        if c == 1 {
            next_old_e[1] = next_old_e[0];
        }
        for band_e in &mut next_old_e {
            band_e[end_band..BAND_COUNT].fill(0.0);
        }

        self.preemph_mem = next_preemph;
        self.overlap_mem = next_overlap;
        self.old_band_e = next_old_e;
        self.last_range = enc.range();

        let mut packet = Vec::with_capacity(packet_bytes);
        packet.push(self.toc_byte());
        packet.extend_from_slice(&enc.finish()?);
        Ok(packet)
    }
}
