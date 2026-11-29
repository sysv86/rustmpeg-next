// SPDX-License-Identifier: Apache-2.0
//! Experimental mono, narrowband, 20 ms SILK-only encoder.
//!
//! Uses an unvoiced short-term predictor and closed-loop scalar excitation
//! search. Syntax follows RFC 6716 §§4.2.3, 4.2.7.3–5, 4.2.7.7–9 and 5.1.
//! No pitch coding, stereo, FEC, DTX, bandwidth switching or CELT is provided.

use super::{MAX_LPC_ORDER, nlsf, tables::*, tables_nlsf::SILK_NLSF_CB_NB_MB};
use crate::opus::{MAX_FRAME_BYTES, OpusError, RangeEncoder};

/// Input samples per packet at 8 kHz.
pub const FRAME_SAMPLES: usize = 160;
const ORDER: usize = 10;
const BLOCK: usize = 16;
const BLOCKS: usize = FRAME_SAMPLES / BLOCK;
const MAX_PULSE: i32 = 127;

/// A single complete Opus packet and its final entropy range.
#[derive(Debug, Clone)]
pub struct EncodedPacket {
    /// TOC followed by a single range-coded SILK frame.
    pub data: Vec<u8>,
    /// Final range for independent decoder verification.
    pub final_range: u32,
}

/// Stateful experimental narrowband encoder.
#[derive(Debug, Clone, Default)]
pub struct SilkNbEncoder {
    history: [f64; ORDER],
    previous_gain: u8,
}

struct Candidate {
    pulses: [i16; FRAME_SAMPLES],
    history: [f64; ORDER],
    error: f64,
}

impl SilkNbEncoder {
    /// Encodes exactly 160 signed PCM samples into one Opus packet of
    /// exactly `packet_bytes` bytes, including the TOC.
    ///
    /// The frame uses a PCM-selected order-ten LPC vector, one shared
    /// quantization gain across its four subframes, and searches all four
    /// excitation seeds. History is updated only on successful encoding.
    ///
    /// # Errors
    /// Invalid sample count, packet size, or an insufficient coding budget.
    pub fn encode(&mut self, pcm: &[i16], packet_bytes: usize) -> Result<EncodedPacket, OpusError> {
        if pcm.len() != FRAME_SAMPLES {
            return Err(OpusError::Malformed("SILK NB encoder needs 160 samples"));
        }
        if !(2..=MAX_FRAME_BYTES + 1).contains(&packet_bytes) {
            return Err(OpusError::Malformed("invalid SILK NB packet budget"));
        }
        let active = pcm.iter().any(|&x| x != 0);
        let indices = select_lpc(pcm, &self.history);
        let lpc = lpc_for(&indices);
        let minimum_gain = self.previous_gain.saturating_sub(16);
        let mut best: Option<(EncodedPacket, Candidate, u8)> = None;
        for gain_index in minimum_gain..=63 {
            let gain = gain_scale(gain_index);
            for seed in 0..4 {
                let candidate = quantize(pcm, &self.history, &lpc, gain, seed);
                if best
                    .as_ref()
                    .is_some_and(|(_, old, _)| candidate.error >= old.error)
                {
                    continue;
                }
                if let Ok(packet) = encode_symbols(
                    &indices,
                    gain_index,
                    seed,
                    active,
                    &candidate.pulses,
                    packet_bytes - 1,
                ) {
                    best = Some((packet, candidate, gain_index));
                }
            }
        }
        let (packet, candidate, gain) =
            best.ok_or(OpusError::RangeEncoder("SILK NB frame exceeds budget"))?;
        self.history = candidate.history;
        self.previous_gain = gain;
        Ok(packet)
    }
}

fn lpc_for(indices: &[i8; MAX_LPC_ORDER + 1]) -> [i16; MAX_LPC_ORDER] {
    nlsf::to_lpc(&nlsf::decode(indices, &SILK_NLSF_CB_NB_MB), ORDER)
}

fn prediction(history: &[f64; ORDER], lpc: &[i16; MAX_LPC_ORDER]) -> f64 {
    history
        .iter()
        .zip(lpc)
        .map(|(&x, &a)| x * f64::from(a) / 4096.0)
        .sum()
}

fn advance(history: &mut [f64; ORDER], value: f64) {
    history.copy_within(..ORDER - 1, 1);
    history[0] = value;
}

// Directly search the quantized LPC codebook using the prediction residual
// of the actual PCM. A small penalty discourages unnecessary stage-2 bits.
fn select_lpc(pcm: &[i16], initial: &[f64; ORDER]) -> [i8; MAX_LPC_ORDER + 1] {
    let power = pcm.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
    let score = |indices: &[i8; MAX_LPC_ORDER + 1]| {
        let lpc = lpc_for(indices);
        let mut history = *initial;
        let mut error = 0.0;
        for &sample in pcm {
            let x = f64::from(sample);
            error += (x - prediction(&history, &lpc)).powi(2);
            advance(&mut history, x);
        }
        error
            + power
                * 0.001
                * indices[1..=ORDER]
                    .iter()
                    .map(|x| f64::from(x.abs()))
                    .sum::<f64>()
    };
    let mut best = [0i8; MAX_LPC_ORDER + 1];
    let mut cost = f64::INFINITY;
    for stage1 in 0..32 {
        let mut candidate = [0; MAX_LPC_ORDER + 1];
        candidate[0] = stage1;
        let value = score(&candidate);
        if value < cost {
            best = candidate;
            cost = value;
        }
    }
    for _ in 0..2 {
        for i in 1..=ORDER {
            let base = best[i];
            for value in [base - 1, base + 1] {
                if !(-3..=3).contains(&value) {
                    continue;
                }
                let mut candidate = best;
                candidate[i] = value;
                let next = score(&candidate);
                if next < cost {
                    best = candidate;
                    cost = next;
                }
            }
        }
    }
    best
}

// RFC 6716 §4.2.7.4, Q16 gain converted into native PCM scale.
fn gain_scale(index: u8) -> f64 {
    let log = ((0x1d1c71 * i32::from(index)) >> 16) + 2090;
    let integer = 1i64 << (log >> 7);
    let f = i64::from(log & 127);
    let q16 = integer + (((-174 * f * (128 - f)) >> 16) + f) * (integer >> 7);
    q16 as f64 / 65536.0
}

// §4.2.7.8.6: the low-offset unvoiced excitation and pseudorandom sign.
fn excitation(pulse: i32) -> f64 {
    f64::from(pulse * 256 - pulse.signum() * 20 + 25) / 256.0
}

fn quantize(
    pcm: &[i16],
    initial: &[f64; ORDER],
    lpc: &[i16; MAX_LPC_ORDER],
    gain: f64,
    seed: u32,
) -> Candidate {
    let mut history = *initial;
    let mut pulses = [0i16; FRAME_SAMPLES];
    let mut error = 0.0;
    let mut state = seed;
    for (i, &sample) in pcm.iter().enumerate() {
        let pred = prediction(&history, lpc);
        state = state.wrapping_mul(196_314_165).wrapping_add(907_633_515);
        let sign = if state & 0x8000_0000 == 0 { 1.0 } else { -1.0 };
        let target = (f64::from(sample) - pred) * sign / gain;
        let center = (target.round() as i32).clamp(-MAX_PULSE, MAX_PULSE);
        let pulse = (center.saturating_sub(1).max(-MAX_PULSE)..=(center + 1).min(MAX_PULSE))
            .min_by(|&a, &b| {
                (target - excitation(a))
                    .abs()
                    .total_cmp(&(target - excitation(b)).abs())
            })
            .unwrap_or(0);
        let reconstructed = (pred + sign * gain * excitation(pulse))
            .clamp(i32::MIN as f64 / 256.0, i32::MAX as f64 / 256.0);
        error += (f64::from(sample) - reconstructed.clamp(-32768.0, 32767.0)).powi(2);
        pulses[i] = pulse as i16;
        advance(&mut history, reconstructed);
        state = state.wrapping_add(pulse as u32);
    }
    Candidate {
        pulses,
        history,
        error,
    }
}

fn symbol_cost(table: &[u8], symbol: usize) -> f64 {
    let high = if symbol == 0 {
        256
    } else {
        u32::from(table[symbol - 1])
    };
    let mass = high - u32::from(table[symbol]);
    (256.0 / f64::from(mass)).log2()
}

fn encode_symbols(
    indices: &[i8; MAX_LPC_ORDER + 1],
    gain: u8,
    seed: u32,
    active: bool,
    pulses: &[i16; FRAME_SAMPLES],
    budget: usize,
) -> Result<EncodedPacket, OpusError> {
    let mut range = RangeEncoder::new(budget)?;
    range.encode_bit_logp(active, 1)?;
    range.encode_bit_logp(false, 1)?; // No LBRR.
    let signal_type = usize::from(active);
    range.encode_icdf(
        0,
        if active {
            &SILK_TYPE_OFFSET_VAD_ICDF[..]
        } else {
            &SILK_TYPE_OFFSET_NO_VAD_ICDF[..]
        },
        8,
    )?;
    range.encode_icdf(usize::from(gain >> 3), &SILK_GAIN_ICDF[signal_type], 8)?;
    range.encode_icdf(usize::from(gain & 7), &SILK_UNIFORM8_ICDF, 8)?;
    for _ in 0..3 {
        range.encode_icdf(4, &SILK_DELTA_GAIN_ICDF, 8)?;
    }
    let cb = &SILK_NLSF_CB_NB_MB;
    range.encode_icdf(indices[0] as usize, cb.cb1_icdf, 8)?;
    let mut ec_ix = [0i16; MAX_LPC_ORDER];
    let mut pred = [0u8; MAX_LPC_ORDER];
    nlsf::unpack(&mut ec_ix, &mut pred, cb, indices[0] as usize);
    for i in 0..ORDER {
        range.encode_icdf(
            (indices[i + 1] + 4) as usize,
            &cb.ec_icdf[ec_ix[i] as usize..],
            8,
        )?;
    }
    range.encode_icdf(4, &SILK_NLSF_INTERPOLATION_FACTOR_ICDF, 8)?;
    range.encode_icdf(seed as usize, &SILK_UNIFORM4_ICDF, 8)?;

    let mut shifts = [0usize; BLOCKS];
    let mut totals = [0usize; BLOCKS];
    let mut shell = [[0usize; BLOCK]; BLOCKS];
    for (i, block) in pulses.as_chunks::<BLOCK>().0.iter().enumerate() {
        loop {
            for (out, &pulse) in shell[i].iter_mut().zip(block) {
                *out = usize::from(pulse.unsigned_abs()) >> shifts[i];
            }
            totals[i] = shell[i].iter().sum();
            if totals[i] <= 16 {
                break;
            }
            shifts[i] += 1;
        }
    }
    let level = (0..9)
        .min_by(|&a, &b| {
            let cost = |level| {
                symbol_cost(&SILK_RATE_LEVELS_ICDF[0], level)
                    + (0..BLOCKS)
                        .map(|i| {
                            symbol_cost(
                                &SILK_PULSES_PER_BLOCK_ICDF[level],
                                if shifts[i] == 0 { totals[i] } else { 17 },
                            )
                        })
                        .sum::<f64>()
            };
            cost(a).total_cmp(&cost(b))
        })
        .unwrap_or(0);
    range.encode_icdf(level, &SILK_RATE_LEVELS_ICDF[0], 8)?;
    for i in 0..BLOCKS {
        let mut table = &SILK_PULSES_PER_BLOCK_ICDF[level];
        for _ in 0..shifts[i] {
            range.encode_icdf(17, table, 8)?;
            table = &SILK_PULSES_PER_BLOCK_ICDF[9];
        }
        range.encode_icdf(totals[i], table, 8)?;
    }
    for block in &shell {
        encode_shell(&mut range, block)?;
    }
    for (i, block) in pulses.as_chunks::<BLOCK>().0.iter().enumerate() {
        for &pulse in block {
            for bit in (0..shifts[i]).rev() {
                range.encode_icdf(
                    (usize::from(pulse.unsigned_abs()) >> bit) & 1,
                    &SILK_LSB_ICDF,
                    8,
                )?;
            }
        }
    }
    for (i, block) in pulses.as_chunks::<BLOCK>().0.iter().enumerate() {
        let sign_pdf = [SILK_SIGN_ICDF[14 * signal_type + totals[i].min(6)], 0];
        for &pulse in block {
            if pulse != 0 {
                range.encode_icdf(usize::from(pulse > 0), &sign_pdf, 8)?;
            }
        }
    }
    let final_range = range.range();
    let used = range.tell();
    let mut payload = range.finish()?;
    // RFC 6716 §4.5.1.1: 17 spare bits in a SILK frame implicitly
    // announce redundant CELT. Put surplus bytes in packet padding
    // instead, outside the range-coded frame (§3.2.5).
    let mut data = vec![8]; // TOC config 1: NB, 20 ms, mono, one frame.
    if budget * 8 - used >= 17 {
        let frame_bytes = used.div_ceil(8);
        let mut padding = budget - frame_bytes - 1;
        data[0] |= 3;
        data.push(0x41); // One CBR frame, padding present.
        while padding > 255 {
            data.push(255);
            padding -= 255;
        }
        data.push((padding - 1) as u8);
        payload.truncate(frame_bytes);
    }
    data.extend(payload);
    data.resize(budget + 1, 0);
    Ok(EncodedPacket { data, final_range })
}

// §4.2.7.8.3: depth-first split tree, with a separate PDF for each depth.
fn encode_shell(range: &mut RangeEncoder, block: &[usize]) -> Result<(), OpusError> {
    let total: usize = block.iter().sum();
    if total == 0 || block.len() == 1 {
        return Ok(());
    }
    let table = match block.len() {
        2 => &SILK_SHELL_CODE_TABLE0[..],
        4 => &SILK_SHELL_CODE_TABLE1[..],
        8 => &SILK_SHELL_CODE_TABLE2[..],
        16 => &SILK_SHELL_CODE_TABLE3[..],
        _ => return Err(OpusError::Malformed("invalid SILK shell width")),
    };
    let (left, right) = block.split_at(block.len() / 2);
    let left_total = left.iter().sum();
    range.encode_icdf(
        left_total,
        &table[usize::from(SILK_SHELL_CODE_TABLE_OFFSETS[total])..],
        8,
    )?;
    encode_shell(range, left)?;
    encode_shell(range, right)
}
