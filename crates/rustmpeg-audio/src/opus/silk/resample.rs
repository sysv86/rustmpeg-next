// SPDX-License-Identifier: Apache-2.0
//! Rational polyphase resampler for the SILK output.
//!
//! The resampler itself is non-normative (RFC 6716, Section 4.2.9).  This
//! implementation uses a two-branch all-pass half-band interpolator followed
//! by a windowed-sinc filter for upsampling, a weighted least-squares
//! polyphase filter for downsampling, and a delay line at equal rates.
//! The rational ratios preserve exact sample counts for SILK frame durations.

use std::f64::consts::PI;

/// Streaming rational resampler.
#[derive(Debug, Clone)]
pub(crate) struct Resampler {
    up: usize,
    down: usize,
    phases: Vec<Vec<i32>>,
    history: Vec<i16>,
    fed: i64,
    produced: i64,
    delay: usize,
    taps: usize,
    halfband: Option<HalfBand>,
}

impl Resampler {
    /// Creates a resampler from an internal SILK rate to an output rate.
    pub(crate) fn new(input_rate: u32, output_rate: u32) -> Self {
        let halfband = (output_rate > input_rate).then(|| {
            HalfBand::new(match (input_rate, output_rate) {
                (8000, 16000) => 0,
                (12000, 24000) => 5,
                (8000, _) => 0,
                (12000, _) => 4,
                _ => 7,
            })
        });
        let original_rate = input_rate;
        let input_rate = if halfband.is_some() {
            input_rate * 2
        } else {
            input_rate
        };
        let divisor = gcd(input_rate, output_rate);
        let up = (output_rate / divisor) as usize;
        let down = (input_rate / divisor) as usize;
        // RFC 6716 §4.2.9, Table 54 specifies the delay allocation. For
        // equal-rate operation, use integer delays compatible with the
        // reference decoder; conversion filters approximate the delay
        // allocation while preserving the passband.
        let (delay, taps) = if halfband.is_some() {
            (0, 15)
        } else {
            match input_rate {
                8000 => (4, 32),
                12000 => (9, 40),
                _ => (12, 48),
            }
        };
        let phases = if up == down && halfband.is_none() {
            Vec::new()
        } else if halfband.is_some() {
            oversampled_fir(up, down, taps)
        } else {
            design(up, down, taps, original_rate, output_rate)
        };
        Self {
            up,
            down,
            phases,
            history: Vec::new(),
            fed: 0,
            produced: 0,
            delay,
            taps,
            halfband,
        }
    }

    /// Resamples one block.  `output` must have exactly
    /// `input.len() * output_rate / input_rate` samples.
    pub(crate) fn process(&mut self, input: &[i16], output: &mut [i16]) {
        let expanded;
        let input = if let Some(halfband) = &mut self.halfband {
            expanded = halfband.process(input);
            &expanded[..]
        } else {
            input
        };
        let expected = input.len() * self.up / self.down;
        debug_assert_eq!(output.len(), expected);

        self.history.extend_from_slice(input);
        self.fed += input.len() as i64;

        for (offset, sample) in output.iter_mut().enumerate() {
            let index = self.produced + offset as i64;
            if self.phases.is_empty() {
                *sample = self.sample(index - self.delay as i64);
                continue;
            }
            let scaled = index * self.down as i64;
            let phase = (scaled % self.up as i64) as usize;
            let position = scaled / self.up as i64;

            let mut accumulator = 0_i64;
            for (tap, &coefficient) in self.phases[phase].iter().enumerate() {
                accumulator +=
                    i64::from(coefficient) * i64::from(self.sample(position - tap as i64));
            }
            *sample = ((accumulator + (1 << 14)) >> 15).clamp(-32768, 32767) as i16;
        }
        self.produced += expected as i64;

        let keep = self.taps;
        if self.history.len() > keep {
            let drop = self.history.len() - keep;
            self.history.drain(..drop);
        }
    }

    fn sample(&self, index: i64) -> i16 {
        if index < 0 {
            return 0;
        }
        let base = self.fed - self.history.len() as i64;
        if index < base {
            return 0;
        }
        self.history
            .get((index - base) as usize)
            .copied()
            .unwrap_or(0)
    }
}

#[derive(Debug, Clone)]
struct HalfBand {
    history: std::collections::VecDeque<i16>,
    z: [[f64; 2]; 2],
}

// Independently optimized first-order all-pass cascades. Minimize
// the image response |A0(w) - exp(-jw/2)*A1(w)| across 0..0.95*pi,
// with a DC phase-delay target of 0.83 input samples. Each coefficient
// is constrained to [0, 0.995] to keep the poles stable.
const ALLPASS_COEFFICIENTS: [[f64; 2]; 2] = [[0.18037792, 0.78303863], [0.52250514, 0.93887115]];

impl HalfBand {
    fn new(delay: usize) -> Self {
        Self {
            history: std::iter::repeat_n(0, delay).collect(),
            z: [[0.; 2]; 2],
        }
    }
    fn process(&mut self, input: &[i16]) -> Vec<i16> {
        let mut out = Vec::with_capacity(input.len() * 2);
        for &v in input {
            self.history.push_back(v);
            let x = f64::from(self.history.pop_front().unwrap());
            for (branch, coeffs) in ALLPASS_COEFFICIENTS.iter().enumerate() {
                let mut v = x;
                for (stage, &a) in coeffs.iter().enumerate() {
                    let y = a * v + self.z[branch][stage];
                    self.z[branch][stage] = v - a * y;
                    v = y;
                }
                out.push(v.round().clamp(-32768., 32767.) as i16);
            }
        }
        out
    }
}

/// Interpolates the doubled-rate signal with a Blackman-windowed sinc.
fn oversampled_fir(up: usize, down: usize, taps: usize) -> Vec<Vec<i32>> {
    let cutoff = 0.75f64.min(up as f64 / down as f64);
    (0..up)
        .map(|p| {
            let mut coeffs = Vec::new();
            for tap in 0..taps {
                let x = tap as f64 + p as f64 / up as f64 - if up == down { 6.0 } else { 6.96 };
                let sinc = if x.abs() < 1e-8 {
                    cutoff
                } else {
                    (PI * cutoff * x).sin() / (PI * x)
                };
                let a = PI * x / 7.5;
                let win = if a.abs() <= PI {
                    0.42 + 0.5 * a.cos() + 0.08 * (2. * a).cos()
                } else {
                    0.
                };
                coeffs.push(sinc * win);
            }
            let sum: f64 = coeffs.iter().sum();
            coeffs
                .into_iter()
                .map(|x| (32768. * x / sum).round() as i32)
                .collect()
        })
        .collect()
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let remainder = a % b;
        a = b;
        b = remainder;
    }
    a
}

/// Designs a Q15 downsampling filter bank by weighted least squares.
///
/// Delay targets follow RFC 6716 section 4.2.9 and were checked using
/// generated single-frequency signals against a black-box reference decoder.
/// Minimize the complex response error with a unity passband, a cosine
/// transition and a zero stopband; each branch has a fractional phase offset.
fn design(up: usize, down: usize, taps: usize, input_rate: u32, output_rate: u32) -> Vec<Vec<i32>> {
    let delay = match (input_rate, output_rate) {
        (12000, 8000) => 8.80,
        (16000, 8000) => 11.57,
        (16000, 12000) => 11.88,
        _ => unreachable!("unsupported SILK downsampling rates"),
    };
    let cutoff = (up as f64 / down as f64).min(1.0);
    let steps = 1024;
    let mut gram = vec![vec![0.0; taps]; taps];
    let mut rhs = vec![vec![0.0; taps]; up];
    for i in 0..steps {
        let f = (i as f64 + 0.5) / steps as f64;
        let w = f * PI;
        let t = f / cutoff;
        let amplitude = if t < 0.92 {
            1.0
        } else if t > 1.08 {
            0.0
        } else {
            (0.5 + 0.5 * (PI * (t - 0.92) / 0.16).cos()).sqrt()
        };
        let phase_delay = delay + 0.45 * t.powi(8);
        let weight = if t < 0.92 {
            1.0
        } else if t > 1.08 {
            2.0
        } else {
            0.1
        };
        let mut corr = vec![0.0; taps];
        for (k, v) in corr.iter_mut().enumerate() {
            *v = weight * (w * k as f64).cos();
        }
        for (j, row) in gram.iter_mut().enumerate() {
            for (k, value) in row.iter_mut().enumerate() {
                *value += corr[j.abs_diff(k)];
            }
        }
        for (phase, b) in rhs.iter_mut().enumerate() {
            let effective_delay = phase_delay - phase as f64 / up as f64;
            for (k, v) in b.iter_mut().enumerate() {
                *v += weight * amplitude * (w * (k as f64 - effective_delay)).cos();
            }
        }
    }
    for j in 0..taps {
        let scale = gram[j][j];
        for value in &mut gram[j][j..] {
            *value /= scale;
        }
        for b in &mut rhs {
            b[j] /= scale;
        }
        for i in 0..taps {
            if i == j {
                continue;
            }
            let scale = gram[i][j];
            for k in j..taps {
                gram[i][k] -= scale * gram[j][k];
            }
            for b in &mut rhs {
                b[i] -= scale * b[j];
            }
        }
    }
    rhs.into_iter()
        .map(|b| {
            let sum: f64 = b.iter().sum();
            b.into_iter()
                .map(|v| (v / sum * 32768.0).round() as i32)
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_matches_whole_block_for_all_rate_pairs() {
        for input_rate in [8000, 12000, 16000] {
            let len = input_rate as usize / 10;
            let input: Vec<i16> = (0..len)
                .map(|i| (12000.0 * (i as f64 * 0.143).sin()) as i16)
                .collect();
            for output_rate in [8000, 12000, 16000, 24000, 48000] {
                let expected = resample_block(input_rate, output_rate, &input);
                let mut state = Resampler::new(input_rate, output_rate);
                let mut actual = Vec::new();
                for block in input.chunks(input_rate as usize / 100) {
                    let mut output = vec![0; output_rate as usize / 100];
                    state.process(block, &mut output);
                    actual.extend(output);
                }
                assert_eq!(actual, expected, "{input_rate} -> {output_rate}");
            }
        }
    }

    fn resample_block(input_rate: u32, output_rate: u32, input: &[i16]) -> Vec<i16> {
        let mut resampler = Resampler::new(input_rate, output_rate);
        let expected = input.len() * output_rate as usize / input_rate as usize;
        let mut output = vec![0_i16; expected];
        resampler.process(input, &mut output);
        output
    }

    #[test]
    fn constants_are_preserved() {
        for &(input_rate, output_rate) in &[
            (8000, 48000),
            (12000, 48000),
            (16000, 48000),
            (16000, 12000),
            (12000, 8000),
            (16000, 8000),
        ] {
            let input = vec![8000_i16; 480];
            let output = resample_block(input_rate, output_rate, &input);
            let settled = &output[output.len() / 2..];
            let average: f64 =
                settled.iter().map(|value| f64::from(*value)).sum::<f64>() / settled.len() as f64;
            assert!(
                (average - 8000.0).abs() < 60.0,
                "{input_rate} -> {output_rate}: average {average}"
            );
        }
    }

    #[test]
    fn sine_wave_is_preserved() {
        let input_rate = 8_000_u32;
        let output_rate = 48_000_u32;
        let frequency = 440.0_f64;
        let input: Vec<i16> = (0..800)
            .map(|index| {
                let phase =
                    2.0 * std::f64::consts::PI * frequency * index as f64 / f64::from(input_rate);
                (phase.sin() * 12000.0) as i16
            })
            .collect();
        let output = resample_block(input_rate, output_rate, &input);

        // The causal filter delays the signal; find its best alignment and
        // compare against the analytic 48 kHz sine outside the startup
        // transient.
        let expected: Vec<f64> = (0..output.len())
            .map(|index| {
                (2.0 * std::f64::consts::PI * frequency * index as f64 / f64::from(output_rate))
                    .sin()
            })
            .collect();
        let mut best = (0.0_f64, 0_usize);
        for lag in 0..80 {
            let count = output.len() - lag - 100;
            let mut numerator = 0.0;
            let mut left = 0.0;
            let mut right = 0.0;
            for index in 100..count {
                let actual = f64::from(output[index + lag]);
                let reference = expected[index];
                numerator += actual * reference;
                left += actual * actual;
                right += reference * reference;
            }
            let correlation = numerator / (left * right).sqrt();
            if correlation > best.0 {
                best = (correlation, lag);
            }
        }
        assert!(
            best.0 > 0.999,
            "8 -> 48 kHz resampler correlation is only {}",
            best.0
        );
    }

    #[test]
    fn downsampling_preserves_a_tone() {
        for &(input_rate, output_rate, frequency) in &[
            (16_000_u32, 8_000_u32, 600.0_f64),
            (16_000, 12_000, 900.0),
            (12_000, 8_000, 700.0),
        ] {
            let input: Vec<i16> = (0..960)
                .map(|index| {
                    let phase = 2.0 * std::f64::consts::PI * frequency * index as f64
                        / f64::from(input_rate);
                    (phase.sin() * 12000.0) as i16
                })
                .collect();
            let output = resample_block(input_rate, output_rate, &input);
            let mut best = (0.0_f64, 0_usize);
            for lag in 0..40 {
                let count = output.len() - lag - 80;
                let mut numerator = 0.0;
                let mut left = 0.0;
                let mut right = 0.0;
                for index in 80..count {
                    let actual = f64::from(output[index + lag]);
                    let reference = (2.0 * std::f64::consts::PI * frequency * index as f64
                        / f64::from(output_rate))
                    .sin();
                    numerator += actual * reference;
                    left += actual * actual;
                    right += reference * reference;
                }
                let correlation = numerator / (left * right).sqrt();
                if correlation > best.0 {
                    best = (correlation, lag);
                }
            }
            assert!(
                best.0 > 0.995,
                "{input_rate} -> {output_rate} Hz tone correlation is only {}",
                best.0
            );
        }
    }

    #[test]
    fn sample_count_is_exact_for_silk_frame_sizes() {
        for &(input_rate, output_rate) in &[
            (8000, 8000),
            (8000, 12000),
            (8000, 16000),
            (8000, 24000),
            (8000, 48000),
            (12000, 8000),
            (12000, 16000),
            (12000, 24000),
            (12000, 48000),
            (16000, 8000),
            (16000, 12000),
            (16000, 24000),
            (16000, 48000),
        ] {
            for &frame_ms in &[10_u32, 20] {
                let input = vec![0_i16; input_rate as usize / 1000 * frame_ms as usize];
                let output = resample_block(input_rate, output_rate, &input);
                assert_eq!(
                    output.len(),
                    output_rate as usize / 1000 * frame_ms as usize
                );
            }
        }
    }
}
