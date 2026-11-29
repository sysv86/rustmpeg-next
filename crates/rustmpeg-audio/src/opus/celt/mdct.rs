// SPDX-License-Identifier: Apache-2.0
//! Reference inverse MDCT, low-overlap window and de-emphasis.
//!
//! RFC 6716, Sections 4.3.7 and 4.3.7.2. These are mathematical synthesis
//! primitives; transient coefficient interleaving, the CELT gain convention
//! and post-filter must still be integrated and verified at packet level.

use std::f64::consts::{FRAC_PI_2, PI};

use super::CeltFrameSize;
use crate::opus::OpusError;

/// Number of overlapping samples, corresponding to 2.5 ms at 48 kHz.
pub const OVERLAP: usize = 120;

/// Exact de-emphasis coefficient represented by the value in Section 4.3.7.2.
pub const DEEMPHASIS_ALPHA: f64 = 27853.0 / 32768.0;

/// Evaluates the rising half of the Vorbis-derived CELT overlap window.
///
/// For n in 0..120, w(n) = sin(pi/2 * sin(pi/2 * (n+1/2)/120)^2).
/// Returns None outside the rising half.
#[must_use]
pub fn overlap_window(n: usize) -> Option<f64> {
    (n < OVERLAP).then(|| {
        let angle = FRAC_PI_2 * (n as f64 + 0.5) / OVERLAP as f64;
        (FRAC_PI_2 * angle.sin().powi(2)).sin()
    })
}

/// Builds the full 2N-sample low-overlap window: symmetric zero padding,
/// the rising overlap, a unity plateau, and the reflected overlap.
#[must_use]
pub fn low_overlap_window(frame: CeltFrameSize) -> Vec<f64> {
    let n = frame.samples();
    let pad = (n - OVERLAP) / 2;
    let mut window = vec![0.0; 2 * n];
    for i in 0..OVERLAP {
        let value = overlap_window(i).unwrap_or(0.0);
        window[pad + i] = value;
        window[2 * n - 1 - pad - i] = value;
    }
    window[pad + OVERLAP..2 * n - pad - OVERLAP].fill(1.0);
    window
}

/// Evaluates the inverse MDCT cosine sum with an explicit normalization.
///
/// For N coefficients, returns 2N samples of
/// scale * sum(k=0..N-1) X[k] cos(pi/N * (n+1/2+N/2)*(k+1/2)).
/// The explicit scale avoids conflating different forward-MDCT conventions.
/// With an unscaled forward cosine sum and the window below, 2/N gives
/// perfect reconstruction. This O(N^2) implementation is a reference, not
/// the eventual optimized packet-level synthesis path.
///
/// # Errors
/// Rejects invalid lengths, nonfinite inputs and nonfinite results.
pub fn inverse(
    frame: CeltFrameSize,
    coefficients: &[f64],
    scale: f64,
) -> Result<Vec<f64>, OpusError> {
    let n = frame.samples();
    if coefficients.len() != n
        || !scale.is_finite()
        || coefficients.iter().any(|value| !value.is_finite())
    {
        return Err(OpusError::Malformed("invalid CELT inverse MDCT input"));
    }
    let mut output = vec![0.0; 2 * n];
    for (sample, value) in output.iter_mut().enumerate() {
        let angle = PI / n as f64 * (sample as f64 + 0.5 + n as f64 / 2.0);
        *value = scale
            * coefficients
                .iter()
                .enumerate()
                .map(|(k, coefficient)| coefficient * (angle * (k as f64 + 0.5)).cos())
                .sum::<f64>();
    }
    if output.iter().any(|value| !value.is_finite()) {
        return Err(OpusError::Malformed("CELT inverse MDCT overflow"));
    }
    Ok(output)
}

/// Low-overlap synthesis state for one channel.
///
/// The zero-padded portions of the MDCT window are discarded. Each frame
/// emits N samples and retains its last 120 windowed samples for the next
/// frame. The fixed overlap permits changing transform size without changing
/// the size of the retained history.
#[derive(Debug, Clone)]
pub struct LowOverlap {
    tail: [f64; OVERLAP],
}

impl Default for LowOverlap {
    fn default() -> Self {
        Self {
            tail: [0.0; OVERLAP],
        }
    }
}

impl LowOverlap {
    /// Clears the previous frame's retained overlap.
    pub fn reset(&mut self) {
        self.tail.fill(0.0);
    }

    /// Applies the CELT window and overlap-add to one inverse MDCT result.
    ///
    /// `time` is a complete 2N-sample inverse transform, with the chosen
    /// normalization already applied. Returns N new output samples.
    ///
    /// # Errors
    /// Invalid input leaves the previous overlap unchanged.
    pub fn add(&mut self, frame: CeltFrameSize, time: &[f64]) -> Result<Vec<f64>, OpusError> {
        let n = frame.samples();
        if time.len() != 2 * n || time.iter().any(|value| !value.is_finite()) {
            return Err(OpusError::Malformed("invalid CELT overlap input"));
        }
        let pad = (n - OVERLAP) / 2;
        let window = low_overlap_window(frame);
        let mut active: Vec<_> = time[pad..2 * n - pad]
            .iter()
            .zip(&window[pad..2 * n - pad])
            .map(|(sample, weight)| sample * weight)
            .collect();
        for (sample, old) in active[..OVERLAP].iter_mut().zip(&self.tail) {
            *sample += old;
        }
        if active.iter().any(|value| !value.is_finite()) {
            return Err(OpusError::Malformed("CELT overlap overflow"));
        }
        self.tail.copy_from_slice(&active[n..]);
        active.truncate(n);
        Ok(active)
    }
}

/// One channel of the inverse pre-emphasis filter, Section 4.3.7.2.
#[derive(Debug, Clone, Default)]
pub struct Deemphasis {
    memory: f64,
}

impl Deemphasis {
    /// Clears the filter history.
    pub fn reset(&mut self) {
        self.memory = 0.0;
    }

    /// Applies y[n] = x[n] + alpha * y[n-1], retaining state between calls.
    ///
    /// # Errors
    /// Nonfinite input or output is rejected without updating history.
    pub fn process(&mut self, input: &[f64]) -> Result<Vec<f64>, OpusError> {
        let mut memory = self.memory;
        let mut output = Vec::with_capacity(input.len());
        for &sample in input {
            memory = sample + DEEMPHASIS_ALPHA * memory;
            if !memory.is_finite() {
                return Err(OpusError::Malformed("nonfinite CELT de-emphasis sample"));
            }
            output.push(memory);
        }
        self.memory = memory;
        Ok(output)
    }
}
