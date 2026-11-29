// SPDX-License-Identifier: Apache-2.0
//! Open Audio Renderer (OAR) for IAMF spatial audio.
//!
//! Renders channel-based (mono through 7.1.4) and scene-based Ambisonics
//! (FOA/HOA ACN/SN3D, channel and projection modes) Audio Elements to target
//! loudspeaker or stereo/binaural layouts with sample-accurate Mix Gain
//! automation.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use super::{
    element::ChannelLayout,
    mix::{MixGainAnimation, SoundSystem},
    obu::ObuError,
};
use crate::{FloatFrame, PcmFrame};

/// Demixing weights `(alpha, beta, gamma, delta)` for IAMF `dmixp_mode` 0..=6
/// (IAMF v2.0 Table 5).
#[must_use]
pub const fn demixing_weights(dmixp_mode: u8) -> (f64, f64, f64, f64) {
    match dmixp_mode {
        0 => (1.0, 1.0, FRAC_1_SQRT_2, FRAC_1_SQRT_2),
        1 => (FRAC_1_SQRT_2, FRAC_1_SQRT_2, FRAC_1_SQRT_2, FRAC_1_SQRT_2),
        2 => (FRAC_1_SQRT_2, 0.866_025_4, FRAC_1_SQRT_2, 0.866_025_4),
        3 => (FRAC_1_SQRT_2, 0.866_025_4, 0.866_025_4, 0.866_025_4),
        4 => (1.0, 0.866_025_4, FRAC_1_SQRT_2, 0.866_025_4),
        5 => (1.0, 1.0, FRAC_1_SQRT_2, FRAC_1_SQRT_2),
        _ => (FRAC_1_SQRT_2, FRAC_1_SQRT_2, FRAC_1_SQRT_2, FRAC_1_SQRT_2),
    }
}

/// Applies a projection-mode Ambisonics Q15 demixing matrix (`out_ch x in_ch`)
/// to recover ACN/SN3D Ambisonics channels from coded substream planes.
pub fn apply_ambisonics_projection(
    in_planes: &[Vec<f64>],
    out_channels: usize,
    demixing_matrix_q15: &[i16],
) -> Result<Vec<Vec<f64>>, ObuError> {
    let in_channels = in_planes.len();
    if in_channels == 0 || demixing_matrix_q15.len() != out_channels * in_channels {
        return Err(ObuError::Malformed("invalid Ambisonics projection matrix"));
    }
    let samples = in_planes[0].len();
    let mut out = vec![vec![0.0f64; samples]; out_channels];
    for (o, out_plane) in out.iter_mut().enumerate() {
        for (i, in_plane) in in_planes.iter().enumerate() {
            // Matrix is column-major in IAMF §3.6.2 (output_channel_count rows x in_channels cols).
            let gain = f64::from(demixing_matrix_q15[i * out_channels + o]) / 32768.0;
            if gain == 0.0 {
                continue;
            }
            for (dst, &src) in out_plane.iter_mut().zip(in_plane) {
                *dst += gain * src;
            }
        }
    }
    Ok(out)
}

/// Evaluates real SN3D spherical harmonics up to order 4 (ACN channel ordering)
/// at azimuth `az` (radians, +left) and elevation `el` (radians, +up).
fn eval_sn3d_acn(order: usize, az: f64, el: f64) -> Vec<f64> {
    let count = (order + 1) * (order + 1);
    let mut y = vec![0.0; count];
    let cos_el = el.cos();
    let sin_el = el.sin();
    // Order 0: Y_0^0 = 1
    y[0] = 1.0;
    if order == 0 {
        return y;
    }
    // Order 1 (SN3D): ACN 1 (Y, -1), 2 (Z, 0), 3 (X, +1)
    y[1] = cos_el * az.sin();
    y[2] = sin_el;
    y[3] = cos_el * az.cos();
    if order == 1 {
        return y;
    }
    // Order 2 (SN3D): ACN 4..=8
    let s3_2 = 3.0f64.sqrt() / 2.0;
    y[4] = s3_2 * cos_el * cos_el * (2.0 * az).sin();
    y[5] = 3.0f64.sqrt() * sin_el * cos_el * az.sin();
    y[6] = 0.5 * (3.0 * sin_el * sin_el - 1.0);
    y[7] = 3.0f64.sqrt() * sin_el * cos_el * az.cos();
    y[8] = s3_2 * cos_el * cos_el * (2.0 * az).cos();
    if order == 2 {
        return y;
    }
    // Order 3 (SN3D): ACN 9..=15
    let c3 = cos_el * cos_el * cos_el;
    let c2s = cos_el * cos_el * sin_el;
    let s2 = sin_el * sin_el;
    y[9] = (5.0 / 8.0f64).sqrt() * c3 * (3.0 * az).sin();
    y[10] = (15.0f64).sqrt() / 2.0 * c2s * (2.0 * az).sin();
    y[11] = (3.0 / 8.0f64).sqrt() * cos_el * (5.0 * s2 - 1.0) * az.sin();
    y[12] = 0.5 * sin_el * (5.0 * s2 - 3.0);
    y[13] = (3.0 / 8.0f64).sqrt() * cos_el * (5.0 * s2 - 1.0) * az.cos();
    y[14] = (15.0f64).sqrt() / 2.0 * c2s * (2.0 * az).cos();
    y[15] = (5.0 / 8.0f64).sqrt() * c3 * (3.0 * az).cos();
    if order == 3 {
        return y;
    }
    // Order 4 (SN3D): ACN 16..=24
    let c4 = c3 * cos_el;
    let c3s = c3 * sin_el;
    y[16] = (35.0 / 64.0f64).sqrt() * c4 * (4.0 * az).sin();
    y[17] = (35.0 / 8.0f64).sqrt() * c3s * (3.0 * az).sin();
    y[18] = (5.0 / 16.0f64).sqrt() * cos_el * cos_el * (7.0 * s2 - 1.0) * (2.0 * az).sin();
    y[19] = (5.0 / 8.0f64).sqrt() * cos_el * sin_el * (7.0 * s2 - 3.0) * az.sin();
    y[20] = 0.125 * (35.0 * s2 * s2 - 30.0 * s2 + 3.0);
    y[21] = (5.0 / 8.0f64).sqrt() * cos_el * sin_el * (7.0 * s2 - 3.0) * az.cos();
    y[22] = (5.0 / 16.0f64).sqrt() * cos_el * cos_el * (7.0 * s2 - 1.0) * (2.0 * az).cos();
    y[23] = (35.0 / 8.0f64).sqrt() * c3s * (3.0 * az).cos();
    y[24] = (35.0 / 64.0f64).sqrt() * c4 * (4.0 * az).cos();
    y
}

/// Speaker azimuth/elevation angles (degrees, +left/+up) for standard layouts.
fn speaker_directions(target: SoundSystem) -> &'static [(f64, f64)] {
    match target {
        SoundSystem::Mono => &[(0.0, 0.0)],
        SoundSystem::Stereo | SoundSystem::Binaural | SoundSystem::Other(_) => {
            &[(30.0, 0.0), (-30.0, 0.0)]
        }
        SoundSystem::Surround51 => &[
            (30.0, 0.0),
            (-30.0, 0.0),
            (0.0, 0.0),
            (0.0, 0.0), // LFE (zeroed during Ambisonics decode)
            (110.0, 0.0),
            (-110.0, 0.0),
        ],
        SoundSystem::Surround312 => &[
            (30.0, 0.0),
            (-30.0, 0.0),
            (0.0, 0.0),
            (0.0, 0.0),
            (30.0, 30.0),
            (-30.0, 30.0),
        ],
        SoundSystem::Surround512 => &[
            (30.0, 0.0),
            (-30.0, 0.0),
            (0.0, 0.0),
            (0.0, 0.0),
            (110.0, 0.0),
            (-110.0, 0.0),
            (30.0, 30.0),
            (-30.0, 30.0),
        ],
        SoundSystem::Surround514 => &[
            (30.0, 0.0),
            (-30.0, 0.0),
            (0.0, 0.0),
            (0.0, 0.0),
            (110.0, 0.0),
            (-110.0, 0.0),
            (30.0, 30.0),
            (-30.0, 30.0),
            (110.0, 30.0),
            (-110.0, 30.0),
        ],
        SoundSystem::Surround71 => &[
            (30.0, 0.0),
            (-30.0, 0.0),
            (0.0, 0.0),
            (0.0, 0.0),
            (90.0, 0.0),
            (-90.0, 0.0),
            (135.0, 0.0),
            (-135.0, 0.0),
        ],
        SoundSystem::Surround712 => &[
            (30.0, 0.0),
            (-30.0, 0.0),
            (0.0, 0.0),
            (0.0, 0.0),
            (90.0, 0.0),
            (-90.0, 0.0),
            (135.0, 0.0),
            (-135.0, 0.0),
            (30.0, 30.0),
            (-30.0, 30.0),
        ],
        SoundSystem::Surround714 => &[
            (30.0, 0.0),
            (-30.0, 0.0),
            (0.0, 0.0),
            (0.0, 0.0),
            (90.0, 0.0),
            (-90.0, 0.0),
            (135.0, 0.0),
            (-135.0, 0.0),
            (30.0, 30.0),
            (-30.0, 30.0),
            (110.0, 30.0),
            (-110.0, 30.0),
        ],
    }
}

/// Renders ACN/SN3D Ambisonics planes (`(N+1)^2` channels) to `target` layout.
pub fn render_ambisonics(
    acn_planes: &[Vec<f64>],
    target: SoundSystem,
) -> Result<Vec<Vec<f64>>, ObuError> {
    let ch = acn_planes.len();
    let order = match ch {
        1 => 0,
        4 => 1,
        9 => 2,
        16 => 3,
        25 => 4,
        _ => return Err(ObuError::Malformed("invalid Ambisonics channel count")),
    };
    let samples = acn_planes[0].len();
    let dirs = speaker_directions(target);
    let mut out = vec![vec![0.0f64; samples]; dirs.len()];
    let has_lfe = dirs.len() >= 6;
    let active_speakers = if has_lfe { dirs.len() - 1 } else { dirs.len() };
    let norm = 1.0 / (active_speakers as f64).sqrt();

    for (spk_idx, &(az_deg, el_deg)) in dirs.iter().enumerate() {
        if has_lfe && spk_idx == 3 {
            continue;
        }
        let sh = eval_sn3d_acn(order, az_deg * PI / 180.0, el_deg * PI / 180.0);
        for (a_idx, &w) in sh.iter().enumerate() {
            let gain = w * norm;
            if gain.abs() < 1e-12 {
                continue;
            }
            for (dst, &src) in out[spk_idx].iter_mut().zip(&acn_planes[a_idx]) {
                *dst += gain * src;
            }
        }
    }
    Ok(out)
}

/// Renders a channel-based Audio Element from `source` layout to `target` layout
/// using ITU-R BS.2051 / IAMF downmix/upmix coefficients.
pub fn render_channel_layout(
    planes: &[Vec<f64>],
    source: ChannelLayout,
    target: SoundSystem,
) -> Result<Vec<Vec<f64>>, ObuError> {
    let samples = planes.first().map_or(0, Vec::len);
    let out_ch = target.channels();
    let mut out = vec![vec![0.0f64; samples]; out_ch];
    if planes.is_empty() {
        return Ok(out);
    }

    // Fast path: identical channel geometry.
    if (source == ChannelLayout::Mono && target == SoundSystem::Mono && planes.len() == 1)
        || (matches!(source, ChannelLayout::Stereo | ChannelLayout::Binaural)
            && matches!(target, SoundSystem::Stereo | SoundSystem::Binaural)
            && planes.len() == 2)
        || (source == ChannelLayout::Surround51
            && target == SoundSystem::Surround51
            && planes.len() == 6)
        || (source == ChannelLayout::Surround71
            && target == SoundSystem::Surround71
            && planes.len() == 8)
        || (source == ChannelLayout::Surround714
            && target == SoundSystem::Surround714
            && planes.len() == 12)
    {
        return Ok(planes.to_vec());
    }

    // First fold any source layout into stereo (L, R) if target is Mono or Stereo/Binaural.
    if matches!(
        target,
        SoundSystem::Mono | SoundSystem::Stereo | SoundSystem::Binaural | SoundSystem::Other(_)
    ) {
        let mut left = vec![0.0f64; samples];
        let mut right = vec![0.0f64; samples];
        let add_scaled = |dst: &mut [f64], src: &[f64], g: f64| {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d += g * s;
            }
        };
        match source {
            ChannelLayout::Mono => {
                add_scaled(&mut left, &planes[0], FRAC_1_SQRT_2);
                add_scaled(&mut right, &planes[0], FRAC_1_SQRT_2);
            }
            ChannelLayout::Stereo | ChannelLayout::Binaural => {
                left.copy_from_slice(&planes[0]);
                if planes.len() > 1 {
                    right.copy_from_slice(&planes[1]);
                }
            }
            _ => {
                // IAMF coupled-first channel order:
                // 0: L, 1: R, then extra coupled pairs (Ls/Rs, Lss/Rss, Ltf/Rtf, Ltb/Rtb),
                // then uncoupled (C, LFE).
                let (coupled, mono) = source.substream_counts();
                let coupled_ch = usize::from(coupled) * 2;
                if planes.len() >= 2 {
                    add_scaled(&mut left, &planes[0], 1.0);
                    add_scaled(&mut right, &planes[1], 1.0);
                }
                // Extra coupled surround / height pairs at -3 dB.
                for pair in 1..usize::from(coupled) {
                    let li = pair * 2;
                    let ri = pair * 2 + 1;
                    if ri < planes.len() {
                        add_scaled(&mut left, &planes[li], FRAC_1_SQRT_2);
                        add_scaled(&mut right, &planes[ri], FRAC_1_SQRT_2);
                    }
                }
                // Center channel at -3 dB into both L and R; skip LFE per BS.2051.
                if mono >= 1 && coupled_ch < planes.len() {
                    add_scaled(&mut left, &planes[coupled_ch], FRAC_1_SQRT_2);
                    add_scaled(&mut right, &planes[coupled_ch], FRAC_1_SQRT_2);
                }
            }
        }
        if target == SoundSystem::Mono {
            for i in 0..samples {
                out[0][i] = 0.5 * (left[i] + right[i]);
            }
        } else {
            out[0] = left;
            out[1] = right;
        }
        return Ok(out);
    }

    // Upmix / channel-map to multichannel target (5.1 / 7.1 / 7.1.4 etc.).
    let copy_count = planes.len().min(out_ch);
    for ch in 0..copy_count {
        out[ch].copy_from_slice(&planes[ch]);
    }
    Ok(out)
}

/// Open Audio Renderer (OAR) mixing multiple rendered Audio Elements with
/// per-element and output mix gain automation.
#[derive(Debug, Clone)]
pub struct OarRenderer {
    target: SoundSystem,
    sample_rate: u32,
}

impl OarRenderer {
    /// Creates a renderer targeting the specified loudspeaker or binaural layout.
    #[must_use]
    pub const fn new(target: SoundSystem, sample_rate: u32) -> Self {
        Self {
            target,
            sample_rate,
        }
    }

    /// Target output layout.
    #[must_use]
    pub const fn target(&self) -> SoundSystem {
        self.target
    }

    /// Mixes a set of `(planes, element_gain)` inputs into a single [`FloatFrame`],
    /// applying `output_gain` after summation.
    pub fn mix(
        &self,
        elements: &[(&[Vec<f64>], MixGainAnimation)],
        output_gain: MixGainAnimation,
        sample_number: u64,
    ) -> Result<FloatFrame, ObuError> {
        let out_ch = self.target.channels();
        let samples = elements
            .first()
            .and_then(|(p, _)| p.first())
            .map_or(0, Vec::len);
        let mut mixed = vec![vec![0.0f64; samples]; out_ch];
        let denom = samples.saturating_sub(1).max(1) as f64;

        for (planes, gain) in elements {
            if planes.len() != out_ch || planes.iter().any(|p| p.len() != samples) {
                return Err(ObuError::Malformed("mismatched OAR element geometry"));
            }
            for (dst_plane, src_plane) in mixed.iter_mut().zip(*planes) {
                for (i, (dst, &src)) in dst_plane.iter_mut().zip(src_plane).enumerate() {
                    let g = gain.linear_gain(i as f64 / denom);
                    *dst += g * src;
                }
            }
        }

        for plane in &mut mixed {
            for (i, sample) in plane.iter_mut().enumerate() {
                *sample *= output_gain.linear_gain(i as f64 / denom);
            }
        }

        Ok(FloatFrame {
            sample_rate: self.sample_rate,
            channels: out_ch as u8,
            sample_number,
            planes: mixed,
        })
    }

    /// Convenience helper converting an integer [`PcmFrame`] to normalized `f64` planes.
    pub fn pcm_to_planes(frame: &PcmFrame) -> Result<Vec<Vec<f64>>, ObuError> {
        Ok(frame.to_float()?.planes)
    }
}
