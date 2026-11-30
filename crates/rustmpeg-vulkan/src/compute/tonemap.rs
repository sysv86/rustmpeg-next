// SPDX-License-Identifier: Apache-2.0
//! HDR10 (SMPTE ST 2084 PQ, BT.2020) to SDR (BT.709 / sRGB) tone mapping on
//! Vulkan Compute.
//!
//! Input frames are packed RGBA16 little-endian (`u16` per channel, 8 bytes per
//! pixel, representing normalized PQ signal `0..=65535 -> 0.0..=1.0`). Output
//! frames are tightly packed RGBA8 SDR (`0..=255`).
//!
//! Supported tone-mapping operators:
//! * [`ToneMapMode::Bt2390`] — ITU-R BT.2390 EETF Hermite roll-off in PQ
//!   perceptual luminance space;
//! * [`ToneMapMode::Reinhard`] — extended luminance-preserving Reinhard curve;
//! * [`ToneMapMode::AcesFilmic`] — Narkowicz ACES filmic approximation.

use crate::compute::{Batch, Compute, GpuBuffer, Kernel};
use crate::error::VulkanError;

/// HDR-to-SDR tone-mapping operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ToneMapMode {
    /// ITU-R BT.2390 perceptual EETF roll-off.
    Bt2390 = 0,
    /// Luminance-preserving extended Reinhard operator.
    Reinhard = 1,
    /// ACES filmic S-curve approximation.
    AcesFilmic = 2,
}

/// Parameters controlling HDR-to-SDR tone mapping.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ToneMapParams {
    /// Tone-mapping operator.
    pub mode: ToneMapMode,
    /// Mastering display peak luminance in nits (default `1000.0`).
    pub source_peak_nits: f32,
    /// Target SDR display peak luminance in nits (default `203.0`, ITU-R BT.2408).
    pub target_peak_nits: f32,
}

impl Default for ToneMapParams {
    fn default() -> Self {
        Self {
            mode: ToneMapMode::Bt2390,
            source_peak_nits: 1000.0,
            target_peak_nits: 203.0,
        }
    }
}

const SHADER: &str = r#"
struct Params {
    width: u32,
    height: u32,
    mode: u32,
    _pad: u32,
    source_peak_nits: f32,
    target_peak_nits: f32,
    e_max: f32,
    max_lum: f32,
    ks: f32,
    _pad2: f32,
    _pad3: f32,
    _pad4: f32,
};

@group(0) @binding(0) var<storage, read> src_rgba16: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst_rgba8: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;

const PQ_M1: f32 = 0.1593017578125;
const PQ_M2: f32 = 78.84375;
const PQ_C1: f32 = 0.8359375;
const PQ_C2: f32 = 18.8515625;
const PQ_C3: f32 = 18.6875;

fn pq_to_nits(e: f32) -> f32 {
    let clamped = clamp(e, 0.0, 1.0);
    let p = pow(clamped, 1.0 / PQ_M2);
    let num = max(p - PQ_C1, 0.0);
    let den = max(PQ_C2 - PQ_C3 * p, 1e-6);
    return pow(num / den, 1.0 / PQ_M1) * 10000.0;
}

fn nits_to_pq(nits: f32) -> f32 {
    let y = clamp(nits / 10000.0, 0.0, 1.0);
    let ym = pow(y, PQ_M1);
    return pow((PQ_C1 + PQ_C2 * ym) / (1.0 + PQ_C3 * ym), PQ_M2);
}

fn bt2020_to_bt709(rgb: vec3<f32>) -> vec3<f32> {
    let r =  1.6604910 * rgb.x - 0.5876411 * rgb.y - 0.0728499 * rgb.z;
    let g = -0.1245505 * rgb.x + 1.1328999 * rgb.y - 0.0083494 * rgb.z;
    let b = -0.0181508 * rgb.x - 0.1005789 * rgb.y + 1.1187297 * rgb.z;
    return max(vec3<f32>(r, g, b), vec3<f32>(0.0));
}

fn bt709_oetf(v: f32) -> f32 {
    let c = clamp(v, 0.0, 1.0);
    if (c < 0.018) {
        return 4.5 * c;
    }
    return 1.099 * pow(c, 0.45) - 0.099;
}

fn tonemap_bt2390(rgb_nits: vec3<f32>, dst_peak: f32, e_max: f32, max_lum: f32, ks: f32) -> vec3<f32> {
    let luma = 0.2627 * rgb_nits.x + 0.6780 * rgb_nits.y + 0.0593 * rgb_nits.z;
    if (luma <= 1e-6) {
        return vec3<f32>(0.0);
    }
    let e1 = nits_to_pq(luma) / e_max;

    var e2 = e1;
    if (e1 >= ks && ks < 1.0) {
        let t = clamp((e1 - ks) / max(1.0 - ks, 1e-5), 0.0, 1.0);
        let t2 = t * t;
        let t3 = t2 * t;
        e2 = (2.0 * t3 - 3.0 * t2 + 1.0) * ks
           + (t3 - 2.0 * t2 + t) * (1.0 - ks)
           + (-2.0 * t3 + 3.0 * t2) * max_lum;
    }
    let out_nits = pq_to_nits(e2 * e_max);
    let scale = out_nits / luma;
    return (rgb_nits * scale) / max(dst_peak, 1.0);
}

fn tonemap_reinhard(rgb_nits: vec3<f32>, src_peak: f32, dst_peak: f32) -> vec3<f32> {
    let scaled = rgb_nits / max(dst_peak, 1.0);
    let luma = 0.2627 * scaled.x + 0.6780 * scaled.y + 0.0593 * scaled.z;
    if (luma <= 1e-6) {
        return vec3<f32>(0.0);
    }
    let l_white = max(src_peak / max(dst_peak, 1.0), 1.0);
    let l_out = (luma * (1.0 + luma / (l_white * l_white))) / (1.0 + luma);
    return scaled * (l_out / luma);
}

fn tonemap_aces(rgb_nits: vec3<f32>, dst_peak: f32) -> vec3<f32> {
    let x = max(rgb_nits / max(dst_peak, 1.0), vec3<f32>(0.0));
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.width || id.y >= params.height) {
        return;
    }
    let pixel = id.y * params.width + id.x;
    let w0 = src_rgba16[pixel * 2u];
    let w1 = src_rgba16[pixel * 2u + 1u];

    let r_pq = f32(w0 & 0xffffu) / 65535.0;
    let g_pq = f32((w0 >> 16u) & 0xffffu) / 65535.0;
    let b_pq = f32(w1 & 0xffffu) / 65535.0;
    let a8 = ((w1 >> 16u) & 0xffffu) >> 8u;

    let rgb_nits = vec3<f32>(pq_to_nits(r_pq), pq_to_nits(g_pq), pq_to_nits(b_pq));
    var mapped: vec3<f32>;
    if (params.mode == 0u) {
        mapped = tonemap_bt2390(rgb_nits, params.target_peak_nits, params.e_max, params.max_lum, params.ks);
    } else if (params.mode == 1u) {
        mapped = tonemap_reinhard(rgb_nits, params.source_peak_nits, params.target_peak_nits);
    } else {
        mapped = tonemap_aces(rgb_nits, params.target_peak_nits);
    }

    let sdr_linear = bt2020_to_bt709(mapped);
    let r8 = u32(clamp(round(bt709_oetf(sdr_linear.x) * 255.0), 0.0, 255.0));
    let g8 = u32(clamp(round(bt709_oetf(sdr_linear.y) * 255.0), 0.0, 255.0));
    let b8 = u32(clamp(round(bt709_oetf(sdr_linear.z) * 255.0), 0.0, 255.0));

    dst_rgba8[pixel] = r8 | (g8 << 8u) | (b8 << 16u) | (a8 << 24u);
}
"#;

/// Compiled HDR10 PQ-to-SDR tone-mapping kernel.
#[derive(Debug)]
pub struct ToneMapKernel {
    compute: Compute,
    kernel: Kernel,
}

impl ToneMapKernel {
    /// Compiles the tone-mapping shader.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError::Kernel`] when the shader does not compile.
    pub fn new(compute: &Compute) -> Result<Self, VulkanError> {
        Ok(Self {
            compute: compute.clone(),
            kernel: compute.kernel(SHADER, "main")?,
        })
    }

    /// Records an in-VRAM HDR10 PQ RGBA16 to SDR RGBA8 tone-mapping pass into
    /// an existing [`Batch`].
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError::InvalidConfig`] for invalid dimensions or
    /// parameters, and propagates uniform allocation and dispatch failures.
    pub fn record(
        &self,
        batch: &mut Batch<'_>,
        src_rgba16: &GpuBuffer,
        dst_rgba8: &GpuBuffer,
        width: u32,
        height: u32,
        params: ToneMapParams,
    ) -> Result<GpuBuffer, VulkanError> {
        validate_params(width, height, params)?;
        let uniform = self.compute.uniform(&params_bytes(width, height, params))?;
        batch.dispatch(
            &self.kernel,
            &[src_rgba16, dst_rgba8, &uniform],
            [width.div_ceil(16), height.div_ceil(16), 1],
        )?;
        Ok(uniform)
    }

    /// Tone-maps a packed PQ RGBA16 (little-endian `u16` channels) frame to
    /// SDR BT.709 RGBA8.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError::InvalidConfig`] on malformed dimensions,
    /// parameters, or input byte length.
    pub fn tonemap_pq_rgba16_to_sdr(
        &self,
        rgba16_le: &[u8],
        width: u32,
        height: u32,
        params: ToneMapParams,
    ) -> Result<Vec<u8>, VulkanError> {
        validate_params(width, height, params)?;
        let expected = u64::from(width) * u64::from(height) * 8;
        if rgba16_le.len() as u64 != expected {
            return Err(VulkanError::InvalidConfig(format!(
                "RGBA16 input has {} bytes, expected {expected} for {width}x{height}",
                rgba16_le.len()
            )));
        }
        let dst_len = usize::try_from(u64::from(width) * u64::from(height) * 4).map_err(|_| {
            VulkanError::BufferTooLarge {
                requested: u64::from(width) * u64::from(height) * 4,
                limit: usize::MAX as u64,
            }
        })?;

        let src_buf = self.compute.upload(rgba16_le)?;
        let dst_buf = self.compute.allocate(dst_len)?;
        let mut batch = self.compute.batch();
        let _u = self.record(&mut batch, &src_buf, &dst_buf, width, height, params)?;
        let read = batch.read(&dst_buf, dst_len)?;
        let mut results = batch.submit()?;
        Ok(std::mem::take(&mut results[read]))
    }
}

/// CPU reference implementation of [`ToneMapKernel::tonemap_pq_rgba16_to_sdr`].
///
/// # Errors
///
/// Returns [`VulkanError::InvalidConfig`] on malformed dimensions, parameters,
/// or input byte length.
pub fn tonemap_pq_rgba16_to_sdr_cpu(
    rgba16_le: &[u8],
    width: u32,
    height: u32,
    params: ToneMapParams,
) -> Result<Vec<u8>, VulkanError> {
    validate_params(width, height, params)?;
    let expected = u64::from(width) * u64::from(height) * 8;
    if rgba16_le.len() as u64 != expected {
        return Err(VulkanError::InvalidConfig(format!(
            "RGBA16 input has {} bytes, expected {expected} for {width}x{height}",
            rgba16_le.len()
        )));
    }
    let pixels = (width as usize) * (height as usize);
    let mut out = vec![0_u8; pixels * 4];
    for p in 0..pixels {
        let off = p * 8;
        let r_pq = f32::from(u16::from_le_bytes([rgba16_le[off], rgba16_le[off + 1]])) / 65535.0;
        let g_pq =
            f32::from(u16::from_le_bytes([rgba16_le[off + 2], rgba16_le[off + 3]])) / 65535.0;
        let b_pq =
            f32::from(u16::from_le_bytes([rgba16_le[off + 4], rgba16_le[off + 5]])) / 65535.0;
        let a8 = (u16::from_le_bytes([rgba16_le[off + 6], rgba16_le[off + 7]]) >> 8) as u8;

        let rgb_nits = [pq_to_nits(r_pq), pq_to_nits(g_pq), pq_to_nits(b_pq)];
        let mapped = match params.mode {
            ToneMapMode::Bt2390 => {
                tonemap_bt2390_cpu(rgb_nits, params.source_peak_nits, params.target_peak_nits)
            }
            ToneMapMode::Reinhard => {
                tonemap_reinhard_cpu(rgb_nits, params.source_peak_nits, params.target_peak_nits)
            }
            ToneMapMode::AcesFilmic => tonemap_aces_cpu(rgb_nits, params.target_peak_nits),
        };
        let sdr = bt2020_to_bt709(mapped);
        let dst = p * 4;
        out[dst] = (bt709_oetf(sdr[0]) * 255.0).round().clamp(0.0, 255.0) as u8;
        out[dst + 1] = (bt709_oetf(sdr[1]) * 255.0).round().clamp(0.0, 255.0) as u8;
        out[dst + 2] = (bt709_oetf(sdr[2]) * 255.0).round().clamp(0.0, 255.0) as u8;
        out[dst + 3] = a8;
    }
    Ok(out)
}

const PQ_M1: f32 = 0.159_301_76;
const PQ_M2: f32 = 78.843_75;
const PQ_C1: f32 = 0.835_937_5;
const PQ_C2: f32 = 2413.0 / 128.0;
const PQ_C3: f32 = 18.687_5;

fn pq_to_nits(e: f32) -> f32 {
    let clamped = e.clamp(0.0, 1.0);
    let p = clamped.powf(1.0 / PQ_M2);
    let num = (p - PQ_C1).max(0.0);
    let den = (PQ_C2 - PQ_C3 * p).max(1e-6);
    (num / den).powf(1.0 / PQ_M1) * 10_000.0
}

fn nits_to_pq(nits: f32) -> f32 {
    let y = (nits / 10_000.0).clamp(0.0, 1.0);
    let ym = y.powf(PQ_M1);
    ((PQ_C1 + PQ_C2 * ym) / (1.0 + PQ_C3 * ym)).powf(PQ_M2)
}

fn bt2020_to_bt709(rgb: [f32; 3]) -> [f32; 3] {
    [
        (1.660_491 * rgb[0] - 0.587_641_1 * rgb[1] - 0.072_849_9 * rgb[2]).max(0.0),
        (-0.124_550_5 * rgb[0] + 1.132_899_9 * rgb[1] - 0.008_349_4 * rgb[2]).max(0.0),
        (-0.018_150_8 * rgb[0] - 0.100_578_9 * rgb[1] + 1.118_729_7 * rgb[2]).max(0.0),
    ]
}

fn bt709_oetf(v: f32) -> f32 {
    let c = v.clamp(0.0, 1.0);
    if c < 0.018 {
        4.5 * c
    } else {
        1.099 * c.powf(0.45) - 0.099
    }
}

fn tonemap_bt2390_cpu(rgb_nits: [f32; 3], src_peak: f32, dst_peak: f32) -> [f32; 3] {
    let luma = 0.2627 * rgb_nits[0] + 0.6780 * rgb_nits[1] + 0.0593 * rgb_nits[2];
    if luma <= 1e-6 {
        return [0.0; 3];
    }
    let e_max = nits_to_pq(src_peak).max(1e-4);
    let max_lum = nits_to_pq(dst_peak) / e_max;
    let ks = 1.5 * max_lum - 0.5;
    let e1 = nits_to_pq(luma) / e_max;
    let e2 = if e1 >= ks && ks < 1.0 {
        let t = ((e1 - ks) / (1.0 - ks).max(1e-5)).clamp(0.0, 1.0);
        let t2 = t * t;
        let t3 = t2 * t;
        (2.0 * t3 - 3.0 * t2 + 1.0) * ks
            + (t3 - 2.0 * t2 + t) * (1.0 - ks)
            + (-2.0 * t3 + 3.0 * t2) * max_lum
    } else {
        e1
    };
    let out_nits = pq_to_nits(e2 * e_max);
    let scale = out_nits / luma;
    let denom = dst_peak.max(1.0);
    [
        rgb_nits[0] * scale / denom,
        rgb_nits[1] * scale / denom,
        rgb_nits[2] * scale / denom,
    ]
}

fn tonemap_reinhard_cpu(rgb_nits: [f32; 3], src_peak: f32, dst_peak: f32) -> [f32; 3] {
    let denom = dst_peak.max(1.0);
    let scaled = [
        rgb_nits[0] / denom,
        rgb_nits[1] / denom,
        rgb_nits[2] / denom,
    ];
    let luma = 0.2627 * scaled[0] + 0.6780 * scaled[1] + 0.0593 * scaled[2];
    if luma <= 1e-6 {
        return [0.0; 3];
    }
    let l_white = (src_peak / denom).max(1.0);
    let l_out = (luma * (1.0 + luma / (l_white * l_white))) / (1.0 + luma);
    let s = l_out / luma;
    [scaled[0] * s, scaled[1] * s, scaled[2] * s]
}

fn tonemap_aces_cpu(rgb_nits: [f32; 3], dst_peak: f32) -> [f32; 3] {
    let denom = dst_peak.max(1.0);
    let map = |v: f32| {
        let x = (v / denom).max(0.0);
        ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0)
    };
    [map(rgb_nits[0]), map(rgb_nits[1]), map(rgb_nits[2])]
}

fn validate_params(width: u32, height: u32, params: ToneMapParams) -> Result<(), VulkanError> {
    if width == 0 || height == 0 {
        return Err(VulkanError::InvalidConfig(
            "tone map dimensions must be non-zero".to_owned(),
        ));
    }
    if !params.source_peak_nits.is_finite()
        || params.source_peak_nits <= 0.0
        || !params.target_peak_nits.is_finite()
        || params.target_peak_nits <= 0.0
    {
        return Err(VulkanError::InvalidConfig(
            "tone map peak luminance values must be positive finite floats".to_owned(),
        ));
    }
    Ok(())
}

fn params_bytes(width: u32, height: u32, params: ToneMapParams) -> [u8; 48] {
    let e_max = nits_to_pq(params.source_peak_nits).max(1e-4);
    let max_lum = nits_to_pq(params.target_peak_nits) / e_max;
    let ks = 1.5 * max_lum - 0.5;
    let mut bytes = [0_u8; 48];
    bytes[0..4].copy_from_slice(&width.to_le_bytes());
    bytes[4..8].copy_from_slice(&height.to_le_bytes());
    bytes[8..12].copy_from_slice(&(params.mode as u32).to_le_bytes());
    bytes[16..20].copy_from_slice(&params.source_peak_nits.to_le_bytes());
    bytes[20..24].copy_from_slice(&params.target_peak_nits.to_le_bytes());
    bytes[24..28].copy_from_slice(&e_max.to_le_bytes());
    bytes[28..32].copy_from_slice(&max_lum.to_le_bytes());
    bytes[32..36].copy_from_slice(&ks.to_le_bytes());
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_pq_rgba16(width: u32, height: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity((width * height * 8) as usize);
        for i in 0..width * height {
            let r = ((i * 257 + 1000) % 65536) as u16;
            let g = ((i * 521 + 5000) % 65536) as u16;
            let b = ((i * 131 + 2000) % 65536) as u16;
            let a = 65535_u16;
            out.extend_from_slice(&r.to_le_bytes());
            out.extend_from_slice(&g.to_le_bytes());
            out.extend_from_slice(&b.to_le_bytes());
            out.extend_from_slice(&a.to_le_bytes());
        }
        out
    }

    #[test]
    fn gpu_tonemap_matches_cpu_within_one_lsb_across_all_modes() {
        let Ok(compute) = Compute::new() else {
            return;
        };
        let kernel = ToneMapKernel::new(&compute).expect("tonemap compiles");
        let input = synthetic_pq_rgba16(64, 48);
        for mode in [
            ToneMapMode::Bt2390,
            ToneMapMode::Reinhard,
            ToneMapMode::AcesFilmic,
        ] {
            let params = ToneMapParams {
                mode,
                ..ToneMapParams::default()
            };
            let gpu = kernel
                .tonemap_pq_rgba16_to_sdr(&input, 64, 48, params)
                .expect("GPU tonemap");
            let cpu = tonemap_pq_rgba16_to_sdr_cpu(&input, 64, 48, params).expect("CPU tonemap");
            assert_eq!(gpu.len(), cpu.len());
            let max_diff = gpu
                .iter()
                .zip(&cpu)
                .map(|(a, b)| a.abs_diff(*b))
                .max()
                .unwrap_or(0);
            assert!(
                max_diff <= 1,
                "{mode:?} exceeded 1 LSB tolerance: max_diff={max_diff}"
            );
        }
    }
}
