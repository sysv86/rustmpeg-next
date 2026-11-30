// SPDX-License-Identifier: Apache-2.0
//! Bit-exact bilinear and Catmull-Rom bicubic RGBA8 image/video scaling on
//! Vulkan Compute.
//!
//! Both modes use deterministic integer fixed-point arithmetic (16.16 sample
//! coordinates and integer filter weights) so the WGSL shader and
//! [`scale_rgba_cpu`] produce byte-identical outputs across every resolution
//! and aspect ratio.

use crate::compute::{Batch, Compute, GpuBuffer, Kernel};
use crate::error::VulkanError;

/// Resampling filter used by [`ScaleKernel`] and [`scale_rgba_cpu`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScaleMode {
    /// 2x2 bilinear interpolation (4 taps per output pixel).
    Bilinear,
    /// 4x4 Catmull-Rom bicubic interpolation (16 taps per output pixel).
    Bicubic,
}

const BILINEAR_SHADER: &str = r#"
struct Dims {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
};

@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> dims: Dims;

fn sample_rgba(x: i32, y: i32) -> vec4<i32> {
    let cx = u32(clamp(x, 0, i32(dims.src_w) - 1));
    let cy = u32(clamp(y, 0, i32(dims.src_h) - 1));
    let p = src[cy * dims.src_w + cx];
    return vec4<i32>(
        i32(p & 0xffu),
        i32((p >> 8u) & 0xffu),
        i32((p >> 16u) & 0xffu),
        i32((p >> 24u) & 0xffu),
    );
}

fn coord_fixed(dst_i: u32, src_len: u32, dst_len: u32) -> i32 {
    // Center-aligned mapping in 8-bit fractional fixed-point:
    // ((2 * dst_i + 1) * src_len * 128) / dst_len - 128
    let num = i32((2u * dst_i + 1u) * src_len * 128u);
    let pos = (num / i32(dst_len)) - 128;
    let max_pos = (i32(src_len) - 1) * 256;
    return clamp(pos, 0, max_pos);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= dims.dst_w || id.y >= dims.dst_h) {
        return;
    }
    let fx = coord_fixed(id.x, dims.src_w, dims.dst_w);
    let fy = coord_fixed(id.y, dims.src_h, dims.dst_h);
    let x0 = fx >> 8u;
    let y0 = fy >> 8u;
    let wx = fx & 255;
    let wy = fy & 255;
    let ix = 256 - wx;
    let iy = 256 - wy;

    let p00 = sample_rgba(x0, y0);
    let p10 = sample_rgba(x0 + 1, y0);
    let p01 = sample_rgba(x0, y0 + 1);
    let p11 = sample_rgba(x0 + 1, y0 + 1);

    let top = p00 * ix + p10 * wx;
    let bot = p01 * ix + p11 * wx;
    let sum = top * iy + bot * wy + vec4<i32>(32768);
    let out = clamp(sum >> vec4<u32>(16u), vec4<i32>(0), vec4<i32>(255));

    dst[id.y * dims.dst_w + id.x] =
        u32(out.x) | (u32(out.y) << 8u) | (u32(out.z) << 16u) | (u32(out.w) << 24u);
}
"#;

const BICUBIC_SHADER: &str = r#"
struct Dims {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
};

@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> dims: Dims;

fn sample_rgba(x: i32, y: i32) -> vec4<i32> {
    let cx = u32(clamp(x, 0, i32(dims.src_w) - 1));
    let cy = u32(clamp(y, 0, i32(dims.src_h) - 1));
    let p = src[cy * dims.src_w + cx];
    return vec4<i32>(
        i32(p & 0xffu),
        i32((p >> 8u) & 0xffu),
        i32((p >> 16u) & 0xffu),
        i32((p >> 24u) & 0xffu),
    );
}

fn coord_fixed(dst_i: u32, src_len: u32, dst_len: u32) -> i32 {
    let num = i32((2u * dst_i + 1u) * src_len * 128u);
    let pos = (num / i32(dst_len)) - 128;
    let max_pos = (i32(src_len) - 1) * 256;
    return clamp(pos, 0, max_pos);
}

// Catmull-Rom cubic weights scaled by 256 (sum of weights == 256 for any t in 0..255).
fn catmull_rom_weights(t: i32) -> vec4<i32> {
    let t2 = (t * t) >> 8u;
    let t3 = (t2 * t) >> 8u;
    let w0 = (-t + 2 * t2 - t3) >> 1u;
    let w1 = (512 - 5 * t2 + 3 * t3) >> 1u;
    let w2 = (t + 4 * t2 - 3 * t3) >> 1u;
    let w3 = 256 - w0 - w1 - w2;
    return vec4<i32>(w0, w1, w2, w3);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= dims.dst_w || id.y >= dims.dst_h) {
        return;
    }
    let fx = coord_fixed(id.x, dims.src_w, dims.dst_w);
    let fy = coord_fixed(id.y, dims.src_h, dims.dst_h);
    let x0 = fx >> 8u;
    let y0 = fy >> 8u;
    let wx = catmull_rom_weights(fx & 255);
    let wy = catmull_rom_weights(fy & 255);

    var acc = vec4<i32>(0);
    for (var dy = 0; dy < 4; dy = dy + 1) {
        let sy = y0 + dy - 1;
        let row =
            sample_rgba(x0 - 1, sy) * wx.x +
            sample_rgba(x0, sy) * wx.y +
            sample_rgba(x0 + 1, sy) * wx.z +
            sample_rgba(x0 + 2, sy) * wx.w;
        var w_y = wy.x;
        if (dy == 1) {
            w_y = wy.y;
        } else if (dy == 2) {
            w_y = wy.z;
        } else if (dy == 3) {
            w_y = wy.w;
        }
        acc = acc + row * w_y;
    }

    let out = clamp((acc + vec4<i32>(32768)) >> vec4<u32>(16u), vec4<i32>(0), vec4<i32>(255));
    dst[id.y * dims.dst_w + id.x] =
        u32(out.x) | (u32(out.y) << 8u) | (u32(out.z) << 16u) | (u32(out.w) << 24u);
}
"#;

/// Compiled bilinear and bicubic RGBA8 scaling kernels.
#[derive(Debug)]
pub struct ScaleKernel {
    compute: Compute,
    bilinear: Kernel,
    bicubic: Kernel,
}

impl ScaleKernel {
    /// Compiles both scaling shaders.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError::Kernel`] when either shader fails to compile.
    pub fn new(compute: &Compute) -> Result<Self, VulkanError> {
        Ok(Self {
            compute: compute.clone(),
            bilinear: compute.kernel(BILINEAR_SHADER, "main")?,
            bicubic: compute.kernel(BICUBIC_SHADER, "main")?,
        })
    }

    /// Records an in-VRAM RGBA8 scaling pass into an existing [`Batch`].
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError::InvalidConfig`] for zero dimensions and
    /// propagates uniform allocation and dispatch failures.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &self,
        batch: &mut Batch<'_>,
        src: &GpuBuffer,
        dst: &GpuBuffer,
        src_w: u32,
        src_h: u32,
        dst_w: u32,
        dst_h: u32,
        mode: ScaleMode,
    ) -> Result<GpuBuffer, VulkanError> {
        validate_dims(src_w, src_h, dst_w, dst_h)?;
        let dims = self
            .compute
            .uniform(&dims_bytes(src_w, src_h, dst_w, dst_h))?;
        let kernel = match mode {
            ScaleMode::Bilinear => &self.bilinear,
            ScaleMode::Bicubic => &self.bicubic,
        };
        batch.dispatch(
            kernel,
            &[src, dst, &dims],
            [dst_w.div_ceil(16), dst_h.div_ceil(16), 1],
        )?;
        Ok(dims)
    }

    /// Scales a host RGBA8 frame from `src_w x src_h` to `dst_w x dst_h`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError::InvalidConfig`] on malformed dimensions or input
    /// length and propagates buffer and execution failures.
    pub fn scale_rgba(
        &self,
        rgba: &[u8],
        src_w: u32,
        src_h: u32,
        dst_w: u32,
        dst_h: u32,
        mode: ScaleMode,
    ) -> Result<Vec<u8>, VulkanError> {
        validate_dims(src_w, src_h, dst_w, dst_h)?;
        let expected = u64::from(src_w) * u64::from(src_h) * 4;
        if rgba.len() as u64 != expected {
            return Err(VulkanError::InvalidConfig(format!(
                "RGBA input has {} bytes, expected {expected} for {src_w}x{src_h}",
                rgba.len()
            )));
        }
        let dst_len = usize::try_from(u64::from(dst_w) * u64::from(dst_h) * 4).map_err(|_| {
            VulkanError::BufferTooLarge {
                requested: u64::from(dst_w) * u64::from(dst_h) * 4,
                limit: usize::MAX as u64,
            }
        })?;

        let src_buf = self.compute.upload(rgba)?;
        let dst_buf = self.compute.allocate(dst_len)?;
        let mut batch = self.compute.batch();
        let _dims = self.record(
            &mut batch, &src_buf, &dst_buf, src_w, src_h, dst_w, dst_h, mode,
        )?;
        let read = batch.read(&dst_buf, dst_len)?;
        let mut results = batch.submit()?;
        Ok(std::mem::take(&mut results[read]))
    }
}

/// Bit-exact CPU reference for [`ScaleKernel::scale_rgba`].
///
/// # Errors
///
/// Returns [`VulkanError::InvalidConfig`] when dimensions or buffer length are
/// invalid.
pub fn scale_rgba_cpu(
    rgba: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    mode: ScaleMode,
) -> Result<Vec<u8>, VulkanError> {
    validate_dims(src_w, src_h, dst_w, dst_h)?;
    let expected = u64::from(src_w) * u64::from(src_h) * 4;
    if rgba.len() as u64 != expected {
        return Err(VulkanError::InvalidConfig(format!(
            "RGBA input has {} bytes, expected {expected} for {src_w}x{src_h}",
            rgba.len()
        )));
    }
    let mut out = vec![0_u8; (dst_w as usize) * (dst_h as usize) * 4];
    let sw = src_w as i32;
    let sh = src_h as i32;

    let sample = |x: i32, y: i32| -> [i32; 4] {
        let cx = x.clamp(0, sw - 1) as usize;
        let cy = y.clamp(0, sh - 1) as usize;
        let off = (cy * (src_w as usize) + cx) * 4;
        [
            i32::from(rgba[off]),
            i32::from(rgba[off + 1]),
            i32::from(rgba[off + 2]),
            i32::from(rgba[off + 3]),
        ]
    };

    for dy in 0..dst_h {
        let fy = coord_fixed_cpu(dy, src_h, dst_h);
        let y0 = fy >> 8;
        let ty = fy & 255;

        for dx in 0..dst_w {
            let fx = coord_fixed_cpu(dx, src_w, dst_w);
            let x0 = fx >> 8;
            let tx = fx & 255;

            let pixel = match mode {
                ScaleMode::Bilinear => {
                    let ix = 256 - tx;
                    let iy = 256 - ty;
                    let p00 = sample(x0, y0);
                    let p10 = sample(x0 + 1, y0);
                    let p01 = sample(x0, y0 + 1);
                    let p11 = sample(x0 + 1, y0 + 1);
                    let mut res = [0_u8; 4];
                    for c in 0..4 {
                        let top = p00[c] * ix + p10[c] * tx;
                        let bot = p01[c] * ix + p11[c] * tx;
                        let v = (top * iy + bot * ty + 32_768) >> 16;
                        res[c] = v.clamp(0, 255) as u8;
                    }
                    res
                }
                ScaleMode::Bicubic => {
                    let wx = catmull_rom_weights_cpu(tx);
                    let wy = catmull_rom_weights_cpu(ty);
                    let mut acc = [0_i32; 4];
                    for row_i in 0..4_i32 {
                        let sy = y0 + row_i - 1;
                        let s0 = sample(x0 - 1, sy);
                        let s1 = sample(x0, sy);
                        let s2 = sample(x0 + 1, sy);
                        let s3 = sample(x0 + 2, sy);
                        let w_y = wy[row_i as usize];
                        for c in 0..4 {
                            let row = s0[c] * wx[0] + s1[c] * wx[1] + s2[c] * wx[2] + s3[c] * wx[3];
                            acc[c] += row * w_y;
                        }
                    }
                    let mut res = [0_u8; 4];
                    for c in 0..4 {
                        res[c] = ((acc[c] + 32_768) >> 16).clamp(0, 255) as u8;
                    }
                    res
                }
            };

            let dst_off = ((dy as usize) * (dst_w as usize) + (dx as usize)) * 4;
            out[dst_off..dst_off + 4].copy_from_slice(&pixel);
        }
    }
    Ok(out)
}

fn coord_fixed_cpu(dst_i: u32, src_len: u32, dst_len: u32) -> i32 {
    let num = ((2_u32 * dst_i + 1) * src_len * 128) as i32;
    let pos = (num / (dst_len as i32)) - 128;
    let max_pos = (src_len as i32 - 1) * 256;
    pos.clamp(0, max_pos)
}

fn catmull_rom_weights_cpu(t: i32) -> [i32; 4] {
    let t2 = (t * t) >> 8;
    let t3 = (t2 * t) >> 8;
    let w0 = (-t + 2 * t2 - t3) >> 1;
    let w1 = (512 - 5 * t2 + 3 * t3) >> 1;
    let w2 = (t + 4 * t2 - 3 * t3) >> 1;
    let w3 = 256 - w0 - w1 - w2;
    [w0, w1, w2, w3]
}

fn validate_dims(src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Result<(), VulkanError> {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return Err(VulkanError::InvalidConfig(
            "scale dimensions must be non-zero".to_owned(),
        ));
    }
    // Keep `(2 * dst_len + 1) * src_len * 128` inside i32::MAX (<= 8192x8192 safely).
    let max_x = (2_u64 * u64::from(dst_w) + 1) * u64::from(src_w) * 128;
    let max_y = (2_u64 * u64::from(dst_h) + 1) * u64::from(src_h) * 128;
    if max_x > i32::MAX as u64 || max_y > i32::MAX as u64 {
        return Err(VulkanError::InvalidConfig(
            "scale dimensions exceed 32-bit fixed-point coordinate range".to_owned(),
        ));
    }
    Ok(())
}

fn dims_bytes(src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> [u8; 16] {
    let mut bytes = [0_u8; 16];
    bytes[0..4].copy_from_slice(&src_w.to_le_bytes());
    bytes[4..8].copy_from_slice(&src_h.to_le_bytes());
    bytes[8..12].copy_from_slice(&dst_w.to_le_bytes());
    bytes[12..16].copy_from_slice(&dst_h.to_le_bytes());
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rgba_pattern(width: u32, height: u32) -> Vec<u8> {
        (0..width * height)
            .flat_map(|i| {
                [
                    ((i * 13 + 5) % 256) as u8,
                    ((i * 31 + 11) % 256) as u8,
                    ((i * 53 + 17) % 256) as u8,
                    ((i * 7 + 190) % 256) as u8,
                ]
            })
            .collect()
    }

    #[test]
    fn gpu_bilinear_and_bicubic_match_cpu_reference_bit_exact() {
        let Ok(compute) = Compute::new() else {
            return;
        };
        let kernel = ScaleKernel::new(&compute).expect("scale kernels compile");
        for (sw, sh, dw, dh) in [(64, 48, 32, 24), (37, 29, 73, 55), (128, 72, 96, 54)] {
            let input = rgba_pattern(sw, sh);
            for mode in [ScaleMode::Bilinear, ScaleMode::Bicubic] {
                let gpu = kernel
                    .scale_rgba(&input, sw, sh, dw, dh, mode)
                    .expect("GPU scale");
                let cpu = scale_rgba_cpu(&input, sw, sh, dw, dh, mode).expect("CPU scale");
                assert_eq!(gpu, cpu, "{mode:?} mismatch for {sw}x{sh} -> {dw}x{dh}");
            }
        }
    }
}
