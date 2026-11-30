// SPDX-License-Identifier: Apache-2.0
//! VRAM-resident frames and multi-stage batched GPU pipelines.
//!
//! Single-stage GPU calls pay PCIe upload and read-back latency on every
//! dispatch. [`GpuPipeline`] keeps intermediate frames resident in device
//! memory and records multi-stage chains (for example HDR PQ tone mapping ->
//! bicubic resize -> RGBA8-to-I420 conversion) into a single [`Batch`]
//! submission with one host read-back at the end.

use rustmpeg_video::I420Frame;
use rustmpeg_video::accelerator::FrameMetrics;

use crate::compute::color::{I420Converter, RgbaConverter};
use crate::compute::metrics::PlaneMetricsKernel;
use crate::compute::scale::{ScaleKernel, ScaleMode};
use crate::compute::tonemap::{ToneMapKernel, ToneMapParams};
use crate::compute::{Compute, GpuBuffer};
use crate::error::VulkanError;

/// An RGBA8 frame resident in GPU device memory.
#[derive(Debug)]
pub struct GpuRgbaFrame {
    buffer: GpuBuffer,
    width: u32,
    height: u32,
}

impl GpuRgbaFrame {
    /// Uploads host RGBA8 bytes into device memory.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError::InvalidConfig`] when the byte length does not
    /// match `width * height * 4`.
    pub fn upload(
        compute: &Compute,
        rgba: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Self, VulkanError> {
        if width == 0 || height == 0 {
            return Err(VulkanError::InvalidConfig(
                "frame dimensions must be non-zero".to_owned(),
            ));
        }
        let expected = u64::from(width) * u64::from(height) * 4;
        if rgba.len() as u64 != expected {
            return Err(VulkanError::InvalidConfig(format!(
                "RGBA input has {} bytes, expected {expected} for {width}x{height}",
                rgba.len()
            )));
        }
        let buffer = compute.upload(rgba)?;
        Ok(Self {
            buffer,
            width,
            height,
        })
    }

    /// Allocates an uninitialized RGBA8 frame in device memory.
    ///
    /// # Errors
    ///
    /// Propagates allocation limits and invalid dimension checks.
    pub fn allocate(compute: &Compute, width: u32, height: u32) -> Result<Self, VulkanError> {
        if width == 0 || height == 0 {
            return Err(VulkanError::InvalidConfig(
                "frame dimensions must be non-zero".to_owned(),
            ));
        }
        let len = usize::try_from(u64::from(width) * u64::from(height) * 4).map_err(|_| {
            VulkanError::BufferTooLarge {
                requested: u64::from(width) * u64::from(height) * 4,
                limit: usize::MAX as u64,
            }
        })?;
        let buffer = compute.allocate(len)?;
        Ok(Self {
            buffer,
            width,
            height,
        })
    }

    /// Frame width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Frame height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Underlying device buffer.
    pub fn buffer(&self) -> &GpuBuffer {
        &self.buffer
    }

    /// Downloads the RGBA8 frame back to host memory.
    ///
    /// # Errors
    ///
    /// Propagates read-back errors.
    pub fn download(&self, compute: &Compute) -> Result<Vec<u8>, VulkanError> {
        let len = (self.width as usize) * (self.height as usize) * 4;
        compute.read(&self.buffer, len)
    }
}

/// An I420 frame resident in GPU device memory (three tightly packed planes).
#[derive(Debug)]
pub struct GpuI420Frame {
    y: GpuBuffer,
    u: GpuBuffer,
    v: GpuBuffer,
    width: u32,
    height: u32,
}

impl GpuI420Frame {
    /// Uploads a host [`I420Frame`] into device memory.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError::InvalidConfig`] when the frame is malformed.
    pub fn upload(compute: &Compute, frame: &I420Frame) -> Result<Self, VulkanError> {
        if !frame.is_valid() {
            return Err(VulkanError::InvalidConfig(
                "I420 frame dimensions do not match its planes".to_owned(),
            ));
        }
        Ok(Self {
            y: compute.upload(&frame.y)?,
            u: compute.upload(&frame.u)?,
            v: compute.upload(&frame.v)?,
            width: frame.width,
            height: frame.height,
        })
    }

    /// Allocates an uninitialized I420 frame in device memory.
    ///
    /// # Errors
    ///
    /// Propagates allocation limits and invalid dimension checks.
    pub fn allocate(compute: &Compute, width: u32, height: u32) -> Result<Self, VulkanError> {
        if width == 0 || height == 0 {
            return Err(VulkanError::InvalidConfig(
                "frame dimensions must be non-zero".to_owned(),
            ));
        }
        let chroma_w = width.div_ceil(2);
        let chroma_h = height.div_ceil(2);
        let y_len = usize::try_from(u64::from(width) * u64::from(height))
            .map_err(|_| VulkanError::Execution("luma plane is too large".to_owned()))?;
        let c_len = usize::try_from(u64::from(chroma_w) * u64::from(chroma_h))
            .map_err(|_| VulkanError::Execution("chroma plane is too large".to_owned()))?;
        Ok(Self {
            y: compute.allocate(y_len)?,
            u: compute.allocate(c_len)?,
            v: compute.allocate(c_len)?,
            width,
            height,
        })
    }

    /// Frame width in luma samples.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Frame height in luma samples.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Downloads all three planes back to host memory in a single batch.
    ///
    /// # Errors
    ///
    /// Propagates read-back errors.
    pub fn download(&self, compute: &Compute) -> Result<I420Frame, VulkanError> {
        let chroma_w = self.width.div_ceil(2);
        let chroma_h = self.height.div_ceil(2);
        let y_len = (self.width as usize) * (self.height as usize);
        let c_len = (chroma_w as usize) * (chroma_h as usize);
        let mut batch = compute.batch();
        let yi = batch.read(&self.y, y_len)?;
        let ui = batch.read(&self.u, c_len)?;
        let vi = batch.read(&self.v, c_len)?;
        let mut results = batch.submit()?;
        Ok(I420Frame {
            width: self.width,
            height: self.height,
            y: std::mem::take(&mut results[yi]),
            u: std::mem::take(&mut results[ui]),
            v: std::mem::take(&mut results[vi]),
        })
    }
}

/// Multi-stage VRAM-resident Vulkan Compute video pipeline.
///
/// Compiles all frame-processing kernels once and chains them in single-submit
/// batches without intermediate host read-backs.
#[derive(Debug)]
pub struct GpuPipeline {
    compute: Compute,
    rgba_to_i420: RgbaConverter,
    i420_to_rgba: I420Converter,
    scale: ScaleKernel,
    tonemap: ToneMapKernel,
    metrics: PlaneMetricsKernel,
}

impl GpuPipeline {
    /// Compiles all pipeline kernels on `compute`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError::Kernel`] when any shader fails to compile.
    pub fn new(compute: &Compute) -> Result<Self, VulkanError> {
        Ok(Self {
            compute: compute.clone(),
            rgba_to_i420: RgbaConverter::new(compute)?,
            i420_to_rgba: I420Converter::new(compute)?,
            scale: ScaleKernel::new(compute)?,
            tonemap: ToneMapKernel::new(compute)?,
            metrics: PlaneMetricsKernel::new(compute)?,
        })
    }

    /// The underlying compute device.
    pub fn compute(&self) -> &Compute {
        &self.compute
    }

    /// Scales an RGBA8 frame and converts the result to I420 in a single GPU
    /// submission (zero intermediate host read-back).
    ///
    /// # Errors
    ///
    /// Propagates validation, buffer, and execution errors.
    pub fn scale_rgba_to_i420(
        &self,
        rgba: &[u8],
        src_w: u32,
        src_h: u32,
        dst_w: u32,
        dst_h: u32,
        mode: ScaleMode,
    ) -> Result<I420Frame, VulkanError> {
        let src = GpuRgbaFrame::upload(&self.compute, rgba, src_w, src_h)?;
        let scaled = GpuRgbaFrame::allocate(&self.compute, dst_w, dst_h)?;
        let dst = GpuI420Frame::allocate(&self.compute, dst_w, dst_h)?;

        let chroma_w = dst_w.div_ceil(2);
        let chroma_h = dst_h.div_ceil(2);
        let y_len = (dst_w as usize) * (dst_h as usize);
        let c_len = (chroma_w as usize) * (chroma_h as usize);

        let mut batch = self.compute.batch();
        let _u1 = self.scale.record(
            &mut batch,
            &src.buffer,
            &scaled.buffer,
            src_w,
            src_h,
            dst_w,
            dst_h,
            mode,
        )?;
        let _u2 = self.rgba_to_i420.record(
            &mut batch,
            &scaled.buffer,
            &dst.y,
            &dst.u,
            &dst.v,
            dst_w,
            dst_h,
        )?;
        let yi = batch.read(&dst.y, y_len)?;
        let ui = batch.read(&dst.u, c_len)?;
        let vi = batch.read(&dst.v, c_len)?;
        let mut results = batch.submit()?;

        Ok(I420Frame {
            width: dst_w,
            height: dst_h,
            y: std::mem::take(&mut results[yi]),
            u: std::mem::take(&mut results[ui]),
            v: std::mem::take(&mut results[vi]),
        })
    }

    /// Full HDR10 transcode pre-processing chain in a single GPU submission:
    /// PQ RGBA16 -> SDR BT.709 tone mapping -> bilinear/bicubic resize ->
    /// BT.709 I420, with zero intermediate PCIe transfers.
    ///
    /// # Errors
    ///
    /// Propagates validation, buffer, and execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn hdr10_tonemap_scale_to_i420(
        &self,
        pq_rgba16_le: &[u8],
        src_w: u32,
        src_h: u32,
        dst_w: u32,
        dst_h: u32,
        tonemap_params: ToneMapParams,
        scale_mode: ScaleMode,
    ) -> Result<I420Frame, VulkanError> {
        let expected = u64::from(src_w) * u64::from(src_h) * 8;
        if pq_rgba16_le.len() as u64 != expected {
            return Err(VulkanError::InvalidConfig(format!(
                "RGBA16 input has {} bytes, expected {expected} for {src_w}x{src_h}",
                pq_rgba16_le.len()
            )));
        }
        let src_hdr = self.compute.upload(pq_rgba16_le)?;
        let sdr_full = GpuRgbaFrame::allocate(&self.compute, src_w, src_h)?;
        let sdr_scaled = if src_w == dst_w && src_h == dst_h {
            None
        } else {
            Some(GpuRgbaFrame::allocate(&self.compute, dst_w, dst_h)?)
        };
        let dst = GpuI420Frame::allocate(&self.compute, dst_w, dst_h)?;

        let chroma_w = dst_w.div_ceil(2);
        let chroma_h = dst_h.div_ceil(2);
        let y_len = (dst_w as usize) * (dst_h as usize);
        let c_len = (chroma_w as usize) * (chroma_h as usize);

        let mut batch = self.compute.batch();
        let _u_tm = self.tonemap.record(
            &mut batch,
            &src_hdr,
            &sdr_full.buffer,
            src_w,
            src_h,
            tonemap_params,
        )?;
        let _u_sc;
        let rgba_for_yuv = if let Some(ref scaled) = sdr_scaled {
            _u_sc = Some(self.scale.record(
                &mut batch,
                &sdr_full.buffer,
                &scaled.buffer,
                src_w,
                src_h,
                dst_w,
                dst_h,
                scale_mode,
            )?);
            &scaled.buffer
        } else {
            _u_sc = None;
            &sdr_full.buffer
        };
        let _u_yuv = self.rgba_to_i420.record(
            &mut batch,
            rgba_for_yuv,
            &dst.y,
            &dst.u,
            &dst.v,
            dst_w,
            dst_h,
        )?;
        let yi = batch.read(&dst.y, y_len)?;
        let ui = batch.read(&dst.u, c_len)?;
        let vi = batch.read(&dst.v, c_len)?;
        let mut results = batch.submit()?;

        Ok(I420Frame {
            width: dst_w,
            height: dst_h,
            y: std::mem::take(&mut results[yi]),
            u: std::mem::take(&mut results[ui]),
            v: std::mem::take(&mut results[vi]),
        })
    }

    /// Converts a VRAM-resident [`GpuI420Frame`] into a VRAM-resident
    /// [`GpuRgbaFrame`] in one GPU pass (zero host transfer).
    ///
    /// # Errors
    ///
    /// Propagates buffer and dispatch errors.
    pub fn i420_to_rgba_resident(&self, frame: &GpuI420Frame) -> Result<GpuRgbaFrame, VulkanError> {
        let out = GpuRgbaFrame::allocate(&self.compute, frame.width, frame.height)?;
        let mut batch = self.compute.batch();
        let _u = self.i420_to_rgba.record(
            &mut batch,
            &frame.y,
            &frame.u,
            &frame.v,
            &out.buffer,
            frame.width,
            frame.height,
        )?;
        batch.submit()?;
        Ok(out)
    }

    /// Computes 3-plane SSE/SAD metrics between two VRAM-resident
    /// [`GpuI420Frame`]s in a single GPU submission, reading back only the
    /// tiny row-partial sums.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError::InvalidConfig`] when frame dimensions differ.
    pub fn frame_metrics_resident(
        &self,
        reference: &GpuI420Frame,
        distorted: &GpuI420Frame,
    ) -> Result<FrameMetrics, VulkanError> {
        if reference.width != distorted.width || reference.height != distorted.height {
            return Err(VulkanError::InvalidConfig(format!(
                "frame dimensions differ: {}x{} and {}x{}",
                reference.width, reference.height, distorted.width, distorted.height
            )));
        }
        let w = reference.width;
        let h = reference.height;
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);

        let mut batch = self.compute.batch();
        let (_py, _dy, ry) =
            self.metrics
                .record(&mut batch, &reference.y, &distorted.y, w, h, w)?;
        let (_pu, _du, ru) =
            self.metrics
                .record(&mut batch, &reference.u, &distorted.u, cw, ch, cw)?;
        let (_pv, _dv, rv) =
            self.metrics
                .record(&mut batch, &reference.v, &distorted.v, cw, ch, cw)?;
        let results = batch.submit()?;

        Ok(FrameMetrics {
            planes: [
                PlaneMetricsKernel::reduce_partials(&results[ry], u64::from(w) * u64::from(h)),
                PlaneMetricsKernel::reduce_partials(&results[ru], u64::from(cw) * u64::from(ch)),
                PlaneMetricsKernel::reduce_partials(&results[rv], u64::from(cw) * u64::from(ch)),
            ],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::scale::scale_rgba_cpu;
    use crate::compute::tonemap::tonemap_pq_rgba16_to_sdr_cpu;
    use rustmpeg_video::accelerator::{
        CpuFrameMetrics, CpuRgbaToI420, RgbaToI420Converter, i420_metrics,
    };

    #[test]
    fn scale_and_rgba_to_i420_pipeline_is_bit_exact_vs_cpu() {
        let Ok(compute) = Compute::new() else {
            return;
        };
        let pipeline = GpuPipeline::new(&compute).expect("pipeline compiles");
        let rgba: Vec<u8> = (0..64 * 48)
            .flat_map(|i| {
                [
                    ((i * 11) % 256) as u8,
                    ((i * 23 + 5) % 256) as u8,
                    ((i * 41 + 9) % 256) as u8,
                    255,
                ]
            })
            .collect();

        let gpu = pipeline
            .scale_rgba_to_i420(&rgba, 64, 48, 40, 30, ScaleMode::Bicubic)
            .expect("GPU pipeline");
        let cpu_scaled = scale_rgba_cpu(&rgba, 64, 48, 40, 30, ScaleMode::Bicubic).expect("CPU");
        let cpu = CpuRgbaToI420
            .rgba_to_i420(&cpu_scaled, 40, 30)
            .expect("CPU yuv");
        assert_eq!(gpu, cpu);
    }

    #[test]
    fn resident_metrics_match_cpu_reference() {
        let Ok(compute) = Compute::new() else {
            return;
        };
        let pipeline = GpuPipeline::new(&compute).expect("pipeline compiles");
        let a = I420Frame {
            width: 64,
            height: 48,
            y: (0..64 * 48).map(|i| (i * 7 % 256) as u8).collect(),
            u: (0..32 * 24).map(|i| (i * 13 % 256) as u8).collect(),
            v: (0..32 * 24).map(|i| (i * 19 % 256) as u8).collect(),
        };
        let mut b = a.clone();
        for s in b.y.iter_mut().step_by(5) {
            *s = s.wrapping_add(4);
        }
        let ga = GpuI420Frame::upload(&compute, &a).expect("upload a");
        let gb = GpuI420Frame::upload(&compute, &b).expect("upload b");
        let gpu = pipeline
            .frame_metrics_resident(&ga, &gb)
            .expect("resident metrics");
        let cpu = i420_metrics(&CpuFrameMetrics, &a, &b).expect("cpu metrics");
        assert_eq!(gpu, cpu);
    }

    #[test]
    fn hdr10_chained_pipeline_matches_cpu_within_tolerance() {
        let Ok(compute) = Compute::new() else {
            return;
        };
        let pipeline = GpuPipeline::new(&compute).expect("pipeline compiles");
        let mut pq = Vec::with_capacity(64 * 48 * 8);
        for i in 0..64 * 48_u32 {
            pq.extend_from_slice(&(((i * 313 + 4000) % 65536) as u16).to_le_bytes());
            pq.extend_from_slice(&(((i * 617 + 8000) % 65536) as u16).to_le_bytes());
            pq.extend_from_slice(&(((i * 179 + 2000) % 65536) as u16).to_le_bytes());
            pq.extend_from_slice(&65535_u16.to_le_bytes());
        }
        let params = ToneMapParams::default();
        let gpu = pipeline
            .hdr10_tonemap_scale_to_i420(&pq, 64, 48, 32, 24, params, ScaleMode::Bicubic)
            .expect("GPU HDR pipeline");
        let cpu_sdr = tonemap_pq_rgba16_to_sdr_cpu(&pq, 64, 48, params).expect("CPU tm");
        let cpu_scaled = scale_rgba_cpu(&cpu_sdr, 64, 48, 32, 24, ScaleMode::Bicubic).expect("sc");
        let cpu = CpuRgbaToI420
            .rgba_to_i420(&cpu_scaled, 32, 24)
            .expect("yuv");
        let max_y_diff = gpu
            .y
            .iter()
            .zip(&cpu.y)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0);
        assert!(max_y_diff <= 2, "luma diff too large: {max_y_diff}");
    }
}
