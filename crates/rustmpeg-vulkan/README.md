# rustmpeg-vulkan

> **Archived (final release `0.1.0-beta.1`).** This crate is archived and no longer actively maintained; it is published as-is.

Vulkan Compute backend for `rustmpeg-next`: pure-Rust `wgpu`/`naga` WGSL
compute kernels, pooled device and staging buffers, single-poll batched
read-back, VRAM-resident multi-stage pipelines (RGBA8/I420 conversion,
bilinear/bicubic scaling, HDR10 PQ-to-SDR BT.2390/Reinhard/ACES tone mapping,
AV2 in-loop deblocking, tree-reduced SSE/SAD metrics), and a calibrated CPU/GPU
stage scheduler.

Part of the [rustmpeg-next](https://github.com/sysv86/rustmpeg-next) framework.
See the repository `README.md` for status, supported formats, and build
instructions.
