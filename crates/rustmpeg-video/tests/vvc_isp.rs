// SPDX-License-Identifier: Apache-2.0
//! External reconstruction regressions for intra and inter coding tools.

use rustmpeg_video::vvc::VvcDecoder;

#[test]
fn joint_isp_chroma_residual_matches_external_decoders() {
    // Generated 32x32, 10-bit 4:2:0, two frames. Initially all samples are
    // 512. In frame 1, the rightmost quarter of each plane adds 128 to Y,
    // 32 to Cb and -32 to Cr. VTM 24.0 lowdelay_P, QP 22, 30 fps, CTU32,
    // MinQTNonISlice=32, MaxMTTHierarchyDepth=0, SBT=1, ISP enabled,
    // MaxBTNonISlice=32, MaxTTNonISlice=32, MaxBTChromaISlice=32,
    // Log2MaxTbSize=5, AccessUnitDelimiter=0. Both VTM 24.0 and VVdeC
    // independently produced the same 6144-byte 10-bit reconstruction.
    let stream = include_bytes!("data/vvc/joint_isp_chroma_10bit.vvc");
    let expected = include_bytes!("data/vvc/joint_isp_chroma_10bit.yuv");
    // The second picture starts at byte 144, following SPS, PPS and IDR.
    assert_external_reconstruction(stream, 144, expected);
}

#[test]
fn sbt_implicit_mts_matches_external_decoders() {
    // Two 32x32 10-bit frames, VTM 24.0 lowdelay_P, QP 26, 30 fps,
    // no AUD. Picture 1 has a 16x4 CU with an 8x4 active SBT transform
    // on its right half, inferred luma CBF and implicit DST-7/DST-7.
    // VTM and VVdeC independently produced identical reconstruction.
    let stream = include_bytes!("data/vvc/sbt_implicit_mts_10bit.vvc");
    let expected = include_bytes!("data/vvc/sbt_implicit_mts_10bit.yuv");
    assert_external_reconstruction(stream, 221, expected);
}

#[test]
fn sbt_32_point_zeroout_matches_external_decoders() {
    // VTM 24.0 lowdelay_P, QP 26, two 32x32 10-bit pictures per stream.
    // Vertical-quarter SBT: 16x32 CU, active 4x32 TU.
    // Horizontal-half SBT: 32x8 CU, active 32x4 TU.
    // Both limit the 32-point coefficient axis to 16 coded positions.
    assert_external_reconstruction(
        include_bytes!("data/vvc/sbt_zeroout_vertical_10bit.vvc"),
        241,
        include_bytes!("data/vvc/sbt_zeroout_vertical_10bit.yuv"),
    );
    assert_external_reconstruction(
        include_bytes!("data/vvc/sbt_zeroout_horizontal_10bit.vvc"),
        251,
        include_bytes!("data/vvc/sbt_zeroout_horizontal_10bit.yuv"),
    );
}

#[test]
fn inter_slice_local_dual_tree_matches_external_decoders() {
    // VTM 24.0 lowdelay_P, two 32x32 10-bit 4:2:0 pictures, QP 26.
    // The P picture contains intra-only 8x8 subtrees with separate
    // luma children and a full parent chroma CU.
    assert_external_reconstruction(
        include_bytes!("data/vvc/local_dual_tree_10bit.vvc"),
        199,
        include_bytes!("data/vvc/local_dual_tree_10bit.yuv"),
    );
}

#[test]
fn spatial_merge_inherits_halfpel_filter() {
    // VTM 24.0 lowdelay_P, QP 26, two 32x32 10-bit 4:2:0 frames.
    // The second picture merges a spatial neighbour using half-pel AMVR.
    assert_external_reconstruction(
        include_bytes!("data/vvc/merge_halfpel_filter_10bit.vvc"),
        215,
        include_bytes!("data/vvc/merge_halfpel_filter_10bit.yuv"),
    );
}

#[test]
fn amvp_history_matches_normative_candidate_order() {
    // VTM 24.0 lowdelay_P, QP 26, two 32x32 10-bit 4:2:0 pictures.
    // The P picture needs the oldest eligible HMVP entry for AMVP.
    assert_external_reconstruction(
        include_bytes!("data/vvc/amvp_history_10bit.vvc"),
        219,
        include_bytes!("data/vvc/amvp_history_10bit.yuv"),
    );
}

#[test]
fn gpm_motion_field_is_available_to_following_predictors() {
    // VTM 24.0 lowdelay, QP 26, two 128x128 10-bit 4:2:0 pictures.
    // The B picture contains a geometric merge whose per-cell motion
    // field is needed by later regular merge and AMVP derivations.
    assert_external_reconstruction(
        include_bytes!("data/vvc/gpm_motion_field_10bit.vvc"),
        1081,
        include_bytes!("data/vvc/gpm_motion_field_10bit.yuv"),
    );
}

#[test]
fn affine_randomaccess_poc4_matches_external_decoders() {
    // VTM 24.0 randomaccess, QP 26, 128x128 10-bit 4:2:0.
    // This prefix contains the IDR and the future anchor POC 4.
    // Both external decoders independently reconstruct the same samples.
    assert_external_reconstruction(
        include_bytes!("data/vvc/affine_ra_prefix_10bit.vvc"),
        1280,
        include_bytes!("data/vvc/affine_ra_prefix_10bit.yuv"),
    );
}

#[test]
fn affine_spatial_motion_matches_external_decoders() {
    // VTM 24.0 lowdelay_P, QP 26, 32x32 crop at (32, 80).
    // Exercises explicit affine and subblock merge reconstruction.
    assert_external_reconstruction(
        include_bytes!("data/vvc/affine_spatial_10bit.vvc"),
        260,
        include_bytes!("data/vvc/affine_spatial_10bit.yuv"),
    );
}

fn assert_external_reconstruction(stream: &[u8], second_offset: usize, expected: &[u8]) {
    let (first, second) = stream.split_at(second_offset);
    let frames = VvcDecoder::new()
        .decode_annexb_stream_vvc_frames(&[first, second])
        .expect("decode both pictures");
    assert_eq!(frames.len(), 2);
    let mut reconstructed = Vec::new();
    for frame in frames {
        assert_eq!(frame.bit_depth, 10);
        for plane in [&frame.y, &frame.u, &frame.v] {
            reconstructed.extend(plane.data.iter().flat_map(|&v| v.to_le_bytes()));
        }
    }
    assert_eq!(reconstructed.as_slice(), expected);
}
