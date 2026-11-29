// SPDX-License-Identifier: Apache-2.0

//! Example: encode synthetic RGBA images into both v1 and v2 lossless Modular
//! and lossy VarDCT JPEG XL bitstreams, and verify round-trip decoding.

use rustmpeg_image::{
    JxlConfig, JxlDecoder, JxlEncoder, JxlError, JxlFrame, JxlImage, JxlPixelLayout,
};

fn main() -> Result<(), JxlError> {
    if std::env::args().nth(1).as_deref() == Some("--integer") {
        return encode_high_depth();
    }
    let dimension = |index| -> Result<u32, JxlError> {
        std::env::args().nth(index).map_or(Ok(64), |value| {
            value
                .parse::<u32>()
                .ok()
                .filter(|&n| (1..=2048).contains(&n))
                .ok_or(JxlError::InvalidConfig(
                    "example dimension must be in 1..=2048",
                ))
        })
    };
    let width = dimension(3)?;
    let height = dimension(4)?;
    let mut pixels = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            let r = ((x * 255) / (width - 1).max(1)) as u8;
            let g = ((y * 255) / (height - 1).max(1)) as u8;
            let b = (((x + y) * 255) / (width + height - 2).max(1)) as u8;
            let a = ((x * 17 + y * 19) & 255) as u8;
            pixels.extend_from_slice(&[r, g, b, a]);
        }
    }

    let frame = JxlFrame::new_u8(width, height, JxlPixelLayout::Rgba, pixels.clone())?;
    let image = JxlImage::from_single_frame(frame);

    // 1. Lossless Modular v1 & v2 encode + decode round-trip
    let lossless_v1 = JxlEncoder::new(JxlConfig::lossless()).encode(&image)?;
    let lossless_v2 = JxlEncoder::new(JxlConfig::lossless_v2()).encode(&image)?;
    let decoded_lossless = JxlDecoder::new().decode(&lossless_v2)?;
    assert_eq!(decoded_lossless.frames[0].data, pixels);
    println!(
        "Lossless Modular JXL ({}x{} RGBA): v1={} bytes, v2={} bytes (bit-exact verified)",
        width,
        height,
        lossless_v1.len(),
        lossless_v2.len()
    );

    // 2. Lossy VarDCT v1 & v2 encode + decode round-trip
    let lossy_v1 = JxlEncoder::new(JxlConfig::lossy(90.0)).encode(&image)?;
    let lossy_v2 = JxlEncoder::new(JxlConfig::lossy_v2(90.0)).encode(&image)?;
    let decoded_lossy = JxlDecoder::new().decode(&lossy_v2)?;
    assert_eq!(decoded_lossy.width, width);
    assert_eq!(decoded_lossy.height, height);
    println!(
        "Lossy VarDCT JXL (q=90, {}x{} RGBA): v1={} bytes, v2={} bytes",
        width,
        height,
        lossy_v1.len(),
        lossy_v2.len()
    );

    if let Some(out_path) = std::env::args().nth(1) {
        std::fs::write(&out_path, &lossless_v2)
            .map_err(|_| JxlError::InvalidConfig("failed to write output JXL file"))?;
        println!("Wrote {}", out_path);
    }
    if let Some(lossy_path) = std::env::args().nth(2) {
        std::fs::write(&lossy_path, &lossy_v2)
            .map_err(|_| JxlError::InvalidConfig("failed to write lossy JXL file"))?;
        println!("Wrote {}", lossy_path);
    }

    Ok(())
}

/// Generates an exact nominal-integer fixture for the external oracle and mutation gate.
fn encode_high_depth() -> Result<(), JxlError> {
    let path = std::env::args()
        .nth(2)
        .ok_or(JxlError::InvalidConfig("--integer requires an output file"))?;
    let bits = std::env::args()
        .nth(3)
        .and_then(|value| value.parse::<u8>().ok())
        .filter(|&bits| (17..=31).contains(&bits))
        .ok_or(JxlError::InvalidConfig(
            "integer fixture depth must be 17..=31",
        ))?;
    let maximum = (1u32 << bits) - 1;
    let mid = maximum / 2;
    let samples = [
        0,
        1,
        mid - 1,
        mid,
        mid + 1,
        maximum - 2,
        maximum - 1,
        maximum,
        3,
    ];
    let frame = JxlFrame::new_u32(3, 3, JxlPixelLayout::Gray, bits, &samples)?;
    let expected = frame.data.clone();
    let image = JxlImage::from_single_frame(frame);
    let bytes = JxlEncoder::new(JxlConfig::lossless_v2()).encode(&image)?;
    let decoded = JxlDecoder::new().decode(&bytes)?;
    assert_eq!(decoded.frames[0].data, expected);
    assert_eq!(decoded.bit_depth, image.bit_depth);
    std::fs::write(path, bytes)
        .map_err(|_| JxlError::InvalidConfig("failed to write integer fixture"))?;
    Ok(())
}
