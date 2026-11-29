// SPDX-License-Identifier: Apache-2.0
//! ISO/IEC 18181-2 container parser and writer for JPEG XL.
//!
//! A JPEG XL file is either:
//! * a bare codestream starting with the 2-byte signature `0xFF 0x0A`, or
//! * an ISOBMFF-based box container starting with the 12-byte `JXL ` signature
//!   box `00 00 00 0C 4A 58 4C 20 0D 0A 87 0A` followed by `ftyp` (`jxl `) and
//!   either a single `jxlc` box or a sequence of `jxlp` partial codestream boxes.
//!
//! Per `docs/CONCEPT.md`, the legacy JPEG bitstream reconstruction (`jbrd`)
//! feature is forcibly excluded and rejected with a typed [`JxlError::Unsupported`].
//! Brotli-compressed Exif/XML metadata is decoded with bounded RFC 7932 support.
//! Ordinary Exif/XML boxes take precedence; unsupported compressed metadata fails closed.

use std::borrow::Cow;

use super::JxlError;

/// Bare JPEG XL codestream magic bytes (`0xFF 0x0A`).
pub const CODESTREAM_SIGNATURE: [u8; 2] = [0xff, 0x0a];

/// ISO/IEC 18181-2 container signature box (`JXL ` box, 12 bytes).
pub const CONTAINER_SIGNATURE: [u8; 12] = [
    0x00, 0x00, 0x00, 0x0c, b'J', b'X', b'L', b' ', 0x0d, 0x0a, 0x87, 0x0a,
];

/// Standard 20-byte `ftyp` box for ISO/IEC 18181-2 containers.
pub const CONTAINER_FTYP_BOX: [u8; 20] = [
    0x00, 0x00, 0x00, 0x14, b'f', b't', b'y', b'p', b'j', b'x', b'l', b' ', 0x00, 0x00, 0x00, 0x00,
    b'j', b'x', b'l', b' ',
];

/// Maximum number of container boxes allowed in a single file to prevent DoS.
pub const MAX_CONTAINER_BOXES: usize = 16_384;

/// Maximum assembled codestream size (256 MiB).
pub const MAX_CODESTREAM_BYTES: usize = 256 * 1024 * 1024;

/// Maximum retained size of an individual Exif or XML metadata payload.
const MAX_METADATA_BYTES: usize = 16 * 1024 * 1024;

/// Format framing of a JPEG XL bitstream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum JxlContainerKind {
    /// Naked codestream starting with `0xFF 0x0A`.
    #[default]
    BareCodestream,
    /// ISO/IEC 18181-2 box container (`JXL ` + `ftyp` + `jxlc`/`jxlp`).
    Container,
}

/// Parsed JPEG XL container or bare codestream.
#[derive(Debug, Clone)]
pub struct ParsedContainer<'a> {
    /// Framing kind detected from the leading signature.
    pub kind: JxlContainerKind,
    /// Assembled codestream bytes (zero-copy borrowed for bare codestreams and
    /// single-`jxlc` containers; owned when reassembled from multiple `jxlp` boxes).
    pub codestream: Cow<'a, [u8]>,
    /// Optional codestream level from a `jxll` box (`5` or `10`).
    pub level: Option<u8>,
    /// Optional raw Exif payload (excluding the 4-byte TIFF header offset).
    pub exif: Option<Vec<u8>>,
    /// Optional raw XML/XMP metadata payload.
    pub xmp: Option<Vec<u8>>,
}

/// Parses a bare JPEG XL codestream or an ISO/IEC 18181-2 box container.
///
/// # Errors
///
/// Returns:
/// * [`JxlError::InvalidSignature`] if `input` starts with neither `0xFF 0x0A`
///   nor the 12-byte ISO/IEC 18181-2 container signature;
/// * [`JxlError::Unsupported`] if the container carries a `jbrd` legacy JPEG
///   reconstruction box (excluded by `docs/CONCEPT.md`);
/// * [`JxlError::InvalidContainer`] if box headers or `jxlc`/`jxlp` sequences
///   violate ISO/IEC 18181-2.
pub fn parse_container(input: &[u8]) -> Result<ParsedContainer<'_>, JxlError> {
    if input.len() < 2 {
        return Err(JxlError::UnexpectedEof);
    }
    if input.starts_with(&CODESTREAM_SIGNATURE) {
        if input.len() > MAX_CODESTREAM_BYTES {
            return Err(JxlError::LimitExceeded("codestream exceeds size limit"));
        }
        return Ok(ParsedContainer {
            kind: JxlContainerKind::BareCodestream,
            codestream: Cow::Borrowed(input),
            level: None,
            exif: None,
            xmp: None,
        });
    }
    if !input.starts_with(&CONTAINER_SIGNATURE) {
        return Err(JxlError::InvalidSignature);
    }

    let mut pos = CONTAINER_SIGNATURE.len();
    let mut box_count = 0usize;
    let mut seen_ftyp = false;
    let mut single_jxlc: Option<&[u8]> = None;
    let mut partial_codestream: Vec<u8> = Vec::new();
    let mut next_jxlp_index: Option<u32> = None;
    let mut jxlp_finished = false;
    let mut level: Option<u8> = None;
    let mut exif: Option<Vec<u8>> = None;
    let mut xmp: Option<Vec<u8>> = None;
    let mut compressed_exif = None;
    let mut compressed_xmp = None;

    while pos < input.len() {
        box_count += 1;
        if box_count > MAX_CONTAINER_BOXES {
            return Err(JxlError::LimitExceeded("too many container boxes"));
        }
        let rem = &input[pos..];
        if rem.len() < 8 {
            return Err(JxlError::InvalidContainer("truncated box header"));
        }
        let size32 = u32::from_be_bytes([rem[0], rem[1], rem[2], rem[3]]);
        let box_type: [u8; 4] = [rem[4], rem[5], rem[6], rem[7]];
        let (header_len, payload_len) = match size32 {
            0 => (8usize, rem.len() - 8),
            1 => {
                if rem.len() < 16 {
                    return Err(JxlError::InvalidContainer("truncated 64-bit box header"));
                }
                let size64 = u64::from_be_bytes([
                    rem[8], rem[9], rem[10], rem[11], rem[12], rem[13], rem[14], rem[15],
                ]);
                if size64 < 16 {
                    return Err(JxlError::InvalidContainer(
                        "64-bit box size smaller than 16",
                    ));
                }
                let total = usize::try_from(size64)
                    .map_err(|_| JxlError::LimitExceeded("box size overflows usize"))?;
                (16usize, total - 16)
            }
            2..=7 => {
                return Err(JxlError::InvalidContainer("box size in 2..=7 is invalid"));
            }
            n => (8usize, (n as usize) - 8),
        };

        let box_end = pos
            .checked_add(header_len)
            .and_then(|v| v.checked_add(payload_len))
            .ok_or(JxlError::InvalidContainer("box size overflow"))?;
        if box_end > input.len() {
            return Err(JxlError::InvalidContainer("box extends past end of file"));
        }
        let payload = &input[(pos + header_len)..box_end];
        pos = box_end;

        match &box_type {
            b"JXL " => return Err(JxlError::InvalidContainer("duplicate JXL signature box")),
            b"ftyp" => {
                if box_count != 1 {
                    return Err(JxlError::InvalidContainer(
                        "ftyp box must immediately follow the JXL signature box",
                    ));
                }
                if payload.len() < 12 || !(payload.len() - 8).is_multiple_of(4) {
                    return Err(JxlError::InvalidContainer("invalid ftyp box length"));
                }
                let has_jxl_compat = payload[8..].as_chunks::<4>().0.iter().any(|b| b == b"jxl ");
                if &payload[0..4] != b"jxl " || !has_jxl_compat {
                    return Err(JxlError::InvalidContainer("invalid ftyp brand"));
                }
                seen_ftyp = true;
            }
            b"jxll" => {
                if !seen_ftyp {
                    return Err(JxlError::InvalidContainer("jxll box precedes ftyp"));
                }
                if box_count != 2 {
                    return Err(JxlError::InvalidContainer(
                        "jxll box must immediately follow ftyp",
                    ));
                }
                if level.is_some() {
                    return Err(JxlError::InvalidContainer("duplicate jxll box"));
                }
                if payload.len() != 1 {
                    return Err(JxlError::InvalidContainer(
                        "jxll box payload must be 1 byte",
                    ));
                }
                if payload[0] != 5 && payload[0] != 10 {
                    return Err(JxlError::InvalidContainer("jxll level must be 5 or 10"));
                }
                level = Some(payload[0]);
            }
            b"jxlc" => {
                if !seen_ftyp {
                    return Err(JxlError::InvalidContainer("jxlc box precedes ftyp"));
                }
                if single_jxlc.is_some() || next_jxlp_index.is_some() {
                    return Err(JxlError::InvalidContainer(
                        "duplicate jxlc or mixed jxlc/jxlp boxes",
                    ));
                }
                if payload.len() > MAX_CODESTREAM_BYTES {
                    return Err(JxlError::LimitExceeded("codestream exceeds size limit"));
                }
                single_jxlc = Some(payload);
            }
            b"jxlp" => {
                if !seen_ftyp {
                    return Err(JxlError::InvalidContainer("jxlp box precedes ftyp"));
                }
                if single_jxlc.is_some() || jxlp_finished {
                    return Err(JxlError::InvalidContainer(
                        "invalid jxlp box after jxlc or final jxlp",
                    ));
                }
                if payload.len() < 4 {
                    return Err(JxlError::InvalidContainer("jxlp box smaller than 4 bytes"));
                }
                let raw_idx = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
                let is_last = (raw_idx & 0x8000_0000) != 0;
                let idx = raw_idx & 0x7fff_ffff;
                let expected = next_jxlp_index.unwrap_or(0);
                if idx != expected {
                    return Err(JxlError::InvalidContainer("out-of-order jxlp box index"));
                }
                next_jxlp_index = Some(idx + 1);
                if is_last {
                    jxlp_finished = true;
                }
                let chunk = &payload[4..];
                if partial_codestream.len().saturating_add(chunk.len()) > MAX_CODESTREAM_BYTES {
                    return Err(JxlError::LimitExceeded("codestream exceeds size limit"));
                }
                partial_codestream
                    .try_reserve(chunk.len())
                    .map_err(|_| JxlError::LimitExceeded("partial codestream allocation failed"))?;
                partial_codestream.extend_from_slice(chunk);
            }
            b"jbrd" => {
                return Err(JxlError::Unsupported(
                    "legacy JPEG bitstream reconstruction (jbrd) is excluded by architecture policy",
                ));
            }
            b"brob" => {
                if payload.len() < 4 {
                    return Err(JxlError::InvalidContainer("brob box smaller than 4 bytes"));
                }
                let inner_type = &payload[0..4];
                if inner_type == b"jbrd" {
                    return Err(JxlError::Unsupported(
                        "legacy JPEG bitstream reconstruction (jbrd) is excluded by architecture policy",
                    ));
                }
                if matches!(
                    inner_type,
                    b"JXL " | b"ftyp" | b"jxlc" | b"jxlp" | b"jxll" | b"brob"
                ) {
                    return Err(JxlError::InvalidContainer(
                        "forbidden inner box type inside brob box",
                    ));
                }
                match inner_type {
                    b"Exif" => {
                        compressed_exif.get_or_insert(&payload[4..]);
                    }
                    b"xml " => {
                        compressed_xmp.get_or_insert(&payload[4..]);
                    }
                    _ => tracing::trace!(?inner_type, "ignoring compressed auxiliary box"),
                }
            }
            b"Exif" => {
                if payload.len() < 4 {
                    return Err(JxlError::InvalidContainer("Exif box smaller than 4 bytes"));
                }
                let tiff_offset =
                    u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]) as usize;
                let exif_body = &payload[4..];
                if tiff_offset > exif_body.len() {
                    return Err(JxlError::InvalidContainer(
                        "Exif tiff_header_offset exceeds box payload",
                    ));
                }
                if exif.is_none() {
                    if exif_body.len() - tiff_offset > MAX_METADATA_BYTES {
                        return Err(JxlError::LimitExceeded("Exif metadata exceeds size limit"));
                    }
                    exif = Some(copy_metadata(&exif_body[tiff_offset..])?);
                }
            }
            b"xml " => {
                if xmp.is_none() {
                    if payload.len() > MAX_METADATA_BYTES {
                        return Err(JxlError::LimitExceeded("XML metadata exceeds size limit"));
                    }
                    xmp = Some(copy_metadata(payload)?);
                }
            }
            _ => {
                tracing::trace!(?box_type, len = payload.len(), "ignoring auxiliary box");
            }
        }
    }

    if next_jxlp_index.is_some() && !jxlp_finished {
        return Err(JxlError::InvalidContainer("missing final jxlp box marker"));
    }

    let codestream = if let Some(cs) = single_jxlc {
        Cow::Borrowed(cs)
    } else if !partial_codestream.is_empty() {
        Cow::Owned(partial_codestream)
    } else {
        return Err(JxlError::InvalidContainer(
            "container has no jxlc or jxlp codestream box",
        ));
    };

    if !codestream.starts_with(&CODESTREAM_SIGNATURE) {
        return Err(JxlError::InvalidSignature);
    }
    if exif.is_none()
        && let Some(payload) = compressed_exif
    {
        let mut data = super::brotli::decode(payload, MAX_METADATA_BYTES + 4)?;
        if data.len() < 4 {
            return Err(JxlError::InvalidContainer(
                "compressed Exif box smaller than 4 bytes",
            ));
        }
        let offset = u32::from_be_bytes(data[..4].try_into().unwrap()) as usize;
        if offset > data.len() - 4 {
            return Err(JxlError::InvalidContainer(
                "compressed Exif TIFF offset exceeds payload",
            ));
        }
        data.drain(..4 + offset);
        exif = Some(data);
    }
    if xmp.is_none()
        && let Some(payload) = compressed_xmp
    {
        xmp = Some(super::brotli::decode(payload, MAX_METADATA_BYTES)?);
    }
    Ok(ParsedContainer {
        kind: JxlContainerKind::Container,
        codestream,
        level,
        exif,
        xmp,
    })
}

fn copy_metadata(payload: &[u8]) -> Result<Vec<u8>, JxlError> {
    let mut out = Vec::new();
    out.try_reserve_exact(payload.len())
        .map_err(|_| JxlError::LimitExceeded("metadata allocation failed"))?;
    out.extend_from_slice(payload);
    Ok(out)
}

/// Wraps a raw JPEG XL codestream (`0xFF 0x0A ...`) inside an ISO/IEC 18181-2
/// box container (`JXL ` signature + `ftyp` + optional `jxll` + `jxlc`).
///
/// # Errors
///
/// Returns [`JxlError::InvalidSignature`] if `codestream` does not begin with `0xFF 0x0A`.
pub fn write_container(
    codestream: &[u8],
    level: Option<u8>,
    exif: Option<&[u8]>,
    xmp: Option<&[u8]>,
) -> Result<Vec<u8>, JxlError> {
    if !codestream.starts_with(&CODESTREAM_SIGNATURE) {
        return Err(JxlError::InvalidSignature);
    }
    if codestream.len() > MAX_CODESTREAM_BYTES {
        return Err(JxlError::LimitExceeded("codestream exceeds size limit"));
    }
    if level.is_some_and(|n| n != 5 && n != 10) {
        return Err(JxlError::InvalidConfig("jxll level must be 5 or 10"));
    }
    if exif.is_some_and(|v| v.len() > MAX_METADATA_BYTES)
        || xmp.is_some_and(|v| v.len() > MAX_METADATA_BYTES)
    {
        return Err(JxlError::LimitExceeded("metadata exceeds size limit"));
    }
    let capacity = CONTAINER_SIGNATURE.len()
        + CONTAINER_FTYP_BOX.len()
        + 9 * usize::from(level.is_some())
        + 8
        + codestream.len()
        + exif.map_or(0, |v| 12 + v.len())
        + xmp.map_or(0, |v| 8 + v.len());
    let mut out = Vec::new();
    out.try_reserve_exact(capacity)
        .map_err(|_| JxlError::LimitExceeded("container allocation failed"))?;
    out.extend_from_slice(&CONTAINER_SIGNATURE);
    out.extend_from_slice(&CONTAINER_FTYP_BOX);

    if let Some(lvl) = level {
        write_box(&mut out, *b"jxll", &[lvl]);
    }
    write_box(&mut out, *b"jxlc", codestream);

    if let Some(exif_bytes) = exif {
        // Bounded metadata is always representable as a 32-bit box size.
        out.extend_from_slice(&((12 + exif_bytes.len()) as u32).to_be_bytes());
        out.extend_from_slice(b"Exif");
        out.extend_from_slice(&0u32.to_be_bytes());
        out.extend_from_slice(exif_bytes);
    }
    if let Some(xmp_bytes) = xmp {
        write_box(&mut out, *b"xml ", xmp_bytes);
    }
    Ok(out)
}

fn write_box(out: &mut Vec<u8>, box_type: [u8; 4], payload: &[u8]) {
    let total = 8u64 + (payload.len() as u64);
    if let Ok(size32) = u32::try_from(total) {
        out.extend_from_slice(&size32.to_be_bytes());
        out.extend_from_slice(&box_type);
        out.extend_from_slice(payload);
    } else {
        let total64 = 16u64 + (payload.len() as u64);
        out.extend_from_slice(&1u32.to_be_bytes());
        out.extend_from_slice(&box_type);
        out.extend_from_slice(&total64.to_be_bytes());
        out.extend_from_slice(payload);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malformed_extended_size_and_partial_indices_are_rejected() {
        let mut bytes = CONTAINER_SIGNATURE.to_vec();
        bytes.extend_from_slice(&CONTAINER_FTYP_BOX);
        let mut huge = bytes.clone();
        huge.extend_from_slice(&1u32.to_be_bytes());
        huge.extend_from_slice(b"jxlc");
        huge.extend_from_slice(&u64::MAX.to_be_bytes());
        assert!(parse_container(&huge).is_err());
        write_box(&mut bytes, *b"jxlp", &[0, 0, 0, 0, 0xff]);
        let mut missing_final = bytes.clone();
        write_box(&mut missing_final, *b"jxlp", &[0, 0, 0, 1, 0x0a]);
        assert!(matches!(
            parse_container(&missing_final),
            Err(JxlError::InvalidContainer(_))
        ));
        let mut wrong_index = bytes.clone();
        write_box(&mut wrong_index, *b"jxlp", &[0x80, 0, 0, 2, 0x0a]);
        assert!(matches!(
            parse_container(&wrong_index),
            Err(JxlError::InvalidContainer(_))
        ));
        write_box(&mut bytes, *b"jxlp", &[0x80, 0, 0, 1, 0x0a]);
        assert_eq!(
            parse_container(&bytes).unwrap().codestream.as_ref(),
            &[0xff, 0x0a]
        );
    }

    #[test]
    fn brob_cannot_hide_structural_or_excluded_boxes() {
        let bytes = write_container(&CODESTREAM_SIGNATURE, None, None, None).unwrap();
        for inner in [
            b"JXL ", b"ftyp", b"jxll", b"jxlc", b"jxlp", b"brob", b"jbrd",
        ] {
            let mut input = bytes.clone();
            write_box(&mut input, *b"brob", inner);
            assert!(parse_container(&input).is_err(), "{inner:?}");
        }
        let mut input = bytes;
        write_box(&mut input, *b"brob", b"xml \x00");
        assert!(parse_container(&input).is_err());
        write_box(&mut input, *b"xml ", b"<ordinary/>");
        assert_eq!(
            parse_container(&input).unwrap().xmp.as_deref(),
            Some(&b"<ordinary/>"[..])
        );
    }

    #[test]
    fn compressed_metadata_retained_with_exif_offset() {
        // Synthetic payloads compressed with brotli 1.2.1 (black-box), q5 for
        // Exif, q5 for dictionary-dependent XML; both generated locally.
        let mut input = write_container(&CODESTREAM_SIGNATURE, None, None, None).unwrap();
        let mut exif = b"Exif".to_vec();
        exif.extend_from_slice(&[
            0xa1, 0x50, 0x10, 0x00, 0x20, 0xa0, 0x1b, 0x1b, 0xbf, 0xb6, 0x62, 0x6a, 0x2f, 0x51,
            0x90, 0x6e, 0x30, 0x18, 0x40, 0xb6, 0x80, 0x7f, 0x2f, 0x19, 0xe4, 0x6a,
        ]);
        write_box(&mut input, *b"brob", &exif);
        let mut xml = b"xml ".to_vec();
        xml.extend_from_slice(&[
            0xa1, 0x40, 0x01, 0x00, 0x20, 0x3a, 0x39, 0xd2, 0xc0, 0x02, 0xf9, 0x2e, 0x12, 0x50,
            0x90, 0xf5, 0xed, 0x78, 0xd8, 0x80, 0x03, 0x87, 0x8c, 0x93, 0x06, 0x39, 0x4f, 0x2a,
            0x15, 0x91, 0x19, 0x77, 0x56, 0xfe, 0x2b, 0xae, 0x81, 0x6f, 0xb9, 0x43, 0x58, 0xd0,
            0x91, 0x09,
        ]);
        write_box(&mut input, *b"brob", &xml);
        let parsed = parse_container(&input).unwrap();
        let mut expected = b"II*\0".to_vec();
        expected.extend_from_slice(&[2, 3, 4, 5].repeat(128));
        assert_eq!(parsed.exif.as_deref(), Some(expected.as_slice()));
        assert_eq!(
            parsed.xmp.as_deref(),
            Some(&b"<xmp><title>Sample metadata</title></xmp>"[..])
        );
    }

    #[test]
    fn bare_codestream_and_container_round_trip() {
        let dummy_cs = [0xff, 0x0a, 0x00, 0x01, 0x02, 0x03];
        let bare = parse_container(&dummy_cs).expect("bare");
        assert_eq!(bare.kind, JxlContainerKind::BareCodestream);
        assert_eq!(&*bare.codestream, &dummy_cs);

        let wrapped =
            write_container(&dummy_cs, Some(5), Some(b"II*\0"), Some(b"<xmp/>")).expect("wrap");
        let parsed = parse_container(&wrapped).expect("parse container");
        assert_eq!(parsed.kind, JxlContainerKind::Container);
        assert_eq!(&*parsed.codestream, &dummy_cs);
        assert_eq!(parsed.level, Some(5));
        assert_eq!(parsed.exif.as_deref(), Some(&b"II*\0"[..]));
        assert_eq!(parsed.xmp.as_deref(), Some(&b"<xmp/>"[..]));
    }

    #[test]
    fn jbrd_box_is_rejected_by_policy() {
        let dummy_cs = [0xff, 0x0a, 0x00];
        let mut bytes = write_container(&dummy_cs, None, None, None).expect("wrap");
        write_box(&mut bytes, *b"jbrd", &[1, 2, 3, 4]);
        let err = parse_container(&bytes).expect_err("jbrd must be rejected");
        assert!(matches!(err, JxlError::Unsupported(_)));
    }

    #[test]
    fn invalid_level_and_late_level_box_are_rejected() {
        let cs = [0xff, 0x0a];
        assert!(write_container(&cs, Some(6), None, None).is_err());
        let mut bytes = write_container(&cs, None, None, None).unwrap();
        write_box(&mut bytes, *b"jxll", &[5]);
        assert!(matches!(
            parse_container(&bytes),
            Err(JxlError::InvalidContainer(_))
        ));
    }
}
