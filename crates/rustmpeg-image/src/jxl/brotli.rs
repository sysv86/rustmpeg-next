// SPDX-License-Identifier: Apache-2.0
//! Bounded RFC 7932 decoder for JPEG XL compressed metadata.
//!
//! Independent implementation of RFC 7932 sections 3–10. The normative
//! dictionary and transformation data in `brotli_data/` are extracted solely
//! from Appendices A and B, under the IETF Trust Revised BSD license recorded
//! in that directory. Decoder algorithms are original Apache-2.0 code.

use super::{JxlError, bits::BitReader};

const MAX_META_BLOCKS: usize = 16_384;
const MAX_COMPRESSED_BYTES: usize = 32 * 1024 * 1024;
// Bound repeated large Huffman header construction independently of output.
const MAX_PREFIX_TREES: usize = 65_536;
const MAX_EMPTY_DICTIONARY_COMMANDS: usize = 65_536;

const DICTIONARY: &[u8; 122_784] = include_bytes!("brotli_data/dictionary.bin");
const WORD_BITS: &[u8; 25] = include_bytes!("brotli_data/word_bits.bin");
const TRANSFORMS: &[u8; 648] = include_bytes!("brotli_data/transforms.bin");

const fn dictionary_offsets() -> [usize; 25] {
    let mut offsets = [0; 25];
    let mut n = 4;
    while n < 24 {
        offsets[n + 1] = offsets[n] + n * (1 << WORD_BITS[n]);
        n += 1;
    }
    offsets
}

const fn transform_offsets() -> [usize; 121] {
    let mut offsets = [0; 121];
    let mut pos = 0;
    let mut i = 0;
    while i < offsets.len() {
        offsets[i] = pos;
        while TRANSFORMS[pos] != 0 {
            pos += 1;
        }
        pos += 2; // Prefix terminator and elementary transform identifier.
        while TRANSFORMS[pos] != 0 {
            pos += 1;
        }
        pos += 1;
        i += 1;
    }
    assert!(pos == TRANSFORMS.len());
    offsets
}

const DICTIONARY_OFFSETS: [usize; 25] = dictionary_offsets();
const TRANSFORM_OFFSETS: [usize; 121] = transform_offsets();

// RFC 7932 §8: distance beyond the available LZ77 window selects a
// length-specific word and a transformation. Validate before indexing.
fn dictionary_reference(
    length: usize,
    distance: usize,
    max_distance: usize,
) -> Result<(&'static [u8], usize), JxlError> {
    if !(4..=24).contains(&length) {
        return Err(invalid("invalid Brotli dictionary copy length"));
    }
    let id = distance
        .checked_sub(max_distance)
        .and_then(|v| v.checked_sub(1))
        .ok_or(invalid("invalid Brotli dictionary distance"))?;
    let bits = WORD_BITS[length];
    let transform = id >> bits;
    if transform >= TRANSFORM_OFFSETS.len() {
        return Err(invalid("invalid Brotli dictionary transform index"));
    }
    let word = id & ((1usize << bits) - 1);
    let start = DICTIONARY_OFFSETS[length] + word * length;
    Ok((&DICTIONARY[start..start + length], transform))
}

// Fermentation is byte-oriented, not Unicode uppercasing. In particular,
// incomplete multibyte sequences must not read outside the selected word.
fn ferment(word: &mut [u8], all: bool) {
    let mut pos = 0;
    while pos < word.len() {
        let (advance, mask) = match word[pos] {
            b'a'..=b'z' => (1, 32),
            0..=191 => (1, 0),
            192..=223 => (2, 32),
            _ => (3, 5),
        };
        if let Some(byte) = word.get_mut(pos + advance - 1) {
            *byte ^= mask;
        }
        pos += advance;
        if !all {
            break;
        }
    }
}

fn dictionary_word(word: &[u8], transform: usize, dest: &mut [u8; 37]) -> usize {
    let data = &TRANSFORMS[TRANSFORM_OFFSETS[transform]..];
    let prefix_len = data.iter().position(|&v| v == 0).unwrap();
    let op = data[prefix_len + 1];
    let tail = &data[prefix_len + 2..];
    let suffix_len = tail.iter().position(|&v| v == 0).unwrap();
    let body = match op {
        3..=11 => &word[usize::from(op - 2).min(word.len())..],
        12..=20 => &word[..word.len().saturating_sub(usize::from(op - 11))],
        _ => word,
    };
    let body_end = prefix_len + body.len();
    let end = body_end + suffix_len;
    dest[..prefix_len].copy_from_slice(&data[..prefix_len]);
    dest[prefix_len..body_end].copy_from_slice(body);
    if op == 1 || op == 2 {
        ferment(&mut dest[prefix_len..body_end], op == 2);
    }
    dest[body_end..end].copy_from_slice(&tail[..suffix_len]);
    end
}

fn invalid(message: &'static str) -> JxlError {
    JxlError::InvalidBitstream(message)
}

fn read(br: &mut BitReader<'_>, n: usize) -> Result<usize, JxlError> {
    Ok(br.read_bits(n)? as usize)
}

// RFC 7932 section 3: canonical Huffman codes, represented by counts and
// sorted symbols rather than an exponentially sized lookup table.
struct Prefix {
    counts: [usize; 16],
    symbols: Vec<usize>,
    single: Option<usize>,
}

impl Prefix {
    fn single(symbol: usize) -> Self {
        Self {
            counts: [0; 16],
            symbols: Vec::new(),
            single: Some(symbol),
        }
    }

    fn from_lengths(lengths: &[u8]) -> Result<Self, JxlError> {
        let mut counts = [0usize; 16];
        for &length in lengths {
            if length > 15 {
                return Err(invalid("Brotli prefix length exceeds 15"));
            }
            if length != 0 {
                counts[length as usize] += 1;
            }
        }
        let kraft: usize = (1..=15).map(|n| counts[n] << (15 - n)).sum();
        if kraft != 32768 {
            return Err(invalid("invalid Brotli prefix Kraft sum"));
        }
        let mut symbols = Vec::with_capacity(lengths.len());
        for n in 1..=15 {
            symbols.extend(
                lengths
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &v)| (v == n).then_some(i)),
            );
        }
        Ok(Self {
            counts,
            symbols,
            single: None,
        })
    }

    fn symbol(&self, br: &mut BitReader<'_>) -> Result<usize, JxlError> {
        if let Some(symbol) = self.single {
            return Ok(symbol);
        }
        let mut code = 0usize;
        let mut first = 0usize;
        let mut index = 0usize;
        for n in 1..=15 {
            code = (code << 1) | read(br, 1)?;
            let count = self.counts[n];
            if code >= first && code - first < count {
                return Ok(self.symbols[index + code - first]);
            }
            index += count;
            first = (first + count) << 1;
        }
        Err(invalid("invalid Brotli prefix symbol"))
    }

    fn parse(br: &mut BitReader<'_>, alphabet: usize) -> Result<Self, JxlError> {
        let skip = read(br, 2)?;
        let mut lengths = vec![0u8; alphabet];
        if skip == 1 {
            let n = read(br, 2)? + 1;
            let width = (alphabet - 1).ilog2() as usize + 1;
            let mut symbols = [0usize; 4];
            for i in 0..n {
                let value = read(br, width)?;
                if value >= alphabet || symbols[..i].contains(&value) {
                    return Err(invalid("invalid Brotli simple prefix symbol"));
                }
                symbols[i] = value;
            }
            if n == 1 {
                return Ok(Self::single(symbols[0]));
            }
            let lens = match n {
                2 => [1, 1, 0, 0],
                3 => [1, 2, 2, 0],
                _ if br.read_bool()? => [1, 2, 3, 3],
                _ => [2, 2, 2, 2],
            };
            for (&s, &len) in symbols[..n].iter().zip(&lens) {
                lengths[s] = len;
            }
            return Self::from_lengths(&lengths);
        }

        // Section 3.5: the small code used to encode the code lengths.
        let order = [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        let mut cl = [0u8; 18];
        let mut space = 32usize;
        for &index in &order[skip..] {
            let length = match read(br, 2)? {
                0 => 0,
                1 => 4,
                2 => 3,
                _ if !br.read_bool()? => 2,
                _ if !br.read_bool()? => 1,
                _ => 5,
            };
            cl[index] = length;
            if length != 0 {
                space = space
                    .checked_sub(32 >> length)
                    .ok_or(invalid("oversubscribed Brotli code-length tree"))?;
                if space == 0 {
                    break;
                }
            }
        }
        let nonzero = cl.iter().filter(|&&x| x != 0).count();
        let tree = if nonzero == 1 {
            Self::single(cl.iter().position(|&x| x != 0).unwrap())
        } else {
            Self::from_lengths(&cl)?
        };
        let mut position = 0usize;
        let mut last_nonzero = 8u8;
        let mut previous_repeat = 0usize;
        let mut previous_symbol = 0usize;
        let mut space = 32768usize;
        while position < alphabet && space != 0 {
            let symbol = tree.symbol(br)?;
            let (length, count) = if symbol < 16 {
                previous_repeat = 0;
                if symbol != 0 {
                    last_nonzero = symbol as u8;
                }
                (symbol as u8, 1)
            } else {
                let bits = if symbol == 16 { 2 } else { 3 };
                let mut count = read(br, bits)? + 3;
                if previous_symbol == symbol {
                    count += (previous_repeat - 2) << bits;
                    let additional = count - previous_repeat;
                    previous_repeat = count;
                    count = additional;
                } else {
                    previous_repeat = count;
                }
                (if symbol == 16 { last_nonzero } else { 0 }, count)
            };
            previous_symbol = symbol;
            if count > alphabet - position {
                return Err(invalid("Brotli code-length repeat exceeds alphabet"));
            }
            if length != 0 {
                space = space
                    .checked_sub(count << (15 - length))
                    .ok_or(invalid("oversubscribed Brotli prefix tree"))?;
            }
            lengths[position..position + count].fill(length);
            position += count;
        }
        Self::from_lengths(&lengths)
    }
}

// Sections 5 and 6: lengths are contiguous ranges with power-of-two widths.
const INSERT_BITS: [usize; 24] = [
    0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 12, 14, 24,
];
const COPY_BITS: [usize; 24] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 24,
];
const BLOCK_BITS: [usize; 26] = [
    2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 7, 8, 9, 10, 11, 12, 13, 24,
];

fn length(
    br: &mut BitReader<'_>,
    widths: &[usize],
    code: usize,
    initial: usize,
) -> Result<usize, JxlError> {
    let base = initial + widths[..code].iter().map(|n| 1usize << n).sum::<usize>();
    Ok(base + read(br, widths[code])?)
}

fn type_count(br: &mut BitReader<'_>) -> Result<usize, JxlError> {
    if !br.read_bool()? {
        return Ok(1);
    }
    let bits = read(br, 3)?;
    Ok((1 << bits) + read(br, bits)? + 1)
}

struct Blocks {
    types: usize,
    current: usize,
    previous: usize,
    remaining: usize,
    trees: Option<(Prefix, Prefix)>,
}

impl Blocks {
    fn parse(br: &mut BitReader<'_>) -> Result<Self, JxlError> {
        let types = type_count(br)?;
        let mut out = Self {
            types,
            current: 0,
            previous: 1,
            remaining: 0,
            trees: None,
        };
        if types > 1 {
            let kind = Prefix::parse(br, types + 2)?;
            let count = Prefix::parse(br, 26)?;
            let code = count.symbol(br)?;
            out.remaining = length(br, &BLOCK_BITS, code, 1)?;
            out.trees = Some((kind, count));
        }
        Ok(out)
    }

    fn next(&mut self, br: &mut BitReader<'_>) -> Result<usize, JxlError> {
        if let Some((kind, count)) = &self.trees {
            if self.remaining == 0 {
                let next = match kind.symbol(br)? {
                    0 => self.previous,
                    1 => (self.current + 1) % self.types,
                    n => n - 2,
                };
                self.previous = self.current;
                self.current = next;
                let code = count.symbol(br)?;
                self.remaining = length(br, &BLOCK_BITS, code, 1)?;
            }
            self.remaining -= 1;
        }
        Ok(self.current)
    }
}

// Section 7.1: equivalent classifications of the normative context tables.
fn signed_class(x: u8) -> usize {
    match x {
        0 => 0,
        1..=15 => 1,
        16..=63 => 2,
        64..=127 => 3,
        128..=191 => 4,
        192..=239 => 5,
        240..=254 => 6,
        255 => 7,
    }
}

fn utf8_first(x: u8) -> usize {
    match x {
        9 | 10 | 13 => 4,
        0..=31 | 127 => 0,
        b' ' => 8,
        b'"' | b'\'' => 16,
        b'%' => 20,
        b'(' | b'<' | b'[' | b'{' => 24,
        b')' | b'>' | b']' | b'}' => 28,
        b',' | b':' | b';' => 32,
        b'.' => 36,
        b'=' => 40,
        b'0'..=b'9' => 44,
        b'A' | b'E' | b'I' | b'O' | b'U' => 48,
        b'A'..=b'Z' => 52,
        b'a' | b'e' | b'i' | b'o' | b'u' => 56,
        b'a'..=b'z' => 60,
        128..=191 => (x & 1) as usize,
        192..=255 => 2 + (x & 1) as usize,
        _ => 12,
    }
}

fn utf8_second(x: u8) -> usize {
    match x {
        0..=32 | 127..=223 => 0,
        b'0'..=b'9' | b'A'..=b'Z' | 224..=255 => 2,
        b'a'..=b'z' => 3,
        _ => 1,
    }
}

fn context(mode: usize, out: &[u8]) -> usize {
    let p1 = out.last().copied().unwrap_or(0);
    let p2 = out.len().checked_sub(2).map_or(0, |i| out[i]);
    match mode {
        0 => (p1 & 63) as usize,
        1 => (p1 >> 2) as usize,
        2 => utf8_first(p1) | utf8_second(p2),
        _ => (signed_class(p1) << 3) | signed_class(p2),
    }
}

fn context_map(br: &mut BitReader<'_>, size: usize, trees: usize) -> Result<Vec<usize>, JxlError> {
    if trees == 1 {
        return Ok(vec![0; size]);
    }
    let runs = if br.read_bool()? { read(br, 4)? + 1 } else { 0 };
    let prefix = Prefix::parse(br, trees + runs)?;
    let mut map = Vec::with_capacity(size);
    while map.len() < size {
        let symbol = prefix.symbol(br)?;
        if symbol == 0 {
            map.push(0);
        } else if symbol <= runs {
            let count = (1 << symbol) + read(br, symbol)?;
            if count > size - map.len() {
                return Err(invalid("Brotli context map run exceeds size"));
            }
            map.resize(map.len() + count, 0);
        } else {
            map.push(symbol - runs);
        }
    }
    if br.read_bool()? {
        let mut order: [usize; 256] = std::array::from_fn(|i| i);
        for entry in &mut map {
            let index = *entry;
            *entry = order[index];
            order[..=index].rotate_right(1);
        }
    }
    let mut seen = [false; 256];
    for &entry in &map {
        seen[entry] = true;
    }
    if !seen[..trees].iter().all(|&v| v) {
        return Err(invalid("Brotli context map has unused trees"));
    }
    Ok(map)
}

fn distance(
    br: &mut BitReader<'_>,
    code: usize,
    postfix: usize,
    direct: usize,
    history: &[usize; 4],
) -> Result<usize, JxlError> {
    if code < 4 {
        return Ok(history[code]);
    }
    if code < 16 {
        let (base, delta) = if code < 10 {
            (history[0], code - 4)
        } else {
            (history[1], code - 10)
        };
        let magnitude = delta / 2 + 1;
        return if delta.is_multiple_of(2) {
            base.checked_sub(magnitude)
                .filter(|&v| v != 0)
                .ok_or(invalid("nonpositive Brotli backward distance"))
        } else {
            Ok(base + magnitude)
        };
    }
    let code = code - 16;
    if code < direct {
        return Ok(code + 1);
    }
    let code = code - direct;
    let high = code >> postfix;
    let bits = 1 + (high >> 1);
    let extra = read(br, bits)?;
    let offset = ((2 + (high & 1)) << bits) - 4;
    Ok(((offset + extra) << postfix) + (code & ((1 << postfix) - 1)) + direct + 1)
}

fn compressed_block(
    br: &mut BitReader<'_>,
    out: &mut Vec<u8>,
    end: usize,
    window: usize,
    history: &mut [usize; 4],
    tree_budget: &mut usize,
    empty_dictionary_budget: &mut usize,
) -> Result<(), JxlError> {
    let mut literals = Blocks::parse(br)?;
    let mut commands = Blocks::parse(br)?;
    let mut distances = Blocks::parse(br)?;
    let postfix = read(br, 2)?;
    let direct = read(br, 4)? << postfix;
    let modes = (0..literals.types)
        .map(|_| read(br, 2))
        .collect::<Result<Vec<_>, _>>()?;
    let nlit = type_count(br)?;
    let lit_map = context_map(br, literals.types * 64, nlit)?;
    let ndist = type_count(br)?;
    let dist_map = context_map(br, distances.types * 4, ndist)?;
    *tree_budget = tree_budget
        .checked_sub(nlit + ndist + commands.types + 8)
        .ok_or(JxlError::LimitExceeded(
            "Brotli prefix tree budget exceeded",
        ))?;
    let lt = (0..nlit)
        .map(|_| Prefix::parse(br, 256))
        .collect::<Result<Vec<_>, _>>()?;
    let ct = (0..commands.types)
        .map(|_| Prefix::parse(br, 704))
        .collect::<Result<Vec<_>, _>>()?;
    let dt = (0..ndist)
        .map(|_| Prefix::parse(br, 16 + direct + (48 << postfix)))
        .collect::<Result<Vec<_>, _>>()?;
    while out.len() < end {
        let before = out.len();
        let code = ct[commands.next(br)?].symbol(br)?;
        // Section 5: each 64-symbol cell selects ranges of insert/copy codes.
        let (i, c) = match code >> 6 {
            0 | 2 => (0, 0),
            1 | 3 => (0, 8),
            4 => (8, 0),
            5 => (8, 8),
            6 => (0, 16),
            7 => (16, 0),
            8 => (8, 16),
            9 => (16, 8),
            _ => (16, 16),
        };
        let insert = length(br, &INSERT_BITS, i + ((code >> 3) & 7), 0)?;
        let copy = length(br, &COPY_BITS, c + (code & 7), 2)?;
        if insert > end - out.len() {
            return Err(invalid("Brotli insertion exceeds meta-block"));
        }
        for _ in 0..insert {
            let kind = literals.next(br)?;
            let index = lit_map[kind * 64 + context(modes[kind], out)];
            out.push(lt[index].symbol(br)? as u8);
        }
        if out.len() == end {
            break;
        }
        let dcode = if code < 128 {
            0
        } else {
            let kind = distances.next(br)?;
            dt[dist_map[kind * 4 + (copy - 2).min(3)]].symbol(br)?
        };
        let dist = distance(br, dcode, postfix, direct, history)?;
        let max_distance = out.len().min(window);
        if dist > max_distance {
            let (word, transform) = dictionary_reference(copy, dist, max_distance)?;
            let mut buffer = [0u8; 37];
            let written = dictionary_word(word, transform, &mut buffer);
            if written > end - out.len() {
                return Err(invalid("Brotli dictionary copy exceeds meta-block"));
            }
            out.extend_from_slice(&buffer[..written]);
            if out.len() == before {
                *empty_dictionary_budget =
                    empty_dictionary_budget
                        .checked_sub(1)
                        .ok_or(JxlError::LimitExceeded(
                            "Brotli empty dictionary command budget exceeded",
                        ))?;
            }
            // Dictionary references never update the LZ77 distance history.
            continue;
        }
        if copy > end - out.len() {
            return Err(invalid("Brotli backward copy exceeds meta-block"));
        }
        if dcode != 0 {
            history.rotate_right(1);
            history[0] = dist;
        }
        for _ in 0..copy {
            out.push(out[out.len() - dist]);
        }
    }
    Ok(())
}

/// Decodes a single RFC 7932 stream, bounded by caller-supplied output size.
pub(super) fn decode(input: &[u8], limit: usize) -> Result<Vec<u8>, JxlError> {
    if input.len() > MAX_COMPRESSED_BYTES {
        return Err(JxlError::LimitExceeded(
            "Brotli compressed input exceeds limit",
        ));
    }
    let mut br = BitReader::new(input);
    let wbits = if !br.read_bool()? {
        16
    } else {
        let n = read(&mut br, 3)?;
        if n != 0 {
            17 + n
        } else {
            match read(&mut br, 3)? {
                0 => 17,
                1 => return Err(invalid("reserved Brotli window size")),
                n => 8 + n,
            }
        }
    };
    let window = (1 << wbits) - 16;
    let mut history = [4, 11, 15, 16];
    let mut tree_budget = MAX_PREFIX_TREES;
    let mut empty_dictionary_budget = MAX_EMPTY_DICTIONARY_COMMANDS;
    let mut out = Vec::new();
    for _ in 0..MAX_META_BLOCKS {
        let last = br.read_bool()?;
        if last && br.read_bool()? {
            return finish(br, out);
        }
        let nibbles = read(&mut br, 2)? + 4;
        if nibbles == 7 {
            if br.read_bool()? {
                return Err(invalid("reserved Brotli metadata flag"));
            }
            let bytes = read(&mut br, 2)?;
            let length = read(&mut br, bytes * 8)?;
            if bytes > 1 && length < (1 << ((bytes - 1) * 8)) {
                return Err(invalid("noncanonical Brotli metadata length"));
            }
            br.zero_pad_to_byte()?;
            br.skip_bits(if bytes == 0 { 0 } else { (length + 1) * 8 })?;
        } else {
            let length = read(&mut br, nibbles * 4)?;
            if nibbles > 4 && length < (1 << ((nibbles - 1) * 4)) {
                return Err(invalid("noncanonical Brotli meta-block length"));
            }
            let length = length + 1;
            let end = out
                .len()
                .checked_add(length)
                .filter(|&n| n <= limit)
                .ok_or(JxlError::LimitExceeded(
                    "Brotli output exceeds metadata limit",
                ))?;
            out.try_reserve(length)
                .map_err(|_| JxlError::LimitExceeded("Brotli output allocation failed"))?;
            if !last && br.read_bool()? {
                br.zero_pad_to_byte()?;
                let start = br.bytes_read();
                br.skip_bits(length * 8)?;
                out.extend_from_slice(&input[start..start + length]);
            } else {
                compressed_block(
                    &mut br,
                    &mut out,
                    end,
                    window,
                    &mut history,
                    &mut tree_budget,
                    &mut empty_dictionary_budget,
                )?;
            }
        }
        if last {
            return finish(br, out);
        }
    }
    Err(JxlError::LimitExceeded("too many Brotli meta-blocks"))
}

fn finish(mut br: BitReader<'_>, out: Vec<u8>) -> Result<Vec<u8>, JxlError> {
    br.zero_pad_to_byte()?;
    if br.remaining_bits() != 0 {
        return Err(invalid("trailing bytes after Brotli stream"));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Synthetic fixtures generated with brotli 1.2.1 -q 0 and -q 5.
    const RAW: &[u8] = &[0x03, 0x00, 0x80, b'x', 0x03];
    const PATTERN: &[u8] = &[
        0xf1, 0xf8, 0xff, 0x01, 0x20, 0x2d, 0x30, 0x40, 0x50, 0x20, 0x4e, 0x0b, 0xc0, 0xf6, 0x06,
        0x00, 0x1b,
    ];

    #[test]
    fn oracle_raw_and_compressed_blocks() {
        assert_eq!(decode(&[0x33], 0).unwrap(), b"");
        assert_eq!(decode(RAW, 1).unwrap(), b"x");
        assert_eq!(decode(PATTERN, 16384).unwrap(), [2, 3, 4, 5].repeat(4096));
    }

    #[test]
    fn limits_truncation_and_trailing_data() {
        assert!(matches!(
            decode(PATTERN, 16383),
            Err(JxlError::LimitExceeded(_))
        ));
        for input in [RAW, PATTERN] {
            for n in 0..input.len() {
                assert!(
                    decode(&input[..n], 16384).is_err(),
                    "accepted truncation {n}"
                );
            }
            let mut extra = input.to_vec();
            extra.push(0);
            assert!(decode(&extra, 16384).is_err());
        }
        assert!(decode(&[0x11], 1024).is_err()); // Reserved window code.
        assert!(decode(&[0xb3], 1024).is_err()); // Nonzero final padding.
    }

    #[test]
    fn dictionary_reference_matches_oracle() {
        // brotli -q 5 on <xmp><title>Sample metadata</title></xmp>
        let data = [
            0xa1, 0x40, 0x01, 0x00, 0x20, 0x3a, 0x39, 0xd2, 0xc0, 0x02, 0xf9, 0x2e, 0x12, 0x50,
            0x90, 0xf5, 0xed, 0x78, 0xd8, 0x80, 0x03, 0x87, 0x8c, 0x93, 0x06, 0x39, 0x4f, 0x2a,
            0x15, 0x91, 0x19, 0x77, 0x56, 0xfe, 0x2b, 0xae, 0x81, 0x6f, 0xb9, 0x43, 0x58, 0xd0,
            0x91, 0x09,
        ];
        assert_eq!(
            decode(&data, 1024).unwrap(),
            b"<xmp><title>Sample metadata</title></xmp>"
        );
    }

    #[test]
    fn dictionary_data_checksums_and_index_boundaries() {
        fn crc32(data: &[u8]) -> u32 {
            let mut state = !0u32;
            for &byte in data {
                state ^= u32::from(byte);
                for _ in 0..8 {
                    state = (state >> 1) ^ (0xedb88320 & 0u32.wrapping_sub(state & 1));
                }
            }
            !state
        }
        assert_eq!(crc32(DICTIONARY), 0x5136cb04);
        assert_eq!(crc32(WORD_BITS), 0x4a924b7d);
        assert_eq!(crc32(TRANSFORMS), 0x3d965f81);
        let max_distance = 1024;
        for (length, &bits) in WORD_BITS.iter().enumerate().skip(4) {
            let count = 1usize << bits;
            for index in [0, count - 1] {
                for transform in 0..121 {
                    let distance = max_distance + 1 + transform * count + index;
                    let (word, actual_transform) =
                        dictionary_reference(length, distance, max_distance).unwrap();
                    assert_eq!(actual_transform, transform);
                    assert_eq!(word.len(), length);
                    let mut dest = [0; 37];
                    let size = dictionary_word(word, transform, &mut dest);
                    assert!(size <= length + 13);
                    if transform == 0 {
                        assert_eq!(&dest[..size], word);
                    }
                }
            }
            assert!(
                dictionary_reference(length, max_distance + 1 + 121 * count, max_distance).is_err()
            );
            assert!(dictionary_reference(length, max_distance, max_distance).is_err());
        }
        assert!(dictionary_reference(3, 1, 0).is_err());
        assert!(dictionary_reference(25, 1, 0).is_err());
    }

    #[test]
    fn dictionary_transforms_use_byte_operations() {
        let mut dest = [0; 37];
        for (id, expected) in [
            (0, &b"abcd"[..]),
            (2, &b" abcd "[..]),
            (3, &b"bcd"[..]),
            (9, &b"Abcd"[..]),
            (12, &b"abc"[..]),
            (44, &b"ABCD"[..]),
            (54, &b""[..]),
        ] {
            let len = dictionary_word(b"abcd", id, &mut dest);
            assert_eq!(&dest[..len], expected);
        }
        let mut multibyte = [b'a', 0xc3, 0xa9, 0xe1, 0x80, 0x80, 0xc3];
        ferment(&mut multibyte, true);
        assert_eq!(multibyte, [b'A', 0xc3, 0x89, 0xe1, 0x80, 0x85, 0xc3]);
        let mut truncated = [0xe1, 0x80];
        ferment(&mut truncated, false);
        assert_eq!(truncated, [0xe1, 0x80]);
    }

    #[test]
    fn normative_context_classification_crc() {
        // RFC 7932 §7.1 normative CRC-32 values, not imported lookup tables.
        fn crc(f: fn(u8) -> usize) -> u32 {
            let mut state = !0u32;
            for byte in 0..=255 {
                state ^= f(byte) as u32;
                for _ in 0..8 {
                    state = (state >> 1) ^ (0xedb88320 & 0u32.wrapping_sub(state & 1));
                }
            }
            !state
        }
        assert_eq!(crc(utf8_first), 0x8e91efb7);
        assert_eq!(crc(utf8_second), 0xd01a32f4);
        assert_eq!(crc(signed_class), 0x0dd7a0d6);
    }

    #[test]
    fn malformed_random_inputs_do_not_panic() {
        let mut state = 0x12345678u32;
        for len in 0..96 {
            for _ in 0..32 {
                let data: Vec<u8> = (0..len)
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 17;
                        state ^= state << 5;
                        state as u8
                    })
                    .collect();
                let _ = decode(&data, 4096);
            }
        }
    }
}
