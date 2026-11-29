// SPDX-License-Identifier: Apache-2.0
//! Bounded range encoding for one Opus frame (RFC 6716, Section 5.1).
//!
//! The arithmetic is the inverse of the cumulative intervals in Section 4.1.
//! This is an entropy primitive, not a SILK or CELT audio encoder.

use super::{MAX_FRAME_BYTES, OpusError};

/// A range coder with a fixed frame byte budget, including raw bits.
#[derive(Debug)]
pub struct RangeEncoder {
    capacity: usize,
    low: u32,
    width: u32,
    pending: Option<u8>,
    deferred: usize,
    prefix: Vec<u8>,
    raw: Vec<u8>,
    raw_bits: usize,
    renormalized_bits: usize,
}

impl RangeEncoder {
    /// Creates a coder for a nonempty frame of at most 1275 bytes.
    pub fn new(frame_bytes: usize) -> Result<Self, OpusError> {
        if !(1..=MAX_FRAME_BYTES).contains(&frame_bytes) {
            return Err(OpusError::RangeEncoder("invalid frame byte budget"));
        }
        Ok(Self {
            capacity: frame_bytes,
            low: 0,
            width: 1 << 31,
            pending: None,
            deferred: 0,
            prefix: Vec::new(),
            raw: Vec::new(),
            raw_bits: 0,
            renormalized_bits: 0,
        })
    }

    /// Current normalized range; must match the decoder after the same symbols.
    #[must_use]
    pub const fn range(&self) -> u32 {
        self.width
    }

    /// Conservative number of bits consumed, including termination.
    #[must_use]
    pub fn tell(&self) -> usize {
        1 + self.renormalized_bits + self.raw_bits + self.width.leading_zeros() as usize
    }

    /// Conservative bit usage in eighth-bits, matching [`super::RangeDecoder::tell_frac`].
    #[must_use]
    pub fn tell_frac(&self) -> u32 {
        let nbits_total = (33 + self.renormalized_bits + self.raw_bits) as u32;
        let mut logarithm = super::range::ilog(self.width);
        let mut mantissa = self.width >> (logarithm - 16);
        for _ in 0..3 {
            mantissa = (mantissa * mantissa) >> 15;
            let next_bit = mantissa >> 16;
            logarithm = 2 * logarithm + next_bit;
            mantissa >>= next_bit;
        }
        nbits_total.saturating_mul(8).saturating_sub(logarithm)
    }

    /// Encodes a cumulative interval. Invalid intervals or exhausted budgets
    /// leave the encoder unchanged.
    pub fn encode_interval(&mut self, lo: u32, hi: u32, total: u32) -> Result<(), OpusError> {
        self.encode_with_raw(lo, hi, total, 0, 0)
    }

    /// Encodes a bit whose probability of one is 2^-logp.
    pub fn encode_bit_logp(&mut self, bit: bool, logp: u32) -> Result<(), OpusError> {
        if !(1..=16).contains(&logp) {
            return Err(OpusError::RangeEncoder("invalid binary probability"));
        }
        let total = 1 << logp;
        let boundary = total - 1;
        let (lo, hi) = if bit {
            (boundary, total)
        } else {
            (0, boundary)
        };
        self.encode_interval(lo, hi, total)
    }

    /// Encodes a uniformly distributed unsigned integer in `0..total`.
    pub fn encode_uint(&mut self, value: u32, total: u32) -> Result<(), OpusError> {
        if value >= total {
            return Err(OpusError::RangeEncoder("integer outside symbol range"));
        }
        let bits = 32 - (total - 1).leading_zeros();
        let raw_bits = bits.saturating_sub(8);
        let high = value >> raw_bits;
        self.encode_with_raw(
            high,
            high + 1,
            ((total - 1) >> raw_bits) + 1,
            value & ((1 << raw_bits) - 1),
            raw_bits,
        )
    }

    /// Encodes a symbol from an inverse CDF terminated by its first zero.
    pub fn encode_icdf(&mut self, symbol: usize, icdf: &[u8], ftb: u32) -> Result<(), OpusError> {
        if ftb > 8 {
            return Err(OpusError::RangeEncoder("invalid inverse CDF precision"));
        }
        let end = icdf
            .iter()
            .take(256)
            .position(|&v| v == 0)
            .ok_or(OpusError::RangeEncoder("unterminated inverse CDF"))?;
        let table = &icdf[..=end];
        let total = 1 << ftb;
        if symbol > end || u32::from(table[0]) > total || table.windows(2).any(|p| p[0] < p[1]) {
            return Err(OpusError::RangeEncoder("invalid inverse CDF or symbol"));
        }
        let lo = if symbol == 0 {
            0
        } else {
            total - u32::from(table[symbol - 1])
        };
        let hi = total - u32::from(table[symbol]);
        self.encode_interval(lo, hi, total)
    }

    /// Appends up to 32 raw bits, least-significant bit first, at the frame tail.
    pub fn encode_raw_bits(&mut self, value: u32, bits: u32) -> Result<(), OpusError> {
        if bits > 32 || (bits < 32 && value >= (1 << bits)) {
            return Err(OpusError::RangeEncoder("invalid raw bit value or width"));
        }
        if self.tell() + bits as usize > self.capacity * 8 {
            return Err(OpusError::RangeEncoder("frame byte budget exhausted"));
        }
        self.append_raw(value, bits);
        Ok(())
    }

    fn encode_with_raw(
        &mut self,
        lo: u32,
        hi: u32,
        total: u32,
        raw: u32,
        bits: u32,
    ) -> Result<(), OpusError> {
        if lo >= hi || hi > total || total > 65_536 {
            return Err(OpusError::RangeEncoder("invalid cumulative interval"));
        }
        // Invert decoder intervals, including the remainder in the lowest interval.
        let scale = self.width / total;
        let lower = if lo == 0 {
            0
        } else {
            self.width - scale * (total - lo)
        };
        let upper = self.width - scale * (total - hi);
        let mut width = upper - lower;
        let mut extra = 0;
        while width <= 1 << 23 {
            width <<= 8;
            extra += 8;
        }
        let used = 1
            + self.renormalized_bits
            + extra
            + self.raw_bits
            + bits as usize
            + width.leading_zeros() as usize;
        if used > self.capacity * 8 {
            return Err(OpusError::RangeEncoder("frame byte budget exhausted"));
        }
        self.low += lower;
        self.width = upper - lower;
        while self.width <= 1 << 23 {
            self.emit_digit(self.low >> 23);
            self.low = (self.low << 8) & 0x7fff_ffff;
            self.width <<= 8;
        }
        self.renormalized_bits += extra;
        self.append_raw(raw, bits);
        Ok(())
    }

    fn append_raw(&mut self, value: u32, bits: u32) {
        for bit in 0..bits {
            let offset = self.raw_bits % 8;
            if offset == 0 {
                self.raw.push(0);
            }
            let last = self.raw.len() - 1;
            self.raw[last] |= (((value >> bit) & 1) as u8) << offset;
            self.raw_bits += 1;
        }
    }

    fn emit_digit(&mut self, digit: u32) {
        if digit == 255 {
            self.deferred += 1;
            return;
        }
        let carry = (digit >> 8) as u8;
        if let Some(previous) = self.pending {
            self.prefix.push(previous + carry);
        }
        self.prefix.extend(std::iter::repeat_n(
            if carry == 0 { 255 } else { 0 },
            self.deferred,
        ));
        self.deferred = 0;
        self.pending = Some(digit as u8);
    }

    /// Finalizes the frame at its configured byte length, zero-padding unused
    /// space between the entropy prefix and raw tail.
    pub fn finish(mut self) -> Result<Vec<u8>, OpusError> {
        // Find the widest aligned binary interval wholly within the final range.
        // Its unconstrained low bits can share the byte with raw tail bits.
        let low = u64::from(self.low);
        let upper = low + u64::from(self.width);
        let mut free = 31 - self.width.leading_zeros();
        let mut end;
        loop {
            let block = 1u64 << free;
            end = low.div_ceil(block) * block;
            if end + block <= upper {
                break;
            }
            free -= 1;
        }
        let prefix_bits = (31 - free) as usize;
        let mut remaining = prefix_bits;
        while remaining != 0 {
            self.emit_digit((end >> 23) as u32);
            end = (end << 8) & 0x7fff_ffff;
            remaining = remaining.saturating_sub(8);
        }
        self.emit_digit(0);
        let used = self.renormalized_bits + prefix_bits + self.raw_bits;
        if used > self.capacity * 8
            || self.prefix.len() > self.capacity
            || self.raw.len() > self.capacity
        {
            return Err(OpusError::RangeEncoder("finalized frame exceeds budget"));
        }
        self.prefix.resize(self.capacity, 0);
        for (offset, byte) in self.raw.into_iter().enumerate() {
            self.prefix[self.capacity - 1 - offset] |= byte;
        }
        Ok(self.prefix)
    }
}
