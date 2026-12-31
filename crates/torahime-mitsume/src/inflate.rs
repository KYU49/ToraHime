//! Pure Rust, zero-dependency RFC 1951 raw DEFLATE decompressor (`inflate_raw`).
//! Supports block types 0 (stored), 1 (fixed Huffman), and 2 (dynamic Huffman).

const MAX_BITS: usize = 15;
const CODE_LEN_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];
const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
    131, 163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
    13, 13,
];

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bitbuf: u64,
    bitcnt: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            bitbuf: 0,
            bitcnt: 0,
        }
    }

    #[inline]
    fn ensure(&mut self, n: u32) -> Result<(), &'static str> {
        while self.bitcnt < n {
            if self.pos >= self.data.len() {
                return Err("deflate: unexpected EOF");
            }
            self.bitbuf |= (self.data[self.pos] as u64) << self.bitcnt;
            self.pos += 1;
            self.bitcnt += 8;
        }
        Ok(())
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, &'static str> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure(n)?;
        let val = (self.bitbuf & ((1u64 << n) - 1)) as u32;
        self.bitbuf >>= n;
        self.bitcnt -= n;
        Ok(val)
    }

    #[inline]
    fn read_bit(&mut self) -> Result<i32, &'static str> {
        self.ensure(1)?;
        let b = (self.bitbuf & 1) as i32;
        self.bitbuf >>= 1;
        self.bitcnt -= 1;
        Ok(b)
    }

    #[inline]
    fn align_byte(&mut self) {
        let drop = self.bitcnt & 7;
        if drop > 0 {
            self.bitbuf >>= drop;
            self.bitcnt -= drop;
        }
    }

    fn read_bytes_aligned(&mut self, out: &mut Vec<u8>, len: usize) -> Result<(), &'static str> {
        // Consume any buffered whole bytes first.
        let mut remaining = len;
        while remaining > 0 && self.bitcnt >= 8 {
            out.push((self.bitbuf & 0xFF) as u8);
            self.bitbuf >>= 8;
            self.bitcnt -= 8;
            remaining -= 1;
        }
        if self.pos + remaining > self.data.len() {
            return Err("deflate: truncated stored block");
        }
        out.extend_from_slice(&self.data[self.pos..self.pos + remaining]);
        self.pos += remaining;
        Ok(())
    }

    fn read_u16_aligned(&mut self) -> Result<u16, &'static str> {
        let lo = self.read_bits(8)? as u16;
        let hi = self.read_bits(8)? as u16;
        Ok(lo | (hi << 8))
    }
}

/// Canonical Huffman table matching `puff.c`'s `(counts, symbols)` representation.
struct Huffman {
    counts: [u16; MAX_BITS + 1],
    symbols: Vec<u16>,
}

impl Huffman {
    fn build(lengths: &[u8]) -> Result<Self, &'static str> {
        let mut counts = [0u16; MAX_BITS + 1];
        for &l in lengths {
            if (l as usize) > MAX_BITS {
                return Err("deflate: code length > 15");
            }
            counts[l as usize] += 1;
        }
        if counts[0] as usize == lengths.len() {
            // Empty / all-zero table (e.g., unused distance alphabet in literal-only block).
            return Ok(Self {
                counts,
                symbols: Vec::new(),
            });
        }

        // Check over-subscribed table (complete or incomplete is allowed).
        let mut left: i32 = 1;
        for len in 1..=MAX_BITS {
            left <<= 1;
            left -= counts[len] as i32;
            if left < 0 {
                return Err("deflate: over-subscribed Huffman tree");
            }
        }

        let mut offsets = [0usize; MAX_BITS + 1];
        for len in 1..MAX_BITS {
            offsets[len + 1] = offsets[len] + counts[len] as usize;
        }
        let total: usize = offsets[MAX_BITS] + counts[MAX_BITS] as usize;
        let mut symbols = vec![0u16; total];
        for (sym, &l) in lengths.iter().enumerate() {
            if l != 0 {
                let idx = offsets[l as usize];
                symbols[idx] = sym as u16;
                offsets[l as usize] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    #[inline]
    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, &'static str> {
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: usize = 0;
        for len in 1..=MAX_BITS {
            code |= br.read_bit()?;
            let count = self.counts[len] as i32;
            if code - count < first {
                return Ok(self.symbols[index + (code - first) as usize]);
            }
            index += count as usize;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        Err("deflate: invalid Huffman code")
    }
}

fn fixed_tables() -> Result<(Huffman, Huffman), &'static str> {
    let mut ll = [0u8; 288];
    for l in &mut ll[0..=143] {
        *l = 8;
    }
    for l in &mut ll[144..=255] {
        *l = 9;
    }
    for l in &mut ll[256..=279] {
        *l = 7;
    }
    for l in &mut ll[280..=287] {
        *l = 8;
    }
    let dl = [5u8; 32];
    Ok((Huffman::build(&ll)?, Huffman::build(&dl)?))
}

fn dynamic_tables(br: &mut BitReader<'_>) -> Result<(Huffman, Huffman), &'static str> {
    let hlit = br.read_bits(5)? as usize + 257;
    let hdist = br.read_bits(5)? as usize + 1;
    let hclen = br.read_bits(4)? as usize + 4;
    if hlit > 286 || hdist > 30 {
        return Err("deflate: invalid dynamic header counts");
    }

    let mut cl_lengths = [0u8; 19];
    for i in 0..hclen {
        cl_lengths[CODE_LEN_ORDER[i]] = br.read_bits(3)? as u8;
    }
    let cl_huff = Huffman::build(&cl_lengths)?;

    // Decode litlen + dist lengths together so repeat codes 16/17/18 may cross the boundary.
    let total = hlit + hdist;
    let mut lengths = Vec::with_capacity(total);
    while lengths.len() < total {
        let sym = cl_huff.decode(br)?;
        match sym {
            0..=15 => lengths.push(sym as u8),
            16 => {
                if lengths.is_empty() {
                    return Err("deflate: repeat code 16 with no previous length");
                }
                let prev = *lengths.last().unwrap();
                let rep = br.read_bits(2)? as usize + 3;
                if lengths.len() + rep > total {
                    return Err("deflate: code length overflow (16)");
                }
                for _ in 0..rep {
                    lengths.push(prev);
                }
            }
            17 => {
                let rep = br.read_bits(3)? as usize + 3;
                if lengths.len() + rep > total {
                    return Err("deflate: code length overflow (17)");
                }
                for _ in 0..rep {
                    lengths.push(0);
                }
            }
            18 => {
                let rep = br.read_bits(7)? as usize + 11;
                if lengths.len() + rep > total {
                    return Err("deflate: code length overflow (18)");
                }
                for _ in 0..rep {
                    lengths.push(0);
                }
            }
            _ => return Err("deflate: invalid code-length symbol"),
        }
    }

    let ll = Huffman::build(&lengths[..hlit])?;
    let dl = Huffman::build(&lengths[hlit..])?;
    Ok((ll, dl))
}

fn decode_codes(
    br: &mut BitReader<'_>,
    ll: &Huffman,
    dl: &Huffman,
    out: &mut Vec<u8>,
) -> Result<(), &'static str> {
    loop {
        let sym = ll.decode(br)?;
        if sym < 256 {
            out.push(sym as u8);
        } else if sym == 256 {
            break;
        } else {
            let lidx = (sym - 257) as usize;
            if lidx >= LEN_BASE.len() {
                return Err("deflate: invalid length symbol");
            }
            let length = LEN_BASE[lidx] as usize + br.read_bits(LEN_EXTRA[lidx] as u32)? as usize;

            if dl.symbols.is_empty() {
                return Err("deflate: distance symbol used with empty distance table");
            }
            let dsym = dl.decode(br)? as usize;
            if dsym >= DIST_BASE.len() {
                return Err("deflate: invalid distance symbol");
            }
            let dist = DIST_BASE[dsym] as usize + br.read_bits(DIST_EXTRA[dsym] as u32)? as usize;
            if dist == 0 || dist > out.len() {
                return Err("deflate: distance out of range");
            }
            // Byte-by-byte copy handles overlapping matches (e.g., dist == 1 RLE).
            out.reserve(length);
            for _ in 0..length {
                let b = out[out.len() - dist];
                out.push(b);
            }
        }
    }
    Ok(())
}

/// Decompresses an RFC 1951 raw DEFLATE stream (no zlib/gzip header or trailer).
pub fn inflate_raw(input: &[u8]) -> Result<Vec<u8>, &'static str> {
    let mut br = BitReader::new(input);
    let mut out = Vec::with_capacity(input.len().saturating_mul(3).max(256));

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                br.align_byte();
                let len = br.read_u16_aligned()?;
                let nlen = br.read_u16_aligned()?;
                if len ^ 0xFFFF != nlen {
                    return Err("deflate: invalid stored block length complement");
                }
                br.read_bytes_aligned(&mut out, len as usize)?;
            }
            1 => {
                let (ll, dl) = fixed_tables()?;
                decode_codes(&mut br, &ll, &dl, &mut out)?;
            }
            2 => {
                let (ll, dl) = dynamic_tables(&mut br)?;
                decode_codes(&mut br, &ll, &dl, &mut out)?;
            }
            _ => return Err("deflate: reserved block type 3"),
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stored_block_roundtrip() {
        let msg = b"hello torahime!";
        let len = msg.len() as u16;
        let nlen = !len;
        let mut raw = vec![0x01u8]; // bfinal=1, btype=0
        raw.extend_from_slice(&len.to_le_bytes());
        raw.extend_from_slice(&nlen.to_le_bytes());
        raw.extend_from_slice(msg);
        assert_eq!(inflate_raw(&raw).unwrap(), msg);
    }

    #[test]
    fn test_fixed_huffman_and_overlapping_rle() {
        let fixed_rle: &[u8] = &[75, 76, 36, 14, 36, 37, 67, 80, 20, 58, 0, 0];
        let mut expected = vec![b'a'; 40];
        expected.extend_from_slice(b"bcabcabc");
        expected.extend(std::iter::repeat(b'Z').take(17));
        assert_eq!(inflate_raw(fixed_rle).unwrap(), expected);

        let dyn_japanese: &[u8] = &[
            125, 148, 49, 78, 4, 49, 16, 4, 243, 123, 203, 5, 238, 153, 177, 189, 38, 131, 151,
            193, 145, 220, 23, 144, 200, 120, 2, 17, 17, 143, 89, 33, 241, 12, 144, 192, 173, 177,
            250, 180, 153, 37, 119, 82, 85, 210, 236, 151, 235, 254, 244, 89, 74, 185, 251, 122,
            124, 249, 126, 123, 189, 47, 231, 191, 199, 67, 57, 239, 151, 247, 253, 242, 177, 63,
            95, 241, 251, 127, 218, 255, 151, 152, 75, 204, 37, 242, 18, 206, 165, 205, 165, 205,
            165, 229, 165, 53, 46, 125, 46, 125, 46, 61, 47, 125, 112, 25, 115, 25, 115, 25, 121,
            89, 141, 203, 58, 151, 245, 38, 81, 171, 92, 182, 185, 108, 55, 137, 250, 198, 101,
            23, 75, 11, 209, 0, 151, 155, 88, 202, 68, 40, 193, 229, 16, 75, 153, 8, 232, 115,
            137, 34, 150, 50, 17, 156, 141, 0, 177, 148, 137, 16, 108, 4, 19, 75, 153, 8, 149,
            141, 224, 98, 105, 33, 106, 108, 132, 16, 75, 11, 209, 198, 70, 168, 98, 105, 33, 26,
            108, 132, 38, 150, 50, 145, 21, 54, 66, 23, 75, 153, 200, 140, 141, 176, 137, 165, 76,
            100, 206, 70, 24, 98, 41, 19, 89, 176, 145, 21, 177, 148, 137, 172, 177, 145, 65, 44,
            45, 68, 157, 141, 204, 196, 210, 66, 180, 177, 145, 185, 88, 90, 136, 6, 27, 89, 136,
            165, 76, 228, 96, 35, 171, 98, 41, 19, 185, 177, 145, 53, 177, 148, 137, 220, 217,
            200, 186, 88, 202, 68, 94, 217, 200, 54, 177, 148, 137, 188, 177, 145, 13, 177, 180,
            16, 117, 54, 242, 34, 150, 22, 162, 193, 70, 14, 177, 148, 137, 162, 176, 145, 155,
            88, 202, 68, 1, 54, 114, 23, 75, 153, 40, 140, 141, 60, 196, 82, 38, 138, 96, 35,
            175, 135, 215, 59, 42, 27, 121, 59, 188, 222, 209, 216, 200, 251, 225, 245, 142, 141,
            141, 124, 59, 188, 222, 49, 216, 200, 199, 225, 245, 174, 165, 159, 126, 0,
        ];
        let mut expected_jp = String::new();
        for i in 0..40 {
            expected_jp.push_str(&format!(
                "よみ{:03}:候補A{},候補B{},コスト{}\n",
                i,
                i % 7,
                i % 5,
                1000 + i * 13
            ));
        }
        assert_eq!(inflate_raw(dyn_japanese).unwrap(), expected_jp.as_bytes());
    }

    #[test]
    fn test_corrupt_and_truncated_errors() {
        assert!(inflate_raw(&[]).is_err());
        // Reserved block type 3 (bfinal=1, btype=3 => bits 111 = 0x07)
        assert!(inflate_raw(&[0x07]).is_err());
        // Bad stored block nlen complement
        assert!(inflate_raw(&[0x01, 0x02, 0x00, 0x00, 0x00, b'a', b'b']).is_err());
        // Truncated stored block
        assert!(inflate_raw(&[0x01, 0x05, 0x00, 0xFA, 0xFF, b'a']).is_err());
    }
}
