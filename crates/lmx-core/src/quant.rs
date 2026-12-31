//! GGML quantization block codecs, IEEE FP16/BF16 converters, and CPU reference kernels.

use crate::iq_tables::{IQ2S_GRID, IQ2XS_GRID, IQ3S_GRID, IQ3XXS_GRID, KVALUES_IQ4NL};

#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum QuantType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q8_0 = 8,
    Q2_K = 10,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_NL = 20,
    IQ4_XS = 23,
    BF16 = 30,
    Q2_0 = 42,
}

impl QuantType {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Q4_0),
            8 => Some(Self::Q8_0),
            10 => Some(Self::Q2_K),
            12 => Some(Self::Q4_K),
            13 => Some(Self::Q5_K),
            14 => Some(Self::Q6_K),
            16 => Some(Self::IQ2_XXS),
            17 => Some(Self::IQ2_XS),
            18 => Some(Self::IQ3_XXS),
            21 => Some(Self::IQ3_S),
            22 => Some(Self::IQ2_S),
            20 => Some(Self::IQ4_NL),
            23 => Some(Self::IQ4_XS),
            30 => Some(Self::BF16),
            42 => Some(Self::Q2_0),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q8_0 => "Q8_0",
            Self::Q2_K => "Q2_K",
            Self::Q4_K => "Q4_K",
            Self::Q5_K => "Q5_K",
            Self::Q6_K => "Q6_K",
            Self::IQ2_XXS => "IQ2_XXS",
            Self::IQ2_XS => "IQ2_XS",
            Self::IQ3_XXS => "IQ3_XXS",
            Self::IQ3_S => "IQ3_S",
            Self::IQ2_S => "IQ2_S",
            Self::IQ4_XS => "IQ4_XS",
            Self::IQ4_NL => "IQ4_NL",
            Self::Q2_0 => "Q2_0",
            Self::BF16 => "BF16",
        }
    }

    #[inline]
    pub const fn block_elems(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0 | Self::Q8_0 | Self::IQ4_NL => 32,
            Self::Q2_0 => 64,
            Self::Q2_K
            | Self::Q4_K
            | Self::Q5_K
            | Self::Q6_K
            | Self::IQ2_XXS
            | Self::IQ2_XS
            | Self::IQ3_XXS
            | Self::IQ3_S
            | Self::IQ2_S
            | Self::IQ4_XS => 256,
        }
    }

    #[inline]
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 | Self::IQ4_NL | Self::Q2_0 => 18,
            Self::Q8_0 => 34,
            Self::Q2_K => 84,
            Self::Q4_K => 144,
            Self::Q5_K => 176,
            Self::Q6_K => 210,
            Self::IQ2_XXS => 66,
            Self::IQ2_XS => 74,
            Self::IQ3_XXS => 98,
            Self::IQ3_S => 110,
            Self::IQ2_S => 82,
            Self::IQ4_XS => 136,
        }
    }

    #[inline]
    pub fn row_bytes(self, cols: usize) -> usize {
        let be = self.block_elems();
        assert!(cols % be == 0, "cols {cols} not divisible by block size {be} for {}", self.name());
        (cols / be) * self.block_bytes()
    }

    pub fn tensor_bytes(self, dims: &[usize]) -> u64 {
        if dims.is_empty() {
            return 0;
        }
        let cols = dims[0];
        let rows: u64 = dims[1..].iter().copied().fold(1u64, |a, b| a.saturating_mul(b as u64));
        (self.row_bytes(cols) as u64).saturating_mul(rows)
    }

    pub fn bytes_for_unknown(ty: u32, dims: &[usize]) -> Option<u64> {
        if let Some(qt) = Self::from_u32(ty) {
            return Some(qt.tensor_bytes(dims));
        }
        // Fallback byte-size accounting for GGUF inspection of unsupported quant types.
        let (be, bb): (usize, usize) = match ty {
            3 => (32, 20),   // Q4_1
            6 => (32, 22),   // Q5_0
            7 => (32, 24),   // Q5_1
            9 => (32, 36),   // Q8_1
            11 => (256, 110), // Q3_K
            15 => (256, 292), // Q8_K
            17 => (256, 74),  // IQ2_XS
            18 => (256, 98),  // IQ3_XXS
            19 => (256, 50),  // IQ1_S
            21 => (256, 110), // IQ3_S
            22 => (256, 82),  // IQ2_S
            23 => (256, 136), // IQ4_XS
            24 => (1, 1),     // I8
            25 => (1, 2),     // I16
            26 => (1, 4),     // I32
            27 => (1, 8),     // I64
            28 => (1, 8),     // F64
            29 => (256, 56),  // IQ1_M
            _ => return None,
        };
        if dims.is_empty() || dims[0] % be != 0 {
            return None;
        }
        let rows: u64 = dims[1..].iter().copied().fold(1u64, |a, b| a.saturating_mul(b as u64));
        Some(((dims[0] / be) * bb) as u64 * rows)
    }
}

/// Convert IEEE-754 binary16 bits to f32.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = (bits >> 10) & 0x1F;
    let mant = bits & 0x03FF;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal binary16
        let mut m = mant as u32;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | ((mant as u32) << 13));
    }
    let f_exp = ((exp as i32 - 15 + 127) as u32) << 23;
    f32::from_bits(sign | f_exp | ((mant as u32) << 13))
}

/// Convert f32 to IEEE-754 binary16 bits (round-to-nearest-even).
#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        if mant != 0 {
            return sign | 0x7E00;
        }
        return sign | 0x7C00;
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - new_exp);
        let round = ((mant | 0x0080_0000) >> (13 - new_exp)) & 1;
        return sign | ((m + round) as u16);
    }
    let half_mant = (mant >> 13) as u16;
    let rem = mant & 0x1FFF;
    let round = if rem > 0x1000 || (rem == 0x1000 && (half_mant & 1) != 0) { 1 } else { 0 };
    sign | (((new_exp as u16) << 10) + half_mant + round)
}

/// Convert bfloat16 bits to f32.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Even-parity 8-bit sign masks for the E8 lattice IQ2 codebook.
pub const KSIGNS_IQ2XS: [u8; 128] = {
    let mut t = [0u8; 128];
    let mut i = 0u8;
    while i < 128 {
        let p = (i.count_ones() & 1) as u8;
        t[i as usize] = i | (p << 7);
        i += 1;
    }
    t
};

/// 256-entry 8-dimensional E8 lattice magnitude codebook (8 u8 coordinates packed in u64 LE) for IQ2_XXS.
pub const IQ2XXS_GRID: [u64; 256] = [
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x08080808082b0808,
    0x08080808082b082b, 0x08080808082b2b08, 0x08080808082b2b2b, 0x0808080819080819,
    0x0808080819081908, 0x0808080819190808, 0x0808080819192b08, 0x08080808192b0819,
    0x08080808192b1908, 0x080808082b080808, 0x080808082b08082b, 0x080808082b082b2b,
    0x080808082b2b082b, 0x0808081908080819, 0x0808081908081908, 0x0808081908190808,
    0x0808081908191919, 0x0808081919080808, 0x080808192b081908, 0x080808192b192b08,
    0x0808082b08080808, 0x0808082b0808082b, 0x0808082b082b082b, 0x0808082b2b08082b,
    0x0808190808080819, 0x0808190808081908, 0x0808190808190808, 0x08081908082b0819,
    0x08081908082b1908, 0x0808190819080808, 0x080819081908082b, 0x0808190819082b08,
    0x08081908192b0808, 0x080819082b080819, 0x080819082b081908, 0x080819082b190808,
    0x080819082b2b1908, 0x0808191908080808, 0x080819190808082b, 0x0808191908082b08,
    0x08081919082b0808, 0x080819191908192b, 0x08081919192b2b19, 0x080819192b080808,
    0x080819192b190819, 0x0808192b08082b19, 0x0808192b08190808, 0x0808192b19080808,
    0x0808192b2b081908, 0x0808192b2b2b1908, 0x08082b0808080808, 0x08082b0808081919,
    0x08082b0808082b08, 0x08082b0808191908, 0x08082b08082b2b08, 0x08082b0819080819,
    0x08082b0819081908, 0x08082b0819190808, 0x08082b081919082b, 0x08082b082b082b08,
    0x08082b1908081908, 0x08082b1919080808, 0x08082b2b0808082b, 0x08082b2b08191908,
    0x0819080808080819, 0x0819080808081908, 0x0819080808190808, 0x08190808082b0819,
    0x0819080819080808, 0x08190808192b0808, 0x081908082b081908, 0x081908082b190808,
    0x081908082b191919, 0x0819081908080808, 0x0819081908082b08, 0x08190819082b0808,
    0x0819081919190808, 0x0819081919192b2b, 0x081908192b080808, 0x0819082b082b1908,
    0x0819082b19081919, 0x0819190808080808, 0x0819190808082b08, 0x08191908082b0808,
    0x08191908082b1919, 0x0819190819082b19, 0x081919082b080808, 0x0819191908192b08,
    0x08191919192b082b, 0x0819192b08080808, 0x0819192b0819192b, 0x08192b0808080819,
    0x08192b0808081908, 0x08192b0808190808, 0x08192b0819080808, 0x08192b082b080819,
    0x08192b1908080808, 0x08192b1908081919, 0x08192b192b2b0808, 0x08192b2b19190819,
    0x082b080808080808, 0x082b08080808082b, 0x082b080808082b2b, 0x082b080819081908,
    0x082b0808192b0819, 0x082b08082b080808, 0x082b08082b08082b, 0x082b0819082b2b19,
    0x082b081919082b08, 0x082b082b08080808, 0x082b082b0808082b, 0x082b190808080819,
    0x082b190808081908, 0x082b190808190808, 0x082b190819080808, 0x082b19081919192b,
    0x082b191908080808, 0x082b191919080819, 0x082b1919192b1908, 0x082b192b2b190808,
    0x082b2b0808082b08, 0x082b2b08082b0808, 0x082b2b082b191908, 0x082b2b2b19081908,
    0x1908080808080819, 0x1908080808081908, 0x1908080808190808, 0x1908080808192b08,
    0x19080808082b0819, 0x19080808082b1908, 0x1908080819080808, 0x1908080819082b08,
    0x190808081919192b, 0x19080808192b0808, 0x190808082b080819, 0x190808082b081908,
    0x190808082b190808, 0x1908081908080808, 0x19080819082b0808, 0x19080819192b0819,
    0x190808192b080808, 0x190808192b081919, 0x1908082b08080819, 0x1908082b08190808,
    0x1908082b19082b08, 0x1908082b1919192b, 0x1908082b192b2b08, 0x1908190808080808,
    0x1908190808082b08, 0x19081908082b0808, 0x190819082b080808, 0x190819082b192b19,
    0x190819190819082b, 0x19081919082b1908, 0x1908192b08080808, 0x19082b0808080819,
    0x19082b0808081908, 0x19082b0808190808, 0x19082b0819080808, 0x19082b0819081919,
    0x19082b1908080808, 0x19082b1919192b08, 0x19082b19192b0819, 0x19082b192b08082b,
    0x19082b2b19081919, 0x19082b2b2b190808, 0x1919080808080808, 0x1919080808082b08,
    0x1919080808190819, 0x1919080808192b19, 0x19190808082b0808, 0x191908082b080808,
    0x191908082b082b08, 0x1919081908081908, 0x191908191908082b, 0x191908192b2b1908,
    0x1919082b2b190819, 0x191919082b190808, 0x191919082b19082b, 0x1919191908082b2b,
    0x1919192b08080819, 0x1919192b19191908, 0x19192b0808080808, 0x19192b0808190819,
    0x19192b0808192b19, 0x19192b08192b1908, 0x19192b1919080808, 0x19192b2b08082b08,
    0x192b080808081908, 0x192b080808190808, 0x192b080819080808, 0x192b0808192b2b08,
    0x192b081908080808, 0x192b081919191919, 0x192b082b08192b08, 0x192b082b192b0808,
    0x192b190808080808, 0x192b190808081919, 0x192b191908190808, 0x192b19190819082b,
    0x192b19192b081908, 0x192b2b081908082b, 0x2b08080808080808, 0x2b0808080808082b,
    0x2b08080808082b2b, 0x2b08080819080819, 0x2b0808082b08082b, 0x2b08081908081908,
    0x2b08081908192b08, 0x2b08081919080808, 0x2b08082b08190819, 0x2b08190808080819,
    0x2b08190808081908, 0x2b08190808190808, 0x2b08190808191919, 0x2b08190819080808,
    0x2b081908192b0808, 0x2b08191908080808, 0x2b0819191908192b, 0x2b0819192b191908,
    0x2b08192b08082b19, 0x2b08192b19080808, 0x2b08192b192b0808, 0x2b082b080808082b,
    0x2b082b1908081908, 0x2b082b2b08190819, 0x2b19080808081908, 0x2b19080808190808,
    0x2b190808082b1908, 0x2b19080819080808, 0x2b1908082b2b0819, 0x2b1908190819192b,
    0x2b1908192b080808, 0x2b19082b19081919, 0x2b19190808080808, 0x2b191908082b082b,
    0x2b19190819081908, 0x2b19191919190819, 0x2b192b082b080819, 0x2b192b19082b0808,
    0x2b2b08080808082b, 0x2b2b080819190808, 0x2b2b08082b081919, 0x2b2b081908082b19,
    0x2b2b082b08080808, 0x2b2b190808192b08, 0x2b2b2b0819190808, 0x2b2b2b1908081908,
];

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

#[inline]
fn read_u16_le(src: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([src[off], src[off + 1]])
}

#[inline]
fn read_u32_le(src: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]])
}

/// Dequantize a single encoded row into `out` (`out.len()` elements).
pub fn dequantize_row(ty: QuantType, src: &[u8], out: &mut [f32]) {
    let n = out.len();
    assert_eq!(src.len(), ty.row_bytes(n));
    match ty {
        QuantType::F32 => {
            for (i, dst) in out.iter_mut().enumerate() {
                let o = i * 4;
                *dst = f32::from_le_bytes([src[o], src[o + 1], src[o + 2], src[o + 3]]);
            }
        }
        QuantType::F16 => {
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = f16_to_f32(read_u16_le(src, i * 2));
            }
        }
        QuantType::BF16 => {
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = bf16_to_f32(read_u16_le(src, i * 2));
            }
        }
        QuantType::Q4_0 => {
            for (b, dst) in out.chunks_exact_mut(32).enumerate() {
                let blk = &src[b * 18..(b + 1) * 18];
                let d = f16_to_f32(read_u16_le(blk, 0));
                let qs = &blk[2..18];
                for j in 0..16 {
                    let byte = qs[j];
                    dst[j] = ((byte & 0x0F) as i32 - 8) as f32 * d;
                    dst[j + 16] = ((byte >> 4) as i32 - 8) as f32 * d;
                }
            }
        }
        QuantType::Q8_0 => {
            for (b, dst) in out.chunks_exact_mut(32).enumerate() {
                let blk = &src[b * 34..(b + 1) * 34];
                let d = f16_to_f32(read_u16_le(blk, 0));
                for j in 0..32 {
                    dst[j] = (blk[2 + j] as i8) as f32 * d;
                }
            }
        }
        QuantType::Q2_K => {
            for (b, dst) in out.chunks_exact_mut(256).enumerate() {
                let blk = &src[b * 84..(b + 1) * 84];
                let scales = &blk[0..16];
                let qs = &blk[16..80];
                let d = f16_to_f32(read_u16_le(blk, 80));
                let dmin = f16_to_f32(read_u16_le(blk, 82));
                let mut y = 0usize;
                let mut is = 0usize;
                for half in 0..2 {
                    let q = &qs[half * 32..(half + 1) * 32];
                    for shift in [0u8, 2, 4, 6] {
                        let sc0 = scales[is];
                        is += 1;
                        let dl0 = d * ((sc0 & 0x0F) as f32);
                        let ml0 = dmin * ((sc0 >> 4) as f32);
                        for l in 0..16 {
                            dst[y + l] = dl0 * (((q[l] >> shift) & 3) as f32) - ml0;
                        }
                        let sc1 = scales[is];
                        is += 1;
                        let dl1 = d * ((sc1 & 0x0F) as f32);
                        let ml1 = dmin * ((sc1 >> 4) as f32);
                        for l in 0..16 {
                            dst[y + 16 + l] = dl1 * (((q[16 + l] >> shift) & 3) as f32) - ml1;
                        }
                        y += 32;
                    }
                }
            }
        }
        QuantType::Q4_K => {
            for (b, dst) in out.chunks_exact_mut(256).enumerate() {
                let blk = &src[b * 144..(b + 1) * 144];
                let d = f16_to_f32(read_u16_le(blk, 0));
                let dmin = f16_to_f32(read_u16_le(blk, 2));
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                let mut y = 0usize;
                let mut is = 0usize;
                for chunk in 0..4 {
                    let q = &qs[chunk * 32..(chunk + 1) * 32];
                    let (sc0, m0) = get_scale_min_k4(is, scales);
                    let (sc1, m1) = get_scale_min_k4(is + 1, scales);
                    let d1 = d * (sc0 as f32);
                    let dm1 = dmin * (m0 as f32);
                    let d2 = d * (sc1 as f32);
                    let dm2 = dmin * (m1 as f32);
                    for l in 0..32 {
                        dst[y + l] = d1 * ((q[l] & 0x0F) as f32) - dm1;
                        dst[y + 32 + l] = d2 * ((q[l] >> 4) as f32) - dm2;
                    }
                    y += 64;
                    is += 2;
                }
            }
        }
        QuantType::Q5_K => {
            for (b, dst) in out.chunks_exact_mut(256).enumerate() {
                let blk = &src[b * 176..(b + 1) * 176];
                let d = f16_to_f32(read_u16_le(blk, 0));
                let dmin = f16_to_f32(read_u16_le(blk, 2));
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let mut y = 0usize;
                let mut is = 0usize;
                let mut u1 = 1u8;
                let mut u2 = 2u8;
                for chunk in 0..4 {
                    let q = &qs[chunk * 32..(chunk + 1) * 32];
                    let (sc0, m0) = get_scale_min_k4(is, scales);
                    let (sc1, m1) = get_scale_min_k4(is + 1, scales);
                    let d1 = d * (sc0 as f32);
                    let dm1 = dmin * (m0 as f32);
                    let d2 = d * (sc1 as f32);
                    let dm2 = dmin * (m1 as f32);
                    for l in 0..32 {
                        let v0 = (q[l] & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                        let v1 = (q[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                        dst[y + l] = d1 * (v0 as f32) - dm1;
                        dst[y + 32 + l] = d2 * (v1 as f32) - dm2;
                    }
                    y += 64;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        QuantType::Q6_K => {
            for (b, dst) in out.chunks_exact_mut(256).enumerate() {
                let blk = &src[b * 210..(b + 1) * 210];
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let sc = &blk[192..208];
                let d = f16_to_f32(read_u16_le(blk, 208));
                for half in 0..2 {
                    let qlh = &ql[half * 64..(half + 1) * 64];
                    let qhh = &qh[half * 32..(half + 1) * 32];
                    let sch = &sc[half * 8..(half + 1) * 8];
                    let y = half * 128;
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((qlh[l] & 0x0F) | (((qhh[l] >> 0) & 3) << 4)) as i32 - 32;
                        let q2 = ((qlh[l + 32] & 0x0F) | (((qhh[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((qlh[l] >> 4) | (((qhh[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((qlh[l + 32] >> 4) | (((qhh[l] >> 6) & 3) << 4)) as i32 - 32;
                        dst[y + l] = d * ((sch[is] as i8) as f32) * (q1 as f32);
                        dst[y + l + 32] = d * ((sch[is + 2] as i8) as f32) * (q2 as f32);
                        dst[y + l + 64] = d * ((sch[is + 4] as i8) as f32) * (q3 as f32);
                        dst[y + l + 96] = d * ((sch[is + 6] as i8) as f32) * (q4 as f32);
                    }
                }
            }
        }
        QuantType::IQ2_XXS => {
            for (b, dst) in out.chunks_exact_mut(256).enumerate() {
                let blk = &src[b * 66..(b + 1) * 66];
                let d = f16_to_f32(read_u16_le(blk, 0));
                for ib in 0..8 {
                    let o = 2 + ib * 8;
                    let idx_word = &blk[o..o + 4];
                    let aux1 = read_u32_le(blk, o + 4);
                    let db = d * (0.5 + ((aux1 >> 28) as f32)) * 0.25;
                    for l in 0..4 {
                        let grid = IQ2XXS_GRID[idx_word[l] as usize].to_le_bytes();
                        let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                        let base = ib * 32 + l * 8;
                        for j in 0..8 {
                            let s = if (signs & (1 << j)) != 0 { -1.0 } else { 1.0 };
                            dst[base + j] = db * (grid[j] as f32) * s;
                        }
                    }
                }
            }
        }
        QuantType::IQ2_XS => {
            for (b, dst) in out.chunks_exact_mut(256).enumerate() {
                let blk = &src[b * 74..(b + 1) * 74];
                let d = f16_to_f32(read_u16_le(blk, 0));
                let scales = &blk[66..74];
                for ib in 0..8 {
                    let sc = scales[ib];
                    let db = [
                        d * (0.5 + ((sc & 0x0F) as f32)) * 0.25,
                        d * (0.5 + ((sc >> 4) as f32)) * 0.25,
                    ];
                    for l in 0..4 {
                        let q = read_u16_le(blk, 2 + (ib * 4 + l) * 2);
                        let grid = IQ2XS_GRID[(q & 511) as usize].to_le_bytes();
                        let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
                        let dl = db[l / 2];
                        let base = ib * 32 + l * 8;
                        for j in 0..8 {
                            let s = if (signs & (1 << j)) != 0 { -1.0 } else { 1.0 };
                            dst[base + j] = dl * (grid[j] as f32) * s;
                        }
                    }
                }
            }
        }
        QuantType::IQ2_S => {
            for (b, dst) in out.chunks_exact_mut(256).enumerate() {
                let blk = &src[b * 82..(b + 1) * 82];
                let d = f16_to_f32(read_u16_le(blk, 0));
                let qs = &blk[2..34];
                let signs_all = &blk[34..66];
                let qh = &blk[66..74];
                let scales = &blk[74..82];
                for ib in 0..8 {
                    let sc = scales[ib];
                    let db = [
                        d * (0.5 + ((sc & 0x0F) as f32)) * 0.25,
                        d * (0.5 + ((sc >> 4) as f32)) * 0.25,
                    ];
                    let h = qh[ib] as usize;
                    for l in 0..4 {
                        let idx = (qs[ib * 4 + l] as usize) | ((h << (8 - 2 * l)) & 0x300);
                        let grid = IQ2S_GRID[idx].to_le_bytes();
                        let signs = signs_all[ib * 4 + l];
                        let dl = db[l / 2];
                        let base = ib * 32 + l * 8;
                        for j in 0..8 {
                            let s = if (signs & (1 << j)) != 0 { -1.0 } else { 1.0 };
                            dst[base + j] = dl * (grid[j] as f32) * s;
                        }
                    }
                }
            }
        }
        QuantType::IQ3_XXS => {
            for (b, dst) in out.chunks_exact_mut(256).enumerate() {
                let blk = &src[b * 98..(b + 1) * 98];
                let d = f16_to_f32(read_u16_le(blk, 0));
                let qs = &blk[2..66];
                for ib in 0..8 {
                    let aux32 = read_u32_le(blk, 66 + ib * 4);
                    let db = d * (0.5 + ((aux32 >> 28) as f32)) * 0.5;
                    for l in 0..4 {
                        let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                        let g1 = IQ3XXS_GRID[qs[ib * 8 + 2 * l] as usize].to_le_bytes();
                        let g2 = IQ3XXS_GRID[qs[ib * 8 + 2 * l + 1] as usize].to_le_bytes();
                        let base = ib * 32 + l * 8;
                        for j in 0..4 {
                            let s1 = if (signs & (1 << j)) != 0 { -1.0 } else { 1.0 };
                            let s2 = if (signs & (1 << (j + 4))) != 0 { -1.0 } else { 1.0 };
                            dst[base + j] = db * (g1[j] as f32) * s1;
                            dst[base + j + 4] = db * (g2[j] as f32) * s2;
                        }
                    }
                }
            }
        }
        QuantType::IQ3_S => {
            for (b, dst) in out.chunks_exact_mut(256).enumerate() {
                let blk = &src[b * 110..(b + 1) * 110];
                let d = f16_to_f32(read_u16_le(blk, 0));
                let qs = &blk[2..66];
                let qh = &blk[66..74];
                let signs_all = &blk[74..106];
                let scales = &blk[106..110];
                for ib in 0..8 {
                    let sb = scales[ib / 2];
                    let sc_nib = if ib % 2 == 0 { sb & 0x0F } else { sb >> 4 };
                    let db = d * ((1 + 2 * (sc_nib as i32)) as f32);
                    let h = qh[ib] as usize;
                    for l in 0..4 {
                        let i1 = (qs[ib * 8 + 2 * l] as usize) | ((h << (8 - 2 * l)) & 256);
                        let i2 = (qs[ib * 8 + 2 * l + 1] as usize) | ((h << (7 - 2 * l)) & 256);
                        let g1 = IQ3S_GRID[i1].to_le_bytes();
                        let g2 = IQ3S_GRID[i2].to_le_bytes();
                        let signs = signs_all[ib * 4 + l];
                        let base = ib * 32 + l * 8;
                        for j in 0..4 {
                            let s1 = if (signs & (1 << j)) != 0 { -1.0 } else { 1.0 };
                            let s2 = if (signs & (1 << (j + 4))) != 0 { -1.0 } else { 1.0 };
                            dst[base + j] = db * (g1[j] as f32) * s1;
                            dst[base + j + 4] = db * (g2[j] as f32) * s2;
                        }
                    }
                }
            }
        }
        QuantType::IQ4_NL => {
            for (b, dst) in out.chunks_exact_mut(32).enumerate() {
                let blk = &src[b * 18..(b + 1) * 18];
                let d = f16_to_f32(read_u16_le(blk, 0));
                for (j, &q) in blk[2..].iter().enumerate() {
                    dst[j] = d * KVALUES_IQ4NL[(q & 0x0F) as usize] as f32;
                    dst[j + 16] = d * KVALUES_IQ4NL[(q >> 4) as usize] as f32;
                }
            }
        }
        QuantType::Q2_0 => {
            for (b, dst) in out.chunks_exact_mut(64).enumerate() {
                let blk = &src[b * 18..(b + 1) * 18];
                let d = f16_to_f32(read_u16_le(blk, 0));
                for (j, v) in dst.iter_mut().enumerate() {
                    *v = d * (((blk[2 + j / 4] >> (2 * (j % 4))) & 3) as i32 - 1) as f32;
                }
            }
        }
        QuantType::IQ4_XS => {
            for (b, dst) in out.chunks_exact_mut(256).enumerate() {
                let blk = &src[b * 136..(b + 1) * 136];
                let d = f16_to_f32(read_u16_le(blk, 0));
                let scales_h = read_u16_le(blk, 2);
                let scales_l = &blk[4..8];
                let qs = &blk[8..136];
                for ib in 0..8 {
                    let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32)
                        | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
                    let dl = d * ((ls - 32) as f32);
                    let base = ib * 32;
                    let qsub = &qs[ib * 16..(ib + 1) * 16];
                    for j in 0..16 {
                        dst[base + j] = dl * (KVALUES_IQ4NL[(qsub[j] & 0x0F) as usize] as f32);
                        dst[base + j + 16] = dl * (KVALUES_IQ4NL[(qsub[j] >> 4) as usize] as f32);
                    }
                }
            }
        }
    }
}

/// CPU reference dot product of a quantized row with an FP32 vector.
pub fn dot_quant_f32(ty: QuantType, src: &[u8], x: &[f32]) -> f32 {
    let mut tmp = vec![0.0f32; x.len()];
    dequantize_row(ty, src, &mut tmp);
    let mut acc = 0.0f32;
    for i in 0..x.len() {
        acc += tmp[i] * x[i];
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_roundtrip() {
        for v in [0.0f32, -0.0, 1.0, -1.5, 0.00390625, 42.25, 65504.0] {
            let h = f32_to_f16(v);
            let r = f16_to_f32(h);
            assert!((v - r).abs() <= 1e-2, "v={v} r={r}");
        }
    }

    #[test]
    fn ksigns_matches_ggml_head() {
        assert_eq!(&KSIGNS_IQ2XS[..16], &[0, 129, 130, 3, 132, 5, 6, 135, 136, 9, 10, 139, 12, 141, 142, 15]);
        assert_eq!(KSIGNS_IQ2XS[127], 255);
    }

    #[test]
    fn quant_row_sizes() {
        assert_eq!(QuantType::Q4_0.row_bytes(256), 144);
        assert_eq!(QuantType::Q8_0.row_bytes(256), 272);
        assert_eq!(QuantType::Q2_K.row_bytes(256), 84);
        assert_eq!(QuantType::Q4_K.row_bytes(256), 144);
        assert_eq!(QuantType::Q5_K.row_bytes(256), 176);
        assert_eq!(QuantType::Q6_K.row_bytes(256), 210);
        assert_eq!(QuantType::IQ2_XXS.row_bytes(256), 66);
        assert_eq!(QuantType::IQ2_XS.row_bytes(256), 74);
        assert_eq!(QuantType::IQ2_S.row_bytes(256), 82);
        assert_eq!(QuantType::IQ3_XXS.row_bytes(256), 98);
        assert_eq!(QuantType::IQ3_S.row_bytes(256), 110);
        assert_eq!(QuantType::IQ4_XS.row_bytes(256), 136);
    }

    #[test]
    fn dequant_new_iq_formats_finite() {
        for qt in [
            QuantType::IQ2_XS,
            QuantType::IQ2_S,
            QuantType::IQ3_XXS,
            QuantType::IQ3_S,
            QuantType::IQ4_XS,
        ] {
            let mut blk = vec![0x13u8; qt.block_bytes()];
            let d = f32_to_f16(0.125).to_le_bytes();
            blk[0] = d[0];
            blk[1] = d[1];
            let mut out = vec![0.0f32; 256];
            dequantize_row(qt, &blk, &mut out);
            assert!(out.iter().all(|v| v.is_finite()), "{} produced non-finite", qt.name());
            assert!(out.iter().any(|&v| v != 0.0), "{} produced all zeros", qt.name());
        }
    }

    #[test]
    fn dequant_iq2_xxs_known() {
        let mut blk = vec![0u8; 66];
        let d = f32_to_f16(1.0).to_le_bytes();
        blk[0] = d[0];
        blk[1] = d[1];
        // aux1 = 0 -> db = 1.0 * 0.5 * 0.25 = 0.125, signs = 0 (+1), grid[0] = all 0x08 (8)
        let mut out = vec![0.0f32; 256];
        dequantize_row(QuantType::IQ2_XXS, &blk, &mut out);
        assert!((out[0] - 1.0).abs() < 1e-6);
            assert!((out[255] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn kv_quant_sizing_and_fallback() {
        assert_eq!(KvQuant::parse("f16").unwrap(), KvQuant::F16);
        assert_eq!(KvQuant::parse("q8").unwrap(), KvQuant::Q8_0);
        assert_eq!(KvQuant::parse("q4_0").unwrap(), KvQuant::Q4_0);
        assert!(KvQuant::parse("bogus").is_err());

        // Muse Glimmer 1L: n_kv=2, head_dim=128, max_ctx=8192
        let f16_b = KvQuant::F16.cache_bytes(8192, 2, 128);
        let q8_b = KvQuant::Q8_0.cache_bytes(8192, 2, 128);
        let q4_b = KvQuant::Q4_0.cache_bytes(8192, 2, 128);
        assert_eq!(f16_b, 8192 * 2 * 128 * 2);
        assert_eq!(q8_b, 8192 * 2 * 4 * 34);
        assert_eq!(q4_b, 8192 * 2 * 4 * 18);
        assert!(q4_b < q8_b && q8_b < f16_b);
        assert_eq!(KvQuant::Q4_0.effective_for(96), KvQuant::Q4_0);
        assert_eq!(KvQuant::Q4_0.effective_for(48), KvQuant::F16);
    }
}

/// KV cache precision/quantization mode supported across all LLM Maxxer model runners.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvQuant {
    #[default]
    F16,
    Q8_0,
    Q4_0,
}

impl KvQuant {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f16" | "fp16" | "half" => Ok(Self::F16),
            "q8" | "q8_0" | "int8" | "i8" => Ok(Self::Q8_0),
            "q4" | "q4_0" | "int4" | "i4" => Ok(Self::Q4_0),
            other => Err(format!("unknown kv quant '{other}' (expected f16, q8_0, or q4_0)")),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
        }
    }

    /// Quantized KV blocks require `head_dim % 32 == 0`; falls back safely to `F16` otherwise.
    pub fn effective_for(self, head_dim: usize) -> Self {
        if head_dim > 0 && head_dim % 32 == 0 {
            self
        } else {
            Self::F16
        }
    }

    pub fn bytes_per_token(self, n_kv: usize, head_dim: usize) -> usize {
        let eff = self.effective_for(head_dim);
        match eff {
            Self::F16 => n_kv * head_dim * 2,
            Self::Q8_0 => n_kv * (head_dim / 32) * 34,
            Self::Q4_0 => n_kv * (head_dim / 32) * 18,
        }
    }

    /// Bytes required for ONE cache buffer (K *or* V) for a single layer.
    pub fn cache_bytes(self, max_ctx: usize, n_kv: usize, head_dim: usize) -> usize {
        max_ctx.saturating_mul(self.bytes_per_token(n_kv, head_dim))
    }

    /// Total bytes for both K and V caches across `n_layers`.
    pub fn total_kv_bytes(self, n_layers: usize, max_ctx: usize, n_kv: usize, head_dim: usize) -> u64 {
        (n_layers as u64)
            .saturating_mul(2)
            .saturating_mul(self.cache_bytes(max_ctx, n_kv, head_dim) as u64)
    }

    /// Relative VRAM factor vs f16 (for UI badges).
    pub fn compression_ratio(self) -> f32 {
        match self {
            Self::F16 => 1.0,
            Self::Q8_0 => 64.0 / 34.0, // ~1.88x
            Self::Q4_0 => 64.0 / 18.0, // ~3.56x
        }
    }
}
