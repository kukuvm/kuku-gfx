#![cfg_attr(not(feature = "std"), no_std)]
#![cfg_attr(not(feature = "simd"), forbid(unsafe_code))]

extern crate alloc;

pub mod decoder;
pub mod diff;
pub mod encoder;
#[cfg(feature = "simd")]
mod simd;
#[cfg(feature = "wasm")]
pub mod wasm;

use core::fmt;

pub use decoder::TileDecoder;
pub use diff::{
    Rect2dMoveMatch, SampleMode, ScrollMoveMatch, ScrollScratch, detect_2d_rect_move,
    detect_vertical_scroll, detect_vertical_scroll_in_band, has_tile_changed,
};
pub use encoder::TileEncoder;

pub const DEFAULT_TILE_DIM: usize = 64;
pub const MAX_TILE_DIM: usize = 128;
pub const MAX_TILE_PIXELS: usize = MAX_TILE_DIM * MAX_TILE_DIM;

pub(crate) const VERSION_V1: u8 = 0b00 << 6;
pub(crate) const FLAG_HAS_ALPHA: u8 = 1 << 2;
pub(crate) const FLAG_COMPRESSED: u8 = 1 << 1;
pub(crate) const FLAG_IS_64X64: u8 = 1 << 0;

/// Cross-platform pixel memory layout absorbing GDI / X11 alpha=0 traps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    /// `[R, G, B, A]` (WebGL2 / Canvas / Android ImageReader)
    Rgba8,
    /// `[B, G, R, A]` (Windows DXGI / macOS ScreenCaptureKit)
    Bgra8,
    /// `[R, G, B, X]` (ignores 4th byte, forced opaque `Alpha = 255`)
    Rgbx8,
    /// `[B, G, R, X]` (Windows GDI BitBlt / Linux X11 XShm)
    Bgrx8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TileMode {
    Solid = 0,
    BiLevel = 1,
    Palette4 = 2,
    Palette16 = 3,
    Palette256 = 4,
    QoiLz4 = 5,
    Raw = 6,
}

impl TileMode {
    #[inline]
    pub(crate) fn from_u8(val: u8) -> Result<Self, DecodeError> {
        match val {
            0 => Ok(Self::Solid),
            1 => Ok(Self::BiLevel),
            2 => Ok(Self::Palette4),
            3 => Ok(Self::Palette16),
            4 => Ok(Self::Palette256),
            5 => Ok(Self::QoiLz4),
            6 => Ok(Self::Raw),
            other => Err(DecodeError::InvalidMode(other)),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TileView<'a> {
    pub data: &'a [u8],
    pub width: usize,
    pub height: usize,
    pub stride: usize,
    pub format: PixelFormat,
}

#[derive(Debug)]
pub struct TileMut<'a> {
    pub data: &'a mut [u8],
    pub stride: usize,
    pub format: PixelFormat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodedTileInfo {
    pub width: usize,
    pub height: usize,
    pub mode: TileMode,
    pub has_alpha: bool,
    pub compressed: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EncodeError {
    InvalidDimensions { width: usize, height: usize },
    SourceBufferTooSmall,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodeError {
    UnexpectedEof,
    UnsupportedVersion(u8),
    InvalidMode(u8),
    InvalidDimensions { width: usize, height: usize },
    InvalidPaletteCount,
    InvalidPaletteIndex,
    PayloadTooLarge,
    Lz4DecompressFailed,
    CorruptQoiStream,
    TargetBufferTooSmall,
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

#[cfg(feature = "std")]
impl std::error::Error for DecodeError {}

#[inline(always)]
pub(crate) const fn pack_rgba(r: u8, g: u8, b: u8, a: u8) -> u32 {
    u32::from_le_bytes([r, g, b, a])
}

#[inline(always)]
pub(crate) const fn unpack_rgba(px: u32) -> [u8; 4] {
    px.to_le_bytes()
}

/// Packs canonical `(r, g, b, a)` channels directly into the target memory `PixelFormat` (`u32` LE).
#[inline(always)]
pub(crate) const fn pack_target_px(r: u8, g: u8, b: u8, a: u8, format: PixelFormat) -> u32 {
    match format {
        PixelFormat::Rgba8 => u32::from_le_bytes([r, g, b, a]),
        PixelFormat::Rgbx8 => u32::from_le_bytes([r, g, b, 0xFF]),
        PixelFormat::Bgra8 => u32::from_le_bytes([b, g, r, a]),
        PixelFormat::Bgrx8 => u32::from_le_bytes([b, g, r, 0xFF]),
    }
}

#[inline(always)]
pub(crate) const fn qoi_hash(r: u8, g: u8, b: u8, a: u8) -> usize {
    ((r as usize)
        .wrapping_mul(3)
        .wrapping_add((g as usize).wrapping_mul(5))
        .wrapping_add((b as usize).wrapping_mul(7))
        .wrapping_add((a as usize).wrapping_mul(11)))
        & 63
}

/// Returns the upper bound compressed byte count for an LZ4 raw block of `input_len` bytes.
#[inline]
pub fn lz4_max_compressed_size(input_len: usize) -> usize {
    lz4_flex::block::get_maximum_output_size(input_len)
}

/// Compresses `input` as a safe pure-Rust LZ4 raw block into `output`, returning written bytes.
#[inline]
pub fn lz4_compress_block_into(input: &[u8], output: &mut [u8]) -> Option<usize> {
    lz4_flex::block::compress_into(input, output).ok()
}

/// Decompresses a safe pure-Rust LZ4 raw block from `input` into `output`, returning written bytes.
#[inline]
pub fn lz4_decompress_block_into(input: &[u8], output: &mut [u8]) -> Result<usize, DecodeError> {
    lz4_flex::block::decompress_into(input, output).map_err(|_| DecodeError::Lz4DecompressFailed)
}

/// Compresses `src` using safe pure-Rust LZ4 with a prepended 4-byte little-endian uncompressed size.
#[inline]
pub fn compress_lz4_prepend_size(src: &[u8]) -> alloc::vec::Vec<u8> {
    lz4_flex::block::compress_prepend_size(src)
}

/// Decompresses a size-prepended LZ4 block, rejecting payloads claiming more than `max_uncompressed` bytes.
pub fn decompress_lz4_size_prepended(
    src: &[u8],
    max_uncompressed: usize,
) -> Result<alloc::vec::Vec<u8>, DecodeError> {
    if src.len() < 4 {
        return Err(DecodeError::UnexpectedEof);
    }
    let claimed = u32::from_le_bytes([src[0], src[1], src[2], src[3]]) as usize;
    if claimed > max_uncompressed {
        return Err(DecodeError::PayloadTooLarge);
    }
    if claimed == 0 {
        return Ok(alloc::vec::Vec::new());
    }
    let mut out = alloc::vec![0u8; claimed];
    let written = lz4_flex::block::decompress_into(&src[4..], &mut out)
        .map_err(|_| DecodeError::Lz4DecompressFailed)?;
    if written != claimed {
        return Err(DecodeError::Lz4DecompressFailed);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    fn xorshift64(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    #[test]
    fn test_solid_opaque_64x64() {
        let mut src = vec![0u8; 64 * 64 * 4];
        for px in src.as_chunks_mut::<4>().0 {
            px.copy_from_slice(&[30, 30, 30, 255]);
        }
        let view = TileView {
            data: &src,
            width: 64,
            height: 64,
            stride: 64 * 4,
            format: PixelFormat::Bgra8,
        };
        let mut enc = TileEncoder::new();
        let mut out = Vec::new();
        enc.encode(&view, &mut out).unwrap();
        assert_eq!(out.len(), 4);

        let mut dst = vec![0u8; 64 * 64 * 4];
        let mut dec = TileDecoder::new();
        let info = dec
            .decode(
                &out,
                &mut TileMut {
                    data: &mut dst,
                    stride: 64 * 4,
                    format: PixelFormat::Rgba8,
                },
            )
            .unwrap();
        assert_eq!(info.mode, TileMode::Solid);
        assert!(!info.has_alpha);
        assert!(dst.as_chunks::<4>().0.iter().all(|c| *c == [30, 30, 30, 255]));
    }

    #[test]
    fn test_win7_gdi_bgrx_zero_alpha() {
        let mut src = vec![0u8; 64 * 64 * 4];
        for (i, px) in src.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            if i % 3 == 0 {
                px.copy_from_slice(&[10, 20, 30, 0]);
            } else {
                px.copy_from_slice(&[200, 210, 220, 0]);
            }
        }
        let view = TileView {
            data: &src,
            width: 64,
            height: 64,
            stride: 64 * 4,
            format: PixelFormat::Bgrx8,
        };
        let mut enc = TileEncoder::new();
        let mut out = Vec::new();
        enc.encode(&view, &mut out).unwrap();

        let mut dst = vec![0u8; 64 * 64 * 4];
        let mut dec = TileDecoder::new();
        let info = dec
            .decode(
                &out,
                &mut TileMut {
                    data: &mut dst,
                    stride: 64 * 4,
                    format: PixelFormat::Rgba8,
                },
            )
            .unwrap();
        assert_eq!(info.mode, TileMode::BiLevel);
        assert!(!info.has_alpha);
        for (i, c) in dst.as_chunks::<4>().0.iter().enumerate() {
            if i % 3 == 0 {
                assert_eq!(*c, [30, 20, 10, 255]);
            } else {
                assert_eq!(*c, [220, 210, 200, 255]);
            }
        }
    }

    #[test]
    fn test_edge_tile_64x56_1080p() {
        let full_stride = 1920 * 4;
        let mut canvas = vec![0u8; full_stride * 56];
        for y in 0..56 {
            for x in 0..64 {
                let off = y * full_stride + x * 4;
                canvas[off] = (x as u8).wrapping_mul(3);
                canvas[off + 1] = (y as u8).wrapping_mul(4);
                canvas[off + 2] = 0xAA;
                canvas[off + 3] = 0xFF;
            }
        }
        let view = TileView {
            data: &canvas,
            width: 64,
            height: 56,
            stride: full_stride,
            format: PixelFormat::Rgba8,
        };
        let mut enc = TileEncoder::new();
        let mut out = Vec::new();
        enc.encode(&view, &mut out).unwrap();
        assert_eq!(out[0] & FLAG_IS_64X64, 0);

        let mut dst = vec![0u8; full_stride * 56];
        let mut dec = TileDecoder::new();
        let info = dec
            .decode(
                &out,
                &mut TileMut {
                    data: &mut dst,
                    stride: full_stride,
                    format: PixelFormat::Rgba8,
                },
            )
            .unwrap();
        assert_eq!((info.width, info.height), (64, 56));
        for y in 0..56 {
            let off = y * full_stride;
            assert_eq!(&dst[off..off + 64 * 4], &canvas[off..off + 64 * 4]);
        }
    }

    #[test]
    fn test_palette_tiers_4_16_256() {
        for (colors, expect_mode) in [
            (4usize, TileMode::Palette4),
            (15, TileMode::Palette16),
            (120, TileMode::Palette256),
        ] {
            let mut src = vec![0u8; 64 * 64 * 4];
            for (i, px) in src.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let c = (i % colors) as u8;
                px.copy_from_slice(&[c, c.wrapping_mul(2), c.wrapping_mul(3), 255]);
            }
            let view = TileView {
                data: &src,
                width: 64,
                height: 64,
                stride: 64 * 4,
                format: PixelFormat::Rgba8,
            };
            let mut enc = TileEncoder::new();
            let mut out = Vec::new();
            enc.encode(&view, &mut out).unwrap();
            let mut dst = vec![0u8; 64 * 64 * 4];
            let mut dec = TileDecoder::new();
            let info = dec
                .decode(
                    &out,
                    &mut TileMut {
                        data: &mut dst,
                        stride: 64 * 4,
                        format: PixelFormat::Rgba8,
                    },
                )
                .unwrap();
            assert_eq!(info.mode, expect_mode);
            assert_eq!(dst, src);
        }
    }

    #[test]
    fn test_qoi_initial_black_run() {
        let mut src = vec![0u8; 64 * 64 * 4];
        for (i, px) in src.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            if i < 5 {
                px.copy_from_slice(&[0, 0, 0, 255]);
            } else {
                let v = (i % 600) as u16;
                px.copy_from_slice(&[
                    (v & 0xFF) as u8,
                    ((v >> 1) & 0xFF) as u8,
                    ((v * 3) & 0xFF) as u8,
                    255,
                ]);
            }
        }
        let view = TileView {
            data: &src,
            width: 64,
            height: 64,
            stride: 64 * 4,
            format: PixelFormat::Rgba8,
        };
        let mut enc = TileEncoder::new();
        let mut out = Vec::new();
        enc.encode(&view, &mut out).unwrap();
        let mut dst = vec![0u8; 64 * 64 * 4];
        let mut dec = TileDecoder::new();
        let info = dec
            .decode(
                &out,
                &mut TileMut {
                    data: &mut dst,
                    stride: 64 * 4,
                    format: PixelFormat::Rgba8,
                },
            )
            .unwrap();
        assert_eq!(info.mode, TileMode::QoiLz4);
        assert_eq!(dst, src);
    }

    #[test]
    fn test_qoi_opaque_rejects_uninit_index() {
        let header = ((TileMode::QoiLz4 as u8) << 3) | FLAG_IS_64X64;
        let payload = [header, 0x00];
        let mut dst = vec![0u8; 64 * 64 * 4];
        let mut dec = TileDecoder::new();
        let err = dec
            .decode(
                &payload,
                &mut TileMut {
                    data: &mut dst,
                    stride: 64 * 4,
                    format: PixelFormat::Rgba8,
                },
            )
            .unwrap_err();
        assert_eq!(err, DecodeError::CorruptQoiStream);
    }

    #[test]
    fn test_high_entropy_raw_fallback() {
        let mut src = vec![0u8; 64 * 64 * 4];
        let mut state: u64 = 0x1234_5678_9ABC_DEF0;
        for b in &mut src {
            *b = (xorshift64(&mut state) & 0xFF) as u8;
        }
        let view = TileView {
            data: &src,
            width: 64,
            height: 64,
            stride: 64 * 4,
            format: PixelFormat::Rgba8,
        };
        let mut enc = TileEncoder::new();
        let mut out = Vec::new();
        enc.encode(&view, &mut out).unwrap();
        assert_eq!(out.len(), 1 + 64 * 64 * 4);
        let mut dst = vec![0u8; 64 * 64 * 4];
        let mut dec = TileDecoder::new();
        let info = dec
            .decode(
                &out,
                &mut TileMut {
                    data: &mut dst,
                    stride: 64 * 4,
                    format: PixelFormat::Rgba8,
                },
            )
            .unwrap();
        assert_eq!(info.mode, TileMode::Raw);
        assert_eq!(dst, src);
    }

    #[test]
    fn test_diff_rotating_quarter_boundaries() {
        let a = vec![0u8; 64 * 64 * 4];
        let mut b_top = a.clone();
        b_top[0] = 1;
        let mut b_bot = a.clone();
        b_bot[63 * 64 * 4] = 1;
        let va = TileView {
            data: &a,
            width: 64,
            height: 64,
            stride: 64 * 4,
            format: PixelFormat::Rgba8,
        };
        let vt = TileView {
            data: &b_top,
            width: 64,
            height: 64,
            stride: 64 * 4,
            format: PixelFormat::Rgba8,
        };
        let vb = TileView {
            data: &b_bot,
            width: 64,
            height: 64,
            stride: 64 * 4,
            format: PixelFormat::Rgba8,
        };
        for phase in 0..4 {
            assert!(has_tile_changed(
                &va,
                &vt,
                SampleMode::RotatingQuarter { phase }
            ));
            assert!(has_tile_changed(
                &va,
                &vb,
                SampleMode::RotatingQuarter { phase }
            ));
        }
        let mut b_mid = a.clone();
        b_mid[10 * 64 * 4] = 1;
        let vm = TileView {
            data: &b_mid,
            width: 64,
            height: 64,
            stride: 64 * 4,
            format: PixelFormat::Rgba8,
        };
        assert!((0..4).any(|phase| has_tile_changed(
            &va,
            &vm,
            SampleMode::RotatingQuarter { phase }
        )));
        assert!(has_tile_changed(&va, &vm, SampleMode::Exact));
    }

    #[test]
    fn test_lz4_compression_activates_on_patterned_tiles() {
        let mut enc = TileEncoder::new();
        let mut dec = TileDecoder::new();
        let mut out = Vec::new();
        let mut dst = vec![0u8; 64 * 64 * 4];

        // 1. 24-color IDE code-like tile (Palette256 + LZ4)
        let mut ide = vec![0u8; 64 * 64 * 4];
        for y in 0..64 {
            for x in 0..64 {
                let off = (y * 64 + x) * 4;
                let color_idx = if y % 8 == 2 && x < 48 {
                    ((x / 2) % 24) as u8
                } else {
                    0
                };
                ide[off] = 30 + color_idx * 5;
                ide[off + 1] = 30 + color_idx * 7;
                ide[off + 2] = 34 + color_idx * 3;
                ide[off + 3] = 255;
            }
        }
        enc.encode(
            &TileView {
                data: &ide,
                width: 64,
                height: 64,
                stride: 64 * 4,
                format: PixelFormat::Rgba8,
            },
            &mut out,
        )
        .unwrap();
        let info_ide = dec
            .decode(
                &out,
                &mut TileMut {
                    data: &mut dst,
                    stride: 64 * 4,
                    format: PixelFormat::Rgba8,
                },
            )
            .unwrap();
        assert_eq!(info_ide.mode, TileMode::Palette256);
        assert!(info_ide.compressed);
        assert!(out.len() < 4096 / 2, "expected <50% ratio, got {}", out.len());
        assert_eq!(dst, ide);

        // 2. >256-color repeated gradient band tile (QoiLz4 + LZ4)
        out.clear();
        let mut grad = vec![0u8; 64 * 64 * 4];
        for y in 0..64 {
            let band = (y % 4) as u8;
            for x in 0..64 {
                let off = (y * 64 + x) * 4;
                grad[off] = (x * 4) as u8;
                grad[off + 1] = (band * 60).wrapping_add(x as u8);
                grad[off + 2] = (255 - x * 3) as u8;
                grad[off + 3] = 255;
            }
        }
        let mut extra_state: u64 = 1;
        // Inject unique low-variance pixels across first 2 rows to exceed 256 unique colors
        for x in 0..64 {
            for y in 0..2 {
                let off = (y * 64 + x) * 4;
                grad[off] = (x * 4) as u8;
                grad[off + 1] = (y * 120 + (x % 3) * 17) as u8;
                grad[off + 2] = (xorshift64(&mut extra_state) & 0xFF) as u8;
            }
        }
        enc.encode(
            &TileView {
                data: &grad,
                width: 64,
                height: 64,
                stride: 64 * 4,
                format: PixelFormat::Rgba8,
            },
            &mut out,
        )
        .unwrap();
        let info_grad = dec
            .decode(
                &out,
                &mut TileMut {
                    data: &mut dst,
                    stride: 64 * 4,
                    format: PixelFormat::Rgba8,
                },
            )
            .unwrap();
        assert_eq!(info_grad.mode, TileMode::QoiLz4);
        assert!(info_grad.compressed);
        assert!(
            out.len() < (64 * 64 * 3) / 2,
            "expected <50% ratio, got {}",
            out.len()
        );
        assert_eq!(dst, grad);
    }

    #[cfg(feature = "simd")]
    #[test]
    fn test_simd_matches_scalar_across_formats_and_odd_widths() {
        let formats = [
            PixelFormat::Rgba8,
            PixelFormat::Bgra8,
            PixelFormat::Rgbx8,
            PixelFormat::Bgrx8,
        ];
        let widths = [1usize, 2, 3, 4, 5, 17, 63, 64, 127, 128];
        let mut scalar_buf = vec![0u32; MAX_TILE_PIXELS];
        let mut simd_buf = vec![0u32; MAX_TILE_PIXELS];

        for &format in &formats {
            for &w in &widths {
                let h = 5usize;
                let stride = w * 4 + 8;
                let mut data = vec![0x5Au8; stride * h];
                // Case 1: solid opaque
                for y in 0..h {
                    for x in 0..w {
                        let off = y * stride + x * 4;
                        data[off] = 12;
                        data[off + 1] = 34;
                        data[off + 2] = 56;
                        data[off + 3] = if matches!(format, PixelFormat::Rgbx8 | PixelFormat::Bgrx8)
                        {
                            0x00
                        } else {
                            0xFF
                        };
                    }
                }
                let view = TileView {
                    data: &data,
                    width: w,
                    height: h,
                    stride,
                    format,
                };
                let count = w * h;
                let sr = encoder::normalize_and_probe_scalar(&view, &mut scalar_buf[..count]);
                let vr = crate::simd::normalize_and_probe(&view, &mut simd_buf[..count]);
                assert_eq!(sr, vr, "solid mismatch for {format:?} w={w}");
                assert_eq!(&scalar_buf[..count], &simd_buf[..count]);

                // Case 2: translucent tail pixel on last row
                let last_off = (h - 1) * stride + (w - 1) * 4;
                data[last_off] = 99;
                data[last_off + 3] = 0xFE;
                let view2 = TileView {
                    data: &data,
                    width: w,
                    height: h,
                    stride,
                    format,
                };
                let sr2 = encoder::normalize_and_probe_scalar(&view2, &mut scalar_buf[..count]);
                let vr2 = crate::simd::normalize_and_probe(&view2, &mut simd_buf[..count]);
                assert_eq!(sr2, vr2, "tail mismatch for {format:?} w={w}");
                assert_eq!(&scalar_buf[..count], &simd_buf[..count]);
            }
        }
    }

    #[test]
    fn test_untrusted_malformed_bitstreams_1m_zero_panic() {
        let mut enc = TileEncoder::new();
        let mut dec = TileDecoder::new();
        let mut seed_tiles: Vec<Vec<u8>> = Vec::new();

        // Seed valid packets across several modes for mutation fuzzing.
        let mut px = vec![0u8; 64 * 64 * 4];
        for p in px.as_chunks_mut::<4>().0 {
            p.copy_from_slice(&[10, 20, 30, 255]);
        }
        let mut buf = Vec::new();
        enc.encode(
            &TileView {
                data: &px,
                width: 64,
                height: 64,
                stride: 64 * 4,
                format: PixelFormat::Rgba8,
            },
            &mut buf,
        )
        .unwrap();
        seed_tiles.push(buf.clone());

        px[0] = 200;
        buf.clear();
        enc.encode(
            &TileView {
                data: &px,
                width: 64,
                height: 64,
                stride: 64 * 4,
                format: PixelFormat::Rgba8,
            },
            &mut buf,
        )
        .unwrap();
        seed_tiles.push(buf.clone());

        for (i, p) in px.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let v = (i % 600) as u8;
            p.copy_from_slice(&[v, v.wrapping_mul(3), v.wrapping_mul(7), 255]);
        }
        buf.clear();
        enc.encode(
            &TileView {
                data: &px,
                width: 64,
                height: 64,
                stride: 64 * 4,
                format: PixelFormat::Rgba8,
            },
            &mut buf,
        )
        .unwrap();
        seed_tiles.push(buf);

        let mut state: u64 = 0xCAFE_BABE_DEAD_BEEF;
        let mut payload = Vec::with_capacity(512);
        let mut dst = vec![0u8; MAX_TILE_PIXELS * 4];

        for iter in 0..1_000_000usize {
            payload.clear();
            if iter % 2 == 0 {
                let len = (xorshift64(&mut state) as usize) % 513;
                payload.resize(len, 0);
                for b in &mut payload {
                    *b = (xorshift64(&mut state) & 0xFF) as u8;
                }
            } else {
                let base = &seed_tiles[iter % seed_tiles.len()];
                payload.extend_from_slice(base);
                let mutations = 1 + ((xorshift64(&mut state) as usize) % 4);
                for _ in 0..mutations {
                    if !payload.is_empty() {
                        let idx = (xorshift64(&mut state) as usize) % payload.len();
                        payload[idx] ^= (xorshift64(&mut state) & 0xFF) as u8;
                    }
                }
                if (xorshift64(&mut state) & 7) == 0 && payload.len() > 1 {
                    let trunc = (xorshift64(&mut state) as usize) % payload.len();
                    payload.truncate(trunc);
                }
            }
            let mode_nibble = (iter & 7) as u8;
            if !payload.is_empty() && iter % 4 == 0 {
                payload[0] = (payload[0] & 0b1100_0111) | (mode_nibble << 3);
            }
            let dst_len = if iter % 10 == 0 {
                (xorshift64(&mut state) as usize) % 1024
            } else {
                dst.len()
            };
            let stride = if iter % 11 == 0 {
                (xorshift64(&mut state) as usize) % 600
            } else {
                128 * 4
            };
            let _ = dec.decode(
                &payload,
                &mut TileMut {
                    data: &mut dst[..dst_len],
                    stride,
                    format: PixelFormat::Rgba8,
                },
            );
        }
    }

    #[test]
    fn test_detect_vertical_scroll_up_down_and_solid_reject() {
        let w = 256usize;
        let h = 256usize;
        let stride = w * 4;
        let mut prev = vec![0u8; stride * h];
        for y in 0..h {
            for x in 0..w {
                let off = y * stride + x * 4;
                prev[off] = ((y * 11 + x * 3) & 0xFF) as u8;
                prev[off + 1] = ((y * 23 + x) & 0xFF) as u8;
                prev[off + 2] = ((y * 37) & 0xFF) as u8;
                prev[off + 3] = 255;
            }
        }
        let pv = TileView {
            data: &prev,
            width: w,
            height: h,
            stride,
            format: PixelFormat::Rgba8,
        };

        // Upward scroll (content moves up by 24px -> dy = -24)
        let mut up = vec![0u8; stride * h];
        up[..(h - 24) * stride].copy_from_slice(&prev[24 * stride..]);
        let uv = TileView {
            data: &up,
            width: w,
            height: h,
            stride,
            format: PixelFormat::Rgba8,
        };
        let m_up = detect_vertical_scroll(&pv, &uv, 64).expect("expected upward scroll match");
        assert_eq!(m_up.dy, -24);

        // Downward scroll (content moves down by 32px -> dy = +32)
        let mut down = vec![0u8; stride * h];
        down[32 * stride..].copy_from_slice(&prev[..(h - 32) * stride]);
        let dv = TileView {
            data: &down,
            width: w,
            height: h,
            stride,
            format: PixelFormat::Rgba8,
        };
        let m_dn = detect_vertical_scroll(&pv, &dv, 64).expect("expected downward scroll match");
        assert_eq!(m_dn.dy, 32);

        // Solid uniform frame must be rejected (returns None)
        let solid = vec![42u8; stride * h];
        let sv = TileView {
            data: &solid,
            width: w,
            height: h,
            stride,
            format: PixelFormat::Rgba8,
        };
        assert!(detect_vertical_scroll(&sv, &sv, 64).is_none());
    }

    #[test]
    fn test_all_modes_all_formats_and_odd_edge_dimensions() {
        let mut enc = TileEncoder::new();
        let mut dec = TileDecoder::new();
        let formats = [
            PixelFormat::Rgba8,
            PixelFormat::Rgbx8,
            PixelFormat::Bgra8,
            PixelFormat::Bgrx8,
        ];
        let dims = [(61usize, 53usize), (127usize, 63usize)];

        let expected_rgba = |fmt: PixelFormat, px: [u8; 4]| -> [u8; 4] {
            match fmt {
                PixelFormat::Rgba8 => px,
                PixelFormat::Rgbx8 => [px[0], px[1], px[2], 0xFF],
                PixelFormat::Bgra8 => [px[2], px[1], px[0], px[3]],
                PixelFormat::Bgrx8 => [px[2], px[1], px[0], 0xFF],
            }
        };

        for &(w, h) in &dims {
            let stride = w * 4 + 16;
            let n = w * h;
            let cases: &[(usize, TileMode)] = &[
                (1, TileMode::Solid),
                (2, TileMode::BiLevel),
                (3, TileMode::Palette4),
                (4, TileMode::Palette4),
                (7, TileMode::Palette16),
                (16, TileMode::Palette16),
                (120, TileMode::Palette256),
                (256, TileMode::Palette256),
                (600, TileMode::QoiLz4),
            ];

            for &fmt in &formats {
                for &(colors, expect_mode) in cases {
                    let mut src = vec![0xA5u8; stride * h];
                    let mut exp = vec![0x5Au8; stride * h];
                    for y in 0..h {
                        for x in 0..w {
                            let i = y * w + x;
                            let k = (i % colors) as u32;
                            let r = ((k * 73 + 17) & 0xFF) as u8;
                            let g = ((k * 151 + 41 + (k >> 8) * 37) & 0xFF) as u8;
                            let b = ((k * 211 + 89 + (k >> 8) * 61) & 0xFF) as u8;
                            let a = if matches!(fmt, PixelFormat::Rgbx8 | PixelFormat::Bgrx8) {
                                0x00
                            } else {
                                0xFF
                            };
                            let px = [r, g, b, a];
                            let off = y * stride + x * 4;
                            src[off..off + 4].copy_from_slice(&px);
                            exp[off..off + 4].copy_from_slice(&expected_rgba(fmt, px));
                        }
                    }
                    let mut encoded = Vec::new();
                    enc.encode(
                        &TileView {
                            data: &src,
                            width: w,
                            height: h,
                            stride,
                            format: fmt,
                        },
                        &mut encoded,
                    )
                    .unwrap();

                    let mut dst = vec![0x5Au8; stride * h];
                    let info = dec
                        .decode(
                            &encoded,
                            &mut TileMut {
                                data: &mut dst,
                                stride,
                                format: PixelFormat::Rgba8,
                            },
                        )
                        .unwrap();
                    assert_eq!(info.mode, expect_mode, "colors={colors} {w}x{h} {fmt:?}");
                    assert_eq!(dst, exp, "roundtrip mismatch colors={colors} {w}x{h} {fmt:?}");

                    // Re-blit back into `fmt` (forcing opaque alpha for x8 formats)
                    let mut round_fmt = vec![0x11u8; stride * h];
                    dec.decode(
                        &encoded,
                        &mut TileMut {
                            data: &mut round_fmt,
                            stride,
                            format: fmt,
                        },
                    )
                    .unwrap();
                    for y in 0..h {
                        for x in 0..w {
                            let off = y * stride + x * 4;
                            let [er, eg, eb, ea] =
                                expected_rgba(fmt, [src[off], src[off + 1], src[off + 2], src[off + 3]]);
                            let back = match fmt {
                                PixelFormat::Rgba8 | PixelFormat::Rgbx8 => [er, eg, eb, ea],
                                PixelFormat::Bgra8 | PixelFormat::Bgrx8 => [eb, eg, er, ea],
                            };
                            assert_eq!(
                                &round_fmt[off..off + 4],
                                &back,
                                "target blit mismatch colors={colors} {w}x{h} {fmt:?}"
                            );
                        }
                    }
                    let _ = n;
                }

                // High-entropy Raw tile across all formats
                let mut src = vec![0u8; stride * h];
                let mut state: u64 = 0xCAFE_BABE_1234_5678 ^ (w as u64);
                for y in 0..h {
                    for x in 0..w {
                        let off = y * stride + x * 4;
                        let r = (xorshift64(&mut state) & 0xFF) as u8;
                        let g = (xorshift64(&mut state) & 0xFF) as u8;
                        let b = (xorshift64(&mut state) & 0xFF) as u8;
                        let a = if matches!(fmt, PixelFormat::Rgbx8 | PixelFormat::Bgrx8) {
                            0x00
                        } else {
                            0xFF
                        };
                        src[off..off + 4].copy_from_slice(&[r, g, b, a]);
                    }
                }
                let mut encoded = Vec::new();
                enc.encode(
                    &TileView {
                        data: &src,
                        width: w,
                        height: h,
                        stride,
                        format: fmt,
                    },
                    &mut encoded,
                )
                .unwrap();
                let mut dst = vec![0u8; stride * h];
                let info = dec
                    .decode(
                        &encoded,
                        &mut TileMut {
                            data: &mut dst,
                            stride,
                            format: PixelFormat::Rgba8,
                        },
                    )
                    .unwrap();
                assert_eq!(info.mode, TileMode::Raw);
                for y in 0..h {
                    for x in 0..w {
                        let off = y * stride + x * 4;
                        let px = [src[off], src[off + 1], src[off + 2], src[off + 3]];
                        assert_eq!(&dst[off..off + 4], &expected_rgba(fmt, px));
                    }
                }
            }
        }

        // Verify out-of-range palette indices still fail for pal_len == 3 and pal_len == 7
        let mut p4_bad = vec![(TileMode::Palette4 as u8) << 3 | FLAG_IS_64X64, 2]; // pal_len = 3
        p4_bad.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9]);
        p4_bad.resize(p4_bad.len() + 64 * 64 / 4, 0xFF); // index 3 is invalid!
        let mut dst = vec![0u8; 64 * 64 * 4];
        assert_eq!(
            dec.decode(
                &p4_bad,
                &mut TileMut {
                    data: &mut dst,
                    stride: 64 * 4,
                    format: PixelFormat::Rgba8,
                },
            )
            .unwrap_err(),
            DecodeError::InvalidPaletteIndex
        );

        let mut p16_bad = vec![(TileMode::Palette16 as u8) << 3 | FLAG_IS_64X64, 6]; // pal_len = 7
        p16_bad.extend_from_slice(&[0u8; 7 * 3]);
        p16_bad.resize(p16_bad.len() + 64 * 64 / 2, 0x77); // index 7 is invalid!
        assert_eq!(
            dec.decode(
                &p16_bad,
                &mut TileMut {
                    data: &mut dst,
                    stride: 64 * 4,
                    format: PixelFormat::Rgba8,
                },
            )
            .unwrap_err(),
            DecodeError::InvalidPaletteIndex
        );
    }

    #[test]
    fn test_single_pass_all_formats_modes_and_partial_solid() {
        let mut enc = TileEncoder::new();
        let mut dec = TileDecoder::new();
        let formats = [
            PixelFormat::Rgba8,
            PixelFormat::Bgra8,
            PixelFormat::Rgbx8,
            PixelFormat::Bgrx8,
        ];
        let to_rgba = |fmt: PixelFormat, px: [u8; 4]| match fmt {
            PixelFormat::Rgba8 => px,
            PixelFormat::Rgbx8 => [px[0], px[1], px[2], 0xFF],
            PixelFormat::Bgra8 => [px[2], px[1], px[0], px[3]],
            PixelFormat::Bgrx8 => [px[2], px[1], px[0], 0xFF],
        };
        let from_rgba = |fmt: PixelFormat, rgba: [u8; 4]| match fmt {
            PixelFormat::Rgba8 => rgba,
            PixelFormat::Rgbx8 => [rgba[0], rgba[1], rgba[2], 0xFF],
            PixelFormat::Bgra8 => [rgba[2], rgba[1], rgba[0], rgba[3]],
            PixelFormat::Bgrx8 => [rgba[2], rgba[1], rgba[0], 0xFF],
        };

        // 1. Partial-solid tiles with mismatch at specific pixel indices.
        for &diff_idx in &[1usize, 15, 64, 2049, 4095] {
            let mut src = vec![0u8; 64 * 64 * 4];
            for px in src.as_chunks_mut::<4>().0 {
                *px = [10, 20, 30, 0x00];
            }
            src[diff_idx * 4..diff_idx * 4 + 4].copy_from_slice(&[200, 100, 50, 0x00]);
            let mut wire = Vec::new();
            enc.encode(
                &TileView {
                    data: &src,
                    width: 64,
                    height: 64,
                    stride: 64 * 4,
                    format: PixelFormat::Bgrx8,
                },
                &mut wire,
            )
            .unwrap();
            let mut dst = vec![0u8; 64 * 64 * 4];
            let info = dec
                .decode(
                    &wire,
                    &mut TileMut {
                        data: &mut dst,
                        stride: 64 * 4,
                        format: PixelFormat::Rgba8,
                    },
                )
                .unwrap();
            assert_eq!(info.mode, TileMode::BiLevel);
            assert!(!info.has_alpha);
            for (i, out_px) in dst.as_chunks::<4>().0.iter().enumerate() {
                let expect = if i == diff_idx {
                    [50, 100, 200, 0xFF]
                } else {
                    [30, 20, 10, 0xFF]
                };
                assert_eq!(*out_px, expect, "mismatch at pixel {i} (diff_idx={diff_idx})");
            }
        }

        // 2. Odd & aligned dims across all 4 input x 4 output formats for BiLevel/Palette4/16/256/QOI.
        for &(w, h) in &[(1usize, 1usize), (13, 29), (17, 17), (64, 56), (64, 64)] {
            for &pal_size in &[2usize, 3, 4, 7, 16, 48, 320] {
                let stride = (w + 5) * 4;
                let mut src = vec![0u8; stride * h];
                for y in 0..h {
                    for x in 0..w {
                        let v = (y * 17 + x * 31) % pal_size;
                        let off = y * stride + x * 4;
                        src[off] = ((v * 13 + 7) & 0xFF) as u8;
                        src[off + 1] = ((v * 29 + 3) & 0xFF) as u8;
                        src[off + 2] = ((v * 53 + 11) & 0xFF) as u8;
                        src[off + 3] = if pal_size == 48 && (x + y) % 5 == 0 {
                            128
                        } else {
                            255
                        };
                    }
                }
                for &in_fmt in &formats {
                    let mut wire = Vec::new();
                    enc.encode(
                        &TileView {
                            data: &src,
                            width: w,
                            height: h,
                            stride,
                            format: in_fmt,
                        },
                        &mut wire,
                    )
                    .unwrap();
                    for &out_fmt in &formats {
                        let dst_stride = (w + 3) * 4;
                        let mut dst = vec![0xAAu8; dst_stride * h];
                        dec.decode(
                            &wire,
                            &mut TileMut {
                                data: &mut dst,
                                stride: dst_stride,
                                format: out_fmt,
                            },
                        )
                        .unwrap();
                        for y in 0..h {
                            for x in 0..w {
                                let s_off = y * stride + x * 4;
                                let d_off = y * dst_stride + x * 4;
                                let raw = [src[s_off], src[s_off + 1], src[s_off + 2], src[s_off + 3]];
                                let expect = from_rgba(out_fmt, to_rgba(in_fmt, raw));
                                assert_eq!(
                                    &dst[d_off..d_off + 4],
                                    &expect,
                                    "w={w} h={h} pal={pal_size} in={in_fmt:?} out={out_fmt:?} ({x},{y})"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_palette_trailing_padding_bits_ignored_and_oob_rejected() {
        let mut dec = TileDecoder::new();
        // 17x17 = 289 pixels; Palette4 has 1 unused pixel slot in the final byte (bits 2..8).
        let mut p4 = vec![(TileMode::Palette4 as u8) << 3, 16, 16, 2]; // pal_len = 3
        p4.extend_from_slice(&[10, 0, 0, 0, 20, 0, 0, 0, 30]);
        let idx_bytes = (17usize * 17).div_ceil(4);
        p4.resize(p4.len() + idx_bytes, 0x00);
        *p4.last_mut().unwrap() = 0xFC; // active slot 0 = 0 (valid), unused high slots = 3 (ignored)
        let mut dst = vec![0u8; 17 * 17 * 4];
        assert!(
            dec.decode(
                &p4,
                &mut TileMut {
                    data: &mut dst,
                    stride: 17 * 4,
                    format: PixelFormat::Rgba8,
                },
            )
            .is_ok()
        );
        // Now make active slot 0 invalid (index 3 >= pal_len 3).
        *p4.last_mut().unwrap() = 0x03;
        assert_eq!(
            dec.decode(
                &p4,
                &mut TileMut {
                    data: &mut dst,
                    stride: 17 * 4,
                    format: PixelFormat::Rgba8,
                },
            )
            .unwrap_err(),
            DecodeError::InvalidPaletteIndex
        );

        // 17x17 Palette16: odd pixel count, unused high nibble in last byte must be ignored.
        let mut p16 = vec![(TileMode::Palette16 as u8) << 3, 16, 16, 5]; // pal_len = 6
        p16.extend_from_slice(&[0u8; 6 * 3]);
        let idx16_bytes = (17usize * 17).div_ceil(2);
        p16.resize(p16.len() + idx16_bytes, 0x00);
        *p16.last_mut().unwrap() = 0xF0; // low nibble 0 valid, high nibble 15 unused
        assert!(
            dec.decode(
                &p16,
                &mut TileMut {
                    data: &mut dst,
                    stride: 17 * 4,
                    format: PixelFormat::Rgba8,
                },
            )
            .is_ok()
        );
        // Out-of-bounds low nibble on final byte must fail.
        *p16.last_mut().unwrap() = 0x06;
        assert_eq!(
            dec.decode(
                &p16,
                &mut TileMut {
                    data: &mut dst,
                    stride: 17 * 4,
                    format: PixelFormat::Rgba8,
                },
            )
            .unwrap_err(),
            DecodeError::InvalidPaletteIndex
        );
    }

    #[test]
    fn test_sub_band_scroll_detects_split_pane_ide_with_static_sidebar() {
        let w = 1280usize;
        let h = 720usize;
        let stride = w * 4;
        let mut prev = vec![0u8; stride * h];
        for y in 0..h {
            for x in 0..w {
                let off = y * stride + x * 4;
                if x < 256 {
                    // Static left sidebar tree (changes differently / stays fixed across frames).
                    prev[off] = ((x * 3 + y * 5) & 0xFF) as u8;
                    prev[off + 1] = 40;
                    prev[off + 2] = 60;
                    prev[off + 3] = 255;
                } else {
                    // Code editor pane with varied per-line row signatures.
                    prev[off] = ((y * 17 + (x & 31)) & 0xFF) as u8;
                    prev[off + 1] = ((y * 31 + x) & 0xFF) as u8;
                    prev[off + 2] = ((y * 7) & 0xFF) as u8;
                    prev[off + 3] = 255;
                }
            }
        }
        let mut curr = prev.clone();
        let dy = 48usize;
        for y in 0..(h - dy) {
            let dst_off = y * stride + 256 * 4;
            let src_off = (y + dy) * stride + 256 * 4;
            curr[dst_off..dst_off + (w - 256) * 4]
                .copy_from_slice(&prev[src_off..src_off + (w - 256) * 4]);
        }
        let pv = TileView {
            data: &prev,
            width: w,
            height: h,
            stride,
            format: PixelFormat::Rgba8,
        };
        let cv = TileView {
            data: &curr,
            width: w,
            height: h,
            stride,
            format: PixelFormat::Rgba8,
        };
        let mut scratch = ScrollScratch::new();
        let mv = detect_vertical_scroll_in_band(&pv, &cv, 256, w - 256, 160, &mut scratch)
            .expect("sub-band scroll should detect editor pane shift");
        assert_eq!(mv.dy, -(dy as i32));
        assert_eq!(mv.src_y, dy as u16);
        assert_eq!(mv.dst_y, 0);
        assert_eq!(mv.height, (h - dy) as u16);

        // Static sidebar band must NOT report any scroll.
        assert!(detect_vertical_scroll_in_band(&pv, &cv, 0, 256, 160, &mut scratch).is_none());
    }

    fn make_drag_scene(
        w: usize,
        h: usize,
        win_x: usize,
        win_y: usize,
        win_w: usize,
        win_h: usize,
        widget_tick: u8,
    ) -> Vec<u8> {
        let stride = w * 4;
        let mut buf = vec![0u8; stride * h];
        // Wallpaper background with smooth blue gradient + desktop icon grid.
        for y in 0..h {
            for x in 0..w {
                let off = y * stride + x * 4;
                buf[off] = ((x * 2 + y) & 0x7F) as u8;
                buf[off + 1] = (40 + (y * 120) / h) as u8;
                buf[off + 2] = (140 + (x * 90) / w) as u8;
                buf[off + 3] = 255;
            }
        }
        // Desktop icons along left column.
        for row in 0..6 {
            let ix = 24;
            let iy = 24 + row * 80;
            for y in iy..(iy + 32).min(h) {
                for x in ix..(ix + 32).min(w) {
                    let off = y * stride + x * 4;
                    buf[off] = ((x * 13 + row * 37) & 0xFF) as u8;
                    buf[off + 1] = ((y * 17 + row * 53) & 0xFF) as u8;
                    buf[off + 2] = 220;
                    buf[off + 3] = 255;
                }
            }
        }
        // Rigid UI window with high-contrast chrome, text-like stripes, and grid lines.
        let x1 = (win_x + win_w).min(w);
        let y1 = (win_y + win_h).min(h);
        for y in win_y..y1 {
            let ly = y - win_y;
            for x in win_x..x1 {
                let lx = x - win_x;
                let off = y * stride + x * 4;
                if lx < 2 || ly < 2 || lx + 2 >= win_w || ly + 2 >= win_h {
                    buf[off] = 40;
                    buf[off + 1] = 48;
                    buf[off + 2] = 64;
                    buf[off + 3] = 255;
                } else if ly < 36 {
                    // Titlebar with buttons / text blocks.
                    let is_text = (lx % 18 < 10) && (12..24).contains(&ly);
                    buf[off] = if is_text { 30 } else { 228 };
                    buf[off + 1] = if is_text { 36 } else { 232 };
                    buf[off + 2] = if is_text { 48 } else { 242 };
                    buf[off + 3] = 255;
                } else if lx < 110 {
                    // Sidebar with distinct rows.
                    let is_item = (ly % 32) < 12 && (16..96).contains(&lx) && (lx % 12 < 7);
                    buf[off] = if is_item { 50 } else { 242 };
                    buf[off + 1] = if is_item { 90 } else { 244 };
                    buf[off + 2] = if is_item { 210 } else { 248 };
                    buf[off + 3] = 255;
                } else {
                    // Main content cards + crisp pseudo-text corners.
                    let in_card = (lx % 96) > 8 && (ly % 64) > 8;
                    let is_glyph = in_card && ((lx ^ ly) % 19 < 4) && ((lx + ly * 3) % 11 < 4);
                    if is_glyph {
                        buf[off] = 28;
                        buf[off + 1] = 32;
                        buf[off + 2] = 42;
                    } else if in_card {
                        buf[off] = 252;
                        buf[off + 1] = 252;
                        buf[off + 2] = 254;
                    } else {
                        buf[off] = 235;
                        buf[off + 1] = 238;
                        buf[off + 2] = 244;
                    }
                    buf[off + 3] = 255;
                }
            }
        }
        // Optional interior live animated widget region.
        if widget_tick > 0 {
            let wx0 = (win_x + 140).min(w);
            let wy0 = (win_y + 60).min(h);
            let wx1 = (wx0 + 96).min(w);
            let wy1 = (wy0 + 64).min(h);
            for y in wy0..wy1 {
                for x in wx0..wx1 {
                    let off = y * stride + x * 4;
                    buf[off] = ((x * 5 + y * 3 + usize::from(widget_tick) * 41) & 0xFF) as u8;
                    buf[off + 1] = ((x * 7 + usize::from(widget_tick) * 73) & 0xFF) as u8;
                    buf[off + 2] = 180;
                    buf[off + 3] = 255;
                }
            }
        }
        buf
    }

    fn build_dirty_mask(prev: &[u8], curr: &[u8], w: usize, h: usize) -> (Vec<u8>, usize, usize) {
        let cols = w.div_ceil(64);
        let rows = h.div_ceil(64);
        let row_bytes = cols.div_ceil(8);
        let mut mask = vec![0u8; row_bytes * rows];
        let stride = w * 4;
        for gy in 0..rows {
            let y0 = gy * 64;
            let th = 64.min(h - y0);
            for gx in 0..cols {
                let x0 = gx * 64;
                let tw = 64.min(w - x0);
                let pv = TileView {
                    data: &prev[y0 * stride + x0 * 4..],
                    width: tw,
                    height: th,
                    stride,
                    format: PixelFormat::Rgba8,
                };
                let cv = TileView {
                    data: &curr[y0 * stride + x0 * 4..],
                    width: tw,
                    height: th,
                    stride,
                    format: PixelFormat::Rgba8,
                };
                if has_tile_changed(&pv, &cv, SampleMode::Exact) {
                    mask[gy * row_bytes + (gx >> 3)] |= 1 << (gx & 7);
                }
            }
        }
        (mask, cols, rows)
    }

    #[test]
    fn test_2d_rect_move_detects_odd_horizontal_large_and_widget_drags() {
        let w = 1280usize;
        let h = 720usize;
        let stride = w * 4;
        let mut scratch = ScrollScratch::new();

        for (dx, dy, tick_a, tick_b) in [
            (13i32, 9i32, 0u8, 0u8),
            (-24i32, 0i32, 0u8, 0u8),
            (140i32, -95i32, 0u8, 0u8),
            (19i32, 11i32, 1u8, 2u8),
        ] {
            let wx0 = 260usize;
            let wy0 = 180usize;
            let prev = make_drag_scene(w, h, wx0, wy0, 520, 380, tick_a);
            let curr = make_drag_scene(
                w,
                h,
                (wx0 as i32 + dx) as usize,
                (wy0 as i32 + dy) as usize,
                520,
                380,
                tick_b,
            );
            let (mask, cols, rows) = build_dirty_mask(&prev, &curr, w, h);
            let pv = TileView {
                data: &prev,
                width: w,
                height: h,
                stride,
                format: PixelFormat::Rgba8,
            };
            let cv = TileView {
                data: &curr,
                width: w,
                height: h,
                stride,
                format: PixelFormat::Rgba8,
            };
            let mv = detect_2d_rect_move(&pv, &cv, &mask, cols, rows, None, &mut scratch)
                .unwrap_or_else(|| panic!("expected drag match for delta ({dx}, {dy})"));
            assert_eq!((mv.dx, mv.dy), (dx, dy));
            assert!(mv.matched_tiles >= 4);
            assert!(mv.coverage_pct >= 58);

            // Fast-path hint_delta verification.
            let mv_hint =
                detect_2d_rect_move(&pv, &cv, &mask, cols, rows, Some((dx, dy)), &mut scratch)
                    .expect("hint_delta fast path must match");
            assert_eq!((mv_hint.dx, mv_hint.dy), (dx, dy));
        }

        // Non-rigid pseudo-random noise must be rejected cleanly.
        let mut seed: u32 = 0x1357_9BDF;
        let mut next_b = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        let noise_a: Vec<u8> = (0..w * h * 4).map(|_| next_b()).collect();
        let noise_b: Vec<u8> = (0..w * h * 4).map(|_| next_b()).collect();
        let (mask, cols, rows) = build_dirty_mask(&noise_a, &noise_b, w, h);
        let pv = TileView {
            data: &noise_a,
            width: w,
            height: h,
            stride,
            format: PixelFormat::Rgba8,
        };
        let cv = TileView {
            data: &noise_b,
            width: w,
            height: h,
            stride,
            format: PixelFormat::Rgba8,
        };
        assert!(detect_2d_rect_move(&pv, &cv, &mask, cols, rows, None, &mut scratch).is_none());
    }

    #[test]
    fn test_detect_2d_rect_move_2k_blank_center_and_reversal() {
        let w = 2560usize;
        let h = 1440usize;
        let stride = w * 4;
        let render_scene = |wx: usize, wy: usize| -> Vec<u8> {
            let mut buf = vec![0u8; stride * h];
            // Flat desktop background
            for y in 0..h {
                for x in 0..w {
                    let o = y * stride + x * 4;
                    buf[o] = 38;
                    buf[o + 1] = 88;
                    buf[o + 2] = 172;
                    buf[o + 3] = 255;
                }
            }
            // Large 1280x900 window whose center 700x550 is completely blank solid white.
            let ww = 1280usize;
            let wh = 900usize;
            for y in wy..wy + wh {
                for x in wx..wx + ww {
                    let o = y * stride + x * 4;
                    buf[o] = 255;
                    buf[o + 1] = 255;
                    buf[o + 2] = 255;
                    buf[o + 3] = 255;
                }
            }
            // Top 48px titlebar with distinct high-contrast logo/caption blocks
            for y in wy..wy + 48 {
                for x in wx..wx + ww {
                    let o = y * stride + x * 4;
                    buf[o] = 240;
                    buf[o + 1] = 242;
                    buf[o + 2] = 246;
                    buf[o + 3] = 255;
                }
            }
            for i in 0..8usize {
                let ix = wx + 24 + i * 28;
                let iy = wy + 12;
                for y in iy..iy + 16 {
                    for x in ix..ix + 12 {
                        let o = y * stride + x * 4;
                        buf[o] = (i * 31) as u8;
                        buf[o + 1] = (40 + i * 19) as u8;
                        buf[o + 2] = (190 - i * 17) as u8;
                    }
                }
                let rx = wx + ww - 220 + i * 24;
                for y in iy..iy + 14 {
                    for x in rx..rx + 10 {
                        let o = y * stride + x * 4;
                        buf[o] = (200 - i * 21) as u8;
                        buf[o + 1] = (60 + i * 13) as u8;
                        buf[o + 2] = (90 + i * 15) as u8;
                    }
                }
            }
            // Left 160px navigation sidebar icons
            for i in 0..6usize {
                let ix = wx + 28 + (i % 2) * 44;
                let iy = wy + 260 + i * 54;
                for y in iy..iy + 18 {
                    for x in ix..ix + 18 {
                        let o = y * stride + x * 4;
                        buf[o] = (30 + i * 35) as u8;
                        buf[o + 1] = (110 + i * 17) as u8;
                        buf[o + 2] = (220 - i * 29) as u8;
                    }
                }
            }
            buf
        };

        let frame_a = render_scene(600, 260);
        let frame_b = render_scene(638, 234); // dx = +38, dy = -26
        let (mask_ab, cols, rows) = build_dirty_mask(&frame_a, &frame_b, w, h);
        let mut scratch = ScrollScratch::default();
        let pv_a = TileView {
            data: &frame_a,
            width: w,
            height: h,
            stride,
            format: PixelFormat::Rgba8,
        };
        let cv_b = TileView {
            data: &frame_b,
            width: w,
            height: h,
            stride,
            format: PixelFormat::Rgba8,
        };
        let mv = detect_2d_rect_move(&pv_a, &cv_b, &mask_ab, cols, rows, None, &mut scratch)
            .expect("multi-anchor perimeter scan must detect 2K blank-center window drag");
        assert_eq!((mv.dx, mv.dy), (38, -26));

        // Immediate direction reversal with stale hint (+38, -26) must match (-38, +26) in O(1).
        let (mask_ba, _, _) = build_dirty_mask(&frame_b, &frame_a, w, h);
        let mv_rev =
            detect_2d_rect_move(&cv_b, &pv_a, &mask_ba, cols, rows, Some((38, -26)), &mut scratch)
                .expect("reversal hint probe must detect shake reversal");
        assert_eq!((mv_rev.dx, mv_rev.dy), (-38, 26));
    }

    #[test]
    fn test_detect_2d_rect_move_fast_vertical_shake_and_disjoint_background_widget() {
        let w = 2560usize;
        let h = 1440usize;
        let stride = w * 4;
        let render_scene = |wx: usize, wy: usize, chart_phase: usize| -> Vec<u8> {
            let mut buf = vec![0u8; stride * h];
            for y in 0..h {
                for x in 0..w {
                    let o = y * stride + x * 4;
                    buf[o] = 32;
                    buf[o + 1] = 74;
                    buf[o + 2] = 152;
                    buf[o + 3] = 255;
                }
            }
            // Disjoint small animated background widget ~450px left of the dragged window.
            for y in 760..896 {
                for x in 80..208 {
                    let o = y * stride + x * 4;
                    buf[o] = ((x + chart_phase * 23) % 256) as u8;
                    buf[o + 1] = ((y + chart_phase * 41) % 256) as u8;
                    buf[o + 2] = 180;
                }
            }
            // Dragged 1280x860 window with blank interior and high-contrast titlebar/sidebar.
            let ww = 1280usize;
            let wh = 860usize;
            for y in wy..wy + wh {
                for x in wx..wx + ww {
                    let o = y * stride + x * 4;
                    buf[o] = 250;
                    buf[o + 1] = 250;
                    buf[o + 2] = 252;
                    buf[o + 3] = 255;
                }
            }
            for y in wy..wy + 48 {
                for x in wx..wx + ww {
                    let o = y * stride + x * 4;
                    buf[o] = 228;
                    buf[o + 1] = 232;
                    buf[o + 2] = 240;
                }
            }
            for i in 0..10usize {
                let ix = wx + 24 + i * 24;
                let iy = wy + 12;
                for y in iy..iy + 16 {
                    for x in ix..ix + 12 {
                        let o = y * stride + x * 4;
                        buf[o] = (20 + i * 21) as u8;
                        buf[o + 1] = (190 - i * 13) as u8;
                        buf[o + 2] = (50 + i * 19) as u8;
                    }
                }
                let rx = wx + ww - 260 + i * 22;
                for y in iy..iy + 14 {
                    for x in rx..rx + 10 {
                        let o = y * stride + x * 4;
                        buf[o] = (210 - i * 17) as u8;
                        buf[o + 1] = (45 + i * 19) as u8;
                        buf[o + 2] = (110 + i * 11) as u8;
                    }
                }
            }
            for i in 0..8usize {
                let ix = wx + 26 + (i % 2) * 48;
                let iy = wy + 240 + i * 58;
                for y in iy..iy + 18 {
                    for x in ix..ix + 18 {
                        let o = y * stride + x * 4;
                        buf[o] = (40 + i * 25) as u8;
                        buf[o + 1] = (90 + i * 17) as u8;
                        buf[o + 2] = (230 - i * 21) as u8;
                    }
                }
            }
            buf
        };

        let frame_a = render_scene(700, 220, 0);
        let frame_b = render_scene(700, 395, 1); // violent dy = +175px with disjoint widget
        let frame_c = render_scene(700, 230, 2); // violent dy = -165px reversal
        let mut scratch = ScrollScratch::default();

        let (mask_ab, cols, rows) = build_dirty_mask(&frame_a, &frame_b, w, h);
        let pv_a = TileView {
            data: &frame_a,
            width: w,
            height: h,
            stride,
            format: PixelFormat::Rgba8,
        };
        let cv_b = TileView {
            data: &frame_b,
            width: w,
            height: h,
            stride,
            format: PixelFormat::Rgba8,
        };
        let mv_down = detect_2d_rect_move(&pv_a, &cv_b, &mask_ab, cols, rows, None, &mut scratch)
            .expect("cluster-locked anchors + ±96px halo must catch +175px vertical shake");
        assert_eq!((mv_down.dx, mv_down.dy), (0, 175));

        let (mask_bc, _, _) = build_dirty_mask(&frame_b, &frame_c, w, h);
        let cv_c = TileView {
            data: &frame_c,
            width: w,
            height: h,
            stride,
            format: PixelFormat::Rgba8,
        };
        let mv_up = detect_2d_rect_move(&cv_b, &cv_c, &mask_bc, cols, rows, None, &mut scratch)
            .expect("cluster-locked anchors + ±96px halo must catch -165px vertical shake");
        assert_eq!((mv_up.dx, mv_up.dy), (0, -165));
    }

    #[test]
    fn test_vertical_scroll_trims_static_browser_toolbar_and_taskbar() {
        let w = 1280usize;
        let h = 720usize;
        let stride = w * 4;
        let mut prev = vec![0u8; stride * h];
        for y in 0..h {
            for x in 0..w {
                let off = y * stride + x * 4;
                if y < 56 {
                    // Static browser tab/URL bar
                    prev[off] = ((x * 5 + y * 3) & 0xFF) as u8;
                    prev[off + 1] = 220;
                    prev[off + 2] = 230;
                } else if y >= 672 {
                    // Static bottom taskbar
                    prev[off] = 40;
                    prev[off + 1] = ((x * 7 + y) & 0xFF) as u8;
                    prev[off + 2] = 60;
                } else {
                    // Scrollable webpage content with unique per-row signatures
                    prev[off] = ((y * 19 + (x & 31)) & 0xFF) as u8;
                    prev[off + 1] = ((y * 37 + x * 3) & 0xFF) as u8;
                    prev[off + 2] = ((y * 13 + 90) & 0xFF) as u8;
                }
                prev[off + 3] = 255;
            }
        }
        let mut curr = prev.clone();
        let dy = 48usize;
        // Scroll ONLY the viewport [56..672) upward by 48px.
        for y in 56..(672 - dy) {
            let dst_off = y * stride;
            let src_off = (y + dy) * stride;
            curr[dst_off..dst_off + stride].copy_from_slice(&prev[src_off..src_off + stride]);
        }
        // Newly revealed webpage rows at [624..672)
        for y in (672 - dy)..672 {
            for x in 0..w {
                let off = y * stride + x * 4;
                curr[off] = ((y * 41 + x) & 0xFF) as u8;
                curr[off + 1] = 180;
                curr[off + 2] = ((y * 23) & 0xFF) as u8;
                curr[off + 3] = 255;
            }
        }
        let pv = TileView {
            data: &prev,
            width: w,
            height: h,
            stride,
            format: PixelFormat::Rgba8,
        };
        let cv = TileView {
            data: &curr,
            width: w,
            height: h,
            stride,
            format: PixelFormat::Rgba8,
        };
        let mut scratch = ScrollScratch::new();
        let mv = detect_vertical_scroll_in_band(&pv, &cv, 0, w, 160, &mut scratch)
            .expect("expected viewport scroll match");
        assert_eq!(mv.dy, -48);
        assert_eq!(mv.src_y, 104);
        assert_eq!(mv.dst_y, 56);
        assert_eq!(mv.height, 568);
    }

    #[test]
    fn test_frequency_sorted_palette_puts_background_at_index_zero() {
        let mut src = vec![0u8; 64 * 64 * 4];
        let rare = [255u8, 0, 0, 255];
        let mid = [0u8, 255, 0, 255];
        let bg = [18u8, 24, 36, 255];
        // First pixels are rare/mid so discovery order != frequency order.
        src[0..4].copy_from_slice(&rare);
        for i in 1..200 {
            src[i * 4..i * 4 + 4].copy_from_slice(&mid);
        }
        for i in 200..(64 * 64) {
            src[i * 4..i * 4 + 4].copy_from_slice(&bg);
        }

        let mut enc = TileEncoder::new();
        let mut out = Vec::new();
        enc.encode(
            &TileView {
                data: &src,
                width: 64,
                height: 64,
                stride: 64 * 4,
                format: PixelFormat::Rgba8,
            },
            &mut out,
        )
        .unwrap();

        // Header (1B) + palette_len-1 (1B) + RGB triplet #0 must be the most frequent `bg` color!
        assert_eq!((out[0] >> 3) & 0b111, TileMode::Palette4 as u8);
        assert_eq!(out[1], 2); // 3 colors
        assert_eq!(&out[2..5], &[18, 24, 36]);
        assert_eq!(&out[5..8], &[0, 255, 0]);
        assert_eq!(&out[8..11], &[255, 0, 0]);

        let mut dst = vec![0u8; 64 * 64 * 4];
        let mut dec = TileDecoder::new();
        let info = dec
            .decode(
                &out,
                &mut TileMut {
                    data: &mut dst,
                    stride: 64 * 4,
                    format: PixelFormat::Rgba8,
                },
            )
            .unwrap();
        assert_eq!(info.mode, TileMode::Palette4);
        assert_eq!(dst, src);
    }

    #[test]
    fn test_raw_lz4_opt_in_roundtrip_and_size_prepended_helpers() {
        // Construct >256-color tile where QOI expands relative to LZ4 on raw RGB bytes.
        let (w, h) = (64usize, 64usize);
        let mut src = vec![0u8; w * h * 4];
        let mut row_pattern = vec![0u8; w * 4];
        let mut state = 0xCAFE_BABE_1234_5678u64;
        for px in row_pattern.as_chunks_mut::<4>().0 {
            let v = xorshift64(&mut state);
            *px = [
                (v & 0xFF) as u8,
                ((v >> 8) & 0xFF) as u8,
                ((v >> 16) & 0xFF) as u8,
                0xFF,
            ];
        }
        // Repeat a 5-row >256-color noisy pattern so >256 unique colors defeat Palette256,
        // QOI emits expensive literals/hashes, and RawLz4 shrinks dramatically.
        for y in 0..h {
            let off = y * w * 4;
            let row_shift = ((y % 5) * 37) % w;
            for x in 0..w {
                let s = ((x + row_shift) % w) * 4;
                let mut r = row_pattern[s];
                let g = row_pattern[s + 1];
                let b = row_pattern[s + 2];
                // Ensure > 256 unique colors across the 5-row band.
                r = r.wrapping_add(((y % 5) * 19) as u8);
                src[off + x * 4..off + x * 4 + 4].copy_from_slice(&[r, g, b, 0xFF]);
            }
        }
        let view = TileView {
            data: &src,
            width: w,
            height: h,
            stride: w * 4,
            format: PixelFormat::Rgba8,
        };

        let mut enc_v1 = TileEncoder::new();
        let mut out_v1 = Vec::new();
        enc_v1.encode(&view, &mut out_v1).unwrap();
        let v1_mode = TileMode::from_u8((out_v1[0] >> 3) & 0b111).unwrap();
        if v1_mode == TileMode::Raw {
            assert_eq!(out_v1[0] & FLAG_COMPRESSED, 0, "default allow_raw_lz4=false must not emit RawLz4");
        }

        let mut enc_lz4 = TileEncoder::new();
        enc_lz4.set_allow_raw_lz4(true);
        let mut out_lz4 = Vec::new();
        enc_lz4.encode(&view, &mut out_lz4).unwrap();
        assert!(out_lz4.len() <= out_v1.len());

        let mut dst = vec![0u8; w * h * 4];
        let mut dec = TileDecoder::new();
        let info = dec
            .decode(
                &out_lz4,
                &mut TileMut {
                    data: &mut dst,
                    stride: w * 4,
                    format: PixelFormat::Rgba8,
                },
            )
            .unwrap();
        assert_eq!(dst, src);
        let _ = info;

        // Directly verify Raw + FLAG_COMPRESSED decodes for max 128x128 RGBA tile (65536B).
        let mut big = vec![0u8; MAX_TILE_PIXELS * 4];
        for (i, px) in big.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            *px = [(i & 0xFF) as u8, ((i >> 8) & 0xFF) as u8, 42, 128];
        }
        let mut comp_big = vec![0u8; lz4_max_compressed_size(big.len())];
        let comp_len = lz4_compress_block_into(&big, &mut comp_big).unwrap();
        let mut wire_big = Vec::with_capacity(3 + comp_len);
        wire_big.push(((TileMode::Raw as u8) << 3) | FLAG_HAS_ALPHA | FLAG_COMPRESSED);
        wire_big.push(127);
        wire_big.push(127);
        wire_big.extend_from_slice(&comp_big[..comp_len]);
        let mut big_dst = vec![0u8; MAX_TILE_PIXELS * 4];
        let big_info = dec
            .decode(
                &wire_big,
                &mut TileMut {
                    data: &mut big_dst,
                    stride: 128 * 4,
                    format: PixelFormat::Rgba8,
                },
            )
            .unwrap();
        assert_eq!(big_info.mode, TileMode::Raw);
        assert!(big_info.compressed);
        assert_eq!(big_dst, big);

        // Shared size-prepended LZ4 helpers round-trip and max_uncompressed guard.
        let sample = b"kuku-gfx shared lz4 helper payload!".repeat(32);
        let packed = compress_lz4_prepend_size(&sample);
        assert_eq!(
            decompress_lz4_size_prepended(&packed, sample.len()).unwrap(),
            sample
        );
        assert_eq!(
            decompress_lz4_size_prepended(&packed, sample.len() - 1).unwrap_err(),
            DecodeError::PayloadTooLarge
        );
        assert_eq!(
            decompress_lz4_size_prepended(&[0, 1], 1024).unwrap_err(),
            DecodeError::UnexpectedEof
        );
    }
}
