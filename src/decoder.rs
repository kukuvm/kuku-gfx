use alloc::{vec, vec::Vec};
use lz4_flex::block::decompress_into;

use crate::{
    DecodeError, DecodedTileInfo, FLAG_COMPRESSED, FLAG_HAS_ALPHA, FLAG_IS_64X64, MAX_TILE_DIM,
    MAX_TILE_PIXELS, PixelFormat, TileMode, TileMut, pack_rgba, qoi_hash, unpack_rgba,
};

const MAX_DECOMP_BUF_LEN: usize = u16::MAX as usize;

pub struct TileDecoder {
    decomp_buf: Vec<u8>,
    pixels: Vec<u32>,
}

impl Default for TileDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl TileDecoder {
    pub fn new() -> Self {
        Self {
            decomp_buf: vec![0u8; MAX_DECOMP_BUF_LEN.max(MAX_TILE_PIXELS)],
            pixels: vec![0u32; MAX_TILE_PIXELS],
        }
    }

    /// Safely decodes untrusted bitstream bytes into `dst`; malformed inputs return `Err` and never panic.
    pub fn decode(
        &mut self,
        src: &[u8],
        dst: &mut TileMut<'_>,
    ) -> Result<DecodedTileInfo, DecodeError> {
        if src.is_empty() {
            return Err(DecodeError::UnexpectedEof);
        }

        let flags = src[0];
        let version = flags >> 6;
        if version != 0 {
            return Err(DecodeError::UnsupportedVersion(version));
        }

        let mode = TileMode::from_u8((flags >> 3) & 0b111)?;
        let has_alpha = (flags & FLAG_HAS_ALPHA) != 0;
        let compressed = (flags & FLAG_COMPRESSED) != 0;
        let channels = if has_alpha { 4 } else { 3 };

        let (width, height, mut pos) = if (flags & FLAG_IS_64X64) != 0 {
            (64usize, 64usize, 1usize)
        } else {
            if src.len() < 3 {
                return Err(DecodeError::UnexpectedEof);
            }
            ((src[1] as usize) + 1, (src[2] as usize) + 1, 3usize)
        };

        if width > MAX_TILE_DIM || height > MAX_TILE_DIM {
            return Err(DecodeError::InvalidDimensions { width, height });
        }

        let row_bytes = width * 4;
        if dst.stride < row_bytes {
            return Err(DecodeError::TargetBufferTooSmall);
        }
        let needed_dst = (height - 1)
            .checked_mul(dst.stride)
            .and_then(|v| v.checked_add(row_bytes))
            .ok_or(DecodeError::TargetBufferTooSmall)?;
        if dst.data.len() < needed_dst {
            return Err(DecodeError::TargetBufferTooSmall);
        }

        let count = width * height;

        match mode {
            TileMode::Solid => {
                if compressed {
                    return Err(DecodeError::InvalidMode(flags));
                }
                let px = Self::read_color(src, &mut pos, channels)?;
                let [r, g, b, a] = unpack_rgba(px);
                let target_px = match dst.format {
                    PixelFormat::Rgba8 => [r, g, b, a],
                    PixelFormat::Rgbx8 => [r, g, b, 0xFF],
                    PixelFormat::Bgra8 => [b, g, r, a],
                    PixelFormat::Bgrx8 => [b, g, r, 0xFF],
                };
                let mut quad = [0u8; 16];
                quad[0..4].copy_from_slice(&target_px);
                quad[4..8].copy_from_slice(&target_px);
                quad[8..12].copy_from_slice(&target_px);
                quad[12..16].copy_from_slice(&target_px);
                for y in 0..height {
                    let row = &mut dst.data[y * dst.stride..y * dst.stride + row_bytes];
                    let mut chunks16 = row.chunks_exact_mut(16);
                    for c in &mut chunks16 {
                        c.copy_from_slice(&quad);
                    }
                    for px_chunk in chunks16.into_remainder().chunks_exact_mut(4) {
                        px_chunk.copy_from_slice(&target_px);
                    }
                }
                return Ok(DecodedTileInfo {
                    width,
                    height,
                    mode,
                    has_alpha,
                    compressed,
                });
            }
            TileMode::BiLevel => {
                let mut lut = [0u32; 2];
                lut[0] = Self::read_color(src, &mut pos, channels)?;
                lut[1] = Self::read_color(src, &mut pos, channels)?;
                let idx_bytes = count.div_ceil(8);
                let stream =
                    Self::extract_payload(&mut self.decomp_buf, &src[pos..], idx_bytes, compressed)?;

                let full_bytes = count >> 3;
                let dst_full = &mut self.pixels[..full_bytes * 8];
                for (&b, out8) in stream[..full_bytes].iter().zip(dst_full.chunks_exact_mut(8)) {
                    out8[0] = lut[(b & 1) as usize];
                    out8[1] = lut[((b >> 1) & 1) as usize];
                    out8[2] = lut[((b >> 2) & 1) as usize];
                    out8[3] = lut[((b >> 3) & 1) as usize];
                    out8[4] = lut[((b >> 4) & 1) as usize];
                    out8[5] = lut[((b >> 5) & 1) as usize];
                    out8[6] = lut[((b >> 6) & 1) as usize];
                    out8[7] = lut[((b >> 7) & 1) as usize];
                }
                let tail = count & 7;
                if tail != 0 {
                    let b = stream[full_bytes];
                    let base = full_bytes * 8;
                    for bit in 0..tail {
                        self.pixels[base + bit] = lut[((b >> bit) & 1) as usize];
                    }
                }
            }
            TileMode::Palette4 => {
                let (lut, pal_len) = Self::read_palette::<4>(src, &mut pos, channels, 3, 4)?;
                let idx_bytes = count.div_ceil(4);
                let stream =
                    Self::extract_payload(&mut self.decomp_buf, &src[pos..], idx_bytes, compressed)?;

                if pal_len == 4 {
                    let full_bytes = count >> 2;
                    let dst_full = &mut self.pixels[..full_bytes * 4];
                    for (&b, out4) in stream[..full_bytes].iter().zip(dst_full.chunks_exact_mut(4)) {
                        out4[0] = lut[(b & 0x03) as usize];
                        out4[1] = lut[((b >> 2) & 0x03) as usize];
                        out4[2] = lut[((b >> 4) & 0x03) as usize];
                        out4[3] = lut[((b >> 6) & 0x03) as usize];
                    }
                    let tail = count & 3;
                    if tail != 0 {
                        let b = stream[full_bytes];
                        let base = full_bytes * 4;
                        for k in 0..tail {
                            self.pixels[base + k] = lut[((b >> (k * 2)) & 0x03) as usize];
                        }
                    }
                } else {
                    for (i, dst_px) in self.pixels[..count].iter_mut().enumerate() {
                        let idx = ((stream[i >> 2] >> ((i & 3) * 2)) & 0x03) as usize;
                        if idx >= pal_len {
                            return Err(DecodeError::InvalidPaletteIndex);
                        }
                        *dst_px = lut[idx];
                    }
                }
            }
            TileMode::Palette16 => {
                let (lut, pal_len) = Self::read_palette::<16>(src, &mut pos, channels, 5, 16)?;
                let idx_bytes = count.div_ceil(2);
                let stream =
                    Self::extract_payload(&mut self.decomp_buf, &src[pos..], idx_bytes, compressed)?;

                if pal_len == 16 {
                    let pairs = count >> 1;
                    let dst_full = &mut self.pixels[..pairs * 2];
                    for (&b, out2) in stream[..pairs].iter().zip(dst_full.chunks_exact_mut(2)) {
                        out2[0] = lut[(b & 0x0F) as usize];
                        out2[1] = lut[(b >> 4) as usize];
                    }
                    if (count & 1) != 0 {
                        self.pixels[pairs * 2] = lut[(stream[pairs] & 0x0F) as usize];
                    }
                } else {
                    for (i, dst_px) in self.pixels[..count].iter_mut().enumerate() {
                        let idx = ((stream[i >> 1] >> ((i & 1) * 4)) & 0x0F) as usize;
                        if idx >= pal_len {
                            return Err(DecodeError::InvalidPaletteIndex);
                        }
                        *dst_px = lut[idx];
                    }
                }
            }
            TileMode::Palette256 => {
                let (lut, pal_len) = Self::read_palette::<256>(src, &mut pos, channels, 17, 256)?;
                let stream =
                    Self::extract_payload(&mut self.decomp_buf, &src[pos..], count, compressed)?;

                if pal_len == 256 {
                    for (dst_px, &idx_u8) in self.pixels[..count].iter_mut().zip(&stream[..count]) {
                        *dst_px = lut[idx_u8 as usize];
                    }
                } else {
                    for (dst_px, &idx_u8) in self.pixels[..count].iter_mut().zip(&stream[..count]) {
                        let idx = idx_u8 as usize;
                        if idx >= pal_len {
                            return Err(DecodeError::InvalidPaletteIndex);
                        }
                        *dst_px = lut[idx];
                    }
                }
            }
            TileMode::QoiLz4 => {
                let qoi_slice = if compressed {
                    if src.len() < pos + 2 {
                        return Err(DecodeError::UnexpectedEof);
                    }
                    let uncomp_len = u16::from_le_bytes([src[pos], src[pos + 1]]) as usize;
                    if uncomp_len > count * 5 {
                        return Err(DecodeError::PayloadTooLarge);
                    }
                    pos += 2;
                    Self::extract_payload(&mut self.decomp_buf, &src[pos..], uncomp_len, true)?
                } else {
                    if src.len() - pos > count * 5 {
                        return Err(DecodeError::PayloadTooLarge);
                    }
                    &src[pos..]
                };
                Self::decode_qoi_into(qoi_slice, &mut self.pixels[..count], has_alpha)?;
            }
            TileMode::Raw => {
                if compressed || src.len() < pos + count * channels {
                    return Err(DecodeError::UnexpectedEof);
                }
                for dst_px in &mut self.pixels[..count] {
                    *dst_px = Self::read_color(src, &mut pos, channels)?;
                }
            }
        }

        #[cfg(feature = "simd")]
        crate::simd::blit_to_target(&self.pixels[..count], width, height, dst);
        #[cfg(not(feature = "simd"))]
        blit_to_target_scalar(&self.pixels[..count], width, height, dst);

        Ok(DecodedTileInfo {
            width,
            height,
            mode,
            has_alpha,
            compressed,
        })
    }

    #[inline]
    fn read_color(src: &[u8], pos: &mut usize, channels: usize) -> Result<u32, DecodeError> {
        if src.len() < *pos + channels {
            return Err(DecodeError::UnexpectedEof);
        }
        let r = src[*pos];
        let g = src[*pos + 1];
        let b = src[*pos + 2];
        let a = if channels == 4 { src[*pos + 3] } else { 0xFF };
        *pos += channels;
        Ok(pack_rgba(r, g, b, a))
    }

    fn read_palette<const CAP: usize>(
        src: &[u8],
        pos: &mut usize,
        channels: usize,
        min_len: usize,
        max_len: usize,
    ) -> Result<([u32; CAP], usize), DecodeError> {
        if src.len() <= *pos {
            return Err(DecodeError::UnexpectedEof);
        }
        let len = (src[*pos] as usize) + 1;
        *pos += 1;
        if !(min_len..=max_len).contains(&len) {
            return Err(DecodeError::InvalidPaletteCount);
        }
        let mut lut = [0u32; CAP];
        for slot in lut.iter_mut().take(len) {
            *slot = Self::read_color(src, pos, channels)?;
        }
        Ok((lut, len))
    }

    fn extract_payload<'a>(
        decomp_buf: &'a mut [u8],
        payload: &'a [u8],
        expected_len: usize,
        compressed: bool,
    ) -> Result<&'a [u8], DecodeError> {
        if expected_len > decomp_buf.len() {
            return Err(DecodeError::PayloadTooLarge);
        }
        if compressed {
            let written = decompress_into(payload, &mut decomp_buf[..expected_len])
                .map_err(|_| DecodeError::Lz4DecompressFailed)?;
            if written != expected_len {
                return Err(DecodeError::Lz4DecompressFailed);
            }
            Ok(&decomp_buf[..expected_len])
        } else {
            if payload.len() < expected_len {
                return Err(DecodeError::UnexpectedEof);
            }
            Ok(&payload[..expected_len])
        }
    }

    fn decode_qoi_into(
        qoi: &[u8],
        out_pixels: &mut [u32],
        has_alpha: bool,
    ) -> Result<(), DecodeError> {
        let mut prev = [0u8, 0u8, 0u8, 255u8];
        let mut prev_px = pack_rgba(0, 0, 0, 255);
        let mut index = [0u32; 64];
        let mut rp = 0usize;
        let mut wp = 0usize;
        let total = out_pixels.len();

        while wp < total {
            if rp >= qoi.len() {
                return Err(DecodeError::CorruptQoiStream);
            }
            let b0 = qoi[rp];
            rp += 1;

            if b0 == 0xFE {
                if rp + 3 > qoi.len() {
                    return Err(DecodeError::CorruptQoiStream);
                }
                prev[0] = qoi[rp];
                prev[1] = qoi[rp + 1];
                prev[2] = qoi[rp + 2];
                rp += 3;
                prev_px = pack_rgba(prev[0], prev[1], prev[2], prev[3]);
                index[qoi_hash(prev[0], prev[1], prev[2], prev[3])] = prev_px;
                out_pixels[wp] = prev_px;
                wp += 1;
            } else if b0 == 0xFF {
                if !has_alpha || rp + 4 > qoi.len() {
                    return Err(DecodeError::CorruptQoiStream);
                }
                prev[0] = qoi[rp];
                prev[1] = qoi[rp + 1];
                prev[2] = qoi[rp + 2];
                prev[3] = qoi[rp + 3];
                rp += 4;
                prev_px = pack_rgba(prev[0], prev[1], prev[2], prev[3]);
                index[qoi_hash(prev[0], prev[1], prev[2], prev[3])] = prev_px;
                out_pixels[wp] = prev_px;
                wp += 1;
            } else {
                match b0 & 0xC0 {
                    0x00 => {
                        let px = index[(b0 & 0x3F) as usize];
                        // When has_alpha == false, valid streams never hit uninitialized 0x00000000 slots.
                        if !has_alpha && (px >> 24) != 0xFF {
                            return Err(DecodeError::CorruptQoiStream);
                        }
                        prev_px = px;
                        prev = unpack_rgba(px);
                        out_pixels[wp] = px;
                        wp += 1;
                    }
                    0x40 => {
                        prev[0] = prev[0].wrapping_add(((b0 >> 4) & 0x03).wrapping_sub(2));
                        prev[1] = prev[1].wrapping_add(((b0 >> 2) & 0x03).wrapping_sub(2));
                        prev[2] = prev[2].wrapping_add((b0 & 0x03).wrapping_sub(2));
                        prev_px = pack_rgba(prev[0], prev[1], prev[2], prev[3]);
                        index[qoi_hash(prev[0], prev[1], prev[2], prev[3])] = prev_px;
                        out_pixels[wp] = prev_px;
                        wp += 1;
                    }
                    0x80 => {
                        if rp >= qoi.len() {
                            return Err(DecodeError::CorruptQoiStream);
                        }
                        let b1 = qoi[rp];
                        rp += 1;
                        let dg = (b0 & 0x3F).wrapping_sub(32);
                        prev[0] = prev[0]
                            .wrapping_add(dg.wrapping_add(((b1 >> 4) & 0x0F).wrapping_sub(8)));
                        prev[1] = prev[1].wrapping_add(dg);
                        prev[2] =
                            prev[2].wrapping_add(dg.wrapping_add((b1 & 0x0F).wrapping_sub(8)));
                        prev_px = pack_rgba(prev[0], prev[1], prev[2], prev[3]);
                        index[qoi_hash(prev[0], prev[1], prev[2], prev[3])] = prev_px;
                        out_pixels[wp] = prev_px;
                        wp += 1;
                    }
                    0xC0 => {
                        let run_m1 = b0 & 0x3F;
                        if run_m1 >= 62 {
                            return Err(DecodeError::CorruptQoiStream);
                        }
                        let run_len = (run_m1 as usize) + 1;
                        if wp + run_len > total {
                            return Err(DecodeError::CorruptQoiStream);
                        }
                        out_pixels[wp..wp + run_len].fill(prev_px);
                        wp += run_len;
                    }
                    _ => unreachable!(),
                }
            }
        }
        Ok(())
    }
}

#[cfg_attr(feature = "simd", allow(dead_code))]
pub(crate) fn blit_to_target_scalar(
    pixels: &[u32],
    width: usize,
    height: usize,
    dst: &mut TileMut<'_>,
) {
    let row_bytes = width * 4;
    let mut src_idx = 0usize;
    match dst.format {
        PixelFormat::Rgba8 => {
            for y in 0..height {
                let dst_row = &mut dst.data[y * dst.stride..y * dst.stride + row_bytes];
                for chunk in dst_row.chunks_exact_mut(4) {
                    chunk.copy_from_slice(&unpack_rgba(pixels[src_idx]));
                    src_idx += 1;
                }
            }
        }
        PixelFormat::Rgbx8 => {
            for y in 0..height {
                let dst_row = &mut dst.data[y * dst.stride..y * dst.stride + row_bytes];
                for chunk in dst_row.chunks_exact_mut(4) {
                    let [r, g, b, _] = unpack_rgba(pixels[src_idx]);
                    src_idx += 1;
                    chunk.copy_from_slice(&[r, g, b, 0xFF]);
                }
            }
        }
        PixelFormat::Bgra8 => {
            for y in 0..height {
                let dst_row = &mut dst.data[y * dst.stride..y * dst.stride + row_bytes];
                for chunk in dst_row.chunks_exact_mut(4) {
                    let [r, g, b, a] = unpack_rgba(pixels[src_idx]);
                    src_idx += 1;
                    chunk.copy_from_slice(&[b, g, r, a]);
                }
            }
        }
        PixelFormat::Bgrx8 => {
            for y in 0..height {
                let dst_row = &mut dst.data[y * dst.stride..y * dst.stride + row_bytes];
                for chunk in dst_row.chunks_exact_mut(4) {
                    let [r, g, b, _] = unpack_rgba(pixels[src_idx]);
                    src_idx += 1;
                    chunk.copy_from_slice(&[b, g, r, 0xFF]);
                }
            }
        }
    }
}
