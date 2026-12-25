use alloc::{vec, vec::Vec};
use lz4_flex::block::decompress_into;

use crate::{
    DecodeError, DecodedTileInfo, FLAG_COMPRESSED, FLAG_HAS_ALPHA, FLAG_IS_64X64, MAX_TILE_DIM,
    MAX_TILE_PIXELS, PixelFormat, TileMode, TileMut, pack_rgba, pack_target_px, qoi_hash,
    unpack_rgba,
};

const MAX_DECOMP_BUF_LEN: usize = u16::MAX as usize;

pub struct TileDecoder {
    decomp_buf: Vec<u8>,
}

impl Default for TileDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl TileDecoder {
    pub fn new() -> Self {
        Self {
            decomp_buf: vec![0u8; MAX_DECOMP_BUF_LEN.max(MAX_TILE_PIXELS * 4)],
        }
    }

    /// Safely decodes untrusted bitstream bytes directly into `dst` in a single pass with zero
    /// intermediate full-tile pixel buffer; malformed inputs return `Err` and never panic.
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
        let dst_fmt = dst.format;
        let dst_stride = dst.stride;

        match mode {
            TileMode::Solid => {
                if compressed {
                    return Err(DecodeError::InvalidMode(flags));
                }
                let px_u32 = Self::read_target_color(src, &mut pos, channels, dst_fmt)?;
                let target_px = px_u32.to_le_bytes();
                let mut quad = [0u8; 16];
                quad[0..4].copy_from_slice(&target_px);
                quad[4..8].copy_from_slice(&target_px);
                quad[8..12].copy_from_slice(&target_px);
                quad[12..16].copy_from_slice(&target_px);
                let (row0, rest) = dst.data.split_at_mut(dst_stride.min(dst.data.len()));
                let row0_px = &mut row0[..row_bytes];
                let (chunks16, rem16) = row0_px.as_chunks_mut::<16>();
                for c in chunks16 {
                    *c = quad;
                }
                for px_chunk in rem16.as_chunks_mut::<4>().0 {
                    *px_chunk = target_px;
                }
                for y in 1..height {
                    let off = (y - 1) * dst_stride;
                    rest[off..off + row_bytes].copy_from_slice(row0_px);
                }
            }
            TileMode::BiLevel => {
                let mut lut = [0u32; 2];
                lut[0] = Self::read_target_color(src, &mut pos, channels, dst_fmt)?;
                lut[1] = Self::read_target_color(src, &mut pos, channels, dst_fmt)?;
                let idx_bytes = count.div_ceil(8);
                let stream = Self::extract_payload(
                    &mut self.decomp_buf,
                    &src[pos..],
                    idx_bytes,
                    compressed,
                )?;
                if width.is_multiple_of(8) {
                    let src_row_bytes = width >> 3;
                    for y in 0..height {
                        let s_row = &stream[y * src_row_bytes..(y + 1) * src_row_bytes];
                        let d_row = &mut dst.data[y * dst_stride..y * dst_stride + row_bytes];
                        #[cfg(feature = "simd")]
                        crate::simd::unpack_bilevel_row(s_row, &lut, d_row);
                        #[cfg(not(feature = "simd"))]
                        unpack_bilevel_row_scalar(s_row, &lut, d_row);
                    }
                } else {
                    let mut p = 0usize;
                    for y in 0..height {
                        let d_row = &mut dst.data[y * dst_stride..y * dst_stride + row_bytes];
                        for chunk in d_row.as_chunks_mut::<4>().0 {
                            let bit = (stream[p >> 3] >> (p & 7)) & 1;
                            *chunk = lut[bit as usize].to_le_bytes();
                            p += 1;
                        }
                    }
                }
            }
            TileMode::Palette4 => {
                let (lut, pal_len) =
                    Self::read_target_palette::<4>(src, &mut pos, channels, 3, 4, dst_fmt)?;
                let idx_bytes = count.div_ceil(4);
                let stream = Self::extract_payload(
                    &mut self.decomp_buf,
                    &src[pos..],
                    idx_bytes,
                    compressed,
                )?;
                if pal_len < 4 {
                    validate_palette4_indices(stream, count, pal_len)?;
                }
                if width.is_multiple_of(4) {
                    let src_row_bytes = width >> 2;
                    for y in 0..height {
                        let s_row = &stream[y * src_row_bytes..(y + 1) * src_row_bytes];
                        let d_row = &mut dst.data[y * dst_stride..y * dst_stride + row_bytes];
                        #[cfg(feature = "simd")]
                        crate::simd::unpack_palette4_row(s_row, &lut, d_row);
                        #[cfg(not(feature = "simd"))]
                        unpack_palette4_row_scalar(s_row, &lut, d_row);
                    }
                } else {
                    let mut p = 0usize;
                    for y in 0..height {
                        let d_row = &mut dst.data[y * dst_stride..y * dst_stride + row_bytes];
                        for chunk in d_row.as_chunks_mut::<4>().0 {
                            let idx = ((stream[p >> 2] >> ((p & 3) * 2)) & 0x03) as usize;
                            *chunk = lut[idx].to_le_bytes();
                            p += 1;
                        }
                    }
                }
            }
            TileMode::Palette16 => {
                let (lut, pal_len) =
                    Self::read_target_palette::<16>(src, &mut pos, channels, 5, 16, dst_fmt)?;
                let idx_bytes = count.div_ceil(2);
                let stream = Self::extract_payload(
                    &mut self.decomp_buf,
                    &src[pos..],
                    idx_bytes,
                    compressed,
                )?;
                if pal_len < 16 {
                    validate_palette16_indices(stream, count, pal_len)?;
                }
                if width.is_multiple_of(2) {
                    let src_row_bytes = width >> 1;
                    for y in 0..height {
                        let s_row = &stream[y * src_row_bytes..(y + 1) * src_row_bytes];
                        let d_row = &mut dst.data[y * dst_stride..y * dst_stride + row_bytes];
                        #[cfg(feature = "simd")]
                        crate::simd::unpack_palette16_row(s_row, &lut, d_row);
                        #[cfg(not(feature = "simd"))]
                        unpack_palette16_row_scalar(s_row, &lut, d_row);
                    }
                } else {
                    let mut p = 0usize;
                    for y in 0..height {
                        let d_row = &mut dst.data[y * dst_stride..y * dst_stride + row_bytes];
                        for chunk in d_row.as_chunks_mut::<4>().0 {
                            let idx = ((stream[p >> 1] >> ((p & 1) * 4)) & 0x0F) as usize;
                            *chunk = lut[idx].to_le_bytes();
                            p += 1;
                        }
                    }
                }
            }
            TileMode::Palette256 => {
                let (lut, pal_len) =
                    Self::read_target_palette::<256>(src, &mut pos, channels, 17, 256, dst_fmt)?;
                let stream =
                    Self::extract_payload(&mut self.decomp_buf, &src[pos..], count, compressed)?;
                if pal_len < 256 {
                    let limit = pal_len as u8;
                    if stream[..count].iter().any(|&idx| idx >= limit) {
                        return Err(DecodeError::InvalidPaletteIndex);
                    }
                }
                for y in 0..height {
                    let s_row = &stream[y * width..(y + 1) * width];
                    let d_row = &mut dst.data[y * dst_stride..y * dst_stride + row_bytes];
                    for (chunk, &idx) in d_row.as_chunks_mut::<4>().0.iter_mut().zip(s_row) {
                        *chunk = lut[idx as usize].to_le_bytes();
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
                Self::decode_qoi_direct(qoi_slice, width, height, dst, has_alpha)?;
            }
            TileMode::Raw => {
                let raw_len = count * channels;
                let stream = Self::extract_payload(
                    &mut self.decomp_buf,
                    &src[pos..],
                    raw_len,
                    compressed,
                )?;
                if channels == 4 {
                    let src_row_bytes = width * 4;
                    if dst_fmt == PixelFormat::Rgba8 {
                        for y in 0..height {
                            let s_off = y * src_row_bytes;
                            let d_off = y * dst_stride;
                            dst.data[d_off..d_off + row_bytes]
                                .copy_from_slice(&stream[s_off..s_off + src_row_bytes]);
                        }
                    } else {
                        for y in 0..height {
                            let s_off = y * src_row_bytes;
                            let s_row = &stream[s_off..s_off + src_row_bytes];
                            let d_row = &mut dst.data[y * dst_stride..y * dst_stride + row_bytes];
                            #[cfg(feature = "simd")]
                            crate::simd::swizzle_rgba_row_into(s_row, d_row, dst_fmt);
                            #[cfg(not(feature = "simd"))]
                            swizzle_rgba_row_scalar(s_row, d_row, dst_fmt);
                        }
                    }
                } else {
                    let src_row_bytes = width * 3;
                    for y in 0..height {
                        let s_off = y * src_row_bytes;
                        let s_row = &stream[s_off..s_off + src_row_bytes];
                        let d_row = &mut dst.data[y * dst_stride..y * dst_stride + row_bytes];
                        for (dst_px, rgb) in d_row
                            .as_chunks_mut::<4>()
                            .0
                            .iter_mut()
                            .zip(s_row.as_chunks::<3>().0)
                        {
                            *dst_px = match dst_fmt {
                                PixelFormat::Rgba8 | PixelFormat::Rgbx8 => {
                                    [rgb[0], rgb[1], rgb[2], 0xFF]
                                }
                                PixelFormat::Bgra8 | PixelFormat::Bgrx8 => {
                                    [rgb[2], rgb[1], rgb[0], 0xFF]
                                }
                            };
                        }
                    }
                }
            }
        }

        Ok(DecodedTileInfo {
            width,
            height,
            mode,
            has_alpha,
            compressed,
        })
    }

    #[inline]
    fn read_target_color(
        src: &[u8],
        pos: &mut usize,
        channels: usize,
        dst_fmt: PixelFormat,
    ) -> Result<u32, DecodeError> {
        if src.len() < *pos + channels {
            return Err(DecodeError::UnexpectedEof);
        }
        let r = src[*pos];
        let g = src[*pos + 1];
        let b = src[*pos + 2];
        let a = if channels == 4 { src[*pos + 3] } else { 0xFF };
        *pos += channels;
        Ok(pack_target_px(r, g, b, a, dst_fmt))
    }

    fn read_target_palette<const CAP: usize>(
        src: &[u8],
        pos: &mut usize,
        channels: usize,
        min_len: usize,
        max_len: usize,
        dst_fmt: PixelFormat,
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
            *slot = Self::read_target_color(src, pos, channels, dst_fmt)?;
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

    /// Decodes headerless QOI stream directly into `dst` row-by-row according to `dst.stride` and
    /// `dst.format`, maintaining canonical RGBA state for bit-exact hash/diff/luma parity.
    fn decode_qoi_direct(
        qoi: &[u8],
        width: usize,
        height: usize,
        dst: &mut TileMut<'_>,
        has_alpha: bool,
    ) -> Result<(), DecodeError> {
        let mut prev = [0u8, 0u8, 0u8, 255u8];
        let dst_fmt = dst.format;
        let dst_stride = dst.stride;
        let mut prev_out = pack_target_px(0, 0, 0, 255, dst_fmt).to_le_bytes();
        let mut index = [0u32; 64];
        let mut rp = 0usize;
        let mut run = 0usize;

        let total_pixels = width * height;
        let mut remaining_pixels = total_pixels;

        for y in 0..height {
            let d_row = &mut dst.data[y * dst_stride..y * dst_stride + width * 4];
            let row_px = d_row.as_chunks_mut::<4>().0;
            let mut x = 0usize;
            while x < width {
                if run > 0 {
                    let take = run.min(width - x);
                    row_px[x..x + take].fill(prev_out);
                    x += take;
                    run -= take;
                    remaining_pixels -= take;
                    continue;
                }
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
                    let canon = pack_rgba(prev[0], prev[1], prev[2], prev[3]);
                    index[qoi_hash(prev[0], prev[1], prev[2], prev[3])] = canon;
                    prev_out = pack_target_px(prev[0], prev[1], prev[2], prev[3], dst_fmt).to_le_bytes();
                    row_px[x] = prev_out;
                    x += 1;
                    remaining_pixels -= 1;
                } else if b0 == 0xFF {
                    if !has_alpha || rp + 4 > qoi.len() {
                        return Err(DecodeError::CorruptQoiStream);
                    }
                    prev[0] = qoi[rp];
                    prev[1] = qoi[rp + 1];
                    prev[2] = qoi[rp + 2];
                    prev[3] = qoi[rp + 3];
                    rp += 4;
                    let canon = pack_rgba(prev[0], prev[1], prev[2], prev[3]);
                    index[qoi_hash(prev[0], prev[1], prev[2], prev[3])] = canon;
                    prev_out = pack_target_px(prev[0], prev[1], prev[2], prev[3], dst_fmt).to_le_bytes();
                    row_px[x] = prev_out;
                    x += 1;
                    remaining_pixels -= 1;
                } else {
                    match b0 & 0xC0 {
                        0x00 => {
                            let canon = index[(b0 & 0x3F) as usize];
                            if !has_alpha && (canon >> 24) != 0xFF {
                                return Err(DecodeError::CorruptQoiStream);
                            }
                            prev = unpack_rgba(canon);
                            prev_out =
                                pack_target_px(prev[0], prev[1], prev[2], prev[3], dst_fmt)
                                    .to_le_bytes();
                            row_px[x] = prev_out;
                            x += 1;
                            remaining_pixels -= 1;
                        }
                        0x40 => {
                            prev[0] = prev[0].wrapping_add(((b0 >> 4) & 0x03).wrapping_sub(2));
                            prev[1] = prev[1].wrapping_add(((b0 >> 2) & 0x03).wrapping_sub(2));
                            prev[2] = prev[2].wrapping_add((b0 & 0x03).wrapping_sub(2));
                            let canon = pack_rgba(prev[0], prev[1], prev[2], prev[3]);
                            index[qoi_hash(prev[0], prev[1], prev[2], prev[3])] = canon;
                            prev_out =
                                pack_target_px(prev[0], prev[1], prev[2], prev[3], dst_fmt)
                                    .to_le_bytes();
                            row_px[x] = prev_out;
                            x += 1;
                            remaining_pixels -= 1;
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
                            prev[2] = prev[2]
                                .wrapping_add(dg.wrapping_add((b1 & 0x0F).wrapping_sub(8)));
                            let canon = pack_rgba(prev[0], prev[1], prev[2], prev[3]);
                            index[qoi_hash(prev[0], prev[1], prev[2], prev[3])] = canon;
                            prev_out =
                                pack_target_px(prev[0], prev[1], prev[2], prev[3], dst_fmt)
                                    .to_le_bytes();
                            row_px[x] = prev_out;
                            x += 1;
                            remaining_pixels -= 1;
                        }
                        0xC0 => {
                            let run_m1 = b0 & 0x3F;
                            if run_m1 >= 62 {
                                return Err(DecodeError::CorruptQoiStream);
                            }
                            let run_len = (run_m1 as usize) + 1;
                            if run_len > remaining_pixels {
                                return Err(DecodeError::CorruptQoiStream);
                            }
                            let take = run_len.min(width - x);
                            row_px[x..x + take].fill(prev_out);
                            x += take;
                            run = run_len - take;
                            remaining_pixels -= take;
                        }
                        _ => unreachable!(),
                    }
                }
            }
        }
        Ok(())
    }
}

#[inline]
fn validate_palette4_indices(
    stream: &[u8],
    count: usize,
    pal_len: usize,
) -> Result<(), DecodeError> {
    let limit = pal_len as u8;
    let full_bytes = count >> 2;
    for &b in &stream[..full_bytes] {
        if (b & 0x03) >= limit
            || ((b >> 2) & 0x03) >= limit
            || ((b >> 4) & 0x03) >= limit
            || ((b >> 6) & 0x03) >= limit
        {
            return Err(DecodeError::InvalidPaletteIndex);
        }
    }
    let tail = count & 3;
    if tail != 0 {
        let b = stream[full_bytes];
        for k in 0..tail {
            if ((b >> (k * 2)) & 0x03) >= limit {
                return Err(DecodeError::InvalidPaletteIndex);
            }
        }
    }
    Ok(())
}

#[inline]
fn validate_palette16_indices(
    stream: &[u8],
    count: usize,
    pal_len: usize,
) -> Result<(), DecodeError> {
    let limit = pal_len as u8;
    let full_bytes = count >> 1;
    for &b in &stream[..full_bytes] {
        if (b & 0x0F) >= limit || (b >> 4) >= limit {
            return Err(DecodeError::InvalidPaletteIndex);
        }
    }
    if (count & 1) != 0 && (stream[full_bytes] & 0x0F) >= limit {
        return Err(DecodeError::InvalidPaletteIndex);
    }
    Ok(())
}

#[cfg_attr(feature = "simd", allow(dead_code))]
#[inline]
pub(crate) fn unpack_bilevel_row_scalar(src: &[u8], lut: &[u32; 2], dst: &mut [u8]) {
    let l0 = lut[0].to_le_bytes();
    let l1 = lut[1].to_le_bytes();
    let out_px = dst.as_chunks_mut::<4>().0;
    for (&b, out8) in src.iter().zip(out_px.as_chunks_mut::<8>().0) {
        out8[0] = if (b & 1) != 0 { l1 } else { l0 };
        out8[1] = if (b & 2) != 0 { l1 } else { l0 };
        out8[2] = if (b & 4) != 0 { l1 } else { l0 };
        out8[3] = if (b & 8) != 0 { l1 } else { l0 };
        out8[4] = if (b & 16) != 0 { l1 } else { l0 };
        out8[5] = if (b & 32) != 0 { l1 } else { l0 };
        out8[6] = if (b & 64) != 0 { l1 } else { l0 };
        out8[7] = if (b & 128) != 0 { l1 } else { l0 };
    }
}

#[cfg_attr(feature = "simd", allow(dead_code))]
#[inline]
pub(crate) fn unpack_palette4_row_scalar(src: &[u8], lut: &[u32; 4], dst: &mut [u8]) {
    let out_px = dst.as_chunks_mut::<4>().0;
    for (&b, out4) in src.iter().zip(out_px.as_chunks_mut::<4>().0) {
        out4[0] = lut[(b & 0x03) as usize].to_le_bytes();
        out4[1] = lut[((b >> 2) & 0x03) as usize].to_le_bytes();
        out4[2] = lut[((b >> 4) & 0x03) as usize].to_le_bytes();
        out4[3] = lut[((b >> 6) & 0x03) as usize].to_le_bytes();
    }
}

#[cfg_attr(feature = "simd", allow(dead_code))]
#[inline]
pub(crate) fn unpack_palette16_row_scalar(src: &[u8], lut: &[u32; 16], dst: &mut [u8]) {
    let out_px = dst.as_chunks_mut::<4>().0;
    for (&b, out2) in src.iter().zip(out_px.as_chunks_mut::<2>().0) {
        out2[0] = lut[(b & 0x0F) as usize].to_le_bytes();
        out2[1] = lut[(b >> 4) as usize].to_le_bytes();
    }
}

#[cfg_attr(feature = "simd", allow(dead_code))]
#[inline]
pub(crate) fn swizzle_rgba_row_scalar(src: &[u8], dst: &mut [u8], dst_fmt: PixelFormat) {
    match dst_fmt {
        PixelFormat::Rgba8 => dst.copy_from_slice(src),
        PixelFormat::Rgbx8 => {
            for (d, s) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src.as_chunks::<4>().0) {
                *d = [s[0], s[1], s[2], 0xFF];
            }
        }
        PixelFormat::Bgra8 => {
            for (d, s) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src.as_chunks::<4>().0) {
                *d = [s[2], s[1], s[0], s[3]];
            }
        }
        PixelFormat::Bgrx8 => {
            for (d, s) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src.as_chunks::<4>().0) {
                *d = [s[2], s[1], s[0], 0xFF];
            }
        }
    }
}
