use alloc::{vec, vec::Vec};
use lz4_flex::block::{compress_into, get_maximum_output_size};

use crate::{
    EncodeError, FLAG_COMPRESSED, FLAG_HAS_ALPHA, FLAG_IS_64X64, MAX_TILE_DIM, MAX_TILE_PIXELS,
    PixelFormat, TileMode, TileView, VERSION_V1, pack_rgba, qoi_hash, unpack_rgba,
};

const MIN_LZ4_SAVINGS: usize = 4;

#[derive(Clone, Copy)]
struct HashSlot {
    color: u32,
    epoch: u32,
    index: u8,
}

pub struct TileEncoder {
    norm_pixels: Vec<u32>,
    indices: Vec<u8>,
    work_buf: Vec<u8>,
    lz4_buf: Vec<u8>,
    palette: [u32; 256],
    pal_counts: [u16; 256],
    table: [HashSlot; 512],
    epoch: u32,
    allow_raw_lz4: bool,
}

impl Default for TileEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl TileEncoder {
    pub fn new() -> Self {
        let max_qoi = MAX_TILE_PIXELS * 5;
        let max_lz4 = get_maximum_output_size(max_qoi);
        Self {
            norm_pixels: vec![0u32; MAX_TILE_PIXELS],
            indices: vec![0u8; MAX_TILE_PIXELS],
            work_buf: vec![0u8; max_qoi],
            lz4_buf: vec![0u8; max_lz4],
            palette: [0u32; 256],
            pal_counts: [0u16; 256],
            table: [HashSlot {
                color: 0,
                epoch: 0,
                index: 0,
            }; 512],
            epoch: 0,
            allow_raw_lz4: false,
        }
    }

    /// Enables opt-in LZ4 compression on `TileMode::Raw` tiles when QOI expands the pixel stream.
    /// Defaults to `false` for strict V1 wire compatibility.
    pub fn set_allow_raw_lz4(&mut self, allow: bool) {
        self.allow_raw_lz4 = allow;
    }

    /// Zeroizes all internal pixel scratch buffers (used when privacy blackout activates).
    pub fn clear_sensitive_buffers(&mut self) {
        self.norm_pixels.fill(0);
        self.indices.fill(0);
        self.work_buf.fill(0);
        self.lz4_buf.fill(0);
        self.palette.fill(0);
    }

    /// Encodes a single tile into `out` without hot-loop heap allocations, returning bytes appended.
    pub fn encode(&mut self, tile: &TileView<'_>, out: &mut Vec<u8>) -> Result<usize, EncodeError> {
        let (w, h) = (tile.width, tile.height);
        if w == 0 || h == 0 || w > MAX_TILE_DIM || h > MAX_TILE_DIM {
            return Err(EncodeError::InvalidDimensions {
                width: w,
                height: h,
            });
        }
        let row_bytes = w * 4;
        if tile.stride < row_bytes {
            return Err(EncodeError::SourceBufferTooSmall);
        }
        let needed = (h - 1)
            .checked_mul(tile.stride)
            .and_then(|v| v.checked_add(row_bytes))
            .ok_or(EncodeError::SourceBufferTooSmall)?;
        if tile.data.len() < needed {
            return Err(EncodeError::SourceBufferTooSmall);
        }

        let count = w * h;
        let start_len = out.len();

        #[cfg(feature = "simd")]
        let (has_alpha, is_solid, first_px) =
            crate::simd::normalize_and_probe(tile, &mut self.norm_pixels[..count]);
        #[cfg(not(feature = "simd"))]
        let (has_alpha, is_solid, first_px) =
            normalize_and_probe_scalar(tile, &mut self.norm_pixels[..count]);

        let channels = if has_alpha { 4 } else { 3 };

        if is_solid {
            Self::push_header(out, TileMode::Solid, has_alpha, false, w, h);
            let rgba = unpack_rgba(first_px);
            out.extend_from_slice(&rgba[..channels]);
            return Ok(out.len() - start_len);
        }

        if let Some(palette_len) = self.try_build_palette(count) {
            self.encode_palette_modes(out, count, palette_len, has_alpha, channels, w, h);
            return Ok(out.len() - start_len);
        }

        self.encode_qoi_or_raw(out, count, has_alpha, channels, w, h);
        Ok(out.len() - start_len)
    }

    fn next_epoch(&mut self) -> u32 {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            for slot in &mut self.table {
                slot.epoch = 0;
            }
            self.epoch = 1;
        }
        self.epoch
    }

    fn try_build_palette(&mut self, count: usize) -> Option<usize> {
        if count == 0 {
            return Some(0);
        }
        let epoch = self.next_epoch();
        let mut palette_len = 0usize;
        let mut prev_px = !self.norm_pixels[0];
        let mut prev_idx = 0u8;

        for (i, &px) in self.norm_pixels[..count].iter().enumerate() {
            if px == prev_px {
                self.indices[i] = prev_idx;
                self.pal_counts[prev_idx as usize] += 1;
                continue;
            }
            let mut pos = (px.wrapping_mul(0x9E37_79B9) >> 23) as usize;

            loop {
                let slot = self.table[pos];
                if slot.epoch == epoch {
                    if slot.color == px {
                        self.indices[i] = slot.index;
                        self.pal_counts[slot.index as usize] += 1;
                        prev_px = px;
                        prev_idx = slot.index;
                        break;
                    }
                    pos = (pos + 1) & 511;
                } else {
                    if palette_len == 256 {
                        return None;
                    }
                    let idx = palette_len as u8;
                    self.palette[palette_len] = px;
                    self.pal_counts[palette_len] = 1;
                    self.table[pos] = HashSlot {
                        color: px,
                        epoch,
                        index: idx,
                    };
                    self.indices[i] = idx;
                    prev_px = px;
                    prev_idx = idx;
                    palette_len += 1;
                    break;
                }
            }
        }
        if palette_len >= 2 {
            let mut order = [0u8; 256];
            for (i, slot) in order.iter_mut().take(palette_len).enumerate() {
                *slot = i as u8;
            }
            let counts = &self.pal_counts;
            order[..palette_len].sort_unstable_by(|&a, &b| {
                counts[b as usize]
                    .cmp(&counts[a as usize])
                    .then_with(|| a.cmp(&b))
            });
            let already_sorted = order[..palette_len]
                .iter()
                .enumerate()
                .all(|(new_idx, &old_idx)| new_idx == old_idx as usize);
            if !already_sorted {
                let mut new_palette = [0u32; 256];
                let mut remap = [0u8; 256];
                for (new_idx, &old_idx) in order[..palette_len].iter().enumerate() {
                    new_palette[new_idx] = self.palette[old_idx as usize];
                    remap[old_idx as usize] = new_idx as u8;
                }
                self.palette[..palette_len].copy_from_slice(&new_palette[..palette_len]);
                for idx in &mut self.indices[..count] {
                    *idx = remap[*idx as usize];
                }
            }
        }
        Some(palette_len)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_palette_modes(
        &mut self,
        out: &mut Vec<u8>,
        count: usize,
        palette_len: usize,
        has_alpha: bool,
        channels: usize,
        w: usize,
        h: usize,
    ) {
        let mode = match palette_len {
            0..=2 => TileMode::BiLevel,
            3..=4 => TileMode::Palette4,
            5..=16 => TileMode::Palette16,
            _ => TileMode::Palette256,
        };

        let header_pos = out.len();
        Self::push_header(out, mode, has_alpha, false, w, h);

        if mode != TileMode::BiLevel {
            out.push((palette_len - 1) as u8);
        }

        let emit_colors = if mode == TileMode::BiLevel {
            2
        } else {
            palette_len
        };
        for &pal_px in self.palette.iter().take(emit_colors) {
            let rgba = unpack_rgba(pal_px);
            out.extend_from_slice(&rgba[..channels]);
        }

        let (raw_indices, packed_len) = match mode {
            TileMode::BiLevel => {
                let mut wp = 0usize;
                let (chunks, rem) = self.indices[..count].as_chunks::<8>();
                for c in chunks {
                    self.work_buf[wp] = (c[0] & 1)
                        | ((c[1] & 1) << 1)
                        | ((c[2] & 1) << 2)
                        | ((c[3] & 1) << 3)
                        | ((c[4] & 1) << 4)
                        | ((c[5] & 1) << 5)
                        | ((c[6] & 1) << 6)
                        | ((c[7] & 1) << 7);
                    wp += 1;
                }
                if !rem.is_empty() {
                    let mut byte = 0u8;
                    for (bit, &idx) in rem.iter().enumerate() {
                        byte |= (idx & 1) << bit;
                    }
                    self.work_buf[wp] = byte;
                    wp += 1;
                }
                (&self.work_buf[..wp], wp)
            }
            TileMode::Palette4 => {
                let mut wp = 0usize;
                let (chunks, rem) = self.indices[..count].as_chunks::<4>();
                for c in chunks {
                    self.work_buf[wp] = (c[0] & 0x03)
                        | ((c[1] & 0x03) << 2)
                        | ((c[2] & 0x03) << 4)
                        | ((c[3] & 0x03) << 6);
                    wp += 1;
                }
                if !rem.is_empty() {
                    let mut byte = 0u8;
                    for (i, &idx) in rem.iter().enumerate() {
                        byte |= (idx & 0x03) << (i * 2);
                    }
                    self.work_buf[wp] = byte;
                    wp += 1;
                }
                (&self.work_buf[..wp], wp)
            }
            TileMode::Palette16 => {
                let mut wp = 0usize;
                let (chunks, rem) = self.indices[..count].as_chunks::<2>();
                for c in chunks {
                    self.work_buf[wp] = (c[0] & 0x0F) | ((c[1] & 0x0F) << 4);
                    wp += 1;
                }
                if !rem.is_empty() {
                    self.work_buf[wp] = rem[0] & 0x0F;
                    wp += 1;
                }
                (&self.work_buf[..wp], wp)
            }
            TileMode::Palette256 => (&self.indices[..count], count),
            _ => unreachable!(),
        };

        if packed_len >= 24
            && let Ok(comp_len) = compress_into(raw_indices, &mut self.lz4_buf)
            && comp_len + MIN_LZ4_SAVINGS <= packed_len
        {
            out[header_pos] |= FLAG_COMPRESSED;
            out.extend_from_slice(&self.lz4_buf[..comp_len]);
            return;
        }
        out.extend_from_slice(raw_indices);
    }

    fn encode_qoi_or_raw(
        &mut self,
        out: &mut Vec<u8>,
        count: usize,
        has_alpha: bool,
        channels: usize,
        w: usize,
        h: usize,
    ) {
        let qoi_len = self.build_qoi_stream(count, has_alpha);
        let raw_byte_len = count * channels;

        let maybe_comp = if qoi_len >= 24 && qoi_len <= u16::MAX as usize {
            compress_into(&self.work_buf[..qoi_len], &mut self.lz4_buf).ok()
        } else {
            None
        };

        let use_lz4 = maybe_comp.is_some_and(|c_len| c_len + 2 + MIN_LZ4_SAVINGS <= qoi_len);
        let best_qoi_wire_len = if use_lz4 {
            maybe_comp.unwrap_or(qoi_len) + 2
        } else {
            qoi_len
        };

        if best_qoi_wire_len >= raw_byte_len {
            let dst = &mut self.work_buf[..raw_byte_len];
            if channels == 4 {
                for (chunk, &px) in dst
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(&self.norm_pixels[..count])
                {
                    *chunk = unpack_rgba(px);
                }
            } else {
                for (chunk, &px) in dst
                    .as_chunks_mut::<3>()
                    .0
                    .iter_mut()
                    .zip(&self.norm_pixels[..count])
                {
                    let [r, g, b, _] = unpack_rgba(px);
                    *chunk = [r, g, b];
                }
            }
            if self.allow_raw_lz4
                && raw_byte_len >= 24
                && let Ok(raw_comp_len) =
                    compress_into(&self.work_buf[..raw_byte_len], &mut self.lz4_buf)
                && raw_comp_len + MIN_LZ4_SAVINGS <= raw_byte_len
            {
                out.reserve(3 + raw_comp_len);
                Self::push_header(out, TileMode::Raw, has_alpha, true, w, h);
                out.extend_from_slice(&self.lz4_buf[..raw_comp_len]);
                return;
            }
            out.reserve(3 + raw_byte_len);
            Self::push_header(out, TileMode::Raw, has_alpha, false, w, h);
            out.extend_from_slice(&self.work_buf[..raw_byte_len]);
            return;
        }

        out.reserve(5 + best_qoi_wire_len);
        Self::push_header(out, TileMode::QoiLz4, has_alpha, use_lz4, w, h);
        if use_lz4 && let Some(c_len) = maybe_comp {
            out.extend_from_slice(&(qoi_len as u16).to_le_bytes());
            out.extend_from_slice(&self.lz4_buf[..c_len]);
        } else {
            out.extend_from_slice(&self.work_buf[..qoi_len]);
        }
    }

    fn build_qoi_stream(&mut self, count: usize, has_alpha: bool) -> usize {
        let mut prev = pack_rgba(0, 0, 0, 255);
        let mut prev_rgba = [0u8, 0, 0, 255];
        let mut index = [0u32; 64];
        let mut run = 0u8;
        let mut wp = 0usize;

        for &px in &self.norm_pixels[..count] {
            if px == prev {
                run += 1;
                if run == 62 {
                    self.work_buf[wp] = 0xC0 | (run - 1);
                    wp += 1;
                    run = 0;
                }
                continue;
            }

            if run > 0 {
                self.work_buf[wp] = 0xC0 | (run - 1);
                wp += 1;
                run = 0;
            }

            let [r, g, b, a] = unpack_rgba(px);
            let hash = qoi_hash(r, g, b, a);

            if index[hash] == px {
                self.work_buf[wp] = hash as u8;
                wp += 1;
                prev = px;
                prev_rgba = [r, g, b, a];
                continue;
            }

            index[hash] = px;
            let [pr, pg, pb, pa] = prev_rgba;

            if !has_alpha || a == pa {
                let dr = r.wrapping_sub(pr);
                let dg = g.wrapping_sub(pg);
                let db = b.wrapping_sub(pb);

                let dr_bi = dr.wrapping_add(2);
                let dg_bi = dg.wrapping_add(2);
                let db_bi = db.wrapping_add(2);

                if dr_bi < 4 && dg_bi < 4 && db_bi < 4 {
                    self.work_buf[wp] = 0x40 | (dr_bi << 4) | (dg_bi << 2) | db_bi;
                    wp += 1;
                } else {
                    let dg_luma = dg.wrapping_add(32);
                    let dr_dg = dr.wrapping_sub(dg).wrapping_add(8);
                    let db_dg = db.wrapping_sub(dg).wrapping_add(8);

                    if dg_luma < 64 && dr_dg < 16 && db_dg < 16 {
                        self.work_buf[wp] = 0x80 | dg_luma;
                        self.work_buf[wp + 1] = (dr_dg << 4) | db_dg;
                        wp += 2;
                    } else {
                        self.work_buf[wp] = 0xFE;
                        self.work_buf[wp + 1] = r;
                        self.work_buf[wp + 2] = g;
                        self.work_buf[wp + 3] = b;
                        wp += 4;
                    }
                }
            } else {
                self.work_buf[wp] = 0xFF;
                self.work_buf[wp + 1] = r;
                self.work_buf[wp + 2] = g;
                self.work_buf[wp + 3] = b;
                self.work_buf[wp + 4] = a;
                wp += 5;
            }
            prev = px;
            prev_rgba = [r, g, b, a];
        }

        if run > 0 {
            self.work_buf[wp] = 0xC0 | (run - 1);
            wp += 1;
        }
        wp
    }

    #[inline]
    fn push_header(
        out: &mut Vec<u8>,
        mode: TileMode,
        has_alpha: bool,
        compressed: bool,
        w: usize,
        h: usize,
    ) {
        let mut flags = VERSION_V1 | ((mode as u8) << 3);
        if has_alpha {
            flags |= FLAG_HAS_ALPHA;
        }
        if compressed {
            flags |= FLAG_COMPRESSED;
        }
        if w == 64 && h == 64 {
            flags |= FLAG_IS_64X64;
            out.push(flags);
        } else {
            out.push(flags);
            out.push((w - 1) as u8);
            out.push((h - 1) as u8);
        }
    }
}

/// Scalar cross-format normalization + read-only solid fast probe + alpha probe.
/// Assumes `tile` dimensions and buffer bounds have already been validated and `dst.len() >= tile.width * tile.height`.
#[cfg_attr(feature = "simd", allow(dead_code))]
pub(crate) fn normalize_and_probe_scalar(tile: &TileView<'_>, dst: &mut [u32]) -> (bool, bool, u32) {
    let w = tile.width;
    let first_raw = &tile.data[..4];
    let (fr, fg, fb, fa) = match tile.format {
        PixelFormat::Rgba8 => (first_raw[0], first_raw[1], first_raw[2], first_raw[3]),
        PixelFormat::Bgra8 => (first_raw[2], first_raw[1], first_raw[0], first_raw[3]),
        PixelFormat::Rgbx8 => (first_raw[0], first_raw[1], first_raw[2], 0xFF),
        PixelFormat::Bgrx8 => (first_raw[2], first_raw[1], first_raw[0], 0xFF),
    };
    let first_px = pack_rgba(fr, fg, fb, fa);
    let force_opaque = matches!(tile.format, PixelFormat::Rgbx8 | PixelFormat::Bgrx8);
    let raw_match = [first_raw[0], first_raw[1], first_raw[2], first_raw[3]];

    // Read-only solid pre-probe: avoids writing `norm_pixels` for uniform tiles (40%+ of desktop).
    let mut first_diff_row: Option<usize> = None;
    'probe: for y in 0..tile.height {
        let row = &tile.data[y * tile.stride..y * tile.stride + w * 4];
        if force_opaque {
            for chunk in row.as_chunks::<4>().0 {
                if chunk[0] != raw_match[0] || chunk[1] != raw_match[1] || chunk[2] != raw_match[2]
                {
                    first_diff_row = Some(y);
                    break 'probe;
                }
            }
        } else {
            for chunk in row.as_chunks::<4>().0 {
                if *chunk != raw_match {
                    first_diff_row = Some(y);
                    break 'probe;
                }
            }
        }
    }

    let Some(y_diff) = first_diff_row else {
        return (fa != 0xFF, true, first_px);
    };

    dst[..y_diff * w].fill(first_px);
    let mut alpha_mask = fa;
    let mut dst_idx = y_diff * w;
    for y in y_diff..tile.height {
        let row = &tile.data[y * tile.stride..y * tile.stride + w * 4];
        for chunk in row.as_chunks::<4>().0 {
            let (r, g, b, a) = match tile.format {
                PixelFormat::Rgba8 => (chunk[0], chunk[1], chunk[2], chunk[3]),
                PixelFormat::Bgra8 => (chunk[2], chunk[1], chunk[0], chunk[3]),
                PixelFormat::Rgbx8 => (chunk[0], chunk[1], chunk[2], 0xFF),
                PixelFormat::Bgrx8 => (chunk[2], chunk[1], chunk[0], 0xFF),
            };
            alpha_mask &= a;
            dst[dst_idx] = pack_rgba(r, g, b, a);
            dst_idx += 1;
        }
    }
    (alpha_mask != 0xFF, false, first_px)
}
