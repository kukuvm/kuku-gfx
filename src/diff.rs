use crate::TileView;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampleMode {
    /// Scans 1/4 of rows per frame plus top and bottom boundary rows; 4 frames achieve 100% coverage.
    RotatingQuarter { phase: u8 },
    /// Exact row-by-row comparison across the full tile.
    Exact,
}

#[inline]
fn view_has_bounds(v: &TileView<'_>, row_bytes: usize) -> bool {
    if v.stride < row_bytes {
        return false;
    }
    let Some(needed) = (v.height - 1)
        .checked_mul(v.stride)
        .and_then(|o| o.checked_add(row_bytes))
    else {
        return false;
    };
    v.data.len() >= needed
}

#[inline]
fn rows_differ(prev: &TileView<'_>, curr: &TileView<'_>, y: usize, row_bytes: usize) -> bool {
    let p_off = y * prev.stride;
    let c_off = y * curr.stride;
    prev.data[p_off..p_off + row_bytes] != curr.data[c_off..c_off + row_bytes]
}

/// Detected whole-viewport vertical scroll shift suitable for `MoveRectOp` (`docs/34` §5.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScrollMoveMatch {
    /// Vertical pixel shift (`> 0`: content moved down; `< 0`: content moved up).
    pub dy: i32,
    pub src_y: u16,
    pub dst_y: u16,
    pub height: u16,
}

/// Detected 2D rigid window-drag translation suitable for `MoveRectOp` (`dx`, `dy` may be odd).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rect2dMoveMatch {
    pub dx: i32,
    pub dy: i32,
    pub src_x: u16,
    pub src_y: u16,
    pub dst_x: u16,
    pub dst_y: u16,
    pub width: u16,
    pub height: u16,
    pub matched_tiles: u16,
    pub coverage_pct: u8,
}

const MAX_SCROLL_HASH_ROWS: usize = 2160;
const MIN_SCROLL_SHIFT_PX: usize = 8;
const CORNER_TABLE_SIZE: usize = 2048;
const CORNER_TABLE_MASK: usize = CORNER_TABLE_SIZE - 1;
const CORNER_MAX_INSERT: usize = 512;
const CORNER_MAX_DIM_W: usize = 640;
const CORNER_MAX_DIM_H: usize = 480;
const CORNER_CURR_HALO_PX: usize = 96;
const CORNER_GRAD_THRESHOLD: u32 = 24;
const CORNER_RADIUS: usize = 7;

#[derive(Clone, Copy)]
struct CornerHashSlot {
    hash: u64,
    epoch: u32,
    x: u16,
    y: u16,
}

#[inline]
fn hash_row_fnv1a(row: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    // Sample every 16-byte stride across wide rows for O(W/16) cache-friendly hashing.
    let step = if row.len() > 256 { 16 } else { 4 };
    let mut i = 0usize;
    while i < row.len() {
        let b = row[i];
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
        if i + 1 < row.len() {
            h ^= row[i + 1] as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        if i + 2 < row.len() {
            h ^= row[i + 2] as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        i += step;
    }
    h
}

/// Reusable scratch buffers for zero-allocation scroll and 2D window-drag detection across frames.
pub struct ScrollScratch {
    prev_hashes: alloc::vec::Vec<u64>,
    curr_hashes: alloc::vec::Vec<u64>,
    corner_table: alloc::vec::Vec<CornerHashSlot>,
    corner_epoch: u32,
    matched_tiles: alloc::vec::Vec<u8>,
}

impl Default for ScrollScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl ScrollScratch {
    pub fn new() -> Self {
        Self {
            prev_hashes: alloc::vec::Vec::new(),
            curr_hashes: alloc::vec::Vec::new(),
            corner_table: alloc::vec::Vec::new(),
            corner_epoch: 0,
            matched_tiles: alloc::vec::Vec::new(),
        }
    }

    pub fn clear(&mut self) {
        self.prev_hashes.clear();
        self.curr_hashes.clear();
        self.corner_table.clear();
        self.corner_epoch = 0;
        self.matched_tiles.clear();
    }

    #[inline]
    fn next_corner_epoch(&mut self) -> u32 {
        if self.corner_table.len() != CORNER_TABLE_SIZE {
            self.corner_table.resize(
                CORNER_TABLE_SIZE,
                CornerHashSlot {
                    hash: 0,
                    epoch: 0,
                    x: 0,
                    y: 0,
                },
            );
            self.corner_epoch = 0;
        }
        self.corner_epoch = self.corner_epoch.wrapping_add(1);
        if self.corner_epoch == 0 {
            for slot in &mut self.corner_table {
                slot.epoch = 0;
            }
            self.corner_epoch = 1;
        }
        self.corner_epoch
    }
}

/// Detects a dominant vertical scroll shift between `prev` and `curr` inside horizontal band
/// `[x0 .. x0 + band_width)` using reusable `scratch` memory (zero per-frame stack memset).
///
/// Requires `|dy| >= 8`, non-trivial vertical row variance (at least 4 distinct row hashes in the
/// matched overlap to reject uniform/striped static regions), and at least `65%` matching row hashes.
pub fn detect_vertical_scroll_in_band(
    prev: &TileView<'_>,
    curr: &TileView<'_>,
    x0: usize,
    band_width: usize,
    max_shift_px: usize,
    scratch: &mut ScrollScratch,
) -> Option<ScrollMoveMatch> {
    if prev.width != curr.width
        || prev.height != curr.height
        || prev.format != curr.format
        || curr.width == 0
        || band_width == 0
        || x0 >= curr.width
        || curr.height < MIN_SCROLL_SHIFT_PX * 3
    {
        return None;
    }
    let clamped_w = band_width.min(curr.width - x0);
    if clamped_w == 0 {
        return None;
    }
    let full_row_bytes = curr.width * 4;
    if !view_has_bounds(prev, full_row_bytes) || !view_has_bounds(curr, full_row_bytes) {
        return None;
    }
    let x_byte_off = x0 * 4;
    let band_row_bytes = clamped_w * 4;
    let h = curr.height.min(u16::MAX as usize);
    let y_step = if h > MAX_SCROLL_HASH_ROWS { 2 } else { 1 };
    let n = h.div_ceil(y_step).min(MAX_SCROLL_HASH_ROWS);
    if n < MIN_SCROLL_SHIFT_PX * 2 {
        return None;
    }

    if scratch.prev_hashes.len() < n {
        scratch.prev_hashes.resize(n, 0);
    }
    if scratch.curr_hashes.len() < n {
        scratch.curr_hashes.resize(n, 0);
    }
    let prev_hashes = &mut scratch.prev_hashes[..n];
    let curr_hashes = &mut scratch.curr_hashes[..n];

    let mut unique_prev = 0usize;
    let first_h = hash_row_fnv1a(&prev.data[x_byte_off..x_byte_off + band_row_bytes]);
    let mut second_h = first_h;
    let mut changed_rows = 0usize;

    for idx in 0..n {
        let y = idx * y_step;
        let p_off = y * prev.stride + x_byte_off;
        let c_off = y * curr.stride + x_byte_off;
        let p_row = &prev.data[p_off..p_off + band_row_bytes];
        let c_row = &curr.data[c_off..c_off + band_row_bytes];
        let ph = hash_row_fnv1a(p_row);
        let ch = hash_row_fnv1a(c_row);
        prev_hashes[idx] = ph;
        curr_hashes[idx] = ch;
        if ph != ch {
            changed_rows += 1;
        }
        if ph != first_h && ph != second_h {
            if second_h == first_h {
                second_h = ph;
            }
            unique_prev += 1;
        }
    }

    // Reject solid/uniform regions and identical frames immediately.
    if unique_prev < 3 || changed_rows < (n / 8).max(2) {
        return None;
    }

    let max_shift_rows = (max_shift_px.max(MIN_SCROLL_SHIFT_PX) / y_step).min(n / 2);
    let min_shift_rows = MIN_SCROLL_SHIFT_PX.div_ceil(y_step);
    if max_shift_rows < min_shift_rows {
        return None;
    }

    let mut best_shift: isize = 0;
    let mut best_matches: usize = 0;
    let mut best_overlap: usize = 1;

    // Anchor on up to 16 evenly spaced rows from the middle band to keep runtime O(n) in hot loop.
    let anchor_start = n / 8;
    let anchor_end = n - anchor_start;
    let span = anchor_end.saturating_sub(anchor_start).max(1);
    let anchor_step = (span / 16).max(1);

    // Coarse candidate vote pass
    let mut probe_shifts = [0isize; 16];
    let mut probe_count = 0usize;
    let mut ay = anchor_start;
    while ay < anchor_end && probe_count < probe_shifts.len() {
        let target = curr_hashes[ay];
        if target != first_h {
            let lo = ay.saturating_sub(max_shift_rows);
            let hi = (ay + max_shift_rows + 1).min(n);
            for (py, &ph) in prev_hashes.iter().enumerate().take(hi).skip(lo) {
                let s = ay as isize - py as isize;
                if s.unsigned_abs() < min_shift_rows {
                    continue;
                }
                if ph == target {
                    let already = probe_shifts[..probe_count].contains(&s);
                    if !already && probe_count < probe_shifts.len() {
                        probe_shifts[probe_count] = s;
                        probe_count += 1;
                    }
                    break;
                }
            }
        }
        ay += anchor_step;
    }

    // Exact verification over candidate shifts
    for &shift in &probe_shifts[..probe_count] {
        let abs_s = shift.unsigned_abs();
        let overlap = n - abs_s;
        if overlap < min_shift_rows {
            continue;
        }
        let mut matches = 0usize;
        if shift > 0 {
            for py in 0..overlap {
                if prev_hashes[py] == curr_hashes[py + abs_s] {
                    matches += 1;
                }
            }
        } else {
            for py in abs_s..n {
                if prev_hashes[py] == curr_hashes[py - abs_s] {
                    matches += 1;
                }
            }
        }
        if matches * best_overlap > best_matches * overlap {
            best_matches = matches;
            best_overlap = overlap;
            best_shift = shift;
        }
    }

    if best_shift == 0 || best_matches * 100 < best_overlap * 65 {
        return None;
    }

    // Require at least 4 distinct row hashes inside the matched overlap to reject blank/striped bands.
    let abs_s = best_shift.unsigned_abs();
    let overlap = n - abs_s;
    let mut seen = [0u64; 4];
    let mut seen_len = 0usize;
    let start_py = if best_shift > 0 { 0 } else { abs_s };
    for (py, &ph) in prev_hashes.iter().enumerate().skip(start_py).take(overlap) {
        let cy = if best_shift > 0 {
            py + abs_s
        } else {
            py - abs_s
        };
        if ph == curr_hashes[cy] && !seen[..seen_len].contains(&ph) {
            seen[seen_len] = ph;
            seen_len += 1;
            if seen_len >= 4 {
                break;
            }
        }
    }
    if seen_len < 4 {
        return None;
    }

    let dy = (best_shift as i32) * (y_step as i32);
    let abs_dy = dy.unsigned_abs() as usize;
    if abs_dy >= h {
        return None;
    }
    let abs_s = best_shift.unsigned_abs();
    let (src_px, dst_px, span_px) = if best_shift > 0 {
        let overlap = n - abs_s;
        let mut p0 = 0usize;
        while p0 < overlap && prev_hashes[p0] != curr_hashes[p0 + abs_s] {
            p0 += 1;
        }
        let mut p1 = overlap;
        while p1 > p0 && prev_hashes[p1 - 1] != curr_hashes[p1 - 1 + abs_s] {
            p1 -= 1;
        }
        if p1 <= p0 {
            return None;
        }
        let s = p0 * y_step;
        let d = (p0 + abs_s) * y_step;
        let span = ((p1 - p0) * y_step)
            .min(h.saturating_sub(d))
            .min(h.saturating_sub(s));
        (s, d, span)
    } else {
        let mut p0 = abs_s;
        while p0 < n && prev_hashes[p0] != curr_hashes[p0 - abs_s] {
            p0 += 1;
        }
        let mut p1 = n;
        while p1 > p0 && prev_hashes[p1 - 1] != curr_hashes[p1 - 1 - abs_s] {
            p1 -= 1;
        }
        if p1 <= p0 {
            return None;
        }
        let s = p0 * y_step;
        let d = (p0 - abs_s) * y_step;
        let span = ((p1 - p0) * y_step)
            .min(h.saturating_sub(d))
            .min(h.saturating_sub(s));
        (s, d, span)
    };
    if span_px < MIN_SCROLL_SHIFT_PX * 2 {
        return None;
    }
    Some(ScrollMoveMatch {
        dy,
        src_y: src_px as u16,
        dst_y: dst_px as u16,
        height: span_px as u16,
    })
}

/// Detects a dominant vertical scroll shift across the full width between `prev` and `curr`.
///
/// Requires `|dy| >= 8`, non-trivial vertical row variance (rejecting solid/blank desktops), and
/// at least `65%` matching row hashes across the overlapping vertical region.
pub fn detect_vertical_scroll(
    prev: &TileView<'_>,
    curr: &TileView<'_>,
    max_shift_px: usize,
) -> Option<ScrollMoveMatch> {
    let mut scratch = ScrollScratch::new();
    detect_vertical_scroll_in_band(prev, curr, 0, curr.width, max_shift_px, &mut scratch)
}

#[inline]
fn dirty_bit(mask: &[u8], row_bytes: usize, gx: usize, gy: usize) -> bool {
    let byte_idx = gy * row_bytes + (gx >> 3);
    mask.get(byte_idx)
        .is_some_and(|b| ((*b >> (gx & 7)) & 1) != 0)
}

#[inline]
fn tile_row_equal(
    prev: &TileView<'_>,
    curr: &TileView<'_>,
    src_x: usize,
    src_y: usize,
    dst_x: usize,
    dst_y: usize,
    row_bytes: usize,
) -> bool {
    let p_off = src_y * prev.stride + src_x * 4;
    let c_off = dst_y * curr.stride + dst_x * 4;
    prev.data[p_off..p_off + row_bytes] == curr.data[c_off..c_off + row_bytes]
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn tiles_equal_shifted(
    prev: &TileView<'_>,
    curr: &TileView<'_>,
    src_x: usize,
    src_y: usize,
    dst_x: usize,
    dst_y: usize,
    tw: usize,
    th: usize,
) -> bool {
    let row_bytes = tw * 4;
    if th >= 4 {
        let p0 = 0usize;
        let p1 = th / 3;
        let p2 = (th * 2) / 3;
        let p3 = th - 1;
        if !tile_row_equal(prev, curr, src_x, src_y + p0, dst_x, dst_y + p0, row_bytes)
            || !tile_row_equal(prev, curr, src_x, src_y + p1, dst_x, dst_y + p1, row_bytes)
            || !tile_row_equal(prev, curr, src_x, src_y + p2, dst_x, dst_y + p2, row_bytes)
            || !tile_row_equal(prev, curr, src_x, src_y + p3, dst_x, dst_y + p3, row_bytes)
        {
            return false;
        }
    }
    for y in 0..th {
        if !tile_row_equal(prev, curr, src_x, src_y + y, dst_x, dst_y + y, row_bytes) {
            return false;
        }
    }
    true
}

#[inline]
fn is_tile_uniform_rgb(view: &TileView<'_>, x0: usize, y0: usize, tw: usize, th: usize) -> bool {
    if tw == 0 || th == 0 {
        return true;
    }
    let first_off = y0 * view.stride + x0 * 4;
    let r0 = view.data[first_off];
    let g0 = view.data[first_off + 1];
    let b0 = view.data[first_off + 2];
    for y in (0..th).step_by(2) {
        let row_off = (y0 + y) * view.stride + x0 * 4;
        for x in (0..tw).step_by(2) {
            let off = row_off + x * 4;
            if view.data[off] != r0 || view.data[off + 1] != g0 || view.data[off + 2] != b0 {
                return false;
            }
        }
    }
    true
}

#[inline]
fn rgb_grad(data: &[u8], stride: usize, x: usize, y: usize) -> u32 {
    let off = y * stride + x * 4;
    let r_off = off + 4;
    let d_off = off + stride;
    let pr = data[off];
    let pg = data[off + 1];
    let pb = data[off + 2];
    let rr = data[r_off];
    let rg = data[r_off + 1];
    let rb = data[r_off + 2];
    let dr = data[d_off];
    let dg = data[d_off + 1];
    let db = data[d_off + 2];
    if pr == rr && pg == rg && pb == rb && pr == dr && pg == dg && pb == db {
        return 0;
    }
    u32::from(pr.abs_diff(rr))
        + u32::from(pg.abs_diff(rg))
        + u32::from(pb.abs_diff(rb))
        + u32::from(pr.abs_diff(dr))
        + u32::from(pg.abs_diff(dg))
        + u32::from(pb.abs_diff(db))
}

#[inline]
fn patch_hash_5x5(data: &[u8], stride: usize, cx: usize, cy: usize) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for dy in 0..5usize {
        let row = (cy + dy - 2) * stride + (cx - 2) * 4;
        for dx in 0..5usize {
            let off = row + dx * 4;
            h ^= u64::from(data[off]);
            h = h.wrapping_mul(0x0100_0000_01b3);
            h ^= u64::from(data[off + 1]);
            h = h.wrapping_mul(0x0100_0000_01b3);
            h ^= u64::from(data[off + 2]);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn is_local_max_corner(
    data: &[u8],
    stride: usize,
    cx: usize,
    cy: usize,
    score: u64,
    x_lo: usize,
    y_lo: usize,
    x_hi: usize,
    y_hi: usize,
) -> bool {
    let sx = cx.saturating_sub(CORNER_RADIUS).max(x_lo);
    let sy = cy.saturating_sub(CORNER_RADIUS).max(y_lo);
    let ex = (cx + CORNER_RADIUS + 1).min(x_hi);
    let ey = (cy + CORNER_RADIUS + 1).min(y_hi);
    for ny in sy..ey {
        for nx in sx..ex {
            if nx == cx && ny == cy {
                continue;
            }
            let g = rgb_grad(data, stride, nx, ny);
            if g < CORNER_GRAD_THRESHOLD {
                continue;
            }
            let nh = patch_hash_5x5(data, stride, nx, ny);
            let nscore = (u64::from(g) << 16) | (nh & 0xFFFF);
            if nscore >= score {
                return false;
            }
        }
    }
    true
}

#[inline]
fn row_matches_shifted(
    prev: &TileView<'_>,
    curr: &TileView<'_>,
    dx: i32,
    dy: i32,
    dst_x0: usize,
    dst_x1: usize,
    dst_y: usize,
) -> bool {
    if dst_x1 <= dst_x0 {
        return false;
    }
    let src_y = dst_y as i32 - dy;
    let src_x0 = dst_x0 as i32 - dx;
    let src_x1 = dst_x1 as i32 - dx;
    if src_y < 0 || src_y >= prev.height as i32 || src_x0 < 0 || src_x1 > prev.width as i32 {
        return false;
    }
    let sy = src_y as usize;
    let sx0 = src_x0 as usize;
    let p_row = sy * prev.stride + sx0 * 4;
    let c_row = dst_y * curr.stride + dst_x0 * 4;
    let span = dst_x1 - dst_x0;
    let step = if span > 128 { 2 } else { 1 };
    let mut checked = 0usize;
    let mut matched = 0usize;
    let mut i = 0usize;
    while i < span {
        let po = p_row + i * 4;
        let co = c_row + i * 4;
        if prev.data[po] == curr.data[co]
            && prev.data[po + 1] == curr.data[co + 1]
            && prev.data[po + 2] == curr.data[co + 2]
        {
            matched += 1;
        }
        checked += 1;
        i += step;
    }
    checked > 0 && matched * 100 >= checked * 98
}

#[inline]
fn col_matches_shifted(
    prev: &TileView<'_>,
    curr: &TileView<'_>,
    dx: i32,
    dy: i32,
    dst_x: usize,
    dst_y0: usize,
    dst_y1: usize,
) -> bool {
    if dst_y1 <= dst_y0 {
        return false;
    }
    let src_x = dst_x as i32 - dx;
    let src_y0 = dst_y0 as i32 - dy;
    let src_y1 = dst_y1 as i32 - dy;
    if src_x < 0 || src_x >= prev.width as i32 || src_y0 < 0 || src_y1 > prev.height as i32 {
        return false;
    }
    let sx = src_x as usize;
    let span = dst_y1 - dst_y0;
    let step = if span > 128 { 2 } else { 1 };
    let mut checked = 0usize;
    let mut matched = 0usize;
    let mut i = 0usize;
    while i < span {
        let dy_cur = dst_y0 + i;
        let sy_cur = (dy_cur as i32 - dy) as usize;
        let po = sy_cur * prev.stride + sx * 4;
        let co = dy_cur * curr.stride + dst_x * 4;
        if prev.data[po] == curr.data[co]
            && prev.data[po + 1] == curr.data[co + 1]
            && prev.data[po + 2] == curr.data[co + 2]
        {
            matched += 1;
        }
        checked += 1;
        i += step;
    }
    checked > 0 && matched * 100 >= checked * 98
}

#[allow(clippy::too_many_arguments)]
fn eval_candidate_delta(
    prev: &TileView<'_>,
    curr: &TileView<'_>,
    dirty_mask: &[u8],
    cols: usize,
    rows: usize,
    bbox: (usize, usize, usize, usize),
    total_dirty: usize,
    dx: i32,
    dy: i32,
    scratch: &mut ScrollScratch,
) -> Option<Rect2dMoveMatch> {
    let w = curr.width;
    let h = curr.height;
    if (dx == 0 && dy == 0)
        || dx.unsigned_abs() as usize >= w
        || dy.unsigned_abs() as usize >= h
    {
        return None;
    }
    let mask_row_bytes = cols.div_ceil(8);
    let total_tiles = cols * rows;
    if scratch.matched_tiles.len() < total_tiles {
        scratch.matched_tiles.resize(total_tiles, 0);
    }
    scratch.matched_tiles[..total_tiles].fill(0);

    let (min_gx, min_gy, max_gx, max_gy) = bbox;
    let mut matched_count = 0usize;
    let mut non_solid_matched = 0usize;
    let mut m_min_gx = cols;
    let mut m_min_gy = rows;
    let mut m_max_gx = 0usize;
    let mut m_max_gy = 0usize;

    for gy in min_gy..=max_gy {
        let dst_y = gy * 64;
        let th = 64.min(h - dst_y);
        let src_y = dst_y as i32 - dy;
        if src_y < 0 || src_y + th as i32 > h as i32 {
            continue;
        }
        for gx in min_gx..=max_gx {
            if !dirty_bit(dirty_mask, mask_row_bytes, gx, gy) {
                continue;
            }
            let dst_x = gx * 64;
            let tw = 64.min(w - dst_x);
            let src_x = dst_x as i32 - dx;
            if src_x < 0 || src_x + tw as i32 > w as i32 {
                continue;
            }
            if !tiles_equal_shifted(
                prev,
                curr,
                src_x as usize,
                src_y as usize,
                dst_x,
                dst_y,
                tw,
                th,
            ) {
                continue;
            }
            // Reject stationary solid tiles where destination itself did not change visually.
            let is_uniform = is_tile_uniform_rgb(curr, dst_x, dst_y, tw, th);
            if is_uniform && tiles_equal_shifted(prev, curr, dst_x, dst_y, dst_x, dst_y, tw, th) {
                continue;
            }
            scratch.matched_tiles[gy * cols + gx] = 1;
            matched_count += 1;
            if !is_uniform {
                non_solid_matched += 1;
            }
            m_min_gx = m_min_gx.min(gx);
            m_min_gy = m_min_gy.min(gy);
            m_max_gx = m_max_gx.max(gx);
            m_max_gy = m_max_gy.max(gy);
        }
    }

    if matched_count < 4 || non_solid_matched < 2 || matched_count * 100 < total_dirty * 25 {
        return None;
    }

    // Trim outer matched tile rows/cols whose matched coverage is sparse.
    while m_min_gy < m_max_gy {
        let mut row_dirty = 0usize;
        let mut row_match = 0usize;
        for gx in m_min_gx..=m_max_gx {
            if dirty_bit(dirty_mask, mask_row_bytes, gx, m_min_gy) {
                row_dirty += 1;
                if scratch.matched_tiles[m_min_gy * cols + gx] != 0 {
                    row_match += 1;
                }
            }
        }
        if row_dirty > 0 && row_match * 100 < row_dirty * 40 {
            m_min_gy += 1;
        } else {
            break;
        }
    }
    while m_max_gy > m_min_gy {
        let mut row_dirty = 0usize;
        let mut row_match = 0usize;
        for gx in m_min_gx..=m_max_gx {
            if dirty_bit(dirty_mask, mask_row_bytes, gx, m_max_gy) {
                row_dirty += 1;
                if scratch.matched_tiles[m_max_gy * cols + gx] != 0 {
                    row_match += 1;
                }
            }
        }
        if row_dirty > 0 && row_match * 100 < row_dirty * 40 {
            m_max_gy -= 1;
        } else {
            break;
        }
    }
    while m_min_gx < m_max_gx {
        let mut col_dirty = 0usize;
        let mut col_match = 0usize;
        for gy in m_min_gy..=m_max_gy {
            if dirty_bit(dirty_mask, mask_row_bytes, m_min_gx, gy) {
                col_dirty += 1;
                if scratch.matched_tiles[gy * cols + m_min_gx] != 0 {
                    col_match += 1;
                }
            }
        }
        if col_dirty > 0 && col_match * 100 < col_dirty * 40 {
            m_min_gx += 1;
        } else {
            break;
        }
    }
    while m_max_gx > m_min_gx {
        let mut col_dirty = 0usize;
        let mut col_match = 0usize;
        for gy in m_min_gy..=m_max_gy {
            if dirty_bit(dirty_mask, mask_row_bytes, m_max_gx, gy) {
                col_dirty += 1;
                if scratch.matched_tiles[gy * cols + m_max_gx] != 0 {
                    col_match += 1;
                }
            }
        }
        if col_dirty > 0 && col_match * 100 < col_dirty * 40 {
            m_max_gx -= 1;
        } else {
            break;
        }
    }

    let mut dirty_in_bbox = 0usize;
    let mut matched_in_bbox = 0usize;
    for gy in m_min_gy..=m_max_gy {
        for gx in m_min_gx..=m_max_gx {
            if dirty_bit(dirty_mask, mask_row_bytes, gx, gy) {
                dirty_in_bbox += 1;
                if scratch.matched_tiles[gy * cols + gx] != 0 {
                    matched_in_bbox += 1;
                }
            }
        }
    }

    if dirty_in_bbox == 0 || matched_in_bbox < 4 || matched_in_bbox * 100 < dirty_in_bbox * 58 {
        return None;
    }

    let coverage_pct = ((matched_in_bbox * 100) / dirty_in_bbox).min(100) as u8;

    // Refine pixel bounds outward up to 63px per side to capture exact odd-aligned window edges,
    // clamping strictly inside valid `(src, dst)` coordinates for both frames.
    let min_valid_dx = dx.max(0) as usize;
    let min_valid_dy = dy.max(0) as usize;
    let max_valid_x1 = w.min((w as i32 + dx).max(0) as usize);
    let max_valid_y1 = h.min((h as i32 + dy).max(0) as usize);

    let mut x0 = (m_min_gx * 64).max(min_valid_dx);
    let mut y0 = (m_min_gy * 64).max(min_valid_dy);
    let mut x1 = ((m_max_gx + 1) * 64).min(max_valid_x1);
    let mut y1 = ((m_max_gy + 1) * 64).min(max_valid_y1);

    let x0_floor = x0.saturating_sub(63).max(min_valid_dx);
    let y0_floor = y0.saturating_sub(63).max(min_valid_dy);
    let x1_ceil = (x1 + 63).min(max_valid_x1);
    let y1_ceil = (y1 + 63).min(max_valid_y1);

    while y0 > y0_floor && row_matches_shifted(prev, curr, dx, dy, x0, x1, y0 - 1) {
        y0 -= 1;
    }
    while y1 < y1_ceil && row_matches_shifted(prev, curr, dx, dy, x0, x1, y1) {
        y1 += 1;
    }
    while x0 > x0_floor && col_matches_shifted(prev, curr, dx, dy, x0 - 1, y0, y1) {
        x0 -= 1;
    }
    while x1 < x1_ceil && col_matches_shifted(prev, curr, dx, dy, x1, y0, y1) {
        x1 += 1;
    }

    // Trim any outer border rows/cols that drifted onto non-matching pixels.
    while y0 < y1 && !row_matches_shifted(prev, curr, dx, dy, x0, x1, y0) {
        y0 += 1;
    }
    while y1 > y0 && !row_matches_shifted(prev, curr, dx, dy, x0, x1, y1 - 1) {
        y1 -= 1;
    }
    while x0 < x1 && !col_matches_shifted(prev, curr, dx, dy, x0, y0, y1) {
        x0 += 1;
    }
    while x1 > x0 && !col_matches_shifted(prev, curr, dx, dy, x1 - 1, y0, y1) {
        x1 -= 1;
    }

    let rect_w = x1.saturating_sub(x0);
    let rect_h = y1.saturating_sub(y0);
    if rect_w < 64
        || rect_h < 64
        || rect_w > u16::MAX as usize
        || rect_h > u16::MAX as usize
        || x0 > u16::MAX as usize
        || y0 > u16::MAX as usize
    {
        return None;
    }
    let src_x = x0 as i32 - dx;
    let src_y = y0 as i32 - dy;
    if src_x < 0 || src_y < 0 || src_x > u16::MAX as i32 || src_y > u16::MAX as i32 {
        return None;
    }

    Some(Rect2dMoveMatch {
        dx,
        dy,
        src_x: src_x as u16,
        src_y: src_y as u16,
        dst_x: x0 as u16,
        dst_y: y0 as u16,
        width: rect_w as u16,
        height: rect_h as u16,
        matched_tiles: matched_in_bbox.min(u16::MAX as usize) as u16,
        coverage_pct,
    })
}

/// Finds the dominant connected dirty cluster bbox when unrelated small animations
/// (e.g. a background chart or taskbar clock) sit across a >= 2-tile (>= 128px) gap
/// from the main dragged window, keeping anchor placement locked onto the window.
fn dominant_dirty_cluster_bbox(
    dirty_mask: &[u8],
    mask_row_bytes: usize,
    bbox: (usize, usize, usize, usize),
    total_dirty: usize,
) -> (usize, usize, usize, usize) {
    let (min_gx, min_gy, max_gx, max_gy) = bbox;
    let span_x = max_gx - min_gx + 1;
    let span_y = max_gy - min_gy + 1;
    if span_x > 256 || span_y > 256 || total_dirty < 8 {
        return bbox;
    }

    let mut col_counts = [0u16; 256];
    let mut row_counts = [0u16; 256];
    for gy in min_gy..=max_gy {
        let mut rcnt = 0u16;
        for gx in min_gx..=max_gx {
            if dirty_bit(dirty_mask, mask_row_bytes, gx, gy) {
                col_counts[gx - min_gx] = col_counts[gx - min_gx].saturating_add(1);
                rcnt = rcnt.saturating_add(1);
            }
        }
        row_counts[gy - min_gy] = rcnt;
    }

    let find_dominant_run = |counts: &[u16], base: usize, total: usize| -> Option<(usize, usize)> {
        let mut best_start = 0usize;
        let mut best_end = 0usize;
        let mut best_sum = 0usize;
        let mut in_run = false;
        let mut run_start = 0usize;
        let mut run_last = 0usize;
        let mut run_sum = 0usize;
        let mut zero_gap = 0usize;

        for (i, &c) in counts.iter().enumerate() {
            if c > 0 {
                if !in_run {
                    in_run = true;
                    run_start = i;
                    run_sum = 0;
                }
                run_last = i;
                run_sum += usize::from(c);
                zero_gap = 0;
            } else if in_run {
                zero_gap += 1;
                if zero_gap >= 2 {
                    if run_sum > best_sum {
                        best_start = run_start;
                        best_end = run_last;
                        best_sum = run_sum;
                    }
                    in_run = false;
                    zero_gap = 0;
                }
            }
        }
        if in_run && run_sum > best_sum {
            best_start = run_start;
            best_end = run_last;
            best_sum = run_sum;
        }
        if best_end > best_start && best_sum * 100 >= total * 75 {
            Some((base + best_start, base + best_end))
        } else {
            None
        }
    };

    let (mut cx0, mut cx1) = (min_gx, max_gx);
    let (mut cy0, mut cy1) = (min_gy, max_gy);
    if let Some((x0, x1)) = find_dominant_run(&col_counts[..span_x], min_gx, total_dirty) {
        cx0 = x0;
        cx1 = x1;
    }
    if let Some((y0, y1)) = find_dominant_run(&row_counts[..span_y], min_gy, total_dirty) {
        cy0 = y0;
        cy1 = y1;
    }
    (cx0, cy0, cx1, cy1)
}

/// Detects a dominant 2D rigid window translation `(dx, dy)` (including odd pixel offsets)
/// inside the dirty tile bounding box using reusable epoch-tagged corner-hash scratch storage.
///
/// Checks `hint_delta` first for zero-search consecutive drag frames, then falls back to voting
/// across translation-invariant local corner patches inside a centered `<=640x480` search window.
pub fn detect_2d_rect_move(
    prev: &TileView<'_>,
    curr: &TileView<'_>,
    dirty_mask: &[u8],
    cols: usize,
    rows: usize,
    hint_delta: Option<(i32, i32)>,
    scratch: &mut ScrollScratch,
) -> Option<Rect2dMoveMatch> {
    if prev.width != curr.width
        || prev.height != curr.height
        || prev.format != curr.format
        || curr.width < 128
        || curr.height < 128
        || cols == 0
        || rows == 0
    {
        return None;
    }
    let row_bytes = curr.width * 4;
    if !view_has_bounds(prev, row_bytes) || !view_has_bounds(curr, row_bytes) {
        return None;
    }
    let mask_row_bytes = cols.div_ceil(8);
    if dirty_mask.len() < mask_row_bytes * rows {
        return None;
    }

    let mut min_gx = cols;
    let mut min_gy = rows;
    let mut max_gx = 0usize;
    let mut max_gy = 0usize;
    let mut total_dirty = 0usize;

    for gy in 0..rows {
        for gx in 0..cols {
            if dirty_bit(dirty_mask, mask_row_bytes, gx, gy) {
                min_gx = min_gx.min(gx);
                min_gy = min_gy.min(gy);
                max_gx = max_gx.max(gx);
                max_gy = max_gy.max(gy);
                total_dirty += 1;
            }
        }
    }
    if total_dirty < 4 {
        return None;
    }
    let bbox = (min_gx, min_gy, max_gx, max_gy);

    // 1. Fast path: test previous frame's drag delta, shake reversal, half-step, and double-step directly.
    if let Some((hdx, hdy)) = hint_delta {
        let probes = [
            (hdx, hdy),
            (hdx.saturating_neg(), hdy.saturating_neg()),
            (hdx / 2, hdy / 2),
            (hdx.saturating_neg() / 2, hdy.saturating_neg() / 2),
            (hdx.saturating_mul(2), hdy.saturating_mul(2)),
        ];
        for (pi, &(px, py)) in probes.iter().enumerate() {
            if px == 0 && py == 0 {
                continue;
            }
            if pi > 0 && probes[..pi].iter().any(|&(qx, qy)| qx == px && qy == py) {
                continue;
            }
            if let Some(matched) = eval_candidate_delta(
                prev,
                curr,
                dirty_mask,
                cols,
                rows,
                bbox,
                total_dirty,
                px,
                py,
                scratch,
            ) {
                return Some(matched);
            }
        }
    }

    // 2. Multi-anchor corner-hash voting inside <= 640x480 total pixel budget.
    // Anchor positions lock onto the dominant dirty cluster so disjoint background animations
    // cannot pull anchors off the dragged window, while `curr` scans expand by a ±96px halo
    // clamped to the full dirty bbox to catch rapid vertical shakes (>128px/frame).
    let bx0 = min_gx * 64;
    let by0 = min_gy * 64;
    let bx1 = ((max_gx + 1) * 64).min(curr.width);
    let by1 = ((max_gy + 1) * 64).min(curr.height);
    let max_x = curr.width.saturating_sub(3);
    let max_y = curr.height.saturating_sub(3);
    let rx0 = bx0.max(3);
    let ry0 = by0.max(3);
    let rx1 = bx1.min(max_x);
    let ry1 = by1.min(max_y);
    if rx1 <= rx0 + 16 || ry1 <= ry0 + 16 {
        return None;
    }

    let (cgx0, cgy0, cgx1, cgy1) =
        dominant_dirty_cluster_bbox(dirty_mask, mask_row_bytes, bbox, total_dirty);
    let arx0 = (cgx0 * 64).max(rx0);
    let ary0 = (cgy0 * 64).max(ry0);
    let arx1 = ((cgx1 + 1) * 64).min(rx1);
    let ary1 = ((cgy1 + 1) * 64).min(ry1);
    let (arx0, ary0, arx1, ary1) = if arx1 > arx0 + 16 && ary1 > ary0 + 16 {
        (arx0, ary0, arx1, ary1)
    } else {
        (rx0, ry0, rx1, ry1)
    };
    let abw = arx1 - arx0;
    let abh = ary1 - ary0;

    let mut anchors: [(usize, usize, usize, usize); 4] = [(0, 0, 0, 0); 4];
    let mut anchor_count = 0usize;
    let mut push_anchor = |x0: usize, y0: usize, x1: usize, y1: usize| {
        let ax0 = x0.max(arx0);
        let ay0 = y0.max(ary0);
        let ax1 = x1.min(arx1);
        let ay1 = y1.min(ary1);
        if ax1 > ax0 + 16 && ay1 > ay0 + 16 && anchor_count < anchors.len() {
            anchors[anchor_count] = (ax0, ay0, ax1, ay1);
            anchor_count += 1;
        }
    };

    if abw <= CORNER_MAX_DIM_W && abh <= CORNER_MAX_DIM_H {
        push_anchor(arx0, ary0, arx1, ary1);
    } else {
        // Total source anchor area <= 286,720 px (< 640x480), deeper vertically for fast shakes.
        // Top-left titlebar/logo box (288x224)
        push_anchor(arx0, ary0, arx0 + 288, ary0 + 224);
        // Top-right window controls box (288x224)
        push_anchor(arx1.saturating_sub(288), ary0, arx1, ary0 + 224);
        // Left navigation sidebar box (256x256), shifted below titlebar when tall enough
        let side_y0 = if abh > 420 {
            ary0 + (abh - 256) / 2
        } else {
            ary0 + 16
        };
        push_anchor(arx0, side_y0, arx0 + 256, side_y0 + 256);
        // Center content anchor (320x288) for large vertical scroll flicks & interior text
        let mid_x0 = arx0 + abw.saturating_sub(320) / 2;
        let mid_y0 = ary0 + abh.saturating_sub(288) / 2;
        push_anchor(mid_x0, mid_y0, mid_x0 + 320, mid_y0 + 288);
    }
    if anchor_count == 0 {
        return None;
    }
    let per_anchor_cap = (CORNER_MAX_INSERT / anchor_count).max(24);
    let per_curr_cap = per_anchor_cap * 2;
    let curr_corner_limit = CORNER_MAX_INSERT * 2;

    let epoch = scratch.next_corner_epoch();
    let mut inserted = 0usize;
    'prev_anchors: for &(ax0, ay0, ax1, ay1) in &anchors[..anchor_count] {
        let mut box_inserted = 0usize;
        'prev_scan: for y in ay0..ay1 {
            let p_row = y * prev.stride;
            let c_row = y * curr.stride;
            for x in ax0..ax1 {
                let po = p_row + x * 4;
                let co = c_row + x * 4;
                // Skip stationary background corners immediately.
                if prev.data[po] == curr.data[co]
                    && prev.data[po + 1] == curr.data[co + 1]
                    && prev.data[po + 2] == curr.data[co + 2]
                {
                    continue;
                }
                let g = rgb_grad(prev.data, prev.stride, x, y);
                if g < CORNER_GRAD_THRESHOLD {
                    continue;
                }
                let h = patch_hash_5x5(prev.data, prev.stride, x, y);
                let score = (u64::from(g) << 16) | (h & 0xFFFF);
                if !is_local_max_corner(prev.data, prev.stride, x, y, score, ax0, ay0, ax1, ay1) {
                    continue;
                }
                let mut slot_idx = ((h ^ (h >> 32)) as usize) & CORNER_TABLE_MASK;
                for _ in 0..16 {
                    let slot = scratch.corner_table[slot_idx];
                    if slot.epoch != epoch {
                        scratch.corner_table[slot_idx] = CornerHashSlot {
                            hash: h,
                            epoch,
                            x: x.min(u16::MAX as usize) as u16,
                            y: y.min(u16::MAX as usize) as u16,
                        };
                        inserted += 1;
                        box_inserted += 1;
                        break;
                    }
                    if slot.hash == h {
                        break;
                    }
                    slot_idx = (slot_idx + 1) & CORNER_TABLE_MASK;
                }
                if inserted >= CORNER_MAX_INSERT {
                    break 'prev_anchors;
                }
                if box_inserted >= per_anchor_cap {
                    break 'prev_scan;
                }
            }
        }
    }

    if inserted < 2 {
        return None;
    }

    // Vote on candidate (dx, dy) deltas from matching corners in `curr`.
    let mut votes: [(i32, i32, u16); 32] = [(0, 0, 0); 32];
    let mut vote_len = 0usize;
    let mut curr_corners = 0usize;

    'curr_anchors: for &(ax0, ay0, ax1, ay1) in &anchors[..anchor_count] {
        let cx0 = ax0.saturating_sub(CORNER_CURR_HALO_PX).max(rx0);
        let cy0 = ay0.saturating_sub(CORNER_CURR_HALO_PX).max(ry0);
        let cx1 = (ax1 + CORNER_CURR_HALO_PX).min(rx1);
        let cy1 = (ay1 + CORNER_CURR_HALO_PX).min(ry1);
        let mut box_curr = 0usize;
        'curr_scan: for y in cy0..cy1 {
            let p_row = y * prev.stride;
            let c_row = y * curr.stride;
            for x in cx0..cx1 {
                let po = p_row + x * 4;
                let co = c_row + x * 4;
                if prev.data[po] == curr.data[co]
                    && prev.data[po + 1] == curr.data[co + 1]
                    && prev.data[po + 2] == curr.data[co + 2]
                {
                    continue;
                }
                let g = rgb_grad(curr.data, curr.stride, x, y);
                if g < CORNER_GRAD_THRESHOLD {
                    continue;
                }
                let h = patch_hash_5x5(curr.data, curr.stride, x, y);
                let score = (u64::from(g) << 16) | (h & 0xFFFF);
                if !is_local_max_corner(curr.data, curr.stride, x, y, score, cx0, cy0, cx1, cy1) {
                    continue;
                }
                curr_corners += 1;
                box_curr += 1;
                let mut strong_vote = false;
                let mut slot_idx = ((h ^ (h >> 32)) as usize) & CORNER_TABLE_MASK;
                for _ in 0..16 {
                    let slot = scratch.corner_table[slot_idx];
                    if slot.epoch != epoch {
                        break;
                    }
                    if slot.hash == h {
                        let dx = x as i32 - i32::from(slot.x);
                        let dy = y as i32 - i32::from(slot.y);
                        if dx != 0 || dy != 0 {
                            if let Some(entry) = votes[..vote_len]
                                .iter_mut()
                                .find(|v| v.0 == dx && v.1 == dy)
                            {
                                entry.2 = entry.2.saturating_add(1);
                                if entry.2 >= 16 {
                                    strong_vote = true;
                                }
                            } else if vote_len < votes.len() {
                                votes[vote_len] = (dx, dy, 1);
                                vote_len += 1;
                            } else if let Some(min_entry) =
                                votes.iter_mut().min_by_key(|v| v.2)
                                && min_entry.2 == 1
                            {
                                *min_entry = (dx, dy, 1);
                            }
                        }
                        break;
                    }
                    slot_idx = (slot_idx + 1) & CORNER_TABLE_MASK;
                }
                if strong_vote || curr_corners >= curr_corner_limit {
                    break 'curr_anchors;
                }
                if box_curr >= per_curr_cap {
                    break 'curr_scan;
                }
            }
        }
    }

    if vote_len == 0 {
        return None;
    }

    // Sort top candidates descending by vote count and verify exact tile shifts.
    votes[..vote_len].sort_unstable_by_key(|a| core::cmp::Reverse(a.2));
    for &(dx, dy, cnt) in votes[..vote_len].iter().take(4) {
        if cnt < 2 {
            break;
        }
        if let Some(matched) = eval_candidate_delta(
            prev,
            curr,
            dirty_mask,
            cols,
            rows,
            bbox,
            total_dirty,
            dx,
            dy,
            scratch,
        ) {
            return Some(matched);
        }
    }
    None
}

#[inline]
pub fn has_tile_changed(prev: &TileView<'_>, curr: &TileView<'_>, mode: SampleMode) -> bool {
    if prev.width != curr.width || prev.height != curr.height || prev.format != curr.format {
        return true;
    }
    if curr.height == 0 || curr.width == 0 {
        return false;
    }
    let row_bytes = curr.width * 4;
    if !view_has_bounds(prev, row_bytes) || !view_has_bounds(curr, row_bytes) {
        return true;
    }

    match mode {
        SampleMode::Exact => {
            if prev.stride == row_bytes && curr.stride == row_bytes {
                let total = row_bytes * curr.height;
                return prev.data[..total] != curr.data[..total];
            }
            if curr.height >= 4 {
                let mid = curr.height >> 1;
                let last = curr.height - 1;
                if rows_differ(prev, curr, 0, row_bytes)
                    || rows_differ(prev, curr, mid, row_bytes)
                    || rows_differ(prev, curr, last, row_bytes)
                {
                    return true;
                }
                return (1..mid).any(|y| rows_differ(prev, curr, y, row_bytes))
                    || ((mid + 1)..last).any(|y| rows_differ(prev, curr, y, row_bytes));
            }
            (0..curr.height).any(|y| rows_differ(prev, curr, y, row_bytes))
        }
        SampleMode::RotatingQuarter { phase } => {
            let start_y = (phase & 3) as usize;
            if start_y != 0 && rows_differ(prev, curr, 0, row_bytes) {
                return true;
            }
            for y in (start_y..curr.height).step_by(4) {
                if rows_differ(prev, curr, y, row_bytes) {
                    return true;
                }
            }
            let last_y = curr.height - 1;
            last_y != 0
                && (last_y < start_y || !(last_y - start_y).is_multiple_of(4))
                && rows_differ(prev, curr, last_y, row_bytes)
        }
    }
}
