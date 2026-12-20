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

const MAX_SCROLL_HASH_ROWS: usize = 2160;
const MIN_SCROLL_SHIFT_PX: usize = 8;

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

/// Reusable scratch buffers for zero-allocation vertical scroll detection across frames.
pub struct ScrollScratch {
    prev_hashes: alloc::vec::Vec<u64>,
    curr_hashes: alloc::vec::Vec<u64>,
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
        }
    }

    pub fn clear(&mut self) {
        self.prev_hashes.clear();
        self.curr_hashes.clear();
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
    let copy_h = (h - abs_dy) as u16;
    let (src_y, dst_y) = if dy > 0 {
        (0u16, abs_dy as u16)
    } else {
        (abs_dy as u16, 0u16)
    };
    Some(ScrollMoveMatch {
        dy,
        src_y,
        dst_y,
        height: copy_h,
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
