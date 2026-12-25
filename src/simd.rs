use crate::{PixelFormat, TileView};

/// Dispatches pixel format normalization, read-only solid fast probing, and alpha probing to
/// stable architecture-specific SIMD intrinsics (`NEON`, runtime `AVX2`/`SSSE3`, or WASM `simd128`).
#[inline]
pub(crate) fn normalize_and_probe(tile: &TileView<'_>, dst: &mut [u32]) -> (bool, bool, u32) {
    #[cfg(target_arch = "aarch64")]
    {
        // Safety: NEON is mandatory on all AArch64 targets.
        unsafe { normalize_and_probe_neon(tile, dst) }
    }
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // Safety: runtime feature detection confirmed AVX2 support.
            unsafe { normalize_and_probe_avx2(tile, dst) }
        } else if std::arch::is_x86_feature_detected!("ssse3") {
            // Safety: runtime feature detection confirmed SSSE3 support.
            unsafe { normalize_and_probe_ssse3(tile, dst) }
        } else {
            crate::encoder::normalize_and_probe_scalar(tile, dst)
        }
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "std"),
        target_feature = "avx2"
    ))]
    {
        // Safety: guarded by compile-time `target_feature = "avx2"`.
        unsafe { normalize_and_probe_avx2(tile, dst) }
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "std"),
        not(target_feature = "avx2"),
        target_feature = "ssse3"
    ))]
    {
        // Safety: guarded by compile-time `target_feature = "ssse3"`.
        unsafe { normalize_and_probe_ssse3(tile, dst) }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        // Safety: guarded by compile-time `target_feature = "simd128"`.
        unsafe { normalize_and_probe_wasm_simd128(tile, dst) }
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", any(target_feature = "ssse3", target_feature = "avx2", feature = "std")),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        crate::encoder::normalize_and_probe_scalar(tile, dst)
    }
}

/// Unpacks an 8-pixel-aligned `BiLevel` (1-bit LSB-first) row directly into target pixel format bytes.
#[inline]
pub(crate) fn unpack_bilevel_row(src: &[u8], lut: &[u32; 2], dst: &mut [u8]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { unpack_bilevel_row_neon(src, lut, dst) }
    }
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { unpack_bilevel_row_avx2(src, lut, dst) }
        } else if std::arch::is_x86_feature_detected!("ssse3") {
            unsafe { unpack_bilevel_row_ssse3(src, lut, dst) }
        } else {
            crate::decoder::unpack_bilevel_row_scalar(src, lut, dst);
        }
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "std"),
        target_feature = "avx2"
    ))]
    {
        unsafe { unpack_bilevel_row_avx2(src, lut, dst) }
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "std"),
        not(target_feature = "avx2"),
        target_feature = "ssse3"
    ))]
    {
        unsafe { unpack_bilevel_row_ssse3(src, lut, dst) }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe { unpack_bilevel_row_wasm_simd128(src, lut, dst) }
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", any(target_feature = "ssse3", target_feature = "avx2", feature = "std")),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        crate::decoder::unpack_bilevel_row_scalar(src, lut, dst);
    }
}

/// Unpacks a 4-pixel-aligned `Palette4` (2-bit LSB-first) row directly into target pixel format bytes.
#[inline]
pub(crate) fn unpack_palette4_row(src: &[u8], lut: &[u32; 4], dst: &mut [u8]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { unpack_palette4_row_neon(src, lut, dst) }
    }
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { unpack_palette4_row_avx2(src, lut, dst) }
        } else if std::arch::is_x86_feature_detected!("ssse3") {
            unsafe { unpack_palette4_row_ssse3(src, lut, dst) }
        } else {
            crate::decoder::unpack_palette4_row_scalar(src, lut, dst);
        }
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "std"),
        target_feature = "avx2"
    ))]
    {
        unsafe { unpack_palette4_row_avx2(src, lut, dst) }
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "std"),
        not(target_feature = "avx2"),
        target_feature = "ssse3"
    ))]
    {
        unsafe { unpack_palette4_row_ssse3(src, lut, dst) }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe { unpack_palette4_row_wasm_simd128(src, lut, dst) }
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", any(target_feature = "ssse3", target_feature = "avx2", feature = "std")),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        crate::decoder::unpack_palette4_row_scalar(src, lut, dst);
    }
}

/// Unpacks a 2-pixel-aligned `Palette16` (4-bit LSB-first) row directly into target pixel format bytes.
#[inline]
pub(crate) fn unpack_palette16_row(src: &[u8], lut: &[u32; 16], dst: &mut [u8]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { unpack_palette16_row_neon(src, lut, dst) }
    }
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { unpack_palette16_row_avx2(src, lut, dst) }
        } else if std::arch::is_x86_feature_detected!("ssse3") {
            unsafe { unpack_palette16_row_ssse3(src, lut, dst) }
        } else {
            crate::decoder::unpack_palette16_row_scalar(src, lut, dst);
        }
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "std"),
        target_feature = "avx2"
    ))]
    {
        unsafe { unpack_palette16_row_avx2(src, lut, dst) }
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "std"),
        not(target_feature = "avx2"),
        target_feature = "ssse3"
    ))]
    {
        unsafe { unpack_palette16_row_ssse3(src, lut, dst) }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe { unpack_palette16_row_wasm_simd128(src, lut, dst) }
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", any(target_feature = "ssse3", target_feature = "avx2", feature = "std")),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        crate::decoder::unpack_palette16_row_scalar(src, lut, dst);
    }
}

/// Swizzles a canonical RGBA8 row directly into `dst` in `dst_fmt`.
#[inline]
pub(crate) fn swizzle_rgba_row_into(src: &[u8], dst: &mut [u8], dst_fmt: PixelFormat) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { swizzle_rgba_row_neon(src, dst, dst_fmt) }
    }
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { swizzle_rgba_row_avx2(src, dst, dst_fmt) }
        } else if std::arch::is_x86_feature_detected!("ssse3") {
            unsafe { swizzle_rgba_row_ssse3(src, dst, dst_fmt) }
        } else {
            crate::decoder::swizzle_rgba_row_scalar(src, dst, dst_fmt);
        }
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "std"),
        target_feature = "avx2"
    ))]
    {
        unsafe { swizzle_rgba_row_avx2(src, dst, dst_fmt) }
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "std"),
        not(target_feature = "avx2"),
        target_feature = "ssse3"
    ))]
    {
        unsafe { swizzle_rgba_row_ssse3(src, dst, dst_fmt) }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe { swizzle_rgba_row_wasm_simd128(src, dst, dst_fmt) }
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", any(target_feature = "ssse3", target_feature = "avx2", feature = "std")),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        crate::decoder::swizzle_rgba_row_scalar(src, dst, dst_fmt);
    }
}

#[cfg_attr(
    not(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", any(target_feature = "ssse3", target_feature = "avx2", feature = "std")),
        all(target_arch = "wasm32", target_feature = "simd128")
    )),
    allow(dead_code)
)]
#[inline]
fn normalize_single_pixel(chunk: &[u8], format: PixelFormat) -> (u32, u8) {
    let (r, g, b, a) = match format {
        PixelFormat::Rgba8 => (chunk[0], chunk[1], chunk[2], chunk[3]),
        PixelFormat::Bgra8 => (chunk[2], chunk[1], chunk[0], chunk[3]),
        PixelFormat::Rgbx8 => (chunk[0], chunk[1], chunk[2], 0xFF),
        PixelFormat::Bgrx8 => (chunk[2], chunk[1], chunk[0], 0xFF),
    };
    (crate::pack_rgba(r, g, b, a), a)
}

#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "x86_64", any(target_feature = "ssse3", target_feature = "avx2", feature = "std")),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline]
fn build_channel_luts16(lut: &[u32; 16]) -> ([u8; 16], [u8; 16], [u8; 16], [u8; 16]) {
    let mut c0 = [0u8; 16];
    let mut c1 = [0u8; 16];
    let mut c2 = [0u8; 16];
    let mut c3 = [0u8; 16];
    for i in 0..16 {
        let b = lut[i].to_le_bytes();
        c0[i] = b[0];
        c1[i] = b[1];
        c2[i] = b[2];
        c3[i] = b[3];
    }
    (c0, c1, c2, c3)
}

#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "x86_64", any(target_feature = "ssse3", target_feature = "avx2", feature = "std")),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline]
fn build_channel_luts4(lut: &[u32; 4]) -> ([u8; 16], [u8; 16], [u8; 16], [u8; 16]) {
    let mut c0 = [0u8; 16];
    let mut c1 = [0u8; 16];
    let mut c2 = [0u8; 16];
    let mut c3 = [0u8; 16];
    for i in 0..4 {
        let b = lut[i].to_le_bytes();
        c0[i] = b[0];
        c1[i] = b[1];
        c2[i] = b[2];
        c3[i] = b[3];
    }
    (c0, c1, c2, c3)
}

// =============================================================================
// AArch64 NEON
// =============================================================================

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn normalize_and_probe_neon(tile: &TileView<'_>, dst: &mut [u32]) -> (bool, bool, u32) {
    use core::arch::aarch64::{
        uint8x16_t, vandq_u8, vceqq_u32, vdupq_n_u8, vdupq_n_u32, vld1q_u8, vminvq_u8, vminvq_u32,
        vorrq_u8, vqtbl1q_u8, vreinterpretq_u32_u8, vst1q_u32,
    };

    const SWIZZLE_BGRA: [u8; 16] = [2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15];
    const FORCE_ALPHA_BYTES: [u8; 16] = [
        0, 0, 0, 0xFF, 0, 0, 0, 0xFF, 0, 0, 0, 0xFF, 0, 0, 0, 0xFF,
    ];

    let swap_rb = matches!(tile.format, PixelFormat::Bgra8 | PixelFormat::Bgrx8);
    let force_opaque = matches!(tile.format, PixelFormat::Rgbx8 | PixelFormat::Bgrx8);
    let first_raw = u32::from_le_bytes([tile.data[0], tile.data[1], tile.data[2], tile.data[3]]);
    let first_px = normalize_single_pixel(&tile.data[..4], tile.format).0;
    let raw_mask = if force_opaque { 0x00FF_FFFFu32 } else { 0xFFFF_FFFFu32 };
    let first_masked_raw = first_raw & raw_mask;
    let first_raw_vec = vdupq_n_u32(first_masked_raw);
    let raw_mask_vec = vdupq_n_u32(raw_mask);
    let simd_pixels = tile.width & !3;

    // Phase 1: read-only SIMD solid fast pre-probe (zero writes to `dst` on uniform tiles).
    let mut first_diff_row: Option<usize> = None;
    'probe: for y in 0..tile.height {
        let row = &tile.data[y * tile.stride..y * tile.stride + tile.width * 4];
        let mut x = 0usize;
        while x < simd_pixels {
            let mut vu32 = vreinterpretq_u32_u8(unsafe { vld1q_u8(row.as_ptr().add(x * 4)) });
            if force_opaque {
                vu32 = vreinterpretq_u32_u8(vandq_u8(
                    core::arch::aarch64::vreinterpretq_u8_u32(vu32),
                    core::arch::aarch64::vreinterpretq_u8_u32(raw_mask_vec),
                ));
            }
            if vminvq_u32(vceqq_u32(vu32, first_raw_vec)) == 0 {
                first_diff_row = Some(y);
                break 'probe;
            }
            x += 4;
        }
        while x < tile.width {
            let off = x * 4;
            let raw = u32::from_le_bytes([row[off], row[off + 1], row[off + 2], row[off + 3]]);
            if (raw & raw_mask) != first_masked_raw {
                first_diff_row = Some(y);
                break 'probe;
            }
            x += 1;
        }
    }

    let Some(y_diff) = first_diff_row else {
        let (_, fa) = normalize_single_pixel(&tile.data[..4], tile.format);
        return (fa != 0xFF, true, first_px);
    };

    // Phase 2: backfill clean prefix rows, then SIMD normalize from `y_diff..tile.height`.
    let prefix = y_diff * tile.width;
    dst[..prefix].fill(first_px);

    let swizzle_tbl: uint8x16_t = unsafe { vld1q_u8(SWIZZLE_BGRA.as_ptr()) };
    let alpha_or: uint8x16_t = unsafe { vld1q_u8(FORCE_ALPHA_BYTES.as_ptr()) };
    let mut alpha_acc: uint8x16_t = vdupq_n_u8(0xFF);
    let mut alpha_scalar = if force_opaque {
        0xFFu8
    } else {
        tile.data[3]
    };
    let mut dst_idx = prefix;

    for y in y_diff..tile.height {
        let row = &tile.data[y * tile.stride..y * tile.stride + tile.width * 4];
        let mut x = 0usize;
        while x < simd_pixels {
            let mut v = unsafe { vld1q_u8(row.as_ptr().add(x * 4)) };
            if swap_rb {
                v = vqtbl1q_u8(v, swizzle_tbl);
            }
            if force_opaque {
                v = vorrq_u8(v, alpha_or);
            } else {
                alpha_acc = vandq_u8(alpha_acc, v);
            }
            unsafe {
                vst1q_u32(dst.as_mut_ptr().add(dst_idx), vreinterpretq_u32_u8(v));
            }
            dst_idx += 4;
            x += 4;
        }
        while x < tile.width {
            let (px, a) = normalize_single_pixel(&row[x * 4..x * 4 + 4], tile.format);
            alpha_scalar &= a;
            dst[dst_idx] = px;
            dst_idx += 1;
            x += 1;
        }
    }

    let has_alpha = if force_opaque {
        false
    } else {
        const RGB_MASK_FF: [u8; 16] = [
            0xFF, 0xFF, 0xFF, 0, 0xFF, 0xFF, 0xFF, 0, 0xFF, 0xFF, 0xFF, 0, 0xFF, 0xFF, 0xFF, 0,
        ];
        let mask_ff = unsafe { vld1q_u8(RGB_MASK_FF.as_ptr()) };
        let only_alpha = vorrq_u8(alpha_acc, mask_ff);
        vminvq_u8(only_alpha) != 0xFF || alpha_scalar != 0xFF
    };
    (has_alpha, false, first_px)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn emit_16_lut_neon(
    idx: core::arch::aarch64::uint8x16_t,
    t0: core::arch::aarch64::uint8x16_t,
    t1: core::arch::aarch64::uint8x16_t,
    t2: core::arch::aarch64::uint8x16_t,
    t3: core::arch::aarch64::uint8x16_t,
    out_ptr: *mut u8,
) {
    use core::arch::aarch64::{uint8x16x4_t, vqtbl1q_u8, vst4q_u8};
    let c0 = vqtbl1q_u8(t0, idx);
    let c1 = vqtbl1q_u8(t1, idx);
    let c2 = vqtbl1q_u8(t2, idx);
    let c3 = vqtbl1q_u8(t3, idx);
    unsafe { vst4q_u8(out_ptr, uint8x16x4_t(c0, c1, c2, c3)) };
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn unpack_bilevel_row_neon(src: &[u8], lut: &[u32; 2], dst: &mut [u8]) {
    use core::arch::aarch64::{
        uint8x16x4_t, vandq_u8, vbslq_u8, vdupq_n_u8, vld1q_u8, vst4q_u8, vtstq_u8,
    };
    const BIT_MASKS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let p0 = lut[0].to_le_bytes();
    let p1 = lut[1].to_le_bytes();
    let c0_0 = vdupq_n_u8(p0[0]);
    let c0_1 = vdupq_n_u8(p0[1]);
    let c0_2 = vdupq_n_u8(p0[2]);
    let c0_3 = vdupq_n_u8(p0[3]);
    let c1_0 = vdupq_n_u8(p1[0]);
    let c1_1 = vdupq_n_u8(p1[1]);
    let c1_2 = vdupq_n_u8(p1[2]);
    let c1_3 = vdupq_n_u8(p1[3]);
    let masks = unsafe { vld1q_u8(BIT_MASKS.as_ptr()) };

    let pairs = src.len() >> 1;
    let mut i = 0usize;
    while i < pairs {
        let s0 = src[i * 2];
        let s1 = src[i * 2 + 1];
        let bytes = core::arch::aarch64::vcombine_u8(
            core::arch::aarch64::vdup_n_u8(s0),
            core::arch::aarch64::vdup_n_u8(s1),
        );
        let sel = vtstq_u8(bytes, masks);
        let _ = vandq_u8(bytes, masks);
        let o0 = vbslq_u8(sel, c1_0, c0_0);
        let o1 = vbslq_u8(sel, c1_1, c0_1);
        let o2 = vbslq_u8(sel, c1_2, c0_2);
        let o3 = vbslq_u8(sel, c1_3, c0_3);
        unsafe { vst4q_u8(dst.as_mut_ptr().add(i * 64), uint8x16x4_t(o0, o1, o2, o3)) };
        i += 1;
    }
    if (src.len() & 1) != 0 {
        crate::decoder::unpack_bilevel_row_scalar(&src[pairs * 2..], lut, &mut dst[pairs * 64..]);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn unpack_palette4_row_neon(src: &[u8], lut: &[u32; 4], dst: &mut [u8]) {
    use core::arch::aarch64::{vandq_u8, vdupq_n_u8, vld1q_u8, vshlq_u8};
    const SHIFTS: [i8; 16] = [0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6];
    let (l0, l1, l2, l3) = build_channel_luts4(lut);
    let t0 = unsafe { vld1q_u8(l0.as_ptr()) };
    let t1 = unsafe { vld1q_u8(l1.as_ptr()) };
    let t2 = unsafe { vld1q_u8(l2.as_ptr()) };
    let t3 = unsafe { vld1q_u8(l3.as_ptr()) };
    let shifts = unsafe { vld1q_s8(SHIFTS.as_ptr()) };
    let mask3 = vdupq_n_u8(0x03);

    use core::arch::aarch64::vld1q_s8;
    let quads = src.len() >> 2;
    let mut i = 0usize;
    while i < quads {
        let base = i * 4;
        let rep = [
            src[base], src[base], src[base], src[base], src[base + 1], src[base + 1],
            src[base + 1], src[base + 1], src[base + 2], src[base + 2], src[base + 2],
            src[base + 2], src[base + 3], src[base + 3], src[base + 3], src[base + 3],
        ];
        let v = unsafe { vld1q_u8(rep.as_ptr()) };
        let idx = vandq_u8(vshlq_u8(v, shifts), mask3);
        unsafe { emit_16_lut_neon(idx, t0, t1, t2, t3, dst.as_mut_ptr().add(i * 64)) };
        i += 1;
    }
    if quads * 4 < src.len() {
        crate::decoder::unpack_palette4_row_scalar(&src[quads * 4..], lut, &mut dst[quads * 64..]);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn unpack_palette16_row_neon(src: &[u8], lut: &[u32; 16], dst: &mut [u8]) {
    use core::arch::aarch64::{vandq_u8, vdupq_n_u8, vld1_u8, vld1q_u8, vshr_n_u8, vzip1_u8, vzip2_u8, vcombine_u8, vand_u8, vdup_n_u8};
    let (l0, l1, l2, l3) = build_channel_luts16(lut);
    let t0 = unsafe { vld1q_u8(l0.as_ptr()) };
    let t1 = unsafe { vld1q_u8(l1.as_ptr()) };
    let t2 = unsafe { vld1q_u8(l2.as_ptr()) };
    let t3 = unsafe { vld1q_u8(l3.as_ptr()) };
    let mask_f = vdup_n_u8(0x0F);
    let _ = vandq_u8(vdupq_n_u8(0), vdupq_n_u8(0));

    let octs = src.len() >> 3;
    let mut i = 0usize;
    while i < octs {
        let v = unsafe { vld1_u8(src.as_ptr().add(i * 8)) };
        let lo = vand_u8(v, mask_f);
        let hi = vshr_n_u8(v, 4);
        let idx = vcombine_u8(vzip1_u8(lo, hi), vzip2_u8(lo, hi));
        unsafe { emit_16_lut_neon(idx, t0, t1, t2, t3, dst.as_mut_ptr().add(i * 64)) };
        i += 1;
    }
    if octs * 8 < src.len() {
        crate::decoder::unpack_palette16_row_scalar(&src[octs * 8..], lut, &mut dst[octs * 64..]);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn swizzle_rgba_row_neon(src: &[u8], dst: &mut [u8], dst_fmt: PixelFormat) {
    use core::arch::aarch64::{vld1q_u8, vorrq_u8, vqtbl1q_u8, vst1q_u8};
    if dst_fmt == PixelFormat::Rgba8 {
        dst.copy_from_slice(src);
        return;
    }
    const SWIZZLE_BGRA: [u8; 16] = [2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15];
    const FORCE_ALPHA_BYTES: [u8; 16] = [
        0, 0, 0, 0xFF, 0, 0, 0, 0xFF, 0, 0, 0, 0xFF, 0, 0, 0, 0xFF,
    ];
    let swap_rb = matches!(dst_fmt, PixelFormat::Bgra8 | PixelFormat::Bgrx8);
    let force_opaque = matches!(dst_fmt, PixelFormat::Rgbx8 | PixelFormat::Bgrx8);
    let tbl = unsafe { vld1q_u8(SWIZZLE_BGRA.as_ptr()) };
    let alpha_or = unsafe { vld1q_u8(FORCE_ALPHA_BYTES.as_ptr()) };
    let simd_bytes = src.len() & !15;
    let mut off = 0usize;
    while off < simd_bytes {
        let mut v = unsafe { vld1q_u8(src.as_ptr().add(off)) };
        if swap_rb {
            v = vqtbl1q_u8(v, tbl);
        }
        if force_opaque {
            v = vorrq_u8(v, alpha_or);
        }
        unsafe { vst1q_u8(dst.as_mut_ptr().add(off), v) };
        off += 16;
    }
    if off < src.len() {
        crate::decoder::swizzle_rgba_row_scalar(&src[off..], &mut dst[off..], dst_fmt);
    }
}

// =============================================================================
// x86_64 AVX2 (256-bit) & SSSE3 (128-bit)
// =============================================================================

#[cfg(all(target_arch = "x86_64", any(target_feature = "avx2", feature = "std")))]
#[target_feature(enable = "avx2")]
unsafe fn normalize_and_probe_avx2(tile: &TileView<'_>, dst: &mut [u32]) -> (bool, bool, u32) {
    use core::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_cmpeq_epi32, _mm256_loadu_si256, _mm256_movemask_epi8,
        _mm256_or_si256, _mm256_set1_epi32, _mm256_setr_epi8, _mm256_shuffle_epi8,
        _mm256_storeu_si256,
    };

    let swap_rb = matches!(tile.format, PixelFormat::Bgra8 | PixelFormat::Bgrx8);
    let force_opaque = matches!(tile.format, PixelFormat::Rgbx8 | PixelFormat::Bgrx8);
    let first_raw = u32::from_le_bytes([tile.data[0], tile.data[1], tile.data[2], tile.data[3]]);
    let first_px = normalize_single_pixel(&tile.data[..4], tile.format).0;
    let raw_mask = if force_opaque { 0x00FF_FFFFu32 } else { 0xFFFF_FFFFu32 };
    let first_masked_raw = first_raw & raw_mask;
    let first_raw_vec = _mm256_set1_epi32(first_masked_raw as i32);
    let raw_mask_vec = _mm256_set1_epi32(raw_mask as i32);
    let simd_pixels = tile.width & !7;

    let mut first_diff_row: Option<usize> = None;
    'probe: for y in 0..tile.height {
        let row = &tile.data[y * tile.stride..y * tile.stride + tile.width * 4];
        let mut x = 0usize;
        while x < simd_pixels {
            let mut v: __m256i =
                unsafe { _mm256_loadu_si256(row.as_ptr().add(x * 4).cast::<__m256i>()) };
            if force_opaque {
                v = _mm256_and_si256(v, raw_mask_vec);
            }
            if _mm256_movemask_epi8(_mm256_cmpeq_epi32(v, first_raw_vec)) != -1 {
                first_diff_row = Some(y);
                break 'probe;
            }
            x += 8;
        }
        while x < tile.width {
            let off = x * 4;
            let raw = u32::from_le_bytes([row[off], row[off + 1], row[off + 2], row[off + 3]]);
            if (raw & raw_mask) != first_masked_raw {
                first_diff_row = Some(y);
                break 'probe;
            }
            x += 1;
        }
    }

    let Some(y_diff) = first_diff_row else {
        let (_, fa) = normalize_single_pixel(&tile.data[..4], tile.format);
        return (fa != 0xFF, true, first_px);
    };

    let prefix = y_diff * tile.width;
    dst[..prefix].fill(first_px);

    let swizzle_tbl = _mm256_setr_epi8(
        2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15,
        2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15,
    );
    let alpha_or = _mm256_set1_epi32(0xFF00_0000u32 as i32);
    let mut alpha_acc = _mm256_set1_epi32(-1);
    let mut alpha_scalar = if force_opaque { 0xFFu8 } else { tile.data[3] };
    let mut dst_idx = prefix;

    for y in y_diff..tile.height {
        let row = &tile.data[y * tile.stride..y * tile.stride + tile.width * 4];
        let mut x = 0usize;
        while x < simd_pixels {
            let mut v: __m256i =
                unsafe { _mm256_loadu_si256(row.as_ptr().add(x * 4).cast::<__m256i>()) };
            if swap_rb {
                v = _mm256_shuffle_epi8(v, swizzle_tbl);
            }
            if force_opaque {
                v = _mm256_or_si256(v, alpha_or);
            } else {
                alpha_acc = _mm256_and_si256(alpha_acc, v);
            }
            unsafe {
                _mm256_storeu_si256(dst.as_mut_ptr().add(dst_idx).cast::<__m256i>(), v);
            }
            dst_idx += 8;
            x += 8;
        }
        while x < tile.width {
            let (px, a) = normalize_single_pixel(&row[x * 4..x * 4 + 4], tile.format);
            alpha_scalar &= a;
            dst[dst_idx] = px;
            dst_idx += 1;
            x += 1;
        }
    }

    let has_alpha = if force_opaque {
        false
    } else {
        let cmp = _mm256_cmpeq_epi32(_mm256_and_si256(alpha_acc, alpha_or), alpha_or);
        _mm256_movemask_epi8(cmp) != -1 || alpha_scalar != 0xFF
    };
    (has_alpha, false, first_px)
}

#[cfg(all(target_arch = "x86_64", any(target_feature = "ssse3", target_feature = "avx2", feature = "std")))]
#[target_feature(enable = "ssse3")]
unsafe fn normalize_and_probe_ssse3(tile: &TileView<'_>, dst: &mut [u32]) -> (bool, bool, u32) {
    use core::arch::x86_64::{
        __m128i, _mm_and_si128, _mm_cmpeq_epi32, _mm_loadu_si128, _mm_movemask_epi8,
        _mm_or_si128, _mm_set1_epi32, _mm_setr_epi8, _mm_shuffle_epi8, _mm_storeu_si128,
    };

    let swap_rb = matches!(tile.format, PixelFormat::Bgra8 | PixelFormat::Bgrx8);
    let force_opaque = matches!(tile.format, PixelFormat::Rgbx8 | PixelFormat::Bgrx8);
    let first_raw = u32::from_le_bytes([tile.data[0], tile.data[1], tile.data[2], tile.data[3]]);
    let first_px = normalize_single_pixel(&tile.data[..4], tile.format).0;
    let raw_mask = if force_opaque { 0x00FF_FFFFu32 } else { 0xFFFF_FFFFu32 };
    let first_masked_raw = first_raw & raw_mask;
    let first_raw_vec = _mm_set1_epi32(first_masked_raw as i32);
    let raw_mask_vec = _mm_set1_epi32(raw_mask as i32);
    let simd_pixels = tile.width & !3;

    let mut first_diff_row: Option<usize> = None;
    'probe: for y in 0..tile.height {
        let row = &tile.data[y * tile.stride..y * tile.stride + tile.width * 4];
        let mut x = 0usize;
        while x < simd_pixels {
            let mut v: __m128i =
                unsafe { _mm_loadu_si128(row.as_ptr().add(x * 4).cast::<__m128i>()) };
            if force_opaque {
                v = _mm_and_si128(v, raw_mask_vec);
            }
            if _mm_movemask_epi8(_mm_cmpeq_epi32(v, first_raw_vec)) != 0xFFFF {
                first_diff_row = Some(y);
                break 'probe;
            }
            x += 4;
        }
        while x < tile.width {
            let off = x * 4;
            let raw = u32::from_le_bytes([row[off], row[off + 1], row[off + 2], row[off + 3]]);
            if (raw & raw_mask) != first_masked_raw {
                first_diff_row = Some(y);
                break 'probe;
            }
            x += 1;
        }
    }

    let Some(y_diff) = first_diff_row else {
        let (_, fa) = normalize_single_pixel(&tile.data[..4], tile.format);
        return (fa != 0xFF, true, first_px);
    };

    let prefix = y_diff * tile.width;
    dst[..prefix].fill(first_px);

    let swizzle_tbl = _mm_setr_epi8(2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15);
    let alpha_or = _mm_set1_epi32(0xFF00_0000u32 as i32);
    let mut alpha_acc = _mm_set1_epi32(-1);
    let mut alpha_scalar = if force_opaque { 0xFFu8 } else { tile.data[3] };
    let mut dst_idx = prefix;

    for y in y_diff..tile.height {
        let row = &tile.data[y * tile.stride..y * tile.stride + tile.width * 4];
        let mut x = 0usize;
        while x < simd_pixels {
            let mut v: __m128i =
                unsafe { _mm_loadu_si128(row.as_ptr().add(x * 4).cast::<__m128i>()) };
            if swap_rb {
                v = _mm_shuffle_epi8(v, swizzle_tbl);
            }
            if force_opaque {
                v = _mm_or_si128(v, alpha_or);
            } else {
                alpha_acc = _mm_and_si128(alpha_acc, v);
            }
            unsafe {
                _mm_storeu_si128(dst.as_mut_ptr().add(dst_idx).cast::<__m128i>(), v);
            }
            dst_idx += 4;
            x += 4;
        }
        while x < tile.width {
            let (px, a) = normalize_single_pixel(&row[x * 4..x * 4 + 4], tile.format);
            alpha_scalar &= a;
            dst[dst_idx] = px;
            dst_idx += 1;
            x += 1;
        }
    }

    let has_alpha = if force_opaque {
        false
    } else {
        let cmp = _mm_cmpeq_epi32(_mm_and_si128(alpha_acc, alpha_or), alpha_or);
        _mm_movemask_epi8(cmp) != 0xFFFF || alpha_scalar != 0xFF
    };
    (has_alpha, false, first_px)
}

#[cfg(all(target_arch = "x86_64", any(target_feature = "avx2", feature = "std")))]
#[target_feature(enable = "avx2")]
unsafe fn emit_32_lut_avx2(
    idx: core::arch::x86_64::__m256i,
    t0: core::arch::x86_64::__m256i,
    t1: core::arch::x86_64::__m256i,
    t2: core::arch::x86_64::__m256i,
    t3: core::arch::x86_64::__m256i,
    out_ptr: *mut u8,
) {
    use core::arch::x86_64::{
        __m256i, _mm256_permute2x128_si256, _mm256_shuffle_epi8, _mm256_storeu_si256,
        _mm256_unpackhi_epi8, _mm256_unpackhi_epi16, _mm256_unpacklo_epi8, _mm256_unpacklo_epi16,
    };
    let c0 = _mm256_shuffle_epi8(t0, idx);
    let c1 = _mm256_shuffle_epi8(t1, idx);
    let c2 = _mm256_shuffle_epi8(t2, idx);
    let c3 = _mm256_shuffle_epi8(t3, idx);

    let c01_lo = _mm256_unpacklo_epi8(c0, c1);
    let c01_hi = _mm256_unpackhi_epi8(c0, c1);
    let c23_lo = _mm256_unpacklo_epi8(c2, c3);
    let c23_hi = _mm256_unpackhi_epi8(c2, c3);

    let p0 = _mm256_unpacklo_epi16(c01_lo, c23_lo);
    let p1 = _mm256_unpackhi_epi16(c01_lo, c23_lo);
    let p2 = _mm256_unpacklo_epi16(c01_hi, c23_hi);
    let p3 = _mm256_unpackhi_epi16(c01_hi, c23_hi);

    unsafe {
        _mm256_storeu_si256(
            out_ptr.cast::<__m256i>(),
            _mm256_permute2x128_si256::<0x20>(p0, p1),
        );
        _mm256_storeu_si256(
            out_ptr.add(32).cast::<__m256i>(),
            _mm256_permute2x128_si256::<0x20>(p2, p3),
        );
        _mm256_storeu_si256(
            out_ptr.add(64).cast::<__m256i>(),
            _mm256_permute2x128_si256::<0x31>(p0, p1),
        );
        _mm256_storeu_si256(
            out_ptr.add(96).cast::<__m256i>(),
            _mm256_permute2x128_si256::<0x31>(p2, p3),
        );
    }
}

#[cfg(all(target_arch = "x86_64", any(target_feature = "avx2", feature = "std")))]
#[target_feature(enable = "avx2")]
unsafe fn unpack_bilevel_row_avx2(src: &[u8], lut: &[u32; 2], dst: &mut [u8]) {
    use core::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm256_and_si256, _mm256_broadcastsi128_si256,
        _mm256_cmpeq_epi8, _mm256_set1_epi8, _mm256_setr_epi8,
    };
    let mut l0 = [0u8; 16];
    let mut l1 = [0u8; 16];
    let mut l2 = [0u8; 16];
    let mut l3 = [0u8; 16];
    let b0 = lut[0].to_le_bytes();
    let b1 = lut[1].to_le_bytes();
    l0[0] = b0[0]; l0[1] = b1[0];
    l1[0] = b0[1]; l1[1] = b1[1];
    l2[0] = b0[2]; l2[1] = b1[2];
    l3[0] = b0[3]; l3[1] = b1[3];
    let t0 = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(l0.as_ptr().cast::<__m128i>()) });
    let t1 = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(l1.as_ptr().cast::<__m128i>()) });
    let t2 = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(l2.as_ptr().cast::<__m128i>()) });
    let t3 = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(l3.as_ptr().cast::<__m128i>()) });
    let bit_mask = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
    );
    let one = _mm256_set1_epi8(1);

    let quads = src.len() >> 2;
    let mut i = 0usize;
    while i < quads {
        let base = i * 4;
        let s0 = src[base] as i8;
        let s1 = src[base + 1] as i8;
        let s2 = src[base + 2] as i8;
        let s3 = src[base + 3] as i8;
        let rep = _mm256_setr_epi8(
            s0, s0, s0, s0, s0, s0, s0, s0, s1, s1, s1, s1, s1, s1, s1, s1,
            s2, s2, s2, s2, s2, s2, s2, s2, s3, s3, s3, s3, s3, s3, s3, s3,
        );
        let idx = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(rep, bit_mask), bit_mask), one);
        unsafe { emit_32_lut_avx2(idx, t0, t1, t2, t3, dst.as_mut_ptr().add(i * 128)) };
        i += 1;
    }
    if quads * 4 < src.len() {
        unsafe { unpack_bilevel_row_ssse3(&src[quads * 4..], lut, &mut dst[quads * 128..]) };
    }
}

#[cfg(all(target_arch = "x86_64", any(target_feature = "avx2", feature = "std")))]
#[target_feature(enable = "avx2")]
unsafe fn unpack_palette4_row_avx2(src: &[u8], lut: &[u32; 4], dst: &mut [u8]) {
    use core::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm256_and_si256, _mm256_broadcastsi128_si256,
        _mm256_set1_epi8, _mm256_setr_epi8, _mm256_srli_epi16, _mm256_unpacklo_epi8,
        _mm256_unpacklo_epi16,
    };
    let (l0, l1, l2, l3) = build_channel_luts4(lut);
    let t0 = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(l0.as_ptr().cast::<__m128i>()) });
    let t1 = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(l1.as_ptr().cast::<__m128i>()) });
    let t2 = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(l2.as_ptr().cast::<__m128i>()) });
    let t3 = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(l3.as_ptr().cast::<__m128i>()) });
    let mask3 = _mm256_set1_epi8(0x03);

    let octs = src.len() >> 3;
    let mut i = 0usize;
    while i < octs {
        let b = i * 8;
        let v = _mm256_setr_epi8(
            src[b] as i8, src[b + 1] as i8, src[b + 2] as i8, src[b + 3] as i8,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            src[b + 4] as i8, src[b + 5] as i8, src[b + 6] as i8, src[b + 7] as i8,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        );
        let p0 = _mm256_and_si256(v, mask3);
        let p1 = _mm256_and_si256(_mm256_srli_epi16(v, 2), mask3);
        let p2 = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask3);
        let p3 = _mm256_and_si256(_mm256_srli_epi16(v, 6), mask3);
        let idx = _mm256_unpacklo_epi16(
            _mm256_unpacklo_epi8(p0, p1),
            _mm256_unpacklo_epi8(p2, p3),
        );
        unsafe { emit_32_lut_avx2(idx, t0, t1, t2, t3, dst.as_mut_ptr().add(i * 128)) };
        i += 1;
    }
    if octs * 8 < src.len() {
        unsafe { unpack_palette4_row_ssse3(&src[octs * 8..], lut, &mut dst[octs * 128..]) };
    }
}

#[cfg(all(target_arch = "x86_64", any(target_feature = "avx2", feature = "std")))]
#[target_feature(enable = "avx2")]
unsafe fn unpack_palette16_row_avx2(src: &[u8], lut: &[u32; 16], dst: &mut [u8]) {
    use core::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm256_and_si256, _mm256_broadcastsi128_si256,
        _mm256_castsi128_si256, _mm256_permute4x64_epi64, _mm256_set1_epi8, _mm256_srli_epi16,
        _mm256_unpacklo_epi8,
    };
    let (l0, l1, l2, l3) = build_channel_luts16(lut);
    let t0 = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(l0.as_ptr().cast::<__m128i>()) });
    let t1 = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(l1.as_ptr().cast::<__m128i>()) });
    let t2 = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(l2.as_ptr().cast::<__m128i>()) });
    let t3 = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(l3.as_ptr().cast::<__m128i>()) });
    let mask_f = _mm256_set1_epi8(0x0F);

    let chunks16 = src.len() >> 4;
    let mut i = 0usize;
    while i < chunks16 {
        let v128 = unsafe { _mm_loadu_si128(src.as_ptr().add(i * 16).cast::<__m128i>()) };
        let v = _mm256_permute4x64_epi64::<0x50>(_mm256_castsi128_si256(v128));
        let lo = _mm256_and_si256(v, mask_f);
        let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask_f);
        let idx = _mm256_unpacklo_epi8(lo, hi);
        unsafe { emit_32_lut_avx2(idx, t0, t1, t2, t3, dst.as_mut_ptr().add(i * 128)) };
        i += 1;
    }
    if chunks16 * 16 < src.len() {
        unsafe { unpack_palette16_row_ssse3(&src[chunks16 * 16..], lut, &mut dst[chunks16 * 128..]) };
    }
}

#[cfg(all(target_arch = "x86_64", any(target_feature = "avx2", feature = "std")))]
#[target_feature(enable = "avx2")]
unsafe fn swizzle_rgba_row_avx2(src: &[u8], dst: &mut [u8], dst_fmt: PixelFormat) {
    use core::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm256_or_si256, _mm256_set1_epi32, _mm256_setr_epi8,
        _mm256_shuffle_epi8, _mm256_storeu_si256,
    };
    if dst_fmt == PixelFormat::Rgba8 {
        dst.copy_from_slice(src);
        return;
    }
    let swap_rb = matches!(dst_fmt, PixelFormat::Bgra8 | PixelFormat::Bgrx8);
    let force_opaque = matches!(dst_fmt, PixelFormat::Rgbx8 | PixelFormat::Bgrx8);
    let tbl = _mm256_setr_epi8(
        2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15,
        2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15,
    );
    let alpha_or = _mm256_set1_epi32(0xFF00_0000u32 as i32);
    let simd_bytes = src.len() & !31;
    let mut off = 0usize;
    while off < simd_bytes {
        let mut v = unsafe { _mm256_loadu_si256(src.as_ptr().add(off).cast::<__m256i>()) };
        if swap_rb {
            v = _mm256_shuffle_epi8(v, tbl);
        }
        if force_opaque {
            v = _mm256_or_si256(v, alpha_or);
        }
        unsafe { _mm256_storeu_si256(dst.as_mut_ptr().add(off).cast::<__m256i>(), v) };
        off += 32;
    }
    if off < src.len() {
        unsafe { swizzle_rgba_row_ssse3(&src[off..], &mut dst[off..], dst_fmt) };
    }
}

#[cfg(all(target_arch = "x86_64", any(target_feature = "ssse3", target_feature = "avx2", feature = "std")))]
#[target_feature(enable = "ssse3")]
unsafe fn emit_16_lut_ssse3(
    idx: core::arch::x86_64::__m128i,
    t0: core::arch::x86_64::__m128i,
    t1: core::arch::x86_64::__m128i,
    t2: core::arch::x86_64::__m128i,
    t3: core::arch::x86_64::__m128i,
    out_ptr: *mut u8,
) {
    use core::arch::x86_64::{
        __m128i, _mm_shuffle_epi8, _mm_storeu_si128, _mm_unpackhi_epi8, _mm_unpackhi_epi16,
        _mm_unpacklo_epi8, _mm_unpacklo_epi16,
    };
    let c0 = _mm_shuffle_epi8(t0, idx);
    let c1 = _mm_shuffle_epi8(t1, idx);
    let c2 = _mm_shuffle_epi8(t2, idx);
    let c3 = _mm_shuffle_epi8(t3, idx);

    let c01_lo = _mm_unpacklo_epi8(c0, c1);
    let c01_hi = _mm_unpackhi_epi8(c0, c1);
    let c23_lo = _mm_unpacklo_epi8(c2, c3);
    let c23_hi = _mm_unpackhi_epi8(c2, c3);

    unsafe {
        _mm_storeu_si128(out_ptr.cast::<__m128i>(), _mm_unpacklo_epi16(c01_lo, c23_lo));
        _mm_storeu_si128(out_ptr.add(16).cast::<__m128i>(), _mm_unpackhi_epi16(c01_lo, c23_lo));
        _mm_storeu_si128(out_ptr.add(32).cast::<__m128i>(), _mm_unpacklo_epi16(c01_hi, c23_hi));
        _mm_storeu_si128(out_ptr.add(48).cast::<__m128i>(), _mm_unpackhi_epi16(c01_hi, c23_hi));
    }
}

#[cfg(all(target_arch = "x86_64", any(target_feature = "ssse3", target_feature = "avx2", feature = "std")))]
#[target_feature(enable = "ssse3")]
unsafe fn unpack_bilevel_row_ssse3(src: &[u8], lut: &[u32; 2], dst: &mut [u8]) {
    use core::arch::x86_64::{
        __m128i, _mm_and_si128, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_set1_epi8, _mm_setr_epi8,
    };
    let mut l0 = [0u8; 16];
    let mut l1 = [0u8; 16];
    let mut l2 = [0u8; 16];
    let mut l3 = [0u8; 16];
    let b0 = lut[0].to_le_bytes();
    let b1 = lut[1].to_le_bytes();
    l0[0] = b0[0]; l0[1] = b1[0];
    l1[0] = b0[1]; l1[1] = b1[1];
    l2[0] = b0[2]; l2[1] = b1[2];
    l3[0] = b0[3]; l3[1] = b1[3];
    let t0 = unsafe { _mm_loadu_si128(l0.as_ptr().cast::<__m128i>()) };
    let t1 = unsafe { _mm_loadu_si128(l1.as_ptr().cast::<__m128i>()) };
    let t2 = unsafe { _mm_loadu_si128(l2.as_ptr().cast::<__m128i>()) };
    let t3 = unsafe { _mm_loadu_si128(l3.as_ptr().cast::<__m128i>()) };
    let bit_mask = _mm_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
    );
    let one = _mm_set1_epi8(1);

    let pairs = src.len() >> 1;
    let mut i = 0usize;
    while i < pairs {
        let s0 = src[i * 2] as i8;
        let s1 = src[i * 2 + 1] as i8;
        let rep = _mm_setr_epi8(s0, s0, s0, s0, s0, s0, s0, s0, s1, s1, s1, s1, s1, s1, s1, s1);
        let idx = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(rep, bit_mask), bit_mask), one);
        unsafe { emit_16_lut_ssse3(idx, t0, t1, t2, t3, dst.as_mut_ptr().add(i * 64)) };
        i += 1;
    }
    if (src.len() & 1) != 0 {
        crate::decoder::unpack_bilevel_row_scalar(&src[pairs * 2..], lut, &mut dst[pairs * 64..]);
    }
}

#[cfg(all(target_arch = "x86_64", any(target_feature = "ssse3", target_feature = "avx2", feature = "std")))]
#[target_feature(enable = "ssse3")]
unsafe fn unpack_palette4_row_ssse3(src: &[u8], lut: &[u32; 4], dst: &mut [u8]) {
    use core::arch::x86_64::{
        __m128i, _mm_and_si128, _mm_loadu_si128, _mm_set1_epi8, _mm_setr_epi8, _mm_srli_epi16,
        _mm_unpacklo_epi8, _mm_unpacklo_epi16,
    };
    let (l0, l1, l2, l3) = build_channel_luts4(lut);
    let t0 = unsafe { _mm_loadu_si128(l0.as_ptr().cast::<__m128i>()) };
    let t1 = unsafe { _mm_loadu_si128(l1.as_ptr().cast::<__m128i>()) };
    let t2 = unsafe { _mm_loadu_si128(l2.as_ptr().cast::<__m128i>()) };
    let t3 = unsafe { _mm_loadu_si128(l3.as_ptr().cast::<__m128i>()) };
    let mask3 = _mm_set1_epi8(0x03);

    let quads = src.len() >> 2;
    let mut i = 0usize;
    while i < quads {
        let base = i * 4;
        let v = _mm_setr_epi8(
            src[base] as i8, src[base + 1] as i8, src[base + 2] as i8, src[base + 3] as i8,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        );
        let p0 = _mm_and_si128(v, mask3);
        let p1 = _mm_and_si128(_mm_srli_epi16(v, 2), mask3);
        let p2 = _mm_and_si128(_mm_srli_epi16(v, 4), mask3);
        let p3 = _mm_and_si128(_mm_srli_epi16(v, 6), mask3);
        let idx = _mm_unpacklo_epi16(_mm_unpacklo_epi8(p0, p1), _mm_unpacklo_epi8(p2, p3));
        unsafe { emit_16_lut_ssse3(idx, t0, t1, t2, t3, dst.as_mut_ptr().add(i * 64)) };
        i += 1;
    }
    if quads * 4 < src.len() {
        crate::decoder::unpack_palette4_row_scalar(&src[quads * 4..], lut, &mut dst[quads * 64..]);
    }
}

#[cfg(all(target_arch = "x86_64", any(target_feature = "ssse3", target_feature = "avx2", feature = "std")))]
#[target_feature(enable = "ssse3")]
unsafe fn unpack_palette16_row_ssse3(src: &[u8], lut: &[u32; 16], dst: &mut [u8]) {
    use core::arch::x86_64::{
        __m128i, _mm_and_si128, _mm_loadl_epi64, _mm_loadu_si128, _mm_set1_epi8, _mm_srli_epi16,
        _mm_unpacklo_epi8,
    };
    let (l0, l1, l2, l3) = build_channel_luts16(lut);
    let t0 = unsafe { _mm_loadu_si128(l0.as_ptr().cast::<__m128i>()) };
    let t1 = unsafe { _mm_loadu_si128(l1.as_ptr().cast::<__m128i>()) };
    let t2 = unsafe { _mm_loadu_si128(l2.as_ptr().cast::<__m128i>()) };
    let t3 = unsafe { _mm_loadu_si128(l3.as_ptr().cast::<__m128i>()) };
    let mask_f = _mm_set1_epi8(0x0F);

    let octs = src.len() >> 3;
    let mut i = 0usize;
    while i < octs {
        let v = unsafe { _mm_loadl_epi64(src.as_ptr().add(i * 8).cast::<__m128i>()) };
        let lo = _mm_and_si128(v, mask_f);
        let hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask_f);
        let idx = _mm_unpacklo_epi8(lo, hi);
        unsafe { emit_16_lut_ssse3(idx, t0, t1, t2, t3, dst.as_mut_ptr().add(i * 64)) };
        i += 1;
    }
    if octs * 8 < src.len() {
        crate::decoder::unpack_palette16_row_scalar(&src[octs * 8..], lut, &mut dst[octs * 64..]);
    }
}

#[cfg(all(target_arch = "x86_64", any(target_feature = "ssse3", target_feature = "avx2", feature = "std")))]
#[target_feature(enable = "ssse3")]
unsafe fn swizzle_rgba_row_ssse3(src: &[u8], dst: &mut [u8], dst_fmt: PixelFormat) {
    use core::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm_or_si128, _mm_set1_epi32, _mm_setr_epi8, _mm_shuffle_epi8,
        _mm_storeu_si128,
    };
    if dst_fmt == PixelFormat::Rgba8 {
        dst.copy_from_slice(src);
        return;
    }
    let swap_rb = matches!(dst_fmt, PixelFormat::Bgra8 | PixelFormat::Bgrx8);
    let force_opaque = matches!(dst_fmt, PixelFormat::Rgbx8 | PixelFormat::Bgrx8);
    let tbl = _mm_setr_epi8(2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15);
    let alpha_or = _mm_set1_epi32(0xFF00_0000u32 as i32);
    let simd_bytes = src.len() & !15;
    let mut off = 0usize;
    while off < simd_bytes {
        let mut v = unsafe { _mm_loadu_si128(src.as_ptr().add(off).cast::<__m128i>()) };
        if swap_rb {
            v = _mm_shuffle_epi8(v, tbl);
        }
        if force_opaque {
            v = _mm_or_si128(v, alpha_or);
        }
        unsafe { _mm_storeu_si128(dst.as_mut_ptr().add(off).cast::<__m128i>(), v) };
        off += 16;
    }
    if off < src.len() {
        crate::decoder::swizzle_rgba_row_scalar(&src[off..], &mut dst[off..], dst_fmt);
    }
}

// =============================================================================
// WASM32 simd128
// =============================================================================

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
unsafe fn normalize_and_probe_wasm_simd128(
    tile: &TileView<'_>,
    dst: &mut [u32],
) -> (bool, bool, u32) {
    use core::arch::wasm32::{
        i8x16, i8x16_swizzle, u32x4_all_true, u32x4_eq, u32x4_splat, v128, v128_and, v128_load,
        v128_or, v128_store,
    };

    let swap_rb = matches!(tile.format, PixelFormat::Bgra8 | PixelFormat::Bgrx8);
    let force_opaque = matches!(tile.format, PixelFormat::Rgbx8 | PixelFormat::Bgrx8);
    let first_raw = u32::from_le_bytes([tile.data[0], tile.data[1], tile.data[2], tile.data[3]]);
    let first_px = normalize_single_pixel(&tile.data[..4], tile.format).0;
    let raw_mask = if force_opaque { 0x00FF_FFFFu32 } else { 0xFFFF_FFFFu32 };
    let first_masked_raw = first_raw & raw_mask;
    let first_raw_vec = u32x4_splat(first_masked_raw);
    let raw_mask_vec = u32x4_splat(raw_mask);
    let simd_pixels = tile.width & !3;

    let mut first_diff_row: Option<usize> = None;
    'probe: for y in 0..tile.height {
        let row = &tile.data[y * tile.stride..y * tile.stride + tile.width * 4];
        let mut x = 0usize;
        while x < simd_pixels {
            let mut v: v128 = unsafe { v128_load(row.as_ptr().add(x * 4).cast::<v128>()) };
            if force_opaque {
                v = v128_and(v, raw_mask_vec);
            }
            if !u32x4_all_true(u32x4_eq(v, first_raw_vec)) {
                first_diff_row = Some(y);
                break 'probe;
            }
            x += 4;
        }
        while x < tile.width {
            let off = x * 4;
            let raw = u32::from_le_bytes([row[off], row[off + 1], row[off + 2], row[off + 3]]);
            if (raw & raw_mask) != first_masked_raw {
                first_diff_row = Some(y);
                break 'probe;
            }
            x += 1;
        }
    }

    let Some(y_diff) = first_diff_row else {
        let (_, fa) = normalize_single_pixel(&tile.data[..4], tile.format);
        return (fa != 0xFF, true, first_px);
    };

    let prefix = y_diff * tile.width;
    dst[..prefix].fill(first_px);

    let swizzle_tbl = i8x16(2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15);
    let alpha_or = u32x4_splat(0xFF00_0000);
    let mut alpha_acc = u32x4_splat(0xFFFF_FFFF);
    let mut alpha_scalar = if force_opaque { 0xFFu8 } else { tile.data[3] };
    let mut dst_idx = prefix;

    for y in y_diff..tile.height {
        let row = &tile.data[y * tile.stride..y * tile.stride + tile.width * 4];
        let mut x = 0usize;
        while x < simd_pixels {
            let mut v: v128 = unsafe { v128_load(row.as_ptr().add(x * 4).cast::<v128>()) };
            if swap_rb {
                v = i8x16_swizzle(v, swizzle_tbl);
            }
            if force_opaque {
                v = v128_or(v, alpha_or);
            } else {
                alpha_acc = v128_and(alpha_acc, v);
            }
            unsafe {
                v128_store(dst.as_mut_ptr().add(dst_idx).cast::<v128>(), v);
            }
            dst_idx += 4;
            x += 4;
        }
        while x < tile.width {
            let (px, a) = normalize_single_pixel(&row[x * 4..x * 4 + 4], tile.format);
            alpha_scalar &= a;
            dst[dst_idx] = px;
            dst_idx += 1;
            x += 1;
        }
    }

    let has_alpha = if force_opaque {
        false
    } else {
        !u32x4_all_true(u32x4_eq(v128_and(alpha_acc, alpha_or), alpha_or)) || alpha_scalar != 0xFF
    };
    (has_alpha, false, first_px)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
unsafe fn emit_16_lut_wasm_simd128(
    idx: core::arch::wasm32::v128,
    t0: core::arch::wasm32::v128,
    t1: core::arch::wasm32::v128,
    t2: core::arch::wasm32::v128,
    t3: core::arch::wasm32::v128,
    out_ptr: *mut u8,
) {
    use core::arch::wasm32::{i8x16_swizzle, u8x16_shuffle, u16x8_shuffle, v128, v128_store};
    let c0 = i8x16_swizzle(t0, idx);
    let c1 = i8x16_swizzle(t1, idx);
    let c2 = i8x16_swizzle(t2, idx);
    let c3 = i8x16_swizzle(t3, idx);

    let c01_lo = u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(c0, c1);
    let c01_hi = u8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(c0, c1);
    let c23_lo = u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(c2, c3);
    let c23_hi = u8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(c2, c3);

    unsafe {
        v128_store(
            out_ptr.cast::<v128>(),
            u16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(c01_lo, c23_lo),
        );
        v128_store(
            out_ptr.add(16).cast::<v128>(),
            u16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(c01_lo, c23_lo),
        );
        v128_store(
            out_ptr.add(32).cast::<v128>(),
            u16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(c01_hi, c23_hi),
        );
        v128_store(
            out_ptr.add(48).cast::<v128>(),
            u16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(c01_hi, c23_hi),
        );
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
unsafe fn unpack_bilevel_row_wasm_simd128(src: &[u8], lut: &[u32; 2], dst: &mut [u8]) {
    use core::arch::wasm32::{i8x16, u8x16_eq, u8x16_splat, v128, v128_and, v128_load};
    let mut l0 = [0u8; 16];
    let mut l1 = [0u8; 16];
    let mut l2 = [0u8; 16];
    let mut l3 = [0u8; 16];
    let b0 = lut[0].to_le_bytes();
    let b1 = lut[1].to_le_bytes();
    l0[0] = b0[0]; l0[1] = b1[0];
    l1[0] = b0[1]; l1[1] = b1[1];
    l2[0] = b0[2]; l2[1] = b1[2];
    l3[0] = b0[3]; l3[1] = b1[3];
    let t0 = unsafe { v128_load(l0.as_ptr().cast::<v128>()) };
    let t1 = unsafe { v128_load(l1.as_ptr().cast::<v128>()) };
    let t2 = unsafe { v128_load(l2.as_ptr().cast::<v128>()) };
    let t3 = unsafe { v128_load(l3.as_ptr().cast::<v128>()) };
    let bit_mask = i8x16(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
    let one = u8x16_splat(1);

    let pairs = src.len() >> 1;
    let mut i = 0usize;
    while i < pairs {
        let s0 = src[i * 2] as i8;
        let s1 = src[i * 2 + 1] as i8;
        let rep = i8x16(s0, s0, s0, s0, s0, s0, s0, s0, s1, s1, s1, s1, s1, s1, s1, s1);
        let idx = v128_and(u8x16_eq(v128_and(rep, bit_mask), bit_mask), one);
        unsafe { emit_16_lut_wasm_simd128(idx, t0, t1, t2, t3, dst.as_mut_ptr().add(i * 64)) };
        i += 1;
    }
    if (src.len() & 1) != 0 {
        crate::decoder::unpack_bilevel_row_scalar(&src[pairs * 2..], lut, &mut dst[pairs * 64..]);
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
unsafe fn unpack_palette4_row_wasm_simd128(src: &[u8], lut: &[u32; 4], dst: &mut [u8]) {
    use core::arch::wasm32::{i8x16, u8x16_shr, u8x16_shuffle, u8x16_splat, u16x8_shuffle, v128, v128_and, v128_load};
    let (l0, l1, l2, l3) = build_channel_luts4(lut);
    let t0 = unsafe { v128_load(l0.as_ptr().cast::<v128>()) };
    let t1 = unsafe { v128_load(l1.as_ptr().cast::<v128>()) };
    let t2 = unsafe { v128_load(l2.as_ptr().cast::<v128>()) };
    let t3 = unsafe { v128_load(l3.as_ptr().cast::<v128>()) };
    let mask3 = u8x16_splat(0x03);

    let quads = src.len() >> 2;
    let mut i = 0usize;
    while i < quads {
        let base = i * 4;
        let v = i8x16(
            src[base] as i8, src[base + 1] as i8, src[base + 2] as i8, src[base + 3] as i8,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        );
        let p0 = v128_and(v, mask3);
        let p1 = v128_and(u8x16_shr(v, 2), mask3);
        let p2 = v128_and(u8x16_shr(v, 4), mask3);
        let p3 = v128_and(u8x16_shr(v, 6), mask3);
        let p01 = u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(p0, p1);
        let p23 = u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(p2, p3);
        let idx = u16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(p01, p23);
        unsafe { emit_16_lut_wasm_simd128(idx, t0, t1, t2, t3, dst.as_mut_ptr().add(i * 64)) };
        i += 1;
    }
    if quads * 4 < src.len() {
        crate::decoder::unpack_palette4_row_scalar(&src[quads * 4..], lut, &mut dst[quads * 64..]);
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
unsafe fn unpack_palette16_row_wasm_simd128(src: &[u8], lut: &[u32; 16], dst: &mut [u8]) {
    use core::arch::wasm32::{u8x16_shr, u8x16_shuffle, u8x16_splat, v128, v128_and, v128_load, v128_load64_zero};
    let (l0, l1, l2, l3) = build_channel_luts16(lut);
    let t0 = unsafe { v128_load(l0.as_ptr().cast::<v128>()) };
    let t1 = unsafe { v128_load(l1.as_ptr().cast::<v128>()) };
    let t2 = unsafe { v128_load(l2.as_ptr().cast::<v128>()) };
    let t3 = unsafe { v128_load(l3.as_ptr().cast::<v128>()) };
    let mask_f = u8x16_splat(0x0F);

    let octs = src.len() >> 3;
    let mut i = 0usize;
    while i < octs {
        let v = unsafe { v128_load64_zero(src.as_ptr().add(i * 8).cast::<u64>()) };
        let lo = v128_and(v, mask_f);
        let hi = u8x16_shr(v, 4);
        let idx = u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(lo, hi);
        unsafe { emit_16_lut_wasm_simd128(idx, t0, t1, t2, t3, dst.as_mut_ptr().add(i * 64)) };
        i += 1;
    }
    if octs * 8 < src.len() {
        crate::decoder::unpack_palette16_row_scalar(&src[octs * 8..], lut, &mut dst[octs * 64..]);
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
unsafe fn swizzle_rgba_row_wasm_simd128(src: &[u8], dst: &mut [u8], dst_fmt: PixelFormat) {
    use core::arch::wasm32::{i8x16, i8x16_swizzle, u32x4_splat, v128, v128_load, v128_or, v128_store};
    if dst_fmt == PixelFormat::Rgba8 {
        dst.copy_from_slice(src);
        return;
    }
    let swap_rb = matches!(dst_fmt, PixelFormat::Bgra8 | PixelFormat::Bgrx8);
    let force_opaque = matches!(dst_fmt, PixelFormat::Rgbx8 | PixelFormat::Bgrx8);
    let tbl = i8x16(2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15);
    let alpha_or = u32x4_splat(0xFF00_0000);
    let simd_bytes = src.len() & !15;
    let mut off = 0usize;
    while off < simd_bytes {
        let mut v: v128 = unsafe { v128_load(src.as_ptr().add(off).cast::<v128>()) };
        if swap_rb {
            v = i8x16_swizzle(v, tbl);
        }
        if force_opaque {
            v = v128_or(v, alpha_or);
        }
        unsafe { v128_store(dst.as_mut_ptr().add(off).cast::<v128>(), v) };
        off += 16;
    }
    if off < src.len() {
        crate::decoder::swizzle_rgba_row_scalar(&src[off..], &mut dst[off..], dst_fmt);
    }
}
