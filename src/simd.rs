use crate::{PixelFormat, TileView};

/// Dispatches pixel format normalization, alpha probing, and solid-tile detection to stable
/// architecture-specific SIMD intrinsics (`NEON`, `SSSE3`, or WASM `simd128`), falling back to
/// scalar tail handling for trailing `< 4` pixels and unsupported targets.
#[inline]
pub(crate) fn normalize_and_probe(tile: &TileView<'_>, dst: &mut [u32]) -> (bool, bool, u32) {
    #[cfg(target_arch = "aarch64")]
    {
        // Safety: NEON is mandatory on all AArch64 targets.
        unsafe { normalize_and_probe_neon(tile, dst) }
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "ssse3"))]
    {
        // Safety: guarded by compile-time `target_feature = "ssse3"`.
        unsafe { normalize_and_probe_ssse3(tile, dst) }
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(target_feature = "ssse3"),
        feature = "std"
    ))]
    {
        if std::arch::is_x86_feature_detected!("ssse3") {
            // Safety: runtime feature detection confirmed SSSE3 support.
            unsafe { normalize_and_probe_ssse3(tile, dst) }
        } else {
            crate::encoder::normalize_and_probe_scalar(tile, dst)
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        // Safety: guarded by compile-time `target_feature = "simd128"`.
        unsafe { normalize_and_probe_wasm_simd128(tile, dst) }
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", any(target_feature = "ssse3", feature = "std")),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        crate::encoder::normalize_and_probe_scalar(tile, dst)
    }
}

#[cfg_attr(
    not(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", any(target_feature = "ssse3", feature = "std")),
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

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn normalize_and_probe_neon(tile: &TileView<'_>, dst: &mut [u32]) -> (bool, bool, u32) {
    use core::arch::aarch64::{
        uint8x16_t, vandq_u8, vceqq_u32, vdupq_n_u8, vdupq_n_u32, vld1q_u8, vminvq_u8, vminvq_u32,
        vorrq_u8, vqtbl1q_u8, vreinterpretq_u8_u32, vreinterpretq_u32_u8, vst1q_u32,
    };

    const SWIZZLE_BGRA: [u8; 16] = [2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15];
    const FORCE_ALPHA_BYTES: [u8; 16] = [
        0, 0, 0, 0xFF, 0, 0, 0, 0xFF, 0, 0, 0, 0xFF, 0, 0, 0, 0xFF,
    ];

    let swap_rb = matches!(tile.format, PixelFormat::Bgra8 | PixelFormat::Bgrx8);
    let force_opaque = matches!(tile.format, PixelFormat::Rgbx8 | PixelFormat::Bgrx8);

    let first_px = normalize_single_pixel(&tile.data[..4], tile.format).0;
    let first_vec = vdupq_n_u32(first_px);
    let swizzle_tbl: uint8x16_t = unsafe { vld1q_u8(SWIZZLE_BGRA.as_ptr()) };
    let alpha_or: uint8x16_t = unsafe { vld1q_u8(FORCE_ALPHA_BYTES.as_ptr()) };
    let mut alpha_acc: uint8x16_t = vdupq_n_u8(0xFF);
    let mut alpha_scalar = 0xFFu8;
    let mut is_solid = true;
    let mut dst_idx = 0usize;

    for y in 0..tile.height {
        let row = &tile.data[y * tile.stride..y * tile.stride + tile.width * 4];
        let simd_pixels = tile.width & !3;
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
            let vu32 = vreinterpretq_u32_u8(v);
            if is_solid && vminvq_u32(vceqq_u32(vu32, first_vec)) == 0 {
                is_solid = false;
            }
            unsafe {
                vst1q_u32(dst.as_mut_ptr().add(dst_idx), vu32);
            }
            dst_idx += 4;
            x += 4;
        }
        while x < tile.width {
            let (px, a) = normalize_single_pixel(&row[x * 4..x * 4 + 4], tile.format);
            alpha_scalar &= a;
            if px != first_px {
                is_solid = false;
            }
            dst[dst_idx] = px;
            dst_idx += 1;
            x += 1;
        }
    }

    let has_alpha = if force_opaque {
        false
    } else {
        // Mask out R,G,B lanes (force them to 0xFF) so vminvq_u8 checks only Alpha bytes.
        const RGB_MASK_FF: [u8; 16] = [
            0xFF, 0xFF, 0xFF, 0, 0xFF, 0xFF, 0xFF, 0, 0xFF, 0xFF, 0xFF, 0, 0xFF, 0xFF, 0xFF, 0,
        ];
        let mask_ff = unsafe { vld1q_u8(RGB_MASK_FF.as_ptr()) };
        let only_alpha = vorrq_u8(alpha_acc, mask_ff);
        let _ = vreinterpretq_u8_u32(first_vec);
        vminvq_u8(only_alpha) != 0xFF || alpha_scalar != 0xFF
    };
    (has_alpha, is_solid, first_px)
}

#[cfg(all(target_arch = "x86_64", any(target_feature = "ssse3", feature = "std")))]
#[target_feature(enable = "ssse3")]
unsafe fn normalize_and_probe_ssse3(tile: &TileView<'_>, dst: &mut [u32]) -> (bool, bool, u32) {
    use core::arch::x86_64::{
        __m128i, _mm_and_si128, _mm_cmpeq_epi32, _mm_loadu_si128, _mm_movemask_epi8,
        _mm_or_si128, _mm_set1_epi32, _mm_setr_epi8, _mm_shuffle_epi8, _mm_storeu_si128,
    };

    let swap_rb = matches!(tile.format, PixelFormat::Bgra8 | PixelFormat::Bgrx8);
    let force_opaque = matches!(tile.format, PixelFormat::Rgbx8 | PixelFormat::Bgrx8);

    let first_px = normalize_single_pixel(&tile.data[..4], tile.format).0;
    let first_vec = _mm_set1_epi32(first_px as i32);
    let swizzle_tbl = _mm_setr_epi8(2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15);
    let alpha_or = _mm_set1_epi32(0xFF00_0000u32 as i32);
    let mut alpha_acc = _mm_set1_epi32(-1);
    let mut alpha_scalar = 0xFFu8;
    let mut is_solid = true;
    let mut dst_idx = 0usize;

    for y in 0..tile.height {
        let row = &tile.data[y * tile.stride..y * tile.stride + tile.width * 4];
        let simd_pixels = tile.width & !3;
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
            if is_solid && _mm_movemask_epi8(_mm_cmpeq_epi32(v, first_vec)) != 0xFFFF {
                is_solid = false;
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
            if px != first_px {
                is_solid = false;
            }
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
    (has_alpha, is_solid, first_px)
}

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

    let first_px = normalize_single_pixel(&tile.data[..4], tile.format).0;
    let first_vec = u32x4_splat(first_px);
    let swizzle_tbl = i8x16(2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15);
    let alpha_or = u32x4_splat(0xFF00_0000);
    let mut alpha_acc = u32x4_splat(0xFFFF_FFFF);
    let mut alpha_scalar = 0xFFu8;
    let mut is_solid = true;
    let mut dst_idx = 0usize;

    for y in 0..tile.height {
        let row = &tile.data[y * tile.stride..y * tile.stride + tile.width * 4];
        let simd_pixels = tile.width & !3;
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
            if is_solid && !u32x4_all_true(u32x4_eq(v, first_vec)) {
                is_solid = false;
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
            if px != first_px {
                is_solid = false;
            }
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
    (has_alpha, is_solid, first_px)
}

/// Dispatches decoded normalized RGBA8 `u32` pixels to the target `PixelFormat` and `stride`
/// using stable `NEON`, `SSSE3`, or WASM `simd128` intrinsics when available.
#[inline]
pub(crate) fn blit_to_target(
    pixels: &[u32],
    width: usize,
    height: usize,
    dst: &mut crate::TileMut<'_>,
) {
    #[cfg(target_arch = "aarch64")]
    {
        // Safety: NEON is mandatory on all AArch64 targets.
        unsafe { blit_to_target_neon(pixels, width, height, dst) }
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "ssse3"))]
    {
        // Safety: guarded by compile-time `target_feature = "ssse3"`.
        unsafe { blit_to_target_ssse3(pixels, width, height, dst) }
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(target_feature = "ssse3"),
        feature = "std"
    ))]
    {
        if std::arch::is_x86_feature_detected!("ssse3") {
            // Safety: runtime feature detection confirmed SSSE3 support.
            unsafe { blit_to_target_ssse3(pixels, width, height, dst) }
        } else {
            crate::decoder::blit_to_target_scalar(pixels, width, height, dst)
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        // Safety: guarded by compile-time `target_feature = "simd128"`.
        unsafe { blit_to_target_wasm_simd128(pixels, width, height, dst) }
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", any(target_feature = "ssse3", feature = "std")),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        crate::decoder::blit_to_target_scalar(pixels, width, height, dst)
    }
}

#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "x86_64", any(target_feature = "ssse3", feature = "std")),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline]
fn blit_single_pixel(px: u32, chunk: &mut [u8], format: PixelFormat) {
    let [r, g, b, a] = crate::unpack_rgba(px);
    match format {
        PixelFormat::Rgba8 => chunk.copy_from_slice(&[r, g, b, a]),
        PixelFormat::Rgbx8 => chunk.copy_from_slice(&[r, g, b, 0xFF]),
        PixelFormat::Bgra8 => chunk.copy_from_slice(&[b, g, r, a]),
        PixelFormat::Bgrx8 => chunk.copy_from_slice(&[b, g, r, 0xFF]),
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn blit_to_target_neon(
    pixels: &[u32],
    width: usize,
    height: usize,
    dst: &mut crate::TileMut<'_>,
) {
    use core::arch::aarch64::{
        uint8x16_t, vld1q_u8, vld1q_u32, vorrq_u8, vqtbl1q_u8, vreinterpretq_u8_u32, vst1q_u8,
    };

    const SWIZZLE_BGRA: [u8; 16] = [2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15];
    const FORCE_ALPHA_BYTES: [u8; 16] = [
        0, 0, 0, 0xFF, 0, 0, 0, 0xFF, 0, 0, 0, 0xFF, 0, 0, 0, 0xFF,
    ];

    let swap_rb = matches!(dst.format, PixelFormat::Bgra8 | PixelFormat::Bgrx8);
    let force_opaque = matches!(dst.format, PixelFormat::Rgbx8 | PixelFormat::Bgrx8);
    let swizzle_tbl: uint8x16_t = unsafe { vld1q_u8(SWIZZLE_BGRA.as_ptr()) };
    let alpha_or: uint8x16_t = unsafe { vld1q_u8(FORCE_ALPHA_BYTES.as_ptr()) };
    let simd_pixels = width & !3;
    let mut src_idx = 0usize;

    for y in 0..height {
        let dst_row = &mut dst.data[y * dst.stride..y * dst.stride + width * 4];
        let mut x = 0usize;
        while x < simd_pixels {
            let mut v = unsafe { vreinterpretq_u8_u32(vld1q_u32(pixels.as_ptr().add(src_idx))) };
            if swap_rb {
                v = vqtbl1q_u8(v, swizzle_tbl);
            }
            if force_opaque {
                v = vorrq_u8(v, alpha_or);
            }
            unsafe {
                vst1q_u8(dst_row.as_mut_ptr().add(x * 4), v);
            }
            src_idx += 4;
            x += 4;
        }
        while x < width {
            blit_single_pixel(pixels[src_idx], &mut dst_row[x * 4..x * 4 + 4], dst.format);
            src_idx += 1;
            x += 1;
        }
    }
}

#[cfg(all(target_arch = "x86_64", any(target_feature = "ssse3", feature = "std")))]
#[target_feature(enable = "ssse3")]
unsafe fn blit_to_target_ssse3(
    pixels: &[u32],
    width: usize,
    height: usize,
    dst: &mut crate::TileMut<'_>,
) {
    use core::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm_or_si128, _mm_set1_epi32, _mm_setr_epi8, _mm_shuffle_epi8,
        _mm_storeu_si128,
    };

    let swap_rb = matches!(dst.format, PixelFormat::Bgra8 | PixelFormat::Bgrx8);
    let force_opaque = matches!(dst.format, PixelFormat::Rgbx8 | PixelFormat::Bgrx8);
    let swizzle_tbl = _mm_setr_epi8(2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15);
    let alpha_or = _mm_set1_epi32(0xFF00_0000u32 as i32);
    let simd_pixels = width & !3;
    let mut src_idx = 0usize;

    for y in 0..height {
        let dst_row = &mut dst.data[y * dst.stride..y * dst.stride + width * 4];
        let mut x = 0usize;
        while x < simd_pixels {
            let mut v: __m128i =
                unsafe { _mm_loadu_si128(pixels.as_ptr().add(src_idx).cast::<__m128i>()) };
            if swap_rb {
                v = _mm_shuffle_epi8(v, swizzle_tbl);
            }
            if force_opaque {
                v = _mm_or_si128(v, alpha_or);
            }
            unsafe {
                _mm_storeu_si128(dst_row.as_mut_ptr().add(x * 4).cast::<__m128i>(), v);
            }
            src_idx += 4;
            x += 4;
        }
        while x < width {
            blit_single_pixel(pixels[src_idx], &mut dst_row[x * 4..x * 4 + 4], dst.format);
            src_idx += 1;
            x += 1;
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
unsafe fn blit_to_target_wasm_simd128(
    pixels: &[u32],
    width: usize,
    height: usize,
    dst: &mut crate::TileMut<'_>,
) {
    use core::arch::wasm32::{i8x16, i8x16_swizzle, u32x4_splat, v128, v128_load, v128_or, v128_store};

    let swap_rb = matches!(dst.format, PixelFormat::Bgra8 | PixelFormat::Bgrx8);
    let force_opaque = matches!(dst.format, PixelFormat::Rgbx8 | PixelFormat::Bgrx8);
    let swizzle_tbl = i8x16(2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15);
    let alpha_or = u32x4_splat(0xFF00_0000);
    let simd_pixels = width & !3;
    let mut src_idx = 0usize;

    for y in 0..height {
        let dst_row = &mut dst.data[y * dst.stride..y * dst.stride + width * 4];
        let mut x = 0usize;
        while x < simd_pixels {
            let mut v: v128 = unsafe { v128_load(pixels.as_ptr().add(src_idx).cast::<v128>()) };
            if swap_rb {
                v = i8x16_swizzle(v, swizzle_tbl);
            }
            if force_opaque {
                v = v128_or(v, alpha_or);
            }
            unsafe {
                v128_store(dst_row.as_mut_ptr().add(x * 4).cast::<v128>(), v);
            }
            src_idx += 4;
            x += 4;
        }
        while x < width {
            blit_single_pixel(pixels[src_idx], &mut dst_row[x * 4..x * 4 + 4], dst.format);
            src_idx += 1;
            x += 1;
        }
    }
}
