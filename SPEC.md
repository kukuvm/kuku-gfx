# `kuku-gfx` v1 Lossless Screen Tile Bitstream Specification

- **Status**: Draft v1.0 (Experimental)
- **License**: `AGPL-3.0-only`
- **Environment**: `no_std + alloc`, zero C dependencies, `#![cfg_attr(not(feature = "simd"), forbid(unsafe_code))]`
- **Byte Order**: Little-Endian
- **Scan Order**: Row-major (top-to-bottom, left-to-right)
- **Wire Color Order**: `[R, G, B]` when `HAS_ALPHA == 0` (`C = 3`), `[R, G, B, A]` when `HAS_ALPHA == 1` (`C = 4`)

## 1. Tile Header (1 Byte or 3 Bytes)

| Offset | Bits | Field | Description |
| :--- | :--- | :--- | :--- |
| `Byte 0` | `7..=6` | `VERSION` | Must be `0b00` for v1 |
| `Byte 0` | `5..=3` | `MODE` | Encoding mode `0..=6` (`7` reserved/invalid) |
| `Byte 0` | `2` | `HAS_ALPHA` | `0` = opaque (alpha omitted, decoded as `0xFF`), `1` = translucent |
| `Byte 0` | `1` | `COMPRESSED` | `0` = raw mode payload, `1` = LZ4 Raw Block compressed index or QOI stream |
| `Byte 0` | `0` | `IS_64X64` | `1` = `64x64` (1-byte header), `0` = custom dimensions in `Byte 1..=2` |
| `Byte 1` *(opt)* | `7..=0` | `WIDTH_M1` | Present only when `IS_64X64 == 0`: `width = WIDTH_M1 + 1` (`1..=128`) |
| `Byte 2` *(opt)* | `7..=0` | `HEIGHT_M1` | Present only when `IS_64X64 == 0`: `height = HEIGHT_M1 + 1` (`1..=128`) |

## 2. Mode Payloads (`N = width * height`)

| Mode | Name | Payload Layout |
| :--- | :--- | :--- |
| `0` | `Solid` | `COMPRESSED` must be `0`. `C`-byte color value. (`64x64` opaque = 4 bytes total) |
| `1` | `BiLevel` | `2 * C` palette + `ceil(N / 8)` 1-bit LSB-first indices (optional LZ4 Raw Block) |
| `2` | `Palette4` | `count_m1` (`2..=3`) + `K * C` palette + `ceil(N / 4)` 2-bit LSB-first indices (optional LZ4) |
| `3` | `Palette16` | `count_m1` (`4..=15`) + `K * C` palette + `ceil(N / 2)` 4-bit LSB-first indices (optional LZ4) |
| `4` | `Palette256` | `count_m1` (`16..=255`) + `K * C` palette + `N` 8-bit indices (optional LZ4) |
| `5` | `QoiLz4` | Headerless/footerless QOI stream terminated by `N`. If `COMPRESSED == 1`: `uncomp_len: u16 LE` + LZ4 Raw Block |
| `6` | `Raw` | `COMPRESSED` must be `0`. `N * C` raw RGB/RGBA scanline bytes |

## 3. `QoiLz4` State Machine Invariants

- Initial `prev = [0, 0, 0, 255]`, `index = [[0, 0, 0, 0]; 64]`.
- Hash: `(r * 3 + g * 5 + b * 7 + a * 11) & 63`.
- Only `DIFF` (`0b01xxxxxx`), `LUMA` (`0b10xxxxxx` + 1B), `RGB` (`0xFE` + 3B), and `RGBA` (`0xFF` + 4B) update `index[hash]`. `RUN` (`0b11xxxxxx`, `1..=62`) and `INDEX` (`0b00xxxxxx`) do not write back.
- When `HAS_ALPHA == 0`, valid streams never reference an uninitialized `0x00000000` index slot (`a == 0`); decoders must reject any `INDEX` hit with `a != 0xFF` as `CorruptQoiStream`.

## 4. Reference Implementation & SIMD Invariants

- **Single-Pass Target-Format Decoding**: Decoders pre-pack palette LUT entries into the caller's target `PixelFormat` (`Rgba8`/`Rgbx8` or `Bgra8`/`Bgrx8`) and write directly row-by-row into `TileMut` according to `dst.stride` without an intermediate full-tile pixel buffer.
- **Read-Only Solid Pre-Probe**: Encoders may perform a read-only equality scan before populating normalized scratch memory so uniform `Solid` tiles avoid scratch writes.
- **SIMD Register-LUT Dispatch (`--features simd`)**: Optional `core::arch` acceleration provides runtime `AVX2` (with `SSSE3` fallback) on `x86_64`, `NEON` on `aarch64`, and compile-time `simd128` on `wasm32` (requires `-C target-feature=+simd128`).
- **Sub-Band Vertical Scroll Detection**: `detect_vertical_scroll_in_band` restricts row hashing and matching to a caller-supplied horizontal column band with a reusable `ScrollScratch`, allowing split-pane windows with stationary sidebars to emit localized vertical scroll moves.
- **2D Rigid Window-Drag Detection**: `detect_2d_rect_move` returns `Option<Rect2dMoveMatch>` by reusing an epoch-tagged `2048`-slot open-addressed corner-hash table inside `ScrollScratch`. It checks an optional `hint_delta` fast path first, otherwise votes over a centered `<=640x480` region of the dirty bounding box, verifies candidate tiles pixel-for-pixel while excluding stationary solid backgrounds, trims boundary rows/columns, and requires at least `4` matched tiles and `>=58%` coverage to tolerate minor interior widget updates while rejecting non-rigid noise.
