# `kuku-gfx`

[![CI](https://github.com/kukuvm/kuku-gfx/actions/workflows/ci.yml/badge.svg)](https://github.com/kukuvm/kuku-gfx/actions/workflows/ci.yml)
[![License: AGPL-3.0-only](https://img.shields.io/badge/License-AGPL--3.0--only-blue.svg)](./LICENSE)

**English** | [简体中文](./README.zh-CN.md)

**`kuku-gfx`** is a pure-Rust, `no_std + alloc`, zero-C-dependency lossless screen tile codec, 4-phase rotating dirty-region detector, and SIMD/WebAssembly microkernel built for [KuKu Remote](https://github.com/kukuvm/kuku-remote).

<p align="center">
  <img src="./assets/kuku-gfx-tile-pipeline.svg" alt="kuku-gfx Lossless Tile Pipeline" width="840" />
</p>

## Highlights

- **Bit-Exact 7-Mode Lossless Codec**: `Solid` (4 bytes for `64x64`), `BiLevel`, `Palette4`, `Palette16`, `Palette256`, `QoiLz4` (headerless QOI + LZ4 Raw Block), and bounded `Raw` fallback.
- **Zero-Allocation Hot Loop**: Reusable encoder/decoder scratch buffers with epoch-stamped open-addressing color hash table.
- **4-Phase Rotating Dirty Diff & Scroll Detection**: `has_tile_changed` covers 100% of rows across 4 frames with `RotatingQuarter`, plus fast vertical scroll detection for remote desktops.
- **Cross-Platform Pixel Format Safety**: Native `Rgba8`, `Bgra8`, `Rgbx8`, and `Bgrx8` handling (prevents `alpha = 0` black-screen traps on legacy GDI / X11 capture).
- **Stable Rust SIMD & WASM**: Optional `simd` feature (`AVX2`, `NEON`, WASM `simd128`) and optional `wasm` (`wasm-bindgen`) bindings; `#![forbid(unsafe_code)]` when `simd` is disabled.

See [`SPEC.md`](./SPEC.md) for the complete v1 bitstream specification.

## Usage

```toml
[dependencies]
kuku-gfx = { git = "https://github.com/kukuvm/kuku-gfx.git", branch = "main", default-features = false }
```

```bash
cargo clippy --all-targets --features simd -- -D warnings
cargo test --features simd --release --locked
cargo bench --bench tile_bench
```

## Acknowledgements

Thanks to **[LINUX DO](https://linux.do/)** .

## License

Licensed exclusively under **[GNU Affero General Public License v3.0 only](./LICENSE)** (`SPDX-License-Identifier: AGPL-3.0-only`).
