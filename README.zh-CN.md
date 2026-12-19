# `kuku-gfx` — 零堆分配无损屏幕图块编解码与脏区差分微内核

[![CI](https://github.com/kukuvm/kuku-gfx/actions/workflows/ci.yml/badge.svg)](https://github.com/kukuvm/kuku-gfx/actions/workflows/ci.yml)
[![License: AGPL-3.0-only](https://img.shields.io/badge/License-AGPL--3.0--only-blue.svg)](./LICENSE)

[English](./README.md) | **简体中文**

**`kuku-gfx`** 是为 [KuKu Remote](https://github.com/kukuvm/kuku-remote) 构建的纯 Rust、`no_std + alloc`、零 C 依赖无损屏幕图块编解码库，提供 4 相位旋转脏区差分、垂直滚动检测及可选 Stable SIMD / WebAssembly 加速。

<p align="center">
  <img src="./assets/kuku-gfx-tile-pipeline.svg" alt="kuku-gfx 无损图块编解码流水线" width="840" />
</p>

## 核心特性

- **7 模式像素级严格无损**：`Solid`（`64×64` 纯色仅 4 字节）、`BiLevel`、`Palette4`、`Palette16`、`Palette256`、`QoiLz4`（无头尾 QOI + LZ4 Raw Block）及防膨胀 `Raw` 兜底。
- **热路径零堆分配**：复用编解码 `Scratch` 工作区与 `epoch` 代数免清零哈希表。
- **4 相位旋转脏区差分与滚动检测**：每帧抽检 1/4 行、4 帧实现 100% 行覆盖，配合快速垂直滚动检测降低静止与办公场景开销。
- **跨平台像素格式直通**：原生支持 `Rgba8`、`Bgra8`、`Rgbx8`、`Bgrx8`（规避 Win7 GDI / X11 `alpha = 0` 全黑陷阱）。
- **SIMD 与 WASM 支持**：可选 `simd`（`AVX2` / `NEON` / WASM `simd128`）与 `wasm`（`wasm-bindgen`）；默认关闭 `simd` 时开启 `#![forbid(unsafe_code)]`。

完整 v1 比特流规范请参见 [`SPEC.md`](./SPEC.md)。

## 社区致谢

感谢 **[LINUX DO](https://linux.do/)** 。

## 许可证

本仓库全部代码遵循单一 **[GNU Affero General Public License v3.0 only](./LICENSE)** (`SPDX-License-Identifier: AGPL-3.0-only`) 开源协议。
