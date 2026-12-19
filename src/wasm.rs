#[cfg(feature = "wasm")]
use alloc::{vec, vec::Vec};
#[cfg(feature = "wasm")]
use wasm_bindgen::prelude::*;

#[cfg(feature = "wasm")]
use crate::{MAX_TILE_PIXELS, PixelFormat, TileDecoder, TileMut};

#[cfg(feature = "wasm")]
#[wasm_bindgen]
pub struct WasmTileDecoder {
    inner: TileDecoder,
    rgba_out: Vec<u8>,
    last_width: u32,
    last_height: u32,
}

#[cfg(feature = "wasm")]
impl Default for WasmTileDecoder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "wasm")]
#[wasm_bindgen]
impl WasmTileDecoder {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            inner: TileDecoder::new(),
            rgba_out: vec![0u8; MAX_TILE_PIXELS * 4],
            last_width: 0,
            last_height: 0,
        }
    }

    pub fn decode_to_rgba(&mut self, encoded: &[u8]) -> usize {
        let width = if encoded.is_empty() {
            return 0;
        } else if (encoded[0] & 1) != 0 {
            64usize
        } else if encoded.len() >= 3 {
            (encoded[1] as usize) + 1
        } else {
            return 0;
        };

        let mut target = TileMut {
            data: &mut self.rgba_out,
            stride: width * 4,
            format: PixelFormat::Rgba8,
        };

        match self.inner.decode(encoded, &mut target) {
            Ok(info) => {
                self.last_width = info.width as u32;
                self.last_height = info.height as u32;
                info.width * info.height * 4
            }
            Err(_) => 0,
        }
    }

    pub fn output_ptr(&self) -> *const u8 {
        self.rgba_out.as_ptr()
    }

    pub fn last_width(&self) -> u32 {
        self.last_width
    }

    pub fn last_height(&self) -> u32 {
        self.last_height
    }
}
