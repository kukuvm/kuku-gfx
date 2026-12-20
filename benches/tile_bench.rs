use std::hint::black_box;
use std::time::Instant;

use kuku_gfx::{
    PixelFormat, SampleMode, ScrollScratch, TileDecoder, TileEncoder, TileMut, TileView,
    detect_vertical_scroll, detect_vertical_scroll_in_band, has_tile_changed,
};

const DIM: usize = 64;
const RAW_BYTES: usize = DIM * DIM * 4;

fn make_solid() -> Vec<u8> {
    let mut buf = vec![0u8; RAW_BYTES];
    for px in buf.as_chunks_mut::<4>().0 {
        px.copy_from_slice(&[30, 30, 30, 255]);
    }
    buf
}

fn make_terminal_bilevel() -> Vec<u8> {
    let mut buf = vec![0u8; RAW_BYTES];
    for y in 0..DIM {
        for x in 0..DIM {
            let fg = ((x / 3 + y / 5) % 4 == 0) && (x % 7 != 0);
            let off = (y * DIM + x) * 4;
            if fg {
                buf[off..off + 4].copy_from_slice(&[220, 235, 220, 255]);
            } else {
                buf[off..off + 4].copy_from_slice(&[18, 22, 20, 255]);
            }
        }
    }
    buf
}

fn make_ui_palette4() -> Vec<u8> {
    let mut buf = vec![0u8; RAW_BYTES];
    let pal = [
        [24u8, 28, 36, 255],
        [44, 52, 68, 255],
        [72, 148, 240, 255],
        [220, 228, 240, 255],
    ];
    for y in 0..DIM {
        for x in 0..DIM {
            let idx = if x == 0 || y == 0 || x == DIM - 1 || y == DIM - 1 {
                2
            } else if y < 12 {
                1
            } else if (x / 6 + y / 8) % 5 == 0 {
                3
            } else {
                0
            };
            let off = (y * DIM + x) * 4;
            buf[off..off + 4].copy_from_slice(&pal[idx]);
        }
    }
    buf
}

fn make_syntax_palette16() -> Vec<u8> {
    let mut buf = vec![0u8; RAW_BYTES];
    let pal = [
        [30u8, 30, 30, 255],
        [212, 212, 212, 255],
        [86, 156, 214, 255],
        [78, 201, 176, 255],
        [206, 145, 120, 255],
        [181, 206, 168, 255],
        [197, 134, 192, 255],
        [106, 153, 85, 255],
        [220, 220, 170, 255],
        [156, 220, 254, 255],
        [244, 71, 71, 255],
        [128, 128, 128, 255],
    ];
    for y in 0..DIM {
        for x in 0..DIM {
            let idx = if y % 8 < 2 {
                0
            } else {
                ((x / 5) + (y / 8) * 3) % pal.len()
            };
            let off = (y * DIM + x) * 4;
            buf[off..off + 4].copy_from_slice(&pal[idx]);
        }
    }
    buf
}

fn make_ide_palette256() -> Vec<u8> {
    let mut buf = vec![0u8; RAW_BYTES];
    let mut palette = Vec::with_capacity(120);
    for i in 0..120u8 {
        palette.push([
            24u8.wrapping_add(i.wrapping_mul(2)),
            28u8.wrapping_add(i.wrapping_mul(3)),
            36u8.wrapping_add(i.wrapping_mul(5)),
            255,
        ]);
    }
    for y in 0..DIM {
        for x in 0..DIM {
            let idx = (y * 2 + x / 2) % palette.len();
            let off = (y * DIM + x) * 4;
            buf[off..off + 4].copy_from_slice(&palette[idx]);
        }
    }
    buf
}

fn make_gradient_qoi() -> Vec<u8> {
    let mut buf = vec![0u8; RAW_BYTES];
    for y in 0..DIM {
        for x in 0..DIM {
            let off = (y * DIM + x) * 4;
            let r = (x * 4) as u8;
            let g = (y * 4) as u8;
            let b = ((x + y) * 2) as u8;
            buf[off..off + 4].copy_from_slice(&[r, g, b, 255]);
        }
    }
    buf
}

fn bench_tile(name: &str, src: &[u8], iters: usize) {
    let mut enc = TileEncoder::new();
    let mut dec = TileDecoder::new();
    let mut wire = Vec::with_capacity(RAW_BYTES + 16);
    let mut dst = vec![0u8; RAW_BYTES];
    let view = TileView {
        data: src,
        width: DIM,
        height: DIM,
        stride: DIM * 4,
        format: PixelFormat::Rgba8,
    };

    // Warmup
    enc.encode(&view, &mut wire).expect("encode warmup");
    let mode_len = wire.len();
    dec.decode(
        &wire,
        &mut TileMut {
            data: &mut dst,
            stride: DIM * 4,
            format: PixelFormat::Rgba8,
        },
    )
    .expect("decode warmup");

    let t_enc = Instant::now();
    for _ in 0..iters {
        wire.clear();
        let n = enc.encode(black_box(&view), black_box(&mut wire)).expect("encode");
        black_box(n);
    }
    let enc_s = t_enc.elapsed().as_secs_f64();

    let t_dec = Instant::now();
    for _ in 0..iters {
        let info = dec
            .decode(
                black_box(&wire),
                black_box(&mut TileMut {
                    data: &mut dst,
                    stride: DIM * 4,
                    format: PixelFormat::Rgba8,
                }),
            )
            .expect("decode");
        black_box(info);
    }
    let dec_s = t_dec.elapsed().as_secs_f64();

    let total_mb = (RAW_BYTES as f64 * iters as f64) / (1024.0 * 1024.0);
    let total_mpix = ((DIM * DIM) as f64 * iters as f64) / 1_000_000.0;
    println!(
        "{name:<22} | wire={mode_len:>5}B ({:>5.1}%) | enc={:>7.1} MB/s ({:>6.1} MPix/s) | dec={:>7.1} MB/s ({:>6.1} MPix/s)",
        (mode_len as f64 * 100.0) / RAW_BYTES as f64,
        total_mb / enc_s,
        total_mpix / enc_s,
        total_mb / dec_s,
        total_mpix / dec_s,
    );
}

fn main() {
    println!("kuku-gfx v1 benchmark (64x64 RGBA8 = {RAW_BYTES} bytes/tile)");
    println!("{}", "-".repeat(108));

    let solid = make_solid();
    let term = make_terminal_bilevel();
    let ui4 = make_ui_palette4();
    let syn16 = make_syntax_palette16();
    let ide = make_ide_palette256();
    let grad = make_gradient_qoi();

    bench_tile("Solid (blank)", &solid, 20_000);
    bench_tile("BiLevel (terminal)", &term, 10_000);
    bench_tile("Palette4 (UI)", &ui4, 10_000);
    bench_tile("Palette16 (syntax)", &syn16, 10_000);
    bench_tile("Palette256 (IDE)", &ide, 10_000);
    bench_tile("QoiLz4 (gradient)", &grad, 5_000);

    // Diff benchmarks
    let v_a = TileView {
        data: &ide,
        width: DIM,
        height: DIM,
        stride: DIM * 4,
        format: PixelFormat::Rgba8,
    };
    let v_b = TileView {
        data: &ide,
        width: DIM,
        height: DIM,
        stride: DIM * 4,
        format: PixelFormat::Rgba8,
    };
    let diff_iters = 50_000usize;
    let t_rq = Instant::now();
    for i in 0..diff_iters {
        black_box(has_tile_changed(
            &v_a,
            &v_b,
            SampleMode::RotatingQuarter { phase: i as u8 },
        ));
    }
    let rq_s = t_rq.elapsed().as_secs_f64();

    let t_ex = Instant::now();
    for _ in 0..diff_iters {
        black_box(has_tile_changed(&v_a, &v_b, SampleMode::Exact));
    }
    let ex_s = t_ex.elapsed().as_secs_f64();
    let diff_mb = (RAW_BYTES as f64 * diff_iters as f64) / (1024.0 * 1024.0);
    println!(
        "has_tile_changed       | RotatingQuarter={:>7.1} MB/s | Exact={:>7.1} MB/s",
        diff_mb / rq_s,
        diff_mb / ex_s,
    );

    // Scroll detection benchmark (640x360 synthetic desktop shifted up by 32px)
    let sw = 640usize;
    let sh = 360usize;
    let stride = sw * 4;
    let mut prev = vec![0u8; stride * sh];
    for y in 0..sh {
        for x in 0..sw {
            let off = y * stride + x * 4;
            prev[off] = ((y * 7 + x) & 0xFF) as u8;
            prev[off + 1] = ((y * 13 + x * 3) & 0xFF) as u8;
            prev[off + 2] = ((y * 29) & 0xFF) as u8;
            prev[off + 3] = 255;
        }
    }
    let mut curr = vec![0u8; stride * sh];
    let dy = 32usize;
    curr[..(sh - dy) * stride].copy_from_slice(&prev[dy * stride..]);
    let pv = TileView {
        data: &prev,
        width: sw,
        height: sh,
        stride,
        format: PixelFormat::Rgba8,
    };
    let cv = TileView {
        data: &curr,
        width: sw,
        height: sh,
        stride,
        format: PixelFormat::Rgba8,
    };
    let scroll_iters = 500usize;
    let t_sc = Instant::now();
    for _ in 0..scroll_iters {
        black_box(detect_vertical_scroll(&pv, &cv, 128));
    }
    let sc_ms = (t_sc.elapsed().as_secs_f64() * 1000.0) / scroll_iters as f64;
    println!("detect_vertical_scroll | 640x360 dy=-32px => {sc_ms:.3} ms/frame");

    // Sub-band scroll detection benchmark (split-pane 1280x720 with 256px static sidebar)
    let iw = 1280usize;
    let ih = 720usize;
    let istride = iw * 4;
    let mut iprev = vec![0u8; istride * ih];
    for y in 0..ih {
        for x in 0..iw {
            let off = y * istride + x * 4;
            iprev[off] = ((y * 17 + x) & 0xFF) as u8;
            iprev[off + 1] = ((y * 31 + x * 3) & 0xFF) as u8;
            iprev[off + 2] = ((y * 7) & 0xFF) as u8;
            iprev[off + 3] = 255;
        }
    }
    let mut icurr = iprev.clone();
    let idy = 48usize;
    for y in 0..(ih - idy) {
        let d_off = y * istride + 256 * 4;
        let s_off = (y + idy) * istride + 256 * 4;
        icurr[d_off..d_off + (iw - 256) * 4]
            .copy_from_slice(&iprev[s_off..s_off + (iw - 256) * 4]);
    }
    let ipv = TileView {
        data: &iprev,
        width: iw,
        height: ih,
        stride: istride,
        format: PixelFormat::Rgba8,
    };
    let icv = TileView {
        data: &icurr,
        width: iw,
        height: ih,
        stride: istride,
        format: PixelFormat::Rgba8,
    };
    let mut scratch = ScrollScratch::new();
    let t_sb = Instant::now();
    for _ in 0..scroll_iters {
        black_box(detect_vertical_scroll_in_band(
            &ipv,
            &icv,
            256,
            iw - 256,
            160,
            &mut scratch,
        ));
    }
    let sb_ms = (t_sb.elapsed().as_secs_f64() * 1000.0) / scroll_iters as f64;
    println!("detect_scroll_in_band  | 1280x720 [256..1280] dy=-48px => {sb_ms:.3} ms/frame");
}
