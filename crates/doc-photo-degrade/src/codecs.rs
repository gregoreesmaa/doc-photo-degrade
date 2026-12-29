//! Fast image codecs, bounded decode-once cache, SIMD bilinear resize, and
//! atomic file writes.

use image::RgbImage;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

// Caps matching the standard image-limits contract (40k px/dim, 4 GB alloc).
const MAX_INPUT_DIM: usize = 40_000;
const MAX_INPUT_ALLOC: u64 = 4_000_000_000;

fn check_input_dims(w: usize, h: usize, what: &str) -> Result<(), String> {
    if w == 0
        || h == 0
        || w > MAX_INPUT_DIM
        || h > MAX_INPUT_DIM
        || (w as u64) * (h as u64) * 4 > MAX_INPUT_ALLOC
    {
        return Err(format!("input too large: {what}"));
    }
    Ok(())
}

/// Write `final_path` atomically: bytes go to a sibling `*.tmp` file first,
/// then it is renamed over the target, so a killed run never leaves a
/// half-file behind.
pub fn write_artifact(
    final_path: &Path,
    write: impl FnOnce(&Path) -> Result<(), String>,
) -> Result<(), String> {
    let mut tmp = final_path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp_path = PathBuf::from(tmp);
    write(&tmp_path)?;
    std::fs::rename(&tmp_path, final_path).map_err(|e| {
        format!(
            "cannot rename {} -> {}: {e}",
            tmp_path.display(),
            final_path.display()
        )
    })?;
    Ok(())
}

/// Gather input PNG/JPEG files: a single file, or all `*.png`/`*.jpg`/`*.jpeg`
/// in a directory (non-recursive, sorted deterministically).
pub fn collect_inputs(input: &Path) -> Result<Vec<PathBuf>, String> {
    if input.is_file() {
        return Ok(vec![input.to_path_buf()]);
    }
    if input.is_dir() {
        let mut files: Vec<PathBuf> = std::fs::read_dir(input)
            .map_err(|e| format!("cannot list {}: {e}", input.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .map(|e| {
                            e.eq_ignore_ascii_case("png")
                                || e.eq_ignore_ascii_case("jpg")
                                || e.eq_ignore_ascii_case("jpeg")
                        })
                        .unwrap_or(false)
            })
            .collect();
        files.sort();
        return Ok(files);
    }
    Err(format!("input not found: {}", input.display()))
}

/// 5-kernel resize diversity matching `VARIANCE.md` `G6` spectral coverage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ResizeKernel {
    Triangle,
    CatmullRom,
    Lanczos3,
    Gaussian,
    Nearest,
}

impl ResizeKernel {
    /// Deterministic seeded selection across all 5 `G6` resize kernels:
    /// `30%` Triangle (`Bilinear`), `22%` Gaussian, `22%` CatmullRom,
    /// `18%` Lanczos3, `8%` Nearest.
    pub(crate) fn from_seed(seed: u64) -> Self {
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let bucket = ((z >> 32) % 100) as u32;
        if bucket < 30 {
            Self::Triangle
        } else if bucket < 52 {
            Self::Gaussian
        } else if bucket < 74 {
            Self::CatmullRom
        } else if bucket < 92 {
            Self::Lanczos3
        } else {
            Self::Nearest
        }
    }

    fn to_fir_alg(self) -> fast_image_resize::ResizeAlg {
        use fast_image_resize as fir;
        match self {
            Self::Triangle => fir::ResizeAlg::Convolution(fir::FilterType::Bilinear),
            Self::CatmullRom => fir::ResizeAlg::Convolution(fir::FilterType::CatmullRom),
            Self::Lanczos3 => fir::ResizeAlg::Convolution(fir::FilterType::Lanczos3),
            Self::Gaussian => fir::ResizeAlg::Convolution(fir::FilterType::Gaussian),
            Self::Nearest => fir::ResizeAlg::Nearest,
        }
    }
}

/// SIMD resample (`fast_image_resize`, AVX2/SSE/NEON) using a specific `G6` kernel.
pub(crate) fn resize_rgb_fir_with_kernel(
    img: RgbImage,
    nw: u32,
    nh: u32,
    kernel: ResizeKernel,
) -> Result<RgbImage, String> {
    use fast_image_resize as fir;
    let (w, h) = (img.width(), img.height());
    let src = fir::images::Image::from_vec_u8(w, h, img.into_raw(), fir::PixelType::U8x3)
        .map_err(|e| format!("fir src: {e:?}"))?;
    let mut dst = fir::images::Image::new(nw, nh, fir::PixelType::U8x3);
    let mut resizer = fir::Resizer::new();
    resizer
        .resize(
            &src,
            &mut dst,
            &fir::ResizeOptions::new().resize_alg(kernel.to_fir_alg()),
        )
        .map_err(|e| format!("fir resize: {e:?}"))?;
    RgbImage::from_raw(nw, nh, dst.into_vec()).ok_or_else(|| "fir resize: bad dims".to_string())
}

/// Seeded multi-kernel SIMD resample (`fast_image_resize`, AVX2/SSE/NEON)
/// across `Triangle` / `CatmullRom` / `Lanczos3` / `Gaussian` / `Nearest`.
/// Guards extreme `> 2x` downscales from `Nearest` so 1-px strokes never vanish.
pub(crate) fn resize_rgb_fir(
    img: RgbImage,
    nw: u32,
    nh: u32,
    seed: u64,
) -> Result<RgbImage, String> {
    let mut kernel = ResizeKernel::from_seed(seed);
    if kernel == ResizeKernel::Nearest
        && (img.width() > nw.saturating_mul(2) || img.height() > nh.saturating_mul(2))
    {
        kernel = ResizeKernel::Triangle;
    }
    resize_rgb_fir_with_kernel(img, nw, nh, kernel)
}

pub(crate) fn vec_to_image(buf: &[f32], w: u32, h: u32) -> RgbImage {
    let bytes: Vec<u8> = buf.iter().map(|v| v.clamp(0.0, 255.0) as u8).collect();
    RgbImage::from_raw(w, h, bytes).expect("buffer size matches dimensions")
}

/// Convert interleaved RGB `f32` buffer to `RgbImage` while applying a 3×256
/// per-channel filmic tone-curve LUT in a single pass (zero extra DRAM pass).
pub(crate) fn vec_to_image_with_lut(buf: &[f32], w: u32, h: u32, lut: &[[u8; 256]; 3]) -> RgbImage {
    let mut bytes = Vec::with_capacity(buf.len());
    for px in buf.as_chunks::<3>().0 {
        bytes.push(lut[0][px[0].clamp(0.0, 255.0) as usize]);
        bytes.push(lut[1][px[1].clamp(0.0, 255.0) as usize]);
        bytes.push(lut[2][px[2].clamp(0.0, 255.0) as usize]);
    }
    RgbImage::from_raw(w, h, bytes).expect("buffer size matches dimensions")
}

/// Misaligned 8×8 DCT double-compression pass (Pass-1 of WhatsApp/messaging
/// double-JPEG): pads top/left by `(dx, dy)` using edge replication, encodes
/// 4:2:0 JPEG at `quality`, decodes, and crops back to `(w, h)` with 0.00 px
/// geometric drift.
pub(crate) fn jpeg_roundtrip_shifted(
    img: &RgbImage,
    quality: u8,
    dx: u32,
    dy: u32,
) -> Option<RgbImage> {
    let (w, h) = (img.width(), img.height());
    if w == 0 || h == 0 {
        return None;
    }
    let (pw, ph) = (w + dx, h + dy);
    let src = img.as_raw();
    let row_bytes = (w as usize) * 3;
    let prow_bytes = (pw as usize) * 3;
    let mut padded = vec![0u8; prow_bytes * (ph as usize)];
    for y in 0..ph {
        let sy = y.saturating_sub(dy).min(h - 1) as usize;
        let srow = &src[sy * row_bytes..(sy + 1) * row_bytes];
        let drow = &mut padded[(y as usize) * prow_bytes..(y as usize + 1) * prow_bytes];
        for x in 0..dx as usize {
            drow[x * 3..x * 3 + 3].copy_from_slice(&srow[0..3]);
        }
        drow[(dx as usize) * 3..].copy_from_slice(srow);
    }
    let (bytes, _) = encode_jpeg_bytes(&padded, pw, ph, quality).ok()?;
    let dec = decode_jpeg_bytes(&bytes, "jpeg pass-1 shifted").ok()?;
    if dec.width() != pw || dec.height() != ph {
        return None;
    }
    let dsrc = dec.as_raw();
    let mut cropped = vec![0u8; row_bytes * (h as usize)];
    for y in 0..h as usize {
        let s_off = (y + dy as usize) * prow_bytes + (dx as usize) * 3;
        cropped[y * row_bytes..(y + 1) * row_bytes]
            .copy_from_slice(&dsrc[s_off..s_off + row_bytes]);
    }
    RgbImage::from_raw(w, h, cropped)
}

/// Fast-codec input loader: PNG via `zune-png`, JPEG via `zune-jpeg`, or raw
/// 12-byte-header `RGB8` (`b"RGB8" + u32_le(w) + u32_le(h) + w*h*3`), anything
/// else rejected. Any depth/layout becomes RGB8.
///
/// Uses a bounded thread-safe decode-once cache (default capacity `32`,
/// configurable via [`set_decode_cache_cap`]) keyed on `(path, mtime, len)` so
/// batch runs that degrade the same clean page with multiple seeds only decode
/// it once.
pub fn decode_image(path: &Path) -> Result<RgbImage, String> {
    if let Some(hit) = decode_cached_get(path) {
        return Ok(hit);
    }
    let img = decode_input_image_uncached(path)?;
    decode_cached_put(path, &img);
    Ok(img)
}

fn decode_cache_key(path: &Path) -> Option<(PathBuf, u64, u64)> {
    let meta = std::fs::metadata(path).ok()?;
    let mtime = meta
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?
        .as_nanos()
        .min(u64::MAX as u128) as u64;
    Some((path.to_path_buf(), mtime, meta.len()))
}

type DecodeCache = Mutex<HashMap<(PathBuf, u64, u64), RgbImage>>;
static DECODE_CACHE: OnceLock<DecodeCache> = OnceLock::new();
static DECODE_CACHE_CAP: AtomicUsize = AtomicUsize::new(32);

/// Set the maximum number of entries retained in the process-wide decode-once
/// cache (default `32`). Setting `cap == 0` disables caching and clears any
/// existing cached images immediately; lowering `cap` below the current entry
/// count clears existing entries.
pub fn set_decode_cache_cap(cap: usize) {
    DECODE_CACHE_CAP.store(cap, Ordering::Relaxed);
    if let Some(cache_mutex) = DECODE_CACHE.get() {
        if let Ok(mut cache) = cache_mutex.lock() {
            if cap == 0 || cache.len() > cap {
                cache.clear();
            }
        }
    }
}

/// Return the current process-wide decode-once cache capacity.
pub fn decode_cache_cap() -> usize {
    DECODE_CACHE_CAP.load(Ordering::Relaxed)
}

#[cfg(test)]
static DECODE_CACHE_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(test)]
fn decode_cache_hits() -> u64 {
    DECODE_CACHE_HITS.load(std::sync::atomic::Ordering::Relaxed)
}

fn decode_cached_get(path: &Path) -> Option<RgbImage> {
    if decode_cache_cap() == 0 {
        return None;
    }
    let key = decode_cache_key(path)?;
    let hit = DECODE_CACHE
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .ok()?
        .get(&key)
        .cloned();
    #[cfg(test)]
    if hit.is_some() {
        DECODE_CACHE_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    hit
}

fn decode_cached_put(path: &Path, img: &RgbImage) {
    let cap = decode_cache_cap();
    if cap == 0 {
        return;
    }
    let Some(key) = decode_cache_key(path) else {
        return;
    };
    let Some(mut cache) = DECODE_CACHE
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .ok()
    else {
        return;
    };
    if cache.len() >= cap {
        cache.clear();
    }
    cache.insert(key, img.clone());
}

fn decode_input_image_uncached(path: &Path) -> Result<RgbImage, String> {
    let raw = std::fs::read(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let what = path.display().to_string();
    if raw.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        decode_png_bytes(&raw, &what)
    } else if raw.starts_with(&[0xFF, 0xD8]) {
        decode_jpeg_bytes(&raw, &what)
    } else if raw.starts_with(b"RGB8") {
        decode_rgb8_bytes(&raw, &what)
    } else {
        Err(format!("unsupported input (need PNG/JPEG/RGB8): {what}"))
    }
}

pub(crate) fn decode_rgb8_bytes(raw: &[u8], what: &str) -> Result<RgbImage, String> {
    if raw.len() < 12 || !raw.starts_with(b"RGB8") {
        return Err(format!("bad RGB8 header: {what}"));
    }
    let w = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]) as usize;
    let h = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
    check_input_dims(w, h, what)?;
    let expected_body = w
        .checked_mul(h)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| format!("input too large: {what}"))?;
    let expected_len = 12usize
        .checked_add(expected_body)
        .ok_or_else(|| format!("input too large: {what}"))?;
    if raw.len() != expected_len {
        return Err(format!(
            "bad RGB8 length (got {}, expected {} for {}x{}): {what}",
            raw.len(),
            expected_len,
            w,
            h
        ));
    }
    RgbImage::from_raw(w as u32, h as u32, raw[12..].to_vec())
        .ok_or_else(|| format!("bad RGB8 dims: {what}"))
}

pub(crate) fn decode_png_bytes(raw: &[u8], what: &str) -> Result<RgbImage, String> {
    let opts = zune_png::zune_core::options::DecoderOptions::default()
        .set_max_width(MAX_INPUT_DIM)
        .set_max_height(MAX_INPUT_DIM);
    let mut dec = zune_png::PngDecoder::new_with_options(
        zune_png::zune_core::bytestream::ZCursor::new(raw),
        opts,
    );
    dec.decode_headers()
        .map_err(|e| format!("cannot decode {what}: {e:?}"))?;
    let (w, h) = dec
        .dimensions()
        .ok_or_else(|| format!("bad PNG dims: {what}"))?;
    check_input_dims(w, h, what)?;
    let pixels = dec
        .decode()
        .map_err(|e| format!("cannot decode {what}: {e:?}"))?;
    match pixels {
        zune_png::zune_core::result::DecodingResult::U8(buf) => {
            rgb8_from_components(&buf, w, h, what)
        }
        zune_png::zune_core::result::DecodingResult::U16(buf) => {
            let hi: Vec<u8> = buf.iter().map(|v| (v >> 8) as u8).collect();
            rgb8_from_components(&hi, w, h, what)
        }
        _ => Err(format!("unsupported PNG depth: {what}")),
    }
}

#[inline]
fn composite_over_white(c: u8, a: u8) -> u8 {
    let c16 = c as u16;
    let a16 = a as u16;
    ((c16 * a16 + 255u16 * (255u16 - a16) + 127u16) / 255u16) as u8
}

fn rgb8_from_components(buf: &[u8], w: usize, h: usize, what: &str) -> Result<RgbImage, String> {
    let n = (w as u64)
        .checked_mul(h as u64)
        .ok_or_else(|| format!("input too large: {what}"))?;
    if n == 0 {
        return Err(format!("bad dims: {what}"));
    }
    let bpp = (buf.len() as u64) / n;
    if n.checked_mul(bpp) != Some(buf.len() as u64) {
        return Err(format!("bad pixel layout: {what}"));
    }
    let rgb: Vec<u8> = match bpp {
        3 => buf.to_vec(),
        4 => buf
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| {
                let a = p[3];
                [
                    composite_over_white(p[0], a),
                    composite_over_white(p[1], a),
                    composite_over_white(p[2], a),
                ]
            })
            .collect(),
        1 => buf.iter().flat_map(|v| [*v, *v, *v]).collect(),
        2 => buf
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|p| {
                let g = composite_over_white(p[0], p[1]);
                [g, g, g]
            })
            .collect(),
        _ => return Err(format!("bad pixel layout: {what}")),
    };
    RgbImage::from_raw(w as u32, h as u32, rgb).ok_or_else(|| format!("bad dims: {what}"))
}

/// `zune-jpeg` decode -> RGB8. `what` labels errors (file path or stage tag).
pub(crate) fn decode_jpeg_bytes(raw: &[u8], what: &str) -> Result<RgbImage, String> {
    let mut dec = zune_jpeg::JpegDecoder::new(zune_jpeg::zune_core::bytestream::ZCursor::new(raw));
    dec.decode_headers()
        .map_err(|e| format!("cannot decode {what}: {e:?}"))?;
    let info = dec.info().ok_or_else(|| format!("bad JPEG dims: {what}"))?;
    let (w, h) = (info.width as usize, info.height as usize);
    check_input_dims(w, h, what)?;
    let cs = dec.output_colorspace();
    let buf = dec
        .decode()
        .map_err(|e| format!("cannot decode {what}: {e:?}"))?;
    use zune_jpeg::zune_core::colorspace::ColorSpace;
    match cs {
        Some(ColorSpace::RGB) => RgbImage::from_raw(w as u32, h as u32, buf)
            .ok_or_else(|| format!("bad JPEG dims: {what}")),
        Some(ColorSpace::Luma) => {
            let rgb: Vec<u8> = buf.iter().flat_map(|v| [*v, *v, *v]).collect();
            RgbImage::from_raw(w as u32, h as u32, rgb)
                .ok_or_else(|| format!("bad JPEG dims: {what}"))
        }
        other => Err(format!("unsupported JPEG colorspace {other:?}: {what}")),
    }
}

/// Encode an `RgbImage` to JPEG bytes using SIMD `jpeg-encoder`.
pub fn encode_jpeg(img: &RgbImage, quality: u8) -> Result<Vec<u8>, String> {
    encode_jpeg_bytes(img.as_raw(), img.width(), img.height(), quality).map(|(b, _)| b)
}

/// Encode interleaved RGB -> JPEG bytes via SIMD `jpeg-encoder` with true
/// `4:2:0` chroma subsampling (`SamplingFactor::F_2_2`), matching smartphone
/// camera JPEG encoders.
/// Returns the bytes plus the codec tag (`"zune"`) recorded in params.
pub(crate) fn encode_jpeg_bytes(
    rgb: &[u8],
    w: u32,
    h: u32,
    quality: u8,
) -> Result<(Vec<u8>, &'static str), String> {
    let w16 = u16::try_from(w).map_err(|_| "width exceeds JPEG limit".to_string())?;
    let h16 = u16::try_from(h).map_err(|_| "height exceeds JPEG limit".to_string())?;
    let mut buf: Vec<u8> = Vec::new();
    let mut enc = jpeg_encoder::Encoder::new(&mut buf, quality);
    enc.set_sampling_factor(jpeg_encoder::SamplingFactor::F_2_2);
    enc.encode(rgb, w16, h16, jpeg_encoder::ColorType::Rgb)
        .map_err(|e| format!("jpeg encode: {e:?}"))?;
    Ok((buf, "zune"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!(
            "doc-photo-degrade-codecs-{tag}-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn tiny_input(dir: &Path, name: &str) -> PathBuf {
        let mut img = RgbImage::from_pixel(64, 64, image::Rgb([255, 255, 255]));
        for x in 8..56 {
            for t in 0..2 {
                img.put_pixel(x, 20 + t, image::Rgb([0, 0, 0]));
            }
        }
        let p = dir.join(name);
        img.save(&p).unwrap();
        p
    }

    #[test]
    fn zune_codecs_roundtrip_rgb() {
        let dir = test_dir("codec");
        let input = tiny_input(&dir, "in.png");
        let img = decode_image(&input).unwrap();
        assert_eq!((img.width(), img.height()), (64, 64));
        assert_eq!(img.get_pixel(0, 0).0, [255, 255, 255]);
        assert_eq!(img.get_pixel(10, 20).0, [0, 0, 0]);
        let jp = dir.join("round.jpg");
        let (bytes, tag) = encode_jpeg_bytes(img.as_raw(), 64, 64, 90).unwrap();
        assert_eq!(tag, "zune");
        std::fs::write(&jp, &bytes).unwrap();
        let raw = std::fs::read(&jp).unwrap();
        let back = decode_jpeg_bytes(&raw, "test").unwrap();
        assert_eq!((back.width(), back.height()), (64, 64));
        let drift: u64 = img
            .as_raw()
            .iter()
            .zip(back.as_raw().iter())
            .map(|(a, b)| (*a as i16 - *b as i16).unsigned_abs() as u64)
            .sum();
        let mean = drift as f64 / img.as_raw().len() as f64;
        assert!(mean < 8.0, "JPEG q90 mean abs drift too large: {mean}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn decode_cache_hits_and_sees_rewrites() {
        let _guard = DECODE_CACHE_TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        set_decode_cache_cap(32);
        let dir = test_dir("deccache");
        let input = tiny_input(&dir, "in.png");
        let before = decode_cache_hits();
        let a = decode_image(&input).unwrap();
        let b = decode_image(&input).unwrap();
        assert_eq!(a.as_raw(), b.as_raw());
        assert!(
            decode_cache_hits() > before,
            "second decode of the same file must hit the cache"
        );
        let mut black = RgbImage::from_pixel(48, 48, image::Rgb([0, 0, 0]));
        for x in 0..48 {
            black.put_pixel(x, 0, image::Rgb([255, 255, 255]));
        }
        black.save(&input).unwrap();
        let c = decode_image(&input).unwrap();
        assert_eq!((c.width(), c.height()), (48, 48));
        assert_ne!(a.as_raw(), c.as_raw(), "rewritten file must decode fresh");
        std::fs::remove_dir_all(&dir).ok();
    }

    static DECODE_CACHE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    struct DecodeCacheCapResetGuard;
    impl Drop for DecodeCacheCapResetGuard {
        fn drop(&mut self) {
            set_decode_cache_cap(32);
        }
    }

    #[test]
    fn set_decode_cache_cap_respects_cap_2_and_0() {
        let _guard = DECODE_CACHE_TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let _reset = DecodeCacheCapResetGuard;

        let dir = test_dir("deccap");
        let p1 = tiny_input(&dir, "p1.png");
        let p2 = tiny_input(&dir, "p2.png");
        let p3 = tiny_input(&dir, "p3.png");

        set_decode_cache_cap(0);
        set_decode_cache_cap(2);
        assert_eq!(decode_cache_cap(), 2);

        // Insert 2 entries: both hit on re-read.
        let _ = decode_image(&p1).unwrap();
        let _ = decode_image(&p2).unwrap();
        let hits0 = decode_cache_hits();
        let _ = decode_image(&p1).unwrap();
        let _ = decode_image(&p2).unwrap();
        assert_eq!(decode_cache_hits(), hits0 + 2);

        // 3rd entry clears the 2-entry cache before inserting p3; p1 misses, p3 hits.
        let _ = decode_image(&p3).unwrap();
        let hits1 = decode_cache_hits();
        let _ = decode_image(&p3).unwrap();
        assert_eq!(decode_cache_hits(), hits1 + 1);
        let hits2 = decode_cache_hits();
        let _ = decode_image(&p1).unwrap();
        assert_eq!(decode_cache_hits(), hits2, "evicted p1 must miss");

        // Setting cap=0 clears cache and skips all gets/puts.
        set_decode_cache_cap(0);
        assert_eq!(decode_cache_cap(), 0);
        let hits3 = decode_cache_hits();
        let _ = decode_image(&p3).unwrap();
        let _ = decode_image(&p3).unwrap();
        assert_eq!(decode_cache_hits(), hits3, "cap=0 must bypass cache");

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn rgb8_decoding_roundtrip_and_rejection() {
        let dir = test_dir("rgb8");
        let (w, h) = (17u32, 11u32);
        let mut pixels = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                pixels.push(((x * 13 + y * 7) % 256) as u8);
                pixels.push(((x * 3 + y * 19) % 256) as u8);
                pixels.push(((x * 29 + y * 5) % 256) as u8);
            }
        }
        let mut raw = Vec::with_capacity(12 + pixels.len());
        raw.extend_from_slice(b"RGB8");
        raw.extend_from_slice(&w.to_le_bytes());
        raw.extend_from_slice(&h.to_le_bytes());
        raw.extend_from_slice(&pixels);

        let valid_path = dir.join("valid.rgb8");
        std::fs::write(&valid_path, &raw).unwrap();
        let img = decode_input_image_uncached(&valid_path).unwrap();
        assert_eq!((img.width(), img.height()), (w, h));
        assert_eq!(img.as_raw(), &pixels);

        // Truncated body rejected
        let trunc_path = dir.join("trunc.rgb8");
        std::fs::write(&trunc_path, &raw[..raw.len() - 1]).unwrap();
        assert!(decode_input_image_uncached(&trunc_path).is_err());

        // Trailing extra byte rejected
        let mut extra = raw.clone();
        extra.push(0);
        let extra_path = dir.join("extra.rgb8");
        std::fs::write(&extra_path, &extra).unwrap();
        assert!(decode_input_image_uncached(&extra_path).is_err());

        // Short header (< 12 bytes) rejected
        let short_path = dir.join("short.rgb8");
        std::fs::write(&short_path, b"RGB8\x01\x00").unwrap();
        assert!(decode_input_image_uncached(&short_path).is_err());

        // Zero dims rejected
        let mut zero_dim = Vec::new();
        zero_dim.extend_from_slice(b"RGB8");
        zero_dim.extend_from_slice(&0u32.to_le_bytes());
        zero_dim.extend_from_slice(&4u32.to_le_bytes());
        let zero_path = dir.join("zero.rgb8");
        std::fs::write(&zero_path, &zero_dim).unwrap();
        assert!(decode_input_image_uncached(&zero_path).is_err());

        // Oversized dims rejected before allocation
        let mut huge_dim = Vec::new();
        huge_dim.extend_from_slice(b"RGB8");
        huge_dim.extend_from_slice(&45_000u32.to_le_bytes());
        huge_dim.extend_from_slice(&10u32.to_le_bytes());
        let huge_path = dir.join("huge.rgb8");
        std::fs::write(&huge_path, &huge_dim).unwrap();
        let err = decode_input_image_uncached(&huge_path).unwrap_err();
        assert!(err.contains("input too large"), "got: {err}");

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn fir_resize_matches_dims_and_stays_close_to_triangle() {
        let mut img = RgbImage::from_pixel(64, 48, image::Rgb([240, 240, 240]));
        for y in 10..30 {
            for x in 8..56 {
                img.put_pixel(x, y, image::Rgb([20, 20, 20]));
            }
        }
        let legacy = image::imageops::resize(&img, 32, 24, image::imageops::FilterType::Triangle);
        let small = resize_rgb_fir_with_kernel(img, 32, 24, ResizeKernel::Triangle).unwrap();
        assert_eq!((small.width(), small.height()), (32, 24));
        let drift: u64 = small
            .as_raw()
            .iter()
            .zip(legacy.as_raw().iter())
            .map(|(a, b)| (*a as i16 - *b as i16).unsigned_abs() as u64)
            .sum();
        let mean = drift as f64 / small.as_raw().len() as f64;
        assert!(mean < 2.0, "FIR vs Triangle mean drift too large: {mean}");
    }

    #[test]
    fn fir_resize_covers_all_five_seeded_kernels() {
        let mut img = RgbImage::from_pixel(64, 48, image::Rgb([242, 240, 236]));
        for y in 12..36 {
            for x in 8..56 {
                if (x + y) % 5 == 0 {
                    img.put_pixel(x, y, image::Rgb([18, 18, 22]));
                }
            }
        }
        let mut seen = [false; 5];
        for seed in 0..400u64 {
            let idx = match ResizeKernel::from_seed(seed) {
                ResizeKernel::Triangle => 0,
                ResizeKernel::CatmullRom => 1,
                ResizeKernel::Lanczos3 => 2,
                ResizeKernel::Gaussian => 3,
                ResizeKernel::Nearest => 4,
            };
            seen[idx] = true;
            let rs = resize_rgb_fir(img.clone(), 40, 30, seed).unwrap();
            assert_eq!((rs.width(), rs.height()), (40, 30));
        }
        assert!(
            seen.iter().all(|&v| v),
            "expected all 5 G6 resize kernels to be sampled: {seen:?}"
        );

        // Distinct kernels produce distinct outputs on high-frequency edges.
        let tri = resize_rgb_fir_with_kernel(img.clone(), 40, 30, ResizeKernel::Triangle).unwrap();
        let cat =
            resize_rgb_fir_with_kernel(img.clone(), 40, 30, ResizeKernel::CatmullRom).unwrap();
        let lan = resize_rgb_fir_with_kernel(img.clone(), 40, 30, ResizeKernel::Lanczos3).unwrap();
        let gau = resize_rgb_fir_with_kernel(img.clone(), 40, 30, ResizeKernel::Gaussian).unwrap();
        let nea = resize_rgb_fir_with_kernel(img, 40, 30, ResizeKernel::Nearest).unwrap();
        assert_ne!(tri.as_raw(), cat.as_raw());
        assert_ne!(cat.as_raw(), lan.as_raw());
        assert_ne!(lan.as_raw(), gau.as_raw());
        assert_ne!(gau.as_raw(), nea.as_raw());
    }

    #[test]
    fn write_artifact_leaves_no_tmp() {
        let dir = test_dir("artifact");
        let target = dir.join("out.txt");
        write_artifact(&target, |p| {
            std::fs::write(p, b"hello").map_err(|e| e.to_string())
        })
        .unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), b"hello");
        assert!(!dir.join("out.txt.tmp").exists());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn jpeg_encoder_uses_420_chroma_subsampling() {
        let img = RgbImage::from_pixel(32, 32, image::Rgb([180, 90, 45]));
        let bytes = encode_jpeg(&img, 85).expect("encode_jpeg");
        // Scan JPEG markers for SOF0 (0xFF, 0xC0) and verify 4:2:0 sampling:
        // component 1 (Y) = 0x22 (2x2), component 2 (Cb) = 0x11, component 3 (Cr) = 0x11.
        let mut i = 2usize; // skip SOI (0xFF 0xD8)
        let mut found_sof0 = false;
        while i + 4 < bytes.len() {
            if bytes[i] != 0xFF {
                break;
            }
            let marker = bytes[i + 1];
            let len = u16::from_be_bytes([bytes[i + 2], bytes[i + 3]]) as usize;
            if marker == 0xC0 {
                // SOF0 payload: precision(1), height(2), width(2), n_comp(1), then [id, hv, qtable]*n_comp
                let n_comp = bytes[i + 9];
                assert_eq!(n_comp, 3, "expected 3 YCbCr components");
                let y_hv = bytes[i + 11];
                let cb_hv = bytes[i + 14];
                let cr_hv = bytes[i + 17];
                assert_eq!(y_hv, 0x22, "Y sampling must be 2x2 (4:2:0)");
                assert_eq!(cb_hv, 0x11, "Cb sampling must be 1x1 (4:2:0)");
                assert_eq!(cr_hv, 0x11, "Cr sampling must be 1x1 (4:2:0)");
                found_sof0 = true;
                break;
            }
            if marker == 0xDA || len < 2 {
                break;
            }
            i += 2 + len;
        }
        assert!(found_sof0, "SOF0 marker not found in JPEG stream");
    }

    #[test]
    fn png_oversized_header_rejected_before_decode() {
        let make_ihdr_only_png = |w: u32, h: u32| {
            let mut png = Vec::new();
            png.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
            let mut ihdr = Vec::new();
            ihdr.extend_from_slice(b"IHDR");
            ihdr.extend_from_slice(&w.to_be_bytes());
            ihdr.extend_from_slice(&h.to_be_bytes());
            ihdr.push(8); // bit depth
            ihdr.push(2); // color type: truecolor RGB
            ihdr.push(0); // compression
            ihdr.push(0); // filter
            ihdr.push(0); // interlace
            let crc = crc32_ieee(&ihdr);
            png.extend_from_slice(&13u32.to_be_bytes());
            png.extend_from_slice(&ihdr);
            png.extend_from_slice(&crc.to_be_bytes());
            // Empty IDAT + IEND so decode_headers() finishes cleanly without pixel data.
            let idat_crc = crc32_ieee(b"IDAT");
            png.extend_from_slice(&0u32.to_be_bytes());
            png.extend_from_slice(b"IDAT");
            png.extend_from_slice(&idat_crc.to_be_bytes());
            let iend_crc = crc32_ieee(b"IEND");
            png.extend_from_slice(&0u32.to_be_bytes());
            png.extend_from_slice(b"IEND");
            png.extend_from_slice(&iend_crc.to_be_bytes());
            png
        };

        // 35_000 x 35_000 passes zune-png's per-dim 40k cap, then check_input_dims
        // rejects 4.9 GB > MAX_INPUT_ALLOC BEFORE decode() is ever called.
        let png_alloc = make_ihdr_only_png(35_000, 35_000);
        let err =
            decode_png_bytes(&png_alloc, "huge.png").expect_err("oversized PNG must be rejected");
        assert!(
            err.contains("input too large"),
            "expected 'input too large' before decode, got: {err}"
        );

        // 45_000 x 10 is also rejected at header decode before any pixel allocation.
        let png_dim = make_ihdr_only_png(45_000, 10);
        assert!(decode_png_bytes(&png_dim, "wide.png").is_err());
    }

    fn crc32_ieee(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }

    #[test]
    fn rgba_and_lumaa_composite_over_white_and_reject_bad_len() {
        // 3x1 RGBA: opaque black, fully transparent black, half-alpha black.
        let rgba = [0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 128];
        let img = rgb8_from_components(&rgba, 3, 1, "rgba").unwrap();
        assert_eq!(img.get_pixel(0, 0).0, [0, 0, 0]);
        assert_eq!(img.get_pixel(1, 0).0, [255, 255, 255]);
        assert_eq!(img.get_pixel(2, 0).0, [127, 127, 127]);

        // 2x1 LumaA: fully transparent dark, opaque dark.
        let la = [10, 0, 40, 255];
        let img_la = rgb8_from_components(&la, 2, 1, "la").unwrap();
        assert_eq!(img_la.get_pixel(0, 0).0, [255, 255, 255]);
        assert_eq!(img_la.get_pixel(1, 0).0, [40, 40, 40]);

        // Exact length check: 3*n + 1 must fail instead of silently truncating.
        let bad = [255u8; 7];
        assert!(rgb8_from_components(&bad, 2, 1, "bad").is_err());
    }

    #[test]
    fn resize_rgb_fir_falls_back_from_nearest_to_triangle_above_2x_downscale() {
        let nearest_seed = (0..10_000u64)
            .find(|&s| ResizeKernel::from_seed(s) == ResizeKernel::Nearest)
            .expect("must find a seed selecting ResizeKernel::Nearest");

        // Build a 120x90 image with crisp 1-px vertical & horizontal hairlines so
        // Nearest vs Triangle produce unmistakably different pixels.
        let (w, h) = (120u32, 90u32);
        let mut img = RgbImage::from_pixel(w, h, image::Rgb([250, 248, 244]));
        for y in 0..h {
            for x in (1..w).step_by(7) {
                img.put_pixel(x, y, image::Rgb([15, 20, 25]));
            }
        }
        for x in 0..w {
            for y in (2..h).step_by(9) {
                img.put_pixel(x, y, image::Rgb([20, 15, 25]));
            }
        }

        // > 2x downscale on both axes (120x90 -> 40x30): must fall back to Triangle.
        let down_gt2x = resize_rgb_fir(img.clone(), 40, 30, nearest_seed).unwrap();
        let expected_tri =
            resize_rgb_fir_with_kernel(img.clone(), 40, 30, ResizeKernel::Triangle).unwrap();
        let raw_nearest =
            resize_rgb_fir_with_kernel(img.clone(), 40, 30, ResizeKernel::Nearest).unwrap();
        assert_eq!(down_gt2x.as_raw(), expected_tri.as_raw());
        assert_ne!(down_gt2x.as_raw(), raw_nearest.as_raw());

        // > 2x on a single axis only (120 > 40*2, while 90 <= 60*2): must also fall back to Triangle.
        let down_width_gt2x = resize_rgb_fir(img.clone(), 40, 60, nearest_seed).unwrap();
        let expected_tri_w =
            resize_rgb_fir_with_kernel(img.clone(), 40, 60, ResizeKernel::Triangle).unwrap();
        assert_eq!(down_width_gt2x.as_raw(), expected_tri_w.as_raw());

        // Exact 2x downscale (120x90 -> 60x45): not > 2x, so Nearest is preserved.
        let down_2x = resize_rgb_fir(img.clone(), 60, 45, nearest_seed).unwrap();
        let expected_nea_2x =
            resize_rgb_fir_with_kernel(img, 60, 45, ResizeKernel::Nearest).unwrap();
        assert_eq!(down_2x.as_raw(), expected_nea_2x.as_raw());
    }
}
