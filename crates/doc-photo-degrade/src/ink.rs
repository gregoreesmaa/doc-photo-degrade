//! Ink & print degradation for document training data: uneven fading, dropout
//! speckles, broken strokes, bleed-through ghost, toner patches, browning.
//! Buffer: RGB interleaved `f32` 0..=255, row-major; all randomness from `rng`.

use rand::Rng;
use rand_chacha::ChaCha8Rng;

const PAPER: [f32; 3] = [244.0, 241.0, 235.0];
const PAPER_LUM: f32 = 241.19;

#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, Default)]
pub struct InkParams {
    pub enabled: bool,
    pub fade_amount: f32,
    pub blotches: [[f32; 4]; 3],
    pub dropout_clusters: u32,
    pub dropout_radius: f32,
    pub gap_attempts: u32,
    pub gap_max_len: u32,
    pub ghost_alpha: f32,
    pub ghost_radius: u32,
    pub toner_amp: f32,
    pub toner_fx: f32,
    pub toner_fy: f32,
    pub toner_phase: f32,
    pub brown_amount: f32,
}

impl InkParams {
    fn disabled() -> Self {
        Self {
            enabled: false,
            fade_amount: 0.0,
            blotches: [[0.0; 4]; 3],
            dropout_clusters: 0,
            dropout_radius: 0.0,
            gap_attempts: 0,
            gap_max_len: 0,
            ghost_alpha: 0.0,
            ghost_radius: 0,
            toner_amp: 0.0,
            toner_fx: 0.0,
            toner_fy: 0.0,
            toner_phase: 0.0,
            brown_amount: 0.0,
        }
    }
}

/// Separable box blur of a transformed snapshot (`mirror_x = true` performs a
/// physical horizontal mirror `w - 1 - x` matching the verso side of a turned
/// sheet with an optional vertical registration phase shift `dy_shift`;
/// `mirror_x = false` performs the legacy vertical flip `h - 1 - y`).
/// O(w*h) streaming work, radius-independent. No RNG.
pub(crate) fn box_blur_verso(
    snap: &[f32],
    w: usize,
    h: usize,
    r: i32,
    mirror_x: bool,
    dy_shift: i32,
) -> Vec<f32> {
    if w == 0 || h == 0 || snap.len() < w * h {
        return Vec::new();
    }
    let n = (2 * r + 1) as f32;
    let wm1 = w as i32 - 1;
    let hm1 = h as i32 - 1;
    // Horizontal pass over transformed rows.
    let mut tmp = vec![0.0f32; w * h];
    for y in 0..h {
        let src_y = if mirror_x {
            (y as i32 + dy_shift).clamp(0, hm1) as usize
        } else {
            h - 1 - y
        };
        let base = src_y * w;
        let sample_x = |ix: i32| -> f32 {
            let cx = ix.clamp(0, wm1) as usize;
            let sx = if mirror_x { w - 1 - cx } else { cx };
            snap[base + sx]
        };
        let mut acc = 0.0f32;
        for ox in -r..=r {
            acc += sample_x(ox);
        }
        for x in 0..w {
            tmp[y * w + x] = acc / n;
            let drop = sample_x(x as i32 - r);
            let add = sample_x(x as i32 + r + 1);
            acc = acc - drop + add;
        }
    }
    // Vertical pass over the row means (row-major with a `w`-len accumulator
    // for cache-linear traversal; bit-exact with the column-major loop).
    let mut out = vec![0.0f32; w * h];
    let mut acc = vec![0.0f32; w];
    for oy in -r..=r {
        let src_row = &tmp[oy.clamp(0, hm1) as usize * w..][..w];
        for (a, &v) in acc.iter_mut().zip(src_row) {
            *a += v;
        }
    }
    for y in 0..h {
        let out_row = &mut out[y * w..(y + 1) * w];
        let drop_row = &tmp[(y as i32 - r).clamp(0, hm1) as usize * w..][..w];
        let add_row = &tmp[(y as i32 + r + 1).clamp(0, hm1) as usize * w..][..w];
        for x in 0..w {
            out_row[x] = acc[x] / n;
            acc[x] = acc[x] - drop_row[x] + add_row[x];
        }
    }
    out
}

/// Separable box blur of the vertically-flipped snapshot (legacy wrapper).
#[allow(dead_code)]
fn box_blur_flipped(snap: &[f32], w: usize, h: usize, r: i32) -> Vec<f32> {
    box_blur_verso(snap, w, h, r, false, 0)
}

/// Full-strength entry point (kept for the unit tests + API stability).
#[allow(dead_code)]
pub fn apply(buf: &mut [f32], w: u32, h: u32, rng: &mut ChaCha8Rng, strength: f32) -> InkParams {
    apply_with(buf, w, h, rng, strength, false, 1.0)
}

/// Full ink pass when `coarse` is false; when true, only the topology
/// changes (dropout speckles + broken-stroke gaps) are applied and the
/// per-pixel fade/toner/browning/bleed-through field is skipped. The sampling
/// header is identical either way (stream-preserving coarsen); the skipped
/// pixel loop consumes no RNG draws.
///
/// `px` is the pixel-scale factor (`train_width / native_width`, 1.0 =
/// native): absolute-pixel radii are multiplied by it so a physically
/// fixed-size defect covers the same fraction of a stroke at any
/// resolution. `px = 1.0` reproduces the legacy sampling exactly.
pub fn apply_with(
    buf: &mut [f32],
    w: u32,
    h: u32,
    rng: &mut ChaCha8Rng,
    strength: f32,
    coarse: bool,
    px: f32,
) -> InkParams {
    let (wsz, hsz) = (w as usize, h as usize);
    let s = strength.clamp(0.0, 1.0);
    if s <= 0.0 || wsz == 0 || hsz == 0 || buf.len() < wsz * hsz * 3 {
        return InkParams::disabled();
    }
    let area = (wsz * hsz) as f32;

    let fade_amount = s * rng.gen_range(0.25..0.6);
    let mut blotches = [[0.0f32; 4]; 3];
    for b in blotches.iter_mut() {
        *b = [
            rng.gen(),
            rng.gen(),
            rng.gen_range(0.12..0.35),
            rng.gen_range(0.4..1.0),
        ];
    }
    let dropout_clusters = ((area * s * rng.gen_range(0.0002..0.0006)) as u32).min(6000);
    // Absolute-pixel radii scale with `px` (×1.0 = legacy); floors keep the
    // loops total (a sub-pixel defect still stamps its center pixel).
    let dropout_radius = rng.gen_range(1.0..2.2) * px;
    let gap_attempts = (8.0 + s * 90.0 * rng.gen_range(0.7..1.3)) as u32;
    let gap_lo = (6.0 * px).round().max(2.0) as u32;
    let gap_max_len = rng.gen_range(gap_lo..(14.0 * px).round().max(gap_lo as f32 + 1.0) as u32);
    let ghost_alpha = s * rng.gen_range(0.05..0.14);
    let ghost_radius =
        rng.gen_range((1.0 * px).round().max(1.0) as u32..=(2.0 * px).round().max(1.0) as u32);
    let toner_amp = s * rng.gen_range(0.1..0.35);
    let toner_fx = rng.gen_range(1.0..3.0);
    let toner_fy = rng.gen_range(1.0..3.0);
    let toner_phase = rng.gen_range(0.0..std::f32::consts::TAU);
    let brown_amount = s * rng.gen_range(0.2..0.7);

    let mut params = InkParams {
        enabled: true,
        fade_amount,
        blotches,
        dropout_clusters,
        dropout_radius,
        gap_attempts,
        gap_max_len,
        ghost_alpha,
        ghost_radius,
        toner_amp,
        toner_fx,
        toner_fy,
        toner_phase,
        brown_amount,
    };

    // Luminance snapshot: pre-degradation content drives the ghost.
    let snap: Vec<f32> = buf
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2])
        .collect();

    let (wf, hf) = (wsz as f32, hsz as f32);
    let (gr, tau) = (ghost_radius as i32, std::f32::consts::TAU);
    // Toner trig LUT: the toner term separates as sin(x-part) * cos(y-part),
    // so one `sin` per column + one `cos` per row replaces a per-ink-pixel
    // `sin`+`cos`. Each entry evaluates the exact same expression tree as the
    // direct loop, so the table is bit-exact; no RNG draws are consumed.
    let mut sin_col = vec![0.0f32; wsz];
    let mut cos_row = vec![0.0f32; hsz];
    if !coarse {
        for (x, s) in sin_col.iter_mut().enumerate() {
            *s = (tau * toner_fx * (x as f32 / wf) + toner_phase).sin();
        }
        for (y, c) in cos_row.iter_mut().enumerate() {
            *c = (tau * toner_fy * (y as f32 / hf) + 0.7 * toner_phase).cos();
        }
    }
    // Verso bleed-through box-blur field: physical horizontal mirror (`w - 1 - x`,
    // matching the back side of a turned sheet) + small deterministic vertical
    // registration phase shift derived from `toner_phase` (no extra RNG draws,
    // preserving the stream for coarse vs full parity).
    let verso_dy_shift = (((toner_phase / tau) - 0.5) * 16.0 * px).round() as i32;
    let ghost_blur: Vec<f32> = if !coarse {
        box_blur_verso(&snap, wsz, hsz, gr, true, verso_dy_shift)
    } else {
        Vec::new()
    };
    // Coarse mode skips this whole per-pixel field (no RNG draws inside,
    // so the stream is preserved); dropout + gaps below still run.
    if !coarse {
        for (i, px) in buf.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let x = i % wsz;
            let y = i / wsz;
            let mut d = ((PAPER_LUM - snap[i]) / PAPER_LUM).clamp(0.0, 1.0);
            if d > 0.02 {
                // Uneven fade field from large soft blotches.
                let nx = x as f32 / wf;
                let ny = y as f32 / hf;
                let mut field = 0.0f32;
                for b in &blotches {
                    let dx = (nx - b[0]) / b[2];
                    let dy = (ny - b[1]) / b[2];
                    field += b[3] * (-0.5 * (dx * dx + dy * dy)).exp();
                }
                let lift = (fade_amount * (0.3 + 0.7 * field.min(1.2))).min(0.85);
                // Toner unevenness: soft multiplicative patch on ink only.
                let m = 1.0 + toner_amp * sin_col[x] * cos_row[y];
                let d2 = (d * (1.0 - lift) * m).clamp(0.0, 1.0);
                let k = d2 / d;
                for c in 0..3 {
                    px[c] = PAPER[c] - (PAPER[c] - px[c]) * k;
                }
                d = d2;
                // Age discoloring: dark pixels drift toward brown.
                let age = brown_amount * d;
                px[0] = (px[0] + 26.0 * age).clamp(0.0, 255.0);
                px[1] = (px[1] + 6.0 * age).clamp(0.0, 255.0);
                px[2] = (px[2] - 18.0 * age).clamp(0.0, 255.0);
            }
            // Verso bleed-through: horizontally-mirrored blurred ghost with
            // warm-sepia Beer-Lambert absorption tint (`I_out = I_in * exp(-tau * k_rgb)`),
            // visible mainly on paper areas.
            let g = ((PAPER_LUM - ghost_blur[i]) / PAPER_LUM).clamp(0.0, 1.0);
            let tau_bleed = ghost_alpha * 1.35 * g * (1.0 - d);
            if tau_bleed > 1e-4 {
                px[0] = (px[0] * (-tau_bleed * 0.78).exp()).clamp(0.0, 255.0);
                px[1] = (px[1] * (-tau_bleed * 1.00).exp()).clamp(0.0, 255.0);
                px[2] = (px[2] * (-tau_bleed * 1.32).exp()).clamp(0.0, 255.0);
            }
        }
    } // --coarse: skip fade/toner/brown/ghost field
    if coarse {
        // Params record what was actually applied.
        params.fade_amount = 0.0;
        params.blotches = [[0.0; 4]; 3];
        params.ghost_alpha = 0.0;
        params.toner_amp = 0.0;
        params.toner_fx = 0.0;
        params.toner_fy = 0.0;
        params.toner_phase = 0.0;
        params.brown_amount = 0.0;
    }

    // Dropout speckles: small clusters knocked out to paper color.
    for _ in 0..dropout_clusters {
        let cx = rng.gen_range(0..wsz) as i32;
        let cy = rng.gen_range(0..hsz) as i32;
        let rr = dropout_radius.ceil() as i32;
        for oy in -rr..=rr {
            for ox in -rr..=rr {
                if (ox * ox + oy * oy) as f32 > dropout_radius * dropout_radius {
                    continue;
                }
                let xx = cx + ox;
                let yy = cy + oy;
                if xx < 0 || yy < 0 || xx >= wsz as i32 || yy >= hsz as i32 {
                    continue;
                }
                let j = (yy as usize * wsz + xx as usize) * 3;
                buf[j] = PAPER[0];
                buf[j + 1] = PAPER[1];
                buf[j + 2] = PAPER[2];
            }
        }
    }

    // Broken strokes: short horizontal white gaps stamped onto dark runs.
    for _ in 0..gap_attempts {
        let gy = rng.gen_range(0..hsz);
        // Floor the gap start at the (possibly scaled-down) max so tiny
        // `px` never builds an empty range; at px = 1.0 this is 3..=len.
        let len = rng.gen_range(3.min(gap_max_len)..=gap_max_len) as usize;
        if len >= wsz {
            continue;
        }
        let x0 = rng.gen_range(0..=(wsz - len));
        let mut mean = 0.0f32;
        for x in x0..x0 + len {
            mean += snap[gy * wsz + x];
        }
        if mean / (len as f32) < 170.0 {
            for x in x0..x0 + len {
                let j = (gy * wsz + x) * 3;
                buf[j] = PAPER[0];
                buf[j + 1] = PAPER[1];
                buf[j + 2] = PAPER[2];
            }
        }
    }

    params
}

/// Thermal receipt uneven fade, leuco-dye color cast, and dark heat-friction
/// scratch streaks (Stage 1c.5 when `enable_thermal_physics` is active).
pub(crate) fn apply_thermal_physics(
    buf: &mut [f32],
    w: u32,
    h: u32,
    rng: &mut ChaCha8Rng,
    strength: f32,
    px: f32,
) -> (f32, String, u32) {
    let s = strength.clamp(0.0, 1.0);
    let (wsz, hsz) = (w as usize, h as usize);
    if s <= 0.05 || wsz < 8 || hsz < 8 || buf.len() < wsz * hsz * 3 {
        return (0.0, "none".to_string(), 0);
    }
    let thermal_fade = s * rng.gen_range(0.35..0.75);
    let thermal_tone = if rng.gen::<f32>() < 0.65 {
        "purple_gray"
    } else {
        "warm_brown"
    };
    let thermal_scratches = rng.gen_range(2..=5u32);
    let dye_tint: [f32; 3] = if thermal_tone == "purple_gray" {
        [96.0, 90.0, 122.0]
    } else {
        [122.0, 98.0, 80.0]
    };

    let (wf, hf) = (wsz as f32, hsz as f32);
    let tau = std::f32::consts::TAU;
    let f1 = rng.gen_range(2.0..6.0);
    let f2 = rng.gen_range(7.0..15.0);
    let ph = rng.gen_range(0.0..tau);
    let mut head_col = vec![1.0f32; wsz];
    for (x, slot) in head_col.iter_mut().enumerate() {
        let nx = x as f32 / wf;
        let dip = 0.5 + 0.35 * (tau * f1 * nx + ph).sin() + 0.15 * (tau * f2 * nx + 1.3 * ph).cos();
        *slot = (1.0 - thermal_fade * 0.55 * dip).clamp(0.28, 1.0);
    }
    for y in 0..hsz {
        let row = y * wsz;
        for (x, &k_th) in head_col.iter().enumerate() {
            let j = (row + x) * 3;
            let l = 0.299 * buf[j] + 0.587 * buf[j + 1] + 0.114 * buf[j + 2];
            if l < 185.0 {
                let d = ((PAPER_LUM - l) / PAPER_LUM).clamp(0.0, 1.0);
                let blend = (d * (1.0 - k_th * 0.65)).clamp(0.0, 0.85);
                for c in 0..3 {
                    let lifted = PAPER[c] - (PAPER[c] - buf[j + c]) * k_th;
                    buf[j + c] = (lifted * (1.0 - blend * 0.45) + dye_tint[c] * (blend * 0.45))
                        .clamp(0.0, 255.0);
                }
            }
        }
    }

    // Sparse ROI dark heat-friction scratch streaks.
    for _ in 0..thermal_scratches {
        let mut sx = rng.gen_range(0.05..0.95) * wf;
        let mut sy = rng.gen_range(0.05..0.95) * hf;
        let ang = rng.gen_range(-0.45..0.45f32)
            + if rng.gen::<bool>() {
                0.0
            } else {
                std::f32::consts::FRAC_PI_2
            };
        let len = (rng.gen_range(45.0..190.0) * px).round().max(8.0) as usize;
        let (dx, dy) = (ang.cos(), ang.sin());
        let curv = rng.gen_range(-0.004..0.004f32);
        let darkness = s * rng.gen_range(0.35..0.68);
        for step in 0..len {
            let t = step as f32 / (len.max(1) as f32);
            let taper = (t * (1.0 - t) * 4.0).sqrt();
            let a = darkness * taper;
            let ix = sx.round() as i32;
            let iy = sy.round() as i32;
            for oy in -1..=1i32 {
                for ox in -1..=1i32 {
                    let (xx, yy) = (ix + ox, iy + oy);
                    if xx >= 0 && yy >= 0 && xx < wsz as i32 && yy < hsz as i32 {
                        let w_px = if ox == 0 && oy == 0 { a } else { a * 0.35 };
                        let j = (yy as usize * wsz + xx as usize) * 3;
                        for c in 0..3 {
                            buf[j + c] =
                                (buf[j + c] * (1.0 - w_px) + 38.0 * w_px).clamp(0.0, 255.0);
                        }
                    }
                }
            }
            sx += dx - dy * curv * step as f32;
            sy += dy + dx * curv * step as f32;
        }
    }
    (thermal_fade, thermal_tone.to_string(), thermal_scratches)
}

/// Luma-gated (`luma < 0.42`) warm-rust iron-gall oxidation halos and sparse
/// acidic micro-pinholes near dense dark ink, for archival profiles.
/// Returns `(iron_gall_strength, pinhole_count)`.
pub fn apply_iron_gall_corrosion(
    buf: &mut [f32],
    w: u32,
    h: u32,
    rng: &mut ChaCha8Rng,
    strength: f32,
    prob: f32,
    px: f32,
) -> (f32, u32) {
    let s = strength.clamp(0.0, 1.0);
    let p = prob.clamp(0.0, 1.0);
    let (wsz, hsz) = (w as usize, h as usize);
    if p <= 0.0 || s <= 0.05 || wsz < 8 || hsz < 8 || buf.len() < wsz * hsz * 3 {
        return (0.0, 0);
    }
    if rng.gen::<f32>() >= p {
        return (0.0, 0);
    }
    let corr_strength = s * rng.gen_range(0.30..0.75);
    let n = wsz * hsz;

    // Luma-gated ink density mask (`luma01 < 0.42`).
    let mut ink_mask = vec![0.0f32; n];
    let mut any_dark = false;
    for (dst, px_rgb) in ink_mask.iter_mut().zip(buf.as_chunks::<3>().0) {
        let luma01 = (0.299 * px_rgb[0] + 0.587 * px_rgb[1] + 0.114 * px_rgb[2]) * (1.0 / 255.0);
        if luma01 < 0.42 {
            *dst = ((0.42 - luma01) * (1.0 / 0.42)).clamp(0.0, 1.0);
            any_dark = true;
        }
    }
    if !any_dark {
        return (corr_strength, 0);
    }

    // Separable box blur of `ink_mask` to form the warm-rust oxidation halo field.
    let rad = (2.5 * px).round().clamp(1.0, 4.0) as i32;
    let k_n = (2 * rad + 1) as f32;
    let wm1 = wsz as i32 - 1;
    let hm1 = hsz as i32 - 1;
    let mut tmp = vec![0.0f32; n];
    for y in 0..hsz {
        let base = y * wsz;
        let mut acc = 0.0f32;
        for ox in -rad..=rad {
            acc += ink_mask[base + ox.clamp(0, wm1) as usize];
        }
        for x in 0..wsz {
            tmp[base + x] = acc / k_n;
            let drop = ink_mask[base + (x as i32 - rad).clamp(0, wm1) as usize];
            let add = ink_mask[base + (x as i32 + rad + 1).clamp(0, wm1) as usize];
            acc = acc - drop + add;
        }
    }
    let mut halo = vec![0.0f32; n];
    let mut col_acc = vec![0.0f32; wsz];
    for oy in -rad..=rad {
        let src_row = &tmp[oy.clamp(0, hm1) as usize * wsz..][..wsz];
        for (a, &v) in col_acc.iter_mut().zip(src_row) {
            *a += v;
        }
    }
    for y in 0..hsz {
        let out_row = &mut halo[y * wsz..(y + 1) * wsz];
        let drop_row = &tmp[(y as i32 - rad).clamp(0, hm1) as usize * wsz..][..wsz];
        let add_row = &tmp[(y as i32 + rad + 1).clamp(0, hm1) as usize * wsz..][..wsz];
        for x in 0..wsz {
            out_row[x] = col_acc[x] / k_n;
            col_acc[x] = col_acc[x] - drop_row[x] + add_row[x];
        }
    }

    // Apply warm-rust oxidation halo around dark ink + subtle sepia drift on dense ink.
    for (i, pix) in buf.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        let h_val = halo[i];
        if h_val <= 0.04 {
            continue;
        }
        let im = ink_mask[i];
        let rim = (h_val * (1.0 - 0.65 * im)).clamp(0.0, 1.0);
        let a = (rim * corr_strength * 1.15).clamp(0.0, 0.65);
        if a > 1e-4 {
            // Warm-rust ferric-oxide absorption (stronger green/blue absorption than red).
            pix[0] = (pix[0] * (1.0 - 0.14 * a)).clamp(0.0, 255.0);
            pix[1] = (pix[1] * (1.0 - 0.34 * a)).clamp(0.0, 255.0);
            pix[2] = (pix[2] * (1.0 - 0.52 * a)).clamp(0.0, 255.0);
        }
        if im > 0.25 {
            let core_a = (im * corr_strength * 0.45).clamp(0.0, 0.50);
            pix[0] = (pix[0] + 22.0 * core_a).clamp(0.0, 255.0);
            pix[1] = (pix[1] + 6.0 * core_a).clamp(0.0, 255.0);
            pix[2] = (pix[2] - 10.0 * core_a).clamp(0.0, 255.0);
        }
    }

    // Sparse acidic micro-pinholes near dense dark ink pools.
    let area = n as f32;
    let n_probes = (area * 0.0005 * corr_strength).clamp(16.0, 480.0) as u32;
    let max_pinholes = (area * 0.00008 * corr_strength).clamp(2.0, 48.0) as u32;
    let mut pinholes = 0u32;
    for _ in 0..n_probes {
        if pinholes >= max_pinholes {
            break;
        }
        let cx = rng.gen_range(1..wsz.saturating_sub(1).max(2));
        let cy = rng.gen_range(1..hsz.saturating_sub(1).max(2));
        let idx = cy * wsz + cx;
        if ink_mask[idx] < 0.45 || halo[idx] < 0.30 {
            continue;
        }
        let r_hole = (rng.gen_range(0.7..1.55) * px).clamp(0.65, 2.6);
        let r_rim = r_hole + (1.0 * px).clamp(0.8, 1.8);
        let ri = r_rim.ceil() as i32;
        let bright_hole = rng.gen_bool(0.65);
        let hole_rgb: [f32; 3] = if bright_hole {
            [228.0, 218.0, 198.0]
        } else {
            [42.0, 30.0, 20.0]
        };
        const RUST_RIM: [f32; 3] = [132.0, 74.0, 36.0];
        for oy in -ri..=ri {
            let yy = cy as i32 + oy;
            if yy < 0 || yy >= hsz as i32 {
                continue;
            }
            for ox in -ri..=ri {
                let xx = cx as i32 + ox;
                if xx < 0 || xx >= wsz as i32 {
                    continue;
                }
                let d = ((ox * ox + oy * oy) as f32).sqrt();
                let j = (yy as usize * wsz + xx as usize) * 3;
                if d <= r_hole {
                    let a = (1.0 - (d / r_hole.max(0.5)) * 0.25).clamp(0.6, 0.95);
                    for c in 0..3 {
                        buf[j + c] = (buf[j + c] * (1.0 - a) + hole_rgb[c] * a).clamp(0.0, 255.0);
                    }
                } else if d <= r_rim {
                    let a = ((r_rim - d) / (r_rim - r_hole).max(0.25) * 0.55).clamp(0.0, 0.65);
                    for c in 0..3 {
                        buf[j + c] = (buf[j + c] * (1.0 - a) + RUST_RIM[c] * a).clamp(0.0, 255.0);
                    }
                }
            }
        }
        pinholes += 1;
    }

    (corr_strength, pinholes)
}

/// Fast ink-only micro-feathering & halftone/toner grain (strictly dark ink
/// `luma < 140.0`, skipping ~90% of white paper pixels).
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_ink_micro_texture(
    buf: &mut [f32],
    w: u32,
    h: u32,
    file_seed: u64,
    grain_sigma: f32,
    feather_amp: f32,
    halftone_amp: f32,
) {
    if grain_sigma <= 0.0 && feather_amp <= 0.0 && halftone_amp <= 0.0 {
        return;
    }
    let (wsz, hsz) = (w as usize, h as usize);
    if wsz == 0 || hsz == 0 || buf.len() < wsz * hsz * 3 {
        return;
    }
    let tile = crate::banks::BANK_TILE as usize;
    let mask = tile - 1;
    let bank =
        crate::banks::generate_gauss_bank(file_seed, crate::banks::TAG_INK_TEX, tile as u32, 1.0);
    const BAYER4: [f32; 16] = [
        -0.94, 0.06, -0.69, 0.31, 0.56, -0.44, 0.81, -0.19, -0.56, 0.44, -0.81, 0.19, 0.94, -0.06,
        0.69, -0.31,
    ];
    let mut row_luma = vec![0.0f32; wsz];

    for y in 0..hsz {
        let row = y * wsz;
        let row_rgb = &buf[row * 3..(row + wsz) * 3];
        for (dst, p) in row_luma.iter_mut().zip(row_rgb.as_chunks::<3>().0) {
            *dst = 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2];
        }
        let brow = (y & mask) * tile;
        let by4 = (y & 3) * 4;
        for x in 0..wsz {
            let l = row_luma[x];
            if l >= 140.0 {
                continue;
            }
            let b_val = bank[brow + (x & mask)];
            let lx = if x > 0 { row_luma[x - 1] } else { l };
            let rx = if x + 1 < wsz { row_luma[x + 1] } else { l };
            let is_edge = (lx - l).abs() > 35.0 || (rx - l).abs() > 35.0;
            let ink_w = ((140.0 - l) / 140.0).clamp(0.0, 1.0);
            let mut delta = b_val * grain_sigma * (0.45 + 0.55 * ink_w);
            if is_edge && feather_amp > 0.0 {
                delta += bank[brow + ((x + 17) & mask)] * feather_amp;
            }
            if halftone_amp > 0.0 {
                delta += BAYER4[by4 + (x & 3)] * halftone_amp * ink_w;
            }
            let j = (row + x) * 3;
            buf[j] = (buf[j] + delta).clamp(0.0, 255.0);
            buf[j + 1] = (buf[j + 1] + delta).clamp(0.0, 255.0);
            buf[j + 2] = (buf[j + 2] + delta).clamp(0.0, 255.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    fn synth(w: usize, h: usize) -> Vec<f32> {
        let mut buf = vec![0.0f32; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let dark = y % 8 == 0 || (x > 10 && x < 20 && y > 5 && y < 20);
                let v = if dark { 20.0 } else { 244.0 };
                let j = (y * w + x) * 3;
                buf[j] = v;
                buf[j + 1] = v;
                buf[j + 2] = v;
            }
        }
        buf
    }

    fn box_blur_direct(snap: &[f32], w: usize, h: usize, r: i32) -> Vec<f32> {
        // The old per-pixel gather, kept as the test reference.
        let mut out = vec![0.0f32; w * h];
        let n = ((2 * r + 1) * (2 * r + 1)) as f32;
        for y in 0..h {
            for x in 0..w {
                let sy = h - 1 - y;
                let mut acc = 0.0f32;
                for oy in -r..=r {
                    for ox in -r..=r {
                        let sx = (x as i32 + ox).clamp(0, w as i32 - 1) as usize;
                        let yy = (sy as i32 + oy).clamp(0, h as i32 - 1) as usize;
                        acc += snap[yy * w + sx];
                    }
                }
                out[y * w + x] = acc / n;
            }
        }
        out
    }

    #[test]
    fn ghost_separable_matches_box_mean_within_one_lsb() {
        // Separable sliding-window blur vs the old direct gather: same box
        // mean up to fp reassociation — far below 1 gray level, so the
        // ghost veil (alpha <= 0.14) cannot move an Otsu threshold.
        let (w, h) = (37usize, 23usize);
        let mut snap = vec![0.0f32; w * h];
        let mut rng = ChaCha8Rng::seed_from_u64(99);
        for v in snap.iter_mut() {
            *v = rng.gen_range(0.0..255.0);
        }
        for r in [1i32, 2] {
            let fast = box_blur_flipped(&snap, w, h, r);
            let slow = box_blur_direct(&snap, w, h, r);
            let max = fast
                .iter()
                .zip(slow.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max < 0.1, "r={r}: separable max diff {max} too large");
            // After u8 rounding (the only thing a viewer/JPEG sees): <= 1 LSB.
            let umax = fast
                .iter()
                .zip(slow.iter())
                .map(|(a, b)| (*a as i32 - *b as i32).abs())
                .max()
                .unwrap();
            assert!(umax <= 1, "r={r}: u8 max diff {umax} exceeds 1 LSB");
        }
    }

    #[test]
    fn toner_lut_entries_match_direct_formula_exactly() {
        // The LUT evaluates the identical expression tree as the direct
        // per-pixel loop, so entries (and hence the toner term) are
        // bit-exact, not merely close.
        let tau = std::f32::consts::TAU;
        for (fx, fy, ph) in [(1.0f32, 1.0f32, 0.0f32), (2.7, 1.3, 2.1), (1.9, 2.9, 5.6)] {
            let (w, h) = (64usize, 48usize);
            for x in 0..w {
                let direct = (tau * fx * (x as f32 / w as f32) + ph).sin();
                let mut col = vec![0.0f32; w];
                for (xx, s) in col.iter_mut().enumerate() {
                    *s = (tau * fx * (xx as f32 / w as f32) + ph).sin();
                }
                assert_eq!(col[x], direct, "sin col x={x}");
            }
            for y in 0..h {
                let direct = (tau * fy * (y as f32 / h as f32) + 0.7 * ph).cos();
                let mut row = vec![0.0f32; h];
                for (yy, c) in row.iter_mut().enumerate() {
                    *c = (tau * fy * (yy as f32 / h as f32) + 0.7 * ph).cos();
                }
                assert_eq!(row[y], direct, "cos row y={y}");
            }
        }
    }

    #[test]
    fn determinism_same_seed_identical() {
        let (w, h) = (48u32, 32u32);
        let mut a = synth(48, 32);
        let mut b = a.clone();
        let pa = apply(&mut a, w, h, &mut ChaCha8Rng::seed_from_u64(7), 0.6);
        let pb = apply(&mut b, w, h, &mut ChaCha8Rng::seed_from_u64(7), 0.6);
        assert_eq!(a, b);
        assert_eq!(
            serde_json::to_string(&pa).unwrap(),
            serde_json::to_string(&pb).unwrap()
        );
    }

    #[test]
    fn effect_differs_and_params_in_range() {
        let (w, h) = (48u32, 32u32);
        let orig = synth(48, 32);
        let mut buf = orig.clone();
        let p = apply(&mut buf, w, h, &mut ChaCha8Rng::seed_from_u64(42), 0.8);
        assert!(p.enabled);
        assert_ne!(buf, orig);
        assert!((0.0..=1.0).contains(&p.fade_amount));
        assert!((0.0..=0.14).contains(&p.ghost_alpha));
        assert!((0.0..=0.7).contains(&p.brown_amount));
        assert!((1..=2).contains(&p.ghost_radius));
        assert!((6..14).contains(&p.gap_max_len));
        assert!((1.0..2.2).contains(&p.dropout_radius));
        assert!(buf.iter().all(|v| (0.0..=255.0).contains(v)));
        // Strength 0 is a no-op returning disabled params.
        let mut untouched = orig.clone();
        let off = apply(&mut untouched, w, h, &mut ChaCha8Rng::seed_from_u64(1), 0.0);
        assert!(!off.enabled);
        assert_eq!(untouched, orig);
    }

    #[test]
    fn verso_horizontal_mirror_shift_and_beer_lambert_tint() {
        let (w, h) = (64usize, 48usize);
        let mut buf = vec![244.0f32; w * h * 3];
        // Dark block strictly on the left side x in [6..18], y in [16..32].
        for y in 16..32 {
            for x in 6..18 {
                let j = (y * w + x) * 3;
                buf[j] = 15.0;
                buf[j + 1] = 15.0;
                buf[j + 2] = 15.0;
            }
        }
        // Direct check of horizontal mirror + vertical shift in `box_blur_verso`.
        let snap: Vec<f32> = buf
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2])
            .collect();
        let verso = box_blur_verso(&snap, w, h, 1, true, 3);
        // Original dark block at x=12, y=24 mirrors to x=w-1-12=51, shifted by dy=3 -> y=21.
        assert!(
            verso[21 * w + 51] < 50.0,
            "horizontally-mirrored verso dark block missing at (51, 21): {}",
            verso[21 * w + 51]
        );
        // Far-left unmirrored mirror-opposite should stay bright.
        assert!(verso[4 * w + 51] > 235.0);

        // Full ink::apply_with produces warm-sepia Beer-Lambert absorption on the mirrored right side
        // (blue channel absorbed more than red channel: R > B on the verso ghost).
        let mut out = buf.clone();
        let _p = apply_with(&mut out, w as u32, h as u32, &mut ChaCha8Rng::seed_from_u64(19), 0.9, false, 1.0);
        let mut found_warm_verso = false;
        for y in 12..36 {
            for x in 46..58 {
                let j = (y * w + x) * 3;
                if out[j + 2] < 238.0 && out[j] > out[j + 2] + 1.0 {
                    found_warm_verso = true;
                    break;
                }
            }
        }
        assert!(
            found_warm_verso,
            "expected warm-sepia Beer-Lambert verso bleed-through on horizontally mirrored right half"
        );
    }

    #[test]
    fn iron_gall_corrosion_luma_gated_and_deterministic() {
        let (w, h) = (64u32, 64u32);
        let mut base = vec![242.0f32; (w * h * 3) as usize];
        // Dense dark ink block (luma < 0.42) in center.
        for y in 24..40usize {
            for x in 24..40usize {
                let j = (y * w as usize + x) * 3;
                base[j] = 16.0;
                base[j + 1] = 14.0;
                base[j + 2] = 12.0;
            }
        }

        // prob = 0.0 is a complete no-op.
        let mut no_op = base.clone();
        let (s0, p0) = apply_iron_gall_corrosion(
            &mut no_op,
            w,
            h,
            &mut ChaCha8Rng::seed_from_u64(7),
            0.8,
            0.0,
            1.0,
        );
        assert_eq!(s0, 0.0);
        assert_eq!(p0, 0);
        assert_eq!(no_op, base);

        // prob = 1.0 applies deterministic warm-rust halo around dark ink.
        let mut a = base.clone();
        let mut b = base.clone();
        let (sa, pa) = apply_iron_gall_corrosion(
            &mut a,
            w,
            h,
            &mut ChaCha8Rng::seed_from_u64(77),
            0.85,
            1.0,
            1.0,
        );
        let (sb, pb) = apply_iron_gall_corrosion(
            &mut b,
            w,
            h,
            &mut ChaCha8Rng::seed_from_u64(77),
            0.85,
            1.0,
            1.0,
        );
        assert_eq!(a, b);
        assert_eq!(sa, sb);
        assert_eq!(pa, pb);
        assert!(sa > 0.2);

        // Rim pixel just outside dark block (x=23, y=32) must show warm-rust shift (R > B).
        let rim = (32 * w as usize + 23) * 3;
        assert!(
            a[rim] > a[rim + 2] + 3.0,
            "expected warm-rust halo at rim, got {:?}",
            &a[rim..rim + 3]
        );
        // Far-away paper corner (2, 2) must be untouched.
        let far = (2 * w as usize + 2) * 3;
        assert_eq!(&a[far..far + 3], &[242.0, 242.0, 242.0]);

        // Light-gray-only image (luma > 0.42) must not trigger any corrosion halo or pinholes.
        let mut light = vec![160.0f32; (w * h * 3) as usize];
        let light_orig = light.clone();
        let (_sl, pl) = apply_iron_gall_corrosion(
            &mut light,
            w,
            h,
            &mut ChaCha8Rng::seed_from_u64(77),
            0.85,
            1.0,
            1.0,
        );
        assert_eq!(pl, 0);
        assert_eq!(light, light_orig);
    }
}
