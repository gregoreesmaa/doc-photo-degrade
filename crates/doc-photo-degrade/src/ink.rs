//! Ink & print degradation for document training data: uneven fading, dropout
//! speckles, broken strokes, bleed-through ghost, toner patches, browning.
//! Buffer: RGB interleaved `f32` 0..=255, row-major; all randomness from `rng`.

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

const PAPER: [f32; 3] = [244.0, 241.0, 235.0];
const PAPER_LUM: f32 = 241.19;

/// Isolated deterministic domain tag for `G7` 6-axis ink physics `Φ`.
const TAG_PHI_INK: u64 = 0x5636_5048_4949_4E4B;

/// `VARIANCE.md v6.4` `G7` hard probability caps & floors.
pub const CAP_PHI_M_BI: f32 = 0.18;
pub const CAP_PHI_CHROMATIC: f32 = 0.25;
pub const CAP_PHI_INVERT_POLARITY: f32 = 0.035;
pub const FLOOR_PHI_CROSS_PAGE_VERSO: f32 = 0.40;

/// Configuration for `VARIANCE.md v6.4` `G7` 6-axis ink physics `Φ`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhiInkConfig {
    pub enabled: bool,
    /// Bimodal ink transfer (`M_bi`: thin-stroke drop + thick-stroke bloom), clamped `<= 0.18`.
    pub m_bi_prob: f32,
    /// SDF `smin` capillary pooling at stroke junctions.
    pub sdf_smin_prob: f32,
    /// Beer-Lambert chromatic ink (`methyl_violet_ditto`, `ozalid_blue`, `sepia`, `cobalt`), clamped `<= 0.25`.
    pub chromatic_prob: f32,
    /// Inverted polarity (`polarity = -1`, negative microfilm / dark-mode), clamped `<= 0.035`.
    pub invert_polarity_prob: f32,
    /// Probability that an active verso bleed hit uses synthetic distinct non-self-mirror staves (`>= 0.40`).
    pub cross_page_verso_prob: f32,
    /// Probability of preserving a clean-ink anchor (`phi_clean_anchor = true`, skips all `Φ` axes).
    pub clean_anchor_prob: f32,
}

impl Default for PhiInkConfig {
    fn default() -> Self {
        Self::disabled()
    }
}

impl PhiInkConfig {
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            m_bi_prob: 0.0,
            sdf_smin_prob: 0.0,
            chromatic_prob: 0.0,
            invert_polarity_prob: 0.0,
            cross_page_verso_prob: 0.0,
            clean_anchor_prob: 0.0,
        }
    }

    /// Bounded `VARIANCE.md v6.4` / `v7.0` `G7` defaults used by `ProfileMix::VarianceV5`.
    /// `invert_polarity_prob = 0.018` keeps offline (`1.8% + 0.75%` dark viewer = `2.55%`)
    /// plus online (`<= 1.4%`) strictly `<= 4.0%` union cap.
    pub const fn variance_v5() -> Self {
        Self {
            enabled: true,
            m_bi_prob: 0.16,
            sdf_smin_prob: 0.20,
            chromatic_prob: 0.22,
            invert_polarity_prob: 0.018,
            cross_page_verso_prob: 0.50,
            clean_anchor_prob: 0.15,
        }
    }
}

/// Recorded outcome of `G7` 6-axis ink physics `Φ` for `DegradeParams` (`phys_v7` provenance).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhiInkOutcome {
    pub polarity: i8,
    pub m_bi: bool,
    pub sdf_smin: bool,
    pub chromatic_ink: String,
    pub verso_mode: String,
    pub phi_clean_anchor: bool,
}

impl PhiInkOutcome {
    pub fn neutral(verso_mode: &str) -> Self {
        Self {
            polarity: 1,
            m_bi: false,
            sdf_smin: false,
            chromatic_ink: "none".to_string(),
            verso_mode: verso_mode.to_string(),
            phi_clean_anchor: false,
        }
    }
}

impl Default for PhiInkOutcome {
    fn default() -> Self {
        Self::neutral("none")
    }
}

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
    apply_with(buf, w, h, rng, strength, false, 1.0, false)
}

/// Full ink pass when `coarse` is false; when true, only the topology
/// changes (dropout speckles + broken-stroke gaps) are applied and the
/// per-pixel fade/toner/browning/bleed-through field is skipped. The sampling
/// header is identical either way (stream-preserving coarsen); the skipped
/// pixel loop consumes no RNG draws.
///
/// When `skip_self_mirror_verso` is true, the self-mirror verso bleed-through
/// blur and pixel darkening are skipped (and `params.ghost_alpha` is cleared
/// to `0.0`) without altering the RNG stream, allowing `cross_page_synthetic`
/// verso bleed to run exclusively.
///
/// `px` is the pixel-scale factor (`train_width / native_width`, 1.0 =
/// native): absolute-pixel radii are multiplied by it so a physically
/// fixed-size defect covers the same fraction of a stroke at any
/// resolution. `px = 1.0` reproduces the legacy sampling exactly.
#[allow(clippy::too_many_arguments)]
pub fn apply_with(
    buf: &mut [f32],
    w: u32,
    h: u32,
    rng: &mut ChaCha8Rng,
    strength: f32,
    coarse: bool,
    px: f32,
    skip_self_mirror_verso: bool,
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
    let ghost_blur: Vec<f32> = if !coarse && !skip_self_mirror_verso {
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
            if !skip_self_mirror_verso {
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
    } else if skip_self_mirror_verso {
        params.ghost_alpha = 0.0;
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

/// `G7` Axis 1 — `M_bi` bimodal ink transfer: partial thin-stroke drop + mild thick-stroke bloom.
pub fn apply_m_bi_bimodal_transfer(
    buf: &mut [f32],
    w: u32,
    h: u32,
    rng: &mut ChaCha8Rng,
    strength: f32,
) {
    let s = strength.clamp(0.0, 1.0);
    let (wsz, hsz) = (w as usize, h as usize);
    if s <= 0.05 || wsz < 3 || hsz < 3 || buf.len() < wsz * hsz * 3 {
        return;
    }
    let drop_gain = s * rng.gen_range(0.18..0.40);
    let bloom_gain = s * rng.gen_range(0.12..0.28);
    let n = wsz * hsz;
    let mut density = vec![0.0f32; n];
    for (d, px) in density.iter_mut().zip(buf.as_chunks::<3>().0) {
        let l = 0.299 * px[0] + 0.587 * px[1] + 0.114 * px[2];
        *d = ((PAPER_LUM - l) / PAPER_LUM).clamp(0.0, 1.0);
    }
    let mut delta = vec![0.0f32; n];
    for y in 1..(hsz - 1) {
        let row = y * wsz;
        for x in 1..(wsz - 1) {
            let p = row + x;
            let d = density[p];
            let sum_n = density[p - wsz - 1]
                + density[p - wsz]
                + density[p - wsz + 1]
                + density[p - 1]
                + density[p + 1]
                + density[p + wsz - 1]
                + density[p + wsz]
                + density[p + wsz + 1];
            let mean_n = sum_n * 0.125;
            if d > 0.35 && mean_n < 0.42 {
                // Thin stroke: lift partially toward paper (thin-stroke drop).
                delta[p] += drop_gain * d * (0.45 - mean_n).max(0.0) * 1.8;
            } else if d < 0.25 && mean_n > 0.48 {
                // Adjacent to thick stroke core: bleed/bloom ink outward.
                delta[p] -= bloom_gain * (mean_n - 0.35).max(0.0) * 1.4;
            }
        }
    }
    for (i, px) in buf.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        let dv = delta[i];
        if dv > 1e-4 {
            let k = dv.clamp(0.0, 0.55);
            for (ch, &paper_c) in px.iter_mut().zip(PAPER.iter()) {
                *ch = (*ch * (1.0 - k) + paper_c * k).clamp(0.0, 255.0);
            }
        } else if dv < -1e-4 {
            let k = (-dv).clamp(0.0, 0.45);
            for ch in px.iter_mut() {
                *ch = (*ch * (1.0 - k) + 22.0 * k).clamp(0.0, 255.0);
            }
        }
    }
}

/// Polynomial smooth minimum (`smin`) for capillary meniscus pooling at stroke junctions.
#[inline]
fn poly_smin(a: f32, b: f32, k: f32) -> f32 {
    let h = (k - (a - b).abs()).max(0.0) / k.max(1e-5);
    a.min(b) - h * h * k * 0.25
}

/// `G7` Axis 2 — SDF `smin` capillary pooling at concave stroke junctions (stem/beam/staff crossings).
pub fn apply_sdf_smin_capillary_pooling(
    buf: &mut [f32],
    w: u32,
    h: u32,
    rng: &mut ChaCha8Rng,
    strength: f32,
) {
    let s = strength.clamp(0.0, 1.0);
    let (wsz, hsz) = (w as usize, h as usize);
    if s <= 0.05 || wsz < 3 || hsz < 3 || buf.len() < wsz * hsz * 3 {
        return;
    }
    let pool_k = rng.gen_range(0.28..0.55);
    let pool_gain = s * rng.gen_range(0.30..0.60);
    let n = wsz * hsz;
    // Approximate unsigned normalized distance-to-ink field `u ∈ [0, 1]` (0 = solid ink, 1 = paper).
    let mut dist = vec![1.0f32; n];
    for (u, px) in dist.iter_mut().zip(buf.as_chunks::<3>().0) {
        let l = 0.299 * px[0] + 0.587 * px[1] + 0.114 * px[2];
        *u = (l / PAPER_LUM).clamp(0.0, 1.0);
    }
    let mut pooled = vec![0.0f32; n];
    for y in 1..(hsz - 1) {
        let row = y * wsz;
        for x in 1..(wsz - 1) {
            let p = row + x;
            let u0 = dist[p];
            if u0 < 0.25 {
                continue;
            }
            // Orthogonal horizontal & vertical stroke proximity.
            let dh = dist[p - 1].min(dist[p + 1]);
            let dv = dist[p - wsz].min(dist[p + wsz]);
            // Only pool at concave junctions where BOTH orthogonal directions meet dark ink.
            if dh < 0.45 && dv < 0.45 {
                let sm = poly_smin(dh, dv, pool_k);
                let meniscus = ((u0 - sm) * pool_gain).clamp(0.0, 0.65);
                pooled[p] = meniscus;
            }
        }
    }
    for (i, px) in buf.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        let a = pooled[i];
        if a > 1e-4 {
            for ch in px.iter_mut() {
                *ch = (*ch * (1.0 - a) + 26.0 * a).clamp(0.0, 255.0);
            }
        }
    }
}

/// `G7` Axis 3 — Beer-Lambert chromatic ink (`methyl_violet_ditto`, `ozalid_blue`, `sepia`, `cobalt`).
/// Returns the selected chromatic ink name.
pub fn apply_beer_lambert_chromatic_ink(
    buf: &mut [f32],
    w: u32,
    h: u32,
    rng: &mut ChaCha8Rng,
    strength: f32,
) -> &'static str {
    let s = strength.clamp(0.0, 1.0);
    let (wsz, hsz) = (w as usize, h as usize);
    if s <= 0.05 || wsz == 0 || hsz == 0 || buf.len() < wsz * hsz * 3 {
        return "none";
    }
    // (name, Beer-Lambert RGB absorption coefficients k_rgb, optical depth scale)
    const PALETTE: [(&str, [f32; 3], f32); 4] = [
        ("methyl_violet_ditto", [0.85, 2.15, 0.55], 1.15),
        ("ozalid_blue", [2.10, 1.05, 0.42], 1.10),
        ("sepia", [0.78, 1.32, 2.05], 1.20),
        ("cobalt", [2.25, 1.45, 0.38], 1.15),
    ];
    let (name, k_rgb, tau_scale) = PALETTE[rng.gen_range(0..PALETTE.len())];
    let blend = (0.55 + 0.40 * s).clamp(0.45, 0.95);
    for px in buf.as_chunks_mut::<3>().0 {
        let l = 0.299 * px[0] + 0.587 * px[1] + 0.114 * px[2];
        let d = ((PAPER_LUM - l) / PAPER_LUM).clamp(0.0, 1.0);
        if d <= 0.04 {
            continue;
        }
        let tau = d * tau_scale;
        for c in 0..3 {
            let bl = (PAPER[c] * (-tau * k_rgb[c]).exp()).clamp(0.0, 255.0);
            px[c] = (px[c] * (1.0 - blend) + bl * blend).clamp(0.0, 255.0);
        }
    }
    name
}

/// `G7` Axis 4 — Cross-page verso bleed using synthetic distinct non-self-mirror verso staves
/// (so the model never learns a shortcut by mirroring the recto page).
pub fn apply_cross_page_verso_bleed(
    buf: &mut [f32],
    w: u32,
    h: u32,
    rng: &mut ChaCha8Rng,
    strength: f32,
    px: f32,
) {
    let s = strength.clamp(0.0, 1.0);
    let (wsz, hsz) = (w as usize, h as usize);
    if s <= 0.05 || wsz < 8 || hsz < 8 || buf.len() < wsz * hsz * 3 {
        return;
    }
    // Synthesize a distinct verso page luminance buffer (white paper + independent 5-line staves & blobs).
    let mut verso_snap = vec![PAPER_LUM; wsz * hsz];
    let sp = ((hsz as f32 * rng.gen_range(0.010..0.016)).max(2.0)).round();
    let sys_step = (sp * rng.gen_range(11.0..15.0)).max(sp * 7.0);
    let y_phase = rng.gen_range(0.04..0.14) * hsz as f32;
    let x_margin = (wsz as f32 * rng.gen_range(0.07..0.13)) as usize;
    let x_end = wsz.saturating_sub(x_margin).max(x_margin + 1);

    let mut sys_y = y_phase;
    while (sys_y + sp * 4.0) < (hsz as f32 * 0.94) {
        // 5 horizontal verso staff lines.
        for li in 0..5 {
            let ly = (sys_y + li as f32 * sp).round() as usize;
            if ly < hsz {
                let row = ly * wsz;
                for x in x_margin..x_end {
                    verso_snap[row + x] = 36.0;
                }
            }
        }
        // Synthetic verso notehead/stem clusters (distinct horizontal rhythm from recto).
        let n_notes = rng.gen_range(6..=16usize);
        let r_note = (sp * 0.42).clamp(1.0, 4.5) as i32;
        for _ in 0..n_notes {
            let nx = rng.gen_range(x_margin..x_end) as i32;
            let ny = (sys_y + rng.gen_range(-0.5..4.5) * sp).round() as i32;
            for oy in -r_note..=r_note {
                let yy = ny + oy;
                if yy < 0 || yy >= hsz as i32 {
                    continue;
                }
                for ox in -r_note..=r_note {
                    let xx = nx + ox;
                    if xx >= 0 && xx < wsz as i32 && ox * ox + oy * oy <= r_note * r_note {
                        verso_snap[yy as usize * wsz + xx as usize] = 28.0;
                    }
                }
            }
        }
        sys_y += sys_step;
    }

    let gr = (1.5 * px).round().clamp(1.0, 3.0) as i32;
    let ghost_blur = box_blur_verso(&verso_snap, wsz, hsz, gr, false, 0);
    let ghost_alpha = s * rng.gen_range(0.06..0.14);
    for (i, pix) in buf.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        let l = 0.299 * pix[0] + 0.587 * pix[1] + 0.114 * pix[2];
        let d = ((PAPER_LUM - l) / PAPER_LUM).clamp(0.0, 1.0);
        let g = ((PAPER_LUM - ghost_blur[i]) / PAPER_LUM).clamp(0.0, 1.0);
        let tau_bleed = ghost_alpha * 1.35 * g * (1.0 - d);
        if tau_bleed > 1e-4 {
            pix[0] = (pix[0] * (-tau_bleed * 0.78).exp()).clamp(0.0, 255.0);
            pix[1] = (pix[1] * (-tau_bleed * 1.00).exp()).clamp(0.0, 255.0);
            pix[2] = (pix[2] * (-tau_bleed * 1.32).exp()).clamp(0.0, 255.0);
        }
    }
}

/// `G7` Axis 5 — Inverted polarity (`polarity = -1` for negative microfilm / dark-mode).
pub fn apply_inverted_polarity(buf: &mut [f32], rng: &mut ChaCha8Rng, strength: f32) {
    let s = strength.clamp(0.0, 1.0);
    if s <= 0.01 {
        return;
    }
    let floor = rng.gen_range(10.0..28.0f32);
    let ceil = rng.gen_range(215.0..244.0f32);
    let scale = (ceil - floor) / 255.0;
    for px in buf.as_chunks_mut::<3>().0 {
        for ch in px.iter_mut() {
            *ch = (floor + (255.0 - *ch) * scale).clamp(0.0, 255.0);
        }
    }
}

/// Sample the deterministic Φ prefix decisions/RNG stream up through the
/// `cross_page_verso` trigger decision without reading or mutating `buf`.
/// Shared by [`will_trigger_cross_page_verso`] and [`apply_phi_ink_physics`]
/// so the pre-check and execution can never drift.
struct PhiPrefix {
    rng: ChaCha8Rng,
    clean_anchor: bool,
    run_m_bi: bool,
    m_bi_gains: (f32, f32),
    run_smin: bool,
    smin_params: (f32, f32),
    run_chrom: bool,
    chrom_idx: usize,
    run_cross_page_verso: bool,
}

fn sample_phi_ink_prefix(
    w: u32,
    h: u32,
    file_seed: u64,
    strength: f32,
    cfg: &PhiInkConfig,
    verso_active: bool,
) -> PhiPrefix {
    let mut rng = ChaCha8Rng::seed_from_u64(file_seed ^ TAG_PHI_INK);
    if !cfg.enabled || strength <= 0.05 || w < 8 || h < 8 {
        return PhiPrefix {
            rng,
            clean_anchor: false,
            run_m_bi: false,
            m_bi_gains: (0.0, 0.0),
            run_smin: false,
            smin_params: (0.0, 0.0),
            run_chrom: false,
            chrom_idx: 0,
            run_cross_page_verso: false,
        };
    }
    if cfg.clean_anchor_prob > 0.0 && rng.gen::<f32>() < cfg.clean_anchor_prob.clamp(0.0, 1.0) {
        return PhiPrefix {
            rng,
            clean_anchor: true,
            run_m_bi: false,
            m_bi_gains: (0.0, 0.0),
            run_smin: false,
            smin_params: (0.0, 0.0),
            run_chrom: false,
            chrom_idx: 0,
            run_cross_page_verso: false,
        };
    }

    let s = strength.clamp(0.0, 1.0);
    let m_bi_p = cfg.m_bi_prob.clamp(0.0, CAP_PHI_M_BI);
    let mut run_m_bi = false;
    let mut m_bi_gains = (0.0f32, 0.0f32);
    if m_bi_p > 0.0 && rng.gen::<f32>() < m_bi_p {
        run_m_bi = true;
        if s > 0.05 && w >= 3 && h >= 3 {
            m_bi_gains = (s * rng.gen_range(0.18..0.40), s * rng.gen_range(0.12..0.28));
        }
    }

    let smin_p = cfg.sdf_smin_prob.clamp(0.0, 1.0);
    let mut run_smin = false;
    let mut smin_params = (0.0f32, 0.0f32);
    if smin_p > 0.0 && rng.gen::<f32>() < smin_p {
        run_smin = true;
        if s > 0.05 && w >= 3 && h >= 3 {
            smin_params = (rng.gen_range(0.28..0.55), s * rng.gen_range(0.30..0.60));
        }
    }

    let chrom_p = cfg.chromatic_prob.clamp(0.0, CAP_PHI_CHROMATIC);
    let mut run_chrom = false;
    let mut chrom_idx = 0usize;
    if chrom_p > 0.0 && rng.gen::<f32>() < chrom_p {
        run_chrom = true;
        if s > 0.05 && w > 0 && h > 0 {
            chrom_idx = rng.gen_range(0..4usize);
        }
    }

    let mut run_cross_page_verso = false;
    if verso_active {
        let cp_p = cfg.cross_page_verso_prob.clamp(0.0, 1.0);
        if cp_p > 0.0 && rng.gen::<f32>() < cp_p {
            run_cross_page_verso = true;
        }
    }

    PhiPrefix {
        rng,
        clean_anchor: false,
        run_m_bi,
        m_bi_gains,
        run_smin,
        smin_params,
        run_chrom,
        chrom_idx,
        run_cross_page_verso,
    }
}

/// Predict deterministically whether [`apply_phi_ink_physics`] will trigger
/// `cross_page_synthetic` verso bleed for the given seed and configuration,
/// so [`apply_with`] can skip `self_mirror` verso bleed cleanly.
#[allow(clippy::too_many_arguments)]
pub fn will_trigger_cross_page_verso(
    file_seed: u64,
    strength: f32,
    w: u32,
    h: u32,
    skip_ink_degrade: bool,
    cfg: &PhiInkConfig,
    verso_active: bool,
) -> bool {
    if skip_ink_degrade || !cfg.enabled || strength <= 0.05 || w < 8 || h < 8 || !verso_active {
        return false;
    }
    sample_phi_ink_prefix(w, h, file_seed, strength, cfg, verso_active).run_cross_page_verso
}

fn apply_m_bi_with_gains(buf: &mut [f32], w: u32, h: u32, drop_gain: f32, bloom_gain: f32) {
    let (wsz, hsz) = (w as usize, h as usize);
    if wsz < 3 || hsz < 3 || buf.len() < wsz * hsz * 3 || (drop_gain <= 0.0 && bloom_gain <= 0.0) {
        return;
    }
    let n = wsz * hsz;
    let mut density = vec![0.0f32; n];
    for (d, px) in density.iter_mut().zip(buf.as_chunks::<3>().0) {
        let l = 0.299 * px[0] + 0.587 * px[1] + 0.114 * px[2];
        *d = ((PAPER_LUM - l) / PAPER_LUM).clamp(0.0, 1.0);
    }
    let mut delta = vec![0.0f32; n];
    for y in 1..(hsz - 1) {
        let row = y * wsz;
        for x in 1..(wsz - 1) {
            let p = row + x;
            let d = density[p];
            let sum_n = density[p - wsz - 1]
                + density[p - wsz]
                + density[p - wsz + 1]
                + density[p - 1]
                + density[p + 1]
                + density[p + wsz - 1]
                + density[p + wsz]
                + density[p + wsz + 1];
            let mean_n = sum_n * 0.125;
            if d > 0.35 && mean_n < 0.42 {
                delta[p] += drop_gain * d * (0.45 - mean_n).max(0.0) * 1.8;
            } else if d < 0.25 && mean_n > 0.48 {
                delta[p] -= bloom_gain * (mean_n - 0.35).max(0.0) * 1.4;
            }
        }
    }
    for (i, px) in buf.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        let dv = delta[i];
        if dv > 1e-4 {
            let k = dv.clamp(0.0, 0.55);
            for (ch, &paper_c) in px.iter_mut().zip(PAPER.iter()) {
                *ch = (*ch * (1.0 - k) + paper_c * k).clamp(0.0, 255.0);
            }
        } else if dv < -1e-4 {
            let k = (-dv).clamp(0.0, 0.45);
            for ch in px.iter_mut() {
                *ch = (*ch * (1.0 - k) + 22.0 * k).clamp(0.0, 255.0);
            }
        }
    }
}

fn apply_sdf_smin_with_params(buf: &mut [f32], w: u32, h: u32, pool_k: f32, pool_gain: f32) {
    let (wsz, hsz) = (w as usize, h as usize);
    if wsz < 3 || hsz < 3 || buf.len() < wsz * hsz * 3 || pool_gain <= 0.0 {
        return;
    }
    let n = wsz * hsz;
    let mut dist = vec![1.0f32; n];
    for (u, px) in dist.iter_mut().zip(buf.as_chunks::<3>().0) {
        let l = 0.299 * px[0] + 0.587 * px[1] + 0.114 * px[2];
        *u = (l / PAPER_LUM).clamp(0.0, 1.0);
    }
    let mut pooled = vec![0.0f32; n];
    for y in 1..(hsz - 1) {
        let row = y * wsz;
        for x in 1..(wsz - 1) {
            let p = row + x;
            let u0 = dist[p];
            if u0 < 0.25 {
                continue;
            }
            let dh = dist[p - 1].min(dist[p + 1]);
            let dv = dist[p - wsz].min(dist[p + wsz]);
            if dh < 0.45 && dv < 0.45 {
                let sm = poly_smin(dh, dv, pool_k);
                let meniscus = ((u0 - sm) * pool_gain).clamp(0.0, 0.65);
                pooled[p] = meniscus;
            }
        }
    }
    for (i, px) in buf.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        let a = pooled[i];
        if a > 1e-4 {
            for ch in px.iter_mut() {
                *ch = (*ch * (1.0 - a) + 26.0 * a).clamp(0.0, 255.0);
            }
        }
    }
}

fn apply_beer_lambert_by_idx(
    buf: &mut [f32],
    w: u32,
    h: u32,
    idx: usize,
    strength: f32,
) -> &'static str {
    let s = strength.clamp(0.0, 1.0);
    let (wsz, hsz) = (w as usize, h as usize);
    if s <= 0.05 || wsz == 0 || hsz == 0 || buf.len() < wsz * hsz * 3 {
        return "none";
    }
    const PALETTE: [(&str, [f32; 3], f32); 4] = [
        ("methyl_violet_ditto", [0.85, 2.15, 0.55], 1.15),
        ("ozalid_blue", [2.10, 1.05, 0.42], 1.10),
        ("sepia", [0.78, 1.32, 2.05], 1.20),
        ("cobalt", [2.25, 1.45, 0.38], 1.15),
    ];
    let (name, k_rgb, tau_scale) = PALETTE[idx % PALETTE.len()];
    let blend = (0.55 + 0.40 * s).clamp(0.45, 0.95);
    for px in buf.as_chunks_mut::<3>().0 {
        let l = 0.299 * px[0] + 0.587 * px[1] + 0.114 * px[2];
        let d = ((PAPER_LUM - l) / PAPER_LUM).clamp(0.0, 1.0);
        if d <= 0.04 {
            continue;
        }
        let tau = d * tau_scale;
        for c in 0..3 {
            let bl = (PAPER[c] * (-tau * k_rgb[c]).exp()).clamp(0.0, 255.0);
            px[c] = (px[c] * (1.0 - blend) + bl * blend).clamp(0.0, 255.0);
        }
    }
    name
}

/// Orchestrate `VARIANCE.md v6.4` `G7` 6-axis ink physics `Φ` using an isolated deterministic RNG.
///
/// **CRITICAL `[P0]` GUARD:** Strictly bypassed when `skip_ink_degrade == true`
/// (`CameraOnly` / real HW = `0` double-transfer).
#[allow(clippy::too_many_arguments)]
pub fn apply_phi_ink_physics(
    buf: &mut [f32],
    w: u32,
    h: u32,
    file_seed: u64,
    strength: f32,
    px: f32,
    skip_ink_degrade: bool,
    cfg: &PhiInkConfig,
    verso_active: bool,
) -> PhiInkOutcome {
    let (out, _) = apply_phi_ink_physics_inner(
        buf,
        w,
        h,
        file_seed,
        strength,
        px,
        skip_ink_degrade,
        cfg,
        verso_active,
        false,
    );
    out
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_phi_ink_physics_deferred(
    buf: &mut [f32],
    w: u32,
    h: u32,
    file_seed: u64,
    strength: f32,
    px: f32,
    skip_ink_degrade: bool,
    cfg: &PhiInkConfig,
    verso_active: bool,
) -> (PhiInkOutcome, Option<(f32, f32)>) {
    apply_phi_ink_physics_inner(
        buf,
        w,
        h,
        file_seed,
        strength,
        px,
        skip_ink_degrade,
        cfg,
        verso_active,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn apply_phi_ink_physics_inner(
    buf: &mut [f32],
    w: u32,
    h: u32,
    file_seed: u64,
    strength: f32,
    px: f32,
    skip_ink_degrade: bool,
    cfg: &PhiInkConfig,
    verso_active: bool,
    defer_invert: bool,
) -> (PhiInkOutcome, Option<(f32, f32)>) {
    let default_verso = if verso_active && !skip_ink_degrade {
        "self_mirror"
    } else {
        "none"
    };
    if skip_ink_degrade || !cfg.enabled || strength <= 0.05 || w < 8 || h < 8 {
        return (PhiInkOutcome::neutral(default_verso), None);
    }

    let mut prefix = sample_phi_ink_prefix(w, h, file_seed, strength, cfg, verso_active);
    let mut out = PhiInkOutcome::neutral(default_verso);

    // Clean-ink anchor preserves an untouched ink reference inside the Φ mix.
    if prefix.clean_anchor {
        out.phi_clean_anchor = true;
        return (out, None);
    }

    // 1. M_bi bimodal ink transfer (clamped <= 18%).
    if prefix.run_m_bi {
        if strength.clamp(0.0, 1.0) > 0.05 && buf.len() >= (w as usize) * (h as usize) * 3 {
            apply_m_bi_with_gains(buf, w, h, prefix.m_bi_gains.0, prefix.m_bi_gains.1);
        }
        out.m_bi = true;
    }

    // 2. SDF smin capillary pooling at stroke junctions.
    if prefix.run_smin {
        if strength.clamp(0.0, 1.0) > 0.05 && buf.len() >= (w as usize) * (h as usize) * 3 {
            apply_sdf_smin_with_params(buf, w, h, prefix.smin_params.0, prefix.smin_params.1);
        }
        out.sdf_smin = true;
    }

    // 3. Beer-Lambert chromatic ink (clamped <= 25%).
    if prefix.run_chrom {
        out.chromatic_ink =
            apply_beer_lambert_by_idx(buf, w, h, prefix.chrom_idx, strength).to_string();
    }

    // 4. Cross-page verso bleed (>= 40% of verso hits use distinct synthetic non-self-mirror staves).
    if prefix.run_cross_page_verso {
        apply_cross_page_verso_bleed(buf, w, h, &mut prefix.rng, strength, px);
        out.verso_mode = "cross_page_synthetic".to_string();
    }

    // 5. Inverted polarity (negative microfilm / dark-mode, clamped <= 3.5%).
    let inv_p = cfg.invert_polarity_prob.clamp(0.0, CAP_PHI_INVERT_POLARITY);
    let mut deferred_invert = None;
    if inv_p > 0.0 && prefix.rng.gen::<f32>() < inv_p {
        if defer_invert {
            let floor = prefix.rng.gen_range(10.0..28.0f32);
            let ceil = prefix.rng.gen_range(215.0..244.0f32);
            deferred_invert = Some((floor, ceil));
        } else {
            apply_inverted_polarity(buf, &mut prefix.rng, strength);
        }
        out.polarity = -1;
    }

    (out, deferred_invert)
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
        let _p = apply_with(
            &mut out,
            w as u32,
            h as u32,
            &mut ChaCha8Rng::seed_from_u64(19),
            0.9,
            false,
            1.0,
            false,
        );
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

        // When skip_self_mirror_verso is true, ghost_alpha is 0.0 and mirrored right half has no ghost.
        let mut paper_buf = vec![0.0f32; w * h * 3];
        for p in paper_buf.as_chunks_mut::<3>().0 {
            *p = PAPER;
        }
        for y in 16..32 {
            for x in 6..18 {
                let j = (y * w + x) * 3;
                paper_buf[j..j + 3].copy_from_slice(&[15.0, 15.0, 15.0]);
            }
        }
        let mut skipped = paper_buf.clone();
        let p_skip = apply_with(
            &mut skipped,
            w as u32,
            h as u32,
            &mut ChaCha8Rng::seed_from_u64(19),
            0.9,
            false,
            1.0,
            true,
        );
        assert_eq!(p_skip.ghost_alpha, 0.0);
        for y in 12..36 {
            for x in 46..58 {
                let j = (y * w + x) * 3;
                assert_eq!(
                    &skipped[j..j + 3],
                    &PAPER,
                    "skip_self_mirror_verso leaked verso ghost at ({x},{y})"
                );
            }
        }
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

    #[test]
    fn phi_ink_physics_skip_ink_degrade_p0_guard_is_strict_noop() {
        let (w, h) = (64u32, 64u32);
        let orig = synth(w as usize, h as usize);
        let mut buf = orig.clone();
        let cfg = PhiInkConfig {
            enabled: true,
            m_bi_prob: 1.0,
            sdf_smin_prob: 1.0,
            chromatic_prob: 1.0,
            invert_polarity_prob: 1.0,
            cross_page_verso_prob: 1.0,
            clean_anchor_prob: 0.0,
        };
        for seed in 0..16u64 {
            let out = apply_phi_ink_physics(&mut buf, w, h, seed, 1.0, 1.0, true, &cfg, true);
            assert_eq!(
                buf, orig,
                "P0 guard violated: skip_ink_degrade modified pixels"
            );
            assert_eq!(out.polarity, 1);
            assert!(!out.m_bi);
            assert!(!out.sdf_smin);
            assert_eq!(out.chromatic_ink, "none");
            assert_eq!(out.verso_mode, "none");
            assert!(!out.phi_clean_anchor);
        }
    }

    #[test]
    fn phi_ink_physics_individual_axes_and_determinism() {
        let (w, h) = (64u32, 64u32);
        let base = synth(w as usize, h as usize);

        // 1. M_bi bimodal transfer: thin horizontal line drops (brightens), thick block edges bloom (darken).
        let mut a = base.clone();
        let mut b = base.clone();
        apply_m_bi_bimodal_transfer(&mut a, w, h, &mut ChaCha8Rng::seed_from_u64(11), 0.9);
        apply_m_bi_bimodal_transfer(&mut b, w, h, &mut ChaCha8Rng::seed_from_u64(11), 0.9);
        assert_eq!(a, b);
        assert_ne!(a, base);
        // Thin 1-px line at y=8, x=35 (far from thick block) must brighten slightly.
        assert!(a[(8 * w as usize + 35) * 3] > base[(8 * w as usize + 35) * 3]);

        // 2. SDF smin capillary pooling at concave intersection of horizontal + vertical stroke.
        let mut cross = vec![244.0f32; (w * h * 3) as usize];
        for x in 10..50usize {
            let j = (32 * w as usize + x) * 3;
            cross[j..j + 3].copy_from_slice(&[18.0, 18.0, 18.0]);
        }
        for y in 10..50usize {
            let j = (y * w as usize + 32) * 3;
            cross[j..j + 3].copy_from_slice(&[18.0, 18.0, 18.0]);
        }
        let cross_orig = cross.clone();
        apply_sdf_smin_capillary_pooling(&mut cross, w, h, &mut ChaCha8Rng::seed_from_u64(19), 0.9);
        // Concave corner pixel (33, 33) adjacent to both strokes must darken.
        assert!(
            cross[(33 * w as usize + 33) * 3] < cross_orig[(33 * w as usize + 33) * 3] - 10.0,
            "expected capillary pooling at concave junction (33,33)"
        );
        // Far paper corner untouched.
        assert_eq!(&cross[0..3], &[244.0, 244.0, 244.0]);

        // 3. Beer-Lambert chromatic ink covers distinct chromatic stocks and leaves paper untouched.
        let mut seen_inks = std::collections::HashSet::new();
        for seed in 0..32u64 {
            let mut cbuf = base.clone();
            let ink_name = apply_beer_lambert_chromatic_ink(
                &mut cbuf,
                w,
                h,
                &mut ChaCha8Rng::seed_from_u64(seed),
                0.85,
            );
            seen_inks.insert(ink_name);
            // Paper pixel (2, 2) untouched.
            assert_eq!(
                &cbuf[(2 * w as usize + 2) * 3..(2 * w as usize + 2) * 3 + 3],
                &[244.0, 244.0, 244.0]
            );
        }
        assert!(
            seen_inks.len() >= 3,
            "expected multiple chromatic inks, got {seen_inks:?}"
        );

        // 4. Cross-page synthetic verso bleed modifies paper with distinct warm-sepia staves.
        let mut blank = vec![244.0f32; (w * h * 3) as usize];
        apply_cross_page_verso_bleed(
            &mut blank,
            w,
            h,
            &mut ChaCha8Rng::seed_from_u64(7),
            0.9,
            1.0,
        );
        assert!(
            blank
                .as_chunks::<3>()
                .0
                .iter()
                .any(|p| p[2] < 238.0 && p[0] > p[2]),
            "expected synthetic cross-page verso staves with warm-sepia tint on blank paper"
        );

        // 5. Inverted polarity flips paper dark and ink light.
        let mut inv = base.clone();
        apply_inverted_polarity(&mut inv, &mut ChaCha8Rng::seed_from_u64(5), 0.8);
        assert!(
            inv[(2 * w as usize + 2) * 3] < 60.0,
            "paper must invert to dark"
        );
        assert!(
            inv[(8 * w as usize + 35) * 3] > 180.0,
            "ink must invert to light"
        );
    }

    #[test]
    fn phi_ink_physics_respects_hard_caps_and_clean_anchor() {
        let (w, h) = (32u32, 32u32);
        let base = synth(w as usize, h as usize);
        // Request 1.0 for every axis -> orchestrator must clamp m_bi <= 0.18, chromatic <= 0.25, invert <= 0.035.
        let cfg = PhiInkConfig {
            enabled: true,
            m_bi_prob: 1.0,
            sdf_smin_prob: 0.25,
            chromatic_prob: 1.0,
            invert_polarity_prob: 1.0,
            cross_page_verso_prob: 0.50,
            clean_anchor_prob: 0.15,
        };
        let n = 600u64;
        let (mut m_bi_n, mut chrom_n, mut inv_n, mut cp_verso_n, mut anchor_n) = (0, 0, 0, 0, 0);
        for seed in 0..n {
            let mut buf = base.clone();
            let out = apply_phi_ink_physics(&mut buf, w, h, seed, 0.8, 1.0, false, &cfg, true);
            if out.phi_clean_anchor {
                anchor_n += 1;
                assert_eq!(buf, base, "clean anchor must not mutate pixels");
                assert!(
                    !out.m_bi && !out.sdf_smin && out.chromatic_ink == "none" && out.polarity == 1
                );
            }
            if out.m_bi {
                m_bi_n += 1;
            }
            if out.chromatic_ink != "none" {
                chrom_n += 1;
            }
            if out.polarity == -1 {
                inv_n += 1;
            }
            if out.verso_mode == "cross_page_synthetic" {
                cp_verso_n += 1;
            }
        }
        let m_bi_rate = m_bi_n as f32 / n as f32;
        let chrom_rate = chrom_n as f32 / n as f32;
        let inv_rate = inv_n as f32 / n as f32;
        let cp_rate = cp_verso_n as f32 / (n - anchor_n).max(1) as f32;
        assert!(
            m_bi_rate <= 0.22,
            "m_bi rate {m_bi_rate:.3} exceeded ~18% cap"
        );
        assert!(
            chrom_rate <= 0.28,
            "chromatic rate {chrom_rate:.3} exceeded ~25% cap"
        );
        assert!(
            inv_rate <= 0.055,
            "invert polarity rate {inv_rate:.3} exceeded ~3.5% cap"
        );
        assert!(
            cp_rate >= 0.40,
            "cross-page verso rate {cp_rate:.3} below 40% floor"
        );
        assert!(anchor_n > 30, "expected clean anchor hits, got {anchor_n}");
    }

    #[test]
    fn phi_ink_strength_le_005_is_aligned_noop_across_prefix_precheck_and_apply() {
        let (w, h) = (32u32, 32u32);
        let orig = synth(w as usize, h as usize);
        let cfg = PhiInkConfig {
            enabled: true,
            m_bi_prob: 1.0,
            sdf_smin_prob: 1.0,
            chromatic_prob: 1.0,
            invert_polarity_prob: 1.0,
            cross_page_verso_prob: 1.0,
            clean_anchor_prob: 0.0,
        };
        for seed in 0..32u64 {
            assert!(!will_trigger_cross_page_verso(
                seed, 0.03, w, h, false, &cfg, true
            ));
            let pfx = sample_phi_ink_prefix(w, h, seed, 0.03, &cfg, true);
            assert!(!pfx.clean_anchor);
            assert!(!pfx.run_m_bi);
            assert!(!pfx.run_smin);
            assert!(!pfx.run_chrom);
            assert!(!pfx.run_cross_page_verso);

            let mut buf = orig.clone();
            let out = apply_phi_ink_physics(&mut buf, w, h, seed, 0.03, 1.0, false, &cfg, true);
            assert_eq!(buf, orig);
            assert_eq!(out.polarity, 1);
            assert!(!out.m_bi);
            assert!(!out.sdf_smin);
            assert_eq!(out.chromatic_ink, "none");
            assert_eq!(out.verso_mode, "self_mirror");
        }
    }

    #[test]
    fn phi_ink_variance_v5_polarity_cap_under_union_budget() {
        let cfg = PhiInkConfig::variance_v5();
        assert!((cfg.invert_polarity_prob - 0.018).abs() < 1e-6);
        let (w, h) = (32u32, 32u32);
        let base = synth(w as usize, h as usize);
        let n = 1000u64;
        let mut inv_n = 0u64;
        for seed in 0..n {
            let mut buf = base.clone();
            let out = apply_phi_ink_physics(&mut buf, w, h, seed, 0.8, 1.0, false, &cfg, true);
            if out.polarity == -1 {
                inv_n += 1;
            }
        }
        let inv_rate = inv_n as f32 / n as f32;
        assert!(
            inv_rate <= 0.028,
            "variance_v5 offline invert_polarity rate {inv_rate:.4} too high for <=4.0% union cap"
        );
    }
}
