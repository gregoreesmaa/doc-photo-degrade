//! `VARIANCE.md` v3 §4.1 & §4.3 real-world capture artifacts and WhatsApp JPEG tail control.
//!
//! All 7 capture artifacts and the WhatsApp/messaging JPEG tail are **default-off**
//! (`prob = 0.0`) so existing pipelines and tests remain 100% bit-identical unless
//! explicitly enabled. When enabled, every artifact uses its own isolated deterministic
//! `ChaCha8Rng` seeded from `file_seed ^ DOMAIN_TAG`, so enabling one artifact never
//! perturbs the RNG stream of any other stage.

use crate::geometry::{is_strictly_convex_cw, QuadSdf2D};
use crate::reproject::ReprojectContext;
use crate::{DegradeParams, RealismConfig};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

// Isolated deterministic domain tags (never touch the main pipeline RNG stream).
const TAG_OBLIQUE_KEYSTONE: u64 = 0x5633_4B45_5953_5401;
const TAG_LOW_PAGE_FILL: u64 = 0x5633_4C4F_5746_4902;
const TAG_BINDING_SLIVER: u64 = 0x5633_4249_4E44_5303;
const TAG_PWM_BANDING: u64 = 0x5633_5057_4D42_4E04;
const TAG_MOBILE_SCANNER: u64 = 0x5633_5343_414E_4E05;
const TAG_ARCHIVAL_PDF: u64 = 0x5633_4A42_4947_3206;
const TAG_VIEWER_UI: u64 = 0x5633_5549_4348_5207;
const TAG_WHATSAPP_JPEG: u64 = 0x5633_5741_4A50_4708;
const TAG_OBLIQUE_KEYSTONE_ONLY: u64 = 0x5633_4B45_594F_4E09;
const TAG_SCREEN_MOIRE_ONLY: u64 = 0x5633_4D4F_4952_450A;
const TAG_DIAGONAL_WATERMARK: u64 = 0x5636_5741_5445_520B;

/// `VARIANCE.md` v3 §4.3 hard upper-bound probability caps.
pub const CAP_OBLIQUE_KEYSTONE_MOIRE: f32 = 0.05;
pub const CAP_MOBILE_SCANNER: f32 = 0.08;
pub const CAP_ARCHIVAL_PDF_JBIG2: f32 = 0.08;
pub const CAP_PWM_BANDING: f32 = 0.04;
pub const CAP_LOW_PAGE_FILL: f32 = 0.08;
pub const CAP_VIEWER_UI_CHROME: f32 = 0.05;
pub const CAP_BINDING_SLIVER_STAMP: f32 = 0.12;
pub const CAP_WHATSAPP_JPEG_TAIL: f32 = 0.05;

/// `VARIANCE.md` v3 §4.3 recommended target midpoint probabilities.
pub const TARGET_OBLIQUE_KEYSTONE_MOIRE: f32 = 0.04;
pub const TARGET_MOBILE_SCANNER: f32 = 0.065;
pub const TARGET_ARCHIVAL_PDF_JBIG2: f32 = 0.065;
pub const TARGET_PWM_BANDING: f32 = 0.03;
pub const TARGET_LOW_PAGE_FILL: f32 = 0.065;
pub const TARGET_VIEWER_UI_CHROME: f32 = 0.03;
pub const TARGET_BINDING_SLIVER_STAMP: f32 = 0.10;
pub const TARGET_WHATSAPP_JPEG_TAIL: f32 = 0.04;

/// Sampled Stage 3 geometric overrides for oblique keystone (`>12°`) and low page-fill (`55–80%`).
#[derive(Debug, Clone)]
pub(crate) struct GeometricV3Outcome {
    pub oblique_keystone_deg: f32,
    pub oblique_keystone_axis: String,
    pub screen_moire_strength: f32,
    pub screen_moire_freq: f32,
    pub low_page_fill_frac: f32,
    pub low_page_fill_bg: String,
    pub modified_dst: bool,
}

impl Default for GeometricV3Outcome {
    fn default() -> Self {
        Self {
            oblique_keystone_deg: 0.0,
            oblique_keystone_axis: "none".to_string(),
            screen_moire_strength: 0.0,
            screen_moire_freq: 0.0,
            low_page_fill_frac: 0.0,
            low_page_fill_bg: "none".to_string(),
            modified_dst: false,
        }
    }
}

/// Signed area of a 4-vertex CW quad (y-down image coords).
#[inline]
fn quad_area_cw(q: [(f64, f64); 4]) -> f64 {
    let mut sum = 0.0;
    for i in 0..4 {
        let a = q[i];
        let b = q[(i + 1) % 4];
        sum += a.0 * b.1 - b.0 * a.1;
    }
    0.5 * sum.abs()
}

/// Apply Stage 3 content-safe oblique stand keystone (`>12°`) and/or uncropped
/// low page-fill framing (`55–80%` area fill) directly to the perspective destination
/// quad `dst`, keeping all 4 corners strictly inside `[0, wf] × [0, hf]` and convex CW.
///
/// Because `dst` is reflected directly in `DegradeParams::corner_offsets`, exact
/// `<0.2 px` reprojection and 2-Quad SDF desk rendering work automatically.
pub(crate) fn apply_stage3_geometry_v3(
    dst: &mut [(f64, f64); 4],
    w: u32,
    h: u32,
    file_seed: u64,
    strength: f32,
    realism: &RealismConfig,
) -> GeometricV3Outcome {
    let mut out = GeometricV3Outcome::default();
    if w < 16 || h < 16 || strength <= 0.01 {
        return out;
    }
    let wf = w as f64;
    let hf = h as f64;

    type ObliqueQuad = ([(f64, f64); 4], f32, &'static str);

    // Helper to synthesize a content-safe 12.5–26.0 deg oblique stand keystone quad.
    let sample_oblique_quad = |rng: &mut ChaCha8Rng| -> Option<ObliqueQuad> {
        let axes = ["top", "bottom", "left", "right"];
        let axis = axes[rng.gen_range(0..4)];
        let tilt_deg = rng.gen_range(12.5..26.0f32);
        let sin_t = tilt_deg.to_radians().sin() as f64;
        // Foreshorten the far edge inward symmetrically + mild asymmetry,
        // keeping all 4 corners strictly inside [0, wf] x [0, hf].
        let pinch = (sin_t * rng.gen_range(0.30..0.46f64)).clamp(0.08, 0.26);
        let pull = (sin_t * rng.gen_range(0.08..0.18f64)).clamp(0.03, 0.12);
        let asym = rng.gen_range(-0.025..0.025f64);
        let pad_x = wf * 0.015;
        let pad_y = hf * 0.015;

        let cand = match axis {
            "top" => [
                (wf * (pinch + asym).clamp(0.05, 0.30), hf * pull),
                (wf * (1.0 - (pinch - asym).clamp(0.05, 0.30)), hf * pull),
                (wf - pad_x, hf - pad_y),
                (pad_x, hf - pad_y),
            ],
            "bottom" => [
                (pad_x, pad_y),
                (wf - pad_x, pad_y),
                (
                    wf * (1.0 - (pinch - asym).clamp(0.05, 0.30)),
                    hf * (1.0 - pull),
                ),
                (wf * (pinch + asym).clamp(0.05, 0.30), hf * (1.0 - pull)),
            ],
            "left" => [
                (wf * pull, hf * (pinch + asym).clamp(0.05, 0.30)),
                (wf - pad_x, pad_y),
                (wf - pad_x, hf - pad_y),
                (wf * pull, hf * (1.0 - (pinch - asym).clamp(0.05, 0.30))),
            ],
            _ => [
                (pad_x, pad_y),
                (wf * (1.0 - pull), hf * (pinch + asym).clamp(0.05, 0.30)),
                (
                    wf * (1.0 - pull),
                    hf * (1.0 - (pinch - asym).clamp(0.05, 0.30)),
                ),
                (pad_x, hf - pad_y),
            ],
        };
        is_strictly_convex_cw(cand, 1.0).then_some((cand, tilt_deg, axis))
    };

    // 1a. Legacy coupled oblique stand keystone (>12°) + screen moiré roll.
    if !realism.flat_geometry && realism.oblique_keystone_moire_prob > 0.0 {
        let mut rng = ChaCha8Rng::seed_from_u64(file_seed ^ TAG_OBLIQUE_KEYSTONE);
        if rng.gen::<f32>() < realism.oblique_keystone_moire_prob {
            if let Some((cand, tilt_deg, axis)) = sample_oblique_quad(&mut rng) {
                *dst = cand;
                out.oblique_keystone_deg = tilt_deg;
                out.oblique_keystone_axis = axis.to_string();
                out.screen_moire_strength = rng.gen_range(0.04..0.13) * strength.clamp(0.35, 1.0);
                out.screen_moire_freq = rng.gen_range(0.18..0.48);
                out.modified_dst = true;
            }
        }
    }

    // 1b. Decoupled oblique stand keystone (12.5°–26.0°, no screen moiré).
    if !out.modified_dst && !realism.flat_geometry && realism.oblique_keystone_prob > 0.0 {
        let mut rng = ChaCha8Rng::seed_from_u64(file_seed ^ TAG_OBLIQUE_KEYSTONE_ONLY);
        if rng.gen::<f32>() < realism.oblique_keystone_prob {
            if let Some((cand, tilt_deg, axis)) = sample_oblique_quad(&mut rng) {
                *dst = cand;
                out.oblique_keystone_deg = tilt_deg;
                out.oblique_keystone_axis = axis.to_string();
                out.modified_dst = true;
            }
        }
    }

    // 1c. Decoupled screen moiré interference (independent of oblique keystone).
    if out.screen_moire_strength == 0.0 && realism.screen_moire_prob > 0.0 {
        let mut rng = ChaCha8Rng::seed_from_u64(file_seed ^ TAG_SCREEN_MOIRE_ONLY);
        if rng.gen::<f32>() < realism.screen_moire_prob {
            out.screen_moire_strength = rng.gen_range(0.04..0.13) * strength.clamp(0.35, 1.0);
            out.screen_moire_freq = rng.gen_range(0.18..0.48);
        }
    }

    // 2. Uncropped low page-fill framing (55–80% area fill with background scene).
    if realism.low_page_fill_prob > 0.0 {
        let mut rng = ChaCha8Rng::seed_from_u64(file_seed ^ TAG_LOW_PAGE_FILL);
        if rng.gen::<f32>() < realism.low_page_fill_prob {
            let target_fill = rng.gen_range(0.55..0.80f64);
            let cur_area = quad_area_cw(*dst).max(1.0);
            let frame_area = (wf * hf).max(1.0);
            let cur_fill = (cur_area / frame_area).clamp(0.1, 1.5);
            let scale = (target_fill / cur_fill).sqrt().clamp(0.65, 0.94);

            // Compute current centroid and shift slightly off-center (within safe margin).
            let cx_old = 0.25 * (dst[0].0 + dst[1].0 + dst[2].0 + dst[3].0);
            let cy_old = 0.25 * (dst[0].1 + dst[1].1 + dst[2].1 + dst[3].1);
            let bgs = ["desk_wood", "music_stand", "piano_keybed", "peeking_sheet"];
            let bg = bgs[rng.gen_range(0..4)];

            // For piano_keybed, bias page slightly upward so keys show cleanly at bottom.
            let target_cx = wf * rng.gen_range(0.46..0.54);
            let target_cy = if bg == "piano_keybed" {
                hf * rng.gen_range(0.41..0.47)
            } else {
                hf * rng.gen_range(0.45..0.55)
            };

            let mut cand = [(0.0, 0.0); 4];
            let margin_x = wf * 0.015;
            let margin_y = hf * 0.015;
            for i in 0..4 {
                let x = (target_cx + (dst[i].0 - cx_old) * scale).clamp(margin_x, wf - margin_x);
                let y = (target_cy + (dst[i].1 - cy_old) * scale).clamp(margin_y, hf - margin_y);
                cand[i] = (x, y);
            }
            if is_strictly_convex_cw(cand, 1.0) {
                let actual_fill = (quad_area_cw(cand) / frame_area) as f32;
                *dst = cand;
                out.low_page_fill_frac = actual_fill;
                out.low_page_fill_bg = bg.to_string();
                out.modified_dst = true;
            }
        }
    }

    out
}

/// Project `params.frame_content_bbox` into output-image pixel coordinates `[x0, y0, x1, y1]`.
/// Returns `None` if `frame_content_bbox` is empty (`[0, 0, 0, 0]`).
fn output_content_bbox(params: &DegradeParams, ctx: &ReprojectContext<'_>) -> Option<[u32; 4]> {
    let [x0, y0, x1, y1] = params.frame_content_bbox;
    if x1 <= x0 || y1 <= y0 || params.width == 0 || params.height == 0 {
        return None;
    }
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let corners = [
        (x0 as f64, y0 as f64),
        (x1 as f64, y0 as f64),
        (x1 as f64, y1 as f64),
        (x0 as f64, y1 as f64),
    ];
    for (px, py) in corners {
        let (ox, oy) = ctx.persp_to_output(px, py);
        min_x = min_x.min(ox);
        min_y = min_y.min(oy);
        max_x = max_x.max(ox);
        max_y = max_y.max(oy);
    }
    let w_max = params.width.saturating_sub(1);
    let h_max = params.height.saturating_sub(1);
    let ox0 = (min_x.floor().max(0.0) as u32).min(w_max);
    let oy0 = (min_y.floor().max(0.0) as u32).min(h_max);
    let ox1 = (max_x.ceil().max(0.0) as u32).min(w_max);
    let oy1 = (max_y.ceil().max(0.0) as u32).min(h_max);
    if ox1 > ox0 && oy1 > oy0 {
        Some([ox0, oy0, ox1, oy1])
    } else {
        None
    }
}

/// Render low page-fill scene backgrounds (`music_stand`, `piano_keybed`, `peeking_sheet`)
/// strictly outside the visible page quad (`dist_out > 0.0`, zero overlap with notation).
/// (`desk_wood` is handled by the existing procedural desk surface in `realism.rs`.)
pub(crate) fn apply_low_page_fill_background(
    buf: &mut [f32],
    params: &DegradeParams,
    file_seed: u64,
) {
    let bg = params.low_page_fill_bg.as_str();
    if bg == "none" || bg == "desk_wood" || params.low_page_fill_frac <= 0.0 {
        return;
    }
    let w = params.width;
    let h = params.height;
    if w < 16 || h < 16 {
        return;
    }
    let ctx = ReprojectContext::new(params);
    let (q_out, r_out) = ctx.visible_page_quads_out();
    let sdf_q = QuadSdf2D::from_cw_quad(q_out);
    let sdf_r = QuadSdf2D::from_cw_quad(r_out);
    let mut rng = ChaCha8Rng::seed_from_u64(file_seed ^ TAG_LOW_PAGE_FILL ^ 0xBEEF);
    let peeking_left = rng.gen_bool(0.5);
    let key_y_start = (h as f32 * 0.80) as u32;
    let white_key_w = (w as f32 / 14.0).max(8.0);

    for y in 0..h {
        let fy = y as f64;
        for x in 0..w {
            let fx = x as f64;
            let (dq, _) = sdf_q.outside_dist_and_normal(fx, fy);
            let (dr, _) = sdf_r.outside_dist_and_normal(fx, fy);
            let dist_out = dq.max(dr);
            if dist_out <= 1.5 {
                continue;
            }
            let idx = ((y * w + x) * 3) as usize;
            let alpha = ((dist_out - 1.5) / 2.0).clamp(0.0, 1.0) as f32;
            let col = match bg {
                "music_stand" => {
                    // Matte-black perforated metal music stand backplate.
                    let slot_x = ((x as f32 / (w as f32 * 0.075).max(8.0)).fract() - 0.5).abs();
                    let slot_y = ((y as f32 / (h as f32 * 0.14).max(12.0)).fract() - 0.5).abs();
                    let hole = slot_x < 0.14 && slot_y < 0.30;
                    let base = if hole { 14.0 } else { 32.0 };
                    let grain = (((x.wrapping_mul(37) ^ y.wrapping_mul(17)) & 7) as f32) * 0.9;
                    [base + grain, base + grain + 1.0, base + grain + 3.0]
                }
                "piano_keybed" => {
                    if y >= key_y_start {
                        // Alternating ivory white keys + recessed ebony black keys (2+3 octave pattern).
                        let kf = x as f32 / white_key_w;
                        let kidx = kf.floor() as i32;
                        let frac = kf.fract();
                        let note_in_oct = kidx.rem_euclid(7);
                        let has_black_right = matches!(note_in_oct, 0 | 1 | 3 | 4 | 5);
                        let has_black_left = matches!(note_in_oct, 1 | 2 | 4 | 5 | 6);
                        let rel_y = (y - key_y_start) as f32 / (h - key_y_start).max(1) as f32;
                        let in_black = rel_y < 0.60
                            && ((has_black_right && frac > 0.68)
                                || (has_black_left && frac < 0.32));
                        if in_black {
                            let spec = if rel_y > 0.50 { 16.0 } else { 0.0 };
                            [18.0 + spec, 18.0 + spec, 22.0 + spec]
                        } else if frac < 0.04 || frac > 0.96 {
                            [95.0, 92.0, 88.0] // key gap shadow
                        } else {
                            let grad = 1.0 - 0.08 * rel_y;
                            [238.0 * grad, 234.0 * grad, 224.0 * grad]
                        }
                    } else {
                        // Glossy black piano fallboard / music rack behind page.
                        [24.0, 22.0, 26.0]
                    }
                }
                "peeking_sheet" => {
                    // Underlying cream sheet peeking out on one side/bottom with faint staff lines.
                    let in_peek = if peeking_left {
                        x < (w as f32 * 0.24) as u32 && y > (h as f32 * 0.06) as u32
                    } else {
                        x > (w as f32 * 0.76) as u32 && y > (h as f32 * 0.06) as u32
                    };
                    if in_peek {
                        let sh = (0.78 + 0.18 * (dist_out / 18.0).clamp(0.0, 1.0)) as f32;
                        let staff_period = (h as f32 * 0.012).max(4.0);
                        let in_line = ((y as f32) % staff_period) < 1.1
                            && ((y as f32 / (staff_period * 10.0)).fract() < 0.5);
                        let ink = if in_line { 0.78 } else { 1.0 };
                        [236.0 * sh * ink, 231.0 * sh * ink, 218.0 * sh * ink]
                    } else {
                        continue;
                    }
                }
                _ => continue,
            };
            for c in 0..3 {
                buf[idx + c] = (buf[idx + c] * (1.0 - alpha) + col[c] * alpha).clamp(0.0, 255.0);
            }
        }
    }
}

/// Apply screen moiré interference (RGB subpixel beat fringes) when oblique keystone/screen capture fired.
pub(crate) fn apply_screen_moire(
    buf: &mut [f32],
    w: u32,
    h: u32,
    file_seed: u64,
    strength: f32,
    freq: f32,
) {
    if strength <= 1e-4 || freq <= 1e-4 || w < 8 || h < 8 {
        return;
    }
    let mut rng = ChaCha8Rng::seed_from_u64(file_seed ^ TAG_OBLIQUE_KEYSTONE ^ 0x4D4F);
    let ang1 = rng.gen_range(0.0..std::f32::consts::TAU);
    let ang2 = ang1 + rng.gen_range(0.18..0.55);
    let (c1, s1) = (ang1.cos(), ang1.sin());
    let (c2, s2) = (ang2.cos(), ang2.sin());
    let ph1 = rng.gen_range(0.0..std::f32::consts::TAU);
    let ph2 = rng.gen_range(0.0..std::f32::consts::TAU);
    let env_cx = rng.gen_range(0.25..0.75) * w as f32;
    let env_cy = rng.gen_range(0.25..0.75) * h as f32;
    let inv_r2 = 1.0 / ((w.max(h) as f32 * 0.65).powi(2)).max(1.0);
    let amp = strength.clamp(0.0, 0.16) * 255.0;
    const CH_PHASE: [f32; 3] = [0.0, 0.42, 0.85];

    for y in 0..h {
        let fy = y as f32;
        let dy = fy - env_cy;
        for x in 0..w {
            let fx = x as f32;
            let dx = fx - env_cx;
            let env = 0.55 + 0.45 * (-(dx * dx + dy * dy) * inv_r2).exp();
            let u1 = (fx * c1 + fy * s1) * freq + ph1;
            let u2 = (fx * c2 + fy * s2) * (freq * 1.07) + ph2;
            let idx = ((y * w + x) * 3) as usize;
            // Attenuate moiré slightly on dark ink so noteheads/staff lines stay readable.
            let luma = (0.299 * buf[idx] + 0.587 * buf[idx + 1] + 0.114 * buf[idx + 2]) / 255.0;
            let ink_protect = 0.35 + 0.65 * luma.clamp(0.0, 1.0);
            let scale = amp * env * ink_protect;
            for c in 0..3 {
                let beat = (u1 + CH_PHASE[c]).sin() * (u2 - CH_PHASE[c] * 0.7).cos();
                buf[idx + c] = (buf[idx + c] + scale * beat).clamp(0.0, 255.0);
            }
        }
    }
}

/// Apply rolling-shutter / fluorescent / LED PWM horizontal banding.
/// Returns `(strength, cycles)`.
pub(crate) fn apply_pwm_banding(
    buf: &mut [f32],
    w: u32,
    h: u32,
    file_seed: u64,
    strength: f32,
    prob: f32,
) -> (f32, f32) {
    if prob <= 0.0 || w < 8 || h < 8 {
        return (0.0, 0.0);
    }
    let mut rng = ChaCha8Rng::seed_from_u64(file_seed ^ TAG_PWM_BANDING);
    if rng.gen::<f32>() >= prob {
        return (0.0, 0.0);
    }
    let cycles = rng.gen_range(2.5..9.5f32);
    let phase = rng.gen_range(0.0..std::f32::consts::TAU);
    let amp = rng.gen_range(0.045..0.135f32) * strength.clamp(0.4, 1.0);
    let greenish = rng.gen_bool(0.5);
    let hf = h.max(1) as f32;

    for y in 0..h {
        let th = std::f32::consts::TAU * cycles * (y as f32 / hf) + phase;
        let wave = 0.80 * th.sin() + 0.20 * (2.0 * th + 0.4).sin();
        let m = amp * wave;
        let (gr, gg, gb) = if greenish {
            (1.0 - 0.85 * m, 1.0 + 1.15 * m, 1.0 - 0.75 * m)
        } else {
            (1.0 + 1.10 * m, 1.0 + 0.90 * m, 1.0 + 0.65 * m)
        };
        let row = (y * w) as usize * 3;
        for x in 0..w as usize {
            let i = row + x * 3;
            buf[i] = (buf[i] * gr).clamp(0.0, 255.0);
            buf[i + 1] = (buf[i + 1] * gg).clamp(0.0, 255.0);
            buf[i + 2] = (buf[i + 2] * gb).clamp(0.0, 255.0);
        }
    }
    (amp, cycles)
}

/// Fast O(W*H) separable box-blur on a single-channel luma buffer.
fn box_blur_luma(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let mut tmp = vec![0.0f32; w * h];
    let mut out = vec![0.0f32; w * h];
    let r = radius as isize;
    // Horizontal pass with running sum.
    for y in 0..h {
        let row = y * w;
        let mut acc = 0.0f32;
        let mut cnt = 0usize;
        for dx in 0..=radius.min(w - 1) {
            acc += src[row + dx];
            cnt += 1;
        }
        tmp[row] = acc / cnt as f32;
        for x in 1..w {
            let add_x = x as isize + r;
            if add_x < w as isize {
                acc += src[row + add_x as usize];
                cnt += 1;
            }
            let rem_x = x as isize - r - 1;
            if rem_x >= 0 {
                acc -= src[row + rem_x as usize];
                cnt -= 1;
            }
            tmp[row + x] = acc / cnt.max(1) as f32;
        }
    }
    // Vertical pass with running sum.
    for x in 0..w {
        let mut acc = 0.0f32;
        let mut cnt = 0usize;
        for dy in 0..=radius.min(h - 1) {
            acc += tmp[dy * w + x];
            cnt += 1;
        }
        out[x] = acc / cnt as f32;
        for y in 1..h {
            let add_y = y as isize + r;
            if add_y < h as isize {
                acc += tmp[add_y as usize * w + x];
                cnt += 1;
            }
            let rem_y = y as isize - r - 1;
            if rem_y >= 0 {
                acc -= tmp[rem_y as usize * w + x];
                cnt -= 1;
            }
            out[y * w + x] = acc / cnt.max(1) as f32;
        }
    }
    out
}

/// Apply mobile scanner-app adaptive thresholding (CamScanner / Adobe Scan halo + thin-line erosion).
/// Returns `(mode, strength)`.
pub(crate) fn apply_mobile_scanner_threshold(
    buf: &mut [f32],
    w: u32,
    h: u32,
    file_seed: u64,
    strength: f32,
    prob: f32,
) -> (String, f32) {
    if prob <= 0.0 || w < 8 || h < 8 {
        return ("none".to_string(), 0.0);
    }
    let mut rng = ChaCha8Rng::seed_from_u64(file_seed ^ TAG_MOBILE_SCANNER);
    if rng.gen::<f32>() >= prob {
        return ("none".to_string(), 0.0);
    }
    let wu = w as usize;
    let hu = h as usize;
    let adaptive_bw = rng.gen_bool(0.45);
    let mode = if adaptive_bw {
        "adaptive_bw"
    } else {
        "magic_color"
    };
    let eff = rng.gen_range(0.55..0.92f32) * strength.clamp(0.45, 1.0);
    let thresh = rng.gen_range(0.76..0.87f32);
    let radius = ((w.min(h) as f32 * 0.022).round() as usize).clamp(4, 24);

    let mut luma = vec![0.0f32; wu * hu];
    for (p, l) in luma.iter_mut().enumerate() {
        let i = p * 3;
        *l = 0.299 * buf[i] + 0.587 * buf[i + 1] + 0.114 * buf[i + 2];
    }
    let bg = box_blur_luma(&luma, wu, hu, radius);

    // Mild thin-line erosion: compute local 3x3 max luma (morphological white dilation = ink erosion).
    let erode_blend = rng.gen_range(0.18..0.42f32) * eff;
    for y in 0..hu {
        let ym1 = y.saturating_sub(1);
        let yp1 = (y + 1).min(hu - 1);
        for x in 0..wu {
            let p = y * wu + x;
            let xm1 = x.saturating_sub(1);
            let xp1 = (x + 1).min(wu - 1);
            let nbr_max = luma[ym1 * wu + x]
                .max(luma[yp1 * wu + x])
                .max(luma[y * wu + xm1])
                .max(luma[y * wu + xp1]);
            // Only erode thin strokes (where pixel is dark but neighbors are bright).
            let thin_factor = ((nbr_max - luma[p]) / 180.0).clamp(0.0, 1.0);
            let l_eff = luma[p] + erode_blend * thin_factor * (nbr_max - luma[p]) * 0.45;

            // Local background normalization creates classic CamScanner bright halo around dark strokes.
            let ratio = l_eff / bg[p].max(24.0);
            let k = 14.0;
            let sig = 1.0 / (1.0 + (-k * (ratio - thresh)).exp());
            let target_l = (14.0 + 239.0 * sig).clamp(0.0, 255.0);

            let i = p * 3;
            if adaptive_bw {
                for c in 0..3 {
                    buf[i + c] = (buf[i + c] * (1.0 - eff) + target_l * eff).clamp(0.0, 255.0);
                }
            } else {
                // Magic Color: preserve muted chroma while blowing out paper and boosting ink contrast.
                let gain = target_l / luma[p].max(8.0);
                let chroma_keep = 0.62;
                for c in 0..3 {
                    let scaled = (buf[i + c] * gain).clamp(0.0, 255.0);
                    let mc = target_l * (1.0 - chroma_keep) + scaled * chroma_keep;
                    buf[i + c] = (buf[i + c] * (1.0 - eff) + mc * eff).clamp(0.0, 255.0);
                }
            }
        }
    }

    (mode.to_string(), eff)
}

/// Apply archival PDF-scan JBIG2 / DjVu / MRC 1-bit quantization & 1-px thin-stroke dropout.
/// Returns `(mode, dropout_rate)`.
pub(crate) fn apply_archival_pdf_jbig2(
    buf: &mut [f32],
    w: u32,
    h: u32,
    file_seed: u64,
    strength: f32,
    prob: f32,
) -> (String, f32) {
    if prob <= 0.0 || w < 8 || h < 8 {
        return ("none".to_string(), 0.0);
    }
    let mut rng = ChaCha8Rng::seed_from_u64(file_seed ^ TAG_ARCHIVAL_PDF);
    if rng.gen::<f32>() >= prob {
        return ("none".to_string(), 0.0);
    }
    let wu = w as usize;
    let hu = h as usize;
    let mrc_mode = rng.gen_bool(0.5);
    let mode = if mrc_mode { "mrc" } else { "jbig2_1bit" };
    let delta = rng.gen_range(16.0..28.0f32);
    let dropout_rate = rng.gen_range(0.06..0.17f32) * strength.clamp(0.4, 1.0);
    let ink_lvl = rng.gen_range(12.0..34.0f32);
    let paper_lvl = rng.gen_range(236.0..252.0f32);

    let mut luma = vec![0.0f32; wu * hu];
    for (p, l) in luma.iter_mut().enumerate() {
        let i = p * 3;
        *l = 0.299 * buf[i] + 0.587 * buf[i + 1] + 0.114 * buf[i + 2];
    }

    // 2D integral image (f64 prefix sum) for O(W*H) local-mean adaptive binarization.
    // Replaces global thresholding so vignette, left shadow, or paper stains never turn
    // shaded paper into solid #000000 black clouds obliterating staves.
    let stride = wu + 1;
    let mut integ = vec![0.0f64; stride * (hu + 1)];
    for y in 0..hu {
        let row_src = y * wu;
        let row_cur = (y + 1) * stride;
        let row_prev = y * stride;
        let mut row_sum = 0.0f64;
        for x in 0..wu {
            row_sum += luma[row_src + x] as f64;
            integ[row_cur + x + 1] = integ[row_prev + x + 1] + row_sum;
        }
    }

    let r = (wu.min(hu) / 28).clamp(16, 48);
    let mut local_mean = vec![0.0f32; wu * hu];
    for y in 0..hu {
        let by0 = y.saturating_sub(r);
        let by1 = (y + r + 1).min(hu);
        let r0 = by0 * stride;
        let r1 = by1 * stride;
        let row_dst = y * wu;
        for x in 0..wu {
            let bx0 = x.saturating_sub(r);
            let bx1 = (x + r + 1).min(wu);
            let area = ((bx1 - bx0) * (by1 - by0)) as f64;
            let sum = integ[r1 + bx1] - integ[r0 + bx1] - integ[r1 + bx0] + integ[r0 + bx0];
            local_mean[row_dst + x] = (sum / area) as f32;
        }
    }

    // Measure ink survival & black-flood strictly inside the central page interior
    // [15%..85%] x [15%..85%] (ignoring dark desk borders around rotated pages).
    let x0 = (wu * 15) / 100;
    let x1 = ((wu * 85) / 100).max(x0 + 1);
    let y0 = (hu * 15) / 100;
    let y1 = ((hu * 85) / 100).max(y0 + 1);
    let interior_area = ((x1 - x0) * (y1 - y0)).max(1);

    let count_interior_ink = |mask: &[bool]| -> usize {
        let mut c = 0usize;
        for y in y0..y1 {
            let row = y * wu;
            for x in x0..x1 {
                if mask[row + x] {
                    c += 1;
                }
            }
        }
        c
    };

    let mut pre_ink_count = 0usize;
    for y in y0..y1 {
        let row = y * wu;
        for x in x0..x1 {
            let p = row + x;
            if luma[p] < local_mean[p] - 10.0 {
                pre_ink_count += 1;
            }
        }
    }

    let mut is_ink = vec![false; wu * hu];
    for p in 0..(wu * hu) {
        is_ink[p] = luma[p] < local_mean[p] - delta;
    }
    let mut post_ink_count = count_interior_ink(&is_ink);

    // Ink-preservation guard: if sampled delta drops >60% of interior foreground ink,
    // adaptively lower delta toward 10.0; if still <40% survival, skip JBIG2.
    if pre_ink_count > 0 && (post_ink_count as f32) < 0.40 * (pre_ink_count as f32) {
        let low_delta = delta.min(10.0);
        for p in 0..(wu * hu) {
            is_ink[p] = luma[p] < local_mean[p] - low_delta;
        }
        post_ink_count = count_interior_ink(&is_ink);
        if (post_ink_count as f32) < 0.40 * (pre_ink_count as f32) {
            return ("none".to_string(), 0.0);
        }
    }

    // Black-flood safety guard: sheet music interior ink fraction cannot exceed 35%.
    if (post_ink_count as f32) / (interior_area as f32) > 0.35 {
        return ("none".to_string(), 0.0);
    }

    // 1-px dropout on thin horizontal/vertical strokes (e.g., 1-px staff lines in JBIG2 scans).
    for y in 1..hu.saturating_sub(1) {
        for x in 1..wu.saturating_sub(1) {
            let p = y * wu + x;
            if !is_ink[p] {
                continue;
            }
            let thin_h = !is_ink[(y - 1) * wu + x] && !is_ink[(y + 1) * wu + x];
            let thin_v = !is_ink[y * wu + (x - 1)] && !is_ink[y * wu + (x + 1)];
            if (thin_h || thin_v) && rng.gen::<f32>() < dropout_rate {
                is_ink[p] = false;
            }
        }
    }

    // Post-dropout survival check: never allow thin-stroke dropout to wipe >60% of interior ink.
    if pre_ink_count > 0 && (count_interior_ink(&is_ink) as f32) < 0.40 * (pre_ink_count as f32) {
        return ("none".to_string(), 0.0);
    }

    // Optional sparse 1-px JBIG2 speck near ink edges.
    let speck_prob = 0.0010 * strength.clamp(0.4, 1.0);
    for (p, &ink) in is_ink.iter().enumerate() {
        let i = p * 3;
        if ink {
            buf[i] = ink_lvl;
            buf[i + 1] = ink_lvl;
            buf[i + 2] = ink_lvl + 2.0;
        } else if mrc_mode {
            // MRC keeps faint low-contrast background paper tone while foreground is crisp 1-bit.
            for c in 0..3 {
                buf[i + c] = (buf[i + c] * 0.45 + paper_lvl * 0.55).clamp(0.0, 255.0);
            }
        } else {
            let v = if rng.gen::<f32>() < speck_prob {
                ink_lvl + 25.0
            } else {
                paper_lvl
            };
            buf[i] = v;
            buf[i + 1] = v;
            buf[i + 2] = (v - 2.0).clamp(0.0, 255.0);
        }
    }

    (mode.to_string(), dropout_rate)
}

/// Outcome of opposite-page sliver (`<=8%` width) + spiral binding wire + library ink stamp.
#[derive(Debug, Clone)]
pub(crate) struct BindingSliverStampOutcome {
    pub opposite_sliver_edge: String,
    pub opposite_sliver_frac: f32,
    pub spiral_binding_edge: String,
    pub spiral_binding_coils: u32,
    pub library_stamp_present: bool,
    pub library_stamp_style: String,
    pub library_stamp_grazed: bool,
}

impl Default for BindingSliverStampOutcome {
    fn default() -> Self {
        Self {
            opposite_sliver_edge: "none".to_string(),
            opposite_sliver_frac: 0.0,
            spiral_binding_edge: "none".to_string(),
            spiral_binding_coils: 0,
            library_stamp_present: false,
            library_stamp_style: "none".to_string(),
            library_stamp_grazed: false,
        }
    }
}

/// Apply opposite-page sliver (`<=8%` width) + spiral binding wire + library ink stamp,
/// strictly content-safe outside the projected content bounding box (+4 px).
#[allow(dead_code)]
pub(crate) fn apply_binding_sliver_and_stamp(
    buf: &mut [f32],
    params: &DegradeParams,
    file_seed: u64,
    prob: f32,
) -> BindingSliverStampOutcome {
    apply_binding_sliver_and_stamp_with_graze(buf, params, file_seed, prob, 0.0)
}

/// Apply opposite-page sliver (`<=8%` width) + spiral binding wire + library ink stamp.
/// When `stamp_graze_prob > 0.0` (`VARIANCE.md v6.4` `G5`: `25–35%`), that fraction of library
/// stamps are allowed to graze staves/headers with translucent `alpha ∈ [0.18, 0.32]`.
pub(crate) fn apply_binding_sliver_and_stamp_with_graze(
    buf: &mut [f32],
    params: &DegradeParams,
    file_seed: u64,
    prob: f32,
    stamp_graze_prob: f32,
) -> BindingSliverStampOutcome {
    let mut out = BindingSliverStampOutcome::default();
    if prob <= 0.0 || params.width < 32 || params.height < 32 {
        return out;
    }
    let mut rng = ChaCha8Rng::seed_from_u64(file_seed ^ TAG_BINDING_SLIVER);
    if rng.gen::<f32>() >= prob {
        return out;
    }

    let w = params.width;
    let h = params.height;
    let ctx = ReprojectContext::new(params);
    let cbox = output_content_bbox(params, &ctx);
    let safe = 4u32;

    let avail_left = cbox.map(|b| b[0].saturating_sub(safe)).unwrap_or(w / 10);
    let avail_right = cbox
        .map(|b| {
            w.saturating_sub(1)
                .saturating_sub(b[2])
                .saturating_sub(safe)
        })
        .unwrap_or(w / 10);
    let avail_top = cbox.map(|b| b[1].saturating_sub(safe)).unwrap_or(h / 10);
    let avail_bot = cbox
        .map(|b| {
            h.saturating_sub(1)
                .saturating_sub(b[3])
                .saturating_sub(safe)
        })
        .unwrap_or(h / 10);

    // Choose binding edge preferring whichever side has enough quiet margin.
    let prefer_left = rng.gen_bool(0.5);
    let (bind_left, avail_bind) = if prefer_left && avail_left >= 6 {
        (true, avail_left)
    } else if !prefer_left && avail_right >= 6 {
        (false, avail_right)
    } else if avail_left >= avail_right {
        (true, avail_left)
    } else {
        (false, avail_right)
    };
    let edge_name = if bind_left { "left" } else { "right" };

    // 1. Opposite-page sliver (strictly <= 8% of image width, content-safe).
    let max_sliver_px = ((w as f32 * 0.078).floor() as u32).min(avail_bind);
    let want_sliver_px = (w as f32 * rng.gen_range(0.032..0.075)).round() as u32;
    let sliver_px = want_sliver_px.min(max_sliver_px);
    if sliver_px >= 4 {
        let seam_w = (sliver_px as f32 * 0.28).clamp(2.0, 10.0);
        let staff_step = (h as f32 * 0.013).max(4.0);
        for y in 0..h {
            let in_staff =
                ((y as f32) % staff_step) < 1.0 && ((y as f32 / (staff_step * 9.0)).fract() < 0.45);
            for dx in 0..sliver_px {
                let x = if bind_left { dx } else { w - 1 - dx };
                let dist_seam = (sliver_px - 1 - dx) as f32;
                // Curved gutter shadow darkening sharply at the spine seam.
                let gutter_sh = 1.0 - 0.58 * (-dist_seam / seam_w).exp();
                let ink = if in_staff && dist_seam > seam_w * 0.7 {
                    0.82
                } else {
                    1.0
                };
                let idx = ((y * w + x) * 3) as usize;
                buf[idx] = (234.0 * gutter_sh * ink).clamp(0.0, 255.0);
                buf[idx + 1] = (229.0 * gutter_sh * ink).clamp(0.0, 255.0);
                buf[idx + 2] = (218.0 * gutter_sh * ink).clamp(0.0, 255.0);
            }
            // Soft cast shadow onto the main page side of the seam (strictly <= 4 px).
            for sdx in 0..4u32 {
                let sx = if bind_left {
                    sliver_px + sdx
                } else {
                    w.saturating_sub(1 + sliver_px + sdx)
                };
                if sx < w {
                    let m = 1.0 - 0.26 * (1.0 - sdx as f32 / 4.0);
                    let idx = ((y * w + sx) * 3) as usize;
                    for c in 0..3 {
                        buf[idx + c] *= m;
                    }
                }
            }
        }
        out.opposite_sliver_edge = edge_name.to_string();
        out.opposite_sliver_frac = sliver_px as f32 / w as f32;
    }

    // 2. Spiral binding wire coils along the binding edge (strictly inside avail_bind).
    let wire_w = ((w as f32 * 0.042).round() as u32).min(avail_bind);
    if wire_w >= 5 {
        let n_coils = rng.gen_range(9..=18u32);
        let pitch = h as f32 / (n_coils as f32 + 1.0);
        let hole_r = (wire_w as f32 * 0.24).clamp(1.5, 5.5);
        let wire_thick = (pitch * 0.14).clamp(1.2, 4.0);
        let metallic = if rng.gen_bool(0.5) {
            [42.0f32, 44.0, 48.0] // dark wire
        } else {
            [168.0f32, 172.0, 178.0] // silver wire
        };
        for ci in 0..n_coils {
            let cy = (ci as f32 + 1.0) * pitch;
            let hole_cx = if bind_left {
                wire_w as f32 * 0.72
            } else {
                w as f32 - 1.0 - wire_w as f32 * 0.72
            };
            let y0 = (cy - pitch * 0.35).max(0.0) as u32;
            let y1 = ((cy + pitch * 0.35).ceil() as u32).min(h - 1);
            let x0 = if bind_left { 0 } else { w - wire_w };
            let x1 = if bind_left { wire_w - 1 } else { w - 1 };
            for y in y0..=y1 {
                let dy = y as f32 - cy;
                for x in x0..=x1 {
                    let fx = x as f32;
                    let d_hole = (fx - hole_cx).hypot(dy);
                    let idx = ((y * w + x) * 3) as usize;
                    if d_hole <= hole_r {
                        // Punched binding hole.
                        buf[idx] = 20.0;
                        buf[idx + 1] = 20.0;
                        buf[idx + 2] = 24.0;
                    }
                    // Slanted metallic wire loop from outer edge into punched hole.
                    let in_x_span = if bind_left {
                        fx <= hole_cx + hole_r * 0.3
                    } else {
                        fx >= hole_cx - hole_r * 0.3
                    };
                    if in_x_span {
                        let t = if bind_left {
                            fx / hole_cx.max(1.0)
                        } else {
                            (w as f32 - 1.0 - fx) / (w as f32 - 1.0 - hole_cx).max(1.0)
                        };
                        let wire_y = cy - wire_thick * 0.55 + t * wire_thick * 1.1;
                        let dw = (y as f32 - wire_y).abs();
                        if dw <= wire_thick * 0.55 {
                            let spec = 1.0 + 0.32 * (1.0 - dw / (wire_thick * 0.55));
                            for c in 0..3 {
                                buf[idx + c] = (metallic[c] * spec).clamp(0.0, 255.0);
                            }
                        } else if dw <= wire_thick * 1.25 && y as f32 > wire_y {
                            for c in 0..3 {
                                buf[idx + c] *= 0.72;
                            }
                        }
                    }
                }
            }
        }
        out.spiral_binding_edge = edge_name.to_string();
        out.spiral_binding_coils = n_coils;
    }

    // 3. Archival library ink stamp in a quiet margin (or grazing staves/headers when `stamp_graze_prob > 0`).
    let stamp_r = ((w.min(h) as f32 * rng.gen_range(0.032..0.055)).round() as u32).clamp(6, 56);
    let place_top = avail_top >= stamp_r * 2 + 2 || (avail_top >= avail_bot && avail_top >= 12);
    let avail_v = if place_top { avail_top } else { avail_bot };
    let mut graze_rng = ChaCha8Rng::seed_from_u64(file_seed ^ TAG_BINDING_SLIVER ^ 0x4752_415A);
    let do_graze = stamp_graze_prob > 0.0
        && cbox.is_some()
        && graze_rng.gen::<f32>() < stamp_graze_prob.clamp(0.0, 1.0);
    if avail_v >= 12 || do_graze {
        let mut ry = if do_graze {
            stamp_r.max(6) as f32
        } else {
            stamp_r.min(avail_v / 2).max(5) as f32
        };
        let mut rx = (ry * rng.gen_range(1.25..1.75)).min(w as f32 * 0.14);
        let is_oval = rng.gen_bool(0.55);
        let palette = [
            [64.0f32, 54.0, 136.0], // archival violet-blue
            [148.0f32, 46.0, 50.0], // faded crimson
            [42.0f32, 102.0, 96.0], // library teal
        ];
        let ink_col = palette[rng.gen_range(0..3)];
        let alpha_base = if do_graze {
            // G5: crossing-safe translucent stamp alpha ∈ [0.18, 0.32].
            let _ = rng.gen_range(0.32..0.52f32);
            graze_rng.gen_range(0.18..=0.32f32)
        } else {
            rng.gen_range(0.32..0.52f32)
        };
        let ang = rng.gen_range(-0.18..0.18f32);
        let (ca, sa) = (ang.cos(), ang.sin());

        if !do_graze {
            // Account for rotation `ang` so the rotated vertical half-extent
            // `rx*|sin(ang)| + ry*|cos(ang)|` fits strictly within `avail_v * 0.5`.
            let max_half_v = avail_v as f32 * 0.5;
            let rot_half_v = rx * sa.abs() + ry * ca.abs();
            if rot_half_v > max_half_v && rot_half_v > 0.0 {
                let scale = max_half_v / rot_half_v;
                rx *= scale;
                ry *= scale;
            }
        }
        let eff_half_v = rx * sa.abs() + ry * ca.abs();
        let eff_half_h = rx * ca.abs() + ry * sa.abs();
        let cy = if do_graze {
            let [_, oy0, _, oy1] = cbox.unwrap();
            let graze_top = graze_rng.gen_bool(0.65);
            if graze_top {
                (oy0 as f32 + eff_half_v * graze_rng.gen_range(0.25..0.55))
                    .clamp(eff_half_v, (h as f32 - 1.0 - eff_half_v).max(eff_half_v))
            } else {
                (oy1 as f32 - eff_half_v * graze_rng.gen_range(0.25..0.55))
                    .clamp(eff_half_v, (h as f32 - 1.0 - eff_half_v).max(eff_half_v))
            }
        } else if place_top {
            (eff_half_v + 2.0).min(avail_top as f32 - eff_half_v)
        } else {
            (h as f32 - 1.0 - eff_half_v - 2.0).max(h as f32 - avail_bot as f32 + eff_half_v)
        };
        let cx = rng.gen_range(
            (eff_half_h + 8.0).min(w as f32 * 0.45)
                ..(w as f32 - eff_half_h - 8.0).max(w as f32 * 0.55),
        );

        let x0 = (cx - eff_half_h - 4.0).max(0.0) as u32;
        let x1 = ((cx + eff_half_h + 4.0).ceil() as u32).min(w - 1);
        let (y_min_allowed, y_max_allowed) = if do_graze {
            (0u32, h.saturating_sub(1))
        } else if place_top {
            (0u32, avail_top.saturating_sub(1).min(h.saturating_sub(1)))
        } else {
            (h.saturating_sub(avail_bot), h.saturating_sub(1))
        };
        let y0 = ((cy - eff_half_v - 4.0).max(0.0) as u32).max(y_min_allowed);
        let y1 = ((cy + eff_half_v + 4.0).ceil() as u32).min(y_max_allowed);
        if y0 <= y1 {
            for y in y0..=y1 {
                let dy = y as f32 - cy;
                for x in x0..=x1 {
                    let dx = x as f32 - cx;
                    let lx = dx * ca + dy * sa;
                    let ly = -dx * sa + dy * ca;
                    let on_stamp = if is_oval {
                        let r = (lx / rx).hypot(ly / ry);
                        let outer_ring = (r - 1.0).abs() < 0.09;
                        let inner_ring = (r - 0.78).abs() < 0.06;
                        let center_bar = r < 0.68 && (ly / ry).abs() < 0.14;
                        outer_ring || inner_ring || center_bar
                    } else {
                        let ax = (lx / rx).abs();
                        let ay = (ly / ry).abs();
                        let in_outer = ax <= 1.0 && ay <= 1.0;
                        let border = in_outer && (ax > 0.88 || ay > 0.82);
                        let inner_line =
                            ax < 0.78 && ((ay - 0.25).abs() < 0.09 || (ay + 0.25).abs() < 0.09);
                        border || inner_line
                    };
                    if on_stamp {
                        // Uneven rubber-stamp ink transfer texture.
                        let n = (((x.wrapping_mul(1103515245) ^ y.wrapping_mul(2654435761)) >> 16)
                            & 255) as f32
                            / 255.0;
                        let a = if do_graze {
                            (alpha_base * (0.65 + 0.35 * n)).min(0.32)
                        } else {
                            alpha_base * (0.55 + 0.45 * n)
                        };
                        let idx = ((y * w + x) * 3) as usize;
                        for c in 0..3 {
                            buf[idx + c] =
                                (buf[idx + c] * (1.0 - a) + ink_col[c] * a).clamp(0.0, 255.0);
                        }
                    }
                }
            }
        }
        out.library_stamp_present = true;
        out.library_stamp_style = if is_oval { "oval" } else { "rect" }.to_string();
        out.library_stamp_grazed = do_graze;
    }

    out
}

/// Outcome of digital viewer / app screenshot UI chrome overlay.
#[derive(Debug, Clone)]
pub(crate) struct ViewerUiOutcome {
    pub style: String,
    pub top_px: u32,
    pub bottom_px: u32,
    pub scrollbar_px: u32,
    pub playhead: bool,
    pub theme: String,
}

impl Default for ViewerUiOutcome {
    fn default() -> Self {
        Self {
            style: "none".to_string(),
            top_px: 0,
            bottom_px: 0,
            scrollbar_px: 0,
            playhead: false,
            theme: "none".to_string(),
        }
    }
}

/// Render digital viewer / app screenshot UI chrome (top toolbar, bottom status/page-number
/// bar, right vertical scrollbar) strictly outside `frame_content_bbox` (+4 px).
#[allow(dead_code)]
pub(crate) fn apply_viewer_ui_chrome(
    buf: &mut [f32],
    params: &DegradeParams,
    file_seed: u64,
    prob: f32,
) -> ViewerUiOutcome {
    apply_viewer_ui_chrome_v10(buf, params, file_seed, prob, false)
}

/// Extended `V10` digital viewer / app screenshot UI chrome:
/// When `enhanced_v10 == true`, adds `>= 30%` vertical playhead / measure-highlight bar
/// and `>= 20%` dark-mode / sepia viewport theme while keeping `enhanced_v10 == false` bit-exact.
pub(crate) fn apply_viewer_ui_chrome_v10(
    buf: &mut [f32],
    params: &DegradeParams,
    file_seed: u64,
    prob: f32,
    enhanced_v10: bool,
) -> ViewerUiOutcome {
    let mut out = ViewerUiOutcome::default();
    if prob <= 0.0 || params.width < 48 || params.height < 48 {
        return out;
    }
    let mut rng = ChaCha8Rng::seed_from_u64(file_seed ^ TAG_VIEWER_UI);
    if rng.gen::<f32>() >= prob {
        return out;
    }

    let w = params.width;
    let h = params.height;
    let ctx = ReprojectContext::new(params);
    let cbox = output_content_bbox(params, &ctx);
    let safe = 4u32;

    let avail_top = cbox.map(|b| b[1].saturating_sub(safe)).unwrap_or(h / 12);
    let avail_bot = cbox
        .map(|b| {
            h.saturating_sub(1)
                .saturating_sub(b[3])
                .saturating_sub(safe)
        })
        .unwrap_or(h / 14);
    let avail_right = cbox
        .map(|b| {
            w.saturating_sub(1)
                .saturating_sub(b[2])
                .saturating_sub(safe)
        })
        .unwrap_or(w / 24);

    let styles = ["dark_pdf", "light_viewer", "forscore"];
    let style = styles[rng.gen_range(0..3)];
    let (bar_bg, border_col, icon_col, track_bg, thumb_col) = match style {
        "dark_pdf" => (
            [44.0f32, 46.0, 52.0],
            [28.0f32, 30.0, 35.0],
            [200.0f32, 204.0, 212.0],
            [56.0f32, 58.0, 64.0],
            [118.0f32, 122.0, 130.0],
        ),
        "forscore" => (
            [32.0f32, 36.0, 44.0],
            [62.0f32, 68.0, 80.0],
            [110.0f32, 168.0, 240.0],
            [42.0f32, 46.0, 54.0],
            [96.0f32, 108.0, 126.0],
        ),
        _ => (
            [236.0f32, 238.0, 242.0],
            [196.0f32, 200.0, 208.0],
            [74.0f32, 80.0, 92.0],
            [240.0f32, 242.0, 245.0],
            [176.0f32, 180.0, 188.0],
        ),
    };

    // 1. Top toolbar (strictly <= avail_top).
    let want_top = (h as f32 * rng.gen_range(0.032..0.055)).round().max(10.0) as u32;
    let top_px = want_top.min(avail_top);
    if top_px >= 6 {
        for y in 0..top_px {
            let is_border = y + 1 == top_px;
            let row = (y * w) as usize * 3;
            let col = if is_border { border_col } else { bar_bg };
            for x in 0..w as usize {
                let i = row + x * 3;
                buf[i] = col[0];
                buf[i + 1] = col[1];
                buf[i + 2] = col[2];
            }
        }
        // Subtle UI buttons/title pill inside the top toolbar.
        let iy0 = top_px / 4;
        let iy1 = (top_px * 3 / 4).max(iy0 + 1);
        let btn_w = (top_px as f32 * 0.7).round().max(2.0) as u32;
        let left_buttons = [top_px / 2, top_px * 2, top_px * 7 / 2];
        for &bx0 in &left_buttons {
            if bx0 + btn_w < w / 3 {
                for y in iy0..iy1 {
                    for x in bx0..(bx0 + btn_w) {
                        let i = ((y * w + x) * 3) as usize;
                        buf[i] = icon_col[0];
                        buf[i + 1] = icon_col[1];
                        buf[i + 2] = icon_col[2];
                    }
                }
            }
        }
        // Centered title pill.
        let pill_w = (w / 5).max(16);
        let px0 = (w - pill_w) / 2;
        for y in iy0..iy1 {
            for x in px0..(px0 + pill_w) {
                let i = ((y * w + x) * 3) as usize;
                for c in 0..3 {
                    buf[i + c] = bar_bg[c] * 0.65 + icon_col[c] * 0.35;
                }
            }
        }
        out.top_px = top_px;
    }

    // 2. Bottom page-number pill / status strip (strictly <= avail_bot).
    let want_bot = (h as f32 * rng.gen_range(0.025..0.045)).round().max(8.0) as u32;
    let bot_px = want_bot.min(avail_bot);
    if bot_px >= 6 {
        let y0 = h - bot_px;
        let pill_only = style == "forscore";
        if pill_only {
            let pw = (w / 7).clamp(20, 120);
            let px0 = (w - pw) / 2;
            for y in (y0 + 1)..h.saturating_sub(1) {
                for x in px0..(px0 + pw) {
                    let i = ((y * w + x) * 3) as usize;
                    for c in 0..3 {
                        buf[i + c] = buf[i + c] * 0.25 + bar_bg[c] * 0.75;
                    }
                }
            }
        } else {
            for y in y0..h {
                let is_border = y == y0;
                let col = if is_border { border_col } else { bar_bg };
                let row = (y * w) as usize * 3;
                for x in 0..w as usize {
                    let i = row + x * 3;
                    buf[i] = col[0];
                    buf[i + 1] = col[1];
                    buf[i + 2] = col[2];
                }
            }
            // Centered page-number indicator blocks (e.g. "2 / 6").
            let pw = (w / 10).clamp(12, 80);
            let px0 = (w - pw) / 2;
            let py0 = y0 + bot_px / 3;
            let py1 = (y0 + bot_px * 2 / 3).max(py0 + 1).min(h);
            for y in py0..py1 {
                for x in px0..(px0 + pw) {
                    let i = ((y * w + x) * 3) as usize;
                    buf[i] = icon_col[0];
                    buf[i + 1] = icon_col[1];
                    buf[i + 2] = icon_col[2];
                }
            }
        }
        out.bottom_px = bot_px;
    }

    // 3. Right vertical scrollbar (strictly <= avail_right).
    let want_sb = (w as f32 * rng.gen_range(0.012..0.022)).round().max(6.0) as u32;
    let sb_px = want_sb.min(avail_right);
    if sb_px >= 4 {
        let x0 = w - sb_px;
        let y_start = out.top_px;
        let y_end = h.saturating_sub(out.bottom_px);
        let span = y_end.saturating_sub(y_start).max(1);
        let thumb_h = (span as f32 * rng.gen_range(0.18..0.42)).round() as u32;
        let thumb_y0 = y_start + (rng.gen::<f32>() * span.saturating_sub(thumb_h) as f32) as u32;
        let thumb_y1 = (thumb_y0 + thumb_h).min(y_end);
        for y in y_start..y_end {
            let in_thumb = y >= thumb_y0 && y < thumb_y1;
            for x in x0..w {
                let i = ((y * w + x) * 3) as usize;
                let on_thumb = in_thumb && x > x0 && x + 1 < w;
                let col = if x == x0 {
                    border_col
                } else if on_thumb {
                    thumb_col
                } else {
                    track_bg
                };
                buf[i] = col[0];
                buf[i + 1] = col[1];
                buf[i + 2] = col[2];
            }
        }
        out.scrollbar_px = sb_px;
    }

    if out.top_px > 0 || out.bottom_px > 0 || out.scrollbar_px > 0 {
        out.style = style.to_string();
    }

    if enhanced_v10 {
        let mut v10_rng = ChaCha8Rng::seed_from_u64(file_seed ^ TAG_VIEWER_UI ^ 0x5631_3000);
        let y_start = out.top_px;
        let y_end = h.saturating_sub(out.bottom_px);
        let x_end = w.saturating_sub(out.scrollbar_px);

        // 1. >= 20% dark-mode / sepia viewport theme (15% dark, 15% sepia, 70% light).
        // Suppress "dark" theme whenever params.polarity != 1 (already inverted).
        let theme_roll: f32 = v10_rng.gen();
        if theme_roll < 0.15 {
            if params.polarity == 1 {
                out.theme = "dark".to_string();
                for y in y_start..y_end {
                    let row = (y * w) as usize * 3;
                    for x in 0..x_end as usize {
                        let i = row + x * 3;
                        buf[i] = (24.0 + (255.0 - buf[i]) * 0.80).clamp(0.0, 255.0);
                        buf[i + 1] = (26.0 + (255.0 - buf[i + 1]) * 0.81).clamp(0.0, 255.0);
                        buf[i + 2] = (32.0 + (255.0 - buf[i + 2]) * 0.82).clamp(0.0, 255.0);
                    }
                }
            } else {
                out.theme = "light".to_string();
            }
        } else if theme_roll < 0.30 {
            out.theme = "sepia".to_string();
            for y in y_start..y_end {
                let row = (y * w) as usize * 3;
                for x in 0..x_end as usize {
                    let i = row + x * 3;
                    buf[i] = (buf[i] * 0.98 + 4.0).clamp(0.0, 255.0);
                    buf[i + 1] = (buf[i + 1] * 0.92 + 2.0).clamp(0.0, 255.0);
                    buf[i + 2] = (buf[i + 2] * 0.78).clamp(0.0, 255.0);
                }
            }
        } else {
            out.theme = "light".to_string();
        }

        // 2. >= 30% vertical playhead / measure-highlight bar (40% probability).
        if v10_rng.gen::<f32>() < 0.40 && y_end > y_start + 8 && x_end > 24 {
            out.playhead = true;
            let is_band = v10_rng.gen_bool(0.5);
            let bar_col = if out.theme == "dark" {
                [80.0f32, 185.0, 245.0]
            } else if v10_rng.gen_bool(0.5) {
                [46.0f32, 134.0, 232.0]
            } else {
                [235.0f32, 152.0, 48.0]
            };
            let cx = v10_rng.gen_range((x_end / 6)..(x_end * 5 / 6).max(x_end / 6 + 1));
            if is_band {
                let bw = ((w as f32 * v10_rng.gen_range(0.03..0.07)).round() as u32).clamp(4, 48);
                let bx0 = cx.saturating_sub(bw / 2);
                let bx1 = (bx0 + bw).min(x_end);
                let alpha = v10_rng.gen_range(0.14..0.24f32);
                for y in y_start..y_end {
                    for x in bx0..bx1 {
                        let i = ((y * w + x) * 3) as usize;
                        for c in 0..3 {
                            buf[i + c] =
                                (buf[i + c] * (1.0 - alpha) + bar_col[c] * alpha).clamp(0.0, 255.0);
                        }
                    }
                }
            } else {
                let pw = v10_rng.gen_range(2..=4u32);
                let bx0 = cx.saturating_sub(pw / 2);
                let bx1 = (bx0 + pw).min(x_end);
                let alpha = v10_rng.gen_range(0.45..0.68f32);
                for y in y_start..y_end {
                    for x in bx0..bx1 {
                        let i = ((y * w + x) * 3) as usize;
                        for c in 0..3 {
                            buf[i + c] =
                                (buf[i + c] * (1.0 - alpha) + bar_col[c] * alpha).clamp(0.0, 255.0);
                        }
                    }
                }
            }
        }
        if out.style == "none" && (out.playhead || out.theme != "light") {
            out.style = style.to_string();
        }
    }
    out
}

/// `V10` — Purely geometric translucent diagonal watermark (`alpha <= 0.32`, residual ink
/// contrast `>= 25%`, `0` OCR-leaking text tokens — uses parallel diagonal double-rules and
/// repeating diamond/circle vector motifs only).
/// Returns the applied watermark alpha (`0.0` when inactive).
pub fn apply_diagonal_watermark(buf: &mut [f32], w: u32, h: u32, file_seed: u64, prob: f32) -> f32 {
    if prob <= 0.0 || w < 32 || h < 32 || buf.len() < (w as usize) * (h as usize) * 3 {
        return 0.0;
    }
    let mut rng = ChaCha8Rng::seed_from_u64(file_seed ^ TAG_DIAGONAL_WATERMARK);
    if rng.gen::<f32>() >= prob.clamp(0.0, 1.0) {
        return 0.0;
    }
    let alpha = rng.gen_range(0.14..=0.30f32).min(0.32);
    let ang_deg = if rng.gen_bool(0.5) {
        rng.gen_range(28.0..48.0f32)
    } else {
        rng.gen_range(-48.0..-28.0f32)
    };
    let rad = ang_deg.to_radians();
    let (ca, sa) = (rad.cos(), rad.sin());
    let tone = rng.gen_range(135.0..175.0f32);
    let wm_col = [tone, tone + 2.0, (tone + 8.0).min(255.0)];
    let min_d = w.min(h) as f32;
    let pitch = (min_d * rng.gen_range(0.24..0.38)).max(24.0);
    let band_half = (pitch * 0.075).clamp(1.5, 10.0);
    let line_w = (min_d * 0.0045).clamp(1.0, 3.5);
    let cx = w as f32 * 0.5;
    let cy = h as f32 * 0.5;

    for y in 0..h {
        let dy = y as f32 - cy;
        let row = (y * w) as usize * 3;
        for x in 0..w {
            let dx = x as f32 - cx;
            // Rotated coordinates `(u, v)` along and perpendicular to the diagonal axis.
            let u = dx * ca + dy * sa;
            let v = -dx * sa + dy * ca;
            let vm = (v.rem_euclid(pitch)) - pitch * 0.5;
            let um = (u.rem_euclid(pitch * 0.75)) - pitch * 0.375;

            // Purely geometric vector strokes: parallel double-rules + diamond/ring motif (0 text).
            let on_rules = (vm.abs() - band_half).abs() <= line_w;
            let diamond_r = band_half * 0.65;
            let d_diamond = (um.abs() + vm.abs() - diamond_r).abs();
            let on_diamond = d_diamond <= line_w * 0.85;
            if !on_rules && !on_diamond {
                continue;
            }
            let i = row + (x as usize) * 3;
            // Preserve residual ink contrast >= 25% (cap blend on dark ink <= 0.28).
            let luma = 0.299 * buf[i] + 0.587 * buf[i + 1] + 0.114 * buf[i + 2];
            let a_eff = if luma < 120.0 { alpha.min(0.28) } else { alpha };
            for c in 0..3 {
                buf[i + c] = (buf[i + c] * (1.0 - a_eff) + wm_col[c] * a_eff).clamp(0.0, 255.0);
            }
        }
    }
    alpha
}

/// Explicit WhatsApp / messaging JPEG tail sampler (`q ∈ [40, 70]`, `P(q < 65) <= 0.60 * prob`).
///
/// Only activates when `explicit_override.is_none()` and `prob > 0.0`.
/// Returns `(jpeg_quality, triggered)`.
pub(crate) fn sample_whatsapp_jpeg_tail(
    base_quality: u8,
    explicit_override: Option<u8>,
    file_seed: u64,
    prob: f32,
) -> (u8, bool) {
    if explicit_override.is_some() || prob <= 0.0 {
        return (base_quality, false);
    }
    let mut rng = ChaCha8Rng::seed_from_u64(file_seed ^ TAG_WHATSAPP_JPEG);
    if rng.gen::<f32>() >= prob {
        return (base_quality, false);
    }
    // 60% in [40, 64] and 40% in [65, 70] so at prob <= 0.05, P(q < 65) <= 3.0% (VARIANCE.md §4.1).
    let q = if rng.gen::<f32>() < 0.60 {
        rng.gen_range(40..=64u8)
    } else {
        rng.gen_range(65..=70u8)
    };
    (q, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{degrade_image, DegradeConfig, DocumentProfile};
    use image::{Rgb, RgbImage};

    fn synthetic_score(w: u32, h: u32) -> RgbImage {
        let mut img = RgbImage::from_pixel(w, h, Rgb([250, 248, 242]));
        // Draw centered dark notation block with generous quiet margins (20% each side).
        let x0 = w / 5;
        let x1 = w * 4 / 5;
        let y0 = h / 5;
        let y1 = h * 4 / 5;
        for y in (y0..y1).step_by(6) {
            for x in x0..x1 {
                img.put_pixel(x, y, Rgb([18, 18, 18]));
            }
        }
        img
    }

    #[test]
    fn default_config_keeps_all_variance_v3_artifacts_off() {
        let img = synthetic_score(128, 128);
        let cfg = DegradeConfig::default().with_seed(42).with_strength(0.6);
        let res = degrade_image(img, &cfg).unwrap();
        assert_eq!(res.params.oblique_keystone_deg, 0.0);
        assert_eq!(res.params.oblique_keystone_axis, "none");
        assert_eq!(res.params.screen_moire_strength, 0.0);
        assert_eq!(res.params.mobile_scanner_mode, "none");
        assert_eq!(res.params.archival_pdf_mode, "none");
        assert_eq!(res.params.pwm_banding_strength, 0.0);
        assert_eq!(res.params.low_page_fill_frac, 0.0);
        assert_eq!(res.params.low_page_fill_bg, "none");
        assert_eq!(res.params.viewer_ui_style, "none");
        assert_eq!(res.params.opposite_sliver_edge, "none");
        assert_eq!(res.params.spiral_binding_coils, 0);
        assert!(!res.params.library_stamp_present);
        assert!(!res.params.whatsapp_jpeg_tail);
    }

    #[test]
    fn oblique_keystone_and_moire_are_content_safe_and_deterministic() {
        let img = synthetic_score(160, 160);
        let mut cfg = DegradeConfig::default().with_seed(17).with_strength(0.6);
        cfg.scale_min = 1.0;
        cfg.realism.oblique_keystone_moire_prob = 1.0;
        let r1 = degrade_image(img.clone(), &cfg).unwrap();
        let r2 = degrade_image(img, &cfg).unwrap();
        assert_eq!(r1.image.as_raw(), r2.image.as_raw());
        assert!(
            r1.params.oblique_keystone_deg > 12.0,
            "expected >12 deg keystone, got {}",
            r1.params.oblique_keystone_deg
        );
        assert_ne!(r1.params.oblique_keystone_axis, "none");
        assert!(r1.params.screen_moire_strength > 0.0);
        assert_eq!(
            r1.params.warp_out_px, 0.0,
            "keystone must stay content-safe inside canvas"
        );
    }

    #[test]
    fn decoupled_oblique_keystone_and_screen_moire_fire_independently() {
        let img = synthetic_score(160, 160);

        // 1. Standalone oblique_keystone_prob = 1.0 fires 12.5-26 deg keystone WITHOUT screen moiré.
        let mut cfg_k = DegradeConfig::default().with_seed(42).with_strength(0.6);
        cfg_k.scale_min = 1.0;
        cfg_k.realism.oblique_keystone_prob = 1.0;
        let rk = degrade_image(img.clone(), &cfg_k).unwrap();
        assert!(
            (12.5..=26.0).contains(&rk.params.oblique_keystone_deg),
            "expected 12.5..=26.0 deg keystone, got {}",
            rk.params.oblique_keystone_deg
        );
        assert_ne!(rk.params.oblique_keystone_axis, "none");
        assert_eq!(
            rk.params.screen_moire_strength, 0.0,
            "decoupled oblique keystone must not trigger screen moiré"
        );
        assert_eq!(rk.params.warp_out_px, 0.0);

        // 2. Standalone screen_moire_prob = 1.0 fires screen moiré WITHOUT oblique keystone.
        let mut cfg_m = DegradeConfig::default().with_seed(42).with_strength(0.6);
        cfg_m.scale_min = 1.0;
        cfg_m.realism.screen_moire_prob = 1.0;
        let rm = degrade_image(img.clone(), &cfg_m).unwrap();
        assert_eq!(
            rm.params.oblique_keystone_deg, 0.0,
            "decoupled screen moiré must not trigger oblique keystone"
        );
        assert!(rm.params.screen_moire_strength > 0.0);
        assert!(rm.params.screen_moire_freq > 0.0);

        // 3. flat_geometry suppresses oblique keystone even if oblique_keystone_prob = 1.0.
        let mut cfg_flat = DegradeConfig::default().with_seed(42).with_strength(0.6);
        cfg_flat.scale_min = 1.0;
        cfg_flat.realism.flat_geometry = true;
        cfg_flat.realism.oblique_keystone_prob = 1.0;
        let rf = degrade_image(img, &cfg_flat).unwrap();
        assert_eq!(rf.params.oblique_keystone_deg, 0.0);
    }

    #[test]
    fn mobile_scanner_and_archival_jbig2_and_pwm_are_deterministic() {
        let img = synthetic_score(128, 128);
        // Mobile scanner
        let mut cfg_scan = DegradeConfig::default().with_seed(11).with_strength(0.6);
        cfg_scan.realism.mobile_scanner_prob = 1.0;
        let s1 = degrade_image(img.clone(), &cfg_scan).unwrap();
        let s2 = degrade_image(img.clone(), &cfg_scan).unwrap();
        assert_eq!(s1.image.as_raw(), s2.image.as_raw());
        assert!(matches!(
            s1.params.mobile_scanner_mode.as_str(),
            "magic_color" | "adaptive_bw"
        ));
        assert!(s1.params.mobile_scanner_strength > 0.0);

        // Archival PDF JBIG2 / MRC
        let mut cfg_pdf = DegradeConfig::default().with_seed(23).with_strength(0.6);
        cfg_pdf.realism.archival_pdf_jbig2_prob = 1.0;
        let p1 = degrade_image(img.clone(), &cfg_pdf).unwrap();
        let p2 = degrade_image(img.clone(), &cfg_pdf).unwrap();
        assert_eq!(p1.image.as_raw(), p2.image.as_raw());
        assert!(matches!(
            p1.params.archival_pdf_mode.as_str(),
            "jbig2_1bit" | "mrc"
        ));
        assert!(p1.params.archival_pdf_dropout > 0.0);

        // PWM horizontal banding
        let mut cfg_pwm = DegradeConfig::default().with_seed(31).with_strength(0.6);
        cfg_pwm.realism.pwm_banding_prob = 1.0;
        let w1 = degrade_image(img.clone(), &cfg_pwm).unwrap();
        let w2 = degrade_image(img, &cfg_pwm).unwrap();
        assert_eq!(w1.image.as_raw(), w2.image.as_raw());
        assert!(w1.params.pwm_banding_strength > 0.0);
        assert!(w1.params.pwm_banding_cycles >= 2.5);
    }

    #[test]
    fn jbig2_1bit_preserves_faint_fine_nib_ink_without_whiteout() {
        // Reproduce sim50_16: faint fine-nib ink (luma ~195) on aged paper (luma ~232)
        // where a hardcoded 138..182 threshold previously wiped out 100% of ink to white.
        let w = 64u32;
        let h = 64u32;
        let mut buf = vec![232.0f32; (w * h * 3) as usize];
        let mut pre_ink = 0usize;
        for y in (10..54).step_by(6) {
            for x in 8..56 {
                let p = (y * w + x) as usize;
                buf[p * 3] = 195.0;
                buf[p * 3 + 1] = 192.0;
                buf[p * 3 + 2] = 188.0;
                pre_ink += 1;
            }
        }
        let (mode, _drop) = apply_archival_pdf_jbig2(&mut buf, w, h, 42, 1.0, 1.0);
        let mut surviving = 0usize;
        for p in 0..(w * h) as usize {
            let l = 0.299 * buf[p * 3] + 0.587 * buf[p * 3 + 1] + 0.114 * buf[p * 3 + 2];
            if l < 210.0 {
                surviving += 1;
            }
        }
        assert!(
            surviving as f32 >= 0.40 * pre_ink as f32,
            "jbig2_1bit ({mode}) wiped faint ink: surviving={surviving} < 40% of pre_ink={pre_ink}"
        );
    }

    #[test]
    fn jbig2_1bit_vignette_gradient_no_black_wall_flood() {
        // Reproduce sim50_24 / sim50_16: strong left-to-right vignette/shadow gradient
        // (paper luma 120..240) with dark ink strokes. Global thresholding previously
        // turned the shaded left half into a solid #000000 black wall obliterating staves.
        let w = 160u32;
        let h = 160u32;
        let mut buf = vec![0.0f32; (w * h * 3) as usize];
        for y in 0..h {
            for x in 0..w {
                let t = x as f32 / (w - 1) as f32;
                let bg = 120.0 + 120.0 * t; // 120..240 strong shadow gradient
                let p = (y * w + x) as usize;
                buf[p * 3] = bg;
                buf[p * 3 + 1] = bg;
                buf[p * 3 + 2] = bg;
            }
        }
        // Draw dark staff-like horizontal strokes across the full width (including dark side)
        let mut pre_ink = 0usize;
        let x0 = (w as usize * 15) / 100;
        let x1 = (w as usize * 85) / 100;
        let y0 = (h as usize * 15) / 100;
        let y1 = (h as usize * 85) / 100;
        let mut stroke_mask = vec![false; (w * h) as usize];
        for y in (28..132).step_by(12) {
            for dy in 0..2u32 {
                let yy = y + dy;
                for x in 12..(w - 12) {
                    let p = (yy * w + x) as usize;
                    buf[p * 3] = 28.0;
                    buf[p * 3 + 1] = 26.0;
                    buf[p * 3 + 2] = 24.0;
                    stroke_mask[p] = true;
                    if (x as usize) >= x0
                        && (x as usize) < x1
                        && (yy as usize) >= y0
                        && (yy as usize) < y1
                    {
                        pre_ink += 1;
                    }
                }
            }
        }

        let mut tested_active = 0usize;
        for seed in 0..8u64 {
            let mut work = buf.clone();
            let (mode, _drop) = apply_archival_pdf_jbig2(&mut work, w, h, seed, 1.0, 1.0);
            if mode != "none" {
                tested_active += 1;
            }
            let mut surviving = 0usize;
            let mut interior_dark = 0usize;
            let interior_area = (x1 - x0) * (y1 - y0);
            for y in y0..y1 {
                for x in x0..x1 {
                    let p = y * w as usize + x;
                    let l = 0.299 * work[p * 3] + 0.587 * work[p * 3 + 1] + 0.114 * work[p * 3 + 2];
                    if l < 80.0 {
                        interior_dark += 1;
                        if stroke_mask[p] {
                            surviving += 1;
                        }
                    }
                }
            }
            let interior_ink_frac = interior_dark as f32 / interior_area as f32;
            assert!(
                surviving as f32 >= 0.40 * pre_ink as f32,
                "seed {seed} ({mode}): surviving={surviving} < 40% of pre_ink={pre_ink}"
            );
            assert!(
                interior_ink_frac < 0.25,
                "seed {seed} ({mode}): black-wall flood! interior_ink_frac={interior_ink_frac:.3} >= 0.25"
            );
        }
        assert!(
            tested_active > 0,
            "expected JBIG2/MRC to run actively on vignette gradient"
        );
    }

    #[test]
    fn low_page_fill_viewer_ui_and_binding_sliver_respect_bounds_and_determinism() {
        let img = synthetic_score(200, 200);

        // Low page-fill (55–80%)
        let mut seen_bgs = std::collections::HashSet::new();
        for seed in 0..16u64 {
            let mut cfg = DegradeConfig::default().with_seed(seed).with_strength(0.5);
            cfg.scale_min = 1.0;
            cfg.realism.low_page_fill_prob = 1.0;
            let res = degrade_image(img.clone(), &cfg).unwrap();
            assert!(
                (0.50..=0.83).contains(&res.params.low_page_fill_frac),
                "expected ~55–80% fill, got {}",
                res.params.low_page_fill_frac
            );
            seen_bgs.insert(res.params.low_page_fill_bg);
        }
        assert!(
            seen_bgs.len() >= 2,
            "expected multiple background scenes, got {seen_bgs:?}"
        );

        // Viewer UI chrome (content-safe outside notation)
        let mut cfg_ui = DegradeConfig::default().with_seed(7).with_strength(0.3);
        cfg_ui.scale_min = 1.0;
        DocumentProfile::OfficeScan.apply_to_config(&mut cfg_ui);
        cfg_ui.realism.viewer_ui_chrome_prob = 1.0;
        let u1 = degrade_image(img.clone(), &cfg_ui).unwrap();
        let u2 = degrade_image(img.clone(), &cfg_ui).unwrap();
        assert_eq!(u1.image.as_raw(), u2.image.as_raw());
        assert_ne!(u1.params.viewer_ui_style, "none");
        assert!(u1.params.viewer_ui_top_px > 0 || u1.params.viewer_ui_bottom_px > 0);

        // Opposite-page sliver (<=8% width) + spiral binding + library stamp
        let mut cfg_bind = DegradeConfig::default().with_seed(13).with_strength(0.4);
        cfg_bind.scale_min = 1.0;
        DocumentProfile::OfficeScan.apply_to_config(&mut cfg_bind);
        cfg_bind.realism.binding_sliver_stamp_prob = 1.0;
        let b1 = degrade_image(img.clone(), &cfg_bind).unwrap();
        let b2 = degrade_image(img, &cfg_bind).unwrap();
        assert_eq!(b1.image.as_raw(), b2.image.as_raw());
        assert!(b1.params.opposite_sliver_frac > 0.0 && b1.params.opposite_sliver_frac <= 0.08);
        assert!(b1.params.spiral_binding_coils >= 9);
        assert!(b1.params.library_stamp_present);
    }

    #[test]
    fn whatsapp_jpeg_tail_respects_bounds_and_override() {
        // Explicit override wins over WhatsApp tail.
        let (q_ov, trig_ov) = sample_whatsapp_jpeg_tail(85, Some(92), 42, 1.0);
        assert_eq!(q_ov, 85);
        assert!(!trig_ov);

        // When enabled at 5%, rate is ~5%, all triggered qualities in [40, 70], and q<65 <= ~3%.
        let n = 2000u64;
        let mut hits = 0u32;
        let mut lt65 = 0u32;
        for seed in 0..n {
            let (q, trig) = sample_whatsapp_jpeg_tail(82, None, seed, CAP_WHATSAPP_JPEG_TAIL);
            if trig {
                hits += 1;
                assert!((40..=70).contains(&q), "WhatsApp q out of [40,70]: {q}");
                if q < 65 {
                    lt65 += 1;
                }
            } else {
                assert_eq!(q, 82);
            }
        }
        let hit_rate = hits as f32 / n as f32;
        let lt65_rate = lt65 as f32 / n as f32;
        assert!(
            (0.03..=0.07).contains(&hit_rate),
            "expected ~5% WhatsApp tail rate, got {hit_rate:.4}"
        );
        assert!(
            lt65_rate <= 0.045,
            "expected q<65 rate near <=3%, got {lt65_rate:.4}"
        );
    }

    #[test]
    fn library_stamp_never_bleeds_into_content_bbox() {
        // Tight top/bottom quiet margins (18 px each) with content starting at y=22..h-22.
        let (w, h) = (320u32, 240u32);
        let mut params = DegradeParams {
            width: w,
            height: h,
            src_width: w,
            src_height: h,
            orig_width: w,
            orig_height: h,
            frame_mode: "inset".to_string(),
            frame_content_bbox: [24, 22, w - 25, h - 23],
            ..Default::default()
        };
        params.scale_x = 1.0;
        params.scale_y = 1.0;
        for seed in 0..32u64 {
            let mut buf = vec![240.0f32; (w * h * 3) as usize];
            let res = apply_binding_sliver_and_stamp(&mut buf, &params, seed, 1.0);
            assert!(res.library_stamp_present);
            // Every pixel inside the content bbox [24..=w-25, 22..=h-23] must stay untouched!
            for y in 22..=(h - 23) {
                for x in 24..=(w - 25) {
                    let idx = ((y * w + x) * 3) as usize;
                    assert_eq!(
                        &buf[idx..idx + 3],
                        &[240.0, 240.0, 240.0],
                        "seed {seed}: pixel ({x},{y}) inside content bbox was modified"
                    );
                }
            }
        }
    }

    #[test]
    fn crossing_safe_library_stamp_grazes_at_target_rate_and_preserves_contrast() {
        let (w, h) = (320u32, 240u32);
        let mut params = DegradeParams {
            width: w,
            height: h,
            src_width: w,
            src_height: h,
            orig_width: w,
            orig_height: h,
            frame_mode: "inset".to_string(),
            frame_content_bbox: [24, 30, w - 25, h - 31],
            ..Default::default()
        };
        params.scale_x = 1.0;
        params.scale_y = 1.0;

        let mut base = vec![240.0f32; (w * h * 3) as usize];
        // Put dark header/staff ink along y=34 inside content bbox.
        for x in 24..(w - 25) {
            let idx = ((34 * w + x) * 3) as usize;
            base[idx..idx + 3].copy_from_slice(&[20.0, 20.0, 20.0]);
        }

        let n = 120u64;
        let mut grazed = 0u32;
        for seed in 0..n {
            let mut buf = base.clone();
            let res = apply_binding_sliver_and_stamp_with_graze(&mut buf, &params, seed, 1.0, 0.30);
            assert!(res.library_stamp_present);
            if res.library_stamp_grazed {
                grazed += 1;
                // Because grazing stamp alpha <= 0.32, dark ink at y=34 must remain dark (luma < 100).
                for x in 24..(w - 25) {
                    let idx = ((34 * w + x) * 3) as usize;
                    let l = 0.299 * buf[idx] + 0.587 * buf[idx + 1] + 0.114 * buf[idx + 2];
                    assert!(
                        l < 100.0,
                        "seed {seed}: grazed stamp washed out dark ink at ({x},34): luma={l:.1}"
                    );
                }
            }
        }
        let graze_rate = grazed as f32 / n as f32;
        assert!(
            (0.20..=0.42).contains(&graze_rate),
            "expected ~30% stamp graze rate, got {graze_rate:.3} ({grazed}/{n})"
        );
    }

    #[test]
    fn viewer_ui_v10_adds_playhead_and_dark_sepia_themes_and_diagonal_watermark_is_safe() {
        let (w, h) = (200u32, 240u32);
        let mut params = DegradeParams {
            width: w,
            height: h,
            src_width: w,
            src_height: h,
            orig_width: w,
            orig_height: h,
            frame_mode: "inset".to_string(),
            frame_content_bbox: [24, 24, w - 25, h - 25],
            polarity: 1,
            ..Default::default()
        };
        params.scale_x = 1.0;
        params.scale_y = 1.0;

        let mut base = vec![244.0f32; (w * h * 3) as usize];
        for y in (40..200).step_by(12) {
            for x in 30..170 {
                let idx = ((y * w + x) * 3) as usize;
                base[idx..idx + 3].copy_from_slice(&[20.0, 20.0, 20.0]);
            }
        }

        // 1. V10 viewer UI: >= 30% playhead and >= 20% dark/sepia themes over 200 seeds.
        let n = 200u64;
        let (mut playheads, mut dark_or_sepia) = (0u32, 0u32);
        for seed in 0..n {
            let mut buf = base.clone();
            let ui = apply_viewer_ui_chrome_v10(&mut buf, &params, seed, 1.0, true);
            assert_ne!(ui.style, "none");
            if ui.playhead {
                playheads += 1;
            }
            if matches!(ui.theme.as_str(), "dark" | "sepia") {
                dark_or_sepia += 1;
            }
        }
        let ph_rate = playheads as f32 / n as f32;
        let ds_rate = dark_or_sepia as f32 / n as f32;
        assert!(ph_rate >= 0.30, "playhead rate {ph_rate:.3} < 30%");
        assert!(ds_rate >= 0.20, "dark/sepia theme rate {ds_rate:.3} < 20%");

        // 2. Diagonal geometric watermark: alpha <= 0.32, deterministic, residual ink contrast >= 25%.
        let mut a = base.clone();
        let mut b = base.clone();
        let aa = apply_diagonal_watermark(&mut a, w, h, 42, 1.0);
        let ab = apply_diagonal_watermark(&mut b, w, h, 42, 1.0);
        assert_eq!(aa, ab);
        assert_eq!(a, b);
        assert!(
            aa > 0.0 && aa <= 0.32,
            "watermark alpha {aa} out of (0, 0.32]"
        );
        assert_ne!(a, base);

        let orig_contrast = 244.0 - 20.0;
        for y in (40..200).step_by(12) {
            for x in (30..170).step_by(4) {
                let i_ink = ((y * w + x) * 3) as usize;
                let i_pap = (((y + 6) * w + x) * 3) as usize;
                let l_ink = 0.299 * a[i_ink] + 0.587 * a[i_ink + 1] + 0.114 * a[i_ink + 2];
                let l_pap = 0.299 * a[i_pap] + 0.587 * a[i_pap + 1] + 0.114 * a[i_pap + 2];
                assert!(
                    (l_pap - l_ink) >= 0.25 * orig_contrast,
                    "diagonal watermark reduced contrast below 25% at ({x},{y})"
                );
            }
        }
    }
}
