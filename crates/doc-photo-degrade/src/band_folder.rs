//! `VARIANCE.md v6.5` Tier-1 / Tier-2 Physical Band-Folder & Archival Scan Distractors.
//!
//! Implements five deterministic, notation-preserving physical distractors using
//! isolated per-distractor `ChaCha8Rng` streams (`file_seed ^ DOMAIN_TAG`) so
//! enabling any distractor never perturbs the RNG stream of any other stage:
//!
//! 1. **Spiral / comb-binding punch holes** (`left` or `top` edge, rounded-rect or
//!    circular comb perforations with inner depth shadow, strictly margin-safe).
//! 2. **Rubber library / band stamps** (translucent faded `red`, `blue`, or `purple`
//!    circular or rectangular seal stamp in margin or lightly overlapping staff;
//!    never opaque black).
//! 3. **2-up booklet fold crease** (subtle vertical or horizontal center-gutter
//!    crease shadow with bounded attenuation).
//! 4. **Faded purple ditto / spirit-duplicator copy tint** (low-probability archival
//!    band-folder ink/paper color profile shifting dark ink toward faded violet/magenta).
//! 5. **Photocopier-lid black margin border** (thin dark border strip along 1–2
//!    edges of a scan, strictly clamped to quiet margins).

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

// Isolated deterministic domain tags (never touch the main pipeline RNG stream).
const TAG_COMB_PUNCH: u64 = 0x5636_434F_4D42_5001;
const TAG_BAND_STAMP: u64 = 0x5636_4241_4E44_5302;
const TAG_BOOKLET_FOLD: u64 = 0x5636_424F_4F4B_4603;
const TAG_DITTO_COPY: u64 = 0x5636_4449_5454_4F04;
const TAG_COPIER_BORDER: u64 = 0x5636_434F_5049_4205;

const PAPER_LUM: f32 = 241.19;

/// Configuration for `VARIANCE.md v6.5` Tier-1 / Tier-2 physical band-folder
/// and archival scan distractors.
///
/// Default is [`BandFolderConfig::disabled`] so existing profiles remain 100%
/// bit-identical unless explicitly enabled (e.g. via [`crate::ProfileMix::VarianceV5`]
/// or [`BandFolderConfig::variance_v65`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BandFolderConfig {
    /// Master enable toggle for the v6.5 band-folder distractor pass.
    pub enabled: bool,
    /// Probability of rendering a regular row of spiral / comb-binding punch holes
    /// along the `left` or `top` quiet margin (`0.0..=1.0`).
    pub comb_punch_prob: f32,
    /// Probability of stamping a translucent faded red/blue/purple rubber library
    /// or band seal stamp (`0.0..=1.0`).
    pub band_stamp_prob: f32,
    /// Probability of applying a subtle vertical or horizontal 2-up booklet
    /// center-gutter fold crease shadow (`0.0..=1.0`).
    pub booklet_fold_prob: f32,
    /// Low-probability archival faded purple ditto / spirit-duplicator copy tint
    /// shifting dark ink toward faded violet/magenta (`0.0..=1.0`).
    pub ditto_copy_prob: f32,
    /// Probability of adding a thin photocopier-lid black margin border along
    /// 1–2 quiet edges of a scan (`0.0..=1.0`).
    pub copier_border_prob: f32,
}

impl Default for BandFolderConfig {
    fn default() -> Self {
        Self::disabled()
    }
}

impl BandFolderConfig {
    /// All band-folder distractors disabled (zero-op).
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            comb_punch_prob: 0.0,
            band_stamp_prob: 0.0,
            booklet_fold_prob: 0.0,
            ditto_copy_prob: 0.0,
            copier_border_prob: 0.0,
        }
    }

    /// Conservative `VARIANCE.md v6.5` defaults used by [`crate::ProfileMix::VarianceV5`].
    ///
    /// Probabilities are kept modest so distractors augment training diversity
    /// without overwhelming clean pages or degrading notation readability.
    pub const fn variance_v65() -> Self {
        Self {
            enabled: true,
            comb_punch_prob: 0.10,
            band_stamp_prob: 0.08,
            booklet_fold_prob: 0.12,
            ditto_copy_prob: 0.05,
            copier_border_prob: 0.10,
        }
    }
}

/// Recorded provenance parameters for `VARIANCE.md v6.5` physical band-folder
/// and archival scan distractors in [`crate::DegradeParams`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BandFolderParams {
    /// Spiral / comb-binding punch hole edge (`"none"`, `"left"`, `"top"`).
    #[serde(default = "default_none")]
    pub comb_punch_edge: String,
    /// Punch hole perforation shape (`"none"`, `"rounded_rect"`, `"circle"`).
    #[serde(default = "default_none")]
    pub comb_punch_shape: String,
    /// Number of punched comb/spiral perforations rendered (`0` = off).
    #[serde(default)]
    pub comb_punch_count: u32,
    /// Maximum margin inset in pixels used by the comb punch row (`0.0` = off).
    #[serde(default)]
    pub comb_punch_inset_px: f32,
    /// Whether a translucent rubber library / band stamp was applied.
    #[serde(default)]
    pub band_stamp_present: bool,
    /// Rubber stamp geometry (`"none"`, `"circle"`, `"rect"`).
    #[serde(default = "default_none")]
    pub band_stamp_shape: String,
    /// Rubber stamp ink color (`"none"`, `"red"`, `"blue"`, `"purple"`).
    #[serde(default = "default_none")]
    pub band_stamp_color: String,
    /// Effective rubber stamp base alpha (`0.0` = off, strictly translucent `<= 0.42`).
    #[serde(default)]
    pub band_stamp_alpha: f32,
    /// True when the rubber stamp lightly overlapped a staff/content edge (`alpha <= 0.30`).
    #[serde(default)]
    pub band_stamp_overlaps_staff: bool,
    /// 2-up booklet center-gutter fold crease axis (`"none"`, `"vertical"`, `"horizontal"`).
    #[serde(default = "default_none")]
    pub booklet_fold_axis: String,
    /// Normalized center-gutter position in `[0.0, 1.0]` (`0.0` = off).
    #[serde(default)]
    pub booklet_fold_pos: f32,
    /// Bounded center-gutter crease shadow strength (`0.0` = off).
    #[serde(default)]
    pub booklet_fold_strength: f32,
    /// Whether faded purple ditto / spirit-duplicator copy tint was applied.
    #[serde(default)]
    pub ditto_copy_present: bool,
    /// Ditto ink/paper tint blend strength (`0.0` = off).
    #[serde(default)]
    pub ditto_copy_strength: f32,
    /// Ditto violet↔magenta hue shift parameter in `[-1.0, 1.0]` (`0.0` = off).
    #[serde(default)]
    pub ditto_hue_shift: f32,
    /// Photocopier-lid black margin border edge bitmask (`1=left, 2=right, 4=top, 8=bottom`).
    #[serde(default)]
    pub copier_border_edges: u8,
    /// Maximum photocopier-lid black border width in pixels (`0` = off).
    #[serde(default)]
    pub copier_border_width_px: u32,
}

fn default_none() -> String {
    "none".to_string()
}

impl Default for BandFolderParams {
    fn default() -> Self {
        Self {
            comb_punch_edge: default_none(),
            comb_punch_shape: default_none(),
            comb_punch_count: 0,
            comb_punch_inset_px: 0.0,
            band_stamp_present: false,
            band_stamp_shape: default_none(),
            band_stamp_color: default_none(),
            band_stamp_alpha: 0.0,
            band_stamp_overlaps_staff: false,
            booklet_fold_axis: default_none(),
            booklet_fold_pos: 0.0,
            booklet_fold_strength: 0.0,
            ditto_copy_present: false,
            ditto_copy_strength: 0.0,
            ditto_hue_shift: 0.0,
            copier_border_edges: 0,
            copier_border_width_px: 0,
        }
    }
}

/// Runtime context passed into [`apply_band_folder_distractors`] to avoid
/// double-stacking mutually exclusive artifacts and enforce margin/ink guards.
#[derive(Debug, Clone, Copy)]
pub struct BandFolderContext {
    /// Available quiet margins `[left, top, right, bottom]` in output pixels.
    pub avail_margins: [u32; 4],
    /// Optional projected content bounding box `[x0, y0, x1, y1]` in output pixels.
    pub content_bbox: Option<[u32; 4]>,
    /// Underlying desk/backing RGB (`0..=255`) seen through punched comb holes.
    pub desk_rgb: [f32; 3],
    /// Global degradation strength (`0..=1`).
    pub strength: f32,
    /// True if another binding (spiral/wire-o/comb) is already active on this page.
    pub has_existing_binding: bool,
    /// True if an archival library stamp is already active on this page.
    pub has_existing_stamp: bool,
    /// True if ink degradation should be skipped (e.g. `CameraOnly`, `polarity == -1`,
    /// `phi_clean_anchor`, or an active Beer-Lambert chromatic ink).
    pub skip_ditto_tint: bool,
    /// True if flatbed scanner edge bars are already active on this page
    /// (or `copier_border` was already applied pre-framing in page space).
    pub has_existing_scanner_border: bool,
}

/// Apply all enabled `VARIANCE.md v6.5` Tier-1 / Tier-2 physical band-folder
/// and archival scan distractors onto an interleaved RGB `f32` buffer (`0..=255`).
pub fn apply_band_folder_distractors(
    buf: &mut [f32],
    w: u32,
    h: u32,
    file_seed: u64,
    cfg: &BandFolderConfig,
    ctx: &BandFolderContext,
) -> BandFolderParams {
    let mut out = BandFolderParams::default();
    if !cfg.enabled || w < 24 || h < 24 || buf.len() < (w as usize) * (h as usize) * 3 {
        return out;
    }

    // 1. Faded purple ditto / spirit-duplicator copy tint (ink + subtle paper cast).
    // Applied before edge borders & rubber stamps so the stamp & dark lid border keep their own hue.
    if !ctx.skip_ditto_tint && cfg.ditto_copy_prob > 0.0 {
        apply_ditto_copy_tint(
            buf,
            w,
            h,
            file_seed,
            cfg.ditto_copy_prob,
            ctx.strength,
            &mut out,
        );
    }

    // 2. 2-up booklet center-gutter fold crease shadow (vertical or horizontal).
    if cfg.booklet_fold_prob > 0.0 {
        apply_booklet_fold_crease(
            buf,
            w,
            h,
            file_seed,
            cfg.booklet_fold_prob,
            ctx.strength,
            &mut out,
        );
    }

    // 3. Rubber library / band stamp (translucent faded red/blue/purple, never opaque black).
    if !ctx.has_existing_stamp && cfg.band_stamp_prob > 0.0 {
        apply_rubber_band_stamp(
            buf,
            w,
            h,
            file_seed,
            cfg.band_stamp_prob,
            ctx.avail_margins,
            ctx.content_bbox,
            &mut out,
        );
    }

    // 4. Spiral / comb-binding punch holes along left OR top quiet margin.
    if !ctx.has_existing_binding && cfg.comb_punch_prob > 0.0 {
        apply_comb_punch_holes(
            buf,
            w,
            h,
            file_seed,
            cfg.comb_punch_prob,
            [ctx.avail_margins[0], ctx.avail_margins[1]],
            ctx.desk_rgb,
            &mut out,
        );
    }

    // 5. Photocopier-lid black margin border along 1–2 quiet edges.
    if !ctx.has_existing_scanner_border && cfg.copier_border_prob > 0.0 {
        let _ = apply_copier_lid_border(
            buf,
            w,
            h,
            file_seed,
            cfg.copier_border_prob,
            ctx.avail_margins,
            &mut out,
        );
    }

    out
}

/// 1. Spiral / comb-binding punch holes along `left` OR `top` quiet margin.
///
/// Renders a regular row of dark rounded-rect or circular comb perforations with
/// a subtle inner depth shadow and paper-cut rim, strictly inside `[0, inset_px)`.
#[allow(clippy::too_many_arguments)]
pub fn apply_comb_punch_holes(
    buf: &mut [f32],
    w: u32,
    h: u32,
    file_seed: u64,
    prob: f32,
    avail_lt: [u32; 2],
    desk_rgb: [f32; 3],
    out: &mut BandFolderParams,
) {
    let prob = prob.clamp(0.0, 1.0);
    if prob <= 0.0 || w < 24 || h < 24 || buf.len() < (w as usize) * (h as usize) * 3 {
        return;
    }
    let mut rng = ChaCha8Rng::seed_from_u64(file_seed ^ TAG_COMB_PUNCH);
    if rng.gen::<f32>() >= prob {
        return;
    }

    const MIN_MARGIN_PX: u32 = 6;
    // Bias left edge (75%) for BigBand spiral-bound folders, top edge (25%) for top-bound pads.
    let prefer_left = rng.gen::<f32>() < 0.75;
    let is_top = if prefer_left && avail_lt[0] >= MIN_MARGIN_PX {
        false
    } else if !prefer_left && avail_lt[1] >= MIN_MARGIN_PX {
        true
    } else if avail_lt[0] >= MIN_MARGIN_PX {
        false
    } else if avail_lt[1] >= MIN_MARGIN_PX {
        true
    } else {
        return;
    };

    let avail = if is_top { avail_lt[1] } else { avail_lt[0] };
    let min_dim = w.min(h) as f32;
    let span = if is_top { w as f32 } else { h as f32 };

    let want_inset = (min_dim * rng.gen_range(0.024..0.048)).clamp(MIN_MARGIN_PX as f32, 72.0);
    let inset_px = want_inset.min(avail as f32);
    let max_u = (inset_px.floor() as u32).min(if is_top { h } else { w });
    if max_u < MIN_MARGIN_PX {
        return;
    }

    let is_rounded_rect = rng.gen::<f32>() < 0.62;
    let n_holes = rng.gen_range(12u32..=22u32);
    let pitch = (span / (n_holes as f32 + 1.0)).max(6.0);

    let m = max_u as f32;
    let rx = (m * rng.gen_range(0.18..0.28)).clamp(1.2, (m * 0.34).max(1.2));
    let ry = if is_rounded_rect {
        (pitch * rng.gen_range(0.24..0.34)).clamp(rx * 1.25, pitch * 0.40)
    } else {
        (rx * rng.gen_range(0.95..1.12)).min(pitch * 0.34)
    };
    let hole_u = (m * rng.gen_range(0.46..0.64)).clamp(rx + 0.8, (m - rx - 0.8).max(rx + 0.8));

    // Dark perforation backing: mix desk_rgb toward deep folder shadow so holes read clearly
    // on both phone photos and flatbed scans.
    let hole_base = [
        (desk_rgb[0] * 0.42 + 14.0).clamp(12.0, 56.0),
        (desk_rgb[1] * 0.42 + 14.0).clamp(12.0, 56.0),
        (desk_rgb[2] * 0.42 + 16.0).clamp(14.0, 62.0),
    ];

    let dim_v = if is_top { w } else { h };
    let mut rendered_holes = 0u32;

    for hi in 0..n_holes {
        let vc = (hi as f32 + 1.0) * pitch;
        if vc + ry + 2.0 >= dim_v as f32 || vc - ry - 2.0 < 0.0 {
            continue;
        }
        rendered_holes += 1;
        let v0 = ((vc - ry - 2.5).floor().max(0.0)) as u32;
        let v1 = ((vc + ry + 2.5).ceil() as u32).min(dim_v.saturating_sub(1));
        let u0 = ((hole_u - rx - 2.5).floor().max(0.0)) as u32;
        let u1 = ((hole_u + rx + 2.5).ceil() as u32).min(max_u.saturating_sub(1));

        for v_i in v0..=v1 {
            let dv = (v_i as f32 + 0.5) - vc;
            for u_i in u0..=u1 {
                let du = (u_i as f32 + 0.5) - hole_u;
                let d_hole = if is_rounded_rect {
                    // Signed rounded-rectangle normalized distance.
                    let inner_x = rx * 0.68;
                    let inner_y = ry * 0.74;
                    let ax = du.abs();
                    let ay = dv.abs();
                    if ax <= inner_x && ay <= inner_y {
                        (ax / rx).max(ay / ry)
                    } else {
                        let qx = (ax - inner_x).max(0.0) / (rx - inner_x).max(0.4);
                        let qy = (ay - inner_y).max(0.0) / (ry - inner_y).max(0.4);
                        1.0 + (qx.hypot(qy) - 1.0) * 0.30
                    }
                } else {
                    (du / rx).hypot(dv / ry)
                };

                let (px, py) = if is_top { (v_i, u_i) } else { (u_i, v_i) };
                let idx = ((py * w + px) * 3) as usize;

                if d_hole <= 1.08 {
                    let aa = ((1.08 - d_hole) / 0.16).clamp(0.0, 1.0);
                    // Subtle inner crescent shadow from paper thickness.
                    let sh_u = ((du + rx * 0.32) / rx).clamp(-1.0, 1.0);
                    let sh_v = ((dv + ry * 0.24) / ry).clamp(-1.0, 1.0);
                    let inner_sh = (0.48
                        + 0.36 * (1.0 - (sh_u * sh_u + sh_v * sh_v).sqrt().min(1.0)))
                    .clamp(0.42, 0.86);
                    for c in 0..3 {
                        let col = (hole_base[c] * inner_sh).clamp(0.0, 255.0);
                        buf[idx + c] = (buf[idx + c] * (1.0 - aa) + col * aa).clamp(0.0, 255.0);
                    }
                } else if d_hole <= 1.34 {
                    // Subtle paper-cut bevel rim around perforation.
                    let rim_t = 1.0 - (d_hole - 1.08) / 0.26;
                    let rim_delta = if du + dv < 0.0 {
                        -12.0 * rim_t
                    } else {
                        10.0 * rim_t
                    };
                    for c in 0..3 {
                        buf[idx + c] = (buf[idx + c] + rim_delta).clamp(0.0, 255.0);
                    }
                }
            }
        }
    }

    if rendered_holes > 0 {
        out.comb_punch_edge = if is_top { "top" } else { "left" }.to_string();
        out.comb_punch_shape = if is_rounded_rect {
            "rounded_rect"
        } else {
            "circle"
        }
        .to_string();
        out.comb_punch_count = rendered_holes;
        out.comb_punch_inset_px = max_u as f32;
    }
}

/// 2. Rubber library / band stamp (translucent faded red/blue/purple circular
///    or rectangular seal stamp in margin or lightly overlapping staff; never opaque black).
#[allow(clippy::too_many_arguments)]
pub fn apply_rubber_band_stamp(
    buf: &mut [f32],
    w: u32,
    h: u32,
    file_seed: u64,
    prob: f32,
    avail_margins: [u32; 4],
    content_bbox: Option<[u32; 4]>,
    out: &mut BandFolderParams,
) {
    let prob = prob.clamp(0.0, 1.0);
    if prob <= 0.0 || w < 32 || h < 32 || buf.len() < (w as usize) * (h as usize) * 3 {
        return;
    }
    let mut rng = ChaCha8Rng::seed_from_u64(file_seed ^ TAG_BAND_STAMP);
    if rng.gen::<f32>() >= prob {
        return;
    }

    let is_circle = rng.gen_bool(0.55);
    // Strictly faded chromatic stamp inks — NEVER opaque black.
    const PALETTE: [(&str, [f32; 3]); 3] = [
        ("red", [166.0, 46.0, 50.0]),
        ("blue", [44.0, 72.0, 152.0]),
        ("purple", [108.0, 48.0, 142.0]),
    ];
    let (color_name, ink_col) = PALETTE[rng.gen_range(0..PALETTE.len())];

    let min_dim = w.min(h) as f32;
    let stamp_r = (min_dim * rng.gen_range(0.036..0.064)).clamp(7.0, 62.0);

    let avail_top = avail_margins[1];
    let avail_bot = avail_margins[3];
    let want_overlap = content_bbox.is_some() && rng.gen::<f32>() < 0.35;
    let place_top = avail_top >= avail_bot;
    let avail_v = if place_top { avail_top } else { avail_bot };

    let overlaps_staff = want_overlap || avail_v < 12;
    if overlaps_staff && content_bbox.is_none() && avail_v < 10 {
        return;
    }

    let (mut rx, mut ry) = if is_circle {
        (stamp_r, stamp_r)
    } else {
        let h_r = (stamp_r * 0.72).max(5.5);
        let w_r = (h_r * rng.gen_range(1.45..1.95)).min(w as f32 * 0.16);
        (w_r, h_r)
    };

    let ang = rng.gen_range(-0.22..0.22f32);
    let (ca, sa) = (ang.cos(), ang.sin());

    if !overlaps_staff {
        let max_half_v = (avail_v as f32 * 0.48).max(4.0);
        let rot_half_v = rx * sa.abs() + ry * ca.abs();
        if rot_half_v > max_half_v && rot_half_v > 0.0 {
            let scale = max_half_v / rot_half_v;
            rx *= scale;
            ry *= scale;
        }
    }
    if rx < 4.0 || ry < 4.0 {
        return;
    }

    let eff_half_v = rx * sa.abs() + ry * ca.abs();
    let eff_half_h = rx * ca.abs() + ry * sa.abs();

    let (cx, cy) = if overlaps_staff {
        if let Some([bx0, by0, bx1, by1]) = content_bbox {
            let top_edge = rng.gen_bool(0.65);
            let cy_raw = if top_edge {
                by0 as f32 + eff_half_v * rng.gen_range(0.15..0.55)
            } else {
                by1 as f32 - eff_half_v * rng.gen_range(0.15..0.55)
            };
            let cx_lo = (bx0 as f32 + eff_half_h).min(w as f32 * 0.45);
            let cx_hi = (bx1 as f32 - eff_half_h)
                .max(cx_lo + 1.0)
                .min(w as f32 - eff_half_h - 2.0);
            let cx_val = if cx_hi > cx_lo {
                rng.gen_range(cx_lo..cx_hi)
            } else {
                w as f32 * 0.5
            };
            (
                cx_val.clamp(
                    eff_half_h + 1.0,
                    (w as f32 - eff_half_h - 1.0).max(eff_half_h + 1.0),
                ),
                cy_raw.clamp(
                    eff_half_v + 1.0,
                    (h as f32 - eff_half_v - 1.0).max(eff_half_v + 1.0),
                ),
            )
        } else {
            (
                w as f32 * rng.gen_range(0.2..0.8),
                h as f32 * rng.gen_range(0.12..0.22),
            )
        }
    } else {
        let cy_val = if place_top {
            (eff_half_v + 1.5).min((avail_top as f32 - eff_half_v).max(eff_half_v))
        } else {
            (h as f32 - 1.5 - eff_half_v)
                .max((h as f32 - avail_bot as f32 + eff_half_v).min(h as f32 - 1.5 - eff_half_v))
        };
        let cx_lo = (eff_half_h + 6.0).min(w as f32 * 0.45);
        let cx_hi = (w as f32 - eff_half_h - 6.0).max(w as f32 * 0.55);
        let cx_val = rng.gen_range(cx_lo..cx_hi.max(cx_lo + 1.0));
        (cx_val, cy_val)
    };

    // Translucent alpha: <= 0.30 when overlapping staff so notation stays high-contrast;
    // <= 0.42 in quiet margin.
    let alpha_base = if overlaps_staff {
        rng.gen_range(0.16..=0.30f32)
    } else {
        rng.gen_range(0.24..=0.42f32)
    };

    let x0 = (cx - eff_half_h - 2.0).max(0.0) as u32;
    let x1 = ((cx + eff_half_h + 2.0).ceil() as u32).min(w.saturating_sub(1));
    let (y_min, y_max) = if overlaps_staff {
        (0u32, h.saturating_sub(1))
    } else if place_top {
        (0u32, avail_top.saturating_sub(1).min(h.saturating_sub(1)))
    } else {
        (h.saturating_sub(avail_bot), h.saturating_sub(1))
    };
    let y0 = ((cy - eff_half_v - 2.0).max(0.0) as u32).max(y_min);
    let y1 = ((cy + eff_half_v + 2.0).ceil() as u32).min(y_max);

    if x0 > x1 || y0 > y1 {
        return;
    }

    let seed32 = (file_seed as u32) ^ 0x57A1_B4D1;
    for y in y0..=y1 {
        let dy = y as f32 - cy;
        for x in x0..=x1 {
            let dx = x as f32 - cx;
            let lx = dx * ca + dy * sa;
            let ly = -dx * sa + dy * ca;
            let on_stamp = if is_circle {
                let r = (lx / rx).hypot(ly / ry);
                let outer_ring = (r - 1.0).abs() < 0.085;
                let inner_ring = (r - 0.76).abs() < 0.055;
                // Two horizontal banner bars + decorative ticks between rings (zero OCR text).
                let center_bars =
                    r < 0.66 && ((ly / ry - 0.18).abs() < 0.075 || (ly / ry + 0.18).abs() < 0.075);
                let spoke_ring = r > 0.79 && r < 0.94 && {
                    let theta = ly.atan2(lx);
                    ((theta * 12.0).sin().abs()) > 0.86
                };
                outer_ring || inner_ring || center_bars || spoke_ring
            } else {
                let ax = (lx / rx).abs();
                let ay = (ly / ry).abs();
                let in_outer = ax <= 1.0 && ay <= 1.0;
                let outer_box = in_outer && (ax > 0.90 || ay > 0.84);
                let inner_box = ax <= 0.82 && ay <= 0.74 && (ax > 0.76 || ay > 0.66);
                let rule_bars =
                    ax < 0.68 && ((ay - 0.24).abs() < 0.075 || (ay + 0.24).abs() < 0.075);
                outer_box || inner_box || rule_bars
            };

            if on_stamp {
                // Uneven rubber-pad ink transfer micro-texture (hash-deterministic).
                let h_u = ((x.wrapping_mul(1103515245) ^ y.wrapping_mul(2654435761) ^ seed32)
                    >> 16)
                    & 255;
                let tex = 0.55 + 0.45 * (h_u as f32 / 255.0);
                let a = (alpha_base * tex).min(if overlaps_staff { 0.30 } else { 0.42 });
                let idx = ((y * w + x) * 3) as usize;
                for c in 0..3 {
                    buf[idx + c] = (buf[idx + c] * (1.0 - a) + ink_col[c] * a).clamp(0.0, 255.0);
                }
            }
        }
    }

    out.band_stamp_present = true;
    out.band_stamp_shape = if is_circle { "circle" } else { "rect" }.to_string();
    out.band_stamp_color = color_name.to_string();
    out.band_stamp_alpha = alpha_base;
    out.band_stamp_overlaps_staff = overlaps_staff;
}

/// 3. 2-up booklet fold crease (subtle vertical or horizontal center-gutter crease shadow).
///
/// Strictly bounded attenuation (`<= 24%` peak darkening) so notation crossing the
/// center gutter stays fully readable.
pub fn apply_booklet_fold_crease(
    buf: &mut [f32],
    w: u32,
    h: u32,
    file_seed: u64,
    prob: f32,
    strength: f32,
    out: &mut BandFolderParams,
) {
    let prob = prob.clamp(0.0, 1.0);
    let s = strength.clamp(0.25, 1.0);
    if prob <= 0.0 || w < 24 || h < 24 || buf.len() < (w as usize) * (h as usize) * 3 {
        return;
    }
    let mut rng = ChaCha8Rng::seed_from_u64(file_seed ^ TAG_BOOKLET_FOLD);
    if rng.gen::<f32>() >= prob {
        return;
    }

    // 72% vertical center gutter (2-up folded band booklet), 28% horizontal half-fold.
    let is_vertical = rng.gen::<f32>() < 0.72;
    let pos = rng.gen_range(0.475..0.525f32);
    let fold_str = rng.gen_range(0.14..0.30f32) * s;
    let phase = rng.gen_range(0.0..std::f32::consts::TAU);
    let sign = if rng.gen_bool(0.5) { 1.0f32 } else { -1.0f32 };

    let min_dim = w.min(h) as f32;
    let valley_w = (min_dim * rng.gen_range(0.004..0.009)).clamp(1.4, 8.0);
    let shade_w = (min_dim * rng.gen_range(0.022..0.048)).clamp(5.0, 44.0);
    let lim = (shade_w * 1.15).max(valley_w * 3.5);

    if is_vertical {
        let cx = pos * w as f32;
        let x0 = (cx - lim - 2.0).floor().max(0.0) as u32;
        let x1 = ((cx + lim + 2.0).ceil() as u32).min(w.saturating_sub(1));
        for y in 0..h {
            let fy = y as f32;
            let wobble =
                (0.65 * (fy * 0.022 + phase).sin() + 0.35 * (fy * 0.071 + phase).sin()) * 0.85;
            for x in x0..=x1 {
                let d = (x as f32 - cx + wobble) * sign;
                let av = d.abs();
                if av > lim {
                    continue;
                }
                let gutter = (-((d / valley_w).powi(2))).exp();
                let soft_sh = if d < 0.0 && av < shade_w {
                    let t = 1.0 - av / shade_w;
                    0.14 * fold_str * t * t
                } else {
                    0.0
                };
                let ridge = (-(((d - valley_w * 1.25) / (valley_w * 0.9)).powi(2))).exp();
                // Peak darkening strictly capped <= 0.24 so notation remains readable.
                let mult = (1.0 - (0.68 * fold_str * gutter + soft_sh).min(0.24)).max(0.76);
                let hi = (10.0 * fold_str * ridge).min(6.0);
                let idx = ((y * w + x) * 3) as usize;
                for c in 0..3 {
                    buf[idx + c] = (buf[idx + c] * mult + hi).clamp(0.0, 255.0);
                }
            }
        }
    } else {
        let cy = pos * h as f32;
        let y0 = (cy - lim - 2.0).floor().max(0.0) as u32;
        let y1 = ((cy + lim + 2.0).ceil() as u32).min(h.saturating_sub(1));
        let wobbles: Vec<f32> = (0..w)
            .map(|x| {
                let fx = x as f32;
                (0.65 * (fx * 0.022 + phase).sin() + 0.35 * (fx * 0.071 + phase).sin()) * 0.85
            })
            .collect();
        for y in y0..=y1 {
            let fy = y as f32;
            for (x, &wobble) in wobbles.iter().enumerate() {
                let d = (fy - cy + wobble) * sign;
                let av = d.abs();
                if av > lim {
                    continue;
                }
                let gutter = (-((d / valley_w).powi(2))).exp();
                let soft_sh = if d < 0.0 && av < shade_w {
                    let t = 1.0 - av / shade_w;
                    0.14 * fold_str * t * t
                } else {
                    0.0
                };
                let ridge = (-(((d - valley_w * 1.25) / (valley_w * 0.9)).powi(2))).exp();
                let mult = (1.0 - (0.68 * fold_str * gutter + soft_sh).min(0.24)).max(0.76);
                let hi = (10.0 * fold_str * ridge).min(6.0);
                let idx = (y as usize * w as usize + x) * 3;
                for c in 0..3 {
                    buf[idx + c] = (buf[idx + c] * mult + hi).clamp(0.0, 255.0);
                }
            }
        }
    }

    out.booklet_fold_axis = if is_vertical {
        "vertical"
    } else {
        "horizontal"
    }
    .to_string();
    out.booklet_fold_pos = pos;
    out.booklet_fold_strength = fold_str;
}

/// 4. Faded purple ditto / spirit-duplicator copy tint.
///
/// Shifts dark/black ink toward faded violet/magenta (classic methyl-violet
/// spirit-duplicator band parts) with a subtle warm-lavender paper cast, while
/// keeping ink-vs-paper contrast crisp and readable.
pub fn apply_ditto_copy_tint(
    buf: &mut [f32],
    w: u32,
    h: u32,
    file_seed: u64,
    prob: f32,
    strength: f32,
    out: &mut BandFolderParams,
) {
    let prob = prob.clamp(0.0, 1.0);
    let s = strength.clamp(0.25, 1.0);
    if prob <= 0.0 || w < 8 || h < 8 || buf.len() < (w as usize) * (h as usize) * 3 {
        return;
    }
    let mut rng = ChaCha8Rng::seed_from_u64(file_seed ^ TAG_DITTO_COPY);
    if rng.gen::<f32>() >= prob {
        return;
    }

    let tint_str = (rng.gen_range(0.55..0.85f32) * (0.65 + 0.35 * s)).clamp(0.45, 0.88);
    // hue_shift in [-1, 1]: negative leans cooler indigo-violet, positive leans warmer magenta-purple.
    let hue_shift = rng.gen_range(-1.0..1.0f32);
    let fade_lift = rng.gen_range(0.08..0.22f32);

    // Target full-density ditto ink RGB (faded violet/magenta, never black).
    let target_ink = [
        (108.0 + 26.0 * hue_shift).clamp(80.0, 140.0),
        (56.0 - 6.0 * hue_shift).clamp(46.0, 68.0),
        (164.0 - 14.0 * hue_shift).clamp(142.0, 184.0),
    ];
    // Subtle archival spirit-duplicator paper cast (tiny cool-lavender shift).
    let paper_shift = [1.5 * tint_str, -2.5 * tint_str, 3.5 * tint_str];

    for px in buf.as_chunks_mut::<3>().0 {
        let l = 0.299 * px[0] + 0.587 * px[1] + 0.114 * px[2];
        let d = ((PAPER_LUM - l) / PAPER_LUM).clamp(0.0, 1.0);
        if d > 0.04 {
            // Effective ink density with mild spirit-duplicator fade.
            let d_eff = (d * (1.0 - fade_lift)).clamp(0.0, 1.0);
            let paper_ref = [
                (px[0] + paper_shift[0]).clamp(0.0, 255.0),
                (px[1] + paper_shift[1]).clamp(0.0, 255.0),
                (px[2] + paper_shift[2]).clamp(0.0, 255.0),
            ];
            for c in 0..3 {
                let ditto_c = paper_ref[c] * (1.0 - d_eff) + target_ink[c] * d_eff;
                px[c] = (px[c] * (1.0 - tint_str) + ditto_c * tint_str).clamp(0.0, 255.0);
            }
        } else {
            for c in 0..3 {
                px[c] = (px[c] + paper_shift[c]).clamp(0.0, 255.0);
            }
        }
    }

    out.ditto_copy_present = true;
    out.ditto_copy_strength = tint_str;
    out.ditto_hue_shift = hue_shift;
}

/// 5. Photocopier-lid black margin border along 1–2 quiet edges of a scan.
///
/// Strictly clamped to `avail_margins` (`[left, top, right, bottom]`) so notation
/// is never occluded. Returns applied per-edge border widths `[left, top, right, bottom]`.
pub fn apply_copier_lid_border(
    buf: &mut [f32],
    w: u32,
    h: u32,
    file_seed: u64,
    prob: f32,
    avail_margins: [u32; 4],
    out: &mut BandFolderParams,
) -> [u32; 4] {
    let prob = prob.clamp(0.0, 1.0);
    if prob <= 0.0 || w < 24 || h < 24 || buf.len() < (w as usize) * (h as usize) * 3 {
        return [0; 4];
    }
    let mut rng = ChaCha8Rng::seed_from_u64(file_seed ^ TAG_COPIER_BORDER);
    if rng.gen::<f32>() >= prob {
        return [0; 4];
    }

    let (wsz, hsz) = (w as usize, h as usize);
    let min_dim = w.min(h) as f32;
    let bar_w = ((min_dim * rng.gen_range(0.008..0.022)).round() as usize).clamp(2, 20);
    let dark_lvl = rng.gen_range(10.0..30.0f32);

    // Choose 1 or 2 distinct edges (`1=left, 2=right, 4=top, 8=bottom`).
    let n_edges = if rng.gen::<f32>() < 0.55 { 2 } else { 1 };
    let all_edges = [1u8, 2, 4, 8];
    let first = all_edges[rng.gen_range(0..4)];
    let mut edge_mask = first;
    if n_edges == 2 {
        let mut second = all_edges[rng.gen_range(0..4)];
        if second == first {
            second = all_edges[(all_edges.iter().position(|&e| e == first).unwrap_or(0) + 1) % 4];
        }
        edge_mask |= second;
    }

    let seed32 = (file_seed as u32) ^ 0xC091_E801;
    let blend_edge = |buf: &mut [f32], x: usize, y: usize, dist: usize, bw: usize| {
        let falloff = (bw / 3).max(2) as f32;
        let t = ((bw.saturating_sub(dist)) as f32 / falloff).clamp(0.0, 1.0);
        let a = t * t * (3.0 - 2.0 * t);
        let grain =
            (((x.wrapping_mul(37) ^ y.wrapping_mul(17) ^ seed32 as usize) & 15) as f32 - 7.5) * 0.8;
        let target = (dark_lvl + grain).clamp(4.0, 44.0);
        let idx = (y * wsz + x) * 3;
        for c in 0..3 {
            buf[idx + c] = (buf[idx + c] * (1.0 - a) + target * a).clamp(0.0, 255.0);
        }
    };

    let mut applied_mask = 0u8;
    let mut max_applied_w = 0usize;
    let mut edge_widths = [0u32; 4];

    if (edge_mask & 1) != 0 {
        let bw = bar_w.min(wsz).min(avail_margins[0] as usize);
        if bw >= 2 {
            applied_mask |= 1;
            max_applied_w = max_applied_w.max(bw);
            edge_widths[0] = bw as u32;
            for y in 0..hsz {
                for x in 0..bw {
                    blend_edge(buf, x, y, x, bw);
                }
            }
        }
    }
    if (edge_mask & 2) != 0 {
        let bw = bar_w.min(wsz).min(avail_margins[2] as usize);
        if bw >= 2 {
            applied_mask |= 2;
            max_applied_w = max_applied_w.max(bw);
            edge_widths[2] = bw as u32;
            for y in 0..hsz {
                for d in 0..bw {
                    blend_edge(buf, wsz - 1 - d, y, d, bw);
                }
            }
        }
    }
    if (edge_mask & 4) != 0 {
        let bw = bar_w.min(hsz).min(avail_margins[1] as usize);
        if bw >= 2 {
            applied_mask |= 4;
            max_applied_w = max_applied_w.max(bw);
            edge_widths[1] = bw as u32;
            for y in 0..bw {
                for x in 0..wsz {
                    blend_edge(buf, x, y, y, bw);
                }
            }
        }
    }
    if (edge_mask & 8) != 0 {
        let bw = bar_w.min(hsz).min(avail_margins[3] as usize);
        if bw >= 2 {
            applied_mask |= 8;
            max_applied_w = max_applied_w.max(bw);
            edge_widths[3] = bw as u32;
            for d in 0..bw {
                let y = hsz - 1 - d;
                for x in 0..wsz {
                    blend_edge(buf, x, y, d, bw);
                }
            }
        }
    }

    out.copier_border_edges = applied_mask;
    out.copier_border_width_px = max_applied_w as u32;
    edge_widths
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_sheet_buf(w: u32, h: u32) -> Vec<f32> {
        let mut buf = vec![245.0f32; (w as usize) * (h as usize) * 3];
        // Draw dark horizontal staff lines inside the interior [24..w-24, 24..h-24].
        for &sy in &[40u32, 46, 52, 58, 64, 96, 102, 108, 114, 120] {
            if sy < h.saturating_sub(24) {
                for x in 24..w.saturating_sub(24) {
                    let i = ((sy * w + x) * 3) as usize;
                    buf[i] = 22.0;
                    buf[i + 1] = 22.0;
                    buf[i + 2] = 24.0;
                }
            }
        }
        buf
    }

    fn base_ctx(w: u32, h: u32) -> BandFolderContext {
        BandFolderContext {
            avail_margins: [20, 20, 20, 20],
            content_bbox: Some([24, 24, w - 24, h - 24]),
            desk_rgb: [48.0, 44.0, 40.0],
            strength: 0.7,
            has_existing_binding: false,
            has_existing_stamp: false,
            skip_ditto_tint: false,
            has_existing_scanner_border: false,
        }
    }

    #[test]
    fn comb_punch_holes_deterministic_margin_safe_and_covers_edges_and_shapes() {
        let (w, h) = (160, 180);
        let orig = synthetic_sheet_buf(w, h);
        let ctx = base_ctx(w, h);
        let cfg = BandFolderConfig {
            enabled: true,
            comb_punch_prob: 1.0,
            ..BandFolderConfig::disabled()
        };

        // Determinism check.
        let mut a = orig.clone();
        let mut b = orig.clone();
        let pa = apply_band_folder_distractors(&mut a, w, h, 12345, &cfg, &ctx);
        let pb = apply_band_folder_distractors(&mut b, w, h, 12345, &cfg, &ctx);
        assert_eq!(a, b);
        assert_eq!(pa, pb);
        assert!(pa.comb_punch_count >= 10);

        let mut seen_left = false;
        let mut seen_top = false;
        let mut seen_rect = false;
        let mut seen_circle = false;

        for seed in 1u64..40 {
            let mut buf = orig.clone();
            let p = apply_band_folder_distractors(&mut buf, w, h, seed, &cfg, &ctx);
            assert!(p.comb_punch_count > 0);
            assert!(p.comb_punch_inset_px <= 20.0);
            match p.comb_punch_edge.as_str() {
                "left" => seen_left = true,
                "top" => seen_top = true,
                other => panic!("unexpected comb_punch_edge: {other}"),
            }
            match p.comb_punch_shape.as_str() {
                "rounded_rect" => seen_rect = true,
                "circle" => seen_circle = true,
                other => panic!("unexpected comb_punch_shape: {other}"),
            }
            // Strict margin safety: zero pixels modified inside content bbox [24..w-24, 24..h-24].
            for y in 24..(h - 24) {
                for x in 24..(w - 24) {
                    let i = ((y * w + x) * 3) as usize;
                    assert_eq!(
                        &buf[i..i + 3],
                        &orig[i..i + 3],
                        "comb punch touched content interior at ({x},{y}) for seed {seed}"
                    );
                }
            }
        }
        assert!(seen_left && seen_top, "must cover both left and top edges");
        assert!(
            seen_rect && seen_circle,
            "must cover both rounded_rect and circle shapes"
        );
    }

    #[test]
    fn rubber_band_stamp_translucent_chromatic_deterministic_and_covers_variants() {
        let (w, h) = (180, 200);
        let orig = synthetic_sheet_buf(w, h);
        let ctx = base_ctx(w, h);
        let cfg = BandFolderConfig {
            enabled: true,
            band_stamp_prob: 1.0,
            ..BandFolderConfig::disabled()
        };

        let mut a = orig.clone();
        let mut b = orig.clone();
        let pa = apply_band_folder_distractors(&mut a, w, h, 777, &cfg, &ctx);
        let pb = apply_band_folder_distractors(&mut b, w, h, 777, &cfg, &ctx);
        assert_eq!(a, b);
        assert_eq!(pa, pb);
        assert!(pa.band_stamp_present);

        let mut seen_circle = false;
        let mut seen_rect = false;
        let mut seen_red = false;
        let mut seen_blue = false;
        let mut seen_purple = false;
        let mut seen_overlap = false;
        let mut seen_margin = false;

        for seed in 1u64..80 {
            let mut buf = orig.clone();
            let p = apply_band_folder_distractors(&mut buf, w, h, seed, &cfg, &ctx);
            assert!(p.band_stamp_present);
            if p.band_stamp_overlaps_staff {
                seen_overlap = true;
                assert!(
                    p.band_stamp_alpha <= 0.30 + 1e-5,
                    "overlapping stamp alpha must stay <= 0.30, got {}",
                    p.band_stamp_alpha
                );
            } else {
                seen_margin = true;
                assert!(p.band_stamp_alpha <= 0.42 + 1e-5);
            }
            match p.band_stamp_shape.as_str() {
                "circle" => seen_circle = true,
                "rect" => seen_rect = true,
                other => panic!("unexpected stamp shape: {other}"),
            }
            match p.band_stamp_color.as_str() {
                "red" => seen_red = true,
                "blue" => seen_blue = true,
                "purple" => seen_purple = true,
                other => panic!("unexpected stamp color: {other}"),
            }
            // Verify no pixel was turned opaque black by the stamp on paper background.
            let mut changed = 0usize;
            for (o, n) in orig.as_chunks::<3>().0.iter().zip(buf.as_chunks::<3>().0) {
                let diff = (o[0] - n[0]).abs() + (o[1] - n[1]).abs() + (o[2] - n[2]).abs();
                if diff > 1.0 {
                    changed += 1;
                    // On paper pixels (luma > 200), a translucent chromatic stamp never drops
                    // luminance below 135 (far from opaque black).
                    if o[0] > 200.0 && o[1] > 200.0 && o[2] > 200.0 {
                        let luma = 0.299 * n[0] + 0.587 * n[1] + 0.114 * n[2];
                        assert!(
                            luma > 135.0,
                            "stamp too dark/opaque on paper (luma={luma:.1}, seed={seed})"
                        );
                    }
                }
            }
            assert!(
                changed > 0,
                "stamp must visibly modify pixels (seed={seed})"
            );
        }
        assert!(seen_circle && seen_rect);
        assert!(seen_red && seen_blue && seen_purple);
        assert!(seen_overlap && seen_margin);
    }

    #[test]
    fn booklet_fold_crease_deterministic_bounded_and_covers_both_axes() {
        let (w, h) = (160, 160);
        let orig = synthetic_sheet_buf(w, h);
        let ctx = base_ctx(w, h);
        let cfg = BandFolderConfig {
            enabled: true,
            booklet_fold_prob: 1.0,
            ..BandFolderConfig::disabled()
        };

        let mut a = orig.clone();
        let mut b = orig.clone();
        let pa = apply_band_folder_distractors(&mut a, w, h, 2026, &cfg, &ctx);
        let pb = apply_band_folder_distractors(&mut b, w, h, 2026, &cfg, &ctx);
        assert_eq!(a, b);
        assert_eq!(pa, pb);

        let mut seen_v = false;
        let mut seen_h = false;
        for seed in 1u64..40 {
            let mut buf = orig.clone();
            let p = apply_band_folder_distractors(&mut buf, w, h, seed, &cfg, &ctx);
            assert!((0.47..=0.53).contains(&p.booklet_fold_pos));
            assert!(p.booklet_fold_strength > 0.0 && p.booklet_fold_strength <= 0.35);
            match p.booklet_fold_axis.as_str() {
                "vertical" => seen_v = true,
                "horizontal" => seen_h = true,
                other => panic!("unexpected booklet_fold_axis: {other}"),
            }
            let mut max_drop = 0.0f32;
            let mut changed = 0usize;
            for (&o, &n) in orig.iter().zip(buf.iter()) {
                let delta = o - n;
                if delta.abs() > 0.5 {
                    changed += 1;
                }
                if delta > max_drop {
                    max_drop = delta;
                }
            }
            assert!(changed > 0);
            // Bounded impact: peak darkening <= 24% of 245 (~59) + small margin.
            assert!(
                max_drop <= 62.0,
                "booklet fold crease darkening too strong: {max_drop:.1}"
            );
        }
        assert!(seen_v && seen_h);
    }

    #[test]
    fn ditto_copy_tint_shifts_black_ink_to_violet_magenta_and_respects_skip_guard() {
        let (w, h) = (128, 128);
        let orig = synthetic_sheet_buf(w, h);
        let mut ctx = base_ctx(w, h);
        let cfg = BandFolderConfig {
            enabled: true,
            ditto_copy_prob: 1.0,
            ..BandFolderConfig::disabled()
        };

        // Determinism + chromatic violet/magenta check on ink pixels.
        let mut a = orig.clone();
        let mut b = orig.clone();
        let pa = apply_band_folder_distractors(&mut a, w, h, 555, &cfg, &ctx);
        let pb = apply_band_folder_distractors(&mut b, w, h, 555, &cfg, &ctx);
        assert_eq!(a, b);
        assert_eq!(pa, pb);
        assert!(pa.ditto_copy_present);

        // Sample an ink pixel on staff line y=40, x=40.
        let i_ink = ((40 * w + 40) * 3) as usize;
        let (r, g, b_ch) = (a[i_ink], a[i_ink + 1], a[i_ink + 2]);
        assert!(
            b_ch > g + 25.0 && r > g + 12.0,
            "ditto ink must shift toward violet/magenta (R>G and B>G), got ({r:.1}, {g:.1}, {b_ch:.1})"
        );
        // Contrast vs paper pixel (y=10, x=10) stays crisp.
        let i_pap = ((10 * w + 10) * 3) as usize;
        let l_ink = 0.299 * r + 0.587 * g + 0.114 * b_ch;
        let l_pap = 0.299 * a[i_pap] + 0.587 * a[i_pap + 1] + 0.114 * a[i_pap + 2];
        assert!(
            l_pap - l_ink >= 80.0,
            "ditto copy must remain readable: paper={l_pap:.1}, ink={l_ink:.1}"
        );

        // Guard: skip_ditto_tint = true must be a strict no-op.
        ctx.skip_ditto_tint = true;
        let mut c = orig.clone();
        let pc = apply_band_folder_distractors(&mut c, w, h, 555, &cfg, &ctx);
        assert!(!pc.ditto_copy_present);
        assert_eq!(c, orig);
    }

    #[test]
    fn copier_lid_border_deterministic_one_or_two_edges_and_margin_safe() {
        let (w, h) = (160, 160);
        let orig = synthetic_sheet_buf(w, h);
        let ctx = base_ctx(w, h);
        let cfg = BandFolderConfig {
            enabled: true,
            copier_border_prob: 1.0,
            ..BandFolderConfig::disabled()
        };

        let mut a = orig.clone();
        let mut b = orig.clone();
        let pa = apply_band_folder_distractors(&mut a, w, h, 909, &cfg, &ctx);
        let pb = apply_band_folder_distractors(&mut b, w, h, 909, &cfg, &ctx);
        assert_eq!(a, b);
        assert_eq!(pa, pb);
        assert!((1..=2).contains(&pa.copier_border_edges.count_ones()));
        assert!(pa.copier_border_width_px >= 2 && pa.copier_border_width_px <= 20);

        for seed in 1u64..30 {
            let mut buf = orig.clone();
            let p = apply_band_folder_distractors(&mut buf, w, h, seed, &cfg, &ctx);
            assert!((1..=2).contains(&p.copier_border_edges.count_ones()));
            assert!(p.copier_border_width_px <= 20);
            // Content interior [24..w-24, 24..h-24] must be untouched.
            for y in 24..(h - 24) {
                for x in 24..(w - 24) {
                    let i = ((y * w + x) * 3) as usize;
                    assert_eq!(&buf[i..i + 3], &orig[i..i + 3]);
                }
            }
        }
    }

    #[test]
    fn band_folder_params_json_roundtrip_and_backcompat_defaults() {
        let p = BandFolderParams {
            comb_punch_edge: "left".to_string(),
            comb_punch_shape: "rounded_rect".to_string(),
            comb_punch_count: 16,
            comb_punch_inset_px: 14.0,
            band_stamp_present: true,
            band_stamp_shape: "circle".to_string(),
            band_stamp_color: "purple".to_string(),
            band_stamp_alpha: 0.24,
            band_stamp_overlaps_staff: true,
            booklet_fold_axis: "vertical".to_string(),
            booklet_fold_pos: 0.50,
            booklet_fold_strength: 0.20,
            ditto_copy_present: true,
            ditto_copy_strength: 0.72,
            ditto_hue_shift: 0.15,
            copier_border_edges: 5,
            copier_border_width_px: 8,
        };
        let json = serde_json::to_string(&p).expect("serialize BandFolderParams");
        let back: BandFolderParams =
            serde_json::from_str(&json).expect("deserialize BandFolderParams");
        assert_eq!(back, p);

        // Empty JSON object deserializes cleanly to defaults.
        let empty: BandFolderParams = serde_json::from_str("{}").expect("default deserialize");
        assert_eq!(empty, BandFolderParams::default());
    }

    #[test]
    fn booklet_fold_horizontal_wobble_hoist_matches_scalar_formula() {
        let (w, h) = (180u32, 180u32);
        let orig = synthetic_sheet_buf(w, h);
        let mut found_horiz = false;
        for seed in 0..40u64 {
            let mut buf = orig.clone();
            let mut out = BandFolderParams::default();
            apply_booklet_fold_crease(&mut buf, w, h, seed, 1.0, 0.8, &mut out);
            if out.booklet_fold_axis == "horizontal" {
                found_horiz = true;
                // Determinism check
                let mut buf2 = orig.clone();
                let mut out2 = BandFolderParams::default();
                apply_booklet_fold_crease(&mut buf2, w, h, seed, 1.0, 0.8, &mut out2);
                assert_eq!(buf, buf2);
                assert_eq!(out, out2);

                // Near fold center, pixels are modulated; far top/bottom rows are untouched.
                let cy = (out.booklet_fold_pos * h as f32).round() as u32;
                let mut any_changed = false;
                for x in 0..w {
                    let i_mid = ((cy * w + x) * 3) as usize;
                    if (buf[i_mid] - orig[i_mid]).abs() > 1e-2 {
                        any_changed = true;
                    }
                    let i_top = (x * 3) as usize;
                    assert_eq!(&buf[i_top..i_top + 3], &orig[i_top..i_top + 3]);
                }
                assert!(
                    any_changed,
                    "expected horizontal booklet fold to darken fold band"
                );
                break;
            }
        }
        assert!(
            found_horiz,
            "expected at least one horizontal booklet fold in 40 seeds"
        );
    }

    #[test]
    fn copier_lid_border_returns_per_edge_widths_clamped_by_avail_margins() {
        let (w, h) = (180u32, 180u32);
        let orig = synthetic_sheet_buf(w, h);
        let mut found_asymmetric = false;
        for seed in 0..40u64 {
            let mut buf = orig.clone();
            let mut out = BandFolderParams::default();
            let avail = [3u32, 20, 20, 20];
            let widths = apply_copier_lid_border(&mut buf, w, h, seed, 1.0, avail, &mut out);
            assert_eq!(out.copier_border_width_px, *widths.iter().max().unwrap());
            if (out.copier_border_edges & 1) != 0
                && widths[0] == 3
                && out.copier_border_width_px > 3
            {
                found_asymmetric = true;
                assert!(widths[1] <= avail[1] && widths[2] <= avail[2] && widths[3] <= avail[3]);
                break;
            }
        }
        assert!(
            found_asymmetric,
            "expected asymmetric per-edge copier border width"
        );
    }
}
