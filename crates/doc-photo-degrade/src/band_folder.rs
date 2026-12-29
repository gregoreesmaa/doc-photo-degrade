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
const TAG_LYRE_CLIP: u64 = 0x5637_4C59_5245_4306;
const TAG_STAND_ROOM_BACKDROP: u64 = 0x5637_5354_414E_4407;
const TAG_BOOK_BLOCK_EDGE: u64 = 0x5637_424B_424C_4B08;
const TAG_ARCHIVAL_COLORBAR_RULER: u64 = 0x5634_3743_4252_4C09;
const TAG_HEADER_GRAZE: u64 = 0x5634_3748_4452_470A;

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
    /// `VARIANCE.md v7.0`: Probability of rendering a flip-folder lyre clip tab
    /// (top/bottom brass/chrome clip on `march_card` / small-page profiles, strictly
    /// outside `content_bbox`) (`0.0..=1.0`).
    pub lyre_clip_prob: f32,
    /// `VARIANCE.md v7.0`: Probability of rendering a stand + room two-zone backdrop
    /// (`luma 12–34` matte black music stand over textured wall/carpet behind top edge)
    /// (`0.0..=1.0`).
    pub stand_room_backdrop_prob: f32,
    /// `VARIANCE.md v7.0`: Probability of rendering a book-block edge stack (`3–8` crisp
    /// `1–2 px` alternating paper/shadow stripes along outer edge, strictly outside
    /// outer margin) (`0.0..=1.0`).
    pub book_block_edge_prob: f32,
    /// `v47` negative-class distractor: probability of rendering an archival Kodak Q-13
    /// color-checker / grayscale step wedge and/or cm/inch scale ruler along the top
    /// or side dark border/margin outside `content_bbox` (`0.0..=1.0`, default `0.0`).
    pub archival_colorbar_ruler_prob: f32,
    /// `v47` header-graze occlusion: probability of applying a mild-to-moderate
    /// translucent glare or thumb/folder edge shadow grazing the left-edge
    /// clef/key/time-signature region (`x in 0.03..0.18 W`, preserving residual
    /// stroke contrast `>= 0.15`) (`0.0..=1.0`, default `0.0`).
    pub header_graze_prob: f32,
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
            lyre_clip_prob: 0.0,
            stand_room_backdrop_prob: 0.0,
            book_block_edge_prob: 0.0,
            archival_colorbar_ruler_prob: 0.0,
            header_graze_prob: 0.0,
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
            lyre_clip_prob: 0.0,
            stand_room_backdrop_prob: 0.0,
            book_block_edge_prob: 0.0,
            archival_colorbar_ruler_prob: 0.0,
            header_graze_prob: 0.0,
        }
    }

    /// `VARIANCE.md v7.0` defaults extending [`Self::variance_v65`] with flip-folder
    /// lyre clips, stand + room two-zone backdrops, and book-block edge stacks.
    pub const fn variance_v70() -> Self {
        Self {
            enabled: true,
            comb_punch_prob: 0.10,
            band_stamp_prob: 0.08,
            booklet_fold_prob: 0.12,
            ditto_copy_prob: 0.05,
            copier_border_prob: 0.10,
            lyre_clip_prob: 0.08,
            stand_room_backdrop_prob: 0.08,
            book_block_edge_prob: 0.08,
            archival_colorbar_ruler_prob: 0.0,
            header_graze_prob: 0.0,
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
    /// `VARIANCE.md v7.0`: Flip-folder lyre clip edge (`"none"`, `"top"`, `"bottom"`).
    #[serde(default = "default_none")]
    pub lyre_clip_edge: String,
    /// `VARIANCE.md v7.0`: Flip-folder lyre clip finish (`"none"`, `"brass"`, `"chrome"`).
    #[serde(default = "default_none")]
    pub lyre_clip_finish: String,
    /// `VARIANCE.md v7.0`: Flip-folder lyre clip width in pixels (`0` = off).
    #[serde(default)]
    pub lyre_clip_width_px: u32,
    /// `VARIANCE.md v7.0`: Flip-folder lyre clip inward depth in pixels (`0` = off).
    #[serde(default)]
    pub lyre_clip_depth_px: u32,
    /// `VARIANCE.md v7.0`: Whether stand + room two-zone backdrop was applied.
    #[serde(default)]
    pub stand_room_present: bool,
    /// `VARIANCE.md v7.0`: Room zone texture behind top edge (`"none"`, `"textured_wall"`, `"textured_carpet"`).
    #[serde(default = "default_none")]
    pub stand_room_wall_kind: String,
    /// `VARIANCE.md v7.0`: Matte black music stand luma (`0.0` = off, `12.0..=34.0` when active).
    #[serde(default)]
    pub stand_room_stand_luma: f32,
    /// `VARIANCE.md v7.0`: Top backdrop region height in pixels (`0` = off).
    #[serde(default)]
    pub stand_room_top_px: u32,
    /// `VARIANCE.md v7.0`: Book-block edge stack edge (`"none"`, `"left"`, `"right"`, `"bottom"`).
    #[serde(default = "default_none")]
    pub book_block_edge: String,
    /// `VARIANCE.md v7.0`: Number of paper/shadow stripe pairs (`0` = off, `3..=8` when active).
    #[serde(default)]
    pub book_block_stripes: u32,
    /// `VARIANCE.md v7.0`: Total book-block edge stack thickness in pixels (`0` = off).
    #[serde(default)]
    pub book_block_width_px: u32,
    /// `v47`: Whether an archival Kodak Q-13 color-checker / grayscale step wedge
    /// and/or cm/inch scale ruler was rendered outside `content_bbox`.
    #[serde(default)]
    pub archival_colorbar_present: bool,
    /// `v47`: Whether a translucent glare or thumb/folder edge shadow grazed the
    /// left-edge clef/key/time-signature region (`x in 0.03..0.18 W`).
    #[serde(default)]
    pub header_graze_present: bool,
    /// `v47`: Header-graze occlusion variant (`"none"`, `"glare"`, `"thumb_shadow"`, `"folder_shadow"`).
    #[serde(default = "default_none")]
    pub header_graze_kind: String,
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
            lyre_clip_edge: default_none(),
            lyre_clip_finish: default_none(),
            lyre_clip_width_px: 0,
            lyre_clip_depth_px: 0,
            stand_room_present: false,
            stand_room_wall_kind: default_none(),
            stand_room_stand_luma: 0.0,
            stand_room_top_px: 0,
            book_block_edge: default_none(),
            book_block_stripes: 0,
            book_block_width_px: 0,
            archival_colorbar_present: false,
            header_graze_present: false,
            header_graze_kind: default_none(),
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
    apply_band_folder_distractors_with_kink(buf, w, h, file_seed, cfg, ctx, false, None).0
}

/// Same as [`apply_band_folder_distractors`], optionally applying a coupled
/// piecewise-linear [`crate::morph_warp::CreaseKinkParam`] (`stage == 1`) on
/// the 2-up booklet fold crease and returning it when active.
#[allow(clippy::too_many_arguments)]
pub fn apply_band_folder_distractors_with_kink(
    buf: &mut [f32],
    w: u32,
    h: u32,
    file_seed: u64,
    cfg: &BandFolderConfig,
    ctx: &BandFolderContext,
    enable_kink: bool,
    kink_fill_rgb: Option<[f32; 3]>,
) -> (BandFolderParams, Option<crate::morph_warp::CreaseKinkParam>) {
    let mut out = BandFolderParams::default();
    let mut booklet_kink = None;
    if !cfg.enabled || w < 24 || h < 24 || buf.len() < (w as usize) * (h as usize) * 3 {
        return (out, None);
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
        booklet_kink = apply_booklet_fold_crease_with_kink(
            buf,
            w,
            h,
            file_seed,
            cfg.booklet_fold_prob,
            ctx.strength,
            enable_kink,
            kink_fill_rgb,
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

    // 4. Stand + room two-zone backdrop (`luma 12–34` matte black stand over textured wall/carpet).
    let stand_bands = if cfg.stand_room_backdrop_prob > 0.0 {
        apply_stand_room_backdrop(
            buf,
            w,
            h,
            file_seed,
            cfg.stand_room_backdrop_prob,
            ctx.avail_margins,
            ctx.content_bbox,
            &mut out,
        )
    } else {
        [0; 4]
    };

    // 5. Spiral / comb-binding punch holes along left OR top quiet paper margin.
    if !ctx.has_existing_binding && cfg.comb_punch_prob > 0.0 {
        apply_comb_punch_holes(
            buf,
            w,
            h,
            file_seed,
            cfg.comb_punch_prob,
            [ctx.avail_margins[0], ctx.avail_margins[1]],
            stand_bands,
            ctx.desk_rgb,
            &mut out,
        );
    }

    // 6. Book-block edge stack (`3–8` crisp `1–2 px` alternating paper/shadow stripes).
    if cfg.book_block_edge_prob > 0.0 {
        let avoid_edge = (out.comb_punch_count > 0).then(|| out.comb_punch_edge.clone());
        apply_book_block_edge(
            buf,
            w,
            h,
            file_seed,
            cfg.book_block_edge_prob,
            ctx.avail_margins,
            ctx.content_bbox,
            stand_bands,
            avoid_edge.as_deref(),
            &mut out,
        );
    }

    // 7. Flip-folder lyre clip tab (top/bottom brass/chrome clip, strictly outside content_bbox).
    if cfg.lyre_clip_prob > 0.0 {
        let avoid_top = out.comb_punch_count > 0 && out.comb_punch_edge == "top";
        apply_flip_folder_lyre_clip(
            buf,
            w,
            h,
            file_seed,
            cfg.lyre_clip_prob,
            ctx.avail_margins,
            ctx.content_bbox,
            stand_bands,
            avoid_top,
            &mut out,
        );
    }

    // 8. Photocopier-lid black margin border along 1–2 quiet edges.
    if !ctx.has_existing_scanner_border && !out.stand_room_present && cfg.copier_border_prob > 0.0
    {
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

    // 9. `v47` Left-edge header-graze translucent glare or thumb/folder edge shadow
    //    (`x in 0.03..0.18 W`, preserving residual stroke contrast >= 0.15).
    //    Applied BEFORE archival colorbar/ruler so border strips never inflate
    //    header contrast or get grazed over.
    if cfg.header_graze_prob > 0.0 {
        apply_header_graze(
            buf,
            w,
            h,
            file_seed,
            cfg.header_graze_prob,
            ctx.strength,
            &mut out,
        );
    }

    // 10. `v47` Archival Kodak Q-13 color-checker / step wedge & cm/inch scale ruler
    //     strictly outside `content_bbox`.
    if cfg.archival_colorbar_ruler_prob > 0.0 {
        apply_archival_colorbar_ruler(
            buf,
            w,
            h,
            file_seed,
            cfg.archival_colorbar_ruler_prob,
            ctx.avail_margins,
            ctx.content_bbox,
            &mut out,
        );
    }

    (out, booklet_kink)
}

/// 1. Spiral / comb-binding punch holes along `left` OR `top` quiet paper margin.
///
/// Renders a regular row of dark rounded-rect or circular comb perforations with
/// a subtle inner depth shadow and paper-cut rim, anchored to the paper edge
/// (`stand_bands`) and strictly inside `[paper_edge, paper_edge + inset_px)`.
#[allow(clippy::too_many_arguments)]
pub fn apply_comb_punch_holes(
    buf: &mut [f32],
    w: u32,
    h: u32,
    file_seed: u64,
    prob: f32,
    avail_lt: [u32; 2],
    stand_bands: [u32; 4],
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
    let avail_left = avail_lt[0].saturating_sub(stand_bands[0]);
    let avail_top = avail_lt[1].saturating_sub(stand_bands[1]);
    // Bias left edge (75%) for BigBand spiral-bound folders, top edge (25%) for top-bound pads.
    let prefer_left = rng.gen::<f32>() < 0.75;
    let is_top = if prefer_left && avail_left >= MIN_MARGIN_PX {
        false
    } else if !prefer_left && avail_top >= MIN_MARGIN_PX {
        true
    } else if avail_left >= MIN_MARGIN_PX {
        false
    } else if avail_top >= MIN_MARGIN_PX {
        true
    } else {
        return;
    };

    let (avail, paper_u0, v_start, v_end) = if is_top {
        (
            avail_top,
            stand_bands[1],
            stand_bands[0],
            w.saturating_sub(stand_bands[2]),
        )
    } else {
        (
            avail_left,
            stand_bands[0],
            stand_bands[1],
            h.saturating_sub(stand_bands[3]),
        )
    };
    let span_v = v_end.saturating_sub(v_start);
    if span_v < 24 {
        return;
    }
    let paper_w = w.saturating_sub(stand_bands[0] + stand_bands[2]);
    let paper_h = h.saturating_sub(stand_bands[1] + stand_bands[3]);
    let min_dim = paper_w.min(paper_h) as f32;
    let span = span_v as f32;

    let want_inset = (min_dim * rng.gen_range(0.024..0.048)).clamp(MIN_MARGIN_PX as f32, 72.0);
    let inset_px = want_inset.min(avail as f32);
    let max_u = (inset_px.floor() as u32).min(if is_top {
        h.saturating_sub(paper_u0)
    } else {
        w.saturating_sub(paper_u0)
    });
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

    let mut rendered_holes = 0u32;

    for hi in 0..n_holes {
        let vc = v_start as f32 + (hi as f32 + 1.0) * pitch;
        if vc + ry + 2.0 >= v_end as f32 || vc - ry - 2.0 < v_start as f32 {
            continue;
        }
        rendered_holes += 1;
        let v0 = ((vc - ry - 2.5).floor().max(v_start as f32)) as u32;
        let v1 = ((vc + ry + 2.5).ceil() as u32).min(v_end.saturating_sub(1));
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

                let (px, py) = if is_top {
                    (v_i, paper_u0 + u_i)
                } else {
                    (paper_u0 + u_i, v_i)
                };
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
    let _ = apply_booklet_fold_crease_with_kink(
        buf, w, h, file_seed, prob, strength, false, None, out,
    );
}

/// Variant of [`apply_booklet_fold_crease`] that optionally warps `buf` with a
/// coupled piecewise-linear dihedral kink (`stage == 1`) registered at `0.0 px`
/// to the center-gutter shadow line (`wobble == 0.0` when `enable_kink == true`).
#[allow(clippy::too_many_arguments)]
pub fn apply_booklet_fold_crease_with_kink(
    buf: &mut [f32],
    w: u32,
    h: u32,
    file_seed: u64,
    prob: f32,
    strength: f32,
    enable_kink: bool,
    fill_rgb: Option<[f32; 3]>,
    out: &mut BandFolderParams,
) -> Option<crate::morph_warp::CreaseKinkParam> {
    let prob = prob.clamp(0.0, 1.0);
    let s = strength.clamp(0.25, 1.0);
    if prob <= 0.0 || w < 24 || h < 24 || buf.len() < (w as usize) * (h as usize) * 3 {
        return None;
    }
    let mut rng = ChaCha8Rng::seed_from_u64(file_seed ^ TAG_BOOKLET_FOLD);
    if rng.gen::<f32>() >= prob {
        return None;
    }

    // 72% vertical center gutter (2-up folded band booklet), 28% horizontal half-fold.
    let is_vertical = rng.gen::<f32>() < 0.72;
    let pos = rng.gen_range(0.475..0.525f32);
    let fold_str = rng.gen_range(0.14..0.30f32) * s;
    let phase = rng.gen_range(0.0..std::f32::consts::TAU);
    let sign = if rng.gen_bool(0.5) { 1.0f32 } else { -1.0f32 };

    let kink = if enable_kink {
        let mut krng = ChaCha8Rng::seed_from_u64(file_seed ^ crate::morph_warp::TAG_BOOKLET_KINK);
        let (px, py, nx, ny) = if is_vertical {
            (pos as f64 * w as f64, 0.5 * h as f64, sign as f64, 0.0)
        } else {
            (0.5 * w as f64, pos as f64 * h as f64, 0.0, sign as f64)
        };
        let c_pos = (1.0 + krng.gen_range(0.0..0.18f64) * s as f64).clamp(0.65, 1.25);
        let c_neg = (1.0 + krng.gen_range(0.0..0.18f64) * s as f64).clamp(0.65, 1.25);
        let gamma_pos = (krng.gen_range(-0.12..0.12f64) * s as f64).clamp(-0.32, 0.32);
        let gamma_neg = (krng.gen_range(-0.12..0.12f64) * s as f64).clamp(-0.32, 0.32);
        let k = crate::morph_warp::CreaseKinkParam::normalized(
            px, py, nx, ny, c_pos, c_neg, gamma_pos, gamma_neg, 1,
        );
        k.apply_backward(buf, w, h, fill_rgb);
        Some(k)
    } else {
        None
    };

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
            let wobble = if enable_kink {
                0.0
            } else {
                (0.65 * (fy * 0.022 + phase).sin() + 0.35 * (fy * 0.071 + phase).sin()) * 0.85
            };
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
                if enable_kink {
                    0.0
                } else {
                    let fx = x as f32;
                    (0.65 * (fx * 0.022 + phase).sin() + 0.35 * (fx * 0.071 + phase).sin()) * 0.85
                }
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
    kink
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

#[inline]
fn outside_content_bbox(x: u32, y: u32, content_bbox: Option<[u32; 4]>) -> bool {
    match content_bbox {
        Some([bx0, by0, bx1, by1]) => x < bx0 || x > bx1 || y < by0 || y > by1,
        None => true,
    }
}

/// 6. `VARIANCE.md v7.0` Stand + room two-zone backdrop (`luma 12–34` matte black
///    music stand over textured wall/carpet behind top edge, matching `MIDWESTERN NIGHTS DREAM`).
///
/// Strictly clamped to `avail_margins` and strictly outside `content_bbox`, leaving
/// a thin crisp paper edge shadow between the sheet and stand. Returns applied
/// outer backdrop widths `[left, top, right, bottom]`.
#[allow(clippy::too_many_arguments)]
pub fn apply_stand_room_backdrop(
    buf: &mut [f32],
    w: u32,
    h: u32,
    file_seed: u64,
    prob: f32,
    avail_margins: [u32; 4],
    content_bbox: Option<[u32; 4]>,
    out: &mut BandFolderParams,
) -> [u32; 4] {
    let prob = prob.clamp(0.0, 1.0);
    if prob <= 0.0 || w < 32 || h < 32 || buf.len() < (w as usize) * (h as usize) * 3 {
        return [0; 4];
    }
    let mut rng = ChaCha8Rng::seed_from_u64(file_seed ^ TAG_STAND_ROOM_BACKDROP);
    if rng.gen::<f32>() >= prob {
        return [0; 4];
    }

    let (space_l, space_t, space_r, space_b) = match content_bbox {
        Some([bx0, by0, bx1, by1]) => (
            avail_margins[0].min(bx0),
            avail_margins[1].min(by0),
            avail_margins[2].min(w.saturating_sub(1).saturating_sub(bx1)),
            avail_margins[3].min(h.saturating_sub(1).saturating_sub(by1)),
        ),
        None => (
            avail_margins[0],
            avail_margins[1],
            avail_margins[2],
            avail_margins[3],
        ),
    };

    if space_t < 8 {
        return [0; 4];
    }

    let paper_gap_t = ((space_t as f32) * 0.20).round().max(2.0) as u32;
    let band_t = space_t.saturating_sub(paper_gap_t).max(6);
    if band_t >= space_t {
        return [0; 4];
    }

    let band_l = if space_l >= 8 {
        ((space_l as f32) * rng.gen_range(0.45..0.70))
            .round()
            .min(space_l.saturating_sub(2) as f32) as u32
    } else {
        0
    };
    let band_r = if space_r >= 8 {
        ((space_r as f32) * rng.gen_range(0.45..0.70))
            .round()
            .min(space_r.saturating_sub(2) as f32) as u32
    } else {
        0
    };
    let band_b = if space_b >= 8 {
        ((space_b as f32) * rng.gen_range(0.32..0.55))
            .round()
            .min(space_b.saturating_sub(2) as f32) as u32
    } else {
        0
    };

    let stand_luma_base = rng.gen_range(16.0..28.0f32);
    let is_carpet = rng.gen_bool(0.45);
    let wall_kind = if is_carpet {
        "textured_carpet"
    } else {
        "textured_wall"
    };
    let room_base: [f32; 3] = if is_carpet {
        match rng.gen_range(0..3) {
            0 => [102.0, 94.0, 86.0],  // taupe loop carpet
            1 => [84.0, 88.0, 96.0],   // slate rehearsal carpet
            _ => [118.0, 104.0, 88.0], // warm oatmeal carpet
        }
    } else {
        match rng.gen_range(0..3) {
            0 => [194.0, 186.0, 170.0], // warm cream drywall
            1 => [176.0, 178.0, 172.0], // muted sage/gray plaster
            _ => [186.0, 168.0, 148.0], // warm beige wall
        }
    };

    let split_frac = rng.gen_range(0.38..0.58f32);
    let tilt_stand = rng.gen_range(-2.2..2.2f32);
    let seed32 = (file_seed as u32) ^ 0x57AD_2026;

    let paper_x0 = band_l.min(w);
    let paper_x1 = w.saturating_sub(band_r).max(paper_x0);
    let paper_y0 = band_t.min(h);
    let paper_y1 = h.saturating_sub(band_b).max(paper_y0);

    let paint_backdrop_px = |buf: &mut [f32], x: u32, y: u32| {
        if !outside_content_bbox(x, y, content_bbox) {
            return;
        }
        let fy = y as f32;
        let nx = x as f32 / w as f32 - 0.5;
        let y_split = ((band_t as f32) * split_frac + tilt_stand * nx)
            .clamp(2.0, (band_t.saturating_sub(2)).max(2) as f32);

        let h1 = ((x.wrapping_mul(374761393) ^ y.wrapping_mul(668265263) ^ seed32) >> 16) & 255;
        let n_fine = h1 as f32 / 255.0 - 0.5;
        let h2 = (((x / 3).wrapping_mul(1103515245)
            ^ (y / 3).wrapping_mul(2654435761)
            ^ seed32)
            >> 16)
            & 255;
        let n_coarse = h2 as f32 / 255.0 - 0.5;

        // Matte black music stand pixel strictly in luma [12.0, 34.0].
        let rim_bump = if (fy - y_split).abs() < 1.5 { 2.8 } else { 0.0 };
        let stand_v =
            (stand_luma_base + n_fine * 5.0 + n_coarse * 2.5 + rim_bump).clamp(12.5, 33.5);
        let stand_rgb = [
            (stand_v - 0.4).clamp(12.0, 34.0),
            stand_v.clamp(12.0, 34.0),
            (stand_v + 0.9).clamp(12.0, 34.0),
        ];

        let col = if fy < y_split + 1.2 {
            // Zone 2: textured room wall or carpet behind top edge.
            let room_rgb = if is_carpet {
                let weave = ((x.wrapping_add(y) & 3) as f32 - 1.5) * 2.4;
                let delta = n_fine * 16.0 + n_coarse * 14.0 + weave;
                [
                    (room_base[0] + delta).clamp(48.0, 175.0),
                    (room_base[1] + delta * 0.96).clamp(46.0, 170.0),
                    (room_base[2] + delta * 0.92).clamp(44.0, 165.0),
                ]
            } else {
                let grad = (0.5 - fy / (band_t as f32).max(1.0)) * 10.0;
                let stipple = n_fine * 7.5 + n_coarse * 6.5 + grad;
                [
                    (room_base[0] + stipple).clamp(110.0, 232.0),
                    (room_base[1] + stipple).clamp(106.0, 228.0),
                    (room_base[2] + stipple * 0.95).clamp(96.0, 220.0),
                ]
            };
            if fy <= y_split - 0.6 {
                room_rgb
            } else {
                let t = ((fy - (y_split - 0.6)) / 1.8).clamp(0.0, 1.0);
                [
                    room_rgb[0] * (1.0 - t) + stand_rgb[0] * t,
                    room_rgb[1] * (1.0 - t) + stand_rgb[1] * t,
                    room_rgb[2] * (1.0 - t) + stand_rgb[2] * t,
                ]
            }
        } else {
            stand_rgb
        };

        let idx = ((y * w + x) * 3) as usize;
        for c in 0..3 {
            buf[idx + c] = col[c].clamp(0.0, 255.0);
        }
    };

    // 1. Top backdrop band (`0..paper_y0`).
    for y in 0..paper_y0 {
        for x in 0..w {
            paint_backdrop_px(buf, x, y);
        }
    }

    // 2. Middle rows (`paper_y0..paper_y1`): left/right backdrop bands + 2-px sheet drop shadow.
    let top_shadow_y1 = (paper_y0 + 2).min(space_t).min(paper_y1);
    let left_shadow_x1 = if band_l > 0 {
        (paper_x0 + 2).min(space_l).min(paper_x1)
    } else {
        paper_x0
    };
    for y in paper_y0..paper_y1 {
        for x in 0..paper_x0 {
            paint_backdrop_px(buf, x, y);
        }
        let shadow_x1 = if y < top_shadow_y1 {
            paper_x1
        } else {
            left_shadow_x1
        };
        for x in paper_x0..shadow_x1 {
            if !outside_content_bbox(x, y, content_bbox) {
                continue;
            }
            let idx = ((y * w + x) * 3) as usize;
            for c in 0..3 {
                buf[idx + c] = (buf[idx + c] * 0.90).clamp(0.0, 255.0);
            }
        }
        for x in paper_x1..w {
            paint_backdrop_px(buf, x, y);
        }
    }

    // 3. Bottom backdrop band (`paper_y1..h`).
    for y in paper_y1..h {
        for x in 0..w {
            paint_backdrop_px(buf, x, y);
        }
    }

    out.stand_room_present = true;
    out.stand_room_wall_kind = wall_kind.to_string();
    out.stand_room_stand_luma = stand_luma_base;
    out.stand_room_top_px = band_t;
    [band_l, band_t, band_r, band_b]
}

/// 7. `VARIANCE.md v7.0` Book-block edge stack (`3–8` crisp `1–2 px` alternating
///    paper/shadow stripes along outer edge, strictly outside outer margin & `content_bbox`).
#[allow(clippy::too_many_arguments)]
pub fn apply_book_block_edge(
    buf: &mut [f32],
    w: u32,
    h: u32,
    file_seed: u64,
    prob: f32,
    avail_margins: [u32; 4],
    content_bbox: Option<[u32; 4]>,
    stand_bands: [u32; 4],
    avoid_edge: Option<&str>,
    out: &mut BandFolderParams,
) {
    let prob = prob.clamp(0.0, 1.0);
    if prob <= 0.0 || w < 32 || h < 32 || buf.len() < (w as usize) * (h as usize) * 3 {
        return;
    }
    let mut rng = ChaCha8Rng::seed_from_u64(file_seed ^ TAG_BOOK_BLOCK_EDGE);
    if rng.gen::<f32>() >= prob {
        return;
    }

    let edge_avail = |edge: &str| -> u32 {
        let (avail, offset, bbox_space) = match edge {
            "left" => (
                avail_margins[0],
                stand_bands[0],
                content_bbox.map_or(avail_margins[0], |b| b[0]),
            ),
            "right" => (
                avail_margins[2],
                stand_bands[2],
                content_bbox.map_or(avail_margins[2], |b| w.saturating_sub(1).saturating_sub(b[2])),
            ),
            "bottom" => (
                avail_margins[3],
                stand_bands[3],
                content_bbox.map_or(avail_margins[3], |b| h.saturating_sub(1).saturating_sub(b[3])),
            ),
            _ => (0, 0, 0),
        };
        avail.min(bbox_space).saturating_sub(offset)
    };

    let roll: f32 = rng.gen();
    let order = if roll < 0.60 {
        ["right", "left", "bottom"]
    } else if roll < 0.88 {
        ["left", "right", "bottom"]
    } else {
        ["bottom", "right", "left"]
    };

    let chosen = order
        .into_iter()
        .filter(|&e| Some(e) != avoid_edge)
        .find(|&e| edge_avail(e) >= 6)
        .or_else(|| order.into_iter().find(|&e| edge_avail(e) >= 6));

    let Some(edge) = chosen else {
        return;
    };
    let avail = edge_avail(edge);
    let max_stack_w = if avail >= 10 {
        avail.saturating_sub(2)
    } else {
        avail
    };
    if max_stack_w < 6 {
        return;
    }

    // Build 3..=8 alternating 1..=2 px paper / 1..=2 px shadow stripes, fitting within max_stack_w.
    let target_stripes = rng.gen_range(3u32..=8u32);
    let mut stripe_widths: Vec<(u32, u32)> = Vec::with_capacity(target_stripes as usize);
    let mut total_w = 0u32;
    for _ in 0..target_stripes {
        let pw = if total_w + 4 <= max_stack_w && rng.gen_bool(0.45) {
            2
        } else {
            1
        };
        let sw = if total_w + pw + 2 <= max_stack_w && rng.gen_bool(0.35) {
            2
        } else {
            1
        };
        if total_w + pw + sw > max_stack_w {
            break;
        }
        stripe_widths.push((pw, sw));
        total_w += pw + sw;
    }
    while stripe_widths.len() < 3 && total_w + 2 <= max_stack_w {
        stripe_widths.push((1, 1));
        total_w += 2;
    }
    if stripe_widths.len() < 3 {
        return;
    }

    // Expand stripe pattern into per-pixel luma offsets from outer edge inward.
    let mut pattern: Vec<bool> = Vec::with_capacity(total_w as usize);
    for &(pw, sw) in &stripe_widths {
        pattern.extend(std::iter::repeat_n(false, sw as usize));
        pattern.extend(std::iter::repeat_n(true, pw as usize));
    }

    let seed32 = (file_seed as u32) ^ 0xB00B_1E55;
    let y_start = stand_bands[1];
    let y_end = h.saturating_sub(stand_bands[3]);
    let x_start = stand_bands[0];
    let x_end = w.saturating_sub(stand_bands[2]);

    match edge {
        "left" => {
            let base = stand_bands[0];
            for y in y_start..y_end {
                for (d, &is_paper) in pattern.iter().enumerate() {
                    let x = base + d as u32;
                    if x >= w || !outside_content_bbox(x, y, content_bbox) {
                        continue;
                    }
                    let micro = (((x.wrapping_mul(31) ^ y.wrapping_mul(19) ^ seed32) >> 16)
                        & 15) as f32
                        - 7.5;
                    let fade = d as f32 / (total_w as f32).max(1.0);
                    let lum = if is_paper {
                        224.0 + 16.0 * fade + micro * 0.55
                    } else {
                        102.0 + 38.0 * fade + micro * 0.65
                    };
                    let idx = ((y * w + x) * 3) as usize;
                    buf[idx] = (lum + 2.0).clamp(0.0, 255.0);
                    buf[idx + 1] = lum.clamp(0.0, 255.0);
                    buf[idx + 2] = (lum - 4.0).clamp(0.0, 255.0);
                }
            }
        }
        "right" => {
            let base = w.saturating_sub(1).saturating_sub(stand_bands[2]);
            for y in y_start..y_end {
                for (d, &is_paper) in pattern.iter().enumerate() {
                    if (d as u32) > base {
                        break;
                    }
                    let x = base - d as u32;
                    if !outside_content_bbox(x, y, content_bbox) {
                        continue;
                    }
                    let micro = (((x.wrapping_mul(31) ^ y.wrapping_mul(19) ^ seed32) >> 16)
                        & 15) as f32
                        - 7.5;
                    let fade = d as f32 / (total_w as f32).max(1.0);
                    let lum = if is_paper {
                        224.0 + 16.0 * fade + micro * 0.55
                    } else {
                        102.0 + 38.0 * fade + micro * 0.65
                    };
                    let idx = ((y * w + x) * 3) as usize;
                    buf[idx] = (lum + 2.0).clamp(0.0, 255.0);
                    buf[idx + 1] = lum.clamp(0.0, 255.0);
                    buf[idx + 2] = (lum - 4.0).clamp(0.0, 255.0);
                }
            }
        }
        _ => {
            // "bottom"
            let base = h.saturating_sub(1).saturating_sub(stand_bands[3]);
            for (d, &is_paper) in pattern.iter().enumerate() {
                if (d as u32) > base {
                    break;
                }
                let y = base - d as u32;
                let fade = d as f32 / (total_w as f32).max(1.0);
                for x in x_start..x_end {
                    if !outside_content_bbox(x, y, content_bbox) {
                        continue;
                    }
                    let micro = (((x.wrapping_mul(31) ^ y.wrapping_mul(19) ^ seed32) >> 16)
                        & 15) as f32
                        - 7.5;
                    let lum = if is_paper {
                        224.0 + 16.0 * fade + micro * 0.55
                    } else {
                        102.0 + 38.0 * fade + micro * 0.65
                    };
                    let idx = ((y * w + x) * 3) as usize;
                    buf[idx] = (lum + 2.0).clamp(0.0, 255.0);
                    buf[idx + 1] = lum.clamp(0.0, 255.0);
                    buf[idx + 2] = (lum - 4.0).clamp(0.0, 255.0);
                }
            }
        }
    }

    out.book_block_edge = edge.to_string();
    out.book_block_stripes = stripe_widths.len() as u32;
    out.book_block_width_px = total_w;
}

/// 8. `VARIANCE.md v7.0` Flip-folder lyre clip tab (top/bottom brass/chrome clip
///    on `march_card` / small-page profiles, anchored to paper edge via `stand_bands`
///    and strictly outside `content_bbox`).
#[allow(clippy::too_many_arguments)]
pub fn apply_flip_folder_lyre_clip(
    buf: &mut [f32],
    w: u32,
    h: u32,
    file_seed: u64,
    prob: f32,
    avail_margins: [u32; 4],
    content_bbox: Option<[u32; 4]>,
    stand_bands: [u32; 4],
    avoid_top: bool,
    out: &mut BandFolderParams,
) {
    let prob = prob.clamp(0.0, 1.0);
    if prob <= 0.0 || w < 32 || h < 32 || buf.len() < (w as usize) * (h as usize) * 3 {
        return;
    }
    let mut rng = ChaCha8Rng::seed_from_u64(file_seed ^ TAG_LYRE_CLIP);
    if rng.gen::<f32>() >= prob {
        return;
    }

    let raw_top = content_bbox.map_or(avail_margins[1], |b| avail_margins[1].min(b[1]));
    let raw_bot = content_bbox.map_or(avail_margins[3], |b| {
        avail_margins[3].min(h.saturating_sub(1).saturating_sub(b[3]))
    });
    let top_space = raw_top.saturating_sub(stand_bands[1]);
    let bot_space = raw_bot.saturating_sub(stand_bands[3]);

    let prefer_top = !avoid_top && rng.gen::<f32>() < 0.75;
    let is_top = if prefer_top && top_space >= 6 {
        true
    } else if !prefer_top && bot_space >= 6 {
        false
    } else if top_space >= 6 {
        true
    } else if bot_space >= 6 {
        false
    } else {
        return;
    };

    let max_space = if is_top { top_space } else { bot_space };
    let paper_h = h.saturating_sub(stand_bands[1] + stand_bands[3]);
    let paper_w = w.saturating_sub(stand_bands[0] + stand_bands[2]);
    let want_depth = ((paper_h as f32) * rng.gen_range(0.036..0.072)).round();
    let clip_depth = (want_depth as u32).clamp(4, max_space.saturating_sub(2).max(4));
    let shadow_pad = 2u32.min(max_space.saturating_sub(clip_depth));

    let clip_w = ((paper_w as f32) * rng.gen_range(0.09..0.16))
        .round()
        .clamp(12.0, (paper_w as f32 * 0.28).max(12.0)) as u32;
    let half_w = (clip_w as f32) * 0.5;
    let paper_x0 = stand_bands[0] as f32;
    let paper_x1 = w.saturating_sub(stand_bands[2]) as f32;
    let cx = paper_x0 + (paper_w as f32) * rng.gen_range(0.42..0.58);
    let cx = cx.clamp(
        paper_x0 + half_w + 3.0,
        (paper_x1 - half_w - 3.0).max(paper_x0 + half_w + 3.0),
    );

    let is_brass = rng.gen_bool(0.55);
    let (base_col, hi_col, rim_col) = if is_brass {
        (
            [188.0f32, 152.0, 68.0],
            [238.0f32, 214.0, 130.0],
            [92.0f32, 70.0, 24.0],
        )
    } else {
        (
            [168.0f32, 174.0, 182.0],
            [234.0f32, 240.0, 248.0],
            [68.0f32, 74.0, 82.0],
        )
    };

    let total_reach = clip_depth + shadow_pad;
    let x0 = (cx - half_w - 3.0).floor().max(paper_x0) as u32;
    let x1 = ((cx + half_w + 3.0).ceil() as u32).min(w.saturating_sub(stand_bands[2]).saturating_sub(1));
    let (y0, y1) = if is_top {
        let start = stand_bands[1];
        let end = (start + total_reach.min(max_space))
            .saturating_sub(1)
            .min(h.saturating_sub(1));
        (start, end)
    } else {
        let paper_bot = h.saturating_sub(stand_bands[3]);
        let start = paper_bot.saturating_sub(total_reach.min(max_space));
        (start, paper_bot.saturating_sub(1))
    };
    if x1 < x0 || y1 < y0 {
        return;
    }

    let depth_f = clip_depth as f32;
    let corner_r = (depth_f * 0.30).max(1.5);
    let seed32 = (file_seed as u32) ^ 0x17EE_C119;

    for y in y0..=y1 {
        let d_in = if is_top {
            (y - stand_bands[1]) as f32 + 0.5
        } else {
            (y1 - y) as f32 + 0.5
        };
        for x in x0..=x1 {
            if !outside_content_bbox(x, y, content_bbox) {
                continue;
            }
            let dx = (x as f32 + 0.5) - cx;
            // Tapered tab width slightly narrower near the inward tip.
            let taper = 1.0 - 0.10 * (d_in / depth_f).clamp(0.0, 1.0);
            let hw = half_w * taper;

            // Signed distance to rounded-tip metal tab anchored at the outer page edge.
            let qx = dx.abs() - (hw - corner_r).max(0.5);
            let qy = d_in - (depth_f - corner_r).max(0.5);
            let dist = if qx > 0.0 && qy > 0.0 {
                qx.hypot(qy) - corner_r
            } else {
                qx.max(qy) - corner_r
            };

            let idx = ((y * w + x) * 3) as usize;
            if dist <= 0.6 {
                let aa = ((0.6 - dist) / 1.2).clamp(0.0, 1.0);
                // Brushed anisotropic metallic highlight + central embossed spring rib.
                let brush =
                    ((((y.wrapping_mul(29) ^ seed32) & 15) as f32 - 7.5) * 1.1).clamp(-8.0, 8.0);
                let spec_band =
                    (-(((dx / (hw * 0.38) - 0.22).powi(2)) * 2.5)).exp() * 0.65;
                let rib_d = (dx.abs() / (hw * 0.18).max(1.5)).clamp(0.0, 2.0);
                let rib = if rib_d < 0.7 {
                    0.35
                } else if rib_d < 1.15 {
                    -0.30
                } else {
                    0.0
                };
                let edge_bevel = if dist > -1.2 { -0.45 } else { 0.0 };
                let shade = (spec_band + rib + edge_bevel).clamp(-0.65, 0.85);

                for c in 0..3 {
                    let metal = if shade >= 0.0 {
                        base_col[c] * (1.0 - shade) + hi_col[c] * shade
                    } else {
                        let k = -shade;
                        base_col[c] * (1.0 - k) + rim_col[c] * k
                    };
                    let col = (metal + brush).clamp(0.0, 255.0);
                    buf[idx + c] = (buf[idx + c] * (1.0 - aa) + col * aa).clamp(0.0, 255.0);
                }
            } else if dist <= 2.4 && shadow_pad > 0 {
                // Soft contact shadow directly adjacent to the metal clip tab.
                let st = (1.0 - (dist - 0.6) / 1.8).clamp(0.0, 1.0);
                let mult = 1.0 - 0.28 * st * st;
                for c in 0..3 {
                    buf[idx + c] = (buf[idx + c] * mult).clamp(0.0, 255.0);
                }
            }
        }
    }

    out.lyre_clip_edge = if is_top { "top" } else { "bottom" }.to_string();
    out.lyre_clip_finish = if is_brass { "brass" } else { "chrome" }.to_string();
    out.lyre_clip_width_px = clip_w;
    out.lyre_clip_depth_px = clip_depth;
}

/// Compact 3x5 uppercase/digit bitmap glyph rows (MSB = leftmost pixel).
fn glyph_3x5(ch: char) -> [u8; 5] {
    match ch {
        '0' => [0b111, 0b101, 0b101, 0b101, 0b111],
        '1' => [0b010, 0b110, 0b010, 0b010, 0b111],
        '2' => [0b111, 0b001, 0b111, 0b100, 0b111],
        '3' => [0b111, 0b001, 0b111, 0b001, 0b111],
        '4' => [0b101, 0b101, 0b111, 0b001, 0b001],
        '5' => [0b111, 0b100, 0b111, 0b001, 0b111],
        '6' => [0b111, 0b100, 0b111, 0b101, 0b111],
        '7' => [0b111, 0b001, 0b001, 0b010, 0b010],
        '8' => [0b111, 0b101, 0b111, 0b101, 0b111],
        '9' => [0b111, 0b101, 0b111, 0b001, 0b111],
        'A' => [0b010, 0b101, 0b111, 0b101, 0b101],
        'B' => [0b110, 0b101, 0b110, 0b101, 0b110],
        'C' => [0b111, 0b100, 0b100, 0b100, 0b111],
        'D' => [0b110, 0b101, 0b101, 0b101, 0b110],
        'E' => [0b111, 0b100, 0b110, 0b100, 0b111],
        'G' => [0b111, 0b100, 0b101, 0b101, 0b111],
        'I' => [0b111, 0b010, 0b010, 0b010, 0b111],
        'K' => [0b101, 0b101, 0b110, 0b101, 0b101],
        'L' => [0b100, 0b100, 0b100, 0b100, 0b111],
        'M' => [0b101, 0b111, 0b111, 0b101, 0b101],
        'N' => [0b111, 0b101, 0b101, 0b101, 0b101],
        'O' => [0b111, 0b101, 0b101, 0b101, 0b111],
        'Q' => [0b111, 0b101, 0b101, 0b111, 0b001],
        'R' => [0b110, 0b101, 0b110, 0b101, 0b101],
        'W' => [0b101, 0b101, 0b111, 0b111, 0b101],
        'Y' => [0b101, 0b101, 0b010, 0b010, 0b010],
        '-' => [0b000, 0b000, 0b111, 0b000, 0b000],
        _ => [0b000, 0b000, 0b000, 0b000, 0b000],
    }
}

/// 9. `v47` Negative-class distractor: archival Kodak Q-13 color-checker /
///    grayscale step wedge (`Black`, `White`, `Cyan`, `Magenta`, `Yellow`
///    patches + small crisp printed labels) and/or cm/inch archival scale ruler
///    along the top or side dark border/margin strictly outside `content_bbox`.
#[allow(clippy::too_many_arguments)]
pub fn apply_archival_colorbar_ruler(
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
    if prob <= 0.0 || w < 24 || h < 24 || buf.len() < (w as usize) * (h as usize) * 3 {
        return;
    }
    let mut rng = ChaCha8Rng::seed_from_u64(file_seed ^ TAG_ARCHIVAL_COLORBAR_RULER);
    if rng.gen::<f32>() >= prob {
        return;
    }

    let gap = 2u32;
    let (top_sp, left_sp, right_sp) = match content_bbox {
        Some([bx0, by0, bx1, _by1]) => (
            by0.saturating_sub(gap),
            bx0.saturating_sub(gap),
            w.saturating_sub(1).saturating_sub(bx1).saturating_sub(gap),
        ),
        None => (
            avail_margins[1].max(h / 12),
            avail_margins[0].max(w / 12),
            avail_margins[2].max(w / 12),
        ),
    };

    const MIN_THICK: u32 = 6;
    let mut candidates: Vec<(u8, u32)> = Vec::with_capacity(3);
    if top_sp >= MIN_THICK && w >= 24 {
        candidates.push((0, top_sp));
    }
    if left_sp >= MIN_THICK && h >= 24 {
        candidates.push((1, left_sp));
    }
    if right_sp >= MIN_THICK && h >= 24 {
        candidates.push((2, right_sp));
    }
    if candidates.is_empty() {
        return;
    }

    // Bias ~50% top, ~25% left, ~25% right among eligible edges.
    let edge_pick = if top_sp >= MIN_THICK && w >= 24 && rng.gen::<f32>() < 0.50 {
        (0u8, top_sp)
    } else {
        candidates[rng.gen_range(0..candidates.len())]
    };
    let (edge, space) = edge_pick;

    let min_dim = w.min(h) as f32;
    let max_thick = space
        .min((min_dim * 0.065).round().max(10.0) as u32)
        .min(54);
    if max_thick < MIN_THICK {
        return;
    }
    let thick = if max_thick > MIN_THICK {
        rng.gen_range(MIN_THICK..=max_thick)
    } else {
        max_thick
    };
    let slack = space.saturating_sub(thick).min(4);
    let offset = if slack > 0 {
        rng.gen_range(0..=slack)
    } else {
        0
    };

    let long_dim = if edge == 0 { w } else { h };
    let max_span = long_dim.saturating_sub(4);
    if max_span < 20 {
        return;
    }
    let span = ((long_dim as f32) * rng.gen_range(0.38..0.72))
        .round()
        .clamp(20.0, max_span as f32) as u32;
    let start_max = long_dim.saturating_sub(span).saturating_sub(2).max(2);
    let start_u = if start_max > 2 {
        rng.gen_range(2..=start_max)
    } else {
        2
    };

    // 0 = Kodak Q-13 color + step wedge, 1 = cm/inch ruler, 2 = both side-by-side.
    let mode = if span >= 52 {
        let r: f32 = rng.gen();
        if r < 0.40 {
            0u8
        } else if r < 0.65 {
            1u8
        } else {
            2u8
        }
    } else if rng.gen_bool(0.60) {
        0u8
    } else {
        1u8
    };

    let seed32 = (file_seed as u32) ^ 0xA4C1_4B13;
    let paint_uv = |buf: &mut [f32], u: u32, v: u32, col: [f32; 3]| {
        if u >= span || v >= thick {
            return;
        }
        let (x, y) = match edge {
            0 => (start_u + u, offset + v),
            1 => (offset + v, start_u + u),
            _ => (w.saturating_sub(1).saturating_sub(offset + v), start_u + u),
        };
        if x >= w || y >= h || !outside_content_bbox(x, y, content_bbox) {
            return;
        }
        let micro =
            (((x.wrapping_mul(37) ^ y.wrapping_mul(17) ^ seed32) >> 16) & 15) as f32 - 7.5;
        let idx = ((y * w + x) * 3) as usize;
        for c in 0..3 {
            buf[idx + c] = (col[c] + micro * 0.28).clamp(0.0, 255.0);
        }
    };

    let draw_text_uv =
        |buf: &mut [f32], u0: u32, v0: u32, text: &str, scale: u32, col: [f32; 3]| {
            let mut cur_u = u0;
            for ch in text.chars() {
                if edge != 0 && ch == ' ' {
                    cur_u += 2 * scale;
                    continue;
                }
                let rows = glyph_3x5(ch);
                for (ry, &bits) in rows.iter().enumerate() {
                    for rx in 0..3u32 {
                        if ((bits >> (2 - rx)) & 1) != 0 {
                            for sy in 0..scale {
                                for sx in 0..scale {
                                    if edge == 0 {
                                        paint_uv(
                                            buf,
                                            cur_u + rx * scale + sx,
                                            v0 + (ry as u32) * scale + sy,
                                            col,
                                        );
                                    } else {
                                        // Vertical edges (edge == 1 / 2) map u -> y, v -> +/-x:
                                        // draw upright 3x5 glyphs stacked along u so characters are
                                        // never 90-degree rotated or mirrored.
                                        let vx = if edge == 1 {
                                            v0 + rx * scale + sx
                                        } else {
                                            v0 + (3 * scale - 1) - (rx * scale + sx)
                                        };
                                        paint_uv(
                                            buf,
                                            cur_u + (ry as u32) * scale + sy,
                                            vx,
                                            col,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                cur_u += if edge == 0 { 4 * scale } else { 6 * scale };
            }
        };

    // Subtle dark archival border strip behind the card/ruler.
    for v in 0..thick {
        for u in 0..span {
            paint_uv(buf, u, v, [18.0, 18.0, 20.0]);
        }
    }

    let draw_kodak_q13 = |buf: &mut [f32], u_start: u32, sec_len: u32| {
        if sec_len < 16 {
            return;
        }
        // Matte dark charcoal Q-13 card backing.
        for v in 0..thick {
            for u in u_start..(u_start + sec_len) {
                let rim = v == 0 || v + 1 == thick || u == u_start || u + 1 == u_start + sec_len;
                let bg = if rim {
                    [14.0, 14.0, 16.0]
                } else {
                    [28.0, 28.0, 30.0]
                };
                paint_uv(buf, u, v, bg);
            }
        }

        let has_hdr = thick >= 14 && sec_len >= if edge == 0 { 48 } else { 54 };
        let patch_v0 = if has_hdr { 7 } else { 1 };
        let patch_v1 = thick.saturating_sub(1);
        let patch_h = patch_v1.saturating_sub(patch_v0);
        if has_hdr {
            let (hdr_u, hdr_v) = if edge == 0 {
                (u_start + 3, 1)
            } else {
                (u_start + 2, 2)
            };
            draw_text_uv(buf, hdr_u, hdr_v, "KODAK Q13", 1, [224.0, 224.0, 220.0]);
        }

        // Core Kodak patches always include White, Yellow, Cyan, Magenta, Black (+ R/G/B when wide).
        const BASE_PATCHES: [([f32; 3], &str, bool); 5] = [
            ([242.0, 242.0, 238.0], "W", true),
            ([236.0, 212.0, 26.0], "Y", true),
            ([22.0, 168.0, 214.0], "C", true),
            ([204.0, 40.0, 126.0], "M", false),
            ([18.0, 18.0, 20.0], "K", false),
        ];
        const EXT_PATCHES: [([f32; 3], &str, bool); 8] = [
            ([242.0, 242.0, 238.0], "W", true),
            ([236.0, 212.0, 26.0], "Y", true),
            ([22.0, 168.0, 214.0], "C", true),
            ([204.0, 40.0, 126.0], "M", false),
            ([202.0, 44.0, 40.0], "R", false),
            ([36.0, 152.0, 70.0], "G", false),
            ([34.0, 66.0, 166.0], "B", false),
            ([18.0, 18.0, 20.0], "K", false),
        ];

        let inner_u0 = u_start + 2;
        let inner_len = sec_len.saturating_sub(4);
        let color_len = (inner_len * 52 / 100).max(10);
        let wedge_u0 = inner_u0 + color_len + 2;
        let wedge_len = inner_len.saturating_sub(color_len + 2);

        let patches: &[([f32; 3], &str, bool)] = if color_len >= 48 {
            &EXT_PATCHES
        } else {
            &BASE_PATCHES
        };
        let n_col = patches.len() as u32;
        for (pi, &(col, lbl, dark_txt)) in patches.iter().enumerate() {
            let pu0 = inner_u0 + (pi as u32 * color_len) / n_col;
            let pu1 = inner_u0 + ((pi as u32 + 1) * color_len) / n_col;
            let draw_u1 = if pu1 > pu0 + 2 { pu1 - 1 } else { pu1 };
            for v in patch_v0..patch_v1 {
                for u in pu0..draw_u1 {
                    paint_uv(buf, u, v, col);
                }
            }
            let pw = draw_u1.saturating_sub(pu0);
            let (need_pw, need_ph) = if edge == 0 { (5, 7) } else { (7, 5) };
            if pw >= need_pw && patch_h >= need_ph {
                let txt_col = if dark_txt {
                    [20.0, 20.0, 22.0]
                } else {
                    [236.0, 236.0, 232.0]
                };
                let (lu, lv) = if edge == 0 {
                    (pu0 + (pw - 3) / 2, patch_v0 + (patch_h - 5) / 2)
                } else {
                    (pu0 + (pw - 5) / 2, patch_v0 + (patch_h - 3) / 2)
                };
                draw_text_uv(buf, lu, lv, lbl, 1, txt_col);
            }
        }

        // Grayscale step wedge (White -> Black steps).
        if wedge_len >= 10 {
            let n_steps: u32 = if wedge_len >= 40 { 8 } else { 5 };
            for si in 0..n_steps {
                let su0 = wedge_u0 + (si * wedge_len) / n_steps;
                let su1 = wedge_u0 + ((si + 1) * wedge_len) / n_steps;
                let draw_u1 = if su1 > su0 + 2 { su1 - 1 } else { su1 };
                let t = si as f32 / (n_steps.saturating_sub(1).max(1)) as f32;
                let lum = 238.0 * (1.0 - t) + 20.0 * t;
                let step_col = [lum, lum, (lum - 1.5).clamp(0.0, 255.0)];
                for v in patch_v0..patch_v1 {
                    for u in su0..draw_u1 {
                        paint_uv(buf, u, v, step_col);
                    }
                }
            }
        }
    };

    let light_ruler = rng.gen_bool(0.65);
    let is_cm = rng.gen_bool(0.65);
    let draw_scale_ruler = |buf: &mut [f32], u_start: u32, sec_len: u32| {
        if sec_len < 16 {
            return;
        }
        let (bg, fg, rim) = if light_ruler {
            ([230.0, 228.0, 222.0], [22.0, 22.0, 24.0], [160.0, 158.0, 152.0])
        } else {
            ([28.0, 30.0, 34.0], [234.0, 232.0, 226.0], [16.0, 18.0, 20.0])
        };
        for v in 0..thick {
            for u in u_start..(u_start + sec_len) {
                let is_rim = v == 0 || v + 1 == thick || u == u_start || u + 1 == u_start + sec_len;
                paint_uv(buf, u, v, if is_rim { rim } else { bg });
            }
        }

        let major_step = if is_cm {
            (sec_len / 5).clamp(8, 28)
        } else {
            (sec_len / 3).clamp(12, 36)
        };
        let half_step = (major_step / 2).max(4);
        let fine_step = (major_step / 5).max(2);

        let tick_maj_h = ((thick as f32 * 0.55).round() as u32).clamp(3, thick.saturating_sub(2));
        let tick_half_h = ((thick as f32 * 0.36).round() as u32).clamp(2, tick_maj_h);
        let tick_fine_h = ((thick as f32 * 0.22).round() as u32).clamp(1, tick_half_h);

        let inner_len = sec_len.saturating_sub(4);
        let mut tick_idx = 0u32;
        for du in 0..inner_len {
            let u = u_start + 2 + du;
            let th = if du % major_step == 0 {
                let val_str = tick_idx.to_string();
                tick_idx += 1;
                let need_u = if edge == 0 {
                    6
                } else {
                    (val_str.len() as u32) * 6 + 2
                };
                if thick >= 10 && du + need_u < inner_len {
                    draw_text_uv(buf, u + 2, 1, &val_str, 1, fg);
                }
                tick_maj_h
            } else if du % half_step == 0 {
                tick_half_h
            } else if du % fine_step == 0 {
                tick_fine_h
            } else {
                0
            };
            if th > 0 {
                let v0 = thick.saturating_sub(1).saturating_sub(th);
                for v in v0..thick.saturating_sub(1) {
                    paint_uv(buf, u, v, fg);
                }
            }
        }
        if thick >= 10 && sec_len >= 28 {
            let unit_lbl = if is_cm { "CM" } else { "IN" };
            let unit_u = if edge == 0 {
                u_start + sec_len.saturating_sub(11)
            } else {
                u_start + sec_len.saturating_sub(13)
            };
            draw_text_uv(buf, unit_u, 1, unit_lbl, 1, fg);
        }
    };

    match mode {
        0 => draw_kodak_q13(buf, 0, span),
        1 => draw_scale_ruler(buf, 0, span),
        _ => {
            let q13_len = (span * 56 / 100).max(20);
            let gap_u = 2u32;
            let ruler_len = span.saturating_sub(q13_len + gap_u);
            draw_kodak_q13(buf, 0, q13_len);
            if ruler_len >= 16 {
                draw_scale_ruler(buf, q13_len + gap_u, ruler_len);
            }
        }
    }

    out.archival_colorbar_present = true;
}

/// 10. `v47` Left-edge header-graze occlusion (`x in 0.03..0.18 W`):
///     applies a mild-to-moderate translucent glare or thumb/folder edge shadow
///     grazing the left-edge clef/key/time-signature region while preserving
///     residual stroke contrast `>= 0.15` so notation remains readable.
pub fn apply_header_graze(
    buf: &mut [f32],
    w: u32,
    h: u32,
    file_seed: u64,
    prob: f32,
    strength: f32,
    out: &mut BandFolderParams,
) {
    let prob = prob.clamp(0.0, 1.0);
    if prob <= 0.0 || w < 24 || h < 24 || buf.len() < (w as usize) * (h as usize) * 3 {
        return;
    }
    let mut rng = ChaCha8Rng::seed_from_u64(file_seed ^ TAG_HEADER_GRAZE);
    if rng.gen::<f32>() >= prob {
        return;
    }

    let x_min = ((w as f32) * 0.03).floor() as u32;
    let x_max = (((w as f32) * 0.18).ceil() as u32).min(w.saturating_sub(1));
    if x_max <= x_min {
        return;
    }

    // Measure contrast inside the left header strip (and wider fallback if header is blank margin)
    // so blending strictly preserves residual stroke contrast >= 0.15.
    let mut lumas: Vec<f32> = Vec::with_capacity(((x_max - x_min + 1) * h) as usize);
    let step_y = (h / 160).max(1);
    for y in (0..h).step_by(step_y as usize) {
        for x in x_min..=x_max {
            let idx = ((y * w + x) * 3) as usize;
            lumas.push(0.299 * buf[idx] + 0.587 * buf[idx + 1] + 0.114 * buf[idx + 2]);
        }
    }
    lumas.sort_by(|a, b| a.total_cmp(b));
    let (p01, p95) = if lumas.len() >= 8 {
        let lo = lumas[lumas.len() / 100];
        let hi = lumas[(lumas.len() * 95) / 100];
        (lo, hi)
    } else {
        (0.0, 255.0)
    };
    let orig_contrast = ((p95 - p01) / 255.0).clamp(0.0, 1.0);
    let max_alpha = if orig_contrast > 0.16 {
        (1.0 - 0.18 / orig_contrast).clamp(0.0, 0.56)
    } else if orig_contrast <= 0.04 {
        0.28
    } else {
        0.0
    };
    if max_alpha < 0.02 {
        return;
    }

    let s = strength.clamp(0.25, 1.0);
    let peak_alpha = (rng.gen_range(0.28..0.52f32) * (0.72 + 0.28 * s)).min(max_alpha);
    if peak_alpha < 0.02 {
        return;
    }

    let roll: f32 = rng.gen();
    let kind = if roll < 0.45 {
        "glare"
    } else if roll < 0.75 {
        "thumb_shadow"
    } else {
        "folder_shadow"
    };

    let wf = w as f32;
    let hf = h as f32;
    let x_lo_f = x_min as f32;
    let x_hi_f = x_max as f32;
    let span_x = (x_hi_f - x_lo_f).max(1.0);

    match kind {
        "glare" => {
            let cx = wf * rng.gen_range(0.05..0.13);
            let cy = hf * rng.gen_range(0.18..0.82);
            let rx = (wf * rng.gen_range(0.035..0.075)).max(1.5);
            let ry = (hf * rng.gen_range(0.14..0.38)).max(4.0);
            let glare_rgb = [252.0f32, 250.0, 244.0];

            let y0 = ((cy - ry * 2.2).floor().max(0.0)) as u32;
            let y1 = ((cy + ry * 2.2).ceil() as u32).min(h.saturating_sub(1));
            for y in y0..=y1 {
                let dy = (y as f32 - cy) / ry;
                for x in x_min..=x_max {
                    let fx = x as f32;
                    let dx = (fx - cx) / rx;
                    let edge_fade = ((fx - x_lo_f) / (span_x * 0.16).max(1.0)).clamp(0.0, 1.0)
                        * ((x_hi_f - fx) / (span_x * 0.18).max(1.0)).clamp(0.0, 1.0);
                    let g = (-(dx * dx + dy * dy) * 0.85).exp() * edge_fade;
                    let a = (peak_alpha * g).clamp(0.0, max_alpha);
                    if a > 1e-4 {
                        let idx = ((y * w + x) * 3) as usize;
                        for c in 0..3 {
                            buf[idx + c] =
                                (buf[idx + c] * (1.0 - a) + glare_rgb[c] * a).clamp(0.0, 255.0);
                        }
                    }
                }
            }
        }
        "thumb_shadow" => {
            let cy = hf * rng.gen_range(0.20..0.80);
            let ry = (hf * rng.gen_range(0.07..0.18)).max(3.0);
            let x_reach = wf * rng.gen_range(0.10..0.17);
            let thumb_rgb = [66.0f32, 50.0, 42.0];

            let y0 = ((cy - ry * 1.8).floor().max(0.0)) as u32;
            let y1 = ((cy + ry * 1.8).ceil() as u32).min(h.saturating_sub(1));
            for y in y0..=y1 {
                let dy = (y as f32 - cy) / ry;
                for x in x_min..=x_max {
                    let fx = x as f32;
                    let dx = ((fx - x_lo_f) / (x_reach - x_lo_f).max(1.0)).max(0.0);
                    let d = dx.hypot(dy);
                    let body = if d <= 1.0 {
                        1.0
                    } else {
                        ((1.55 - d) / 0.55).clamp(0.0, 1.0)
                    };
                    let right_taper =
                        ((x_hi_f - fx) / (span_x * 0.14).max(1.0)).clamp(0.0, 1.0);
                    let a = (peak_alpha * body * body * right_taper).clamp(0.0, max_alpha);
                    if a > 1e-4 {
                        let idx = ((y * w + x) * 3) as usize;
                        for c in 0..3 {
                            buf[idx + c] =
                                (buf[idx + c] * (1.0 - a) + thumb_rgb[c] * a).clamp(0.0, 255.0);
                        }
                    }
                }
            }
        }
        _ => {
            // "folder_shadow": angled folder/binder flap edge shadow grazing left header zone.
            let x_mid = wf * rng.gen_range(0.08..0.14);
            let slope = rng.gen_range(-0.04..0.04f32);
            let penumbra = (span_x * 0.25).max(2.0);
            let folder_rgb = [42.0f32, 44.0, 50.0];
            let y0 = ((hf * 0.04).floor() as u32).min(h.saturating_sub(1));
            let y1 = ((hf * 0.96).ceil() as u32).min(h.saturating_sub(1));
            for y in y0..=y1 {
                let fy = y as f32;
                let x_edge = (x_mid + slope * (fy - 0.5 * hf)).clamp(x_lo_f + 1.0, x_hi_f - 1.0);
                let v_taper = ((fy - y0 as f32) / (hf * 0.05).max(1.0)).clamp(0.0, 1.0)
                    * ((y1 as f32 - fy) / (hf * 0.05).max(1.0)).clamp(0.0, 1.0);
                for x in x_min..=x_max {
                    let fx = x as f32;
                    let dist = fx - x_edge;
                    let sh = if dist <= 0.0 {
                        1.0
                    } else {
                        (1.0 - dist / penumbra).clamp(0.0, 1.0)
                    };
                    let right_taper =
                        ((x_hi_f - fx) / (span_x * 0.12).max(1.0)).clamp(0.0, 1.0);
                    let a = (peak_alpha * sh * sh * v_taper * right_taper).clamp(0.0, max_alpha);
                    if a > 1e-4 {
                        let idx = ((y * w + x) * 3) as usize;
                        for c in 0..3 {
                            buf[idx + c] =
                                (buf[idx + c] * (1.0 - a) + folder_rgb[c] * a).clamp(0.0, 255.0);
                        }
                    }
                }
            }
        }
    }

    out.header_graze_present = true;
    out.header_graze_kind = kind.to_string();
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
            lyre_clip_edge: "top".to_string(),
            lyre_clip_finish: "brass".to_string(),
            lyre_clip_width_px: 24,
            lyre_clip_depth_px: 10,
            stand_room_present: true,
            stand_room_wall_kind: "textured_wall".to_string(),
            stand_room_stand_luma: 22.5,
            stand_room_top_px: 16,
            book_block_edge: "right".to_string(),
            book_block_stripes: 5,
            book_block_width_px: 12,
            archival_colorbar_present: true,
            header_graze_present: true,
            header_graze_kind: "thumb_shadow".to_string(),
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
    fn lyre_clip_brass_and_chrome_deterministic_and_strictly_outside_content_bbox() {
        let (w, h) = (171u32, 133u32); // march_card proportions
        let orig = synthetic_sheet_buf(w, h);
        let ctx = base_ctx(w, h);
        let cfg = BandFolderConfig {
            enabled: true,
            lyre_clip_prob: 1.0,
            ..BandFolderConfig::disabled()
        };

        let a_res = {
            let mut a = orig.clone();
            let p = apply_band_folder_distractors(&mut a, w, h, 4242, &cfg, &ctx);
            (a, p)
        };
        let b_res = {
            let mut b = orig.clone();
            let p = apply_band_folder_distractors(&mut b, w, h, 4242, &cfg, &ctx);
            (b, p)
        };
        assert_eq!(a_res.0, b_res.0);
        assert_eq!(a_res.1, b_res.1);

        let mut seen_top = false;
        let mut seen_bottom = false;
        let mut seen_brass = false;
        let mut seen_chrome = false;
        for seed in 1u64..48 {
            let mut buf = orig.clone();
            let p = apply_band_folder_distractors(&mut buf, w, h, seed, &cfg, &ctx);
            assert!(p.lyre_clip_width_px >= 12);
            assert!(p.lyre_clip_depth_px >= 4);
            match p.lyre_clip_edge.as_str() {
                "top" => seen_top = true,
                "bottom" => seen_bottom = true,
                other => panic!("unexpected lyre_clip_edge: {other}"),
            }
            match p.lyre_clip_finish.as_str() {
                "brass" => seen_brass = true,
                "chrome" => seen_chrome = true,
                other => panic!("unexpected lyre_clip_finish: {other}"),
            }
            // Strict content_bbox safety: zero pixels modified inside [24..w-24, 24..h-24].
            for y in 24..=(h - 24) {
                for x in 24..=(w - 24) {
                    let i = ((y * w + x) * 3) as usize;
                    assert_eq!(&buf[i..i + 3], &orig[i..i + 3]);
                }
            }
        }
        assert!(seen_top && seen_bottom);
        assert!(seen_brass && seen_chrome);
    }

    #[test]
    fn stand_room_two_zone_backdrop_has_luma_12_34_stand_and_textured_top_zone() {
        let (w, h) = (180u32, 200u32);
        let orig = synthetic_sheet_buf(w, h);
        let ctx = base_ctx(w, h);
        let cfg = BandFolderConfig {
            enabled: true,
            stand_room_backdrop_prob: 1.0,
            ..BandFolderConfig::disabled()
        };

        let mut seen_wall = false;
        let mut seen_carpet = false;
        for seed in 1u64..32 {
            let mut buf = orig.clone();
            let p = apply_band_folder_distractors(&mut buf, w, h, seed, &cfg, &ctx);
            assert!(p.stand_room_present);
            assert!((12.0..=34.0).contains(&p.stand_room_stand_luma));
            assert!(p.stand_room_top_px >= 6 && p.stand_room_top_px < 20);
            match p.stand_room_wall_kind.as_str() {
                "textured_wall" => seen_wall = true,
                "textured_carpet" => seen_carpet = true,
                other => panic!("unexpected stand_room_wall_kind: {other}"),
            }

            // Bottom/side stand pixels must be matte black luma 12..=34.
            let i_stand = (((h - 1) * w + (w / 2)) * 3) as usize;
            let l_stand = 0.299 * buf[i_stand] + 0.587 * buf[i_stand + 1] + 0.114 * buf[i_stand + 2];
            assert!(
                (12.0..=34.0).contains(&l_stand),
                "seed {seed}: matte black stand luma {l_stand:.2} outside [12, 34]"
            );

            // Very top row behind top edge must show brighter room wall/carpet texture.
            let i_room = ((w / 2) * 3) as usize;
            let l_room = 0.299 * buf[i_room] + 0.587 * buf[i_room + 1] + 0.114 * buf[i_room + 2];
            assert!(
                l_room >= 45.0,
                "seed {seed}: room wall/carpet top zone too dark ({l_room:.1})"
            );

            // Content bbox [24..w-24, 24..h-24] strictly untouched.
            for y in 24..=(h - 24) {
                for x in 24..=(w - 24) {
                    let i = ((y * w + x) * 3) as usize;
                    assert_eq!(&buf[i..i + 3], &orig[i..i + 3]);
                }
            }
        }
        assert!(seen_wall && seen_carpet);
    }

    #[test]
    fn book_block_edge_renders_3_to_8_crisp_stripes_strictly_outside_margin() {
        let (w, h) = (180u32, 200u32);
        let orig = synthetic_sheet_buf(w, h);
        let ctx = base_ctx(w, h);
        let cfg = BandFolderConfig {
            enabled: true,
            book_block_edge_prob: 1.0,
            ..BandFolderConfig::disabled()
        };

        let mut seen_left = false;
        let mut seen_right = false;
        let mut seen_bottom = false;
        for seed in 1u64..48 {
            let mut buf = orig.clone();
            let p = apply_band_folder_distractors(&mut buf, w, h, seed, &cfg, &ctx);
            assert!((3..=8).contains(&p.book_block_stripes));
            assert!(p.book_block_width_px >= 6 && p.book_block_width_px <= 18);
            match p.book_block_edge.as_str() {
                "left" => seen_left = true,
                "right" => seen_right = true,
                "bottom" => seen_bottom = true,
                other => panic!("unexpected book_block_edge: {other}"),
            }
            // Content bbox [24..w-24, 24..h-24] strictly untouched.
            for y in 24..=(h - 24) {
                for x in 24..=(w - 24) {
                    let i = ((y * w + x) * 3) as usize;
                    assert_eq!(&buf[i..i + 3], &orig[i..i + 3]);
                }
            }
        }
        assert!(seen_left && seen_right && seen_bottom);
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

    #[test]
    fn comb_punch_and_lyre_clip_anchor_to_paper_edge_inside_stand_bands() {
        let (w, h) = (220u32, 240u32);
        let orig = synthetic_sheet_buf(w, h);
        let ctx = BandFolderContext {
            avail_margins: [40, 40, 40, 40],
            content_bbox: Some([44, 44, w - 44, h - 44]),
            desk_rgb: [48.0, 44.0, 40.0],
            strength: 0.7,
            has_existing_binding: false,
            has_existing_stamp: false,
            skip_ditto_tint: false,
            has_existing_scanner_border: false,
        };
        let stand_bands = [18u32, 22, 16, 14];
        let mut saw_comb = false;
        let mut saw_lyre = false;
        for seed in 1u64..40 {
            let mut buf_comb = orig.clone();
            let mut out_comb = BandFolderParams::default();
            apply_comb_punch_holes(
                &mut buf_comb,
                w,
                h,
                seed,
                1.0,
                [ctx.avail_margins[0], ctx.avail_margins[1]],
                stand_bands,
                ctx.desk_rgb,
                &mut out_comb,
            );
            if out_comb.comb_punch_count > 0 {
                saw_comb = true;
                // Outer stand_bands backdrop pixels must be completely untouched.
                for y in 0..h {
                    for x in 0..w {
                        let in_stand = x < stand_bands[0]
                            || x >= w - stand_bands[2]
                            || y < stand_bands[1]
                            || y >= h - stand_bands[3];
                        if in_stand {
                            let i = ((y * w + x) * 3) as usize;
                            assert_eq!(
                                &buf_comb[i..i + 3],
                                &orig[i..i + 3],
                                "comb_punch drew onto stand_bands at ({x},{y}) seed={seed}"
                            );
                        }
                    }
                }
            }

            let mut buf_lyre = orig.clone();
            let mut out_lyre = BandFolderParams::default();
            apply_flip_folder_lyre_clip(
                &mut buf_lyre,
                w,
                h,
                seed,
                1.0,
                ctx.avail_margins,
                ctx.content_bbox,
                stand_bands,
                false,
                &mut out_lyre,
            );
            if !out_lyre.lyre_clip_edge.is_empty() {
                saw_lyre = true;
                for y in 0..h {
                    for x in 0..w {
                        let in_stand = x < stand_bands[0]
                            || x >= w - stand_bands[2]
                            || y < stand_bands[1]
                            || y >= h - stand_bands[3];
                        if in_stand {
                            let i = ((y * w + x) * 3) as usize;
                            assert_eq!(
                                &buf_lyre[i..i + 3],
                                &orig[i..i + 3],
                                "lyre_clip drew onto stand_bands at ({x},{y}) seed={seed}"
                            );
                        }
                    }
                }
            }
        }
        assert!(saw_comb && saw_lyre);
    }

    #[test]
    fn archival_colorbar_ruler_deterministic_strictly_outside_content_bbox_and_handles_shapes() {
        for &(w, h) in &[(180u32, 220u32), (240u32, 160u32), (48u32, 48u32)] {
            let orig = synthetic_sheet_buf(w, h);
            let pad = if w < 64 { 10 } else { 24 };
            let ctx = BandFolderContext {
                avail_margins: [pad - 2, pad - 2, pad - 2, pad - 2],
                content_bbox: Some([pad, pad, w - pad, h - pad]),
                desk_rgb: [48.0, 44.0, 40.0],
                strength: 0.7,
                has_existing_binding: false,
                has_existing_stamp: false,
                skip_ditto_tint: false,
                has_existing_scanner_border: false,
            };
            let cfg = BandFolderConfig {
                enabled: true,
                archival_colorbar_ruler_prob: 1.0,
                ..BandFolderConfig::disabled()
            };

            let mut a = orig.clone();
            let mut b = orig.clone();
            let pa = apply_band_folder_distractors(&mut a, w, h, 31415, &cfg, &ctx);
            let pb = apply_band_folder_distractors(&mut b, w, h, 31415, &cfg, &ctx);
            assert_eq!(a, b);
            assert_eq!(pa, pb);
            assert!(pa.archival_colorbar_present);

            // Strictly outside content_bbox: zero pixels modified inside [pad..=w-pad, pad..=h-pad].
            for seed in 1u64..16 {
                let mut buf = orig.clone();
                let p = apply_band_folder_distractors(&mut buf, w, h, seed, &cfg, &ctx);
                assert!(p.archival_colorbar_present);
                for y in pad..=(h - pad) {
                    for x in pad..=(w - pad) {
                        let i = ((y * w + x) * 3) as usize;
                        assert_eq!(
                            &buf[i..i + 3],
                            &orig[i..i + 3],
                            "archival_colorbar touched content_bbox at ({x},{y}) for {w}x{h} seed={seed}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn header_graze_deterministic_in_left_header_region_and_preserves_contrast() {
        let (w, h) = (200u32, 240u32);
        let mut orig = vec![245.0f32; (w as usize) * (h as usize) * 3];
        // Staff lines & header strokes spanning across x in 0.03..0.18 W (6..36 px).
        for &sy in &[40u32, 48, 56, 64, 72, 120, 128, 136, 144, 152] {
            for x in 10..(w - 20) {
                let i = ((sy * w + x) * 3) as usize;
                orig[i] = 20.0;
                orig[i + 1] = 20.0;
                orig[i + 2] = 22.0;
            }
        }
        let ctx = base_ctx(w, h);
        let cfg = BandFolderConfig {
            enabled: true,
            header_graze_prob: 1.0,
            ..BandFolderConfig::disabled()
        };

        let mut a = orig.clone();
        let mut b = orig.clone();
        let pa = apply_band_folder_distractors(&mut a, w, h, 4747, &cfg, &ctx);
        let pb = apply_band_folder_distractors(&mut b, w, h, 4747, &cfg, &ctx);
        assert_eq!(a, b);
        assert_eq!(pa, pb);
        assert!(pa.header_graze_present);

        let mut seen_glare = false;
        let mut seen_thumb = false;
        let mut seen_folder = false;
        let x_lo = ((w as f32) * 0.03).floor() as u32;
        let x_hi = (((w as f32) * 0.18).ceil() as u32).min(w - 1);

        for seed in 1u64..40 {
            let mut buf = orig.clone();
            let p = apply_band_folder_distractors(&mut buf, w, h, seed, &cfg, &ctx);
            assert!(p.header_graze_present);
            match p.header_graze_kind.as_str() {
                "glare" => seen_glare = true,
                "thumb_shadow" => seen_thumb = true,
                "folder_shadow" => seen_folder = true,
                other => panic!("unexpected header_graze_kind: {other}"),
            }

            // Pixels strictly outside x in 0.03..0.18 W must be untouched by header_graze.
            for y in 0..h {
                for x in (x_hi + 1)..w {
                    let i = ((y * w + x) * 3) as usize;
                    assert_eq!(&buf[i..i + 3], &orig[i..i + 3]);
                }
            }

            // Residual stroke contrast in grazed region must stay >= 0.15.
            let mut min_ink = 255.0f32;
            let mut max_pap = 0.0f32;
            for y in 40..=72 {
                for x in (x_lo + 4)..x_hi {
                    let i = ((y * w + x) * 3) as usize;
                    let luma = 0.299 * buf[i] + 0.587 * buf[i + 1] + 0.114 * buf[i + 2];
                    if orig[i] < 50.0 {
                        min_ink = min_ink.min(luma);
                    } else {
                        max_pap = max_pap.max(luma);
                    }
                }
            }
            let residual_contrast = (max_pap - min_ink) / 255.0;
            assert!(
                residual_contrast >= 0.15,
                "seed {seed}: residual contrast {residual_contrast:.3} < 0.15 (max_pap={max_pap:.1}, min_ink={min_ink:.1})"
            );
        }
        assert!(seen_glare && seen_thumb && seen_folder);
    }

    #[test]
    fn header_graze_runs_before_archival_colorbar_and_vertical_labels_are_upright() {
        // 1. Faint interior (contrast ~0.10 <= 0.16) + bright/dark outer colorbar:
        //    since header_graze runs BEFORE archival_colorbar_ruler, header_graze sees only
        //    the low-contrast interior and skips grazing, leaving header_graze_present == false
        //    and keeping the colorbar strip crisp.
        let (w, h) = (220u32, 220u32);
        let mut faint = vec![200.0f32; (w as usize) * (h as usize) * 3];
        for y in 40..180 {
            for x in 24..196 {
                if y % 8 == 0 {
                    let i = ((y * w + x) * 3) as usize;
                    faint[i] = 175.0;
                    faint[i + 1] = 175.0;
                    faint[i + 2] = 175.0;
                }
            }
        }
        let ctx_faint = BandFolderContext {
            avail_margins: [22, 22, 22, 22],
            content_bbox: Some([24, 24, w - 24, h - 24]),
            desk_rgb: [48.0, 44.0, 40.0],
            strength: 0.9,
            has_existing_binding: false,
            has_existing_stamp: false,
            skip_ditto_tint: false,
            has_existing_scanner_border: false,
        };
        let cfg_both = BandFolderConfig {
            enabled: true,
            archival_colorbar_ruler_prob: 1.0,
            header_graze_prob: 1.0,
            ..BandFolderConfig::disabled()
        };
        let params = apply_band_folder_distractors(&mut faint, w, h, 777, &cfg_both, &ctx_faint);
        assert!(params.archival_colorbar_present);
        assert!(
            !params.header_graze_present,
            "header_graze must run before archival_colorbar_ruler so outer colorbar does not inflate contrast"
        );

        // 2. Vertical side-edge (left and right) archival colorbar / ruler labels must render
        //    upright (not 90-deg rotated or mirrored). Verify by finding a left-edge and
        //    right-edge seed in mode 0/2 with thick >= 14 and checking that patch glyphs in
        //    column slices are upright (never mirrored/transposed).
        let orig = synthetic_sheet_buf(240, 320);
        let ctx_side = BandFolderContext {
            avail_margins: [36, 4, 36, 36], // block top (avail=4 < MIN_THICK=6), force edge 1 or 2
            content_bbox: Some([36, 4, 240 - 36, 320 - 36]),
            desk_rgb: [48.0, 44.0, 40.0],
            strength: 0.7,
            has_existing_binding: false,
            has_existing_stamp: false,
            skip_ditto_tint: false,
            has_existing_scanner_border: false,
        };
        let mut saw_left_c = false;
        let mut saw_right_c = false;
        let check_upright_c_in_cyan_patch = |buf: &[f32], x_lo: u32, x_hi: u32| -> bool {
            let mut dark_pts: Vec<(u32, u32)> = Vec::new();
            for y in 4..(320 - 36) {
                for x in x_lo..x_hi {
                    let i = ((y * 240 + x) * 3) as usize;
                    let (r, g, b) = (buf[i], buf[i + 1], buf[i + 2]);
                    if r < 40.0 && g < 40.0 && b < 40.0 {
                        // Check if surrounded vertically or horizontally by cyan ([22, 168, 214])
                        let mut cyan_nbrs = 0;
                        for (nx, ny) in [
                            (x.saturating_sub(2), y),
                            (x + 2, y),
                            (x, y.saturating_sub(3)),
                            (x, y + 3),
                        ] {
                            if nx < 240 && ny < 320 {
                                let ni = ((ny * 240 + nx) * 3) as usize;
                                if buf[ni] < 50.0 && buf[ni + 1] > 140.0 && buf[ni + 2] > 185.0 {
                                    cyan_nbrs += 1;
                                }
                            }
                        }
                        if cyan_nbrs >= 2 {
                            dark_pts.push((x, y));
                        }
                    }
                }
            }
            if dark_pts.len() != 9 {
                return false;
            }
            let min_x = dark_pts.iter().map(|p| p.0).min().unwrap();
            let max_x = dark_pts.iter().map(|p| p.0).max().unwrap();
            let min_y = dark_pts.iter().map(|p| p.1).min().unwrap();
            let max_y = dark_pts.iter().map(|p| p.1).max().unwrap();
            if max_x - min_x != 2 || max_y - min_y != 4 {
                return false;
            }
            let col_counts: [usize; 3] = [
                dark_pts.iter().filter(|p| p.0 == min_x).count(),
                dark_pts.iter().filter(|p| p.0 == min_x + 1).count(),
                dark_pts.iter().filter(|p| p.0 == min_x + 2).count(),
            ];
            col_counts == [5, 2, 2]
        };

        for seed in 1u64..200 {
            let mut buf = orig.clone();
            let mut out = BandFolderParams::default();
            apply_archival_colorbar_ruler(
                &mut buf,
                240,
                320,
                seed,
                1.0,
                ctx_side.avail_margins,
                ctx_side.content_bbox,
                &mut out,
            );
            assert!(out.archival_colorbar_present);
            let left_changed = (0..320).any(|y| {
                (0..34).any(|x| {
                    let i = ((y * 240 + x) * 3) as usize;
                    (buf[i] - orig[i]).abs() > 1.0
                })
            });
            let right_changed = (0..320).any(|y| {
                (206..240).any(|x| {
                    let i = ((y * 240 + x) * 3) as usize;
                    (buf[i] - orig[i]).abs() > 1.0
                })
            });
            if left_changed && !right_changed && check_upright_c_in_cyan_patch(&buf, 0, 34) {
                saw_left_c = true;
            }
            if right_changed && !left_changed && check_upright_c_in_cyan_patch(&buf, 206, 240) {
                saw_right_c = true;
            }
            if saw_left_c && saw_right_c {
                break;
            }
        }
        assert!(
            saw_left_c && saw_right_c,
            "expected upright 3x5 'C' glyph in cyan Q-13 patch on both left and right edges"
        );
    }
}
