//! `doc-photo-degrade`: realistic, deterministic document-to-phone-photo
//! degradation pipeline for OCR, document understanding, and computer-vision
//! training data.
//!
//! Applies, in order:
//! 1. Paper grain & speckles + paper aging (foxing, mottling, fibers, water damage)
//! 2. Ink & print degradation (fading, dropout, broken strokes, bleed-through, toner)
//! 3. Page bend (edge curl, book-spine gutter, hand-held ripple)
//! 4. Margin-safe perspective warp + photo framing (desk inset or tight crop clamped to quiet margins)
//! 5. Page rotation (canvas-expanding, no content loss)
//! 6. Ink-aware physical artifacts (tears, coffee stains, pencil marks, dog-ears, highlighter, fold creases)
//! 7. Heavy wear (washout zones, printer banding, streaks, toner bands, misregistration, eraser abrasion, stains)
//! 8. Defocus / tilt-shift blur + lighting (glare, shadow, vignette) + chromatic aberration
//! 9. Capture & handling artifacts (exposure, sensor banding, motion blur, fingerprints, tape, residue, holes, sticky notes)
//! 10. Sensor noise, capture downscale, and JPEG compression round-trip.
//!
//! All randomness derives from a seeded `ChaCha8Rng` (CPU) or deterministic
//! per-pixel GPU hash streams (WGPU backend, behind the optional `gpu` feature).
//! Every degraded output is paired with a [`DegradeParams`] record suitable for
//! JSON sidecars and ground-truth label reprojection ([`reproject`]).
//!
//! # Quick Start
//!
//! ```rust
//! use doc_photo_degrade::{BackendPreference, Degrader, DocumentProfile};
//! use image::{Rgb, RgbImage};
//!
//! let degrader = Degrader::builder()
//!     .profile(DocumentProfile::PhonePhoto)
//!     .strength(0.5)
//!     .backend(BackendPreference::Cpu)
//!     .scale_min(1.0)
//!     .build()?;
//!
//! let clean = RgbImage::from_pixel(64, 64, Rgb([255, 255, 255]));
//! let out = degrader.degrade_image(&clean, 42)?;
//! assert_eq!(
//!     (out.image.width(), out.image.height()),
//!     (out.params.width, out.params.height)
//! );
//! # Ok::<(), doc_photo_degrade::DegradeError>(())
//! ```

pub mod band_folder;
pub mod banks;
pub mod capture;
pub mod codecs;
pub mod degrader;
pub mod geometry;
#[cfg(feature = "gpu")]
pub mod gpu_backend;
pub mod ink;
pub mod masks;
pub mod morph_warp;
pub mod paper;
pub mod realism;
pub mod reproject;
pub mod variance_v3;
pub mod wear;

pub use band_folder::{BandFolderConfig, BandFolderContext, BandFolderParams};
pub use banks::{PaperWeaveProfile, WeaveStock};
pub use capture::{CaptureParams, SpiralBindingParams};
pub use codecs::{
    collect_inputs, decode_cache_cap, decode_image, encode_jpeg, set_decode_cache_cap,
    write_artifact,
};
pub use degrader::{
    ConfigOverrides, DegradeError, Degrader, DegraderBuilder, DocumentProfile, ProfileMix,
};
pub use geometry::{
    content_bbox, content_bbox_thresh, margin_safe_crop, quiet_margins, CornerDetachConfig,
};
#[cfg(feature = "gpu")]
pub use gpu_backend::Gpu;
pub use ink::{InkParams, PhiInkConfig, PhiInkOutcome};
pub use masks::{artifact_bits, DegradeMasks, MaskFormat, MaskRequest};
pub use morph_warp::{CreaseKinkParam, SvfCrumpleField};
pub use paper::{PaperParams, PaperStock, PulpInclusionConfig, StationeryStock, SurfaceBrdfParams};
pub use realism::{RealismConfig, ScannerMtfProfile};
pub use reproject::{
    bend_backward, bend_forward_exact, transform_bbox, transform_bbox_exact, transform_point_exact,
    transform_point_linear, transform_polygon, transform_polygon_exact, unproject_point_exact,
    ReprojectContext, ReprojectGrid, ReprojectedBoxNorm,
};
pub use wear::WearParams;

pub(crate) use geometry::sample_bilinear;

use codecs::{
    decode_jpeg_bytes, encode_jpeg_bytes, jpeg_roundtrip_shifted, resize_rgb_fir, vec_to_image,
    vec_to_image_with_lut,
};
use geometry::{
    apply_framing_eager_with_bg, apply_h, blend_px, compute_detached_corners, framed_dims,
    ink_grid, invert_3x3, pick_quiet_cell, sample_bilinear_fill, sample_remapped, solve_homography,
    spine_map_2d, stroke, BBoxAcc, DESK_BG, PAPER_BG,
};
use image::RgbImage;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Pipeline preset controlling which stages run at full fidelity vs skipped/coarsened.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Preset {
    /// All stages enabled at full fidelity.
    #[default]
    Full,
    /// Faster training preset: skips fine grain, chromatic aberration, and
    /// sensor noise, and coarsens ink/aging to keep topology-preserving defects.
    Reduced,
    /// Custom combination of individual stage toggles.
    Custom,
}

impl Preset {
    pub fn as_str(&self) -> &'static str {
        match self {
            Preset::Full => "full",
            Preset::Reduced => "reduced",
            Preset::Custom => "custom",
        }
    }
}

/// Output image format for CLI / batch workflows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OutputFormat {
    #[default]
    Png,
    Jpeg,
}

/// Compute backend selection preference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BackendPreference {
    /// Auto-enable WGPU when compiled with `gpu` and an adapter is available;
    /// otherwise fall back cleanly to CPU.
    #[default]
    Auto,
    /// Force CPU execution for all stages.
    Cpu,
    /// Require WGPU acceleration (return an error if no adapter is available).
    Gpu,
}

/// Fine-grained stage skip/coarsen toggles.
///
/// `Default` enables the full pipeline. `fast_banks` is orthogonal
/// (precomputed seeded noise banks + lighting field) and does not alter the
/// reported [`Preset`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StageToggles {
    pub skip_grain: bool,
    pub skip_bend: bool,
    pub skip_rotation: bool,
    pub skip_chromatic: bool,
    pub skip_noise: bool,
    pub coarsen_ink: bool,
    pub coarsen_aging: bool,
    pub fast_banks: bool,
}

impl StageToggles {
    /// Full-fidelity pipeline (all stages active).
    pub fn full() -> Self {
        Self::default()
    }

    /// Reduced pipeline preset (`skip_grain`, `skip_chromatic`, `skip_noise`,
    /// `coarsen_ink`, `coarsen_aging`).
    pub fn reduced() -> Self {
        Self {
            skip_grain: true,
            skip_bend: false,
            skip_rotation: false,
            skip_chromatic: true,
            skip_noise: true,
            coarsen_ink: true,
            coarsen_aging: true,
            fast_banks: false,
        }
    }

    /// Classify these toggles into a [`Preset`].
    pub fn preset(&self) -> Preset {
        let all = !self.skip_bend
            && !self.skip_rotation
            && self.skip_grain
            && self.skip_chromatic
            && self.skip_noise
            && self.coarsen_ink
            && self.coarsen_aging;
        let any = self.skip_bend
            || self.skip_rotation
            || self.skip_grain
            || self.skip_chromatic
            || self.skip_noise
            || self.coarsen_ink
            || self.coarsen_aging;
        if all {
            Preset::Reduced
        } else if any {
            Preset::Custom
        } else {
            Preset::Full
        }
    }

    pub fn preset_name(&self) -> &'static str {
        self.preset().as_str()
    }
}

/// Configuration for degrading a document page.
#[derive(Debug, Clone)]
pub struct DegradeConfig {
    /// Deterministic seed for this image.
    pub seed: u64,
    /// Global effect strength in `[0.0, 1.0]`.
    pub strength: f32,
    /// Optional JPEG quality override (`1..=100`). When `None`, sampled per image.
    pub jpeg_quality: Option<u8>,
    /// Cap input width before degradation (`0` = keep native width).
    pub max_width: u32,
    /// Optional training-resolution target width (`0` = off). Rescales
    /// absolute-pixel statistics by `k = train_width / src_width`.
    pub train_width: u32,
    /// Minimum random output downscale factor in `(0.0, 1.0]` (`1.0` = no downscale).
    pub scale_min: f32,
    /// Per-stage skip/coarsen toggles and fast-bank switch.
    pub toggles: StageToggles,
    /// Wave 2 & Wave 3 photorealism toggles (calibrated per [`DocumentProfile`]).
    pub realism: RealismConfig,
    /// Independent per-corner detachment from image edges (default: enabled for phone captures).
    pub corner_detach: CornerDetachConfig,
    /// Optional multi-task ground-truth mask export (default: [`MaskRequest::none()`],
    /// zero overhead when disabled).
    pub masks: MaskRequest,
    /// Active capture profile name recorded in [`DegradeParams::capture_profile`]
    /// (default `"phone-photo"`).
    pub capture_profile: String,
}

impl Default for DegradeConfig {
    fn default() -> Self {
        Self {
            seed: 0,
            strength: 0.5,
            jpeg_quality: None,
            max_width: 2480,
            train_width: 0,
            scale_min: 0.5,
            toggles: StageToggles::default(),
            realism: RealismConfig::default(),
            corner_detach: CornerDetachConfig::default(),
            masks: MaskRequest::none(),
            capture_profile: DocumentProfile::PhonePhoto.as_str().to_string(),
        }
    }
}

impl DegradeConfig {
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn with_strength(mut self, strength: f32) -> Self {
        self.strength = strength;
        self
    }

    pub fn with_preset(mut self, preset: Preset) -> Self {
        match preset {
            Preset::Full => self.toggles = StageToggles::full(),
            Preset::Reduced => {
                self.toggles = StageToggles::reduced();
                self.realism = RealismConfig::reduced();
            }
            Preset::Custom => {}
        }
        self
    }

    pub fn validate(&self) -> Result<(), String> {
        if !self.strength.is_finite() || !(0.0..=1.0).contains(&self.strength) {
            return Err(format!(
                "strength must be finite and in [0.0, 1.0], got {}",
                self.strength
            ));
        }
        if !self.scale_min.is_finite()
            || !(0.0..=1.0).contains(&self.scale_min)
            || self.scale_min <= 0.0
        {
            return Err(format!(
                "scale_min must be in (0, 1], got {}",
                self.scale_min
            ));
        }
        if !self.corner_detach.inset_prob.is_finite()
            || !(0.0..=1.0).contains(&self.corner_detach.inset_prob)
        {
            return Err(format!(
                "corner_detach.inset_prob must be finite and in [0.0, 1.0], got {}",
                self.corner_detach.inset_prob
            ));
        }
        for (name, range) in [
            (
                "corner_detach.inset_frac_range",
                self.corner_detach.inset_frac_range,
            ),
            (
                "corner_detach.offset_frac_range",
                self.corner_detach.offset_frac_range,
            ),
        ] {
            if !range[0].is_finite()
                || !range[1].is_finite()
                || !(0.0..=1.0).contains(&range[0])
                || !(0.0..=1.0).contains(&range[1])
                || range[0] > range[1]
            {
                return Err(format!(
                    "{name} must have finite values in [0.0, 1.0] with min <= max, got {range:?}"
                ));
            }
        }
        if let Some(q) = self.jpeg_quality {
            if !(1..=100).contains(&q) {
                return Err(format!("jpeg_quality must be 1..=100, got {q}"));
            }
        }
        for (name, p) in [
            (
                "oblique_keystone_moire_prob",
                self.realism.oblique_keystone_moire_prob,
            ),
            ("oblique_keystone_prob", self.realism.oblique_keystone_prob),
            ("screen_moire_prob", self.realism.screen_moire_prob),
            ("mobile_scanner_prob", self.realism.mobile_scanner_prob),
            (
                "archival_pdf_jbig2_prob",
                self.realism.archival_pdf_jbig2_prob,
            ),
            ("pwm_banding_prob", self.realism.pwm_banding_prob),
            ("low_page_fill_prob", self.realism.low_page_fill_prob),
            ("viewer_ui_chrome_prob", self.realism.viewer_ui_chrome_prob),
            (
                "binding_sliver_stamp_prob",
                self.realism.binding_sliver_stamp_prob,
            ),
            (
                "whatsapp_jpeg_tail_prob",
                self.realism.whatsapp_jpeg_tail_prob,
            ),
            ("sticky_prob", self.realism.sticky_prob),
            ("spiral_prob", self.realism.spiral_prob),
            ("iron_gall_prob", self.realism.iron_gall_prob),
            ("stationery_prob", self.realism.stationery_prob),
            ("phi_ink.m_bi_prob", self.realism.phi_ink.m_bi_prob),
            ("phi_ink.sdf_smin_prob", self.realism.phi_ink.sdf_smin_prob),
            (
                "phi_ink.chromatic_prob",
                self.realism.phi_ink.chromatic_prob,
            ),
            (
                "phi_ink.invert_polarity_prob",
                self.realism.phi_ink.invert_polarity_prob,
            ),
            (
                "phi_ink.cross_page_verso_prob",
                self.realism.phi_ink.cross_page_verso_prob,
            ),
            (
                "phi_ink.clean_anchor_prob",
                self.realism.phi_ink.clean_anchor_prob,
            ),
            ("stamp_graze_prob", self.realism.stamp_graze_prob),
            (
                "pencil_cross_staff_prob",
                self.realism.pencil_cross_staff_prob,
            ),
            ("wire_stand_arms_prob", self.realism.wire_stand_arms_prob),
            (
                "diagonal_watermark_prob",
                self.realism.diagonal_watermark_prob,
            ),
            (
                "structured_shadow_prob",
                self.realism.structured_shadow_prob,
            ),
            ("dual_cct_split_prob", self.realism.dual_cct_split_prob),
            (
                "band_folder.comb_punch_prob",
                self.realism.band_folder.comb_punch_prob,
            ),
            (
                "band_folder.band_stamp_prob",
                self.realism.band_folder.band_stamp_prob,
            ),
            (
                "band_folder.booklet_fold_prob",
                self.realism.band_folder.booklet_fold_prob,
            ),
            (
                "band_folder.ditto_copy_prob",
                self.realism.band_folder.ditto_copy_prob,
            ),
            (
                "band_folder.copier_border_prob",
                self.realism.band_folder.copier_border_prob,
            ),
            (
                "band_folder.lyre_clip_prob",
                self.realism.band_folder.lyre_clip_prob,
            ),
            (
                "band_folder.stand_room_backdrop_prob",
                self.realism.band_folder.stand_room_backdrop_prob,
            ),
            (
                "band_folder.book_block_edge_prob",
                self.realism.band_folder.book_block_edge_prob,
            ),
            (
                "band_folder.archival_colorbar_ruler_prob",
                self.realism.band_folder.archival_colorbar_ruler_prob,
            ),
            (
                "band_folder.header_graze_prob",
                self.realism.band_folder.header_graze_prob,
            ),
            ("defocus_tail_prob", self.realism.defocus_tail_prob),
            (
                "localized_glare_streak_prob",
                self.realism.localized_glare_streak_prob,
            ),
        ] {
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(format!("{name} must be finite and in [0.0, 1.0], got {p}"));
            }
        }
        for (name, opt_p) in [
            ("pencil_prob_cap", self.realism.pencil_prob_cap),
            ("highlighter_prob_cap", self.realism.highlighter_prob_cap),
        ] {
            if let Some(p) = opt_p {
                if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                    return Err(format!("{name} must be finite and in [0.0, 1.0], got {p}"));
                }
            }
        }
        if let Some(q) = self.realism.min_base_jpeg_quality {
            if !(1..=95).contains(&q) {
                return Err(format!("min_base_jpeg_quality must be 1..=95, got {q}"));
            }
        }
        if !self.realism.max_rotation_deg.is_finite()
            || !(0.0..=45.0).contains(&self.realism.max_rotation_deg)
        {
            return Err(format!(
                "max_rotation_deg must be finite and in [0.0, 45.0], got {}",
                self.realism.max_rotation_deg
            ));
        }
        Ok(())
    }
}

/// Output of degrading a single document image: degraded pixels, full
/// parameter provenance, and optional ground-truth supervision masks.
#[derive(Debug, Clone)]
pub struct DegradeResult {
    pub image: RgbImage,
    pub params: DegradeParams,
    /// Ground-truth supervision masks when `cfg.masks.any()` is true; `None` by default.
    pub masks: Option<DegradeMasks>,
}

fn default_schema_version() -> u32 {
    1
}

fn default_polarity() -> i8 {
    1
}

/// Every sampled degradation parameter, written alongside degraded images as a
/// JSON sidecar.
#[derive(Serialize, Deserialize, Debug, Clone, Default)]
pub struct DegradeParams {
    /// JSON sidecar schema version (default `1`).
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    pub input: String,
    pub output: String,
    pub file_seed: u64,
    pub strength: f32,
    /// Backend that executed the dense stages: `"cpu"` or `"gpu"`.
    pub backend: String,
    /// Pipeline preset: `"full"`, `"reduced"`, or `"custom"`.
    pub preset: String,
    /// Precomputed fast path (`--fast-banks`): tiled noise banks + lighting field.
    pub fast_banks: bool,
    pub width: u32,
    pub height: u32,
    /// Original input width before `max_width` / `train_width` resizing.
    #[serde(default)]
    pub orig_width: u32,
    /// Original input height before `max_width` / `train_width` resizing.
    #[serde(default)]
    pub orig_height: u32,
    // Training-resolution rescale (0 / 1.0 = full-res path)
    pub train_width: u32,
    pub src_width: u32,
    pub src_height: u32,
    pub rescale_k: f32,
    // Paper grain
    pub paper_grain_sigma: f32,
    pub paper_speckle_prob: f32,
    // Page bend / curl
    pub curl_side: String,
    pub curl_px: f32,
    pub curl_shade: f32,
    pub bend_spine_cx: f32,
    pub bend_spine_w: f32,
    /// 2D vertical parabolic staff arc amplitude in working-image px for `"spine"` bend (`0.0` = legacy 1D).
    #[serde(default)]
    pub bend_spine_arc_px: f32,
    pub bend_ripple_fx: f32,
    pub bend_ripple_fy: f32,
    pub bend_ripple_ph: f32,
    // Perspective warp
    pub perspective_max_frac: f32,
    pub corner_offsets: [[f32; 2]; 4],
    pub warp_fit_scale: f32,
    pub warp_out_px: f32,
    // Rotation (canvas expands so the page stays fully visible)
    pub rotation_deg: f32,
    /// True when the GPU backend fused deferred rotation + downscale in one affine dispatch.
    pub rot_scale_fused: bool,
    // Photo framing: desk inset vs tight crop (cuts clamped to quiet margins)
    pub frame_mode: String,
    pub frame_pad_px: [u32; 4],
    pub frame_cut_px: [u32; 4],
    /// Dark-pixel content bbox at framing time `[min_x, min_y, max_x, max_y]`.
    /// Accepts legacy `"frame_notation_bbox"` when deserializing.
    #[serde(alias = "frame_notation_bbox")]
    pub frame_content_bbox: [u32; 4],
    pub frame_quiet_px: [u32; 4],
    pub frame_safe_px: u32,
    // Lens geometry
    pub dist_k1: f32,
    pub dist_k2: f32,
    pub dist_fit_scale: f32,
    // Focus / blur
    pub focus_mode: String,
    pub focus_y: f32,
    pub focus_h: f32,
    pub tilt_sigma: f32,
    pub blur_sigma: f32,
    /// Normalized x-center of oblique tilt-shift focus band (`0.5` default).
    #[serde(default)]
    pub focus_x: f32,
    /// Oblique tilt-shift focus band angle in degrees `[0, 180)` (`0.0` = horizontal).
    #[serde(default)]
    pub focus_angle_deg: f32,
    /// Subtle handheld micro-shake primary trajectory angle in degrees `[0, 180)`.
    #[serde(default)]
    pub micro_shake_angle_deg: f32,
    /// Handheld micro-shake 2D trajectory arc length in pixels (`0.0` = off).
    #[serde(default)]
    pub micro_shake_len_px: f32,
    /// Handheld micro-shake 2D trajectory curvature / lateral-jitter ratio (`0.0` = 1D line or off).
    #[serde(default)]
    pub micro_shake_curvature: f32,
    // Lighting
    pub glare_center: [f32; 2],
    pub glare_radius: f32,
    pub glare_alpha: f32,
    pub shadow_angle_deg: f32,
    pub shadow_strength: f32,
    pub vignette_strength: f32,
    // Chromatic aberration
    pub ca_px: f32,
    // Linked degrade modules
    pub ink: InkParams,
    pub paper: PaperParams,
    pub wear: WearParams,
    pub capture: CaptureParams,
    // Output capture resolution scale
    pub scale_x: f32,
    pub scale_y: f32,
    // Physical artifacts
    pub tear_count: u32,
    pub stain_count: u32,
    pub pencil_count: u32,
    pub fold_corner: String,
    pub fold_creases: Vec<[f32; 3]>,
    pub highlight: String,
    // Sensor + compression
    pub noise_sigma: f32,
    pub jpeg_quality: u8,
    /// Pixel codec backend tag (e.g. `"zune"` or `"image"`).
    pub codec: String,
    // Wave 2 photorealism parameters (backward-compatible via serde(default))
    /// Mixed-illuminant warm-to-cool AWB gradient strength (`0.0` = off).
    #[serde(default)]
    pub awb_warm_cool_strength: f32,
    /// Smartphone ISP unsharp-mask (USM) halo strength (`0.0` = off).
    #[serde(default)]
    pub usm_strength: f32,
    /// Procedural desk surface texture (`"none"`, `"walnut"`, `"slate"`, `"cloth"`).
    #[serde(default)]
    pub desk_surface: String,
    /// Multi-scale 3D paper crumpling normal shading strength (`0.0` = off).
    #[serde(default)]
    pub crumple_strength: f32,
    /// Plastic sheet-protector diagonal specular sheen strength (`0.0` = off).
    #[serde(default)]
    pub sheen_strength: f32,
    /// True when the sheen pass emitted a localized diagonal specular glare streak.
    #[serde(default)]
    pub sheen_localized: bool,

    // --- Wave 3 (v0.3.0) backward-compatible fields (all #[serde(default)]) ---
    /// Independent per-corner detachment offsets `[dx, dy]` in working-image px (`[TL, TR, BR, BL]`).
    #[serde(default)]
    pub corner_detach_px: [[f32; 2]; 4],
    /// Independent per-corner detachment mode (`"inset"` | `"offset"` | `""` when legacy).
    #[serde(default)]
    pub corner_detach_modes: [String; 4],
    /// Paper micro-weave substrate (`"none"`, `"laid"`, `"wove"`, `"cold_press"`).
    #[serde(default)]
    pub paper_weave_stock: String,
    #[serde(default)]
    pub paper_weave_strength: f32,
    #[serde(default)]
    pub paper_laid_wire_px: f32,
    #[serde(default)]
    pub paper_laid_chain_px: f32,
    #[serde(default)]
    pub paper_wove_anisotropy: f32,
    #[serde(default)]
    pub paper_tooth_light_deg: f32,
    /// Pulp inclusions: curved cellulose fibers, rag threads, recycled flecks, lint & dust.
    #[serde(default)]
    pub cellulose_fiber_count: u32,
    #[serde(default)]
    pub cellulose_fiber_opacity: f32,
    #[serde(default)]
    pub rag_thread_count: u32,
    #[serde(default)]
    pub pulp_fleck_count: u32,
    #[serde(default)]
    pub surface_lint_count: u32,
    #[serde(default)]
    pub dust_mote_count: u32,
    /// Archival chemical paper aging (edge oxidation, ferric foxing, corner finger-oil, watermark).
    #[serde(default)]
    pub edge_oxidation_strength: f32,
    #[serde(default)]
    pub edge_oxidation_depths: [f32; 4],
    #[serde(default)]
    pub foxing_cluster_count: u32,
    #[serde(default)]
    pub foxing_halo_strength: f32,
    #[serde(default)]
    pub grease_patch_count: u32,
    #[serde(default)]
    pub grease_patch_strength: f32,
    #[serde(default)]
    pub watermark_style: String,
    #[serde(default)]
    pub watermark_strength: f32,
    /// Micro-surface paper BRDF stock & key optical parameters.
    #[serde(default)]
    pub paper_stock: String,
    #[serde(default)]
    pub brdf_albedo_ceil: f32,
    #[serde(default)]
    pub brdf_black_floor: f32,
    #[serde(default)]
    pub brdf_oba_strength: f32,
    #[serde(default)]
    pub brdf_spec_gain: f32,
    #[serde(default)]
    pub brdf_ink_spread: f32,
    /// 3D paper cockling, tooth bump, raking light, plate-mark & gutter emboss.
    #[serde(default)]
    pub cockle_relief_strength: f32,
    #[serde(default)]
    pub tooth_bump_strength: f32,
    #[serde(default)]
    pub raking_light_angle_deg: f32,
    #[serde(default)]
    pub raking_elevation_deg: f32,
    #[serde(default)]
    pub plate_mark_strength: f32,
    #[serde(default)]
    pub plate_mark_inset: [f32; 2],
    #[serde(default)]
    pub gutter_emboss_strength: f32,
    /// Camera optics, handheld phone shadow, bend normals, specular bloom, ISP tone & chroma.
    #[serde(default)]
    pub phone_shadow_strength: f32,
    #[serde(default)]
    pub phone_shadow_center: [f32; 2],
    #[serde(default)]
    pub phone_shadow_angle_deg: f32,
    #[serde(default)]
    pub phone_shadow_penumbra: f32,
    #[serde(default)]
    pub bend_normal_strength: f32,
    #[serde(default)]
    pub bend_light_vec: [f32; 3],
    #[serde(default)]
    pub ca_optical_center: [f32; 2],
    #[serde(default)]
    pub ca_cubic_weight: f32,
    #[serde(default)]
    pub field_curvature: f32,
    #[serde(default)]
    pub specular_bloom_strength: f32,
    #[serde(default)]
    pub specular_bloom_center: [f32; 2],
    #[serde(default)]
    pub specular_bloom_radius: f32,
    #[serde(default)]
    pub specular_bloom_aspect: f32,
    #[serde(default)]
    pub specular_bloom_angle_deg: f32,
    #[serde(default)]
    pub tone_black_lift: f32,
    #[serde(default)]
    pub tone_white_ceil: f32,
    #[serde(default)]
    pub tone_contrast: f32,
    /// Smartphone auto-exposure gamma EV shift (`0.0` = neutral).
    #[serde(default)]
    pub tone_gamma_ev: f32,
    /// Mild white-balance temperature + tint RGB channel gains (`[1, 1, 1]` = neutral).
    #[serde(default)]
    pub tone_wb_shift: [f32; 3],
    /// Uneven 2D ambient shadow/highlight variation strength (`0.0` = off).
    #[serde(default)]
    pub ambient_variation_strength: f32,
    #[serde(default)]
    pub chroma_noise_sigma: f32,
    #[serde(default)]
    pub hdr_shadow_boost: f32,
    #[serde(default)]
    pub double_jpeg_q1: u8,
    /// Physical marks, medium physics & environment.
    #[serde(default)]
    pub stain_ink_bleed: f32,
    #[serde(default)]
    pub crease_crack_strength: f32,
    #[serde(default)]
    pub drum_ghost_period_px: u32,
    #[serde(default)]
    pub drum_ghost_alpha: f32,
    #[serde(default)]
    pub thermal_fade: f32,
    #[serde(default)]
    pub thermal_tone: String,
    #[serde(default)]
    pub thermal_scratches: u32,
    #[serde(default)]
    pub scanner_edge_mask: u8,
    #[serde(default)]
    pub scanner_edge_width_px: u32,
    #[serde(default)]
    pub ccd_dust_lines: u32,
    #[serde(default)]
    pub ink_micro_grain_sigma: f32,
    #[serde(default)]
    pub ink_edge_feather_amp: f32,
    #[serde(default)]
    pub ink_halftone_amp: f32,
    #[serde(default)]
    pub stand_ledge_px: u32,
    #[serde(default)]
    pub edge_occluder_kind: String,
    #[serde(default)]
    pub edge_occluder_edge: u8,
    #[serde(default)]
    pub edge_occluder_pen_px: f32,
    #[serde(default)]
    pub tape_style: String,

    // --- Wave 4: VARIANCE.md v3 §4.1 & §4.3 real-world capture artifacts (all #[serde(default)]) ---
    /// Oblique stand keystone tilt angle in degrees (`0.0` = off, `>12.0` when active).
    #[serde(default)]
    pub oblique_keystone_deg: f32,
    /// Oblique keystone tilt axis (`"none"`, `"top"`, `"bottom"`, `"left"`, `"right"`).
    #[serde(default)]
    pub oblique_keystone_axis: String,
    /// Screen moiré RGB beat amplitude (`0.0` = off).
    #[serde(default)]
    pub screen_moire_strength: f32,
    /// Screen moiré spatial frequency (`0.0` = off).
    #[serde(default)]
    pub screen_moire_freq: f32,
    /// Mobile scanner-app adaptive thresholding mode (`"none"`, `"magic_color"`, `"adaptive_bw"`).
    #[serde(default)]
    pub mobile_scanner_mode: String,
    /// Mobile scanner-app adaptive thresholding blend strength (`0.0` = off).
    #[serde(default)]
    pub mobile_scanner_strength: f32,
    /// Archival PDF-scan quantization mode (`"none"`, `"jbig2_1bit"`, `"mrc"`).
    #[serde(default)]
    pub archival_pdf_mode: String,
    /// Archival PDF-scan 1-px thin-stroke dropout rate (`0.0` = off).
    #[serde(default)]
    pub archival_pdf_dropout: f32,
    /// Rolling-shutter / fluorescent / LED PWM horizontal banding strength (`0.0` = off).
    #[serde(default)]
    pub pwm_banding_strength: f32,
    /// PWM horizontal banding cycle count across image height (`0.0` = off).
    #[serde(default)]
    pub pwm_banding_cycles: f32,
    /// Uncropped low page-fill area fraction (`0.0` = off, `~0.55..=0.80` when active).
    #[serde(default)]
    pub low_page_fill_frac: f32,
    /// Uncropped low page-fill background scene (`"none"`, `"desk_wood"`, `"music_stand"`, `"piano_keybed"`, `"peeking_sheet"`).
    #[serde(default)]
    pub low_page_fill_bg: String,
    /// Digital viewer / app screenshot UI chrome style (`"none"`, `"dark_pdf"`, `"light_viewer"`, `"forscore"`).
    #[serde(default)]
    pub viewer_ui_style: String,
    /// Top viewer toolbar height in output px (`0` = off).
    #[serde(default)]
    pub viewer_ui_top_px: u32,
    /// Bottom viewer status / page-number bar height in output px (`0` = off).
    #[serde(default)]
    pub viewer_ui_bottom_px: u32,
    /// Right vertical viewer scrollbar width in output px (`0` = off).
    #[serde(default)]
    pub viewer_ui_scrollbar_px: u32,
    /// Opposite-page gutter sliver edge (`"none"`, `"left"`, `"right"`).
    #[serde(default)]
    pub opposite_sliver_edge: String,
    /// Opposite-page gutter sliver width fraction (`0.0` = off, strictly `<= 0.08`).
    #[serde(default)]
    pub opposite_sliver_frac: f32,
    /// Spiral binding wire edge (`"none"`, `"left"`, `"right"`).
    #[serde(default)]
    pub spiral_binding_edge: String,
    /// Spiral binding coil count (`0` = off).
    #[serde(default)]
    pub spiral_binding_coils: u32,
    /// Whether an archival library ink stamp was placed in a quiet margin.
    #[serde(default)]
    pub library_stamp_present: bool,
    /// Library ink stamp style (`"none"`, `"oval"`, `"rect"`).
    #[serde(default)]
    pub library_stamp_style: String,
    /// Whether the explicit WhatsApp / messaging JPEG tail (`q ∈ [40, 70]`) triggered.
    #[serde(default)]
    pub whatsapp_jpeg_tail: bool,
    /// Deterministic procedural Spiral / Wire-O / Plastic-Comb binding parameters.
    #[serde(default)]
    pub spiral_binding: SpiralBindingParams,
    /// Active capture profile name (e.g. `"sheet-music"`, `"phone-photo"`,
    /// `"photocopy-xerox"`, `"book-gutter-bend"`).
    #[serde(default)]
    pub capture_profile: String,
    /// Active page binding mode (e.g. `"none"`, `"spiral_left"`, `"spiral_right"`,
    /// `"spiral_top"`, `"comb"`, `"book_gutter"`).
    #[serde(default)]
    pub binding_mode: String,
    /// Active optical / scanner MTF profile (e.g. `"phone-optics"`,
    /// `"flatbed-archival-sharp"`, `"library-overhead"`, `"phone-soft"`).
    #[serde(default)]
    pub mtf_profile: String,
    /// Luma-gated iron-gall corrosion halo strength (`0.0` = off).
    #[serde(default)]
    pub iron_gall_strength: f32,
    /// Sparse acidic micro-pinholes punched near dense dark ink (`0` = off).
    #[serde(default)]
    pub iron_gall_pinholes: u32,
    /// Applied 20c-21c pre-printed stationery stock (`"none"`, `"yellow_legal_pad"`,
    /// `"graph_5mm"`, `"green_pad_grid"`, `"faint_gray_lined"`, `"ozalid_blue"`).
    #[serde(default)]
    pub stationery_stock: String,

    // --- Wave 5: VARIANCE.md v6.4 phys_v7 / G7 / G5 / V6 / V10 / V3 fields (all #[serde(default)]) ---
    /// Image polarity (`1` = normal dark-on-light, `-1` = inverted negative microfilm / dark-mode).
    #[serde(default = "default_polarity")]
    pub polarity: i8,
    /// Whether `M_bi` bimodal ink transfer (thin-stroke drop + thick-stroke bloom) fired.
    #[serde(default)]
    pub m_bi: bool,
    /// Whether SDF `smin` capillary pooling at stroke junctions fired.
    #[serde(default)]
    pub sdf_smin: bool,
    /// Applied Beer-Lambert chromatic ink (`"none"`, `"methyl_violet_ditto"`, `"ozalid_blue"`, `"sepia"`, `"cobalt"`).
    #[serde(default)]
    pub chromatic_ink: String,
    /// Active verso bleed mode (`"none"`, `"self_mirror"`, `"cross_page_synthetic"`).
    #[serde(default)]
    pub verso_mode: String,
    /// Whether `G7` clean-ink anchor preserved untouched ink inside the `Φ` mix.
    #[serde(default)]
    pub phi_clean_anchor: bool,
    /// Whether the archival library ink stamp grazed staves/headers (`G5`, `alpha ∈ [0.18, 0.32]`).
    #[serde(default)]
    pub library_stamp_grazed: bool,
    /// Number of pencil markings that crossed staff zones while preserving `>= 25%` contrast (`G5`).
    #[serde(default)]
    pub pencil_crossing_count: u32,
    /// Number of thin metallic crossing music-stand wire arms (`<= 0.35 sp` wide, `V6`).
    #[serde(default)]
    pub wire_stand_arms_count: u32,
    /// Whether the digital viewer UI rendered a vertical playhead / measure-highlight bar (`V10`).
    #[serde(default)]
    pub viewer_ui_playhead: bool,
    /// Digital viewer UI viewport theme (`"none"`, `"light"`, `"dark"`, `"sepia"`, `V10`).
    #[serde(default)]
    pub viewer_ui_theme: String,
    /// Purely geometric diagonal translucent watermark alpha (`0.0` = off, `<= 0.32`, `V10`).
    #[serde(default)]
    pub diagonal_watermark_alpha: f32,
    /// Structured shadow pattern (`"none"`, `"venetian_blinds"`, `"stand_silhouette"`, `"dual_umbra"`, `V3`).
    #[serde(default)]
    pub structured_shadow_kind: String,
    /// Structured shadow attenuation strength (`0.0` = off, `V3`).
    #[serde(default)]
    pub structured_shadow_strength: f32,
    /// Dual-CCT spatial lighting split temperatures in Kelvin `[k_warm, k_cool]` (`[0, 0]` = off, `V3`).
    #[serde(default)]
    pub dual_cct_kelvin: [u32; 2],

    // --- Wave 6: VARIANCE.md v6.5 Physical Band-Folder & Archival Scan Distractors ---
    /// Recorded provenance for `VARIANCE.md v6.5` Tier-1 / Tier-2 physical band-folder
    /// and archival scan distractors.
    #[serde(default)]
    pub band_folder: BandFolderParams,

    // --- Wave 7: MorphFree-4 coupled crease kinks, SVF ridged crumple & radial lens warp ---
    /// Coupled piecewise-linear dihedral crease kinks (`stage == 0` in `lighting_dims()`,
    /// `stage == 1` in `output_dims()`). Empty on flat/scanner profiles.
    #[serde(default)]
    pub crease_kinks: Vec<CreaseKinkParam>,
    /// Deterministic seed for SVF diffeomorphic ridged crumple (`0` = inactive).
    #[serde(default)]
    pub crumple_geom_seed: u64,
    /// Accepted peak SVF ridged crumple displacement in `lighting_dims()` px (`0.0` = inactive).
    #[serde(default)]
    pub crumple_geom_amp_px: f32,
    /// Coarse SVF ridged crumple grid resolution (`48` when active, `0` = inactive).
    #[serde(default)]
    pub crumple_geom_grid: u16,
    /// True when radial lens barrel/pincushion bowing (`dist_k1, dist_k2`) warped pixels.
    #[serde(default)]
    pub lens_warp_applied: bool,
}

/// Degrade an in-memory `RgbImage` on the CPU backend.
pub fn degrade_image(img: RgbImage, cfg: &DegradeConfig) -> Result<DegradeResult, String> {
    cfg.validate()?;
    #[cfg(feature = "gpu")]
    {
        degrade_image_inner(img, cfg, None)
    }
    #[cfg(not(feature = "gpu"))]
    {
        degrade_image_inner(img, cfg)
    }
}

/// Degrade an in-memory `RgbImage` with an optional shared WGPU [`Gpu`] context.
#[cfg(feature = "gpu")]
pub fn degrade_image_gpu(
    img: RgbImage,
    cfg: &DegradeConfig,
    gpu: Option<&Gpu>,
) -> Result<DegradeResult, String> {
    cfg.validate()?;
    degrade_image_inner(img, cfg, gpu)
}

/// Decode a PNG or JPEG file from disk and degrade it on the CPU backend.
pub fn degrade_file(path: &Path, cfg: &DegradeConfig) -> Result<DegradeResult, String> {
    cfg.validate()?;
    let img = decode_image(path)?;
    let mut res = degrade_image(img, cfg)?;
    res.params.input = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    Ok(res)
}

/// Decode a PNG or JPEG file from disk and degrade it with an optional shared
/// WGPU [`Gpu`] context.
#[cfg(feature = "gpu")]
pub fn degrade_file_gpu(
    path: &Path,
    cfg: &DegradeConfig,
    gpu: Option<&Gpu>,
) -> Result<DegradeResult, String> {
    cfg.validate()?;
    let img = decode_image(path)?;
    let mut res = degrade_image_gpu(img, cfg, gpu)?;
    res.params.input = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    Ok(res)
}

fn degrade_image_inner(
    mut img: RgbImage,
    cfg: &DegradeConfig,
    #[cfg(feature = "gpu")] gpu: Option<&Gpu>,
) -> Result<DegradeResult, String> {
    let file_seed = cfg.seed;
    let s = cfg.strength.clamp(0.0, 1.0);
    let max_width = cfg.max_width;
    let train_width = cfg.train_width;
    let scale_min = cfg.scale_min;
    let toggles = &cfg.toggles;

    #[cfg(feature = "gpu")]
    let use_gpu = gpu.is_some();
    #[cfg(not(feature = "gpu"))]
    let use_gpu = false;

    // Pre-degrade sizing: cap to `max_width`, then optionally rescale to
    // `train_width` in one bilinear pass.
    let (orig_width, orig_height) = (img.width(), img.height());
    if orig_width == 0 || orig_height == 0 {
        return Err("empty image".to_string());
    }
    let (mut tw, mut th) = (orig_width, orig_height);
    if max_width > 0 && tw > max_width {
        th = (orig_height as u64 * max_width as u64 / orig_width as u64).max(1) as u32;
        tw = max_width;
    }
    let (src_width, src_height) = (tw, th);
    let rescale_k = if train_width > 0 && tw > train_width {
        th = (th as u64 * train_width as u64 / tw as u64).max(1) as u32;
        tw = train_width;
        train_width as f32 / src_width as f32
    } else {
        1.0f32
    };
    if tw != img.width() || th != img.height() {
        img = resize_rgb_fir(img, tw, th, file_seed ^ 0x5253_5A31)?;
    }
    let (mut w, mut h) = (img.width(), img.height());
    if w == 0 || h == 0 {
        return Err("empty image".to_string());
    }
    let mut rng = ChaCha8Rng::seed_from_u64(file_seed);
    let backend = if use_gpu { "gpu" } else { "cpu" };

    // Optional per-stage timing probe (set DOC_PHOTO_DEGRADE_TIMING=1 or PHOTO_DEGRADE_TIMING=1).
    let timing = std::env::var("DOC_PHOTO_DEGRADE_TIMING").is_ok()
        || std::env::var("PHOTO_DEGRADE_TIMING").is_ok();
    let mut last = std::time::Instant::now();
    macro_rules! tick {
        ($name:expr) => {
            if timing {
                let now = std::time::Instant::now();
                eprintln!(
                    "stage {:>16}: {:7.1} ms",
                    $name,
                    (now - last).as_secs_f64() * 1000.0
                );
                #[allow(unused_assignments)]
                {
                    last = now;
                }
            }
        };
    }

    // Working buffer in 0..=255 floats, RGB interleaved, plus clean content bbox
    // measured before paper/BRDF/ink/bend/archival darkening or fading.
    let warp_thresh3 = if rescale_k < 1.0 { 600.0 } else { 384.0 };
    let mut clean_bbox_acc = BBoxAcc::default();
    let buf_len = (w as usize)
        .checked_mul(h as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| "image buffer size overflow".to_string())?;
    let mut buf: Vec<f32> = Vec::with_capacity(buf_len);
    for (x, y, p) in img.enumerate_pixels() {
        let (r, g, b) = (p[0] as f32, p[1] as f32, p[2] as f32);
        buf.push(r);
        buf.push(g);
        buf.push(b);
        clean_bbox_acc.fold(r + g + b, x, y, warp_thresh3);
    }
    let clean_content_bbox = clean_bbox_acc.bbox();

    // Optional pre-degrade clean luma snapshot for `clean_ink` mask (zero alloc when off).
    let clean_luma: Option<Vec<f32>> = if cfg.masks.clean_ink {
        Some(
            img.pixels()
                .map(|p| (p[0] as f32 + p[1] as f32 + p[2] as f32) / 3.0)
                .collect(),
        )
    } else {
        None
    };

    tick!("load+maxwidth");

    // --- 1. paper texture: grain + warm tint + sparse speckles ---
    let (paper_grain_sigma, paper_speckle_prob, warm) = if toggles.skip_grain {
        (0.0f32, 0.0f32, [0.0f32; 3])
    } else {
        (
            s * rng.gen_range(1.2..3.2) * rescale_k,
            s * rng.gen_range(0.0005..0.002),
            [
                rng.gen_range(2.0..7.0) * s,
                rng.gen_range(1.0..4.0) * s,
                -rng.gen_range(0.0..3.0) * s,
            ],
        )
    };
    if !toggles.skip_grain {
        #[allow(unused_mut)]
        let mut ran_gpu_grain = false;
        #[cfg(feature = "gpu")]
        if let Some(g) = gpu {
            use doc_photo_degrade_gpu::chain::ChainConfig;
            let grain_cfg = ChainConfig {
                grain_sigma: paper_grain_sigma,
                grain_seed: gpu_backend::grain_seed32(file_seed),
                grain_speckle_prob: paper_speckle_prob,
                grain_strength: s,
                grain_warm: warm,
                run_grain: true,
                ..ChainConfig::default()
            };
            let (grained, _, _) = g.try_chain(&buf, w, h, &grain_cfg)?;
            buf = grained;
            ran_gpu_grain = true;
        }
        if !ran_gpu_grain {
            if toggles.fast_banks {
                let gauss_bank = banks::generate_gauss_bank(
                    file_seed,
                    banks::TAG_GRAIN,
                    banks::BANK_TILE,
                    paper_grain_sigma,
                );
                let uni_bank =
                    banks::generate_uniform_bank(file_seed, banks::TAG_GRAIN, banks::BANK_TILE);
                let (ox, oy) = banks::bank_offset(&mut rng, banks::BANK_TILE);
                banks::apply_grain_banked(
                    &mut buf,
                    w,
                    h,
                    &gauss_bank,
                    &uni_bank,
                    banks::BANK_TILE,
                    ox,
                    oy,
                    paper_grain_sigma,
                    paper_speckle_prob,
                    s,
                    warm,
                );
            } else {
                for px in buf.as_chunks_mut::<3>().0 {
                    for c in 0..3 {
                        px[c] += gauss(&mut rng) * paper_grain_sigma + warm[c];
                    }
                    if rng.gen::<f32>() < paper_speckle_prob {
                        let d = rng.gen_range(10.0..35.0) * s;
                        px[0] -= d;
                        px[1] -= d;
                        px[2] -= d;
                    }
                }
            }
        }
        clamp_buf(&mut buf);
    }

    tick!("paper-grain");

    // --- 1a.5. laid / wove / cold-press 256×256 seamless micro-weave bank ---
    let weave_s = if cfg.realism.skip_paper_aging {
        banks::WeaveSample::default()
    } else {
        banks::apply_paper_weave(
            &mut buf,
            w,
            h,
            file_seed,
            s,
            rescale_k,
            &cfg.realism.paper_weave,
        )
    };

    // --- 1b. paper aging (foxing, mottling, fibers, water damage) ---
    let paper_p = if cfg.realism.skip_paper_aging {
        paper::PaperParams::default()
    } else {
        paper::apply_with(
            &mut buf,
            w,
            h,
            &mut rng,
            s,
            toggles.coarsen_aging,
            rescale_k,
        )
    };

    // --- 1b2. micro-surface paper BRDF base (albedo, Dmax, OBA, velvet, absorbance) ---
    let brdf_p = if cfg.realism.skip_paper_aging {
        paper::SurfaceBrdfParams::default()
    } else {
        let bp = paper::SurfaceBrdfParams::sample(
            cfg.realism.paper_stock,
            file_seed,
            s,
            cfg.realism.allow_ink_spread,
        );
        paper::apply_surface_brdf_base(&mut buf, w, h, file_seed, &bp);
        bp
    };

    // --- 1b3. Y-sorted curved cellulose fibers, recycled pulp flecks & lint ---
    let pulp_out = if cfg.realism.skip_paper_aging {
        paper::PulpInclusionOutcome::default()
    } else {
        paper::apply_pulp_inclusions(
            &mut buf,
            w,
            h,
            file_seed,
            s,
            rescale_k,
            &cfg.realism.pulp_inclusions,
        )
    };

    // --- 1b4. 20c-21c pre-printed stationery stock overlay (blended strictly under ink) ---
    let stationery_applied = if cfg.realism.skip_paper_aging {
        paper::StationeryStock::None
    } else if cfg.realism.stationery_stock != paper::StationeryStock::None
        || cfg.realism.stationery_prob > 0.0
    {
        let mut st_rng = ChaCha8Rng::seed_from_u64(file_seed ^ 0x5354_4154_494F_4E45);
        paper::apply_stationery_overlay(
            &mut buf,
            w,
            h,
            &mut st_rng,
            s,
            cfg.realism.stationery_stock,
            cfg.realism.stationery_prob,
            rescale_k,
        )
    } else {
        paper::StationeryStock::None
    };

    tick!("paper-aging");

    // --- 1c. ink & print degradation (fading, dropout, bleed-through) ---
    let verso_eligible =
        !cfg.realism.skip_ink_degrade && !toggles.coarsen_ink && s > 0.0 && w > 0 && h > 0;
    let cross_page_verso_planned = cfg.realism.phi_ink.enabled
        && ink::will_trigger_cross_page_verso(
            file_seed,
            s,
            w,
            h,
            cfg.realism.skip_ink_degrade,
            &cfg.realism.phi_ink,
            verso_eligible,
        );
    let ink_p = if cfg.realism.skip_ink_degrade {
        ink::InkParams::default()
    } else {
        ink::apply_with(
            &mut buf,
            w,
            h,
            &mut rng,
            s,
            toggles.coarsen_ink,
            rescale_k,
            cross_page_verso_planned,
        )
    };

    // --- 1c2. thermal receipt physics + ink micro-texture + porous ink spread + iron-gall ---
    let (thermal_fade, thermal_tone, thermal_scratches) =
        if !cfg.realism.skip_ink_degrade && cfg.realism.enable_thermal_physics {
            ink::apply_thermal_physics(&mut buf, w, h, &mut rng, s, rescale_k)
        } else {
            (0.0, "none".to_string(), 0)
        };
    let (ink_micro_grain_sigma, ink_edge_feather_amp, ink_halftone_amp) =
        if !cfg.realism.skip_ink_degrade && cfg.realism.enable_ink_micro_tex && s > 0.05 {
            let g_sig = s * if cfg.realism.xerox_heavy {
                rng.gen_range(12.0..20.0)
            } else {
                rng.gen_range(4.0..10.0)
            };
            let f_amp = s * if cfg.realism.archival_paper_scale >= 0.8 {
                rng.gen_range(14.0..24.0)
            } else {
                rng.gen_range(5.0..12.0)
            };
            let h_amp = if cfg.realism.xerox_heavy {
                s * rng.gen_range(14.0..24.0)
            } else {
                0.0
            };
            ink::apply_ink_micro_texture(&mut buf, w, h, file_seed, g_sig, f_amp, h_amp);
            (g_sig, f_amp, h_amp)
        } else {
            (0.0, 0.0, 0.0)
        };
    if !cfg.realism.skip_ink_degrade && brdf_p.ink_spread > 0.01 {
        paper::apply_porous_ink_spread(&mut buf, w, h, brdf_p.ink_spread);
    }
    let (iron_gall_strength, iron_gall_pinholes) =
        if !cfg.realism.skip_ink_degrade && cfg.realism.iron_gall_prob > 0.0 {
            let mut ig_rng = ChaCha8Rng::seed_from_u64(file_seed ^ 0x4952_4F4E_4741_4C4C);
            ink::apply_iron_gall_corrosion(
                &mut buf,
                w,
                h,
                &mut ig_rng,
                s,
                cfg.realism.iron_gall_prob,
                rescale_k,
            )
        } else {
            (0.0, 0)
        };

    // --- 1c3. G7 6-axis ink physics Φ (CRITICAL [P0] guard: strictly bypassed when skip_ink_degrade == true) ---
    let verso_active = ink_p.ghost_alpha > 0.0 || cross_page_verso_planned;
    let (phi_out, deferred_invert_polarity) =
        if !cfg.realism.skip_ink_degrade && cfg.realism.phi_ink.enabled {
            ink::apply_phi_ink_physics_deferred(
                &mut buf,
                w,
                h,
                file_seed,
                s,
                rescale_k,
                cfg.realism.skip_ink_degrade,
                &cfg.realism.phi_ink,
                verso_active,
            )
        } else {
            (
                ink::PhiInkOutcome::neutral(
                    if !cfg.realism.skip_ink_degrade && ink_p.ghost_alpha > 0.0 {
                        "self_mirror"
                    } else {
                        "none"
                    },
                ),
                None,
            )
        };

    // --- 1d. archival chemical aging (edge oxidation LUT, ferric foxing, grease, watermark) ---
    let archival_p = if cfg.realism.skip_paper_aging {
        paper::ArchivalPaperParams::default()
    } else {
        paper::apply_archival_paper(
            &mut buf,
            w,
            h,
            &mut rng,
            s,
            cfg.realism.archival_paper_scale,
            toggles.coarsen_aging,
            rescale_k,
        )
    };

    tick!("ink");

    // Pre-bend content bbox from clean input (immune to paper/BRDF/archival/bend shading).
    let use_detached = cfg.corner_detach.enabled && s > 0.05 && w > 4 && h > 4;
    let pre_bend_bbox = clean_content_bbox;
    // Measure page-only ink contrast before Stage 2/3 geometry & desk fill so rotated dark
    // desk corners never masquerade as dark ink in faint-ink guards.
    let (interior_p02, interior_p90) =
        if cfg.realism.defocus_tail_prob > 0.0 || cfg.realism.skip_ink_degrade {
            realism::interior_luma_p02_p90(&buf, w, h)
        } else {
            (0.0, 255.0)
        };
    let interior_ink_contrast = (interior_p90 - interior_p02).max(0.0);

    // Apply photocopier-lid black margin border pre-framing on the page sheet itself
    // (skipping when scanner bars are enabled) so lid borders never draw over desk surfaces.
    let mut early_copier_border = BandFolderParams::default();
    let mut early_copier_border_widths = [0u32; 4];
    if cfg.realism.band_folder.enabled
        && cfg.realism.band_folder.copier_border_prob > 0.0
        && !cfg.realism.enable_scanner_bar
    {
        let pre_quiet = quiet_margins(w, h, pre_bend_bbox);
        let safe_px = ((0.004 * w.min(h) as f32).round() as u32).max(2);
        let safe_avail = [
            pre_quiet[0].saturating_sub(safe_px),
            pre_quiet[1].saturating_sub(safe_px),
            pre_quiet[2].saturating_sub(safe_px),
            pre_quiet[3].saturating_sub(safe_px),
        ];
        early_copier_border_widths = band_folder::apply_copier_lid_border(
            &mut buf,
            w,
            h,
            file_seed,
            cfg.realism.band_folder.copier_border_prob,
            safe_avail,
            &mut early_copier_border,
        );
    }

    // --- 2. page bend: edge curl (any side), book spine, or ripple + 3D bend normals ---
    let bend_roll: f32 = rng.gen();
    let bend_mode: &str = if cfg.realism.force_edge_gutter_spine {
        "spine"
    } else if bend_roll < 0.45 {
        "edge"
    } else if bend_roll < 0.70 {
        "spine"
    } else {
        "ripple"
    };
    let curl_side: String = if bend_mode == "edge" {
        ["left", "right", "top", "bottom"][rng.gen_range(0..4)].into()
    } else {
        bend_mode.into()
    };
    let mut curl_px = s * w as f32 * rng.gen_range(0.02..0.08);
    let mut curl_shade = s * rng.gen_range(0.15..0.40);
    if toggles.skip_bend {
        curl_px = 0.0;
        curl_shade = 0.0;
    } else if pre_bend_bbox.is_some() {
        // Clamp Stage-2 curl_px to pre-bend quiet_margins so outer content is never clipped off-canvas.
        let pre_quiet = quiet_margins(w, h, pre_bend_bbox);
        let bend_safe_px = ((0.002 * w.min(h) as f32).round() as u32).max(3);
        let max_curl = match curl_side.as_str() {
            "left" => pre_quiet[0].saturating_sub(bend_safe_px) as f32,
            "right" => pre_quiet[2].saturating_sub(bend_safe_px) as f32,
            "top" => pre_quiet[1].saturating_sub(bend_safe_px) as f32,
            "bottom" => pre_quiet[3].saturating_sub(bend_safe_px) as f32,
            "ripple" => {
                let mx = (pre_quiet[0].min(pre_quiet[2]).saturating_sub(bend_safe_px) as f32) / 0.5;
                let my = (pre_quiet[1].min(pre_quiet[3]).saturating_sub(bend_safe_px) as f32) / 0.3;
                mx.min(my)
            }
            _ => {
                // "spine": max outward shift is <= 0.10 * curl_px
                (pre_quiet[0].min(pre_quiet[2]).saturating_sub(bend_safe_px) as f32) / 0.10
            }
        };
        curl_px = curl_px.min(max_curl);
    }
    let (mut bend_spine_cx, mut bend_spine_w, mut bend_spine_arc_px) = (0.0f32, 0.0f32, 0.0f32);
    let (mut bend_ripple_fx, mut bend_ripple_fy, mut bend_ripple_ph) = (0.0f32, 0.0f32, 0.0f32);
    let bend_active = !toggles.skip_bend && curl_px > 0.25;
    let (bend_lx, bend_ly, bend_lz, bend_normal_strength) =
        if bend_active && cfg.realism.enable_bend_normals {
            let az = rng.gen_range(0.0..std::f32::consts::TAU);
            let lz = rng.gen_range(0.55..0.88f32);
            let xy = (1.0 - lz * lz).max(0.0).sqrt();
            (
                xy * az.cos(),
                xy * az.sin(),
                lz,
                rng.gen_range(0.55..0.92f32),
            )
        } else {
            (0.0, 0.0, 0.8, 0.0)
        };
    #[cfg(feature = "gpu")]
    let (bend_mode_id, bend_edge_id) = if bend_mode == "spine" {
        (0u32, 0u32)
    } else if bend_mode == "ripple" {
        (1u32, 0u32)
    } else {
        let eid = match curl_side.as_str() {
            "right" => 1u32,
            "top" => 2u32,
            "bottom" => 3u32,
            _ => 0u32,
        };
        (2u32, eid)
    };
    if bend_active {
        let wf = w as f32;
        let hf = h as f32;
        bend_ripple_fx = rng.gen_range(1.0..2.5);
        bend_ripple_fy = rng.gen_range(1.0..2.0);
        bend_ripple_ph = rng.gen_range(0.0..std::f32::consts::TAU);
        bend_spine_cx = if cfg.realism.force_edge_gutter_spine {
            if rng.gen::<bool>() {
                wf * rng.gen_range(0.0..0.14)
            } else {
                wf * rng.gen_range(0.86..1.0)
            }
        } else {
            wf * rng.gen_range(0.35..0.65)
        };
        bend_spine_w = wf * rng.gen_range(0.03..0.08);
        if bend_mode == "spine" {
            // Isolated deterministic sub-RNG for 2D vertical parabolic staff arc toward gutter,
            // clamped strictly to top/bottom quiet margins so notation never leaves the frame.
            let mut arc_rng = ChaCha8Rng::seed_from_u64(file_seed ^ 0x5350_494E_4541_5243);
            let raw_arc = s * hf * arc_rng.gen_range(0.008..0.026);
            let max_arc_y = if pre_bend_bbox.is_some() {
                let pre_quiet = quiet_margins(w, h, pre_bend_bbox);
                let bend_safe_px = ((0.002 * w.min(h) as f32).round() as u32).max(3);
                pre_quiet[1].min(pre_quiet[3]).saturating_sub(bend_safe_px) as f32
            } else {
                hf * 0.026
            };
            let mag = raw_arc.min(max_arc_y);
            let sign = if arc_rng.gen_bool(0.5) {
                1.0f32
            } else {
                -1.0f32
            };
            bend_spine_arc_px = if mag > 0.25 { sign * mag } else { 0.0 };
        }
        let ripple_fx = bend_ripple_fx;
        let ripple_fy = bend_ripple_fy;
        let ripple_ph = bend_ripple_ph;
        let spine_cx = bend_spine_cx;
        let spine_w = bend_spine_w;
        let spine_arc_px = bend_spine_arc_px;
        if !use_gpu {
            let src = buf.clone();
            let min_d = wf.min(hf).max(1.0);
            for y in 0..h {
                let wave = 0.6 + 0.4 * ((std::f32::consts::PI * y as f32 / hf).sin());
                for x in 0..w {
                    let (sx, sy, mut shade, dzx, dzy, ao) = if bend_mode == "spine" {
                        let depth = ((curl_px / wf) * 2.0).min(0.15);
                        let t = (x as f32 - spine_cx) / spine_w.max(1.0);
                        let g = (-t * t).exp();
                        let (sx, sy, sh) = spine_map_2d(
                            x as f32,
                            y as f32,
                            hf,
                            spine_cx,
                            spine_w,
                            depth,
                            spine_arc_px,
                            curl_shade,
                        );
                        let slope_k = (depth / 0.10).clamp(0.2, 1.8) * 1.15;
                        let dzy_s = if spine_arc_px.abs() > 1e-6 {
                            (spine_arc_px / hf.max(1.0) * 12.0).clamp(-0.6, 0.6) * (-2.0 * t * g)
                        } else {
                            0.0
                        };
                        (
                            sx,
                            sy,
                            sh,
                            2.0 * slope_k * t * g,
                            dzy_s,
                            1.0 - curl_shade * 0.65 * g,
                        )
                    } else if bend_mode == "ripple" {
                        let p1 = std::f32::consts::TAU * ripple_fx * y as f32 / hf + ripple_ph;
                        let p2 = std::f32::consts::TAU * ripple_fy * x as f32 / wf + ripple_ph;
                        let ox = curl_px * 0.5 * p1.sin();
                        let oy = curl_px * 0.3 * p2.cos();
                        let sh = 1.0 - curl_shade * 0.4 * p1.sin().abs();
                        let amp = (curl_px / min_d * 12.0).clamp(0.15, 1.1);
                        (
                            x as f32 + ox,
                            y as f32 + oy,
                            sh,
                            amp * 0.45 * p2.cos(),
                            -amp * 0.75 * p1.sin(),
                            1.0 - curl_shade * 0.25 * p1.sin().abs(),
                        )
                    } else {
                        let (edge, along_wave) = match curl_side.as_str() {
                            "right" => (x as f32 / wf, wave),
                            "top" => (
                                1.0 - y as f32 / hf,
                                0.6 + 0.4 * ((std::f32::consts::PI * x as f32 / wf).sin()),
                            ),
                            "bottom" => (
                                y as f32 / hf,
                                0.6 + 0.4 * ((std::f32::consts::PI * x as f32 / wf).sin()),
                            ),
                            _ => (1.0 - x as f32 / wf, wave),
                        };
                        let shift = curl_px * edge * edge * along_wave;
                        let s_e =
                            (curl_px / min_d * 16.0).clamp(0.2, 1.4) * edge * edge * along_wave;
                        let (sx, sy, dzx, dzy) = match curl_side.as_str() {
                            "right" => (x as f32 - shift, y as f32, s_e, 0.0),
                            "top" => (x as f32, y as f32 + shift, 0.0, -s_e),
                            "bottom" => (x as f32, y as f32 - shift, 0.0, s_e),
                            _ => (x as f32 + shift, y as f32, -s_e, 0.0),
                        };
                        (
                            sx,
                            sy,
                            1.0 - curl_shade * edge * edge,
                            dzx,
                            dzy,
                            1.0 - curl_shade * 0.55 * edge * edge,
                        )
                    };
                    if bend_normal_strength > 0.0 {
                        let inv_len = 1.0 / (dzx * dzx + dzy * dzy + 1.0).sqrt();
                        let ndotl = ((-dzx * bend_lx - dzy * bend_ly + bend_lz) * inv_len).max(0.0);
                        let diff_ratio = 0.28 + 0.72 * (ndotl / bend_lz.max(0.25));
                        let lit = 1.0 + bend_normal_strength * (diff_ratio - 1.0);
                        shade = (ao * lit).clamp(0.35, 1.18);
                    }
                    let p = sample_bilinear(&src, w, h, sx, sy);
                    let i = ((y as usize) * (w as usize) + (x as usize)) * 3;
                    let q0 = (p[0] * shade).clamp(0.0, 255.0);
                    let q1 = (p[1] * shade).clamp(0.0, 255.0);
                    let q2 = (p[2] * shade).clamp(0.0, 255.0);
                    buf[i] = q0;
                    buf[i + 1] = q1;
                    buf[i + 2] = q2;
                }
            }
        }
    }

    tick!("bend");

    // --- 3. perspective warp (+ independent per-corner detachment when enabled) ---
    let mut perspective_max_frac = s * 0.07;
    let wf = w as f32;
    let hf = h as f32;
    let corners = [(0.0, 0.0), (wf, 0.0), (wf, hf), (0.0, hf)];
    let mut persp_raw = [[0.0f64; 2]; 4];
    for slot in &mut persp_raw {
        slot[0] = rng.gen_range(-1.0..1.0) * perspective_max_frac as f64 * wf as f64;
        slot[1] = rng.gen_range(-1.0..1.0) * perspective_max_frac as f64 * hf as f64;
    }
    if cfg.realism.flat_geometry {
        perspective_max_frac = 0.0;
        persp_raw = [[0.0; 2]; 4];
    }

    let frame_min_dim = w.min(h) as f32;
    let frame_safe_px = ((0.002 * frame_min_dim).round() as u32).max(3);
    let mut dst = [(0.0f64, 0.0f64); 4];
    let mut corner_offsets = [[0.0f32; 2]; 4];
    let mut corner_detach_px = [[0.0f32; 2]; 4];
    let mut corner_detach_modes = [String::new(), String::new(), String::new(), String::new()];
    let mut warp_fit_scale = 1.0f32;
    let mut warp_out_px = 0.0f32;
    let mut detached_bent_bbox: Option<[u32; 4]> = None;

    if use_detached {
        // Project pre_bend_bbox through Stage 2 bend so we have exact bent-space
        // content bounds before GPU chain1 runs (zero extra GPU round-trips).
        let bent_bbox = pre_bend_bbox.map(|[x0, y0, x1, y1]| {
            if !bend_active {
                return [x0, y0, x1, y1];
            }
            let mut min_x = f64::INFINITY;
            let mut min_y = f64::INFINITY;
            let mut max_x = f64::NEG_INFINITY;
            let mut max_y = f64::NEG_INFINITY;
            let mut visit = |sx: f64, sy: f64| {
                let (bx, by) = reproject::bend_forward_exact_raw(
                    sx,
                    sy,
                    w,
                    h,
                    &curl_side,
                    curl_px,
                    bend_spine_cx,
                    bend_spine_w,
                    bend_spine_arc_px,
                    bend_ripple_fx,
                    bend_ripple_fy,
                    bend_ripple_ph,
                );
                min_x = min_x.min(bx);
                min_y = min_y.min(by);
                max_x = max_x.max(bx);
                max_y = max_y.max(by);
            };
            for k in 0..=16 {
                let t = k as f64 / 16.0;
                let lx = x0 as f64 + (x1 - x0) as f64 * t;
                let ly = y0 as f64 + (y1 - y0) as f64 * t;
                visit(lx, y0 as f64);
                visit(lx, y1 as f64);
                visit(x0 as f64, ly);
                visit(x1 as f64, ly);
            }
            [
                (min_x.floor().max(0.0) as u32).min(w.saturating_sub(1)),
                (min_y.floor().max(0.0) as u32).min(h.saturating_sub(1)),
                (max_x.ceil().max(0.0) as u32).min(w.saturating_sub(1)),
                (max_y.ceil().max(0.0) as u32).min(h.saturating_sub(1)),
            ]
        });
        detached_bent_bbox = bent_bbox;
        let qm = quiet_margins(w, h, bent_bbox);
        let (d, co, cdp, cdm) = compute_detached_corners(
            w,
            h,
            s,
            &cfg.corner_detach,
            persp_raw,
            bent_bbox,
            qm,
            frame_safe_px,
            &mut rng,
        );
        dst = d;
        corner_offsets = co;
        corner_detach_px = cdp;
        corner_detach_modes = cdm;
        for pt in &dst {
            warp_out_px = warp_out_px.max(
                (-pt.0)
                    .max(pt.0 - wf as f64)
                    .max(-pt.1)
                    .max(pt.1 - hf as f64)
                    .max(0.0) as f32,
            );
        }
    } else {
        // Legacy shrink-to-fit per corner (0.4% bleed sliver).
        let bleed = 0.004 * (wf as f64).min(hf as f64);
        for i in 0..4 {
            let (cx, cy) = corners[i];
            let (mut dx, mut dy) = (persp_raw[i][0], persp_raw[i][1]);
            for (c, dim, d) in [
                (cx as f64, wf as f64, &mut dx),
                (cy as f64, hf as f64, &mut dy),
            ] {
                let lo = -(c + bleed);
                let hi = dim - c + bleed;
                let clamped = (*d).clamp(lo, hi);
                if d.abs() > 1e-9 {
                    warp_fit_scale = warp_fit_scale.min((clamped / *d) as f32);
                }
                *d = clamped;
            }
            dst[i] = (cx as f64 + dx, cy as f64 + dy);
            corner_offsets[i] = [dx as f32, dy as f32];
            warp_out_px = warp_out_px.max(
                (-dst[i].0)
                    .max(dst[i].0 - wf as f64)
                    .max(-dst[i].1)
                    .max(dst[i].1 - hf as f64)
                    .max(0.0) as f32,
            );
        }
    }
    let geo_v3 = variance_v3::apply_stage3_geometry_v3(&mut dst, w, h, file_seed, s, &cfg.realism);
    if geo_v3.modified_dst {
        warp_out_px = 0.0;
        corner_detach_px = [[0.0; 2]; 4];
        corner_detach_modes = [String::new(), String::new(), String::new(), String::new()];
        for i in 0..4 {
            let (cx, cy) = corners[i];
            corner_offsets[i] = [(dst[i].0 - cx as f64) as f32, (dst[i].1 - cy as f64) as f32];
            warp_out_px = warp_out_px.max(
                (-dst[i].0)
                    .max(dst[i].0 - wf as f64)
                    .max(-dst[i].1)
                    .max(dst[i].1 - hf as f64)
                    .max(0.0) as f32,
            );
        }
    }
    // Sample deterministic desk/background surface early so pre-blur framing/rotation
    // out-of-bounds fill matches light, neutral, and dark surfaces without dark-halo artifacts.
    let desk_surface: String = if cfg.realism.enable_desk_surface && s > 0.05 {
        let mut desk_rng = ChaCha8Rng::seed_from_u64(file_seed ^ 0x4445_534B_5355_5246);
        let idx = desk_rng.gen_range(0..realism::DESK_SURFACES.len());
        realism::DESK_SURFACES[idx].to_string()
    } else {
        "none".to_string()
    };
    let desk_fill_rgb: [f32; 3] = if desk_surface != "none" {
        realism::desk_base_rgb(&desk_surface)
    } else {
        DESK_BG
    };
    let persp_fill = if use_detached || geo_v3.modified_dst {
        desk_fill_rgb
    } else {
        PAPER_BG
    };
    let mut persp_hfwd: Option<[f64; 9]> = None;
    #[cfg(feature = "gpu")]
    let mut persp_hinv: Option<[f64; 9]> = None;
    let mut persp_applied = false;
    if use_detached || geo_v3.modified_dst || perspective_max_frac * wf.max(hf) > 0.5 {
        let src_c = corners.map(|(x, y)| (x as f64, y as f64));
        if let Some(hfwd) = solve_homography(src_c, dst) {
            if let Some(hinv) = invert_3x3(hfwd) {
                persp_applied = true;
                persp_hfwd = Some(hfwd);
                #[cfg(feature = "gpu")]
                {
                    persp_hinv = Some(hinv);
                }
                if !use_gpu {
                    let src = buf.clone();
                    for y in 0..h {
                        for x in 0..w {
                            let (sx, sy) = apply_h(&hinv, x as f64, y as f64);
                            let p =
                                sample_bilinear_fill(&src, w, h, sx as f32, sy as f32, persp_fill);
                            let i = ((y as usize) * (w as usize) + (x as usize)) * 3;
                            buf[i] = p[0].clamp(0.0, 255.0);
                            buf[i + 1] = p[1].clamp(0.0, 255.0);
                            buf[i + 2] = p[2].clamp(0.0, 255.0);
                        }
                    }
                }
            }
        }
    }
    if !persp_applied {
        corner_offsets = [[0.0; 2]; 4];
        corner_detach_px = [[0.0; 2]; 4];
        corner_detach_modes = [String::new(), String::new(), String::new(), String::new()];
        warp_fit_scale = 1.0;
        warp_out_px = 0.0;
    }
    // GPU path (chain1): bend + perspective in one resident submit.
    #[cfg(feature = "gpu")]
    if let Some(g) = gpu {
        use doc_photo_degrade_gpu::chain::ChainConfig;
        use doc_photo_degrade_gpu::gpu::BendKnobs;
        let depth = ((curl_px / wf) * 2.0).min(0.15);
        let pre_cfg = ChainConfig {
            bend: BendKnobs {
                mode: bend_mode_id,
                edge_id: bend_edge_id,
                curl_px,
                curl_shade,
                spine_cx: bend_spine_cx,
                spine_w: bend_spine_w,
                depth,
                spine_arc_px: bend_spine_arc_px,
                rip_fx: bend_ripple_fx,
                rip_fy: bend_ripple_fy,
                rip_ph: bend_ripple_ph,
                light_lx: bend_lx,
                light_ly: bend_ly,
                light_lz: bend_lz,
                normal_strength: bend_normal_strength,
            },
            persp_inv: persp_hinv
                .map(|hinv| {
                    [
                        hinv[0] as f32,
                        hinv[1] as f32,
                        hinv[2] as f32,
                        hinv[3] as f32,
                        hinv[4] as f32,
                        hinv[5] as f32,
                        hinv[6] as f32,
                        hinv[7] as f32,
                        hinv[8] as f32,
                    ]
                })
                .unwrap_or([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
            persp_fill,
            run_bend: bend_active,
            run_persp: persp_hinv.is_some(),
            ..ChainConfig::default()
        };
        if pre_cfg.run_bend || pre_cfg.run_persp {
            let (chained, nw, nh) = g.try_chain(&buf, w, h, &pre_cfg)?;
            buf = chained;
            w = nw;
            h = nh;
            clamp_buf(&mut buf);
        }
    }

    tick!("perspective");

    // --- 3a-frame. photo framing: detached per-corner, desk inset, or tight crop ---
    let pre_frame_w = w;
    let pre_frame_h = h;
    let (frame_mode, frame_bbox, frame_quiet_px, frame_pad_px, frame_cut_px) =
        if use_detached && persp_applied {
            let post_persp_bbox = detached_bent_bbox.map(|[x0, y0, x1, y1]| {
                if let Some(hfwd) = persp_hfwd {
                    let mut min_x = f64::INFINITY;
                    let mut min_y = f64::INFINITY;
                    let mut max_x = f64::NEG_INFINITY;
                    let mut max_y = f64::NEG_INFINITY;
                    let mut visit = |bx: f64, by: f64| {
                        let (px, py) = apply_h(&hfwd, bx, by);
                        min_x = min_x.min(px);
                        min_y = min_y.min(py);
                        max_x = max_x.max(px);
                        max_y = max_y.max(py);
                    };
                    for k in 0..=16 {
                        let t = k as f64 / 16.0;
                        let lx = x0 as f64 + (x1 - x0) as f64 * t;
                        let ly = y0 as f64 + (y1 - y0) as f64 * t;
                        visit(lx, y0 as f64);
                        visit(lx, y1 as f64);
                        visit(x0 as f64, ly);
                        visit(x1 as f64, ly);
                    }
                    [
                        (min_x.floor().max(0.0) as u32).min(w.saturating_sub(1)),
                        (min_y.floor().max(0.0) as u32).min(h.saturating_sub(1)),
                        (max_x.ceil().max(0.0) as u32).min(w.saturating_sub(1)),
                        (max_y.ceil().max(0.0) as u32).min(h.saturating_sub(1)),
                    ]
                } else {
                    [x0, y0, x1, y1]
                }
            });
            let qm = quiet_margins(w, h, post_persp_bbox);
            ("detached", post_persp_bbox, qm, [0u32; 4], [0u32; 4])
        } else {
            let frame_roll: f32 = rng.gen();
            let fm: &str = if frame_roll < 0.70 { "inset" } else { "tight" };
            let fb = pre_bend_bbox.map(|[x0, y0, x1, y1]| {
                let mut min_x = f64::INFINITY;
                let mut min_y = f64::INFINITY;
                let mut max_x = f64::NEG_INFINITY;
                let mut max_y = f64::NEG_INFINITY;
                let mut visit = |sx: f64, sy: f64| {
                    let (bx, by) = if bend_active {
                        reproject::bend_forward_exact_raw(
                            sx,
                            sy,
                            w,
                            h,
                            &curl_side,
                            curl_px,
                            bend_spine_cx,
                            bend_spine_w,
                            bend_spine_arc_px,
                            bend_ripple_fx,
                            bend_ripple_fy,
                            bend_ripple_ph,
                        )
                    } else {
                        (sx, sy)
                    };
                    let (px, py) = if let Some(hfwd) = persp_hfwd {
                        apply_h(&hfwd, bx, by)
                    } else {
                        (bx, by)
                    };
                    min_x = min_x.min(px);
                    min_y = min_y.min(py);
                    max_x = max_x.max(px);
                    max_y = max_y.max(py);
                };
                for k in 0..=16 {
                    let t = k as f64 / 16.0;
                    let lx = x0 as f64 + (x1 - x0) as f64 * t;
                    let ly = y0 as f64 + (y1 - y0) as f64 * t;
                    visit(lx, y0 as f64);
                    visit(lx, y1 as f64);
                    visit(x0 as f64, ly);
                    visit(x1 as f64, ly);
                }
                [
                    (min_x.floor().max(0.0) as u32).min(w.saturating_sub(1)),
                    (min_y.floor().max(0.0) as u32).min(h.saturating_sub(1)),
                    (max_x.ceil().max(0.0) as u32).min(w.saturating_sub(1)),
                    (max_y.ceil().max(0.0) as u32).min(h.saturating_sub(1)),
                ]
            });
            let fq = quiet_margins(w, h, fb);
            let (mut fp, mut fc) = ([0u32; 4], [0u32; 4]);
            if fm == "inset" {
                for p in fp.iter_mut() {
                    *p = (rng.gen_range(0.008..0.045) * frame_min_dim).round() as u32;
                }
            } else {
                let mut desired = [0u32; 4];
                if s > 0.1 && rng.gen::<f32>() < 0.25 {
                    // Occasional asymmetric tight-edge framing: hug 1-2 edges closely
                    // toward the quiet margin while leaving opposite edges relaxed.
                    let e0 = rng.gen_range(0..4usize);
                    let e1 = if rng.gen::<f32>() < 0.45 {
                        Some((e0 + if rng.gen_bool(0.5) { 1 } else { 3 }) % 4)
                    } else {
                        None
                    };
                    for (idx, d) in desired.iter_mut().enumerate() {
                        if idx == e0 || e1 == Some(idx) {
                            let edge_cap = if idx == 0 || idx == 2 { w / 2 } else { h / 2 };
                            let avail = fq[idx].saturating_sub(frame_safe_px).min(edge_cap) as f32;
                            *d = (avail * rng.gen_range(0.72..0.95)).round() as u32;
                        } else {
                            *d = (rng.gen_range(0.0..0.008) * frame_min_dim).round() as u32;
                        }
                    }
                } else {
                    for d in desired.iter_mut() {
                        *d = (rng.gen_range(0.004..0.028) * frame_min_dim).round() as u32;
                    }
                }
                fc = margin_safe_crop(desired, fq, frame_safe_px);
            }
            (fm, fb, fq, fp, fc)
        };

    tick!("framing");

    // --- 3a. page rotation: up to +/-max_rotation_deg (default +/-10 deg, +/-15 deg in VarianceV4, +/-1.5 deg in flat_geometry), canvas expands to fit ---
    let rotation_deg = if cfg.toggles.skip_rotation || cfg.realism.max_rotation_deg <= 0.0 {
        0.0
    } else if cfg.realism.flat_geometry {
        rng.gen_range(-1.5..1.5) * s
    } else {
        let max_rot = cfg.realism.max_rotation_deg.clamp(0.0, 45.0);
        rng.gen_range(-max_rot..max_rot) * s
    };
    let rot_active = rotation_deg.abs() > 0.05 && w > 4 && h > 4;
    #[cfg(feature = "gpu")]
    let mut rot_stash: Option<f32> = None;
    #[cfg(feature = "gpu")]
    let mut rot_scale_fused = false;
    #[cfg(not(feature = "gpu"))]
    let rot_scale_fused = false;
    if rot_active {
        if use_gpu {
            apply_framing_eager_with_bg(
                &mut buf,
                &mut w,
                &mut h,
                frame_mode,
                frame_pad_px,
                frame_cut_px,
                desk_fill_rgb,
            );
            #[cfg(feature = "gpu")]
            {
                rot_stash = Some(rotation_deg);
            }
        } else {
            let (fw, fh) = framed_dims(w, h, frame_mode, frame_pad_px, frame_cut_px);
            let th = rotation_deg.to_radians();
            let (sn, cs) = (th.sin().abs(), th.cos().abs());
            let (w2, h2) = (
                ((fw as f32) * cs + (fh as f32) * sn).ceil().max(1.0) as u32,
                ((fw as f32) * sn + (fh as f32) * cs).ceil().max(1.0) as u32,
            );
            let desk_rgb = desk_fill_rgb;
            const PAPER_BG: [f32; 3] = [246.0, 243.0, 236.0];
            let src = std::mem::take(&mut buf);
            let (fwf, fhf) = (fw as f32, fh as f32);
            let (cx0, cy0) = (fwf / 2.0, fhf / 2.0);
            let (cx1, cy1) = (w2 as f32 / 2.0, h2 as f32 / 2.0);
            let (snt, cst) = (th.sin(), th.cos());
            let rot_len = (w2 as usize)
                .checked_mul(h2 as usize)
                .and_then(|px| px.checked_mul(3))
                .ok_or_else(|| "rotated buffer size overflow".to_string())?;
            let mut rot = vec![0.0f32; rot_len];
            if frame_mode == "inset" {
                let (pl, pt) = (frame_pad_px[0] as i64, frame_pad_px[1] as i64);
                for y in 0..h2 {
                    for x in 0..w2 {
                        let dx = x as f32 - cx1;
                        let dy = y as f32 - cy1;
                        let fx = cx0 + dx * cst + dy * snt;
                        let fy = cy0 - dx * snt + dy * cst;
                        let p = if fx >= 0.0 && fx < fwf && fy >= 0.0 && fy < fhf {
                            let x0f = fx.floor() as i64;
                            let y0f = fy.floor() as i64;
                            let (tx, ty) = (fx - x0f as f32, fy - y0f as f32);
                            let jx0 = x0f - pl;
                            let jy0 = y0f - pt;
                            if jx0 >= 0 && jy0 >= 0 && jx0 + 1 < w as i64 && jy0 + 1 < h as i64 {
                                let j00 = ((jy0 as usize) * (w as usize) + (jx0 as usize)) * 3;
                                let t00 = [src[j00], src[j00 + 1], src[j00 + 2]];
                                let t10 = [src[j00 + 3], src[j00 + 4], src[j00 + 5]];
                                let j01 = j00 + (w as usize) * 3;
                                let t01 = [src[j01], src[j01 + 1], src[j01 + 2]];
                                let t11 = [src[j01 + 3], src[j01 + 4], src[j01 + 5]];
                                geometry::blend4(t00, t10, t01, t11, tx, ty)
                            } else {
                                sample_remapped(fx, fy, |ix, iy| {
                                    if ix < 0 || iy < 0 || ix >= fw as i64 || iy >= fh as i64 {
                                        PAPER_BG
                                    } else {
                                        let jx = ix - pl;
                                        let jy = iy - pt;
                                        if jx < 0 || jy < 0 || jx >= w as i64 || jy >= h as i64 {
                                            desk_rgb
                                        } else {
                                            let j =
                                                ((jy as usize) * (w as usize) + (jx as usize)) * 3;
                                            [src[j], src[j + 1], src[j + 2]]
                                        }
                                    }
                                })
                            }
                        } else {
                            desk_rgb
                        };
                        let i = ((y as usize) * (w2 as usize) + (x as usize)) * 3;
                        rot[i] = p[0];
                        rot[i + 1] = p[1];
                        rot[i + 2] = p[2];
                    }
                }
            } else {
                let (cl, ct) = (frame_cut_px[0] as i64, frame_cut_px[1] as i64);
                let oob_rim = if frame_mode == "detached" {
                    desk_rgb
                } else {
                    PAPER_BG
                };
                for y in 0..h2 {
                    for x in 0..w2 {
                        let dx = x as f32 - cx1;
                        let dy = y as f32 - cy1;
                        let fx = cx0 + dx * cst + dy * snt;
                        let fy = cy0 - dx * snt + dy * cst;
                        let p = if fx >= 0.0 && fx < fwf && fy >= 0.0 && fy < fhf {
                            let x0f = fx.floor() as i64;
                            let y0f = fy.floor() as i64;
                            let (tx, ty) = (fx - x0f as f32, fy - y0f as f32);
                            if x0f >= 0 && y0f >= 0 && x0f + 1 < fw as i64 && y0f + 1 < fh as i64 {
                                let jx0 = x0f + cl;
                                let jy0 = y0f + ct;
                                let j00 = ((jy0 as usize) * (w as usize) + (jx0 as usize)) * 3;
                                let t00 = [src[j00], src[j00 + 1], src[j00 + 2]];
                                let t10 = [src[j00 + 3], src[j00 + 4], src[j00 + 5]];
                                let j01 = j00 + (w as usize) * 3;
                                let t01 = [src[j01], src[j01 + 1], src[j01 + 2]];
                                let t11 = [src[j01 + 3], src[j01 + 4], src[j01 + 5]];
                                geometry::blend4(t00, t10, t01, t11, tx, ty)
                            } else {
                                sample_remapped(fx, fy, |ix, iy| {
                                    let jx = ix + cl;
                                    let jy = iy + ct;
                                    if jx < 0 || jy < 0 || jx >= w as i64 || jy >= h as i64 {
                                        oob_rim
                                    } else {
                                        let j = ((jy as usize) * (w as usize) + (jx as usize)) * 3;
                                        [src[j], src[j + 1], src[j + 2]]
                                    }
                                })
                            }
                        } else {
                            desk_rgb
                        };
                        let i = ((y as usize) * (w2 as usize) + (x as usize)) * 3;
                        rot[i] = p[0];
                        rot[i + 1] = p[1];
                        rot[i + 2] = p[2];
                    }
                }
            }
            buf = rot;
            w = w2;
            h = h2;
        }
    } else {
        apply_framing_eager_with_bg(
            &mut buf,
            &mut w,
            &mut h,
            frame_mode,
            frame_pad_px,
            frame_cut_px,
            desk_fill_rgb,
        );
    }
    let wf = w as f32;
    let hf = h as f32;

    tick!("rotation");

    // Flat-geometry scanners (`OfficeScan`, `PhotocopyXerox`, `ArchivalFlatbedScan`) and
    // `LibraryOverhead` never run phone-camera tilt-shift blur, micro-shake, or MorphFree-4 warps.
    let is_scanner_mtf = cfg.realism.flat_geometry
        || matches!(
            cfg.realism.mtf_profile,
            realism::ScannerMtfProfile::FlatbedArchivalSharp
                | realism::ScannerMtfProfile::LibraryOverhead
        );
    let morph_active = !is_scanner_mtf && !cfg.toggles.skip_bend;

    // --- 3a2. SVF diffeomorphic ridged crumple + coupled 6-octave phasor 3D micro-relief ---
    let svf_crumple: Option<morph_warp::SvfCrumpleField> =
        if morph_active && cfg.realism.enable_crumple && s > 0.05 && w >= 8 && h >= 8 {
            let geom_seed = file_seed ^ morph_warp::TAG_CRUMPLE_GEOM;
            let mut svf_rng = ChaCha8Rng::seed_from_u64(geom_seed);
            let amp_frac = svf_rng.gen_range(0.006..0.035f32);
            let target_amp_px = (s * amp_frac * w.min(h) as f32) as f64;
            let svf = morph_warp::SvfCrumpleField::build(
                geom_seed,
                target_amp_px,
                morph_warp::DEFAULT_SVF_GRID as usize,
                w,
                h,
            );
            if let Some(ref field) = svf {
                field.apply_backward(&mut buf, w, h);
            }
            svf
        } else {
            None
        };
    let (crumple_geom_seed, crumple_geom_amp_px, crumple_geom_grid) = match svf_crumple {
        Some(ref field) => (field.seed, field.amp_px as f32, field.grid as u16),
        None => (0u64, 0.0f32, 0u16),
    };
    let relief_out = {
        let (fw_u, fh_u) = framed_dims(
            pre_frame_w,
            pre_frame_h,
            frame_mode,
            frame_pad_px,
            frame_cut_px,
        );
        let w0f = (pre_frame_w as f32).max(1.0);
        let h0f = (pre_frame_h as f32).max(1.0);
        let (ox, oy) = if frame_mode == "inset" {
            (frame_pad_px[0] as f32, frame_pad_px[1] as f32)
        } else {
            (-(frame_cut_px[0] as f32), -(frame_cut_px[1] as f32))
        };
        let (u0, du_dx, du_dy, v0, dv_dx, dv_dy) = if rot_active && !use_gpu {
            let th = rotation_deg.to_radians();
            let (snt, cst) = (th.sin(), th.cos());
            let (cx0, cy0) = (fw_u as f32 * 0.5, fh_u as f32 * 0.5);
            let (cx1, cy1) = (wf * 0.5, hf * 0.5);
            let fx0 = cx0 - cx1 * cst - cy1 * snt - ox;
            let fy0 = cy0 + cx1 * snt - cy1 * cst - oy;
            (
                fx0 / w0f,
                cst / w0f,
                snt / w0f,
                fy0 / h0f,
                -snt / h0f,
                cst / h0f,
            )
        } else {
            (-ox / w0f, 1.0 / w0f, 0.0, -oy / h0f, 0.0, 1.0 / h0f)
        };
        let rctx = realism::MicroReliefContext {
            file_seed,
            strength: s,
            rescale_k,
            u0,
            du_dx,
            du_dy,
            v0,
            dv_dx,
            dv_dy,
            water_present: paper_p.water_present,
            water_u: paper_p.water_x,
            water_v: paper_p.water_y,
            water_r: paper_p.water_radius,
            water_amount: paper_p.water_amount,
            paper_cockle: paper_p.cockle,
            paper_edge: paper_p.edge,
            spine_active: bend_active && bend_mode == "spine",
            spine_u: bend_spine_cx / w0f,
            spine_w: bend_spine_w / w0f,
            svf_crumple: svf_crumple.as_ref(),
        };
        realism::apply_micro_relief_shading(&mut buf, w, h, &mut rng, &cfg.realism, &rctx)
    };
    let crumple_strength = relief_out.crumple_strength;

    tick!("crumple");

    // --- 3b. physical artifacts: tears, stains, pencil, folds, highlighter ---
    // Placement is ink-aware: damage goes where document content isn't, so
    // text/symbols remain legible (highlighter is translucent by nature).
    let ink_cell = ((64.0 * rescale_k).round() as u32).max(8);
    let (ink, igw, igh) = ink_grid(&buf, w, h, ink_cell);
    let mut tear_count = 0u32;
    let mut stain_count = 0u32;
    let mut pencil_count = 0u32;
    let mut fold_corner = String::from("none");
    let mut highlight = String::from("none");
    let art_w = w;
    let art_h = h;
    let mut art_mask: Option<Vec<u16>> = if cfg.masks.artifacts {
        Some(vec![0u16; (w as usize) * (h as usize)])
    } else {
        None
    };

    // Paper tears: jagged edge notches carved only from quiet margins.
    let mut carved_tears: Vec<capture::TearNotchSpec> = Vec::new();
    let n_tears = if rng.gen::<f32>() < s * 0.5 {
        rng.gen_range(1..=2)
    } else {
        0
    };
    for _ in 0..n_tears {
        let edge = rng.gen_range(0..4);
        for _ in 0..8 {
            let t = rng.gen::<f32>();
            let (gx, gy) = match edge {
                0 => ((t * igw as f32) as u32, 0),
                1 => (igw - 1, (t * igh as f32) as u32),
                2 => ((t * igw as f32) as u32, igh - 1),
                _ => (0, (t * igh as f32) as u32),
            };
            if ink[(gy.min(igh - 1) * igw + gx.min(igw - 1)) as usize] < 0.08 {
                let min_d = w.min(h) as f32;
                let along = t * if edge == 0 || edge == 2 {
                    w as f32
                } else {
                    h as f32
                };
                let mouth = min_d * rng.gen_range(0.01..0.04);
                let depth = min_d * rng.gen_range(0.01..0.03);
                let mask = banks::precompute_notch(along, mouth, depth);
                banks::carve_notch_stamp(&mut buf, w, h, edge, &mask);
                carved_tears.push(capture::TearNotchSpec {
                    edge: edge as u8,
                    along,
                    mouth,
                    depth,
                });
                if let Some(ref mut am) = art_mask {
                    let steps = mask.half_widths.len() as u32 - 1;
                    for si in 0..=steps {
                        let f = si as f32 / steps as f32;
                        let hw = mask.half_widths[si as usize];
                        let d = mask.depth * f;
                        let (x0, x1) = ((mask.along - hw) as i64, (mask.along + hw) as i64);
                        for v in x0..=x1 {
                            let (px, py) = match edge {
                                0 => (v, d as i64),
                                2 => (v, (h as f32 - d) as i64),
                                1 => ((w as f32 - d) as i64, v),
                                _ => (d as i64, v),
                            };
                            if px >= 0 && py >= 0 && (px as u32) < w && (py as u32) < h {
                                am[(py as usize) * (w as usize) + (px as usize)] |=
                                    artifact_bits::TEAR;
                            }
                        }
                    }
                }
                tear_count += 1;
                break;
            }
        }
    }

    // Coffee ring + satellite splats, parked on quiet paper (capillary rim + ink bleed).
    let mut stain_ink_bleed = 0.0f32;
    if rng.gen::<f32>() < s * 0.45 {
        if let Some((gx, gy)) = pick_quiet_cell(&mut rng, &ink, igw, igh, 0.06) {
            let jit = 20.0 * rescale_k;
            let cx = (gx * ink_cell + ink_cell / 2) as f32 + rng.gen_range(-jit..jit);
            let cy = (gy * ink_cell + ink_cell / 2) as f32 + rng.gen_range(-jit..jit);
            let r = w.min(h) as f32 * rng.gen_range(0.02..0.06);
            const COFFEE: [f32; 3] = [122.0, 82.0, 42.0];
            if cfg.realism.enable_capillary_stains {
                stain_ink_bleed = if cfg.realism.xerox_heavy {
                    0.0
                } else {
                    s * rng.gen_range(0.14..0.32)
                };
                let st = banks::precompute_capillary_stain(r, &mut rng, stain_ink_bleed);
                banks::stamp_capillary_stain(
                    &mut buf,
                    w,
                    h,
                    cx,
                    cy,
                    &st,
                    art_mask.as_deref_mut(),
                    artifact_bits::STAIN,
                );
            } else {
                let stamp = banks::precompute_coffee(r);
                banks::stamp_coffee(&mut buf, w, h, cx, cy, &stamp);
                if let Some(ref mut am) = art_mask {
                    for &(dx, dy, _) in &stamp.cells {
                        let (px, py) = (cx as i64 + dx as i64, cy as i64 + dy as i64);
                        if px >= 0 && py >= 0 && (px as u32) < w && (py as u32) < h {
                            am[(py as usize) * (w as usize) + (px as usize)] |=
                                artifact_bits::STAIN;
                        }
                    }
                }
            }
            for _ in 0..rng.gen_range(1..=3) {
                let a = rng.gen_range(0.0..std::f32::consts::TAU);
                let dist = r * rng.gen_range(1.2..2.2);
                let px = cx + dist * a.cos();
                let py = cy + dist * a.sin();
                let pr = (r * rng.gen_range(0.05..0.14)).max(1.0) as i64;
                for dy in -pr..=pr {
                    for dx in -pr..=pr {
                        if dx * dx + dy * dy <= pr * pr {
                            let (sx, sy) = (px as i64 + dx, py as i64 + dy);
                            blend_px(&mut buf, w, h, sx, sy, COFFEE, 0.30);
                            if let Some(ref mut am) = art_mask {
                                if sx >= 0 && sy >= 0 && (sx as u32) < w && (sy as u32) < h {
                                    am[(sy as usize) * (w as usize) + (sx as usize)] |=
                                        artifact_bits::STAIN;
                                }
                            }
                        }
                    }
                }
            }
            stain_count = 1;
        }
    }

    // Pencil markings: thin gray polylines in quiet areas (and >=30% crossing staff zones when G5 enabled).
    let pencil_prob = match cfg.realism.pencil_prob_cap {
        Some(cap) => (s * 0.6).min(cap),
        None => s * 0.6,
    };
    let n_pencil = if rng.gen::<f32>() < pencil_prob {
        rng.gen_range(1..=3)
    } else {
        0
    };
    let mut pencil_crossing_count = 0u32;
    const PENCIL: [f32; 3] = [150.0, 150.0, 156.0];
    let mut pencil_cross_rng = if cfg.realism.pencil_cross_staff_prob > 0.0 {
        Some(ChaCha8Rng::seed_from_u64(file_seed ^ 0x5045_4E43_494C_5853))
    } else {
        None
    };
    for _ in 0..n_pencil {
        let do_cross = pencil_cross_rng.as_mut().is_some_and(|cr| {
            cr.gen::<f32>() < cfg.realism.pencil_cross_staff_prob.clamp(0.0, 1.0)
        });
        if do_cross {
            let cr = pencil_cross_rng.as_mut().unwrap();
            // Pick a staff/ink cell (density >= 0.04) or fallback to central content area.
            let mut ink_cells: Vec<(u32, u32)> = Vec::new();
            for gy in 0..igh {
                for gx in 0..igw {
                    if ink[(gy * igw + gx) as usize] >= 0.04 {
                        ink_cells.push((gx, gy));
                    }
                }
            }
            let (gx, gy) = if !ink_cells.is_empty() {
                ink_cells[cr.gen_range(0..ink_cells.len())]
            } else {
                (igw / 2, igh / 2)
            };
            let mut px = (gx * ink_cell) as f32 + cr.gen_range(0.0..ink_cell as f32);
            let mut py = (gy * ink_cell) as f32 + cr.gen_range(0.0..ink_cell as f32);
            let mut ang = cr.gen_range(0.0..std::f32::consts::TAU);
            let graphite = cr.gen_range(112.0..146.0f32);
            let p_col = [graphite, graphite, (graphite + 5.0).min(255.0)];
            let alpha_base = cr.gen_range(0.32..0.52f32);
            for _ in 0..cr.gen_range(3..=5) {
                let len = ink_cell as f32 * cr.gen_range(0.22..0.60);
                let qx = (px + len * ang.cos()).clamp(0.0, (w - 1) as f32);
                let qy = (py + len * ang.sin()).clamp(0.0, (h - 1) as f32);
                let steps = ((qx - px).abs().max((qy - py).abs()) as i64).max(1);
                for si in 0..=steps {
                    let t = si as f32 / steps as f32;
                    let cx = (px + (qx - px) * t) as i64;
                    let cy = (py + (qy - py) * t) as i64;
                    for dy in -1..=1i64 {
                        for dx in -1..=1i64 {
                            if dx * dx + dy * dy <= 1 {
                                let (sx, sy) = (cx + dx, cy + dy);
                                if sx >= 0 && sy >= 0 && (sx as u32) < w && (sy as u32) < h {
                                    let pix = (sy as usize) * (w as usize) + (sx as usize);
                                    let i = pix * 3;
                                    let luma =
                                        0.299 * buf[i] + 0.587 * buf[i + 1] + 0.114 * buf[i + 2];
                                    // Preserve residual ink contrast >= 25% (cap blend <= 0.45 on dark ink).
                                    let a = if luma < 120.0 {
                                        alpha_base.min(0.45)
                                    } else {
                                        alpha_base
                                    };
                                    for c in 0..3 {
                                        buf[i + c] = (buf[i + c] * (1.0 - a) + p_col[c] * a)
                                            .clamp(0.0, 255.0);
                                    }
                                    if let Some(ref mut am) = art_mask {
                                        am[pix] |= artifact_bits::PENCIL;
                                    }
                                }
                            }
                        }
                    }
                }
                px = qx;
                py = qy;
                ang += cr.gen_range(-0.85..0.85);
            }
            pencil_count += 1;
            pencil_crossing_count += 1;
        } else if let Some((gx, gy)) = pick_quiet_cell(&mut rng, &ink, igw, igh, 0.06) {
            let mut px = (gx * ink_cell) as f32 + rng.gen_range(0.0..ink_cell as f32);
            let mut py = (gy * ink_cell) as f32 + rng.gen_range(0.0..ink_cell as f32);
            let mut ang = rng.gen_range(0.0..std::f32::consts::TAU);
            for _ in 0..rng.gen_range(3..=5) {
                let len = ink_cell as f32 * rng.gen_range(0.15..0.45);
                let qx = px + len * ang.cos();
                let qy = py + len * ang.sin();
                stroke(&mut buf, w, h, px, py, qx, qy, 1, PENCIL);
                if let Some(ref mut am) = art_mask {
                    let steps = ((qx - px).abs().max((qy - py).abs()) as i64).max(1);
                    for si in 0..=steps {
                        let t = si as f32 / steps as f32;
                        let cx = (px + (qx - px) * t) as i64;
                        let cy = (py + (qy - py) * t) as i64;
                        for dy in -1..=1i64 {
                            for dx in -1..=1i64 {
                                if dx * dx + dy * dy <= 1 {
                                    let (sx, sy) = (cx + dx, cy + dy);
                                    if sx >= 0 && sy >= 0 && (sx as u32) < w && (sy as u32) < h {
                                        am[(sy as usize) * (w as usize) + (sx as usize)] |=
                                            artifact_bits::PENCIL;
                                    }
                                }
                            }
                        }
                    }
                }
                px = qx;
                py = qy;
                ang += rng.gen_range(-0.9..0.9);
            }
            pencil_count += 1;
        }
    }

    // Folded corner: realistic triangular dog-ear flap + underside albedo + diagonal cast shadow, quiet corner only.
    if rng.gen::<f32>() < s * 0.35 {
        let leg = (w.min(h) as f32 * rng.gen_range(0.04..0.10)) as u32;
        let shadow_pad = ((leg as f32 * 0.16).round() as u32).clamp(3, 22);
        let check_span = (leg + shadow_pad).min(w).min(h);
        let specs = [
            ("tl", 0u32, 0u32),
            ("tr", w.saturating_sub(check_span), 0),
            ("bl", 0, h.saturating_sub(check_span)),
            (
                "br",
                w.saturating_sub(check_span),
                h.saturating_sub(check_span),
            ),
        ];
        let mut best: Option<(&str, f32)> = None;
        for (name, x0, y0) in &specs {
            let gx1 = ((x0 + check_span).min(w.saturating_sub(1))) / ink_cell;
            let gy1 = ((y0 + check_span).min(h.saturating_sub(1))) / ink_cell;
            let (mut sum, mut n) = (0.0f32, 0u32);
            for gy in (y0 / ink_cell)..=gy1 {
                for gx in (x0 / ink_cell)..=gx1 {
                    sum += ink[(gy * igw + gx) as usize];
                    n += 1;
                }
            }
            let avg = sum / n.max(1) as f32;
            if best.is_none_or(|(_, b)| avg < b) {
                best = Some((name, avg));
            }
        }
        if let Some((name, avg)) = best {
            if avg < 0.08 {
                wear::apply_dog_ear_corner(
                    &mut buf,
                    w,
                    h,
                    name,
                    leg,
                    desk_fill_rgb,
                    art_mask.as_deref_mut(),
                    artifact_bits::FOLD_CREASE,
                );
                fold_corner = name.to_string();
            }
        }
    }

    // Marker highlighter: translucent wash band, content stays readable.
    let highlight_prob = match cfg.realism.highlighter_prob_cap {
        Some(cap) => (s * 0.4).min(cap),
        None => s * 0.4,
    };
    if rng.gen::<f32>() < highlight_prob {
        let palette = [
            ("yellow", [255.0, 232.0, 110.0]),
            ("pink", [255.0, 165.0, 195.0]),
            ("green", [165.0, 232.0, 165.0]),
        ];
        let (cname, col) = palette[rng.gen_range(0..3)];
        let bh = (h as f32 * rng.gen_range(0.02..0.05)) as u32;
        let y0 = (h as f32 * rng.gen_range(0.15..0.80)) as u32;
        for y in y0..(y0 + bh).min(h) {
            for x in (w as f32 * 0.10) as u32..((w as f32 * 0.88) as u32).min(w) {
                let pix = (y as usize) * (w as usize) + (x as usize);
                let i = pix * 3;
                for c in 0..3 {
                    buf[i + c] = buf[i + c] * 0.72 + col[c] * 0.28;
                }
                if let Some(ref mut am) = art_mask {
                    am[pix] |= artifact_bits::HIGHLIGHTER;
                }
            }
        }
        highlight = cname.to_string();
    }

    // Paper-fold creases: coupled 3D kink warp (non-flatbed) + dihedral bevel + ink-flake cracking.
    let mut fold_creases: Vec<[f32; 3]> = Vec::new();
    let mut crease_kinks: Vec<CreaseKinkParam> = Vec::new();
    let n_crease = if rng.gen::<f32>() < s * 0.40 {
        rng.gen_range(1..=2)
    } else {
        0
    };
    let crease_crack_strength = if n_crease > 0 && cfg.realism.enable_dihedral_creases {
        s * rng.gen_range(0.35..0.75)
    } else {
        0.0
    };
    let morph_fill_rgb: Option<[f32; 3]> = if use_detached || frame_mode == "inset" {
        Some(desk_fill_rgb)
    } else {
        None
    };
    for crease_idx in 0..n_crease {
        let ang = rng.gen_range(0.0..180.0f32).to_radians();
        let pos = rng.gen_range(0.15..0.85);
        let cstr = rng.gen_range(0.5..1.0) * s;
        let crease_ph = rng.gen_range(0.0..std::f32::consts::TAU);
        let (nx, ny) = (ang.cos(), ang.sin());
        let w_v = (w.min(h) as f32 * 0.0014).clamp(1.0, 3.5);
        let w_r = (w_v * 0.90).clamp(1.0, 3.0);
        let shade_w = w.min(h) as f32 * rng.gen_range(0.015..0.035);
        let lim = (w_v * 2.5 + 2.0).max(shade_w) + 2.0 * rescale_k;
        let off = (pos - 0.5) * w.min(h) as f32;
        let hw = w as f32 / 2.0;
        let hh = h as f32 / 2.0;
        let crack_seed = (file_seed as u32) ^ (crease_idx as u32).wrapping_mul(0x9E37_79B9);
        if morph_active {
            let mut krng = ChaCha8Rng::seed_from_u64(
                file_seed ^ morph_warp::TAG_CREASE_KINK ^ (crease_idx as u64),
            );
            let px = hw as f64 + off as f64 * nx as f64;
            let py = hh as f64 + off as f64 * ny as f64;
            let c_pos = (1.0 + krng.gen_range(0.0..0.22f64) * cstr as f64).clamp(0.65, 1.25);
            let c_neg = (1.0 + krng.gen_range(0.0..0.22f64) * cstr as f64).clamp(0.65, 1.25);
            let gamma_pos = (krng.gen_range(-0.14..0.14f64) * cstr as f64).clamp(-0.32, 0.32);
            let gamma_neg = (krng.gen_range(-0.14..0.14f64) * cstr as f64).clamp(-0.32, 0.32);
            let kink = CreaseKinkParam::normalized(
                px, py, nx as f64, ny as f64, c_pos, c_neg, gamma_pos, gamma_neg, 0,
            );
            kink.apply_backward(&mut buf, w, h, morph_fill_rgb);
            if let Some(ref mut am) = art_mask {
                kink.apply_backward_u16(am, w, h);
            }
            crease_kinks.push(kink);
        }
        for y in 0..h {
            let c = ny * (y as f32 - hh) - nx * hw - off;
            let (mut xa, mut xb) = if nx.abs() < 1e-9 {
                if (ny * (y as f32 - hh) - off).abs() < lim + 1e-3 {
                    (0i64, w as i64 - 1)
                } else {
                    continue;
                }
            } else {
                let (mut lo, mut hi) = ((-lim - c) / nx, (lim - c) / nx);
                if lo > hi {
                    std::mem::swap(&mut lo, &mut hi);
                }
                (lo.floor() as i64 - 2, hi.ceil() as i64 + 2)
            };
            xa = xa.max(0);
            xb = xb.min(w as i64 - 1);
            for x in xa..=xb {
                let dx0 = x as f32 - hw;
                let dy0 = y as f32 - hh;
                let along = -dx0 * ny + dy0 * nx;
                let wobble = if !morph_active && cfg.realism.enable_dihedral_creases {
                    (0.65 * (along * 0.025 + crease_ph).sin()
                        + 0.35 * (along * 0.083 + crease_ph * 1.7).sin())
                        * 1.1
                        * rescale_k
                } else {
                    0.0
                };
                let d = dx0 * nx + dy0 * ny - off + wobble;
                let av = d.abs();
                if av > lim {
                    continue;
                }
                let pix = (y as usize) * (w as usize) + (x as usize);
                let i = pix * 3;
                let facet = if d < 0.0 && av < shade_w {
                    let t = 1.0 - av / shade_w;
                    1.0 - 0.11 * cstr * t * t
                } else if d > 0.0 && av < shade_w * 0.6 {
                    let t = 1.0 - av / (shade_w * 0.6);
                    1.0 + 0.03 * cstr * t * t
                } else {
                    1.0
                };
                let valley = (-((d + 0.35 * w_v) / w_v).powi(2)).exp();
                let ridge = (-((d - 0.85 * w_v) / w_r).powi(2)).exp();
                let mult = facet * (1.0 - 0.34 * cstr * valley);
                let spec = 38.0 * cstr * ridge;
                for c in 0..3 {
                    let v = buf[i + c] * mult;
                    let headroom = ((255.0 - v) / 255.0).clamp(0.15, 1.0);
                    buf[i + c] = (v + spec * headroom).clamp(0.0, 255.0);
                }
                if crease_crack_strength > 0.0 && av < w_v * 1.15 {
                    let luma = 0.299 * buf[i] + 0.587 * buf[i + 1] + 0.114 * buf[i + 2];
                    if luma < 165.0 {
                        let core_w = (-(d / (w_v * 0.65)).powi(2)).exp();
                        let q_along = (along * 0.65).floor() as i32;
                        let q_perp = (d * 1.2).floor() as i32;
                        let hh_u = realism::hash2_u32(q_along, q_perp, crack_seed);
                        let thresh = 1.0 - (0.55 * crease_crack_strength * core_w).clamp(0.0, 0.72);
                        if hh_u > thresh {
                            let flake = ((hh_u - thresh) / (1.0 - thresh).max(1e-4)).sqrt()
                                * (0.55 + 0.33 * crease_crack_strength);
                            const FIBER: [f32; 3] = [238.0, 234.0, 224.0];
                            for c in 0..3 {
                                buf[i + c] = buf[i + c] * (1.0 - flake) + FIBER[c] * flake;
                            }
                        }
                    }
                }
                if valley > 0.25 || ridge > 0.25 {
                    if let Some(ref mut am) = art_mask {
                        am[pix] |= artifact_bits::FOLD_CREASE;
                    }
                }
            }
        }
        fold_creases.push([ang.to_degrees(), pos, cstr]);
    }

    tick!("artifacts");

    // --- 3b2. heavy wear: ink loss, printer artifacts, eraser, stains + Xerox drum ghost ---
    let wear_p = wear::apply(&mut buf, w, h, &mut rng, s, rescale_k);
    let (drum_ghost_period_px, drum_ghost_alpha) = if cfg.realism.enable_drum_ghost {
        wear::apply_drum_ghost_pass(&mut buf, w, h, &mut rng, s, rescale_k)
    } else {
        (0, 0.0)
    };

    tick!("wear");

    // --- 3c. radial lens distortion (monotonicity-guarded bilinear warp on phone profiles) ---
    let mut dist_k1 = s * rng.gen_range(-0.18..0.30);
    let mut dist_k2 = s * rng.gen_range(-0.05..0.05);
    let norm0 = (w.min(h) as f32 / 2.0).max(1.0);
    let r_max = (((w as f32 / 2.0).powi(2) + (h as f32 / 2.0).powi(2)).sqrt() / norm0).max(0.0);
    if dist_k1 > 0.0 {
        dist_k1 = -dist_k1 * (0.18 / 0.30);
    }
    if dist_k2 > 0.0 {
        dist_k2 = -dist_k2;
    }
    let bleed = 0.004 * w.min(h) as f32;
    let mut dist_fit_scale = 1.0f32;
    {
        let mut peak = 0.0f32;
        let mut r = 0.0f32;
        while r <= r_max {
            let f = (1.0 + dist_k1 * r * r + dist_k2 * r * r * r * r).max(0.2);
            peak = peak.max(((1.0 / f - 1.0).max(0.0)) * r * norm0);
            r += 0.05;
        }
        if peak > bleed && peak > 1e-6 {
            dist_fit_scale = (bleed / peak).clamp(0.0, 1.0);
            dist_k1 *= dist_fit_scale;
            dist_k2 *= dist_fit_scale;
        }
    }
    let (mk1, mk2, mono_scale) =
        morph_warp::clamp_lens_monotonic(dist_k1 as f64, dist_k2 as f64, r_max as f64 * 1.15);
    if mono_scale < 1.0 {
        dist_k1 = mk1 as f32;
        dist_k2 = mk2 as f32;
        dist_fit_scale = (dist_fit_scale * mono_scale as f32).clamp(0.0, 1.0);
    }
    let lens_warp_applied = morph_active && (dist_k1.abs() > 1e-9 || dist_k2.abs() > 1e-9);
    if lens_warp_applied {
        morph_warp::apply_lens_backward(
            &mut buf,
            w,
            h,
            dist_k1 as f64,
            dist_k2 as f64,
            morph_fill_rgb,
        );
        if let Some(ref mut am) = art_mask {
            morph_warp::apply_lens_backward_u16(am, w, h, dist_k1 as f64, dist_k2 as f64);
        }
    }

    tick!("lens");

    // --- 4. focus: uniform defocus or oblique tilt-shift band + Petzval field curvature + handheld micro-shake ---
    let focus_roll: f32 = rng.gen();
    let mut focus_mode: &str = if is_scanner_mtf || focus_roll < 0.5 {
        "uniform"
    } else {
        "tilt"
    };
    let focus_y = rng.gen_range(0.25..0.75);
    let focus_x = rng.gen_range(0.25..0.75);
    let focus_h = rng.gen_range(0.10..0.35);
    // Arbitrary oblique angle theta in [0, 180) deg (diagonal/angled depth-of-field band).
    let focus_angle_deg: f32 = rng.gen_range(0.0..180.0);
    let raw_tilt_sigma = s * rng.gen_range(0.55..1.75) * rescale_k;
    let raw_blur_sigma = s * rng.gen_range(0.25..1.35) * rescale_k;
    let (mut tilt_sigma, mut blur_sigma) = match cfg.realism.mtf_profile {
        realism::ScannerMtfProfile::FlatbedArchivalSharp => (
            0.0,
            if s > 0.05 {
                rng.gen_range(0.22..0.36) * rescale_k
            } else {
                0.0
            },
        ),
        realism::ScannerMtfProfile::LibraryOverhead => (
            0.0,
            if s > 0.05 {
                rng.gen_range(0.42..0.64) * rescale_k
            } else {
                0.0
            },
        ),
        realism::ScannerMtfProfile::PhoneSoft => {
            let bs = s * rng.gen_range(0.65..1.85) * rescale_k;
            (if is_scanner_mtf { 0.0 } else { raw_tilt_sigma }, bs)
        }
        realism::ScannerMtfProfile::PhoneOptics => (
            if is_scanner_mtf { 0.0 } else { raw_tilt_sigma },
            raw_blur_sigma,
        ),
    };
    let mut defocus_tail_active = false;
    if !is_scanner_mtf && s > 0.05 && cfg.realism.defocus_tail_prob > 0.0 {
        let mut tail_rng = ChaCha8Rng::seed_from_u64(file_seed ^ 0x4445_464F_4355_5354);
        if tail_rng.gen::<f32>() < cfg.realism.defocus_tail_prob.clamp(0.0, 1.0)
            && interior_ink_contrast >= 70.0
        {
            let tail_sigma = tail_rng.gen_range(1.1f32..1.9f32) * rescale_k;
            focus_mode = "uniform";
            tilt_sigma = 0.0;
            blur_sigma = tail_sigma;
            defocus_tail_active = true;
        }
    }
    // Faint-ink guard: never let heavy defocus or tilt blur erase globally faint low-contrast HW ink.
    if (cfg.realism.defocus_tail_prob > 0.0 || cfg.realism.skip_ink_degrade)
        && interior_ink_contrast < 70.0
    {
        blur_sigma = blur_sigma.min(0.65 * rescale_k);
        tilt_sigma = tilt_sigma.min(0.65 * rescale_k);
    }
    let (micro_shake_angle_deg, micro_shake_len_px, micro_shake_curvature) =
        if !is_scanner_mtf && s > 0.15 && rng.gen::<f32>() < 0.30 {
            let mut curv_rng = ChaCha8Rng::seed_from_u64(file_seed ^ 0x4D53_484B_4355_5256);
            let angle = rng.gen_range(0.0..180.0f32);
            // Total 2D trajectory arc length ~1.0..5.5 px at native scale (scaled by strength
            // and `rescale_k`, keeping sheet-music stems and noteheads legible).
            let raw_len = (0.45 + 0.55 * s) * rng.gen_range(1.0..5.5f32) * rescale_k;
            let len_px = raw_len.clamp(0.45, 5.5);
            let curvature = curv_rng.gen_range(0.20..0.85f32);
            (angle, len_px, curvature)
        } else {
            (0.0, 0.0, 0.0)
        };
    let (ca_optical_center, ca_cubic_weight, mut field_curvature) =
        if cfg.realism.enable_radial_optics && s > 0.05 {
            (
                [rng.gen_range(0.44..0.56f32), rng.gen_range(0.44..0.56f32)],
                0.75f32,
                s * rng.gen_range(0.15..0.38),
            )
        } else {
            ([0.5, 0.5], 0.0, 0.0)
        };
    if defocus_tail_active {
        field_curvature = 0.0;
    }
    if defocus_tail_active && blur_sigma > 0.05 {
        gaussian_blur_rgb_f32_apply(&mut buf, w, h, blur_sigma, |_y, dst_row, blur_row| {
            for (dst_px, bl_px) in dst_row
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(blur_row.as_chunks::<3>().0.iter())
            {
                let (sr, sg, sb) = (dst_px[0], dst_px[1], dst_px[2]);
                let (br, bg, bb) = (bl_px[0], bl_px[1], bl_px[2]);
                let orig_luma = 0.299 * sr + 0.587 * sg + 0.114 * sb;
                let blur_luma = 0.299 * br + 0.587 * bg + 0.114 * bb;
                if orig_luma < interior_p90 - 8.0 && blur_luma > orig_luma {
                    let orig_drop = interior_p90 - orig_luma;
                    // Preserve faint ink strokes (orig_drop < 110) while tapering sharp-ink
                    // blend-back to 0.0 on strong dark ink (orig_drop >= 190) so blurred phone
                    // photos remain genuinely optically soft rather than pinhole-ringed.
                    let keep_frac = if orig_drop >= 110.0 {
                        let t = ((orig_drop - 110.0) / 80.0).clamp(0.0, 1.0);
                        0.40 * (1.0 - t)
                    } else {
                        0.40
                    };
                    let max_blur_luma = interior_p90 - keep_frac * orig_drop;
                    if keep_frac > 0.0 && blur_luma > max_blur_luma {
                        let alpha_orig = ((blur_luma - max_blur_luma)
                            / (blur_luma - orig_luma).max(1e-4))
                        .clamp(0.0, 1.0);
                        dst_px[0] = (br * (1.0 - alpha_orig) + sr * alpha_orig).clamp(0.0, 255.0);
                        dst_px[1] = (bg * (1.0 - alpha_orig) + sg * alpha_orig).clamp(0.0, 255.0);
                        dst_px[2] = (bb * (1.0 - alpha_orig) + sb * alpha_orig).clamp(0.0, 255.0);
                        continue;
                    }
                }
                dst_px[0] = br.clamp(0.0, 255.0);
                dst_px[1] = bg.clamp(0.0, 255.0);
                dst_px[2] = bb.clamp(0.0, 255.0);
            }
        });
    }
    if !use_gpu {
        let tilt_branch = focus_mode == "tilt" && tilt_sigma > 0.05;
        let eff_sigma = if tilt_branch { tilt_sigma } else { blur_sigma };
        if !defocus_tail_active && eff_sigma > 0.05 {
            if tilt_branch {
                let max_r = (0.5 * wf.hypot(hf)).max(1.0);
                let ocx = wf * ca_optical_center[0];
                let ocy = hf * ca_optical_center[1];
                let th_rad = focus_angle_deg.to_radians();
                let (fnx, fny) = (-th_rad.sin(), th_rad.cos());
                let inv_wf = 1.0 / wf.max(1.0);
                let inv_hf = 1.0 / hf.max(1.0);
                let step_x = fnx * inv_wf;
                let has_fc = field_curvature > 0.0;
                gaussian_blur_rgb_f32_apply(&mut buf, w, h, eff_sigma, |y, dst_row, blur_row| {
                    let uy = (y as f32) * inv_hf - focus_y;
                    let mut proj = -focus_x * fnx + uy * fny;
                    let rny = (y as f32 - ocy) / max_r;
                    let rny2 = rny * rny;
                    for x in 0..w {
                        let mt = ((proj.abs() - focus_h) / 0.08).clamp(0.0, 1.0);
                        let mut m = mt * mt * (3.0 - 2.0 * mt);
                        proj += step_x;
                        if has_fc {
                            let rnx = (x as f32 - ocx) / max_r;
                            let t = (((rnx * rnx + rny2) - 0.20) / 0.80).clamp(0.0, 1.0);
                            let m_fc = field_curvature * t * t * (3.0 - 2.0 * t);
                            m = m.max(m_fc);
                        }
                        let i = (x as usize) * 3;
                        for c in 0..3 {
                            dst_row[i + c] = (dst_row[i + c] * (1.0 - m) + blur_row[i + c] * m)
                                .clamp(0.0, 255.0);
                        }
                    }
                });
            } else if field_curvature > 0.0 {
                let max_r = (0.5 * wf.hypot(hf)).max(1.0);
                let ocx = wf * ca_optical_center[0];
                let ocy = hf * ca_optical_center[1];
                gaussian_blur_rgb_f32_apply(&mut buf, w, h, eff_sigma, |y, dst_row, blur_row| {
                    let rny = (y as f32 - ocy) / max_r;
                    let rny2 = rny * rny;
                    for x in 0..w {
                        let rnx = (x as f32 - ocx) / max_r;
                        let t = (((rnx * rnx + rny2) - 0.20) / 0.80).clamp(0.0, 1.0);
                        let m_fc = field_curvature * t * t * (3.0 - 2.0 * t);
                        let m = (0.45 + 0.55 * m_fc).clamp(0.0, 1.0);
                        let i = (x as usize) * 3;
                        for c in 0..3 {
                            dst_row[i + c] = (dst_row[i + c] * (1.0 - m) + blur_row[i + c] * m)
                                .clamp(0.0, 255.0);
                        }
                    }
                });
            } else {
                gaussian_blur_rgb_f32_apply(&mut buf, w, h, eff_sigma, |_y, dst_row, blur_row| {
                    for (dst, &b) in dst_row.iter_mut().zip(blur_row.iter()) {
                        *dst = b.clamp(0.0, 255.0);
                    }
                });
            }
        }
        // Occasional subtle handheld 2D curved-path micro-shake (9-tap bilinear PSF).
        if !defocus_tail_active && micro_shake_len_px > 0.4 && w > 8 && h > 8 {
            let taps = build_micro_shake_kernel(
                file_seed,
                micro_shake_angle_deg,
                micro_shake_len_px,
                micro_shake_curvature,
            );
            apply_micro_shake_kernel(&mut buf, w, h, &taps);
        }
    }

    tick!("focus");

    // --- 5. lighting: glare + shadow + vignette + AWB + phone shadow + specular bloom ---
    let gx = rng.gen_range(0.0..wf);
    let gy = rng.gen_range(0.0..hf);
    let glare_radius = wf.min(hf) * rng.gen_range(0.2..0.6);
    let mut glare_alpha = s * rng.gen_range(0.08..0.26);
    let shadow_angle_deg: f32 = rng.gen_range(0.0..360.0);
    let mut shadow_strength = s * rng.gen_range(0.08..0.28);
    let mut vignette_strength = s * rng.gen_range(0.03..0.15);
    if cfg.realism.flat_geometry {
        glare_alpha = 0.0;
        vignette_strength = 0.0;
    } else if matches!(
        cfg.realism.mtf_profile,
        realism::ScannerMtfProfile::LibraryOverhead
    ) {
        glare_alpha = 0.0;
        shadow_strength *= 0.45;
        vignette_strength *= 0.50;
    }
    let awb_angle_deg: f32 = rng.gen_range(0.0..360.0);
    let awb_warm_cool_strength = if cfg.realism.enable_awb && s > 0.05 {
        s * rng.gen_range(0.10..0.30)
    } else {
        0.0
    };
    let (awb_dx, awb_dy) = (
        awb_angle_deg.to_radians().cos(),
        awb_angle_deg.to_radians().sin(),
    );
    let phone_sh = realism::PhoneShadowParams::sample(&mut rng, s, cfg.realism.enable_phone_shadow);
    let ambient_illum =
        realism::AmbientIllumParams::sample(&mut rng, s, !cfg.realism.flat_geometry);
    let mut spec_bloom = realism::SpecularBloomParams::sample(
        &mut rng,
        s,
        wf,
        hf,
        cfg.realism.enable_specular_bloom,
    );
    if cfg.realism.skip_ink_degrade {
        if interior_ink_contrast < 75.0 {
            glare_alpha = 0.0;
            spec_bloom.strength = 0.0;
        } else if interior_ink_contrast < 115.0 {
            glare_alpha *= 0.35;
            spec_bloom.strength *= 0.35;
        } else {
            glare_alpha = glare_alpha.min(0.16);
            spec_bloom.strength = spec_bloom.strength.min(0.30);
        }
    }
    let use_rolloff =
        spec_bloom.strength > 0.0 || (cfg.realism.skip_ink_degrade && glare_alpha > 0.0);
    let ca_sampled = s * rng.gen_range(0.0..1.5) * rescale_k;
    let ca_px = if toggles.skip_chromatic {
        0.0
    } else {
        ca_sampled
    };
    if !use_gpu {
        let theta = shadow_angle_deg.to_radians();
        let (dx, dy) = (theta.cos(), theta.sin());
        let diag = (wf * wf + hf * hf).sqrt().max(1.0);
        let cx = wf / 2.0;
        let cy = hf / 2.0;
        let max_d = (cx * cx + cy * cy).sqrt().max(1.0);
        let inv_wf = 1.0 / wf.max(1.0);
        let inv_hf = 1.0 / hf.max(1.0);
        for y in 0..h {
            let fy = y as f32;
            let vn = fy * inv_hf;
            for x in 0..w {
                let i = ((y as usize) * (w as usize) + (x as usize)) * 3;
                let fx = x as f32;
                let gd = ((fx - gx).powi(2) + (fy - gy).powi(2)).sqrt();
                let g = (1.0 - gd / glare_radius).max(0.0);
                let add = glare_alpha * 255.0 * g * g;
                let t = ((fx - cx) * dx + (fy - cy) * dy) / diag + 0.5;
                let shadow = 1.0 - shadow_strength * t.clamp(0.0, 1.0);
                let cd = ((fx - cx).powi(2) + (fy - cy).powi(2)).sqrt() / max_d;
                let vig = 1.0 - vignette_strength * cd * cd;
                let un = fx * inv_wf;
                let amb = ambient_illum.eval(un, vn);
                let m = (shadow * vig * amb).max(0.0);
                let ag = realism::awb_channel_gains(
                    fx,
                    fy,
                    cx,
                    cy,
                    diag,
                    awb_dx,
                    awb_dy,
                    awb_warm_cool_strength,
                );
                let ps = realism::phone_shadow_gains(&phone_sh, un, vn);
                let sp = realism::eval_specular_bloom(&spec_bloom, fx, fy);
                let r = buf[i] * m * ag[0] * ps[0] + add + sp;
                let gg = buf[i + 1] * m * ag[1] * ps[1] + add + sp * 0.98;
                let b = buf[i + 2] * m * ag[2] * ps[2] + add + sp * 0.93;
                if use_rolloff {
                    buf[i] = realism::soft_highlight_rolloff(r);
                    buf[i + 1] = realism::soft_highlight_rolloff(gg);
                    buf[i + 2] = realism::soft_highlight_rolloff(b);
                } else {
                    buf[i] = r.clamp(0.0, 255.0);
                    buf[i + 1] = gg.clamp(0.0, 255.0);
                    buf[i + 2] = b.clamp(0.0, 255.0);
                }
            }
        }
    }

    tick!("lighting");

    // --- 5b. chromatic aberration (legacy linear or off-axis cubic radial) ---
    if ca_px > 0.05 && !use_gpu && w > 0 && h > 0 {
        apply_chromatic_aberration_cpu(&mut buf, w, h, ca_px, ca_optical_center, ca_cubic_weight);
    }

    // GPU path (optics chain): execute blur -> lighting -> CA BEFORE CPU Stage 5c
    // (`capture`) and 5d (`apply_usm_hdr`) so GPU matches CPU physical stage order.
    #[cfg(feature = "gpu")]
    if let Some(g) = gpu {
        use doc_photo_degrade_gpu::chain::ChainConfig;
        use doc_photo_degrade_gpu::gpu::LightingKnobs;
        let theta = shadow_angle_deg.to_radians();
        let tilt_branch = focus_mode == "tilt" && tilt_sigma > 0.05;
        let optics_cfg = ChainConfig {
            blur_sigma: if tilt_branch { tilt_sigma } else { blur_sigma },
            field_curvature,
            light: LightingKnobs {
                gx,
                gy,
                glare_radius,
                glare_alpha,
                sh_dx: theta.cos(),
                sh_dy: theta.sin(),
                shadow_strength,
                vignette_strength,
                awb_dx,
                awb_dy,
                awb_strength: awb_warm_cool_strength,
                phone_cx: phone_sh.cx,
                phone_cy: phone_sh.cy,
                phone_hw: phone_sh.hw,
                phone_hh: phone_sh.hh,
                phone_cos_a: phone_sh.cos_a,
                phone_sin_a: phone_sh.sin_a,
                phone_penumbra: phone_sh.penumbra,
                phone_strength_signed: phone_sh.strength * phone_sh.hand_side,
                spec_sx: spec_bloom.sx,
                spec_sy: spec_bloom.sy,
                spec_inv_radius: spec_bloom.inv_radius,
                spec_strength: spec_bloom.strength,
                spec_cos_a: spec_bloom.cos_a,
                spec_sin_a: spec_bloom.sin_a,
                spec_aspect: spec_bloom.aspect,
                spec_rolloff: if use_rolloff { 1.0 } else { 0.0 },
            },
            ca_px,
            ca_optical_center,
            ca_cubic_weight,
            run_blur: !defocus_tail_active && (tilt_branch || blur_sigma > 0.05),
            run_light: true,
            run_ca: ca_px > 0.05,
            tilt_active: tilt_branch,
            focus_y,
            focus_h,
            ..ChainConfig::default()
        };
        let (chained, nw, nh) = g.try_chain(&buf, w, h, &optics_cfg)?;
        buf = chained;
        w = nw;
        h = nh;
        clamp_buf(&mut buf);
    }

    tick!("chromatic");

    // --- 5b2. V3 structured shadows & 2400K↔8000K dual-CCT spatial lighting split (zero-op when default-off) ---
    let (structured_shadow_kind, structured_shadow_strength) = realism::apply_structured_shadow(
        &mut buf,
        w,
        h,
        file_seed,
        s,
        cfg.realism.structured_shadow_prob,
    );
    let dual_cct_kelvin = realism::apply_dual_cct_split(
        &mut buf,
        w,
        h,
        file_seed,
        s,
        cfg.realism.dual_cct_split_prob,
    );

    // --- 5c. capture optics & handling (+ ~40% tape-mended tears) ---
    let mended_tears: Vec<capture::TearNotchSpec> = if carved_tears.is_empty() {
        Vec::new()
    } else {
        let mut tear_mend_rng = ChaCha8Rng::seed_from_u64(file_seed ^ 0x5445_4152_4D45_4E44);
        carved_tears
            .iter()
            .copied()
            .filter(|_| tear_mend_rng.gen::<f32>() < 0.40)
            .collect()
    };
    let (mut capture_p, extra_tear_tapes) = capture::apply_with_probs_and_tears(
        &mut buf,
        w,
        h,
        &mut rng,
        s,
        rescale_k,
        cfg.realism.sticky_prob,
        capture::DEFAULT_HOLE_PROB,
        &mended_tears,
        file_seed,
    );
    if let Some(ref mut am) = art_mask {
        masks::stamp_capture_artifacts(am, art_w, art_h, &capture_p);
        for (edge, th, sf, lf) in extra_tear_tapes {
            let t = th.min(art_w.min(art_h));
            let along = if edge.is_multiple_of(2) { art_w } else { art_h };
            let a0 = ((sf * along as f32) as u32).min(along);
            let a1 = ((sf + lf) * along as f32) as u32;
            let (a0, a1) = (a0.min(along), a1.min(along).max(a0 + 1));
            for u in 0..t {
                for a in a0..a1 {
                    let (px, py) = match edge % 4 {
                        0 => (a, u),
                        1 => (art_w.saturating_sub(1).saturating_sub(u.min(art_w - 1)), a),
                        2 => (a, art_h.saturating_sub(1).saturating_sub(u.min(art_h - 1))),
                        _ => (u, a),
                    };
                    if px < art_w && py < art_h {
                        am[(py as usize) * (art_w as usize) + (px as usize)] |=
                            artifact_bits::TAPE;
                    }
                }
            }
        }
    }

    tick!("capture");

    // --- 5d. smartphone ISP edge-aware HDR USM / archival flatbed CCD edge-acutance USM ---
    let (usm_strength, hdr_shadow_boost) = realism::apply_usm_hdr(
        &mut buf,
        w,
        h,
        &mut rng,
        s,
        cfg.realism.enable_usm,
        cfg.realism.mtf_profile,
        file_seed,
    );

    tick!("usm");

    // --- 6. sensor noise (Poisson-Gaussian + 1/4-res chroma blotch) + 6b. capture downscale ---
    let noise_sampled = s * rng.gen_range(1.8..8.5) * rescale_k;
    let noise_sigma = if toggles.skip_noise {
        0.0
    } else {
        noise_sampled
    };
    let (noise_read_sigma, noise_shot_sigma) =
        if cfg.realism.enable_shot_noise && noise_sigma > 0.05 {
            (noise_sigma * 0.65, noise_sigma * 0.75)
        } else {
            (noise_sigma, 0.0)
        };
    let chroma_noise_sigma =
        if !toggles.skip_noise && cfg.realism.enable_chroma_noise && noise_sigma > 0.05 {
            (noise_sigma * 0.85).clamp(0.0, 12.0)
        } else {
            0.0
        };

    let (scale_x, scale_y) = {
        #[cfg(feature = "gpu")]
        if let Some(g) = gpu {
            use doc_photo_degrade_gpu::chain::ChainConfig;
            let (sx, sy) = if scale_min >= 1.0 {
                (1.0f32, 1.0f32)
            } else {
                let base_scale = scale_min + rng.gen::<f32>() * (1.0 - scale_min);
                let sx = (base_scale * (1.0 + rng.gen_range(-0.025..0.025)))
                    .clamp(scale_min * 0.97, 1.0);
                let sy = (base_scale * (1.0 + rng.gen_range(-0.025..0.025)))
                    .clamp(scale_min * 0.97, 1.0);
                (sx, sy)
            };
            let ds_active = sx < 1.0 || sy < 1.0;
            let run_affine = rot_stash.is_some() || ds_active;
            let (affine_rows, affine_meta, affine_nw, affine_nh) = if run_affine {
                let deg = rot_stash.unwrap_or(0.0);
                let (rows, meta, _, _, nw, nh) = gpu_backend::rotscale_frame(deg, w, h, sx, sy);
                (rows, meta, nw.max(1), nh.max(1))
            } else {
                ([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0.0; 4], w, h)
            };
            let run_noise = noise_sigma > 0.05 || chroma_noise_sigma > 0.05;
            if run_noise || run_affine {
                let post_cfg = ChainConfig {
                    noise_sigma: noise_read_sigma,
                    noise_shot_sigma,
                    chroma_noise_sigma,
                    noise_seed: gpu_backend::noise_seed32(file_seed),
                    run_noise,
                    run_affine,
                    affine_rows,
                    affine_meta,
                    affine_nw,
                    affine_nh,
                    affine_fill: desk_fill_rgb,
                    ..ChainConfig::default()
                };
                let (chained, nw, nh) = g.try_chain(&buf, w, h, &post_cfg)?;
                buf = chained;
                w = nw;
                h = nh;
                if run_affine {
                    rot_scale_fused = true;
                }
                clamp_buf(&mut buf);
            }
            (sx, sy)
        } else {
            if chroma_noise_sigma > 0.05 {
                realism::apply_chroma_noise_cpu(&mut buf, w, h, file_seed, chroma_noise_sigma);
            }
            run_cpu_noise_and_downscale(
                &mut buf,
                &mut w,
                &mut h,
                &mut rng,
                file_seed,
                noise_read_sigma,
                noise_shot_sigma,
                scale_min,
                toggles,
            )?
        }
        #[cfg(not(feature = "gpu"))]
        {
            if chroma_noise_sigma > 0.05 {
                realism::apply_chroma_noise_cpu(&mut buf, w, h, file_seed, chroma_noise_sigma);
            }
            run_cpu_noise_and_downscale(
                &mut buf,
                &mut w,
                &mut h,
                &mut rng,
                file_seed,
                noise_read_sigma,
                noise_shot_sigma,
                scale_min,
                toggles,
            )?
        }
    };

    tick!("noise+downscale");

    // --- 6c. procedural desk surface + contact shadow + holes + ledge + occluder + sheen ---
    if desk_surface != "none" && capture_p.enabled && capture_p.hole_radius > 0 {
        capture_p.hole_desk_through = true;
    }
    let tape_style = if !capture_p.enabled {
        "none".to_string()
    } else if (capture_p.tape_edge + capture_p.sticky_tone).is_multiple_of(3) {
        "clear_frosted".to_string()
    } else {
        "aged_beige".to_string()
    };
    let sheen = realism::SheenParams::sample_with_localized(
        &mut rng,
        file_seed,
        s,
        cfg.realism.enable_sheen,
        cfg.realism.enable_thermal_physics,
        cfg.realism.localized_glare_streak_prob,
    );
    let stand_ledge_px: u32 =
        if cfg.realism.enable_stand_ledge && s > 0.2 && rng.gen::<f32>() < 0.35 {
            let avail_b = frame_quiet_px[3]
                .saturating_sub(frame_cut_px[3])
                .saturating_sub(frame_safe_px);
            let scaled_avail = ((avail_b as f32) * scale_y).floor() as u32;
            let want = (h as f32 * rng.gen_range(0.014..0.032)).round() as u32;
            want.min(scaled_avail)
        } else {
            0
        };
    let tone_curve = realism::ToneCurveParams::sample(&mut rng, s, cfg.realism.enable_tone_curve);

    // --- 7. JPEG compression round-trip (+ optional shifted double-JPEG + WhatsApp tail) ---
    let base_jpeg_quality: u8 = match cfg.jpeg_quality {
        Some(q) => q,
        None => {
            let raw_q = ((80.0 - s * 30.0 + rng.gen_range(-8.0..8.0)).clamp(30.0, 95.0)) as u8;
            if let Some(min_q) = cfg.realism.min_base_jpeg_quality {
                let t = ((raw_q as f32) - 30.0) / 65.0;
                ((min_q as f32) + t * (95.0 - (min_q as f32)))
                    .round()
                    .clamp(min_q as f32, 95.0) as u8
            } else {
                raw_q
            }
        }
    };
    let (jpeg_quality, whatsapp_jpeg_tail) = variance_v3::sample_whatsapp_jpeg_tail(
        base_jpeg_quality,
        cfg.jpeg_quality,
        file_seed,
        cfg.realism.whatsapp_jpeg_tail_prob,
    );
    let (double_jpeg_q1, double_jpeg_dx, double_jpeg_dy) =
        if cfg.realism.enable_double_jpeg && jpeg_quality < 95 && rng.gen::<f32>() < 0.28 * s {
            let q1 = rng
                .gen_range(78..=88u8)
                .max(jpeg_quality.saturating_add(6).min(95));
            (q1, rng.gen_range(2..=6u32), rng.gen_range(2..=6u32))
        } else {
            (0u8, 0u32, 0u32)
        };

    let mut params = DegradeParams {
        schema_version: 1,
        input: String::new(),
        output: String::new(),
        file_seed,
        strength: s,
        backend: backend.to_string(),
        preset: toggles.preset_name().to_string(),
        fast_banks: toggles.fast_banks,
        width: w,
        height: h,
        orig_width,
        orig_height,
        train_width,
        src_width,
        src_height,
        rescale_k,
        paper_grain_sigma,
        paper_speckle_prob,
        curl_side,
        curl_px,
        curl_shade,
        bend_spine_cx,
        bend_spine_w,
        bend_spine_arc_px,
        bend_ripple_fx,
        bend_ripple_fy,
        bend_ripple_ph,
        perspective_max_frac,
        corner_offsets,
        warp_fit_scale,
        warp_out_px,
        rotation_deg,
        rot_scale_fused,
        frame_mode: frame_mode.to_string(),
        frame_pad_px,
        frame_cut_px,
        frame_content_bbox: frame_bbox.unwrap_or([0, 0, 0, 0]),
        frame_quiet_px,
        frame_safe_px,
        dist_k1,
        dist_k2,
        dist_fit_scale,
        focus_mode: focus_mode.to_string(),
        focus_y,
        focus_h,
        tilt_sigma,
        blur_sigma,
        focus_x: if use_gpu { 0.5 } else { focus_x },
        focus_angle_deg: if use_gpu { 0.0 } else { focus_angle_deg },
        micro_shake_angle_deg: if use_gpu { 0.0 } else { micro_shake_angle_deg },
        micro_shake_len_px: if use_gpu { 0.0 } else { micro_shake_len_px },
        micro_shake_curvature: if use_gpu { 0.0 } else { micro_shake_curvature },
        glare_center: [gx, gy],
        glare_radius,
        glare_alpha,
        shadow_angle_deg,
        shadow_strength,
        vignette_strength,
        ca_px,
        ink: ink_p,
        paper: paper_p,
        wear: wear_p,
        capture: capture_p,
        scale_x,
        scale_y,
        tear_count,
        stain_count,
        pencil_count,
        fold_corner,
        fold_creases,
        highlight,
        noise_sigma,
        jpeg_quality,
        codec: "zune".to_string(),
        awb_warm_cool_strength,
        usm_strength,
        desk_surface: desk_surface.clone(),
        crumple_strength,
        sheen_strength: sheen.strength,
        sheen_localized: sheen.localized,
        corner_detach_px,
        corner_detach_modes,
        paper_weave_stock: weave_s.stock.as_str().to_string(),
        paper_weave_strength: weave_s.strength,
        paper_laid_wire_px: weave_s.laid_wire_px,
        paper_laid_chain_px: weave_s.laid_chain_px,
        paper_wove_anisotropy: weave_s.wove_anisotropy,
        paper_tooth_light_deg: weave_s.tooth_light_deg,
        cellulose_fiber_count: pulp_out.cellulose_fiber_count,
        cellulose_fiber_opacity: pulp_out.cellulose_fiber_opacity,
        rag_thread_count: pulp_out.rag_thread_count,
        pulp_fleck_count: pulp_out.pulp_fleck_count,
        surface_lint_count: pulp_out.surface_lint_count,
        dust_mote_count: pulp_out.dust_mote_count,
        edge_oxidation_strength: archival_p.edge_oxidation_strength,
        edge_oxidation_depths: archival_p.edge_oxidation_depths,
        foxing_cluster_count: archival_p.foxing_cluster_count,
        foxing_halo_strength: archival_p.foxing_halo_strength,
        grease_patch_count: archival_p.grease_patch_count,
        grease_patch_strength: archival_p.grease_patch_strength,
        watermark_style: archival_p.watermark_style,
        watermark_strength: archival_p.watermark_strength,
        paper_stock: brdf_p.stock.as_str().to_string(),
        brdf_albedo_ceil: brdf_p.albedo_ceil,
        brdf_black_floor: brdf_p.black_floor,
        brdf_oba_strength: brdf_p.oba_strength,
        brdf_spec_gain: brdf_p.spec_gain,
        brdf_ink_spread: brdf_p.ink_spread,
        cockle_relief_strength: relief_out.cockle_relief_strength,
        tooth_bump_strength: relief_out.tooth_bump_strength,
        raking_light_angle_deg: relief_out.raking_light_angle_deg,
        raking_elevation_deg: relief_out.raking_elevation_deg,
        plate_mark_strength: relief_out.plate_mark_strength,
        plate_mark_inset: relief_out.plate_mark_inset,
        gutter_emboss_strength: relief_out.gutter_emboss_strength,
        phone_shadow_strength: phone_sh.strength,
        phone_shadow_center: [phone_sh.cx, phone_sh.cy],
        phone_shadow_angle_deg: phone_sh.angle_deg,
        phone_shadow_penumbra: phone_sh.penumbra,
        bend_normal_strength,
        bend_light_vec: [bend_lx, bend_ly, bend_lz],
        ca_optical_center,
        ca_cubic_weight,
        field_curvature,
        specular_bloom_strength: spec_bloom.strength,
        specular_bloom_center: [spec_bloom.sx, spec_bloom.sy],
        specular_bloom_radius: spec_bloom.radius,
        specular_bloom_aspect: spec_bloom.aspect,
        specular_bloom_angle_deg: spec_bloom.angle_deg,
        tone_black_lift: tone_curve.black_lift,
        tone_white_ceil: tone_curve.white_ceil,
        tone_contrast: tone_curve.contrast,
        tone_gamma_ev: tone_curve.gamma_ev,
        tone_wb_shift: tone_curve.wb_shift,
        ambient_variation_strength: if use_gpu { 0.0 } else { ambient_illum.strength },
        chroma_noise_sigma,
        hdr_shadow_boost,
        double_jpeg_q1,
        stain_ink_bleed,
        crease_crack_strength,
        drum_ghost_period_px,
        drum_ghost_alpha,
        thermal_fade,
        thermal_tone,
        thermal_scratches,
        scanner_edge_mask: 0,
        scanner_edge_width_px: 0,
        ccd_dust_lines: 0,
        ink_micro_grain_sigma,
        ink_edge_feather_amp,
        ink_halftone_amp,
        stand_ledge_px,
        edge_occluder_kind: "none".to_string(),
        edge_occluder_edge: 0,
        edge_occluder_pen_px: 0.0,
        tape_style,
        oblique_keystone_deg: geo_v3.oblique_keystone_deg,
        oblique_keystone_axis: geo_v3.oblique_keystone_axis.clone(),
        screen_moire_strength: geo_v3.screen_moire_strength,
        screen_moire_freq: geo_v3.screen_moire_freq,
        mobile_scanner_mode: "none".to_string(),
        mobile_scanner_strength: 0.0,
        archival_pdf_mode: "none".to_string(),
        archival_pdf_dropout: 0.0,
        pwm_banding_strength: 0.0,
        pwm_banding_cycles: 0.0,
        low_page_fill_frac: geo_v3.low_page_fill_frac,
        low_page_fill_bg: geo_v3.low_page_fill_bg.clone(),
        viewer_ui_style: "none".to_string(),
        viewer_ui_top_px: 0,
        viewer_ui_bottom_px: 0,
        viewer_ui_scrollbar_px: 0,
        opposite_sliver_edge: "none".to_string(),
        opposite_sliver_frac: 0.0,
        spiral_binding_edge: "none".to_string(),
        spiral_binding_coils: 0,
        library_stamp_present: false,
        library_stamp_style: "none".to_string(),
        whatsapp_jpeg_tail,
        spiral_binding: SpiralBindingParams::default(),
        capture_profile: cfg.capture_profile.clone(),
        binding_mode: "none".to_string(),
        mtf_profile: cfg.realism.mtf_profile.as_str().to_string(),
        iron_gall_strength,
        iron_gall_pinholes,
        stationery_stock: stationery_applied.as_str().to_string(),
        polarity: phi_out.polarity,
        m_bi: phi_out.m_bi,
        sdf_smin: phi_out.sdf_smin,
        chromatic_ink: phi_out.chromatic_ink,
        verso_mode: phi_out.verso_mode,
        phi_clean_anchor: phi_out.phi_clean_anchor,
        library_stamp_grazed: false,
        pencil_crossing_count,
        wire_stand_arms_count: 0,
        viewer_ui_playhead: false,
        viewer_ui_theme: "none".to_string(),
        diagonal_watermark_alpha: 0.0,
        structured_shadow_kind,
        structured_shadow_strength,
        dual_cct_kelvin,
        band_folder: BandFolderParams::default(),
        crease_kinks,
        crumple_geom_seed,
        crumple_geom_amp_px,
        crumple_geom_grid,
        lens_warp_applied,
    };

    let occluder =
        realism::EdgeOccluder::sample(&mut rng, &params, cfg.realism.enable_edge_occluder);
    params.edge_occluder_kind = occluder.kind.to_string();
    params.edge_occluder_edge = occluder.edge;
    params.edge_occluder_pen_px = occluder.pen_px;

    // Apply deferred G7 polarity inversion strictly to on-page pixels post-optics/downscale
    // so bend/framing paper fills, ink_grid, fold_creases, wear, and defocus_tail never
    // treat dark background as ink, while out-of-page desk fill stays uninverted.
    if let Some((floor, ceil)) = deferred_invert_polarity {
        let scale = (ceil - floor) / 255.0;
        let rctx = reproject::ReprojectContext::new(&params);
        let (q_out, r_out) = rctx.visible_page_quads_out();
        let sdf_q = geometry::QuadSdf2D::from_cw_quad(q_out);
        let sdf_r = geometry::QuadSdf2D::from_cw_quad(r_out);
        for y in 0..h {
            let fy = y as f64;
            if let (Some((ql, qr)), Some((rl, rr))) =
                (sdf_q.scanline_x_interval(fy), sdf_r.scanline_x_interval(fy))
            {
                let lo_f = ql.max(rl);
                let hi_f = qr.min(rr);
                if lo_f <= hi_f {
                    let lo = (lo_f.ceil() as i64).clamp(0, w as i64) as u32;
                    let hi = (hi_f.floor() as i64 + 1).clamp(0, w as i64) as u32;
                    let row_base = (y as usize) * (w as usize) * 3;
                    for x in lo..hi {
                        let i = row_base + (x as usize) * 3;
                        for c in 0..3 {
                            buf[i + c] = (floor + (255.0 - buf[i + c]) * scale).clamp(0.0, 255.0);
                        }
                    }
                }
            }
        }
    }

    realism::apply_desk_and_sheen(
        &mut buf,
        &params,
        &desk_surface,
        &sheen,
        stand_ledge_px,
        &occluder,
        file_seed,
    );
    let (out_avail_margins, out_content_bbox) = {
        let safe_x = ((frame_safe_px as f32) * scale_x).ceil().max(2.0) as u32;
        let safe_y = ((frame_safe_px as f32) * scale_y).ceil().max(2.0) as u32;
        let mut avail_left = ((frame_quiet_px[0]
            .saturating_sub(frame_cut_px[0])
            .saturating_sub(frame_safe_px)) as f32
            * scale_x)
            .floor() as u32;
        let mut avail_top = ((frame_quiet_px[1]
            .saturating_sub(frame_cut_px[1])
            .saturating_sub(frame_safe_px)) as f32
            * scale_y)
            .floor() as u32;
        let mut avail_right = ((frame_quiet_px[2]
            .saturating_sub(frame_cut_px[2])
            .saturating_sub(frame_safe_px)) as f32
            * scale_x)
            .floor() as u32;
        let mut avail_bottom = ((frame_quiet_px[3]
            .saturating_sub(frame_cut_px[3])
            .saturating_sub(frame_safe_px)) as f32
            * scale_y)
            .floor() as u32;
        let mut projected_cbox: Option<[u32; 4]> = None;
        let [cx0, cy0, cx1, cy1] = params.frame_content_bbox;
        if cx1 > cx0 && cy1 > cy0 {
            let rctx = reproject::ReprojectContext::new(&params);
            let mut min_x = f64::INFINITY;
            let mut min_y = f64::INFINITY;
            let mut max_x = f64::NEG_INFINITY;
            let mut max_y = f64::NEG_INFINITY;
            for (px, py) in [
                (cx0 as f64, cy0 as f64),
                (cx1 as f64, cy0 as f64),
                (cx1 as f64, cy1 as f64),
                (cx0 as f64, cy1 as f64),
            ] {
                let (ox, oy) = rctx.persp_to_output(px, py);
                min_x = min_x.min(ox);
                min_y = min_y.min(oy);
                max_x = max_x.max(ox);
                max_y = max_y.max(oy);
            }
            let ox0 = (min_x.floor().max(0.0) as u32).min(w.saturating_sub(1));
            let oy0 = (min_y.floor().max(0.0) as u32).min(h.saturating_sub(1));
            let ox1 = (max_x.ceil().max(0.0) as u32).min(w.saturating_sub(1));
            let oy1 = (max_y.ceil().max(0.0) as u32).min(h.saturating_sub(1));
            if ox1 > ox0 && oy1 > oy0 {
                projected_cbox = Some([ox0, oy0, ox1, oy1]);
                avail_left = avail_left.min(ox0.saturating_sub(safe_x));
                avail_top = avail_top.min(oy0.saturating_sub(safe_y));
                avail_right = avail_right.min(
                    w.saturating_sub(1)
                        .saturating_sub(ox1)
                        .saturating_sub(safe_x),
                );
                avail_bottom = avail_bottom.min(
                    h.saturating_sub(1)
                        .saturating_sub(oy1)
                        .saturating_sub(safe_y),
                );
            }
        }
        (
            [avail_left, avail_top, avail_right, avail_bottom],
            projected_cbox,
        )
    };
    if cfg.realism.spiral_prob > 0.0 && s > 0.05 {
        let desk_rgb = realism::desk_base_rgb(&desk_surface);
        let mut spiral_rng = ChaCha8Rng::seed_from_u64(file_seed ^ 0x5350_4952_414C_4249);
        params.spiral_binding = capture::apply_spiral_binding(
            &mut buf,
            w,
            h,
            &mut spiral_rng,
            cfg.realism.spiral_prob,
            [
                out_avail_margins[0],
                out_avail_margins[2],
                out_avail_margins[1],
            ],
            desk_rgb,
        );
    }
    let scan_art = realism::apply_scanner_artifacts(
        &mut buf,
        w,
        h,
        &mut rng,
        s,
        cfg.realism.enable_scanner_bar,
        cfg.realism.xerox_heavy,
        out_avail_margins,
    );
    params.scanner_edge_mask = scan_art.edge_mask;
    params.scanner_edge_width_px = scan_art.edge_width_px;
    params.ccd_dust_lines = scan_art.ccd_lines;

    // --- 6d. VARIANCE.md v3 §4.3 capture artifacts (zero-op when default-off) ---
    variance_v3::apply_low_page_fill_background(&mut buf, &params, file_seed);
    variance_v3::apply_screen_moire(
        &mut buf,
        w,
        h,
        file_seed,
        geo_v3.screen_moire_strength,
        geo_v3.screen_moire_freq,
    );
    let (pwm_str, pwm_cyc) =
        variance_v3::apply_pwm_banding(&mut buf, w, h, file_seed, s, cfg.realism.pwm_banding_prob);
    params.pwm_banding_strength = pwm_str;
    params.pwm_banding_cycles = pwm_cyc;
    if params.polarity == 1 {
        let (ms_mode, ms_str) = variance_v3::apply_mobile_scanner_threshold(
            &mut buf,
            w,
            h,
            file_seed,
            s,
            cfg.realism.mobile_scanner_prob,
        );
        params.mobile_scanner_mode = ms_mode;
        params.mobile_scanner_strength = ms_str;
        let (pdf_mode, pdf_drop) = variance_v3::apply_archival_pdf_jbig2(
            &mut buf,
            w,
            h,
            file_seed,
            s,
            cfg.realism.archival_pdf_jbig2_prob,
        );
        params.archival_pdf_mode = pdf_mode;
        params.archival_pdf_dropout = pdf_drop;
    }
    let bind_out = variance_v3::apply_binding_sliver_and_stamp_with_graze(
        &mut buf,
        &params,
        file_seed,
        cfg.realism.binding_sliver_stamp_prob,
        cfg.realism.stamp_graze_prob,
    );
    params.opposite_sliver_edge = bind_out.opposite_sliver_edge;
    params.opposite_sliver_frac = bind_out.opposite_sliver_frac;
    params.spiral_binding_edge = bind_out.spiral_binding_edge;
    params.spiral_binding_coils = bind_out.spiral_binding_coils;
    params.library_stamp_present = bind_out.library_stamp_present;
    params.library_stamp_style = bind_out.library_stamp_style;
    params.library_stamp_grazed = bind_out.library_stamp_grazed;
    params.wire_stand_arms_count = realism::apply_crossing_wire_arms(
        &mut buf,
        w,
        h,
        file_seed,
        s,
        cfg.realism.wire_stand_arms_prob,
    );
    params.diagonal_watermark_alpha = variance_v3::apply_diagonal_watermark(
        &mut buf,
        w,
        h,
        file_seed,
        cfg.realism.diagonal_watermark_prob,
    );
    if cfg.realism.band_folder.enabled {
        let bf_ctx = band_folder::BandFolderContext {
            avail_margins: out_avail_margins,
            content_bbox: out_content_bbox,
            desk_rgb: realism::desk_base_rgb(&desk_surface),
            strength: s,
            has_existing_binding: params.spiral_binding.enabled || params.spiral_binding_coils > 0,
            has_existing_stamp: params.library_stamp_present,
            skip_ditto_tint: cfg.realism.skip_ink_degrade
                || params.polarity != 1
                || params.phi_clean_anchor
                || (params.chromatic_ink != "none" && !params.chromatic_ink.is_empty()),
            has_existing_scanner_border: early_copier_border.copier_border_edges != 0
                || params.scanner_edge_mask != 0
                || frame_mode != "tight",
        };
        let (bf_params, booklet_kink) = band_folder::apply_band_folder_distractors_with_kink(
            &mut buf,
            w,
            h,
            file_seed,
            &cfg.realism.band_folder,
            &bf_ctx,
            morph_active,
            morph_fill_rgb,
        );
        params.band_folder = bf_params;
        if let Some(kink) = booklet_kink {
            params.crease_kinks.push(kink);
        }
        if early_copier_border.copier_border_edges != 0 {
            let cb_edges = mask_cropped_copier_border_edges(
                early_copier_border.copier_border_edges,
                early_copier_border_widths,
                frame_mode,
                frame_cut_px,
            );
            params.band_folder.copier_border_edges = cb_edges;
            params.band_folder.copier_border_width_px = effective_copier_border_width_px(
                cb_edges,
                early_copier_border_widths,
                frame_mode,
                frame_cut_px,
                scale_x,
                scale_y,
            );
        }
    }
    params.binding_mode = if params.spiral_binding.enabled {
        if params.spiral_binding.style == capture::SPIRAL_STYLE_PLASTIC_COMB {
            "comb".to_string()
        } else {
            match params.spiral_binding.edge {
                capture::SPIRAL_EDGE_LEFT => "spiral_left".to_string(),
                capture::SPIRAL_EDGE_RIGHT => "spiral_right".to_string(),
                capture::SPIRAL_EDGE_TOP => "spiral_top".to_string(),
                _ => "spiral_left".to_string(),
            }
        }
    } else if !params.spiral_binding_edge.is_empty() && params.spiral_binding_edge != "none" {
        match params.spiral_binding_edge.as_str() {
            "left" => "spiral_left".to_string(),
            "right" => "spiral_right".to_string(),
            "top" => "spiral_top".to_string(),
            _ => "spiral_left".to_string(),
        }
    } else if params.band_folder.comb_punch_count > 0 {
        if params.band_folder.comb_punch_shape == "rounded_rect" {
            "comb".to_string()
        } else if params.band_folder.comb_punch_edge == "top" {
            "spiral_top".to_string()
        } else {
            "spiral_left".to_string()
        }
    } else if cfg.capture_profile == "book-gutter-bend" || params.curl_side == "spine" {
        "book_gutter".to_string()
    } else {
        "none".to_string()
    };
    let ui_out = variance_v3::apply_viewer_ui_chrome_v10(
        &mut buf,
        &params,
        file_seed,
        cfg.realism.viewer_ui_chrome_prob,
        cfg.realism.viewer_ui_enhanced_v10,
    );
    params.viewer_ui_style = ui_out.style;
    params.viewer_ui_top_px = ui_out.top_px;
    params.viewer_ui_bottom_px = ui_out.bottom_px;
    params.viewer_ui_scrollbar_px = ui_out.scrollbar_px;
    params.viewer_ui_playhead = ui_out.playhead;
    params.viewer_ui_theme = ui_out.theme;
    if params.viewer_ui_theme == "dark" {
        params.polarity = -1;
    }

    struct CornerCurlStamp {
        corner_idx: usize,
        radius_px: f32,
        quad: [(f32, f32); 4],
    }
    let mut corner_curl_stamp: Option<CornerCurlStamp> = None;
    let suppress_corner_curl = (params.low_page_fill_bg != "none"
        && params.low_page_fill_bg != "desk_wood")
        || (!params.viewer_ui_style.is_empty() && params.viewer_ui_style != "none")
        || params.band_folder.stand_room_present;
    if !cfg.realism.flat_geometry
        && s > 0.15
        && params.fold_corner == "none"
        && !suppress_corner_curl
    {
        // Edge occupancy bits: 1=left, 2=right, 4=top, 8=bottom.
        let mut occupied_edges = 0u8;
        if params.spiral_binding.enabled {
            match params.spiral_binding.edge {
                capture::SPIRAL_EDGE_LEFT => occupied_edges |= 1,
                capture::SPIRAL_EDGE_RIGHT => occupied_edges |= 2,
                capture::SPIRAL_EDGE_TOP => occupied_edges |= 4,
                _ => {}
            }
        }
        match params.spiral_binding_edge.as_str() {
            "left" => occupied_edges |= 1,
            "right" => occupied_edges |= 2,
            "top" => occupied_edges |= 4,
            _ => {}
        }
        match params.opposite_sliver_edge.as_str() {
            "left" => occupied_edges |= 1,
            "right" => occupied_edges |= 2,
            _ => {}
        }
        if params.band_folder.comb_punch_count > 0 {
            match params.band_folder.comb_punch_edge.as_str() {
                "left" => occupied_edges |= 1,
                "top" => occupied_edges |= 4,
                _ => {}
            }
        }
        match params.band_folder.book_block_edge.as_str() {
            "left" => occupied_edges |= 1,
            "right" => occupied_edges |= 2,
            "bottom" => occupied_edges |= 8,
            _ => {}
        }
        if params.viewer_ui_top_px > 0 {
            occupied_edges |= 4;
        }
        if params.viewer_ui_bottom_px > 0 {
            occupied_edges |= 8;
        }
        if params.viewer_ui_scrollbar_px > 0 {
            occupied_edges |= 2;
        }

        let mut curl_rng = ChaCha8Rng::seed_from_u64(file_seed ^ 0x434F_524E_4C49_4654);
        if curl_rng.gen::<f32>() < s * 0.30 {
            let candidates: Vec<usize> = (0..4usize)
                .filter(|&c| {
                    let c_edges = match c {
                        0 => 1 | 4,
                        1 => 2 | 4,
                        2 => 2 | 8,
                        _ => 1 | 8,
                    };
                    if (occupied_edges & c_edges) != 0 {
                        return false;
                    }
                    let mr = match c {
                        0 => out_avail_margins[0].min(out_avail_margins[1]),
                        1 => out_avail_margins[2].min(out_avail_margins[1]),
                        2 => out_avail_margins[2].min(out_avail_margins[3]),
                        _ => out_avail_margins[0].min(out_avail_margins[3]),
                    };
                    mr >= 8
                })
                .collect();
            if !candidates.is_empty() {
                let c_idx = candidates[curl_rng.gen_range(0..candidates.len())];
                let rctx = reproject::ReprojectContext::new(&params);
                let (q_out, r_out) = rctx.visible_page_quads_out();
                if let Some(src_quad) =
                    select_corner_curl_src_quad(&params.frame_mode, q_out, r_out, c_idx)
                {
                    let mut quad = [(0.0f32, 0.0f32); 4];
                    for ci in 0..4 {
                        quad[ci] = (src_quad[ci].0 as f32, src_quad[ci].1 as f32);
                    }
                    let qpt = quad[c_idx];
                    if qpt.0.is_finite()
                        && qpt.1.is_finite()
                        && qpt.0 >= 0.0
                        && qpt.0 <= w as f32
                        && qpt.1 >= 0.0
                        && qpt.1 <= h as f32
                    {
                        let desk_rgb = realism::desk_base_rgb(&desk_surface);
                        let curl_out = capture::apply_corner_lift_curl(
                            &mut buf,
                            w,
                            h,
                            &mut curl_rng,
                            c_idx,
                            out_avail_margins,
                            0,
                            desk_rgb,
                            Some(quad),
                            out_content_bbox,
                            s,
                            None,
                        );
                        if curl_out.radius_px > 0.0 {
                            params.fold_corner = curl_out.corner;
                            corner_curl_stamp = Some(CornerCurlStamp {
                                corner_idx: c_idx,
                                radius_px: curl_out.radius_px,
                                quad,
                            });
                        }
                    }
                }
            }
        }
    }
    tick!("desk+sheen");

    let mut out_img = if tone_curve.enabled {
        let lut = tone_curve.build_lut();
        vec_to_image_with_lut(&buf, w, h, &lut)
    } else {
        vec_to_image(&buf, w, h)
    };
    if double_jpeg_q1 > 0 && jpeg_quality < 100 {
        if let Some(p1) =
            jpeg_roundtrip_shifted(&out_img, double_jpeg_q1, double_jpeg_dx, double_jpeg_dy)
        {
            out_img = p1;
        }
    }
    if jpeg_quality < 100 {
        if let Ok((jpeg_bytes, _)) = encode_jpeg_bytes(out_img.as_raw(), w, h, jpeg_quality) {
            if let Ok(dec) = decode_jpeg_bytes(&jpeg_bytes, "jpeg round-trip") {
                if dec.width() == w && dec.height() == h {
                    out_img = dec;
                }
            }
        }
    }

    tick!("jpeg");

    let masks = if cfg.masks.any() {
        let mut m = masks::build_masks(
            &cfg.masks,
            &params,
            clean_luma.as_deref(),
            art_mask.as_deref().map(|am| (am, art_w, art_h)),
        );
        if let Some(ref mut art) = m.artifacts {
            realism::stamp_realism_masks(art, &params, &sheen, stand_ledge_px, &occluder);
            if let Some(st) = corner_curl_stamp {
                capture::stamp_corner_lift_curl_mask(
                    art,
                    w,
                    h,
                    st.corner_idx,
                    st.radius_px,
                    Some(st.quad),
                    artifact_bits::FOLD_CREASE,
                );
            }
        }
        Some(m)
    } else {
        None
    };

    Ok(DegradeResult {
        image: out_img,
        params,
        masks,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_cpu_noise_and_downscale(
    buf: &mut Vec<f32>,
    w: &mut u32,
    h: &mut u32,
    rng: &mut ChaCha8Rng,
    file_seed: u64,
    noise_read_sigma: f32,
    noise_shot_sigma: f32,
    scale_min: f32,
    toggles: &StageToggles,
) -> Result<(f32, f32), String> {
    let noise_active = noise_read_sigma > 0.05 || noise_shot_sigma > 0.05;
    if toggles.fast_banks && noise_active {
        if noise_shot_sigma > 0.0 {
            let bank =
                banks::generate_gauss_bank(file_seed, banks::TAG_NOISE, banks::BANK_TILE, 1.0);
            let (ox, oy) = banks::bank_offset(rng, banks::BANK_TILE);
            let tile = banks::BANK_TILE;
            let t = tile as usize;
            let n = bank.len();
            let third = n / 3;
            let stride = *w as usize;
            let sr2 = noise_read_sigma * noise_read_sigma;
            let ss2 = noise_shot_sigma * noise_shot_sigma;
            for (pix, px) in buf.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let x = (pix % stride) as u32;
                let y = (pix / stride) as u32;
                let base = ((y + oy) % tile) as usize * t + ((x + ox) % tile) as usize;
                let luma = ((px[0] + px[1] + px[2]) / (3.0 * 255.0)).max(0.01);
                let eff = (sr2 + ss2 * luma).sqrt();
                for c in 0..3 {
                    px[c] += bank[(base + c * third) % n] * eff;
                }
            }
        } else {
            let bank = banks::generate_gauss_bank(
                file_seed,
                banks::TAG_NOISE,
                banks::BANK_TILE,
                noise_read_sigma,
            );
            let (ox, oy) = banks::bank_offset(rng, banks::BANK_TILE);
            banks::apply_noise_banked(buf, *w, &bank, banks::BANK_TILE, ox, oy);
        }
        clamp_buf(buf);
    } else if noise_active {
        if noise_shot_sigma > 0.0 {
            let sr2 = noise_read_sigma * noise_read_sigma;
            let ss2 = noise_shot_sigma * noise_shot_sigma;
            for px in buf.as_chunks_mut::<3>().0 {
                let luma = ((px[0] + px[1] + px[2]) / (3.0 * 255.0)).max(0.01);
                let eff = (sr2 + ss2 * luma).sqrt();
                for ch in px.iter_mut() {
                    *ch += gauss(rng) * eff;
                }
            }
        } else {
            for v in buf.iter_mut() {
                *v += gauss(rng) * noise_read_sigma;
            }
        }
        clamp_buf(buf);
    }
    let (sx, sy) = if scale_min >= 1.0 {
        (1.0f32, 1.0f32)
    } else {
        let base_scale = scale_min + rng.gen::<f32>() * (1.0 - scale_min);
        let sx = (base_scale * (1.0 + rng.gen_range(-0.025..0.025))).clamp(scale_min * 0.97, 1.0);
        let sy = (base_scale * (1.0 + rng.gen_range(-0.025..0.025))).clamp(scale_min * 0.97, 1.0);
        (sx, sy)
    };
    if sx < 1.0 || sy < 1.0 {
        let nw = ((*w as f32 * sx) as u32).max(1);
        let nh = ((*h as f32 * sy) as u32).max(1);
        let tmp = vec_to_image(buf, *w, *h);
        let rs = resize_rgb_fir(tmp, nw, nh, file_seed ^ 0x5253_5A32)?;
        *w = nw;
        *h = nh;
        *buf = rs
            .pixels()
            .flat_map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
            .collect();
    }
    Ok((sx, sy))
}

/// Standard-normal sample via Box-Muller.
fn gauss(rng: &mut ChaCha8Rng) -> f32 {
    let u1: f32 = rng.gen_range(1e-6..1.0);
    let u2: f32 = rng.gen_range(0.0..1.0);
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
}

fn clamp_buf(buf: &mut [f32]) {
    for v in buf.iter_mut() {
        *v = v.clamp(0.0, 255.0);
    }
}

/// Select the corner-lift curl anchor quad so `"tight"` framing never anchors outside `r_out ∩ q_out`.
fn select_corner_curl_src_quad(
    frame_mode: &str,
    q_out: [(f64, f64); 4],
    r_out: [(f64, f64); 4],
    c_idx: usize,
) -> Option<[(f64, f64); 4]> {
    if frame_mode == "tight" {
        let sdf_r = geometry::QuadSdf2D::from_cw_quad(r_out);
        let sdf_q = geometry::QuadSdf2D::from_cw_quad(q_out);
        let q_in_r = sdf_r
            .outside_dist_and_normal(q_out[c_idx].0, q_out[c_idx].1)
            .0
            <= 0.5;
        let r_in_q = sdf_q
            .outside_dist_and_normal(r_out[c_idx].0, r_out[c_idx].1)
            .0
            <= 0.5;
        if q_in_r {
            Some(q_out)
        } else if r_in_q {
            Some(r_out)
        } else {
            None
        }
    } else {
        Some(q_out)
    }
}

/// Clear `copier_border_edges` bits whose edge was completely cropped off by `tight` framing.
fn mask_cropped_copier_border_edges(
    edges: u8,
    edge_widths: [u32; 4],
    frame_mode: &str,
    frame_cut_px: [u32; 4],
) -> u8 {
    if frame_mode != "tight" || edges == 0 {
        return edges;
    }
    let mut out = edges;
    for (e, bit) in [(0usize, 1u8), (1, 4), (2, 2), (3, 8)] {
        if (out & bit) != 0 && edge_widths[e] > 0 && frame_cut_px[e] >= edge_widths[e] {
            out &= !bit;
        }
    }
    out
}

/// Compute remaining max copier border width (scaled) after `tight` framing crops `frame_cut_px`.
fn effective_copier_border_width_px(
    cb_edges: u8,
    edge_widths: [u32; 4],
    frame_mode: &str,
    frame_cut_px: [u32; 4],
    scale_x: f32,
    scale_y: f32,
) -> u32 {
    if cb_edges == 0 {
        return 0;
    }
    [
        (0usize, 1u8, scale_x),
        (1, 4, scale_y),
        (2, 2, scale_x),
        (3, 8, scale_y),
    ]
    .into_iter()
    .filter(|&(_, bit, _)| (cb_edges & bit) != 0)
    .map(|(e, _, sc)| {
        let rem_w = if frame_mode == "tight" {
            edge_widths[e].saturating_sub(frame_cut_px[e])
        } else {
            edge_widths[e]
        };
        ((rem_w as f32) * sc).round().max(1.0) as u32
    })
    .max()
    .unwrap_or(0)
}

/// Stage 5b chromatic aberration on CPU using a `(2 * max_dy + 1)`-row rolling ring buffer.
fn apply_chromatic_aberration_cpu(
    buf: &mut [f32],
    w: u32,
    h: u32,
    ca_px: f32,
    ca_optical_center: [f32; 2],
    ca_cubic_weight: f32,
) {
    if w == 0 || h == 0 || ca_px <= 0.05 {
        return;
    }
    let wf = w as f32;
    let hf = h as f32;
    let max_dy = if ca_cubic_weight > 0.0 {
        let ocy = hf * ca_optical_center[1];
        let max_r = (0.5 * wf.hypot(hf)).max(1.0);
        let max_ny = (ocy.abs().max((hf - ocy).abs())) / max_r;
        let max_gain = (1.0 - ca_cubic_weight)
            .abs()
            .max((1.0 + 0.5 * ca_cubic_weight).abs())
            * ca_px;
        ((1.15 * max_ny * max_gain).ceil() as usize) + 1
    } else {
        ((0.5 * ca_px).ceil() as usize) + 1
    };
    let row_stride = (w as usize) * 3;
    let ring_rows = (2 * max_dy + 1).min(h as usize);
    let mut ring = vec![0.0f32; ring_rows * row_stride];
    let init_end = max_dy.min((h as usize).saturating_sub(1));
    for ry in 0..=init_end {
        let dst_off = (ry % ring_rows) * row_stride;
        let src_off = ry * row_stride;
        ring[dst_off..dst_off + row_stride].copy_from_slice(&buf[src_off..src_off + row_stride]);
    }
    let sample_ring = |ring_buf: &[f32], sx: f32, sy: f32, c: usize| -> f32 {
        let x0 = sx.floor() as i64;
        let y0 = sy.floor() as i64;
        let fx = sx - x0 as f32;
        let fy = sy - y0 as f32;
        if x0 >= 0 && y0 >= 0 && x0 + 1 < w as i64 && y0 + 1 < h as i64 {
            let row0 = &ring_buf[(y0 as usize % ring_rows) * row_stride..];
            let row1 = &ring_buf[((y0 as usize + 1) % ring_rows) * row_stride..];
            let ix = (x0 as usize) * 3 + c;
            let top = row0[ix] * (1.0 - fx) + row0[ix + 3] * fx;
            let bot = row1[ix] * (1.0 - fx) + row1[ix + 3] * fx;
            return top * (1.0 - fy) + bot * fy;
        }
        let at = |xx: i64, yy: i64| -> f32 {
            if xx < 0 || yy < 0 || xx >= w as i64 || yy >= h as i64 {
                geometry::PAPER_BG[c]
            } else {
                let row = &ring_buf[(yy as usize % ring_rows) * row_stride..];
                row[(xx as usize) * 3 + c]
            }
        };
        let top = at(x0, y0) * (1.0 - fx) + at(x0 + 1, y0) * fx;
        let bot = at(x0, y0 + 1) * (1.0 - fx) + at(x0 + 1, y0 + 1) * fx;
        top * (1.0 - fy) + bot * fy
    };
    if ca_cubic_weight > 0.0 {
        let ocx = wf * ca_optical_center[0];
        let ocy = hf * ca_optical_center[1];
        let max_r = (0.5 * wf.hypot(hf)).max(1.0);
        for y in 0..h {
            if y > 0 {
                let load_y = (y as usize) + max_dy;
                if load_y < h as usize {
                    let dst_off = (load_y % ring_rows) * row_stride;
                    let src_off = load_y * row_stride;
                    ring[dst_off..dst_off + row_stride]
                        .copy_from_slice(&buf[src_off..src_off + row_stride]);
                }
            }
            let ny = (y as f32 - ocy) / max_r;
            for x in 0..w {
                let nx = (x as f32 - ocx) / max_r;
                let r2 = (nx * nx + ny * ny).min(1.5);
                let gain = ((1.0 - ca_cubic_weight) + ca_cubic_weight * r2) * ca_px;
                let sx = nx * gain;
                let sy = ny * gain;
                let r = sample_ring(&ring, x as f32 - 0.90 * sx, y as f32 - 0.90 * sy, 0);
                let b = sample_ring(&ring, x as f32 + 1.15 * sx, y as f32 + 1.15 * sy, 2);
                let i = ((y as usize) * (w as usize) + (x as usize)) * 3;
                buf[i] = r.clamp(0.0, 255.0);
                buf[i + 2] = b.clamp(0.0, 255.0);
            }
        }
    } else {
        let w_den = wf.max(1.0);
        let h_den = hf.max(1.0);
        for y in 0..h {
            if y > 0 {
                let load_y = (y as usize) + max_dy;
                if load_y < h as usize {
                    let dst_off = (load_y % ring_rows) * row_stride;
                    let src_off = load_y * row_stride;
                    ring[dst_off..dst_off + row_stride]
                        .copy_from_slice(&buf[src_off..src_off + row_stride]);
                }
            }
            let dy = (y as f32 - hf / 2.0) / h_den;
            for x in 0..w {
                let dx = (x as f32 - wf / 2.0) / w_den;
                let r = sample_ring(&ring, x as f32 - dx * ca_px, y as f32 - dy * ca_px, 0);
                let b = sample_ring(&ring, x as f32 + dx * ca_px, y as f32 + dy * ca_px, 2);
                let i = ((y as usize) * (w as usize) + (x as usize)) * 3;
                buf[i] = r.clamp(0.0, 255.0);
                buf[i + 2] = b.clamp(0.0, 255.0);
            }
        }
    }
}

/// Fast separable 1D Gaussian blur operating directly on an interleaved RGB `f32`
/// buffer via a `(2*r + 1)`-row ring scratch buffer (zero full-canvas allocation,
/// zero `u8` quantization roundtrip), invoking `apply_row(y, dst_row, blur_row)`
/// per row while `dst_row` still holds the unblurred input.
fn gaussian_blur_rgb_f32_apply<F>(buf: &mut [f32], w: u32, h: u32, sigma: f32, mut apply_row: F)
where
    F: FnMut(u32, &mut [f32], &[f32]),
{
    let wu = w as usize;
    let hu = h as usize;
    let row_len = wu * 3;
    if wu == 0 || hu == 0 || buf.len() < hu * row_len || sigma <= 0.05 {
        return;
    }
    let r = ((sigma * 3.0).ceil() as usize).clamp(1, 32);
    let mut k = vec![0.0f32; r + 1];
    let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    k[0] = 1.0;
    let mut sum = 1.0f32;
    for (d, kd) in k.iter_mut().enumerate().skip(1) {
        let v = (-((d * d) as f32) * inv_2s2).exp();
        *kd = v;
        sum += 2.0 * v;
    }
    let inv_sum = 1.0 / sum;
    for kd in &mut k {
        *kd *= inv_sum;
    }

    let ring_rows = 2 * r + 1;
    let mut h_ring = vec![0.0f32; ring_rows * row_len];
    let mut v_row = vec![0.0f32; row_len];

    let hblur_row = |src_row: &[f32], dst_row: &mut [f32]| {
        let k0 = k[0];
        for x in 0..wu {
            let cx = x * 3;
            let mut r_acc = src_row[cx] * k0;
            let mut g_acc = src_row[cx + 1] * k0;
            let mut b_acc = src_row[cx + 2] * k0;
            for (d, &kd) in k.iter().enumerate().skip(1) {
                let lx = x.saturating_sub(d) * 3;
                let rx = (x + d).min(wu - 1) * 3;
                r_acc += (src_row[lx] + src_row[rx]) * kd;
                g_acc += (src_row[lx + 1] + src_row[rx + 1]) * kd;
                b_acc += (src_row[lx + 2] + src_row[rx + 2]) * kd;
            }
            dst_row[cx] = r_acc;
            dst_row[cx + 1] = g_acc;
            dst_row[cx + 2] = b_acc;
        }
    };

    let init_end = r.min(hu - 1);
    for sy in 0..=init_end {
        let slot = sy % ring_rows;
        hblur_row(
            &buf[sy * row_len..(sy + 1) * row_len],
            &mut h_ring[slot * row_len..(slot + 1) * row_len],
        );
    }

    for y in 0..hu {
        if y > 0 && y + r < hu {
            let sy = y + r;
            let slot = sy % ring_rows;
            hblur_row(
                &buf[sy * row_len..(sy + 1) * row_len],
                &mut h_ring[slot * row_len..(slot + 1) * row_len],
            );
        }
        let c_slot = y % ring_rows;
        let k0 = k[0];
        let c_row = &h_ring[c_slot * row_len..(c_slot + 1) * row_len];
        for (dst, &src) in v_row.iter_mut().zip(c_row.iter()) {
            *dst = src * k0;
        }
        for (d, &kd) in k.iter().enumerate().skip(1) {
            let uy = y.saturating_sub(d);
            let dy = (y + d).min(hu - 1);
            let u_slot = uy % ring_rows;
            let d_slot = dy % ring_rows;
            let u_row = &h_ring[u_slot * row_len..(u_slot + 1) * row_len];
            let d_row = &h_ring[d_slot * row_len..(d_slot + 1) * row_len];
            for i in 0..row_len {
                v_row[i] += (u_row[i] + d_row[i]) * kd;
            }
        }
        let dst_row = &mut buf[y * row_len..(y + 1) * row_len];
        apply_row(y as u32, dst_row, &v_row);
    }
}

/// Number of bilinear taps sampled along the 2D handheld camera-shake trajectory.
pub const MICRO_SHAKE_TAPS: usize = 9;

/// Build a centered, normalized 9-tap 2D curved camera-shake PSF kernel `[(dx, dy, weight); 9]`.
///
/// Generates a smooth cubic Bezier trajectory oriented along `angle_deg`, with
/// lateral curvature/jitter controlled by `curvature` (`0.0` = straight 1D line,
/// `> 0.0` = 2D curved arc or S-bend), scaled to total 2D Euclidean arc length
/// `len_px`, weighted with endpoint-dwell & shutter-press velocity modulation
/// (`sum(weights) == 1.0`), and centered at its weighted centroid
/// (`sum(w_i * dx_i) == 0`, `sum(w_i * dy_i) == 0`) to preserve geometric alignment.
pub fn build_micro_shake_kernel(
    seed: u64,
    angle_deg: f32,
    len_px: f32,
    curvature: f32,
) -> [(f32, f32, f32); MICRO_SHAKE_TAPS] {
    if !len_px.is_finite() || len_px <= 0.0 {
        let mut out = [(0.0f32, 0.0f32, 0.0f32); MICRO_SHAKE_TAPS];
        out[MICRO_SHAKE_TAPS / 2].2 = 1.0;
        return out;
    }
    let curv = if curvature.is_finite() {
        curvature.max(0.0)
    } else {
        0.0
    };
    let mut krng = ChaCha8Rng::seed_from_u64(seed ^ 0x4D53_484B_5041_5448);
    let rad = angle_deg.to_radians();
    let (ax, ay) = (rad.cos(), rad.sin());

    let u1 = krng.gen_range(-0.35f32..-0.02f32);
    let u2 = krng.gen_range(0.02f32..0.35f32);
    let (v1, v2) = if curv > 1e-6 {
        let s1 = if krng.gen::<bool>() { 1.0f32 } else { -1.0f32 };
        let s2 = if krng.gen::<f32>() < 0.45 { -s1 } else { s1 };
        (
            s1 * curv * krng.gen_range(0.55f32..1.15f32),
            s2 * curv * krng.gen_range(0.55f32..1.15f32),
        )
    } else {
        (0.0f32, 0.0f32)
    };

    let mut pts = [(0.0f32, 0.0f32); MICRO_SHAKE_TAPS];
    for (i, pt) in pts.iter_mut().enumerate() {
        let t = i as f32 / (MICRO_SHAKE_TAPS - 1) as f32;
        let omt = 1.0 - t;
        let b0 = omt * omt * omt;
        let b1 = 3.0 * omt * omt * t;
        let b2 = 3.0 * omt * t * t;
        let b3 = t * t * t;
        *pt = (
            b0 * (-0.5) + b1 * u1 + b2 * u2 + b3 * 0.5,
            b1 * v1 + b2 * v2,
        );
    }

    let mut segs = [0.0f32; MICRO_SHAKE_TAPS - 1];
    let mut raw_arc = 0.0f32;
    for i in 0..(MICRO_SHAKE_TAPS - 1) {
        let d = (pts[i + 1].0 - pts[i].0).hypot(pts[i + 1].1 - pts[i].1);
        segs[i] = d;
        raw_arc += d;
    }
    let scale = len_px / raw_arc.max(1e-5);
    for pt in &mut pts {
        pt.0 *= scale;
        pt.1 *= scale;
    }

    let mean_ds = (raw_arc * scale) / (MICRO_SHAKE_TAPS - 1) as f32;
    let dwell_amp = krng.gen_range(0.30f32..0.85f32);
    let asym_bias = krng.gen_range(-0.32f32..0.32f32);
    let mut weights = [0.0f32; MICRO_SHAKE_TAPS];
    let mut w_sum = 0.0f32;
    for i in 0..MICRO_SHAKE_TAPS {
        let ds_i = if i == 0 {
            segs[0] * scale
        } else if i + 1 == MICRO_SHAKE_TAPS {
            segs[MICRO_SHAKE_TAPS - 2] * scale
        } else {
            0.5 * (segs[i - 1] + segs[i]) * scale
        };
        let rel_step = (ds_i / mean_ds.max(1e-5)).clamp(0.45, 1.8);
        let vel_dwell = (1.0 / rel_step).powf(0.45);
        let t = i as f32 / (MICRO_SHAKE_TAPS - 1) as f32;
        let u_t = 2.0 * (t - 0.5);
        let end_dwell = 1.0 + dwell_amp * (u_t * u_t);
        let press_bias = 1.0 + asym_bias * u_t;
        let tremor_mod = if curv > 1e-6 {
            krng.gen_range(0.88f32..1.12f32)
        } else {
            1.0f32
        };
        let wi = (vel_dwell * end_dwell * press_bias * tremor_mod).max(0.02);
        weights[i] = wi;
        w_sum += wi;
    }
    let inv_w = 1.0 / w_sum.max(1e-6);
    for wi in &mut weights {
        *wi *= inv_w;
    }

    let cu: f32 = pts.iter().zip(weights.iter()).map(|(p, &wi)| p.0 * wi).sum();
    let cv: f32 = pts.iter().zip(weights.iter()).map(|(p, &wi)| p.1 * wi).sum();

    let mut out = [(0.0f32, 0.0f32, 0.0f32); MICRO_SHAKE_TAPS];
    for i in 0..MICRO_SHAKE_TAPS {
        let lu = pts[i].0 - cu;
        let lv = pts[i].1 - cv;
        out[i] = (lu * ax - lv * ay, lu * ay + lv * ax, weights[i]);
    }
    out
}

/// Convolve an RGB `f32` buffer in-place with a bilinear PSF kernel `taps = [(dx, dy, weight)]`.
pub fn apply_micro_shake_kernel(buf: &mut [f32], w: u32, h: u32, taps: &[(f32, f32, f32)]) {
    let wu = w as usize;
    let hu = h as usize;
    if wu == 0 || hu == 0 || taps.is_empty() || buf.len() < wu * hu * 3 {
        return;
    }
    struct PreTap {
        ix: i32,
        iy: i32,
        w00: f32,
        w10: f32,
        w01: f32,
        w11: f32,
    }
    let mut ptaps = Vec::with_capacity(taps.len());
    let (mut min_ix, mut max_ix1) = (0i32, 1i32);
    let (mut min_iy, mut max_iy1) = (0i32, 1i32);
    for &(ox, oy, wt) in taps {
        if !ox.is_finite() || !oy.is_finite() || !wt.is_finite() || wt == 0.0 {
            continue;
        }
        let ix = ox.floor() as i32;
        let iy = oy.floor() as i32;
        let fx = ox - ix as f32;
        let fy = oy - iy as f32;
        ptaps.push(PreTap {
            ix,
            iy,
            w00: (1.0 - fx) * (1.0 - fy) * wt,
            w10: fx * (1.0 - fy) * wt,
            w01: (1.0 - fx) * fy * wt,
            w11: fx * fy * wt,
        });
        min_ix = min_ix.min(ix);
        max_ix1 = max_ix1.max(ix + 1);
        min_iy = min_iy.min(iy);
        max_iy1 = max_iy1.max(iy + 1);
    }
    if ptaps.is_empty() {
        return;
    }
    let src = buf.to_vec();
    let row_stride = wu * 3;
    let wi = w as i32;
    let hi = h as i32;
    let x_lo = ((-min_ix).max(0) as u32).min(w);
    let x_hi = ((wi - max_ix1).max(0) as u32).min(w).max(x_lo);
    let y_lo = ((-min_iy).max(0) as u32).min(h);
    let y_hi = ((hi - max_iy1).max(0) as u32).min(h).max(y_lo);

    let eval_clamped = |x: i32, y: i32| -> [f32; 3] {
        let mut acc = [0.0f32; 3];
        for t in &ptaps {
            let x0 = (x + t.ix).clamp(0, wi - 1) as usize;
            let x1 = (x + t.ix + 1).clamp(0, wi - 1) as usize;
            let y0 = (y + t.iy).clamp(0, hi - 1) as usize;
            let y1 = (y + t.iy + 1).clamp(0, hi - 1) as usize;
            let i00 = y0 * row_stride + x0 * 3;
            let i10 = y0 * row_stride + x1 * 3;
            let i01 = y1 * row_stride + x0 * 3;
            let i11 = y1 * row_stride + x1 * 3;
            acc[0] += src[i00] * t.w00 + src[i10] * t.w10 + src[i01] * t.w01 + src[i11] * t.w11;
            acc[1] += src[i00 + 1] * t.w00
                + src[i10 + 1] * t.w10
                + src[i01 + 1] * t.w01
                + src[i11 + 1] * t.w11;
            acc[2] += src[i00 + 2] * t.w00
                + src[i10 + 2] * t.w10
                + src[i01 + 2] * t.w01
                + src[i11 + 2] * t.w11;
        }
        acc
    };

    for y in 0..h {
        let row_off = (y as usize) * row_stride;
        if y >= y_lo && y < y_hi {
            for x in 0..x_lo {
                let acc = eval_clamped(x as i32, y as i32);
                let dst_i = row_off + (x as usize) * 3;
                buf[dst_i] = acc[0].clamp(0.0, 255.0);
                buf[dst_i + 1] = acc[1].clamp(0.0, 255.0);
                buf[dst_i + 2] = acc[2].clamp(0.0, 255.0);
            }
            for x in x_lo..x_hi {
                let mut acc = [0.0f32; 3];
                let xi = x as i32;
                let yi = y as i32;
                for t in &ptaps {
                    let i00 = ((yi + t.iy) as usize) * row_stride + ((xi + t.ix) as usize) * 3;
                    let i10 = i00 + 3;
                    let i01 = i00 + row_stride;
                    let i11 = i01 + 3;
                    acc[0] +=
                        src[i00] * t.w00 + src[i10] * t.w10 + src[i01] * t.w01 + src[i11] * t.w11;
                    acc[1] += src[i00 + 1] * t.w00
                        + src[i10 + 1] * t.w10
                        + src[i01 + 1] * t.w01
                        + src[i11 + 1] * t.w11;
                    acc[2] += src[i00 + 2] * t.w00
                        + src[i10 + 2] * t.w10
                        + src[i01 + 2] * t.w01
                        + src[i11 + 2] * t.w11;
                }
                let dst_i = row_off + (x as usize) * 3;
                buf[dst_i] = acc[0].clamp(0.0, 255.0);
                buf[dst_i + 1] = acc[1].clamp(0.0, 255.0);
                buf[dst_i + 2] = acc[2].clamp(0.0, 255.0);
            }
            for x in x_hi..w {
                let acc = eval_clamped(x as i32, y as i32);
                let dst_i = row_off + (x as usize) * 3;
                buf[dst_i] = acc[0].clamp(0.0, 255.0);
                buf[dst_i + 1] = acc[1].clamp(0.0, 255.0);
                buf[dst_i + 2] = acc[2].clamp(0.0, 255.0);
            }
        } else {
            for x in 0..w {
                let acc = eval_clamped(x as i32, y as i32);
                let dst_i = row_off + (x as usize) * 3;
                buf[dst_i] = acc[0].clamp(0.0, 255.0);
                buf[dst_i + 1] = acc[1].clamp(0.0, 255.0);
                buf[dst_i + 2] = acc[2].clamp(0.0, 255.0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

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

    fn test_dir(tag: &str) -> PathBuf {
        let d =
            std::env::temp_dir().join(format!("doc-photo-degrade-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// Synthetic document page: horizontal text-line rules plus a dark block on white.
    fn document_input(dir: &Path, name: &str, w: u32, h: u32) -> PathBuf {
        let mut img = RgbImage::from_pixel(w, h, image::Rgb([255, 255, 255]));
        for y in (h / 4..h * 3 / 4).step_by(10) {
            for x in w / 8..w * 7 / 8 {
                img.put_pixel(x, y, image::Rgb([0, 0, 0]));
            }
        }
        for y in h / 3..h / 3 + 40 {
            for x in w / 3..w / 3 + 60 {
                img.put_pixel(x, y, image::Rgb([0, 0, 0]));
            }
        }
        let p = dir.join(name);
        img.save(&p).unwrap();
        p
    }

    fn cfg_base(seed: u64, strength: f32) -> DegradeConfig {
        DegradeConfig {
            seed,
            strength,
            jpeg_quality: Some(80),
            max_width: 0,
            train_width: 0,
            scale_min: 1.0,
            toggles: StageToggles::default(),
            realism: RealismConfig::default(),
            corner_detach: CornerDetachConfig::disabled(),
            masks: MaskRequest::none(),
            capture_profile: DocumentProfile::PhonePhoto.as_str().to_string(),
        }
    }

    #[test]
    fn degrade_is_deterministic_and_records_bend_mode() {
        let dir = test_dir("det");
        let input = tiny_input(&dir, "in.png");
        let cfg = cfg_base(42, 0.6);
        let a = degrade_file(&input, &cfg).unwrap();
        let b = degrade_file(&input, &cfg).unwrap();
        assert_eq!(
            a.image.as_raw(),
            b.image.as_raw(),
            "same seed must give same pixels"
        );
        assert!(
            ["left", "right", "top", "bottom", "spine", "ripple"]
                .contains(&a.params.curl_side.as_str()),
            "unexpected bend mode {}",
            a.params.curl_side
        );
        assert_eq!(a.params.jpeg_quality, 80);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn params_json_roundtrip_and_legacy_alias() {
        let dir = test_dir("serde");
        let input = tiny_input(&dir, "in.png");
        let res = degrade_file(&input, &cfg_base(42, 0.6)).unwrap();
        let json = serde_json::to_string(&res.params).unwrap();
        assert!(json.contains("\"frame_content_bbox\""));
        let back: DegradeParams = serde_json::from_str(&json).unwrap();
        assert_eq!(back.frame_content_bbox, res.params.frame_content_bbox);
        // Legacy JSON using the `frame_notation_bbox` alias also deserializes cleanly.
        let legacy_json = json.replace("\"frame_content_bbox\"", "\"frame_notation_bbox\"");
        let from_legacy: DegradeParams = serde_json::from_str(&legacy_json).unwrap();
        assert_eq!(
            from_legacy.frame_content_bbox,
            res.params.frame_content_bbox
        );
        assert_eq!((res.params.orig_width, res.params.orig_height), (64, 64));

        // Legacy JSON missing `orig_width`/`orig_height` defaults them to 0.
        let stripped = json
            .replace("\"orig_width\":64,", "")
            .replace("\"orig_height\":64,", "");
        let from_stripped: DegradeParams = serde_json::from_str(&stripped).unwrap();
        assert_eq!(
            (from_stripped.orig_width, from_stripped.orig_height),
            (0, 0)
        );

        // Pre-max_width dimensions are preserved in orig_width/orig_height.
        let mut capped_cfg = cfg_base(42, 0.5);
        capped_cfg.max_width = 32;
        let capped = degrade_file(&input, &capped_cfg).unwrap();
        assert_eq!(
            (capped.params.orig_width, capped.params.orig_height),
            (64, 64)
        );
        assert_eq!(
            (capped.params.src_width, capped.params.src_height),
            (32, 32)
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn lens_never_pulls_inward() {
        let dir = test_dir("lens");
        let input = tiny_input(&dir, "in.png");
        let (w, h) = (64.0f32, 64.0f32);
        let n0 = (w.min(h) / 2.0).max(1.0);
        let rmax = ((w / 2.0).powi(2) + (h / 2.0).powi(2)).sqrt() / n0;
        for seed in 0..40u64 {
            let p = degrade_file(&input, &cfg_base(seed, 0.9)).unwrap().params;
            let mut r = 0.05f32;
            while r <= rmax {
                let f = 1.0 + p.dist_k1 * r * r + p.dist_k2 * r * r * r * r;
                assert!(
                    f <= 1.0 + 1e-6,
                    "seed {seed}: inward pull f={f} at r={r} (k1={}, k2={})",
                    p.dist_k1,
                    p.dist_k2
                );
                r += 0.05;
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn output_scale_within_bounds_and_near_uniform() {
        let dir = test_dir("scale");
        let input = tiny_input(&dir, "in.png");
        let mut cfg = cfg_base(7, 0.6);
        cfg.scale_min = 0.5;
        let res = degrade_file(&input, &cfg).unwrap();
        let p = &res.params;
        assert!((0.48..=1.0).contains(&p.scale_x), "sx={}", p.scale_x);
        assert!((0.48..=1.0).contains(&p.scale_y), "sy={}", p.scale_y);
        let rel = ((p.scale_x - p.scale_y) / ((p.scale_x + p.scale_y) / 2.0)).abs();
        assert!(rel <= 0.051, "x/y variance {rel} exceeds ~5%");
        assert!(
            res.image.width() <= 84 && res.image.width() >= 28,
            "w={}",
            res.image.width()
        );
        assert!(
            res.image.height() <= 84 && res.image.height() >= 28,
            "h={}",
            res.image.height()
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn warp_corners_stay_within_sliver_and_rotation_bounded() {
        let dir = test_dir("fit");
        let input = tiny_input(&dir, "in.png");
        let bleed = 0.004 * 64.0 + 1e-3;
        for seed in [1u64, 7, 42, 1234, 99991] {
            let res = degrade_file(&input, &cfg_base(seed, 0.9)).unwrap();
            let p = &res.params;
            assert!((0.0..=1.0).contains(&p.warp_fit_scale));
            assert!(p.warp_out_px <= bleed);
            assert!(p.rotation_deg.abs() <= 9.0 + 1e-3);
            assert!((0.0..=1.0).contains(&p.dist_fit_scale));
            assert!(res.image.width() <= 84 && res.image.height() <= 84);
            for c in p.corner_offsets {
                assert!(c[0].abs() <= 64.0 * 0.07 + 1e-3 && c[1].abs() <= 64.0 * 0.07 + 1e-3);
            }
            assert!(p.fold_creases.len() <= 2);
            for k in &p.fold_creases {
                assert!((0.0..180.0).contains(&k[0]) && (0.15..=0.85).contains(&k[1]));
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn framing_never_cuts_content() {
        let dir = test_dir("frame");
        let input = tiny_input(&dir, "in.png");
        let mut seen = std::collections::HashSet::new();
        for seed in 0..40u64 {
            let p = degrade_file(&input, &cfg_base(seed, 0.9)).unwrap().params;
            seen.insert(p.frame_mode.clone());
            assert!(p.frame_mode == "inset" || p.frame_mode == "tight");
            if p.frame_mode == "inset" {
                assert_eq!(p.frame_cut_px, [0, 0, 0, 0]);
            } else {
                assert_eq!(p.frame_pad_px, [0, 0, 0, 0]);
            }
            for i in 0..4 {
                assert!(
                    p.frame_cut_px[i] + p.frame_safe_px <= p.frame_quiet_px[i],
                    "seed {seed} edge {i}: cut {} + safe {} > quiet {}",
                    p.frame_cut_px[i],
                    p.frame_safe_px,
                    p.frame_quiet_px[i]
                );
            }
            assert!(p.frame_content_bbox[2] > p.frame_content_bbox[0]);
            assert!(p.frame_content_bbox[3] > p.frame_content_bbox[1]);
            assert!(p.frame_safe_px >= 3);
        }
        assert_eq!(seen.len(), 2, "expected both framing modes, got {seen:?}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn train_width_downscales_and_records_rescale() {
        let dir = test_dir("trainres");
        let input = document_input(&dir, "in.png", 300, 420);
        let mut cfg = cfg_base(42, 0.6);
        cfg.train_width = 200;
        let a = degrade_file(&input, &cfg).unwrap();
        let b = degrade_file(&input, &cfg).unwrap();
        assert_eq!(a.image.as_raw(), b.image.as_raw());
        assert_eq!(
            serde_json::to_string(&a.params).unwrap(),
            serde_json::to_string(&b.params).unwrap()
        );
        assert_eq!(a.params.train_width, 200);
        assert_eq!((a.params.src_width, a.params.src_height), (300, 420));
        let k = 200.0f32 / 300.0;
        assert!((a.params.rescale_k - k).abs() < 1e-6);
        assert_eq!(
            (a.image.width(), a.image.height()),
            (a.params.width, a.params.height)
        );
        assert!(a.image.width() <= 300);
        assert!(a.params.paper_grain_sigma <= 3.0 * k + 1e-4);
        assert!(a.params.noise_sigma <= 14.0 * 0.6 * k + 1e-4);
        assert!(a.params.blur_sigma <= 2.4 * 0.6 * k + 1e-4);
        assert!(a.params.ca_px <= 1.5 * 0.6 * k + 1e-4);
        assert!(a.params.ink.dropout_radius <= 2.2 * k + 1e-4);
        assert!(a.params.ink.dropout_radius >= 1.0 * k - 1e-4);
        assert!(a.params.capture.banding_period <= (7.0 * k).round().max(3.0) as u32);
        let off_p = degrade_file(&input, &cfg_base(42, 0.6)).unwrap().params;
        assert_eq!(off_p.train_width, 0);
        assert!((off_p.rescale_k - 1.0).abs() < 1e-9);
        let narrow = document_input(&dir, "narrow.png", 120, 168);
        let n_p = degrade_file(&narrow, &cfg).unwrap().params;
        assert!((n_p.rescale_k - 1.0).abs() < 1e-9);
        assert_eq!((n_p.src_width, n_p.src_height), (120, 168));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn framing_never_cuts_content_at_train_res() {
        let dir = test_dir("trainframe");
        let input = document_input(&dir, "in.png", 320, 450);
        let mut seen = std::collections::HashSet::new();
        for seed in 0..8u64 {
            let mut cfg = cfg_base(seed, 0.9);
            cfg.train_width = 128;
            let p = degrade_file(&input, &cfg).unwrap().params;
            seen.insert(p.frame_mode.clone());
            assert_eq!(p.train_width, 128);
            assert!((p.rescale_k - 0.4).abs() < 1e-6);
            assert_eq!(p.frame_safe_px, 3);
            for i in 0..4 {
                assert!(p.frame_cut_px[i] <= p.frame_quiet_px[i]);
                if p.frame_cut_px[i] > 0 {
                    assert!(p.frame_cut_px[i] + p.frame_safe_px <= p.frame_quiet_px[i]);
                }
            }
            assert!(
                p.frame_content_bbox[2] > p.frame_content_bbox[0]
                    && p.frame_content_bbox[3] > p.frame_content_bbox[1]
            );
        }
        assert_eq!(seen.len(), 2);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn bend_modes_vary_with_seed() {
        let dir = test_dir("modes");
        let input = tiny_input(&dir, "in.png");
        let mut seen = std::collections::HashSet::new();
        for seed in 0..24u64 {
            let p = degrade_file(&input, &cfg_base(seed, 0.9)).unwrap().params;
            seen.insert(p.curl_side);
        }
        assert!(seen.len() >= 2);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn backend_records_cpu_field() {
        let dir = test_dir("backendfield");
        let input = tiny_input(&dir, "in.png");
        let p = degrade_file(&input, &cfg_base(7, 0.6)).unwrap().params;
        assert_eq!(p.backend, "cpu");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn reduced_preset_is_deterministic_and_records_skips() {
        let dir = test_dir("reduced");
        let input = tiny_input(&dir, "in.png");
        let mut cfg = cfg_base(42, 0.6).with_preset(Preset::Reduced);
        assert_eq!(cfg.toggles.preset(), Preset::Reduced);
        let a = degrade_file(&input, &cfg).unwrap();
        let b = degrade_file(&input, &cfg).unwrap();
        assert_eq!(a.image.as_raw(), b.image.as_raw());
        assert_eq!(
            serde_json::to_string(&a.params).unwrap(),
            serde_json::to_string(&b.params).unwrap()
        );
        assert_eq!(a.params.preset, "reduced");
        assert_eq!(a.params.paper_grain_sigma, 0.0);
        assert_eq!(a.params.noise_sigma, 0.0);
        assert_eq!(a.params.ca_px, 0.0);
        assert_eq!(a.params.ink.fade_amount, 0.0);
        assert_eq!(a.params.ink.ghost_alpha, 0.0);
        assert_eq!(a.params.paper.yellowing, 0.0);
        assert!(!a.params.paper.water_present);
        cfg.toggles = StageToggles::full();
        let full = degrade_file(&input, &cfg).unwrap();
        assert_ne!(a.image.as_raw(), full.image.as_raw());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn partial_skips_label_preset_custom() {
        let t = StageToggles {
            skip_noise: true,
            ..StageToggles::default()
        };
        assert_eq!(t.preset(), Preset::Custom);
        assert_eq!(t.preset_name(), "custom");
        assert_eq!(StageToggles::default().preset(), Preset::Full);

        let t_rot = StageToggles {
            skip_rotation: true,
            ..StageToggles::default()
        };
        assert_eq!(t_rot.preset(), Preset::Custom);
        assert_eq!(t_rot.preset_name(), "custom");

        let t_red_rot = StageToggles {
            skip_rotation: true,
            ..StageToggles::reduced()
        };
        assert_eq!(t_red_rot.preset(), Preset::Custom);
        assert_eq!(StageToggles::reduced().preset(), Preset::Reduced);
    }

    #[test]
    fn fast_banks_is_deterministic_and_labels_itself() {
        let dir = test_dir("fastbanks");
        let input = tiny_input(&dir, "in.png");
        assert!(!StageToggles::default().fast_banks);
        let mut cfg = cfg_base(42, 0.6);
        cfg.toggles.fast_banks = true;
        assert_eq!(cfg.toggles.preset(), Preset::Full);
        let a = degrade_file(&input, &cfg).unwrap();
        let b = degrade_file(&input, &cfg).unwrap();
        assert_eq!(a.image.as_raw(), b.image.as_raw());
        assert_eq!(
            serde_json::to_string(&a.params).unwrap(),
            serde_json::to_string(&b.params).unwrap()
        );
        assert!(a.params.fast_banks);
        assert_eq!(a.params.preset, "full");
        let legacy = degrade_file(&input, &cfg_base(42, 0.6)).unwrap();
        assert!(!legacy.params.fast_banks);
        assert!((a.params.paper_grain_sigma - legacy.params.paper_grain_sigma).abs() < 1e-6);
        assert!((a.params.paper_speckle_prob - legacy.params.paper_speckle_prob).abs() < 1e-6);
        for i in 0..4 {
            assert!(
                a.params.frame_cut_px[i] + a.params.frame_safe_px <= a.params.frame_quiet_px[i]
            );
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[cfg(feature = "gpu")]
    fn expected_test_dims(p: &DegradeParams) -> (u32, u32) {
        let (mut w, mut h) = framed_dims(64, 64, &p.frame_mode, p.frame_pad_px, p.frame_cut_px);
        if p.rotation_deg.abs() > 0.05 {
            let th = p.rotation_deg.to_radians();
            let (sn, cs) = (th.sin().abs(), th.cos().abs());
            w = ((w as f32) * cs + (h as f32) * sn).ceil().max(1.0) as u32;
            h = ((w as f32) * sn + (h as f32) * cs).ceil().max(1.0) as u32;
        }
        if p.scale_x < 1.0 || p.scale_y < 1.0 {
            w = ((w as f32 * p.scale_x) as u32).max(1);
            h = ((h as f32 * p.scale_y) as u32).max(1);
        }
        (w, h)
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn gpu_backend_labels_itself_and_stays_deterministic() {
        let gpu = match Gpu::new() {
            Ok(g) => g,
            Err(_) => return,
        };
        let dir = test_dir("gpubackend");
        let input = tiny_input(&dir, "in.png");
        let cfg = cfg_base(4242, 0.6);
        let cpu = degrade_file_gpu(&input, &cfg, None).unwrap();
        let gpu_res = degrade_file_gpu(&input, &cfg, Some(&gpu)).unwrap();
        assert_eq!(cpu.params.backend, "cpu");
        assert_eq!(gpu_res.params.backend, "gpu");
        for (tag, p) in [("cpu", &cpu.params), ("gpu", &gpu_res.params)] {
            assert!(p.rotation_deg.abs() <= 10.0 + 1e-4, "{tag} rot");
            assert!(p.warp_out_px >= 0.0, "{tag} warp_out_px");
        }
        let gpu_res2 = degrade_file_gpu(&input, &cfg, Some(&gpu)).unwrap();
        assert_eq!(gpu_res.image.as_raw(), gpu_res2.image.as_raw());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn chain_path_stays_within_dims_and_cut_law() {
        let gpu = match Gpu::new() {
            Ok(g) => g,
            Err(_) => return,
        };
        let dir = test_dir("chainpath");
        let input = tiny_input(&dir, "in.png");
        for seed in [0u64, 1, 7, 42, 4242, 99991] {
            let cfg = cfg_base(seed, 0.6);
            let cpu = degrade_file_gpu(&input, &cfg, None).unwrap();
            let gpu_res = degrade_file_gpu(&input, &cfg, Some(&gpu)).unwrap();
            assert_eq!(gpu_res.params.backend, "gpu");
            // Check per-backend dims formula (using pre-rotation w/h properly).
            for (tag, res) in [("cpu", &cpu), ("gpu", &gpu_res)] {
                let p = &res.params;
                let (fw, fh) = framed_dims(64, 64, &p.frame_mode, p.frame_pad_px, p.frame_cut_px);
                let (mut ew, mut eh) = (fw, fh);
                if p.rotation_deg.abs() > 0.05 {
                    let th = p.rotation_deg.to_radians();
                    let (sn, cs) = (th.sin().abs(), th.cos().abs());
                    ew = ((fw as f32) * cs + (fh as f32) * sn).ceil().max(1.0) as u32;
                    eh = ((fw as f32) * sn + (fh as f32) * cs).ceil().max(1.0) as u32;
                }
                if p.scale_x < 1.0 || p.scale_y < 1.0 {
                    ew = ((ew as f32 * p.scale_x) as u32).max(1);
                    eh = ((eh as f32 * p.scale_y) as u32).max(1);
                }
                assert_eq!(
                    (res.image.width(), res.image.height()),
                    (ew, eh),
                    "{tag} seed {seed}"
                );
            }
            for i in 0..4 {
                assert!(
                    gpu_res.params.frame_cut_px[i] + gpu_res.params.frame_safe_px
                        <= gpu_res.params.frame_quiet_px[i]
                );
            }
            let gpu_res2 = degrade_file_gpu(&input, &cfg, Some(&gpu)).unwrap();
            assert_eq!(gpu_res.image.as_raw(), gpu_res2.image.as_raw());
        }
        let _ = expected_test_dims;
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn spiral_binding_end_to_end_margin_safe_deterministic_and_covers_all_styles_edges() {
        let mut page = RgbImage::from_pixel(240, 320, image::Rgb([250, 248, 242]));
        // Centered notation block leaving generous quiet margins (48 px L/R, 48 px T/B).
        for y in (48..272).step_by(8) {
            for x in 48..192 {
                page.put_pixel(x, y, image::Rgb([18, 18, 18]));
            }
        }

        // Legacy default keeps spiral_binding off (zero determinism impact).
        let legacy = degrade_image(page.clone(), &cfg_base(42, 0.5)).unwrap();
        assert!(!legacy.params.spiral_binding.enabled);

        // Enabled via DegraderBuilder::spiral_prob(1.0) on SheetMusic profile.
        let deg = Degrader::builder()
            .profile(DocumentProfile::SheetMusic)
            .backend(BackendPreference::Cpu)
            .scale_min(1.0)
            .spiral_prob(1.0)
            .build()
            .unwrap();

        let mut seen_edges = [false; 3];
        let mut seen_styles = [false; 3];
        for seed in 0..40u64 {
            let r1 = deg.degrade_image(&page, seed).unwrap();
            let sb = &r1.params.spiral_binding;
            assert!(sb.enabled, "seed {seed}: expected spiral binding enabled");
            assert!(sb.edge < 3 && sb.style < 3);
            seen_edges[sb.edge as usize] = true;
            seen_styles[sb.style as usize] = true;

            // Strict margin-safe bound against frame_quiet_px[side] - frame_cut_px[side] - frame_safe_px.
            let (side, scale) = match sb.edge {
                0 => (0usize, r1.params.scale_x),
                1 => (2usize, r1.params.scale_x),
                _ => (1usize, r1.params.scale_y),
            };
            let max_safe = ((r1.params.frame_quiet_px[side]
                .saturating_sub(r1.params.frame_cut_px[side])
                .saturating_sub(r1.params.frame_safe_px)) as f32
                * scale)
                .floor();
            assert!(
                sb.margin_inset_px <= max_safe + 1e-3,
                "seed {seed}: margin_inset_px {} > safe budget {max_safe}",
                sb.margin_inset_px
            );

            if seed < 4 {
                let r2 = deg.degrade_image(&page, seed).unwrap();
                assert_eq!(r1.image.as_raw(), r2.image.as_raw());
                assert_eq!(r1.params.spiral_binding, r2.params.spiral_binding);
            }
        }
        assert!(
            seen_edges.iter().all(|&b| b),
            "expected all 3 edges (left/right/top) sampled, got {seen_edges:?}"
        );
        assert!(
            seen_styles.iter().all(|&b| b),
            "expected all 3 styles (wire_spiral/twin_loop/plastic_comb) sampled, got {seen_styles:?}"
        );
    }

    #[test]
    fn desk_surfaces_include_light_neutral_dark_and_asym_framing_is_safe() {
        let mut page = RgbImage::from_pixel(160, 220, image::Rgb([250, 248, 242]));
        for y in (32..188).step_by(8) {
            for x in 28..132 {
                page.put_pixel(x, y, image::Rgb([18, 18, 18]));
            }
        }
        let mut seen = std::collections::HashSet::new();
        for seed in 0..48u64 {
            let cfg = DegradeConfig::default().with_seed(seed).with_strength(0.75);
            let res = degrade_image(page.clone(), &cfg).unwrap();
            assert!(
                realism::DESK_SURFACES.contains(&res.params.desk_surface.as_str()),
                "unexpected desk surface: {}",
                res.params.desk_surface
            );
            seen.insert(res.params.desk_surface.clone());
            for i in 0..4 {
                assert!(
                    res.params.frame_cut_px[i] + res.params.frame_safe_px
                        <= res.params.frame_quiet_px[i],
                    "seed {seed} edge {i}: cut exceeded quiet margin"
                );
            }
            if seed < 4 {
                let res2 = degrade_image(page.clone(), &cfg).unwrap();
                assert_eq!(res.image.as_raw(), res2.image.as_raw());
            }
        }
        assert!(
            seen.contains("white_table") || seen.contains("off_white_linen"),
            "expected light tabletop surface in 48 seeds, got {seen:?}"
        );
        assert!(
            seen.contains("light_gray_stand")
                || seen.contains("soft_gradient")
                || seen.contains("carpet_fabric"),
            "expected neutral/stand/gradient surface in 48 seeds, got {seen:?}"
        );
        assert!(
            seen.len() >= 8,
            "expected high surface diversity (>=8 of 12), got {seen:?}"
        );
    }

    #[test]
    fn oblique_tilt_shift_micro_shake_tone_and_ambient_variation_work() {
        let mut page = RgbImage::from_pixel(128, 160, image::Rgb([250, 248, 242]));
        for y in (24..136).step_by(8) {
            for x in 20..108 {
                page.put_pixel(x, y, image::Rgb([22, 22, 22]));
            }
        }
        let mut saw_oblique = false;
        let mut saw_shake = false;
        let mut saw_pos_gamma = false;
        let mut saw_neg_gamma = false;
        let mut saw_wb_tint = false;
        let mut saw_ambient = false;
        for seed in 0..32u64 {
            let cfg = DegradeConfig::default().with_seed(seed).with_strength(0.75);
            let res = degrade_image(page.clone(), &cfg).unwrap();
            let p = &res.params;
            assert!((0.0..180.0).contains(&p.focus_angle_deg));
            if p.focus_mode == "tilt" && p.focus_angle_deg > 15.0 && p.focus_angle_deg < 165.0 {
                saw_oblique = true;
            }
            if p.micro_shake_len_px > 0.4 {
                saw_shake = true;
                assert!((0.0..180.0).contains(&p.micro_shake_angle_deg));
                assert!(p.micro_shake_curvature > 0.0);
            }
            if p.tone_gamma_ev > 0.02 {
                saw_pos_gamma = true;
            }
            if p.tone_gamma_ev < -0.02 {
                saw_neg_gamma = true;
            }
            if (p.tone_wb_shift[0] - p.tone_wb_shift[2]).abs() > 0.02 {
                saw_wb_tint = true;
            }
            if p.ambient_variation_strength > 0.02 {
                saw_ambient = true;
            }
            if seed < 3 {
                let res2 = degrade_image(page.clone(), &cfg).unwrap();
                assert_eq!(res.image.as_raw(), res2.image.as_raw());
            }
        }
        assert!(saw_oblique, "expected oblique tilt-shift angle in 32 seeds");
        assert!(
            saw_shake,
            "expected handheld directional micro-shake in 32 seeds"
        );
        assert!(
            saw_pos_gamma && saw_neg_gamma,
            "expected bidirectional gamma_ev variation"
        );
        assert!(saw_wb_tint, "expected white-balance temperature/tint shift");
        assert!(saw_ambient, "expected uneven 2D ambient variation");
    }

    #[test]
    fn copier_border_never_draws_over_desk_surface_pixels() {
        let mut page = RgbImage::from_pixel(160, 200, image::Rgb([248, 246, 240]));
        for y in (32..168).step_by(8) {
            for x in 28..132 {
                page.put_pixel(x, y, image::Rgb([20, 20, 20]));
            }
        }
        // Force copier_border_prob=1.0 on CameraOnly (which enables detached corners & desk surface)
        // and compare outer desk pixels against an identical config with copier_border_prob=0.0.
        let mut tested_exact = 0usize;
        let mut tested_light = 0usize;
        for seed in 100..132u64 {
            let deg_on = Degrader::builder()
                .backend(BackendPreference::Cpu)
                .profile(DocumentProfile::CameraOnly)
                .strength(0.75)
                .scale_min(1.0)
                .jpeg_quality(Some(100))
                .band_folder(BandFolderConfig {
                    enabled: true,
                    copier_border_prob: 1.0,
                    ..BandFolderConfig::disabled()
                })
                .build()
                .unwrap();
            let deg_off = Degrader::builder()
                .backend(BackendPreference::Cpu)
                .profile(DocumentProfile::CameraOnly)
                .strength(0.75)
                .scale_min(1.0)
                .jpeg_quality(Some(100))
                .band_folder(BandFolderConfig {
                    enabled: true,
                    copier_border_prob: 0.0,
                    ..BandFolderConfig::disabled()
                })
                .build()
                .unwrap();
            let res_on = deg_on.degrade_image(&page, seed).unwrap();
            let res_off = deg_off.degrade_image(&page, seed).unwrap();
            if res_on.params.band_folder.copier_border_edges == 0 {
                continue;
            }
            assert_eq!(res_on.params.desk_surface, res_off.params.desk_surface);
            let rctx = reproject::ReprojectContext::new(&res_on.params);
            let (q_out, r_out) = rctx.visible_page_quads_out();
            let sdf_q = geometry::QuadSdf2D::from_cw_quad(q_out);
            let sdf_r = geometry::QuadSdf2D::from_cw_quad(r_out);
            let rng_matched =
                (res_on.params.shadow_angle_deg - res_off.params.shadow_angle_deg).abs() < 1e-4
                    && (res_on.params.tone_gamma_ev - res_off.params.tone_gamma_ev).abs() < 1e-4
                    && res_on.params.edge_occluder_kind == res_off.params.edge_occluder_kind
                    && res_on.params.edge_occluder_edge == res_off.params.edge_occluder_edge;
            let is_light_desk = matches!(
                res_on.params.desk_surface.as_str(),
                "white_table" | "off_white_linen"
            );
            if rng_matched {
                tested_exact += 1;
            }
            if is_light_desk {
                tested_light += 1;
            }
            for y in 0..res_on.image.height() {
                for x in 0..res_on.image.width() {
                    let fx = x as f64;
                    let fy = y as f64;
                    // Strictly outside both page quads -> pure desk surface.
                    if sdf_q.outside_dist_and_normal(fx, fy).0 > 4.0
                        && sdf_r.outside_dist_and_normal(fx, fy).0 > 4.0
                    {
                        if rng_matched {
                            assert_eq!(
                                res_on.image.get_pixel(x, y),
                                res_off.image.get_pixel(x, y),
                                "seed {seed}: copier_border modified desk pixel at ({x},{y})"
                            );
                        }
                        if is_light_desk && res_on.params.edge_occluder_kind == "none" {
                            let p = res_on.image.get_pixel(x, y);
                            let luma =
                                0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
                            assert!(
                                luma >= 60.0,
                                "seed {seed}: dark copier_border pixel (luma={luma:.1}) leaked onto light desk at ({x},{y})"
                            );
                        }
                    }
                }
            }
        }
        assert!(
            tested_exact > 0 && tested_light > 0,
            "expected tested_exact={tested_exact} > 0 and tested_light={tested_light} > 0"
        );
    }

    #[test]
    fn gaussian_blur_rgb_f32_apply_matches_separable_gaussian_and_preserves_f32_precision() {
        let (w, h) = (32u32, 24u32);
        let mut buf = vec![200.25f32; (w * h * 3) as usize];
        // Impulse at center + fractional non-integer baseline to confirm no u8 quantization.
        let cx = 16usize;
        let cy = 12usize;
        let ci = (cy * w as usize + cx) * 3;
        buf[ci] = 100.75;
        buf[ci + 1] = 150.5;
        buf[ci + 2] = 240.25;

        let mut flat = vec![127.35f32; (w * h * 3) as usize];
        gaussian_blur_rgb_f32_apply(&mut flat, w, h, 1.4, |_y, dst_row, blur_row| {
            dst_row.copy_from_slice(blur_row);
        });
        for &v in &flat {
            assert!(
                (v - 127.35).abs() < 1e-4,
                "expected exact f32 constant preservation without u8 quantization, got {v}"
            );
        }

        let orig = buf.clone();
        gaussian_blur_rgb_f32_apply(&mut buf, w, h, 1.5, |_y, dst_row, blur_row| {
            dst_row.copy_from_slice(blur_row);
        });
        // Symmetric kernel preserves channel sum (up to tiny boundary clamp) and reduces center peak.
        assert!(buf[ci] > 100.75 && buf[ci] < 200.25);
        assert!(buf[ci + 2] < 240.25 && buf[ci + 2] > 200.25);
        let sum_orig: f64 = orig.iter().map(|&v| v as f64).sum();
        let sum_blur: f64 = buf.iter().map(|&v| v as f64).sum();
        assert!(
            (sum_orig - sum_blur).abs() < 1e-1,
            "sum_orig={sum_orig}, sum_blur={sum_blur}"
        );
    }

    #[test]
    fn chromatic_aberration_ring_buffer_matches_full_clone_exact() {
        let (w, h) = (96u32, 72u32);
        let mut base = vec![0.0f32; (w * h * 3) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 3) as usize;
                base[i] = ((x * 7 + y * 3) % 256) as f32;
                base[i + 1] = ((x * 5 + y * 11) % 256) as f32;
                base[i + 2] = ((x * 13 + y * 17) % 256) as f32;
            }
        }

        for &(cubic_w, center, ca_px) in &[
            (0.75f32, [0.46f32, 0.55f32], 3.2f32),
            (0.0f32, [0.5f32, 0.5f32], 2.8f32),
        ] {
            let mut ring_out = base.clone();
            apply_chromatic_aberration_cpu(&mut ring_out, w, h, ca_px, center, cubic_w);

            let mut ref_out = base.clone();
            let wf = w as f32;
            let hf = h as f32;
            if cubic_w > 0.0 {
                let ocx = wf * center[0];
                let ocy = hf * center[1];
                let max_r = (0.5 * wf.hypot(hf)).max(1.0);
                for y in 0..h {
                    let ny = (y as f32 - ocy) / max_r;
                    for x in 0..w {
                        let nx = (x as f32 - ocx) / max_r;
                        let r2 = (nx * nx + ny * ny).min(1.5);
                        let gain = ((1.0 - cubic_w) + cubic_w * r2) * ca_px;
                        let sx = nx * gain;
                        let sy = ny * gain;
                        let r = sample_bilinear(
                            &base,
                            w,
                            h,
                            x as f32 - 0.90 * sx,
                            y as f32 - 0.90 * sy,
                        );
                        let b = sample_bilinear(
                            &base,
                            w,
                            h,
                            x as f32 + 1.15 * sx,
                            y as f32 + 1.15 * sy,
                        );
                        let i = ((y as usize) * (w as usize) + (x as usize)) * 3;
                        ref_out[i] = r[0].clamp(0.0, 255.0);
                        ref_out[i + 2] = b[2].clamp(0.0, 255.0);
                    }
                }
            } else {
                for y in 0..h {
                    for x in 0..w {
                        let dx = (x as f32 - wf / 2.0) / wf.max(1.0);
                        let dy = (y as f32 - hf / 2.0) / hf.max(1.0);
                        let r = sample_bilinear(
                            &base,
                            w,
                            h,
                            x as f32 - dx * ca_px,
                            y as f32 - dy * ca_px,
                        );
                        let b = sample_bilinear(
                            &base,
                            w,
                            h,
                            x as f32 + dx * ca_px,
                            y as f32 + dy * ca_px,
                        );
                        let i = ((y as usize) * (w as usize) + (x as usize)) * 3;
                        ref_out[i] = r[0].clamp(0.0, 255.0);
                        ref_out[i + 2] = b[2].clamp(0.0, 255.0);
                    }
                }
            }
            for (idx, (&a, &b)) in ring_out.iter().zip(ref_out.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-4,
                    "CA ring mismatch at {idx} (cubic={cubic_w}): ring={a} vs ref={b}"
                );
            }
        }
    }

    #[test]
    fn tight_crop_clears_cropped_copier_border_edge_bits() {
        // 1=left(cut[0]), 2=right(cut[2]), 4=top(cut[1]), 8=bottom(cut[3])
        assert_eq!(
            mask_cropped_copier_border_edges(
                1 | 2 | 4 | 8,
                [10, 10, 10, 10],
                "tight",
                [10, 4, 12, 9]
            ),
            4 | 8
        );
        assert_eq!(
            mask_cropped_copier_border_edges(1 | 4, [8, 8, 0, 0], "inset", [20, 20, 20, 20]),
            1 | 4
        );
        assert_eq!(
            mask_cropped_copier_border_edges(2 | 8, [0, 0, 8, 8], "tight", [0, 0, 8, 8]),
            0
        );
        // Asymmetric per-edge widths: left (4px) cropped by 6px cut even though bottom is 12px.
        assert_eq!(
            mask_cropped_copier_border_edges(1 | 8, [4, 0, 0, 12], "tight", [6, 0, 0, 3]),
            8
        );
        // Under tight mode, remaining border width subtracts frame_cut_px[e] before scaling.
        assert_eq!(
            effective_copier_border_width_px(8, [4, 0, 0, 12], "tight", [6, 0, 0, 3], 1.0, 0.5),
            5
        );
        assert_eq!(
            effective_copier_border_width_px(8, [4, 0, 0, 12], "inset", [6, 0, 0, 3], 1.0, 0.5),
            6
        );
        assert_eq!(
            effective_copier_border_width_px(0, [4, 0, 0, 12], "tight", [6, 0, 0, 12], 1.0, 1.0),
            0
        );

        let mut page = RgbImage::from_pixel(220, 280, image::Rgb([248, 246, 240]));
        for y in (50..230).step_by(12) {
            for x in 40..180 {
                page.put_pixel(x, y, image::Rgb([20, 20, 20]));
            }
        }
        let mut saw_tight = false;
        for seed in 0..48u64 {
            let mut cfg = cfg_base(seed, 0.85);
            cfg.realism.band_folder = BandFolderConfig {
                enabled: true,
                copier_border_prob: 1.0,
                ..BandFolderConfig::disabled()
            };
            cfg.realism.enable_scanner_bar = false;
            let res = degrade_image(page.clone(), &cfg).unwrap();
            if res.params.frame_mode == "tight" {
                saw_tight = true;
                let cb_w = res.params.band_folder.copier_border_width_px;
                let edges = res.params.band_folder.copier_border_edges;
                if edges == 0 {
                    assert_eq!(cb_w, 0);
                } else {
                    assert!((1..=20).contains(&cb_w));
                }
            }
        }
        assert!(saw_tight, "expected at least one tight-framed sample");
    }

    #[test]
    fn defocus_tail_preserves_faint_ink_strokes() {
        let (w, h) = (180u32, 180u32);
        let mut page = RgbImage::from_pixel(w, h, image::Rgb([245, 243, 238]));
        // High-contrast interior anchor so interior_ink_contrast >= 70.0
        for y in 40..56 {
            for x in 40..140 {
                page.put_pixel(x, y, image::Rgb([12, 12, 12]));
            }
        }
        // Faint 1-px secondary ink line inside interior
        for x in 40..140 {
            page.put_pixel(x, 100, image::Rgb([165, 162, 158]));
        }
        let mut cfg = cfg_base(77, 0.9);
        cfg.realism.defocus_tail_prob = 1.0;
        cfg.realism.skip_ink_degrade = true;
        cfg.realism.enable_scanner_bar = false;
        let res = degrade_image(page, &cfg).unwrap();
        // Verify faint line row stays visibly darker than surrounding paper
        let mut min_faint = 255.0f32;
        for x in 50..130 {
            let p = res.image.get_pixel(x, 100);
            let luma = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
            min_faint = min_faint.min(luma);
        }
        assert!(
            min_faint < 230.0,
            "expected faint ink line to remain legible under defocus_tail, min_faint={min_faint}"
        );
    }

    #[test]
    fn defocus_tail_skips_micro_shake_for_cpu_gpu_parity() {
        let (w, h) = (180u32, 180u32);
        let mut page = RgbImage::from_pixel(w, h, image::Rgb([245, 245, 245]));
        // High-contrast interior rectangle so interior_ink_contrast >= 70.0
        for y in 60..120 {
            for x in 60..120 {
                page.put_pixel(x, y, image::Rgb([15, 15, 15]));
            }
        }
        // Find a seed where micro_shake_len_px > 0.4 while defocus_tail_prob = 1.0
        let mut saw_shake_seed_under_tail = false;
        for seed in 0..32u64 {
            let mut cfg = cfg_base(seed, 0.85);
            cfg.realism.defocus_tail_prob = 1.0;
            cfg.realism.skip_ink_degrade = true;
            cfg.realism.enable_scanner_bar = false;
            let res = degrade_image(page.clone(), &cfg).unwrap();
            if res.params.micro_shake_len_px > 0.4 {
                saw_shake_seed_under_tail = true;
                assert_eq!(res.params.focus_mode, "uniform");
                assert_eq!(res.params.tilt_sigma, 0.0);
                break;
            }
        }
        assert!(
            saw_shake_seed_under_tail,
            "expected at least one seed with micro_shake_len_px > 0.4 under defocus_tail"
        );
    }

    #[test]
    fn dark_viewer_theme_sets_polarity_and_suppresses_double_inversion() {
        let (w, h) = (160u32, 200u32);
        let mut page = RgbImage::from_pixel(w, h, image::Rgb([244, 242, 238]));
        for y in (40..160).step_by(12) {
            for x in 32..128 {
                page.put_pixel(x, y, image::Rgb([20, 20, 20]));
            }
        }
        let mut saw_dark = false;
        for seed in 0..64u64 {
            let mut cfg = cfg_base(seed, 0.3);
            cfg.realism.viewer_ui_chrome_prob = 1.0;
            cfg.realism.viewer_ui_enhanced_v10 = true;
            let res = degrade_image(page.clone(), &cfg).unwrap();
            if res.params.viewer_ui_theme == "dark" {
                saw_dark = true;
                assert_eq!(res.params.polarity, -1);
                break;
            }
        }
        assert!(
            saw_dark,
            "expected at least one seed with dark viewer theme"
        );

        // When polarity != 1, "dark" theme must be suppressed.
        let mut buf = vec![30.0f32; (w * h * 3) as usize];
        let mut params = DegradeParams {
            width: w,
            height: h,
            src_width: w,
            src_height: h,
            orig_width: w,
            orig_height: h,
            frame_mode: "inset".to_string(),
            frame_content_bbox: [24, 24, w - 25, h - 25],
            polarity: -1,
            ..Default::default()
        };
        params.scale_x = 1.0;
        params.scale_y = 1.0;
        for seed in 0..64u64 {
            let out = variance_v3::apply_viewer_ui_chrome_v10(&mut buf, &params, seed, 1.0, true);
            assert_ne!(out.theme, "dark");
        }
    }

    #[test]
    fn copier_border_scales_width_with_downscale_and_runs_on_scanner_fallback() {
        let mut page = RgbImage::from_pixel(240, 300, image::Rgb([248, 246, 240]));
        for y in (50..250).step_by(12) {
            for x in 45..195 {
                page.put_pixel(x, y, image::Rgb([20, 20, 20]));
            }
        }
        let mut saw_scaled = false;
        for seed in 0..48u64 {
            let mut cfg = cfg_base(seed, 0.7);
            cfg.scale_min = 0.5;
            cfg.realism.enable_scanner_bar = false;
            cfg.realism.band_folder = BandFolderConfig {
                enabled: true,
                copier_border_prob: 1.0,
                ..BandFolderConfig::disabled()
            };
            let res = degrade_image(page.clone(), &cfg).unwrap();
            if res.params.band_folder.copier_border_edges != 0 && res.params.scale_x < 0.75 {
                saw_scaled = true;
                assert!(res.params.band_folder.copier_border_width_px >= 1);
                break;
            }
        }
        assert!(saw_scaled, "expected scaled copier_border sample");
    }

    #[test]
    fn stage_6d_threshold_and_jbig2_skipped_when_polarity_inverted() {
        let (w, h) = (160u32, 200u32);
        let mut page = RgbImage::from_pixel(w, h, image::Rgb([244, 242, 238]));
        for y in (40..160).step_by(12) {
            for x in 32..128 {
                page.put_pixel(x, y, image::Rgb([20, 20, 20]));
            }
        }
        let mut saw_inverted = false;
        for seed in 0..200u64 {
            let mut cfg = cfg_base(seed, 0.5);
            cfg.realism.phi_ink.enabled = true;
            cfg.realism.phi_ink.invert_polarity_prob = 0.035;
            cfg.realism.mobile_scanner_prob = 1.0;
            cfg.realism.archival_pdf_jbig2_prob = 1.0;
            let res = degrade_image(page.clone(), &cfg).unwrap();
            if res.params.polarity == -1 && res.params.viewer_ui_theme != "dark" {
                saw_inverted = true;
                assert_eq!(res.params.mobile_scanner_mode, "none");
                assert_eq!(res.params.mobile_scanner_strength, 0.0);
                assert_eq!(res.params.archival_pdf_mode, "none");
                assert_eq!(res.params.archival_pdf_dropout, 0.0);
                break;
            }
        }
        assert!(
            saw_inverted,
            "expected at least one seed with inverted polarity from phi_ink"
        );
    }

    #[test]
    fn blank_page_tight_framing_does_not_panic_and_produces_nonempty_output() {
        let blank = RgbImage::from_pixel(120, 160, image::Rgb([255, 255, 255]));
        for seed in 0..40u64 {
            let mut cfg = cfg_base(seed, 0.85);
            cfg.corner_detach.enabled = seed % 2 == 0;
            let res = degrade_image(blank.clone(), &cfg).expect("blank page degrade must succeed");
            assert!(res.image.width() >= 1 && res.image.height() >= 1);
            assert_eq!(res.image.width(), res.params.width);
            assert_eq!(res.image.height(), res.params.height);
        }
    }

    #[test]
    fn scale_min_one_forces_exact_unit_scale() {
        let mut page = RgbImage::from_pixel(128, 160, image::Rgb([250, 248, 242]));
        for y in 40..120 {
            for x in 32..96 {
                page.put_pixel(x, y, image::Rgb([20, 20, 20]));
            }
        }
        for seed in 0..24u64 {
            let mut cfg = cfg_base(seed, 0.7);
            cfg.scale_min = 1.0;
            let res = degrade_image(page.clone(), &cfg).unwrap();
            assert_eq!(res.params.scale_x, 1.0, "seed={seed}: scale_x must be 1.0");
            assert_eq!(res.params.scale_y, 1.0, "seed={seed}: scale_y must be 1.0");
        }
    }

    #[test]
    fn self_mirror_and_cross_page_verso_are_mutually_exclusive() {
        let mut page = RgbImage::from_pixel(96, 96, image::Rgb([244, 242, 238]));
        for y in 20..76 {
            for x in 12..36 {
                page.put_pixel(x, y, image::Rgb([15, 15, 15]));
            }
        }
        let mut cfg_cp = cfg_base(7, 0.7);
        cfg_cp.realism.phi_ink = PhiInkConfig {
            enabled: true,
            clean_anchor_prob: 0.0,
            cross_page_verso_prob: 1.0,
            ..PhiInkConfig::disabled()
        };
        let res_cp = degrade_image(page.clone(), &cfg_cp).unwrap();
        assert_eq!(res_cp.params.verso_mode, "cross_page_synthetic");
        assert_eq!(res_cp.params.ink.ghost_alpha, 0.0);

        let mut cfg_sm = cfg_base(7, 0.7);
        cfg_sm.realism.phi_ink = PhiInkConfig {
            enabled: true,
            clean_anchor_prob: 0.0,
            cross_page_verso_prob: 0.0,
            ..PhiInkConfig::disabled()
        };
        let res_sm = degrade_image(page, &cfg_sm).unwrap();
        assert_eq!(res_sm.params.verso_mode, "self_mirror");
        assert!(res_sm.params.ink.ghost_alpha > 0.0);
    }

    #[test]
    fn empty_image_fails_before_resize_and_validate_checks_corner_detach_ranges() {
        let empty = RgbImage::new(0, 10);
        let cfg = DegradeConfig {
            max_width: 100,
            ..Default::default()
        };
        let err = degrade_image(empty, &cfg).expect_err("0x10 image must fail");
        assert!(err.contains("empty image"), "unexpected err: {err}");

        let mut bad_inset = DegradeConfig::default();
        bad_inset.corner_detach.inset_frac_range = [0.1, 0.05];
        assert!(bad_inset.validate().is_err());

        let mut bad_offset = DegradeConfig::default();
        bad_offset.corner_detach.offset_frac_range = [-0.1, 0.2];
        assert!(bad_offset.validate().is_err());

        let mut nan_range = DegradeConfig::default();
        nan_range.corner_detach.inset_frac_range = [f32::NAN, 0.1];
        assert!(nan_range.validate().is_err());

        // Finding 5 / 7(c): validate() rejects out-of-range band_folder v7 probabilities.
        for bad in [-0.01f32, 1.01, f32::NAN, f32::INFINITY] {
            let mut c1 = DegradeConfig::default();
            c1.realism.band_folder.lyre_clip_prob = bad;
            assert!(
                c1.validate().is_err(),
                "lyre_clip_prob={bad} must be rejected"
            );
            let mut c2 = DegradeConfig::default();
            c2.realism.band_folder.stand_room_backdrop_prob = bad;
            assert!(
                c2.validate().is_err(),
                "stand_room_backdrop_prob={bad} must be rejected"
            );
            let mut c3 = DegradeConfig::default();
            c3.realism.band_folder.book_block_edge_prob = bad;
            assert!(
                c3.validate().is_err(),
                "book_block_edge_prob={bad} must be rejected"
            );
            let mut c4 = DegradeConfig::default();
            c4.realism.band_folder.archival_colorbar_ruler_prob = bad;
            assert!(
                c4.validate().is_err(),
                "archival_colorbar_ruler_prob={bad} must be rejected"
            );
            let mut c5 = DegradeConfig::default();
            c5.realism.band_folder.header_graze_prob = bad;
            assert!(
                c5.validate().is_err(),
                "header_graze_prob={bad} must be rejected"
            );
        }
        let mut valid_bf = DegradeConfig::default();
        valid_bf.realism.band_folder.lyre_clip_prob = 0.35;
        valid_bf.realism.band_folder.stand_room_backdrop_prob = 1.0;
        valid_bf.realism.band_folder.book_block_edge_prob = 0.0;
        valid_bf.realism.band_folder.archival_colorbar_ruler_prob = 1.0;
        valid_bf.realism.band_folder.header_graze_prob = 0.5;
        assert!(valid_bf.validate().is_ok());
    }

    #[test]
    fn inverted_polarity_keeps_dark_background_clean_across_bend_creases_and_defocus_tail() {
        let (w, h) = (180u32, 220u32);
        let mut page = RgbImage::from_pixel(w, h, image::Rgb([246, 244, 240]));
        // Solid 8-px ink block + staff lines so interior_ink_contrast >= 70.0 and defocus_tail fires
        // while the center of the block stays clearly above blurred background.
        for y in 48..56 {
            for x in 45..135 {
                page.put_pixel(x, y, image::Rgb([15, 15, 15]));
            }
        }
        for y in (70..160).step_by(14) {
            for x in 45..135 {
                for dy in 0..2 {
                    page.put_pixel(x, y + dy, image::Rgb([15, 15, 15]));
                }
            }
        }
        let mut tested = 0usize;
        for seed in 0..256u64 {
            let mut cfg = cfg_base(seed, 0.85);
            cfg.scale_min = 1.0;
            cfg.jpeg_quality = Some(100);
            cfg.realism.enable_desk_surface = false;
            cfg.realism.enable_dihedral_creases = true;
            cfg.realism.defocus_tail_prob = 1.0;
            cfg.realism.phi_ink = PhiInkConfig {
                enabled: true,
                invert_polarity_prob: 0.035,
                clean_anchor_prob: 0.0,
                ..PhiInkConfig::disabled()
            };
            let res = degrade_image(page.clone(), &cfg).unwrap();
            if res.params.polarity == -1 && res.params.viewer_ui_theme != "dark" {
                tested += 1;
                // Sample a quiet interior margin band -> median background must stay dark
                // (never smeared bright by bend PAPER_BG fill, fold_creases fiber, or defocus_tail).
                let rctx = reproject::ReprojectContext::new(&res.params);
                let mut bg_lumas = Vec::new();
                for sy in [24.0f64, 30.0, 36.0] {
                    for sx in [50.0f64, 70.0, 90.0, 110.0, 130.0] {
                        let (px, py) = rctx.forward(sx, sy);
                        let ix = (px.round() as u32).min(res.image.width() - 1);
                        let iy = (py.round() as u32).min(res.image.height() - 1);
                        let p = res.image.get_pixel(ix, iy);
                        bg_lumas
                            .push(0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32);
                    }
                }
                bg_lumas.sort_by(|a, b| a.total_cmp(b));
                let median_bg = bg_lumas[bg_lumas.len() / 2];
                assert!(
                    median_bg < 130.0,
                    "seed {seed}: inverted background median got bright luma={median_bg:.1} (samples={bg_lumas:?})"
                );
                // Center of 8-px ink block (x=90, y=52) must be bright after inversion and well above bg.
                let (sx, sy) = rctx.forward(90.0, 52.0);
                let jx = (sx.round() as u32).min(res.image.width() - 1);
                let jy = (sy.round() as u32).min(res.image.height() - 1);
                let mut max_ink = 0.0f32;
                for dy in -1..=1i32 {
                    let yy = (jy as i32 + dy).clamp(0, res.image.height() as i32 - 1) as u32;
                    let q = res.image.get_pixel(jx, yy);
                    let ql = 0.299 * q[0] as f32 + 0.587 * q[1] as f32 + 0.114 * q[2] as f32;
                    max_ink = max_ink.max(ql);
                }
                assert!(
                    max_ink > 135.0 && max_ink > median_bg + 45.0,
                    "seed {seed}: inverted ink block near ({jx},{jy}) too dark or low contrast: max_ink={max_ink:.1}, median_bg={median_bg:.1}"
                );
                // Out-of-page desk corner (inset/rotated) must stay dark DESK_BG, not inverted bright.
                if res.params.frame_mode == "inset" {
                    let corner = res.image.get_pixel(0, 0);
                    let cl = 0.299 * corner[0] as f32
                        + 0.587 * corner[1] as f32
                        + 0.114 * corner[2] as f32;
                    assert!(
                        cl < 80.0,
                        "seed {seed}: out-of-page desk corner (0,0) was inverted bright: {cl:.1}"
                    );
                }
                if tested >= 3 {
                    break;
                }
            }
        }
        assert!(tested >= 1, "expected at least one inverted-polarity seed");
    }

    #[test]
    fn tape_mended_tears_and_corner_lift_curl_end_to_end_margin_safe() {
        let (w, h) = (240u32, 300u32);
        let mut page = RgbImage::from_pixel(w, h, image::Rgb([248, 246, 242]));
        // Content centered with 48-px quiet margins on all sides.
        for y in (60..240).step_by(14) {
            for x in 48..192 {
                page.put_pixel(x, y, image::Rgb([18, 18, 20]));
            }
        }
        let mut tear_pages = 0usize;
        let mut mended_tear_hits = 0usize;
        let mut curl_or_fold_hits = 0usize;
        for seed in 0..80u64 {
            let mut cfg = cfg_base(seed, 0.85);
            cfg.scale_min = 1.0;
            cfg.masks.artifacts = true;
            let res = degrade_image(page.clone(), &cfg).unwrap();
            assert_eq!(res.image.width(), res.params.width);
            assert_eq!(res.image.height(), res.params.height);
            let art = res.masks.as_ref().and_then(|m| m.artifacts.as_ref()).unwrap();
            let has_tear_bit = art.iter().any(|&b| (b & artifact_bits::TEAR) != 0);
            let has_tape_bit = art.iter().any(|&b| (b & artifact_bits::TAPE) != 0);
            if res.params.tear_count > 0 {
                tear_pages += 1;
                assert!(has_tear_bit, "seed {seed}: tear_count > 0 must mark TEAR mask bit");
                // Check if TAPE overlaps/bridges TEAR neighborhood.
                let overlap = art.iter().any(|&b| {
                    (b & artifact_bits::TEAR) != 0 && (b & artifact_bits::TAPE) != 0
                });
                if overlap {
                    mended_tear_hits += 1;
                }
            }
            assert!(has_tape_bit, "seed {seed}: capture tape bit expected");
            if res.params.fold_corner != "none" {
                curl_or_fold_hits += 1;
                assert!(
                    art.iter().any(|&b| (b & artifact_bits::FOLD_CREASE) != 0),
                    "seed {seed}: fold/curl must stamp FOLD_CREASE bit"
                );
            }
        }
        assert!(tear_pages >= 10, "expected >= 10 tear pages, got {tear_pages}");
        assert!(
            mended_tear_hits >= 2,
            "expected tape-mended tear overlap hits (~40% of tear pages), got {mended_tear_hits}/{tear_pages}"
        );
        assert!(
            curl_or_fold_hits >= 5,
            "expected corner-lift curl / fold hits, got {curl_or_fold_hits}/80"
        );
    }

    #[test]
    fn rotated_tight_corner_curl_never_anchors_outside_r_or_q() {
        // Case 1: Rotated tight frame with zero corner_offsets:
        // q_out lies strictly outside r_out, while r_out lies inside q_out -> selects r_out.
        let (w0, h0) = (240u32, 300u32);
        let mut p = DegradeParams {
            src_width: w0,
            src_height: h0,
            orig_width: w0,
            orig_height: h0,
            frame_mode: "tight".to_string(),
            frame_cut_px: [14, 14, 14, 14],
            rotation_deg: 12.0,
            scale_x: 1.0,
            scale_y: 1.0,
            ..Default::default()
        };
        let (fw, fh) = framed_dims(w0, h0, &p.frame_mode, p.frame_pad_px, p.frame_cut_px);
        let theta = (p.rotation_deg as f64).to_radians();
        let (w_rot, h_rot) = (
            ((fw as f64) * theta.cos().abs() + (fh as f64) * theta.sin().abs()).ceil() as u32,
            ((fw as f64) * theta.sin().abs() + (fh as f64) * theta.cos().abs()).ceil() as u32,
        );
        p.width = w_rot;
        p.height = h_rot;

        let rctx = reproject::ReprojectContext::new(&p);
        let (q_out, r_out) = rctx.visible_page_quads_out();
        let sdf_r = geometry::QuadSdf2D::from_cw_quad(r_out);
        let sdf_q = geometry::QuadSdf2D::from_cw_quad(q_out);

        for c_idx in 0..4usize {
            assert!(
                sdf_r.outside_dist_and_normal(q_out[c_idx].0, q_out[c_idx].1).0 > 0.5,
                "expected q_out[{c_idx}] outside r_out"
            );
            let chosen = select_corner_curl_src_quad(&p.frame_mode, q_out, r_out, c_idx)
                .expect("r_out corner lies inside q_out and should be chosen");
            assert_eq!(chosen, r_out);
            let pt = chosen[c_idx];
            assert!(sdf_r.outside_dist_and_normal(pt.0, pt.1).0 <= 0.5);
            assert!(sdf_q.outside_dist_and_normal(pt.0, pt.1).0 <= 0.5);
        }

        // Case 2: Rotated tight frame where ALL 4 corners of q_out lie inside [0, w_rot] x [0, h_rot]
        // (so the old q_all_in canvas-bounds check would wrongly pick q_out), yet q_out[0] lies
        // strictly outside r_out (and r_out[0] lies outside q_out): must return None for c_idx=0,
        // and q_out for corners 1..4 which lie inside r_out.
        let mut p_mixed = p.clone();
        p_mixed.corner_offsets = [
            [60.0, 8.0],
            [-20.0, 20.0],
            [-20.0, -20.0],
            [20.0, -20.0],
        ];
        let rctx_m = reproject::ReprojectContext::new(&p_mixed);
        let (qm_out, rm_out) = rctx_m.visible_page_quads_out();
        let sdf_rm = geometry::QuadSdf2D::from_cw_quad(rm_out);
        let sdf_qm = geometry::QuadSdf2D::from_cw_quad(qm_out);
        assert!(
            qm_out
                .iter()
                .all(|&(qx, qy)| qx >= 0.0 && qx <= w_rot as f64 && qy >= 0.0 && qy <= h_rot as f64),
            "expected all qm_out corners inside expanded rotated canvas [0, w_rot] x [0, h_rot]: {qm_out:?}"
        );
        assert!(
            sdf_rm.outside_dist_and_normal(qm_out[0].0, qm_out[0].1).0 > 0.5,
            "expected qm_out[0] outside rm_out"
        );
        assert!(
            sdf_qm.outside_dist_and_normal(rm_out[0].0, rm_out[0].1).0 > 0.5,
            "expected rm_out[0] outside qm_out"
        );
        assert_eq!(
            select_corner_curl_src_quad(&p_mixed.frame_mode, qm_out, rm_out, 0),
            None
        );
        for c_idx in 1..4usize {
            let chosen = select_corner_curl_src_quad(&p_mixed.frame_mode, qm_out, rm_out, c_idx)
                .expect("corners 1..4 of qm_out lie inside rm_out");
            assert_eq!(chosen, qm_out);
            let pt = chosen[c_idx];
            assert!(sdf_rm.outside_dist_and_normal(pt.0, pt.1).0 <= 0.5);
            assert!(sdf_qm.outside_dist_and_normal(pt.0, pt.1).0 <= 0.5);
        }

        // Case 3: End-to-end degrade_image on rotated tight-mode samples:
        // whenever corner curl fires, the active corner vertex must lie inside both r_out and q_out.
        let mut page = RgbImage::from_pixel(w0, h0, image::Rgb([248, 246, 242]));
        for y in (60..240).step_by(14) {
            for x in 48..192 {
                page.put_pixel(x, y, image::Rgb([18, 18, 20]));
            }
        }
        let mut checked_rotated_tight_curls = 0usize;
        for seed in 0..160u64 {
            let mut cfg = cfg_base(seed, 0.85);
            cfg.scale_min = 1.0;
            let res = degrade_image(page.clone(), &cfg).unwrap();
            if res.params.frame_mode == "tight"
                && res.params.rotation_deg.abs() > 0.5
                && res.params.fold_corner != "none"
            {
                let c_idx = match res.params.fold_corner.as_str() {
                    "tl" => 0,
                    "tr" => 1,
                    "br" => 2,
                    "bl" => 3,
                    _ => continue,
                };
                let rctx_e = reproject::ReprojectContext::new(&res.params);
                let (qe, re) = rctx_e.visible_page_quads_out();
                if let Some(chosen) =
                    select_corner_curl_src_quad(&res.params.frame_mode, qe, re, c_idx)
                {
                    let sdf_re = geometry::QuadSdf2D::from_cw_quad(re);
                    let sdf_qe = geometry::QuadSdf2D::from_cw_quad(qe);
                    let pt = chosen[c_idx];
                    assert!(
                        sdf_re.outside_dist_and_normal(pt.0, pt.1).0 <= 0.5,
                        "seed {seed}: chosen corner anchored outside r_out"
                    );
                    assert!(
                        sdf_qe.outside_dist_and_normal(pt.0, pt.1).0 <= 0.5,
                        "seed {seed}: chosen corner anchored outside q_out"
                    );
                    checked_rotated_tight_curls += 1;
                    if checked_rotated_tight_curls >= 2 {
                        break;
                    }
                }
            }
        }
        assert!(
            checked_rotated_tight_curls >= 1,
            "expected at least one rotated tight-mode corner curl/fold sample"
        );
    }

    #[test]
    fn v47_archival_colorbar_and_header_graze_default_zero_bit_identical_and_opt_in_safe() {
        // 1. Default probabilities are strictly 0.0 on disabled, variance_v65, and variance_v70.
        for bf in [
            BandFolderConfig::default(),
            BandFolderConfig::disabled(),
            BandFolderConfig::variance_v65(),
            BandFolderConfig::variance_v70(),
        ] {
            assert_eq!(bf.archival_colorbar_ruler_prob, 0.0);
            assert_eq!(bf.header_graze_prob, 0.0);
        }

        // 2. Enabling band_folder with v47 probabilities at 0.0 preserves 100% bit-identical
        //    pixel output vs BandFolderConfig::disabled() across existing seeds.
        let mut page = RgbImage::from_pixel(180, 220, image::Rgb([248, 246, 240]));
        for y in (40..180).step_by(12) {
            for x in 24..156 {
                page.put_pixel(x, y, image::Rgb([18, 18, 20]));
            }
        }
        for seed in [0u64, 42, 777, 2026] {
            let cfg_def = cfg_base(seed, 0.65);
            let mut cfg_bf_zero = cfg_base(seed, 0.65);
            cfg_bf_zero.realism.band_folder = BandFolderConfig {
                enabled: true,
                ..BandFolderConfig::disabled()
            };
            let r_def = degrade_image(page.clone(), &cfg_def).unwrap();
            let r_zero = degrade_image(page.clone(), &cfg_bf_zero).unwrap();
            assert_eq!(r_def.image.as_raw(), r_zero.image.as_raw());
            assert_eq!(r_def.params.band_folder, r_zero.params.band_folder);
            assert!(!r_zero.params.band_folder.archival_colorbar_present);
            assert!(!r_zero.params.band_folder.header_graze_present);
        }

        // 3. Opt-in 1.0 on tiny, portrait, and landscape pages is deterministic under ChaCha8,
        //    validates cleanly, and produces valid RGB outputs without panicking.
        for &(w, h) in &[(24u32, 24u32), (32u32, 32u32), (160u32, 240u32), (240u32, 160u32)] {
            let mut img = RgbImage::from_pixel(w, h, image::Rgb([248, 246, 242]));
            let pad = (w.min(h) / 5).max(3);
            if w > pad * 2 && h > pad * 2 {
                for y in (pad..(h - pad)).step_by(6) {
                    for x in (w / 10).max(2)..(w - pad) {
                        img.put_pixel(x, y, image::Rgb([18, 18, 20]));
                    }
                }
            }
            let mut cfg = cfg_base(999, 0.7);
            cfg.scale_min = 1.0;
            cfg.realism.band_folder = BandFolderConfig {
                enabled: true,
                archival_colorbar_ruler_prob: 1.0,
                header_graze_prob: 1.0,
                ..BandFolderConfig::disabled()
            };
            assert!(cfg.validate().is_ok());
            let r1 = degrade_image(img.clone(), &cfg).unwrap();
            let r2 = degrade_image(img, &cfg).unwrap();
            assert_eq!(r1.image.as_raw(), r2.image.as_raw());
            assert_eq!(r1.params.band_folder, r2.params.band_folder);
            assert!(r1.image.width() >= 1 && r1.image.height() >= 1);
            if w >= 160 {
                assert!(
                    r1.params.band_folder.archival_colorbar_present,
                    "expected archival_colorbar_present on {w}x{h}"
                );
                assert!(
                    r1.params.band_folder.header_graze_present,
                    "expected header_graze_present on {w}x{h}"
                );
            }
        }
    }

    #[test]
    fn micro_shake_2d_kernel_is_normalized_centered_and_curved_non_collinear() {
        for seed in 0..16u64 {
            let angle = (seed as f32) * 11.25;
            let len_px = 1.2 + (seed % 5) as f32 * 0.9;
            let curved = build_micro_shake_kernel(seed, angle, len_px, 0.55);
            let straight = build_micro_shake_kernel(seed, angle, len_px, 0.0);

            // Kernel weights sum to 1.0 and centroid is centered at (0, 0).
            let w_sum: f32 = curved.iter().map(|t| t.2).sum();
            let cx: f32 = curved.iter().map(|t| t.0 * t.2).sum();
            let cy: f32 = curved.iter().map(|t| t.1 * t.2).sum();
            assert!((w_sum - 1.0).abs() < 1e-5, "seed {seed}: weight sum {w_sum}");
            assert!(cx.abs() < 1e-5 && cy.abs() < 1e-5, "seed {seed}: centroid ({cx}, {cy})");
            assert!(curved.iter().all(|t| t.2 > 0.0));

            let sw_sum: f32 = straight.iter().map(|t| t.2).sum();
            assert!((sw_sum - 1.0).abs() < 1e-5);

            // Straight 1D kernel stays collinear along `angle`; curved 2D path deviates off-axis.
            let rad = angle.to_radians();
            let (nx, ny) = (-rad.sin(), rad.cos());
            let max_perp_straight = straight
                .iter()
                .map(|t| (t.0 * nx + t.1 * ny).abs())
                .fold(0.0f32, f32::max);
            let max_perp_curved = curved
                .iter()
                .map(|t| (t.0 * nx + t.1 * ny).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_perp_straight < 1e-5,
                "seed {seed}: 1D kernel should be collinear, got {max_perp_straight}"
            );
            assert!(
                max_perp_curved > 0.05 * len_px,
                "seed {seed}: curved 2D path must be non-collinear, got {max_perp_curved} for len={len_px}"
            );
        }

        // Mean brightness preservation and distinct 2D smear vs 1D straight-line blur.
        let (w, h) = (64u32, 64u32);
        let mut base = vec![240.0f32; (w * h * 3) as usize];
        for y in 28..36 {
            for x in 28..36 {
                let i = ((y * w + x) * 3) as usize;
                base[i..i + 3].copy_from_slice(&[20.0, 20.0, 20.0]);
            }
        }
        let mean_before: f32 = base.iter().sum::<f32>() / base.len() as f32;
        let k_curved = build_micro_shake_kernel(77, 25.0, 4.2, 0.65);
        let k_1d = build_micro_shake_kernel(77, 25.0, 4.2, 0.0);

        let mut out_curved = base.clone();
        apply_micro_shake_kernel(&mut out_curved, w, h, &k_curved);
        let mut out_1d = base.clone();
        apply_micro_shake_kernel(&mut out_1d, w, h, &k_1d);

        let mean_curved: f32 = out_curved.iter().sum::<f32>() / out_curved.len() as f32;
        assert!(
            (mean_curved - mean_before).abs() < 1e-2,
            "mean brightness drifted: before={mean_before}, after={mean_curved}"
        );
        let max_diff = out_curved
            .iter()
            .zip(out_1d.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff > 5.0,
            "expected curved 2D path smear to differ distinctly from 1D straight blur, max_diff={max_diff}"
        );

        // Constant buffer stays bit-exact / invariant under kernel application.
        let mut flat = vec![173.25f32; (w * h * 3) as usize];
        apply_micro_shake_kernel(&mut flat, w, h, &k_curved);
        assert!(flat.iter().all(|&v| (v - 173.25).abs() < 1e-3));
    }

    #[test]
    fn micro_shake_2d_is_deterministic_and_zero_on_flatbed_and_overhead() {
        let mut page = RgbImage::from_pixel(160, 200, image::Rgb([248, 246, 240]));
        for y in (32..168).step_by(10) {
            for x in 24..136 {
                page.put_pixel(x, y, image::Rgb([18, 18, 20]));
            }
        }

        // Handheld PhonePhoto: triggers realistic 2D shake deterministically.
        let phone = Degrader::builder()
            .profile(DocumentProfile::PhonePhoto)
            .backend(BackendPreference::Cpu)
            .scale_min(1.0)
            .build()
            .unwrap();
        let mut saw_curved_shake = false;
        for seed in 0..32u64 {
            let a = phone.degrade_image(&page, seed).unwrap();
            let b = phone.degrade_image(&page, seed).unwrap();
            assert_eq!(a.image.as_raw(), b.image.as_raw());
            assert_eq!(a.params.micro_shake_len_px, b.params.micro_shake_len_px);
            assert_eq!(a.params.micro_shake_angle_deg, b.params.micro_shake_angle_deg);
            assert_eq!(a.params.micro_shake_curvature, b.params.micro_shake_curvature);
            if a.params.micro_shake_len_px > 0.0 {
                saw_curved_shake = true;
                assert!(
                    (0.45..=5.5).contains(&a.params.micro_shake_len_px),
                    "seed {seed}: unexpected len {}",
                    a.params.micro_shake_len_px
                );
                assert!(
                    (0.20..=0.85).contains(&a.params.micro_shake_curvature),
                    "seed {seed}: unexpected curvature {}",
                    a.params.micro_shake_curvature
                );
                // Legacy JSON without `micro_shake_curvature` deserializes cleanly to 0.0.
                let mut val = serde_json::to_value(&a.params).unwrap();
                val.as_object_mut().unwrap().remove("micro_shake_curvature");
                let back: DegradeParams = serde_json::from_value(val).unwrap();
                assert_eq!(back.micro_shake_curvature, 0.0);
            } else {
                assert_eq!(a.params.micro_shake_curvature, 0.0);
            }
        }
        assert!(saw_curved_shake, "expected PhonePhoto to trigger curved 2D shake");

        // ArchivalFlatbedScan and LibraryOverhead remain strictly 0.0 shake across seeds.
        for profile in [
            DocumentProfile::ArchivalFlatbedScan,
            DocumentProfile::LibraryOverhead,
        ] {
            let deg = Degrader::builder()
                .profile(profile)
                .backend(BackendPreference::Cpu)
                .scale_min(1.0)
                .build()
                .unwrap();
            for seed in 0..16u64 {
                let res = deg.degrade_image(&page, seed).unwrap();
                assert_eq!(res.params.micro_shake_len_px, 0.0);
                assert_eq!(res.params.micro_shake_angle_deg, 0.0);
                assert_eq!(res.params.micro_shake_curvature, 0.0);
            }
        }
    }

    #[test]
    fn skip_rotation_zeroes_rotation_on_camera_and_flat_geometry_preserving_morph_and_reproject() {
        let dir = test_dir("skip_rotation");
        let (w, h) = (256u32, 320u32);
        let mut page = RgbImage::from_pixel(w, h, image::Rgb([248, 246, 242]));
        let box_px = [64u32, 110u32, 192u32, 150u32];
        for y in box_px[1]..=box_px[3] {
            for x in box_px[0]..=box_px[2] {
                page.put_pixel(x, y, image::Rgb([16, 16, 18]));
            }
        }

        // 1. Normal camera profile (PhonePhoto): skip_rotation=true forces rotation_deg==0.0
        //    while keeping bend, perspective, SVF crumple, and ReprojectContext intact.
        let mut saw_bend = false;
        let mut saw_persp = false;
        let mut saw_crumple = false;
        for seed in 1..=12u64 {
            let mut cfg_rot = DegradeConfig::default().with_seed(seed).with_strength(0.65);
            DocumentProfile::PhonePhoto.apply_to_config(&mut cfg_rot);
            cfg_rot.scale_min = 1.0;

            let mut cfg_skip = cfg_rot.clone();
            cfg_skip.toggles.skip_rotation = true;
            assert_eq!(cfg_skip.toggles.preset(), Preset::Custom);

            let res_rot = degrade_image(page.clone(), &cfg_rot).unwrap();
            let res_skip = degrade_image(page.clone(), &cfg_skip).unwrap();

            assert_eq!(res_skip.params.rotation_deg, 0.0);
            assert!(
                res_rot.params.rotation_deg.abs() > 0.0 || seed > 1,
                "seed {seed}: control run sanity"
            );
            if res_skip.params.curl_px > 0.0 {
                saw_bend = true;
            }
            if res_skip.params.perspective_max_frac > 0.0 {
                saw_persp = true;
            }
            if res_skip.params.crumple_geom_amp_px > 0.0 {
                saw_crumple = true;
            }

            // ReprojectContext round-trip & interior ink block alignment with rotation_deg == 0.0.
            let ctx = ReprojectContext::new(&res_skip.params);
            let box_norm = [
                box_px[0] as f64 / w as f64,
                box_px[1] as f64 / h as f64,
                box_px[2] as f64 / w as f64,
                box_px[3] as f64 / h as f64,
            ];
            let rb = ctx.reproject_bbox_norm(box_norm, 16);
            assert!(rb.in_bounds && rb.visible_area_frac > 0.5);
            let (out_w, out_h) = ctx.output_dims();
            let cx_norm = (box_norm[0] + box_norm[2]) * 0.5;
            let cy_norm = (box_norm[1] + box_norm[3]) * 0.5;
            let (ox_norm, oy_norm) = ctx.forward_norm(cx_norm, cy_norm);
            let (back_x, back_y) = ctx.unproject_norm(ox_norm, oy_norm).unwrap();
            assert!((back_x - cx_norm).abs() < 5e-3, "seed {seed}: unproject x drift");
            assert!((back_y - cy_norm).abs() < 5e-3, "seed {seed}: unproject y drift");
            let px_x = ((ox_norm * out_w as f64).round() as i64).clamp(0, out_w as i64 - 1) as u32;
            let px_y = ((oy_norm * out_h as f64).round() as i64).clamp(0, out_h as i64 - 1) as u32;
            let px = res_skip.image.get_pixel(px_x, px_y).0;
            let luma = (px[0] as f32 + px[1] as f32 + px[2] as f32) / 3.0;
            assert!(
                luma < 140.0,
                "seed {seed}: reprojected center missed dark ink (luma={luma})"
            );
        }
        assert!(saw_bend, "expected bend to stay active under skip_rotation");
        assert!(saw_persp, "expected perspective to stay active under skip_rotation");
        assert!(saw_crumple, "expected SVF crumple to stay active under skip_rotation");

        // 2. Also verify max_rotation_deg <= 0.0 zeroes rotation, and flat_geometry profiles
        //    (ArchivalFlatbedScan / OfficeScan) honor both skip_rotation=true and max_rotation_deg=0.0.
        for profile in [
            DocumentProfile::ArchivalFlatbedScan,
            DocumentProfile::OfficeScan,
        ] {
            for seed in 1..=6u64 {
                let mut cfg_flat = DegradeConfig::default().with_seed(seed).with_strength(0.65);
                profile.apply_to_config(&mut cfg_flat);
                cfg_flat.scale_min = 1.0;
                assert!(cfg_flat.realism.flat_geometry);

                let mut cfg_skip = cfg_flat.clone();
                cfg_skip.toggles.skip_rotation = true;
                let res_skip = degrade_image(page.clone(), &cfg_skip).unwrap();
                assert_eq!(res_skip.params.rotation_deg, 0.0);

                let mut cfg_zero_max = cfg_flat.clone();
                cfg_zero_max.realism.max_rotation_deg = 0.0;
                let res_zero = degrade_image(page.clone(), &cfg_zero_max).unwrap();
                assert_eq!(res_zero.params.rotation_deg, 0.0);
            }
        }

        std::fs::remove_dir_all(&dir).ok();
    }
}
