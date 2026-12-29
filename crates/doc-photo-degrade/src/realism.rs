//! Wave 2 & Wave 3 photorealism stages:
//! - Fused 6-octave phasor 3D paper crumpling, moisture cockling, 256×256 raking-light
//!   paper-tooth micro-bump, pressed plate-mark & book-gutter emboss
//! - Handheld smartphone + hand cast shadow SDF with cool skylight fill
//! - Anisotropic glossy paper specular bloom + C1 soft-shoulder highlight rolloff
//! - Filmic smartphone auto-exposure & S-curve 3×256 tone-mapping LUT
//! - 1/4-res High-ISO Cb/Cr chroma blotch noise (CPU mirror of WGPU `NOISE_SHADER`)
//! - Unrolled edge-aware smartphone HDR unsharp-mask (USM) + shadow-recovery lift
//! - Flatbed scanner lid edge shadow bar + 1–2 px CCD/CIS dust streaks
//! - Exact 2-Quad Output-SDF (`QuadSdf2D`) procedural desk surfaces (`walnut`, `oak`,
//!   `granite_laminate`, `slate`, `cloth`) + directional contact drop-shadow
//! - Depth-shadowed desk-through binder punch holes, margin-safe music-stand ledge,
//!   and margin-safe fingertip / binder-clip edge occluders
//! - Plastic sheet-protector / glossy thermal diagonal specular sheen band
//! - Mixed-illuminant AWB color-temperature gradient helper
//!
//! Every effect is 100% deterministic from the seeded RNG / `file_seed` and
//! preserves `< 0.2 px` exact non-linear bend reprojection accuracy.

use crate::banks::{PaperWeaveProfile, TAG_CHROMA};
use crate::geometry::QuadSdf2D;
use crate::masks::artifact_bits;
use crate::paper::{PaperStock, PulpInclusionConfig, StationeryStock};
use crate::reproject::ReprojectContext;
use crate::DegradeParams;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

/// Optical / sensor Modulation Transfer Function (MTF) profile distinguishing
/// smartphone cameras from flatbed archival scanners and library overhead cradles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ScannerMtfProfile {
    /// Default handheld smartphone optics (uniform or oblique tilt-shift blur + optional micro-shake).
    #[default]
    PhoneOptics,
    /// Archival flatbed scanner optics: sharp uniform Gaussian PSF (`0.22..0.36`),
    /// subtle CCD edge-acutance USM (`0.14..0.22`, zero HDR shadow boost),
    /// subtle horizontal CCD scanline/laid-wire tooth, zero tilt-shift / micro-shake.
    FlatbedArchivalSharp,
    /// Library overhead book-cradle scanner: mild uniform PSF (`0.42..0.64`),
    /// zero tilt-shift / handheld micro-shake, mild overhead lighting.
    LibraryOverhead,
    /// Soft smartphone optics (mildly wider PSF, handheld camera).
    PhoneSoft,
}

impl ScannerMtfProfile {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::PhoneOptics => "phone-optics",
            Self::FlatbedArchivalSharp => "flatbed-archival-sharp",
            Self::LibraryOverhead => "library-overhead",
            Self::PhoneSoft => "phone-soft",
        }
    }

    pub fn from_str_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "phone-optics" | "phone_optics" | "phone" => Some(Self::PhoneOptics),
            "flatbed-archival-sharp" | "flatbed_archival_sharp" | "flatbed" => {
                Some(Self::FlatbedArchivalSharp)
            }
            "library-overhead" | "library_overhead" | "overhead" => Some(Self::LibraryOverhead),
            "phone-soft" | "phone_soft" => Some(Self::PhoneSoft),
            _ => None,
        }
    }
}

/// Per-effect toggles & paper-physics configs for Wave 2 + Wave 3 photorealism,
/// calibrated per [`crate::DocumentProfile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RealismConfig {
    // --- Wave 2 ---
    /// Mixed-illuminant warm-to-cool AWB color-temperature cast in Stage 5 lighting.
    pub enable_awb: bool,
    /// Linear-light luminance-dependent Poisson shot-noise component in Stage 6 noise.
    pub enable_shot_noise: bool,
    /// Smartphone ISP edge-aware HDR unsharp-mask (USM) micro-contrast haloing.
    pub enable_usm: bool,
    /// Procedural desk surface texture (`walnut`, `oak`, `granite_laminate`, `slate`, `cloth`) + contact shadow.
    pub enable_desk_surface: bool,
    /// Multi-scale 3D paper crumpling normal shading (photometric only).
    pub enable_crumple: bool,
    /// Occasional plastic sheet-protector / thermal-coating diagonal specular sheen band.
    pub enable_sheen: bool,

    // --- Wave 3: Camera Optics & Smartphone ISP ---
    /// Handheld smartphone + hand cast shadow silhouette in Stage 5 lighting.
    pub enable_phone_shadow: bool,
    /// 3D bend-coupled Lambertian normal shading in Stage 2 bend.
    pub enable_bend_normals: bool,
    /// Off-axis cubic radial CA + Petzval field-curvature corner softness.
    pub enable_radial_optics: bool,
    /// Anisotropic glossy paper specular bloom + C1 soft-shoulder highlight rolloff.
    pub enable_specular_bloom: bool,
    /// Filmic smartphone auto-exposure & S-curve 3×256 LUT fused into `vec_to_image`.
    pub enable_tone_curve: bool,
    /// 1/4-res High-ISO Cb/Cr chroma blotch noise in Stage 6 noise.
    pub enable_chroma_noise: bool,
    /// Occasional misaligned 8×8 DCT double-JPEG round-trip (0.00 px drift).
    pub enable_double_jpeg: bool,

    // --- Wave 3: Physical Marks & Print/Scan Medium Physics ---
    /// Capillary coffee/water tide-ring stains with localized ink-bleed feathering.
    pub enable_capillary_stains: bool,
    /// Dihedral fold creases with bevel highlight and ink-flake fiber cracking.
    pub enable_dihedral_creases: bool,
    /// Xerox / laser fuser drum circumference ghost repeat.
    pub enable_drum_ghost: bool,
    /// Direct-thermal receipt uneven fade, leuco-dye cast & heat-friction scratches.
    pub enable_thermal_physics: bool,
    /// Flatbed scanner lid edge shadow bar + 1–2 px CCD/CIS dust streaks.
    pub enable_scanner_bar: bool,
    /// Heavy photocopy/Xerox mode for scanner bar & halftone screen.
    pub xerox_heavy: bool,
    /// Ink-only micro-feathering & halftone/toner grain.
    pub enable_ink_micro_tex: bool,

    // --- Wave 3: Paper Textures, Micro-Surface BRDF & 3D Micro-Relief ---
    /// 256×256 seamless torus laid/wove/cold-press micro-weave profile.
    pub paper_weave: PaperWeaveProfile,
    /// Y-sorted curved cellulose fibers, recycled pulp flecks & surface lint config.
    pub pulp_inclusions: PulpInclusionConfig,
    /// Physical paper stock for micro-surface BRDF (albedo, Dmax, OBA, velvet, ink spread).
    pub paper_stock: PaperStock,
    /// Allow porous capillary ink spread on `PorousNewsprint` / `UncoatedRag`.
    pub allow_ink_spread: bool,
    /// Stage 1d archival chemical paper aging intensity scale (`0.0` = off, `0.0..=1.0`).
    pub archival_paper_scale: f32,
    /// Moisture-induced 3D paper cockling relief fused in Stage 3a2.
    pub enable_cockle_relief: bool,
    /// 256×256 raking-light paper-tooth micro-bump (ink-core protected) fused in Stage 3a2.
    pub enable_tooth_bump: bool,
    /// Subtle pressed intaglio/engraving plate-mark bevel in Stage 3a2.
    pub enable_plate_mark: bool,
    /// Pressed book-gutter / center-crease emboss slope in Stage 3a2.
    pub enable_gutter_emboss: bool,

    // --- Wave 3: Physical Environment ---
    /// Margin-safe fingertip / metal binder-clip edge occluder.
    pub enable_edge_occluder: bool,
    /// Optional margin-safe music-stand bottom metal ledge.
    pub enable_stand_ledge: bool,

    // --- Wave 4: VARIANCE.md v3 §4.1 & §4.3 Real-World Capture Artifacts (default off) ---
    /// Legacy coupled oblique stand keystone (`>12°`, content-safe fitted) + screen moiré interference probability (`<= 0.05` cap).
    pub oblique_keystone_moire_prob: f32,
    /// Standalone oblique stand keystone (`12.5°–26°`, content-safe fitted) probability, decoupled from screen moiré (`0.0` default; `0.12` on phone-photo profiles in `VarianceV4`).
    pub oblique_keystone_prob: f32,
    /// Standalone screen moiré RGB beat interference probability, decoupled from oblique keystone (`0.0` default).
    pub screen_moire_prob: f32,
    /// Maximum page rotation magnitude in degrees when `!flat_geometry` (default `10.0`; widened to `15.0` in `VarianceV4`).
    pub max_rotation_deg: f32,
    /// Mobile scanner-app adaptive thresholding (CamScanner/Adobe Scan halo + thin-line erosion) probability (`<= 0.08` cap).
    pub mobile_scanner_prob: f32,
    /// Archival PDF-scan JBIG2/DjVu/MRC 1-bit quantization & 1-px dropout probability (`<= 0.08` cap).
    pub archival_pdf_jbig2_prob: f32,
    /// Rolling-shutter / fluorescent / LED PWM horizontal banding probability (`<= 0.04` cap).
    pub pwm_banding_prob: f32,
    /// Uncropped low page-fill framing (`55–80%` fill with desk/music-stand/keybed/peeking-sheet) probability (`<= 0.08` cap).
    pub low_page_fill_prob: f32,
    /// Digital viewer / app screenshot UI chrome (toolbar/scrollbar/page-number, content-safe) probability (`<= 0.05` cap).
    pub viewer_ui_chrome_prob: f32,
    /// Opposite-page sliver (`<=8%` width) + spiral binding wire + library ink stamp probability (`<= 0.12` cap).
    pub binding_sliver_stamp_prob: f32,
    /// Explicit WhatsApp/messaging JPEG tail (`q ∈ [40, 70]`) probability (`<= 0.05` cap).
    pub whatsapp_jpeg_tail_prob: f32,
    /// Probability of placing a corner sticky note in capture handling (default `0.05` for phone, `0.0` for flat scanner).
    pub sticky_prob: f32,
    /// Probability of placing deterministic Spiral / Wire-O / Plastic-Comb binding along a quiet margin (`0.0` default; enabled in `SheetMusic` & `variance_v3`).
    pub spiral_prob: f32,
    /// Optional upper-bound cap on pencil marking probability (`None` = legacy `s * 0.6`).
    pub pencil_prob_cap: Option<f32>,
    /// Optional upper-bound cap on highlighter band probability (`None` = legacy `s * 0.4`).
    pub highlighter_prob_cap: Option<f32>,
    /// Optional minimum base JPEG quality (`None` = legacy `[30, 95]` formula; `Some(75)` remaps base quality into `[75, 95]`).
    pub min_base_jpeg_quality: Option<u8>,
    /// Flat scanner/photocopy geometry mode: disables 3D perspective warp, glare,
    /// vignette, tilt-shift blur, and handheld micro-shake, and clamps rotation to `±1.5°`.
    pub flat_geometry: bool,
    /// Force Stage-2 page bend into edge-gutter spine mode (`bend_spine_cx` biased
    /// toward left `0.0..0.14w` or right `0.86..1.0w` binding edge).
    pub force_edge_gutter_spine: bool,
    /// Optical / sensor MTF profile (`PhoneOptics`, `FlatbedArchivalSharp`, `LibraryOverhead`, `PhoneSoft`).
    pub mtf_profile: ScannerMtfProfile,
    /// Probability of applying luma-gated (`luma < 0.42`) warm-rust iron-gall corrosion
    /// halos and sparse micro-pinholes near dense dark ink (`0.0` default on modern profiles).
    pub iron_gall_prob: f32,
    /// Explicit 20c-21c pre-printed stationery stock overlay (`StationeryStock::None` default).
    pub stationery_stock: StationeryStock,
    /// Probabilistic 20c-21c stationery stock overlay when `stationery_stock == None` (`0.0` default).
    pub stationery_prob: f32,
    /// Skip paper yellowing, foxing, grain, weave, BRDF, and archival paper aging
    /// (used by `CameraOnly` / `real-scan-phone-photo` to avoid double-aging already-aged scans).
    pub skip_paper_aging: bool,
    /// Skip ink fading, dropout, bleed-through, micro-texture, porous spread, and iron-gall corrosion
    /// (used by `CameraOnly` / `real-scan-phone-photo`).
    pub skip_ink_degrade: bool,

    // --- Wave 5: VARIANCE.md v6.4 Adherence Upgrades (all default-off for bit-exact back-compat) ---
    /// `G7` 6-axis ink physics `Φ` config (default disabled; strictly bypassed when `skip_ink_degrade == true`).
    pub phi_ink: crate::ink::PhiInkConfig,
    /// `G5` probability that a library stamp grazes staves/headers with `alpha ∈ [0.18, 0.32]` (`0.0` default; `0.30` in `VarianceV5`).
    pub stamp_graze_prob: f32,
    /// `G5` probability that a pencil stroke crosses staff zones while preserving residual ink contrast `>= 25%` (`0.0` default; `0.35` in `VarianceV5`).
    pub pencil_cross_staff_prob: f32,
    /// `V6` probability of drawing 1–2 thin metallic crossing music-stand wire arms `<= 0.35 sp` wide (`0.0` default).
    pub wire_stand_arms_prob: f32,
    /// `V10` enable enhanced digital viewer UI (`>= 30%` vertical playhead/measure-highlight bar + `>= 20%` dark-mode/sepia theme).
    pub viewer_ui_enhanced_v10: bool,
    /// `V10` probability of a purely geometric translucent diagonal watermark (`alpha <= 0.32`, residual contrast `>= 25%`, `0` OCR text).
    pub diagonal_watermark_prob: f32,
    /// `V3` probability of structured shadows (`venetian_blinds` / `stand_silhouette` / `dual_umbra`, `>= 10%` residual contrast).
    pub structured_shadow_prob: f32,
    /// `V3` probability of `2400K↔8000K` dual-CCT spatial lighting split (`0.0` default).
    pub dual_cct_split_prob: f32,

    // --- Wave 6: VARIANCE.md v6.5 Physical Band-Folder & Archival Scan Distractors (default-off) ---
    /// `VARIANCE.md v6.5` Tier-1 / Tier-2 physical band-folder & archival scan distractors
    /// (comb/spiral punch holes, translucent rubber library/band stamps, 2-up booklet fold crease,
    /// faded purple ditto copy tint, and photocopier-lid black margin border).
    pub band_folder: crate::band_folder::BandFolderConfig,

    // --- Wave 7: CameraOnly Defocus Tail & VarianceV5 Localized Diagonal Specular Glare ---
    /// Probability of sampling a heavy camera defocus blur tail (`blur_sigma ∈ [1.1, 1.9] px`,
    /// uniform PSF, guarded so faint low-contrast ink is not erased). Default `0.0`; `0.18` on `CameraOnly`.
    pub defocus_tail_prob: f32,
    /// Probability of sampling a localized diagonal specular glare streak (like `rwp-v03-rep-tab-01`
    /// System 2) on printed phone-photo draws (`0.0` default; `0.18` in `ProfileMix::VarianceV5`).
    pub localized_glare_streak_prob: f32,
}

impl Default for RealismConfig {
    fn default() -> Self {
        Self::phone()
    }
}

impl RealismConfig {
    /// Full smartphone-capture realism (all handheld camera, paper & environment effects).
    pub const fn phone() -> Self {
        Self {
            enable_awb: true,
            enable_shot_noise: true,
            enable_usm: true,
            enable_desk_surface: true,
            enable_crumple: true,
            enable_sheen: true,
            enable_phone_shadow: true,
            enable_bend_normals: true,
            enable_radial_optics: true,
            enable_specular_bloom: true,
            enable_tone_curve: true,
            enable_chroma_noise: true,
            enable_double_jpeg: true,
            enable_capillary_stains: true,
            enable_dihedral_creases: true,
            enable_drum_ghost: false,
            enable_thermal_physics: false,
            enable_scanner_bar: false,
            xerox_heavy: false,
            enable_ink_micro_tex: true,
            paper_weave: PaperWeaveProfile::phone(),
            pulp_inclusions: PulpInclusionConfig::phone(),
            paper_stock: PaperStock::MatteOfficeBond,
            allow_ink_spread: true,
            archival_paper_scale: 0.0,
            enable_cockle_relief: true,
            enable_tooth_bump: true,
            enable_plate_mark: false,
            enable_gutter_emboss: true,
            enable_edge_occluder: true,
            enable_stand_ledge: false,
            oblique_keystone_moire_prob: 0.0,
            oblique_keystone_prob: 0.0,
            screen_moire_prob: 0.0,
            max_rotation_deg: 10.0,
            mobile_scanner_prob: 0.0,
            archival_pdf_jbig2_prob: 0.0,
            pwm_banding_prob: 0.0,
            low_page_fill_prob: 0.0,
            viewer_ui_chrome_prob: 0.0,
            binding_sliver_stamp_prob: 0.0,
            whatsapp_jpeg_tail_prob: 0.0,
            sticky_prob: crate::capture::DEFAULT_STICKY_PROB,
            spiral_prob: 0.0,
            pencil_prob_cap: None,
            highlighter_prob_cap: None,
            min_base_jpeg_quality: None,
            flat_geometry: false,
            force_edge_gutter_spine: false,
            mtf_profile: ScannerMtfProfile::PhoneOptics,
            iron_gall_prob: 0.0,
            stationery_stock: StationeryStock::None,
            stationery_prob: 0.0,
            skip_paper_aging: false,
            skip_ink_degrade: false,
            phi_ink: crate::ink::PhiInkConfig::disabled(),
            stamp_graze_prob: 0.0,
            pencil_cross_staff_prob: 0.0,
            wire_stand_arms_prob: 0.0,
            viewer_ui_enhanced_v10: false,
            diagonal_watermark_prob: 0.0,
            structured_shadow_prob: 0.0,
            dual_cct_split_prob: 0.0,
            band_folder: crate::band_folder::BandFolderConfig::disabled(),
            defocus_tail_prob: 0.0,
            localized_glare_streak_prob: 0.0,
        }
    }

    /// Flatbed scanner / photocopy mode (camera/desk/crumple/optics disabled, flat geometry enforced).
    pub const fn flat_scanner() -> Self {
        Self {
            enable_awb: false,
            enable_shot_noise: false,
            enable_usm: false,
            enable_desk_surface: false,
            enable_crumple: false,
            enable_sheen: false,
            enable_phone_shadow: false,
            enable_bend_normals: false,
            enable_radial_optics: false,
            enable_specular_bloom: false,
            enable_tone_curve: false,
            enable_chroma_noise: false,
            enable_double_jpeg: false,
            enable_capillary_stains: true,
            enable_dihedral_creases: true,
            enable_drum_ghost: false,
            enable_thermal_physics: false,
            enable_scanner_bar: true,
            xerox_heavy: false,
            enable_ink_micro_tex: true,
            paper_weave: PaperWeaveProfile::office_scan(),
            pulp_inclusions: PulpInclusionConfig::office_scan(),
            paper_stock: PaperStock::MatteOfficeBond,
            allow_ink_spread: false,
            archival_paper_scale: 0.0,
            enable_cockle_relief: false,
            enable_tooth_bump: false,
            enable_plate_mark: false,
            enable_gutter_emboss: false,
            enable_edge_occluder: false,
            enable_stand_ledge: false,
            oblique_keystone_moire_prob: 0.0,
            oblique_keystone_prob: 0.0,
            screen_moire_prob: 0.0,
            max_rotation_deg: 10.0,
            mobile_scanner_prob: 0.0,
            archival_pdf_jbig2_prob: 0.0,
            pwm_banding_prob: 0.0,
            low_page_fill_prob: 0.0,
            viewer_ui_chrome_prob: 0.0,
            binding_sliver_stamp_prob: 0.0,
            whatsapp_jpeg_tail_prob: 0.0,
            sticky_prob: 0.0,
            spiral_prob: 0.0,
            pencil_prob_cap: None,
            highlighter_prob_cap: None,
            min_base_jpeg_quality: None,
            flat_geometry: true,
            force_edge_gutter_spine: false,
            mtf_profile: ScannerMtfProfile::FlatbedArchivalSharp,
            iron_gall_prob: 0.0,
            stationery_stock: StationeryStock::None,
            stationery_prob: 0.0,
            skip_paper_aging: false,
            skip_ink_degrade: false,
            phi_ink: crate::ink::PhiInkConfig::disabled(),
            stamp_graze_prob: 0.0,
            pencil_cross_staff_prob: 0.0,
            wire_stand_arms_prob: 0.0,
            viewer_ui_enhanced_v10: false,
            diagonal_watermark_prob: 0.0,
            structured_shadow_prob: 0.0,
            dual_cct_split_prob: 0.0,
            band_folder: crate::band_folder::BandFolderConfig::disabled(),
            defocus_tail_prob: 0.0,
            localized_glare_streak_prob: 0.0,
        }
    }

    /// High-throughput reduced preset for large training runs (skips USM, heavy
    /// relief, double-JPEG, micro-weave, and pulp inclusions while keeping fast
    /// lighting/desk/geometry realism).
    pub const fn reduced() -> Self {
        Self {
            enable_awb: true,
            enable_shot_noise: false,
            enable_usm: false,
            enable_desk_surface: true,
            enable_crumple: false,
            enable_sheen: false,
            enable_phone_shadow: true,
            enable_bend_normals: true,
            enable_radial_optics: false,
            enable_specular_bloom: false,
            enable_tone_curve: true,
            enable_chroma_noise: false,
            enable_double_jpeg: false,
            enable_capillary_stains: true,
            enable_dihedral_creases: true,
            enable_drum_ghost: false,
            enable_thermal_physics: false,
            enable_scanner_bar: false,
            xerox_heavy: false,
            enable_ink_micro_tex: false,
            paper_weave: PaperWeaveProfile::smooth(),
            pulp_inclusions: PulpInclusionConfig::disabled(),
            paper_stock: PaperStock::None,
            allow_ink_spread: false,
            archival_paper_scale: 0.0,
            enable_cockle_relief: false,
            enable_tooth_bump: false,
            enable_plate_mark: false,
            enable_gutter_emboss: false,
            enable_edge_occluder: false,
            enable_stand_ledge: false,
            oblique_keystone_moire_prob: 0.0,
            oblique_keystone_prob: 0.0,
            screen_moire_prob: 0.0,
            max_rotation_deg: 10.0,
            mobile_scanner_prob: 0.0,
            archival_pdf_jbig2_prob: 0.0,
            pwm_banding_prob: 0.0,
            low_page_fill_prob: 0.0,
            viewer_ui_chrome_prob: 0.0,
            binding_sliver_stamp_prob: 0.0,
            whatsapp_jpeg_tail_prob: 0.0,
            sticky_prob: crate::capture::DEFAULT_STICKY_PROB,
            spiral_prob: 0.0,
            pencil_prob_cap: None,
            highlighter_prob_cap: None,
            min_base_jpeg_quality: None,
            flat_geometry: false,
            force_edge_gutter_spine: false,
            mtf_profile: ScannerMtfProfile::PhoneOptics,
            iron_gall_prob: 0.0,
            stationery_stock: StationeryStock::None,
            stationery_prob: 0.0,
            skip_paper_aging: false,
            skip_ink_degrade: false,
            phi_ink: crate::ink::PhiInkConfig::disabled(),
            stamp_graze_prob: 0.0,
            pencil_cross_staff_prob: 0.0,
            wire_stand_arms_prob: 0.0,
            viewer_ui_enhanced_v10: false,
            diagonal_watermark_prob: 0.0,
            structured_shadow_prob: 0.0,
            dual_cct_split_prob: 0.0,
            band_folder: crate::band_folder::BandFolderConfig::disabled(),
            defocus_tail_prob: 0.0,
            localized_glare_streak_prob: 0.0,
        }
    }

    /// Enable `VARIANCE.md v6.5` Tier-1 / Tier-2 physical band-folder and archival
    /// scan distractors at their conservative default probabilities.
    pub fn enable_band_folder_v65(&mut self) {
        self.band_folder = crate::band_folder::BandFolderConfig::variance_v65();
    }

    /// Enable all 7 `VARIANCE.md` v3 §4.3 real-world capture artifacts and the
    /// WhatsApp/messaging JPEG tail at their bounded target midpoints.
    pub fn enable_variance_v3(&mut self) {
        use crate::variance_v3::*;
        self.oblique_keystone_moire_prob = TARGET_OBLIQUE_KEYSTONE_MOIRE;
        self.mobile_scanner_prob = TARGET_MOBILE_SCANNER;
        self.archival_pdf_jbig2_prob = TARGET_ARCHIVAL_PDF_JBIG2;
        self.pwm_banding_prob = TARGET_PWM_BANDING;
        self.low_page_fill_prob = TARGET_LOW_PAGE_FILL;
        self.viewer_ui_chrome_prob = TARGET_VIEWER_UI_CHROME;
        self.binding_sliver_stamp_prob = TARGET_BINDING_SLIVER_STAMP;
        self.whatsapp_jpeg_tail_prob = TARGET_WHATSAPP_JPEG_TAIL;
        self.spiral_prob = self
            .spiral_prob
            .max(crate::capture::DEFAULT_SHEET_MUSIC_SPIRAL_PROB);
    }

    /// Return a copy with all `VARIANCE.md` v3 §4.3 capture artifacts and
    /// WhatsApp JPEG tail enabled at their bounded target midpoints.
    pub fn with_variance_v3(mut self) -> Self {
        self.enable_variance_v3();
        self
    }

    /// Clamp all `VARIANCE.md` v3 §4.1 & §4.3 probabilities to their hard upper-bound caps.
    pub fn clamp_to_variance_v3_caps(&mut self) {
        use crate::variance_v3::*;
        self.oblique_keystone_moire_prob = self
            .oblique_keystone_moire_prob
            .clamp(0.0, CAP_OBLIQUE_KEYSTONE_MOIRE);
        self.mobile_scanner_prob = self.mobile_scanner_prob.clamp(0.0, CAP_MOBILE_SCANNER);
        self.archival_pdf_jbig2_prob = self
            .archival_pdf_jbig2_prob
            .clamp(0.0, CAP_ARCHIVAL_PDF_JBIG2);
        self.pwm_banding_prob = self.pwm_banding_prob.clamp(0.0, CAP_PWM_BANDING);
        self.low_page_fill_prob = self.low_page_fill_prob.clamp(0.0, CAP_LOW_PAGE_FILL);
        self.viewer_ui_chrome_prob = self.viewer_ui_chrome_prob.clamp(0.0, CAP_VIEWER_UI_CHROME);
        self.binding_sliver_stamp_prob = self
            .binding_sliver_stamp_prob
            .clamp(0.0, CAP_BINDING_SLIVER_STAMP);
        self.whatsapp_jpeg_tail_prob = self
            .whatsapp_jpeg_tail_prob
            .clamp(0.0, CAP_WHATSAPP_JPEG_TAIL);
    }

    /// Set the explicit WhatsApp/messaging JPEG tail probability, clamped to the `<= 0.05` cap.
    pub fn with_whatsapp_jpeg_tail(mut self, prob: f32) -> Self {
        self.whatsapp_jpeg_tail_prob = prob.clamp(0.0, crate::variance_v3::CAP_WHATSAPP_JPEG_TAIL);
        self
    }
}

/// Apply mixed-illuminant warm-to-cool AWB color-temperature gradient on CPU
/// (mirrors the WGPU `LIGHTING_SHADER` `prm.d` branch bit-for-bit).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn awb_channel_gains(
    fx: f32,
    fy: f32,
    cx: f32,
    cy: f32,
    diag: f32,
    awb_dx: f32,
    awb_dy: f32,
    awb_strength: f32,
) -> [f32; 3] {
    if awb_strength <= 0.0 {
        return [1.0, 1.0, 1.0];
    }
    let awb_t = (((fx - cx) * awb_dx + (fy - cy) * awb_dy) / diag.max(1e-6)).clamp(-0.5, 0.5) * 2.0;
    let awb = awb_strength * awb_t;
    [1.0 + 0.14 * awb, 1.0 + 0.02 * awb, 1.0 - 0.16 * awb]
}

// ===========================================================================
// Handheld Smartphone + Hand Cast Shadow Silhouette
// ===========================================================================

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct PhoneShadowParams {
    pub strength: f32,
    pub cx: f32,
    pub cy: f32,
    pub hw: f32,
    pub hh: f32,
    pub angle_deg: f32,
    pub cos_a: f32,
    pub sin_a: f32,
    pub penumbra: f32,
    pub hand_side: f32,
}

impl PhoneShadowParams {
    pub(crate) fn sample(rng: &mut ChaCha8Rng, s: f32, enabled: bool) -> Self {
        if !enabled || s <= 0.05 || rng.gen::<f32>() >= 0.30 {
            return Self::default();
        }
        let angle_deg = rng.gen_range(-22.0..22.0f32);
        let rad = angle_deg.to_radians();
        Self {
            strength: s * rng.gen_range(0.10..0.28),
            cx: rng.gen_range(0.25..0.75),
            cy: rng.gen_range(0.68..0.92),
            hw: rng.gen_range(0.11..0.18),
            hh: rng.gen_range(0.16..0.26),
            angle_deg,
            cos_a: rad.cos(),
            sin_a: rad.sin(),
            penumbra: rng.gen_range(0.038..0.095),
            hand_side: if rng.gen_bool(0.5) { 1.0 } else { -1.0 },
        }
    }
}

#[inline]
pub(crate) fn phone_shadow_gains(p: &PhoneShadowParams, u: f32, v: f32) -> [f32; 3] {
    if p.strength <= 0.0 {
        return [1.0, 1.0, 1.0];
    }
    let dx = u - p.cx;
    let dy = v - p.cy;
    let lx = dx * p.cos_a + dy * p.sin_a;
    let ly = -dx * p.sin_a + dy * p.cos_a;
    let r = 0.025;
    let qx = lx.abs() - (p.hw - r);
    let qy = ly.abs() - (p.hh - r);
    let (mx, my) = (qx.max(0.0), qy.max(0.0));
    let d_phone = (mx * mx + my * my).sqrt() + qx.max(qy).min(0.0) - r;
    let ax = p.hand_side * p.hw * 0.85;
    let ay = p.hh * 0.15;
    let bx = p.hand_side * (p.hw + 0.24);
    let by = p.hh + 0.35;
    let pax = lx - ax;
    let pay = ly - ay;
    let bax = bx - ax;
    let bay = by - ay;
    let h = ((pax * bax + pay * bay) / (bax * bax + bay * bay).max(1e-6)).clamp(0.0, 1.0);
    let (hx, hy) = (pax - bax * h, pay - bay * h);
    let d_hand = (hx * hx + hy * hy).sqrt() - (0.095 + 0.045 * h);
    let k = 0.045;
    let sm = (k - (d_phone - d_hand).abs()).max(0.0) / k;
    let d = d_phone.min(d_hand) - sm * sm * k * 0.25;
    let z = 1.8 * d / p.penumbra.max(1e-4);
    let occ = 0.5 * (1.0 - z / (1.0 + z * z).sqrt());
    [
        1.0 - p.strength * occ * 1.08,
        1.0 - p.strength * occ * 1.00,
        1.0 - p.strength * occ * 0.86,
    ]
}

// ===========================================================================
// Anisotropic Glossy Specular Bloom + Soft Highlight Rolloff
// ===========================================================================

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct SpecularBloomParams {
    pub strength: f32,
    pub sx: f32,
    pub sy: f32,
    pub radius: f32,
    pub inv_radius: f32,
    pub angle_deg: f32,
    pub cos_a: f32,
    pub sin_a: f32,
    pub aspect: f32,
}

impl SpecularBloomParams {
    pub(crate) fn sample(rng: &mut ChaCha8Rng, s: f32, wf: f32, hf: f32, enabled: bool) -> Self {
        if !enabled || s <= 0.05 || rng.gen::<f32>() >= 0.45 {
            return Self::default();
        }
        let min_d = wf.min(hf).max(1.0);
        let radius = (min_d * rng.gen_range(0.16..0.36)).max(8.0);
        let angle_deg = rng.gen_range(0.0..180.0f32);
        let rad = angle_deg.to_radians();
        Self {
            strength: s * rng.gen_range(0.22..0.58),
            sx: rng.gen_range(0.15..0.85) * wf,
            sy: rng.gen_range(0.15..0.85) * hf,
            radius,
            inv_radius: 1.0 / radius,
            angle_deg,
            cos_a: rad.cos(),
            sin_a: rad.sin(),
            aspect: rng.gen_range(1.2..2.2),
        }
    }
}

#[inline]
pub(crate) fn eval_specular_bloom(p: &SpecularBloomParams, fx: f32, fy: f32) -> f32 {
    if p.strength <= 0.0 {
        return 0.0;
    }
    let dx = fx - p.sx;
    let dy = fy - p.sy;
    let u = (dx * p.cos_a + dy * p.sin_a) * p.inv_radius;
    let v = (-dx * p.sin_a + dy * p.cos_a) * p.inv_radius * p.aspect;
    let d2 = u * u + v * v;
    let k_core = 1.0 / (1.0 + 4.5 * d2);
    let core = k_core * k_core;
    let veil = 1.0 / (1.0 + 0.65 * d2);
    p.strength * 255.0 * (0.72 * core + 0.28 * veil)
}

#[inline]
pub(crate) fn soft_highlight_rolloff(v: f32) -> f32 {
    if v <= 210.0 {
        v.max(0.0)
    } else {
        let ex = v - 210.0;
        (210.0 + 45.0 * ex / (45.0 + ex)).min(255.0)
    }
}

// ===========================================================================
// Filmic Smartphone Auto-Exposure & S-Curve 3×256 Tone-Mapping LUT
// ===========================================================================

#[derive(Debug, Clone, Copy)]
pub(crate) struct ToneCurveParams {
    pub enabled: bool,
    pub black_lift: f32,
    pub white_ceil: f32,
    pub contrast: f32,
    pub gamma_ev: f32,
    pub wb_shift: [f32; 3],
}

impl Default for ToneCurveParams {
    fn default() -> Self {
        Self {
            enabled: false,
            black_lift: 0.0,
            white_ceil: 255.0,
            contrast: 0.0,
            gamma_ev: 0.0,
            wb_shift: [1.0; 3],
        }
    }
}

impl ToneCurveParams {
    pub(crate) fn sample(rng: &mut ChaCha8Rng, s: f32, enabled: bool) -> Self {
        if !enabled || s <= 0.05 {
            return Self::default();
        }
        // Realistic phone-camera white-balance temperature (cool daylight to warm indoor)
        // plus mild green/magenta tint (LED/fluorescent cast).
        let wb_temp = s * rng.gen_range(-0.075..0.095);
        let wb_tint = s * rng.gen_range(-0.030..0.030);
        Self {
            enabled: true,
            black_lift: s * rng.gen_range(2.0..14.0),
            white_ceil: 255.0 - s * rng.gen_range(1.0..10.0),
            contrast: s * rng.gen_range(0.14..0.52),
            gamma_ev: s * rng.gen_range(-0.32..0.28),
            wb_shift: [
                (1.0 + wb_temp + 0.35 * wb_tint).clamp(0.85, 1.15),
                (1.0 - 0.50 * wb_tint).clamp(0.92, 1.08),
                (1.0 - wb_temp + 0.35 * wb_tint).clamp(0.85, 1.15),
            ],
        }
    }

    pub(crate) fn build_lut(&self) -> [[u8; 256]; 3] {
        let mut lut = [[0u8; 256]; 3];
        let gamma = 2.0f32.powf(-self.gamma_ev);
        let span = (self.white_ceil - self.black_lift).max(1.0);
        for (c, chan_lut) in lut.iter_mut().enumerate() {
            let wb = self.wb_shift[c];
            for (i, slot) in chan_lut.iter_mut().enumerate() {
                let x = ((i as f32 / 255.0) * wb).clamp(0.0, 1.0);
                let ae = x.powf(gamma);
                // Non-linear filmic S-curve (toe compression + highlight shoulder)
                let s_curve =
                    (ae + self.contrast * ae * (1.0 - ae) * (2.0 * ae - 1.0)).clamp(0.0, 1.0);
                let y = self.black_lift + s_curve * span;
                *slot = y.round().clamp(0.0, 255.0) as u8;
            }
        }
        lut
    }
}

// ===========================================================================
// Uneven 2D Ambient Shadow / Highlight Variation (Non-Uniform Room Lighting)
// ===========================================================================

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct AmbientIllumParams {
    pub strength: f32,
    pub hi_cx: f32,
    pub hi_cy: f32,
    pub hi_inv_r2: f32,
    pub hi_gain: f32,
    pub lo_cx: f32,
    pub lo_cy: f32,
    pub lo_inv_r2: f32,
    pub lo_drop: f32,
}

impl AmbientIllumParams {
    pub(crate) fn sample(rng: &mut ChaCha8Rng, s: f32, enabled: bool) -> Self {
        if !enabled || s <= 0.05 {
            return Self::default();
        }
        let strength = s * rng.gen_range(0.08..0.24);
        let hi_r = rng.gen_range(0.32..0.72f32);
        let lo_r = rng.gen_range(0.28..0.68f32);
        Self {
            strength,
            hi_cx: rng.gen_range(0.05..0.95),
            hi_cy: rng.gen_range(0.05..0.95),
            hi_inv_r2: 1.0 / (hi_r * hi_r),
            hi_gain: strength * rng.gen_range(0.45..0.95),
            lo_cx: rng.gen_range(0.05..0.95),
            lo_cy: rng.gen_range(0.05..0.95),
            lo_inv_r2: 1.0 / (lo_r * lo_r),
            lo_drop: strength * rng.gen_range(0.55..1.10),
        }
    }

    /// Evaluate smooth 2D uneven ambient illumination multiplier at normalized `(u, v) ∈ [0, 1]^2`.
    #[inline]
    pub(crate) fn eval(&self, u: f32, v: f32) -> f32 {
        if self.strength <= 0.0 {
            return 1.0;
        }
        let dhx = u - self.hi_cx;
        let dhy = v - self.hi_cy;
        let hi = self.hi_gain / (1.0 + (dhx * dhx + dhy * dhy) * self.hi_inv_r2);
        let dlx = u - self.lo_cx;
        let dly = v - self.lo_cy;
        let lo = self.lo_drop / (1.0 + (dlx * dlx + dly * dly) * self.lo_inv_r2);
        (1.0 + hi - lo).clamp(0.74, 1.18)
    }
}

// ===========================================================================
// 1/4-Res High-ISO Cb/Cr Chroma Blotch Noise (CPU mirror of WGPU NOISE_SHADER)
// ===========================================================================

pub(crate) fn apply_chroma_noise_cpu(
    buf: &mut [f32],
    w: u32,
    h: u32,
    file_seed: u64,
    chroma_sigma: f32,
) {
    if chroma_sigma <= 0.05 || w < 4 || h < 4 || buf.len() < (w as usize) * (h as usize) * 3 {
        return;
    }
    let gw = (w / 4 + 2) as usize;
    let gh = (h / 4 + 2) as usize;
    let mut rng = ChaCha8Rng::seed_from_u64(crate::banks::bank_seed(file_seed, TAG_CHROMA));
    let mut grid = vec![[0.0f32; 2]; gw * gh];
    for cell in &mut grid {
        let cb = (rng.gen::<f32>() + rng.gen::<f32>() - 1.0) * 2.449_489_7;
        let cr = (rng.gen::<f32>() + rng.gen::<f32>() - 1.0) * 2.449_489_7;
        *cell = [cb, cr];
    }
    let w_us = w as usize;
    for y in 0..h as usize {
        let gy = y as f32 * 0.25;
        let y0 = (gy as usize).min(gh - 2);
        let ty = gy - y0 as f32;
        let r0 = y0 * gw;
        let r1 = (y0 + 1) * gw;
        let row = &mut buf[y * w_us * 3..(y + 1) * w_us * 3];
        for (x, px) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let gx = x as f32 * 0.25;
            let x0 = (gx as usize).min(gw - 2);
            let tx = gx - x0 as f32;
            let c00 = grid[r0 + x0];
            let c10 = grid[r0 + x0 + 1];
            let c01 = grid[r1 + x0];
            let c11 = grid[r1 + x0 + 1];
            let dcb = (c00[0] * (1.0 - tx) + c10[0] * tx) * (1.0 - ty)
                + (c01[0] * (1.0 - tx) + c11[0] * tx) * ty;
            let dcr = (c00[1] * (1.0 - tx) + c10[1] * tx) * (1.0 - ty)
                + (c01[1] * (1.0 - tx) + c11[1] * tx) * ty;
            let y_norm = ((px[0] + px[1] + px[2]) * (1.0 / 765.0)).clamp(0.0, 1.0);
            let sh_w = chroma_sigma * (1.0 - 0.65 * y_norm);
            px[0] = (px[0] + 1.402 * dcr * sh_w).clamp(0.0, 255.0);
            px[1] = (px[1] + (-0.344_136 * dcb - 0.714_136 * dcr) * sh_w).clamp(0.0, 255.0);
            px[2] = (px[2] + 1.772 * dcb * sh_w).clamp(0.0, 255.0);
        }
    }
}

// ===========================================================================
// Fused 6-Octave Phasor 3D Micro-Relief Shading (Crumple + Cockle + Tooth + Plate + Gutter)
// ===========================================================================

#[derive(Debug, Clone, Copy)]
pub(crate) struct MicroReliefContext<'a> {
    pub file_seed: u64,
    pub strength: f32,
    pub rescale_k: f32,
    pub u0: f32,
    pub du_dx: f32,
    pub du_dy: f32,
    pub v0: f32,
    pub dv_dx: f32,
    pub dv_dy: f32,
    pub water_present: bool,
    pub water_u: f32,
    pub water_v: f32,
    pub water_r: f32,
    pub water_amount: f32,
    pub paper_cockle: f32,
    pub paper_edge: f32,
    pub spine_active: bool,
    pub spine_u: f32,
    pub spine_w: f32,
    /// Optional SVF crumple field coupling shading gradients directly to the displaced 3D ridges.
    pub svf_crumple: Option<&'a crate::morph_warp::SvfCrumpleField>,
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct MicroReliefOutcome {
    pub crumple_strength: f32,
    pub cockle_relief_strength: f32,
    pub tooth_bump_strength: f32,
    pub raking_light_angle_deg: f32,
    pub raking_elevation_deg: f32,
    pub plate_mark_strength: f32,
    pub plate_mark_inset: [f32; 2],
    pub gutter_emboss_strength: f32,
}

#[inline]
fn smoothstep01(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Fused single-pass 3D micro-relief shading using 6-octave complex phasor
/// recurrence (0 inner-loop transcendentals) + L2-resident 256×256 tooth bump.
/// Purely photometric — zero geometric warp (`< 0.2 px` reprojection preserved).
pub(crate) fn apply_micro_relief_shading(
    buf: &mut [f32],
    w: u32,
    h: u32,
    rng: &mut ChaCha8Rng,
    cfg: &RealismConfig,
    ctx: &MicroReliefContext<'_>,
) -> MicroReliefOutcome {
    let mut out = MicroReliefOutcome::default();
    let any = cfg.enable_crumple
        || cfg.enable_cockle_relief
        || cfg.enable_tooth_bump
        || cfg.enable_plate_mark
        || cfg.enable_gutter_emboss;
    if !any || ctx.strength <= 0.05 || w < 8 || h < 8 {
        return out;
    }

    let s = ctx.strength;
    let min_dim = (w.min(h) as f32).max(1.0);
    let light_deg = rng.gen_range(0.0..360.0f32);
    let elev_deg = rng.gen_range(14.0..48.0f32);
    let light_rad = light_deg.to_radians();
    let (lx, ly) = (light_rad.cos(), light_rad.sin());
    let raking_gain = (1.0 / elev_deg.to_radians().tan()).clamp(0.65, 1.85);
    out.raking_light_angle_deg = light_deg;
    out.raking_elevation_deg = elev_deg;

    let crumple_str = if cfg.enable_crumple {
        s * rng.gen_range(0.08..0.20)
    } else {
        0.0
    };
    let cockle_str = if cfg.enable_cockle_relief {
        let moist_boost =
            0.55 + 0.45 * ctx.paper_cockle + if ctx.water_present { 0.35 } else { 0.0 };
        (s * rng.gen_range(0.06..0.16) * moist_boost).min(0.24)
    } else {
        0.0
    };
    out.crumple_strength = crumple_str;
    out.cockle_relief_strength = cockle_str;

    let scales = [1.4f32, 2.7, 4.9, 8.2, 5.5, 11.0];
    let amps = [0.42f32, 0.28, 0.18, 0.12, 0.62, 0.38];
    let mut wave_ky = [0.0f32; 6];
    let mut wave_ph = [0.0f32; 6];
    let mut wave_dc = [1.0f32; 6];
    let mut wave_ds = [0.0f32; 6];
    let mut wave_w = [0.0f32; 6];
    for i in 0..6 {
        let ang = rng.gen_range(0.0..std::f32::consts::TAU);
        let k = scales[i] * std::f32::consts::TAU / min_dim;
        let (kx, ky) = (k * ang.cos(), k * ang.sin());
        let ph = rng.gen_range(0.0..std::f32::consts::TAU);
        let dir_dot = ang.cos() * lx + ang.sin() * ly;
        wave_ky[i] = ky;
        wave_ph[i] = ph;
        wave_dc[i] = kx.cos();
        wave_ds[i] = kx.sin();
        wave_w[i] = amps[i] * dir_dot;
    }

    let tooth_str = if cfg.enable_tooth_bump {
        s * rng.gen_range(0.015..0.042) * raking_gain * ctx.rescale_k.sqrt().clamp(0.5, 1.0)
    } else {
        0.0
    };
    out.tooth_bump_strength = tooth_str;
    let (tooth_ox, tooth_oy) = crate::banks::bank_offset(rng, crate::banks::BANK_TILE);
    let tooth_tile: Option<Vec<f32>> = if tooth_str > 1e-4 {
        let aniso = rng.gen_range(0.05..0.35);
        let laid = if ctx.paper_edge > 0.35 { 0.18 } else { 0.0 };
        Some(crate::banks::generate_tooth_bump_tile(
            ctx.file_seed,
            lx,
            ly,
            aniso,
            laid,
        ))
    } else {
        None
    };

    let (pm_str, pm_mx, pm_my, pm_bw) = if cfg.enable_plate_mark && rng.gen::<f32>() < 0.45 {
        let mx = rng.gen_range(0.065..0.115);
        let my = rng.gen_range(0.055..0.100);
        let bw = (4.5 * ctx.rescale_k / min_dim).clamp(0.002, 0.012);
        let st = s * rng.gen_range(0.035..0.085) * raking_gain.min(1.4);
        out.plate_mark_strength = st;
        out.plate_mark_inset = [mx, my];
        (st, mx, my, bw)
    } else {
        (0.0, 0.0, 0.0, 0.004)
    };

    let (gut_str, gut_u, gut_inv_w) =
        if cfg.enable_gutter_emboss && (ctx.spine_active || rng.gen::<f32>() < 0.25) {
            let uc = if ctx.spine_active {
                ctx.spine_u
            } else {
                0.5 + rng.gen_range(-0.02..0.02)
            };
            let wg = if ctx.spine_active {
                ctx.spine_w.max(0.025)
            } else {
                rng.gen_range(0.018..0.040)
            };
            let st = s * rng.gen_range(0.045..0.115) * raking_gain.min(1.45);
            out.gutter_emboss_strength = st;
            (st, uc, 1.0 / wg)
        } else {
            (0.0, 0.5, 25.0)
        };

    let water_inv_r = 1.0 / ctx.water_r.max(0.04);
    let edge_cockle_w = 0.25 + 0.75 * ctx.paper_edge;
    let tooth_ref = tooth_tile.as_deref();
    let inv_wm1 = 1.0 / (w.saturating_sub(1).max(1) as f64);
    let inv_hm1 = 1.0 / (h.saturating_sub(1).max(1) as f64);

    for y in 0..h {
        let fy = y as f32;
        let sv = y as f64 * inv_hm1;
        let mut pc = [0.0f32; 6];
        let mut ps = [0.0f32; 6];
        for i in 0..6 {
            let a0 = wave_ky[i] * fy + wave_ph[i];
            pc[i] = a0.cos();
            ps[i] = a0.sin();
        }
        let mut u = ctx.u0 + ctx.du_dy * fy;
        let mut v = ctx.v0 + ctx.dv_dy * fy;
        let ty_row = (((y + tooth_oy) & 255) as usize) << 8;
        let row_base = (y as usize) * (w as usize) * 3;

        for x in 0..w {
            let mut cr_dot = 0.0f32;
            let mut ck_dot = 0.0f32;
            for i in 0..4 {
                cr_dot += wave_w[i] * pc[i];
                let nc = pc[i] * wave_dc[i] - ps[i] * wave_ds[i];
                let ns = ps[i] * wave_dc[i] + pc[i] * wave_ds[i];
                pc[i] = nc;
                ps[i] = ns;
            }
            if let Some(svf) = ctx.svf_crumple {
                let (gx, gy) = svf.sample_grad_h(x as f64 * inv_wm1, sv);
                cr_dot = gx * lx + gy * ly;
            }
            for i in 4..6 {
                ck_dot += wave_w[i] * pc[i];
                let nc = pc[i] * wave_dc[i] - ps[i] * wave_ds[i];
                let ns = ps[i] * wave_dc[i] + pc[i] * wave_ds[i];
                pc[i] = nc;
                ps[i] = ns;
            }

            if (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v) {
                let mut relief = crumple_str * cr_dot;
                if cockle_str > 0.0 {
                    let d_edge = u.min(1.0 - u).min(v).min(1.0 - v);
                    let mut m_env = 0.25 + edge_cockle_w * smoothstep01(0.18, 0.0, d_edge);
                    if ctx.water_present {
                        let du = u - ctx.water_u;
                        let dv = v - ctx.water_v;
                        let rn = (du * du + dv * dv).sqrt() * water_inv_r;
                        if rn < 1.6 {
                            let body = (-(rn * rn) * 0.72).exp();
                            let rim = (-((rn - 1.0) * 4.5).powi(2)).exp();
                            m_env += ctx.water_amount * (0.9 * body + 1.15 * rim);
                        }
                    }
                    relief += cockle_str * m_env.min(2.2) * ck_dot;
                }

                if pm_str > 0.0 {
                    let dl = u - pm_mx;
                    let dr = (1.0 - pm_mx) - u;
                    let dt = v - pm_my;
                    let db = (1.0 - pm_my) - v;
                    let d_min = dl.min(dr).min(dt).min(db);
                    if d_min.abs() < pm_bw {
                        let (nx, ny) =
                            if dl.abs() <= dr.abs() && dl.abs() <= dt.abs() && dl.abs() <= db.abs()
                            {
                                (1.0, 0.0)
                            } else if dr.abs() <= dt.abs() && dr.abs() <= db.abs() {
                                (-1.0, 0.0)
                            } else if dt.abs() <= db.abs() {
                                (0.0, 1.0)
                            } else {
                                (0.0, -1.0)
                            };
                        let profile = 1.0 - (d_min / pm_bw).abs();
                        relief += pm_str * profile * (nx * lx + ny * ly) - 0.18 * pm_str * profile;
                    }
                }

                if gut_str > 0.0 {
                    let t = (u - gut_u) * gut_inv_w;
                    if t.abs() < 3.5 {
                        let slope = 2.0 * t * (-t * t).exp();
                        relief += gut_str * slope * lx;
                    }
                }

                let macro_delta = if relief < 0.0 {
                    relief * 1.15
                } else {
                    relief * 0.85
                };
                let idx = row_base + (x as usize) * 3;
                let r = buf[idx];
                let g = buf[idx + 1];
                let b = buf[idx + 2];
                let mut shade = 1.0 + macro_delta;
                if let Some(tile) = tooth_ref {
                    let luma_norm = (r + g + b) * (1.0 / 765.0);
                    let paper_w = ((luma_norm - 0.25) * (1.0 / 0.55)).clamp(0.0, 1.0);
                    if paper_w > 0.0 {
                        let tb = tile[ty_row + (((x + tooth_ox) & 255) as usize)];
                        shade += tooth_str * paper_w * tb;
                    }
                }
                let shade = shade.clamp(0.74, 1.12);
                buf[idx] = (r * shade).clamp(0.0, 255.0);
                buf[idx + 1] = (g * shade).clamp(0.0, 255.0);
                buf[idx + 2] = (b * shade).clamp(0.0, 255.0);
            }

            u += ctx.du_dx;
            v += ctx.dv_dx;
        }
    }
    out
}

// ===========================================================================
// Edge-Aware Smartphone HDR Unsharp-Mask (USM) + Shadow-Recovery Lift
// ===========================================================================

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_usm_hdr(
    buf: &mut [f32],
    w: u32,
    h: u32,
    rng: &mut ChaCha8Rng,
    strength: f32,
    enabled: bool,
    mtf_profile: ScannerMtfProfile,
    file_seed: u64,
) -> (f32, f32) {
    let is_flatbed_sharp = matches!(mtf_profile, ScannerMtfProfile::FlatbedArchivalSharp);
    if !enabled || strength <= 0.05 || w < 8 || h < 8 {
        return (0.0, 0.0);
    }
    let (usm_strength, hdr_shadow_boost, coring_thresh) = if is_flatbed_sharp {
        // Archival flatbed CCD edge-acutance USM (0.14..0.22) with ZERO smartphone HDR shadow boost.
        (rng.gen_range(0.14..0.22), 0.0, rng.gen_range(2.5..5.0))
    } else {
        (
            strength * rng.gen_range(0.28..0.65),
            strength * rng.gen_range(0.25..0.55),
            rng.gen_range(4.0..9.0),
        )
    };
    let inv_ramp = 1.0 / (coring_thresh * 0.75 + 1.0);
    let rad: usize = if is_flatbed_sharp {
        1
    } else if w.max(h) >= 900 {
        2
    } else {
        1
    };
    let (wu, hu) = (w as usize, h as usize);
    let n = wu * hu;

    let mut luma = vec![0.0f32; n];
    for (dst, px) in luma.iter_mut().zip(buf.as_chunks::<3>().0) {
        *dst = (px[0] + px[1] + px[2]) * (1.0 / 3.0);
    }

    let mut tmp = vec![0.0f32; n];
    let inv_k = 1.0 / (2 * rad + 1) as f32;
    for y in 0..hu {
        let r = y * wu;
        for x in 0..rad {
            let mut s = 0.0;
            for d in -(rad as isize)..=(rad as isize) {
                s += luma[r + (x as isize + d).clamp(0, wu as isize - 1) as usize];
            }
            tmp[r + x] = s * inv_k;
        }
        if rad == 2 {
            for x in 2..(wu - 2) {
                tmp[r + x] = (luma[r + x - 2]
                    + luma[r + x - 1]
                    + luma[r + x]
                    + luma[r + x + 1]
                    + luma[r + x + 2])
                    * 0.2;
            }
        } else {
            for x in 1..(wu - 1) {
                tmp[r + x] = (luma[r + x - 1] + luma[r + x] + luma[r + x + 1]) * (1.0 / 3.0);
            }
        }
        for x in (wu - rad)..wu {
            let mut s = 0.0;
            for d in -(rad as isize)..=(rad as isize) {
                s += luma[r + (x as isize + d).clamp(0, wu as isize - 1) as usize];
            }
            tmp[r + x] = s * inv_k;
        }
    }

    for y in 0..hu {
        let row = y * wu;
        let y_m2 = y.saturating_sub(2) * wu;
        let y_m1 = y.saturating_sub(1) * wu;
        let y_p1 = (y + 1).min(hu - 1) * wu;
        let y_p2 = (y + 2).min(hu - 1) * wu;
        for x in 0..wu {
            let blurred = if rad == 2 {
                (tmp[y_m2 + x] + tmp[y_m1 + x] + tmp[row + x] + tmp[y_p1 + x] + tmp[y_p2 + x]) * 0.2
            } else {
                (tmp[y_m1 + x] + tmp[row + x] + tmp[y_p1 + x]) * (1.0 / 3.0)
            };
            let idx = row + x;
            let y_val = luma[idx];
            let detail = (y_val - blurred).clamp(-36.0, 36.0);
            let edge_w = ((detail.abs() - coring_thresh) * inv_ramp).clamp(0.0, 1.0);
            let y_norm = (y_val * (1.0 / 255.0)).clamp(0.0, 1.0);
            let inv_y = 1.0 - y_norm;
            let shadow_w = 1.0 + hdr_shadow_boost * inv_y * inv_y;
            let hi_prot = 1.0 - ((y_norm - 0.88) * (1.0 / 0.12)).clamp(0.0, 1.0) * 0.5;
            let sh_lift = if blurred < 140.0 {
                let t = 1.0 - blurred * (1.0 / 140.0);
                hdr_shadow_boost * 14.0 * t * t
            } else {
                0.0
            };
            let delta = usm_strength * edge_w * shadow_w * hi_prot * detail + sh_lift;
            let p = idx * 3;
            buf[p] = (buf[p] + delta).clamp(0.0, 255.0);
            buf[p + 1] = (buf[p + 1] + delta).clamp(0.0, 255.0);
            buf[p + 2] = (buf[p + 2] + delta).clamp(0.0, 255.0);
        }
    }

    // Subtle horizontal CCD scanline / laid-wire tooth on FlatbedArchivalSharp.
    if is_flatbed_sharp {
        let mut scan_rng = ChaCha8Rng::seed_from_u64(file_seed ^ 0x4343_4453_4341_4E4C);
        let phase = scan_rng.gen_range(0.0..std::f32::consts::TAU);
        let wire_amp = scan_rng.gen_range(0.45..1.10);
        for y in 0..hu {
            let row_jitter = (scan_rng.gen::<f32>() - 0.5) * 1.1;
            let laid_tooth = ((y as f32) * 1.2566 + phase).sin() * wire_amp;
            let line_delta = row_jitter + laid_tooth;
            let row = &mut buf[y * wu * 3..(y + 1) * wu * 3];
            for px in row.as_chunks_mut::<3>().0.iter_mut() {
                px[0] = (px[0] + line_delta).clamp(0.0, 255.0);
                px[1] = (px[1] + line_delta).clamp(0.0, 255.0);
                px[2] = (px[2] + line_delta).clamp(0.0, 255.0);
            }
        }
    }

    (usm_strength, hdr_shadow_boost)
}

// ===========================================================================
// Flatbed Scanner Lid Edge Bar & CCD Dust Streaks
// ===========================================================================

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ScannerArtifactParams {
    pub edge_mask: u8,
    pub edge_width_px: u32,
    pub ccd_lines: u32,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_scanner_artifacts(
    buf: &mut [f32],
    w: u32,
    h: u32,
    rng: &mut ChaCha8Rng,
    s: f32,
    enabled: bool,
    xerox_heavy: bool,
    avail_margins: [u32; 4],
) -> ScannerArtifactParams {
    if !enabled || w < 32 || h < 32 {
        return ScannerArtifactParams::default();
    }
    let (wsz, hsz) = (w as usize, h as usize);
    let min_d = w.min(h) as f32;
    let bar_w = ((min_d * rng.gen_range(0.005..0.016)).round() as usize).clamp(4, 28);
    let dark_lvl = if xerox_heavy {
        rng.gen_range(12.0..28.0)
    } else {
        rng.gen_range(22.0..48.0)
    };

    let n_edges = if rng.gen::<f32>() < 0.55 { 2 } else { 1 };
    let mut edge_mask = 0u8;
    let choices = [1u8, 4, 2, 8];
    for _ in 0..n_edges {
        edge_mask |= choices[rng.gen_range(0..4)];
    }

    let blend_edge = |buf: &mut [f32], idx: usize, dist: usize, bw: usize| {
        let falloff = (bw / 3).max(2) as f32;
        let t = ((bw.saturating_sub(dist)) as f32 / falloff).clamp(0.0, 1.0);
        let a = t * t * (3.0 - 2.0 * t);
        for c in 0..3 {
            buf[idx + c] = buf[idx + c] * (1.0 - a) + dark_lvl * a;
        }
    };
    let mut applied_mask = 0u8;
    let mut max_applied_w = 0usize;
    if (edge_mask & 1) != 0 {
        let bw = bar_w.min(wsz).min(avail_margins[0] as usize);
        if bw > 0 {
            applied_mask |= 1;
            max_applied_w = max_applied_w.max(bw);
            for y in 0..hsz {
                for x in 0..bw {
                    blend_edge(buf, (y * wsz + x) * 3, x, bw);
                }
            }
        }
    }
    if (edge_mask & 2) != 0 {
        let bw = bar_w.min(wsz).min(avail_margins[2] as usize);
        if bw > 0 {
            applied_mask |= 2;
            max_applied_w = max_applied_w.max(bw);
            for y in 0..hsz {
                for d in 0..bw {
                    blend_edge(buf, (y * wsz + (wsz - 1 - d)) * 3, d, bw);
                }
            }
        }
    }
    if (edge_mask & 4) != 0 {
        let bw = bar_w.min(hsz).min(avail_margins[1] as usize);
        if bw > 0 {
            applied_mask |= 4;
            max_applied_w = max_applied_w.max(bw);
            for y in 0..bw {
                for x in 0..wsz {
                    blend_edge(buf, (y * wsz + x) * 3, y, bw);
                }
            }
        }
    }
    if (edge_mask & 8) != 0 {
        let bw = bar_w.min(hsz).min(avail_margins[3] as usize);
        if bw > 0 {
            applied_mask |= 8;
            max_applied_w = max_applied_w.max(bw);
            for d in 0..bw {
                let y = hsz - 1 - d;
                for x in 0..wsz {
                    blend_edge(buf, (y * wsz + x) * 3, d, bw);
                }
            }
        }
    }

    let ccd_lines = if rng.gen::<f32>() < (if xerox_heavy { 0.85 } else { 0.60 }) {
        rng.gen_range(1..=2)
    } else {
        0
    };
    for _ in 0..ccd_lines {
        let lo = bar_w.min(wsz.saturating_sub(2));
        let hi = (wsz.saturating_sub(lo)).max(lo + 1);
        let x0 = rng.gen_range(lo..hi);
        let line_w = if rng.gen::<f32>() < 0.65 {
            1usize
        } else {
            2usize
        };
        let bright = rng.gen::<f32>() < 0.45;
        let mag = if bright {
            rng.gen_range(16.0..34.0) * (0.5 + 0.5 * s)
        } else {
            -rng.gen_range(20.0..48.0) * (0.5 + 0.5 * s)
        };
        for y in 0..hsz {
            for dx in 0..line_w {
                let x = (x0 + dx).min(wsz - 1);
                let j = (y * wsz + x) * 3;
                let k = if dx == 0 { 1.0 } else { 0.55 };
                for c in 0..3 {
                    buf[j + c] = (buf[j + c] + mag * k).clamp(0.0, 255.0);
                }
            }
        }
    }
    ScannerArtifactParams {
        edge_mask: applied_mask,
        edge_width_px: max_applied_w as u32,
        ccd_lines,
    }
}

// ===========================================================================
// Procedural Desk LUT, Exact 2-Quad Output SDF, Holes, Music-Stand Ledge & Edge Occluder
// ===========================================================================

#[inline]
pub(crate) fn hash2_u32(ix: i32, iy: i32, seed: u32) -> f32 {
    let mut h =
        seed ^ (ix.wrapping_mul(374_761_393) as u32) ^ (iy.wrapping_mul(668_265_263) as u32);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    (h & 0x00FF_FFFF) as f32 / 16_777_215.0
}

pub(crate) struct DeskLut {
    grid: Vec<f32>,
}

impl DeskLut {
    pub(crate) fn new(seed: u32) -> Self {
        let mut grid = vec![0.0f32; 256 * 256];
        for iy in 0..256 {
            for ix in 0..256 {
                grid[iy * 256 + ix] = hash2_u32(ix as i32, iy as i32, seed);
            }
        }
        Self { grid }
    }

    #[inline(always)]
    pub(crate) fn sample(&self, x: f32, y: f32) -> f32 {
        let ix = x.floor() as i32;
        let iy = y.floor() as i32;
        let fx = x - ix as f32;
        let fy = y - iy as f32;
        let u = fx * fx * (3.0 - 2.0 * fx);
        let v = fy * fy * (3.0 - 2.0 * fy);
        let x0 = (ix & 255) as usize;
        let x1 = ((ix + 1) & 255) as usize;
        let y0 = ((iy & 255) as usize) << 8;
        let y1 = (((iy + 1) & 255) as usize) << 8;
        let top = self.grid[y0 | x0] * (1.0 - u) + self.grid[y0 | x1] * u;
        let bot = self.grid[y1 | x0] * (1.0 - u) + self.grid[y1 | x1] * u;
        top * (1.0 - v) + bot * v
    }
}

/// All supported procedural desk/background surfaces (dark, neutral, light/bright,
/// metal music stands, woods, soft studio gradient, and fabric/carpet textures).
pub const DESK_SURFACES: &[&str] = &[
    "walnut",
    "oak",
    "granite_laminate",
    "slate",
    "cloth",
    "white_table",
    "off_white_linen",
    "light_gray_stand",
    "matte_black_stand",
    "warm_wood",
    "soft_gradient",
    "carpet_fabric",
];

/// Representative base RGB tone for a procedural desk/background surface.
/// Used for pre-blur out-of-bounds framing/rotation fill (preventing dark-halo
/// shortcuts on light backgrounds) and spiral-binding through-hole fill.
pub(crate) fn desk_base_rgb(surface: &str) -> [f32; 3] {
    match surface {
        "walnut" => [48.0, 34.0, 24.0],
        "oak" => [112.0, 84.0, 56.0],
        "granite_laminate" => [54.0, 56.0, 60.0],
        "slate" => [40.0, 44.0, 50.0],
        "cloth" => [54.0, 50.0, 46.0],
        "white_table" => [238.0, 236.0, 232.0],
        "off_white_linen" => [226.0, 221.0, 211.0],
        "light_gray_stand" => [178.0, 181.0, 186.0],
        "matte_black_stand" => [28.0, 29.0, 32.0],
        "warm_wood" => [164.0, 120.0, 78.0],
        "soft_gradient" => [156.0, 154.0, 150.0],
        "carpet_fabric" => [110.0, 106.0, 102.0],
        _ => crate::geometry::DESK_BG,
    }
}

#[inline]
pub(crate) fn desk_pixel_fast(
    lut: &DeskLut,
    surface: &str,
    x: f32,
    y: f32,
    wa_cos: f32,
    wa_sin: f32,
) -> [f32; 3] {
    match surface {
        "walnut" | "oak" | "warm_wood" => {
            let u = x * wa_cos + y * wa_sin;
            let v = -x * wa_sin + y * wa_cos;
            let warp =
                lut.sample(u * 0.008, v * 0.045) * 7.5 + lut.sample(u * 0.025, v * 0.12) * 2.2;
            let rings = (v * 0.11 + warp).sin() * 0.5 + 0.5;
            let pores = lut.sample(u * 0.035, v * 0.55);
            let seam = if (v.rem_euclid(420.0) - 2.0).abs() < 1.5 {
                0.72
            } else {
                1.0
            };
            let t = (0.58 * rings + 0.42 * pores) * seam;
            if surface == "warm_wood" {
                [136.0 + t * 56.0, 96.0 + t * 44.0, 58.0 + t * 34.0]
            } else if surface == "oak" {
                [86.0 + t * 52.0, 64.0 + t * 40.0, 42.0 + t * 28.0]
            } else {
                [30.0 + t * 34.0, 20.0 + t * 23.0, 14.0 + t * 15.0]
            }
        }
        "white_table" => {
            let mottle = lut.sample(x * 0.006, y * 0.006);
            let fine = lut.sample(x * 0.18, y * 0.18);
            let t = 0.72 * mottle + 0.28 * fine;
            [230.0 + t * 18.0, 228.0 + t * 18.0, 222.0 + t * 19.0]
        }
        "off_white_linen" => {
            let weave = ((x * 1.15).sin() * (y * 1.15).sin()) * 0.5 + 0.5;
            let macro_n = lut.sample(x * 0.015, y * 0.015);
            let t = 0.35 * weave + 0.65 * macro_n;
            [216.0 + t * 20.0, 210.0 + t * 20.0, 198.0 + t * 21.0]
        }
        "light_gray_stand" => {
            let u = x * wa_cos + y * wa_sin;
            let v = -x * wa_sin + y * wa_cos;
            let brushed = lut.sample(u * 0.015, v * 0.42);
            let macro_n = lut.sample(x * 0.008, y * 0.008);
            let base = 164.0 + 18.0 * macro_n + 14.0 * brushed;
            [base, base + 2.0, base + 5.0]
        }
        "matte_black_stand" => {
            let stipple = lut.sample(x * 0.48, y * 0.48);
            let macro_n = lut.sample(x * 0.012, y * 0.012);
            let base = 20.0 + 10.0 * macro_n + 9.0 * stipple;
            [base, base + 1.0, base + 3.0]
        }
        "soft_gradient" => {
            let u = x * wa_cos + y * wa_sin;
            let grad = (u * 0.0012).sin() * 0.5 + 0.5;
            let fine = lut.sample(x * 0.02, y * 0.02);
            let base = 120.0 + 72.0 * grad + 12.0 * fine;
            [base + 2.0, base, base - 3.0]
        }
        "carpet_fabric" => {
            let tuft = lut.sample(x * 0.32, y * 0.32);
            let micro = lut.sample(x * 0.85, y * 0.85);
            let macro_n = lut.sample(x * 0.018, y * 0.018);
            let t = 0.40 * tuft + 0.30 * micro + 0.30 * macro_n;
            [86.0 + t * 48.0, 82.0 + t * 46.0, 78.0 + t * 44.0]
        }
        "granite_laminate" => {
            let macro_n = lut.sample(x * 0.03, y * 0.03);
            let spec = lut.sample(x * 0.45, y * 0.45);
            let fleck = if spec > 0.84 {
                26.0
            } else if spec < 0.14 {
                -16.0
            } else {
                0.0
            };
            let base = 36.0 + macro_n * 24.0 + fleck;
            [base, base + 1.5, base + 4.0]
        }
        "cloth" => {
            let weave = ((x * 0.9).sin() * (y * 0.9).sin()) * 0.5 + 0.5;
            let t = 0.45 * weave + 0.55 * lut.sample(x * 0.03, y * 0.03);
            [42.0 + t * 22.0, 38.0 + t * 20.0, 34.0 + t * 18.0]
        }
        _ => {
            let t = 0.65 * lut.sample(x * 0.04, y * 0.04) + 0.35 * lut.sample(x * 0.25, y * 0.25);
            [28.0 + t * 20.0, 31.0 + t * 21.0, 36.0 + t * 23.0]
        }
    }
}

const TAG_LOCALIZED_GLARE: u64 = 0x5637_4C4F_4347_4C52;

/// Measure central interior `[15%..85%] x [15%..85%]` luminance `(p02, p90)` via a fast 256-bin histogram.
pub(crate) fn interior_luma_p02_p90(buf: &[f32], w: u32, h: u32) -> (f32, f32) {
    let wu = w as usize;
    let hu = h as usize;
    if wu == 0 || hu == 0 || buf.len() < wu * hu * 3 {
        return (0.0, 255.0);
    }
    let x0 = (wu * 15) / 100;
    let x1 = ((wu * 85) / 100).max(x0 + 1).min(wu);
    let y0 = (hu * 15) / 100;
    let y1 = ((hu * 85) / 100).max(y0 + 1).min(hu);
    let mut hist = [0u32; 256];
    let mut total = 0u32;
    for y in y0..y1 {
        let row = y * wu * 3;
        for x in x0..x1 {
            let i = row + x * 3;
            let luma = (0.299 * buf[i] + 0.587 * buf[i + 1] + 0.114 * buf[i + 2]).clamp(0.0, 255.0);
            hist[luma.round() as usize] += 1;
            total += 1;
        }
    }
    if total == 0 {
        return (0.0, 255.0);
    }
    let target_02 = ((total as f32) * 0.02).ceil() as u32;
    let target_90 = ((total as f32) * 0.90).ceil() as u32;
    let mut acc = 0u32;
    let mut p02 = 0.0f32;
    let mut p90 = 255.0f32;
    let mut got_02 = false;
    for (bin, &cnt) in hist.iter().enumerate() {
        acc += cnt;
        if !got_02 && acc >= target_02 {
            p02 = bin as f32;
            got_02 = true;
        }
        if acc >= target_90 {
            p90 = bin as f32;
            break;
        }
    }
    // Measure sparse / thin-nib ink (< 2% area) via p25 of pixels darker than (p90 - 20),
    // falling back to p02 only when no darker ink exists.
    let ink_thresh = p90 - 20.0;
    let dark_total: u32 = hist
        .iter()
        .enumerate()
        .filter(|&(bin, _)| (bin as f32) < ink_thresh)
        .map(|(_, &cnt)| cnt)
        .sum();
    let ink_luma = if dark_total > 0 {
        let target_dark_25 = ((dark_total as f32) * 0.25).ceil().max(1.0) as u32;
        let mut dark_acc = 0u32;
        let mut p25_dark = p02;
        for (bin, &cnt) in hist.iter().enumerate() {
            if (bin as f32) >= ink_thresh {
                break;
            }
            dark_acc += cnt;
            if dark_acc >= target_dark_25 {
                p25_dark = bin as f32;
                break;
            }
        }
        p25_dark
    } else {
        p02
    };
    (ink_luma, p90)
}

/// Sampled parameters for the optional plastic sheet-protector / glossy thermal
/// diagonal specular sheen band or localized diagonal specular glare streak.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct SheenParams {
    pub strength: f32,
    pub angle_rad: f32,
    pub pos: f32,
    pub width_frac: f32,
    pub localized: bool,
    pub along_pos: f32,
    pub along_half_len: f32,
}

impl SheenParams {
    pub(crate) fn sample(rng: &mut ChaCha8Rng, s: f32, enabled: bool, thermal: bool) -> Self {
        if !enabled || s < 0.4 {
            return Self::default();
        }
        let prob = if thermal { 0.45 } else { 0.28 };
        if rng.gen::<f32>() >= prob {
            return Self::default();
        }
        let deg = if rng.gen::<f32>() < 0.5 {
            rng.gen_range(20.0..70.0f32)
        } else {
            rng.gen_range(110.0..160.0f32)
        };
        Self {
            strength: s * if thermal {
                rng.gen_range(0.09..0.18)
            } else {
                rng.gen_range(0.18..0.38)
            },
            angle_rad: deg.to_radians(),
            pos: rng.gen_range(0.25..0.75),
            width_frac: if thermal {
                rng.gen_range(0.14..0.24)
            } else {
                rng.gen_range(0.06..0.13)
            },
            localized: false,
            along_pos: 0.5,
            along_half_len: 1.0,
        }
    }

    pub(crate) fn sample_with_localized(
        rng: &mut ChaCha8Rng,
        file_seed: u64,
        s: f32,
        enabled: bool,
        thermal: bool,
        localized_prob: f32,
    ) -> Self {
        if !enabled {
            return Self::default();
        }
        let fallback = Self::sample(rng, s, enabled, thermal);
        if localized_prob > 0.0 && s > 0.15 {
            let mut l_rng = ChaCha8Rng::seed_from_u64(file_seed ^ TAG_LOCALIZED_GLARE);
            if l_rng.gen::<f32>() < localized_prob.clamp(0.0, 1.0) {
                let deg = if l_rng.gen::<f32>() < 0.5 {
                    l_rng.gen_range(18.0..68.0f32)
                } else {
                    l_rng.gen_range(112.0..162.0f32)
                };
                return Self {
                    strength: (s * l_rng.gen_range(0.36..0.60)).clamp(0.22, 0.38),
                    angle_rad: deg.to_radians(),
                    pos: l_rng.gen_range(0.22..0.78),
                    width_frac: l_rng.gen_range(0.032..0.065),
                    localized: true,
                    along_pos: l_rng.gen_range(0.24..0.76),
                    along_half_len: l_rng.gen_range(0.14..0.22),
                };
            }
        }
        fallback
    }

    #[inline]
    pub(crate) fn prepare(&self, wf: f32, hf: f32) -> SheenEval {
        let min_d = wf.min(hf).max(1.0);
        let (nx, ny) = (self.angle_rad.cos(), self.angle_rad.sin());
        SheenEval {
            strength: self.strength,
            nx,
            ny,
            tx: -ny,
            ty: nx,
            half_w: wf * 0.5,
            half_h: hf * 0.5,
            off: (self.pos - 0.5) * min_d,
            inv_min_d: 1.0 / min_d,
            inv_band_w: 1.0 / (self.width_frac * min_d).max(4.0),
            localized: self.localized,
            along_off: self.along_pos - 0.5,
            inv_along_len: 1.0 / self.along_half_len.max(0.08),
        }
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn eval(&self, x: f32, y: f32, wf: f32, hf: f32) -> f32 {
        self.prepare(wf, hf).eval(x, y)
    }
}

/// Precomputed per-image sheen evaluator (hoists `cos`/`sin`/reciprocals and
/// early-rejects `|d / band_w| > 3.5` before `exp()`/`cos()`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct SheenEval {
    strength: f32,
    nx: f32,
    ny: f32,
    tx: f32,
    ty: f32,
    half_w: f32,
    half_h: f32,
    off: f32,
    inv_min_d: f32,
    inv_band_w: f32,
    localized: bool,
    along_off: f32,
    inv_along_len: f32,
}

impl SheenEval {
    #[inline]
    pub(crate) fn eval(&self, x: f32, y: f32) -> f32 {
        if self.strength <= 0.0 {
            return 0.0;
        }
        let cx = x - self.half_w;
        let cy = y - self.half_h;
        let d_norm = (cx * self.nx + cy * self.ny - self.off) * self.inv_band_w;
        if d_norm.abs() > 3.5 {
            return 0.0;
        }
        let along = (cx * self.tx + cy * self.ty) * self.inv_min_d;
        let mod_along = if self.localized {
            let a_norm = (along - self.along_off) * self.inv_along_len;
            if a_norm.abs() > 3.2 {
                return 0.0;
            }
            let gauss_along = (-(a_norm * a_norm)).exp();
            gauss_along * (0.86 + 0.14 * (along * 7.0).cos())
        } else {
            0.72 + 0.28 * (along * 3.5).cos()
        };
        let gauss = (-(d_norm * d_norm)).exp();
        self.strength * gauss * mod_along
    }
}

/// Margin-safe fingertip or metal binder-clip edge occluder.
#[derive(Debug, Clone, Copy)]
pub(crate) struct EdgeOccluder {
    pub kind: &'static str,
    pub edge: u8,
    pub along_frac: f32,
    pub pen_px: f32,
    pub half_w_px: f32,
    pub tilt_rad: f32,
    pub skin_idx: u8,
}

impl Default for EdgeOccluder {
    fn default() -> Self {
        Self {
            kind: "none",
            edge: 0,
            along_frac: 0.5,
            pen_px: 0.0,
            half_w_px: 0.0,
            tilt_rad: 0.0,
            skin_idx: 0,
        }
    }
}

impl EdgeOccluder {
    pub(crate) fn sample(rng: &mut ChaCha8Rng, params: &DegradeParams, enabled: bool) -> Self {
        if !enabled || params.strength < 0.25 || rng.gen::<f32>() >= 0.22 * params.strength {
            return Self::default();
        }
        let kind = if rng.gen::<f32>() < 0.60 {
            "finger"
        } else {
            "binder_clip"
        };
        let rctx = ReprojectContext::new(params);
        let min_d = rctx.w0.min(rctx.h0).max(1) as f32;
        let min_pen = (min_d * 0.012).max(10.0);
        let order: [u8; 3] = if kind == "finger" {
            [0, 2, 3]
        } else {
            [1, 0, 2]
        };
        let start = rng.gen_range(0..3);
        for k in 0..3 {
            let e = order[(start + k) % 3] as usize;
            let avail = params.frame_quiet_px[e]
                .saturating_sub(params.frame_cut_px[e])
                .saturating_sub(params.frame_safe_px) as f32;
            if avail >= min_pen {
                let want = min_d
                    * if kind == "finger" {
                        rng.gen_range(0.025..0.055)
                    } else {
                        rng.gen_range(0.018..0.038)
                    };
                let along_frac = rng.gen_range(0.18..0.82);
                let mut half_w_px = (want * rng.gen_range(0.55..0.85)).max(8.0);
                let tilt_rad: f32 = rng.gen_range(-0.28..0.28);
                let skin_idx = rng.gen_range(0..6);
                let sin_abs = tilt_rad.sin().abs();
                let overhang = half_w_px * sin_abs;
                let max_pen = avail - overhang;
                let pen_px = if max_pen >= min_pen {
                    want.min(max_pen)
                } else {
                    // Shrink half_w_px if needed so pen_px + hw * |sin(tilt)| <= avail.
                    let rem_for_overhang = (avail - min_pen).max(0.0);
                    if sin_abs > 1e-4 {
                        half_w_px = half_w_px.min(rem_for_overhang / sin_abs);
                    }
                    if half_w_px < 6.0 {
                        continue;
                    }
                    min_pen.min(avail - half_w_px * sin_abs)
                };
                if pen_px >= min_pen * 0.5 && pen_px + half_w_px * sin_abs <= avail + 1e-3 {
                    return Self {
                        kind,
                        edge: e as u8,
                        along_frac,
                        pen_px,
                        half_w_px,
                        tilt_rad,
                        skin_idx,
                    };
                }
            }
        }
        Self::default()
    }
}

/// Post-downscale pass (runs identically on CPU and GPU before tone-LUT + JPEG):
/// 1. Replaces out-of-page pixels using the exact 2-Quad Output SDF (`Q_out` ∩ `R_out`)
///    with a deterministic LUT-accelerated procedural desk surface (`walnut`, `oak`,
///    `granite_laminate`, `slate`, `cloth`) + crisp AO & directional contact drop-shadow.
/// 2. Renders continuous desk texture + inner paper-thickness shadow inside binder punch holes.
/// 3. Applies optional plastic sheet-protector / thermal-coating diagonal specular sheen.
/// 4. Applies optional margin-safe music-stand bottom metal ledge + upward occlusion shadow.
/// 5. Applies optional margin-safe fingertip or metal binder-clip edge occluder.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_desk_and_sheen(
    buf: &mut [f32],
    params: &DegradeParams,
    desk_surface: &str,
    sheen: &SheenParams,
    stand_ledge_px: u32,
    occluder: &EdgeOccluder,
    file_seed: u64,
) {
    let run_desk = desk_surface != "none";
    let run_sheen = sheen.strength > 0.0;
    let run_ledge = stand_ledge_px > 0;
    let run_occ = occluder.kind != "none";
    if !run_desk && !run_sheen && !run_ledge && !run_occ {
        return;
    }
    let w = params.width;
    let h = params.height;
    if w == 0 || h == 0 {
        return;
    }
    let wf = w as f32;
    let hf = h as f32;
    let ctx = ReprojectContext::new(params);
    let seed32 = (file_seed ^ (file_seed >> 32) ^ 0xA5A5_1234) as u32;
    let lut = if run_desk || run_ledge {
        Some(DeskLut::new(seed32))
    } else {
        None
    };
    let wood_ang = ((seed32 % 360) as f32).to_radians();
    let (wa_cos, wa_sin) = (wood_ang.cos(), wood_ang.sin());

    // Exact 2-Quad Output-Space SDF (100% parity with masks::OUT_OF_PAGE & detached corners).
    let (q_out, r_out) = ctx.visible_page_quads_out();
    let sdf_q = QuadSdf2D::from_cw_quad(q_out);
    let sdf_r = QuadSdf2D::from_cw_quad(r_out);

    let sh_th = (params.shadow_angle_deg as f64).to_radians();
    let (sh_dx, sh_dy) = (sh_th.cos(), sh_th.sin());
    let shadow_radius = (w.min(h) as f64 * 0.022).clamp(4.0, 32.0);

    if run_desk || run_sheen {
        let lut_ref = lut.as_ref();
        let sheen_ev = sheen.prepare(wf, hf);
        let shade_border_px = |buf: &mut [f32], x: u32, y: u32, fy: f64| {
            let fx = x as f64;
            let idx = ((y * w + x) * 3) as usize;

            let (dq, nq) = sdf_q.outside_dist_and_normal(fx, fy);
            let (dr, nr) = sdf_r.outside_dist_and_normal(fx, fy);
            let (dist_out, (ox, oy)) = if dq >= dr { (dq, nq) } else { (dr, nr) };

            if dist_out > 0.0 {
                if let Some(dl) = lut_ref {
                    if run_desk {
                        let mut tex =
                            desk_pixel_fast(dl, desk_surface, x as f32, y as f32, wa_cos, wa_sin);
                        let align = (ox * sh_dx + oy * sh_dy).clamp(-1.0, 1.0);
                        let dir_bias = (0.65 + 0.35 * align).max(0.25);
                        let eff_rad = shadow_radius * dir_bias;
                        let ao = 0.25 * (-dist_out / 3.0).exp();
                        let drop_sh = 0.55 * (-dist_out / eff_rad).exp();
                        let shadow_mul = (1.0 - (ao + drop_sh).min(0.72)) as f32;
                        tex[0] *= shadow_mul;
                        tex[1] *= shadow_mul;
                        tex[2] *= shadow_mul;
                        let a = (dist_out / 1.5).clamp(0.0, 1.0) as f32;
                        buf[idx] = buf[idx] * (1.0 - a) + tex[0] * a;
                        buf[idx + 1] = buf[idx + 1] * (1.0 - a) + tex[1] * a;
                        buf[idx + 2] = buf[idx + 2] * (1.0 - a) + tex[2] * a;
                    }
                }
            } else if run_sheen {
                let s_val = sheen_ev.eval(x as f32, y as f32);
                if s_val > 1e-4 {
                    let add = s_val * 255.0;
                    if sheen.localized {
                        buf[idx] = soft_highlight_rolloff(buf[idx] + add);
                        buf[idx + 1] = soft_highlight_rolloff(buf[idx + 1] + add);
                        buf[idx + 2] = soft_highlight_rolloff(buf[idx + 2] + add);
                    } else {
                        buf[idx] = (buf[idx] + add).clamp(0.0, 255.0);
                        buf[idx + 1] = (buf[idx + 1] + add).clamp(0.0, 255.0);
                        buf[idx + 2] = (buf[idx + 2] + add).clamp(0.0, 255.0);
                    }
                }
            }
        };

        for y in 0..h {
            let fy = y as f64;
            // Scanline convex-interval clipping for Q_out ∩ R_out:
            // shrink by 1 px on each side so every pixel in [in_lo, in_hi) is
            // strictly inside both quads (0 SDF calls, and skipped completely
            // when !run_sheen).
            let (in_lo, in_hi) =
                match (sdf_q.scanline_x_interval(fy), sdf_r.scanline_x_interval(fy)) {
                    (Some((ql, qr)), Some((rl, rr))) => {
                        let lo_f = ql.max(rl);
                        let hi_f = qr.min(rr);
                        if lo_f + 2.0 <= hi_f {
                            let lo = (lo_f.ceil() as i64 + 1).clamp(0, w as i64) as u32;
                            let hi = (hi_f.floor() as i64).clamp(0, w as i64) as u32;
                            if lo < hi {
                                (lo, hi)
                            } else {
                                (w, w)
                            }
                        } else {
                            (w, w)
                        }
                    }
                    _ => (w, w),
                };

            for x in 0..in_lo {
                shade_border_px(buf, x, y, fy);
            }
            if run_sheen && in_lo < in_hi {
                let yf = y as f32;
                let row_base = (y * w) as usize * 3;
                for x in in_lo..in_hi {
                    let s_val = sheen_ev.eval(x as f32, yf);
                    if s_val > 1e-4 {
                        let add = s_val * 255.0;
                        let idx = row_base + (x as usize) * 3;
                        if sheen.localized {
                            buf[idx] = soft_highlight_rolloff(buf[idx] + add);
                            buf[idx + 1] = soft_highlight_rolloff(buf[idx + 1] + add);
                            buf[idx + 2] = soft_highlight_rolloff(buf[idx + 2] + add);
                        } else {
                            buf[idx] = (buf[idx] + add).clamp(0.0, 255.0);
                            buf[idx + 1] = (buf[idx + 1] + add).clamp(0.0, 255.0);
                            buf[idx + 2] = (buf[idx + 2] + add).clamp(0.0, 255.0);
                        }
                    }
                }
            }
            for x in in_hi..w {
                shade_border_px(buf, x, y, fy);
            }
        }
    }

    // Depth-shadowed desk-through binder punch hole (ROI bbox only).
    if let Some(ref dl) = lut {
        if run_desk && params.capture.enabled && params.capture.hole_radius > 0 {
            let (scale_x, scale_y) = if params.rot_scale_fused {
                (
                    if params.scale_x > 0.0 {
                        params.scale_x as f64
                    } else {
                        1.0
                    },
                    if params.scale_y > 0.0 {
                        params.scale_y as f64
                    } else {
                        1.0
                    },
                )
            } else {
                let (lw, lh) = ctx.lighting_dims();
                (w as f64 / lw.max(1) as f64, h as f64 / lh.max(1) as f64)
            };
            let (hx, hy) = if params.rot_scale_fused && ctx.rot_active {
                let (cx0, cy0) = (ctx.fw as f64 / 2.0, ctx.fh as f64 / 2.0);
                let (cx1, cy1) = (ctx.w_rot as f64 / 2.0, ctx.h_rot as f64 / 2.0);
                let u = params.capture.hole_x as f64 - cx0;
                let v = params.capture.hole_y as f64 - cy0;
                let rx = cx1 + u * ctx.cst - v * ctx.snt;
                let ry = cy1 + u * ctx.snt + v * ctx.cst;
                (rx * scale_x, ry * scale_y)
            } else {
                (
                    params.capture.hole_x as f64 * scale_x,
                    params.capture.hole_y as f64 * scale_y,
                )
            };
            let r_out = (params.capture.hole_radius as f64 * 0.5 * (scale_x + scale_y)).max(2.0);
            let pad = (r_out + 3.0).ceil() as i32;
            let x0_i = (hx as i32 - pad).max(0);
            let x1_i = (hx as i32 + pad).min(w as i32 - 1);
            let y0_i = (hy as i32 - pad).max(0);
            let y1_i = (hy as i32 + pad).min(h as i32 - 1);
            if x0_i <= x1_i && y0_i <= y1_i {
                let (x0, x1) = (x0_i as u32, x1_i as u32);
                let (y0, y1) = (y0_i as u32, y1_i as u32);
                let sh_off = 0.28 * r_out;
                for y in y0..=y1 {
                    let dy = y as f64 - hy;
                    for x in x0..=x1 {
                        let dx = x as f64 - hx;
                        let d = dx.hypot(dy);
                        let idx = ((y * w + x) * 3) as usize;
                        if d <= r_out + 1.2 {
                            let mut tex = desk_pixel_fast(
                                dl,
                                desk_surface,
                                x as f32,
                                y as f32,
                                wa_cos,
                                wa_sin,
                            );
                            // Inner paper-thickness crescent shadow offset along shadow direction.
                            let ds = (dx - sh_dx * sh_off).hypot(dy - sh_dy * sh_off);
                            let inner_sh = if ds > r_out * 0.78 {
                                0.46
                            } else {
                                0.64 + 0.22 * (1.0 - ds / r_out).clamp(0.0, 1.0)
                            };
                            tex[0] *= inner_sh as f32;
                            tex[1] *= inner_sh as f32;
                            tex[2] *= inner_sh as f32;
                            let aa = ((r_out + 0.6 - d) / 1.2).clamp(0.0, 1.0) as f32;
                            buf[idx] = buf[idx] * (1.0 - aa) + tex[0] * aa;
                            buf[idx + 1] = buf[idx + 1] * (1.0 - aa) + tex[1] * aa;
                            buf[idx + 2] = buf[idx + 2] * (1.0 - aa) + tex[2] * aa;
                        } else if d <= r_out + 2.5 {
                            let inv_d = 1.0 / d.max(1e-4);
                            let align = -(dx * inv_d * sh_dx + dy * inv_d * sh_dy);
                            let rim_delta = if align > 0.0 {
                                20.0 * align as f32
                            } else {
                                -14.0 * (-align) as f32
                            };
                            for c in 0..3 {
                                buf[idx + c] = (buf[idx + c] + rim_delta).clamp(0.0, 255.0);
                            }
                        }
                    }
                }
            }
        }
    }

    // Optional margin-safe music-stand bottom metal ledge + upward cast shadow.
    if run_ledge && stand_ledge_px < h {
        let y_ledge = h - stand_ledge_px;
        let sh_h = (w.min(h) as f32 * 0.016).clamp(8.0, 28.0);
        let y_sh0 = y_ledge.saturating_sub(sh_h.ceil() as u32);
        for y in y_sh0..y_ledge {
            let d = (y_ledge - y) as f32;
            let m = 1.0 - 0.42 * (-d / (sh_h * 0.42)).exp();
            let row = (y * w) as usize * 3;
            for x in 0..w as usize {
                let i = row + x * 3;
                buf[i] *= m;
                buf[i + 1] *= m;
                buf[i + 2] *= m;
            }
        }
        let dl = lut.as_ref();
        for y in y_ledge..h {
            let d_top = y - y_ledge;
            let bevel = if d_top < 3 {
                26.0 * (1.0 - d_top as f32 / 3.0)
            } else {
                0.0
            };
            let row = (y * w) as usize * 3;
            for x in 0..w as usize {
                let tex = dl
                    .map(|l| l.sample(x as f32 * 0.35, y as f32 * 0.35) * 10.0)
                    .unwrap_or(5.0);
                let i = row + x * 3;
                buf[i] = (22.0 + tex + bevel).clamp(0.0, 255.0);
                buf[i + 1] = (23.0 + tex + bevel).clamp(0.0, 255.0);
                buf[i + 2] = (27.0 + tex + bevel).clamp(0.0, 255.0);
            }
        }
    }

    // Optional margin-safe fingertip or metal binder-clip edge occluder.
    if run_occ {
        render_edge_occluder(buf, w, h, &ctx, occluder, sh_dx as f32, sh_dy as f32, None);
    }
}

/// Render or mask-stamp the margin-safe fingertip / metal binder-clip edge occluder.
#[allow(clippy::too_many_arguments)]
fn render_edge_occluder(
    mut buf: &mut [f32],
    w: u32,
    h: u32,
    ctx: &ReprojectContext<'_>,
    occ: &EdgeOccluder,
    sh_dx: f32,
    sh_dy: f32,
    mut art_mask: Option<&mut [u16]>,
) {
    if occ.kind == "none" || occ.pen_px <= 0.0 {
        return;
    }
    let w0 = ctx.w0 as f64;
    let h0 = ctx.h0 as f64;
    let af = occ.along_frac as f64;
    let pen = occ.pen_px as f64;
    // Anchor on the page edge and inward normal in persp space.
    let (ex, ey, in_x, in_y) = match occ.edge {
        0 => (0.0, af * h0, 1.0, 0.0),
        1 => (af * w0, 0.0, 0.0, 1.0),
        2 => (w0, af * h0, -1.0, 0.0),
        _ => (af * w0, h0, 0.0, -1.0),
    };
    let (ox0, oy0) = ctx.persp_to_output(ex, ey);
    let (ox1, oy1) = ctx.persp_to_output(ex + in_x * pen, ey + in_y * pen);
    let vx = (ox1 - ox0) as f32;
    let vy = (oy1 - oy0) as f32;
    let len_out = vx.hypot(vy).max(4.0);
    let (nx, ny) = (vx / len_out, vy / len_out);
    let (tx, ty) = (-ny, nx);
    let scale = (len_out / occ.pen_px.max(1.0)).clamp(0.2, 2.0);
    let hw = (occ.half_w_px * scale).max(6.0);
    let outer_ext = len_out * 1.4 + 24.0;
    let pad = (outer_ext.max(hw * 2.0) + 16.0).ceil() as i32;

    if w == 0 || h == 0 {
        return;
    }
    let cx = ox0 as f32;
    let cy = oy0 as f32;
    let x0_i = (cx as i32 - pad).max(0);
    let x1_i = (cx as i32 + pad).min(w as i32 - 1);
    let y0_i = (cy as i32 - pad).max(0);
    let y1_i = (cy as i32 + pad).min(h as i32 - 1);
    if x0_i > x1_i || y0_i > y1_i {
        return;
    }
    let x0 = x0_i as u32;
    let x1 = x1_i.max(0) as u32;
    let y0 = y0_i as u32;
    let y1 = y1_i.max(0) as u32;

    const SKINS: [[f32; 3]; 6] = [
        [224.0, 182.0, 152.0],
        [205.0, 158.0, 126.0],
        [182.0, 134.0, 102.0],
        [152.0, 106.0, 78.0],
        [118.0, 78.0, 56.0],
        [86.0, 56.0, 42.0],
    ];
    let skin = SKINS[occ.skin_idx as usize % 6];
    let (ca, sa) = (occ.tilt_rad.cos(), occ.tilt_rad.sin());
    let is_finger = occ.kind == "finger";
    let bit = if is_finger {
        artifact_bits::FINGER
    } else {
        artifact_bits::BINDER_CLIP
    };

    for y in y0..=y1 {
        let dy = y as f32 - cy;
        for x in x0..=x1 {
            let dx = x as f32 - cx;
            // Local coords: u along inward normal (<= len_out), v tangent to edge.
            let u0 = dx * nx + dy * ny;
            let v0 = dx * tx + dy * ty;
            let u = u0 * ca + v0 * sa;
            let v = -u0 * sa + v0 * ca;
            if u > len_out + 12.0 || u < -outer_ext || v.abs() > hw * 2.2 {
                continue;
            }
            let pix = (y * w + x) as usize;
            let idx = pix * 3;
            if is_finger {
                // Soft-focus thumb/finger capsule from u = -outer_ext .. len_out.
                let tip_u = len_out - hw * 0.75;
                let du = (u - tip_u).max(0.0);
                let dist = (du / (hw * 0.75)).hypot(v / hw);
                let feather = 0.16;
                let alpha = ((1.0 + feather - dist) / (2.0 * feather)).clamp(0.0, 1.0);
                if let Some(ref mut am) = art_mask {
                    if alpha > 0.25 && pix < am.len() {
                        am[pix] |= bit;
                    }
                    continue;
                }
                if alpha > 1e-3 {
                    let shade = 0.82 + 0.22 * (1.0 - (v / hw).powi(2)).max(0.0)
                        - 0.12 * ((nx * sh_dx + ny * sh_dy).clamp(-1.0, 1.0));
                    let nail = if u > tip_u - hw * 0.35 && dist < 0.78 {
                        0.18 * (1.0 - dist / 0.78)
                    } else {
                        0.0
                    };
                    for c in 0..3 {
                        let col = (skin[c] * shade + 245.0 * nail) / (1.0 + nail);
                        buf[idx + c] =
                            (buf[idx + c] * (1.0 - alpha) + col * alpha).clamp(0.0, 255.0);
                    }
                } else if dist < 1.38 {
                    let sh = 1.0 - 0.32 * (1.0 - (dist - 1.0) / 0.38).clamp(0.0, 1.0);
                    for c in 0..3 {
                        buf[idx + c] *= sh;
                    }
                }
            } else {
                // Black spring-steel binder clip jaw (u in -hw*0.4 .. len_out).
                let t_u = (u / len_out.max(1.0)).clamp(0.0, 1.0);
                let half_jaw = hw * (1.0 - 0.14 * t_u);
                let in_jaw = u >= -hw * 0.45 && u <= len_out && v.abs() <= half_jaw;
                if let Some(ref mut am) = art_mask {
                    if in_jaw && pix < am.len() {
                        am[pix] |= bit;
                    }
                    continue;
                }
                if in_jaw {
                    let ridge = (-((u - len_out * 0.85) / 2.2).powi(2)).exp() * 48.0;
                    let base = 22.0 + 10.0 * (1.0 - (v / half_jaw).powi(2)).max(0.0) + ridge;
                    buf[idx] = base.clamp(0.0, 255.0);
                    buf[idx + 1] = (base + 1.0).clamp(0.0, 255.0);
                    buf[idx + 2] = (base + 4.0).clamp(0.0, 255.0);
                } else if u > len_out && u <= len_out + 6.0 && v.abs() <= half_jaw + 3.0 {
                    let sh = 1.0 - 0.36 * (1.0 - (u - len_out) / 6.0);
                    for c in 0..3 {
                        buf[idx + c] *= sh;
                    }
                }
            }
        }
    }
    let _ = &mut buf;
}

/// Stamp sheet-protector sheen (`GLARE`), music-stand ledge (`STAND_LEDGE`),
/// and fingertip / binder-clip (`FINGER` / `BINDER_CLIP`) into an output-space
/// artifact mask.
pub(crate) fn stamp_realism_masks(
    art: &mut [u16],
    params: &DegradeParams,
    sheen: &SheenParams,
    stand_ledge_px: u32,
    occluder: &EdgeOccluder,
) {
    let w = params.width;
    let h = params.height;
    if w == 0 || h == 0 {
        return;
    }
    if art.len() < (w as usize) * (h as usize) {
        return;
    }
    if sheen.strength > 0.0 {
        let sheen_ev = sheen.prepare(w as f32, h as f32);
        for y in 0..h {
            let yf = y as f32;
            for x in 0..w {
                let idx = (y * w + x) as usize;
                if (art[idx] & artifact_bits::OUT_OF_PAGE) == 0
                    && sheen_ev.eval(x as f32, yf) > 0.04
                {
                    art[idx] |= artifact_bits::GLARE;
                }
            }
        }
    }
    if stand_ledge_px > 0 && stand_ledge_px < h {
        let y0 = h - stand_ledge_px;
        for y in y0..h {
            let row = (y * w) as usize;
            for x in 0..w as usize {
                art[row + x] |= artifact_bits::STAND_LEDGE;
            }
        }
    }
    if occluder.kind != "none" {
        let ctx = ReprojectContext::new(params);
        let mut dummy = [];
        render_edge_occluder(&mut dummy, w, h, &ctx, occluder, 0.0, 0.0, Some(art));
    }
}

// ===========================================================================
// Wave 5: V6 Crossing Wire-Stand Arms, V3 Structured Shadows & Dual-CCT Split
// ===========================================================================

const TAG_WIRE_ARMS: u64 = 0x5636_5749_5245_4152;
const TAG_STRUCTURED_SHADOW: u64 = 0x5636_5354_5253_4844;
const TAG_DUAL_CCT: u64 = 0x5636_4455_414C_4343;

/// `V6` — Render 1–2 thin metallic music-stand wire page-holder arms (`<= 0.35 sp` wide,
/// `G3`-safe) extending inward from the page edges.
/// Returns the number of wire arms rendered (`0`, `1`, or `2`).
pub fn apply_crossing_wire_arms(
    buf: &mut [f32],
    w: u32,
    h: u32,
    file_seed: u64,
    strength: f32,
    prob: f32,
) -> u32 {
    if prob <= 0.0
        || strength <= 0.05
        || w < 32
        || h < 32
        || buf.len() < (w as usize) * (h as usize) * 3
    {
        return 0;
    }
    let mut rng = ChaCha8Rng::seed_from_u64(file_seed ^ TAG_WIRE_ARMS);
    if rng.gen::<f32>() >= prob.clamp(0.0, 1.0) {
        return 0;
    }
    let wf = w as f32;
    let hf = h as f32;
    // Standard sheet-music staff space ~1.2% of page height; hard cap wire width <= 0.35 sp (G3-safe).
    let sp = (hf * 0.012).clamp(4.0, 24.0);
    let max_wire_w = (sp * 0.35).max(1.0);
    let n_arms = rng.gen_range(1..=2u32);
    let dark_wire = rng.gen_bool(0.45);
    let metal_base = if dark_wire {
        [36.0f32, 38.0, 42.0]
    } else {
        [156.0f32, 162.0, 170.0]
    };

    for arm_idx in 0..n_arms {
        let half_w = (sp * rng.gen_range(0.09..0.17))
            .min(max_wire_w * 0.5)
            .max(0.5);
        // Anchor on bottom or left/right edge and extend inward diagonally across lower/side staves.
        let from_bottom = arm_idx == 0 && rng.gen_bool(0.55);
        let (x0, y0, x1, y1) = if from_bottom {
            let side_left = if n_arms == 2 {
                arm_idx == 0
            } else {
                rng.gen_bool(0.5)
            };
            let ax = if side_left {
                wf * rng.gen_range(0.18..0.36)
            } else {
                wf * rng.gen_range(0.64..0.82)
            };
            let ay = hf - 1.0;
            let len = hf * rng.gen_range(0.18..0.34);
            let tilt = rng.gen_range(-0.22..0.22f32);
            (
                ax,
                ay,
                (ax + len * tilt).clamp(0.0, wf - 1.0),
                (ay - len).max(0.0),
            )
        } else {
            let left_side = if n_arms == 2 {
                arm_idx == 0
            } else {
                rng.gen_bool(0.5)
            };
            let ax = if left_side { 0.0 } else { wf - 1.0 };
            let ay = hf * rng.gen_range(0.45..0.86);
            let len = wf * rng.gen_range(0.16..0.32);
            let dx = if left_side { len } else { -len };
            let dy = -len * rng.gen_range(0.10..0.35);
            (
                ax,
                ay,
                (ax + dx).clamp(0.0, wf - 1.0),
                (ay + dy).clamp(0.0, hf - 1.0),
            )
        };

        let vx = x1 - x0;
        let vy = y1 - y0;
        let len2 = (vx * vx + vy * vy).max(1.0);
        let pad = (half_w + 3.0).ceil() as i32;
        let min_x = (x0.min(x1).floor() as i32 - pad).max(0) as u32;
        let max_x = (x0.max(x1).ceil() as i32 + pad).min(w as i32 - 1) as u32;
        let min_y = (y0.min(y1).floor() as i32 - pad).max(0) as u32;
        let max_y = (y0.max(y1).ceil() as i32 + pad).min(h as i32 - 1) as u32;

        for y in min_y..=max_y {
            let fy = y as f32;
            for x in min_x..=max_x {
                let fx = x as f32;
                let t = (((fx - x0) * vx + (fy - y0) * vy) / len2).clamp(0.0, 1.0);
                let px = x0 + vx * t;
                let py = y0 + vy * t;
                let d = (fx - px).hypot(fy - py);
                let idx = ((y * w + x) * 3) as usize;
                if d <= half_w + 0.6 {
                    let aa = ((half_w + 0.6 - d) / 1.2).clamp(0.0, 1.0);
                    let spec = 1.0 + 0.38 * (1.0 - (d / half_w.max(0.5)).clamp(0.0, 1.0));
                    for c in 0..3 {
                        let wire_c = (metal_base[c] * spec).clamp(0.0, 255.0);
                        buf[idx + c] = (buf[idx + c] * (1.0 - aa) + wire_c * aa).clamp(0.0, 255.0);
                    }
                } else {
                    // Subtle soft cast shadow offset by (+1.5, +1.5) px.
                    let ds = ((fx - 1.5) - px).hypot((fy - 1.5) - py);
                    if ds <= half_w + 1.4 {
                        let sh = 1.0 - 0.24 * (1.0 - ds / (half_w + 1.4)).clamp(0.0, 1.0);
                        for c in 0..3 {
                            buf[idx + c] *= sh;
                        }
                    }
                }
            }
        }
    }
    n_arms
}

/// `V3` — Apply structured shadows (`venetian_blinds`, `stand_silhouette`, or `dual_umbra`),
/// strictly preserving `>= 10%` residual ink contrast (shadow multiplier floored at `>= 0.22`).
/// Returns `(kind, shadow_strength)`.
pub fn apply_structured_shadow(
    buf: &mut [f32],
    w: u32,
    h: u32,
    file_seed: u64,
    strength: f32,
    prob: f32,
) -> (String, f32) {
    if prob <= 0.0
        || strength <= 0.05
        || w < 16
        || h < 16
        || buf.len() < (w as usize) * (h as usize) * 3
    {
        return ("none".to_string(), 0.0);
    }
    let mut rng = ChaCha8Rng::seed_from_u64(file_seed ^ TAG_STRUCTURED_SHADOW);
    if rng.gen::<f32>() >= prob.clamp(0.0, 1.0) {
        return ("none".to_string(), 0.0);
    }
    let kinds = ["venetian_blinds", "stand_silhouette", "dual_umbra"];
    let kind = kinds[rng.gen_range(0..kinds.len())];
    // Cap max attenuation at 0.72 so multiplier m >= 0.28 >> 0.10 (guaranteed >= 10% residual contrast).
    let sh_str = (rng.gen_range(0.28..0.68f32) * strength.clamp(0.45, 1.0)).clamp(0.15, 0.72);
    let wf = w as f32;
    let hf = h as f32;
    let inv_wf = 1.0 / wf.max(1.0);
    let inv_hf = 1.0 / hf.max(1.0);

    match kind {
        "venetian_blinds" => {
            let cycles = rng.gen_range(5.0..13.0f32);
            let ang = rng.gen_range(-28.0..28.0f32).to_radians();
            let (ca, sa) = (ang.cos(), ang.sin());
            let phase = rng.gen_range(0.0..std::f32::consts::TAU);
            let duty = rng.gen_range(0.35..0.55f32);
            for y in 0..h {
                let vn = y as f32 * inv_hf;
                let row = (y * w) as usize * 3;
                for x in 0..w {
                    let un = x as f32 * inv_wf;
                    let proj = (un * sa + vn * ca) * cycles * std::f32::consts::TAU + phase;
                    // Smooth square-like slat shadow with soft penumbra.
                    let slat = (proj.sin() * 2.4 + (duty - 0.5) * 2.0).clamp(-1.0, 1.0) * 0.5 + 0.5;
                    let m = (1.0 - sh_str * slat).clamp(0.22, 1.0);
                    let cool = 1.0 + 0.05 * sh_str * slat;
                    let i = row + (x as usize) * 3;
                    buf[i] = (buf[i] * m * (1.0 - 0.03 * sh_str * slat)).clamp(0.0, 255.0);
                    buf[i + 1] = (buf[i + 1] * m).clamp(0.0, 255.0);
                    buf[i + 2] = (buf[i + 2] * m * cool).clamp(0.0, 255.0);
                }
            }
        }
        "stand_silhouette" => {
            let cx = rng.gen_range(0.20..0.80f32);
            let cy = rng.gen_range(0.55..0.95f32);
            let hw = rng.gen_range(0.18..0.38f32);
            let hh = rng.gen_range(0.16..0.35f32);
            let pen = rng.gen_range(0.03..0.08f32);
            let tilt = rng.gen_range(-0.35..0.35f32);
            let (ct, st) = (tilt.cos(), tilt.sin());
            for y in 0..h {
                let vn = y as f32 * inv_hf;
                let row = (y * w) as usize * 3;
                for x in 0..w {
                    let un = x as f32 * inv_wf;
                    let dx = un - cx;
                    let dy = vn - cy;
                    let lx = dx * ct + dy * st;
                    let ly = -dx * st + dy * ct;
                    // Tapered music-stand / lamp-arm silhouette SDF.
                    let taper_hw = hw * (0.75 + 0.35 * ((ly / hh.max(0.05)) + 0.5).clamp(0.0, 1.0));
                    let qx = lx.abs() - taper_hw;
                    let qy = ly.abs() - hh;
                    let d = qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0);
                    let occ = 0.5 * (1.0 - (d / pen.max(1e-3)).clamp(-3.0, 3.0) / 3.0);
                    let occ_s = occ * occ * (3.0 - 2.0 * occ);
                    let m = (1.0 - sh_str * occ_s).clamp(0.22, 1.0);
                    let i = row + (x as usize) * 3;
                    buf[i] = (buf[i] * m * (1.0 - 0.03 * sh_str * occ_s)).clamp(0.0, 255.0);
                    buf[i + 1] = (buf[i + 1] * m).clamp(0.0, 255.0);
                    buf[i + 2] = (buf[i + 2] * m * (1.0 + 0.05 * sh_str * occ_s)).clamp(0.0, 255.0);
                }
            }
        }
        _ => {
            // "dual_umbra": two offset directional light shadows creating distinct penumbra + darker umbra.
            let ang1 = rng.gen_range(0.0..std::f32::consts::TAU);
            let ang2 = ang1 + rng.gen_range(0.45..1.25f32);
            let (dx1, dy1) = (ang1.cos(), ang1.sin());
            let (dx2, dy2) = (ang2.cos(), ang2.sin());
            let off1 = rng.gen_range(-0.18..0.22f32);
            let off2 = rng.gen_range(-0.18..0.22f32);
            let soft1 = rng.gen_range(0.04..0.12f32);
            let soft2 = rng.gen_range(0.04..0.12f32);
            for y in 0..h {
                let vn = y as f32 * inv_hf - 0.5;
                let row = (y * w) as usize * 3;
                for x in 0..w {
                    let un = x as f32 * inv_wf - 0.5;
                    let s1 = ((un * dx1 + vn * dy1 - off1) / soft1).clamp(-1.0, 1.0) * 0.5 + 0.5;
                    let s2 = ((un * dx2 + vn * dy2 - off2) / soft2).clamp(-1.0, 1.0) * 0.5 + 0.5;
                    let occ = 0.5 * (s1 + s2);
                    let m = (1.0 - sh_str * occ).clamp(0.22, 1.0);
                    let i = row + (x as usize) * 3;
                    buf[i] = (buf[i] * m * (1.0 - 0.02 * sh_str * occ)).clamp(0.0, 255.0);
                    buf[i + 1] = (buf[i + 1] * m).clamp(0.0, 255.0);
                    buf[i + 2] = (buf[i + 2] * m * (1.0 + 0.04 * sh_str * occ)).clamp(0.0, 255.0);
                }
            }
        }
    }

    (kind.to_string(), sh_str)
}

/// Approximate luminance-normalized RGB gains for a Planckian color temperature `kelvin ∈ [2400, 8000]`.
#[inline]
fn kelvin_to_rgb_gains(kelvin: f32) -> [f32; 3] {
    let t = (kelvin.clamp(2400.0, 8000.0)) / 100.0;
    let r = if t <= 66.0 {
        255.0
    } else {
        (329.698_73 * (t - 60.0).powf(-0.133_204_76)).clamp(0.0, 255.0)
    };
    let g = if t <= 66.0 {
        (99.470_8 * t.ln() - 161.119_57).clamp(0.0, 255.0)
    } else {
        (288.122_16 * (t - 60.0).powf(-0.075_514_85)).clamp(0.0, 255.0)
    };
    let b = if t >= 66.0 {
        255.0
    } else if t <= 19.0 {
        0.0
    } else {
        (138.517_73 * (t - 10.0).ln() - 305.044_8).clamp(0.0, 255.0)
    };
    let lum = (0.299 * r + 0.587 * g + 0.114 * b).max(1.0);
    [r / lum, g / lum, b / lum]
}

/// `V3` — Apply optional `2400K↔8000K` dual-CCT spatial lighting split (e.g., tungsten stand lamp
/// on one side and cool daylight/fluorescent window on the opposite side).
/// Returns `[k_warm, k_cool]` in Kelvin (`[0, 0]` when inactive).
pub fn apply_dual_cct_split(
    buf: &mut [f32],
    w: u32,
    h: u32,
    file_seed: u64,
    strength: f32,
    prob: f32,
) -> [u32; 2] {
    if prob <= 0.0
        || strength <= 0.05
        || w < 8
        || h < 8
        || buf.len() < (w as usize) * (h as usize) * 3
    {
        return [0, 0];
    }
    let mut rng = ChaCha8Rng::seed_from_u64(file_seed ^ TAG_DUAL_CCT);
    if rng.gen::<f32>() >= prob.clamp(0.0, 1.0) {
        return [0, 0];
    }
    let k_warm = rng.gen_range(2400..=3400u32);
    let k_cool = rng.gen_range(6800..=8000u32);
    let g_warm = kelvin_to_rgb_gains(k_warm as f32);
    let g_cool = kelvin_to_rgb_gains(k_cool as f32);
    let ang = rng.gen_range(0.0..std::f32::consts::TAU);
    let (dx, dy) = (ang.cos(), ang.sin());
    let blend = (0.32 + 0.36 * strength.clamp(0.0, 1.0)).clamp(0.25, 0.70);
    let inv_wf = 1.0 / (w as f32).max(1.0);
    let inv_hf = 1.0 / (h as f32).max(1.0);

    for y in 0..h {
        let vn = y as f32 * inv_hf - 0.5;
        let row = (y * w) as usize * 3;
        for x in 0..w {
            let un = x as f32 * inv_wf - 0.5;
            let t = ((un * dx + vn * dy) * 1.45 + 0.5).clamp(0.0, 1.0);
            let st = t * t * (3.0 - 2.0 * t);
            let i = row + (x as usize) * 3;
            for c in 0..3 {
                let g_raw = g_warm[c] * (1.0 - st) + g_cool[c] * st;
                let g_eff = 1.0 + blend * (g_raw - 1.0);
                buf[i + c] = (buf[i + c] * g_eff).clamp(0.0, 255.0);
            }
        }
    }
    [k_warm, k_cool]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{degrade_image, DegradeConfig, Degrader, DocumentProfile, MaskRequest};
    use image::{Rgb, RgbImage};
    use rand::SeedableRng;

    #[test]
    fn awb_gains_are_identity_when_zero_and_split_warm_cool_when_active() {
        let id = awb_channel_gains(10.0, 20.0, 50.0, 50.0, 141.0, 1.0, 0.0, 0.0);
        assert_eq!(id, [1.0, 1.0, 1.0]);
        let warm = awb_channel_gains(100.0, 50.0, 50.0, 50.0, 100.0, 1.0, 0.0, 0.5);
        let cool = awb_channel_gains(0.0, 50.0, 50.0, 50.0, 100.0, 1.0, 0.0, 0.5);
        assert!(warm[0] > warm[2], "warm side must boost R over B: {warm:?}");
        assert!(cool[2] > cool[0], "cool side must boost B over R: {cool:?}");
    }

    #[test]
    fn micro_relief_and_usm_hdr_are_deterministic_and_bounded() {
        let (w, h) = (64u32, 64u32);
        let mut base = vec![240.0f32; (w * h * 3) as usize];
        for y in 20..44 {
            for x in 16..48 {
                let i = ((y * w + x) * 3) as usize;
                base[i] = 20.0;
                base[i + 1] = 20.0;
                base[i + 2] = 20.0;
            }
        }
        let mut a = base.clone();
        let mut b = base.clone();
        let mut ra = ChaCha8Rng::seed_from_u64(19);
        let mut rb = ChaCha8Rng::seed_from_u64(19);
        let rcfg = RealismConfig::phone();
        let ctx = MicroReliefContext {
            file_seed: 19,
            strength: 0.7,
            rescale_k: 1.0,
            u0: 0.0,
            du_dx: 1.0 / w as f32,
            du_dy: 0.0,
            v0: 0.0,
            dv_dx: 0.0,
            dv_dy: 1.0 / h as f32,
            water_present: false,
            water_u: 0.5,
            water_v: 0.5,
            water_r: 0.2,
            water_amount: 0.0,
            paper_cockle: 0.5,
            paper_edge: 0.5,
            spine_active: false,
            spine_u: 0.5,
            spine_w: 0.05,
            svf_crumple: None,
        };
        let ca = apply_micro_relief_shading(&mut a, w, h, &mut ra, &rcfg, &ctx);
        let cb = apply_micro_relief_shading(&mut b, w, h, &mut rb, &rcfg, &ctx);
        assert_eq!(ca.crumple_strength, cb.crumple_strength);
        assert_eq!(a, b);
        assert!(ca.crumple_strength > 0.0 && a != base);

        let (ua, ha) = apply_usm_hdr(
            &mut a,
            w,
            h,
            &mut ra,
            0.7,
            true,
            ScannerMtfProfile::PhoneOptics,
            42,
        );
        let (ub, hb) = apply_usm_hdr(
            &mut b,
            w,
            h,
            &mut rb,
            0.7,
            true,
            ScannerMtfProfile::PhoneOptics,
            42,
        );
        assert_eq!((ua, ha), (ub, hb));
        assert_eq!(a, b);
        assert!(ua > 0.0 && ha > 0.0);
        assert!(a.iter().all(|&v| (0.0..=255.0).contains(&v)));
    }

    #[test]
    fn wave2_and_wave3_profiles_calibrate_realism_params() {
        let mut img = RgbImage::from_pixel(96, 96, Rgb([250, 250, 248]));
        for y in 24..72 {
            for x in 24..72 {
                img.put_pixel(x, y, Rgb([20, 20, 20]));
            }
        }
        // OfficeScan disables camera/desk/crumple/USM/sheen/phone_shadow/tone_curve.
        let scan = Degrader::builder()
            .profile(DocumentProfile::OfficeScan)
            .backend(crate::BackendPreference::Cpu)
            .build()
            .unwrap();
        let r_scan = scan.degrade_image(&img, 42).unwrap();
        assert_eq!(r_scan.params.awb_warm_cool_strength, 0.0);
        assert_eq!(r_scan.params.usm_strength, 0.0);
        assert_eq!(r_scan.params.desk_surface, "none");
        assert_eq!(r_scan.params.crumple_strength, 0.0);
        assert_eq!(r_scan.params.sheen_strength, 0.0);
        assert_eq!(r_scan.params.phone_shadow_strength, 0.0);
        assert_eq!(r_scan.params.tone_contrast, 0.0);

        // PhonePhoto enables AWB, USM, desk surface, crumple, tooth, tone curve, and occasional sheen/phone shadow.
        let mut saw_sheen = false;
        let mut saw_phone_shadow = false;
        let mut surfaces = std::collections::HashSet::new();
        for seed in 0..20u64 {
            let mut cfg = DegradeConfig::default().with_seed(seed).with_strength(0.75);
            cfg.masks = MaskRequest::all();
            let res = degrade_image(img.clone(), &cfg).unwrap();
            assert!(res.params.awb_warm_cool_strength > 0.0);
            assert!(res.params.usm_strength > 0.0);
            assert!(res.params.crumple_strength > 0.0);
            assert!(res.params.tone_contrast > 0.0);
            assert!(DESK_SURFACES.contains(&res.params.desk_surface.as_str()));
            surfaces.insert(res.params.desk_surface.clone());
            if res.params.phone_shadow_strength > 0.0 {
                saw_phone_shadow = true;
            }
            if res.params.sheen_strength > 0.0 {
                saw_sheen = true;
                let art = res.masks.unwrap().artifacts.unwrap();
                assert!(art.iter().any(|&b| (b & artifact_bits::GLARE) != 0));
            }
        }
        assert!(
            surfaces.len() >= 2,
            "expected multiple desk surfaces, got {surfaces:?}"
        );
        assert!(
            saw_sheen,
            "expected at least one sheet-protector sheen hit in 20 seeds"
        );
        assert!(
            saw_phone_shadow,
            "expected at least one handheld phone shadow hit in 20 seeds"
        );
    }

    #[test]
    fn crossing_wire_arms_is_thin_g3_safe_and_deterministic() {
        let (w, h) = (200u32, 260u32);
        let orig = vec![242.0f32; (w * h * 3) as usize];

        // prob = 0.0 is a strict no-op.
        let mut noop = orig.clone();
        assert_eq!(apply_crossing_wire_arms(&mut noop, w, h, 42, 0.7, 0.0), 0);
        assert_eq!(noop, orig);

        // prob = 1.0 renders 1..=2 thin metallic arms deterministically without obliterating page.
        let mut a = orig.clone();
        let mut b = orig.clone();
        let na = apply_crossing_wire_arms(&mut a, w, h, 17, 0.7, 1.0);
        let nb = apply_crossing_wire_arms(&mut b, w, h, 17, 0.7, 1.0);
        assert_eq!(na, nb);
        assert!((1..=2).contains(&na));
        assert_eq!(a, b);
        assert_ne!(a, orig);

        // Thin wire arms must modify only a small fraction (< 3%) of total page pixels (G3-safe).
        let changed = a
            .as_chunks::<3>()
            .0
            .iter()
            .zip(orig.as_chunks::<3>().0.iter())
            .filter(|(p, q)| (p[0] - q[0]).abs() > 1.0)
            .count();
        let frac = changed as f32 / (w * h) as f32;
        assert!(
            frac > 0.0005 && frac < 0.03,
            "wire arms coverage {frac:.4} out of G3-safe thin bounds"
        );
    }

    #[test]
    fn structured_shadow_covers_all_three_kinds_and_preserves_contrast() {
        let (w, h) = (96u32, 96u32);
        let mut base = vec![240.0f32; (w * h * 3) as usize];
        // Draw alternating dark ink stripes across the whole canvas.
        for y in (8..88).step_by(8) {
            for x in 8..88 {
                let i = ((y * w + x) * 3) as usize;
                base[i..i + 3].copy_from_slice(&[20.0, 20.0, 20.0]);
            }
        }
        let orig_contrast = 240.0 - 20.0;
        let mut kinds = std::collections::HashSet::new();
        for seed in 0..32u64 {
            let mut a = base.clone();
            let mut b = base.clone();
            let (ka, sa) = apply_structured_shadow(&mut a, w, h, seed, 0.9, 1.0);
            let (kb, sb) = apply_structured_shadow(&mut b, w, h, seed, 0.9, 1.0);
            assert_eq!(ka, kb);
            assert_eq!(sa, sb);
            assert_eq!(a, b);
            assert!(sa > 0.0);
            kinds.insert(ka);

            // Check residual ink-vs-paper contrast everywhere is strictly >= 10% of original.
            for y in (8..88).step_by(8) {
                for x in (8..88).step_by(8) {
                    let i_ink = ((y * w + x) * 3) as usize;
                    let i_pap = (((y + 4) * w + x) * 3) as usize;
                    let l_ink = 0.299 * a[i_ink] + 0.587 * a[i_ink + 1] + 0.114 * a[i_ink + 2];
                    let l_pap = 0.299 * a[i_pap] + 0.587 * a[i_pap + 1] + 0.114 * a[i_pap + 2];
                    assert!(
                        (l_pap - l_ink) >= 0.10 * orig_contrast,
                        "seed {seed}: residual contrast {:.1} < 10% floor at ({x},{y})",
                        l_pap - l_ink
                    );
                }
            }
        }
        assert_eq!(
            kinds.len(),
            3,
            "expected all 3 structured shadow kinds, got {kinds:?}"
        );
    }

    #[test]
    fn dual_cct_split_is_deterministic_and_splits_warm_and_cool_sides() {
        let (w, h) = (64u32, 64u32);
        let base = vec![200.0f32; (w * h * 3) as usize];

        let mut noop = base.clone();
        assert_eq!(apply_dual_cct_split(&mut noop, w, h, 42, 0.7, 0.0), [0, 0]);
        assert_eq!(noop, base);

        let mut a = base.clone();
        let mut b = base.clone();
        let ka = apply_dual_cct_split(&mut a, w, h, 29, 0.8, 1.0);
        let kb = apply_dual_cct_split(&mut b, w, h, 29, 0.8, 1.0);
        assert_eq!(ka, kb);
        assert_eq!(a, b);
        assert!(
            (2400..=3400).contains(&ka[0]),
            "warm CCT out of range: {ka:?}"
        );
        assert!(
            (6800..=8000).contains(&ka[1]),
            "cool CCT out of range: {ka:?}"
        );

        // Must exhibit both a warm region (R > B) and a cool region (B > R).
        let has_warm = a.as_chunks::<3>().0.iter().any(|p| p[0] > p[2] + 5.0);
        let has_cool = a.as_chunks::<3>().0.iter().any(|p| p[2] > p[0] + 2.0);
        assert!(
            has_warm && has_cool,
            "expected both warm and cool sides in dual-CCT split"
        );
    }

    #[test]
    fn interior_luma_measures_sparse_thin_nib_ink_and_still_guards_faint_ink() {
        let (w, h) = (100u32, 100u32);
        // 1. Sparse thin-nib dark ink (< 1% area): ~0.7% pixels at luma=20 on paper=245.
        let mut sparse = vec![245.0f32; (w * h * 3) as usize];
        for x in 20..70 {
            let idx = (50 * w as usize + x) * 3;
            sparse[idx..idx + 3].copy_from_slice(&[20.0, 20.0, 20.0]);
        }
        let (ink_sparse, p90_sparse) = interior_luma_p02_p90(&sparse, w, h);
        assert!(
            (p90_sparse - ink_sparse) > 180.0,
            "sparse thin-nib ink contrast mismeasured: ink={ink_sparse}, p90={p90_sparse}"
        );

        // 2. Genuinely faint low-contrast ink: ink=195 on paper=232 (contrast=37 < 70).
        let mut faint = vec![232.0f32; (w * h * 3) as usize];
        for y in (20..80).step_by(6) {
            for x in 20..80 {
                let idx = (y * w as usize + x) * 3;
                faint[idx..idx + 3].copy_from_slice(&[195.0, 195.0, 195.0]);
            }
        }
        let (ink_faint, p90_faint) = interior_luma_p02_p90(&faint, w, h);
        assert!(
            (p90_faint - ink_faint) < 70.0,
            "faint ink contrast should stay guarded (<70): ink={ink_faint}, p90={p90_faint}"
        );

        // 3. Ultra-faint ink (< 20 delta): falls back to p02 cleanly.
        let mut ultra = vec![240.0f32; (w * h * 3) as usize];
        for y in 30..60 {
            for x in 30..60 {
                let idx = (y * w as usize + x) * 3;
                ultra[idx..idx + 3].copy_from_slice(&[228.0, 228.0, 228.0]);
            }
        }
        let (ink_ultra, p90_ultra) = interior_luma_p02_p90(&ultra, w, h);
        assert!((ink_ultra - 228.0).abs() <= 1.0);
        assert!((p90_ultra - 240.0).abs() <= 1.0);
    }

    #[test]
    fn sheen_sample_with_localized_falls_back_to_regular_sheen_and_caps_streak() {
        let mut regular_hits = 0usize;
        let mut localized_hits = 0usize;
        for seed in 0..300u64 {
            let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x51EE_0001);
            let sh = SheenParams::sample_with_localized(&mut rng, seed, 0.85, true, false, 0.18);
            if sh.localized {
                localized_hits += 1;
                assert!(sh.strength >= 0.20 && sh.strength <= 0.38);
                assert!(sh.width_frac <= 0.065);
                assert!(sh.along_half_len <= 0.22);
            } else if sh.strength > 0.0 {
                regular_hits += 1;
            }
        }
        assert!(localized_hits > 0, "expected localized glare streak hits");
        assert!(
            regular_hits > 0,
            "expected regular sheet-protector sheen fallback on localized roll misses"
        );
    }

    #[test]
    fn sheen_sample_with_localized_consumes_rng_deterministically() {
        for seed in 0..32u64 {
            let mut r_off = ChaCha8Rng::seed_from_u64(seed ^ 0x9911_2233);
            let mut r_on = ChaCha8Rng::seed_from_u64(seed ^ 0x9911_2233);
            let sh_off =
                SheenParams::sample_with_localized(&mut r_off, seed, 0.85, true, false, 0.0);
            let sh_on = SheenParams::sample_with_localized(&mut r_on, seed, 0.85, true, false, 1.0);
            assert!(!sh_off.localized);
            assert!(sh_on.localized);
            assert_eq!(r_off.gen::<u64>(), r_on.gen::<u64>());
        }
    }

    #[test]
    fn render_edge_occluder_negative_and_oob_coords_do_not_panic() {
        let mut params = crate::DegradeParams {
            width: 80,
            height: 80,
            orig_width: 80,
            orig_height: 80,
            src_width: 80,
            src_height: 80,
            rot_scale_fused: true,
            scale_x: 1.0,
            scale_y: 1.0,
            frame_mode: "tight".to_string(),
            // Shift edge 0 far negative (-500 px) in output coordinates.
            frame_cut_px: [500, 500, 0, 0],
            ..Default::default()
        };
        let ctx = ReprojectContext::new(&params);
        let mut buf = vec![240.0f32; 80 * 80 * 3];
        let mut art = vec![0u16; 80 * 80];
        let occ = EdgeOccluder {
            kind: "finger",
            edge: 0,
            along_frac: 0.5,
            pen_px: 12.0,
            half_w_px: 8.0,
            tilt_rad: 0.0,
            skin_idx: 0,
        };
        render_edge_occluder(&mut buf, 80, 80, &ctx, &occ, 0.0, 0.0, Some(&mut art));
        assert!(art.iter().all(|&v| v == 0));

        // Also verify edge 2 far beyond right/bottom boundary (> w, h) does not panic.
        params.frame_cut_px = [0, 0, 0, 0];
        params.frame_mode = "inset".to_string();
        params.frame_pad_px = [500, 500, 0, 0];
        let ctx2 = ReprojectContext::new(&params);
        let occ2 = EdgeOccluder { edge: 2, ..occ };
        render_edge_occluder(&mut buf, 80, 80, &ctx2, &occ2, 0.0, 0.0, Some(&mut art));
        assert!(art.iter().all(|&v| v == 0));
    }

    #[test]
    fn apply_desk_and_sheen_guards_zero_dims_and_offscreen_binder_hole() {
        let mut params = crate::DegradeParams {
            width: 0,
            height: 0,
            ..Default::default()
        };
        let sheen = SheenParams::default();
        let occ = EdgeOccluder::default();
        let mut empty = Vec::new();
        apply_desk_and_sheen(&mut empty, &params, "walnut", &sheen, 0, &occ, 7);

        // Offscreen binder hole (rotated far negative) must not wrap i32 -> u32 and panic.
        params.width = 64;
        params.height = 64;
        params.orig_width = 64;
        params.orig_height = 64;
        params.src_width = 64;
        params.src_height = 64;
        params.rot_scale_fused = true;
        params.rotation_deg = 25.0;
        params.scale_x = 0.5;
        params.scale_y = 0.5;
        params.frame_mode = "tight".to_string();
        params.frame_cut_px = [100, 100, 0, 0];
        params.capture.enabled = true;
        params.capture.hole_radius = 4;
        params.capture.hole_x = 0;
        params.capture.hole_y = 0;
        let mut buf = vec![240.0f32; 64 * 64 * 3];
        apply_desk_and_sheen(&mut buf, &params, "walnut", &sheen, 0, &occ, 7);
        assert!(buf.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn fused_binder_hole_radius_uses_output_scale_not_rotated_width_ratio() {
        // Tall page rotated 45 deg: w_rot / fw is ~2.83x, while actual output scale is 0.5x.
        // r_out must be hole_radius * 0.5 = 5.0 px, NOT inflated by w_rot / fw (~14 px).
        let (fw, fh) = (100u32, 300u32);
        let mut params = crate::DegradeParams {
            orig_width: fw,
            orig_height: fh,
            src_width: fw,
            src_height: fh,
            rot_scale_fused: true,
            rotation_deg: 45.0,
            scale_x: 0.5,
            scale_y: 0.5,
            frame_mode: "tight".to_string(),
            ..Default::default()
        };
        let (w_rot, h_rot) = {
            let ctx = ReprojectContext::new(&params);
            (ctx.w_rot, ctx.h_rot)
        };
        let out_w = ((w_rot as f32) * params.scale_x).round() as u32;
        let out_h = ((h_rot as f32) * params.scale_y).round() as u32;
        params.width = out_w;
        params.height = out_h;
        params.capture.enabled = true;
        params.capture.hole_radius = 10;
        params.capture.hole_x = fw / 2;
        params.capture.hole_y = fh / 2;

        let mut buf = vec![245.0f32; (out_w * out_h * 3) as usize];
        let sheen = SheenParams::default();
        let occ = EdgeOccluder::default();
        apply_desk_and_sheen(&mut buf, &params, "walnut", &sheen, 0, &occ, 11);

        // Center of rotated page maps to center of output canvas.
        let cx = (w_rot as f64 * 0.5 * params.scale_x as f64).round() as u32;
        let cy = (h_rot as f64 * 0.5 * params.scale_y as f64).round() as u32;
        let center_px =
            &buf[((cy * out_w + cx) * 3) as usize..((cy * out_w + cx) * 3) as usize + 3];
        assert!(
            center_px[0] < 200.0,
            "hole center should be filled with dark walnut desk, got {center_px:?}"
        );
        // At dx = 10 px from center (> r_out=5 + 2.5, < old inflated r_out=~14), paper must remain untouched.
        let far_x = cx + 10;
        let far_px =
            &buf[((cy * out_w + far_x) * 3) as usize..((cy * out_w + far_x) * 3) as usize + 3];
        assert_eq!(
            far_px,
            &[245.0, 245.0, 245.0],
            "pixel at dx=10 must stay untouched paper when r_out=5.0"
        );
    }
}
