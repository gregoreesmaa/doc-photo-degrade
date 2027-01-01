//! High-level ergonomic builder API, domain document profiles, and structured
//! error type for `doc-photo-degrade`.
//!
//! # Example
//!
//! ```no_run
//! use doc_photo_degrade::degrader::{Degrader, DocumentProfile};
//! use doc_photo_degrade::BackendPreference;
//!
//! let degrader = Degrader::builder()
//!     .seed(42)
//!     .profile(DocumentProfile::PhonePhoto)
//!     .strength(0.6)
//!     .backend(BackendPreference::Auto)
//!     .build()?;
//!
//! let img = image::RgbImage::from_pixel(128, 128, image::Rgb([255, 255, 255]));
//! let result = degrader.degrade_image(&img, 42)?;
//! # Ok::<(), doc_photo_degrade::degrader::DegradeError>(())
//! ```

use std::fmt;
use std::str::FromStr;
use std::sync::atomic::{AtomicUsize, Ordering};

use image::RgbImage;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::banks::PaperWeaveProfile;
use crate::geometry::CornerDetachConfig;
use crate::paper::{PaperStock, PulpInclusionConfig};
use crate::realism::ScannerMtfProfile;
use crate::{
    BackendPreference, DegradeConfig, DegradeResult, MaskRequest, Preset, RealismConfig,
    StageToggles,
};

#[cfg(feature = "gpu")]
use crate::gpu_backend::Gpu;

/// Golden-ratio 64-bit hash increment used to derive independent per-item seeds
/// in [`Degrader::degrade_batch`].
const GOLDEN_RATIO_U64: u64 = 0x9E37_79B9_7F4A_7C15;

/// Structured error type returned by [`DegraderBuilder::build`] and
/// [`Degrader`] operations.
#[derive(Debug)]
#[non_exhaustive]
pub enum DegradeError {
    /// A configuration field failed validation.
    InvalidConfig { field: &'static str, detail: String },
    /// Input image had zero width or zero height.
    EmptyImage,
    /// WGPU adapter/device initialization failed when GPU execution was required.
    GpuInit(String),
    /// An error occurred during image degradation.
    Processing(String),
    /// An I/O error occurred while reading or writing files.
    Io(std::io::Error),
}

impl fmt::Display for DegradeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DegradeError::InvalidConfig { field, detail } => {
                write!(f, "invalid config for `{field}`: {detail}")
            }
            DegradeError::EmptyImage => write!(f, "input image is empty (width or height is 0)"),
            DegradeError::GpuInit(msg) => write!(f, "GPU initialization failed: {msg}"),
            DegradeError::Processing(msg) => write!(f, "degradation failed: {msg}"),
            DegradeError::Io(err) => write!(f, "I/O error: {err}"),
        }
    }
}

impl std::error::Error for DegradeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            DegradeError::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for DegradeError {
    fn from(err: std::io::Error) -> Self {
        DegradeError::Io(err)
    }
}

/// Domain-specific document degradation profiles.
///
/// Each profile configures [`DegradeConfig`] (`strength`, [`StageToggles`],
/// `scale_min`, and `jpeg_quality`) to match the optical and physical
/// characteristics of a target document domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum DocumentProfile {
    /// Handheld smartphone photograph of a paper document (default).
    #[default]
    PhonePhoto,
    /// Aged archival manuscript with heavy paper aging, foxing, and ink wear.
    ArchivalManuscript,
    /// Thermal paper receipt with faded print, low contrast, and handheld capture.
    ThermalReceipt,
    /// Clean flatbed office scanner capture with mild wear and no camera optics.
    OfficeScan,
    /// High-contrast photocopy / Xerox output with toner wear and no chromatic aberration.
    PhotocopyXerox,
    /// Open-book capture emphasizing gutter bend, shadow, and perspective.
    BookGutterBend,
    /// Sheet music capture tuned to preserve fine notation topology.
    SheetMusic,
    /// Archival flatbed scanner capture: sharp uniform Gaussian PSF (`0.22..0.36`),
    /// subtle CCD edge-acutance USM (`0.14..0.22`, zero HDR shadow boost),
    /// subtle horizontal CCD scanline/laid-wire tooth, archival paper scale,
    /// flat geometry, zero tilt-shift / handheld micro-shake / perspective / glare.
    ArchivalFlatbedScan,
    /// Library overhead book-cradle scanner: mild book-cradle gutter bend,
    /// uniform PSF (`0.42..0.64`), mild overhead lighting, zero handheld micro-shake.
    LibraryOverhead,
    /// Camera-only phone-photo capture for already-aged real archival scans:
    /// skips paper yellowing, foxing, grain, and ink fade/bleed to avoid double-aging
    /// while applying full smartphone geometry, lighting, optics, and JPEG compression.
    CameraOnly,
}

impl DocumentProfile {
    /// All built-in document profiles.
    pub const ALL: &'static [DocumentProfile] = &[
        DocumentProfile::PhonePhoto,
        DocumentProfile::ArchivalManuscript,
        DocumentProfile::ThermalReceipt,
        DocumentProfile::OfficeScan,
        DocumentProfile::PhotocopyXerox,
        DocumentProfile::BookGutterBend,
        DocumentProfile::SheetMusic,
        DocumentProfile::ArchivalFlatbedScan,
        DocumentProfile::LibraryOverhead,
        DocumentProfile::CameraOnly,
    ];

    /// Parse a profile from its canonical name (or common alias), case-insensitively.
    pub fn from_str_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "phone-photo" | "phone_photo" | "phonephoto" | "phone" => {
                Some(DocumentProfile::PhonePhoto)
            }
            "archival-manuscript"
            | "archival_manuscript"
            | "archivalmanuscript"
            | "archival"
            | "manuscript" => Some(DocumentProfile::ArchivalManuscript),
            "thermal-receipt" | "thermal_receipt" | "thermalreceipt" | "receipt" | "thermal" => {
                Some(DocumentProfile::ThermalReceipt)
            }
            "office-scan" | "office_scan" | "officescan" | "scan" | "office" => {
                Some(DocumentProfile::OfficeScan)
            }
            "photocopy-xerox" | "photocopy_xerox" | "photocopyxerox" | "photocopy" | "xerox" => {
                Some(DocumentProfile::PhotocopyXerox)
            }
            "book-gutter-bend" | "book_gutter_bend" | "bookgutterbend" | "book-gutter"
            | "book_gutter" | "book" => Some(DocumentProfile::BookGutterBend),
            "sheet-music" | "sheet_music" | "sheetmusic" | "music" => {
                Some(DocumentProfile::SheetMusic)
            }
            "archival-flatbed-scan"
            | "archival_flatbed_scan"
            | "archivalflatbedscan"
            | "archival-flatbed"
            | "archival_flatbed"
            | "flatbed-archival" => Some(DocumentProfile::ArchivalFlatbedScan),
            "library-overhead" | "library_overhead" | "libraryoverhead" | "overhead-scan"
            | "overhead_scan" | "overhead" => Some(DocumentProfile::LibraryOverhead),
            "camera-only"
            | "camera_only"
            | "cameraonly"
            | "real-scan-phone-photo"
            | "real_scan_phone_photo"
            | "realscanphonephoto" => Some(DocumentProfile::CameraOnly),
            _ => None,
        }
    }

    /// Canonical kebab-case profile name.
    pub fn as_str(&self) -> &'static str {
        match self {
            DocumentProfile::PhonePhoto => "phone-photo",
            DocumentProfile::ArchivalManuscript => "archival-manuscript",
            DocumentProfile::ThermalReceipt => "thermal-receipt",
            DocumentProfile::OfficeScan => "office-scan",
            DocumentProfile::PhotocopyXerox => "photocopy-xerox",
            DocumentProfile::BookGutterBend => "book-gutter-bend",
            DocumentProfile::SheetMusic => "sheet-music",
            DocumentProfile::ArchivalFlatbedScan => "archival-flatbed-scan",
            DocumentProfile::LibraryOverhead => "library-overhead",
            DocumentProfile::CameraOnly => "camera-only",
        }
    }

    /// Apply this profile's defaults onto `cfg`, preserving `seed`, `max_width`,
    /// `train_width`, and `toggles.fast_banks`.
    pub fn apply_to_config(&self, cfg: &mut DegradeConfig) {
        let fast_banks = cfg.toggles.fast_banks;
        match self {
            DocumentProfile::PhonePhoto => {
                cfg.strength = 0.5;
                cfg.scale_min = 0.5;
                cfg.jpeg_quality = None;
                cfg.toggles = StageToggles::full();
                cfg.realism = RealismConfig {
                    min_base_jpeg_quality: Some(72),
                    defocus_tail_prob: 0.15,
                    ..RealismConfig::phone()
                };
                cfg.corner_detach = CornerDetachConfig::phone();
            }
            DocumentProfile::ArchivalManuscript => {
                cfg.strength = 0.75;
                cfg.scale_min = 0.65;
                cfg.jpeg_quality = None;
                cfg.toggles = StageToggles {
                    skip_grain: false,
                    skip_bend: false,
                    skip_rotation: false,
                    skip_chromatic: true,
                    skip_noise: false,
                    coarsen_ink: false,
                    coarsen_aging: false,
                    fast_banks,
                };
                cfg.realism = RealismConfig {
                    enable_usm: false,
                    enable_sheen: false,
                    enable_specular_bloom: false,
                    enable_double_jpeg: false,
                    paper_weave: PaperWeaveProfile::archival(),
                    pulp_inclusions: PulpInclusionConfig::archival(),
                    paper_stock: PaperStock::UncoatedRag,
                    allow_ink_spread: true,
                    archival_paper_scale: 1.0,
                    iron_gall_prob: 0.45,
                    enable_plate_mark: true,
                    defocus_tail_prob: 0.12,
                    ..RealismConfig::phone()
                };
                cfg.corner_detach = CornerDetachConfig::phone();
            }
            DocumentProfile::ThermalReceipt => {
                cfg.strength = 0.70;
                cfg.scale_min = 0.55;
                cfg.jpeg_quality = None;
                cfg.toggles = StageToggles {
                    skip_grain: false,
                    skip_bend: false,
                    skip_rotation: false,
                    skip_chromatic: false,
                    skip_noise: false,
                    coarsen_ink: false,
                    coarsen_aging: true,
                    fast_banks,
                };
                cfg.realism = RealismConfig {
                    enable_sheen: true,
                    enable_thermal_physics: true,
                    paper_weave: PaperWeaveProfile::smooth(),
                    pulp_inclusions: PulpInclusionConfig::thermal(),
                    paper_stock: PaperStock::ThermalReceipt,
                    allow_ink_spread: false,
                    archival_paper_scale: 0.0,
                    enable_cockle_relief: false,
                    enable_tooth_bump: false,
                    enable_plate_mark: false,
                    enable_gutter_emboss: false,
                    ..RealismConfig::phone()
                };
                cfg.corner_detach = CornerDetachConfig::phone();
            }
            DocumentProfile::OfficeScan => {
                cfg.strength = 0.20;
                cfg.scale_min = 0.85;
                cfg.jpeg_quality = Some(90);
                cfg.toggles = StageToggles {
                    skip_grain: false,
                    skip_bend: true,
                    skip_rotation: false,
                    skip_chromatic: true,
                    skip_noise: true,
                    coarsen_ink: true,
                    coarsen_aging: true,
                    fast_banks,
                };
                cfg.realism = RealismConfig::flat_scanner();
                cfg.corner_detach = CornerDetachConfig::disabled();
            }
            DocumentProfile::PhotocopyXerox => {
                cfg.strength = 0.65;
                cfg.scale_min = 0.75;
                cfg.jpeg_quality = None;
                cfg.toggles = StageToggles {
                    skip_grain: false,
                    skip_bend: true,
                    skip_rotation: false,
                    skip_chromatic: true,
                    skip_noise: false,
                    coarsen_ink: false,
                    coarsen_aging: true,
                    fast_banks,
                };
                cfg.realism = RealismConfig {
                    enable_drum_ghost: true,
                    enable_scanner_bar: true,
                    xerox_heavy: true,
                    flat_geometry: true,
                    paper_weave: PaperWeaveProfile::photocopy(),
                    pulp_inclusions: PulpInclusionConfig::photocopy(),
                    min_base_jpeg_quality: Some(72),
                    ..RealismConfig::flat_scanner()
                };
                cfg.corner_detach = CornerDetachConfig::disabled();
            }
            DocumentProfile::BookGutterBend => {
                cfg.strength = 0.60;
                cfg.scale_min = 0.60;
                cfg.jpeg_quality = None;
                cfg.toggles = StageToggles::full();
                cfg.realism = RealismConfig {
                    enable_sheen: false,
                    paper_weave: PaperWeaveProfile::book_gutter(),
                    pulp_inclusions: PulpInclusionConfig::book_gutter(),
                    paper_stock: PaperStock::PorousNewsprint,
                    allow_ink_spread: true,
                    archival_paper_scale: 0.75,
                    enable_gutter_emboss: true,
                    force_edge_gutter_spine: true,
                    min_base_jpeg_quality: Some(72),
                    ..RealismConfig::phone()
                };
                cfg.corner_detach = CornerDetachConfig::phone();
            }
            DocumentProfile::SheetMusic => {
                cfg.strength = 0.45;
                cfg.scale_min = 0.65;
                cfg.jpeg_quality = None;
                cfg.toggles = StageToggles {
                    skip_grain: false,
                    skip_bend: false,
                    skip_rotation: false,
                    skip_chromatic: false,
                    skip_noise: false,
                    coarsen_ink: true,
                    coarsen_aging: false,
                    fast_banks,
                };
                cfg.realism = RealismConfig {
                    paper_weave: PaperWeaveProfile::sheet_music(),
                    pulp_inclusions: PulpInclusionConfig::sheet_music(),
                    paper_stock: PaperStock::UncoatedRag,
                    allow_ink_spread: false,
                    archival_paper_scale: 0.65,
                    enable_plate_mark: true,
                    enable_stand_ledge: true,
                    spiral_prob: crate::capture::DEFAULT_SHEET_MUSIC_SPIRAL_PROB,
                    min_base_jpeg_quality: Some(72),
                    defocus_tail_prob: 0.14,
                    ..RealismConfig::phone()
                };
                cfg.corner_detach = CornerDetachConfig::phone();
            }
            DocumentProfile::ArchivalFlatbedScan => {
                cfg.strength = 0.55;
                cfg.scale_min = 0.80;
                cfg.jpeg_quality = None;
                cfg.toggles = StageToggles {
                    skip_grain: false,
                    skip_bend: true,
                    skip_rotation: false,
                    skip_chromatic: true,
                    skip_noise: false,
                    coarsen_ink: false,
                    coarsen_aging: false,
                    fast_banks,
                };
                cfg.realism = RealismConfig {
                    enable_usm: true,
                    enable_scanner_bar: true,
                    flat_geometry: true,
                    mtf_profile: ScannerMtfProfile::FlatbedArchivalSharp,
                    paper_weave: PaperWeaveProfile::archival(),
                    pulp_inclusions: PulpInclusionConfig::archival(),
                    paper_stock: PaperStock::UncoatedRag,
                    allow_ink_spread: true,
                    archival_paper_scale: 0.85,
                    iron_gall_prob: 0.35,
                    min_base_jpeg_quality: Some(80),
                    ..RealismConfig::flat_scanner()
                };
                cfg.corner_detach = CornerDetachConfig::disabled();
            }
            DocumentProfile::LibraryOverhead => {
                cfg.strength = 0.50;
                cfg.scale_min = 0.75;
                cfg.jpeg_quality = None;
                cfg.toggles = StageToggles {
                    skip_grain: false,
                    skip_bend: false,
                    skip_rotation: false,
                    skip_chromatic: true,
                    skip_noise: false,
                    coarsen_ink: false,
                    coarsen_aging: false,
                    fast_banks,
                };
                cfg.realism = RealismConfig {
                    enable_awb: false,
                    enable_usm: false,
                    enable_sheen: false,
                    enable_phone_shadow: false,
                    enable_radial_optics: false,
                    enable_specular_bloom: false,
                    enable_tone_curve: false,
                    enable_double_jpeg: false,
                    enable_edge_occluder: false,
                    enable_stand_ledge: false,
                    flat_geometry: false,
                    force_edge_gutter_spine: true,
                    max_rotation_deg: 2.5,
                    mtf_profile: ScannerMtfProfile::LibraryOverhead,
                    paper_weave: PaperWeaveProfile::archival(),
                    pulp_inclusions: PulpInclusionConfig::archival(),
                    paper_stock: PaperStock::UncoatedRag,
                    allow_ink_spread: true,
                    archival_paper_scale: 0.70,
                    iron_gall_prob: 0.25,
                    sticky_prob: 0.0,
                    min_base_jpeg_quality: Some(72),
                    ..RealismConfig::phone()
                };
                cfg.corner_detach = CornerDetachConfig::disabled();
            }
            DocumentProfile::CameraOnly => {
                cfg.strength = 0.45;
                cfg.scale_min = 0.65;
                cfg.jpeg_quality = None;
                cfg.toggles = StageToggles {
                    skip_grain: true,
                    skip_bend: false,
                    skip_rotation: false,
                    skip_chromatic: false,
                    skip_noise: false,
                    coarsen_ink: true,
                    coarsen_aging: true,
                    fast_banks,
                };
                cfg.realism = RealismConfig {
                    paper_weave: PaperWeaveProfile::smooth(),
                    pulp_inclusions: PulpInclusionConfig::disabled(),
                    paper_stock: PaperStock::None,
                    allow_ink_spread: false,
                    archival_paper_scale: 0.0,
                    iron_gall_prob: 0.0,
                    enable_ink_micro_tex: false,
                    enable_cockle_relief: false,
                    enable_tooth_bump: false,
                    enable_plate_mark: false,
                    enable_sheen: false,
                    skip_paper_aging: true,
                    skip_ink_degrade: true,
                    defocus_tail_prob: 0.18,
                    min_base_jpeg_quality: Some(72),
                    band_folder: crate::band_folder::BandFolderConfig {
                        enabled: true,
                        copier_border_prob: 0.18,
                        ..crate::band_folder::BandFolderConfig::disabled()
                    },
                    ..RealismConfig::phone()
                };
                cfg.corner_detach = CornerDetachConfig::phone();
            }
        }
        cfg.toggles.fast_banks = fast_banks;
        cfg.capture_profile = self.as_str().to_string();
    }
}

/// Isolated domain tag for deterministic per-file [`ProfileMix`] sampling
/// (never perturbs the main pipeline RNG stream).
const TAG_PROFILE_MIX: u64 = 0x5634_5052_4F46_4D58;

/// Multi-profile capture distribution sampled deterministically per file seed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ProfileMix {
    /// Fixed single [`DocumentProfile`] (default; preserves existing behavior bit-identically).
    #[default]
    Single,
    /// `VARIANCE.md` v4 deterministic per-file capture profile mix:
    /// - `65%` [`DocumentProfile::SheetMusic`] (stand-mounted / clean-ish music photo, `q >= 75` for `>= 94%` of pages)
    /// - `15%` [`DocumentProfile::PhonePhoto`] (handheld oblique/lighting)
    /// - `10%` [`DocumentProfile::PhotocopyXerox`] (high-contrast B&W xerox/scanner)
    /// - `10%` [`DocumentProfile::BookGutterBend`] (open book spine/gutter)
    ///
    /// Clamps `pencil_prob <= 0.12`, `highlighter_prob <= 0.10`,
    /// `low_jpeg_q_lt70_prob <= 0.06`, and enables margin-safe `spiral_binding`
    /// at `~12%` across portrait and landscape pages.
    VarianceV4,
    /// `VARIANCE.md` v5 / v6.4 deterministic per-file capture profile mix sampling all
    /// 6 clean-master profiles (never `CameraOnly`, which stays explicit via `--profile camera-only`):
    /// - `44%` [`DocumentProfile::SheetMusic`]
    /// - `14%` [`DocumentProfile::PhonePhoto`]
    /// - `10%` [`DocumentProfile::PhotocopyXerox`]
    /// - `10%` [`DocumentProfile::BookGutterBend`]
    /// - `11%` [`DocumentProfile::ArchivalFlatbedScan`]
    /// - `11%` [`DocumentProfile::LibraryOverhead`]
    ///
    /// Preserves all §4.3 caps (`pencil <= 0.12`, `highlighter <= 0.10`, `q < 70 <= 0.06`,
    /// `spiral_left >= 0.15`) and activates bounded `G7` `Φ` ink physics, `G5` crossing-safe
    /// stamps/pencil, `V6` thin wire-stand arms, `V10` viewer UI + diagonal geometric watermark,
    /// and `V3` structured shadows + dual-CCT split lighting.
    VarianceV5,
}

impl ProfileMix {
    /// Parse a profile mix from its canonical name (or common alias), case-insensitively.
    pub fn from_str_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "single" | "none" | "fixed" => Some(ProfileMix::Single),
            "variance_v4" | "variance-v4" | "variancev4" | "v4" => Some(ProfileMix::VarianceV4),
            "variance_v5" | "variance-v5" | "variancev5" | "v5" => Some(ProfileMix::VarianceV5),
            _ => None,
        }
    }

    /// Canonical snake_case profile-mix name.
    pub fn as_str(&self) -> &'static str {
        match self {
            ProfileMix::Single => "single",
            ProfileMix::VarianceV4 => "variance_v4",
            ProfileMix::VarianceV5 => "variance_v5",
        }
    }

    /// Deterministically sample a [`DocumentProfile`] for `file_seed`, or `None` for [`ProfileMix::Single`].
    pub fn sample_profile(&self, file_seed: u64) -> Option<DocumentProfile> {
        match self {
            ProfileMix::Single => None,
            ProfileMix::VarianceV4 => {
                let mut rng = ChaCha8Rng::seed_from_u64(file_seed ^ TAG_PROFILE_MIX);
                let r: f32 = rng.gen();
                Some(if r < 0.65 {
                    DocumentProfile::SheetMusic
                } else if r < 0.80 {
                    DocumentProfile::PhonePhoto
                } else if r < 0.90 {
                    DocumentProfile::PhotocopyXerox
                } else {
                    DocumentProfile::BookGutterBend
                })
            }
            ProfileMix::VarianceV5 => {
                let mut rng = ChaCha8Rng::seed_from_u64(file_seed ^ TAG_PROFILE_MIX);
                let r: f32 = rng.gen();
                Some(if r < 0.44 {
                    DocumentProfile::SheetMusic
                } else if r < 0.58 {
                    DocumentProfile::PhonePhoto
                } else if r < 0.68 {
                    DocumentProfile::PhotocopyXerox
                } else if r < 0.78 {
                    DocumentProfile::BookGutterBend
                } else if r < 0.89 {
                    DocumentProfile::ArchivalFlatbedScan
                } else {
                    DocumentProfile::LibraryOverhead
                })
            }
        }
    }

    /// Apply this profile mix for `file_seed` onto `cfg`, returning the sampled
    /// [`DocumentProfile`] when active. Preserves `seed`, `max_width`, `train_width`,
    /// `masks`, and `toggles.fast_banks`.
    pub fn apply_for_seed(
        &self,
        cfg: &mut DegradeConfig,
        file_seed: u64,
    ) -> Option<DocumentProfile> {
        let profile = self.sample_profile(file_seed)?;
        profile.apply_to_config(cfg);
        if matches!(self, ProfileMix::VarianceV4 | ProfileMix::VarianceV5) {
            cfg.realism.pencil_prob_cap = Some(0.12);
            cfg.realism.highlighter_prob_cap = Some(0.10);
            cfg.realism.min_base_jpeg_quality = Some(75);
            cfg.realism.whatsapp_jpeg_tail_prob = 0.04;
            // Activate VARIANCE.md v3 §4.3 real-world capture artifact defaults.
            cfg.realism.binding_sliver_stamp_prob = crate::variance_v3::TARGET_BINDING_SLIVER_STAMP;
            cfg.realism.mobile_scanner_prob = crate::variance_v3::TARGET_MOBILE_SCANNER;
            cfg.realism.archival_pdf_jbig2_prob = crate::variance_v3::TARGET_ARCHIVAL_PDF_JBIG2;
            cfg.realism.pwm_banding_prob = crate::variance_v3::TARGET_PWM_BANDING;
            if matches!(self, ProfileMix::VarianceV4) {
                // Raise spiral binding to 22% on non-BookGutterBend profiles (0% on BookGutterBend
                // so open-book gutter never collides with spiral coils; 65% left bias in capture.rs
                // + 10% binding_sliver_stamp hits spiral_left >= 15%).
                cfg.realism.spiral_prob = if matches!(profile, DocumentProfile::BookGutterBend) {
                    0.0
                } else {
                    0.22
                };
                // Decouple 12.5–26 deg oblique stand keystone (12%) from screen moiré (3%) and
                // widen max page rotation to +/-15 deg on non-flat phone/stand-photo profiles.
                if !cfg.realism.flat_geometry {
                    cfg.realism.oblique_keystone_prob = 0.12;
                    cfg.realism.screen_moire_prob = 0.03;
                    cfg.realism.max_rotation_deg = 15.0;
                }
            } else {
                // VarianceV5 (§4.2 / v6.4):
                // 0% spiral on BookGutterBend & LibraryOverhead; 30% on the remaining 79% of pages
                // (65% left bias + binding_sliver left hits => spiral_left >= 15%).
                cfg.realism.spiral_prob = if matches!(
                    profile,
                    DocumentProfile::BookGutterBend | DocumentProfile::LibraryOverhead
                ) {
                    0.0
                } else {
                    0.30
                };
                cfg.realism.viewer_ui_chrome_prob = crate::variance_v3::TARGET_VIEWER_UI_CHROME;
                cfg.realism.low_page_fill_prob = crate::variance_v3::TARGET_LOW_PAGE_FILL;
                if !cfg.realism.flat_geometry
                    && !matches!(profile, DocumentProfile::LibraryOverhead)
                {
                    cfg.realism.oblique_keystone_prob = 0.12;
                    cfg.realism.screen_moire_prob = 0.03;
                    cfg.realism.max_rotation_deg = 15.0;
                    cfg.realism.structured_shadow_prob = 0.14;
                    cfg.realism.dual_cct_split_prob = 0.15;
                    cfg.realism.defocus_tail_prob = match profile {
                        DocumentProfile::PhonePhoto => 0.15,
                        DocumentProfile::SheetMusic => 0.14,
                        _ => 0.12,
                    };
                }
                // G7 6-axis ink physics Φ (strictly bypassed whenever skip_ink_degrade == true).
                cfg.realism.phi_ink = crate::ink::PhiInkConfig::variance_v5();
                // G5 crossing-safe library stamps (30%) and staff-crossing pencil strokes (35%).
                cfg.realism.stamp_graze_prob = 0.30;
                cfg.realism.pencil_cross_staff_prob = 0.35;
                // V6 thin crossing wire-stand arms & localized diagonal specular glare streaks
                // on printed phone-photo draws (`SheetMusic` / `PhonePhoto`).
                if matches!(
                    profile,
                    DocumentProfile::SheetMusic | DocumentProfile::PhonePhoto
                ) {
                    cfg.realism.wire_stand_arms_prob = 0.12;
                    cfg.realism.localized_glare_streak_prob = 0.18;
                } else {
                    cfg.realism.wire_stand_arms_prob = 0.0;
                    cfg.realism.localized_glare_streak_prob = 0.0;
                };
                // V10 enhanced viewer UI + purely geometric diagonal translucent watermark.
                cfg.realism.viewer_ui_enhanced_v10 = true;
                cfg.realism.diagonal_watermark_prob = 0.08;
                // VARIANCE.md v6.5 / v7.0 Tier-1/Tier-2 physical band-folder & archival scan distractors.
                let mut bf = crate::band_folder::BandFolderConfig::variance_v70();
                if matches!(
                    profile,
                    DocumentProfile::BookGutterBend | DocumentProfile::LibraryOverhead
                ) {
                    bf.comb_punch_prob = 0.0;
                    bf.lyre_clip_prob = 0.0;
                    bf.stand_room_backdrop_prob = 0.0;
                    bf.book_block_edge_prob = 0.14;
                } else if matches!(
                    profile,
                    DocumentProfile::ArchivalFlatbedScan | DocumentProfile::PhotocopyXerox
                ) {
                    bf.comb_punch_prob = 0.17;
                    bf.lyre_clip_prob = 0.0;
                    bf.stand_room_backdrop_prob = 0.0;
                    bf.book_block_edge_prob = 0.08;
                } else {
                    bf.comb_punch_prob = 0.17;
                    bf.lyre_clip_prob = 0.08;
                    bf.stand_room_backdrop_prob = 0.10;
                    bf.book_block_edge_prob = 0.08;
                }
                cfg.realism.band_folder = bf;
            }
        }
        Some(profile)
    }
}

impl fmt::Display for ProfileMix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ProfileMix {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_str_name(s).ok_or_else(|| format!("unknown profile mix `{s}`"))
    }
}

impl fmt::Display for DocumentProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for DocumentProfile {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_str_name(s).ok_or_else(|| format!("unknown document profile `{s}`"))
    }
}

/// Explicit user overrides re-applied cleanly on top of any [`DocumentProfile`]
/// or per-seed [`ProfileMix`] selection, shared between [`Degrader`] and the CLI.
#[derive(Debug, Clone, Default)]
pub struct ConfigOverrides {
    pub strength: Option<f32>,
    pub scale_min: Option<f32>,
    pub jpeg_quality: Option<Option<u8>>,
    pub preset: Option<Preset>,
    pub toggles: Option<StageToggles>,
    pub reduced: bool,
    pub skip_grain: bool,
    pub skip_bend: bool,
    pub skip_rotation: bool,
    pub skip_chromatic: bool,
    pub skip_noise: bool,
    pub coarsen_ink: bool,
    pub coarsen_aging: bool,
    pub fast_banks: Option<bool>,
    pub corner_detach: Option<CornerDetachConfig>,
    pub corner_inset_prob: Option<f32>,
    pub paper_stock: Option<PaperStock>,
    pub realism: Option<RealismConfig>,
    pub variance_v3: bool,
    pub whatsapp_jpeg_tail_prob: Option<f32>,
    pub sticky_prob: Option<f32>,
    pub spiral_prob: Option<f32>,
    pub oblique_keystone_moire_prob: Option<f32>,
    pub mobile_scanner_prob: Option<f32>,
    pub archival_pdf_jbig2_prob: Option<f32>,
    pub pwm_banding_prob: Option<f32>,
    pub low_page_fill_prob: Option<f32>,
    pub viewer_ui_chrome_prob: Option<f32>,
    pub binding_sliver_stamp_prob: Option<f32>,
    pub band_folder: Option<crate::band_folder::BandFolderConfig>,
}

impl ConfigOverrides {
    /// Merge every explicitly set user override onto `cfg` without clobbering
    /// unset profile/mix defaults.
    pub fn apply_to(&self, cfg: &mut DegradeConfig) {
        if let Some(preset) = self.preset {
            let fb = cfg.toggles.fast_banks;
            *cfg = cfg.clone().with_preset(preset);
            cfg.toggles.fast_banks = fb;
        }
        if let Some(s) = self.strength {
            cfg.strength = s;
        }
        if let Some(sm) = self.scale_min {
            cfg.scale_min = sm;
        }
        if let Some(jq) = self.jpeg_quality {
            cfg.jpeg_quality = jq;
        }
        if self.reduced {
            let fb = cfg.toggles.fast_banks;
            cfg.toggles = StageToggles::reduced();
            cfg.toggles.fast_banks = fb;
        }
        if let Some(toggles) = self.toggles {
            cfg.toggles = toggles;
        }
        cfg.toggles.skip_grain |= self.skip_grain;
        cfg.toggles.skip_bend |= self.skip_bend;
        cfg.toggles.skip_rotation |= self.skip_rotation;
        cfg.toggles.skip_chromatic |= self.skip_chromatic;
        cfg.toggles.skip_noise |= self.skip_noise;
        cfg.toggles.coarsen_ink |= self.coarsen_ink;
        cfg.toggles.coarsen_aging |= self.coarsen_aging;
        if let Some(fb) = self.fast_banks {
            cfg.toggles.fast_banks = fb;
        }
        if let Some(cd) = self.corner_detach {
            cfg.corner_detach = cd;
        }
        if let Some(p) = self.corner_inset_prob {
            cfg.corner_detach.inset_prob = p.clamp(0.0, 1.0);
        }
        if let Some(stock) = self.paper_stock {
            cfg.realism.paper_stock = stock;
        }
        if let Some(r) = self.realism {
            cfg.realism = r;
        }
        if self.variance_v3 {
            cfg.realism.enable_variance_v3();
        }
        if let Some(p) = self.whatsapp_jpeg_tail_prob {
            cfg.realism.whatsapp_jpeg_tail_prob =
                p.clamp(0.0, crate::variance_v3::CAP_WHATSAPP_JPEG_TAIL);
        }
        if let Some(p) = self.sticky_prob {
            cfg.realism.sticky_prob = p;
        }
        if let Some(p) = self.spiral_prob {
            cfg.realism.spiral_prob = p;
        }
        if let Some(p) = self.oblique_keystone_moire_prob {
            cfg.realism.oblique_keystone_moire_prob = p;
        }
        if let Some(p) = self.mobile_scanner_prob {
            cfg.realism.mobile_scanner_prob = p;
        }
        if let Some(p) = self.archival_pdf_jbig2_prob {
            cfg.realism.archival_pdf_jbig2_prob = p;
        }
        if let Some(p) = self.pwm_banding_prob {
            cfg.realism.pwm_banding_prob = p;
        }
        if let Some(p) = self.low_page_fill_prob {
            cfg.realism.low_page_fill_prob = p;
        }
        if let Some(p) = self.viewer_ui_chrome_prob {
            cfg.realism.viewer_ui_chrome_prob = p;
        }
        if let Some(p) = self.binding_sliver_stamp_prob {
            cfg.realism.binding_sliver_stamp_prob = p;
        }
        if let Some(bf) = self.band_folder {
            cfg.realism.band_folder = bf;
        }
    }
}

/// Reusable, thread-safe document degrader owning an optional shared WGPU
/// context and validated [`DegradeConfig`].
pub struct Degrader {
    config: DegradeConfig,
    profile: DocumentProfile,
    profile_mix: ProfileMix,
    overrides: ConfigOverrides,
    backend_pref: BackendPreference,
    #[cfg(feature = "gpu")]
    gpu: Option<Gpu>,
}

impl fmt::Debug for Degrader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Degrader")
            .field("profile", &self.profile)
            .field("profile_mix", &self.profile_mix)
            .field("active_backend", &self.active_backend())
            .field("config", &self.config)
            .finish()
    }
}

impl Degrader {
    /// Create a new [`DegraderBuilder`] with sensible defaults
    /// (`DocumentProfile::PhonePhoto`, `BackendPreference::Auto`).
    pub fn builder() -> DegraderBuilder {
        DegraderBuilder::default()
    }

    /// Convenience constructor: default [`DocumentProfile::PhonePhoto`]
    /// configuration with `BackendPreference::Auto` (uses GPU when available,
    /// falls back cleanly to CPU otherwise).
    pub fn auto_gpu() -> Result<Self, DegradeError> {
        Self::builder().backend(BackendPreference::Auto).build()
    }

    /// Active compute backend: `"gpu"` or `"cpu"`.
    pub fn active_backend(&self) -> &'static str {
        #[cfg(feature = "gpu")]
        {
            if self.gpu.is_some() {
                "gpu"
            } else {
                "cpu"
            }
        }
        #[cfg(not(feature = "gpu"))]
        {
            "cpu"
        }
    }

    /// The [`DocumentProfile`] configured on this degrader.
    pub fn profile(&self) -> DocumentProfile {
        self.profile
    }

    /// The [`ProfileMix`] configured on this degrader.
    pub fn profile_mix(&self) -> ProfileMix {
        self.profile_mix
    }

    /// Base [`DegradeConfig`] used for degradation calls.
    pub fn config(&self) -> &DegradeConfig {
        &self.config
    }

    /// Degrade a single in-memory RGB image using the given deterministic `seed`.
    pub fn degrade_image(&self, img: &RgbImage, seed: u64) -> Result<DegradeResult, DegradeError> {
        if img.width() == 0 || img.height() == 0 {
            return Err(DegradeError::EmptyImage);
        }
        let mut cfg = self.config.clone();
        if self.profile_mix != ProfileMix::Single {
            self.profile_mix.apply_for_seed(&mut cfg, seed);
            self.overrides.apply_to(&mut cfg);
        }
        cfg.seed = seed;
        #[cfg(feature = "gpu")]
        {
            if let Some(gpu) = self.gpu.as_ref() {
                match crate::degrade_image_gpu(img.clone(), &cfg, Some(gpu)) {
                    Ok(res) => return Ok(res),
                    Err(e)
                        if self.backend_pref == BackendPreference::Auto
                            && e.contains("exceeds device limit") =>
                    {
                        return crate::degrade_image(img.clone(), &cfg)
                            .map_err(DegradeError::Processing);
                    }
                    Err(e) => return Err(DegradeError::Processing(e)),
                }
            }
            crate::degrade_image(img.clone(), &cfg).map_err(DegradeError::Processing)
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = self.backend_pref;
            crate::degrade_image(img.clone(), &cfg).map_err(DegradeError::Processing)
        }
    }

    /// Degrade a slice of images in parallel across available CPU cores using
    /// independent golden-ratio derived seeds:
    /// `base_seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))`.
    ///
    /// Preserves exact input order and bit-identical per-item determinism
    /// regardless of thread scheduling.
    pub fn degrade_batch(&self, images: &[&RgbImage]) -> Result<Vec<DegradeResult>, DegradeError> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let base_seed = self.config.seed;
        if images.len() == 1 {
            return Ok(vec![self.degrade_image(images[0], base_seed)?]);
        }
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .max(1)
            .min(images.len());
        let next_idx = AtomicUsize::new(0);
        let mut worker_results: Vec<Result<Vec<(usize, DegradeResult)>, DegradeError>> =
            Vec::with_capacity(n_threads);

        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_threads);
            for _ in 0..n_threads {
                let next_idx = &next_idx;
                handles.push(scope.spawn(move || {
                    let mut local = Vec::new();
                    loop {
                        let i = next_idx.fetch_add(1, Ordering::Relaxed);
                        if i >= images.len() {
                            break;
                        }
                        let item_seed =
                            base_seed.wrapping_add((i as u64).wrapping_mul(GOLDEN_RATIO_U64));
                        local.push((i, self.degrade_image(images[i], item_seed)?));
                    }
                    Ok(local)
                }));
            }
            for h in handles {
                worker_results.push(h.join().unwrap_or_else(|_| {
                    Err(DegradeError::Processing("worker thread panicked".into()))
                }));
            }
        });

        let mut slots: Vec<Option<DegradeResult>> = (0..images.len()).map(|_| None).collect();
        for res in worker_results {
            for (i, item) in res? {
                slots[i] = Some(item);
            }
        }
        slots
            .into_iter()
            .map(|opt| {
                opt.ok_or_else(|| DegradeError::Processing("missing batch output item".into()))
            })
            .collect()
    }
}

/// Fluent builder for [`Degrader`].
#[derive(Debug, Clone)]
pub struct DegraderBuilder {
    seed: u64,
    profile: DocumentProfile,
    profile_mix: ProfileMix,
    strength: Option<f32>,
    backend: BackendPreference,
    max_width: u32,
    train_width: Option<u32>,
    scale_min: Option<f32>,
    jpeg_quality: Option<Option<u8>>,
    preset: Option<Preset>,
    toggles: Option<StageToggles>,
    fast_banks: Option<bool>,
    masks: MaskRequest,
    corner_detach: Option<CornerDetachConfig>,
    corner_inset_prob: Option<f32>,
    paper_stock: Option<PaperStock>,
    realism: Option<RealismConfig>,
    variance_v3: bool,
    whatsapp_jpeg_tail_prob: Option<f32>,
    sticky_prob: Option<f32>,
    spiral_prob: Option<f32>,
    band_folder: Option<crate::band_folder::BandFolderConfig>,
}

impl Default for DegraderBuilder {
    fn default() -> Self {
        Self {
            seed: 0,
            profile: DocumentProfile::PhonePhoto,
            profile_mix: ProfileMix::Single,
            strength: None,
            backend: BackendPreference::Auto,
            max_width: 2480,
            train_width: None,
            scale_min: None,
            jpeg_quality: None,
            preset: None,
            toggles: None,
            fast_banks: None,
            masks: MaskRequest::none(),
            corner_detach: None,
            corner_inset_prob: None,
            paper_stock: None,
            realism: None,
            variance_v3: false,
            whatsapp_jpeg_tail_prob: None,
            sticky_prob: None,
            spiral_prob: None,
            band_folder: None,
        }
    }
}

impl DegraderBuilder {
    /// Set the base deterministic seed (used as-is or as the base for
    /// [`Degrader::degrade_batch`]).
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Select a domain [`DocumentProfile`].
    pub fn profile(mut self, profile: DocumentProfile) -> Self {
        self.profile = profile;
        self
    }

    /// Select a per-seed [`ProfileMix`] (e.g. [`ProfileMix::VarianceV4`]).
    pub fn profile_mix(mut self, profile_mix: ProfileMix) -> Self {
        self.profile_mix = profile_mix;
        self
    }

    /// Override global degradation strength in `[0.0, 1.0]`.
    pub fn strength(mut self, strength: f32) -> Self {
        self.strength = Some(strength);
        self
    }

    /// Select compute backend preference (`Auto`, `Cpu`, or `Gpu`).
    pub fn backend(mut self, backend: BackendPreference) -> Self {
        self.backend = backend;
        self
    }

    /// Cap input width before degradation (`0` = keep native width).
    pub fn max_width(mut self, max_width: u32) -> Self {
        self.max_width = max_width;
        self
    }

    /// Optional training-resolution target width (`None` or `Some(0)` = off).
    pub fn train_width(mut self, train_width: Option<u32>) -> Self {
        self.train_width = train_width;
        self
    }

    /// Enable or disable precomputed fast noise/lighting banks.
    pub fn fast_banks(mut self, fast_banks: bool) -> Self {
        self.fast_banks = Some(fast_banks);
        self
    }

    /// Override minimum random output downscale factor in `(0.0, 1.0]`.
    pub fn scale_min(mut self, scale_min: f32) -> Self {
        self.scale_min = Some(scale_min);
        self
    }

    /// Override JPEG round-trip quality (`Some(1..=100)` or `None` to sample per image).
    pub fn jpeg_quality(mut self, jpeg_quality: Option<u8>) -> Self {
        self.jpeg_quality = Some(jpeg_quality);
        self
    }

    /// Override stage toggles using a [`Preset`].
    pub fn preset(mut self, preset: Preset) -> Self {
        self.preset = Some(preset);
        self
    }

    /// Override fine-grained [`StageToggles`] directly.
    pub fn toggles(mut self, toggles: StageToggles) -> Self {
        self.toggles = Some(toggles);
        self
    }

    /// Override `VARIANCE.md v6.5` physical band-folder & archival scan distractor config.
    pub fn band_folder(mut self, band_folder: crate::band_folder::BandFolderConfig) -> Self {
        self.band_folder = Some(band_folder);
        self
    }

    /// Configure multi-task ground-truth mask export (default: [`MaskRequest::none()`]).
    pub fn export_masks(mut self, masks: MaskRequest) -> Self {
        self.masks = masks;
        self
    }

    /// Override independent per-corner detachment settings.
    pub fn corner_detach(mut self, cfg: CornerDetachConfig) -> Self {
        self.corner_detach = Some(cfg);
        self
    }

    /// Override the per-corner `"inset"` probability in `[0.0, 1.0]`.
    pub fn corner_detach_inset_prob(mut self, prob: f32) -> Self {
        self.corner_inset_prob = Some(prob);
        self
    }

    /// Override the physical [`PaperStock`] micro-surface BRDF.
    pub fn paper_stock(mut self, stock: PaperStock) -> Self {
        self.paper_stock = Some(stock);
        self
    }

    /// Override the [`RealismConfig`] directly.
    pub fn realism(mut self, realism: RealismConfig) -> Self {
        self.realism = Some(realism);
        self
    }

    /// Enable all 7 `VARIANCE.md` v3 §4.3 real-world capture artifacts and the
    /// WhatsApp/messaging JPEG tail at their bounded target midpoints.
    pub fn variance_v3(mut self, enabled: bool) -> Self {
        self.variance_v3 = enabled;
        self
    }

    /// Set the explicit WhatsApp/messaging JPEG tail probability (`q ∈ [40, 70]`, clamped to `<= 0.05`).
    pub fn whatsapp_jpeg_tail_prob(mut self, prob: f32) -> Self {
        self.whatsapp_jpeg_tail_prob = Some(prob);
        self
    }

    /// Set the corner sticky-note probability in `[0.0, 1.0]` (default `0.05` for phone, `0.0` for flat scanner).
    pub fn sticky_prob(mut self, prob: f32) -> Self {
        self.sticky_prob = Some(prob);
        self
    }

    /// Set the procedural Spiral / Wire-O / Plastic-Comb binding probability in `[0.0, 1.0]`.
    pub fn spiral_prob(mut self, prob: f32) -> Self {
        self.spiral_prob = Some(prob);
        self
    }

    /// Validate configuration, initialize the requested backend, and construct a [`Degrader`].
    pub fn build(self) -> Result<Degrader, DegradeError> {
        let mut cfg = DegradeConfig {
            seed: self.seed,
            max_width: self.max_width,
            train_width: self.train_width.unwrap_or(0),
            masks: self.masks,
            ..DegradeConfig::default()
        };

        // Apply profile defaults first, then explicit builder overrides via ConfigOverrides.
        self.profile.apply_to_config(&mut cfg);

        if let Some(p) = self.whatsapp_jpeg_tail_prob {
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(DegradeError::InvalidConfig {
                    field: "whatsapp_jpeg_tail_prob",
                    detail: format!("must be finite and in [0.0, 1.0], got {p}"),
                });
            }
        }
        if let Some(p) = self.sticky_prob {
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(DegradeError::InvalidConfig {
                    field: "sticky_prob",
                    detail: format!("must be finite and in [0.0, 1.0], got {p}"),
                });
            }
        }
        if let Some(p) = self.spiral_prob {
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(DegradeError::InvalidConfig {
                    field: "spiral_prob",
                    detail: format!("must be finite and in [0.0, 1.0], got {p}"),
                });
            }
        }

        let overrides = ConfigOverrides {
            strength: self.strength,
            scale_min: self.scale_min,
            jpeg_quality: self.jpeg_quality,
            preset: self.preset,
            toggles: self.toggles,
            fast_banks: self.fast_banks,
            corner_detach: self.corner_detach,
            corner_inset_prob: self.corner_inset_prob,
            paper_stock: self.paper_stock,
            realism: self.realism,
            variance_v3: self.variance_v3,
            whatsapp_jpeg_tail_prob: self.whatsapp_jpeg_tail_prob,
            sticky_prob: self.sticky_prob,
            spiral_prob: self.spiral_prob,
            band_folder: self.band_folder,
            ..ConfigOverrides::default()
        };
        overrides.apply_to(&mut cfg);

        // Validate config fields with structured errors.
        if !cfg.strength.is_finite() || !(0.0..=1.0).contains(&cfg.strength) {
            return Err(DegradeError::InvalidConfig {
                field: "strength",
                detail: format!("must be finite and in [0.0, 1.0], got {}", cfg.strength),
            });
        }
        if !cfg.scale_min.is_finite()
            || !(0.0..=1.0).contains(&cfg.scale_min)
            || cfg.scale_min <= 0.0
        {
            return Err(DegradeError::InvalidConfig {
                field: "scale_min",
                detail: format!("must be finite and in (0.0, 1.0], got {}", cfg.scale_min),
            });
        }
        if let Some(q) = cfg.jpeg_quality {
            if !(1..=100).contains(&q) {
                return Err(DegradeError::InvalidConfig {
                    field: "jpeg_quality",
                    detail: format!("must be in 1..=100, got {q}"),
                });
            }
        }
        cfg.validate()
            .map_err(|detail| DegradeError::InvalidConfig {
                field: "config",
                detail,
            })?;

        #[cfg(feature = "gpu")]
        let gpu = match self.backend {
            BackendPreference::Cpu => None,
            BackendPreference::Auto => Gpu::new().ok(),
            BackendPreference::Gpu => Some(Gpu::new().map_err(DegradeError::GpuInit)?),
        };

        #[cfg(not(feature = "gpu"))]
        if matches!(self.backend, BackendPreference::Gpu) {
            return Err(DegradeError::GpuInit(
                "crate was compiled without the `gpu` feature".to_string(),
            ));
        }

        Ok(Degrader {
            config: cfg,
            profile: self.profile,
            profile_mix: self.profile_mix,
            overrides,
            backend_pref: self.backend,
            #[cfg(feature = "gpu")]
            gpu,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    fn sample_doc(w: u32, h: u32) -> RgbImage {
        let mut img = RgbImage::from_pixel(w, h, Rgb([250, 248, 242]));
        for y in (h / 4..h * 3 / 4).step_by(8) {
            for x in w / 6..w * 5 / 6 {
                img.put_pixel(x, y, Rgb([20, 20, 20]));
            }
        }
        img
    }

    #[test]
    fn profile_roundtrip_and_apply() {
        for &profile in DocumentProfile::ALL {
            let name = profile.as_str();
            assert_eq!(DocumentProfile::from_str_name(name), Some(profile));
            assert_eq!(name.parse::<DocumentProfile>().ok(), Some(profile));

            let mut cfg = DegradeConfig::default();
            cfg.toggles.fast_banks = true;
            profile.apply_to_config(&mut cfg);
            assert!(
                cfg.validate().is_ok(),
                "profile {name} produced invalid config"
            );
            assert!(
                cfg.toggles.fast_banks,
                "profile {name} must preserve fast_banks"
            );
        }
        assert_eq!(
            DocumentProfile::from_str_name("OFFICE_SCAN"),
            Some(DocumentProfile::OfficeScan)
        );
        assert_eq!(DocumentProfile::from_str_name("unknown-profile"), None);
    }

    #[test]
    fn builder_validation_errors() {
        let bad_strength = Degrader::builder()
            .backend(BackendPreference::Cpu)
            .strength(1.5)
            .build();
        assert!(matches!(
            bad_strength,
            Err(DegradeError::InvalidConfig {
                field: "strength",
                ..
            })
        ));

        let bad_scale = Degrader::builder()
            .backend(BackendPreference::Cpu)
            .scale_min(0.0)
            .build();
        assert!(matches!(
            bad_scale,
            Err(DegradeError::InvalidConfig {
                field: "scale_min",
                ..
            })
        ));

        let bad_jpeg = Degrader::builder()
            .backend(BackendPreference::Cpu)
            .jpeg_quality(Some(0))
            .build();
        assert!(matches!(
            bad_jpeg,
            Err(DegradeError::InvalidConfig {
                field: "jpeg_quality",
                ..
            })
        ));
    }

    #[test]
    fn degrader_cpu_single_empty_and_batch() {
        let degrader = Degrader::builder()
            .seed(42)
            .profile(DocumentProfile::OfficeScan)
            .strength(0.35)
            .backend(BackendPreference::Cpu)
            .max_width(2480)
            .train_width(None)
            .fast_banks(false)
            .scale_min(1.0)
            .build()
            .expect("CPU builder must succeed");

        assert_eq!(degrader.active_backend(), "cpu");
        assert_eq!(degrader.profile(), DocumentProfile::OfficeScan);
        assert!((degrader.config().strength - 0.35).abs() < 1e-6);

        let empty = RgbImage::new(0, 0);
        assert!(matches!(
            degrader.degrade_image(&empty, 1),
            Err(DegradeError::EmptyImage)
        ));

        let img = sample_doc(64, 64);
        let r1 = degrader.degrade_image(&img, 42).expect("single degrade");
        let r2 = degrader
            .degrade_image(&img, 42)
            .expect("deterministic repeat");
        assert_eq!(r1.image.as_raw(), r2.image.as_raw());
        assert_eq!(r1.params.backend, "cpu");

        let batch = degrader
            .degrade_batch(&[&img, &img, &img, &img, &img, &img])
            .expect("batch degrade");
        assert_eq!(batch.len(), 6);
        for (i, item) in batch.iter().enumerate() {
            let expected_seed = 42u64.wrapping_add((i as u64).wrapping_mul(GOLDEN_RATIO_U64));
            assert_eq!(item.params.file_seed, expected_seed);
            let single = degrader
                .degrade_image(&img, expected_seed)
                .expect("sequential parity");
            assert_eq!(
                item.image.as_raw(),
                single.image.as_raw(),
                "parallel batch item {i} must be bit-identical to sequential degrade_image"
            );
        }
        assert_ne!(batch[0].image.as_raw(), batch[1].image.as_raw());
    }

    #[test]
    fn auto_gpu_constructs_cleanly() {
        let degrader = Degrader::auto_gpu().expect("auto_gpu must fall back to CPU if needed");
        assert!(matches!(degrader.active_backend(), "gpu" | "cpu"));
    }

    #[test]
    fn profile_mix_variance_v4_determinism_distribution_and_json_fields() {
        assert_eq!(
            ProfileMix::from_str_name("variance_v4"),
            Some(ProfileMix::VarianceV4)
        );
        assert_eq!(
            ProfileMix::from_str_name("variance-v4"),
            Some(ProfileMix::VarianceV4)
        );
        assert_eq!(ProfileMix::VarianceV4.as_str(), "variance_v4");
        assert_eq!(ProfileMix::Single.as_str(), "single");

        let degrader = Degrader::builder()
            .backend(BackendPreference::Cpu)
            .profile_mix(ProfileMix::VarianceV4)
            .fast_banks(true)
            .scale_min(1.0)
            .build()
            .expect("VarianceV4 builder must succeed");
        assert_eq!(degrader.profile_mix(), ProfileMix::VarianceV4);

        // Portrait page with generous quiet margins (22% each side) so spiral binding can attach.
        let portrait = sample_doc(128, 160);
        // Landscape page to also cover landscape top/left spiral binding.
        let landscape = sample_doc(160, 128);

        // 1. Determinism check on both portrait and landscape.
        let det_a = degrader.degrade_image(&portrait, 777).unwrap();
        let det_b = degrader.degrade_image(&portrait, 777).unwrap();
        assert_eq!(det_a.image.as_raw(), det_b.image.as_raw());
        assert_eq!(det_a.params.capture_profile, det_b.params.capture_profile);
        assert_eq!(det_a.params.binding_mode, det_b.params.binding_mode);
        assert_eq!(det_a.params.jpeg_quality, det_b.params.jpeg_quality);

        // 2. Distribution across N=200 seeds (alternating portrait & landscape).
        const N: usize = 200;
        let mut profile_counts = std::collections::BTreeMap::<String, usize>::new();
        let mut binding_counts = std::collections::BTreeMap::<String, usize>::new();
        let mut pencil_hits = 0usize;
        let mut highlight_hits = 0usize;
        let mut q_lt70_hits = 0usize;
        let mut spiral_hits = 0usize;
        let mut spiral_left_hits = 0usize;
        let mut oblique_no_moire_hits = 0usize;
        let mut binding_sliver_hits = 0usize;
        let mut mobile_scanner_hits = 0usize;
        let mut archival_pdf_hits = 0usize;
        let mut pwm_banding_hits = 0usize;

        for i in 0..N {
            let seed = 10_000u64.wrapping_add((i as u64).wrapping_mul(GOLDEN_RATIO_U64));
            let page = if i % 4 == 0 { &landscape } else { &portrait };
            let res = degrader.degrade_image(page, seed).unwrap();
            let p = &res.params;

            *profile_counts.entry(p.capture_profile.clone()).or_insert(0) += 1;
            *binding_counts.entry(p.binding_mode.clone()).or_insert(0) += 1;

            if p.pencil_count > 0 {
                pencil_hits += 1;
            }
            if p.highlight != "none" && !p.highlight.is_empty() {
                highlight_hits += 1;
            }
            if p.jpeg_quality < 70 {
                q_lt70_hits += 1;
            }
            if p.spiral_binding.enabled {
                spiral_hits += 1;
                assert!(
                    matches!(
                        p.binding_mode.as_str(),
                        "spiral_left" | "spiral_right" | "spiral_top" | "comb"
                    ),
                    "unexpected binding_mode {} when spiral_binding.enabled=true",
                    p.binding_mode
                );
            }
            if (p.spiral_binding.enabled
                && p.spiral_binding.edge == crate::capture::SPIRAL_EDGE_LEFT)
                || p.spiral_binding_edge == "left"
            {
                spiral_left_hits += 1;
            }
            if p.oblique_keystone_deg > 12.0 && p.screen_moire_strength == 0.0 {
                oblique_no_moire_hits += 1;
            }
            if p.opposite_sliver_frac > 0.0 || p.library_stamp_present {
                binding_sliver_hits += 1;
            }
            if p.mobile_scanner_mode != "none" {
                mobile_scanner_hits += 1;
            }
            if p.archival_pdf_mode != "none" {
                archival_pdf_hits += 1;
            }
            if p.pwm_banding_strength > 0.0 {
                pwm_banding_hits += 1;
            }

            // 3. JSON serialization round-trip of capture_profile & binding_mode.
            if i < 10 {
                let json = serde_json::to_string(p).expect("serialize DegradeParams");
                assert!(json.contains("\"capture_profile\""));
                assert!(json.contains("\"binding_mode\""));
                let back: crate::DegradeParams =
                    serde_json::from_str(&json).expect("deserialize DegradeParams");
                assert_eq!(back.capture_profile, p.capture_profile);
                assert_eq!(back.binding_mode, p.binding_mode);
            }
        }

        // All 4 VarianceV4 profiles must be present.
        for expected in [
            "sheet-music",
            "phone-photo",
            "photocopy-xerox",
            "book-gutter-bend",
        ] {
            let cnt = *profile_counts.get(expected).unwrap_or(&0);
            assert!(
                cnt > 0,
                "VarianceV4 missing profile `{expected}`; counts={profile_counts:?}"
            );
        }
        // SheetMusic should be the dominant profile (~65%).
        let sm_cnt = *profile_counts.get("sheet-music").unwrap_or(&0);
        assert!(
            (100..=160).contains(&sm_cnt),
            "expected SheetMusic ~65% of {N}, got {sm_cnt} ({profile_counts:?})"
        );
        // BookGutterBend should emit binding_mode = "book_gutter".
        assert!(
            *binding_counts.get("book_gutter").unwrap_or(&0) > 0,
            "expected book_gutter binding_mode; counts={binding_counts:?}"
        );

        let pencil_pct = pencil_hits as f64 / N as f64;
        let highlight_pct = highlight_hits as f64 / N as f64;
        let q_lt70_pct = q_lt70_hits as f64 / N as f64;
        let spiral_pct = spiral_hits as f64 / N as f64;
        let spiral_left_pct = spiral_left_hits as f64 / N as f64;
        let oblique_no_moire_pct = oblique_no_moire_hits as f64 / N as f64;

        assert!(
            pencil_pct <= 0.15,
            "pencil rate {pencil_pct:.3} exceeded 15% ({pencil_hits}/{N})"
        );
        assert!(
            highlight_pct <= 0.13,
            "highlighter rate {highlight_pct:.3} exceeded 13% ({highlight_hits}/{N})"
        );
        assert!(
            q_lt70_pct <= 0.10,
            "q<70 rate {q_lt70_pct:.3} exceeded 10% ({q_lt70_hits}/{N})"
        );
        assert!(
            spiral_pct >= 0.12,
            "spiral_binding rate {spiral_pct:.3} below 12% ({spiral_hits}/{N})"
        );
        assert!(
            spiral_left_pct >= 0.10,
            "left-margin spiral rate {spiral_left_pct:.3} below 10% ({spiral_left_hits}/{N})"
        );
        assert!(
            oblique_no_moire_pct >= 0.05,
            "decoupled oblique keystone rate {oblique_no_moire_pct:.3} below 5% ({oblique_no_moire_hits}/{N})"
        );
        assert!(
            binding_sliver_hits > 0 && mobile_scanner_hits > 0 && archival_pdf_hits > 0 && pwm_banding_hits > 0,
            "expected all VarianceV4 v3 defaults to fire: sliver={binding_sliver_hits}, mobile={mobile_scanner_hits}, pdf={archival_pdf_hits}, pwm={pwm_banding_hits}"
        );
    }

    #[test]
    fn variance_v4_widens_rotation_to_15_deg_and_spine_2d_arc_is_margin_safe() {
        // 1. Widened +/-15 deg rotation in VarianceV4 at strength=1.0 (while flat_geometry stays <= 1.5 deg).
        let img = sample_doc(128, 160);
        let v4 = Degrader::builder()
            .backend(BackendPreference::Cpu)
            .profile_mix(ProfileMix::VarianceV4)
            .strength(1.0)
            .fast_banks(true)
            .scale_min(1.0)
            .build()
            .unwrap();
        let mut saw_gt10_rot = false;
        for seed in 0..48u64 {
            let res = v4.degrade_image(&img, seed + 500).unwrap();
            let p = &res.params;
            if p.capture_profile == "photocopy-xerox" {
                assert!(
                    p.rotation_deg.abs() <= 1.501,
                    "seed {seed}: xerox rotation {} exceeded 1.5 deg",
                    p.rotation_deg
                );
            } else {
                assert!(
                    p.rotation_deg.abs() <= 15.001,
                    "seed {seed}: VarianceV4 rotation {} exceeded 15 deg",
                    p.rotation_deg
                );
                if p.rotation_deg.abs() > 10.0 {
                    saw_gt10_rot = true;
                }
            }
        }
        assert!(
            saw_gt10_rot,
            "expected VarianceV4 at strength=1.0 to sample |rotation_deg| > 10.0"
        );

        // 2. BookGutterBend produces non-zero 2D vertical spine arc, and tight-margin clamping prevents clipping.
        let book = Degrader::builder()
            .backend(BackendPreference::Cpu)
            .profile(DocumentProfile::BookGutterBend)
            .strength(0.8)
            .fast_banks(true)
            .scale_min(1.0)
            .build()
            .unwrap();
        let mut saw_arc = false;
        for seed in 0..12u64 {
            let res = book.degrade_image(&img, seed + 100).unwrap();
            assert_eq!(res.params.curl_side, "spine");
            if res.params.bend_spine_arc_px.abs() > 0.25 {
                saw_arc = true;
            }
        }
        assert!(
            saw_arc,
            "expected BookGutterBend to produce non-zero bend_spine_arc_px"
        );

        // Tight-margin page (5 px quiet margin, safe_px = 3 => max_arc_y = 2.0 px).
        let mut tight = RgbImage::from_pixel(128, 128, Rgb([255, 255, 255]));
        for x in 5..123 {
            tight.put_pixel(x, 5, Rgb([10, 10, 10]));
            tight.put_pixel(x, 122, Rgb([10, 10, 10]));
        }
        for seed in 0..12u64 {
            let res = book.degrade_image(&tight, seed + 200).unwrap();
            assert!(
                res.params.bend_spine_arc_px.abs() <= 2.01,
                "seed {seed}: bend_spine_arc_px {} exceeded quiet margin clamp (2.0)",
                res.params.bend_spine_arc_px
            );
        }
    }

    #[test]
    fn validate_rejects_nan_strength_and_corner_inset_prob() {
        let cfg = DegradeConfig {
            strength: f32::NAN,
            ..DegradeConfig::default()
        };
        assert!(cfg.validate().is_err(), "NaN strength must be rejected");

        let cfg2 = DegradeConfig {
            strength: f32::INFINITY,
            ..DegradeConfig::default()
        };
        assert!(cfg2.validate().is_err(), "Inf strength must be rejected");

        let mut cfg3 = DegradeConfig::default();
        cfg3.corner_detach.inset_prob = f32::NAN;
        assert!(
            cfg3.validate().is_err(),
            "NaN corner_detach.inset_prob must be rejected"
        );
    }

    #[test]
    fn stage2_curl_px_clamped_to_pre_bend_quiet_margins() {
        // Content starts at x=5..123, y=5..123 on a 128x128 page => tight quiet margins (~5 px).
        let mut img = RgbImage::from_pixel(128, 128, Rgb([255, 255, 255]));
        for y in 5..123 {
            img.put_pixel(5, y, Rgb([10, 10, 10]));
            img.put_pixel(122, y, Rgb([10, 10, 10]));
        }
        for x in 5..123 {
            img.put_pixel(x, 5, Rgb([10, 10, 10]));
            img.put_pixel(x, 122, Rgb([10, 10, 10]));
        }
        for seed in 0..24u64 {
            let mut cfg = DegradeConfig::default().with_seed(seed).with_strength(1.0);
            cfg.scale_min = 1.0;
            let res = crate::degrade_image(img.clone(), &cfg).unwrap();
            let p = &res.params;
            assert_eq!(p.schema_version, 1);
            // Unclamped curl_px at s=1.0, w=128 would be up to 10.24 px, exceeding the 5px margin.
            // With safe_px=3 and quiet=5, edge curl_px must be <= 2.0 px, ripple <= 4.0 px.
            if matches!(p.curl_side.as_str(), "left" | "right" | "top" | "bottom") {
                assert!(
                    p.curl_px <= 2.01,
                    "seed {seed}: edge curl_px={} exceeded quiet margin clamp (2.0)",
                    p.curl_px
                );
            } else if p.curl_side == "ripple" {
                assert!(
                    p.curl_px <= 4.01,
                    "seed {seed}: ripple curl_px={} exceeded quiet margin clamp (4.0)",
                    p.curl_px
                );
            }
        }
    }

    #[test]
    fn photocopy_xerox_flat_geometry_and_book_gutter_edge_spine() {
        let img = sample_doc(128, 128);

        // PhotocopyXerox: zero 3D perspective, zero glare, zero vignette, |rotation_deg| <= 1.5.
        let xerox = Degrader::builder()
            .profile(DocumentProfile::PhotocopyXerox)
            .backend(BackendPreference::Cpu)
            .scale_min(1.0)
            .build()
            .unwrap();
        for seed in 0..16u64 {
            let res = xerox.degrade_image(&img, seed).unwrap();
            let p = &res.params;
            assert_eq!(
                p.perspective_max_frac, 0.0,
                "seed {seed}: xerox must disable 3D perspective"
            );
            assert_eq!(p.glare_alpha, 0.0, "seed {seed}: xerox must disable glare");
            assert_eq!(
                p.vignette_strength, 0.0,
                "seed {seed}: xerox must disable vignette"
            );
            assert!(
                p.rotation_deg.abs() <= 1.501,
                "seed {seed}: xerox rotation {} exceeded +/-1.5 deg",
                p.rotation_deg
            );
            assert_eq!(p.schema_version, 1);
        }

        // BookGutterBend: always spine mode with bend_spine_cx biased toward left/right edge.
        let book = Degrader::builder()
            .profile(DocumentProfile::BookGutterBend)
            .backend(BackendPreference::Cpu)
            .scale_min(1.0)
            .build()
            .unwrap();
        for seed in 0..16u64 {
            let res = book.degrade_image(&img, seed).unwrap();
            let p = &res.params;
            assert_eq!(
                p.curl_side, "spine",
                "seed {seed}: BookGutterBend must force spine bend"
            );
            let frac = p.bend_spine_cx / 128.0;
            assert!(
                (0.0..=0.141).contains(&frac) || (0.859..=1.0).contains(&frac),
                "seed {seed}: BookGutterBend spine_cx frac {frac:.3} not in edge gutter"
            );
        }
    }

    #[test]
    fn profile_mix_preserves_explicit_builder_overrides() {
        let img = sample_doc(96, 96);
        let degrader = Degrader::builder()
            .backend(BackendPreference::Cpu)
            .profile_mix(ProfileMix::VarianceV4)
            .preset(Preset::Reduced)
            .strength(0.25)
            .scale_min(1.0)
            .build()
            .unwrap();
        for seed in 0..10u64 {
            let res = degrader.degrade_image(&img, seed).unwrap();
            assert!((res.params.strength - 0.25).abs() < 1e-6);
            assert_eq!(res.params.preset, "reduced");
            assert_eq!(res.params.noise_sigma, 0.0);
        }
    }

    #[test]
    fn scanner_mtf_profiles_archival_flatbed_library_overhead_office_scan_and_camera_only() {
        assert_eq!(
            DocumentProfile::from_str_name("archival-flatbed-scan"),
            Some(DocumentProfile::ArchivalFlatbedScan)
        );
        assert_eq!(
            DocumentProfile::from_str_name("library-overhead"),
            Some(DocumentProfile::LibraryOverhead)
        );
        assert_eq!(
            DocumentProfile::from_str_name("camera-only"),
            Some(DocumentProfile::CameraOnly)
        );
        assert_eq!(
            DocumentProfile::from_str_name("real-scan-phone-photo"),
            Some(DocumentProfile::CameraOnly)
        );

        let img = sample_doc(128, 128);

        // 1. ArchivalFlatbedScan: flat geometry, sharp Gaussian PSF 0.22..0.36, CCD USM 0.14..0.22,
        // zero HDR shadow boost, zero tilt-shift / micro-shake / perspective / glare.
        let flatbed = Degrader::builder()
            .profile(DocumentProfile::ArchivalFlatbedScan)
            .backend(BackendPreference::Cpu)
            .scale_min(1.0)
            .build()
            .unwrap();
        for seed in 0..8u64 {
            let a = flatbed.degrade_image(&img, seed).unwrap();
            let b = flatbed.degrade_image(&img, seed).unwrap();
            assert_eq!(
                a.image.as_raw(),
                b.image.as_raw(),
                "ArchivalFlatbedScan must be deterministic"
            );
            let p = &a.params;
            assert_eq!(p.mtf_profile, "flatbed-archival-sharp");
            assert_eq!(p.focus_mode, "uniform");
            assert_eq!(p.tilt_sigma, 0.0);
            assert_eq!(p.micro_shake_len_px, 0.0);
            assert_eq!(p.micro_shake_curvature, 0.0);
            assert_eq!(p.perspective_max_frac, 0.0);
            assert_eq!(p.glare_alpha, 0.0);
            assert_eq!(p.vignette_strength, 0.0);
            assert!(
                (0.22..=0.36).contains(&p.blur_sigma),
                "seed {seed}: flatbed blur_sigma {} out of [0.22, 0.36]",
                p.blur_sigma
            );
            assert!(
                (0.14..=0.22).contains(&p.usm_strength),
                "seed {seed}: flatbed usm_strength {} out of [0.14, 0.22]",
                p.usm_strength
            );
            assert_eq!(p.hdr_shadow_boost, 0.0);
        }

        // 2. LibraryOverhead: PSF 0.42..0.64, mild book-cradle gutter, zero tilt-shift / micro-shake / glare.
        let overhead = Degrader::builder()
            .profile(DocumentProfile::LibraryOverhead)
            .backend(BackendPreference::Cpu)
            .scale_min(1.0)
            .build()
            .unwrap();
        for seed in 0..8u64 {
            let a = overhead.degrade_image(&img, seed).unwrap();
            let b = overhead.degrade_image(&img, seed).unwrap();
            assert_eq!(
                a.image.as_raw(),
                b.image.as_raw(),
                "LibraryOverhead must be deterministic"
            );
            let p = &a.params;
            assert_eq!(p.mtf_profile, "library-overhead");
            assert_eq!(p.focus_mode, "uniform");
            assert_eq!(p.tilt_sigma, 0.0);
            assert_eq!(p.micro_shake_len_px, 0.0);
            assert_eq!(p.micro_shake_curvature, 0.0);
            assert_eq!(p.glare_alpha, 0.0);
            assert_eq!(p.curl_side, "spine");
            assert!(
                (0.42..=0.64).contains(&p.blur_sigma),
                "seed {seed}: overhead blur_sigma {} out of [0.42, 0.64]",
                p.blur_sigma
            );
        }

        // 3. OfficeScan: respects flat_geometry=true, zero tilt-shift / micro-shake / perspective / glare.
        let office = Degrader::builder()
            .profile(DocumentProfile::OfficeScan)
            .backend(BackendPreference::Cpu)
            .scale_min(1.0)
            .build()
            .unwrap();
        for seed in 0..8u64 {
            let res = office.degrade_image(&img, seed).unwrap();
            let p = &res.params;
            assert_eq!(p.focus_mode, "uniform");
            assert_eq!(p.tilt_sigma, 0.0);
            assert_eq!(p.micro_shake_len_px, 0.0);
            assert_eq!(p.micro_shake_curvature, 0.0);
            assert_eq!(p.perspective_max_frac, 0.0);
            assert_eq!(p.glare_alpha, 0.0);
        }

        // 4. CameraOnly (real-scan-phone-photo): skips paper aging and ink degradation (no double-aging).
        let cam_only = Degrader::builder()
            .profile(DocumentProfile::CameraOnly)
            .backend(BackendPreference::Cpu)
            .scale_min(1.0)
            .build()
            .unwrap();
        let res = cam_only.degrade_image(&img, 42).unwrap();
        let p = &res.params;
        assert_eq!(p.capture_profile, "camera-only");
        assert!(!p.paper.enabled);
        assert!(!p.ink.enabled);
        assert_eq!(p.paper_stock, "none");
        assert_eq!(p.edge_oxidation_strength, 0.0);
        assert_eq!(p.iron_gall_strength, 0.0);
        assert!(p.noise_sigma > 0.0 || p.shadow_strength > 0.0);
        // P0 guard: CameraOnly must strictly bypass Φ ink physics (0 double-transfer).
        assert_eq!(p.polarity, 1);
        assert!(!p.m_bi);
        assert!(!p.sdf_smin);
        assert_eq!(p.chromatic_ink, "none");
        assert_eq!(p.verso_mode, "none");
        assert!(!p.phi_clean_anchor);
    }

    #[test]
    fn profile_mix_variance_v5_samples_all_six_profiles_caps_and_phys_v7_fields() {
        assert_eq!(
            ProfileMix::from_str_name("variance_v5"),
            Some(ProfileMix::VarianceV5)
        );
        assert_eq!(
            ProfileMix::from_str_name("variance-v5"),
            Some(ProfileMix::VarianceV5)
        );
        assert_eq!(ProfileMix::VarianceV5.as_str(), "variance_v5");

        let degrader = Degrader::builder()
            .backend(BackendPreference::Cpu)
            .profile_mix(ProfileMix::VarianceV5)
            .fast_banks(true)
            .scale_min(1.0)
            .build()
            .expect("VarianceV5 builder must succeed");
        assert_eq!(degrader.profile_mix(), ProfileMix::VarianceV5);

        let portrait = sample_doc(128, 160);
        let landscape = sample_doc(160, 128);

        // 1. Determinism check.
        let det_a = degrader.degrade_image(&portrait, 999).unwrap();
        let det_b = degrader.degrade_image(&portrait, 999).unwrap();
        assert_eq!(det_a.image.as_raw(), det_b.image.as_raw());
        assert_eq!(det_a.params.capture_profile, det_b.params.capture_profile);
        assert_eq!(det_a.params.binding_mode, det_b.params.binding_mode);
        assert_eq!(det_a.params.polarity, det_b.params.polarity);
        assert_eq!(det_a.params.chromatic_ink, det_b.params.chromatic_ink);
        assert_eq!(det_a.params.verso_mode, det_b.params.verso_mode);

        // 2. Distribution across N=240 seeds.
        const N: usize = 240;
        let mut profile_counts = std::collections::BTreeMap::<String, usize>::new();
        let mut pencil_hits = 0usize;
        let mut pencil_cross_hits = 0usize;
        let mut highlight_hits = 0usize;
        let mut q_lt70_hits = 0usize;
        let mut spiral_left_hits = 0usize;
        let mut m_bi_hits = 0usize;
        let mut smin_hits = 0usize;
        let mut chromatic_hits = 0usize;
        let mut cross_verso_hits = 0usize;
        let mut anchor_hits = 0usize;
        let mut wire_arm_hits = 0usize;
        let mut watermark_hits = 0usize;
        let mut struct_shadow_hits = 0usize;
        let mut dual_cct_hits = 0usize;

        for i in 0..N {
            let seed = 50_000u64.wrapping_add((i as u64).wrapping_mul(GOLDEN_RATIO_U64));
            let page = if i % 4 == 0 { &landscape } else { &portrait };
            let res = degrader.degrade_image(page, seed).unwrap();
            let p = &res.params;

            assert_ne!(
                p.capture_profile, "camera-only",
                "VarianceV5 must never sample CameraOnly"
            );
            *profile_counts.entry(p.capture_profile.clone()).or_insert(0) += 1;

            if p.pencil_count > 0 {
                pencil_hits += 1;
            }
            if p.pencil_crossing_count > 0 {
                pencil_cross_hits += 1;
            }
            if p.highlight != "none" && !p.highlight.is_empty() {
                highlight_hits += 1;
            }
            if p.jpeg_quality < 70 {
                q_lt70_hits += 1;
            }
            if (p.spiral_binding.enabled
                && p.spiral_binding.edge == crate::capture::SPIRAL_EDGE_LEFT)
                || p.spiral_binding_edge == "left"
            {
                spiral_left_hits += 1;
            }
            if p.m_bi {
                m_bi_hits += 1;
            }
            if p.sdf_smin {
                smin_hits += 1;
            }
            if p.chromatic_ink != "none" && !p.chromatic_ink.is_empty() {
                chromatic_hits += 1;
            }
            if p.verso_mode == "cross_page_synthetic" {
                cross_verso_hits += 1;
            }
            if p.phi_clean_anchor {
                anchor_hits += 1;
            }
            if p.wire_stand_arms_count > 0 {
                wire_arm_hits += 1;
            }
            if p.diagonal_watermark_alpha > 0.0 {
                watermark_hits += 1;
            }
            if p.structured_shadow_kind != "none" && !p.structured_shadow_kind.is_empty() {
                struct_shadow_hits += 1;
            }
            if p.dual_cct_kelvin != [0, 0] {
                dual_cct_hits += 1;
            }

            if i < 8 {
                let json = serde_json::to_string(p).expect("serialize DegradeParams");
                for field in [
                    "\"capture_profile\"",
                    "\"binding_mode\"",
                    "\"polarity\"",
                    "\"m_bi\"",
                    "\"sdf_smin\"",
                    "\"chromatic_ink\"",
                    "\"verso_mode\"",
                    "\"phi_clean_anchor\"",
                ] {
                    assert!(json.contains(field), "missing JSON field {field}");
                }
                let back: crate::DegradeParams =
                    serde_json::from_str(&json).expect("deserialize DegradeParams");
                assert_eq!(back.polarity, p.polarity);
                assert_eq!(back.chromatic_ink, p.chromatic_ink);
                assert_eq!(back.verso_mode, p.verso_mode);
            }
        }

        // All 6 clean-master profiles must be sampled.
        for expected in [
            "sheet-music",
            "phone-photo",
            "photocopy-xerox",
            "book-gutter-bend",
            "archival-flatbed-scan",
            "library-overhead",
        ] {
            let cnt = *profile_counts.get(expected).unwrap_or(&0);
            assert!(
                cnt > 0,
                "VarianceV5 missing clean-master profile `{expected}`; counts={profile_counts:?}"
            );
        }

        let pencil_pct = pencil_hits as f64 / N as f64;
        let highlight_pct = highlight_hits as f64 / N as f64;
        let q_lt70_pct = q_lt70_hits as f64 / N as f64;
        let spiral_left_pct = spiral_left_hits as f64 / N as f64;

        assert!(
            pencil_pct <= 0.16,
            "pencil rate {pencil_pct:.3} exceeded cap"
        );
        assert!(
            highlight_pct <= 0.14,
            "highlighter rate {highlight_pct:.3} exceeded cap"
        );
        assert!(q_lt70_pct <= 0.10, "q<70 rate {q_lt70_pct:.3} exceeded cap");
        assert!(
            spiral_left_pct >= 0.14,
            "spiral_left rate {spiral_left_pct:.3} below ~15% floor ({spiral_left_hits}/{N})"
        );
        assert!(
            m_bi_hits > 0
                && smin_hits > 0
                && chromatic_hits > 0
                && cross_verso_hits > 0
                && anchor_hits > 0,
            "expected all G7 Φ axes to fire: m_bi={m_bi_hits}, smin={smin_hits}, chrom={chromatic_hits}, cp_verso={cross_verso_hits}, anchor={anchor_hits}"
        );
        assert!(
            pencil_cross_hits > 0
                && wire_arm_hits > 0
                && watermark_hits > 0
                && struct_shadow_hits > 0
                && dual_cct_hits > 0,
            "expected G5/V6/V10/V3 features to fire: pencil_cross={pencil_cross_hits}, wire={wire_arm_hits}, wm={watermark_hits}, shadow={struct_shadow_hits}, cct={dual_cct_hits}"
        );
    }

    #[test]
    fn camera_only_explicit_profile_strictly_bypasses_phi_ink_even_when_enabled() {
        let img = sample_doc(96, 96);
        let mut cfg = DegradeConfig::default().with_seed(42).with_strength(0.7);
        DocumentProfile::CameraOnly.apply_to_config(&mut cfg);
        // Even if someone manually flips phi_ink.enabled = true on CameraOnly, skip_ink_degrade MUST bypass it!
        cfg.realism.phi_ink = crate::ink::PhiInkConfig {
            enabled: true,
            m_bi_prob: 1.0,
            sdf_smin_prob: 1.0,
            chromatic_prob: 1.0,
            invert_polarity_prob: 1.0,
            cross_page_verso_prob: 1.0,
            clean_anchor_prob: 0.0,
        };
        let res = crate::degrade_image(img, &cfg).unwrap();
        let p = &res.params;
        assert_eq!(p.capture_profile, "camera-only");
        assert_eq!(p.polarity, 1);
        assert!(!p.m_bi);
        assert!(!p.sdf_smin);
        assert_eq!(p.chromatic_ink, "none");
        assert_eq!(p.verso_mode, "none");
        assert!(!p.phi_clean_anchor);
    }

    #[test]
    fn variance_v65_band_folder_distractors_end_to_end_determinism_coverage_and_guards() {
        let degrader = Degrader::builder()
            .backend(BackendPreference::Cpu)
            .profile_mix(ProfileMix::VarianceV5)
            .fast_banks(true)
            .scale_min(1.0)
            .build()
            .expect("VarianceV5 builder must succeed");

        let page = sample_doc(160, 180);

        // 1. Determinism check on band_folder params & pixels.
        let r1 = degrader.degrade_image(&page, 424242).unwrap();
        let r2 = degrader.degrade_image(&page, 424242).unwrap();
        assert_eq!(r1.image.as_raw(), r2.image.as_raw());
        assert_eq!(r1.params.band_folder, r2.params.band_folder);

        // 2. Across N=160 seeds, all 5 band-folder distractors must fire at bounded rates
        //    and serialize cleanly in DegradeParams JSON.
        const N: usize = 160;
        let mut comb_hits = 0usize;
        let mut stamp_hits = 0usize;
        let mut fold_hits = 0usize;
        let mut ditto_hits = 0usize;
        let mut border_hits = 0usize;

        for i in 0..N {
            let seed = 88_000u64.wrapping_add((i as u64).wrapping_mul(GOLDEN_RATIO_U64));
            let res = degrader.degrade_image(&page, seed).unwrap();
            let bf = &res.params.band_folder;
            if bf.comb_punch_count > 0 {
                comb_hits += 1;
            }
            if bf.band_stamp_present {
                stamp_hits += 1;
                assert!(bf.band_stamp_alpha <= 0.42 + 1e-5);
            }
            if bf.booklet_fold_axis != "none" {
                fold_hits += 1;
            }
            if bf.ditto_copy_present {
                ditto_hits += 1;
            }
            if bf.copier_border_edges != 0 {
                border_hits += 1;
                assert!((1..=2).contains(&bf.copier_border_edges.count_ones()));
            }
            if i == 0 {
                let json = serde_json::to_string(&res.params).expect("serialize DegradeParams");
                assert!(json.contains("\"band_folder\""));
                let back: crate::DegradeParams =
                    serde_json::from_str(&json).expect("deserialize DegradeParams");
                assert_eq!(back.band_folder, res.params.band_folder);
            }
        }

        assert!(
            comb_hits > 0 && stamp_hits > 0 && fold_hits > 0 && ditto_hits > 0 && border_hits > 0,
            "expected all 5 v6.5 band-folder distractors to fire in VarianceV5: comb={comb_hits}, stamp={stamp_hits}, fold={fold_hits}, ditto={ditto_hits}, border={border_hits}"
        );

        // 3. CameraOnly strictly skips ditto_copy_tint even when forced to prob=1.0.
        let cam = Degrader::builder()
            .backend(BackendPreference::Cpu)
            .profile(DocumentProfile::CameraOnly)
            .scale_min(1.0)
            .band_folder(crate::band_folder::BandFolderConfig {
                enabled: true,
                ditto_copy_prob: 1.0,
                ..crate::band_folder::BandFolderConfig::disabled()
            })
            .build()
            .unwrap();
        let cam_res = cam.degrade_image(&page, 77).unwrap();
        assert!(
            !cam_res.params.band_folder.ditto_copy_present,
            "CameraOnly must bypass ditto_copy_tint via skip_ink_degrade"
        );
    }

    #[test]
    fn camera_only_enables_copier_border_defocus_tail_and_guards_faint_ink() {
        let cam = Degrader::builder()
            .backend(BackendPreference::Cpu)
            .profile(DocumentProfile::CameraOnly)
            .fast_banks(true)
            .scale_min(1.0)
            .build()
            .expect("CameraOnly builder must succeed");

        let page = sample_doc(160, 200);
        const N: usize = 200;
        let mut border_hits = 0usize;
        let mut defocus_tail_hits = 0usize;

        for i in 0..N {
            let seed = 31_000u64.wrapping_add((i as u64).wrapping_mul(GOLDEN_RATIO_U64));
            let res = cam.degrade_image(&page, seed).unwrap();
            let p = &res.params;

            assert_eq!(
                p.sheen_strength, 0.0,
                "CameraOnly must not apply sheet-protector sheen"
            );
            assert!(!p.sheen_localized);

            if p.band_folder.copier_border_edges != 0 {
                border_hits += 1;
                assert!((1..=2).contains(&p.band_folder.copier_border_edges.count_ones()));
                assert!(
                    (2..=20).contains(&p.band_folder.copier_border_width_px),
                    "copier_border_width_px {} out of [2, 20]",
                    p.band_folder.copier_border_width_px
                );
            }
            if p.blur_sigma >= 1.1 && p.blur_sigma <= 1.9 {
                defocus_tail_hits += 1;
                assert_eq!(p.focus_mode, "uniform");
                assert_eq!(p.tilt_sigma, 0.0);
            }
        }

        let border_pct = border_hits as f64 / N as f64;
        let tail_pct = defocus_tail_hits as f64 / N as f64;
        assert!(
            (0.11..=0.26).contains(&border_pct),
            "CameraOnly copier_border rate {border_pct:.3} ({border_hits}/{N}) out of ~18% range"
        );
        assert!(
            (0.11..=0.26).contains(&tail_pct),
            "CameraOnly defocus tail rate {tail_pct:.3} ({defocus_tail_hits}/{N}) out of ~18% range"
        );

        // Faint low-contrast HW guard: ink=195 on paper=232 (contrast=37) must NOT be erased
        // even at high strength=0.85 across 24 seeds.
        let mut faint = RgbImage::from_pixel(128, 128, Rgb([232, 232, 228]));
        for y in (32..96).step_by(8) {
            for x in 24..104 {
                faint.put_pixel(x, y, Rgb([195, 192, 188]));
            }
        }
        let cam_hi = Degrader::builder()
            .backend(BackendPreference::Cpu)
            .profile(DocumentProfile::CameraOnly)
            .strength(0.85)
            .scale_min(1.0)
            .build()
            .unwrap();
        for seed in 0..24u64 {
            let res = cam_hi.degrade_image(&faint, seed).unwrap();
            let p = &res.params;
            assert!(
                p.blur_sigma <= 0.66,
                "seed {seed}: faint page got unguarded heavy blur_sigma={}",
                p.blur_sigma
            );
            assert_eq!(
                p.glare_alpha, 0.0,
                "seed {seed}: faint page must suppress additive glare"
            );
            assert_eq!(p.specular_bloom_strength, 0.0);
        }
    }

    #[test]
    fn variance_v5_samples_localized_diagonal_specular_glare_streaks_on_phone_photo_draws() {
        let deg = Degrader::builder()
            .backend(BackendPreference::Cpu)
            .profile_mix(ProfileMix::VarianceV5)
            .fast_banks(true)
            .scale_min(1.0)
            .export_masks(MaskRequest {
                artifacts: true,
                ..MaskRequest::none()
            })
            .build()
            .unwrap();

        let page = sample_doc(160, 200);
        const N: usize = 240;
        let mut phone_draws = 0usize;
        let mut localized_hits = 0usize;

        for i in 0..N {
            let seed = 73_000u64.wrapping_add((i as u64).wrapping_mul(GOLDEN_RATIO_U64));
            let res = deg.degrade_image(&page, seed).unwrap();
            let p = &res.params;
            let is_printed_phone =
                matches!(p.capture_profile.as_str(), "sheet-music" | "phone-photo");
            if is_printed_phone {
                phone_draws += 1;
                if p.sheen_localized {
                    localized_hits += 1;
                    assert!(p.sheen_strength >= 0.20);
                    let art = res.masks.as_ref().unwrap().artifacts.as_ref().unwrap();
                    let glare_px = art
                        .iter()
                        .filter(|&&b| (b & crate::masks::artifact_bits::GLARE) != 0)
                        .count();
                    let total_px = art.len();
                    // Localized streak: visible glare (>0 px) yet bounded (<45% of canvas).
                    assert!(glare_px > 0, "seed {seed}: expected GLARE mask pixels");
                    assert!(
                        (glare_px as f32) / (total_px as f32) < 0.45,
                        "seed {seed}: localized glare covered too much of page ({glare_px}/{total_px})"
                    );
                }
            } else {
                assert!(
                    !p.sheen_localized,
                    "non-phone VarianceV5 profile `{}` must not emit localized glare streak",
                    p.capture_profile
                );
            }
        }

        assert!(phone_draws >= 100);
        let rate = localized_hits as f64 / phone_draws as f64;
        assert!(
            (0.11..=0.26).contains(&rate),
            "VarianceV5 localized glare rate on printed phone-photo draws {rate:.3} ({localized_hits}/{phone_draws}) out of ~15-20% range"
        );
    }

    #[test]
    fn standalone_profiles_enforce_jpeg_quality_floor_ge_72() {
        let page = sample_doc(96, 120);
        for profile in [
            DocumentProfile::PhonePhoto,
            DocumentProfile::SheetMusic,
            DocumentProfile::CameraOnly,
            DocumentProfile::PhotocopyXerox,
            DocumentProfile::BookGutterBend,
            DocumentProfile::ArchivalFlatbedScan,
            DocumentProfile::LibraryOverhead,
        ] {
            let deg = Degrader::builder()
                .backend(BackendPreference::Cpu)
                .profile(profile)
                .fast_banks(true)
                .scale_min(1.0)
                .build()
                .unwrap();
            assert!(
                deg.config().realism.min_base_jpeg_quality.unwrap_or(0) >= 72,
                "profile `{profile}` must set min_base_jpeg_quality >= 72"
            );
            let mut lt65 = 0usize;
            let mut lt70 = 0usize;
            for i in 0..32u64 {
                let seed = 1000 + i * 17;
                let res = deg.degrade_image(&page, seed).unwrap();
                if res.params.jpeg_quality < 65 {
                    lt65 += 1;
                }
                if res.params.jpeg_quality < 70 {
                    lt70 += 1;
                }
            }
            assert_eq!(
                lt65, 0,
                "standalone profile `{profile}` emitted {lt65}/32 pages with q < 65"
            );
            assert_eq!(
                lt70, 0,
                "standalone profile `{profile}` emitted {lt70}/32 pages with q < 70"
            );
        }
    }

    #[test]
    fn variance_v5_comb_punch_healthy_rate_and_v70_distractors_fire() {
        let deg = Degrader::builder()
            .backend(BackendPreference::Cpu)
            .profile_mix(ProfileMix::VarianceV5)
            .fast_banks(true)
            .scale_min(1.0)
            .build()
            .unwrap();

        let page = sample_doc(160, 180);
        const N: usize = 300;
        let mut comb_hits = 0usize;
        let mut lyre_hits = 0usize;
        let mut stand_room_hits = 0usize;
        let mut book_block_hits = 0usize;

        for i in 0..N {
            let seed = 91_000u64.wrapping_add((i as u64).wrapping_mul(GOLDEN_RATIO_U64));
            let res = deg.degrade_image(&page, seed).unwrap();
            let bf = &res.params.band_folder;
            if bf.comb_punch_count > 0 {
                comb_hits += 1;
            }
            if bf.lyre_clip_width_px > 0 {
                lyre_hits += 1;
            }
            if bf.stand_room_present {
                stand_room_hits += 1;
                assert!((12.0..=34.0).contains(&bf.stand_room_stand_luma));
            }
            if bf.book_block_stripes > 0 {
                book_block_hits += 1;
                assert!((3..=8).contains(&bf.book_block_stripes));
            }
        }

        let comb_rate = comb_hits as f64 / N as f64;
        assert!(
            (0.05..=0.14).contains(&comb_rate),
            "VarianceV5 comb_punch realized rate {comb_rate:.3} ({comb_hits}/{N}) out of healthy ~0.08-0.10 window"
        );
        assert!(
            lyre_hits > 0 && stand_room_hits > 0 && book_block_hits > 0,
            "expected all 3 v7.0 distractors to fire in VarianceV5: lyre={lyre_hits}, stand_room={stand_room_hits}, book_block={book_block_hits}"
        );
    }

    #[test]
    fn camera_profiles_and_variance_v5_enable_defocus_tail() {
        let page = sample_doc(160, 200);
        const N: usize = 200;

        for (profile, expected_p) in [
            (DocumentProfile::PhonePhoto, 0.15f32),
            (DocumentProfile::SheetMusic, 0.14f32),
            (DocumentProfile::ArchivalManuscript, 0.12f32),
        ] {
            let deg = Degrader::builder()
                .backend(BackendPreference::Cpu)
                .profile(profile)
                .fast_banks(true)
                .scale_min(1.0)
                .build()
                .unwrap();
            assert!((deg.config().realism.defocus_tail_prob - expected_p).abs() < 1e-6);

            let mut hits = 0usize;
            for i in 0..N {
                let seed = 55_000u64.wrapping_add((i as u64).wrapping_mul(GOLDEN_RATIO_U64));
                let res = deg.degrade_image(&page, seed).unwrap();
                let p = &res.params;
                if p.blur_sigma >= 1.1 && p.blur_sigma <= 1.9 && p.focus_mode == "uniform" && p.tilt_sigma == 0.0 {
                    hits += 1;
                }
            }
            let rate = hits as f64 / N as f64;
            assert!(
                rate >= 0.08,
                "profile `{profile}` defocus tail rate {rate:.3} ({hits}/{N}) unexpectedly low"
            );
        }

        // Scanner/overhead profiles remain sharp (defocus_tail_prob == 0.0)
        for scanner_profile in [
            DocumentProfile::ArchivalFlatbedScan,
            DocumentProfile::LibraryOverhead,
            DocumentProfile::PhotocopyXerox,
            DocumentProfile::OfficeScan,
        ] {
            let deg = Degrader::builder()
                .backend(BackendPreference::Cpu)
                .profile(scanner_profile)
                .fast_banks(true)
                .scale_min(1.0)
                .build()
                .unwrap();
            assert_eq!(
                deg.config().realism.defocus_tail_prob,
                0.0,
                "scanner profile `{scanner_profile}` must keep defocus_tail_prob == 0.0"
            );
        }

        // VarianceV5 activates defocus_tail on camera profiles (~12-15%) and keeps scanners at 0.0
        let v5 = Degrader::builder()
            .backend(BackendPreference::Cpu)
            .profile_mix(ProfileMix::VarianceV5)
            .fast_banks(true)
            .scale_min(1.0)
            .build()
            .unwrap();
        let mut cam_total = 0usize;
        let mut cam_tail = 0usize;
        for i in 0..300usize {
            let seed = 71_000u64.wrapping_add((i as u64).wrapping_mul(GOLDEN_RATIO_U64));
            let res = v5.degrade_image(&page, seed).unwrap();
            let p = &res.params;
            if matches!(
                p.capture_profile.as_str(),
                "sheet-music" | "phone-photo" | "book-gutter-bend"
            ) {
                cam_total += 1;
                if p.blur_sigma >= 1.1 && p.blur_sigma <= 1.9 && p.focus_mode == "uniform" && p.tilt_sigma == 0.0 {
                    cam_tail += 1;
                }
            }
        }
        assert!(cam_total > 100);
        let cam_rate = cam_tail as f64 / cam_total as f64;
        assert!(
            cam_rate >= 0.08 && cam_rate <= 0.25,
            "VarianceV5 camera defocus tail rate {cam_rate:.3} ({cam_tail}/{cam_total}) out of expected range"
        );
    }
}
