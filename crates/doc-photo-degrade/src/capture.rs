//! Capture & handling artifacts for document training data.
//!
//! Buffer: RGB interleaved `f32` in `0..=255`, row-major, length `w*h*3`.
//! Every effect is margin/edge-biased so document content is never covered.
//! All randomness comes from the passed `rng` (deterministic per seed).

use rand::Rng;
use rand_chacha::ChaCha8Rng;
use std::f32::consts::PI;

/// Specification of a carved paper-edge tear notch (matching `banks::carve_notch_stamp`
/// coordinates at the Stage 3b / Stage 5c working resolution).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TearNotchSpec {
    /// Page edge index: `0 = top`, `1 = right`, `2 = bottom`, `3 = left`.
    pub edge: u8,
    /// Center coordinate along that edge in pixels.
    pub along: f32,
    /// Full notch mouth width along the edge in pixels.
    pub mouth: f32,
    /// Inward tear depth from the edge in pixels.
    pub depth: f32,
}

/// Result of rendering a margin-safe corner-lift curl + cast triangle shadow.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CornerLiftCurlOutcome {
    /// Curled corner name: `"none"`, `"tl"`, `"tr"`, `"br"`, or `"bl"`.
    pub corner: String,
    /// Applied curl radius `r` in pixels (`0.0` when skipped).
    pub radius_px: f32,
}

/// Sampled knobs for the capture/handling degradation pass.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, Default)]
pub struct CaptureParams {
    pub enabled: bool,
    pub motion_angle_deg: f32,
    pub motion_radius: u32,
    pub fingerprint_edge: u8,
    pub fingerprint_x: u32,
    pub fingerprint_y: u32,
    pub fingerprint_rx: u32,
    pub fingerprint_ry: u32,
    pub fingerprint_oil: f32,
    pub tape_height: u32,
    pub tape_opacity: f32,
    pub tape_edge: u8,
    pub tape_start_frac: f32,
    pub tape_len_frac: f32,
    pub residue_count: u32,
    pub residue_rects: Vec<[u32; 4]>,
    pub hole_x: u32,
    pub hole_y: u32,
    pub hole_radius: u32,
    pub sticky_corner: u8,
    pub sticky_size: u32,
    pub sticky_tone: u8,
    pub exposure_lift: f32,
    pub exposure_compress: f32,
    pub banding_amplitude: f32,
    pub banding_period: u32,
    /// True when the edge tape strip uses serrated dispenser-torn ends and diagonal sheen.
    #[serde(default)]
    pub tape_serrated: bool,
    /// True when binder punch holes render continuous desk texture through the hole.
    #[serde(default)]
    pub hole_desk_through: bool,
}

fn ru(rng: &mut ChaCha8Rng, lo: u32, hi: u32, max: u32) -> u32 {
    let hi = hi.min(max).max(1);
    let lo = lo.min(hi.saturating_sub(1));
    if lo >= hi {
        lo
    } else {
        rng.gen_range(lo..hi)
    }
}

fn off() -> CaptureParams {
    CaptureParams {
        enabled: false,
        motion_angle_deg: 0.0,
        motion_radius: 0,
        fingerprint_edge: 0,
        fingerprint_x: 0,
        fingerprint_y: 0,
        fingerprint_rx: 0,
        fingerprint_ry: 0,
        fingerprint_oil: 0.0,
        tape_height: 0,
        tape_opacity: 0.0,
        tape_edge: 0,
        tape_start_frac: 0.0,
        tape_len_frac: 0.0,
        residue_count: 0,
        residue_rects: Vec::new(),
        hole_x: 0,
        hole_y: 0,
        hole_radius: 0,
        sticky_corner: 0,
        sticky_size: 0,
        sticky_tone: 0,
        exposure_lift: 0.0,
        exposure_compress: 1.0,
        banding_amplitude: 0.0,
        banding_period: 4,
        tape_serrated: false,
        hole_desk_through: false,
    }
}

/// Default probability of placing a corner sticky note on a photographed page.
/// Kept realistically rare (`5%`) so synthetic phone captures do not exhibit
/// ubiquitous Post-it corner artifacts.
pub const DEFAULT_STICKY_PROB: f32 = 0.05;

/// Default probability of placing a binder punch / staple hole on a photographed
/// page. Kept realistically rare (`10%`) so punch holes do not stack with fold
/// creases on most synthetic phone captures.
pub const DEFAULT_HOLE_PROB: f32 = 0.10;

/// Default probability of placing procedural Spiral / Wire-O / Plastic-Comb
/// binding along a quiet margin for sheet-music / `variance_v3` profiles.
pub const DEFAULT_SHEET_MUSIC_SPIRAL_PROB: f32 = 0.12;

/// Spiral binding edge: left margin (`0`).
pub const SPIRAL_EDGE_LEFT: u8 = 0;
/// Spiral binding edge: right margin (`1`).
pub const SPIRAL_EDGE_RIGHT: u8 = 1;
/// Spiral binding edge: top margin (`2`).
pub const SPIRAL_EDGE_TOP: u8 = 2;

/// Spiral binding style: helical single-wire coil (`0`).
pub const SPIRAL_STYLE_WIRE_SPIRAL: u8 = 0;
/// Spiral binding style: twin-loop Wire-O metallic double-ring (`1`).
pub const SPIRAL_STYLE_TWIN_LOOP_WIRE_O: u8 = 1;
/// Spiral binding style: plastic comb spine + curved flat teeth (`2`).
pub const SPIRAL_STYLE_PLASTIC_COMB: u8 = 2;

/// Sampled knobs for deterministic procedural Spiral / Wire-O / Plastic-Comb binding.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, PartialEq, Default)]
pub struct SpiralBindingParams {
    pub enabled: bool,
    /// Binding edge: `0 = left`, `1 = right`, `2 = top`.
    pub edge: u8,
    /// Binding style: `0 = wire_spiral`, `1 = twin_loop_wire_o`, `2 = plastic_comb`.
    pub style: u8,
    pub pitch_px: f32,
    pub hole_rx: f32,
    pub hole_ry: f32,
    pub wire_thickness_px: f32,
    pub margin_inset_px: f32,
}

/// Sample and render deterministic procedural Spiral / Wire-O / Plastic-Comb
/// binding along a margin-safe edge (`0=left`, `1=right`, `2=top`).
///
/// `avail_margins_lrt` specifies `[avail_left, avail_right, avail_top]` safe
/// margin budgets in pixels (already clamped to `frame_quiet_px - frame_safe_px`).
/// Every synthesized pixel (punched holes, curved wire/comb loops, specular
/// ridge, and drop shadow) stays strictly within `[0, margin_inset_px)` of the
/// chosen edge so notation/clefs are never occluded.
pub fn apply_spiral_binding(
    buf: &mut [f32],
    w: u32,
    h: u32,
    rng: &mut ChaCha8Rng,
    spiral_prob: f32,
    avail_margins_lrt: [u32; 3],
    desk_rgb: [f32; 3],
) -> SpiralBindingParams {
    let prob = spiral_prob.clamp(0.0, 1.0);
    if prob <= 0.0 || w < 24 || h < 24 || buf.len() < (w as usize) * (h as usize) * 3 {
        return SpiralBindingParams::default();
    }
    if rng.gen::<f32>() >= prob {
        return SpiralBindingParams::default();
    }

    const MIN_MARGIN_PX: u32 = 6;
    // Bias left margin (65%), right margin (22%), top margin (13%), falling back to any edge with enough quiet margin.
    let roll: f32 = rng.gen();
    let order: [u8; 3] = if roll < 0.65 {
        [SPIRAL_EDGE_LEFT, SPIRAL_EDGE_RIGHT, SPIRAL_EDGE_TOP]
    } else if roll < 0.87 {
        [SPIRAL_EDGE_RIGHT, SPIRAL_EDGE_LEFT, SPIRAL_EDGE_TOP]
    } else {
        [SPIRAL_EDGE_TOP, SPIRAL_EDGE_LEFT, SPIRAL_EDGE_RIGHT]
    };

    let Some(edge) = order
        .into_iter()
        .find(|&e| avail_margins_lrt[e as usize] >= MIN_MARGIN_PX)
    else {
        return SpiralBindingParams::default();
    };

    let avail = avail_margins_lrt[edge as usize];
    let style = rng.gen_range(0..3u8);
    let min_dim = w.min(h) as f32;
    let span = if edge == SPIRAL_EDGE_TOP {
        w as f32
    } else {
        h as f32
    };

    let want_inset = (min_dim * rng.gen_range(0.032..0.058)).clamp(MIN_MARGIN_PX as f32, 96.0);
    let margin_inset_px = want_inset.min(avail as f32);
    if margin_inset_px < MIN_MARGIN_PX as f32 {
        return SpiralBindingParams::default();
    }

    let n_coils = rng.gen_range(12.0..24.0f32);
    let pitch_px = (span / n_coils).clamp(10.0, (span * 0.20).max(10.0));

    let (hole_rx, hole_ry, wire_thickness_px) = match style {
        SPIRAL_STYLE_WIRE_SPIRAL => {
            let rx =
                (margin_inset_px * rng.gen_range(0.16..0.22)).clamp(1.2, margin_inset_px * 0.25);
            let ry = (rx * rng.gen_range(0.95..1.15)).min(pitch_px * 0.28);
            let wt = (pitch_px * rng.gen_range(0.09..0.15)).clamp(1.2, (ry * 1.15).max(1.8));
            (rx, ry, wt)
        }
        SPIRAL_STYLE_TWIN_LOOP_WIRE_O => {
            let rx =
                (margin_inset_px * rng.gen_range(0.17..0.23)).clamp(1.3, margin_inset_px * 0.26);
            let ry = (rx * rng.gen_range(1.10..1.35)).min(pitch_px * 0.30);
            let wt = (pitch_px * rng.gen_range(0.06..0.10)).clamp(1.0, (ry * 0.65).max(1.4));
            (rx, ry, wt)
        }
        _ => {
            // Plastic comb: elongated rectangular punch slots + wide curved plastic teeth.
            let rx =
                (margin_inset_px * rng.gen_range(0.14..0.20)).clamp(1.2, margin_inset_px * 0.24);
            let ry = (pitch_px * rng.gen_range(0.24..0.34)).clamp(rx * 1.35, pitch_px * 0.38);
            let wt = (ry * rng.gen_range(1.30..1.65)).clamp(2.4, pitch_px * 0.54);
            (rx, ry, wt)
        }
    };

    let color_variant = rng.gen_range(0..5u8);
    let params = SpiralBindingParams {
        enabled: true,
        edge,
        style,
        pitch_px,
        hole_rx,
        hole_ry,
        wire_thickness_px,
        margin_inset_px,
    };
    render_spiral_binding(buf, w, h, &params, desk_rgb, color_variant);
    params
}

/// Render a pre-sampled [`SpiralBindingParams`] onto an RGB `f32` buffer (`0..=255`).
///
/// Strictly modifies only pixels within `[0, floor(margin_inset_px))` from the
/// binding edge (`0=left`, `1=right`, `2=top`), guaranteeing zero modification
/// outside the safe margin strip.
pub fn render_spiral_binding(
    buf: &mut [f32],
    w: u32,
    h: u32,
    params: &SpiralBindingParams,
    desk_rgb: [f32; 3],
    color_variant: u8,
) {
    if !params.enabled || params.margin_inset_px < 4.0 || params.pitch_px < 4.0 {
        return;
    }
    if w == 0 || h == 0 || buf.len() < (w as usize) * (h as usize) * 3 {
        return;
    }

    let dim_u = if params.edge == SPIRAL_EDGE_TOP { h } else { w };
    let dim_v = if params.edge == SPIRAL_EDGE_TOP { w } else { h };
    let max_u = (params.margin_inset_px.floor() as u32).min(dim_u);
    if max_u == 0 || dim_v == 0 {
        return;
    }

    let m = max_u as f32;
    let pitch = params.pitch_px.max(4.0);
    let rx = params.hole_rx.clamp(1.0, (m * 0.30).max(1.0));
    let ry = params.hole_ry.clamp(1.0, (pitch * 0.42).max(1.0));
    let hole_u = (m - rx - 1.8).max(m * 0.52).min((m - rx - 0.5).max(1.0));
    let wt = params.wire_thickness_px.max(1.0);

    // Metallic/plastic base color & specular intensity per style.
    let (base_col, spec_gain) = match params.style {
        SPIRAL_STYLE_PLASTIC_COMB => match color_variant % 5 {
            0..=2 => ([24.0f32, 26.0, 30.0], 78.0f32), // glossy black plastic
            3 => ([28.0, 38.0, 62.0], 68.0),           // dark navy plastic
            _ => ([218.0, 216.0, 210.0], 42.0),        // off-white plastic
        },
        _ => match color_variant % 5 {
            0..=1 => ([34.0f32, 36.0, 42.0], 95.0f32), // black anodized wire
            2..=3 => ([146.0, 152.0, 160.0], 92.0),    // brushed silver steel
            _ => ([64.0, 68.0, 74.0], 88.0),           // gunmetal wire
        },
    };

    let spine_u = m * 0.24;
    let half_pitch = pitch * 0.5;

    for v_i in 0..dim_v {
        let vf = v_i as f32 + 0.5;
        // Periodic coil center along the binding edge, inset by half_pitch from ends.
        let k = ((vf - half_pitch) / pitch).round().max(0.0);
        let vc = half_pitch + k * pitch;
        let dv = vf - vc;

        for u_i in 0..max_u {
            let uf = u_i as f32 + 0.5;
            let (px, py) = match params.edge {
                SPIRAL_EDGE_LEFT => (u_i, v_i),
                SPIRAL_EDGE_RIGHT => (w - 1 - u_i, v_i),
                _ => (v_i, u_i),
            };
            let idx = ((py * w + px) * 3) as usize;

            // --- 1. Punched hole showing desk color + inner depth shadow + subtle paper rim ---
            let du_h = uf - hole_u;
            let d_hole = match params.style {
                SPIRAL_STYLE_WIRE_SPIRAL => (du_h / rx).hypot(dv / ry),
                SPIRAL_STYLE_TWIN_LOOP_WIRE_O => {
                    let ax = (du_h / rx).abs();
                    let ay = (dv / ry).abs();
                    (ax.powi(4) + ay.powi(4)).powf(0.25)
                }
                _ => {
                    // Rounded rectangular slot for plastic comb.
                    let qx = (du_h.abs() - rx * 0.72).max(0.0) / (rx * 0.28).max(0.5);
                    let qy = (dv.abs() - ry * 0.78).max(0.0) / (ry * 0.22).max(0.5);
                    if du_h.abs() <= rx * 0.72 && dv.abs() <= ry * 0.78 {
                        (du_h.abs() / rx).max(dv.abs() / ry)
                    } else {
                        (qx.hypot(qy) - 1.0) * 0.28 + 1.0
                    }
                }
            };

            let inside_hole = d_hole <= 1.05;
            if d_hole <= 1.08 {
                let aa = ((1.08 - d_hole) / 0.16).clamp(0.0, 1.0);
                // Crescent depth shadow inside the punched paper thickness.
                let sh_u = ((du_h + rx * 0.30) / rx).clamp(-1.0, 1.0);
                let sh_v = ((dv + ry * 0.25) / ry).clamp(-1.0, 1.0);
                let inner_sh = (0.56 + 0.26 * (1.0 - (sh_u * sh_u + sh_v * sh_v).sqrt().min(1.0)))
                    .clamp(0.45, 0.85);
                for c in 0..3 {
                    let hole_c = (desk_rgb[c] * inner_sh).clamp(0.0, 255.0);
                    buf[idx + c] = (buf[idx + c] * (1.0 - aa) + hole_c * aa).clamp(0.0, 255.0);
                }
            } else if d_hole <= 1.32 {
                // Subtle beveled paper-cut rim around the punched hole.
                let rim_t = 1.0 - (d_hole - 1.08) / 0.24;
                let rim_delta = if du_h + dv < 0.0 {
                    -10.0 * rim_t
                } else {
                    12.0 * rim_t
                };
                for c in 0..3 {
                    buf[idx + c] = (buf[idx + c] + rim_delta).clamp(0.0, 255.0);
                }
            }

            // --- 2. Curved wire / twin-loop / plastic-comb bridge + specular ridge + drop shadow ---
            let u_end = hole_u + rx * 0.30;
            if uf > u_end + 2.5 {
                continue;
            }
            let t = (uf / hole_u.max(1.0)).clamp(0.0, 1.0);

            match params.style {
                SPIRAL_STYLE_WIRE_SPIRAL => {
                    // Helical slanted single coil arching from edge into hole.
                    let slant = (t - 0.5) * pitch * 0.26;
                    let arch_v = 4.0 * t * (1.0 - t) * pitch * 0.05;
                    let v_wire = slant + arch_v;
                    let dv_w = dv - v_wire;
                    let hw = (wt * 0.5).max(0.7);
                    let dw = dv_w.abs();

                    if uf <= u_end && dw <= hw + 0.6 {
                        let aa = ((hw + 0.6 - dw) / 1.2).clamp(0.0, 1.0);
                        let norm_r = (dw / hw).min(1.0);
                        let cyl = 0.58 + 0.42 * (1.0 - norm_r * norm_r).sqrt();
                        let arch_lit = 0.78 + 0.22 * (PI * t).sin();
                        let spec_d = (dv_w + hw * 0.30) / (hw * 0.32).max(0.4);
                        let spec =
                            (-spec_d * spec_d).exp() * spec_gain * (0.65 + 0.35 * (PI * t).sin());
                        for c in 0..3 {
                            let col = (base_col[c] * cyl * arch_lit + spec).clamp(0.0, 255.0);
                            buf[idx + c] = (buf[idx + c] * (1.0 - aa) + col * aa).clamp(0.0, 255.0);
                        }
                    } else if !inside_hole
                        && uf <= u_end + 1.5
                        && dv_w > hw
                        && dv_w <= hw + wt * 1.15
                    {
                        let st = 1.0 - (dv_w - hw) / (wt * 1.15).max(1.0);
                        let atten = 1.0 - 0.34 * st * st;
                        for c in 0..3 {
                            buf[idx + c] *= atten;
                        }
                    }
                }
                SPIRAL_STYLE_TWIN_LOOP_WIRE_O => {
                    // Twin parallel curved metallic loops entering each hole.
                    let sep = (ry * 0.50).max(wt * 0.85);
                    let hw = (wt * 0.5).max(0.6);
                    let arch = 4.0 * t * (1.0 - t) * (sep * 0.14);
                    let centers = [-sep + arch, sep - arch];
                    let mut painted = false;
                    for &c_off in &centers {
                        let dv_w = dv - c_off;
                        let dw = dv_w.abs();
                        if uf <= u_end && dw <= hw + 0.5 {
                            let aa = ((hw + 0.5 - dw) / 1.0).clamp(0.0, 1.0);
                            let norm_r = (dw / hw).min(1.0);
                            let cyl = 0.55 + 0.45 * (1.0 - norm_r * norm_r).sqrt();
                            let arch_lit = 0.76 + 0.24 * (PI * t).sin();
                            let spec_d = (dv_w + hw * 0.28) / (hw * 0.32).max(0.35);
                            let spec =
                                (-spec_d * spec_d).exp() * spec_gain * (0.6 + 0.4 * (PI * t).sin());
                            for c in 0..3 {
                                let col = (base_col[c] * cyl * arch_lit + spec).clamp(0.0, 255.0);
                                buf[idx + c] =
                                    (buf[idx + c] * (1.0 - aa) + col * aa).clamp(0.0, 255.0);
                            }
                            painted = true;
                            break;
                        }
                    }
                    if !painted && !inside_hole && uf <= u_end + 1.5 {
                        for &c_off in &centers {
                            let dv_w = dv - c_off;
                            if dv_w > hw && dv_w <= hw + wt * 1.1 {
                                let st = 1.0 - (dv_w - hw) / (wt * 1.1).max(1.0);
                                let atten = 1.0 - 0.30 * st * st;
                                for c in 0..3 {
                                    buf[idx + c] *= atten;
                                }
                                break;
                            }
                        }
                    }
                }
                _ => {
                    // Plastic comb: continuous outer spine + broad curved teeth into each slot.
                    let hw = (wt * 0.5 * (1.0 - 0.14 * t)).max(1.2);
                    let on_spine = uf <= spine_u;
                    let on_tooth = uf <= u_end && dv.abs() <= hw + 0.5;
                    if on_spine || on_tooth {
                        let aa = if on_spine {
                            1.0
                        } else {
                            ((hw + 0.5 - dv.abs()) / 1.0).clamp(0.0, 1.0)
                        };
                        // Curved glossy highlight ridge along the arched crest of the plastic comb.
                        let crest_d = (t - 0.36) / 0.16;
                        let spec = (-crest_d * crest_d).exp() * spec_gain;
                        let body_shade = 0.80 + 0.20 * (PI * t).sin();
                        let bevel = if !on_spine && (hw - dv.abs()).abs() < 1.2 {
                            -8.0
                        } else {
                            0.0
                        };
                        for c in 0..3 {
                            let col = (base_col[c] * body_shade + spec + bevel).clamp(0.0, 255.0);
                            buf[idx + c] = (buf[idx + c] * (1.0 - aa) + col * aa).clamp(0.0, 255.0);
                        }
                    } else if !inside_hole && uf <= u_end + 2.0 {
                        let sh_v = dv - hw;
                        if sh_v > 0.0 && sh_v <= 3.5 {
                            let st = 1.0 - sh_v / 3.5;
                            let atten = 1.0 - 0.32 * st * st;
                            for c in 0..3 {
                                buf[idx + c] *= atten;
                            }
                        } else if uf > spine_u && uf <= spine_u + 3.0 {
                            let st = 1.0 - (uf - spine_u) / 3.0;
                            let atten = 1.0 - 0.24 * st * st;
                            for c in 0..3 {
                                buf[idx + c] *= atten;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Deterministic fast 2D hash returning a zero-mean value in `[-1.0, 1.0]`.
#[inline]
fn sticky_hash(x: u32, y: u32, seed: u64) -> f32 {
    let mut z = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (y as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ seed;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let u = ((z >> 40) as f32) * (1.0 / ((1u64 << 24) as f32));
    u * 2.0 - 1.0
}

/// `px` is the pixel-scale factor (1.0 = native): the motion-blur radius
/// and sensor-banding period scale with it; `px = 1.0` is bit-identical to
/// the legacy sampling. Relative-geometry knobs (tape, holes, fingerprints)
/// and degeneracy floors stay in output pixels by design.
pub fn apply(
    buf: &mut [f32],
    w: u32,
    h: u32,
    rng: &mut ChaCha8Rng,
    strength: f32,
    px: f32,
) -> CaptureParams {
    apply_with_sticky_prob(buf, w, h, rng, strength, px, DEFAULT_STICKY_PROB)
}

/// Like [`apply`], with an explicit `sticky_prob` in `[0.0, 1.0]` controlling
/// how often a corner sticky note is placed.
pub fn apply_with_sticky_prob(
    buf: &mut [f32],
    w: u32,
    h: u32,
    rng: &mut ChaCha8Rng,
    strength: f32,
    px: f32,
    sticky_prob: f32,
) -> CaptureParams {
    apply_with_probs(buf, w, h, rng, strength, px, sticky_prob, DEFAULT_HOLE_PROB)
}

/// Like [`apply`], with explicit `sticky_prob` and `hole_prob` in `[0.0, 1.0]`
/// controlling how often a corner sticky note or binder punch hole is placed.
#[allow(clippy::too_many_arguments)]
pub fn apply_with_probs(
    buf: &mut [f32],
    w: u32,
    h: u32,
    rng: &mut ChaCha8Rng,
    strength: f32,
    px: f32,
    sticky_prob: f32,
    hole_prob: f32,
) -> CaptureParams {
    apply_with_probs_and_tears(
        buf,
        w,
        h,
        rng,
        strength,
        px,
        sticky_prob,
        hole_prob,
        &[],
        0,
    )
    .0
}

/// Compute translucent mending tape placement `(edge, height_px, start_frac, len_frac)`
/// centered over a carved margin tear notch so the tape strip bridges both sides
/// of the tear mouth and extends past the full tear depth.
pub(crate) fn compute_tear_mend_tape(
    w: u32,
    h: u32,
    tear: &TearNotchSpec,
    rng: &mut ChaCha8Rng,
) -> (u8, u32, f32, f32) {
    let edge = tear.edge % 4;
    let along_max = if edge.is_multiple_of(2) {
        w as f32
    } else {
        h as f32
    }
    .max(1.0);
    let base = w.min(h).max(1) as f32;
    let span_px = (tear.mouth * rng.gen_range(2.2..3.4))
        .max(base * rng.gen_range(0.05..0.11))
        .min(along_max * 0.45)
        .max(4.0);
    let half_mouth = (tear.mouth * 0.5).max(1.0);
    let req_lo = (tear.along - half_mouth - 2.0).max(0.0);
    let req_hi = (tear.along + half_mouth + 2.0).min(along_max);
    let jitter = rng.gen_range(-0.12..0.12) * span_px;
    let mut start_px = (tear.along + jitter - span_px * 0.5).max(0.0);
    let mut end_px = (start_px + span_px).min(along_max);
    if start_px > req_lo {
        start_px = req_lo;
        end_px = (start_px + span_px).min(along_max);
    }
    if end_px < req_hi {
        end_px = req_hi;
        start_px = (end_px - span_px).max(0.0);
    }
    let start_frac = (start_px / along_max).clamp(0.0, 1.0);
    let len_frac = ((end_px - start_px) / along_max).clamp((1.0 / along_max).min(1.0), 1.0 - start_frac);
    let height_px = ((tear.depth * rng.gen_range(1.25..1.65)).max(base * rng.gen_range(0.022..0.048)))
        .ceil()
        .clamp(4.0, (base * 0.14).max(4.0)) as u32;
    (edge, height_px.min(w.min(h)), start_frac, len_frac)
}

/// Render a translucent frosted or aged cellophane tape strip along one edge
/// with serrated dispenser-torn ends, milky adhesive rims, and diagonal specular sheen.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_tape_strip(
    buf: &mut [f32],
    w: u32,
    h: u32,
    tape_edge: u8,
    sticky_tone: u8,
    tape_height: u32,
    tape_start_frac: f32,
    tape_len_frac: f32,
    tape_opacity: f32,
) {
    if w == 0 || h == 0 || tape_height == 0 || buf.len() < (w as usize) * (h as usize) * 3 {
        return;
    }
    let clear_frosted = (tape_edge + sticky_tone).is_multiple_of(3);
    let tape_rgb: [f32; 3] = if clear_frosted {
        [235.0, 233.0, 226.0]
    } else {
        [225.0, 205.0, 165.0]
    };
    let t = tape_height.min(w.min(h));
    let along = if tape_edge.is_multiple_of(2) { w } else { h };
    let a0 = ((tape_start_frac * along as f32) as u32).min(along);
    let a1 = ((tape_start_frac + tape_len_frac) * along as f32) as u32;
    let (a0, a1) = (a0.min(along), a1.min(along).max(a0 + 1));
    let tooth_p = (t / 6).max(3) as f32;
    let span = (a1 - a0).max(1) as f32;
    let t_f = t.max(1) as f32;
    let mut paint_tape = |px: u32, py: u32, u: u32, a: u32| {
        let serr = ((u as f32 % tooth_p) - tooth_p * 0.5).abs() / (tooth_p * 0.5);
        let trim = (serr * 3.5) as u32;
        if a < a0 + trim || a + trim >= a1 {
            return;
        }
        if px < w && py < h {
            let end_frost = if a < a0 + trim + 2 || a + trim + 2 >= a1 {
                1.0
            } else {
                0.0
            };
            let rim_frost = if u < 2 || u + 2 >= t { 1.0 } else { 0.0 };
            let alpha = (tape_opacity + 0.08 * end_frost + 0.05 * rim_frost).min(0.65);
            let un = (u as f32 / t_f) - 0.5;
            let an = ((a - a0) as f32 / span) - 0.5;
            let sheen_d = (an * 0.82 + un * 0.57) * 4.5;
            let spec = (-sheen_d * sheen_d).exp() * (24.0 + 9.0 * (an * 18.0).sin());
            let i = (py * w + px) as usize * 3;
            for c in 0..3 {
                buf[i + c] =
                    (buf[i + c] * (1.0 - alpha) + tape_rgb[c] * alpha + spec).clamp(0.0, 255.0);
            }
        }
    };
    match tape_edge % 4 {
        0 => {
            for u in 0..t {
                for a in a0..a1 {
                    paint_tape(a, u, u, a);
                }
            }
        }
        1 => {
            for u in 0..t {
                for a in a0..a1 {
                    paint_tape(w - 1 - u.min(w - 1), a, u, a);
                }
            }
        }
        2 => {
            for u in 0..t {
                for a in a0..a1 {
                    paint_tape(a, h - 1 - u.min(h - 1), u, a);
                }
            }
        }
        _ => {
            for u in 0..t {
                for a in a0..a1 {
                    paint_tape(u, a, u, a);
                }
            }
        }
    }
}

/// Like [`apply_with_probs`], additionally bridging any `mended_tears` with
/// translucent mending tape strips. When `mended_tears` is non-empty, the
/// primary `CaptureParams` tape fields track `mended_tears[0]`, and any extra
/// mended tape strips `(edge, height, start_frac, len_frac)` are returned in the
/// second tuple element so callers can stamp artifact masks.
#[allow(clippy::too_many_arguments)]
pub fn apply_with_probs_and_tears(
    buf: &mut [f32],
    w: u32,
    h: u32,
    rng: &mut ChaCha8Rng,
    strength: f32,
    px: f32,
    sticky_prob: f32,
    hole_prob: f32,
    mended_tears: &[TearNotchSpec],
    tear_mend_seed: u64,
) -> (CaptureParams, Vec<(u8, u32, f32, f32)>) {
    use rand::SeedableRng;
    let s = strength.clamp(0.0, 1.0);
    if s <= 0.0 || w < 8 || h < 8 || buf.len() < w as usize * h as usize * 3 {
        return (off(), Vec::new());
    }
    let sticky_prob = sticky_prob.clamp(0.0, 1.0);
    let hole_prob = hole_prob.clamp(0.0, 1.0);
    let base = w.min(h) as f32;
    let band = (w as f32 * 0.10) as u32;
    let vband = (h as f32 * 0.10) as u32;
    let fedge = rng.gen_range(0..4u8);
    let (fx, fy) = match fedge {
        0 => (
            ru(rng, 2, band.max(3), w),
            ru(rng, vband, h.saturating_sub(vband), h),
        ),
        1 => (
            ru(rng, w.saturating_sub(band), w.saturating_sub(2), w),
            ru(rng, vband, h.saturating_sub(vband), h),
        ),
        2 => (
            ru(rng, band, w.saturating_sub(band), w),
            ru(rng, 2, vband.max(3), h),
        ),
        _ => (
            ru(rng, band, w.saturating_sub(band), w),
            ru(rng, h.saturating_sub(vband), h.saturating_sub(2), h),
        ),
    };
    let frx = (base * rng.gen_range(0.03..0.06)).clamp(3.0, base) as u32;
    let hm = (base * 0.03) as u32;
    let hr = (base * rng.gen_range(0.008..0.02)).clamp(3.0, (base * 0.05).max(4.0)) as u32;
    let hedge = rng.gen_range(0..4u8);
    let (hx, hy) = match hedge {
        0 => (ru(rng, hm, hm + hr + 3, w), ru(rng, hm, h / 3, h)),
        1 => (
            ru(rng, w.saturating_sub(hm + hr + 3), w.saturating_sub(hm), w),
            ru(rng, hm, h / 3, h),
        ),
        2 => (ru(rng, hm, w / 3, w), ru(rng, hm, hm + hr + 3, h)),
        _ => (
            ru(rng, hm, w / 3, w),
            ru(rng, h.saturating_sub(hm + hr + 3), h.saturating_sub(hm), h),
        ),
    };
    let hole_roll: f32 = rng.gen();
    let sticky_roll: f32 = rng.gen();
    let sticky_size_frac: f32 = rng.gen_range(0.08..0.16);
    let mut p = CaptureParams {
        enabled: true,
        motion_angle_deg: rng.gen_range(0.0..180.0),
        motion_radius: 1 + (rng.gen::<f32>() * 2.0 * s * px) as u32,
        fingerprint_edge: fedge,
        fingerprint_x: fx,
        fingerprint_y: fy,
        fingerprint_rx: frx,
        fingerprint_ry: (frx as f32 * 1.25).clamp(3.0, base) as u32,
        fingerprint_oil: rng.gen_range(6.0..18.0) * s,
        tape_height: (base * rng.gen_range(0.02..0.05)).clamp(2.0, base) as u32,
        tape_opacity: rng.gen_range(0.15..0.30) * (0.4 + 0.6 * s),
        tape_edge: rng.gen_range(0..4u8),
        tape_start_frac: rng.gen_range(0.0..0.55),
        tape_len_frac: rng.gen_range(0.30..0.55),
        residue_count: 0,
        residue_rects: Vec::new(),
        hole_x: hx,
        hole_y: hy,
        hole_radius: if hole_prob > 0.0 && hole_roll < hole_prob {
            hr
        } else {
            0
        },
        sticky_corner: rng.gen_range(0..4u8),
        sticky_size: if sticky_prob > 0.0 && sticky_roll < sticky_prob {
            (base * sticky_size_frac).clamp(4.0, base) as u32
        } else {
            0
        },
        sticky_tone: rng.gen_range(0..4u8),
        exposure_lift: rng.gen_range(-1.0..1.0) * 15.0 * s,
        exposure_compress: 1.0 - rng.gen_range(0.0..0.12) * s,
        banding_amplitude: rng.gen_range(0.8..2.4) * s,
        banding_period: rng
            .gen_range((3.0 * px).round().max(2.0) as u32..(7.0 * px).round().max(3.0) as u32),
        tape_serrated: true,
        hole_desk_through: false,
    };
    // Fuse exposure error + sensor banding into the motion-blur snapshot build
    // (1 pass instead of 3 DRAM passes, bit-identical arithmetic).
    let mut snap = vec![0.0f32; (w as usize) * (h as usize) * 3];
    let inv_bp = 2.0 * PI / p.banding_period as f32;
    for y in 0..h {
        let off = p.banding_amplitude * (y as f32 * inv_bp).sin();
        let row_base = (y * w) as usize * 3;
        let row_end = row_base + (w as usize) * 3;
        for (dst_v, &src_v) in snap[row_base..row_end]
            .iter_mut()
            .zip(buf[row_base..row_end].iter())
        {
            let exp_v =
                ((src_v - 128.0) * p.exposure_compress + 128.0 + p.exposure_lift).clamp(0.0, 255.0);
            *dst_v = (exp_v + off).clamp(0.0, 255.0);
        }
    }
    // Motion blur: directional box blur along the seeded angle.
    let th = p.motion_angle_deg * PI / 180.0;
    let (dx, dy) = (th.cos(), th.sin());
    let r = p.motion_radius as i32;
    let inv_taps = 1.0 / (2 * r + 1) as f32;
    let offs: Vec<(i32, i32)> = (-r..=r)
        .map(|k| {
            (
                (dx * k as f32).round() as i32,
                (dy * k as f32).round() as i32,
            )
        })
        .collect();
    let wi = w as i32;
    let hi = h as i32;
    let ws = w as usize;
    for y in 0..hi {
        let y_interior = y >= r && y + r < hi;
        for x in 0..wi {
            let mut acc = [0.0f32; 3];
            if y_interior && x >= r && x + r < wi {
                for &(ox, oy) in &offs {
                    let j = ((y + oy) as usize * ws + (x + ox) as usize) * 3;
                    acc[0] += snap[j];
                    acc[1] += snap[j + 1];
                    acc[2] += snap[j + 2];
                }
            } else {
                for &(ox, oy) in &offs {
                    let nx = (x + ox).clamp(0, wi - 1) as usize;
                    let ny = (y + oy).clamp(0, hi - 1) as usize;
                    let j = (ny * ws + nx) * 3;
                    acc[0] += snap[j];
                    acc[1] += snap[j + 1];
                    acc[2] += snap[j + 2];
                }
            }
            let i = (y as usize * ws + x as usize) * 3;
            buf[i] = acc[0] * inv_taps;
            buf[i + 1] = acc[1] * inv_taps;
            buf[i + 2] = acc[2] * inv_taps;
        }
    }
    // Fingerprint: fingertip ellipse of concentric arc ridges + oil brightening.
    let (erx, ery) = (p.fingerprint_rx as f32, p.fingerprint_ry as f32);
    for oy in -(ery as i32)..=ery as i32 {
        for ox in -(erx as i32)..=erx as i32 {
            let t = ((ox as f32 / erx).powi(2) + (oy as f32 / ery).powi(2)).sqrt();
            if t <= 1.0 {
                let ridge = 0.5 + 0.5 * (t * 16.0 * PI).sin();
                let add = p.fingerprint_oil * (0.55 + 0.45 * ridge);
                let (px, py) = (p.fingerprint_x as i32 + ox, p.fingerprint_y as i32 + oy);
                if px >= 0 && py >= 0 && px < w as i32 && py < h as i32 {
                    let i = (py as u32 * w + px as u32) as usize * 3;
                    for c in 0..3 {
                        buf[i + c] = (buf[i + c] + add).clamp(0.0, 255.0);
                    }
                }
            }
        }
    }
    // Tape strip v2: if mended tears are provided, bridge the exact tear
    // coordinates with translucent mending tape; otherwise place a margin strip.
    let mut extra_tapes: Vec<(u8, u32, f32, f32)> = Vec::new();
    if let Some((first_tear, rest_tears)) = mended_tears.split_first() {
        let mut mend_rng = ChaCha8Rng::seed_from_u64(tear_mend_seed ^ 0x5441_5045_4D45_4E44);
        let (edge, height_px, start_frac, len_frac) =
            compute_tear_mend_tape(w, h, first_tear, &mut mend_rng);
        p.tape_edge = edge;
        p.tape_height = height_px;
        p.tape_start_frac = start_frac;
        p.tape_len_frac = len_frac;
        paint_tape_strip(
            buf,
            w,
            h,
            p.tape_edge,
            p.sticky_tone,
            p.tape_height,
            p.tape_start_frac,
            p.tape_len_frac,
            p.tape_opacity,
        );
        for extra in rest_tears {
            let spec = compute_tear_mend_tape(w, h, extra, &mut mend_rng);
            paint_tape_strip(
                buf,
                w,
                h,
                spec.0,
                p.sticky_tone,
                spec.1,
                spec.2,
                spec.3,
                p.tape_opacity,
            );
            extra_tapes.push(spec);
        }
    } else {
        paint_tape_strip(
            buf,
            w,
            h,
            p.tape_edge,
            p.sticky_tone,
            p.tape_height,
            p.tape_start_frac,
            p.tape_len_frac,
            p.tape_opacity,
        );
    }
    // Tape residue: aged adhesive ghosts where tape was removed — yellowed
    // translucent rectangles with a darker adhesive border and slight gloss.
    // Translucent by design: document content stays readable underneath.
    {
        let n_res = if rng.gen::<f32>() < s * 0.45 {
            rng.gen_range(1..=2)
        } else {
            0
        };
        const RESIN: [f32; 3] = [235.0, 220.0, 178.0];
        for _ in 0..n_res {
            let rw = (base * rng.gen_range(0.08..0.25)).clamp(4.0, w as f32) as u32;
            let rh = (base * rng.gen_range(0.03..0.08)).clamp(3.0, h as f32) as u32;
            let edge = rng.gen_range(0..4u8);
            let (rx, ry) = match edge {
                0 => (
                    rng.gen_range(0..w.saturating_sub(rw).max(1)),
                    rng.gen_range(0..(h / 6).max(2)),
                ),
                1 => (
                    rng.gen_range(0..w.saturating_sub(rw).max(1)),
                    h.saturating_sub(rh + rng.gen_range(0..(h / 6).max(1))),
                ),
                2 => (
                    rng.gen_range(0..(w / 6).max(2)),
                    rng.gen_range(0..h.saturating_sub(rh).max(1)),
                ),
                _ => (
                    w.saturating_sub(rw + rng.gen_range(0..(w / 6).max(1))),
                    rng.gen_range(0..h.saturating_sub(rh).max(1)),
                ),
            };
            let alpha = rng.gen_range(0.10..0.22) * (0.4 + 0.6 * s);
            for y in ry..(ry + rh).min(h) {
                for x in rx..(rx + rw).min(w) {
                    let i = (y * w + x) as usize * 3;
                    let border = x == rx
                        || y == ry
                        || x + 1 >= (rx + rw).min(w)
                        || y + 1 >= (ry + rh).min(h);
                    for c in 0..3 {
                        buf[i + c] = buf[i + c] * (1.0 - alpha) + RESIN[c] * alpha;
                        if border {
                            buf[i + c] *= 0.85;
                        } else {
                            buf[i + c] = (buf[i + c] + 8.0 * alpha).clamp(0.0, 255.0);
                        }
                    }
                }
            }
            p.residue_count += 1;
            p.residue_rects.push([rx, ry, rw, rh]);
        }
    }
    // Staple/punch hole: dark circle with a light rim, margin-safe.
    if p.hole_radius > 0 {
        let hrr = p.hole_radius as f32;
        for oy in -(p.hole_radius as i32 + 2)..=p.hole_radius as i32 + 2 {
            for ox in -(p.hole_radius as i32 + 2)..=p.hole_radius as i32 + 2 {
                let d = ((ox * ox + oy * oy) as f32).sqrt();
                let (px, py) = (p.hole_x as i32 + ox, p.hole_y as i32 + oy);
                if px < 0 || py < 0 || px >= w as i32 || py >= h as i32 {
                    continue;
                }
                let i = (py as u32 * w + px as u32) as usize * 3;
                if d <= hrr {
                    for c in 0..3 {
                        buf[i + c] = 25.0 + buf[i + c] * 0.1;
                    }
                } else if d <= hrr + 2.0 {
                    for c in 0..3 {
                        buf[i + c] = (buf[i + c] + 40.0).clamp(0.0, 255.0);
                    }
                }
            }
        }
    }
    // Sticky note: muted matte paper square overlapping a corner margin, with
    // soft directional drop shadow, subtle paper grain, and natural curl shading.
    const PASTEL: [[f32; 3]; 4] = [
        [238.0, 226.0, 178.0], // muted pale buff / cream-yellow
        [228.0, 198.0, 200.0], // muted dusty rose
        [206.0, 220.0, 198.0], // muted sage
        [202.0, 214.0, 226.0], // muted pale blue
    ];
    let sz = p.sticky_size.min(w).min(h);
    if sz > 0 {
        let col = PASTEL[p.sticky_tone as usize % PASTEL.len()];
        let (ox, oy) = match p.sticky_corner % 4 {
            0 => (0, 0),
            1 => (w - sz, 0),
            2 => (0, h - sz),
            _ => (w - sz, h - sz),
        };
        let sticky_seed: u64 = rng.gen();
        let px_scale = px.max(0.5);
        let shadow_px = ((2.0 + rng.gen::<f32>() * 2.0) * px_scale).clamp(2.0, 6.0);
        let shadow_rad = shadow_px.ceil() as i32;
        let shadow_alpha = rng.gen_range(0.16..0.26);
        let grain_amp = rng.gen_range(3.5..6.5);
        let fiber_phase = rng.gen_range(0.0..std::f32::consts::TAU);

        // Directional shadow offset biased toward the interior of the page (bottom/right
        // when at top-left, and always visible along the note's free edges).
        let (sdx, sdy) = (
            if ox == 0 {
                1.5 * px_scale
            } else {
                -1.5 * px_scale
            },
            if oy == 0 {
                2.0 * px_scale
            } else {
                -1.5 * px_scale
            },
        );

        // Pass 1: soft 2-4 px drop shadow outside the sticky note footprint.
        let sx0 = (ox as i32 - shadow_rad).max(0) as u32;
        let sy0 = (oy as i32 - shadow_rad).max(0) as u32;
        let sx1 = ((ox + sz) as i32 + shadow_rad).min(w as i32) as u32;
        let sy1 = ((oy + sz) as i32 + shadow_rad).min(h as i32) as u32;
        let rx0 = ox as f32 + sdx;
        let ry0 = oy as f32 + sdy;
        let rx1 = (ox + sz) as f32 + sdx;
        let ry1 = (oy + sz) as f32 + sdy;
        for y in sy0..sy1 {
            for x in sx0..sx1 {
                if x >= ox && x < ox + sz && y >= oy && y < oy + sz {
                    continue;
                }
                let fx = x as f32 + 0.5;
                let fy = y as f32 + 0.5;
                let dx = if fx < rx0 {
                    rx0 - fx
                } else if fx > rx1 {
                    fx - rx1
                } else {
                    0.0
                };
                let dy = if fy < ry0 {
                    ry0 - fy
                } else if fy > ry1 {
                    fy - ry1
                } else {
                    0.0
                };
                let d = (dx * dx + dy * dy).sqrt();
                if d < shadow_px {
                    let t = 1.0 - d / shadow_px;
                    let atten = 1.0 - shadow_alpha * t * t;
                    let i = (y * w + x) as usize * 3;
                    buf[i] = (buf[i] * atten).clamp(0.0, 255.0);
                    buf[i + 1] = (buf[i + 1] * atten).clamp(0.0, 255.0);
                    buf[i + 2] = (buf[i + 2] * atten).clamp(0.0, 255.0);
                }
            }
        }

        // Pass 2: matte paper body with subtle curl/luminance gradient, per-pixel
        // paper grain, and softened 1-px free-edge anti-aliasing.
        let inv_sz = 1.0 / (sz.max(1) as f32);
        let free_left = ox > 0;
        let free_right = ox + sz < w;
        let free_top = oy > 0;
        let free_bottom = oy + sz < h;
        for y in oy..oy + sz {
            let v = (y - oy) as f32 * inv_sz;
            let curl_v = if oy == 0 { v } else { 1.0 - v };
            let on_free_y = (free_top && y == oy) || (free_bottom && y + 1 == oy + sz);
            for x in ox..ox + sz {
                let u = (x - ox) as f32 * inv_sz;
                let curl_u = if ox == 0 { u } else { 1.0 - u };
                let on_free_x = (free_left && x == ox) || (free_right && x + 1 == ox + sz);

                // Smooth paper curl & directional luminance rolloff (~5-7% across note).
                let curl_shade = 1.025
                    - 0.035 * curl_v
                    - 0.045 * (curl_v * curl_v * 0.65 + curl_u * curl_u * 0.35);
                // Subtle low-frequency paper wave + fine per-pixel matte tooth grain.
                let fiber = ((x as f32 * 0.17 + fiber_phase).sin()
                    * (y as f32 * 0.13 - fiber_phase).cos())
                    * 2.2;
                let grain = sticky_hash(x, y, sticky_seed) * grain_amp;
                let chroma_jitter = sticky_hash(x, y, sticky_seed ^ 0x55AA_55AA_1234_5678) * 1.1;

                // Soften the 1-px outer free border so corners never look razor-sharp.
                let alpha = if on_free_x && on_free_y {
                    0.55
                } else if on_free_x || on_free_y {
                    0.78
                } else {
                    0.96
                };

                let i = (y * w + x) as usize * 3;
                let r = (col[0] * curl_shade + fiber + grain + chroma_jitter).clamp(0.0, 255.0);
                let g = (col[1] * curl_shade + fiber + grain).clamp(0.0, 255.0);
                let b = (col[2] * curl_shade + fiber + grain - chroma_jitter).clamp(0.0, 255.0);
                buf[i] = (buf[i] * (1.0 - alpha) + r * alpha).clamp(0.0, 255.0);
                buf[i + 1] = (buf[i + 1] * (1.0 - alpha) + g * alpha).clamp(0.0, 255.0);
                buf[i + 2] = (buf[i + 2] * (1.0 - alpha) + b * alpha).clamp(0.0, 255.0);
            }
        }
    }
    (p, extra_tapes)
}

struct CornerLiftFrame {
    p0: (f32, f32),
    e1: (f32, f32),
    e2: (f32, f32),
}

#[inline]
fn corner_lift_frame(
    w: u32,
    h: u32,
    corner_idx: usize,
    corner_quad: Option<[(f32, f32); 4]>,
) -> Option<CornerLiftFrame> {
    let idx = corner_idx % 4;
    if let Some(q) = corner_quad {
        let p = q[idx];
        let next = q[(idx + 1) % 4];
        let prev = q[(idx + 3) % 4];
        let (d1x, d1y) = (next.0 - p.0, next.1 - p.1);
        let (d2x, d2y) = (prev.0 - p.0, prev.1 - p.1);
        let l1 = d1x.hypot(d1y);
        let l2 = d2x.hypot(d2y);
        if l1 < 4.0 || l2 < 4.0 {
            return None;
        }
        let e1 = (d1x / l1, d1y / l1);
        let e2 = (d2x / l2, d2y / l2);
        let det = e1.0 * e2.1 - e1.1 * e2.0;
        if det.abs() < 0.1 {
            return None;
        }
        Some(CornerLiftFrame { p0: p, e1, e2 })
    } else {
        let wf = (w.saturating_sub(1)) as f32;
        let hf = (h.saturating_sub(1)) as f32;
        let (p0, e1, e2) = match idx {
            0 => ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)),
            1 => ((wf, 0.0), (-1.0, 0.0), (0.0, 1.0)),
            2 => ((wf, hf), (-1.0, 0.0), (0.0, -1.0)),
            _ => ((0.0, hf), (1.0, 0.0), (0.0, -1.0)),
        };
        Some(CornerLiftFrame { p0, e1, e2 })
    }
}

/// Apply a smooth, uncreased corner-lift curl with a cast triangle shadow.
///
/// The curl radius `r` is sampled in `[0.10 * W, 0.22 * W]` and clamped
/// strictly inside `quiet_margins = [left, top, right, bottom]` minus `safe_px`
/// AND strictly outside `content_bbox` in local `(lx, ly)` frame coordinates,
/// so zero document content pixels are ever displaced, shadowed, or occluded.
/// `corner_idx` uses `[0=TL, 1=TR, 2=BR, 3=BL]` matching `visible_page_quads_out()`.
#[allow(clippy::too_many_arguments)]
pub fn apply_corner_lift_curl(
    buf: &mut [f32],
    w: u32,
    h: u32,
    rng: &mut ChaCha8Rng,
    corner_idx: usize,
    quiet_margins: [u32; 4],
    safe_px: u32,
    desk_rgb: [f32; 3],
    corner_quad: Option<[(f32, f32); 4]>,
    content_bbox: Option<[u32; 4]>,
    strength: f32,
    mut art_mask: Option<(&mut [u16], u16)>,
) -> CornerLiftCurlOutcome {
    let none = || CornerLiftCurlOutcome {
        corner: "none".to_string(),
        radius_px: 0.0,
    };
    let s = strength.clamp(0.0, 1.0);
    if s <= 0.05 || w < 16 || h < 16 || buf.len() < (w as usize) * (h as usize) * 3 {
        return none();
    }
    let idx = corner_idx % 4;
    let corner_name = match idx {
        0 => "tl",
        1 => "tr",
        2 => "br",
        _ => "bl",
    };
    let Some(CornerLiftFrame { p0, e1, e2 }) = corner_lift_frame(w, h, idx, corner_quad) else {
        return none();
    };
    if !p0.0.is_finite()
        || !p0.1.is_finite()
        || p0.0 < 0.0
        || p0.0 > w as f32
        || p0.1 < 0.0
        || p0.1 > h as f32
    {
        return none();
    }
    let det = e1.0 * e2.1 - e1.1 * e2.0;
    let inv_det = 1.0 / det;

    let mut max_r = match idx {
        0 => quiet_margins[0].min(quiet_margins[1]),
        1 => quiet_margins[2].min(quiet_margins[1]),
        2 => quiet_margins[2].min(quiet_margins[3]),
        _ => quiet_margins[0].min(quiet_margins[3]),
    }
    .saturating_sub(safe_px) as f32;

    if let Some([cbx0, cby0, cbx1, cby1]) = content_bbox {
        if cbx1 >= cbx0 && cby1 >= cby0 {
            let safe = (safe_px as f32).max(2.0);
            let to_local = |gx: f32, gy: f32| -> (f32, f32) {
                let dx = gx - p0.0;
                let dy = gy - p0.1;
                (
                    (dx * e2.1 - dy * e2.0) * inv_det,
                    (e1.0 * dy - e1.1 * dx) * inv_det,
                )
            };
            let corners = [
                to_local(cbx0 as f32, cby0 as f32),
                to_local(cbx1 as f32, cby0 as f32),
                to_local(cbx1 as f32, cby1 as f32),
                to_local(cbx0 as f32, cby1 as f32),
            ];
            let mut min_diag = f32::INFINITY;
            if p0.0 >= cbx0 as f32
                && p0.0 <= cbx1 as f32
                && p0.1 >= cby0 as f32
                && p0.1 <= cby1 as f32
            {
                min_diag = 0.0;
            }
            for &(lx_c, ly_c) in &corners {
                if lx_c >= 0.0 && ly_c >= 0.0 {
                    min_diag = min_diag.min(lx_c + ly_c);
                }
            }
            for ei in 0..4 {
                let (lxa, lya) = corners[ei];
                let (lxb, lyb) = corners[(ei + 1) % 4];
                if (lxa < 0.0) != (lxb < 0.0) {
                    let t = (-lxa / (lxb - lxa)).clamp(0.0, 1.0);
                    let ly_hit = lya + t * (lyb - lya);
                    if ly_hit >= 0.0 {
                        min_diag = min_diag.min(ly_hit);
                    }
                }
                if (lya < 0.0) != (lyb < 0.0) {
                    let t = (-lya / (lyb - lya)).clamp(0.0, 1.0);
                    let lx_hit = lxa + t * (lxb - lxa);
                    if lx_hit >= 0.0 {
                        min_diag = min_diag.min(lx_hit);
                    }
                }
            }
            if min_diag.is_finite() {
                max_r = max_r.min((min_diag - safe).max(0.0));
            }
        }
    }

    let page_w = if let Some(q) = corner_quad {
        let top_w = (q[1].0 - q[0].0).hypot(q[1].1 - q[0].1);
        let bot_w = (q[2].0 - q[3].0).hypot(q[2].1 - q[3].1);
        0.5 * (top_w + bot_w)
    } else {
        w as f32
    };
    let r_want = page_w * rng.gen_range(0.10..=0.22);
    let r = r_want.min(max_r);
    if r < 8.0 {
        return none();
    }
    let lift_frac = rng.gen_range(0.18..0.32) * (0.45 + 0.55 * s);
    let light_inward = rng.gen_bool(0.5);
    let shadow_depth = rng.gen_range(0.38..0.56) * (0.5 + 0.5 * s);
    let shadow_ext = r * lift_frac * rng.gen_range(0.55..0.90);

    // Compute tight pixel bounding box around the corner triangle + external cast shadow.
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let pad_out = shadow_ext.max(4.0);
    for (lx, ly) in [
        (-pad_out, -pad_out),
        (r + 2.0, -pad_out),
        (-pad_out, r + 2.0),
        (r + 2.0, r + 2.0),
    ] {
        let gx = p0.0 + lx * e1.0 + ly * e2.0;
        let gy = p0.1 + lx * e1.1 + ly * e2.1;
        min_x = min_x.min(gx);
        min_y = min_y.min(gy);
        max_x = max_x.max(gx);
        max_y = max_y.max(gy);
    }
    let bx0 = (min_x.floor() as i32).clamp(0, w as i32 - 1) as u32;
    let by0 = (min_y.floor() as i32).clamp(0, h as i32 - 1) as u32;
    let bx1 = (max_x.ceil() as i32).clamp(0, w as i32 - 1) as u32;
    let by1 = (max_y.ceil() as i32).clamp(0, h as i32 - 1) as u32;
    if bx1 <= bx0 || by1 <= by0 {
        return none();
    }
    let bw = (bx1 - bx0 + 1) as usize;
    let bh = (by1 - by0 + 1) as usize;
    let mut snap = vec![0.0f32; bw * bh * 3];
    for sy in 0..bh {
        let gy = by0 + sy as u32;
        let src_off = ((gy as usize) * (w as usize) + (bx0 as usize)) * 3;
        let dst_off = sy * bw * 3;
        snap[dst_off..dst_off + bw * 3].copy_from_slice(&buf[src_off..src_off + bw * 3]);
    }

    let sample_snap = |gx: f32, gy: f32| -> [f32; 3] {
        let sx = (gx - bx0 as f32).clamp(0.0, (bw - 1) as f32);
        let sy = (gy - by0 as f32).clamp(0.0, (bh - 1) as f32);
        let x0 = (sx.floor() as usize).min(bw - 1);
        let y0 = (sy.floor() as usize).min(bh - 1);
        let x1 = (x0 + 1).min(bw - 1);
        let y1 = (y0 + 1).min(bh - 1);
        let fx = sx - x0 as f32;
        let fy = sy - y0 as f32;
        let i00 = (y0 * bw + x0) * 3;
        let i10 = (y0 * bw + x1) * 3;
        let i01 = (y1 * bw + x0) * 3;
        let i11 = (y1 * bw + x1) * 3;
        let mut out = [0.0f32; 3];
        for c in 0..3 {
            let t = snap[i00 + c] * (1.0 - fx) + snap[i10 + c] * fx;
            let b = snap[i01 + c] * (1.0 - fx) + snap[i11 + c] * fx;
            out[c] = t * (1.0 - fy) + b * fy;
        }
        out
    };

    let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
    for gy in by0..=by1 {
        let dy = gy as f32 - p0.1;
        for gx in bx0..=bx1 {
            if let Some([cbx0, cby0, cbx1, cby1]) = content_bbox {
                if gx >= cbx0 && gx <= cbx1 && gy >= cby0 && gy <= cby1 {
                    continue;
                }
            }
            let dx = gx as f32 - p0.0;
            let lx = (dx * e2.1 - dy * e2.0) * inv_det;
            let ly = (e1.0 * dy - e1.1 * dx) * inv_det;

            let pix = (gy as usize) * (w as usize) + (gx as usize);
            let i = pix * 3;

            // External cast triangle shadow on the desk (strictly outside page corner: lx < 0 || ly < 0).
            if lx < 0.0 || ly < 0.0 {
                if lx >= -shadow_ext && ly >= -shadow_ext && lx <= r && ly <= r {
                    let s_diag = lx + ly;
                    let out_d = (-lx).max(0.0) + (-ly).max(0.0);
                    if s_diag >= -shadow_ext && out_d <= shadow_ext && s_diag <= r * 0.92 {
                        let span_t = 1.0 - (s_diag.max(0.0) / (r * 0.92)).clamp(0.0, 1.0);
                        let falloff = (1.0 - out_d / shadow_ext).clamp(0.0, 1.0);
                        let sh = 1.0 - shadow_depth * 0.65 * span_t * falloff * falloff;
                        for c in 0..3 {
                            buf[i + c] = (buf[i + c] * sh).clamp(0.0, 255.0);
                        }
                    }
                }
                continue;
            }

            let s_diag = lx + ly;
            if s_diag > r {
                continue;
            }

            // Smooth curved outer edge pullback `edge_s` of the lifted corner.
            let asym = ((lx - ly) / r).clamp(-1.0, 1.0);
            let bow = (1.0 - 0.55 * asym * asym).max(0.18);
            let edge_s = r * lift_frac * bow;

            if s_diag < edge_s - 0.6 {
                // Exposed triangular desk wedge underneath the lifted corner + cast triangle shadow.
                let t_edge = (s_diag / edge_s.max(1.0)).clamp(0.0, 1.0);
                // Deepest shadow right under the overhanging curl lip, softening slightly toward the tip.
                let sh_mul = 1.0 - shadow_depth * (0.55 + 0.45 * t_edge);
                let aa = ((edge_s - s_diag) / 1.2).clamp(0.0, 1.0);
                let paper_tip = sample_snap(gx as f32, gy as f32);
                for c in 0..3 {
                    let shadowed_desk = (desk_rgb[c] * sh_mul).clamp(0.0, 255.0);
                    buf[i + c] =
                        (paper_tip[c] * (1.0 - aa) + shadowed_desk * aa).clamp(0.0, 255.0);
                }
                if let Some((ref mut am, bit)) = art_mask {
                    am[pix] |= bit;
                }
            } else {
                // Lifted paper curl flap (`edge_s <= s_diag <= r`):
                // Smooth inward curl displacement + 3D cylindrical highlight/hinge shading.
                let u = ((r - s_diag) / (r - edge_s).max(1.0)).clamp(0.0, 1.0);
                let pull = u * u * edge_s * 0.55;
                let src_lx = (lx - pull * inv_sqrt2).clamp(0.0, r);
                let src_ly = (ly - pull * inv_sqrt2).clamp(0.0, r);
                let src_gx = p0.0 + src_lx * e1.0 + src_ly * e2.0;
                let src_gy = p0.1 + src_lx * e1.1 + src_ly * e2.1;
                let mut col = sample_snap(src_gx, src_gy);

                // Cylindrical curl shading: gentle valley near hinge (u ~ 0.15), specular arch (u ~ 0.58),
                // and optional inward cast triangle shadow penumbra near the lifted tip.
                let hinge_valley = (-((u - 0.14) / 0.16).powi(2)).exp();
                let crest = (-((u - 0.58) / 0.24).powi(2)).exp();
                let tip_roll = u * u * 0.08;
                let mut shade = 1.0 - 0.08 * s * hinge_valley + 0.07 * s * crest - tip_roll;
                if light_inward {
                    let in_sh = (-((1.0 - u) / 0.28).powi(2)).exp();
                    shade *= 1.0 - 0.16 * s * in_sh * (1.0 - 0.45 * asym.abs());
                }
                let luma = 0.299 * col[0] + 0.587 * col[1] + 0.114 * col[2];
                let spec_add = if luma > 130.0 {
                    12.0 * s * crest
                } else {
                    0.0
                };
                for ch in &mut col {
                    *ch = (*ch * shade + spec_add).clamp(0.0, 255.0);
                }

                // Soft AA transition along the lifted outer curl rim.
                if s_diag < edge_s + 0.8 {
                    let aa = ((s_diag - (edge_s - 0.6)) / 1.4).clamp(0.0, 1.0);
                    let sh_mul = 1.0 - shadow_depth;
                    for c in 0..3 {
                        let shadowed_desk = (desk_rgb[c] * sh_mul).clamp(0.0, 255.0);
                        buf[i + c] = (shadowed_desk * (1.0 - aa) + col[c] * aa).clamp(0.0, 255.0);
                    }
                } else {
                    buf[i] = col[0];
                    buf[i + 1] = col[1];
                    buf[i + 2] = col[2];
                }
                if let Some((ref mut am, bit)) = art_mask {
                    am[pix] |= bit;
                }
            }
        }
    }

    CornerLiftCurlOutcome {
        corner: corner_name.to_string(),
        radius_px: r,
    }
}

/// Stamp `bit` across the active corner-lift curl triangle `(lx >= 0, ly >= 0, lx + ly <= r)`.
pub(crate) fn stamp_corner_lift_curl_mask(
    art_mask: &mut [u16],
    w: u32,
    h: u32,
    corner_idx: usize,
    r: f32,
    corner_quad: Option<[(f32, f32); 4]>,
    bit: u16,
) {
    if r < 1.0 || w == 0 || h == 0 || art_mask.len() < (w as usize) * (h as usize) {
        return;
    }
    let Some(CornerLiftFrame { p0, e1, e2 }) = corner_lift_frame(w, h, corner_idx, corner_quad)
    else {
        return;
    };
    let det = e1.0 * e2.1 - e1.1 * e2.0;
    let inv_det = 1.0 / det;
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for (lx, ly) in [(0.0, 0.0), (r + 1.0, 0.0), (0.0, r + 1.0), (r + 1.0, r + 1.0)] {
        let gx = p0.0 + lx * e1.0 + ly * e2.0;
        let gy = p0.1 + lx * e1.1 + ly * e2.1;
        min_x = min_x.min(gx);
        min_y = min_y.min(gy);
        max_x = max_x.max(gx);
        max_y = max_y.max(gy);
    }
    let bx0 = (min_x.floor() as i32).clamp(0, w as i32 - 1) as u32;
    let by0 = (min_y.floor() as i32).clamp(0, h as i32 - 1) as u32;
    let bx1 = (max_x.ceil() as i32).clamp(0, w as i32 - 1) as u32;
    let by1 = (max_y.ceil() as i32).clamp(0, h as i32 - 1) as u32;
    if bx1 <= bx0 || by1 <= by0 {
        return;
    }
    for gy in by0..=by1 {
        let dy = gy as f32 - p0.1;
        for gx in bx0..=bx1 {
            let dx = gx as f32 - p0.0;
            let lx = (dx * e2.1 - dy * e2.0) * inv_det;
            let ly = (e1.0 * dy - e1.1 * dx) * inv_det;
            if lx >= 0.0 && ly >= 0.0 && lx + ly <= r {
                art_mask[(gy as usize) * (w as usize) + (gx as usize)] |= bit;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    fn synth(w: u32, h: u32) -> Vec<f32> {
        let mut v = vec![0.0; w as usize * h as usize * 3];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) as usize * 3;
                v[i] = x as f32 * 255.0 / w as f32;
                v[i + 1] = y as f32 * 255.0 / h as f32;
                v[i + 2] = 128.0;
            }
        }
        v
    }

    #[test]
    fn same_seed_same_bytes() {
        let (w, h) = (48, 32);
        let (mut a, mut b) = (synth(w, h), synth(w, h));
        let (mut ra, mut rb) = (ChaCha8Rng::seed_from_u64(7), ChaCha8Rng::seed_from_u64(7));
        let pa = apply(&mut a, w, h, &mut ra, 0.7, 1.0);
        let pb = apply(&mut b, w, h, &mut rb, 0.7, 1.0);
        assert_eq!(a, b);
        assert_eq!(
            serde_json::to_string(&pa).unwrap(),
            serde_json::to_string(&pb).unwrap()
        );
    }

    #[test]
    fn output_differs_and_params_in_range() {
        let (w, h) = (48, 32);
        let mut buf = synth(w, h);
        let before = buf.clone();
        let mut rng = ChaCha8Rng::seed_from_u64(1234);
        let p = apply(&mut buf, w, h, &mut rng, 0.8, 1.0);
        assert!(p.enabled && buf != before);
        assert!((0.0..180.0).contains(&p.motion_angle_deg) && (1..=3).contains(&p.motion_radius));
        assert!(
            p.fingerprint_x < w && p.fingerprint_y < h && (0.0..=18.0).contains(&p.fingerprint_oil)
        );
        assert!(
            p.tape_height >= 2
                && p.tape_height <= w.min(h)
                && (0.0..=1.0).contains(&p.tape_opacity)
        );
        assert!(
            p.tape_edge < 4
                && (0.0..0.55).contains(&p.tape_start_frac)
                && (0.30..=0.55).contains(&p.tape_len_frac)
        );
        assert!(p.residue_count <= 2 && p.residue_rects.len() as u32 == p.residue_count);
        for r in &p.residue_rects {
            assert!(r[0] + r[2] <= w && r[1] + r[3] <= h);
        }
        assert!(p.hole_x < w && p.hole_y < h && (p.hole_radius == 0 || p.hole_radius >= 3));
        assert!(
            (p.sticky_size == 0 || (p.sticky_size >= 4 && p.sticky_size <= w.min(h)))
                && p.sticky_tone < 4
        );
        assert!(
            (-15.0..=15.0).contains(&p.exposure_lift)
                && (0.88..=1.0).contains(&p.exposure_compress)
        );
        assert!((0.0..=4.0).contains(&p.banding_amplitude) && (3..7).contains(&p.banding_period));
        assert!(buf.iter().all(|&v| (0.0..=255.0).contains(&v)));
    }

    #[test]
    fn sticky_note_default_rate_is_rare_and_override_works() {
        let (w, h) = (64, 64);
        let mut hits = 0usize;
        for seed in 0..400u64 {
            let mut buf = synth(w, h);
            let mut rng = ChaCha8Rng::seed_from_u64(seed + 10_000);
            let p = apply(&mut buf, w, h, &mut rng, 0.7, 1.0);
            if p.sticky_size > 0 {
                hits += 1;
            }
        }
        assert!(
            hits > 0 && hits <= 48,
            "expected rare sticky notes (~5%, 1..=48 / 400), got {hits}/400"
        );

        for seed in 0..20u64 {
            let mut buf = synth(w, h);
            let mut rng = ChaCha8Rng::seed_from_u64(seed + 500);
            let p_off = apply_with_sticky_prob(&mut buf, w, h, &mut rng, 0.7, 1.0, 0.0);
            assert_eq!(p_off.sticky_size, 0);

            let mut buf2 = synth(w, h);
            let mut rng2 = ChaCha8Rng::seed_from_u64(seed + 500);
            let p_on = apply_with_sticky_prob(&mut buf2, w, h, &mut rng2, 0.7, 1.0, 1.0);
            assert!(p_on.sticky_size >= 4);
        }
    }

    #[test]
    fn hole_punch_default_rate_is_rare_and_override_works() {
        let (w, h) = (64, 64);
        let mut hits = 0usize;
        for seed in 0..400u64 {
            let mut buf = synth(w, h);
            let mut rng = ChaCha8Rng::seed_from_u64(seed + 20_000);
            let p = apply(&mut buf, w, h, &mut rng, 0.7, 1.0);
            if p.hole_radius > 0 {
                hits += 1;
            }
        }
        assert!(
            (15..=68).contains(&hits),
            "expected rare hole punches (~10%, 15..=68 / 400), got {hits}/400"
        );

        for seed in 0..20u64 {
            let mut buf = synth(w, h);
            let mut rng = ChaCha8Rng::seed_from_u64(seed + 700);
            let p_off = apply_with_probs(&mut buf, w, h, &mut rng, 0.7, 1.0, 0.0, 0.0);
            assert_eq!(p_off.hole_radius, 0);

            let mut buf2 = synth(w, h);
            let mut rng2 = ChaCha8Rng::seed_from_u64(seed + 700);
            let p_on = apply_with_probs(&mut buf2, w, h, &mut rng2, 0.7, 1.0, 0.0, 1.0);
            assert!(p_on.hole_radius >= 3);
        }
    }

    #[test]
    fn sticky_note_is_textured_muted_and_casts_drop_shadow() {
        let (w, h) = (128, 128);
        let mut a = vec![240.0f32; (w * h * 3) as usize];
        let mut b = a.clone();
        let mut ra = ChaCha8Rng::seed_from_u64(42);
        let mut rb = ChaCha8Rng::seed_from_u64(42);
        let pa = apply_with_sticky_prob(&mut a, w, h, &mut ra, 0.7, 1.0, 1.0);
        let pb = apply_with_sticky_prob(&mut b, w, h, &mut rb, 0.7, 1.0, 1.0);
        assert_eq!(a, b, "sticky note rendering must be deterministic");
        assert!(pa.sticky_size >= 8);
        assert_eq!(pa.sticky_size, pb.sticky_size);

        let sz = pa.sticky_size;
        let (ox, oy) = match pa.sticky_corner % 4 {
            0 => (0, 0),
            1 => (w - sz, 0),
            2 => (0, h - sz),
            _ => (w - sz, h - sz),
        };
        let mut min_luma = f32::INFINITY;
        let mut max_luma = f32::NEG_INFINITY;
        let mut max_chroma_span = 0.0f32;
        for y in (oy + 1)..(oy + sz - 1) {
            for x in (ox + 1)..(ox + sz - 1) {
                let i = (y * w + x) as usize * 3;
                let (r, g, b_ch) = (a[i], a[i + 1], a[i + 2]);
                let luma = 0.299 * r + 0.587 * g + 0.114 * b_ch;
                min_luma = min_luma.min(luma);
                max_luma = max_luma.max(luma);
                let span = r.max(g).max(b_ch) - r.min(g).min(b_ch);
                max_chroma_span = max_chroma_span.max(span);
            }
        }
        assert!(
            max_luma - min_luma > 4.0,
            "sticky note should have paper grain + curl shading, not flat RGB (range={})",
            max_luma - min_luma
        );
        assert!(
            max_chroma_span < 85.0,
            "sticky note palette should be muted matte paper, not neon (chroma_span={max_chroma_span})"
        );

        // Compare against identical run with sticky_prob=0.0 to verify soft drop shadow outside note.
        let mut no_sticky = vec![240.0f32; (w * h * 3) as usize];
        let mut r0 = ChaCha8Rng::seed_from_u64(42);
        let _ = apply_with_sticky_prob(&mut no_sticky, w, h, &mut r0, 0.7, 1.0, 0.0);
        let mut darkened_border_px = 0usize;
        let bx0 = ox.saturating_sub(3);
        let by0 = oy.saturating_sub(3);
        let bx1 = (ox + sz + 3).min(w);
        let by1 = (oy + sz + 3).min(h);
        for y in by0..by1 {
            for x in bx0..bx1 {
                if x >= ox && x < ox + sz && y >= oy && y < oy + sz {
                    continue;
                }
                let i = (y * w + x) as usize * 3;
                if a[i] < no_sticky[i] - 2.0 {
                    darkened_border_px += 1;
                }
            }
        }
        assert!(
            darkened_border_px > 0,
            "expected soft drop shadow outside sticky note edges"
        );
    }

    #[test]
    fn spiral_binding_is_deterministic_and_respects_prob_zero() {
        let (w, h) = (320u32, 420u32);
        let base = vec![245.0f32; (w * h * 3) as usize];
        let desk = [48.0, 34.0, 24.0];

        // prob=0.0 is a strict no-op.
        let mut off_buf = base.clone();
        let mut r0 = ChaCha8Rng::seed_from_u64(77);
        let p_off = apply_spiral_binding(&mut off_buf, w, h, &mut r0, 0.0, [40, 40, 40], desk);
        assert!(!p_off.enabled);
        assert_eq!(off_buf, base);

        // Same seed produces bit-identical pixels and identical SpiralBindingParams.
        let mut a = base.clone();
        let mut b = base.clone();
        let mut ra = ChaCha8Rng::seed_from_u64(4242);
        let mut rb = ChaCha8Rng::seed_from_u64(4242);
        let pa = apply_spiral_binding(&mut a, w, h, &mut ra, 1.0, [36, 36, 36], desk);
        let pb = apply_spiral_binding(&mut b, w, h, &mut rb, 1.0, [36, 36, 36], desk);
        assert!(pa.enabled);
        assert_eq!(pa, pb);
        assert_eq!(a, b);
        assert_ne!(a, base);
        assert!(a
            .iter()
            .all(|&v| v.is_finite() && (0.0..=255.0).contains(&v)));
    }

    #[test]
    fn spiral_binding_preserves_notation_bbox_zero_pixels_modified() {
        let (w, h) = (320u32, 420u32);
        // Notation bbox is [24..296, 20..400], leaving [24, 24, 20] quiet px minus safe=4 => [20, 20, 16].
        let avail = [20u32, 20u32, 16u32];
        let base = vec![248.0f32; (w * h * 3) as usize];
        let desk = [44.0, 48.0, 54.0];

        for seed in 0..48u64 {
            let mut buf = base.clone();
            let mut rng = ChaCha8Rng::seed_from_u64(seed + 100);
            let p = apply_spiral_binding(&mut buf, w, h, &mut rng, 1.0, avail, desk);
            assert!(p.enabled);
            assert!(
                p.margin_inset_px <= avail[p.edge as usize] as f32,
                "seed {seed}: margin_inset_px {} exceeded avail {}",
                p.margin_inset_px,
                avail[p.edge as usize]
            );
            // Verify ZERO pixels modified inside notation bbox [24..296, 20..400].
            for y in 20..400u32 {
                for x in 24..296u32 {
                    let idx = ((y * w + x) * 3) as usize;
                    assert_eq!(
                        &buf[idx..idx + 3],
                        &[248.0, 248.0, 248.0],
                        "seed {seed} (edge={}, style={}): pixel ({x},{y}) inside notation bbox was modified",
                        p.edge,
                        p.style
                    );
                }
            }
        }

        // If all margins are too tight (< 6 px), binding must cleanly disable itself.
        let mut tight = base.clone();
        let mut rng = ChaCha8Rng::seed_from_u64(99);
        let p_tight = apply_spiral_binding(&mut tight, w, h, &mut rng, 1.0, [4, 3, 5], desk);
        assert!(!p_tight.enabled);
        assert_eq!(tight, base);
    }

    #[test]
    fn spiral_binding_all_three_styles_on_left_right_and_top_edges() {
        let (w, h) = (256u32, 320u32);
        let base = vec![246.0f32; (w * h * 3) as usize];
        let desk = [40.0, 32.0, 24.0];
        let inset = 22.0f32;

        for edge in [SPIRAL_EDGE_LEFT, SPIRAL_EDGE_RIGHT, SPIRAL_EDGE_TOP] {
            let mut style_buffers: Vec<Vec<f32>> = Vec::new();
            for style in [
                SPIRAL_STYLE_WIRE_SPIRAL,
                SPIRAL_STYLE_TWIN_LOOP_WIRE_O,
                SPIRAL_STYLE_PLASTIC_COMB,
            ] {
                let params = SpiralBindingParams {
                    enabled: true,
                    edge,
                    style,
                    pitch_px: 20.0,
                    hole_rx: 4.0,
                    hole_ry: if style == SPIRAL_STYLE_PLASTIC_COMB {
                        6.0
                    } else {
                        4.2
                    },
                    wire_thickness_px: if style == SPIRAL_STYLE_PLASTIC_COMB {
                        7.5
                    } else if style == SPIRAL_STYLE_TWIN_LOOP_WIRE_O {
                        1.8
                    } else {
                        2.6
                    },
                    margin_inset_px: inset,
                };
                let mut buf = base.clone();
                render_spiral_binding(&mut buf, w, h, &params, desk, 0);

                // Count modified pixels inside the binding strip vs outside.
                let mut changed_in_strip = 0usize;
                for y in 0..h {
                    for x in 0..w {
                        let in_strip = match edge {
                            SPIRAL_EDGE_LEFT => x < inset as u32,
                            SPIRAL_EDGE_RIGHT => x >= w - inset as u32,
                            _ => y < inset as u32,
                        };
                        let idx = ((y * w + x) * 3) as usize;
                        let modified = buf[idx..idx + 3] != base[idx..idx + 3];
                        if in_strip {
                            if modified {
                                changed_in_strip += 1;
                            }
                        } else {
                            assert!(
                                !modified,
                                "edge={edge}, style={style}: pixel ({x},{y}) outside margin_inset_px={inset} was modified"
                            );
                        }
                    }
                }
                assert!(
                    changed_in_strip > 100,
                    "edge={edge}, style={style}: expected visible binding pixels in margin strip, got {changed_in_strip}"
                );
                assert!(buf
                    .iter()
                    .all(|&v| v.is_finite() && (0.0..=255.0).contains(&v)));
                style_buffers.push(buf);
            }
            // All 3 styles must render visually distinct patterns on the same edge.
            assert_ne!(
                style_buffers[0], style_buffers[1],
                "edge={edge}: wire_spiral vs twin_loop_wire_o must differ"
            );
            assert_ne!(
                style_buffers[0], style_buffers[2],
                "edge={edge}: wire_spiral vs plastic_comb must differ"
            );
            assert_ne!(
                style_buffers[1], style_buffers[2],
                "edge={edge}: twin_loop_wire_o vs plastic_comb must differ"
            );
        }
    }

    #[test]
    fn spiral_binding_biases_left_margin_around_65_pct() {
        let (w, h) = (160u32, 220u32);
        let base = vec![246.0f32; (w * h * 3) as usize];
        let desk = [40.0, 32.0, 24.0];
        let mut left = 0usize;
        let mut right = 0usize;
        let mut top = 0usize;
        const N: usize = 300;
        for seed in 0..N as u64 {
            let mut buf = base.clone();
            let mut rng = ChaCha8Rng::seed_from_u64(seed + 50_000);
            let p = apply_spiral_binding(&mut buf, w, h, &mut rng, 1.0, [24, 24, 24], desk);
            assert!(p.enabled);
            match p.edge {
                SPIRAL_EDGE_LEFT => left += 1,
                SPIRAL_EDGE_RIGHT => right += 1,
                SPIRAL_EDGE_TOP => top += 1,
                other => panic!("unexpected spiral edge {other}"),
            }
        }
        let left_frac = left as f64 / N as f64;
        assert!(
            (0.55..=0.75).contains(&left_frac),
            "expected ~65% left-margin spiral bias, got {left}/{N} ({left_frac:.3}; right={right}, top={top})"
        );
        assert!(
            right > 0 && top > 0,
            "expected right ({right}) and top ({top}) edges present"
        );
    }

    #[test]
    fn tear_mend_tape_bridges_carved_notch_deterministically() {
        let (w, h) = (240u32, 320u32);
        let tear = TearNotchSpec {
            edge: 2,
            along: 120.0,
            mouth: 14.0,
            depth: 10.0,
        };
        let base = vec![245.0f32; (w * h * 3) as usize];
        let mut a = base.clone();
        let mut b = base;
        let mut ra = ChaCha8Rng::seed_from_u64(31415);
        let mut rb = ChaCha8Rng::seed_from_u64(31415);
        let (pa, extra_a) =
            apply_with_probs_and_tears(&mut a, w, h, &mut ra, 0.8, 1.0, 0.0, 0.0, &[tear], 777);
        let (pb, extra_b) =
            apply_with_probs_and_tears(&mut b, w, h, &mut rb, 0.8, 1.0, 0.0, 0.0, &[tear], 777);
        assert_eq!(a, b);
        assert_eq!(extra_a, extra_b);
        assert!(extra_a.is_empty());
        assert_eq!(pa.tape_edge, tear.edge);
        assert_eq!(pb.tape_edge, tear.edge);
        assert!(pa.tape_height as f32 >= tear.depth);
        let x0 = pa.tape_start_frac * w as f32;
        let x1 = (pa.tape_start_frac + pa.tape_len_frac) * w as f32;
        assert!(
            x0 <= tear.along - tear.mouth * 0.5 && x1 >= tear.along + tear.mouth * 0.5,
            "mending tape [{x0:.1}, {x1:.1}] must bridge tear mouth [{:.1}, {:.1}]",
            tear.along - tear.mouth * 0.5,
            tear.along + tear.mouth * 0.5
        );
    }

    #[test]
    fn corner_lift_curl_clamps_to_quiet_margins_and_casts_triangle_shadow() {
        let (w, h) = (320u32, 420u32);
        let base = vec![248.0f32; (w * h * 3) as usize];
        let desk = [180.0, 170.0, 155.0];
        // Tight quiet margins: [28, 32, 24, 26] with safe_px = 4 => max_r for BR = min(24, 26) - 4 = 20.
        let quiet = [28u32, 32, 24, 26];
        let safe_px = 4u32;
        let mut buf = base.clone();
        let mut art = vec![0u16; (w * h) as usize];
        let mut rng = ChaCha8Rng::seed_from_u64(9001);
        let out = apply_corner_lift_curl(
            &mut buf,
            w,
            h,
            &mut rng,
            2, // BR
            quiet,
            safe_px,
            desk,
            None,
            None,
            0.85,
            Some((&mut art, 0x10)),
        );
        assert_eq!(out.corner, "br");
        assert!(
            (8.0..=20.0).contains(&out.radius_px),
            "radius {} must clamp strictly to <= 20.0",
            out.radius_px
        );
        // Content bbox [28..320-24, 32..420-26] = [28..296, 32..394] must have ZERO modified pixels.
        for y in 32..394u32 {
            for x in 28..296u32 {
                let i = (y * w + x) as usize * 3;
                assert_eq!(&buf[i..i + 3], &base[i..i + 3]);
                assert_eq!(art[(y * w + x) as usize], 0);
            }
        }
        // Tip pixel (w-1, h-1) must show shadowed desk (< desk luma).
        let tip = ((h - 1) * w + (w - 1)) as usize * 3;
        let tip_luma = 0.299 * buf[tip] + 0.587 * buf[tip + 1] + 0.114 * buf[tip + 2];
        let desk_luma = 0.299 * desk[0] + 0.587 * desk[1] + 0.114 * desk[2];
        assert!(
            tip_luma < desk_luma - 10.0,
            "expected cast triangle shadow at lifted corner tip: tip_luma={tip_luma:.1}, desk_luma={desk_luma:.1}"
        );

        // Generous quiet margins: radius sits inside [0.10 * W, 0.22 * W].
        let mut buf2 = base;
        let mut rng2 = ChaCha8Rng::seed_from_u64(42);
        let out2 = apply_corner_lift_curl(
            &mut buf2,
            w,
            h,
            &mut rng2,
            0, // TL
            [120, 120, 120, 120],
            4,
            desk,
            None,
            None,
            0.8,
            None,
        );
        assert_eq!(out2.corner, "tl");
        assert!(
            out2.radius_px >= 0.10 * w as f32 - 1e-3 && out2.radius_px <= 0.22 * w as f32 + 1e-3,
            "expected r in 0.10..=0.22 * W ({}..={}), got {}",
            0.10 * w as f32,
            0.22 * w as f32,
            out2.radius_px
        );
    }

    #[test]
    fn corner_lift_curl_with_inward_quad_clamps_to_content_bbox_and_stamps_matching_mask() {
        let (w, h) = (320u32, 420u32);
        let base = vec![248.0f32; (w * h * 3) as usize];
        let desk = [140.0, 130.0, 118.0];
        // Canvas-edge margins look huge (100 px), but the page quad is shifted inward
        // (e.g. low_page_fill / inward perspective) so quad[0]=(45, 45) is only
        // (27, 27) away from content_bbox=[72, 72, 248, 348] => local lx+ly = 54.
        let quad = [
            (45.0f32, 45.0f32),
            (275.0f32, 50.0f32),
            (270.0f32, 375.0f32),
            (48.0f32, 370.0f32),
        ];
        let cbox = [72u32, 72, 248, 348];
        let safe_px = 4u32;
        let mut buf = base.clone();
        let mut art_inline = vec![0u16; (w * h) as usize];
        let mut rng = ChaCha8Rng::seed_from_u64(4242);
        let out = apply_corner_lift_curl(
            &mut buf,
            w,
            h,
            &mut rng,
            0, // TL
            [100, 100, 100, 100],
            safe_px,
            desk,
            Some(quad),
            Some(cbox),
            0.9,
            Some((&mut art_inline, 0x20)),
        );
        assert_eq!(out.corner, "tl");
        assert!(
            out.radius_px >= 8.0 && out.radius_px <= 51.0,
            "radius {} must clamp strictly below local content_bbox distance (~54 - 4)",
            out.radius_px
        );
        for y in cbox[1]..=cbox[3] {
            for x in cbox[0]..=cbox[2] {
                let i = (y * w + x) as usize * 3;
                assert_eq!(&buf[i..i + 3], &base[i..i + 3]);
                assert_eq!(art_inline[(y * w + x) as usize], 0);
            }
        }

        // Verify stamp_corner_lift_curl_mask matches the curl triangle and leaves content_bbox clean.
        let mut art_stamp = vec![0u16; (w * h) as usize];
        stamp_corner_lift_curl_mask(&mut art_stamp, w, h, 0, out.radius_px, Some(quad), 0x20);
        assert!(art_stamp.contains(&0x20));
        for y in cbox[1]..=cbox[3] {
            for x in cbox[0]..=cbox[2] {
                assert_eq!(art_stamp[(y * w + x) as usize], 0);
            }
        }
        for (idx, &v) in art_stamp.iter().enumerate() {
            if v != 0 {
                assert_eq!(art_inline[idx], 0x20);
            }
        }

        // Tight inward quad where content_bbox is too close (< 8 px): must return "none" and not touch buf.
        let mut tight_buf = base.clone();
        let mut rng_tight = ChaCha8Rng::seed_from_u64(4242);
        let tight_quad = [
            (69.0f32, 69.0f32),
            (251.0f32, 69.0f32),
            (251.0f32, 351.0f32),
            (69.0f32, 351.0f32),
        ];
        let out_tight = apply_corner_lift_curl(
            &mut tight_buf,
            w,
            h,
            &mut rng_tight,
            0,
            [100, 100, 100, 100],
            4,
            desk,
            Some(tight_quad),
            Some(cbox),
            0.9,
            None,
        );
        assert_eq!(out_tight.corner, "none");
        assert_eq!(out_tight.radius_px, 0.0);
        assert_eq!(tight_buf, base);

        // Out-of-bounds quad vertex must return "none" cleanly.
        let mut oob_buf = base.clone();
        let mut rng_oob = ChaCha8Rng::seed_from_u64(4242);
        let oob_quad = [
            (-12.0f32, -8.0f32),
            (280.0f32, 10.0f32),
            (280.0f32, 380.0f32),
            (10.0f32, 380.0f32),
        ];
        let out_oob = apply_corner_lift_curl(
            &mut oob_buf,
            w,
            h,
            &mut rng_oob,
            0,
            [100, 100, 100, 100],
            4,
            desk,
            Some(oob_quad),
            Some(cbox),
            0.9,
            None,
        );
        assert_eq!(out_oob.corner, "none");
        assert_eq!(out_oob.radius_px, 0.0);
        assert_eq!(oob_buf, base);
    }
}
