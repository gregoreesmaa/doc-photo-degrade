//! Capture & handling artifacts for document training data.
//!
//! Buffer: RGB interleaved `f32` in `0..=255`, row-major, length `w*h*3`.
//! Every effect is margin/edge-biased so document content is never covered.
//! All randomness comes from the passed `rng` (deterministic per seed).

use rand::Rng;
use rand_chacha::ChaCha8Rng;
use std::f32::consts::PI;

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
    let s = strength.clamp(0.0, 1.0);
    if s <= 0.0 || w < 8 || h < 8 || buf.len() < w as usize * h as usize * 3 {
        return off();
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
    // Tape strip v2: translucent frosted or aged cellophane along one edge
    // (partial span) with serrated dispenser-torn ends, milky adhesive rims,
    // and a diagonal glossy specular sheen band.
    {
        let clear_frosted = (p.tape_edge + p.sticky_tone).is_multiple_of(3);
        let tape_rgb: [f32; 3] = if clear_frosted {
            [235.0, 233.0, 226.0]
        } else {
            [225.0, 205.0, 165.0]
        };
        let t = p.tape_height.min(w.min(h));
        let along = if p.tape_edge.is_multiple_of(2) { w } else { h };
        let a0 = ((p.tape_start_frac * along as f32) as u32).min(along);
        let a1 = ((p.tape_start_frac + p.tape_len_frac) * along as f32) as u32;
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
                let alpha = (p.tape_opacity + 0.08 * end_frost + 0.05 * rim_frost).min(0.65);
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
        match p.tape_edge % 4 {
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
            if ox == 0 { 1.5 * px_scale } else { -1.5 * px_scale },
            if oy == 0 { 2.0 * px_scale } else { -1.5 * px_scale },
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
                let curl_shade = 1.025 - 0.035 * curl_v - 0.045 * (curl_v * curl_v * 0.65 + curl_u * curl_u * 0.35);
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
    p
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
            hits >= 15 && hits <= 68,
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
}
