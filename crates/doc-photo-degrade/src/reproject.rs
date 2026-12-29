//! Ground-truth coordinate reprojection utilities built directly from
//! [`DegradeParams`].
//!
//! Maps points, axis-aligned bounding boxes, and polygons between the
//! pre-degrade working-image coordinate space (after `max_width` / `train_width`
//! pre-scaling) and the final degraded output image space through the full
//! geometric pipeline:
//! 1. Non-linear page bend (`curl_side`: `"left"`, `"right"`, `"top"`,
//!    `"bottom"`, `"spine"`, `"ripple"`)
//! 2. Perspective homography (`corner_offsets`)
//! 3. Photo framing (`frame_mode`: `"inset"` pad or `"tight"` cut)
//! 4. Canvas-expanding page rotation (`rotation_deg`)
//! 5. Output capture downscale (`params.width / w_rot`, `params.height / h_rot`
//!    with pixel-center convention on CPU, or `scale_x`/`scale_y` on fused GPU)
//!
//! # Exact vs Linear Functions
//!
//! - [`transform_point_exact`], [`unproject_point_exact`],
//!   [`transform_bbox_exact`], and [`transform_polygon_exact`] model **all 5
//!   stages** including exact non-linear page bend inversion (`< 0.2 px`
//!   end-to-end rendered accuracy, `< 1e-9 px` algebraic round-trip).
//! - [`transform_point_linear`], [`transform_bbox`], and [`transform_polygon`]
//!   model the projective + framing + rotation + downscale stages without
//!   non-linear page bend (exact when `--skip-bend` / `OfficeScan` /
//!   `PhotocopyXerox` is used).

use crate::geometry::{apply_h, framed_dims, invert_3x3, solve_homography};
use crate::DegradeParams;

/// Derive the working-image `(width, height)` prior to bend/perspective/framing.
///
/// Mirrors the pre-degrade sizing logic in `lib.rs` (`src_width`/`src_height`
/// rescaled to `train_width` when active), falling back to `(params.width,
/// params.height)` if `src_width`/`src_height` are unset.
pub(crate) fn working_dims(params: &DegradeParams) -> (u32, u32) {
    if params.src_width == 0 || params.src_height == 0 {
        return (params.width, params.height);
    }
    if params.train_width > 0 && params.src_width > params.train_width {
        let th = (params.src_height as u64 * params.train_width as u64 / params.src_width as u64)
            .max(1) as u32;
        (params.train_width, th)
    } else {
        (params.src_width, params.src_height)
    }
}

/// Exact `f64` backward page-bend map: given a destination coordinate `(xb, yb)`
/// in bent-image space, returns the source coordinate `(xs, ys)` sampled by
/// Stage 2 in `lib.rs`.
pub fn bend_backward(xb: f64, yb: f64, w0: u32, h0: u32, params: &DegradeParams) -> (f64, f64) {
    if params.curl_px <= 0.25 || w0 == 0 || h0 == 0 {
        return (xb, yb);
    }
    let wf = w0 as f64;
    let hf = h0 as f64;
    let curl_px = params.curl_px as f64;

    match params.curl_side.as_str() {
        "spine" => {
            let depth = ((curl_px / wf) * 2.0).min(0.15);
            let spine_cx = params.bend_spine_cx as f64;
            let spine_w = (params.bend_spine_w as f64).max(1.0);
            let t = (xb - spine_cx) / spine_w;
            let g = (-t * t).exp();
            let xs = spine_cx + (xb - spine_cx) * (1.0 - depth * g);
            let arc = params.bend_spine_arc_px as f64;
            let ys = if arc.abs() > 1e-6 {
                let cy = 0.5 * hf;
                let v_pinch = (arc.abs() / hf.max(1.0) * 1.6).min(0.08);
                cy + (yb - cy) * (1.0 + v_pinch * g) + arc * g
            } else {
                yb
            };
            (xs, ys)
        }
        "ripple" => {
            let fx = params.bend_ripple_fx as f64;
            let fy = params.bend_ripple_fy as f64;
            let ph = params.bend_ripple_ph as f64;
            let ox = curl_px * 0.5 * (std::f64::consts::TAU * fx * yb / hf + ph).sin();
            let oy = curl_px * 0.3 * (std::f64::consts::TAU * fy * xb / wf + ph).cos();
            (xb + ox, yb + oy)
        }
        "right" => {
            let wave = 0.6 + 0.4 * (std::f64::consts::PI * yb / hf).sin();
            let edge = xb / wf;
            let shift = curl_px * edge * edge * wave;
            (xb - shift, yb)
        }
        "top" => {
            let wave = 0.6 + 0.4 * (std::f64::consts::PI * xb / wf).sin();
            let edge = 1.0 - yb / hf;
            let shift = curl_px * edge * edge * wave;
            (xb, yb + shift)
        }
        "bottom" => {
            let wave = 0.6 + 0.4 * (std::f64::consts::PI * xb / wf).sin();
            let edge = yb / hf;
            let shift = curl_px * edge * edge * wave;
            (xb, yb - shift)
        }
        _ => {
            // "left" (default edge curl)
            let wave = 0.6 + 0.4 * (std::f64::consts::PI * yb / hf).sin();
            let edge = 1.0 - xb / wf;
            let shift = curl_px * edge * edge * wave;
            (xb + shift, yb)
        }
    }
}

/// Exact `f64` forward page-bend map: given a source coordinate `(xs, ys)` in
/// working-image space, returns `(xb, yb)` in bent-image space such that
/// `bend_backward(xb, yb, w0, h0, params) == (xs, ys)`.
///
/// - `"left"`, `"right"`, `"top"`, `"bottom"`: exact closed-form Citardauq
///   quadratic solution.
/// - `"spine"`: 1D Newton-Raphson (slope >= 0.85 everywhere, <= 8 iters,
///   `< 1e-11 px`).
/// - `"ripple"`: 2D Newton-Raphson with analytic 2x2 Jacobian (<= 12 iters,
///   `< 1e-10 px`).
///
/// Exact `f64` forward page-bend map from raw bend parameters (usable before
/// `DegradeParams` is constructed, e.g. to project `content_bbox` through bend
/// before Stage 3 detached-corner clamping).
#[allow(clippy::too_many_arguments)]
pub(crate) fn bend_forward_exact_raw(
    xs: f64,
    ys: f64,
    w0: u32,
    h0: u32,
    curl_side: &str,
    curl_px_f32: f32,
    bend_spine_cx: f32,
    bend_spine_w: f32,
    bend_spine_arc_px: f32,
    bend_ripple_fx: f32,
    bend_ripple_fy: f32,
    bend_ripple_ph: f32,
) -> (f64, f64) {
    if curl_px_f32 <= 0.25 || w0 == 0 || h0 == 0 {
        return (xs, ys);
    }
    let wf = w0 as f64;
    let hf = h0 as f64;
    let curl_px = curl_px_f32 as f64;

    match curl_side {
        "spine" => {
            let depth = ((curl_px / wf) * 2.0).min(0.15);
            let spine_cx = bend_spine_cx as f64;
            let spine_w = (bend_spine_w as f64).max(1.0);
            let u_s = (xs - spine_cx) / spine_w;
            let mut u = u_s;
            for _ in 0..8 {
                let e = (-u * u).exp();
                let f = u * (1.0 - depth * e) - u_s;
                if (f * spine_w).abs() < 1e-11 {
                    break;
                }
                let df = 1.0 - depth * e * (1.0 - 2.0 * u * u);
                u -= f / df;
            }
            let xb = spine_cx + u * spine_w;
            let arc = bend_spine_arc_px as f64;
            let yb = if arc.abs() > 1e-6 {
                let g = (-u * u).exp();
                let cy = 0.5 * hf;
                let v_pinch = (arc.abs() / hf.max(1.0) * 1.6).min(0.08);
                cy + (ys - cy - arc * g) / (1.0 + v_pinch * g)
            } else {
                ys
            };
            (xb, yb)
        }
        "ripple" => {
            let fx = bend_ripple_fx as f64;
            let fy = bend_ripple_fy as f64;
            let ph = bend_ripple_ph as f64;
            let ax = 0.5 * curl_px;
            let ay = 0.3 * curl_px;
            let kx = std::f64::consts::TAU * fx / hf;
            let ky = std::f64::consts::TAU * fy / wf;
            let mut xb = xs;
            let mut yb = ys;
            for _ in 0..12 {
                let ang_x = kx * yb + ph;
                let ang_y = ky * xb + ph;
                let f0 = xb + ax * ang_x.sin() - xs;
                let f1 = yb + ay * ang_y.cos() - ys;
                if f0.abs().max(f1.abs()) < 1e-10 {
                    break;
                }
                let j01 = ax * kx * ang_x.cos();
                let j10 = -ay * ky * ang_y.sin();
                let det = 1.0 - j01 * j10;
                if det.abs() < 1e-12 {
                    break;
                }
                xb -= (f0 - j01 * f1) / det;
                yb -= (-j10 * f0 + f1) / det;
            }
            (xb, yb)
        }
        "right" => {
            let wave = 0.6 + 0.4 * (std::f64::consts::PI * ys / hf).sin();
            let c = curl_px * wave;
            let c_rhs = xs;
            let disc = (wf * wf - 4.0 * c * c_rhs).max(0.0).sqrt();
            let e = 2.0 * c_rhs / (wf + disc);
            (wf * e, ys)
        }
        "top" => {
            let wave = 0.6 + 0.4 * (std::f64::consts::PI * xs / wf).sin();
            let c = curl_px * wave;
            let c_rhs = hf - ys;
            let disc = (hf * hf - 4.0 * c * c_rhs).max(0.0).sqrt();
            let e = 2.0 * c_rhs / (hf + disc);
            (xs, hf * (1.0 - e))
        }
        "bottom" => {
            let wave = 0.6 + 0.4 * (std::f64::consts::PI * xs / wf).sin();
            let c = curl_px * wave;
            let c_rhs = ys;
            let disc = (hf * hf - 4.0 * c * c_rhs).max(0.0).sqrt();
            let e = 2.0 * c_rhs / (hf + disc);
            (xs, hf * e)
        }
        _ => {
            // "left"
            let wave = 0.6 + 0.4 * (std::f64::consts::PI * ys / hf).sin();
            let c = curl_px * wave;
            let c_rhs = wf - xs;
            let disc = (wf * wf - 4.0 * c * c_rhs).max(0.0).sqrt();
            let e = 2.0 * c_rhs / (wf + disc);
            (wf * (1.0 - e), ys)
        }
    }
}

pub fn bend_forward_exact(
    xs: f64,
    ys: f64,
    w0: u32,
    h0: u32,
    params: &DegradeParams,
) -> (f64, f64) {
    bend_forward_exact_raw(
        xs,
        ys,
        w0,
        h0,
        &params.curl_side,
        params.curl_px,
        params.bend_spine_cx,
        params.bend_spine_w,
        params.bend_spine_arc_px,
        params.bend_ripple_fx,
        params.bend_ripple_fy,
        params.bend_ripple_ph,
    )
}

/// Dense normalized warp grid sampled at cell centers `(gx + 0.5) / grid_w`,
/// `(gy + 0.5) / grid_h` in row-major order.
#[derive(Clone, Debug, PartialEq)]
pub struct ReprojectGrid {
    pub grid_w: usize,
    pub grid_h: usize,
    /// Inverse map (output cell center -> working-space `[u, v]`), `[-1.0, -1.0]` outside page.
    pub inv_uv: Vec<[f32; 2]>,
    /// Forward map (working-space cell center -> output `[u, v]`).
    pub fwd_uv: Vec<[f32; 2]>,
    /// `1` when the output cell center lies inside the document page, else `0`.
    pub in_content: Vec<u8>,
}

/// Result of reprojecting a normalized `[u0, v0, u1, v1]` bounding box into
/// normalized output `[0, 1]` coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct ReprojectedBoxNorm {
    /// Tight projected AABB clamped to `[0.0, 1.0]`.
    pub bbox_norm: [f64; 4],
    /// Unclamped tight projected AABB.
    pub raw_bbox_norm: [f64; 4],
    /// Projected corners in `(TL, TR, BR, BL)` order.
    pub quad_norm: [[f64; 2]; 4],
    /// Clamped area divided by raw area (`0.0` if raw area `<= 0.0`).
    pub visible_area_frac: f64,
    /// True when the clamped box has strictly positive width and height inside `[0, 1]`.
    pub in_bounds: bool,
}

/// Precomputed geometric transform context for fast per-pixel forward/backward
/// exact reprojection (hoists homography solve/invert and rotation trig).
pub struct ReprojectContext<'a> {
    pub(crate) params: &'a DegradeParams,
    pub(crate) w0: u32,
    pub(crate) h0: u32,
    pub(crate) fw: u32,
    pub(crate) fh: u32,
    pub(crate) w_rot: u32,
    pub(crate) h_rot: u32,
    pub(crate) rot_active: bool,
    pub(crate) snt: f64,
    pub(crate) cst: f64,
    pub(crate) h_fwd: Option<[f64; 9]>,
    pub(crate) h_inv: Option<[f64; 9]>,
    pub(crate) svf_crumple: Option<crate::morph_warp::SvfCrumpleField>,
}

impl<'a> ReprojectContext<'a> {
    pub fn new(params: &'a DegradeParams) -> Self {
        let (w0, h0) = working_dims(params);
        let has_persp = params
            .corner_offsets
            .iter()
            .any(|o| o[0].abs() > 1e-9 || o[1].abs() > 1e-9);
        let (h_fwd, h_inv) = if has_persp && w0 > 0 && h0 > 0 {
            let wf = w0 as f64;
            let hf = h0 as f64;
            let src_c = [(0.0, 0.0), (wf, 0.0), (wf, hf), (0.0, hf)];
            let mut dst_c = [(0.0f64, 0.0f64); 4];
            for i in 0..4 {
                dst_c[i] = (
                    src_c[i].0 + params.corner_offsets[i][0] as f64,
                    src_c[i].1 + params.corner_offsets[i][1] as f64,
                );
            }
            let fwd = solve_homography(src_c, dst_c);
            let inv = fwd.and_then(invert_3x3);
            (fwd, inv)
        } else {
            (None, None)
        };

        let (fw, fh) = framed_dims(
            w0,
            h0,
            &params.frame_mode,
            params.frame_pad_px,
            params.frame_cut_px,
        );
        let rot_active = params.rotation_deg.abs() > 0.05 && w0 > 4 && h0 > 4;
        let (w_rot, h_rot, snt, cst) = if rot_active {
            // Compute integer canvas dims with the exact f32 formula from lib.rs.
            let th32 = params.rotation_deg.to_radians();
            let (sn32, cs32) = (th32.sin().abs(), th32.cos().abs());
            let w2 = ((fw as f32) * cs32 + (fh as f32) * sn32).ceil().max(1.0) as u32;
            let h2 = ((fw as f32) * sn32 + (fh as f32) * cs32).ceil().max(1.0) as u32;
            let th = (params.rotation_deg as f64).to_radians();
            (w2, h2, th.sin(), th.cos())
        } else {
            (fw, fh, 0.0, 1.0)
        };

        let (lw, lh) = if params.rot_scale_fused {
            (fw, fh)
        } else {
            (w_rot, h_rot)
        };
        let svf_crumple = if params.crumple_geom_amp_px > 0.0 && params.crumple_geom_grid >= 4 {
            crate::morph_warp::SvfCrumpleField::build(
                params.crumple_geom_seed,
                params.crumple_geom_amp_px as f64,
                params.crumple_geom_grid as usize,
                lw,
                lh,
            )
        } else {
            None
        };

        Self {
            params,
            w0,
            h0,
            fw,
            fh,
            w_rot,
            h_rot,
            rot_active,
            snt,
            cst,
            h_fwd,
            h_inv,
            svf_crumple,
        }
    }

    /// Original pre-`max_width` / pre-`train_width` input dimensions, falling
    /// back to [`Self::working_dims`] if either recorded dimension is zero.
    #[inline]
    pub fn orig_dims(&self) -> (u32, u32) {
        if self.params.orig_width == 0 || self.params.orig_height == 0 {
            (self.w0, self.h0)
        } else {
            (self.params.orig_width, self.params.orig_height)
        }
    }

    /// Working-image dimensions prior to bend, perspective, and framing.
    #[inline]
    pub fn working_dims(&self) -> (u32, u32) {
        (self.w0, self.h0)
    }

    /// Final degraded output image dimensions.
    #[inline]
    pub fn output_dims(&self) -> (u32, u32) {
        (self.params.width, self.params.height)
    }

    #[inline]
    pub fn forward(&self, x: f64, y: f64) -> (f64, f64) {
        // 1. Exact non-linear page bend (src -> bent).
        let (mut px, mut py) = bend_forward_exact(x, y, self.w0, self.h0, self.params);

        // 2. Perspective homography (bent -> persp).
        if let Some(ref h_fwd) = self.h_fwd {
            (px, py) = apply_h(h_fwd, px, py);
        }

        // 3. Photo framing: inset pad or tight crop.
        if self.params.frame_mode == "inset" {
            px += self.params.frame_pad_px[0] as f64;
            py += self.params.frame_pad_px[1] as f64;
        } else {
            px -= self.params.frame_cut_px[0] as f64;
            py -= self.params.frame_cut_px[1] as f64;
        }

        // 4. On CPU (!rot_scale_fused), page rotation enters lighting_dims() = (w_rot, h_rot).
        //    On GPU (rot_scale_fused), rotation is deferred to step 8 so lighting_dims() = (fw, fh).
        if !self.params.rot_scale_fused && self.rot_active {
            let (cx0, cy0) = (self.fw as f64 / 2.0, self.fh as f64 / 2.0);
            let (cx1, cy1) = (self.w_rot as f64 / 2.0, self.h_rot as f64 / 2.0);
            let u = px - cx0;
            let v = py - cy0;
            px = cx1 + u * self.cst - v * self.snt;
            py = cy1 + u * self.snt + v * self.cst;
        }

        // 5. Stage 3a2: SVF diffeomorphic ridged crumple in lighting_dims().
        if let Some(ref svf) = self.svf_crumple {
            (px, py) = svf.forward_px(px, py);
        }

        // 6. Stage 3b: Coupled crease kinks (stage == 0) in forward order 0..K.
        for kink in &self.params.crease_kinks {
            if kink.stage == 0 {
                (px, py) = kink.forward(px, py);
            }
        }

        // 7. Stage 3c: Radial lens distortion in lighting_dims().
        if self.params.lens_warp_applied {
            let (lw, lh) = self.lighting_dims();
            (px, py) = crate::morph_warp::lens_forward_exact(
                px,
                py,
                lw,
                lh,
                self.params.dist_k1 as f64,
                self.params.dist_k2 as f64,
            );
        }

        // 8. Output capture downscale (plus fused rotation on GPU) -> output_dims().
        if self.params.rot_scale_fused {
            if self.rot_active {
                let (cx0, cy0) = (self.fw as f64 / 2.0, self.fh as f64 / 2.0);
                let (cx1, cy1) = (self.w_rot as f64 / 2.0, self.h_rot as f64 / 2.0);
                let u = px - cx0;
                let v = py - cy0;
                px = cx1 + u * self.cst - v * self.snt;
                py = cy1 + u * self.snt + v * self.cst;
            }
            let sx = if self.params.scale_x > 0.0 {
                self.params.scale_x as f64
            } else {
                1.0
            };
            let sy = if self.params.scale_y > 0.0 {
                self.params.scale_y as f64
            } else {
                1.0
            };
            px *= sx;
            py *= sy;
        } else if self.params.width > 0
            && self.params.height > 0
            && (self.params.width != self.w_rot || self.params.height != self.h_rot)
        {
            let rx = self.params.width as f64 / self.w_rot as f64;
            let ry = self.params.height as f64 / self.h_rot as f64;
            px = (px + 0.5) * rx - 0.5;
            py = (py + 0.5) * ry - 0.5;
        }

        // 9. Stage 6d: Booklet fold crease kinks (stage == 1) in output_dims().
        for kink in &self.params.crease_kinks {
            if kink.stage == 1 {
                (px, py) = kink.forward(px, py);
            }
        }
        (px, py)
    }

    #[inline]
    pub(crate) fn undo_downscale(&self, x_out: f64, y_out: f64) -> (f64, f64) {
        if self.params.rot_scale_fused {
            let sx = if self.params.scale_x > 0.0 {
                self.params.scale_x as f64
            } else {
                1.0
            };
            let sy = if self.params.scale_y > 0.0 {
                self.params.scale_y as f64
            } else {
                1.0
            };
            (x_out / sx, y_out / sy)
        } else if self.params.width > 0
            && self.params.height > 0
            && (self.params.width != self.w_rot || self.params.height != self.h_rot)
        {
            let inv_rx = self.w_rot as f64 / self.params.width as f64;
            let inv_ry = self.h_rot as f64 / self.params.height as f64;
            ((x_out + 0.5) * inv_rx - 0.5, (y_out + 0.5) * inv_ry - 0.5)
        } else {
            (x_out, y_out)
        }
    }

    /// Map an output pixel `(x_out, y_out)` back to the coordinate space where
    /// Stage 5 lighting ran: `(w_rot, h_rot)` on CPU, or `(fw, fh)` on fused GPU.
    #[inline]
    pub(crate) fn to_lighting_coords(&self, x_out: f64, y_out: f64) -> (f64, f64) {
        let (mut ox, mut oy) = (x_out, y_out);
        for kink in self.params.crease_kinks.iter().rev() {
            if kink.stage == 1 {
                (ox, oy) = kink.backward(ox, oy);
            }
        }
        let (xr, yr) = self.undo_downscale(ox, oy);
        if self.params.rot_scale_fused && self.rot_active {
            let (cx0, cy0) = (self.fw as f64 / 2.0, self.fh as f64 / 2.0);
            let (cx1, cy1) = (self.w_rot as f64 / 2.0, self.h_rot as f64 / 2.0);
            let dx = xr - cx1;
            let dy = yr - cy1;
            (
                cx0 + dx * self.cst + dy * self.snt,
                cy0 - dx * self.snt + dy * self.cst,
            )
        } else {
            (xr, yr)
        }
    }

    /// Affine forward map from Stage-3 `persp` space -> final output pixel space.
    #[inline]
    pub(crate) fn persp_to_output(&self, mut px: f64, mut py: f64) -> (f64, f64) {
        if self.params.frame_mode == "inset" {
            px += self.params.frame_pad_px[0] as f64;
            py += self.params.frame_pad_px[1] as f64;
        } else if self.params.frame_mode == "tight" {
            px -= self.params.frame_cut_px[0] as f64;
            py -= self.params.frame_cut_px[1] as f64;
        }

        if self.rot_active {
            let (cx0, cy0) = (self.fw as f64 / 2.0, self.fh as f64 / 2.0);
            let (cx1, cy1) = (self.w_rot as f64 / 2.0, self.h_rot as f64 / 2.0);
            let u = px - cx0;
            let v = py - cy0;
            px = cx1 + u * self.cst - v * self.snt;
            py = cy1 + u * self.snt + v * self.cst;
        }

        if self.params.rot_scale_fused {
            let sx = if self.params.scale_x > 0.0 {
                self.params.scale_x as f64
            } else {
                1.0
            };
            let sy = if self.params.scale_y > 0.0 {
                self.params.scale_y as f64
            } else {
                1.0
            };
            (px * sx, py * sy)
        } else if self.params.width > 0
            && self.params.height > 0
            && (self.params.width != self.w_rot || self.params.height != self.h_rot)
        {
            let rx = self.params.width as f64 / self.w_rot as f64;
            let ry = self.params.height as f64 / self.h_rot as f64;
            ((px + 0.5) * rx - 0.5, (py + 0.5) * ry - 0.5)
        } else {
            (px, py)
        }
    }

    /// Normalized `[0, 1]` forward map invariant to `max_width` / `train_width`
    /// pre-scaling. Returns `(u, v)` unchanged if working or output dimensions are zero.
    #[inline]
    pub fn forward_norm(&self, u: f64, v: f64) -> (f64, f64) {
        let (ow, oh) = (self.params.width, self.params.height);
        if self.w0 == 0 || self.h0 == 0 || ow == 0 || oh == 0 {
            return (u, v);
        }
        let (ox, oy) = self.forward(u * self.w0 as f64, v * self.h0 as f64);
        (ox / ow as f64, oy / oh as f64)
    }

    /// Normalized `[0, 1]` backward map. Returns `None` outside the page or if
    /// working or output dimensions are zero.
    #[inline]
    pub fn unproject_norm(&self, u_out: f64, v_out: f64) -> Option<(f64, f64)> {
        let (ow, oh) = (self.params.width, self.params.height);
        if self.w0 == 0 || self.h0 == 0 || ow == 0 || oh == 0 {
            return None;
        }
        let (sx, sy) = self.unproject(u_out * ow as f64, v_out * oh as f64)?;
        Some((sx / self.w0 as f64, sy / self.h0 as f64))
    }

    /// Four working-space page corners `(TL, TR, BR, BL)` mapped through [`Self::forward_norm`].
    pub fn page_corners_out_norm(&self) -> [[f64; 2]; 4] {
        [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)].map(|(u, v)| {
            let (ou, ov) = self.forward_norm(u, v);
            [ou, ov]
        })
    }

    /// Returns `(page_quad_out, frame_clip_out)` in final output pixel space (CW, y-down).
    /// A pixel is on-page iff it lies inside BOTH convex quads.
    #[allow(clippy::type_complexity)]
    pub fn visible_page_quads_out(&self) -> ([(f64, f64); 4], [(f64, f64); 4]) {
        let (wf, hf) = (self.w0 as f64, self.h0 as f64);
        let src_c = [(0.0, 0.0), (wf, 0.0), (wf, hf), (0.0, hf)];
        let mut q_out = [(0.0, 0.0); 4];
        for i in 0..4 {
            let dx = self.params.corner_offsets[i][0] as f64;
            let dy = self.params.corner_offsets[i][1] as f64;
            q_out[i] = self.persp_to_output(src_c[i].0 + dx, src_c[i].1 + dy);
        }
        let clip_rect = if self.params.frame_mode == "tight" {
            let [cl, ct, cr, cb] = self.params.frame_cut_px.map(|v| v as f64);
            [(cl, ct), (wf - cr, ct), (wf - cr, hf - cb), (cl, hf - cb)]
        } else {
            src_c
        };
        let r_out = clip_rect.map(|(x, y)| self.persp_to_output(x, y));
        (q_out, r_out)
    }

    /// Normalized `[0, 1]` variant of [`Self::visible_page_quads_out`], dividing
    /// both output quads by `(output_w, output_h)`. Returns zeroed quads if either
    /// output dimension is zero.
    pub fn visible_page_quads_out_norm(&self) -> ([[f64; 2]; 4], [[f64; 2]; 4]) {
        let (ow, oh) = (self.params.width, self.params.height);
        if ow == 0 || oh == 0 {
            return ([[0.0; 2]; 4], [[0.0; 2]; 4]);
        }
        let (owf, ohf) = (ow as f64, oh as f64);
        let (q_out, r_out) = self.visible_page_quads_out();
        (
            q_out.map(|(x, y)| [x / owf, y / ohf]),
            r_out.map(|(x, y)| [x / owf, y / ohf]),
        )
    }

    /// Sample forward and inverse normalized warp grids at cell centers
    /// `u = (gx + 0.5) / grid_w`, `v = (gy + 0.5) / grid_h`.
    pub fn sample_warp_grid(&self, grid_w: usize, grid_h: usize) -> ReprojectGrid {
        if grid_w == 0 || grid_h == 0 {
            return ReprojectGrid {
                grid_w,
                grid_h,
                inv_uv: Vec::new(),
                fwd_uv: Vec::new(),
                in_content: Vec::new(),
            };
        }
        let n = grid_w
            .checked_mul(grid_h)
            .expect("ReprojectGrid cell count overflow");
        let mut inv_uv = Vec::with_capacity(n);
        let mut fwd_uv = Vec::with_capacity(n);
        let mut in_content = Vec::with_capacity(n);
        let inv_w = 1.0 / grid_w as f64;
        let inv_h = 1.0 / grid_h as f64;
        for gy in 0..grid_h {
            let v = (gy as f64 + 0.5) * inv_h;
            for gx in 0..grid_w {
                let u = (gx as f64 + 0.5) * inv_w;
                let (fu, fv) = self.forward_norm(u, v);
                fwd_uv.push([fu as f32, fv as f32]);
                match self.unproject_norm(u, v) {
                    Some((iu, iv)) => {
                        inv_uv.push([iu as f32, iv as f32]);
                        in_content.push(1);
                    }
                    None => {
                        inv_uv.push([-1.0, -1.0]);
                        in_content.push(0);
                    }
                }
            }
        }
        ReprojectGrid {
            grid_w,
            grid_h,
            inv_uv,
            fwd_uv,
            in_content,
        }
    }

    /// Forward-project a normalized bounding box `[u0, v0, u1, v1]` through
    /// [`Self::forward_norm`], sampling `samples_per_edge.max(1)` segments per edge
    /// for a tight curved-bend AABB and clamping to `[0, 1]`.
    pub fn reproject_bbox_norm(
        &self,
        bbox_norm: [f64; 4],
        samples_per_edge: usize,
    ) -> ReprojectedBoxNorm {
        let [u0, v0, u1, v1] = bbox_norm;
        let n = samples_per_edge.max(1);
        let quad_norm = [[u0, v0], [u1, v0], [u1, v1], [u0, v1]].map(|[u, v]| {
            let (ou, ov) = self.forward_norm(u, v);
            [ou, ov]
        });

        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        let mut visit = |u: f64, v: f64| {
            let (tx, ty) = self.forward_norm(u, v);
            min_x = min_x.min(tx);
            min_y = min_y.min(ty);
            max_x = max_x.max(tx);
            max_y = max_y.max(ty);
        };

        for i in 0..=n {
            let t = i as f64 / n as f64;
            visit(u0 + (u1 - u0) * t, v0);
            visit(u0 + (u1 - u0) * t, v1);
            visit(u0, v0 + (v1 - v0) * t);
            visit(u1, v0 + (v1 - v0) * t);
        }

        let raw_bbox_norm = [min_x, min_y, max_x, max_y];
        let c0 = min_x.clamp(0.0, 1.0);
        let c1 = min_y.clamp(0.0, 1.0);
        let c2 = max_x.clamp(0.0, 1.0);
        let c3 = max_y.clamp(0.0, 1.0);
        let clamped_w = (c2 - c0).max(0.0);
        let clamped_h = (c3 - c1).max(0.0);
        let raw_area = (max_x - min_x).max(0.0) * (max_y - min_y).max(0.0);
        let visible_area_frac = if raw_area > 0.0 {
            ((clamped_w * clamped_h) / raw_area).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let in_bounds = clamped_w > 0.0 && clamped_h > 0.0;

        ReprojectedBoxNorm {
            bbox_norm: [c0, c1, c2, c3],
            raw_bbox_norm,
            quad_norm,
            visible_area_frac,
            in_bounds,
        }
    }

    /// Forward-project a closed normalized polygon through [`Self::forward`],
    /// subdividing edges longer than `max_segment_px` (in working-image pixels)
    /// and returning normalized `[0, 1]` output coordinates.
    pub fn reproject_polygon_norm(
        &self,
        poly_norm: &[(f64, f64)],
        max_segment_px: f64,
    ) -> Vec<(f64, f64)> {
        if poly_norm.is_empty() {
            return Vec::new();
        }
        if poly_norm.len() == 1 {
            return vec![self.forward_norm(poly_norm[0].0, poly_norm[0].1)];
        }
        let (ow, oh) = (self.params.width, self.params.height);
        if self.w0 == 0 || self.h0 == 0 || ow == 0 || oh == 0 {
            return poly_norm.to_vec();
        }
        let (wf, hf) = (self.w0 as f64, self.h0 as f64);
        let (owf, ohf) = (ow as f64, oh as f64);
        let mut out = Vec::with_capacity(poly_norm.len());
        for i in 0..poly_norm.len() {
            let (u0, v0) = poly_norm[i];
            let (u1, v1) = poly_norm[(i + 1) % poly_norm.len()];
            let (x0, y0) = (u0 * wf, v0 * hf);
            let (x1, y1) = (u1 * wf, v1 * hf);
            let len = (x1 - x0).hypot(y1 - y0);
            let steps = if max_segment_px > 0.0 {
                (len / max_segment_px).ceil().max(1.0) as usize
            } else {
                1
            };
            for k in 0..steps {
                let t = k as f64 / steps as f64;
                let (ox, oy) = self.forward(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t);
                out.push((ox / owf, oy / ohf));
            }
        }
        out
    }

    #[inline]
    pub(crate) fn lighting_dims(&self) -> (u32, u32) {
        if self.params.rot_scale_fused {
            (self.fw, self.fh)
        } else {
            (self.w_rot, self.h_rot)
        }
    }

    #[inline]
    pub fn unproject(&self, x_out: f64, y_out: f64) -> Option<(f64, f64)> {
        const EPS: f64 = 1e-6;
        // 1. Undo Stage 6d booklet fold kinks (stage == 1) in reverse order.
        let (mut ox, mut oy) = (x_out, y_out);
        for kink in self.params.crease_kinks.iter().rev() {
            if kink.stage == 1 {
                (ox, oy) = kink.backward(ox, oy);
            }
        }

        // 2. Undo downscale (and fused rotation on GPU) -> lighting_dims().
        let (mut lx, mut ly) = self.undo_downscale(ox, oy);
        if self.params.rot_scale_fused && self.rot_active {
            let (cx0, cy0) = (self.fw as f64 / 2.0, self.fh as f64 / 2.0);
            let (cx1, cy1) = (self.w_rot as f64 / 2.0, self.h_rot as f64 / 2.0);
            let dx = lx - cx1;
            let dy = ly - cy1;
            lx = cx0 + dx * self.cst + dy * self.snt;
            ly = cy0 - dx * self.snt + dy * self.cst;
        }

        // 3. Undo Stage 3c radial lens distortion in lighting_dims().
        if self.params.lens_warp_applied {
            let (lw, lh) = self.lighting_dims();
            (lx, ly) = crate::morph_warp::lens_backward(
                lx,
                ly,
                lw,
                lh,
                self.params.dist_k1 as f64,
                self.params.dist_k2 as f64,
            );
        }

        // 4. Undo Stage 3b crease kinks (stage == 0) in reverse order in lighting_dims().
        for kink in self.params.crease_kinks.iter().rev() {
            if kink.stage == 0 {
                (lx, ly) = kink.backward(lx, ly);
            }
        }

        // 5. Undo Stage 3a2 SVF ridged crumple in lighting_dims().
        if let Some(ref svf) = self.svf_crumple {
            (lx, ly) = svf.backward_px(lx, ly);
        }

        // 6. On CPU (!rot_scale_fused), undo rotation -> (x_frame, y_frame).
        let (x_frame, y_frame) = if !self.params.rot_scale_fused && self.rot_active {
            let (cx0, cy0) = (self.fw as f64 / 2.0, self.fh as f64 / 2.0);
            let (cx1, cy1) = (self.w_rot as f64 / 2.0, self.h_rot as f64 / 2.0);
            let dx = lx - cx1;
            let dy = ly - cy1;
            let fx = cx0 + dx * self.cst + dy * self.snt;
            let fy = cy0 - dx * self.snt + dy * self.cst;
            (fx, fy)
        } else {
            (lx, ly)
        };
        if x_frame < -EPS
            || y_frame < -EPS
            || x_frame > self.fw as f64 + EPS
            || y_frame > self.fh as f64 + EPS
        {
            return None;
        }

        // 3. Undo framing -> (x_persp, y_persp).
        let (x_persp, y_persp) = if self.params.frame_mode == "inset" {
            let px = x_frame - self.params.frame_pad_px[0] as f64;
            let py = y_frame - self.params.frame_pad_px[1] as f64;
            if px < -EPS || py < -EPS || px > self.w0 as f64 + EPS || py > self.h0 as f64 + EPS {
                return None;
            }
            (px, py)
        } else {
            (
                x_frame + self.params.frame_cut_px[0] as f64,
                y_frame + self.params.frame_cut_px[1] as f64,
            )
        };

        // 4. Undo perspective -> (x_bend, y_bend).
        let (x_bend, y_bend) = if let Some(ref h_inv) = self.h_inv {
            let (bx, by) = apply_h(h_inv, x_persp, y_persp);
            if bx < -EPS || by < -EPS || bx > self.w0 as f64 + EPS || by > self.h0 as f64 + EPS {
                return None;
            }
            (bx, by)
        } else {
            (x_persp, y_persp)
        };

        // 5. Undo non-linear page bend -> (x_src, y_src).
        let (x_src, y_src) = bend_backward(x_bend, y_bend, self.w0, self.h0, self.params);
        if x_src < -EPS
            || y_src < -EPS
            || x_src > self.w0 as f64 + EPS
            || y_src > self.h0 as f64 + EPS
        {
            return None;
        }
        Some((x_src, y_src))
    }
}

/// Forward-project a point `(x, y)` from working-image space through the full
/// geometric pipeline: non-linear page bend → perspective homography → framing
/// → rotation → exact output downscale.
pub fn transform_point_exact(x: f64, y: f64, params: &DegradeParams) -> (f64, f64) {
    ReprojectContext::new(params).forward(x, y)
}

/// Backward-project a point `(x_out, y_out)` from the final degraded image
/// space back to working-image coordinates `(x_src, y_src)`.
///
/// Returns `None` if the output pixel lies outside the original document page
/// (e.g. rotated desk corners, inset desk padding, or perspective bleed).
pub fn unproject_point_exact(x_out: f64, y_out: f64, params: &DegradeParams) -> Option<(f64, f64)> {
    ReprojectContext::new(params).unproject(x_out, y_out)
}

/// Forward-project an axis-aligned bounding box `[x0, y0, x1, y1]` through
/// [`transform_point_exact`] by sampling `samples_per_edge` segments along each
/// of the 4 perimeter edges, returning the tight AABB `[min_x, min_y, max_x, max_y]`.
pub fn transform_bbox_exact(
    bbox: [f64; 4],
    params: &DegradeParams,
    samples_per_edge: usize,
) -> [f64; 4] {
    let ctx = ReprojectContext::new(params);
    let [x0, y0, x1, y1] = bbox;
    let n = samples_per_edge.max(1);
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;

    let mut visit = |sx: f64, sy: f64| {
        let (tx, ty) = ctx.forward(sx, sy);
        min_x = min_x.min(tx);
        min_y = min_y.min(ty);
        max_x = max_x.max(tx);
        max_y = max_y.max(ty);
    };

    for i in 0..=n {
        let t = i as f64 / n as f64;
        visit(x0 + (x1 - x0) * t, y0);
        visit(x0 + (x1 - x0) * t, y1);
        visit(x0, y0 + (y1 - y0) * t);
        visit(x1, y0 + (y1 - y0) * t);
    }

    [min_x, min_y, max_x, max_y]
}

/// Forward-project a closed polygon through [`transform_point_exact`],
/// subdividing edges longer than `max_segment_px` (in source working-image
/// pixels) so curved page-bend edges are faithfully captured.
pub fn transform_polygon_exact(
    poly: &[(f64, f64)],
    params: &DegradeParams,
    max_segment_px: f64,
) -> Vec<(f64, f64)> {
    if poly.is_empty() {
        return Vec::new();
    }
    let ctx = ReprojectContext::new(params);
    if poly.len() == 1 {
        return vec![ctx.forward(poly[0].0, poly[0].1)];
    }
    let mut out = Vec::with_capacity(poly.len());
    for i in 0..poly.len() {
        let (x0, y0) = poly[i];
        let (x1, y1) = poly[(i + 1) % poly.len()];
        let len = (x1 - x0).hypot(y1 - y0);
        let steps = if max_segment_px > 0.0 {
            (len / max_segment_px).ceil().max(1.0) as usize
        } else {
            1
        };
        for k in 0..steps {
            let t = k as f64 / steps as f64;
            out.push(ctx.forward(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t));
        }
    }
    out
}

/// Forward-project a point `(x, y)` from working-image space through the linear
/// / projective geometric stages recorded in `params`:
/// perspective homography → framing pad/cut → rotation → output downscale.
pub fn transform_point_linear(x: f64, y: f64, params: &DegradeParams) -> (f64, f64) {
    let (w0, h0) = working_dims(params);
    let mut px = x;
    let mut py = y;

    // 1. Perspective homography (forward: src -> dst).
    let has_persp = params
        .corner_offsets
        .iter()
        .any(|o| o[0].abs() > 1e-9 || o[1].abs() > 1e-9);
    if has_persp && w0 > 0 && h0 > 0 {
        let wf = w0 as f64;
        let hf = h0 as f64;
        let src_c = [(0.0, 0.0), (wf, 0.0), (wf, hf), (0.0, hf)];
        let mut dst_c = [(0.0f64, 0.0f64); 4];
        for i in 0..4 {
            dst_c[i] = (
                src_c[i].0 + params.corner_offsets[i][0] as f64,
                src_c[i].1 + params.corner_offsets[i][1] as f64,
            );
        }
        if let Some(h_fwd) = solve_homography(src_c, dst_c) {
            (px, py) = apply_h(&h_fwd, px, py);
        }
    }

    // 2. Photo framing: inset pad or tight crop.
    let (fw, fh) = framed_dims(
        w0,
        h0,
        &params.frame_mode,
        params.frame_pad_px,
        params.frame_cut_px,
    );
    if params.frame_mode == "inset" {
        px += params.frame_pad_px[0] as f64;
        py += params.frame_pad_px[1] as f64;
    } else {
        px -= params.frame_cut_px[0] as f64;
        py -= params.frame_cut_px[1] as f64;
    }

    // 3. Page rotation (canvas-expanding, forward inverse of the bilinear sampler).
    let rot_active = params.rotation_deg.abs() > 0.05 && w0 > 4 && h0 > 4;
    let (w_rot, h_rot) = if rot_active {
        let th32 = params.rotation_deg.to_radians();
        let (sn32, cs32) = (th32.sin().abs(), th32.cos().abs());
        let w2 = ((fw as f32) * cs32 + (fh as f32) * sn32).ceil().max(1.0) as u32;
        let h2 = ((fw as f32) * sn32 + (fh as f32) * cs32).ceil().max(1.0) as u32;
        let (cx0, cy0) = (fw as f64 / 2.0, fh as f64 / 2.0);
        let (cx1, cy1) = (w2 as f64 / 2.0, h2 as f64 / 2.0);
        let th = (params.rotation_deg as f64).to_radians();
        let (snt, cst) = (th.sin(), th.cos());
        let u = px - cx0;
        let v = py - cy0;
        px = cx1 + u * cst - v * snt;
        py = cy1 + u * snt + v * cst;
        (w2, h2)
    } else {
        (fw, fh)
    };

    // 4. Output capture downscale (matching ReprojectContext::forward step 5).
    if params.rot_scale_fused {
        let sx = if params.scale_x > 0.0 {
            params.scale_x as f64
        } else {
            1.0
        };
        let sy = if params.scale_y > 0.0 {
            params.scale_y as f64
        } else {
            1.0
        };
        (px * sx, py * sy)
    } else if params.width > 0
        && params.height > 0
        && (params.width != w_rot || params.height != h_rot)
    {
        let rx = params.width as f64 / w_rot as f64;
        let ry = params.height as f64 / h_rot as f64;
        ((px + 0.5) * rx - 0.5, (py + 0.5) * ry - 0.5)
    } else {
        (px, py)
    }
}

/// Transform an axis-aligned bounding box `[x0, y0, x1, y1]` by sampling
/// `samples_per_edge` segments along each of the 4 perimeter edges and
/// returning the tight transformed AABB `[min_x, min_y, max_x, max_y]`.
pub fn transform_bbox(bbox: [f64; 4], params: &DegradeParams, samples_per_edge: usize) -> [f64; 4] {
    let [x0, y0, x1, y1] = bbox;
    let n = samples_per_edge.max(1);
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;

    let mut visit = |sx: f64, sy: f64| {
        let (tx, ty) = transform_point_linear(sx, sy, params);
        min_x = min_x.min(tx);
        min_y = min_y.min(ty);
        max_x = max_x.max(tx);
        max_y = max_y.max(ty);
    };

    for i in 0..=n {
        let t = i as f64 / n as f64;
        // Top edge: (x0, y0) -> (x1, y0)
        visit(x0 + (x1 - x0) * t, y0);
        // Bottom edge: (x0, y1) -> (x1, y1)
        visit(x0 + (x1 - x0) * t, y1);
        // Left edge: (x0, y0) -> (x0, y1)
        visit(x0, y0 + (y1 - y0) * t);
        // Right edge: (x1, y0) -> (x1, y1)
        visit(x1, y0 + (y1 - y0) * t);
    }

    [min_x, min_y, max_x, max_y]
}

/// Transform a polygon's vertices through [`transform_point_linear`].
pub fn transform_polygon(poly: &[(f64, f64)], params: &DegradeParams) -> Vec<(f64, f64)> {
    poly.iter()
        .map(|&(x, y)| transform_point_linear(x, y, params))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CaptureParams;

    fn identity_params(w: u32, h: u32) -> DegradeParams {
        DegradeParams {
            backend: "cpu".to_string(),
            preset: "full".to_string(),
            width: w,
            height: h,
            orig_width: w,
            orig_height: h,
            src_width: w,
            src_height: h,
            rescale_k: 1.0,
            curl_side: "left".to_string(),
            warp_fit_scale: 1.0,
            frame_mode: "inset".to_string(),
            frame_safe_px: 3,
            dist_fit_scale: 1.0,
            focus_mode: "uniform".to_string(),
            focus_y: 0.5,
            focus_h: 0.2,
            capture: CaptureParams {
                exposure_compress: 1.0,
                banding_period: 4,
                ..CaptureParams::default()
            },
            scale_x: 1.0,
            scale_y: 1.0,
            fold_corner: "none".to_string(),
            highlight: "none".to_string(),
            jpeg_quality: 100,
            codec: "zune".to_string(),
            desk_surface: "none".to_string(),
            ..DegradeParams::default()
        }
    }

    #[test]
    fn identity_transform_preserves_points_bbox_and_polygon() {
        let p = identity_params(200, 100);
        let (x, y) = transform_point_linear(37.5, 81.25, &p);
        assert!((x - 37.5).abs() < 1e-9);
        assert!((y - 81.25).abs() < 1e-9);

        let bb = transform_bbox([10.0, 20.0, 150.0, 80.0], &p, 8);
        assert!((bb[0] - 10.0).abs() < 1e-9);
        assert!((bb[1] - 20.0).abs() < 1e-9);
        assert!((bb[2] - 150.0).abs() < 1e-9);
        assert!((bb[3] - 80.0).abs() < 1e-9);

        let poly = [(5.0, 5.0), (50.0, 10.0), (40.0, 60.0)];
        let out = transform_polygon(&poly, &p);
        assert_eq!(out.len(), poly.len());
        for (a, b) in out.iter().zip(poly.iter()) {
            assert!((a.0 - b.0).abs() < 1e-9);
            assert!((a.1 - b.1).abs() < 1e-9);
        }
    }

    #[test]
    fn framing_rotation_and_scale_match_inverse_sampler() {
        let mut p = identity_params(200, 100);
        p.frame_mode = "inset".to_string();
        p.frame_pad_px = [10, 20, 15, 25];
        p.rotation_deg = 8.0;
        p.rot_scale_fused = true;
        p.scale_x = 0.5;
        p.scale_y = 0.75;

        // Framed dims: (225, 145). Center of framed image = (112.5, 72.5).
        // Working point mapping to framed center is (112.5 - 10, 72.5 - 20) = (102.5, 52.5).
        let th = 8.0f64.to_radians();
        let w2 = (225.0 * th.cos().abs() + 145.0 * th.sin().abs()).ceil();
        let h2 = (225.0 * th.sin().abs() + 145.0 * th.cos().abs()).ceil();
        let (cx_out, cy_out) = transform_point_linear(102.5, 52.5, &p);
        assert!((cx_out - (w2 / 2.0) * 0.5).abs() < 1e-9);
        assert!((cy_out - (h2 / 2.0) * 0.75).abs() < 1e-9);

        // Verify an arbitrary point round-trips through the exact inverse rotation
        // formula used in lib.rs.
        let (wx, wy) = (40.0, 30.0);
        let (ox, oy) = transform_point_linear(wx, wy, &p);
        let rx = ox / 0.5;
        let ry = oy / 0.75;
        let dx = rx - w2 / 2.0;
        let dy = ry - h2 / 2.0;
        let fx = 112.5 + dx * th.cos() + dy * th.sin();
        let fy = 72.5 - dx * th.sin() + dy * th.cos();
        assert!((fx - (wx + 10.0)).abs() < 1e-9);
        assert!((fy - (wy + 20.0)).abs() < 1e-9);

        // Tight crop + scale test
        let mut p_tight = identity_params(200, 100);
        p_tight.frame_mode = "tight".to_string();
        p_tight.frame_cut_px = [12, 8, 10, 6];
        p_tight.rot_scale_fused = true;
        p_tight.scale_x = 0.5;
        p_tight.scale_y = 0.5;
        let (tx, ty) = transform_point_linear(52.0, 28.0, &p_tight);
        assert!((tx - 20.0).abs() < 1e-9);
        assert!((ty - 10.0).abs() < 1e-9);

        // Non-fused CPU downscale uses pixel-center alignment matching ReprojectContext::forward.
        let mut p_cpu = identity_params(200, 100);
        p_cpu.width = 100;
        p_cpu.height = 50;
        p_cpu.rot_scale_fused = false;
        let (cx_lin, cy_lin) = transform_point_linear(40.0, 30.0, &p_cpu);
        let (cx_ex, cy_ex) = transform_point_exact(40.0, 30.0, &p_cpu);
        assert!((cx_lin - cx_ex).abs() < 1e-12);
        assert!((cy_lin - cy_ex).abs() < 1e-12);
        assert!((cx_lin - ((40.0 + 0.5) * 0.5 - 0.5)).abs() < 1e-12);
        assert!((cy_lin - ((30.0 + 0.5) * 0.5 - 0.5)).abs() < 1e-12);
    }

    #[test]
    fn perspective_and_bbox_sampling() {
        let mut p = identity_params(100, 100);
        // Pure translation via corner offsets: shift all 4 corners by (+5, +10).
        p.corner_offsets = [[5.0, 10.0]; 4];
        let (x, y) = transform_point_linear(20.0, 30.0, &p);
        assert!((x - 25.0).abs() < 1e-6);
        assert!((y - 40.0).abs() < 1e-6);

        let bb = transform_bbox([10.0, 10.0, 50.0, 60.0], &p, 4);
        assert!((bb[0] - 15.0).abs() < 1e-6);
        assert!((bb[1] - 20.0).abs() < 1e-6);
        assert!((bb[2] - 55.0).abs() < 1e-6);
        assert!((bb[3] - 70.0).abs() < 1e-6);
    }

    #[test]
    fn end_to_end_reprojection_aligns_with_degraded_ink() {
        use crate::{content_bbox_thresh, degrade_image, DegradeConfig, StageToggles};
        use image::{Rgb, RgbImage};

        let (w, h) = (320u32, 240u32);
        let mut img = RgbImage::from_pixel(w, h, Rgb([250, 250, 248]));
        let src_box = [90u32, 70u32, 230u32, 170u32];
        for y in src_box[1]..=src_box[3] {
            for x in src_box[0]..=src_box[2] {
                img.put_pixel(x, y, Rgb([15, 15, 18]));
            }
        }

        let mut cfg = DegradeConfig::default().with_seed(101).with_strength(0.45);
        cfg.scale_min = 0.75;
        cfg.toggles = StageToggles {
            skip_bend: true,
            ..StageToggles::reduced()
        };
        let res = degrade_image(img, &cfg).expect("degrade_image must succeed");
        let p = &res.params;

        let proj = transform_bbox(
            [
                src_box[0] as f64,
                src_box[1] as f64,
                src_box[2] as f64,
                src_box[3] as f64,
            ],
            p,
            16,
        );
        assert!(proj[0] >= 0.0 && proj[1] >= 0.0);
        assert!(proj[2] <= p.width as f64 && proj[3] <= p.height as f64);

        // Locate dark pixels inside the interior of the degraded image (excluding
        // dark desk fill around the page border by checking the center of the
        // reprojected box is actually dark ink, and its outer neighborhood is
        // lighter paper).
        let cx = ((proj[0] + proj[2]) * 0.5).round() as u32;
        let cy = ((proj[1] + proj[3]) * 0.5).round() as u32;
        let center_px = res.image.get_pixel(cx, cy).0;
        let center_luma = (center_px[0] as f32 + center_px[1] as f32 + center_px[2] as f32) / 3.0;
        assert!(
            center_luma < 140.0,
            "reprojected center ({cx},{cy}) should land on dark ink, got luma={center_luma}"
        );

        // Also check that sampling the degraded buffer strictly inside the
        // reprojected box finds ink covering the expected span.
        let buf: Vec<f32> = res.image.as_raw().iter().map(|&v| v as f32).collect();
        let x0 = (proj[0].floor().max(0.0) as u32).min(p.width.saturating_sub(1));
        let y0 = (proj[1].floor().max(0.0) as u32).min(p.height.saturating_sub(1));
        let x1 = (proj[2].ceil().max(0.0) as u32).min(p.width);
        let y1 = (proj[3].ceil().max(0.0) as u32).min(p.height);
        let crop_w = x1.saturating_sub(x0).max(1);
        let crop_h = y1.saturating_sub(y0).max(1);
        let mut crop = vec![255.0f32; (crop_w * crop_h * 3) as usize];
        for y in 0..crop_h {
            for x in 0..crop_w {
                let si = (((y0 + y) * p.width + (x0 + x)) * 3) as usize;
                let di = ((y * crop_w + x) * 3) as usize;
                crop[di..di + 3].copy_from_slice(&buf[si..si + 3]);
            }
        }
        let found = content_bbox_thresh(&crop, crop_w, crop_h, 150.0)
            .expect("degraded ink must appear inside reprojected bbox");
        let found_w = found[2] - found[0] + 1;
        let found_h = found[3] - found[1] + 1;
        assert!(
            found_w as f64 >= crop_w as f64 * 0.70 && found_h as f64 >= crop_h as f64 * 0.70,
            "ink span ({found_w}x{found_h}) should fill >=70% of reprojected box ({crop_w}x{crop_h})"
        );
    }

    #[test]
    fn exact_round_trip_all_six_bend_modes() {
        let (w0, h0) = (400u32, 300u32);
        let modes = ["left", "right", "top", "bottom", "spine", "ripple"];
        for (mi, &mode) in modes.iter().enumerate() {
            let mut p = identity_params(w0, h0);
            p.strength = 1.0;
            p.curl_side = mode.to_string();
            p.curl_px = w0 as f32 * 0.08;
            p.curl_shade = 0.35;
            p.bend_spine_cx = w0 as f32 * 0.48;
            p.bend_spine_w = w0 as f32 * 0.05;
            p.bend_spine_arc_px = 6.5;
            p.bend_ripple_fx = 2.2;
            p.bend_ripple_fy = 1.8;
            p.bend_ripple_ph = 1.1;
            p.corner_offsets = [[14.0, 9.0], [-12.0, 11.0], [-10.0, -13.0], [15.0, -8.0]];
            if mi % 2 == 0 {
                p.frame_mode = "inset".to_string();
                p.frame_pad_px = [12, 10, 14, 11];
            } else {
                p.frame_mode = "tight".to_string();
                p.frame_cut_px = [6, 5, 7, 4];
            }
            p.rotation_deg = -7.5;
            let (fw, fh) = framed_dims(w0, h0, &p.frame_mode, p.frame_pad_px, p.frame_cut_px);
            let th = p.rotation_deg.to_radians();
            let w_rot = ((fw as f32) * th.cos().abs() + (fh as f32) * th.sin().abs())
                .ceil()
                .max(1.0) as u32;
            let h_rot = ((fw as f32) * th.sin().abs() + (fh as f32) * th.cos().abs())
                .ceil()
                .max(1.0) as u32;
            p.scale_x = 0.67;
            p.scale_y = 0.64;
            p.width = ((w_rot as f32 * p.scale_x) as u32).max(1);
            p.height = ((h_rot as f32 * p.scale_y) as u32).max(1);

            let mut max_err = 0.0f64;
            for gy in 1..=7 {
                for gx in 1..=7 {
                    let x = 35.0 + (w0 as f64 - 70.0) * (gx as f64 / 8.0);
                    let y = 30.0 + (h0 as f64 - 60.0) * (gy as f64 / 8.0);
                    let (ox, oy) = transform_point_exact(x, y, &p);
                    let (rx, ry) = unproject_point_exact(ox, oy, &p).unwrap_or_else(|| {
                        panic!("mode={mode} point ({x},{y}) -> ({ox},{oy}) unprojected to None")
                    });
                    let err = (rx - x).hypot(ry - y);
                    max_err = max_err.max(err);
                }
            }
            assert!(
                max_err < 1e-9,
                "mode={mode}: round-trip error {max_err:.3e} px exceeds 1e-9"
            );

            // Also verify transform_bbox_exact and transform_polygon_exact run cleanly.
            let bb = transform_bbox_exact([50.0, 40.0, 350.0, 260.0], &p, 16);
            assert!(bb[2] > bb[0] && bb[3] > bb[1]);
            let poly = [(50.0, 40.0), (350.0, 40.0), (350.0, 260.0), (50.0, 260.0)];
            let tpoly = transform_polygon_exact(&poly, &p, 50.0);
            assert!(tpoly.len() > poly.len());
        }
    }

    #[test]
    fn rendered_ink_centroid_error_under_quarter_pixel() {
        use crate::{degrade_image, DegradeConfig, StageToggles};
        use image::{Rgb, RgbImage};

        let (w, h) = (480u32, 360u32);
        let mut img = RgbImage::from_pixel(w, h, Rgb([255, 255, 255]));
        // Place a 3x3 grid of compact symmetric 5x5 black dots (dx^2+dy^2 <= 5)
        // in the interior so non-linear bend curvature (Jensen's inequality)
        // doesn't shift the dot's centroid away from its geometric center.
        let centers: Vec<(u32, u32)> = [120u32, 240, 360]
            .into_iter()
            .flat_map(|cx| [90u32, 180, 270].into_iter().map(move |cy| (cx, cy)))
            .collect();
        for &(cx, cy) in &centers {
            for dy in -2i32..=2 {
                for dx in -2i32..=2 {
                    if dx * dx + dy * dy <= 5 {
                        img.put_pixel(
                            (cx as i32 + dx) as u32,
                            (cy as i32 + dy) as u32,
                            Rgb([0, 0, 0]),
                        );
                    }
                }
            }
        }

        let mut seen_spine = false;
        let mut seen_ripple = false;
        let mut seen_edge = false;
        let mut global_max_err = 0.0f64;

        for seed in 0..40u64 {
            if seen_spine && seen_ripple && seen_edge {
                break;
            }
            let mut cfg = DegradeConfig::default().with_seed(seed).with_strength(0.55);
            cfg.scale_min = 0.65;
            cfg.jpeg_quality = Some(100);
            cfg.toggles = StageToggles::reduced();
            let res = degrade_image(img.clone(), &cfg).expect("degrade_image must succeed");
            let p = &res.params;

            let is_spine = p.curl_side == "spine";
            let is_ripple = p.curl_side == "ripple";
            let is_edge = !is_spine && !is_ripple;
            if (is_spine && seen_spine) || (is_ripple && seen_ripple) || (is_edge && seen_edge) {
                continue;
            }

            let mut errs = Vec::new();
            for &(cx, cy) in &centers {
                let (px, py) = transform_point_exact(cx as f64, cy as f64, p);
                let ix = px.round() as i32;
                let iy = py.round() as i32;
                let rad = 6i32;
                if ix - rad < 2
                    || iy - rad < 2
                    || ix + rad >= p.width as i32 - 2
                    || iy + rad >= p.height as i32 - 2
                {
                    continue;
                }
                // Measure local background luma around the perimeter of the window.
                let mut bg_sum = 0.0f64;
                let mut bg_n = 0usize;
                for dy in -rad..=rad {
                    for dx in -rad..=rad {
                        if dx.abs() == rad || dy.abs() == rad {
                            let rgb = res.image.get_pixel((ix + dx) as u32, (iy + dy) as u32).0;
                            bg_sum += (rgb[0] as f64 + rgb[1] as f64 + rgb[2] as f64) / 3.0;
                            bg_n += 1;
                        }
                    }
                }
                let bg = bg_sum / bg_n as f64;
                if bg < 160.0 {
                    // Occluded by a dark artifact (e.g. sticky note/stain/fold).
                    continue;
                }
                // Use a tight core-ink threshold so faint wear/misregistration
                // halos (-18 luma) don't bias the geometric centroid.
                let thresh = bg * 0.50;
                let (mut wx, mut wy, mut wsum) = (0.0f64, 0.0f64, 0.0f64);
                let mut dark_count = 0usize;
                for dy in -(rad - 1)..=(rad - 1) {
                    for dx in -(rad - 1)..=(rad - 1) {
                        let gx = ix + dx;
                        let gy = iy + dy;
                        let rgb = res.image.get_pixel(gx as u32, gy as u32).0;
                        let luma = (rgb[0] as f64 + rgb[1] as f64 + rgb[2] as f64) / 3.0;
                        if luma < thresh {
                            let weight = (thresh - luma).max(0.0);
                            wx += gx as f64 * weight;
                            wy += gy as f64 * weight;
                            wsum += weight;
                            dark_count += 1;
                        }
                    }
                }
                if !(3..=60).contains(&dark_count) || wsum <= 0.0 {
                    continue;
                }
                let (mx, my) = (wx / wsum, wy / wsum);
                let err = (mx - px).hypot(my - py);
                errs.push(err);
            }
            if errs.len() >= 5 {
                errs.sort_by(|a, b| a.total_cmp(b));
                let median_err = errs[errs.len() / 2];
                // Trim at most 1 outlier dot that may be partially hit by a random
                // ink-dropout cluster, eraser smudge, or specular sheen edge.
                let trimmed_max = errs[errs.len() - 2];
                assert!(
                    median_err < 0.20,
                    "seed={seed} mode={} median centroid err={median_err:.4} px >= 0.20 px",
                    p.curl_side
                );
                assert!(
                    trimmed_max < 0.25,
                    "seed={seed} mode={} trimmed max centroid err={trimmed_max:.4} px >= 0.25 px",
                    p.curl_side
                );
                global_max_err = global_max_err.max(trimmed_max);
                if is_spine {
                    seen_spine = true;
                } else if is_ripple {
                    seen_ripple = true;
                } else {
                    seen_edge = true;
                }
            }
        }
        assert!(
            seen_spine && seen_ripple && seen_edge,
            "expected to verify all 3 bend families (spine={seen_spine}, ripple={seen_ripple}, edge={seen_edge})"
        );
        assert!(
            global_max_err < 0.25,
            "global max centroid err={global_max_err:.4} px >= 0.25 px"
        );
    }

    #[test]
    fn unproject_rejects_out_of_frame_coords_even_without_rotation() {
        let params = DegradeParams {
            width: 80,
            height: 80,
            orig_width: 100,
            orig_height: 100,
            src_width: 100,
            src_height: 100,
            frame_mode: "tight".to_string(),
            frame_cut_px: [10, 10, 10, 10],
            rotation_deg: 0.0,
            ..Default::default()
        };
        let ctx = ReprojectContext::new(&params);
        assert!(!ctx.rot_active);
        assert!(ctx.unproject(-5.0, 40.0).is_none());
        assert!(ctx.unproject(85.0, 40.0).is_none());
        assert!(ctx.unproject(40.0, -5.0).is_none());
        assert!(ctx.unproject(40.0, 85.0).is_none());
        assert!(ctx.unproject(0.0, 0.0).is_some());
    }

    fn bent_perspective_params(mode: &str, w0: u32, h0: u32, tight: bool) -> DegradeParams {
        let mut p = identity_params(w0, h0);
        p.strength = 1.0;
        p.curl_side = mode.to_string();
        p.curl_px = w0 as f32 * 0.08;
        p.curl_shade = 0.35;
        p.bend_spine_cx = w0 as f32 * 0.48;
        p.bend_spine_w = w0 as f32 * 0.05;
        p.bend_spine_arc_px = 6.5;
        p.bend_ripple_fx = 2.2;
        p.bend_ripple_fy = 1.8;
        p.bend_ripple_ph = 1.1;
        p.corner_offsets = [[14.0, 9.0], [-12.0, 11.0], [-10.0, -13.0], [15.0, -8.0]];
        if tight {
            p.frame_mode = "tight".to_string();
            p.frame_cut_px = [6, 5, 7, 4];
        } else {
            p.frame_mode = "inset".to_string();
            p.frame_pad_px = [12, 10, 14, 11];
        }
        p.rotation_deg = -7.5;
        let (fw, fh) = framed_dims(w0, h0, &p.frame_mode, p.frame_pad_px, p.frame_cut_px);
        let th = p.rotation_deg.to_radians();
        let w_rot = ((fw as f32) * th.cos().abs() + (fh as f32) * th.sin().abs())
            .ceil()
            .max(1.0) as u32;
        let h_rot = ((fw as f32) * th.sin().abs() + (fh as f32) * th.cos().abs())
            .ceil()
            .max(1.0) as u32;
        p.scale_x = 0.67;
        p.scale_y = 0.64;
        p.width = ((w_rot as f32 * p.scale_x) as u32).max(1);
        p.height = ((h_rot as f32 * p.scale_y) as u32).max(1);
        p
    }

    #[test]
    fn reproject_context_dims_and_normalized_invariance() {
        // Fallback orig_dims when orig_width or orig_height is 0.
        let mut p_zero_orig = identity_params(120, 80);
        p_zero_orig.orig_width = 0;
        let ctx_zero_orig = ReprojectContext::new(&p_zero_orig);
        assert_eq!(ctx_zero_orig.orig_dims(), (120, 80));
        assert_eq!(ctx_zero_orig.working_dims(), (120, 80));
        assert_eq!(ctx_zero_orig.output_dims(), (120, 80));

        // Zero-dim guards avoid division by zero / NaN.
        let mut p_empty = identity_params(120, 80);
        p_empty.width = 0;
        let ctx_empty = ReprojectContext::new(&p_empty);
        assert_eq!(ctx_empty.forward_norm(0.25, 0.75), (0.25, 0.75));
        assert_eq!(ctx_empty.unproject_norm(0.25, 0.75), None);
        assert_eq!(
            ctx_empty.page_corners_out_norm(),
            [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
        );
        assert_eq!(
            ctx_empty.visible_page_quads_out_norm(),
            ([[0.0; 2]; 4], [[0.0; 2]; 4])
        );
        let empty_grid = ctx_empty.sample_warp_grid(3, 2);
        assert_eq!(empty_grid.in_content, vec![0u8; 6]);
        assert!(empty_grid.inv_uv.iter().all(|&uv| uv == [-1.0, -1.0]));
        let sample_poly = [(0.1, 0.2), (0.9, 0.2), (0.9, 0.8)];
        assert_eq!(
            ctx_empty.reproject_polygon_norm(&sample_poly, 10.0),
            sample_poly
        );

        // Normalized invariance between train_width-rescaled (orig=2480, train=1240)
        // and native working resolution (orig=1240, train=0) for both CPU and fused paths.
        for &fused in &[false, true] {
            let mut p_scaled = bent_perspective_params("spine", 1240, 1754, false);
            p_scaled.orig_width = 2480;
            p_scaled.orig_height = 3508;
            p_scaled.src_width = 2480;
            p_scaled.src_height = 3508;
            p_scaled.train_width = 1240;
            p_scaled.rescale_k = 0.5;
            p_scaled.rot_scale_fused = fused;

            let mut p_direct = p_scaled.clone();
            p_direct.orig_width = 1240;
            p_direct.orig_height = 1754;
            p_direct.src_width = 1240;
            p_direct.src_height = 1754;
            p_direct.train_width = 0;
            p_direct.rescale_k = 1.0;

            let ctx_a = ReprojectContext::new(&p_scaled);
            let ctx_b = ReprojectContext::new(&p_direct);
            assert_eq!(ctx_a.orig_dims(), (2480, 3508));
            assert_eq!(ctx_b.orig_dims(), (1240, 1754));
            assert_eq!(ctx_a.working_dims(), (1240, 1754));
            assert_eq!(ctx_b.working_dims(), (1240, 1754));
            assert_eq!(ctx_a.output_dims(), ctx_b.output_dims());

            for gy in 1..=6 {
                for gx in 1..=6 {
                    let u = gx as f64 / 7.0;
                    let v = gy as f64 / 7.0;
                    let (au, av) = ctx_a.forward_norm(u, v);
                    let (bu, bv) = ctx_b.forward_norm(u, v);
                    assert!(
                        (au - bu).hypot(av - bv) < 1e-9,
                        "fused={fused} forward_norm mismatch at ({u},{v})"
                    );
                    let (ru, rv) = ctx_a
                        .unproject_norm(au, av)
                        .expect("interior point must unproject");
                    let (ru2, rv2) = ctx_b
                        .unproject_norm(bu, bv)
                        .expect("interior point must unproject");
                    assert!((ru - u).hypot(rv - v) < 1e-9);
                    assert!((ru - ru2).hypot(rv - rv2) < 1e-9);
                }
            }

            for (ca, cb) in ctx_a
                .page_corners_out_norm()
                .iter()
                .zip(ctx_b.page_corners_out_norm().iter())
            {
                assert!((ca[0] - cb[0]).hypot(ca[1] - cb[1]) < 1e-9);
            }
            let (qa, ra) = ctx_a.visible_page_quads_out_norm();
            let (qb, rb) = ctx_b.visible_page_quads_out_norm();
            for i in 0..4 {
                assert!((qa[i][0] - qb[i][0]).hypot(qa[i][1] - qb[i][1]) < 1e-9);
                assert!((ra[i][0] - rb[i][0]).hypot(ra[i][1] - rb[i][1]) < 1e-9);
            }
            // Also verify visible_page_quads_out_norm matches manual division of visible_page_quads_out.
            let (q_px, r_px) = ctx_a.visible_page_quads_out();
            let (ow, oh) = ctx_a.output_dims();
            for i in 0..4 {
                assert!((qa[i][0] - q_px[i].0 / ow as f64).abs() < 1e-12);
                assert!((qa[i][1] - q_px[i].1 / oh as f64).abs() < 1e-12);
                assert!((ra[i][0] - r_px[i].0 / ow as f64).abs() < 1e-12);
                assert!((ra[i][1] - r_px[i].1 / oh as f64).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn sample_warp_grid_accuracy_across_inset_tight_and_rotated() {
        let empty = ReprojectContext::new(&identity_params(100, 100)).sample_warp_grid(0, 8);
        assert_eq!(empty.grid_w, 0);
        assert_eq!(empty.grid_h, 8);
        assert!(empty.inv_uv.is_empty());
        assert!(empty.fwd_uv.is_empty());
        assert!(empty.in_content.is_empty());

        let mut p_inset = identity_params(200, 150);
        p_inset.frame_mode = "inset".to_string();
        p_inset.frame_pad_px = [40, 30, 40, 30];
        p_inset.width = 280;
        p_inset.height = 210;

        let mut p_tight = identity_params(200, 150);
        p_tight.frame_mode = "tight".to_string();
        p_tight.frame_cut_px = [20, 15, 20, 15];
        p_tight.width = 160;
        p_tight.height = 120;

        let p_rot = bent_perspective_params("left", 320, 240, false);

        let cases = [
            ("inset", p_inset, true, true),
            ("tight", p_tight, true, false),
            ("rotated", p_rot, true, true),
        ];

        let (gw, gh) = (24usize, 18usize);
        for (label, params, expect_inside, expect_outside) in cases {
            let ctx = ReprojectContext::new(&params);
            let grid = ctx.sample_warp_grid(gw, gh);
            assert_eq!(grid.grid_w, gw);
            assert_eq!(grid.grid_h, gh);
            assert_eq!(grid.inv_uv.len(), gw * gh);
            assert_eq!(grid.fwd_uv.len(), gw * gh);
            assert_eq!(grid.in_content.len(), gw * gh);

            let mut seen_in = 0usize;
            let mut seen_out = 0usize;
            for gy in 0..gh {
                let v = (gy as f64 + 0.5) / gh as f64;
                for gx in 0..gw {
                    let u = (gx as f64 + 0.5) / gw as f64;
                    let idx = gy * gw + gx;
                    let [fu, fv] = grid.fwd_uv[idx];
                    let (efu, efv) = ctx.forward_norm(u, v);
                    assert!((fu as f64 - efu).hypot(fv as f64 - efv) < 1e-6);

                    if grid.in_content[idx] == 0 {
                        assert_eq!(
                            grid.inv_uv[idx],
                            [-1.0, -1.0],
                            "case={label} idx={idx}: outside cell must store [-1.0, -1.0]"
                        );
                        seen_out += 1;
                    } else {
                        assert_eq!(grid.in_content[idx], 1);
                        assert_ne!(
                            grid.inv_uv[idx],
                            [-1.0, -1.0],
                            "case={label} idx={idx}: inside cell must not store sentinel"
                        );
                        let [iu, iv] = grid.inv_uv[idx];
                        let (ru, rv) = ctx.forward_norm(iu as f64, iv as f64);
                        let err = (ru - u).hypot(rv - v);
                        assert!(
                            err < 1e-5,
                            "case={label} cell=({gx},{gy}) f32 round-trip err={err:.3e} >= 1e-5"
                        );
                        seen_in += 1;
                    }
                }
            }
            assert_eq!(seen_in > 0, expect_inside, "case={label} seen_in={seen_in}");
            assert_eq!(
                seen_out > 0,
                expect_outside,
                "case={label} seen_out={seen_out}"
            );
        }
    }

    #[test]
    fn reproject_bbox_norm_all_six_bend_modes_and_cropping() {
        let (w0, h0) = (400u32, 300u32);
        let modes = ["left", "right", "top", "bottom", "spine", "ripple"];
        let box_norm = [0.125, 0.15, 0.875, 0.85];
        for (mi, &mode) in modes.iter().enumerate() {
            let p = bent_perspective_params(mode, w0, h0, mi % 2 == 1);
            let ctx = ReprojectContext::new(&p);
            let (ow, oh) = ctx.output_dims();
            let res = ctx.reproject_bbox_norm(box_norm, 32);
            let res_coarse = ctx.reproject_bbox_norm(box_norm, 0);

            let expected_quad = [
                (box_norm[0], box_norm[1]),
                (box_norm[2], box_norm[1]),
                (box_norm[2], box_norm[3]),
                (box_norm[0], box_norm[3]),
            ]
            .map(|(u, v)| {
                let (ou, ov) = ctx.forward_norm(u, v);
                [ou, ov]
            });
            for i in 0..4 {
                assert!((res.quad_norm[i][0] - expected_quad[i][0]).abs() < 1e-12);
                assert!((res.quad_norm[i][1] - expected_quad[i][1]).abs() < 1e-12);
            }

            let px_bb = transform_bbox_exact(
                [
                    box_norm[0] * w0 as f64,
                    box_norm[1] * h0 as f64,
                    box_norm[2] * w0 as f64,
                    box_norm[3] * h0 as f64,
                ],
                &p,
                32,
            );
            assert!((res.raw_bbox_norm[0] - px_bb[0] / ow as f64).abs() < 1e-12);
            assert!((res.raw_bbox_norm[1] - px_bb[1] / oh as f64).abs() < 1e-12);
            assert!((res.raw_bbox_norm[2] - px_bb[2] / ow as f64).abs() < 1e-12);
            assert!((res.raw_bbox_norm[3] - px_bb[3] / oh as f64).abs() < 1e-12);

            // Fine sampling must enclose coarse (corner-only) sampling.
            assert!(res.raw_bbox_norm[0] <= res_coarse.raw_bbox_norm[0] + 1e-12);
            assert!(res.raw_bbox_norm[1] <= res_coarse.raw_bbox_norm[1] + 1e-12);
            assert!(res.raw_bbox_norm[2] >= res_coarse.raw_bbox_norm[2] - 1e-12);
            assert!(res.raw_bbox_norm[3] >= res_coarse.raw_bbox_norm[3] - 1e-12);

            assert!(res.in_bounds);
            assert!((res.visible_area_frac - 1.0).abs() < 1e-12);
            for &coord in &res.bbox_norm {
                assert!((0.0..=1.0).contains(&coord));
            }
        }

        // Curved edge sampling captures bulge beyond corner-only projection.
        let mut p_curve = identity_params(400, 300);
        p_curve.curl_side = "top".to_string();
        p_curve.curl_px = 40.0;
        let ctx_curve = ReprojectContext::new(&p_curve);
        let bb_fine = ctx_curve.reproject_bbox_norm([0.05, 0.05, 0.95, 0.5], 32);
        let bb_corners = ctx_curve.reproject_bbox_norm([0.05, 0.05, 0.95, 0.5], 1);
        assert!(bb_fine.raw_bbox_norm[1] < bb_corners.raw_bbox_norm[1] - 1e-3);

        // Tight crop partially clipping and fully clipping boxes.
        let mut p_crop = identity_params(400, 300);
        p_crop.frame_mode = "tight".to_string();
        p_crop.frame_cut_px = [80, 60, 0, 0];
        p_crop.width = 320;
        p_crop.height = 240;
        let ctx_crop = ReprojectContext::new(&p_crop);

        let partial = ctx_crop.reproject_bbox_norm([0.1, 0.1, 0.5, 0.5], 8);
        assert!(partial.in_bounds);
        assert!(partial.raw_bbox_norm[0] < 0.0);
        assert!(partial.raw_bbox_norm[1] < 0.0);
        assert!(partial.bbox_norm[0] == 0.0 && partial.bbox_norm[1] == 0.0);
        assert!(partial.visible_area_frac > 0.0 && partial.visible_area_frac < 1.0);

        let outside = ctx_crop.reproject_bbox_norm([0.0, 0.0, 0.1, 0.1], 8);
        assert!(!outside.in_bounds);
        assert_eq!(outside.visible_area_frac, 0.0);

        let degenerate = ctx_crop.reproject_bbox_norm([0.5, 0.5, 0.5, 0.5], 8);
        assert!(!degenerate.in_bounds);
        assert_eq!(degenerate.visible_area_frac, 0.0);
    }

    #[test]
    fn reproject_polygon_norm_subdivides_curved_edges() {
        let p = bent_perspective_params("ripple", 400, 300, false);
        let ctx = ReprojectContext::new(&p);
        let (ow, oh) = ctx.output_dims();

        assert!(ctx.reproject_polygon_norm(&[], 20.0).is_empty());
        let single = ctx.reproject_polygon_norm(&[(0.25, 0.75)], 20.0);
        assert_eq!(single.len(), 1);
        let (su, sv) = ctx.forward_norm(0.25, 0.75);
        assert!((single[0].0 - su).hypot(single[0].1 - sv) < 1e-12);

        let poly_norm = [(0.1, 0.15), (0.9, 0.15), (0.9, 0.85), (0.1, 0.85)];
        let unsub = ctx.reproject_polygon_norm(&poly_norm, 0.0);
        assert_eq!(unsub.len(), poly_norm.len());

        let sub = ctx.reproject_polygon_norm(&poly_norm, 40.0);
        assert!(sub.len() > poly_norm.len() * 4);

        let poly_px: Vec<(f64, f64)> = poly_norm
            .iter()
            .map(|&(u, v)| (u * 400.0, v * 300.0))
            .collect();
        let expected = transform_polygon_exact(&poly_px, &p, 40.0);
        assert_eq!(sub.len(), expected.len());
        for (a, b) in sub.iter().zip(expected.iter()) {
            assert!((a.0 - b.0 / ow as f64).abs() < 1e-12);
            assert!((a.1 - b.1 / oh as f64).abs() < 1e-12);
        }

        // Verify midpoint of the top edge bends away from the straight corner chord.
        let p0 = ctx.forward_norm(0.1, 0.15);
        let p1 = ctx.forward_norm(0.9, 0.15);
        let top_steps = ((0.8 * 400.0_f64) / 40.0).ceil() as usize;
        let mid = sub[top_steps / 2];
        let chord_mid = ((p0.0 + p1.0) * 0.5, (p0.1 + p1.1) * 0.5);
        assert!(
            (mid.0 - chord_mid.0).hypot(mid.1 - chord_mid.1) > 1e-3,
            "subdivided midpoint should deviate from straight chord on ripple bend"
        );
    }

    #[test]
    fn morph_free4_round_trip_and_flatbed_gating() {
        use crate::{
            band_folder::BandFolderConfig, degrade_image, morph_warp, BackendPreference,
            DegradeConfig, Degrader, DocumentProfile, StageToggles,
        };
        use image::{Rgb, RgbImage};

        // 1. Combined round-trip for both CPU (!rot_scale_fused) and GPU (rot_scale_fused).
        for &fused in &[false, true] {
            let mut p = bent_perspective_params("spine", 400, 300, false);
            p.rot_scale_fused = fused;
            p.crumple_geom_seed = 0x1234_5678 ^ morph_warp::TAG_CRUMPLE_GEOM;
            p.crumple_geom_amp_px = 6.5;
            p.crumple_geom_grid = morph_warp::DEFAULT_SVF_GRID;
            p.lens_warp_applied = true;
            p.dist_k1 = -0.04;
            p.dist_k2 = -0.008;
            p.crease_kinks = vec![
                morph_warp::CreaseKinkParam::normalized(
                    210.0, 150.0, 0.85, 0.52, 1.12, 0.91, 0.14, -0.11, 0,
                ),
                morph_warp::CreaseKinkParam::normalized(
                    160.0, 140.0, -0.4, 0.92, 0.94, 1.09, -0.08, 0.13, 0,
                ),
                morph_warp::CreaseKinkParam::normalized(
                    p.width as f64 * 0.5,
                    p.height as f64 * 0.5,
                    1.0,
                    0.0,
                    1.08,
                    0.95,
                    0.06,
                    -0.05,
                    1,
                ),
            ];
            let ctx = ReprojectContext::new(&p);
            let mut max_err = 0.0f64;
            for gy in 1..=6 {
                for gx in 1..=6 {
                    let x = 60.0 + 280.0 * (gx as f64 / 7.0);
                    let y = 50.0 + 200.0 * (gy as f64 / 7.0);
                    let (ox, oy) = ctx.forward(x, y);
                    let (rx, ry) = ctx
                        .unproject(ox, oy)
                        .expect("interior point must unproject");
                    max_err = max_err.max((rx - x).hypot(ry - y));
                }
            }
            assert!(
                max_err < 1e-5,
                "fused={fused} combined MorphFree-4 round-trip error {max_err:.3e} px >= 1e-5"
            );

            // Crease + lens only (no SVF) must hit < 1e-11 px even through bend + homography.
            let mut p_exact = p.clone();
            p_exact.crumple_geom_amp_px = 0.0;
            p_exact.crumple_geom_grid = 0;
            let ctx_exact = ReprojectContext::new(&p_exact);
            let mut max_exact = 0.0f64;
            for gy in 1..=6 {
                for gx in 1..=6 {
                    let x = 60.0 + 280.0 * (gx as f64 / 7.0);
                    let y = 50.0 + 200.0 * (gy as f64 / 7.0);
                    let (ox, oy) = ctx_exact.forward(x, y);
                    let (rx, ry) = ctx_exact
                        .unproject(ox, oy)
                        .expect("interior point must unproject");
                    max_exact = max_exact.max((rx - x).hypot(ry - y));
                }
            }
            assert!(
                max_exact < 1e-9,
                "fused={fused} crease+lens+bend round-trip error {max_exact:.3e} px >= 1e-9"
            );
        }

        // 2. Flatbed / scanner profiles must have zero geometric relief and no MorphFree-4 warps.
        let mut img = RgbImage::from_pixel(160, 160, Rgb([248, 248, 246]));
        for y in 40..120 {
            for x in 40..120 {
                img.put_pixel(x, y, Rgb([20, 20, 20]));
            }
        }
        for prof in [
            DocumentProfile::OfficeScan,
            DocumentProfile::ArchivalFlatbedScan,
            DocumentProfile::PhotocopyXerox,
            DocumentProfile::LibraryOverhead,
        ] {
            let deg = Degrader::builder()
                .profile(prof)
                .backend(BackendPreference::Cpu)
                .build()
                .unwrap();
            let res = deg.degrade_image(&img, 42).unwrap();
            assert_eq!(res.params.crumple_geom_amp_px, 0.0, "prof={prof:?}");
            assert_eq!(res.params.crumple_geom_grid, 0, "prof={prof:?}");
            assert_eq!(res.params.crumple_geom_seed, 0, "prof={prof:?}");
            assert!(res.params.crease_kinks.is_empty(), "prof={prof:?}");
            assert!(!res.params.lens_warp_applied, "prof={prof:?}");
        }

        // 3. Booklet fold shadow-to-kink registration == 0.0 px (peak darkening sits on s == 0).
        let (bw, bh) = (200u32, 200u32);
        let orig = vec![240.0f32; (bw as usize) * (bh as usize) * 3];
        let mut buf = orig.clone();
        let mut bfp = crate::BandFolderParams::default();
        let kink = crate::band_folder::apply_booklet_fold_crease_with_kink(
            &mut buf,
            bw,
            bh,
            17,
            1.0,
            0.9,
            true,
            Some([240.0, 240.0, 240.0]),
            &mut bfp,
        )
        .expect("booklet kink must trigger at prob=1.0");
        assert_eq!(kink.stage, 1);
        let mut best_abs_s = f64::INFINITY;
        let mut min_luma = f32::INFINITY;
        if bfp.booklet_fold_axis == "vertical" {
            let y = bh / 2;
            for x in 0..bw {
                let i = ((y * bw + x) * 3) as usize;
                let s_val = (x as f64 - kink.px) * kink.nx + (y as f64 - kink.py) * kink.ny;
                if buf[i] < min_luma {
                    min_luma = buf[i];
                    best_abs_s = s_val.abs();
                }
            }
        } else {
            let x = bw / 2;
            for y in 0..bh {
                let i = ((y * bw + x) * 3) as usize;
                let s_val = (x as f64 - kink.px) * kink.nx + (y as f64 - kink.py) * kink.ny;
                if buf[i] < min_luma {
                    min_luma = buf[i];
                    best_abs_s = s_val.abs();
                }
            }
        }
        assert!(
            best_abs_s <= 0.51,
            "booklet shadow peak drifted {best_abs_s:.3} px from kink line s == 0"
        );

        // 4. End-to-end dark-ink alignment with ALL THREE warps active simultaneously
        //    (SVF crumple + Stage 3b crease kink + Stage 3c radial lens + Stage 6d booklet kink).
        let (w, h) = (480u32, 360u32);
        let mut dot_img = RgbImage::from_pixel(w, h, Rgb([255, 255, 255]));
        let centers: Vec<(u32, u32)> = [120u32, 240, 360]
            .into_iter()
            .flat_map(|cx| [90u32, 180, 270].into_iter().map(move |cy| (cx, cy)))
            .collect();
        for &(cx, cy) in &centers {
            for dy in -2i32..=2 {
                for dx in -2i32..=2 {
                    if dx * dx + dy * dy <= 5 {
                        dot_img.put_pixel(
                            (cx as i32 + dx) as u32,
                            (cy as i32 + dy) as u32,
                            Rgb([0, 0, 0]),
                        );
                    }
                }
            }
        }

        let mut verified = false;
        for seed in 0..40u64 {
            let mut cfg = DegradeConfig::default().with_seed(seed).with_strength(0.65);
            cfg.scale_min = 0.70;
            cfg.jpeg_quality = Some(100);
            cfg.toggles = StageToggles::reduced();
            cfg.realism.band_folder = BandFolderConfig {
                enabled: true,
                booklet_fold_prob: 1.0,
                ..BandFolderConfig::disabled()
            };
            let res = degrade_image(dot_img.clone(), &cfg).expect("degrade_image must succeed");
            let p = &res.params;
            let has_stage0 = p.crease_kinks.iter().any(|k| k.stage == 0);
            let has_stage1 = p.crease_kinks.iter().any(|k| k.stage == 1);
            if !(p.crumple_geom_amp_px > 0.0
                && p.crumple_geom_grid == morph_warp::DEFAULT_SVF_GRID
                && has_stage0
                && has_stage1
                && p.lens_warp_applied)
            {
                continue;
            }
            let ctx = ReprojectContext::new(p);
            let mut errs = Vec::new();
            for &(cx, cy) in &centers {
                let (px, py) = ctx.forward(cx as f64, cy as f64);
                let ix = px.round() as i32;
                let iy = py.round() as i32;
                let rad = 6i32;
                if ix - rad < 2
                    || iy - rad < 2
                    || ix + rad >= p.width as i32 - 2
                    || iy + rad >= p.height as i32 - 2
                {
                    continue;
                }
                let mut bg_sum = 0.0f64;
                let mut bg_n = 0usize;
                for dy in -rad..=rad {
                    for dx in -rad..=rad {
                        if dx.abs() == rad || dy.abs() == rad {
                            let rgb = res.image.get_pixel((ix + dx) as u32, (iy + dy) as u32).0;
                            bg_sum += (rgb[0] as f64 + rgb[1] as f64 + rgb[2] as f64) / 3.0;
                            bg_n += 1;
                        }
                    }
                }
                let bg = bg_sum / bg_n as f64;
                if bg < 160.0 {
                    continue;
                }
                let thresh = bg * 0.50;
                let (mut wx, mut wy, mut wsum, mut dark_n) = (0.0f64, 0.0f64, 0.0f64, 0usize);
                for dy in -(rad - 1)..=(rad - 1) {
                    for dx in -(rad - 1)..=(rad - 1) {
                        let gx = ix + dx;
                        let gy = iy + dy;
                        let rgb = res.image.get_pixel(gx as u32, gy as u32).0;
                        let luma = (rgb[0] as f64 + rgb[1] as f64 + rgb[2] as f64) / 3.0;
                        if luma < thresh {
                            let wv = (thresh - luma).max(0.0);
                            wx += gx as f64 * wv;
                            wy += gy as f64 * wv;
                            wsum += wv;
                            dark_n += 1;
                        }
                    }
                }
                if (3..=60).contains(&dark_n) && wsum > 0.0 {
                    errs.push((wx / wsum - px).hypot(wy / wsum - py));
                }
            }
            if errs.len() >= 5 {
                errs.sort_by(|a, b| a.total_cmp(b));
                let med = errs[errs.len() / 2];
                let tmax = errs[errs.len() - 2];
                assert!(
                    med < 0.30 && tmax < 0.50,
                    "seed={seed} all-warps centroid err med={med:.4} trimmed_max={tmax:.4} px"
                );
                verified = true;
                break;
            }
        }
        assert!(
            verified,
            "expected at least one seed with SVF + stage0 crease + stage1 booklet + lens active"
        );
    }
}
