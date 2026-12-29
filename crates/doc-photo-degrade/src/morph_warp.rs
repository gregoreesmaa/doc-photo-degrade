//! `MorphFree-4` geometric morph warps with exact/verified inverses:
//! - Coupled 3D piecewise-linear crease kinks ([`CreaseKinkParam`])
//! - Diffeomorphic SVF ridged crumple fields ([`SvfCrumpleField`])
//! - Monotonicity-guarded radial lens barrel/pincushion warps
//!
//! All warps operate with integer pixel coordinates matching `geometry` and
//! `reproject` (`x in [0, w-1]`, `y in [0, h-1]`). Zero new dependencies.

use crate::geometry::sample_bilinear_fill;
use serde::{Deserialize, Serialize};

/// Isolated RNG tag for SVF ridged crumple geometry.
pub const TAG_CRUMPLE_GEOM: u64 = 0x4D4F_5250_4843_5201;
/// Isolated RNG tag for Stage 3b paper-fold crease kinks.
pub const TAG_CREASE_KINK: u64 = 0x4D4F_5250_484B_4902;
/// Isolated RNG tag for Stage 6d 2-up booklet fold crease kinks.
pub const TAG_BOOKLET_KINK: u64 = 0x4D4F_5250_4842_4B03;

/// Default coarse mesh resolution for SVF ridged crumple integration.
pub const DEFAULT_SVF_GRID: u16 = 48;
/// Minimum allowed Jacobian determinant everywhere across the SVF bilinear grid.
pub const SVF_MIN_DET_J: f64 = 0.30;
/// Minimum allowed radial derivative `dr_src / dr_dst` for lens distortion.
pub const LENS_MIN_DERIV: f64 = 0.25;
/// Maximum scaling-and-squaring steps for `exp(v)`.
const SVF_SQUARING_STEPS: usize = 6;
/// Maximum damped Newton iterations for inverting `Phi_fwd`.
const SVF_NEWTON_MAX_ITERS: usize = 10;

/// Coupled 3D piecewise-linear dihedral crease kink parameters.
///
/// The crease line passes through `(px, py)` with unit normal `(nx, ny)` and
/// unit tangent `t = (-ny, nx)`. On each side `s = n · (x_dst - p)`:
/// - `c_pos, c_neg in [0.65, 1.25]` (`det J = c_± > 0` everywhere)
/// - `gamma_pos, gamma_neg in [-0.32, +0.32]` (tangent shear along crease)
/// - Fixed pointwise on `s == 0` (`0.0 px` displacement along the crease line).
///
/// Closed-form bijection:
/// - `backward`: `x_src = x_dst + (c_s - 1) * s * n + g_s * s * t`
/// - `forward`:  `s_src = n · (x_src - p)`, `s = s_src / c_s`,
///               `x_dst = x_src - (c_s - 1) * s * n - g_s * s * t`
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CreaseKinkParam {
    pub px: f64,
    pub py: f64,
    pub nx: f64,
    pub ny: f64,
    pub c_pos: f64,
    pub c_neg: f64,
    pub gamma_pos: f64,
    pub gamma_neg: f64,
    /// Coordinate stage: `0` = Stage 3b (`lighting_dims()`), `1` = Stage 6d (`output_dims()`).
    #[serde(default)]
    pub stage: u8,
}

impl Default for CreaseKinkParam {
    fn default() -> Self {
        Self {
            px: 0.0,
            py: 0.0,
            nx: 1.0,
            ny: 0.0,
            c_pos: 1.0,
            c_neg: 1.0,
            gamma_pos: 0.0,
            gamma_neg: 0.0,
            stage: 0,
        }
    }
}

impl CreaseKinkParam {
    /// Construct a normalized, range-clamped crease kink parameter.
    #[allow(clippy::too_many_arguments)]
    pub fn normalized(
        px: f64,
        py: f64,
        nx: f64,
        ny: f64,
        c_pos: f64,
        c_neg: f64,
        gamma_pos: f64,
        gamma_neg: f64,
        stage: u8,
    ) -> Self {
        let len = nx.hypot(ny);
        let (unx, uny) = if len > 1e-12 {
            (nx / len, ny / len)
        } else {
            (1.0, 0.0)
        };
        Self {
            px,
            py,
            nx: unx,
            ny: uny,
            c_pos: c_pos.clamp(0.65, 1.25),
            c_neg: c_neg.clamp(0.65, 1.25),
            gamma_pos: gamma_pos.clamp(-0.32, 0.32),
            gamma_neg: gamma_neg.clamp(-0.32, 0.32),
            stage,
        }
    }

    /// Jacobian determinant on the positive (`s >= 0`) or negative (`s < 0`) facet.
    #[inline]
    pub fn det_j(&self, side_pos: bool) -> f64 {
        if side_pos {
            self.c_pos
        } else {
            self.c_neg
        }
    }

    /// Exact backward map `dst -> src`.
    #[inline]
    pub fn backward(&self, xd: f64, yd: f64) -> (f64, f64) {
        let s = self.nx * (xd - self.px) + self.ny * (yd - self.py);
        let (c_s, g_s) = if s >= 0.0 {
            (self.c_pos, self.gamma_pos)
        } else {
            (self.c_neg, self.gamma_neg)
        };
        let tx = -self.ny;
        let ty = self.nx;
        let dn = (c_s - 1.0) * s;
        let dt = g_s * s;
        (xd + dn * self.nx + dt * tx, yd + dn * self.ny + dt * ty)
    }

    /// Exact closed-form `O(1)` forward map `src -> dst`.
    #[inline]
    pub fn forward(&self, xs: f64, ys: f64) -> (f64, f64) {
        let rx = xs - self.px;
        let ry = ys - self.py;
        let s_src = self.nx * rx + self.ny * ry;
        let (raw_c, g_s) = if s_src >= 0.0 {
            (self.c_pos, self.gamma_pos)
        } else {
            (self.c_neg, self.gamma_neg)
        };
        let c_s = raw_c.max(1e-12);
        let s = s_src / c_s;
        let tx = -self.ny;
        let ty = self.nx;
        let t_src = tx * rx + ty * ry;
        let t_dst = t_src - g_s * s;
        (self.px + s * self.nx + t_dst * tx, self.py + s * self.ny + t_dst * ty)
    }

    /// Warp an interleaved RGB `f32` buffer in-place using `backward`.
    /// When `fill_rgb` is `None`, out-of-bounds source samples clamp to the image border.
    pub fn apply_backward(&self, buf: &mut [f32], w: u32, h: u32, fill_rgb: Option<[f32; 3]>) {
        if w < 2 || h < 2 || buf.len() < (w as usize) * (h as usize) * 3 {
            return;
        }
        let src = buf.to_vec();
        for y in 0..h {
            let yd = y as f64;
            let row = (y as usize) * (w as usize) * 3;
            for x in 0..w {
                let (xs, ys) = self.backward(x as f64, yd);
                let p = sample_bilinear_opt(&src, w, h, xs as f32, ys as f32, fill_rgb);
                let i = row + (x as usize) * 3;
                buf[i] = p[0];
                buf[i + 1] = p[1];
                buf[i + 2] = p[2];
            }
        }
    }

    /// Warp an interleaved `u16` artifact mask in-place using nearest-neighbor `backward`.
    pub fn apply_backward_u16(&self, mask: &mut [u16], w: u32, h: u32) {
        if w < 2 || h < 2 || mask.len() < (w as usize) * (h as usize) {
            return;
        }
        let src = mask.to_vec();
        let wi = w as i64;
        let hi = h as i64;
        for y in 0..h {
            let yd = y as f64;
            let row = (y as usize) * (w as usize);
            for x in 0..w {
                let (xs, ys) = self.backward(x as f64, yd);
                let ix = xs.round() as i64;
                let iy = ys.round() as i64;
                mask[row + x as usize] = if ix >= 0 && iy >= 0 && ix < wi && iy < hi {
                    src[(iy as usize) * (w as usize) + (ix as usize)]
                } else {
                    0
                };
            }
        }
    }
}

/// Bilinear RGB sample with optional solid out-of-bounds fill (`None` = edge clamp).
#[inline]
pub(crate) fn sample_bilinear_opt(
    src: &[f32],
    w: u32,
    h: u32,
    x: f32,
    y: f32,
    fill_rgb: Option<[f32; 3]>,
) -> [f32; 3] {
    if let Some(bg) = fill_rgb {
        sample_bilinear_fill(src, w, h, x, y, bg)
    } else {
        let cx = x.clamp(0.0, (w.saturating_sub(1)) as f32);
        let cy = y.clamp(0.0, (h.saturating_sub(1)) as f32);
        sample_bilinear_edge_clamped(src, w, h, cx, cy)
    }
}

#[inline]
fn sample_bilinear_edge_clamped(src: &[f32], w: u32, h: u32, x: f32, y: f32) -> [f32; 3] {
    let x0 = (x.floor() as i64).clamp(0, w.saturating_sub(1) as i64) as usize;
    let y0 = (y.floor() as i64).clamp(0, h.saturating_sub(1) as i64) as usize;
    let x1 = (x0 + 1).min(w.saturating_sub(1) as usize);
    let y1 = (y0 + 1).min(h.saturating_sub(1) as usize);
    let fx = (x - x0 as f32).clamp(0.0, 1.0);
    let fy = (y - y0 as f32).clamp(0.0, 1.0);
    let ws = w as usize;
    let i00 = (y0 * ws + x0) * 3;
    let i10 = (y0 * ws + x1) * 3;
    let i01 = (y1 * ws + x0) * 3;
    let i11 = (y1 * ws + x1) * 3;
    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;
    [
        src[i00] * w00 + src[i10] * w10 + src[i01] * w01 + src[i11] * w11,
        src[i00 + 1] * w00 + src[i10 + 1] * w10 + src[i01 + 1] * w01 + src[i11 + 1] * w11,
        src[i00 + 2] * w00 + src[i10 + 2] * w10 + src[i01 + 2] * w01 + src[i11 + 2] * w11,
    ]
}

// ===========================================================================
// Diffeomorphic SVF Ridged Crumple (`exp(v)` on coarse 48x48 mesh)
// ===========================================================================

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn lattice_noise01(ix: i32, iy: i32, seed: u64) -> f64 {
    let k = (ix as u64).wrapping_mul(0x517C_C1B7_2722_0A95)
        ^ (iy as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17)
        ^ seed;
    ((splitmix64(k) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

#[inline]
fn fade_quintic(t: f64) -> f64 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn value_noise2d(x: f64, y: f64, seed: u64) -> f64 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = fade_quintic(x - ix as f64);
    let fy = fade_quintic(y - iy as f64);
    let n00 = lattice_noise01(ix, iy, seed);
    let n10 = lattice_noise01(ix + 1, iy, seed);
    let n01 = lattice_noise01(ix, iy + 1, seed);
    let n11 = lattice_noise01(ix + 1, iy + 1, seed);
    let nx0 = n00 + (n10 - n00) * fx;
    let nx1 = n01 + (n11 - n01) * fx;
    nx0 + (nx1 - nx0) * fy
}

/// 3-octave ridged + smooth noise heightfield in `[0, 1]^2`.
fn ridged_crumple_height(u: f64, v: f64, seed: u64) -> f64 {
    let ox = (splitmix64(seed ^ 0x1111) as f64 / u64::MAX as f64) * 17.0;
    let oy = (splitmix64(seed ^ 0x2222) as f64 / u64::MAX as f64) * 17.0;
    let freqs = [2.5f64, 5.0, 10.0];
    let weights = [0.55f64, 0.30, 0.15];
    let mut sum = 0.0;
    for k in 0..3 {
        let f = freqs[k];
        let oct_seed = splitmix64(seed ^ ((k as u64 + 1) * 0xA5A5_5A5A));
        let n_smooth = value_noise2d(u * f + ox, v * f + oy, oct_seed);
        let n_ridge_base = value_noise2d(u * f + ox + 31.7, v * f + oy + 19.3, oct_seed ^ 0x5555);
        let ridge = 1.0 - (2.0 * n_ridge_base - 1.0).abs();
        let ridged = ridge * ridge;
        sum += weights[k] * (0.5 * n_smooth + 0.5 * ridged);
    }
    sum
}

/// Smooth zero-value border taper envelope (`0` at edges, `1` for `d_edge >= 0.10`).
#[inline]
fn border_taper(u: f64, v: f64) -> f64 {
    let d = u.min(1.0 - u).min(v).min(1.0 - v);
    let t = (d / 0.10).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn sample_grid_disp_and_jac(
    disp: &[[f64; 2]],
    grid: usize,
    u: f64,
    v: f64,
) -> ([f64; 2], [[f64; 2]; 2]) {
    let gm1 = (grid - 1) as f64;
    let gx = (u.clamp(0.0, 1.0)) * gm1;
    let gy = (v.clamp(0.0, 1.0)) * gm1;
    let ix = (gx.floor() as usize).min(grid - 2);
    let iy = (gy.floor() as usize).min(grid - 2);
    let s = (gx - ix as f64).clamp(0.0, 1.0);
    let t = (gy - iy as f64).clamp(0.0, 1.0);
    let d00 = disp[iy * grid + ix];
    let d10 = disp[iy * grid + ix + 1];
    let d01 = disp[(iy + 1) * grid + ix];
    let d11 = disp[(iy + 1) * grid + ix + 1];
    let omt = 1.0 - t;
    let oms = 1.0 - s;
    let val = [
        d00[0] * oms * omt + d10[0] * s * omt + d01[0] * oms * t + d11[0] * s * t,
        d00[1] * oms * omt + d10[1] * s * omt + d01[1] * oms * t + d11[1] * s * t,
    ];
    let ddu = [
        ((d10[0] - d00[0]) * omt + (d11[0] - d01[0]) * t) * gm1,
        ((d10[1] - d00[1]) * omt + (d11[1] - d01[1]) * t) * gm1,
    ];
    let ddv = [
        ((d01[0] - d00[0]) * oms + (d11[0] - d10[0]) * s) * gm1,
        ((d01[1] - d00[1]) * oms + (d11[1] - d10[1]) * s) * gm1,
    ];
    (
        val,
        [[1.0 + ddu[0], ddv[0]], [ddu[1], 1.0 + ddv[1]]],
    )
}

#[inline]
fn sample_grid_vec2(disp: &[[f64; 2]], grid: usize, u: f64, v: f64) -> [f64; 2] {
    let gm1 = (grid - 1) as f64;
    let gx = u.clamp(0.0, 1.0) * gm1;
    let gy = v.clamp(0.0, 1.0) * gm1;
    let ix = (gx.floor() as usize).min(grid - 2);
    let iy = (gy.floor() as usize).min(grid - 2);
    let s = (gx - ix as f64).clamp(0.0, 1.0);
    let t = (gy - iy as f64).clamp(0.0, 1.0);
    let d00 = disp[iy * grid + ix];
    let d10 = disp[iy * grid + ix + 1];
    let d01 = disp[(iy + 1) * grid + ix];
    let d11 = disp[(iy + 1) * grid + ix + 1];
    let oms = 1.0 - s;
    let omt = 1.0 - t;
    [
        d00[0] * oms * omt + d10[0] * s * omt + d01[0] * oms * t + d11[0] * s * t,
        d00[1] * oms * omt + d10[1] * s * omt + d01[1] * oms * t + d11[1] * s * t,
    ]
}

/// Integrate stationary velocity field `v_norm` via `steps` scaling-and-squaring
/// compositions on a `grid x grid` normalized `[0, 1]^2` mesh.
fn scaling_and_squaring(v_norm: &[[f64; 2]], grid: usize, steps: usize) -> Vec<[f64; 2]> {
    let inv_pow2 = 1.0 / ((1u64 << steps) as f64);
    let n = grid * grid;
    let mut disp: Vec<[f64; 2]> = v_norm
        .iter()
        .map(|&[vx, vy]| [vx * inv_pow2, vy * inv_pow2])
        .collect();
    let mut next = vec![[0.0f64; 2]; n];
    let gm1 = (grid - 1) as f64;
    for _ in 0..steps {
        for iy in 0..grid {
            let v = iy as f64 / gm1;
            let row = iy * grid;
            let on_y_border = iy == 0 || iy == grid - 1;
            for ix in 0..grid {
                if on_y_border || ix == 0 || ix == grid - 1 {
                    next[row + ix] = [0.0, 0.0];
                    continue;
                }
                let u = ix as f64 / gm1;
                let d0 = disp[row + ix];
                let u1 = (u + d0[0]).clamp(0.0, 1.0);
                let v1 = (v + d0[1]).clamp(0.0, 1.0);
                let d1 = sample_grid_vec2(&disp, grid, u1, v1);
                next[row + ix] = [d0[0] + d1[0], d0[1] + d1[1]];
            }
        }
        std::mem::swap(&mut disp, &mut next);
    }
    disp
}

/// Exact minimum Jacobian determinant over the entire continuous `[0, 1]^2` domain
/// for a bilinearly interpolated displacement field `Phi(u, v) = (u, v) + disp(u, v)`.
///
/// For any bilinear map on a cell, `det J(s, t)` is bilinear in `(s, t)`, so its
/// exact global minimum is attained at one of the 4 cell corners.
pub(crate) fn min_jacobian_det_bilinear(disp: &[[f64; 2]], grid: usize) -> f64 {
    let gm1 = (grid - 1) as f64;
    let mut min_det = f64::INFINITY;
    for iy in 0..(grid - 1) {
        for ix in 0..(grid - 1) {
            let d00 = disp[iy * grid + ix];
            let d10 = disp[iy * grid + ix + 1];
            let d01 = disp[(iy + 1) * grid + ix];
            let d11 = disp[(iy + 1) * grid + ix + 1];
            let du_bot = [(d10[0] - d00[0]) * gm1, (d10[1] - d00[1]) * gm1];
            let du_top = [(d11[0] - d01[0]) * gm1, (d11[1] - d01[1]) * gm1];
            let dv_lft = [(d01[0] - d00[0]) * gm1, (d01[1] - d00[1]) * gm1];
            let dv_rgt = [(d11[0] - d10[0]) * gm1, (d11[1] - d10[1]) * gm1];
            for (du, dv) in [
                (du_bot, dv_lft),
                (du_bot, dv_rgt),
                (du_top, dv_lft),
                (du_top, dv_rgt),
            ] {
                let det = (1.0 + du[0]) * (1.0 + dv[1]) - dv[0] * du[1];
                if det < min_det {
                    min_det = det;
                }
            }
        }
    }
    min_det
}

/// Precomputed diffeomorphic SVF ridged crumple field in `lighting_dims()` space.
#[derive(Clone, Debug)]
pub struct SvfCrumpleField {
    pub seed: u64,
    pub amp_px: f64,
    pub grid: usize,
    pub w: u32,
    pub h: u32,
    pub min_det_j: f64,
    disp_fwd: Vec<[f64; 2]>,
    disp_bwd: Vec<[f64; 2]>,
    grad_h: Vec<[f32; 2]>,
}

impl SvfCrumpleField {
    /// Build a deterministic `grid x grid` SVF ridged crumple field with
    /// `min(det J(exp(±v))) >= SVF_MIN_DET_J` guaranteed everywhere.
    pub fn build(seed: u64, target_amp_px: f64, grid: usize, w: u32, h: u32) -> Option<Self> {
        if target_amp_px <= 1e-6 || !target_amp_px.is_finite() || grid < 4 || w < 4 || h < 4 {
            return None;
        }
        let gm1 = (grid - 1) as f64;
        let n = grid * grid;
        let mut h_field = vec![0.0f64; n];
        for iy in 0..grid {
            let v = iy as f64 / gm1;
            let row = iy * grid;
            for ix in 0..grid {
                let u = ix as f64 / gm1;
                h_field[row + ix] = ridged_crumple_height(u, v, seed) * border_taper(u, v);
            }
        }

        let mut v_raw = vec![[0.0f64; 2]; n];
        let mut max_mag = 0.0f64;
        let inv_2step = 0.5 * gm1;
        for iy in 1..(grid - 1) {
            let row = iy * grid;
            for ix in 1..(grid - 1) {
                let gx = (h_field[row + ix + 1] - h_field[row + ix - 1]) * inv_2step;
                let gy = (h_field[(iy + 1) * grid + ix] - h_field[(iy - 1) * grid + ix]) * inv_2step;
                v_raw[row + ix] = [gx, gy];
                let mag = gx.hypot(gy);
                if mag > max_mag {
                    max_mag = mag;
                }
            }
        }
        if max_mag <= 1e-12 {
            return None;
        }
        for v in &mut v_raw {
            v[0] /= max_mag;
            v[1] /= max_mag;
        }

        let wf = (w - 1).max(1) as f64;
        let hf = (h - 1).max(1) as f64;
        let mut scale = target_amp_px;
        let mut disp_fwd = Vec::new();
        let mut disp_bwd = Vec::new();
        let mut min_det = 0.0f64;
        let mut accepted = false;
        let mut v_pos = vec![[0.0f64; 2]; n];
        let mut v_neg = vec![[0.0f64; 2]; n];

        for _ in 0..32 {
            let sx = scale / wf;
            let sy = scale / hf;
            for i in 0..n {
                v_pos[i] = [v_raw[i][0] * sx, v_raw[i][1] * sy];
                v_neg[i] = [-v_pos[i][0], -v_pos[i][1]];
            }
            let fwd = scaling_and_squaring(&v_pos, grid, SVF_SQUARING_STEPS);
            let det_fwd = min_jacobian_det_bilinear(&fwd, grid);
            if det_fwd >= SVF_MIN_DET_J {
                let bwd = scaling_and_squaring(&v_neg, grid, SVF_SQUARING_STEPS);
                let det_bwd = min_jacobian_det_bilinear(&bwd, grid);
                if det_bwd >= SVF_MIN_DET_J {
                    disp_fwd = fwd;
                    disp_bwd = bwd;
                    min_det = det_fwd.min(det_bwd);
                    accepted = true;
                    break;
                }
            }
            scale *= 0.75;
            if scale <= 1e-4 {
                return None;
            }
        }
        if !accepted {
            return None;
        }

        let grad_h: Vec<[f32; 2]> = v_raw.iter().map(|&[gx, gy]| [gx as f32, gy as f32]).collect();
        Some(Self {
            seed,
            amp_px: scale,
            grid,
            w,
            h,
            min_det_j: min_det,
            disp_fwd,
            disp_bwd,
            grad_h,
        })
    }

    /// Sample normalized heightfield gradient `(dh/du, dh/dv)` in `[-1, 1]` for coupled relief shading.
    #[inline]
    pub fn sample_grad_h(&self, u: f64, v: f64) -> (f32, f32) {
        let gm1 = (self.grid - 1) as f64;
        let gx = u.clamp(0.0, 1.0) * gm1;
        let gy = v.clamp(0.0, 1.0) * gm1;
        let ix = (gx.floor() as usize).min(self.grid - 2);
        let iy = (gy.floor() as usize).min(self.grid - 2);
        let s = (gx - ix as f64).clamp(0.0, 1.0) as f32;
        let t = (gy - iy as f64).clamp(0.0, 1.0) as f32;
        let g00 = self.grad_h[iy * self.grid + ix];
        let g10 = self.grad_h[iy * self.grid + ix + 1];
        let g01 = self.grad_h[(iy + 1) * self.grid + ix];
        let g11 = self.grad_h[(iy + 1) * self.grid + ix + 1];
        let oms = 1.0 - s;
        let omt = 1.0 - t;
        (
            g00[0] * oms * omt + g10[0] * s * omt + g01[0] * oms * t + g11[0] * s * t,
            g00[1] * oms * omt + g10[1] * s * omt + g01[1] * oms * t + g11[1] * s * t,
        )
    }

    /// Forward normalized map `Phi_fwd(u, v) = (u, v) + disp_fwd(u, v)`.
    #[inline]
    pub fn forward_uv(&self, u: f64, v: f64) -> (f64, f64) {
        if u <= 0.0 || u >= 1.0 || v <= 0.0 || v >= 1.0 {
            return (u, v);
        }
        let d = sample_grid_vec2(&self.disp_fwd, self.grid, u, v);
        (u + d[0], v + d[1])
    }

    /// Forward pixel map `src -> dst` in `lighting_dims()`.
    #[inline]
    pub fn forward_px(&self, x: f64, y: f64) -> (f64, f64) {
        let wf = (self.w - 1).max(1) as f64;
        let hf = (self.h - 1).max(1) as f64;
        if x <= 0.0 || x >= wf || y <= 0.0 || y >= hf {
            return (x, y);
        }
        let (fu, fv) = self.forward_uv(x / wf, y / hf);
        (fu * wf, fv * hf)
    }

    /// Invert `Phi_fwd` at `(u_dst, v_dst)` via `< 10` damped Newton iterations
    /// initialized from `exp(-v)` (or optional caller guess) to `< 1e-6 px`.
    /// Returns `(u_src, v_src, iters_used, residual_px)`.
    pub fn backward_uv_with_guess(
        &self,
        u_dst: f64,
        v_dst: f64,
        init_guess: Option<(f64, f64)>,
    ) -> (f64, f64, usize, f64) {
        if u_dst <= 0.0 || u_dst >= 1.0 || v_dst <= 0.0 || v_dst >= 1.0 {
            return (u_dst, v_dst, 0, 0.0);
        }
        let wf = (self.w - 1).max(1) as f64;
        let hf = (self.h - 1).max(1) as f64;
        let (mut qu, mut qv) = match init_guess {
            Some((gu, gv)) => (gu.clamp(0.0, 1.0), gv.clamp(0.0, 1.0)),
            None => {
                let d0 = sample_grid_vec2(&self.disp_bwd, self.grid, u_dst, v_dst);
                ((u_dst + d0[0]).clamp(0.0, 1.0), (v_dst + d0[1]).clamp(0.0, 1.0))
            }
        };

        let mut iters = 0usize;
        let (mut df, mut jac) = sample_grid_disp_and_jac(&self.disp_fwd, self.grid, qu, qv);
        let mut ru = (qu + df[0]) - u_dst;
        let mut rv = (qv + df[1]) - v_dst;
        let mut err_px = (ru * wf).hypot(rv * hf);

        for iter in 0..SVF_NEWTON_MAX_ITERS {
            if err_px < 1e-7 {
                break;
            }
            iters = iter + 1;
            let det = jac[0][0] * jac[1][1] - jac[0][1] * jac[1][0];
            if det.abs() < 1e-12 {
                break;
            }
            let inv_det = 1.0 / det;
            let su = (jac[1][1] * ru - jac[0][1] * rv) * inv_det;
            let sv = (-jac[1][0] * ru + jac[0][0] * rv) * inv_det;

            let mut alpha = 1.0;
            let mut improved = false;
            for _ in 0..6 {
                let nu = (qu - alpha * su).clamp(0.0, 1.0);
                let nv = (qv - alpha * sv).clamp(0.0, 1.0);
                let d_try = sample_grid_vec2(&self.disp_fwd, self.grid, nu, nv);
                let tru = (nu + d_try[0]) - u_dst;
                let trv = (nv + d_try[1]) - v_dst;
                let terr = (tru * wf).hypot(trv * hf);
                if terr < err_px || terr < 1e-7 {
                    qu = nu;
                    qv = nv;
                    let (ndf, njac) = sample_grid_disp_and_jac(&self.disp_fwd, self.grid, qu, qv);
                    df = ndf;
                    jac = njac;
                    ru = (qu + df[0]) - u_dst;
                    rv = (qv + df[1]) - v_dst;
                    err_px = (ru * wf).hypot(rv * hf);
                    improved = true;
                    break;
                }
                alpha *= 0.5;
            }
            if !improved {
                break;
            }
        }
        (qu, qv, iters, err_px)
    }

    /// Invert `Phi_fwd` at `(u_dst, v_dst)` initialized from `exp(-v)`.
    #[inline]
    pub fn backward_uv(&self, u_dst: f64, v_dst: f64) -> (f64, f64) {
        let (qu, qv, _, _) = self.backward_uv_with_guess(u_dst, v_dst, None);
        (qu, qv)
    }

    /// Backward pixel map `dst -> src` in `lighting_dims()`.
    #[inline]
    pub fn backward_px(&self, x: f64, y: f64) -> (f64, f64) {
        let wf = (self.w - 1).max(1) as f64;
        let hf = (self.h - 1).max(1) as f64;
        if x <= 0.0 || x >= wf || y <= 0.0 || y >= hf {
            return (x, y);
        }
        let (qu, qv) = self.backward_uv(x / wf, y / hf);
        (qu * wf, qv * hf)
    }

    /// Warp an interleaved RGB `f32` buffer in-place using exact Newton inversion of `Phi_fwd`.
    /// Pre-solves the coarse `grid x grid` inverse table so per-pixel Newton starts within
    /// `~0.02 px` and typically converges in 1-2 iterations.
    pub fn apply_backward(&self, buf: &mut [f32], w: u32, h: u32) {
        if w != self.w || h != self.h || w < 4 || h < 4 || buf.len() < (w as usize) * (h as usize) * 3
        {
            return;
        }
        let gm1 = (self.grid - 1) as f64;
        let mut init_disp = vec![[0.0f64; 2]; self.grid * self.grid];
        for iy in 1..(self.grid - 1) {
            let v = iy as f64 / gm1;
            let row = iy * self.grid;
            for ix in 1..(self.grid - 1) {
                let u = ix as f64 / gm1;
                let (qu, qv) = self.backward_uv(u, v);
                init_disp[row + ix] = [qu - u, qv - v];
            }
        }

        let src = buf.to_vec();
        let wf = (w - 1).max(1) as f64;
        let hf = (h - 1).max(1) as f64;
        let inv_wf = 1.0 / wf;
        let inv_hf = 1.0 / hf;
        for y in 0..h {
            let v = y as f64 * inv_hf;
            let row = (y as usize) * (w as usize) * 3;
            for x in 0..w {
                let u = x as f64 * inv_wf;
                let d0 = sample_grid_vec2(&init_disp, self.grid, u, v);
                let (qu, qv, _, _) =
                    self.backward_uv_with_guess(u, v, Some((u + d0[0], v + d0[1])));
                let p = sample_bilinear_edge_clamped(&src, w, h, (qu * wf) as f32, (qv * hf) as f32);
                let i = row + (x as usize) * 3;
                buf[i] = p[0];
                buf[i + 1] = p[1];
                buf[i + 2] = p[2];
            }
        }
    }
}

// ===========================================================================
// Radial Lens Distortion (Monotonicity-Guarded + Exact 1D Newton Inverse)
// ===========================================================================

/// Enforce `dr_src / dr_dst = 1 + 3*k1*r^2 + 5*k2*r^4 >= LENS_MIN_DERIV` for all
/// `r in [0, r_max]`. Returns `(k1_clamped, k2_clamped, scale)`.
pub fn clamp_lens_monotonic(k1: f64, k2: f64, r_max: f64) -> (f64, f64, f64) {
    if r_max <= 0.0 || (k1.abs() < 1e-15 && k2.abs() < 1e-15) {
        return (k1, k2, 1.0);
    }
    let rmax2 = r_max * r_max;
    let deriv = |r2: f64| 1.0 + 3.0 * k1 * r2 + 5.0 * k2 * r2 * r2;
    let mut min_d = deriv(0.0).min(deriv(rmax2));
    // Exact interior extremum of g(r^2) = 1 + 3*k1*r^2 + 5*k2*r^4.
    if k2.abs() > 1e-15 {
        let r2_crit = (-3.0 * k1) / (10.0 * k2);
        if r2_crit > 0.0 && r2_crit < rmax2 {
            min_d = min_d.min(deriv(r2_crit));
        }
    }
    if min_d >= LENS_MIN_DERIV {
        return (k1, k2, 1.0);
    }
    let scale = ((1.0 - LENS_MIN_DERIV) / (1.0 - min_d) * 0.999_999).clamp(0.0, 1.0);
    (k1 * scale, k2 * scale, scale)
}

/// Exact backward radial lens distortion map `dst -> src`:
/// `r_src = r_dst * (1 + k1 * r_dst^2 + k2 * r_dst^4)`.
#[inline]
pub fn lens_backward(xd: f64, yd: f64, w: u32, h: u32, k1: f64, k2: f64) -> (f64, f64) {
    if w == 0 || h == 0 || (k1.abs() < 1e-15 && k2.abs() < 1e-15) {
        return (xd, yd);
    }
    let cx = w as f64 * 0.5;
    let cy = h as f64 * 0.5;
    let norm0 = ((w.min(h) as f32) * 0.5).max(1.0) as f64;
    let dx = xd - cx;
    let dy = yd - cy;
    let r2 = (dx * dx + dy * dy) / (norm0 * norm0);
    let f = 1.0 + k1 * r2 + k2 * r2 * r2;
    (cx + dx * f, cy + dy * f)
}

/// Exact forward radial lens distortion map `src -> dst` solved via safeguarded
/// 1D Newton-Raphson (`< 1e-12 px` round-trip).
#[inline]
pub fn lens_forward_exact(xs: f64, ys: f64, w: u32, h: u32, k1: f64, k2: f64) -> (f64, f64) {
    if w == 0 || h == 0 || (k1.abs() < 1e-15 && k2.abs() < 1e-15) {
        return (xs, ys);
    }
    let cx = w as f64 * 0.5;
    let cy = h as f64 * 0.5;
    let norm0 = ((w.min(h) as f32) * 0.5).max(1.0) as f64;
    let dx = xs - cx;
    let dy = ys - cy;
    let r_src = dx.hypot(dy) / norm0;
    if r_src <= 1e-15 {
        return (xs, ys);
    }

    let r_max = (cx.hypot(cy) / norm0).max(r_src);
    let eval = |r: f64| -> (f64, f64) {
        let r2 = r * r;
        let f = 1.0 + k1 * r2 + k2 * r2 * r2;
        let dg = 1.0 + 3.0 * k1 * r2 + 5.0 * k2 * r2 * r2;
        (r * f - r_src, dg)
    };

    // Exact smallest positive turning point r_peak where dg(r) = 1 + 3*k1*r^2 + 5*k2*r^4 = 0,
    // preventing bracket search from jumping past the polynomial peak on barrel distortion.
    let r_peak: Option<f64> = if k2.abs() > 1e-15 {
        let a = 5.0 * k2;
        let b = 3.0 * k1;
        let disc = b * b - 4.0 * a;
        if disc >= 0.0 {
            let sd = disc.sqrt();
            let u1 = (-b - sd) / (2.0 * a);
            let u2 = (-b + sd) / (2.0 * a);
            let mut best = f64::INFINITY;
            if u1 > 0.0 {
                best = best.min(u1);
            }
            if u2 > 0.0 {
                best = best.min(u2);
            }
            if best.is_finite() {
                Some(best.sqrt())
            } else {
                None
            }
        } else {
            None
        }
    } else if k1 < -1e-15 {
        Some((-1.0 / (3.0 * k1)).sqrt())
    } else {
        None
    };

    let mut lo = 0.0f64;
    let mut hi = r_src.max(1e-6);
    if let Some(rp) = r_peak {
        hi = hi.min(rp);
    }
    if eval(hi).0 < 0.0 {
        if let Some(rp) = r_peak {
            hi = rp;
            if eval(hi).0 < 0.0 {
                let scale = rp / r_src;
                return (cx + dx * scale, cy + dy * scale);
            }
        } else {
            while eval(hi).0 < 0.0 && hi < r_max * 8.0 {
                hi *= 2.0;
            }
        }
    }
    let mut r = r_src.clamp(lo, hi);
    for _ in 0..24 {
        let (g, dg) = eval(r);
        if (g * norm0).abs() < 1e-13 {
            break;
        }
        if g < 0.0 {
            lo = r;
        } else {
            hi = r;
        }
        let next = if dg.abs() > 1e-9 {
            r - g / dg
        } else {
            0.5 * (lo + hi)
        };
        r = if next > lo && next < hi {
            next
        } else {
            0.5 * (lo + hi)
        };
    }
    let scale = r / r_src;
    (cx + dx * scale, cy + dy * scale)
}

/// Apply radial lens distortion in-place onto an interleaved RGB `f32` buffer.
pub fn apply_lens_backward(
    buf: &mut [f32],
    w: u32,
    h: u32,
    k1: f64,
    k2: f64,
    fill_rgb: Option<[f32; 3]>,
) {
    if w < 2
        || h < 2
        || (k1.abs() < 1e-15 && k2.abs() < 1e-15)
        || buf.len() < (w as usize) * (h as usize) * 3
    {
        return;
    }
    let src = buf.to_vec();
    for y in 0..h {
        let yd = y as f64;
        let row = (y as usize) * (w as usize) * 3;
        for x in 0..w {
            let (xs, ys) = lens_backward(x as f64, yd, w, h, k1, k2);
            let p = sample_bilinear_opt(&src, w, h, xs as f32, ys as f32, fill_rgb);
            let i = row + (x as usize) * 3;
            buf[i] = p[0];
            buf[i + 1] = p[1];
            buf[i + 2] = p[2];
        }
    }
}

/// Apply radial lens distortion in-place onto a `u16` artifact mask (nearest-neighbor).
pub fn apply_lens_backward_u16(mask: &mut [u16], w: u32, h: u32, k1: f64, k2: f64) {
    if w < 2
        || h < 2
        || (k1.abs() < 1e-15 && k2.abs() < 1e-15)
        || mask.len() < (w as usize) * (h as usize)
    {
        return;
    }
    let src = mask.to_vec();
    let wi = w as i64;
    let hi = h as i64;
    for y in 0..h {
        let yd = y as f64;
        let row = (y as usize) * (w as usize);
        for x in 0..w {
            let (xs, ys) = lens_backward(x as f64, yd, w, h, k1, k2);
            let ix = xs.round() as i64;
            let iy = ys.round() as i64;
            mask[row + x as usize] = if ix >= 0 && iy >= 0 && ix < wi && iy < hi {
                src[(iy as usize) * (w as usize) + (ix as usize)]
            } else {
                0
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crease_kink_exact_round_trip_and_fixed_line() {
        let kinks = [
            CreaseKinkParam::normalized(120.0, 90.0, 0.8, 0.6, 0.72, 1.21, -0.27, 0.31, 0),
            CreaseKinkParam::normalized(200.0, 140.0, -0.3, 0.95, 1.15, 0.88, 0.19, -0.22, 1),
        ];
        let mut max_err = 0.0f64;
        for gy in 0..=16 {
            for gx in 0..=16 {
                let x = gx as f64 * 25.0;
                let y = gy as f64 * 20.0;
                // Apply forward in order 0..K, backward in reverse K-1..=0.
                let (mut fx, mut fy) = (x, y);
                for k in &kinks {
                    (fx, fy) = k.forward(fx, fy);
                }
                let (mut rx, mut ry) = (fx, fy);
                for k in kinks.iter().rev() {
                    (rx, ry) = k.backward(rx, ry);
                }
                max_err = max_err.max((rx - x).hypot(ry - y));
            }
        }
        assert!(
            max_err < 2e-13,
            "crease kink composition round-trip error {max_err:.3e} >= 2e-13 px"
        );

        // Crease line s == 0 must be fixed pointwise (0.0 px displacement).
        let k = &kinks[0];
        let tx = -k.ny;
        let ty = k.nx;
        for t in [-150.0, -25.0, 0.0, 42.5, 180.0] {
            let lx = k.px + t * tx;
            let ly = k.py + t * ty;
            let (fx, fy) = k.forward(lx, ly);
            let (bx, by) = k.backward(lx, ly);
            assert!((fx - lx).hypot(fy - ly) < 1e-13);
            assert!((bx - lx).hypot(by - ly) < 1e-13);
            assert!(k.det_j(true) >= 0.65 && k.det_j(false) >= 0.65);
        }
    }

    #[test]
    fn svf_crumple_det_j_and_newton_inverse() {
        let mut max_err = 0.0f64;
        let mut max_iters = 0usize;
        let mut global_min_det = f64::INFINITY;
        for seed in [1u64, 7, 42, 999] {
            let svf = SvfCrumpleField::build(seed ^ TAG_CRUMPLE_GEOM, 18.0, 48, 480, 360)
                .expect("SVF field must build");
            assert!(
                svf.min_det_j >= SVF_MIN_DET_J,
                "seed={seed}: min det J {} < {SVF_MIN_DET_J}",
                svf.min_det_j
            );
            global_min_det = global_min_det.min(svf.min_det_j);
            // Check dense grid including cell seams (step = 0.5 cell) and interior points.
            for gy in 0..=94 {
                let v = gy as f64 / 94.0;
                for gx in 0..=94 {
                    let u = gx as f64 / 94.0;
                    let (fu, fv) = svf.forward_uv(u, v);
                    let (qu, qv, iters, err_px) = svf.backward_uv_with_guess(fu, fv, None);
                    max_iters = max_iters.max(iters);
                    max_err = max_err.max(err_px);
                    let coord_err = ((qu - u) * 479.0).hypot((qv - v) * 359.0);
                    assert!(
                        err_px < 1e-6 && coord_err < 1e-5,
                        "seed={seed} ({u:.3},{v:.3}): iters={iters} res={err_px:.3e} coord={coord_err:.3e}"
                    );
                }
            }
            // Boundary nodes must remain pinned at 0 displacement.
            for t in [0.0, 0.25, 0.5, 0.75, 1.0] {
                assert_eq!(svf.forward_uv(t, 0.0), (t, 0.0));
                assert_eq!(svf.forward_uv(t, 1.0), (t, 1.0));
                assert_eq!(svf.forward_uv(0.0, t), (0.0, t));
                assert_eq!(svf.forward_uv(1.0, t), (1.0, t));
            }
        }
        assert!(
            max_iters < 10,
            "expected < 10 Newton iters, saw max_iters={max_iters}"
        );
        assert!(
            max_err < 1e-6,
            "expected < 1e-6 px SVF residual, saw {max_err:.3e}"
        );
        assert!(global_min_det >= SVF_MIN_DET_J);
    }

    #[test]
    fn radial_lens_monotonic_guard_and_newton_round_trip() {
        let (w, h) = (640u32, 480u32);
        let r_max = 0.5 * (w as f64).hypot(h as f64) / (w.min(h) as f64 * 0.5);
        // Extreme negative k1/k2 must be scaled so dr_src/dr_dst >= 0.25 everywhere.
        let (ck1, ck2, sc) = clamp_lens_monotonic(-0.6, -0.2, r_max);
        assert!(sc < 1.0 && sc > 0.0);
        for i in 0..=100 {
            let r = r_max * i as f64 / 100.0;
            let dg = 1.0 + 3.0 * ck1 * r * r + 5.0 * ck2 * r.powi(4);
            assert!(dg >= LENS_MIN_DERIV - 1e-9, "dg={dg} at r={r}");
        }

        // Verify < 1e-12 px round-trip for both barrel (k1<0) and pincushion (k1>0).
        // Test backward -> forward on all output pixels [0, w] x [0, h] (where r_dst <= r_max
        // is strictly monotonic), and forward -> backward on realistic bleed-bounded params.
        let mut max_err = 0.0f64;
        for &(k1, k2) in &[(ck1, ck2), (-0.12, -0.03), (0.14, 0.04), (0.20, -0.02)] {
            let (mk1, mk2, _) = clamp_lens_monotonic(k1, k2, r_max);
            for gy in 0..=12 {
                let y = gy as f64 * (h as f64 / 12.0);
                for gx in 0..=12 {
                    let x = gx as f64 * (w as f64 / 12.0);
                    let (sx, sy) = lens_backward(x, y, w, h, mk1, mk2);
                    let (rx, ry) = lens_forward_exact(sx, sy, w, h, mk1, mk2);
                    max_err = max_err.max((rx - x).hypot(ry - y));
                }
            }
        }
        for &(k1, k2) in &[(-0.005, -0.001), (0.14, 0.04), (0.20, -0.02)] {
            let (mk1, mk2, _) = clamp_lens_monotonic(k1, k2, r_max * 1.15);
            for gy in 0..=12 {
                let y = gy as f64 * (h as f64 / 12.0);
                for gx in 0..=12 {
                    let x = gx as f64 * (w as f64 / 12.0);
                    let (fx, fy) = lens_forward_exact(x, y, w, h, mk1, mk2);
                    let (rx, ry) = lens_backward(fx, fy, w, h, mk1, mk2);
                    max_err = max_err.max((rx - x).hypot(ry - y));
                }
            }
        }
        assert!(
            max_err < 1e-12,
            "radial lens round-trip error {max_err:.3e} >= 1e-12 px"
        );
    }
}
