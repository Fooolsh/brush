//! RoomSplat (design D32): per-image exposure / colour compensation.
//!
//! Every non-reference training view gets an affine colour transform
//! `rgb' = M·rgb + b·a` (3×3 matrix plus offset, 12 parameters) mapping the
//! rendered splat colour onto that photo's colour. Reference views (the 360
//! video in RoomSplat) stay at the identity, so the splats converge to their
//! colours and the other views (iPhone photos with different exposure / white
//! balance) are mapped onto them. Exported splats are the uncompensated
//! "true colour" scene.
//!
//! The transform is fitted in closed form (ridge-regularised least squares
//! towards the identity) each time a view is drawn, then blended with the
//! previous estimate. A gradient-learned version was too slow: each phone
//! photo is only drawn ~10 times in a 30k-step run, so the splats absorbed
//! the colour shift instead.

use burn::tensor::{Device, Tensor, TensorData, s};
use serde::{Deserialize, Serialize};

pub(crate) struct Exposure {
    /// Per view: `M - I` row-major (9), then `b` (3).
    values: Vec<[f32; 12]>,
    free: Vec<bool>,
    seen: Vec<u32>,
    pub(crate) start_iter: u32,
    /// Values were set from outside (RoomSplat: fitted against SfM point colours
    /// before training); no online fitting.
    frozen: bool,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct ExposureSnapshot {
    pub params: TensorData,
    pub moment_1: Option<TensorData>,
    pub moment_2: Option<TensorData>,
    pub time: usize,
}

/// Weight of a new fit when blending with the previous estimate.
const BLEND: f32 = 0.5;
/// Ridge strength towards the identity, per valid pixel.
const RIDGE: f64 = 0.02;
/// Fits with fewer valid pixels are skipped.
const MIN_PIXELS: f64 = 2000.0;

impl Exposure {
    pub(crate) fn new(fixed: &[bool], start_iter: u32) -> Self {
        Self {
            values: vec![[0.0; 12]; fixed.len()],
            free: fixed.iter().map(|f| !f).collect(),
            seen: vec![0; fixed.len()],
            start_iter,
            frozen: false,
        }
    }

    /// Set externally estimated transforms (`None` = identity) and stop online fitting.
    pub(crate) fn set_frozen(&mut self, values: &[Option<[f32; 12]>]) {
        for (i, v) in values.iter().enumerate().take(self.values.len()) {
            self.values[i] = v.unwrap_or([0.0; 12]);
            self.seen[i] = 1;
        }
        self.frozen = true;
    }

    pub(crate) fn is_frozen(&self) -> bool {
        self.frozen
    }

    pub(crate) fn num_views(&self) -> usize {
        self.values.len()
    }

    pub(crate) fn is_free(&self, view: usize) -> bool {
        self.free.get(view).copied().unwrap_or(false)
    }

    /// Fit view `view`'s transform from the (detached) rendered `[H, W, 4]`
    /// image and the ground-truth `[H, W, 3]` RGB, both on the inner device.
    pub(crate) async fn fit(&mut self, view: usize, pred: Tensor<3>, gt: Tensor<3>) {
        let [h, w, _] = pred.dims();
        let n = (h * w) as i32;
        let rgb = pred.clone().slice(s![.., .., 0..3]).reshape([n, 3]);
        let alpha = pred.slice(s![.., .., 3..4]).reshape([n, 1]);
        let mask = alpha.clone().greater_elem(0.5).float();
        let x = Tensor::cat(vec![rgb, alpha], 1); // [n, 4]
        let xw = x.clone() * mask;
        let y = gt.reshape([n, 3]);
        let xtx = xw.clone().transpose().matmul(x); // [4, 4]
        let xty = xw.transpose().matmul(y); // [4, 3]
        let (Ok(a), Ok(b)) = (xtx.into_data_async().await, xty.into_data_async().await) else {
            return;
        };
        let (Ok(a), Ok(b)) = (a.try_to_vec::<f32>(), b.try_to_vec::<f32>()) else {
            return;
        };
        let count = f64::from(a[15]); // Σ alpha² over valid pixels ≈ pixel count
        if count < MIN_PIXELS {
            return;
        }
        // (XᵀX + λI) θ = XᵀY + λ θ₀, θ = [Mᵀ; bᵀ] (4×3), θ₀ = identity
        let lambda = RIDGE * count;
        let mut m = [[0f64; 7]; 4];
        for i in 0..4 {
            for j in 0..4 {
                m[i][j] = f64::from(a[i * 4 + j]) + if i == j { lambda } else { 0.0 };
            }
            for k in 0..3 {
                m[i][4 + k] = f64::from(b[i * 3 + k]) + if i == k { lambda } else { 0.0 };
            }
        }
        let Some(theta) = solve4(m) else { return };
        // M[r][c] = θ[c][r]; b[r] = θ[3][r]
        let mut new = [0f32; 12];
        for r in 0..3 {
            for c in 0..3 {
                let v = theta[c][r] - if r == c { 1.0 } else { 0.0 };
                new[r * 3 + c] = v as f32;
            }
            new[9 + r] = theta[3][r] as f32;
        }
        for r in 0..3 {
            new[r * 4] = new[r * 4].clamp(-0.8, 4.0); // diagonal gain 0.2–5×
        }
        let beta = if self.seen[view] == 0 { 1.0 } else { BLEND };
        let old = self.values[view];
        for i in 0..12 {
            self.values[view][i] = old[i] * (1.0 - beta) + new[i] * beta;
        }
        self.seen[view] += 1;
    }

    /// Apply view `view`'s transform to a rendered `[H, W, 4]` RGBA image.
    pub(crate) fn apply(&self, pred: Tensor<3>, view: usize) -> Tensor<3> {
        let [h, w, _] = pred.dims();
        let (h, w) = (h as i32, w as i32);
        let device = pred.device();
        let v = self.values[view];
        let m = Tensor::<2>::from_floats(
            [
                [1.0 + v[0], v[1], v[2]],
                [v[3], 1.0 + v[4], v[5]],
                [v[6], v[7], 1.0 + v[8]],
            ],
            &device,
        );
        let b = Tensor::<2>::from_floats([[v[9], v[10], v[11]]], &device);
        let rgb = pred.clone().slice(s![.., .., 0..3]).reshape([h * w, 3]);
        let alpha = pred.slice(s![.., .., 3..4]).reshape([h * w, 1]);
        // Rendered colour is premultiplied by alpha, so the offset is too.
        let rgb = rgb.matmul(m.transpose()) + alpha.clone() * b;
        Tensor::cat(vec![rgb.reshape([h, w, 3]), alpha.reshape([h, w, 1])], 2)
    }

    pub(crate) async fn values(&self) -> Vec<[f32; 12]> {
        self.values.clone()
    }

    pub(crate) async fn snapshot(&self) -> ExposureSnapshot {
        let flat: Vec<f32> = self.values.iter().flatten().copied().collect();
        ExposureSnapshot {
            params: TensorData::new(flat, [self.values.len(), 12]),
            moment_1: None,
            moment_2: None,
            time: self.seen.iter().map(|&s| s as usize).sum(),
        }
    }

    /// Restore a snapshot taken with the same number of views; ignored otherwise.
    pub(crate) fn restore(&mut self, snap: ExposureSnapshot, _device: &Device) -> bool {
        if snap.params.shape().first().copied() != Some(self.num_views()) {
            return false;
        }
        let Ok(flat) = snap.params.try_to_vec::<f32>() else { return false };
        for (i, chunk) in flat.chunks_exact(12).enumerate() {
            self.values[i].copy_from_slice(chunk);
            self.seen[i] = u32::from(chunk.iter().any(|&x| x != 0.0));
        }
        true
    }
}

/// Gauss-Jordan on a 4×(4+3) augmented matrix; returns the 4×3 solution.
fn solve4(mut m: [[f64; 7]; 4]) -> Option<[[f64; 3]; 4]> {
    for col in 0..4 {
        let pivot = (col..4).max_by(|&a, &b| m[a][col].abs().total_cmp(&m[b][col].abs()))?;
        if m[pivot][col].abs() < 1e-12 {
            return None;
        }
        m.swap(col, pivot);
        let p = m[col][col];
        for k in 0..7 {
            m[col][k] /= p;
        }
        for r in 0..4 {
            if r != col {
                let f = m[r][col];
                for k in 0..7 {
                    m[r][k] -= f * m[col][k];
                }
            }
        }
    }
    let mut out = [[0f64; 3]; 4];
    for i in 0..4 {
        out[i] = [m[i][4], m[i][5], m[i][6]];
    }
    Some(out)
}
