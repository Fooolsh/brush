//! RoomSplat: checkpoint / resume support for [`SplatTrainer`].
//!
//! Captures every piece of trainer state that is not recomputed from the
//! config or the dataset: the step counter, the splat bounds, the three Adam
//! momentum states and the refine statistics. Tensors are pulled back as
//! [`TensorData`] (serde-serialisable) so the caller can pick a file format.
//!
//! The RNG is not captured (`StdRng` has no stable serialised form); on
//! restore it is re-seeded from `(seed, step_count)`, so a resumed run is
//! statistically equivalent rather than bit-identical.

use super::{RefineRecord, SplatOptim, SplatTrainer};
use crate::adam_scaled::{AdamScaled, AdamState, MomentumState};
use brush_render::bounding_box::BoundingBox;
use brush_render::sh::sh_coeffs_for_degree;
use burn::tensor::{Device, Tensor, TensorData};
use rand::SeedableRng;
use serde::{Deserialize, Serialize};

#[derive(Clone, Serialize, Deserialize)]
pub struct MomentumSnapshot {
    pub moment_1: TensorData,
    pub moment_2: TensorData,
    pub time: usize,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct OptimSnapshot {
    pub transforms: Option<MomentumSnapshot>,
    pub sh_coeffs: Option<MomentumSnapshot>,
    pub opacities: Option<MomentumSnapshot>,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct RefineSnapshot {
    pub refine_weight_norm: TensorData,
    pub vis_weight: TensorData,
    pub max_screen_size: TensorData,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct TrainerSnapshot {
    pub step_count: u32,
    pub max_sh_degree: u32,
    pub bounds_center: [f32; 3],
    pub bounds_extent: [f32; 3],
    pub optim: Option<OptimSnapshot>,
    pub refine: Option<RefineSnapshot>,
    /// RoomSplat (D32); absent in checkpoints written before exposure compensation.
    #[serde(default)]
    pub exposure: Option<super::exposure::ExposureSnapshot>,
}

async fn data<const D: usize>(t: &Tensor<D>) -> TensorData {
    t.clone()
        .into_data_async()
        .await
        .expect("failed to read tensor back for checkpoint")
}

async fn momentum<const D: usize>(state: &AdamState<D>) -> Option<MomentumSnapshot> {
    let m = state.momentum.as_ref()?;
    Some(MomentumSnapshot {
        moment_1: data(&m.moment_1).await,
        moment_2: data(&m.moment_2).await,
        time: m.time,
    })
}

fn restore_momentum<const D: usize>(
    snap: Option<MomentumSnapshot>,
    device: &Device,
) -> Option<MomentumState<D>> {
    snap.map(|s| MomentumState {
        moment_1: Tensor::from_data(s.moment_1, device),
        moment_2: Tensor::from_data(s.moment_2, device),
        time: s.time,
    })
}

impl SplatTrainer {
    /// Number of optimizer steps taken so far.
    pub fn step_count(&self) -> u32 {
        self.step_count
    }

    /// Capture all resumable trainer state.
    pub async fn snapshot(&self) -> TrainerSnapshot {
        let optim = match &self.optim {
            Some(o) => Some(OptimSnapshot {
                transforms: momentum(&o.transforms).await,
                sh_coeffs: momentum(&o.sh_coeffs).await,
                opacities: momentum(&o.opacities).await,
            }),
            None => None,
        };
        let refine = match &self.refine_record {
            Some(r) => Some(RefineSnapshot {
                refine_weight_norm: data(&r.refine_weight_norm).await,
                vis_weight: data(&r.vis_weight).await,
                max_screen_size: data(&r.max_screen_size).await,
            }),
            None => None,
        };
        TrainerSnapshot {
            step_count: self.step_count,
            max_sh_degree: self.max_sh_degree,
            bounds_center: self.bounds.center.to_array(),
            bounds_extent: self.bounds.extent.to_array(),
            optim,
            refine,
            exposure: match &self.exposure {
                Some(e) => Some(e.snapshot().await),
                None => None,
            },
        }
    }

    /// Restore state captured by [`Self::snapshot`] into a trainer built with
    /// the same config (`new_seeded`) and `set_view_cams`.
    pub fn restore(&mut self, snap: TrainerSnapshot, device: &Device, seed: u64) {
        let opt_device = device.clone().inner();
        self.step_count = snap.step_count;
        self.max_sh_degree = snap.max_sh_degree;
        self.bounds = BoundingBox {
            center: glam::Vec3::from_array(snap.bounds_center),
            extent: glam::Vec3::from_array(snap.bounds_extent),
        };
        self.rng = rand::rngs::StdRng::seed_from_u64(seed ^ (u64::from(snap.step_count) << 32));

        self.optim = snap.optim.map(|o| {
            // Same per-band SH LR scales as the lazy init in `step`.
            let num_coeffs = sh_coeffs_for_degree(snap.max_sh_degree) as usize;
            let mut scales = vec![1.0f32; num_coeffs];
            let rest_scale = 1.0 / self.config.lr_coeffs_sh_scale;
            for s in scales.iter_mut().skip(1) {
                *s = rest_scale;
            }
            let sh_lr_scales = Tensor::<1>::from_floats(scales.as_slice(), &opt_device)
                .reshape([1, num_coeffs as i32, 1]);
            let mut transforms = AdamState::new(None, false);
            transforms.momentum = restore_momentum(o.transforms, &opt_device);
            let mut sh_coeffs = AdamState::new(Some(sh_lr_scales), true);
            sh_coeffs.momentum = restore_momentum(o.sh_coeffs, &opt_device);
            let mut opacities = AdamState::new(None, false);
            opacities.momentum = restore_momentum(o.opacities, &opt_device);
            SplatOptim {
                adam: AdamScaled::new(1e-15),
                transforms,
                sh_coeffs,
                opacities,
            }
        });

        self.refine_record = snap.refine.map(|r| RefineRecord {
            refine_weight_norm: Tensor::from_data(r.refine_weight_norm, &opt_device),
            vis_weight: Tensor::from_data(r.vis_weight, &opt_device),
            max_screen_size: Tensor::from_data(r.max_screen_size, &opt_device),
        });

        // Exposure must be enabled (same view count) before restore to pick it up.
        // Frozen (externally set) values win over the snapshot.
        if let (Some(e), Some(snap)) = (self.exposure.as_mut(), snap.exposure)
            && !e.is_frozen()
        {
            e.restore(snap, device);
        }
    }
}
