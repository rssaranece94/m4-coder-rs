//! Governor accounting for the transient MoE weight repack done while a model is constructed.
//!
//! `MoeMlp::new` calls `MoeKernel::prepare_weights` once per MoE layer. On Metal
//! (`backends/metal/kernel/moe/mega.rs`, `MoeMega::prepare_weights`) that allocates a packed
//! GPU copy of the router weights and, only when the device supports MXU (`repacks_experts`) and
//! the experts are not trellis (`MiraiS`), of the routed (and shared) up/down expert weights. The source buffers are
//! only dropped after the repack command buffer completes, so both copies are live at once.
//! Layers are built sequentially, so the peak transient is the **largest single layer**, not
//! the sum.
//!
//! These bytes are not part of the model's weight reservation. [`MoeLoadTransientReservation`]
//! holds a [`ModelRole::ScratchArena`] reservation for that peak for the duration of model
//! construction so a concurrent load (e.g. the sidecar) cannot be admitted into the headroom.

use std::sync::Arc;

use crate::{
    config::{decoder::DecoderConfig, mlp::AnyMLPConfig},
    engine::governor::{MemoryGovernor, MemoryGovernorError, MemoryReservationGuard, ModelRole},
};

/// Env kill switch: `UZU_MOE_LOAD_RESERVE=0` disables the reservation. Default is on.
pub(crate) const MOE_LOAD_RESERVE_ENV: &str = "UZU_MOE_LOAD_RESERVE";

/// Pure parser for [`MOE_LOAD_RESERVE_ENV`]: only a trimmed `0` disables; unset or anything else is on.
pub(crate) fn moe_load_reserve_enabled_from_env_value(value: Option<&str>) -> bool {
    value.map(str::trim) != Some("0")
}

/// Shape of one MoE layer, as far as the repack size is concerned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeLayerShape {
    pub model_dim: u32,
    pub hidden_dim: u32,
    pub num_routed_experts: u32,
    pub num_shared_experts: u32,
}

impl MoeLayerShape {
    /// Upper bound of the bytes the repack allocates next to the originals for one layer.
    ///
    /// * router: `[E, model_dim]` BF16 -> `2 * E * model_dim`
    /// * up projection (gate+up): `[N, 2 * hidden, model_dim]` 4-bit -> `N * hidden * model_dim`
    /// * down projection: `[N, model_dim, hidden]` 4-bit -> `N * model_dim * hidden / 2`
    ///
    /// with `N = routed + shared`. Only the packed `weights` buffers are repacked; scales are not.
    /// The router copy is always counted. The expert part is counted only when `repacks_experts`
    /// (the backend repacks experts, i.e. MXU devices); even then it is an upper bound: trellis
    /// experts and a dense (MXFP8) shared expert are not repacked.
    pub fn repack_transient_bytes(
        &self,
        repacks_experts: bool,
    ) -> usize {
        let model = self.model_dim as u128;
        let hidden = self.hidden_dim as u128;
        let routed = self.num_routed_experts as u128;
        let experts = routed + self.num_shared_experts as u128;
        let router = 2 * routed * model;
        let expert_weights = if repacks_experts {
            experts * hidden * model + experts * model * hidden / 2
        } else {
            0
        };
        usize::try_from(router + expert_weights).unwrap_or(usize::MAX)
    }
}

/// Collects the shape of every MoE layer of a decoder.
pub fn moe_layer_shapes(decoder: &DecoderConfig) -> Vec<MoeLayerShape> {
    let model_dim = decoder.transformer_config.model_dim;
    decoder
        .transformer_config
        .layer_configs
        .iter()
        .filter_map(|layer| match &layer.mlp.body_config {
            AnyMLPConfig::MixtureOfExpertsConfig(moe) => Some(MoeLayerShape {
                model_dim,
                hidden_dim: moe.expert_hidden_dim,
                num_routed_experts: moe.num_routed_total_experts,
                num_shared_experts: moe.num_shared_experts,
            }),
            _ => None,
        })
        .collect()
}

/// Largest per-layer transient repack bytes over `shapes` (0 when there are none).
pub fn max_transient_bytes(
    shapes: &[MoeLayerShape],
    repacks_experts: bool,
) -> usize {
    shapes.iter().map(|shape| shape.repack_transient_bytes(repacks_experts)).max().unwrap_or(0)
}

/// Largest per-layer transient repack bytes of a decoder (0 for non-MoE models).
pub fn decoder_max_transient_bytes(
    decoder: &DecoderConfig,
    repacks_experts: bool,
) -> usize {
    max_transient_bytes(&moe_layer_shapes(decoder), repacks_experts)
}

/// RAII hold on the peak transient MoE repack bytes. Released on drop (success or error path).
#[derive(Debug)]
pub struct MoeLoadTransientReservation {
    guard: Option<MemoryReservationGuard>,
    bytes: usize,
}

impl MoeLoadTransientReservation {
    /// Reserves `bytes` under [`ModelRole::ScratchArena`]. `0` holds nothing.
    pub fn reserve_bytes(
        governor: &Arc<MemoryGovernor>,
        model_id: &str,
        bytes: usize,
    ) -> Result<Self, MemoryGovernorError> {
        let guard = if bytes == 0 {
            None
        } else {
            Some(governor.try_reserve(&format!("moe-load-transient:{model_id}"), ModelRole::ScratchArena, bytes)?)
        };
        Ok(Self {
            guard,
            bytes,
        })
    }

    /// Reserves the largest per-layer transient of `decoder`. Returns an empty guard when
    /// `UZU_MOE_LOAD_RESERVE=0` (read on each call). `repacks_experts` comes from
    /// `Context::repacks_moe_experts` (false on devices without MXU, e.g. the M4).
    pub fn reserve_for_decoder(
        governor: &Arc<MemoryGovernor>,
        model_id: &str,
        decoder: &DecoderConfig,
        repacks_experts: bool,
    ) -> Result<Self, MemoryGovernorError> {
        if !moe_load_reserve_enabled_from_env_value(std::env::var(MOE_LOAD_RESERVE_ENV).ok().as_deref()) {
            return Self::reserve_bytes(governor, model_id, 0);
        }
        Self::reserve_bytes(governor, model_id, decoder_max_transient_bytes(decoder, repacks_experts))
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn is_held(&self) -> bool {
        self.guard.is_some()
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "../../unit/engine/moe_load_transient_test.rs"]
mod tests;
