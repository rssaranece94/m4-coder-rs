use std::any::Any;

use derive_more::Debug;
use thiserror::Error;

use crate::{
    backends::common::{Backend, CommandBuffer},
    config::{rope::AnyRoPEConfig, token_mixer::AnyTokenMixerConfig},
    data_type::DataType,
    encodable_block::{
        batch_topology::BatchTopology,
        linear::{InputRhtParameters, LinearEncodeError},
        mixer::{
            attention::{Attention, AttentionEncodeError, AttentionNewError},
            delta_net::{DeltaNet, DeltaNetNewError},
            short_conv::{ShortConv, ShortConvNewError},
        },
        residual::SublayerInput,
    },
    safetensors::ParameterTree,
    utils::maybe_mut::MaybeMut,
};

pub mod attention;
pub mod delta_net;
pub mod short_conv;

/// CPU-side snapshot of a sliding-window attention KV ring buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwaRingSnapshot {
    pub ring_offset: u32,
    pub ring_length: u32,
    pub k_codes: Vec<u8>,
    pub v_codes: Vec<u8>,
    pub k_scales: Vec<u8>,
    pub v_scales: Vec<u8>,
}

/// CPU-side snapshot of an individual mixer layer's runtime state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LayerStateSnapshot {
    Attention {
        context_length: u32,
        rope_position: u32,
        swa_ring: Option<SwaRingSnapshot>,
        indexer_unpooled_keys: Option<Vec<u8>>,
        indexer_unpooled_rope: Option<Vec<u8>>,
        k_mean: Option<Vec<u8>>,
        k_mean_ready: bool,
        bf16_sinks: Option<Vec<u8>>,
    },
    DeltaNet {
        is_empty: bool,
        conv_bytes: Vec<u8>,
        ssm_bytes: Vec<u8>,
    },
    ShortConv {
        is_empty: bool,
        conv_bytes: Vec<u8>,
    },
}

// TODO(arch): This should be associated types on `Mixer`.
pub trait MixerState<B: Backend>: Any + Send {
    fn prepare(
        &mut self,
        context_length: u32,
        suffix_length: u32,
    ) -> Result<(), B::Error>;

    fn encode_accept(
        &mut self,
        batch_dim: &BatchTopology<B>,
        accepted_indices: &[u32],
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), B::Error>;

    /// True while a pass has left a suffix that `encode_accept` has not consumed yet. Snapshots, restores and the
    /// next encode all assert this is false, so callers that may run mid-decode (checkpoint capture) must check it.
    /// Stateless mixers (attention) never hold one.
    fn has_unaccepted_suffix(&self) -> bool {
        false
    }

    /// Returns `(conv_bytes, ssm_bytes)` for recurrent mixers (`(0, 0)` for attention).
    fn recurrent_byte_sizes(&self) -> (usize, usize) {
        (0, 0)
    }

    /// Captures a CPU-side snapshot of this mixer state after all GPU work has completed.
    fn snapshot_cpu(&self) -> Result<LayerStateSnapshot, B::Error> {
        unimplemented!("snapshot_cpu not implemented for this MixerState")
    }

    /// Restores this mixer state from a CPU-side snapshot.
    fn restore_cpu(
        &mut self,
        _snapshot: &LayerStateSnapshot,
    ) -> Result<(), B::Error> {
        unimplemented!("restore_cpu not implemented for this MixerState")
    }

    /// Fallible variant of [`restore_cpu`](Self::restore_cpu) returning `Ok(false)` (without
    /// mutating state) when the snapshot cannot be restored onto the current backing store —
    /// for example, a non-zero rewind into an overwritten circular `SparseBuffer` SWA ring —
    /// so callers can reset to empty and replay cleanly instead of panicking.
    fn try_restore_cpu(
        &mut self,
        snapshot: &LayerStateSnapshot,
    ) -> Result<bool, B::Error> {
        self.restore_cpu(snapshot).map(|()| true)
    }

    /// Encodes a GPU-to-GPU copy of recurrent state into caller-owned buffers.
    /// Returns `Ok(true)` if the mixer has recurrent state and encoded the checkpoint, or `Ok(false)` otherwise.
    fn snapshot_to_gpu(
        &self,
        _dst_conv: &mut B::GlobalGpuBuffer,
        _dst_ssm: Option<&mut B::GlobalGpuBuffer>,
        _command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<bool, B::Error> {
        Ok(false)
    }

    /// Encodes a GPU-to-GPU restore of recurrent state from caller-owned buffers.
    /// Returns `Ok(true)` if the mixer has recurrent state and handled the restore, or `Ok(false)` otherwise.
    fn restore_from_gpu(
        &mut self,
        _src_conv: &B::GlobalGpuBuffer,
        _src_ssm: Option<&B::GlobalGpuBuffer>,
        _is_empty: bool,
        _command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<bool, B::Error> {
        Ok(false)
    }

    /// Rewinds KV cache position metadata (and optionally unmaps freed sparse pages, returning reclaimed bytes).
    fn rewind_kv(
        &mut self,
        _target_context_length: u32,
        _target_rope_position: u32,
        _unmap_freed_sparse: bool,
    ) -> Result<usize, B::Error> {
        Ok(0)
    }

    /// Fallible variant of [`rewind_kv`](Self::rewind_kv) returning `Ok(None)` (without mutating
    /// state) when the requested rewind cannot be satisfied safely (for example, a non-zero
    /// rewind into an overwritten circular SWA ring or a forward target).
    fn try_rewind_kv(
        &mut self,
        target_context_length: u32,
        target_rope_position: u32,
        unmap_freed_sparse: bool,
    ) -> Result<Option<usize>, B::Error> {
        self.rewind_kv(target_context_length, target_rope_position, unmap_freed_sparse).map(Some)
    }
}

impl<'a, B: Backend> MaybeMut<'a, dyn MixerState<B>> {
    pub fn downcast<T: MixerState<B>>(self) -> Option<MaybeMut<'a, T>> {
        match self {
            MaybeMut::Const(value) => (value as &dyn Any).downcast_ref::<T>().map(MaybeMut::Const),
            MaybeMut::Mut(value) => (value as &mut dyn Any).downcast_mut::<T>().map(MaybeMut::Mut),
        }
    }
}

#[derive(Debug, Error)]
pub enum MixerEncodeError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Linear error: {0}")]
    Linear(#[from] LinearEncodeError<B>),
    #[error("Attention error: {0}")]
    Attention(#[from] AttentionEncodeError<B>),
}

pub trait Mixer<B: Backend>: Any + Send + Sync {
    /// Maximum suffix that can be prepared in one stream prefill chunk.
    fn prefill_chunk_capacity(&self) -> u32 {
        4096
    }

    fn speculation_supported(&self) -> bool;

    fn max_context_length(&self) -> Option<u32>;

    fn create_empty_state(
        &self,
        max_context_length: Option<u32>,
        context: &B::Context,
    ) -> Result<Box<dyn MixerState<B>>, B::Error>;

    fn encode(
        &self,
        // TODO(arch): We should have another trait (i.e., `SeparableMixer`) that takes
        // the separated inputs for the mixer that supports it. And then model everything
        // properly with traits, generics, and enum dispatch.
        hidden: SublayerInput<B>,
        batch_dim: &BatchTopology<B>,
        state: Option<MaybeMut<dyn MixerState<B>>>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, MixerEncodeError<B>>;

    #[cfg(all(feature = "ane", target_os = "macos"))]
    fn import_ane_prefill_state(
        &self,
        _state: &mut dyn MixerState<B>,
        _ane_state: &crate::backends::ane::AneLfm3LayerPrefillState,
        _sequence_length: u32,
        _command_buffer: &mut <<B as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<bool, B::Error> {
        Ok(false)
    }

    /// Downgrades boundary full-attention/QSA layers from `Nvfp4Wht` to `K8V4` when
    /// `UZU_KV_LAYOUT=paged_nvfp4` and `UZU_PAGED_NVFP4_BOUNDARY_K8V4 != 0`.
    fn protect_paged_boundary_k8v4(
        &mut self,
        _context: &B::Context,
    ) -> Result<(), B::Error> {
        Ok(())
    }
}

#[derive(Debug, Error)]
pub enum MixerNewError<B: Backend> {
    #[error("Attention mixer error: {0}")]
    Attention(#[from] AttentionNewError<B>),
    #[error("Delta net mixer error: {0}")]
    DeltaNet(#[from] DeltaNetNewError<B>),
    #[error("Short conv mixer error: {0}")]
    ShortConv(#[from] ShortConvNewError<B>),
}

impl<B: Backend> dyn Mixer<B> {
    pub async fn new(
        hidden_dim: u32,
        data_type: DataType,
        rope_config: Option<&AnyRoPEConfig>, // TODO: this shouldn't exist
        config: &AnyTokenMixerConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<(Box<dyn Mixer<B>>, Option<InputRhtParameters<B>>), MixerNewError<B>> {
        match config {
            AnyTokenMixerConfig::AttentionConfig(config) => {
                let (attention, in_projection_input_hadamard_factors) =
                    Attention::new(hidden_dim, data_type, rope_config, config, None, parameter_tree, context).await?;

                Ok((Box::new(attention), in_projection_input_hadamard_factors))
            },
            AnyTokenMixerConfig::DeltaNetConfig(config) => {
                assert!(rope_config.is_none(), "unexpected rope for delta net mixer");

                let (delta_net, in_projection_input_hadamard_factors) =
                    DeltaNet::new(hidden_dim, data_type, config, parameter_tree, context).await?;

                Ok((Box::new(delta_net), in_projection_input_hadamard_factors))
            },
            AnyTokenMixerConfig::ShortConvConfig(config) => {
                assert!(rope_config.is_none(), "unexpected rope for short conv mixer");

                let (short_conv, in_projection_input_hadamard_factors) =
                    ShortConv::new(hidden_dim, data_type, config, parameter_tree, context).await?;

                Ok((Box::new(short_conv), in_projection_input_hadamard_factors))
            },
            AnyTokenMixerConfig::SparseAttentionConfig(config) => {
                let (attention, input_rht) = Attention::new(
                    hidden_dim,
                    data_type,
                    rope_config,
                    &config.attention_config,
                    Some(&config.indexer_config),
                    parameter_tree,
                    context,
                )
                .await?;
                Ok((Box::new(attention), input_rht))
            },
        }
    }
}
