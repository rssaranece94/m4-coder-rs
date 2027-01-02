use derive_more::Debug;
use thiserror::Error;

use crate::{
    backends::common::{
        Backend, Buffer, CommandBuffer, CommandBufferEncoding, Context, GlobalGpuBuffer, GpuBuffer, Kernels,
        gpu_types::gdn_conv::{CONV_KERNEL_SIZE, CONV_STATE_TAPS},
        kernel::{
            DeltaNetConvPackKernel, DeltaNetConvScanKernel, DeltaNetConvUpdateKernel, DeltaNetNormGateKernel,
            DeltaNetPrefillKernel, DeltaNetPrefillPrepKernel, DeltaNetUpdateKernel, StateAdvanceKernel,
            delta_net_chunked_prefill::{DeltaNetChunkedPrefill, DeltaNetChunkedPrefillArgs},
            delta_net_tree_verify::{
                DeltaNetTreeVerify as DeltaNetTreeVerifyTrait, GDN_MAX_CHAIN_SIZE, GDN_MAX_TREE_SIZE,
            },
            matmul::{ActivationFormat, MatmulA},
        },
    },
    config::token_mixer::delta_net::DeltaNetConfig,
    data_type::DataType,
    encodable_block::{
        batch_topology::BatchTopology,
        linear::{InputPreparationMode, InputRhtParameters, Linear, LinearBlockError, OutputBasis},
        mixer::{
            LayerStateSnapshot, Mixer, MixerEncodeError, MixerState,
            delta_net::{
                chain_verify::{
                    ChainGeometry, ChainStates, encode_chain_accept, encode_chain_chunks, last_chunk_start,
                },
                tree_verify::{TreeVerifyEncodeArguments, TreeVerifyNewArguments},
            },
        },
        residual::SublayerInput,
    },
    safetensors::{ParameterLoaderError, ParameterTree},
    utils::{maybe_mut::MaybeMut, size_for_shape::size_for_shape},
};

pub(crate) mod chain_check;
pub(crate) mod chain_verify;
pub(crate) mod tree_verify;

const INNER_DATA_TYPE: DataType = DataType::F32;
// Prefill conv: up to CONV_TILES token tiles of at least CONV_MIN_TILE_TOKENS (correctness needs >= KERNEL_SIZE - 1).
const CONV_TILES: u32 = 16;
const CONV_MIN_TILE_TOKENS: u32 = 16;

enum DeltaNetSuffixStatus<B: Backend> {
    Flat {
        suffix_length: u32,
    },
    Tree {
        in_proj: B::ScratchBuffer,
        k: B::ScratchBuffer,
        v: B::ScratchBuffer,
        log_decay: B::ScratchBuffer,
        beta: B::ScratchBuffer,
    },
    /// A linear chain verified in chunks (see `chain_verify`). `last_chunk_start` is the first row of the last chunk.
    Chain {
        in_proj: B::ScratchBuffer,
        k: B::ScratchBuffer,
        v: B::ScratchBuffer,
        log_decay: B::ScratchBuffer,
        beta: B::ScratchBuffer,
        last_chunk_start: u32,
    },
}

pub struct DeltaNetState<B: Backend> {
    pub(crate) conv_state: B::GlobalGpuBuffer,
    pub(crate) ssm_state: B::GlobalGpuBuffer,
    /// Twin of the committed states, created on the first chain verify. A chain verify advances it between chunks and
    /// accept swaps it with the committed pair.
    spare_conv_state: Option<B::GlobalGpuBuffer>,
    spare_ssm_state: Option<B::GlobalGpuBuffer>,
    suffix_status: Option<DeltaNetSuffixStatus<B>>,
    state_advance: <B::Kernels as Kernels>::StateAdvanceKernel,
    conv_dim: u32,
    total_proj_dim: u32,
    chain_geometry: ChainGeometry,
    is_empty: bool,
}

impl<B: Backend> MixerState<B> for DeltaNetState<B> {
    fn has_unaccepted_suffix(&self) -> bool {
        self.suffix_status.is_some()
    }

    fn prepare(
        &mut self,
        _context_length: u32,
        _suffix_length: u32,
    ) -> Result<(), B::Error> {
        Ok(())
    }

    fn encode_accept(
        &mut self,
        _batch_dim: &BatchTopology<B>,
        accepted_indices: &[u32],
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), B::Error> {
        let suffix_status = self.suffix_status.take().expect("delta net state has no suffix to accept");
        let accepted_index = *accepted_indices.last().expect("delta net state attempted to accept zero indices");

        match suffix_status {
            DeltaNetSuffixStatus::Flat {
                suffix_length,
            } => {
                assert!(accepted_index == suffix_length - 1, "attempted a partial flat delta net accept");
            },
            DeltaNetSuffixStatus::Tree {
                in_proj,
                k,
                v,
                log_decay,
                beta,
            } => {
                let accepted_indices_buffer = command_buffer.allocate_constant_from_slice(accepted_indices)?;
                self.state_advance.encode(
                    &k,
                    &v,
                    &log_decay,
                    &beta,
                    &accepted_indices_buffer,
                    &mut self.ssm_state,
                    &in_proj,
                    &mut self.conv_state,
                    accepted_indices.len() as u32,
                    self.total_proj_dim,
                    self.conv_dim,
                    command_buffer,
                );
            },
            DeltaNetSuffixStatus::Chain {
                in_proj,
                k,
                v,
                log_decay,
                beta,
                last_chunk_start,
            } => {
                let geometry = self.chain_geometry;
                encode_chain_accept::<B>(
                    &self.state_advance,
                    geometry,
                    &in_proj,
                    &k,
                    &v,
                    &log_decay,
                    &beta,
                    accepted_indices,
                    last_chunk_start,
                    ChainStates {
                        committed_conv: &mut self.conv_state,
                        committed_ssm: &mut self.ssm_state,
                        spare_conv: self.spare_conv_state.as_mut().expect("chain suffix without spare state"),
                        spare_ssm: self.spare_ssm_state.as_mut().expect("chain suffix without spare state"),
                    },
                    command_buffer,
                )?;
            },
        }
        Ok(())
    }

    fn recurrent_byte_sizes(&self) -> (usize, usize) {
        (self.conv_state.size(), self.ssm_state.size())
    }

    fn snapshot_cpu(&self) -> Result<LayerStateSnapshot, B::Error> {
        assert!(self.suffix_status.is_none(), "cannot snapshot DeltaNetState with unaccepted suffix");
        if self.is_empty {
            return Ok(LayerStateSnapshot::DeltaNet {
                is_empty: true,
                conv_bytes: Vec::new(),
                ssm_bytes: Vec::new(),
            });
        }
        let conv_bytes = self
            .conv_state
            .cpu_bytes()
            .expect("DeltaNetState conv_state must be CPU-accessible for snapshot_cpu")
            .to_vec();
        let ssm_bytes = self
            .ssm_state
            .cpu_bytes()
            .expect("DeltaNetState ssm_state must be CPU-accessible for snapshot_cpu")
            .to_vec();
        Ok(LayerStateSnapshot::DeltaNet {
            is_empty: false,
            conv_bytes,
            ssm_bytes,
        })
    }

    fn restore_cpu(
        &mut self,
        snapshot: &LayerStateSnapshot,
    ) -> Result<(), B::Error> {
        let LayerStateSnapshot::DeltaNet {
            is_empty,
            conv_bytes,
            ssm_bytes,
        } = snapshot
        else {
            panic!("mismatched snapshot type for DeltaNetState");
        };
        assert!(self.suffix_status.is_none(), "cannot restore DeltaNetState with unaccepted suffix");
        if *is_empty {
            self.is_empty = true;
            return Ok(());
        }
        let conv_dst =
            self.conv_state.cpu_bytes_mut().expect("DeltaNetState conv_state must be CPU-accessible for restore_cpu");
        assert_eq!(conv_dst.len(), conv_bytes.len(), "DeltaNetState conv_state size mismatch");
        conv_dst.copy_from_slice(conv_bytes);

        let ssm_dst =
            self.ssm_state.cpu_bytes_mut().expect("DeltaNetState ssm_state must be CPU-accessible for restore_cpu");
        assert_eq!(ssm_dst.len(), ssm_bytes.len(), "DeltaNetState ssm_state size mismatch");
        ssm_dst.copy_from_slice(ssm_bytes);

        self.is_empty = false;
        Ok(())
    }

    fn snapshot_to_gpu(
        &self,
        dst_conv: &mut B::GlobalGpuBuffer,
        dst_ssm: Option<&mut B::GlobalGpuBuffer>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<bool, B::Error> {
        assert!(self.suffix_status.is_none(), "cannot snapshot DeltaNetState with unaccepted suffix");
        let dst_ssm = dst_ssm.expect("DeltaNetState snapshot_to_gpu requires dst_ssm buffer");
        assert_eq!(dst_conv.size(), self.conv_state.size(), "DeltaNetState conv_state size mismatch");
        assert_eq!(dst_ssm.size(), self.ssm_state.size(), "DeltaNetState ssm_state size mismatch");
        if self.is_empty {
            command_buffer.encode_fill(dst_conv, 0);
            command_buffer.encode_fill(dst_ssm, 0);
        } else {
            command_buffer.encode_copy(&self.conv_state, dst_conv);
            command_buffer.encode_copy(&self.ssm_state, dst_ssm);
        }
        Ok(true)
    }

    fn restore_from_gpu(
        &mut self,
        src_conv: &B::GlobalGpuBuffer,
        src_ssm: Option<&B::GlobalGpuBuffer>,
        is_empty: bool,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<bool, B::Error> {
        assert!(self.suffix_status.is_none(), "cannot restore DeltaNetState with unaccepted suffix");
        if is_empty {
            self.is_empty = true;
            return Ok(true);
        }
        let src_ssm = src_ssm.expect("DeltaNetState restore_from_gpu requires src_ssm buffer");
        assert_eq!(src_conv.size(), self.conv_state.size(), "DeltaNetState conv_state size mismatch");
        assert_eq!(src_ssm.size(), self.ssm_state.size(), "DeltaNetState ssm_state size mismatch");
        command_buffer.encode_copy(src_conv, &mut self.conv_state);
        command_buffer.encode_copy(src_ssm, &mut self.ssm_state);
        self.is_empty = false;
        Ok(true)
    }
}

pub struct DeltaNet<B: Backend> {
    pub(crate) num_heads: u32,
    pub(crate) head_dim: u32,
    pub(crate) num_groups: u32,
    pub(crate) value_head_dim: u32,
    pub(crate) key_dim: u32,
    pub(crate) value_dim: u32,
    pub(crate) conv_dim: u32,
    pub(crate) total_proj_dim: u32,
    pub(crate) kernel_size: u32,
    pub(crate) outer_data_type: DataType,
    pub(crate) in_projection: Box<dyn Linear<B>>,
    pub(crate) conv_weight: B::GlobalGpuBuffer,
    pub(crate) conv_bias: Option<B::GlobalGpuBuffer>,
    conv_update: <B::Kernels as Kernels>::DeltaNetConvUpdateKernel,
    conv_pack: <B::Kernels as Kernels>::DeltaNetConvPackKernel,
    conv_scan: <B::Kernels as Kernels>::DeltaNetConvScanKernel,
    pub(crate) a_log: B::GlobalGpuBuffer,
    pub(crate) dt_bias: B::GlobalGpuBuffer,
    pub(crate) norm_weight: B::GlobalGpuBuffer,
    pub(crate) norm_epsilon: f32,
    pub(crate) output_gate_alpha: f32,
    pub(crate) output_gate_act_type: crate::backends::common::gpu_types::activation_type::ActivationType,
    delta_net_update: <B::Kernels as Kernels>::DeltaNetUpdateKernel,
    delta_net_prefill_prep: <B::Kernels as Kernels>::DeltaNetPrefillPrepKernel,
    delta_net_prefill: <B::Kernels as Kernels>::DeltaNetPrefillKernel,
    delta_net_norm_gate: <B::Kernels as Kernels>::DeltaNetNormGateKernel,
    delta_net_norm_gate_inplace: Option<<B::Kernels as Kernels>::DeltaNetNormGateKernel>,
    tree_verify: Option<<B::Kernels as Kernels>::DeltaNetTreeVerify>,
    chunked: Option<<B::Kernels as Kernels>::DeltaNetChunkedPrefill>,
    pub(crate) out_projection: Box<dyn Linear<B>>,
    out_input_rht: Option<InputRhtParameters<B>>,
}

#[derive(Debug, Error)]
pub enum DeltaNetNewError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Parameter loader error: {0}")]
    ParameterLoader(#[from] ParameterLoaderError<B>),
    #[error("Linear error: {0}")]
    Linear(#[from] LinearBlockError<B>),
    #[error("Unsupported configuration: {0}")]
    UnsupportedConfiguration(String),
}

impl<B: Backend> DeltaNet<B> {
    pub async fn new(
        hidden_dim: u32,
        outer_data_type: DataType,
        config: &DeltaNetConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<(Self, Option<InputRhtParameters<B>>), DeltaNetNewError<B>> {
        if config.kernel_size != CONV_KERNEL_SIZE {
            return Err(DeltaNetNewError::UnsupportedConfiguration(format!(
                "kernel_size must be {CONV_KERNEL_SIZE}, got {}",
                config.kernel_size
            )));
        }
        if config.head_dim != 128 {
            return Err(DeltaNetNewError::UnsupportedConfiguration(format!(
                "head_dim must be 128, got {}",
                config.head_dim
            )));
        }
        if config.value_head_dim != 128 {
            return Err(DeltaNetNewError::UnsupportedConfiguration(format!(
                "value_head_dim must be 128, got {}",
                config.value_head_dim
            )));
        }

        let key_dim = config.num_groups * config.head_dim;
        let value_dim = config.num_heads * config.value_head_dim;
        let conv_dim = key_dim * 2 + value_dim;
        let total_proj_dim = conv_dim + value_dim + config.num_heads + config.num_heads;
        // The prefill conv scan moves 8 channels per thread as vec4 pairs: the in_proj row stride must be a multiple of 8.
        if !total_proj_dim.is_multiple_of(8) {
            return Err(DeltaNetNewError::UnsupportedConfiguration(format!(
                "in_proj width must be a multiple of 8, got {total_proj_dim}"
            )));
        }

        let (in_projection, in_projection_input_hadamard_factors) =
            <dyn Linear<B>>::new_with_input_rht_mixed_precision(
                hidden_dim,
                total_proj_dim,
                outer_data_type,
                outer_data_type,
                outer_data_type,
                false,
                &parameter_tree.subtree("in_proj"),
                context,
            )
            .await?;

        let conv_config = &config.conv_config;
        let conv_tree = parameter_tree.subtree("conv");

        let conv_weight = conv_tree.read_buffer("weights", &[conv_dim, config.kernel_size], INNER_DATA_TYPE).await?;
        let conv_bias = if conv_config.has_biases {
            Some(conv_tree.read_buffer("biases", &[conv_dim], INNER_DATA_TYPE).await?)
        } else {
            None
        };
        let conv_update =
            <B::Kernels as Kernels>::DeltaNetConvUpdateKernel::new(context, outer_data_type, conv_config.has_biases)
                .map_err(DeltaNetNewError::Backend)?;
        let conv_pack =
            <B::Kernels as Kernels>::DeltaNetConvPackKernel::new(context, outer_data_type, config.kernel_size)
                .map_err(DeltaNetNewError::Backend)?;
        let conv_scan = <B::Kernels as Kernels>::DeltaNetConvScanKernel::new(
            context,
            outer_data_type,
            config.kernel_size,
            conv_config.has_biases,
        )
        .map_err(DeltaNetNewError::Backend)?;

        let a_log = parameter_tree.read_buffer("a_log", &[config.num_heads], INNER_DATA_TYPE).await?;
        let dt_bias = parameter_tree.read_buffer("dt_bias", &[config.num_heads], INNER_DATA_TYPE).await?;
        let norm_weight = parameter_tree.read_buffer("norm.scales", &[config.value_head_dim], INNER_DATA_TYPE).await?;
        let norm_epsilon = config.norm_config.epsilon;
        let delta_net_update = <B::Kernels as Kernels>::DeltaNetUpdateKernel::new(
            context,
            outer_data_type,
            config.head_dim,
            config.output_gate.act_type(),
        )
        .map_err(DeltaNetNewError::Backend)?;
        let delta_net_prefill_prep = <B::Kernels as Kernels>::DeltaNetPrefillPrepKernel::new(
            context,
            outer_data_type,
            INNER_DATA_TYPE,
            config.head_dim,
            false,
        )
        .map_err(DeltaNetNewError::Backend)?;
        let delta_net_prefill = <B::Kernels as Kernels>::DeltaNetPrefillKernel::new(
            context,
            outer_data_type,
            INNER_DATA_TYPE,
            config.head_dim,
        )
        .map_err(DeltaNetNewError::Backend)?;
        let delta_net_norm_gate = <B::Kernels as Kernels>::DeltaNetNormGateKernel::new(
            context,
            outer_data_type,
            config.output_gate.act_type(),
            true,
        )
        .map_err(DeltaNetNewError::Backend)?;
        let (out_projection, out_input) = <dyn Linear<B>>::new_with_input_preparation(
            value_dim,
            hidden_dim,
            outer_data_type,
            outer_data_type,
            outer_data_type,
            false,
            InputPreparationMode::InLinearWithMetadata,
            OutputBasis::Original,
            &parameter_tree.subtree("out_proj"),
            context,
        )
        .await?;
        let out_input_rht = out_input.and_then(|input| {
            if let ActivationFormat::Int8(quantization) = input.activation_format
                && <<B::Kernels as Kernels>::DeltaNetTreeVerify as DeltaNetTreeVerifyTrait>::writes_out_input()
                && quantization.sum_group_size().is_none()
                && !quantization.code_layout().is_grouped_by_nibble()
            {
                Some(input.rht)
            } else {
                None
            }
        });
        // Tree verification loads four channels at a time (even head count) and keeps q / k tiles of up to 32 nodes in
        // threadgroup memory, which f32 does not fit.
        let tree_verify = if outer_data_type == DataType::BF16
            && config.num_heads.is_multiple_of(2)
            && <<B::Kernels as Kernels>::DeltaNetTreeVerify as DeltaNetTreeVerifyTrait>::is_supported(context)
        {
            Some(
                <<B::Kernels as Kernels>::DeltaNetTreeVerify as DeltaNetTreeVerifyTrait>::new(
                    context,
                    &TreeVerifyNewArguments {
                        data_type: outer_data_type,
                        num_k_heads: config.num_groups,
                        num_v_heads: config.num_heads,
                        head_v_dim: config.value_head_dim,
                        has_conv_bias: conv_config.has_biases,
                        act_type: config.output_gate.act_type(),
                        output_hadamard_size: out_input_rht.as_ref().map_or(0, |rht| rht.hadamard_size),
                    },
                )
                .map_err(DeltaNetNewError::Backend)?,
            )
        } else {
            None
        };

        let chunked = <B::Kernels as Kernels>::DeltaNetChunkedPrefill::new(
            context,
            outer_data_type,
            config.head_dim,
            config.num_heads / config.num_groups,
        )
        .map_err(DeltaNetNewError::Backend)?;

        Ok((
            Self {
                num_heads: config.num_heads,
                head_dim: config.head_dim,
                num_groups: config.num_groups,
                value_head_dim: config.value_head_dim,
                key_dim,
                value_dim,
                conv_dim,
                total_proj_dim,
                kernel_size: config.kernel_size,
                outer_data_type,
                in_projection,
                conv_weight,
                conv_bias,
                conv_update,
                conv_pack,
                conv_scan,
                a_log,
                dt_bias,
                norm_weight,
                norm_epsilon,
                output_gate_alpha: config.output_gate.alpha(),
                output_gate_act_type: config.output_gate.act_type(),
                delta_net_update,
                delta_net_prefill_prep,
                delta_net_prefill,
                delta_net_norm_gate,
                delta_net_norm_gate_inplace: None,
                tree_verify,
                chunked,
                out_projection,
                out_input_rht,
            },
            in_projection_input_hadamard_factors,
        ))
    }

    fn encode_tree_verify(
        &self,
        in_projected: B::ScratchBuffer,
        batch_dim: &BatchTopology<B>,
        state: &mut DeltaNetState<B>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, MixerEncodeError<B>> {
        let tree_verify = self.tree_verify.as_ref().expect("DeltaNet tree verification is unsupported");
        let tree_size = batch_dim.size();
        let trie = batch_dim.nodes().expect("tree verification requires trie nodes");

        let mut k = command_buffer
            .allocate_scratch_for_shape(&[tree_size, self.key_dim], self.outer_data_type)
            .map_err(MixerEncodeError::Backend)?;
        let mut v = command_buffer
            .allocate_scratch_for_shape(&[tree_size, self.value_dim], self.outer_data_type)
            .map_err(MixerEncodeError::Backend)?;
        let mut beta = command_buffer
            .allocate_scratch_for_shape(&[tree_size, self.num_heads], INNER_DATA_TYPE)
            .map_err(MixerEncodeError::Backend)?;
        let mut log_decay = command_buffer
            .allocate_scratch_for_shape(&[tree_size, self.num_heads], INNER_DATA_TYPE)
            .map_err(MixerEncodeError::Backend)?;

        let (mut out_codes, mut out_scales) = (None, None);
        if self.out_input_rht.is_some() {
            out_codes = Some(
                command_buffer
                    .allocate_scratch_for_shape(&[tree_size, self.value_dim], DataType::I8)
                    .map_err(MixerEncodeError::Backend)?,
            );
            out_scales = Some(
                command_buffer
                    .allocate_scratch_for_shape(&[tree_size, self.num_heads], INNER_DATA_TYPE)
                    .map_err(MixerEncodeError::Backend)?,
            );
        }

        let delta_output = tree_verify
            .encode(
                TreeVerifyEncodeArguments {
                    in_proj: &in_projected,
                    conv_weight: &self.conv_weight,
                    conv_bias: self.conv_bias.as_ref(),
                    conv_state: &state.conv_state,
                    a_log: &self.a_log,
                    dt_bias: &self.dt_bias,
                    trie,
                    k: &mut k,
                    v: &mut v,
                    log_decay: &mut log_decay,
                    beta: &mut beta,
                    h0: &state.ssm_state,
                    norm_weight: &self.norm_weight,
                    norm_epsilon: self.norm_epsilon,
                    activation_alpha: self.output_gate_alpha,
                    tree_size,
                    output_codes: out_codes.as_mut(),
                    output_scales: out_scales.as_mut(),
                    output_signs: self.out_input_rht.as_ref().map(|rht| &*rht.signs),
                },
                command_buffer,
            )
            .map_err(MixerEncodeError::Backend)?;

        let delta_output = match (
            out_codes,
            out_scales,
            self.out_projection.select_activation_format(tree_size, None, command_buffer.context()),
        ) {
            (Some(values), Some(scales), ActivationFormat::Int8(quantization)) => MatmulA::Int8Symmetric {
                values,
                scales,
                group_sums: None,
                quantization,
            },
            _ => MatmulA::full_precision(delta_output),
        };
        let output = self.out_projection.encode_input(delta_output, tree_size, command_buffer)?;
        state.suffix_status = Some(DeltaNetSuffixStatus::Tree {
            in_proj: in_projected,
            k,
            v,
            log_decay,
            beta,
        });
        Ok(output)
    }

    /// Whether this layer verifies speculative rows (and so may verify chains over `GDN_MAX_TREE_SIZE` rows).
    pub(crate) fn has_tree_verify(&self) -> bool {
        self.tree_verify.is_some()
    }

    /// Load-time bit check of the chunked chain verify on this layer's weights (see `chain_check`). Records nothing
    /// when the layer has no tree verifier; records a difference when the check cannot be set up.
    pub(crate) async fn check_chain_verify(
        &self,
        context: &B::Context,
        layer_index: usize,
        lengths: &[u32],
        tally: &mut crate::engine::kernel_choice::CheckTally,
    ) {
        let Some(verifier) = self.tree_verify.as_ref() else {
            return;
        };
        let state_advance = match <B::Kernels as Kernels>::StateAdvanceKernel::new(
            context,
            self.outer_data_type,
            self.head_dim,
            self.num_heads,
            self.num_groups,
        ) {
            Ok(kernel) => kernel,
            Err(error) => {
                tally.record_differ(format!("layer {layer_index}: state advance kernel: {error}"));
                return;
            },
        };
        let layer = chain_check::ChainLayer::<B, _> {
            verifier,
            state_advance: &state_advance,
            geometry: ChainGeometry {
                data_type: self.outer_data_type,
                key_dim: self.key_dim,
                value_dim: self.value_dim,
                num_heads: self.num_heads,
                total_proj_dim: self.total_proj_dim,
                conv_dim: self.conv_dim,
            },
            conv_weight: &self.conv_weight,
            conv_bias: self.conv_bias.as_ref(),
            a_log: &self.a_log,
            dt_bias: &self.dt_bias,
            norm_weight: &self.norm_weight,
            output_signs: self.out_input_rht.as_ref().map(|rht| &*rht.signs),
            norm_epsilon: self.norm_epsilon,
            activation_alpha: self.output_gate_alpha,
            conv_bytes: size_for_shape(&[self.conv_dim, CONV_STATE_TAPS], INNER_DATA_TYPE),
            ssm_bytes: size_for_shape(&[self.num_heads, self.value_head_dim, self.head_dim], INNER_DATA_TYPE),
        };
        chain_check::check_chain_layer(context, &layer, layer_index, lengths, tally).await;
    }

    /// Verifies a linear chain of more than `GDN_MAX_TREE_SIZE` rows in chunks (see `chain_verify`).
    fn encode_chain_verify(
        &self,
        in_projected: B::ScratchBuffer,
        batch_dim: &BatchTopology<B>,
        state: &mut DeltaNetState<B>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, MixerEncodeError<B>> {
        let tree_verify = self.tree_verify.as_ref().expect("DeltaNet tree verification is unsupported");
        let chain_size = batch_dim.size();
        assert!(
            chain_size <= GDN_MAX_CHAIN_SIZE,
            "chain of {chain_size} rows exceeds the GDN limit of {GDN_MAX_CHAIN_SIZE}"
        );

        if state.spare_conv_state.is_none() {
            let context = command_buffer.context();
            state.spare_conv_state =
                Some(context.create_buffer_gpu(state.conv_state.size()).map_err(MixerEncodeError::Backend)?);
            state.spare_ssm_state =
                Some(context.create_buffer_gpu(state.ssm_state.size()).map_err(MixerEncodeError::Backend)?);
        }

        let mut k = command_buffer
            .allocate_scratch_for_shape(&[chain_size, self.key_dim], self.outer_data_type)
            .map_err(MixerEncodeError::Backend)?;
        let mut v = command_buffer
            .allocate_scratch_for_shape(&[chain_size, self.value_dim], self.outer_data_type)
            .map_err(MixerEncodeError::Backend)?;
        let mut beta = command_buffer
            .allocate_scratch_for_shape(&[chain_size, self.num_heads], INNER_DATA_TYPE)
            .map_err(MixerEncodeError::Backend)?;
        let mut log_decay = command_buffer
            .allocate_scratch_for_shape(&[chain_size, self.num_heads], INNER_DATA_TYPE)
            .map_err(MixerEncodeError::Backend)?;
        let mut delta_output = command_buffer
            .allocate_scratch_for_shape(&[chain_size, self.value_dim], self.outer_data_type)
            .map_err(MixerEncodeError::Backend)?;

        let (mut out_codes, mut out_scales) = (None, None);
        if self.out_input_rht.is_some() {
            out_codes = Some(
                command_buffer
                    .allocate_scratch_for_shape(&[chain_size, self.value_dim], DataType::I8)
                    .map_err(MixerEncodeError::Backend)?,
            );
            out_scales = Some(
                command_buffer
                    .allocate_scratch_for_shape(&[chain_size, self.num_heads], INNER_DATA_TYPE)
                    .map_err(MixerEncodeError::Backend)?,
            );
        }

        encode_chain_chunks::<B, _>(
            tree_verify,
            &state.state_advance,
            state.chain_geometry,
            chain_size,
            &in_projected,
            &self.conv_weight,
            self.conv_bias.as_ref(),
            &self.a_log,
            &self.dt_bias,
            &self.norm_weight,
            self.out_input_rht.as_ref().map(|rht| &*rht.signs),
            self.norm_epsilon,
            self.output_gate_alpha,
            ChainStates {
                committed_conv: &mut state.conv_state,
                committed_ssm: &mut state.ssm_state,
                spare_conv: state.spare_conv_state.as_mut().expect("spare conv state"),
                spare_ssm: state.spare_ssm_state.as_mut().expect("spare ssm state"),
            },
            &mut k,
            &mut v,
            &mut log_decay,
            &mut beta,
            &mut delta_output,
            out_codes.as_mut(),
            out_scales.as_mut(),
            command_buffer,
        )
        .map_err(MixerEncodeError::Backend)?;

        let delta_output = match (
            out_codes,
            out_scales,
            self.out_projection.select_activation_format(chain_size, None, command_buffer.context()),
        ) {
            (Some(values), Some(scales), ActivationFormat::Int8(quantization)) => MatmulA::Int8Symmetric {
                values,
                scales,
                group_sums: None,
                quantization,
            },
            _ => MatmulA::full_precision(delta_output),
        };
        let output = self.out_projection.encode_input(delta_output, chain_size, command_buffer)?;
        state.suffix_status = Some(DeltaNetSuffixStatus::Chain {
            in_proj: in_projected,
            k,
            v,
            log_decay,
            beta,
            last_chunk_start: last_chunk_start(chain_size),
        });
        Ok(output)
    }

    // Runs a sequential batch from zero conv and SSM states that live only for this encode.
    fn encode_stateless(
        &self,
        hidden: B::ScratchBuffer,
        batch_dim: &BatchTopology<B>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, MixerEncodeError<B>> {
        assert!(batch_dim.is_flat(), "stateless delta net requires sequential token order");

        let mut conv_state = command_buffer
            .allocate_scratch_for_shape(&[self.conv_dim, self.kernel_size - 1], INNER_DATA_TYPE)
            .map_err(MixerEncodeError::Backend)?;
        command_buffer.encode_fill(&mut conv_state, 0);

        let mut ssm_state = command_buffer
            .allocate_scratch_for_shape(&[self.num_heads, self.value_head_dim, self.head_dim], INNER_DATA_TYPE)
            .map_err(MixerEncodeError::Backend)?;
        command_buffer.encode_fill(&mut ssm_state, 0);

        let in_projected = {
            let command_buffer = &mut *command_buffer.debug_group("delta net proj");
            self.in_projection.encode(hidden, batch_dim.size(), command_buffer)?
        };

        self.encode_flat(in_projected, batch_dim.size(), &mut conv_state, &mut ssm_state, command_buffer)
    }

    fn encode_flat(
        &self,
        mut in_projected: B::ScratchBuffer,
        suffix_length: u32,
        conv_state: &mut dyn GpuBuffer<Backend = B>,
        ssm_state: &mut dyn GpuBuffer<Backend = B>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, MixerEncodeError<B>> {
        let mut delta_output = command_buffer
            .allocate_scratch_for_shape(&[suffix_length, self.value_dim], self.outer_data_type)
            .map_err(MixerEncodeError::Backend)?;
        if suffix_length == 1 {
            let command_buffer = &mut *command_buffer.debug_group("delta net recurrence");
            self.conv_update.encode(
                &self.conv_weight,
                self.conv_bias.as_ref(),
                &mut in_projected,
                &mut *conv_state,
                self.kernel_size,
                self.conv_dim,
                self.kernel_size - 1,
                command_buffer,
            );

            self.delta_net_update.encode(
                &in_projected,
                &self.a_log,
                &self.dt_bias,
                &self.norm_weight,
                &mut *ssm_state,
                &mut delta_output,
                self.num_heads,
                self.num_groups,
                self.value_head_dim,
                self.key_dim,
                self.value_dim,
                self.norm_epsilon,
                self.output_gate_alpha,
                command_buffer,
            );
        } else {
            let conv_tile_tokens = suffix_length.div_ceil(CONV_TILES).max(CONV_MIN_TILE_TOKENS);
            debug_assert!(conv_tile_tokens >= self.kernel_size - 1);
            let mut packed = command_buffer
                .allocate_scratch_for_shape(&[CONV_TILES, self.kernel_size - 1, self.conv_dim], INNER_DATA_TYPE)
                .map_err(MixerEncodeError::Backend)?;
            self.conv_pack.encode(
                &*conv_state,
                &in_projected,
                &mut packed,
                suffix_length,
                conv_tile_tokens,
                self.total_proj_dim,
                self.conv_dim,
                command_buffer,
            );
            self.conv_scan.encode(
                &packed,
                &self.conv_weight,
                self.conv_bias.as_ref(),
                &mut in_projected,
                &mut *conv_state,
                suffix_length,
                conv_tile_tokens,
                self.conv_dim,
                self.total_proj_dim,
                command_buffer,
            );
            if let Some(chunked) = self.chunked.as_ref().filter(|chunked| chunked.should_use(suffix_length)) {
                chunked
                    .encode(
                        DeltaNetChunkedPrefillArgs {
                            in_projected: &in_projected,
                            a_log: &self.a_log,
                            dt_bias: &self.dt_bias,
                            ssm_state,
                            delta_output: &mut delta_output,
                            num_heads: self.num_heads,
                            num_groups: self.num_groups,
                            value_head_dim: self.value_head_dim,
                            key_dim: self.key_dim,
                            value_dim: self.value_dim,
                            suffix_len: suffix_length,
                        },
                        command_buffer,
                    )
                    .map_err(MixerEncodeError::Backend)?;
                self.delta_net_norm_gate_inplace.as_ref().expect("chunked prefill requires in-place norm gate").encode(
                    None::<&B::ScratchBuffer>,
                    &mut delta_output,
                    &in_projected,
                    &self.norm_weight,
                    self.num_heads,
                    self.value_head_dim,
                    self.value_dim,
                    self.conv_dim,
                    self.total_proj_dim,
                    self.norm_epsilon,
                    self.output_gate_alpha,
                    suffix_length,
                    command_buffer,
                );
            } else {
                let mut prep_q_norm = command_buffer
                    .allocate_scratch_for_shape(&[suffix_length, self.key_dim], INNER_DATA_TYPE)
                    .map_err(MixerEncodeError::Backend)?;
                let mut prep_k_norm = command_buffer
                    .allocate_scratch_for_shape(&[suffix_length, self.key_dim], INNER_DATA_TYPE)
                    .map_err(MixerEncodeError::Backend)?;
                let mut prep_beta = command_buffer
                    .allocate_scratch_for_shape(&[suffix_length, self.num_heads], INNER_DATA_TYPE)
                    .map_err(MixerEncodeError::Backend)?;
                let mut prep_decay = command_buffer
                    .allocate_scratch_for_shape(&[suffix_length, self.num_heads], INNER_DATA_TYPE)
                    .map_err(MixerEncodeError::Backend)?;
                let mut delta_output_f32 = command_buffer
                    .allocate_scratch_for_shape(&[suffix_length, self.value_dim], INNER_DATA_TYPE)
                    .map_err(MixerEncodeError::Backend)?;
                self.delta_net_prefill_prep.encode(
                    &in_projected,
                    &self.a_log,
                    &self.dt_bias,
                    &mut prep_q_norm,
                    &mut prep_k_norm,
                    &mut prep_beta,
                    &mut prep_decay,
                    self.num_heads,
                    self.num_groups,
                    self.key_dim,
                    self.value_dim,
                    suffix_length,
                    command_buffer,
                );
                self.delta_net_prefill.encode(
                    &prep_q_norm,
                    &prep_k_norm,
                    &prep_beta,
                    &prep_decay,
                    &in_projected,
                    &mut *ssm_state,
                    &mut delta_output_f32,
                    self.num_heads,
                    self.num_groups,
                    self.value_head_dim,
                    self.key_dim,
                    self.value_dim,
                    suffix_length,
                    self.value_head_dim.div_ceil(16),
                    command_buffer,
                );
                self.delta_net_norm_gate.encode(
                    Some(&delta_output_f32),
                    &mut delta_output,
                    &in_projected,
                    &self.norm_weight,
                    self.num_heads,
                    self.value_head_dim,
                    self.value_dim,
                    self.conv_dim,
                    self.total_proj_dim,
                    self.norm_epsilon,
                    self.output_gate_alpha,
                    suffix_length,
                    command_buffer,
                );
            }
        }

        let output = {
            let command_buffer = &mut *command_buffer.debug_group("delta net out");
            self.out_projection.encode(delta_output, suffix_length, command_buffer)?
        };
        Ok(output)
    }
}

impl<B: Backend> Mixer<B> for DeltaNet<B> {
    fn speculation_supported(&self) -> bool {
        self.tree_verify.is_some()
    }

    fn max_context_length(&self) -> Option<u32> {
        None
    }

    fn create_empty_state(
        &self,
        _max_context_length: Option<u32>,
        context: &B::Context,
    ) -> Result<Box<dyn MixerState<B>>, B::Error> {
        let conv_state =
            context.create_buffer_gpu(size_for_shape(&[self.conv_dim, CONV_STATE_TAPS], INNER_DATA_TYPE))?;
        let ssm_state = context.create_buffer_gpu(size_for_shape(
            &[self.num_heads, self.value_head_dim, self.head_dim],
            INNER_DATA_TYPE,
        ))?;

        let state_advance = <B::Kernels as Kernels>::StateAdvanceKernel::new(
            context,
            self.outer_data_type,
            self.head_dim,
            self.num_heads,
            self.num_groups,
        )?;

        Ok(Box::new(DeltaNetState {
            conv_state,
            ssm_state,
            spare_conv_state: None,
            spare_ssm_state: None,
            suffix_status: None,
            state_advance,
            conv_dim: self.conv_dim,
            total_proj_dim: self.total_proj_dim,
            chain_geometry: ChainGeometry {
                data_type: self.outer_data_type,
                key_dim: self.key_dim,
                value_dim: self.value_dim,
                num_heads: self.num_heads,
                total_proj_dim: self.total_proj_dim,
                conv_dim: self.conv_dim,
            },
            is_empty: true,
        }))
    }

    fn encode(
        &self,
        hidden: SublayerInput<B>,
        batch_dim: &BatchTopology<B>,
        state: Option<MaybeMut<dyn MixerState<B>>>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, MixerEncodeError<B>> {
        let SublayerInput::Single(hidden) = hidden else {
            // Rejected in `TransformerLayer::new`.
            unreachable!()
        };

        let command_buffer = &mut *command_buffer.debug_group("delta net");
        let Some(state) = state else {
            return self.encode_stateless(hidden, batch_dim, command_buffer);
        };

        let state = state.downcast::<DeltaNetState<B>>().expect("incorrect type of delta net state");
        let MaybeMut::Mut(state) = state else {
            panic!("delta net doesn't support immutable state");
        };

        assert!(state.suffix_status.is_none(), "delta net called with state with an unaccepted suffix");

        if state.is_empty {
            command_buffer.encode_fill(&mut state.conv_state, 0);
            command_buffer.encode_fill(&mut state.ssm_state, 0);
            state.is_empty = false;
        }

        let in_projected = {
            let command_buffer = &mut *command_buffer.debug_group("delta net proj");
            self.in_projection.encode(hidden, batch_dim.size(), command_buffer)?
        };

        if !batch_dim.full_accept() && batch_dim.is_flat() && batch_dim.size() > GDN_MAX_TREE_SIZE {
            let output = self.encode_chain_verify(in_projected, batch_dim, state, command_buffer)?;
            return Ok(output);
        }

        if !batch_dim.full_accept() {
            let output = self.encode_tree_verify(in_projected, batch_dim, state, command_buffer)?;
            return Ok(output);
        }

        let output = self.encode_flat(
            in_projected,
            batch_dim.size(),
            &mut state.conv_state,
            &mut state.ssm_state,
            command_buffer,
        )?;

        state.suffix_status = Some(DeltaNetSuffixStatus::Flat {
            suffix_length: batch_dim.size(),
        });

        Ok(output)
    }
}
