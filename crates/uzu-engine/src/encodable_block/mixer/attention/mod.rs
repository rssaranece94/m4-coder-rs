use derive_more::Debug;
use thiserror::Error;

use crate::{
    backends::common::{
        Backend, BufferRef, CommandBuffer, CommandBufferEncoding, Kernels,
        gpu_types::{
            qkv_norm::{QKVL2Op, QKVNormParams},
            rope::RoPEKind,
        },
        kernel::{
            AttentionArguments, AttentionInput, AttentionKernel, AttentionKernelConfig, AttentionPrepareKernel,
            attention::KeyBlocks,
        },
    },
    config::{
        normalization::UpcastMode,
        rope::AnyRoPEConfig,
        token_mixer::{
            attention::{AttentionConfig, HeadNormConfig},
            sparse_attention::SparseAttentionIndexerConfig,
        },
    },
    data_type::DataType,
    encodable_block::{
        batch_topology::{BatchKind, BatchTopology},
        linear::{InputRhtParameters, Linear, LinearBlockError, LinearEncodeError},
        mixer::{Mixer, MixerEncodeError, MixerState, attention::rope::RoPE},
        residual::SublayerInput,
    },
    safetensors::{ParameterLoaderError, ParameterTree},
    utils::maybe_mut::MaybeMut,
};

#[cfg(all(test, feature = "ane", target_os = "macos"))]
use crate::backends::common::{Buffer, Context, GlobalBufferCpuGpu};

pub(crate) mod indexer;
pub mod state;

use indexer::Indexer;
#[cfg(all(test, feature = "metal", feature = "ane", target_os = "macos"))]
pub use state::KVCacheReadback;
pub use state::{ATTENTION_PREFILL_CHUNK_SIZE, ATTENTION_SUFFIX_CAPACITY, AttentionState, KVCache, KVCacheState};

pub mod rope;

pub struct Attention<B: Backend> {
    pub(crate) indexer: Option<Indexer<B>>,
    pub(crate) head_dim: u32,
    pub(crate) num_q_heads: u32,
    pub(crate) num_groups: u32,
    pub(crate) num_kv_heads: Option<u32>,
    pub(crate) ring_capacity: Option<u32>,
    #[allow(dead_code)]
    is_causal: bool,
    #[allow(dead_code)]
    pub(crate) scale: Option<f32>,
    pub(crate) rope: Option<RoPE<B>>,
    pub(crate) data_type: DataType,
    pub(crate) has_gate: bool,
    pub(crate) has_per_head_gate: bool,
    pub(crate) projection_dim: u32,
    pub(crate) projection: Box<dyn Linear<B>>,
    pub(crate) qkv_norm_params: QKVNormParams,
    pub(crate) qkv_norm_scales: [Option<B::GlobalGpuBuffer>; 3],
    prepare: <B::Kernels as Kernels>::AttentionPrepareKernel,
    prepare_trie: <B::Kernels as Kernels>::AttentionPrepareKernel,
    prepare_kv_only: <B::Kernels as Kernels>::AttentionPrepareKernel,
    pub(crate) sinks: Option<B::GlobalGpuBuffer>,
    pub(crate) kernel: <B::Kernels as Kernels>::AttentionKernel,
    pub(crate) out_projection: Box<dyn Linear<B>>,
}

#[derive(Debug, Error)]
pub enum AttentionNewError<B: Backend> {
    #[error("Sparse attention indexer is not supported by this backend")]
    IndexerNotSupported,
    #[error("Attention kernel error: {0}")]
    Kernel(#[source] <<B::Kernels as Kernels>::AttentionKernel as AttentionKernel>::Error),
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Parameter loader error: {0}")]
    ParameterLoader(#[from] ParameterLoaderError<B>),
    #[error("Linear error: {0}")]
    Linear(#[from] LinearBlockError<B>),
    #[error("Unsupported attention configuration: {0}")]
    UnsupportedConfiguration(&'static str),
}

#[derive(Debug, Error)]
pub enum AttentionEncodeError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Linear error: {0}")]
    Linear(#[from] LinearEncodeError<B>),
    #[error("Attention kernel error: {0}")]
    Kernel(#[source] <<B::Kernels as Kernels>::AttentionKernel as AttentionKernel>::Error),
    #[error("Unsupported attention configuration: {0}")]
    UnsupportedConfiguration(&'static str),
}

fn validate_supported_attention_config(
    logit_soft_cap: Option<f32>,
    has_log_scaling_config: bool,
    has_stacked_projection_config: bool,
) -> Result<(), &'static str> {
    if logit_soft_cap.is_some() {
        return Err("logit soft capping");
    }
    if has_log_scaling_config {
        return Err("log scaling");
    }
    if has_stacked_projection_config {
        return Err("stacked projections");
    }
    Ok(())
}

fn validate_separate_qkv_input() -> Result<(), &'static str> {
    Err("separate QKV projections")
}

impl<B: Backend> Attention<B> {
    pub async fn new(
        hidden_dim: u32,
        data_type: DataType,
        rope_config: Option<&AnyRoPEConfig>,
        config: &AttentionConfig,
        indexer_config: Option<&SparseAttentionIndexerConfig>,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<(Self, Option<InputRhtParameters<B>>), AttentionNewError<B>> {
        let rope = rope_config
            .map(|rope_config| RoPE::new(rope_config, context))
            .transpose()
            .map_err(AttentionNewError::Backend)?;
        let indexer = if let Some(indexer_config) = indexer_config {
            assert_eq!(data_type, DataType::BF16, "sparse attention requires bf16");
            assert!(
                config.is_causal
                    && !config.is_kv_sharing
                    && !config.has_sinks
                    && !config.has_qkvg_biases
                    && config.sliding_window_size.is_none(),
                "sparse attention requires causal, no KV sharing, sinks, biases or sliding window"
            );
            Some(
                Indexer::new(
                    indexer_config.clone(),
                    rope.as_ref().expect("sparse attention requires RoPE"),
                    &parameter_tree.subtree("indexer"),
                    context,
                )
                .await?,
            )
        } else {
            None
        };
        let attention_tree = indexer.as_ref().map(|_| parameter_tree.subtree("attention"));
        let parameter_tree = attention_tree.as_ref().unwrap_or(parameter_tree);
        let (projection, in_projection_input_hadamard_factors) = <dyn Linear<B>>::new_with_input_rht(
            hidden_dim,
            config.qkvg_projection_dim() + indexer.as_ref().map_or(0, Indexer::projection_dim),
            data_type,
            config.has_qkvg_biases,
            &parameter_tree.subtree("qkvg_projection"),
            context,
        )
        .await?;
        let out_projection = <dyn Linear<B>>::new(
            config.num_heads * config.head_dim,
            hidden_dim,
            data_type,
            config.has_out_biases,
            &parameter_tree.subtree("out_projection"),
            context,
        )
        .await?;
        let attention =
            Self::from_parts(data_type, rope, config, projection, out_projection, indexer, parameter_tree, context)
                .await?;
        Ok((attention, in_projection_input_hadamard_factors))
    }

    pub async fn with_projections(
        data_type: DataType,
        rope: Option<RoPE<B>>,
        config: &AttentionConfig,
        projection: Box<dyn Linear<B>>,
        out_projection: Box<dyn Linear<B>>,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, AttentionNewError<B>> {
        Self::from_parts(data_type, rope, config, projection, out_projection, None, parameter_tree, context).await
    }

    async fn from_parts(
        data_type: DataType,
        rope: Option<RoPE<B>>,
        config: &AttentionConfig,
        projection: Box<dyn Linear<B>>,
        out_projection: Box<dyn Linear<B>>,
        indexer: Option<Indexer<B>>,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, AttentionNewError<B>> {
        validate_supported_attention_config(
            config.logit_soft_cap,
            config.log_scaling_config.is_some(),
            config.stacked_projection_config.is_some(),
        )
        .map_err(AttentionNewError::UnsupportedConfiguration)?;

        let is_kv_sharing = config.is_kv_sharing;

        let head_dim = config.head_dim;
        let num_groups = config.num_groups;
        let num_q_heads = config.num_heads;
        let num_kv_heads = (!is_kv_sharing).then_some(num_groups);

        let is_causal = config.is_causal;
        let sliding_window_size = config.sliding_window_size;

        let query_norm_config = config.query_norm_config.clone();
        // TODO: Fix lalamo config, those two must be None if kv sharing.
        let key_norm_config = (!is_kv_sharing).then(|| config.key_norm_config.clone()).flatten();
        let value_norm_config =
            (!is_kv_sharing).then(|| config.value_norm_config().map(HeadNormConfig::Normalization)).flatten();
        let mut qkv_norm_params = QKVNormParams::default();
        let mut qkv_norm_scales = [None, None, None];
        for (i, (config, name)) in
            [(query_norm_config, "query_norm"), (key_norm_config, "key_norm"), (value_norm_config, "value_norm")]
                .into_iter()
                .enumerate()
        {
            match config {
                None => {},
                Some(HeadNormConfig::L2Clip(config)) => {
                    qkv_norm_params.op[i] = QKVL2Op::Clip as u32;
                    qkv_norm_params.epsilon[i] = config.epsilon;
                    qkv_norm_params.clip_threshold[i] = config.threshold;
                },
                Some(HeadNormConfig::Normalization(config)) => {
                    qkv_norm_params.op[i] = QKVL2Op::RmsNorm as u32;
                    qkv_norm_params.full_layer[i] = u32::from(config.upcast_mode == UpcastMode::FullLayer);
                    qkv_norm_params.epsilon[i] = config.epsilon;
                    qkv_norm_params.scale_offset[i] = config.scale_offset.unwrap_or(0.0);
                    if config.has_scale {
                        qkv_norm_scales[i] =
                            Some(parameter_tree.subtree(name).read_buffer("scales", &[head_dim], DataType::F32).await?);
                    }
                },
            }
        }

        let sinks = if config.has_sinks {
            Some(parameter_tree.read_buffer("sinks", &[num_q_heads], data_type).await?)
        } else {
            None
        };

        assert!(sliding_window_size.is_none_or(|size| size > 0), "zero sliding window size");
        let ring_capacity = sliding_window_size;
        let is_kv_cache_ring = ring_capacity.is_some();

        let projection_dim = config.qkvg_projection_dim() + indexer.as_ref().map_or(0, Indexer::projection_dim);
        let mut kernel = <B::Kernels as Kernels>::AttentionKernel::new(
            context,
            AttentionKernelConfig {
                head_dim,
                num_groups,
                num_kv_heads: num_kv_heads.unwrap_or(num_groups),
                num_q_heads,
                max_context_length: rope.as_ref().map(|rope| rope.max_sequence_length),
                has_sinks: sinks.is_some(),
                gate_row_stride: (config.has_gate || config.has_per_head_gate).then_some(projection_dim),
                per_head_gate: config.has_per_head_gate && !config.has_gate,
                is_kv_cache_ring,
                is_causal,
                sliding_window_size,
                scale: config.scale,
                data_type,
                sparse_compression_ratio: indexer.as_ref().map(|indexer| indexer.config.compression_ratio),
            },
        )
        .map_err(AttentionNewError::Kernel)?;

        let rope_kind = rope.as_ref().map_or(RoPEKind::None, RoPE::kind);
        if kernel.paged_kv_layout().is_some() {
            kernel
                .configure_paged_prepare(
                    context,
                    rope_kind,
                    qkv_norm_scales[0].is_some(),
                    qkv_norm_scales[1].is_some(),
                    qkv_norm_scales[2].is_some(),
                )
                .map_err(AttentionNewError::Kernel)?;
        }
        let new_prepare = |has_queries: bool, has_trie: bool| {
            <B::Kernels as Kernels>::AttentionPrepareKernel::new(
                context,
                data_type,
                head_dim,
                rope_kind,
                rope.as_ref().map(|rope| rope.dim),
                num_groups,
                kernel.kv_layout().backend_opaque_layout,
                !is_kv_sharing,
                has_queries,
                has_queries && qkv_norm_scales[0].is_some(),
                qkv_norm_scales[1].is_some(),
                qkv_norm_scales[2].is_some(),
                false,
                0,
                has_trie,
            )
            .map_err(AttentionNewError::Backend)
        };
        let prepare = new_prepare(true, false)?;
        let prepare_trie = new_prepare(true, true)?;
        let prepare_kv_only = new_prepare(false, false)?;

        Ok(Self {
            indexer,
            head_dim,
            num_q_heads,
            num_groups,
            num_kv_heads,
            ring_capacity,
            is_causal,
            scale: config.scale,
            rope,
            data_type,
            has_gate: config.has_gate,
            has_per_head_gate: config.has_per_head_gate && !config.has_gate,
            projection_dim,
            projection,
            qkv_norm_params,
            qkv_norm_scales,
            prepare,
            prepare_trie,
            prepare_kv_only,
            sinks,
            kernel,
            out_projection,
        })
    }

    fn attend(
        &self,
        hidden: SublayerInput<B>,
        batch_dim: &BatchTopology<B>,
        mut state: Option<MaybeMut<AttentionState<B>>>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, AttentionEncodeError<B>> {
        let qkvg = {
            let command_buffer = &mut *command_buffer.debug_group("attention proj");
            match hidden {
                SublayerInput::Single(hidden) => self.projection.encode(hidden, batch_dim.size(), command_buffer)?,
                SublayerInput::Separate {
                    query,
                    key,
                    value,
                } => {
                    let _ = (query, key, value);
                    if let Err(reason) = validate_separate_qkv_input() {
                        return Err(AttentionEncodeError::UnsupportedConfiguration(reason));
                    }
                    unreachable!("separate QKV input validation always fails");
                },
            }
        };

        #[cfg(all(test, feature = "ane", target_os = "macos"))]
        if let Some(MaybeMut::Mut(state)) = state.as_mut()
            && state.capture_qkvg_for_test
        {
            let mut qkvg_readback = command_buffer
                .context()
                .create_buffer_cpu_gpu(qkvg.size())
                .map_err(AttentionEncodeError::Backend)?
                .handoff()
                .map_err(AttentionEncodeError::Backend)?;
            command_buffer.encode_copy(&qkvg, &mut qkvg_readback);
            state.qkvg_readback_for_test = Some(qkvg_readback);
        }

        let gate = if self.has_gate {
            Some(qkvg.subrange(
                (self.projection_dim - self.num_q_heads * self.head_dim) as usize * self.data_type.size_in_bytes()..,
            ))
        } else if self.has_per_head_gate {
            Some(qkvg.subrange((self.projection_dim - self.num_q_heads) as usize * self.data_type.size_in_bytes()..))
        } else {
            None
        };

        let attention_output = {
            // Allocated before the indexer so they can't alias the block scores RadixTopK still reads (a false barrier).
            let query_count = self.num_q_heads as usize * batch_dim.size() as usize;
            let mut queries = if self.kernel.paged_kv_layout().is_some() {
                command_buffer.allocate_scratch_for_shape(&[query_count as u32, self.head_dim], DataType::BF16)
            } else {
                command_buffer.allocate_scratch(query_count * self.head_dim as usize)
            }
            .map_err(AttentionEncodeError::Backend)?;
            let mut query_scales = command_buffer
                .allocate_scratch(query_count * DataType::BF16.size_in_bytes())
                .map_err(AttentionEncodeError::Backend)?;
            let key_blocks = if let Some(indexer) = &self.indexer {
                let command_buffer = &mut *command_buffer.debug_group("attention indexer");
                let Some(MaybeMut::Mut(state)) = state.as_mut() else {
                    panic!("sparse attention requires mutable state");
                };
                let cache = state.cache();
                let indexer_offset = ((self.num_q_heads + 2 * self.num_groups) * self.head_dim) as usize;
                indexer
                    .encode(
                        state.indexer.as_mut().expect("missing indexer state"),
                        qkvg.subrange(indexer_offset * self.data_type.size_in_bytes()..),
                        self.projection_dim,
                        self.rope.as_ref().unwrap(),
                        batch_dim,
                        cache,
                        command_buffer,
                    )
                    .map_err(AttentionEncodeError::Backend)?
            } else {
                None
            };
            let mut scratch_kv;
            let (mut kv, cache, mut k_mean_ready_ref) = match state {
                Some(MaybeMut::Mut(state)) => {
                    let cache = state.cache();
                    (MaybeMut::Mut(&mut state.kv), cache, Some(&mut state.k_mean_ready))
                },
                Some(MaybeMut::Const(state)) => (MaybeMut::Const(&state.kv), state.cache(), None),
                None => {
                    assert!(self.num_kv_heads.is_some(), "stateless query-only attention");
                    assert!(batch_dim.is_flat(), "stateless attention doesn't support trie");
                    scratch_kv = KVCache::allocate_scratch(self.kernel.kv_layout(), batch_dim.size(), command_buffer)
                        .map_err(AttentionEncodeError::Backend)?;
                    (MaybeMut::Mut(&mut scratch_kv), KVCacheState::new(0, self.ring_capacity), None)
                },
            };

            let trie = batch_dim.nodes();
            {
                let command_buffer = &mut *command_buffer.debug_group("attention split-k");
                // Strict prefix_len == 0 lock: compute k_mean once on initial linear prefill >= 64 tokens.
                if let Some(layout) = self.kernel.paged_kv_layout()
                    && layout.format.uses_k_mean()
                    && cache.prefix_len() == 0
                    && batch_dim.size() >= 64
                    && trie.is_none()
                    && let Some(ready) = k_mean_ready_ref.as_deref_mut()
                    && !*ready
                    && let MaybeMut::Mut(kv_mut) = &mut kv
                    && let Some(k_mean_buf) = kv_mut.k_mean.as_mut()
                {
                    let rope = self.rope.as_ref().map(|rope| rope.arguments(batch_dim.kind(), cache));
                    self.kernel
                        .encode_paged_k_mean_compute(
                            &qkvg,
                            k_mean_buf,
                            rope.as_ref().map(|rope| rope.inverse_frequencies),
                            rope.as_ref().and_then(|rope| rope.grid),
                            self.qkv_norm_scales[1].as_ref(),
                            self.qkv_norm_params,
                            self.rope.as_ref().map(|rope| rope.dim),
                            rope.as_ref().map(|rope| rope.scale),
                            rope.as_ref().map(|rope| rope.position_offset),
                            self.projection_dim,
                            batch_dim.size(),
                            command_buffer,
                        )
                        .map_err(AttentionEncodeError::Backend)?;
                    *ready = true;
                }
                self.prepare(
                    &qkvg,
                    self.projection_dim,
                    Some((&mut queries, &mut query_scales)),
                    &mut kv,
                    cache,
                    batch_dim.kind(),
                    batch_dim.size(),
                    trie,
                    command_buffer,
                )
                .map_err(AttentionEncodeError::Backend)?;
                let v_codes_for_input = if self.kernel.paged_kv_layout().is_some() {
                    kv.bf16_sinks.as_ref().map(|b| b as &dyn crate::backends::common::GpuBuffer<Backend = B>).unwrap_or(kv.v_codes.as_ref())
                } else {
                    kv.v_codes.as_ref()
                };
                let input = AttentionInput {
                    query_codes: &queries,
                    query_scales: &query_scales,
                    k_codes: kv.k_codes.as_ref(),
                    k_scales: kv.k_scales.as_ref(),
                    v_codes: v_codes_for_input,
                    v_scales: kv.v_scales.as_ref(),
                };
                self.kernel
                    .encode(
                        input,
                        AttentionArguments {
                            suffix_length: batch_dim.size(),
                            trie,
                            key_blocks: key_blocks.as_ref().map(|blocks| KeyBlocks {
                                query_blocks: &blocks.query_blocks,
                                blocks_per_query: blocks.blocks_per_query,
                            }),
                            sinks: self.sinks.as_ref(),
                            cache,
                            gate,
                        },
                        command_buffer,
                    )
                    .map_err(AttentionEncodeError::Kernel)?
            }
        };

        let output = {
            let command_buffer = &mut *command_buffer.debug_group("attention out");
            self.out_projection.encode(attention_output, batch_dim.size(), command_buffer)?
        };
        Ok(output)
    }

    /// Appends `batch_dim` rows of projected keys and values, `row_stride` elements apart.
    pub fn append_projected_kv(
        &self,
        key_value: impl BufferRef<Backend = B>,
        row_stride: u32,
        batch_dim: u32,
        state: &mut AttentionState<B>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), B::Error> {
        let cache = state.cache();
        let batch_dim = BatchTopology::flat(batch_dim);
        let kv = &mut MaybeMut::Mut(&mut state.kv);
        self.prepare(key_value, row_stride, None, kv, cache, batch_dim.kind(), batch_dim.size(), None, command_buffer)?;
        state.encode_accept(&batch_dim, &(0..batch_dim.size()).collect::<Box<[u32]>>(), command_buffer)?;
        Ok(())
    }

    fn prepare(
        &self,
        qkvg: impl BufferRef<Backend = B>,
        input_row_stride: u32,
        queries: Option<(&mut B::ScratchBuffer, &mut B::ScratchBuffer)>,
        kv: &mut MaybeMut<'_, KVCache<B>>,
        cache: KVCacheState,
        batch_kind: &BatchKind<B>,
        suffix_length: u32,
        trie: Option<&B::GlobalGpuBuffer>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), B::Error> {
        if self.kernel.paged_kv_layout().is_some() {
            let append_kv = matches!(kv, MaybeMut::Mut(_));
            let (kv_pages, bf16_sinks, k_mean) = match kv {
                MaybeMut::Mut(kv) => (Some(kv.k_codes.as_mut()), kv.bf16_sinks.as_mut(), kv.k_mean.as_ref()),
                MaybeMut::Const(kv) => (None, None, kv.k_mean.as_ref()),
            };
            let (query_codes, query_scales) = queries.unzip();
            let has_queries = query_codes.is_some();
            let rope = self.rope.as_ref().map(|rope| rope.arguments(batch_kind, cache));
            self.kernel.prepare_paged_v2(
                qkvg,
                query_codes,
                kv_pages,
                bf16_sinks,
                k_mean,
                rope.as_ref().map(|rope| rope.inverse_frequencies),
                rope.as_ref().and_then(|rope| rope.grid),
                trie,
                self.qkv_norm_scales[0].as_ref().filter(|_| has_queries),
                self.qkv_norm_scales[1].as_ref(),
                self.qkv_norm_scales[2].as_ref(),
                self.qkv_norm_params,
                self.rope.as_ref().map(|rope| rope.dim),
                rope.as_ref().map(|rope| rope.scale),
                rope.as_ref().map(|rope| rope.position_offset),
                cache.prefix_len(),
                input_row_stride,
                suffix_length,
                append_kv,
                has_queries,
                command_buffer,
            )?;
            let _ = query_scales;
            return Ok(());
        }
        assert_eq!(kv.layout, self.kernel.kv_layout(), "shared KV layout mismatch");
        let rope = self.rope.as_ref().map(|rope| rope.arguments(batch_kind, cache));
        let (k_codes, k_scales, v_codes, v_scales) = match kv {
            MaybeMut::Mut(kv) => (
                Some(kv.k_codes.as_mut()),
                Some(kv.k_scales.as_mut()),
                Some(kv.v_codes.as_mut()),
                Some(kv.v_scales.as_mut()),
            ),
            MaybeMut::Const(_) => (None, None, None, None),
        };
        let (query_codes, query_scales) = queries.unzip();
        let has_queries = query_codes.is_some();
        let (prepare, num_q_heads) = if has_queries {
            let prepare = if trie.is_some() {
                &self.prepare_trie
            } else {
                &self.prepare
            };
            (prepare, self.num_q_heads)
        } else {
            (&self.prepare_kv_only, 0)
        };

        prepare.encode(
            qkvg,
            query_codes,
            query_scales,
            k_codes,
            k_scales,
            v_codes,
            v_scales,
            rope.as_ref().map(|rope| rope.inverse_frequencies),
            self.qkv_norm_scales[0].as_ref().filter(|_| has_queries),
            self.qkv_norm_scales[1].as_ref(),
            self.qkv_norm_scales[2].as_ref(),
            None::<&B::GlobalGpuBuffer>,
            None::<&mut B::GlobalGpuBuffer>,
            self.qkv_norm_params,
            num_q_heads,
            rope.as_ref().map(|rope| rope.scale),
            rope.as_ref().map(|rope| rope.position_offset),
            rope.and_then(|rope| rope.grid),
            cache.prefix_len(),
            input_row_stride,
            suffix_length,
            num_q_heads / self.num_groups * suffix_length,
            None,
            trie,
            None::<&mut B::GlobalGpuBuffer>,
            command_buffer,
        );
        Ok(())
    }
}

impl<B: Backend> Mixer<B> for Attention<B> {
    fn prefill_chunk_capacity(&self) -> u32 {
        if self.ring_capacity.is_some() {
            ATTENTION_PREFILL_CHUNK_SIZE
        } else {
            ATTENTION_SUFFIX_CAPACITY
        }
    }

    fn speculation_supported(&self) -> bool {
        true
    }

    fn max_context_length(&self) -> Option<u32> {
        self.rope.as_ref().map(|rope| rope.max_sequence_length)
    }

    fn protect_paged_boundary_k8v4(
        &mut self,
        context: &B::Context,
    ) -> Result<(), B::Error> {
        self.kernel.protect_paged_boundary_k8v4(context)
    }

    fn create_empty_state(
        &self,
        max_context_length: Option<u32>,
        context: &B::Context,
    ) -> Result<Box<dyn MixerState<B>>, B::Error> {
        Ok(Box::new(AttentionState::create_empty(self, max_context_length, context)?))
    }

    fn encode(
        &self,
        hidden: SublayerInput<B>,
        batch_dim: &BatchTopology<B>,
        state: Option<MaybeMut<dyn MixerState<B>>>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, MixerEncodeError<B>> {
        let command_buffer = &mut *command_buffer.debug_group("attention");

        let state =
            state.map(|state| state.downcast::<AttentionState<B>>().expect("incorrect type of attention state"));
        let output = self.attend(hidden, batch_dim, state, command_buffer)?;

        Ok(output)
    }

    #[cfg(all(feature = "ane", target_os = "macos"))]
    fn import_ane_prefill_state(
        &self,
        state: &mut dyn MixerState<B>,
        ane_state: &crate::backends::ane::AneLfm3LayerPrefillState,
        sequence_length: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<bool, B::Error> {
        let crate::backends::ane::AneLfm3LayerPrefillState::Attention {
            qkvg_rows,
            row_stride,
        } = ane_state
        else {
            return Ok(false);
        };
        let state = MaybeMut::Mut(state).downcast::<AttentionState<B>>().expect("incorrect attention state");
        let MaybeMut::Mut(state) = state else {
            unreachable!("ANE state import requires mutable attention state");
        };
        let query_dim = (self.num_q_heads * self.head_dim) as usize;
        let kv_dim = (self.num_groups * self.head_dim) as usize;
        let kv_row_stride = 2 * kv_dim;
        assert!(*row_stride >= query_dim + kv_row_stride, "ANE QKVG row is too short for K/V projections");
        assert_eq!(qkvg_rows.len(), *row_stride * sequence_length as usize, "ANE QKVG rows/stride mismatch");
        // `prepare_kv_only` specializes `num_q_heads = 0`, so its input layout starts
        // with K then V. ANE exports the full Q,K,V,gate row; strip Q and gate here.
        for range in state::ane_import_ranges(sequence_length, self.ring_capacity) {
            let start = range.start;
            let count = range.end - start;
            state.set_context_for_import(start);
            state.prepare(start, count)?;

            let mut kv_rows = vec![half::bf16::ZERO; count as usize * kv_row_stride];
            for token in 0..count as usize {
                let source_token = start as usize + token;
                let source = &qkvg_rows
                    [source_token * *row_stride + query_dim..source_token * *row_stride + query_dim + kv_row_stride];
                kv_rows[token * kv_row_stride..(token + 1) * kv_row_stride].copy_from_slice(source);
            }
            let kv_rows = command_buffer.allocate_constant_from_slice(&kv_rows)?;
            self.append_projected_kv(&kv_rows, kv_row_stride as u32, count, state, command_buffer)?;
        }
        Ok(true)
    }
}

#[cfg(test)]
mod unsupported_config_tests {
    use super::{validate_separate_qkv_input, validate_supported_attention_config};

    #[uzu_engine_macros::uzu_test]
    fn unsupported_attention_config_branches_return_errors() {
        assert_eq!(validate_supported_attention_config(Some(1.0), false, false), Err("logit soft capping"));
        assert_eq!(validate_supported_attention_config(None, true, false), Err("log scaling"));
        assert_eq!(validate_supported_attention_config(None, false, true), Err("stacked projections"));
        assert_eq!(validate_separate_qkv_input(), Err("separate QKV projections"));
    }
}

#[cfg(test)]
#[path = "../../../../unit/encodable_block/attention_paged_live_test.rs"]
mod paged_live_tests;
