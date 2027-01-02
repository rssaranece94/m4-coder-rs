use std::{
    collections::HashMap,
    io,
    mem::size_of,
    path::{Path, PathBuf},
    sync::Arc,
};

use derive_more::Debug;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use crate::encodable_block::dflash::DFlashState;
use crate::{
    backends::common::{
        Backend, BufferRef, CommandBuffer, CommandBufferEncoding, Context, Kernels,
        gpu_types::trie::TrieNode as GpuTrieNode,
        kernel::{LinearizeChainKernel, LinearizeTreeKernel, radix_top_k_small::RadixTopKSmall},
    },
    config::{
        AnyDraftAdapterConfig,
        speculator::{AnySpeculatorConfig, dflash::DFlashSpeculatorConfig},
    },
    data_type::DataType,
    encodable_block::{
        batch_topology::BatchTopology,
        confidence_head::{ConfidenceHead, ConfidenceHeadError},
        dflash::{DFlash, DFlashEncodeError, DFlashNewError, DFlashOutput},
        embedding::Embedding,
        linear::{Linear, LinearBlockError, LinearEncodeError},
        sampling::{PRng, Sampling, SamplingMethod},
        weaver::{EncodedWeaverTree, Weaver, WeaverCandidates, WeaverEncodeError, WeaverNewError, WeaverTreeShape},
    },
    safetensors::{ParameterLoader, ParameterLoaderError},
    utils::{file, size_for_shape::size_for_shape},
};

#[derive(Debug, Error)]
pub enum DFlashTreeError<B: Backend> {
    #[error("backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("DFlash draft error: {0}")]
    DFlash(#[from] DFlashEncodeError<B>),
    #[error("Weaver error: {0}")]
    Weaver(#[from] WeaverEncodeError<B>),
    #[error("Linear error: {0}")]
    Linear(#[from] LinearEncodeError<B>),
    #[error("invalid tree shape: {0}")]
    InvalidTreeShape(String),
}

#[derive(Debug, Error)]
pub enum DFlashSpeculatorLoadError<B: Backend> {
    #[error("backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("I/O error: {0}")]
    IO(#[from] io::Error),
    #[error("Serde error: {0}")]
    Serde(#[from] serde_json::Error),
    #[error("Invalide shape override: {0}")]
    InvalidShapeOverride(#[source] serde_json::Error),
    #[error("ParameterLoader error: {0}")]
    ParameterLoader(#[from] ParameterLoaderError<B>),
    #[error("Linear error: {0}")]
    Linear(#[from] LinearBlockError<B>),
    #[error("DFlash error: {0}")]
    DFlash(#[from] DFlashNewError<B>),
    #[error("Weaver error: {0}")]
    Weaver(#[from] WeaverNewError<B>),
    #[error("confidence head error: {0}")]
    ConfidenceHead(#[from] ConfidenceHeadError<B>),
    #[error("invalid DFlash candidate selector: {0}")]
    InvalidCandidateSelector(String),
    #[error("unsupported speculator for the DFlash TFM loader: {0}")]
    UnsupportedSpeculator(String),
    #[error("invalid tree shape: {0}")]
    InvalidTreeShape(String),
}

/// Checks a tree shape that needs no model state, so decode never has to panic on it.
fn validate_tree_shape(shape: &DFlashTfmTreeShape) -> Result<(), String> {
    if shape.tree_budget < 2 {
        return Err(format!("tree_budget {} needs at least a root and one draft token (>= 2)", shape.tree_budget));
    }
    Ok(())
}

/// Checks a tree shape against the components the loaded speculator actually has.
fn validate_shape_components(
    shape: &DFlashTfmTreeShape,
    has_weaver: bool,
) -> Result<(), String> {
    validate_tree_shape(shape)?;
    if matches!(shape.construction_method, DFlashTfmTreeConstructionMethod::Weaver { .. }) && !has_weaver {
        return Err("Weaver tree construction requires a speculator with weaver weights".to_string());
    }
    Ok(())
}

/// Checks `shape` against the draft block size and the weaver's depth, returning the number of draft rows it uses.
/// Pure so it can run at load time as well as on every decode.
fn validate_shape_bounds(
    shape: &DFlashTfmTreeShape,
    block_size: u32,
    weaver_max_depth: Option<u32>,
) -> Result<u32, String> {
    validate_tree_shape(shape)?;

    let dflash_depth = shape.dflash_depth_override.unwrap_or(block_size);
    if !(2..=block_size).contains(&dflash_depth) {
        return Err(format!("dflash depth {dflash_depth} is outside 2..={block_size}"));
    }

    match &shape.construction_method {
        DFlashTfmTreeConstructionMethod::Argmax | DFlashTfmTreeConstructionMethod::CandidateSelector => {
            if shape.tree_budget > dflash_depth {
                return Err(format!(
                    "argmax chain of {} nodes needs {} draft rows, dflash depth is {}",
                    shape.tree_budget,
                    shape.tree_budget - 1,
                    dflash_depth
                ));
            }
        },
        DFlashTfmTreeConstructionMethod::Weaver {
            ..
        } => {
            let weaver_max_depth =
                weaver_max_depth.ok_or("weaver tree construction requires a speculator with weaver weights")?;
            // `max_depth` counts the root; the weaver's `max_depth` counts edges.
            if shape.max_tree_depth < 2 || shape.max_tree_depth > weaver_max_depth + 1 {
                return Err(format!("tree max_depth {} is outside 2..={}", shape.max_tree_depth, weaver_max_depth + 1));
            }
            if shape.max_tree_depth > dflash_depth {
                return Err(format!(
                    "tree of max_depth {} needs {} draft rows, dflash depth is {}",
                    shape.max_tree_depth,
                    shape.max_tree_depth - 1,
                    dflash_depth
                ));
            }
        },
    }

    Ok(dflash_depth)
}

/// Tree budgets the adaptive depth controller may use, ascending and ending at the configured full budget.
#[cfg(test)]
fn depth_budget_ladder(
    shape: &DFlashTfmTreeShape,
    block_size: u32,
    weaver_max_depth: Option<u32>,
) -> Vec<u32> {
    depth_budget_ladder_capped(shape, block_size, weaver_max_depth, None)
}

/// Tree budgets the adaptive depth controller may use, optionally capped by `max_tokens_cap`
/// (e.g. `UZU_M4_SPEC_MAX_TOKENS=8` on `!supports_mxu` GPUs). When capped at `4..=8`, arms are
/// evenly spaced (`2, 4, 6, 8`) for quick EWMA convergence; uncapped budgets keep `[full/4, full/2, full]`.
fn depth_budget_ladder_capped(
    shape: &DFlashTfmTreeShape,
    block_size: u32,
    weaver_max_depth: Option<u32>,
    max_tokens_cap: Option<u32>,
) -> Vec<u32> {
    let full = max_tokens_cap.filter(|&cap| cap > 0).map_or(shape.tree_budget, |cap| shape.tree_budget.min(cap));
    let candidates: Vec<u32> = if max_tokens_cap.is_some_and(|cap| cap > 0) && (4..=8).contains(&full) {
        let mut steps: Vec<u32> = (2..full).step_by(2).collect();
        steps.push(full);
        steps
    } else {
        let mut steps = Vec::new();
        for candidate in [full / 4, full / 2, full] {
            let candidate = candidate.max(2);
            if steps.last().is_none_or(|&prev| candidate > prev) {
                steps.push(candidate);
            }
        }
        steps
    };
    let mut levels = Vec::new();
    for candidate in candidates {
        let reduced = DFlashTfmTreeShape {
            tree_budget: candidate,
            ..shape.clone()
        };
        let keeps_depth = !matches!(reduced.construction_method, DFlashTfmTreeConstructionMethod::Weaver { .. })
            || candidate >= reduced.max_tree_depth;
        if keeps_depth && validate_shape_bounds(&reduced, block_size, weaver_max_depth).is_ok() {
            levels.push(candidate);
        }
    }
    if levels.is_empty() {
        levels.push(shape.tree_budget);
    }
    levels
}

fn validate_candidate_selector_vocab(
    selector_vocab_size: u32,
    draft_vocab_size: u32,
) -> Result<(), String> {
    if selector_vocab_size != draft_vocab_size {
        return Err(format!(
            "candidate selector vocab_size {selector_vocab_size} does not match draft vocab size {draft_vocab_size}"
        ));
    }
    Ok(())
}

fn validate_candidate_selector_bounds(
    rank: u32,
    top_k: u32,
) -> Result<(), String> {
    if rank < 1 {
        return Err("rank must be at least 1".to_string());
    }
    if top_k < 1 {
        return Err("top_k must be at least 1".to_string());
    }
    if rank > 512 {
        return Err(format!("rank {rank} exceeds DFlashCandidateSelect threadgroup capacity 512"));
    }
    if top_k > 32 {
        return Err(format!("top_k {top_k} exceeds DFlashCandidateSelect threadgroup capacity 32"));
    }
    Ok(())
}

#[derive(Serialize, Deserialize, PartialEq, Debug, Clone)]
#[serde(tag = "type")]
pub enum DFlashTfmTreeConstructionMethod {
    Argmax,
    CandidateSelector,
    Weaver {
        rounds: u32,
        expand_per_round: u32,
        expand_width: u32,
        #[serde(default = "default_prune_sigma")]
        prune_sigma: Option<f32>,
    },
}

fn default_prune_sigma() -> Option<f32> {
    Some(1.5)
}

/// The target samples argmax(l / T + G) = argmax(l + T G): the draft sees the noise scaled by T, 1 if there is none,
/// and no noise for a greedy target.
fn draft_noise_scale(sampling_method: &SamplingMethod) -> f32 {
    match sampling_method {
        SamplingMethod::Greedy {
            ..
        } => 0.0,
        SamplingMethod::Stochastic {
            temperature: Some(temperature),
            ..
        } => *temperature,
        SamplingMethod::Stochastic {
            temperature: None,
            ..
        } => 1.0,
    }
}

#[derive(Serialize, Deserialize, PartialEq, Debug, Clone)]
pub struct DFlashTfmTreeShape {
    pub tree_budget: u32,
    pub max_tree_depth: u32,
    pub dflash_depth_override: Option<u32>,
    pub construction_method: DFlashTfmTreeConstructionMethod,
}

pub struct TreeProposal<B: Backend> {
    pub topology: BatchTopology<B>,
    pub token_ids: B::GlobalGpuBuffer,
    /// Present iff sampling is stochastic.
    pub seeds: Option<B::GlobalGpuBuffer>,
}

/// A draft whose tree is still to be proposed.
pub struct TreeDraft<B: Backend> {
    dflash_output: DFlashOutput<B>,
    dflash_depth: u32,
    root_position: u32,
    candidates: Option<WeaverCandidates<B>>,
    source: Option<ProposalSource<B>>,
}

impl<B: Backend> TreeDraft<B> {
    pub async fn guess(
        &self,
        context: &B::Context,
        root: u32,
        budget: usize,
    ) -> Result<Option<(Vec<u32>, Vec<i32>)>, B::Error> {
        let Some(candidates) = &self.candidates else {
            return Ok(None);
        };
        candidates.guess(context, root, budget).await.map(Some)
    }
}

enum ProposalSource<B: Backend> {
    Argmax {
        sampled: B::GlobalGpuBuffer,
        chain_length: u32,
    },
    Weaver {
        tree: EncodedWeaverTree<B>,
        tree_slot_count: u32,
        frontier_capacity: u32,
    },
}

struct DFlashCandidateSelector<B: Backend> {
    hidden_projection: Box<dyn Linear<B>>,
    predecessor_codebook: B::GlobalGpuBuffer,
    successor_codebook: B::GlobalGpuBuffer,
    top_k_kernel: <B::Kernels as Kernels>::RadixTopKSmall,
    rank: u32,
    top_k: u32,
    vocab_size: u32,
    model_dim: u32,
}

pub struct DFlashTfmSpeculator<B: Backend> {
    context: Arc<B::Context>,
    dflash: DFlash<B>,
    weaver: Option<Weaver<B>>,
    confidence_head: Option<ConfidenceHead<B>>,
    candidate_selector: Option<DFlashCandidateSelector<B>>,
    sampling: Sampling<B>,
    linearize_chain: [<B::Kernels as Kernels>::LinearizeChainKernel; 2],
    linearize_tree: [<B::Kernels as Kernels>::LinearizeTreeKernel; 2],
    shape: DFlashTfmTreeShape,
    /// Ascending tree budgets the depth controller may pick from; the last is `shape.tree_budget`.
    depth_budgets: Vec<u32>,
}

pub struct ResolvedDFlashTfmSpeculator {
    model_path: PathBuf,
    config: DFlashSpeculatorConfig,
    shape: DFlashTfmTreeShape,
}

impl ResolvedDFlashTfmSpeculator {
    pub fn hidden_feature_indices(&self) -> &[u32] {
        &self.config.draft_config.target_layer_ids
    }

    pub fn tree_budget(&self) -> u32 {
        self.shape.tree_budget
    }
}

impl<B: Backend> DFlashTfmSpeculator<B> {
    /// Resolves the speculator before loading its weights. `UZU_TFM_SHAPE` can supply the shape as JSON
    /// or disable speculation with `null`. When unset, the device entry in `shapes.json` takes priority over `default`.
    pub async fn resolve(
        model_path: &Path,
        context: &B::Context,
    ) -> Result<Option<ResolvedDFlashTfmSpeculator>, DFlashSpeculatorLoadError<B>> {
        let shape = if let Some(value) = std::env::var_os("UZU_TFM_SHAPE") {
            serde_json::from_slice(value.as_encoded_bytes()).map_err(DFlashSpeculatorLoadError::InvalidShapeOverride)?
        } else {
            let mut shapes: HashMap<String, DFlashTfmTreeShape> =
                serde_json::from_slice(&file::read(model_path.join("shapes.json")).await?)?;
            context.device_name().and_then(|device| shapes.remove(device)).or_else(|| shapes.remove("default"))
        };
        let Some(shape) = shape else {
            return Ok(None);
        };

        let config = match serde_json::from_slice(&file::read(model_path.join("config.json")).await?)? {
            AnySpeculatorConfig::DFlashSpeculatorConfig(config) => config,
            AnySpeculatorConfig::DFlareSpeculatorConfig(_) => {
                return Err(DFlashSpeculatorLoadError::UnsupportedSpeculator("DFlare speculator".to_string()));
            },
            AnySpeculatorConfig::MtpSpeculatorConfig(_) => {
                return Err(DFlashSpeculatorLoadError::UnsupportedSpeculator(
                    "Mtp speculator via DFlashTfm loader".to_string(),
                ));
            },
        };
        validate_tree_shape(&shape).map_err(DFlashSpeculatorLoadError::InvalidTreeShape)?;

        Ok(Some(ResolvedDFlashTfmSpeculator {
            model_path: model_path.to_path_buf(),
            config,
            shape,
        }))
    }

    pub async fn load(
        resolved: ResolvedDFlashTfmSpeculator,
        target_embedding: &Embedding<B>,
        context: Arc<B::Context>,
    ) -> Result<Self, DFlashSpeculatorLoadError<B>> {
        let ResolvedDFlashTfmSpeculator {
            model_path,
            config,
            shape,
        } = resolved;

        let weight_loader = ParameterLoader::new(model_path.join("model.safetensors"), &*context).await?;
        let speculator_tree = weight_loader.tree();
        let speculator =
            Self::load_from_tree(config, shape, &speculator_tree, target_embedding, context.clone()).await?;
        weight_loader.assert_all_tensors_read()?;
        Ok(speculator)
    }

    pub async fn load_from_tree(
        config: DFlashSpeculatorConfig,
        shape: DFlashTfmTreeShape,
        speculator_tree: &crate::safetensors::ParameterTree<'_, B>,
        target_embedding: &Embedding<B>,
        context: Arc<B::Context>,
    ) -> Result<Self, DFlashSpeculatorLoadError<B>> {
        let data_type = DataType::BF16;

        let draft_vocab_size = config.draft_config.vocab_size;

        let dflash = DFlash::new(
            data_type,
            &config.draft_config,
            target_embedding.readout_input_hadamard_factors(),
            &speculator_tree.subtree("draft_model"),
            &*context,
        )
        .await?;
        let weaver = match &config.adapter_config {
            Some(AnyDraftAdapterConfig::WeaverConfig(weaver_config)) => Some(
                Weaver::new(
                    draft_vocab_size,
                    weaver_config,
                    target_embedding.readout_input_hadamard_factors(),
                    &speculator_tree.subtree("adapter"),
                    &*context,
                )
                .await?,
            ),
            Some(AnyDraftAdapterConfig::DSparkConfig(_)) => {
                return Err(DFlashSpeculatorLoadError::UnsupportedSpeculator("DSpark adapter".to_string()));
            },
            None => None,
        };
        validate_shape_components(&shape, weaver.is_some()).map_err(DFlashSpeculatorLoadError::InvalidTreeShape)?;
        validate_shape_bounds(&shape, dflash.block_size(), weaver.as_ref().map(Weaver::max_depth))
            .map_err(DFlashSpeculatorLoadError::InvalidTreeShape)?;
        let confidence_head = match &config.confidence_head_config {
            Some(head_config) => Some(
                ConfidenceHead::new(
                    head_config,
                    &speculator_tree.subtree("confidence_head"),
                    target_embedding,
                    weaver.as_ref().map_or(0, Weaver::max_depth),
                    &*context,
                )
                .await?,
            ),
            None => None,
        };

        let candidate_selector = match &config.candidate_selector_config {
            Some(sel) => {
                validate_candidate_selector_bounds(sel.rank, sel.top_k)
                    .map_err(DFlashSpeculatorLoadError::InvalidCandidateSelector)?;
                validate_candidate_selector_vocab(sel.vocab_size, draft_vocab_size)
                    .map_err(DFlashSpeculatorLoadError::InvalidCandidateSelector)?;
                let sel_tree = speculator_tree.subtree("candidate_selector");
                let hidden_projection = <dyn Linear<B>>::new(
                    config.draft_config.model_dim,
                    sel.rank,
                    data_type,
                    false,
                    &sel_tree.subtree("hidden_projection"),
                    &*context,
                )
                .await?;
                let predecessor_codebook =
                    sel_tree.read_buffer("predecessor_codebook", &[sel.vocab_size, sel.rank], data_type).await?;
                let successor_codebook =
                    sel_tree.read_buffer("successor_codebook", &[sel.vocab_size, sel.rank], data_type).await?;
                let top_k_kernel = <B::Kernels as Kernels>::RadixTopKSmall::new(&*context)
                    .map_err(DFlashSpeculatorLoadError::Backend)?;
                Some(DFlashCandidateSelector {
                    hidden_projection,
                    predecessor_codebook,
                    successor_codebook,
                    top_k_kernel,
                    rank: sel.rank,
                    top_k: sel.top_k,
                    vocab_size: sel.vocab_size,
                    model_dim: config.draft_config.model_dim,
                })
            },
            None => None,
        };

        let sampling = Sampling::new(draft_vocab_size, data_type);

        let linearize_chain = [
            <B::Kernels as Kernels>::LinearizeChainKernel::new(&*context, false)
                .map_err(DFlashSpeculatorLoadError::Backend)?,
            <B::Kernels as Kernels>::LinearizeChainKernel::new(&*context, true)
                .map_err(DFlashSpeculatorLoadError::Backend)?,
        ];
        let tree_and_frontier_slots = match &shape.construction_method {
            DFlashTfmTreeConstructionMethod::Weaver {
                rounds,
                expand_per_round,
                expand_width,
                ..
            } => (1 + rounds.saturating_sub(1) * expand_per_round) * (1 + expand_width),
            DFlashTfmTreeConstructionMethod::Argmax | DFlashTfmTreeConstructionMethod::CandidateSelector => 0,
        };
        let slots_per_thread = tree_and_frontier_slots.div_ceil(256).max(1);
        let linearize_tree = [
            <B::Kernels as Kernels>::LinearizeTreeKernel::new(&*context, false, slots_per_thread)
                .map_err(DFlashSpeculatorLoadError::Backend)?,
            <B::Kernels as Kernels>::LinearizeTreeKernel::new(&*context, true, slots_per_thread)
                .map_err(DFlashSpeculatorLoadError::Backend)?,
        ];

        let m4_cap = crate::engine::spec_depth_config::m4_spec_max_tokens_for(context.supports_mxu());
        let depth_budgets =
            depth_budget_ladder_capped(&shape, dflash.block_size(), weaver.as_ref().map(Weaver::max_depth), m4_cap);
        eprintln!(
            "[spec-depth] DFlash depth arms (supports_mxu={}, cap={m4_cap:?}): plain + {depth_budgets:?}",
            context.supports_mxu()
        );

        Ok(Self {
            context,
            dflash,
            weaver,
            confidence_head,
            candidate_selector,
            sampling,
            linearize_chain,
            linearize_tree,
            shape,
            depth_budgets,
        })
    }

    pub fn max_context_length(&self) -> u32 {
        self.dflash.max_context_length()
    }

    pub fn empty_state(
        &self,
        context_capacity: u32,
    ) -> Result<DFlashState<B>, B::Error> {
        self.dflash.empty_state(context_capacity, &self.context)
    }

    pub fn encode_accept(
        &self,
        state: &mut DFlashState<B>,
        target_features: &[B::ScratchBuffer],
        accepted_indices: &[u32],
        prefill_end: Option<u32>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), DFlashTreeError<B>> {
        self.dflash
            .encode_accept(target_features, accepted_indices, prefill_end, state, command_buffer)
            .map_err(DFlashTreeError::DFlash)
    }

    /// The speculator's configured native tree budget before any M4 roofline cap.
    pub fn native_tree_budget(&self) -> u32 {
        self.shape.tree_budget
    }

    /// Number of arms for the adaptive depth controller: arm 0 is plain decode, arms `1..` are the tree at the
    /// budgets of the ladder (the last arm is the configured full shape).
    pub fn depth_arm_count(&self) -> usize {
        1 + self.depth_budgets.len()
    }

    /// The shape for depth-controller `arm`: `None` for arm 0 (plain decode) and out-of-range arms, the same shape
    /// as [`Self::make_shape`] for the top arm, a smaller `tree_budget` for the arms below it.
    pub fn make_shape_at(
        &self,
        remaining_context: Option<u32>,
        arm: usize,
    ) -> Option<DFlashTfmTreeShape> {
        let budget = *self.depth_budgets.get(arm.checked_sub(1)?)?;
        let mut shape = self.make_shape(remaining_context)?;
        shape.tree_budget = budget;
        Some(shape)
    }

    pub fn make_shape(
        &self,
        remaining_context: Option<u32>,
    ) -> Option<DFlashTfmTreeShape> {
        let draft_depth = self.shape.dflash_depth_override.unwrap_or(self.dflash.block_size());
        if remaining_context.is_some_and(|remaining| remaining < draft_depth.max(2)) {
            return None;
        }

        let mut shape = self.shape.clone();
        if let Some(remaining) = remaining_context {
            shape.max_tree_depth = shape.max_tree_depth.min(remaining);
            if let DFlashTfmTreeConstructionMethod::Weaver {
                rounds,
                ..
            } = &mut shape.construction_method
            {
                *rounds = (*rounds).min(remaining);
            }
        }
        Some(shape)
    }

    /// The number of draft rows a tree of `shape` is built from, or why it can't be built.
    fn dflash_depth(
        &self,
        shape: &DFlashTfmTreeShape,
    ) -> Result<u32, DFlashTreeError<B>> {
        validate_shape_bounds(shape, self.dflash.block_size(), self.weaver.as_ref().map(Weaver::max_depth))
            .map_err(DFlashTreeError::InvalidTreeShape)
    }

    /// Encodes the draft that [`Self::propose_tree`] builds a tree of `shape` from.
    pub fn encode_draft(
        &self,
        state: &mut DFlashState<B>,
        target_output_token: impl BufferRef<Backend = B>,
        target_embedding: &Embedding<B>,
        shape: &DFlashTfmTreeShape,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<TreeDraft<B>, DFlashTreeError<B>> {
        let dflash_depth = self.dflash_depth(shape)?;
        let root_position = state.context_length();
        let dflash_output =
            self.dflash.encode_draft(target_embedding, target_output_token, dflash_depth, state, command_buffer)?;
        let candidates = self
            .weaver
            .as_ref()
            .filter(|_| matches!(shape.construction_method, DFlashTfmTreeConstructionMethod::Weaver { .. }))
            .map(|weaver| weaver.encode_candidates(&dflash_output.logits, dflash_depth - 1, command_buffer))
            .transpose()?;

        Ok(TreeDraft {
            dflash_output,
            dflash_depth,
            root_position,
            candidates,
            source: None,
        })
    }

    fn encode_proposal(
        &self,
        draft: &TreeDraft<B>,
        target_output_norm: impl BufferRef<Backend = B>,
        target_output_token: impl BufferRef<Backend = B, Buffer = B::GlobalGpuBuffer>,
        target_embedding: &Embedding<B>,
        shape: &DFlashTfmTreeShape,
        sampling_method: &SamplingMethod,
        prng: &PRng,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<ProposalSource<B>, DFlashTreeError<B>> {
        let TreeDraft {
            dflash_output,
            dflash_depth,
            root_position,
            candidates,
            ..
        } = draft;

        let source = match &shape.construction_method {
            DFlashTfmTreeConstructionMethod::CandidateSelector => {
                let chain_length = shape.tree_budget - 1;
                if let Some(sel) = &self.candidate_selector
                    && matches!(sampling_method, SamplingMethod::Greedy { .. })
                {
                    let row_bytes = size_for_shape(&[sel.model_dim], DataType::BF16);
                    let hidden_bytes = chain_length as usize * row_bytes;
                    let mut lookahead_hidden =
                        command_buffer.allocate_scratch(hidden_bytes).map_err(DFlashTreeError::Backend)?;
                    command_buffer.encode_copy(
                        dflash_output.draft_hidden.subrange(row_bytes..row_bytes + hidden_bytes),
                        &mut lookahead_hidden,
                    );
                    let h_proj = sel.hidden_projection.encode(lookahead_hidden, chain_length, command_buffer)?;
                    let mut cand_ids = command_buffer
                        .allocate_scratch_for_shape(&[chain_length, sel.top_k], DataType::U32)
                        .map_err(DFlashTreeError::Backend)?;
                    let mut cand_scores = command_buffer
                        .allocate_scratch_for_shape(&[chain_length, sel.top_k], DataType::F32)
                        .map_err(DFlashTreeError::Backend)?;
                    sel.top_k_kernel
                        .encode(
                            &dflash_output.logits,
                            &mut cand_ids,
                            &mut cand_scores,
                            chain_length,
                            sel.vocab_size,
                            sel.top_k,
                            true,
                            command_buffer,
                        )
                        .map_err(DFlashTreeError::Backend)?;
                    let mut sampled = self
                        .context
                        .create_buffer_gpu(chain_length as usize * size_of::<u32>())
                        .map_err(DFlashTreeError::Backend)?;
                    let ran = sel
                        .top_k_kernel
                        .encode_dflash_candidate_select(
                            &cand_ids,
                            &cand_scores,
                            &h_proj,
                            &sel.predecessor_codebook,
                            &sel.successor_codebook,
                            target_output_token,
                            &mut sampled,
                            chain_length,
                            sel.top_k,
                            sel.rank,
                            command_buffer,
                        )
                        .map_err(DFlashTreeError::Backend)?;
                    if ran {
                        ProposalSource::Argmax {
                            sampled,
                            chain_length,
                        }
                    } else {
                        let batch_topology = BatchTopology::flat(chain_length);
                        let sampled = self
                            .sampling
                            .encode(
                                &dflash_output.logits,
                                None::<&B::ConstantBuffer>,
                                None::<&B::ConstantBuffer>,
                                None::<&B::GlobalGpuBuffer>,
                                None::<&B::ConstantBuffer>,
                                &batch_topology,
                                (0..chain_length).into(),
                                &SamplingMethod::Greedy {
                                    temperature: None,
                                    top_k: None,
                                    top_p: None,
                                    min_p: None,
                                    repetition_penalty: None,
                                    suffix_repetition_length: None,
                                    presence_penalty: None,
                                    frequency_penalty: None,
                                },
                                command_buffer,
                            )
                            .map_err(DFlashTreeError::Backend)?;
                        ProposalSource::Argmax {
                            sampled,
                            chain_length,
                        }
                    }
                } else {
                    let batch_topology = BatchTopology::flat(chain_length);
                    let sampled = self
                        .sampling
                        .encode(
                            &dflash_output.logits,
                            None::<&B::ConstantBuffer>,
                            None::<&B::ConstantBuffer>,
                            None::<&B::GlobalGpuBuffer>,
                            None::<&B::ConstantBuffer>,
                            &batch_topology,
                            (0..chain_length).into(),
                            &SamplingMethod::Greedy {
                                temperature: None,
                                top_k: None,
                                top_p: None,
                                min_p: None,
                                repetition_penalty: None,
                                suffix_repetition_length: None,
                                presence_penalty: None,
                                frequency_penalty: None,
                            },
                            command_buffer,
                        )
                        .map_err(DFlashTreeError::Backend)?;
                    ProposalSource::Argmax {
                        sampled,
                        chain_length,
                    }
                }
            },
            DFlashTfmTreeConstructionMethod::Argmax => {
                let chain_length = shape.tree_budget - 1;
                let batch_topology = BatchTopology::flat(chain_length);
                let sampled = self
                    .sampling
                    .encode(
                        &dflash_output.logits,
                        None::<&B::ConstantBuffer>,
                        None::<&B::ConstantBuffer>,
                        None::<&B::GlobalGpuBuffer>,
                        None::<&B::ConstantBuffer>,
                        &batch_topology,
                        (0..chain_length).into(),
                        &SamplingMethod::Greedy {
                            temperature: None,
                            top_k: None,
                            top_p: None,
                            min_p: None,
                            repetition_penalty: None,
                            suffix_repetition_length: None,
                            presence_penalty: None,
                            frequency_penalty: None,
                        },
                        command_buffer,
                    )
                    .map_err(DFlashTreeError::Backend)?;
                ProposalSource::Argmax {
                    sampled,
                    chain_length,
                }
            },
            DFlashTfmTreeConstructionMethod::Weaver {
                rounds,
                expand_per_round,
                expand_width,
                prune_sigma,
            } => {
                let weaver = self.weaver.as_ref().ok_or_else(|| {
                    DFlashTreeError::InvalidTreeShape(
                        "weaver tree construction requires a speculator with weaver weights".to_string(),
                    )
                })?;
                let depth_seeds = (0..weaver.max_depth())
                    .map(|depth| prng.derive(*root_position as u64 + depth as u64))
                    .collect::<Box<[u64]>>();
                let (head, prune_sigma) = match sampling_method {
                    SamplingMethod::Greedy {
                        ..
                    } => (None, None),
                    SamplingMethod::Stochastic {
                        ..
                    } => match &self.confidence_head {
                        Some(head) => (Some(head), None),
                        None => (None, *prune_sigma),
                    },
                };
                let noise_scale = draft_noise_scale(sampling_method);
                let weaver_shape = WeaverTreeShape {
                    tree_budget: shape.tree_budget,
                    max_depth: shape.max_tree_depth,
                    dflash_depth: *dflash_depth,
                    rounds: *rounds,
                    expand_per_round: *expand_per_round,
                    expand_width: *expand_width,
                    noise_scale,
                    prune_noise_scale: prune_sigma.map(|sigma| noise_scale / sigma),
                };
                let tree_slot_count = weaver_shape.slot_count();
                let frontier_capacity = tree_slot_count * weaver_shape.expand_width;
                let tree = weaver.encode_tree(
                    target_output_norm,
                    &dflash_output.draft_hidden,
                    target_embedding,
                    candidates.as_ref().ok_or_else(|| {
                        DFlashTreeError::InvalidTreeShape("weaver drafts were not ranked".to_string())
                    })?,
                    &depth_seeds,
                    target_output_token,
                    weaver_shape,
                    head,
                    command_buffer,
                )?;
                ProposalSource::Weaver {
                    tree,
                    tree_slot_count,
                    frontier_capacity,
                }
            },
        };

        Ok(source)
    }

    /// Encodes the tree of `shape` over `draft`, which [`Self::encode_draft`] encoded for the same shape.
    pub fn propose_tree(
        &self,
        draft: &mut TreeDraft<B>,
        target_output_norm: impl BufferRef<Backend = B>,
        target_output_token: impl BufferRef<Backend = B, Buffer = B::GlobalGpuBuffer>,
        target_embedding: &Embedding<B>,
        shape: DFlashTfmTreeShape,
        sampling_method: &SamplingMethod,
        prng: &PRng,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<TreeProposal<B>, DFlashTreeError<B>> {
        let source = self.encode_proposal(
            draft,
            target_output_norm,
            target_output_token,
            target_embedding,
            &shape,
            sampling_method,
            prng,
            command_buffer,
        )?;
        let root_position = draft.root_position;

        let budget = shape.tree_budget;
        let context = &*self.context;
        let word_bytes = size_of::<u32>();
        let mut nodes =
            context.create_buffer_gpu(budget as usize * size_of::<GpuTrieNode>()).map_err(DFlashTreeError::Backend)?;
        let mut token_ids =
            context.create_buffer_gpu(budget as usize * word_bytes).map_err(DFlashTreeError::Backend)?;
        let with_seeds = matches!(sampling_method, SamplingMethod::Stochastic { .. });
        let mut seeds = if with_seeds {
            Some(context.create_buffer_gpu(budget as usize * size_of::<u64>()).map_err(DFlashTreeError::Backend)?)
        } else {
            None
        };

        let prng_seed = prng.seed();
        match &source {
            ProposalSource::Argmax {
                sampled,
                chain_length,
            } => {
                self.linearize_chain[usize::from(with_seeds)].encode(
                    sampled,
                    target_output_token,
                    &mut nodes,
                    &mut token_ids,
                    seeds.as_mut(),
                    *chain_length,
                    budget,
                    prng_seed,
                    root_position,
                    command_buffer,
                );
            },
            ProposalSource::Weaver {
                tree,
                tree_slot_count,
                frontier_capacity,
            } => {
                // The linearize kernel's scratch: one selection-state word per
                // weaver slot, then the DFS emission stack.
                let total_slots = (*tree_slot_count + *frontier_capacity) as usize;
                let mut stack = command_buffer
                    .allocate_scratch((total_slots + 3 * (shape.max_tree_depth as usize + 2)) * word_bytes)
                    .map_err(DFlashTreeError::Backend)?;
                self.linearize_tree[usize::from(with_seeds)].encode(
                    tree.packed_tree(),
                    tree.frontier(),
                    &mut nodes,
                    &mut token_ids,
                    seeds.as_mut(),
                    &mut stack,
                    *tree_slot_count,
                    *frontier_capacity,
                    budget,
                    prng_seed,
                    root_position,
                    command_buffer,
                );
            },
        }

        let is_flat = matches!(source, ProposalSource::Argmax { .. });
        draft.source = Some(source);

        Ok(TreeProposal {
            topology: BatchTopology::trie(nodes, budget, is_flat),
            token_ids,
            seeds,
        })
    }
}

#[cfg(test)]
#[path = "../../unit/speculators/dflash_tfm_test.rs"]
mod tests;
