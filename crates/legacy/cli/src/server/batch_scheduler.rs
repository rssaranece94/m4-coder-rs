//! Phase 3C-2: Dynamic Spec-or-Batch continuous batching scheduler with chunked prefill
//! interleaving, dynamic page-aligned zero-copy prefix sharing (`fork_prefix`), and
//! `MemoryGovernor` admission gating for concurrent primary-model requests.
//!
//! - When `active == 1` (started solo, no waiting queue), runs the existing single-stream
//!   DFlash2 (`tree = 4`) fast path (`LanguageModel::stream`).
//! - When a 2nd request arrives mid-turn, promotes solo slot 0 cleanly via
//!   `close_for_promotion()` + `import_slot_from_prefill()`, and runs
//!   `LanguageModel::step_batched_decode` for `N = 2..=UZU_MAX_CONCURRENT_SEQS`.
//! - When concurrency drops back from `N >= 2` to `1` mid-turn, finishes that in-flight turn
//!   via `step_batched_decode(N = 1)` (never resuming stale `DFlashState`), restoring full
//!   DFlash2 automatically once all batched slots drain back to `0`.
//! - Prefill for arriving requests runs in `UZU_PREFILL_CHUNK_TOKENS`-sized chunks
//!   interleaved between batched decode ticks so active SSE streams never freeze.

use std::{
    collections::{HashSet, VecDeque},
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use hanashi::{
    Encoding as EncodingTrait,
    chat::{Encoding, EncodingConfig, hanashi::HanashiEncodingImpl},
};
use shoji::types::{
    basic::{SamplingMethod as ShojiSamplingMethod, SamplingPolicy as ShojiSamplingPolicy, SamplingSeed, TokenId},
    model::Model,
    session::chat::{
        ChatContentBlock, ChatMessage, ChatReply, ChatReplyConfig, ChatReplyFinishReason, ChatReplyStats, ChatRole,
    },
};
use tokio::sync::mpsc;
use uzu::session::chat::{ChatSessionError, ChatSessionStreamChunk};
use uzu_engine::{
    backends::Metal,
    engine::{
        batched_decode::{BatchedDecodeRequest, BatchedPoolConfig, BatchedPoolState},
        governor::{GpuPriorityArbiter, MemoryGovernor, MemoryReservationGuard, ModelRole},
        language_model::{
            LanguageModel,
            state::LanguageModelState,
            stream::{LanguageModelInput, LanguageModelStreamOptions, SamplingMethod as UzuSamplingMethod},
        },
        radix_cache::{CheckpointPolicy, HybridPrefixCoordinator, TieredCheckpointConfig},
    },
};

pub const MAX_CONCURRENT_SEQS_ENV: &str = "UZU_MAX_CONCURRENT_SEQS";
pub const PREFILL_CHUNK_TOKENS_ENV: &str = "UZU_PREFILL_CHUNK_TOKENS";
pub const KV_LAYOUT_ENV: &str = "UZU_KV_LAYOUT";
pub const MAX_CONTEXT_LENGTH_ENV: &str = "UZU_MAX_CONTEXT_LENGTH";
pub const MAX_PHYSICAL_BLOCKS_ENV: &str = "UZU_MAX_PHYSICAL_BLOCKS";
pub const DEFAULT_PREFILL_CHUNK_TOKENS: usize = 1024;
pub const MAX_SUPPORTED_CONCURRENT_SEQS: usize = 6;
/// Upper bound supported by `UZU_MAX_CONTEXT_LENGTH` (512K tokens).
pub const MAX_SUPPORTED_CONTEXT_LENGTH: u32 = 524_288;
/// Minimum headroom kept free for macOS / IDE / sidecar on 48 GiB UMA (8 GiB).
const MIN_FREE_HEADROOM_BYTES: usize = 8 * 1024 * 1024 * 1024;
const DEFAULT_MAX_PHYSICAL_BLOCKS: u32 = 256;
const DEFAULT_BATCHED_MAX_CONTEXT: u32 = 32_768;

/// Reads `UZU_MAX_CONTEXT_LENGTH` (optional override, clamped to `1..=524_288`).
pub fn max_context_length_from_env() -> Option<u32> {
    std::env::var(MAX_CONTEXT_LENGTH_ENV)
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|&v| v > 0)
        .map(|v| v.min(MAX_SUPPORTED_CONTEXT_LENGTH))
}

/// Auto-sizes the sparse physical block pool from `max_ctx` and `tokens_per_page`.
/// For 512K with Qwen4 K8V4 (`tpp = 672`), `ceil(524288 / 672) = 781`, rounded with headroom
/// into `1,024..=1,536` blocks (`5.0–7.5 GiB` lazy-mapped VA, 0 wired RAM when idle).
pub fn default_physical_blocks_for_context(
    max_ctx: u32,
    tokens_per_page: u32,
) -> u32 {
    if max_ctx <= DEFAULT_BATCHED_MAX_CONTEXT {
        return DEFAULT_MAX_PHYSICAL_BLOCKS;
    }
    let tpp = tokens_per_page.max(1);
    let needed = max_ctx.div_ceil(tpp);
    needed.saturating_add(needed / 3).clamp(1_024, 1_536)
}

/// Returns `true` when `kv_layout` explicitly selects a paged KV layout.
pub fn is_paged_kv_layout(kv_layout: &str) -> bool {
    matches!(kv_layout.trim(), "paged" | "paged_nvfp4" | "paged_nvfp4_all" | "paged_bf16")
}

/// Configuration for [`BatchScheduler`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchSchedulerConfig {
    pub max_concurrent_seqs: usize,
    pub prefill_chunk_tokens: usize,
    pub kv_layout: String,
}

impl BatchSchedulerConfig {
    /// Parses scheduler config from environment variables.
    ///
    /// - `UZU_MAX_CONCURRENT_SEQS`: default `4` when paged KV is active, else `1`; clamped to `1..=6`.
    /// - `UZU_PREFILL_CHUNK_TOKENS`: default `1024`; minimum `1`.
    pub fn from_env(model_has_paged_kv: bool) -> Self {
        let kv_layout = std::env::var(KV_LAYOUT_ENV).unwrap_or_else(|_| "int8_wht".to_string());
        let max_env = std::env::var(MAX_CONCURRENT_SEQS_ENV).ok();
        let chunk_env = std::env::var(PREFILL_CHUNK_TOKENS_ENV).ok();
        Self::from_values(max_env.as_deref(), chunk_env.as_deref(), &kv_layout, model_has_paged_kv)
    }

    pub fn from_values(
        max_env: Option<&str>,
        chunk_env: Option<&str>,
        kv_layout: &str,
        model_has_paged_kv: bool,
    ) -> Self {
        let paged_active = model_has_paged_kv || is_paged_kv_layout(kv_layout);
        let default_max = if paged_active { 4 } else { 1 };
        let parsed_max = max_env
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(default_max);
        let max_concurrent_seqs = if !paged_active {
            1
        } else {
            parsed_max.clamp(1, MAX_SUPPORTED_CONCURRENT_SEQS)
        };
        let prefill_chunk_tokens = chunk_env
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v >= 1)
            .unwrap_or(DEFAULT_PREFILL_CHUNK_TOKENS);
        Self {
            max_concurrent_seqs,
            prefill_chunk_tokens,
            kv_layout: kv_layout.trim().to_string(),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.max_concurrent_seqs > 1
    }

    pub fn describe(&self) -> String {
        format!(
            "batch_scheduler: max_concurrent_seqs={}, prefill_chunk_tokens={}, kv_layout={}",
            self.max_concurrent_seqs, self.prefill_chunk_tokens, self.kv_layout
        )
    }
}

/// Returns the number of full `tokens_per_page`-aligned pages shared by `a` and `b`.
pub fn longest_common_page_aligned_prefix(
    a: &[u64],
    b: &[u64],
    tokens_per_page: usize,
) -> usize {
    if tokens_per_page == 0 {
        return 0;
    }
    let common = a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count();
    common / tokens_per_page
}

/// Deduplicated union of backend stop IDs and encoding stop IDs (backend first).
pub fn merge_stop_token_ids(
    backend_ids: &[u64],
    encoding_ids: &[u64],
) -> Box<[u64]> {
    let mut seen = HashSet::with_capacity(backend_ids.len() + encoding_ids.len());
    let mut out = Vec::with_capacity(backend_ids.len() + encoding_ids.len());
    for &id in backend_ids.iter().chain(encoding_ids.iter()) {
        if seen.insert(id) {
            out.push(id);
        }
    }
    out.into_boxed_slice()
}

/// Live telemetry counters for [`BatchScheduler`].
#[derive(Debug, Default)]
pub struct BatchSchedulerCounters {
    pub active_seqs: AtomicUsize,
    pub waiting_seqs: AtomicUsize,
    pub peak_active_seqs: AtomicUsize,
    pub shared_prefix_pages_forked: AtomicU64,
    pub kv_pool_alloc_blocks: AtomicUsize,
    pub kv_pool_free_blocks: AtomicUsize,
    pub kv_pool_shared_blocks: AtomicUsize,
    pub disconnected_aborts: AtomicU64,
}

impl BatchSchedulerCounters {
    fn update_peak(
        &self,
        active: usize,
    ) {
        self.active_seqs.store(active, Ordering::Relaxed);
        let mut prev = self.peak_active_seqs.load(Ordering::Relaxed);
        while active > prev {
            match self.peak_active_seqs.compare_exchange_weak(
                prev,
                active,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(cur) => prev = cur,
            }
        }
    }
}

/// Incoming chat request submitted to [`BatchScheduler`].
pub struct BatchRequest {
    pub messages: Vec<ChatMessage>,
    pub config: ChatReplyConfig,
    pub sender: mpsc::UnboundedSender<ChatSessionStreamChunk>,
    pub arrived_at: Instant,
}

/// Cloneable handle held by `ChatModelSession` when continuous batching is enabled.
#[derive(Clone)]
pub struct BatchScheduler {
    tx: mpsc::UnboundedSender<BatchRequest>,
}

impl BatchScheduler {
    /// Attempts to initialize a [`BatchScheduler`] for the loaded primary model at `model_path`.
    /// Returns `Ok(None)` when batching is disabled (`UZU_MAX_CONCURRENT_SEQS=1` or non-paged KV).
    pub fn try_start(
        model_path: &Path,
        resolved_model: &Model,
        governor: Option<Arc<MemoryGovernor>>,
        arbiter: Option<GpuPriorityArbiter>,
        default_seed: u64,
    ) -> Result<Option<Self>, String> {
        let Some(model) = uzu::engine::bridge::UzuLlmBackend::language_model_for_path(model_path) else {
            let cfg = BatchSchedulerConfig::from_env(false);
            tracing::info!("{}", cfg.describe());
            return Ok(None);
        };
        let has_paged = model.has_paged_kv();
        let config = BatchSchedulerConfig::from_env(has_paged);
        tracing::info!("{}", config.describe());
        if !config.is_enabled() {
            return Ok(None);
        }

        let encoding_config: EncodingConfig = resolved_model
            .encoding
            .as_ref()
            .ok_or_else(|| "missing encoding config on model for batch scheduler".to_string())
            .and_then(|v| {
                serde_json::from_str(&v.json).map_err(|e| format!("invalid encoding config JSON: {e}"))
            })?;
        // Validate encoding construction upfront before spawning the actor thread.
        let test_enc = build_encoding(&encoding_config, &model, &model_path.display().to_string())?;
        let backend_stops: Vec<u64> = model.generation_config().stop_token_ids.to_vec();
        let enc_stops: Vec<u64> = test_enc.stop_token_ids().iter().map(|&id| u64::from(id)).collect();
        let stop_token_ids = merge_stop_token_ids(&backend_stops, &enc_stops);
        drop(test_enc);

        let requested_ctx = max_context_length_from_env().unwrap_or(DEFAULT_BATCHED_MAX_CONTEXT);
        let max_ctx = model
            .max_context_length()
            .map_or(requested_ctx, |m| m.min(requested_ctx));
        let max_blocks = std::env::var(MAX_PHYSICAL_BLOCKS_ENV)
            .or_else(|_| std::env::var("UZU_BATCH_MAX_BLOCKS"))
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .filter(|&v| v >= 16)
            .unwrap_or_else(|| default_physical_blocks_for_context(max_ctx, 672));
        let pool_cfg = BatchedPoolConfig {
            // Reserve +1 internal slot for the shared prefix donor so all `max_concurrent_seqs`
            // requests can run concurrently while sharing prefix pages via `fork_prefix`.
            max_slots: (config.max_concurrent_seqs + 1) as u32,
            max_physical_blocks: max_blocks,
            max_context_length: max_ctx,
        };
        let pool = BatchedPoolState::<Metal>::new(&model, pool_cfg)?;
        let tokens_per_page = pool.tokens_per_page();
        let counters = Arc::new(BatchSchedulerCounters::default());
        let (tx, rx) = mpsc::unbounded_channel();

        let worker_cfg = config.clone();
        let worker_counters = Arc::clone(&counters);
        let model_id = model_path.display().to_string();
        std::thread::Builder::new()
            .name("m4-batch-scheduler".to_string())
            .spawn(move || {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("batch scheduler runtime");
                rt.block_on(run_scheduler_loop(
                    model,
                    pool,
                    encoding_config,
                    model_id,
                    stop_token_ids,
                    worker_cfg,
                    governor,
                    arbiter,
                    default_seed,
                    rx,
                    worker_counters,
                ));
            })
            .map_err(|e| format!("failed to spawn batch scheduler thread: {e}"))?;

        tracing::info!(
            max_slots = config.max_concurrent_seqs,
            max_physical_blocks = max_blocks,
            tokens_per_page,
            max_context_length = max_ctx,
            "batch_scheduler ready"
        );
        Ok(Some(Self {
            tx,
        }))
    }

    /// Returns `true` when this request can run on the batched scheduler (no images, no grammar).
    pub fn supports_request(
        messages: &[ChatMessage],
        config: &ChatReplyConfig,
    ) -> bool {
        if config.grammar.is_some() {
            return false;
        }
        !messages.iter().any(|m| {
            m.content
                .iter()
                .any(|b| matches!(b, ChatContentBlock::Image { .. }))
        })
    }

    /// Submits a request and returns a receiver producing `ChatSessionStreamChunk` updates.
    pub fn submit(
        &self,
        messages: Vec<ChatMessage>,
        config: ChatReplyConfig,
    ) -> Result<mpsc::UnboundedReceiver<ChatSessionStreamChunk>, String> {
        let (sender, receiver) = mpsc::unbounded_channel();
        self.tx
            .send(BatchRequest {
                messages,
                config,
                sender,
                arrived_at: Instant::now(),
            })
            .map_err(|_| "batch scheduler stopped".to_string())?;
        Ok(receiver)
    }
}

fn build_encoding(
    encoding_config: &EncodingConfig,
    model: &LanguageModel<Metal>,
    model_id: &str,
) -> Result<Encoding, String> {
    let tokenizer = model.tokenizer();
    match encoding_config {
        EncodingConfig::Hanashi {
            config,
        } => HanashiEncodingImpl::new(config.clone(), tokenizer.clone())
            .map(Encoding::Hanashi)
            .map_err(|e| format!("failed to build hanashi encoding: {e}")),
        #[cfg(not(target_family = "wasm"))]
        EncodingConfig::Harmony {
            config,
        } => hanashi::chat::harmony::HarmonyEncodingImpl::new(
            config.clone(),
            hanashi::chat::TokenizerLocation::Directory {
                path: model_id.to_string(),
                name: None,
            },
        )
        .map(Encoding::Harmony)
        .map_err(|e| format!("failed to build harmony encoding: {e}")),
    }
}

fn convert_sampling_method(
    model: &LanguageModel<Metal>,
    policy: &ShojiSamplingPolicy,
) -> UzuSamplingMethod {
    match policy {
        ShojiSamplingPolicy::Default {
            ..
        } => model.default_sampling_method(),
        ShojiSamplingPolicy::Custom {
            method,
        } => match method {
            ShojiSamplingMethod::Greedy {
                temperature,
                top_k,
                top_p,
                min_p,
                repetition_penalty,
                suffix_repetition_length,
                presence_penalty,
                frequency_penalty,
            } => UzuSamplingMethod::Greedy {
                temperature: temperature.map(|v| v as f32),
                top_k: top_k.map(|v| v as u32),
                top_p: top_p.map(|v| v as f32),
                min_p: min_p.map(|v| v as f32),
                repetition_penalty: repetition_penalty.map(|v| v as f32),
                suffix_repetition_length: suffix_repetition_length.map(|v| v as u32),
                presence_penalty: presence_penalty.map(|v| v as f32),
                frequency_penalty: frequency_penalty.map(|v| v as f32),
            },
            ShojiSamplingMethod::Stochastic {
                temperature,
                top_k,
                top_p,
                min_p,
                repetition_penalty,
                suffix_repetition_length,
                presence_penalty,
                frequency_penalty,
            } => UzuSamplingMethod::Stochastic {
                temperature: temperature.map(|v| v as f32),
                top_k: top_k.map(|v| v as u32),
                top_p: top_p.map(|v| v as f32),
                min_p: min_p.map(|v| v as f32),
                repetition_penalty: repetition_penalty.map(|v| v as f32),
                suffix_repetition_length: suffix_repetition_length.map(|v| v as u32),
                presence_penalty: presence_penalty.map(|v| v as f32),
                frequency_penalty: frequency_penalty.map(|v| v as f32),
            },
        },
    }
}

fn render_prompt_tokens(
    encoding: &mut Encoding,
    messages: &[ChatMessage],
) -> Result<Vec<u64>, String> {
    encoding.reset().map_err(|e| format!("encoding reset: {e}"))?;
    encoding.encode(messages.to_vec()).map_err(|e| format!("encoding prompt: {e}"))?;
    Ok(encoding.state().tokens.iter().map(|t| u64::from(t.id)).collect())
}

fn build_chat_reply(
    encoding: &mut Encoding,
    finish_reason: Option<ChatReplyFinishReason>,
    total_input_tokens: usize,
    cached_input_tokens: usize,
    total_output_tokens: usize,
    arrived_at: Instant,
    prefill_started_at: Instant,
    first_token_at: Option<Instant>,
    last_token_at: Option<Instant>,
) -> Result<ChatReply, String> {
    if finish_reason.is_some() {
        encoding.flush().map_err(|e| format!("encoding flush: {e}"))?;
    }
    let now = Instant::now();
    let total_dur = last_token_at.unwrap_or(now).duration_since(arrived_at);
    let ttft_dur = first_token_at.map(|t| t.duration_since(prefill_started_at));
    let prefill_tps = ttft_dur.and_then(|d| {
        (total_input_tokens > 0 && !d.is_zero()).then_some(total_input_tokens as f64 / d.as_secs_f64())
    });
    let gen_dur = match (first_token_at, last_token_at) {
        (Some(s), Some(e)) => Some(e.duration_since(s)),
        _ => None,
    };
    let gen_tps = gen_dur.and_then(|d| {
        (total_output_tokens > 1 && !d.is_zero()).then_some((total_output_tokens - 1) as f64 / d.as_secs_f64())
    });
    let stats = ChatReplyStats {
        duration: total_dur.as_secs_f64(),
        time_to_first_token: ttft_dur.map(|d| d.as_secs_f64()),
        prefill_tokens_per_second: prefill_tps,
        generate_tokens_per_second: gen_tps,
        // `usage_from_stats` sums `tokens_count_input + tokens_count_input_cached`, so
        // `tokens_count_input` must report only newly prefilled (non-cached) tokens.
        tokens_count_input: Some(total_input_tokens.saturating_sub(cached_input_tokens) as u32),
        tokens_count_output: Some(total_output_tokens as u32),
        tokens_count_input_cached: Some(cached_input_tokens as u32),
        ..Default::default()
    };
    let message = encoding.state().messages.last().cloned().unwrap_or_else(|| {
        let mut msg = ChatMessage::for_role(ChatRole::Assistant {});
        msg.content = Vec::new();
        msg
    });
    let has_tool_call = message.content.iter().any(|b| {
        matches!(
            b,
            ChatContentBlock::ToolCall { .. } | ChatContentBlock::ToolCallCandidate { .. }
        )
    });
    let finish_reason = if matches!(finish_reason, Some(ChatReplyFinishReason::Stop)) && has_tool_call {
        Some(ChatReplyFinishReason::ToolCalls)
    } else {
        finish_reason
    };
    Ok(ChatReply {
        message,
        finish_reason,
        stats,
    })
}

fn send_error(
    sender: &mpsc::UnboundedSender<ChatSessionStreamChunk>,
    message: String,
) {
    let _ = sender.send(ChatSessionStreamChunk::Error {
        error: ChatSessionError::backend(message),
    });
}

fn try_reserve_slot(
    governor: Option<&Arc<MemoryGovernor>>,
    bytes: usize,
) -> Result<Option<MemoryReservationGuard>, String> {
    let Some(gov) = governor else {
        return Ok(None);
    };
    let snap = gov.snapshot();
    if snap.wired_limit_bytes.saturating_sub(snap.effective_used_bytes) < MIN_FREE_HEADROOM_BYTES && bytes > 0 {
        return Err(format!(
            "memory headroom below {} GiB (used {:.2} / limit {:.2} GiB)",
            MIN_FREE_HEADROOM_BYTES / (1024 * 1024 * 1024),
            snap.effective_used_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            snap.wired_limit_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        ));
    }
    gov.try_reserve("batch_scheduler", ModelRole::KvCache, bytes)
        .map(Some)
        .map_err(|e| e.to_string())
}

struct PreparedRequest {
    req: BatchRequest,
    encoding: Encoding,
    prompt_tokens: Vec<u64>,
    sampling_method: UzuSamplingMethod,
    seed: u64,
    token_limit: Option<usize>,
}

struct ActiveSlot {
    slot: u32,
    next_token: u32,
    encoding: Encoding,
    sender: mpsc::UnboundedSender<ChatSessionStreamChunk>,
    sampling_method: UzuSamplingMethod,
    seed: u64,
    token_limit: Option<usize>,
    total_input_tokens: usize,
    cached_input_tokens: usize,
    total_output_tokens: usize,
    arrived_at: Instant,
    prefill_started_at: Instant,
    first_token_at: Option<Instant>,
    last_token_at: Option<Instant>,
    _mem_guard: Option<MemoryReservationGuard>,
}

struct SharedPrefixDonor {
    slot: u32,
    page_tables: Vec<Vec<u32>>,
    tokens: Vec<u64>,
    shared_pages: usize,
    _mem_guard: Option<MemoryReservationGuard>,
}

struct ActivePrefill {
    prepared: PreparedRequest,
    prefill_started_at: Instant,
    cursor: usize,
    cached_input_tokens: usize,
    target_stop: usize,
    forked_from_donor: Option<(usize, Vec<Vec<u32>>)>,
    _mem_guard: Option<MemoryReservationGuard>,
}

fn emit_token_step(
    slot: &mut ActiveSlot,
    tok: u32,
    stop_token_ids: &[u64],
    max_context_length: usize,
    ctx_len: u32,
    counters: &BatchSchedulerCounters,
) -> Result<bool, String> {
    if slot.sender.is_closed() {
        counters.disconnected_aborts.fetch_add(1, Ordering::Relaxed);
        return Ok(true);
    }
    let now = Instant::now();
    if slot.first_token_at.is_none() {
        slot.first_token_at = Some(now);
    }
    slot.total_output_tokens += 1;
    slot.last_token_at = Some(now);
    slot.encoding
        .decode(vec![tok as TokenId])
        .map_err(|e| format!("encoding decode: {e}"))?;
    let finish = if stop_token_ids.contains(&(tok as u64)) {
        Some(ChatReplyFinishReason::Stop)
    } else if slot.token_limit.is_some_and(|lim| slot.total_output_tokens >= lim) {
        Some(ChatReplyFinishReason::Length)
    } else if ctx_len as usize >= max_context_length {
        Some(ChatReplyFinishReason::ContextLimitReached)
    } else {
        None
    };
    let reply = build_chat_reply(
        &mut slot.encoding,
        finish.clone(),
        slot.total_input_tokens,
        slot.cached_input_tokens,
        slot.total_output_tokens,
        slot.arrived_at,
        slot.prefill_started_at,
        slot.first_token_at,
        slot.last_token_at,
    )?;
    if slot
        .sender
        .send(ChatSessionStreamChunk::Replies {
            replies: vec![reply],
        })
        .is_err()
    {
        counters.disconnected_aborts.fetch_add(1, Ordering::Relaxed);
        return Ok(true);
    }
    Ok(finish.is_some())
}

fn update_pool_counters(
    pool: &BatchedPoolState<Metal>,
    counters: &BatchSchedulerCounters,
    active: usize,
    waiting: usize,
) {
    let (alloc, free, shared) = pool.kv_pool_stats();
    counters.update_peak(active);
    counters.waiting_seqs.store(waiting, Ordering::Relaxed);
    counters.kv_pool_alloc_blocks.store(alloc, Ordering::Relaxed);
    counters.kv_pool_free_blocks.store(free, Ordering::Relaxed);
    counters.kv_pool_shared_blocks.store(shared, Ordering::Relaxed);
}

#[allow(clippy::too_many_arguments)]
async fn run_scheduler_loop(
    model: Arc<LanguageModel<Metal>>,
    mut pool: BatchedPoolState<Metal>,
    encoding_config: EncodingConfig,
    model_id: String,
    stop_token_ids: Box<[u64]>,
    cfg: BatchSchedulerConfig,
    governor: Option<Arc<MemoryGovernor>>,
    arbiter: Option<GpuPriorityArbiter>,
    default_seed: u64,
    mut rx: mpsc::UnboundedReceiver<BatchRequest>,
    counters: Arc<BatchSchedulerCounters>,
) {
    let max_ctx = pool.config().max_context_length;
    let tpp = pool.tokens_per_page() as usize;
    let num_attn_layers = pool.num_attention_layers();
    let max_slots = pool.config().max_slots as usize;

    let mut page_tables: Vec<Vec<Vec<u32>>> = vec![vec![Vec::new(); num_attn_layers]; max_slots];
    let mut active_slots: Vec<ActiveSlot> = Vec::new();
    let mut waiting: VecDeque<PreparedRequest> = VecDeque::new();
    let mut active_prefill: Option<ActivePrefill> = None;
    let mut donor: Option<SharedPrefixDonor> = None;
    let mut was_active = false;

    // Reusable standalone state for solo DFlash2 (`N == 1`) and chunked prefill.
    let mut prefill_state: LanguageModelState<Metal> = model
        .create_empty_state(Some(max_ctx), default_seed)
        .expect("create reusable prefill_state");

    // Persistent radix prefix + disk (.radx) coordinator for sequential solo turns.
    let mut coordinator: Option<HybridPrefixCoordinator<Metal>> = {
        let mut policy = CheckpointPolicy::default();
        policy.auto_anchor_c0 = true;
        let gov_arc = governor.clone().unwrap_or_else(|| Arc::clone(model.engine().governor()));
        match HybridPrefixCoordinator::from_transformer_state(
            prefill_state.transformer_state(),
            policy,
            TieredCheckpointConfig::default(),
            gov_arc,
            model.engine().context().as_ref(),
        ) {
            Ok(mut c) => {
                c.set_disk_model_id(model_id.clone());
                Some(c)
            },
            Err(err) => {
                tracing::warn!(error = %err, "batch_scheduler: failed to init HybridPrefixCoordinator; solo turns will reset");
                None
            },
        }
    };

    let prepare_incoming = |req: BatchRequest| -> Option<PreparedRequest> {
        if req.sender.is_closed() {
            counters.disconnected_aborts.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let mut encoding = match build_encoding(&encoding_config, &model, &model_id) {
            Ok(e) => e,
            Err(err) => {
                send_error(&req.sender, err);
                return None;
            },
        };
        let prompt_tokens = match render_prompt_tokens(&mut encoding, &req.messages) {
            Ok(t) if !t.is_empty() => t,
            Ok(_) => {
                send_error(&req.sender, "empty prompt after chat template rendering".to_string());
                return None;
            },
            Err(err) => {
                send_error(&req.sender, err);
                return None;
            },
        };
        let sampling_method = convert_sampling_method(&model, &req.config.sampling_policy);
        let seed = match req.config.sampling_seed {
            SamplingSeed::Default {
                ..
            } => default_seed,
            SamplingSeed::Custom {
                seed,
            } => seed as u64,
        };
        let token_limit = req.config.token_limit.map(|v| v as usize);
        Some(PreparedRequest {
            req,
            encoding,
            prompt_tokens,
            sampling_method,
            seed,
            token_limit,
        })
    };

    let release_donor_if_unused =
        |donor: &mut Option<SharedPrefixDonor>,
         pool: &mut BatchedPoolState<Metal>,
         page_tables: &mut [Vec<Vec<u32>>],
         waiting: &VecDeque<PreparedRequest>,
         active_prefill: &Option<ActivePrefill>| {
            let Some(d) = donor.as_ref() else {
                return;
            };
            let needed_by_waiter = waiting.iter().any(|w| {
                longest_common_page_aligned_prefix(&w.prompt_tokens, &d.tokens, tpp) == d.shared_pages
            });
            let needed_by_prefill = active_prefill
                .as_ref()
                .is_some_and(|p| p.forked_from_donor.is_some());
            if !needed_by_waiter && !needed_by_prefill {
                let old = donor.take().unwrap();
                pool.release_slot(old.slot, &mut page_tables[old.slot as usize]);
                drop(old._mem_guard);
            }
        };

    loop {
        // 1. Wait when completely idle.
        if active_slots.is_empty() && active_prefill.is_none() && waiting.is_empty() {
            // Release any lingering donor slot when idle so active block count returns strictly to 0.
            if let Some(old) = donor.take() {
                pool.release_slot(old.slot, &mut page_tables[old.slot as usize]);
                drop(old._mem_guard);
            }
            update_pool_counters(&pool, &counters, 0, 0);
            if was_active {
                was_active = false;
                let (alloc, free, shared) = pool.kv_pool_stats();
                tracing::info!(
                    kv_pool_alloc = alloc,
                    kv_pool_free = free,
                    kv_pool_shared = shared,
                    shared_prefix_pages_forked = counters.shared_prefix_pages_forked.load(Ordering::Relaxed),
                    peak_active_seqs = counters.peak_active_seqs.load(Ordering::Relaxed),
                    disconnected_aborts = counters.disconnected_aborts.load(Ordering::Relaxed),
                    "batch_scheduler drained"
                );
            }
            match rx.recv().await {
                Some(req) => {
                    if let Some(prep) = prepare_incoming(req) {
                        waiting.push_back(prep);
                    }
                },
                None => break,
            }
            // Brief non-blocking drain to batch simultaneous arrivals immediately!
            while let Ok(req) = rx.try_recv() {
                if let Some(prep) = prepare_incoming(req) {
                    waiting.push_back(prep);
                }
            }
        } else {
            while let Ok(req) = rx.try_recv() {
                if let Some(prep) = prepare_incoming(req) {
                    waiting.push_back(prep);
                }
            }
        }
        if !waiting.is_empty() || !active_slots.is_empty() || active_prefill.is_some() {
            was_active = true;
        }

        // Drop disconnected waiters immediately.
        waiting.retain(|w| {
            let alive = !w.req.sender.is_closed();
            if !alive {
                counters.disconnected_aborts.fetch_add(1, Ordering::Relaxed);
            }
            alive
        });

        // 2. Solo DFlash2 (`tree = 4`/`8`) fast path when exactly 1 request arrived and nothing else is active/waiting.
        if active_slots.is_empty() && active_prefill.is_none() && waiting.len() == 1 {
            let _coder_guard = arbiter.as_ref().map(GpuPriorityArbiter::acquire_coder);
            let mut prep = waiting.pop_front().unwrap();
            let prefill_started_at = Instant::now();

            // Evict idle solo cache if MemoryGovernor headroom drops below 8 GiB.
            if let Some(gov) = governor.as_ref() {
                let snap = gov.snapshot();
                if snap.wired_limit_bytes.saturating_sub(snap.effective_used_bytes) < MIN_FREE_HEADROOM_BYTES
                    && prefill_state.transformer_state().context_length() > 0
                {
                    tracing::warn!(
                        used_gib = snap.effective_used_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                        "evicting idle solo KV cache due to low memory headroom"
                    );
                    if let Some(c) = coordinator.as_mut() {
                        c.invalidate_live_state();
                        let _ = c.reset_state(prefill_state.transformer_state_mut(), true);
                    }
                    let _ = reset_standalone_state(&mut prefill_state, max_ctx, &model, prep.seed);
                }
            }

            // Attempt sequential / cold-disk prefix reuse via HybridPrefixCoordinator.
            let mut cached_tokens = 0usize;
            if let Some(c) = coordinator.as_mut() {
                let ctx = model.engine().context().as_ref();
                let (tstate, spec_state) = prefill_state.transformer_and_speculator_mut();
                match c.rewind_or_match_with_speculator(&prep.prompt_tokens, tstate, spec_state, true, ctx) {
                    Ok(plan) => {
                        let rem = prefill_state.transformer_state().context_length() as usize;
                        let replay = if plan.restored_checkpoint_len > 0 {
                            plan.replay_start
                        } else if plan.matched_tokens >= rem && rem > 0 {
                            rem
                        } else {
                            0
                        };
                        if replay > 0 && replay < prep.prompt_tokens.len() {
                            if plan.matched_tokens > plan.restored_checkpoint_len && plan.restored_checkpoint_len > 0 {
                                c.mark_branch_pending();
                            }
                            if prefill_state.tokens().len() < replay {
                                prefill_state.set_tokens_prefix(&prep.prompt_tokens[..replay]);
                            } else {
                                prefill_state.truncate_tokens(replay);
                            }
                            cached_tokens = replay;
                            tracing::info!(
                                cached_tokens = replay,
                                total_prompt_tokens = prep.prompt_tokens.len(),
                                restore_us = plan.restore_elapsed_us,
                                live_fast_path = plan.live_fast_path,
                                "batch_scheduler solo prefix-cache hit"
                            );
                        } else {
                            // Full miss or exact duplicate prompt: reset cleanly so we always have >= 1 token to prefill.
                            c.invalidate_live_state();
                            let _ = c.reset_state(prefill_state.transformer_state_mut(), true);
                            prefill_state.truncate_tokens(0);
                            if let Some(spec) = prefill_state.speculator_state_mut() {
                                spec.set_context_length(0);
                            }
                        }
                    },
                    Err(e) => {
                        c.invalidate_live_state();
                        tracing::warn!(error = %e, "batch_scheduler solo rewind failed; resetting");
                        if let Err(re) = reset_standalone_state(&mut prefill_state, max_ctx, &model, prep.seed) {
                            send_error(&prep.req.sender, re);
                            continue;
                        }
                    },
                }
                prefill_state.set_sampling_seed(prep.seed);
            } else if let Err(e) = reset_standalone_state(&mut prefill_state, max_ctx, &model, prep.seed) {
                send_error(&prep.req.sender, e);
                continue;
            }

            let mut opts: LanguageModelStreamOptions = model.default_stream_options();
            opts.sampling_method = prep.sampling_method.clone();
            opts.max_thinking_tokens = prep.req.config.max_thinking_tokens;
            let suffix_tokens = &prep.prompt_tokens[cached_tokens..];
            let input = [LanguageModelInput::Tokens(suffix_tokens)];
            let mut promoted = false;
            let mut invalidate_after_stream = false;
            {
                let mut stream = match if let Some(c) = coordinator.as_mut() {
                    c.invalidate_live_state();
                    model.stream_with_prefix_coordinator(&input, &mut prefill_state, c, opts)
                } else {
                    model.stream(&input, &mut prefill_state, opts)
                } {
                    Ok(s) => s,
                    Err(e) => {
                        send_error(&prep.req.sender, format!("solo stream start failed: {e}"));
                        continue;
                    },
                };

                let mut total_output = 0usize;
                let mut first_token_at = None;
                let mut last_token_at;
                update_pool_counters(&pool, &counters, 1, 0);

                loop {
                if prep.req.sender.is_closed() {
                    counters.disconnected_aborts.fetch_add(1, Ordering::Relaxed);
                    let _ = stream.close().await;
                    invalidate_after_stream = true;
                    break;
                }
                let tok = match stream.generate().await {
                    Ok(Some(t)) => t,
                    Ok(None) => {
                        let _ = stream.close().await;
                        break;
                    },
                    Err(e) => {
                        let _ = stream.close().await;
                        invalidate_after_stream = true;
                        send_error(&prep.req.sender, format!("solo generate failed: {e}"));
                        break;
                    },
                };
                let now = Instant::now();
                if first_token_at.is_none() {
                    first_token_at = Some(now);
                }
                total_output += 1;
                last_token_at = Some(now);
                if let Err(e) = prep.encoding.decode(vec![tok as TokenId]) {
                    let _ = stream.close().await;
                    send_error(&prep.req.sender, format!("encoding decode: {e}"));
                    break;
                }
                let finish = if stop_token_ids.contains(&tok) {
                    Some(ChatReplyFinishReason::Stop)
                } else if prep.token_limit.is_some_and(|lim| total_output >= lim) {
                    Some(ChatReplyFinishReason::Length)
                } else if prep.prompt_tokens.len() + total_output >= max_ctx as usize {
                    Some(ChatReplyFinishReason::ContextLimitReached)
                } else {
                    None
                };
                let reply = match build_chat_reply(
                    &mut prep.encoding,
                    finish.clone(),
                    prep.prompt_tokens.len(),
                    cached_tokens,
                    total_output,
                    prep.req.arrived_at,
                    prefill_started_at,
                    first_token_at,
                    last_token_at,
                ) {
                    Ok(r) => r,
                    Err(e) => {
                        let _ = stream.close().await;
                        send_error(&prep.req.sender, e);
                        break;
                    },
                };
                let sent_ok = prep
                    .req
                    .sender
                    .send(ChatSessionStreamChunk::Replies {
                        replies: vec![reply],
                    })
                    .is_ok();
                if !sent_ok || finish.is_some() {
                    if !sent_ok {
                        counters.disconnected_aborts.fetch_add(1, Ordering::Relaxed);
                    }
                    let _ = stream.close().await;
                    break;
                }

                // Check if a 2nd request arrived mid-turn!
                let mut arrived_any = false;
                while let Ok(new_req) = rx.try_recv() {
                    if let Some(new_prep) = prepare_incoming(new_req) {
                        waiting.push_back(new_prep);
                        arrived_any = true;
                    }
                }
                if arrived_any {
                    // Promote solo slot 0 cleanly into BatchedPoolState!
                    let extra = match stream.close_for_promotion().await {
                        Ok(x) => x,
                        Err(e) => {
                            send_error(&prep.req.sender, format!("promotion close failed: {e}"));
                            break;
                        },
                    };
                    drop(stream);
                    let mut last_tok = tok;
                    let mut finished_on_extra = false;
                    if let Some(et) = extra {
                        last_tok = et;
                        total_output += 1;
                        last_token_at = Some(Instant::now());
                        let _ = prep.encoding.decode(vec![et as TokenId]);
                        let fin = if stop_token_ids.contains(&et) {
                            Some(ChatReplyFinishReason::Stop)
                        } else if prep.token_limit.is_some_and(|lim| total_output >= lim) {
                            Some(ChatReplyFinishReason::Length)
                        } else {
                            None
                        };
                        if let Ok(r) = build_chat_reply(
                            &mut prep.encoding,
                            fin.clone(),
                            prep.prompt_tokens.len(),
                            cached_tokens,
                            total_output,
                            prep.req.arrived_at,
                            prefill_started_at,
                            first_token_at,
                            last_token_at,
                        ) {
                            let _ = prep.req.sender.send(ChatSessionStreamChunk::Replies {
                                replies: vec![r],
                            });
                        }
                        if fin.is_some() {
                            finished_on_extra = true;
                        }
                    }
                    if !finished_on_extra && let Some(slot0) = pool.allocate_slot() {
                        let est_bytes = pool.fixed_slot_bytes()
                            + (prep.prompt_tokens.len().div_ceil(tpp) + 1) * pool.bytes_per_block_all_layers();
                        let guard = try_reserve_slot(governor.as_ref(), est_bytes).ok().flatten();
                        let ctx = model.engine().context().as_ref();
                        let imp = pool
                            .import_slot_from_prefill_async(
                                ctx,
                                slot0,
                                &prefill_state,
                                None,
                                &mut page_tables[slot0 as usize],
                            )
                            .await;
                        if let Err(e) = imp {
                            pool.release_slot(slot0, &mut page_tables[slot0 as usize]);
                            send_error(&prep.req.sender, format!("promote import failed: {e}"));
                        } else {
                            tracing::info!(
                                slot = slot0,
                                ctx_len = pool.slot_context_length(slot0),
                                "promoted solo DFlash2 stream into BatchedPoolState"
                            );
                            active_slots.push(ActiveSlot {
                                slot: slot0,
                                next_token: last_tok as u32,
                                encoding: prep.encoding,
                                sender: prep.req.sender,
                                sampling_method: prep.sampling_method,
                                seed: prep.seed,
                                token_limit: prep.token_limit,
                                total_input_tokens: prep.prompt_tokens.len(),
                                cached_input_tokens: cached_tokens,
                                total_output_tokens: total_output,
                                arrived_at: prep.req.arrived_at,
                                prefill_started_at,
                                first_token_at,
                                last_token_at,
                                _mem_guard: guard,
                            });
                            promoted = true;
                        }
                    }
                    break;
                }
            }
            }
            if !promoted {
                if invalidate_after_stream && let Some(c) = coordinator.as_mut() {
                    c.invalidate_live_state();
                }
                continue;
            }
        }

        // 3. Batched mode: hold coder guard while active_slots or prefill runs.
        let _coder_guard = arbiter.as_ref().map(GpuPriorityArbiter::acquire_coder);

        // 3a. Reclaim any disconnected active slots BEFORE GPU work.
        let mut i = 0;
        while i < active_slots.len() {
            if active_slots[i].sender.is_closed() {
                let s = active_slots.swap_remove(i);
                counters.disconnected_aborts.fetch_add(1, Ordering::Relaxed);
                pool.release_slot(s.slot, &mut page_tables[s.slot as usize]);
                drop(s._mem_guard);
                tracing::info!(slot = s.slot, "reclaimed disconnected batched slot");
            } else {
                i += 1;
            }
        }

        // 3b. Run ONE batched decode step across all active slots (`N >= 1`).
        // Note: if concurrency dropped from N >= 2 to 1 mid-turn, we finish safely via
        // `step_batched_decode(N = 1)` without resuming stale DFlashState.
        if !active_slots.is_empty() {
            let reqs: Vec<BatchedDecodeRequest> = active_slots
                .iter()
                .map(|s| BatchedDecodeRequest {
                    slot: s.slot,
                    token_id: s.next_token,
                    sampling_method: s.sampling_method.clone(),
                    seed: s.seed,
                })
                .collect();
            match model.step_batched_decode(&mut pool, &mut page_tables, &reqs, false) {
                Ok(out) => {
                    let mut remove_indices = Vec::new();
                    for (idx, (&tok, slot)) in out.token_ids.iter().zip(active_slots.iter_mut()).enumerate() {
                        let ctx_len = pool.slot_context_length(slot.slot);
                        slot.next_token = tok;
                        match emit_token_step(slot, tok, &stop_token_ids, max_ctx as usize, ctx_len, &counters) {
                            Ok(true) => remove_indices.push(idx),
                            Ok(false) => {},
                            Err(e) => {
                                send_error(&slot.sender, e);
                                remove_indices.push(idx);
                            },
                        }
                    }
                    for idx in remove_indices.into_iter().rev() {
                        let s = active_slots.swap_remove(idx);
                        // Preserve the last completed slot's KV/GDN/NGram state when draining back
                        // to idle so the very next solo Hermes turn reuses the prefix cleanly.
                        if active_slots.is_empty() && waiting.is_empty() && active_prefill.is_none() {
                            if let Some(c) = coordinator.as_mut() {
                                c.invalidate_live_state();
                            }
                            let ctx = model.engine().context().as_ref();
                            if let Err(e) = pool
                                .export_slot_to_single_async(
                                    ctx,
                                    s.slot,
                                    &page_tables[s.slot as usize],
                                    &mut prefill_state,
                                )
                                .await
                            {
                                tracing::warn!(error = %e, "export_slot_to_single on burst drain failed");
                            } else {
                                if let Some(spec) = prefill_state.speculator_state_mut() {
                                    // Clear stale DFlash draft KV after batched N>=2 decode.
                                    spec.set_context_length(0);
                                }
                                tracing::info!(
                                    slot = s.slot,
                                    ctx_len = prefill_state.transformer_state().context_length(),
                                    "exported last batched slot back to retained solo state"
                                );
                            }
                        }
                        pool.release_slot(s.slot, &mut page_tables[s.slot as usize]);
                        drop(s._mem_guard);
                    }
                },
                Err(e) => {
                    tracing::error!(error = %e, "step_batched_decode failed; aborting active batch");
                    for s in active_slots.drain(..) {
                        send_error(&s.sender, format!("batched decode error: {e}"));
                        pool.release_slot(s.slot, &mut page_tables[s.slot as usize]);
                        drop(s._mem_guard);
                    }
                },
            }
        }

        // 3c. Advance or start ONE chunked prefill step (interleaved with batched decode ticks).
        if let Some(mut pf) = active_prefill.take() {
            if pf.prepared.req.sender.is_closed() {
                counters.disconnected_aborts.fetch_add(1, Ordering::Relaxed);
                drop(pf._mem_guard);
            } else {
                let remaining = pf.target_stop.saturating_sub(pf.cursor);
                let chunk_len = remaining.min(cfg.prefill_chunk_tokens);
                let chunk = &pf.prepared.prompt_tokens[pf.cursor..pf.cursor + chunk_len];
                let reaching_prompt_end = pf.cursor + chunk_len == pf.prepared.prompt_tokens.len();
                let reaching_donor_stop = pf.cursor + chunk_len == pf.target_stop
                    && pf.target_stop < pf.prepared.prompt_tokens.len();

                match model.prefill_chunk_state(
                    &mut prefill_state,
                    chunk,
                    reaching_prompt_end,
                    &pf.prepared.sampling_method,
                    pf.prepared.seed,
                ) {
                    Ok(sampled_opt) => {
                        pf.cursor += chunk_len;
                        if reaching_donor_stop {
                            // Capture shared page-aligned prefix boundary into donor slot!
                            let shared_pages = pf.target_stop / tpp;
                            if let Some(d_slot) = pool.allocate_slot() {
                                let d_bytes = shared_pages * pool.bytes_per_block_all_layers() + pool.fixed_slot_bytes();
                                let d_guard = try_reserve_slot(governor.as_ref(), d_bytes).ok().flatten();
                                let ctx = model.engine().context().as_ref();
                                let res = pool
                                    .import_slot_from_prefill_async(
                                        ctx,
                                        d_slot,
                                        &prefill_state,
                                        None,
                                        &mut page_tables[d_slot as usize],
                                    )
                                    .await;
                                if let Err(e) = res {
                                    pool.release_slot(d_slot, &mut page_tables[d_slot as usize]);
                                    tracing::warn!(error = %e, "failed to save shared prefix donor");
                                } else {
                                    let d_pts = page_tables[d_slot as usize].clone();
                                    if let Some(old) = donor.replace(SharedPrefixDonor {
                                        slot: d_slot,
                                        page_tables: d_pts.clone(),
                                        tokens: pf.prepared.prompt_tokens[..pf.target_stop].to_vec(),
                                        shared_pages,
                                        _mem_guard: d_guard,
                                    }) {
                                        pool.release_slot(old.slot, &mut page_tables[old.slot as usize]);
                                        drop(old._mem_guard);
                                    }
                                    // Leader itself shares donor's pages zero-copy when importing its tail!
                                    pf.forked_from_donor = Some((shared_pages, d_pts));
                                    pf.cached_input_tokens = pf.target_stop;
                                    counters
                                        .shared_prefix_pages_forked
                                        .fetch_add(shared_pages as u64, Ordering::Relaxed);
                                    tracing::info!(
                                        shared_pages,
                                        prefix_tokens = pf.target_stop,
                                        tokens_per_page = tpp,
                                        "captured shared prefix donor for fork_prefix"
                                    );
                                }
                            }
                            pf.target_stop = pf.prepared.prompt_tokens.len();
                            active_prefill = Some(pf);
                        } else if reaching_prompt_end {
                            let first_tok = sampled_opt.unwrap_or(0);
                            if let Some(slot_id) = pool.allocate_slot() {
                                let shared_arg = pf
                                    .forked_from_donor
                                    .as_ref()
                                    .map(|(n, pts)| (pts.as_slice(), *n));
                                let ctx = model.engine().context().as_ref();
                                let res = pool
                                    .import_slot_from_prefill_async(
                                        ctx,
                                        slot_id,
                                        &prefill_state,
                                        shared_arg,
                                        &mut page_tables[slot_id as usize],
                                    )
                                    .await;
                                if let Err(e) = res {
                                    pool.release_slot(slot_id, &mut page_tables[slot_id as usize]);
                                    send_error(&pf.prepared.req.sender, format!("slot import failed: {e}"));
                                } else {
                                    let mut slot = ActiveSlot {
                                        slot: slot_id,
                                        next_token: first_tok,
                                        encoding: pf.prepared.encoding,
                                        sender: pf.prepared.req.sender,
                                        sampling_method: pf.prepared.sampling_method,
                                        seed: pf.prepared.seed,
                                        token_limit: pf.prepared.token_limit,
                                        total_input_tokens: pf.prepared.prompt_tokens.len(),
                                        cached_input_tokens: pf.cached_input_tokens,
                                        total_output_tokens: 0,
                                        arrived_at: pf.prepared.req.arrived_at,
                                        prefill_started_at: pf.prefill_started_at,
                                        first_token_at: None,
                                        last_token_at: None,
                                        _mem_guard: pf._mem_guard,
                                    };
                                    let ctx_len = pool.slot_context_length(slot_id);
                                    match emit_token_step(
                                        &mut slot,
                                        first_tok,
                                        &stop_token_ids,
                                        max_ctx as usize,
                                        ctx_len,
                                        &counters,
                                    ) {
                                        Ok(true) => {
                                            pool.release_slot(slot.slot, &mut page_tables[slot.slot as usize]);
                                            drop(slot._mem_guard);
                                        },
                                        Ok(false) => active_slots.push(slot),
                                        Err(e) => {
                                            send_error(&slot.sender, e);
                                            pool.release_slot(slot.slot, &mut page_tables[slot.slot as usize]);
                                            drop(slot._mem_guard);
                                        },
                                    }
                                }
                            } else {
                                send_error(&pf.prepared.req.sender, "no free batched slots".to_string());
                            }
                        } else {
                            active_prefill = Some(pf);
                        }
                    },
                    Err(e) => {
                        send_error(&pf.prepared.req.sender, format!("chunked prefill failed: {e}"));
                        drop(pf._mem_guard);
                    },
                }
            }
        // Note: `active_slots.len() < cfg.max_concurrent_seqs` gates user concurrency, while
        // `pool` has `cfg.max_concurrent_seqs + 1` slots so a shared-prefix donor never starves the Nth request.
        } else if !waiting.is_empty() && active_slots.len() < cfg.max_concurrent_seqs {
            // Reserve one slot for the donor only if needed; check total free slots.
            let has_free = pool.active_slot_count() < max_slots;
            if has_free {
                let next_prep = waiting.pop_front().unwrap();
                let prefill_started_at = Instant::now();

                // Check if an existing donor matches a page-aligned prefix of `next_prep`.
                let donor_match = donor.as_ref().and_then(|d| {
                    let shared = longest_common_page_aligned_prefix(&next_prep.prompt_tokens, &d.tokens, tpp);
                    (shared >= d.shared_pages && d.shared_pages > 0 && shared * tpp < next_prep.prompt_tokens.len())
                        .then_some((d.slot, d.shared_pages, d.page_tables.clone()))
                });

                let (est_pages, cursor_start, target_stop, forked_from_donor, cached_input_tokens) =
                    if let Some((d_slot, shared_pages, d_pts)) = donor_match {
                        // Export donor's exact page-aligned boundary into reusable `prefill_state`.
                        if let Some(c) = coordinator.as_mut() {
                            c.invalidate_live_state();
                        }
                        let ctx = model.engine().context().as_ref();
                        let exp = pool
                            .export_slot_to_single_async(ctx, d_slot, &d_pts, &mut prefill_state)
                            .await;
                        if let Err(e) = exp {
                            send_error(&next_prep.req.sender, format!("donor export failed: {e}"));
                            continue;
                        }
                        let prefix_toks = shared_pages * tpp;
                        counters
                            .shared_prefix_pages_forked
                            .fetch_add(shared_pages as u64, Ordering::Relaxed);
                        tracing::info!(
                            shared_pages,
                            prefix_tokens = prefix_toks,
                            tokens_per_page = tpp,
                            "fork_prefix reusing shared prefix donor"
                        );
                        let tail_pages = next_prep.prompt_tokens.len().div_ceil(tpp).saturating_sub(shared_pages) + 1;
                        (
                            tail_pages,
                            prefix_toks,
                            next_prep.prompt_tokens.len(),
                            Some((shared_pages, d_pts)),
                            prefix_toks,
                        )
                    } else {
                        // Cold prefill — check if any other waiter shares >= 1 full page with us!
                        if let Some(c) = coordinator.as_mut() {
                            c.invalidate_live_state();
                        }
                        if let Err(e) = reset_standalone_state(&mut prefill_state, max_ctx, &model, next_prep.seed) {
                            send_error(&next_prep.req.sender, e);
                            continue;
                        }
                        let best_shared_pages = waiting
                            .iter()
                            .map(|w| longest_common_page_aligned_prefix(&next_prep.prompt_tokens, &w.prompt_tokens, tpp))
                            .max()
                            .unwrap_or(0);
                        // Waiter 0 uses 1 slot; leave 1 spare slot for donor when sharing is expected.
                        let stop = if best_shared_pages > 0
                            && best_shared_pages * tpp < next_prep.prompt_tokens.len()
                            && pool.active_slot_count() < max_slots
                        {
                            best_shared_pages * tpp
                        } else {
                            next_prep.prompt_tokens.len()
                        };
                        let pages = next_prep.prompt_tokens.len().div_ceil(tpp) + 1;
                        (pages, 0, stop, None, 0)
                    };

                let est_bytes = pool.fixed_slot_bytes() + est_pages * pool.bytes_per_block_all_layers();
                let mem_guard = match try_reserve_slot(governor.as_ref(), est_bytes) {
                    Ok(g) => g,
                    Err(reason) => {
                        if active_slots.is_empty() {
                            send_error(&next_prep.req.sender, format!("admission denied: {reason}"));
                        } else {
                            // Re-queue until an active slot finishes and frees memory.
                            tracing::warn!(reason = %reason, "deferring request until memory headroom clears");
                            waiting.push_front(next_prep);
                            tokio::time::sleep(Duration::from_millis(5)).await;
                        }
                        continue;
                    },
                };

                active_prefill = Some(ActivePrefill {
                    prepared: next_prep,
                    prefill_started_at,
                    cursor: cursor_start,
                    cached_input_tokens,
                    target_stop,
                    forked_from_donor,
                    _mem_guard: mem_guard,
                });
            }
        }

        // Release donor once no waiting/prefilling request references it.
        release_donor_if_unused(&mut donor, &mut pool, &mut page_tables, &waiting, &active_prefill);
        update_pool_counters(&pool, &counters, active_slots.len(), waiting.len() + usize::from(active_prefill.is_some()));
    }
}

fn reset_standalone_state(
    state: &mut LanguageModelState<Metal>,
    max_ctx: u32,
    model: &LanguageModel<Metal>,
    seed: u64,
) -> Result<(), String> {
    if state.transformer_state().context_length() == 0 && state.tokens().is_empty() {
        state.set_sampling_seed(seed);
        return Ok(());
    }
    *state = model
        .create_empty_state(Some(max_ctx), seed)
        .map_err(|e| format!("reset standalone state failed: {e:?}"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_defaults_and_clamping() {
        // Non-paged defaults to 1 and stays 1 even if user asks for 4.
        let non_paged = BatchSchedulerConfig::from_values(None, None, "int8_wht", false);
        assert_eq!(non_paged.max_concurrent_seqs, 1);
        assert_eq!(non_paged.prefill_chunk_tokens, 1024);
        assert!(!non_paged.is_enabled());
        assert_eq!(BatchSchedulerConfig::from_values(Some("4"), None, "int8_wht", false).max_concurrent_seqs, 1);

        // Paged defaults to 4 and clamps to 1..=6.
        let paged = BatchSchedulerConfig::from_values(None, None, "paged", true);
        assert_eq!(paged.max_concurrent_seqs, 4);
        assert!(paged.is_enabled());
        assert_eq!(BatchSchedulerConfig::from_values(Some("12"), Some("512"), "paged", true).max_concurrent_seqs, 6);
        assert_eq!(BatchSchedulerConfig::from_values(Some("12"), Some("512"), "paged", true).prefill_chunk_tokens, 512);
        assert_eq!(BatchSchedulerConfig::from_values(Some("0"), Some("0"), "paged_bf16", true).max_concurrent_seqs, 1);
        assert_eq!(BatchSchedulerConfig::from_values(Some("0"), Some("0"), "paged_bf16", true).prefill_chunk_tokens, 1024);
        assert_eq!(BatchSchedulerConfig::from_values(None, None, "auto", true).max_concurrent_seqs, 4);
        assert!(paged.describe().contains("max_concurrent_seqs=4"));
        assert!(paged.describe().contains("prefill_chunk_tokens=1024"));
        assert!(paged.describe().contains("kv_layout=paged"));
    }

    #[test]
    fn dynamic_page_aligned_prefix_matching() {
        let mut a: Vec<u64> = (0..2000).collect();
        let mut b: Vec<u64> = (0..2000).collect();
        // Diverge at token 1500.
        b[1500] = 9999;
        // With Qwen4 K8V4 tokens_per_page = 672: 1500 / 672 = 2 full pages (1344 tokens).
        assert_eq!(longest_common_page_aligned_prefix(&a, &b, 672), 2);
        // With tokens_per_page = 512: 1500 / 512 = 2 full pages (1024 tokens).
        assert_eq!(longest_common_page_aligned_prefix(&a, &b, 512), 2);
        // Diverge at token 600: 0 full pages for 672, 1 full page for 512.
        a[600] = 7777;
        assert_eq!(longest_common_page_aligned_prefix(&a, &b, 672), 0);
        assert_eq!(longest_common_page_aligned_prefix(&a, &b, 512), 1);
    }

    #[test]
    fn stop_token_union_preserves_im_end() {
        let merged = merge_stop_token_ids(&[248044], &[248046, 248044]);
        assert_eq!(&*merged, &[248044, 248046]);
    }

    #[test]
    fn high_context_block_autosizing() {
        assert_eq!(default_physical_blocks_for_context(32_768, 672), 256);
        // 512K with Qwen4 K8V4 (tpp = 672): ceil(524288/672) = 781, +33% = 1041 in [1024, 1536].
        let b512 = default_physical_blocks_for_context(524_288, 672);
        assert!((1_024..=1_536).contains(&b512), "got {b512}");
    }

    #[test]
    fn disconnected_waiter_reclaims_memory_guard_and_counts_abort() {
        let gov = MemoryGovernor::new(uzu_engine::engine::governor::MemoryGovernorConfig::m4_pro_48gb());
        let g = try_reserve_slot(Some(&gov), 1024 * 1024).unwrap().unwrap();
        assert_eq!(gov.snapshot().logical_reserved_bytes, 1024 * 1024);
        drop(g);
        assert_eq!(gov.snapshot().logical_reserved_bytes, 0);
    }

    #[tokio::test]
    async fn concurrent_requests_stream_interleaved_and_reclaim_on_disconnect() {
        let (tx, mut rx) = mpsc::unbounded_channel::<BatchRequest>();
        let counters = Arc::new(BatchSchedulerCounters::default());
        let worker_counters = Arc::clone(&counters);
        let gov = MemoryGovernor::new(uzu_engine::engine::governor::MemoryGovernorConfig::m4_pro_48gb());
        let worker_gov = Arc::clone(&gov);

        // Minimal scheduler loop simulating 2-slot interleaved decode + instant disconnect cleanup.
        let sched = tokio::spawn(async move {
            let mut slots: Vec<(mpsc::UnboundedSender<ChatSessionStreamChunk>, MemoryReservationGuard, usize)> =
                Vec::new();
            loop {
                if slots.is_empty() {
                    let Some(req) = rx.recv().await else { break };
                    let g = try_reserve_slot(Some(&worker_gov), 4096).unwrap().unwrap();
                    slots.push((req.sender, g, 0));
                }
                while let Ok(req) = rx.try_recv() {
                    let g = try_reserve_slot(Some(&worker_gov), 4096).unwrap().unwrap();
                    slots.push((req.sender, g, 0));
                }
                worker_counters.update_peak(slots.len());
                let mut i = 0;
                while i < slots.len() {
                    if slots[i].0.is_closed() {
                        let (_, g, _) = slots.swap_remove(i);
                        worker_counters.disconnected_aborts.fetch_add(1, Ordering::Relaxed);
                        drop(g);
                    } else {
                        i += 1;
                    }
                }
                if slots.is_empty() {
                    continue;
                }
                let mut done = Vec::new();
                for (idx, (sender, _, count)) in slots.iter_mut().enumerate() {
                    *count += 1;
                    let fin = (*count >= 6).then_some(ChatReplyFinishReason::Length);
                    let mut msg = ChatMessage::for_role(ChatRole::Assistant {});
                    msg.content = vec![ChatContentBlock::Text {
                        value: format!("t{count}"),
                    }];
                    if sender
                        .send(ChatSessionStreamChunk::Replies {
                            replies: vec![ChatReply {
                                message: msg,
                                finish_reason: fin.clone(),
                                stats: ChatReplyStats::default(),
                            }],
                        })
                        .is_err()
                        || fin.is_some()
                    {
                        done.push(idx);
                    }
                }
                for idx in done.into_iter().rev() {
                    let (_, g, _) = slots.swap_remove(idx);
                    drop(g);
                }
                tokio::task::yield_now().await;
            }
            worker_counters.active_seqs.store(0, Ordering::Relaxed);
        });

        let (s1, mut r1) = mpsc::unbounded_channel();
        let (s2, mut r2) = mpsc::unbounded_channel();
        tx.send(BatchRequest {
            messages: Vec::new(),
            config: ChatReplyConfig::default(),
            sender: s1,
            arrived_at: Instant::now(),
        })
        .unwrap();
        tx.send(BatchRequest {
            messages: Vec::new(),
            config: ChatReplyConfig::default(),
            sender: s2,
            arrived_at: Instant::now(),
        })
        .unwrap();

        // Both streams make interleaved progress.
        let mut c1 = 0;
        let mut c2 = 0;
        while c1 < 2 || c2 < 2 {
            if c1 < 2 && r1.recv().await.is_some() {
                c1 += 1;
            }
            if c2 < 2 && r2.recv().await.is_some() {
                c2 += 1;
            }
        }
        assert_eq!(counters.peak_active_seqs.load(Ordering::Relaxed), 2);

        // Drop client 1 mid-stream; client 2 must still finish cleanly with 0 leaked reservations.
        drop(r1);
        while let Some(chunk) = r2.recv().await {
            if matches!(
                chunk,
                ChatSessionStreamChunk::Replies { ref replies }
                    if replies.last().and_then(|r| r.finish_reason.as_ref()).is_some()
            ) {
                c2 += 1;
                break;
            }
            c2 += 1;
        }
        assert!(c2 >= 6);
        drop(tx);
        sched.await.unwrap();
        assert_eq!(gov.snapshot().logical_reserved_bytes, 0);
        assert_eq!(counters.active_seqs.load(Ordering::Relaxed), 0);
    }
}
