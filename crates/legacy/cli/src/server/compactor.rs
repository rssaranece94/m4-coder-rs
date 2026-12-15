use std::{
    collections::HashMap,
    hash::{Hash, Hasher},
    sync::{Arc, Mutex},
};

use futures_util::future::BoxFuture;
use shoji::traits::backend::SessionCompactionReport;
use tokio::sync::Mutex as AsyncMutex;
use uzu::{
    session::chat::{ChatSession, ChatSessionStreamChunk},
    types::{
        basic::SamplingMethod,
        session::chat::{ChatMessage, ChatReplyConfig},
    },
};
use uzu_engine::engine::{
    governor::{GpuPriorityArbiter, MemoryGovernor},
    radix_cache::build_session_state_compaction_prompt,
};

use crate::server::{
    chat_completions::{ChatModelSession, OaiMessage},
    content_part::OaiContentPart,
};

/// Raw tool dumps exceeding this token budget are summarized by `lfm3-sidecar`
/// before entering `qwen4-coder`'s active context.
pub const DEFAULT_TOOL_FILTER_THRESHOLD_TOKENS: usize = 2_000;

/// Context token watermark at which `lfm3-sidecar` compacts older coding episodes
/// into `SESSION_STATE.md` and rewinds Qwen4 to `Anchor C0`.
pub const DEFAULT_COMPACTION_TOKEN_THRESHOLD: usize = 393_216;

const MAX_FILTER_CACHE_ENTRIES: usize = 512;
const RECENT_KEEP_MESSAGES: usize = 4;
const MAX_SIDECAR_INPUT_CHARS: usize = 48_000;

trait EpisodeCompactionSession: Sync {
    fn current_token_count(&self) -> BoxFuture<'_, Option<usize>>;
    fn compact_to_anchor_c0(&self) -> BoxFuture<'_, Result<Option<SessionCompactionReport>, String>>;
    fn reset(&self) -> BoxFuture<'_, Result<(), String>>;
    fn mark_checkpoint_rewound(&self) -> BoxFuture<'_, ()>;
}

impl EpisodeCompactionSession for ChatModelSession {
    fn current_token_count(&self) -> BoxFuture<'_, Option<usize>> {
        Box::pin(async move {
            let session = self.session.lock().await;
            session
                .with_backend_state_blocking(|state| {
                    state
                        .session_control()
                        .map(|control| control.current_token_count())
                        .ok_or_else(|| "chat backend has no token counter".to_string())
                })
                .await
                .ok()
                .flatten()
        })
    }

    fn compact_to_anchor_c0(&self) -> BoxFuture<'_, Result<Option<SessionCompactionReport>, String>> {
        Box::pin(async move {
            let session = self.session.lock().await;
            session
                .with_backend_state_blocking(|state| {
                    state
                        .session_control()
                        .ok_or_else(|| "chat backend does not expose session checkpoint control".to_string())?
                        .compact_to_anchor_c0()
                        .map_err(|error| format!("Anchor C0 compaction failed: {error}"))
                })
                .await
        })
    }

    fn reset(&self) -> BoxFuture<'_, Result<(), String>> {
        Box::pin(async move { self.session.lock().await.reset().await.map_err(|error| error.to_string()) })
    }

    fn mark_checkpoint_rewound(&self) -> BoxFuture<'_, ()> {
        Box::pin(async move { self.session.lock().await.mark_checkpoint_rewound() })
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CompactorConfig {
    pub tool_filter_threshold_tokens: usize,
    pub compaction_token_threshold: usize,
}

impl Default for CompactorConfig {
    fn default() -> Self {
        Self {
            tool_filter_threshold_tokens: DEFAULT_TOOL_FILTER_THRESHOLD_TOKENS,
            compaction_token_threshold: DEFAULT_COMPACTION_TOKEN_THRESHOLD,
        }
    }
}

#[derive(Default)]
pub struct ToolOutputFilterCache {
    entries: HashMap<u64, String>,
    order: Vec<u64>,
}

impl ToolOutputFilterCache {
    pub fn get(
        &mut self,
        key: u64,
    ) -> Option<&str> {
        if self.entries.contains_key(&key) {
            if let Some(position) = self.order.iter().position(|candidate| *candidate == key) {
                self.order.remove(position);
                self.order.push(key);
            }
        }
        self.entries.get(&key).map(String::as_str)
    }

    pub fn insert(
        &mut self,
        key: u64,
        filtered: String,
    ) {
        if self.entries.contains_key(&key) {
            self.entries.insert(key, filtered);
            if let Some(position) = self.order.iter().position(|candidate| *candidate == key) {
                self.order.remove(position);
                self.order.push(key);
            }
            return;
        }
        if self.entries.len() >= MAX_FILTER_CACHE_ENTRIES
            && let Some(evict) = self.order.first().copied()
        {
            self.order.remove(0);
            self.entries.remove(&evict);
        }
        self.order.push(key);
        self.entries.insert(key, filtered);
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.entries.len()
    }
}

fn hash_text(text: &str) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    text.hash(&mut hasher);
    hasher.finish()
}

/// Conservative O(1) token estimate (~3.5 chars/token or whitespace words) used
/// to trigger tool pre-filtering and compaction checks without per-turn tokenization overhead.
pub fn estimate_token_count(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    let approx_chars = text.len().div_ceil(4);
    let approx_words = text.split_whitespace().count();
    approx_chars.max(approx_words)
}

pub fn should_filter_tool_text(
    text: &str,
    threshold_tokens: usize,
) -> bool {
    estimate_token_count(text) >= threshold_tokens
}

pub fn build_tool_filter_prompt(tool_output: &str) -> String {
    let truncated = truncate_chars(tool_output, MAX_SIDECAR_INPUT_CHARS);
    format!(
        "Compress this raw tool output for a coding agent. Preserve exact file paths, \
         line numbers, failing assertions, compiler/test error messages, and concise diffs. \
         Drop boilerplate and repeated log noise.\n\n{truncated}"
    )
}

pub fn fallback_tool_excerpt(
    tool_output: &str,
    threshold_tokens: usize,
) -> String {
    let total_chars = tool_output.chars().count();
    let head = truncate_chars(tool_output, 1_800);
    let tail = tail_chars(tool_output, 1_200);
    format!(
        "[Tool output filtered (exceeded {threshold_tokens}-token budget, {total_chars} chars -> head+tail excerpt)]\n\
         {head}\n...\n{tail}"
    )
}

fn truncate_chars(
    text: &str,
    max_chars: usize,
) -> &str {
    match text.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => &text[..byte_idx],
        None => text,
    }
}

fn tail_chars(
    text: &str,
    max_chars: usize,
) -> &str {
    let total = text.chars().count();
    if total <= max_chars {
        return text;
    }
    let skip = total - max_chars;
    match text.char_indices().nth(skip) {
        Some((byte_idx, _)) => &text[byte_idx..],
        None => text,
    }
}

async fn run_sidecar_prompt(
    sidecar: &ChatModelSession,
    arbiter: Option<&GpuPriorityArbiter>,
    prompt: String,
    token_limit: u32,
) -> Option<String> {
    let _sidecar_guard = match arbiter {
        Some(arb) => Some(arb.acquire_sidecar_async().await),
        None => None,
    };
    let session: &AsyncMutex<ChatSession> = &sidecar.session;
    let session = session.lock().await;
    if session.reset().await.is_err() {
        return None;
    }
    let config =
        ChatReplyConfig::default().with_token_limit(Some(token_limit)).with_sampling_method(SamplingMethod::Greedy { temperature: None, top_k: None, top_p: None, min_p: None, repetition_penalty: None, suffix_repetition_length: None, presence_penalty: None, frequency_penalty: None });
    let input = vec![ChatMessage::user().with_text(prompt)];
    let stream = session.reply_with_stream(input, config).await;
    let mut final_text = None;
    while let Some(chunk) = stream.next().await {
        match chunk {
            ChatSessionStreamChunk::Replies {
                replies,
            } => {
                if let Some(reply) = replies.last() {
                    final_text = reply.message.text();
                }
            },
            ChatSessionStreamChunk::Error {
                ..
            } => return None,
            ChatSessionStreamChunk::ToolResults {
                ..
            } => {},
        }
    }
    final_text.map(|t| t.trim().to_string()).filter(|t| !t.is_empty())
}

/// Filters raw `tool` messages exceeding `config.tool_filter_threshold_tokens`
/// through `lfm3-sidecar` (with deterministic cache hits so repeated client turns
/// preserve prefix-cache identity). Returns count of newly compressed tool messages.
pub async fn maybe_filter_tool_outputs(
    messages: &mut [OaiMessage],
    sidecar: Option<&ChatModelSession>,
    arbiter: Option<&GpuPriorityArbiter>,
    cache: &Arc<Mutex<ToolOutputFilterCache>>,
    config: CompactorConfig,
) -> usize {
    let mut filtered_count = 0usize;
    for msg in messages.iter_mut() {
        let is_tool = msg.role == "tool" || msg.tool_call_id.is_some();
        if !is_tool {
            continue;
        }
        let raw_text = msg.text();
        if !should_filter_tool_text(&raw_text, config.tool_filter_threshold_tokens) {
            continue;
        }
        let key = hash_text(&raw_text);
        let cached = {
            let mut cache = cache.lock().unwrap();
            cache.get(key).map(str::to_string)
        };
        let compressed = if let Some(hit) = cached {
            hit
        } else {
            let prompt = build_tool_filter_prompt(&raw_text);
            let generated = match sidecar {
                Some(sc) => run_sidecar_prompt(sc, arbiter, prompt, 512).await,
                None => None,
            };
            let summary = match generated {
                Some(summary) => format!(
                    "[Filtered by lfm3-sidecar from {} chars -> {} chars]\n{}",
                    raw_text.chars().count(),
                    summary.chars().count(),
                    summary,
                ),
                None => fallback_tool_excerpt(&raw_text, config.tool_filter_threshold_tokens),
            };
            cache.lock().unwrap().insert(key, summary.clone());
            summary
        };
        msg.content = vec![OaiContentPart::Text(compressed)];
        filtered_count += 1;
    }
    filtered_count
}

fn estimate_messages_tokens(messages: &[OaiMessage]) -> usize {
    messages
        .iter()
        .map(|m| {
            let content_tokens = estimate_token_count(&m.text());
            let reasoning_tokens = m.reasoning_content.as_deref().map_or(0, estimate_token_count);
            content_tokens + reasoning_tokens + 8
        })
        .sum()
}

fn format_episodes_for_summary(episodes: &[OaiMessage]) -> String {
    let mut out = String::new();
    for msg in episodes {
        out.push_str("### ");
        out.push_str(&msg.role);
        out.push('\n');
        let text = msg.text();
        if !text.is_empty() {
            out.push_str(&text);
            out.push('\n');
        }
        if let Some(calls) = &msg.tool_calls {
            for call in calls {
                out.push_str("tool_call: ");
                out.push_str(&call.function.name);
                out.push('\n');
            }
        }
    }
    bound_sidecar_input(&out)
}

fn bound_sidecar_input(text: &str) -> String {
    let total_chars = text.chars().count();
    if total_chars <= MAX_SIDECAR_INPUT_CHARS {
        return text.to_string();
    }

    let marker = "\n[Middle of episode history omitted to fit sidecar input; beginning and latest episode excerpts preserved.]\n";
    let available = MAX_SIDECAR_INPUT_CHARS.saturating_sub(marker.chars().count());
    let head_chars = available / 2;
    let tail_len = available - head_chars;
    let head = truncate_chars(text, head_chars);
    let tail = tail_chars(text, tail_len);
    format!("{head}{marker}{tail}")
}

/// Checks whether `MemoryGovernor` crossed the high watermark (`38.5 GiB`) or the
/// session exceeded `config.compaction_token_threshold`, and when triggered, summarizes
/// completed middle episodes into `SESSION_STATE.md` while keeping Anchor `C0` and the
/// most recent active turns intact.
pub async fn maybe_compact_episodes(
    messages: &mut Vec<OaiMessage>,
    coder: Option<&ChatModelSession>,
    sidecar: Option<&ChatModelSession>,
    arbiter: Option<&GpuPriorityArbiter>,
    governor: Option<&MemoryGovernor>,
    config: CompactorConfig,
) -> Option<String> {
    maybe_compact_episodes_with_control(
        messages,
        coder.map(|coder| coder as &dyn EpisodeCompactionSession),
        sidecar,
        arbiter,
        governor,
        config,
    )
    .await
}

async fn maybe_compact_episodes_with_control(
    messages: &mut Vec<OaiMessage>,
    coder: Option<&dyn EpisodeCompactionSession>,
    sidecar: Option<&ChatModelSession>,
    arbiter: Option<&GpuPriorityArbiter>,
    governor: Option<&MemoryGovernor>,
    config: CompactorConfig,
) -> Option<String> {
    let watermark_hit = governor.is_some_and(MemoryGovernor::needs_compaction);
    let actual_token_count = if let Some(coder) = coder {
        coder.current_token_count().await
    } else {
        None
    };
    let token_count = actual_token_count.unwrap_or_else(|| estimate_messages_tokens(messages));
    let token_budget_hit = token_count >= config.compaction_token_threshold;
    if !watermark_hit && !token_budget_hit {
        return None;
    }

    let anchor_end = messages.iter().take_while(|m| m.role == "system" || m.role == "developer").count();
    if messages.len() <= anchor_end + RECENT_KEEP_MESSAGES + 1 {
        return None;
    }
    let tail_start = messages.len() - RECENT_KEEP_MESSAGES;
    let middle = &messages[anchor_end..tail_start];
    if middle.is_empty() {
        return None;
    }

    if let Some(coder) = coder {
        let compacted = coder.compact_to_anchor_c0().await;
        match compacted {
            Ok(Some(report)) => {
                coder.mark_checkpoint_rewound().await;
                tracing::info!(
                    restored_anchor_tokens = report.anchor_c0_tokens,
                    unmapped_sparse_bytes = report.reclaimed_sparse_bytes,
                    rewind_elapsed_us = report.rewind_elapsed_us,
                    "rewound coder session to Anchor C0 before episode compaction"
                );
            },
            _ => {
                // A cold session reset is reserved for the case where no usable
                // Anchor C0 checkpoint is available through the backend.
                if coder.reset().await.is_err() {
                    return None;
                }
                tracing::warn!("Anchor C0 unavailable; reset coder session before episode compaction");
            },
        }
    }

    let episodes_text = format_episodes_for_summary(middle);
    let summary = if let Some(sc) = sidecar {
        let prompt = build_session_state_compaction_prompt(&episodes_text);
        run_sidecar_prompt(sc, arbiter, prompt, 768).await.unwrap_or_else(|| {
            format!("Compacted {} messages:\n{}", middle.len(), truncate_chars(&episodes_text, 2_000))
        })
    } else {
        format!("SESSION_STATE.md (compacted {} messages):\n{}", middle.len(), truncate_chars(&episodes_text, 2_000))
    };

    let mut compacted = Vec::with_capacity(anchor_end + 1 + RECENT_KEEP_MESSAGES);
    compacted.extend(messages[..anchor_end].iter().cloned());
    compacted.push(OaiMessage {
        role: "user".to_string(),
        content: vec![OaiContentPart::Text(format!("SESSION_STATE.md (compacted by lfm3-sidecar):\n{summary}"))],
        reasoning_content: None,
        tool_calls: None,
        tool_call_id: None,
    });
    compacted.extend(messages[tail_start..].iter().cloned());
    *messages = compacted;
    Some(summary)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use shoji::traits::backend::SessionCompactionReport;
    use uzu_engine::engine::governor::{MemoryGovernorConfig, ModelRole};

    use super::*;

    #[test]
    fn tool_output_filter_cache_keeps_hot_hits_across_capacity_insertions() {
        let mut cache = ToolOutputFilterCache::default();
        cache.insert(1, "one".to_string());
        cache.insert(2, "two".to_string());
        assert_eq!(cache.get(1), Some("one"));

        for key in 3..=(MAX_FILTER_CACHE_ENTRIES as u64 + 1) {
            cache.insert(key, format!("value-{key}"));
        }
        assert_eq!(cache.get(1), Some("one"));
    }

    fn oai_msg(
        role: &str,
        text: &str,
    ) -> OaiMessage {
        OaiMessage {
            role: role.to_string(),
            content: vec![OaiContentPart::Text(text.to_string())],
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: (role == "tool").then(|| "call_1".to_string()),
        }
    }

    struct TestEpisodeSession {
        token_count: usize,
        report: SessionCompactionReport,
        compact_calls: AtomicUsize,
        reset_calls: AtomicUsize,
        rewound_marks: AtomicUsize,
    }

    impl EpisodeCompactionSession for TestEpisodeSession {
        fn current_token_count(&self) -> BoxFuture<'_, Option<usize>> {
            Box::pin(async move { Some(self.token_count) })
        }

        fn compact_to_anchor_c0(&self) -> BoxFuture<'_, Result<Option<SessionCompactionReport>, String>> {
            Box::pin(async move {
                self.compact_calls.fetch_add(1, Ordering::SeqCst);
                Ok(Some(self.report))
            })
        }

        fn reset(&self) -> BoxFuture<'_, Result<(), String>> {
            Box::pin(async move {
                self.reset_calls.fetch_add(1, Ordering::SeqCst);
                Ok(())
            })
        }

        fn mark_checkpoint_rewound(&self) -> BoxFuture<'_, ()> {
            Box::pin(async move {
                self.rewound_marks.fetch_add(1, Ordering::SeqCst);
            })
        }
    }

    #[tokio::test]
    async fn tool_output_filter_compresses_above_2k_tokens_and_hits_cache() {
        let big_log = (0..600)
            .map(|i| format!("src/lib.rs:{i}: note: matching token word_{i} extra words"))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(should_filter_tool_text(&big_log, DEFAULT_TOOL_FILTER_THRESHOLD_TOKENS));

        let cache = Arc::new(Mutex::new(ToolOutputFilterCache::default()));
        let mut msgs_turn1 = vec![oai_msg("system", "sys"), oai_msg("tool", &big_log)];
        let count1 = maybe_filter_tool_outputs(&mut msgs_turn1, None, None, &cache, CompactorConfig::default()).await;
        assert_eq!(count1, 1);
        assert!(msgs_turn1[1].text().len() < big_log.len() / 3);
        assert_eq!(cache.lock().unwrap().len(), 1);

        // Turn 2 echoes the same raw log and must reuse the identical compressed string from cache.
        let mut msgs_turn2 = vec![oai_msg("system", "sys"), oai_msg("tool", &big_log)];
        let count2 = maybe_filter_tool_outputs(&mut msgs_turn2, None, None, &cache, CompactorConfig::default()).await;
        assert_eq!(count2, 1);
        assert_eq!(msgs_turn1[1].text(), msgs_turn2[1].text());
    }

    #[tokio::test]
    async fn governor_watermark_triggers_anchor_c0_episode_compaction() {
        let gov = MemoryGovernor::new(MemoryGovernorConfig {
            wired_limit_bytes: 1000,
            high_watermark_bytes: 800,
            critical_watermark_bytes: 950,
        });
        let _guard = gov.try_reserve("qwen4", ModelRole::MainCoder, 850).unwrap();
        assert!(gov.needs_compaction());

        let mut msgs = vec![
            oai_msg("system", "Anchor C0 system + tools"),
            oai_msg("user", "episode 1 start"),
            oai_msg("assistant", "episode 1 work"),
            oai_msg("tool", "episode 1 test ok"),
            oai_msg("user", "recent user"),
            oai_msg("assistant", "recent assistant"),
            oai_msg("tool", "recent tool"),
            oai_msg("user", "current question"),
        ];
        let summary = maybe_compact_episodes(&mut msgs, None, None, None, Some(&gov), CompactorConfig::default())
            .await
            .expect("watermark must trigger compaction");
        assert!(summary.contains("SESSION_STATE.md"));
        assert_eq!(msgs[0].text(), "Anchor C0 system + tools");
        assert!(msgs[1].text().contains("SESSION_STATE.md"));
        assert_eq!(msgs.last().unwrap().text(), "current question");
        assert_eq!(msgs.len(), 6);
    }

    #[tokio::test]
    async fn session_control_count_triggers_anchor_c0_compaction_without_reset() {
        let coder = TestEpisodeSession {
            token_count: 10_000,
            report: SessionCompactionReport {
                pre_compaction_tokens: 10_000,
                anchor_c0_tokens: 512,
                reclaimed_sparse_bytes: 4096,
                rewind_elapsed_us: 82,
            },
            compact_calls: AtomicUsize::new(0),
            reset_calls: AtomicUsize::new(0),
            rewound_marks: AtomicUsize::new(0),
        };
        let mut messages = vec![
            oai_msg("system", "stable system + tools + repo map"),
            oai_msg("user", "episode 1 start"),
            oai_msg("assistant", "episode 1 work"),
            oai_msg("tool", "episode 1 test ok"),
            oai_msg("user", "recent user"),
            oai_msg("assistant", "recent assistant"),
            oai_msg("tool", "recent tool"),
            oai_msg("user", "current question"),
        ];
        let original_count = messages.len();
        let summary = maybe_compact_episodes_with_control(
            &mut messages,
            Some(&coder),
            None,
            None,
            None,
            CompactorConfig {
                tool_filter_threshold_tokens: usize::MAX,
                compaction_token_threshold: 9_000,
            },
        )
        .await
        .expect("actual session token count should trigger compaction");

        assert!(summary.contains("SESSION_STATE.md"));
        assert_eq!(coder.compact_calls.load(Ordering::SeqCst), 1);
        assert_eq!(coder.rewound_marks.load(Ordering::SeqCst), 1);
        assert_eq!(coder.reset_calls.load(Ordering::SeqCst), 0, "successful Anchor C0 restore must avoid reset");
        assert_eq!(messages.len(), original_count - 2);
        assert_eq!(messages[1].role, "user");
        assert!(messages[1].text().contains("SESSION_STATE.md"));
        assert_eq!(messages.last().unwrap().text(), "current question");
    }

    #[test]
    fn sidecar_episode_input_over_48k_keeps_a_bounded_tail_and_marks_omission() {
        let payload = format!("{}LATEST_EPISODE_SENTINEL", "x".repeat(52_000));
        let formatted = format_episodes_for_summary(&[oai_msg("assistant", &payload)]);
        assert!(formatted.chars().count() <= MAX_SIDECAR_INPUT_CHARS);
        assert!(formatted.contains("Middle of episode history omitted"));
        assert!(formatted.ends_with("LATEST_EPISODE_SENTINEL\n"));
    }
}
