use std::{
    collections::HashMap,
    pin::Pin,
    str::FromStr,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
};

use rocket::{
    Request, State,
    data::{ByteUnit, Data},
    futures::Stream,
    http::{ContentType, Status},
    post,
    response::{
        Responder, status,
        stream::{ByteStream, Event, EventStream},
    },
    serde::json::Json,
};
use serde::{Deserialize, Serialize};
use tokio::sync::{Mutex, mpsc, oneshot};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tracing::Instrument;
use uzu::{
    session::chat::{ChatSession, ChatSessionError, ChatSessionStream, ChatSessionStreamChunk, UNPARSED_ARGUMENTS_KEY},
    types::{
        basic::{BackendError, Grammar, ReasoningEffort, SamplingMethod, SamplingSeed},
        session::chat::{
            ChatContentBlock, ChatMessage, ChatReplyConfig, ChatReplyFinishReason, ChatReplyStats, ChatRole,
        },
    },
};
use uzu_engine::engine::governor::{GpuPriorityArbiter, MemoryGovernor};

use crate::{
    common::thinking::ThinkingSupport,
    server::{
        ServerState,
        batch_scheduler::BatchScheduler,
        chat_tool_calls::{
            OaiTool, OaiToolCall, ToolCallStreamer, ToolParameterTypes, backfill_tool_result_names, choose_tools,
            coerce_tool_call, insert_tools_message, oai_tool_call, parse_parameter_text, reply_tool_calls,
            to_tool_call, tool_call_result_block, tool_choice_forces_function, tool_choice_is_required,
            tool_parameter_types, withhold_stream_text,
        },
        compactor::{
            CompactionOutcome, CompactorConfig, EpisodeSummaryCache, ToolOutputFilterCache, maybe_compact_episodes,
            maybe_filter_tool_outputs,
        },
        content_part::{OaiContentPart, deserialize_message_content},
        error::{OaiError, OaiErrorResponse, strip_backend_prefixes},
        request_info::{CacheBypass, RequestInfo, ToolFilterBypass},
        request_log::RequestLog,
        tool_recovery::{ToolRecovery, candidate_texts, hold_boundary},
    },
};

pub(crate) const CODER_FAST_MODEL: &str = "qwen4-coder-fast";
pub(crate) const CODER_DEFAULT_MODEL: &str = "qwen4-coder";
pub(crate) const CODER_DEEP_MODEL: &str = "qwen4-coder-deep";
pub(crate) const SIDECAR_MODEL_ALIAS: &str = "lfm3-sidecar";
pub(crate) const DEFAULT_MAX_BODY_MB: u64 = 64;
/// Output-token ceiling used when the model's context length is not known.
pub(crate) const FALLBACK_MAX_OUTPUT_TOKENS: u32 = 262_144;
const DEFAULT_TEMPERATURE: f64 = 0.7;
const DEFAULT_TOP_P: f64 = 0.95;

pub struct ChatModelSession {
    pub model_name: String,
    pub session: Arc<Mutex<ChatSession>>,
    pub thinking_support: ThinkingSupport,
    pub prefix_cache: bool,
    /// Set by an `X-M4-Cache: off` request: the session now holds state that request wrote, so the
    /// next request that uses the cache resets the session first instead of reading it.
    pub cache_tainted: Arc<AtomicBool>,
    /// Architectural context length of this model when known; bounds requested output tokens.
    pub context_length: Option<u32>,
    /// Whether this model loaded with an ANE LFM3 prefill binding (always false without `--enable-ane-lfm3`,
    /// the `ane` feature, or a successful ANE compile). Used only by `--sidecar-routing auto`.
    pub ane_prefill: bool,
}

/// Opt-in server hardening knobs. `Default` is today's behaviour.
pub struct ChatOptions {
    /// Largest accepted request body, in MiB.
    pub max_body_mb: u64,
    /// Reject `n > 1` and malformed `stop` (not a string or up to 4 strings) instead of ignoring them.
    pub strict_openai_params: bool,
    /// Keep quoted tool-call tags as text and recover drifted trailing calls.
    pub tool_call_recovery: bool,
    /// Most coder requests allowed to wait for the session before 429; `None` is unlimited.
    pub max_queued_requests: Option<usize>,
}

impl Default for ChatOptions {
    fn default() -> Self {
        Self {
            max_body_mb: DEFAULT_MAX_BODY_MB,
            strict_openai_params: false,
            tool_call_recovery: false,
            max_queued_requests: None,
        }
    }
}

pub struct ChatState {
    pub coder: ChatModelSession,
    pub sidecar: Option<ChatModelSession>,
    pub batch_scheduler: Option<BatchScheduler>,
    pub arbiter: Option<GpuPriorityArbiter>,
    pub governor: Option<Arc<MemoryGovernor>>,
    pub tool_filter_cache: Arc<std::sync::Mutex<ToolOutputFilterCache>>,
    pub episode_summary_cache: Arc<std::sync::Mutex<EpisodeSummaryCache>>,
    pub compactor: CompactorConfig,
    pub options: ChatOptions,
    /// Coder requests currently waiting for (or holding) a place in the session queue.
    pub queued_requests: Arc<AtomicUsize>,
}

struct ResolvedRoute<'a> {
    target: &'a ChatModelSession,
    response_model: String,
    default_effort: Option<ReasoningEffort>,
    default_thinking_budget: Option<u32>,
    is_sidecar: bool,
}

fn thinking_budget_for_effort(effort: ReasoningEffort) -> Option<u32> {
    match effort {
        ReasoningEffort::Disabled => Some(0),
        ReasoningEffort::Low => Some(1024),
        ReasoningEffort::Medium => Some(3072),
        ReasoningEffort::Default | ReasoningEffort::High => Some(6144),
        ReasoningEffort::XHigh => Some(16384),
    }
}

fn supports_thinking(support: ThinkingSupport) -> bool {
    !matches!(support, ThinkingSupport::Unsupported)
}

fn resolve_route<'a>(
    requested_model: Option<&str>,
    chat: &'a ChatState,
) -> Result<ResolvedRoute<'a>, (&'static str, String)> {
    match requested_model {
        Some(SIDECAR_MODEL_ALIAS) => match &chat.sidecar {
            Some(sidecar) => Ok(ResolvedRoute {
                target: sidecar,
                response_model: SIDECAR_MODEL_ALIAS.to_string(),
                default_effort: Some(ReasoningEffort::Disabled),
                default_thinking_budget: Some(0),
                is_sidecar: true,
            }),
            None => Err(("model_not_found", "lfm3-sidecar requested but no --sidecar-model is loaded".to_string())),
        },
        Some(name) if chat.sidecar.as_ref().is_some_and(|sidecar| sidecar.model_name == name) => {
            let sidecar = chat.sidecar.as_ref().unwrap();
            Ok(ResolvedRoute {
                target: sidecar,
                response_model: sidecar.model_name.clone(),
                default_effort: Some(ReasoningEffort::Disabled),
                default_thinking_budget: Some(0),
                is_sidecar: true,
            })
        },
        Some(CODER_FAST_MODEL) => Ok(ResolvedRoute {
            target: &chat.coder,
            response_model: CODER_FAST_MODEL.to_string(),
            default_effort: supports_thinking(chat.coder.thinking_support).then_some(ReasoningEffort::Low),
            default_thinking_budget: supports_thinking(chat.coder.thinking_support).then_some(1024),
            is_sidecar: false,
        }),
        Some(CODER_DEFAULT_MODEL) => Ok(ResolvedRoute {
            target: &chat.coder,
            response_model: CODER_DEFAULT_MODEL.to_string(),
            default_effort: supports_thinking(chat.coder.thinking_support).then_some(ReasoningEffort::High),
            default_thinking_budget: supports_thinking(chat.coder.thinking_support).then_some(6144),
            is_sidecar: false,
        }),
        Some(CODER_DEEP_MODEL) => Ok(ResolvedRoute {
            target: &chat.coder,
            response_model: CODER_DEEP_MODEL.to_string(),
            default_effort: supports_thinking(chat.coder.thinking_support).then_some(ReasoningEffort::XHigh),
            default_thinking_budget: supports_thinking(chat.coder.thinking_support).then_some(16384),
            is_sidecar: false,
        }),
        None => Ok(ResolvedRoute {
            target: &chat.coder,
            response_model: chat.coder.model_name.clone(),
            default_effort: None,
            default_thinking_budget: supports_thinking(chat.coder.thinking_support).then_some(6144),
            is_sidecar: false,
        }),
        Some(name) if name == chat.coder.model_name => Ok(ResolvedRoute {
            target: &chat.coder,
            response_model: chat.coder.model_name.clone(),
            default_effort: None,
            default_thinking_budget: supports_thinking(chat.coder.thinking_support).then_some(6144),
            is_sidecar: false,
        }),
        Some(unknown) => Err(("model_not_found", format!("Model '{unknown}' is not loaded on this server"))),
    }
}

#[derive(Deserialize, Clone)]
pub struct OaiMessage {
    pub role: String,
    #[serde(default, deserialize_with = "deserialize_message_content")]
    pub content: Vec<OaiContentPart>,
    // vLLM-style reasoning channel.
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<OaiToolCall>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
}

/// Concatenated text parts, moving the string out when there is exactly one part.
fn content_text(content: Vec<OaiContentPart>) -> String {
    let mut parts = content.into_iter().filter_map(|part| match part {
        OaiContentPart::Text(text) => Some(text),
        OaiContentPart::Image(_) => None,
    });
    let Some(mut text) = parts.next() else {
        return String::new();
    };
    for part in parts {
        text.push_str(&part);
    }
    text
}

impl OaiMessage {
    pub(crate) fn text(&self) -> String {
        self.content
            .iter()
            .filter_map(|part| match part {
                OaiContentPart::Text(text) => Some(text.as_str()),
                OaiContentPart::Image(_) => None,
            })
            .collect()
    }

    fn has_image(&self) -> bool {
        self.content.iter().any(|part| matches!(part, OaiContentPart::Image(_)))
    }
}

#[derive(Serialize, Clone)]
pub struct OaiReplyMessage {
    pub role: String,
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<OaiToolCall>>,
}

#[derive(Deserialize)]
pub struct ChatCompletionRequest {
    pub messages: Vec<OaiMessage>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub max_completion_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub top_p: Option<f64>,
    #[serde(default)]
    pub top_k: Option<i64>,
    #[serde(default)]
    pub seed: Option<i64>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    // Raw value (not typed) so a bad response_format is our 400, not Rocket's 422.
    #[serde(default)]
    pub response_format: Option<serde_json::Value>,
    #[serde(default)]
    pub tools: Option<Vec<OaiTool>>,
    // Raw value like response_format: a bad tool_choice is our 400, not Rocket's 422.
    #[serde(default)]
    pub tool_choice: Option<serde_json::Value>,
    // Raw value like response_format: a bad reasoning_effort is our 400, not Rocket's 422.
    #[serde(default)]
    pub reasoning_effort: Option<serde_json::Value>,
    // vLLM-style thinking switch. Raw values like reasoning_effort: malformed ones are our 400.
    #[serde(default)]
    pub enable_thinking: Option<serde_json::Value>,
    // vLLM-style container; only its enable_thinking key is honored, other keys are ignored.
    #[serde(default)]
    pub chat_template_kwargs: Option<serde_json::Value>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub max_thinking_tokens: Option<u32>,
    // `n` is not implemented (one choice is generated). Raw value: rejected under
    // `--strict-openai-params` when not 1; otherwise ignored with a one-time warning (as are
    // logprobs and parallel_tool_calls, which are not even parsed).
    #[serde(default)]
    pub n: Option<serde_json::Value>,
    // OpenAI stop sequences: a string or an array of up to 4 strings. Raw value, see
    // `parse_stop_sequences`; implemented by `StopMatcher` on the assistant content text.
    #[serde(default)]
    pub stop: Option<serde_json::Value>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseFormat {
    Text,
    JsonObject,
    JsonSchema {
        json_schema: JsonSchemaFormat,
    },
}

#[derive(Deserialize)]
pub struct JsonSchemaFormat {
    pub schema: serde_json::Value,
}

#[derive(Serialize, Clone)]
pub struct ChatCompletionChoice {
    pub index: u32,
    pub message: OaiReplyMessage,
    pub finish_reason: String,
}

#[derive(Serialize, Clone)]
pub struct ChatCompletionPromptTokensDetails {
    pub cached_tokens: u32,
}

#[derive(Serialize, Clone, Default)]
pub struct ChatCompletionUsage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<ChatCompletionPromptTokensDetails>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spec_verify_ct: Option<u32>,
    /// Tokens produced per decode forward pass (speculation efficiency).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spec_tokens_per_pass: Option<f64>,
    /// Prompt-lookup counters; absent when lookup drafted nothing.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spec_lookup_passes: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spec_lookup_accepted: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spec_lookup_proposed: Option<u32>,
}

#[derive(Serialize, Clone)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub model: String,
    pub choices: Vec<ChatCompletionChoice>,
    pub usage: ChatCompletionUsage,
}

#[derive(Serialize, Default)]
struct StreamDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<OaiToolCall>>,
}

#[derive(Serialize)]
struct StreamChoice {
    index: u32,
    delta: StreamDelta,
    finish_reason: Option<String>,
}

#[derive(Serialize)]
struct ChatCompletionChunk {
    id: String,
    object: String,
    created: i64,
    model: String,
    choices: Vec<StreamChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<ChatCompletionUsage>,
}

pub enum ChatCompletionResult {
    // The single JSON body arrives as a stream: Rocket only surfaces a client
    // disconnect by dropping the body stream, which is the blocking path's one
    // signal to cancel a generation nobody is waiting for.
    Json(Status, ByteStream<Pin<Box<dyn Stream<Item = Vec<u8>> + Send>>>),
    Stream(EventStream<Pin<Box<dyn Stream<Item = Event> + Send>>>),
    Error(status::Custom<Json<OaiErrorResponse>>),
}

impl<'r> Responder<'r, 'r> for ChatCompletionResult {
    fn respond_to(
        self,
        request: &'r Request<'_>,
    ) -> rocket::response::Result<'r> {
        match self {
            ChatCompletionResult::Json(status, body) => {
                let mut response = (ContentType::JSON, body).respond_to(request)?;
                response.set_status(status);
                Ok(response)
            },
            ChatCompletionResult::Stream(stream) => stream.respond_to(request),
            ChatCompletionResult::Error(error) => error.respond_to(request),
        }
    }
}

/// Test helper that keeps the borrowed form; production moves the messages with `into_chat_messages`.
#[cfg(test)]
fn to_chat_messages(messages: &[OaiMessage]) -> Vec<ChatMessage> {
    into_chat_messages(messages.to_vec())
}

/// Converts by value: text and image bytes move into the engine messages instead of being
/// cloned, which matters for large tool outputs and base64 images.
fn into_chat_messages(messages: Vec<OaiMessage>) -> Vec<ChatMessage> {
    merge_adjacent_system_messages(messages.into_iter().map(to_chat_message))
}

fn to_chat_message(message: OaiMessage) -> ChatMessage {
    let OaiMessage {
        role,
        content,
        reasoning_content,
        tool_calls,
        tool_call_id,
    } = message;
    let mut chat_message = ChatMessage::for_role(to_chat_role(&role));
    // Block order matches how the session stores generated replies
    // (reasoning, then text, then tool calls) so a client that echoes
    // reasoning back keeps the message prefix intact.
    if let Some(reasoning) = reasoning_content.filter(|reasoning| !reasoning.is_empty()) {
        chat_message = chat_message.with_reasoning(reasoning);
    }
    if let Some(identifier) = &tool_call_id {
        let result = tool_call_result_block(identifier, content_text(content));
        chat_message = chat_message.with_block(result);
    } else {
        for part in content {
            chat_message = match part {
                OaiContentPart::Text(text) if text.is_empty() => chat_message,
                OaiContentPart::Text(text) => chat_message.with_text(text),
                OaiContentPart::Image(bytes) => chat_message.with_block(ChatContentBlock::Image {
                    bytes,
                }),
            };
        }
    }
    for tool_call in tool_calls.iter().flatten() {
        chat_message = chat_message.with_tool_call(to_tool_call(tool_call));
    }
    chat_message
}

// OpenAI clients send their instructions as `developer` (the system role of o1 and
// newer; OpenAI treats it as system for other models). The engine's developer slot
// carries only the tool declarations (see insert_tools_message), so client
// instructions go to the system message.
fn to_chat_role(role: &str) -> ChatRole {
    match ChatRole::from_str(role).unwrap_or(ChatRole::User {}) {
        ChatRole::Developer {} => ChatRole::System {},
        role => role,
    }
}

// A client may send both system and developer instructions, but templates reject two
// system messages in a row. Their texts join into one block: with two, templates get a
// list instead of a string and Harmony concatenates them without a separator.
fn merge_adjacent_system_messages(messages: impl Iterator<Item = ChatMessage>) -> Vec<ChatMessage> {
    let mut merged: Vec<ChatMessage> = Vec::new();
    for message in messages {
        match merged.last_mut() {
            Some(previous) if previous.role == ChatRole::System {} && message.role == ChatRole::System {} => {
                append_system_content(previous, message.content);
            },
            _ => merged.push(message),
        }
    }
    merged
}

fn append_system_content(
    message: &mut ChatMessage,
    content: Vec<ChatContentBlock>,
) {
    for block in content {
        let existing_text = message.content.iter_mut().find_map(|block| match block {
            ChatContentBlock::Text {
                value,
            } => Some(value),
            _ => None,
        });
        match (block, existing_text) {
            (
                ChatContentBlock::Text {
                    value,
                },
                Some(existing_text),
            ) => {
                existing_text.push_str("\n\n");
                existing_text.push_str(&value);
            },
            (block, _) => message.content.push(block),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum MessageBuildError {
    ToolChoice(String),
    ReasoningEffort(String),
    EnableThinking(String),
    ChatTemplateKwargs(String),
    Content(String),
}

impl MessageBuildError {
    fn param(&self) -> &'static str {
        match self {
            Self::ToolChoice(_) => "tool_choice",
            Self::ReasoningEffort(_) => "reasoning_effort",
            Self::EnableThinking(_) => "enable_thinking",
            Self::ChatTemplateKwargs(_) => "chat_template_kwargs",
            Self::Content(_) => "messages",
        }
    }

    fn code(&self) -> &'static str {
        match self {
            Self::ToolChoice(_) => "invalid_tool_choice",
            Self::ReasoningEffort(_) => "invalid_reasoning_effort",
            Self::EnableThinking(_) => "invalid_enable_thinking",
            Self::ChatTemplateKwargs(_) => "invalid_chat_template_kwargs",
            Self::Content(_) => "invalid_content",
        }
    }

    fn into_detail(self) -> String {
        match self {
            Self::ToolChoice(detail)
            | Self::ReasoningEffort(detail)
            | Self::EnableThinking(detail)
            | Self::ChatTemplateKwargs(detail)
            | Self::Content(detail) => detail,
        }
    }
}

fn parse_reasoning_effort(request: &ChatCompletionRequest) -> Result<Option<ReasoningEffort>, String> {
    let Some(value) = &request.reasoning_effort else {
        return Ok(None);
    };
    let raw = value.as_str().ok_or_else(|| "reasoning_effort must be a string".to_string())?;
    ReasoningEffort::from_str(raw).map(Some)
}

fn parse_enable_thinking(request: &ChatCompletionRequest) -> Result<Option<bool>, MessageBuildError> {
    let top_level = request
        .enable_thinking
        .as_ref()
        .map(|value| {
            value
                .as_bool()
                .ok_or_else(|| MessageBuildError::EnableThinking("enable_thinking must be a boolean".to_string()))
        })
        .transpose()?;
    let template_kwarg = request
        .chat_template_kwargs
        .as_ref()
        .map(|value| {
            let object = value.as_object().ok_or_else(|| {
                MessageBuildError::ChatTemplateKwargs("chat_template_kwargs must be an object".to_string())
            })?;
            object
                .get("enable_thinking")
                .filter(|value| !value.is_null())
                .map(|value| {
                    value.as_bool().ok_or_else(|| {
                        MessageBuildError::EnableThinking(
                            "chat_template_kwargs.enable_thinking must be a boolean".to_string(),
                        )
                    })
                })
                .transpose()
        })
        .transpose()?
        .flatten();
    match (top_level, template_kwarg) {
        (Some(top_level), Some(template_kwarg)) if top_level != template_kwarg => {
            Err(MessageBuildError::EnableThinking(
                "enable_thinking and chat_template_kwargs.enable_thinking disagree".to_string(),
            ))
        },
        (top_level, template_kwarg) => Ok(top_level.or(template_kwarg)),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReasoningSource {
    ReasoningEffort,
    EnableThinking,
}

impl ReasoningSource {
    fn error(
        self,
        detail: String,
    ) -> MessageBuildError {
        match self {
            Self::ReasoningEffort => MessageBuildError::ReasoningEffort(detail),
            Self::EnableThinking => MessageBuildError::EnableThinking(detail),
        }
    }
}

fn requested_reasoning_effort(
    request: &ChatCompletionRequest
) -> Result<Option<(ReasoningEffort, ReasoningSource)>, MessageBuildError> {
    let explicit = parse_reasoning_effort(request).map_err(MessageBuildError::ReasoningEffort)?;
    let enable = parse_enable_thinking(request)?;
    match (explicit, enable) {
        (Some(effort), Some(enable)) if (effort == ReasoningEffort::Disabled) == enable => {
            Err(MessageBuildError::ReasoningEffort(format!(
                "reasoning_effort {effort} conflicts with enable_thinking {enable}"
            )))
        },
        (Some(effort), _) => Ok(Some((effort, ReasoningSource::ReasoningEffort))),
        (None, Some(enable)) => {
            let toggled = if enable {
                ReasoningEffort::Default
            } else {
                ReasoningEffort::Disabled
            };
            Ok(Some((toggled, ReasoningSource::EnableThinking)))
        },
        (None, None) => Ok(None),
    }
}

#[cfg(test)]
pub(crate) fn build_messages(
    request: &ChatCompletionRequest,
    thinking_support: ThinkingSupport,
) -> Result<Vec<ChatMessage>, MessageBuildError> {
    build_messages_with_default_effort(request, thinking_support, None)
}

fn build_messages_with_default_effort(
    request: &ChatCompletionRequest,
    thinking_support: ThinkingSupport,
    route_default_effort: Option<ReasoningEffort>,
) -> Result<Vec<ChatMessage>, MessageBuildError> {
    build_messages_owned(request, request.messages.clone(), thinking_support, route_default_effort)
}

/// Same as `build_messages_with_default_effort`, but takes the request's messages by value so
/// their text and images move into the engine messages. `request.messages` is not read here.
fn build_messages_owned(
    request: &ChatCompletionRequest,
    oai_messages: Vec<OaiMessage>,
    thinking_support: ThinkingSupport,
    route_default_effort: Option<ReasoningEffort>,
) -> Result<Vec<ChatMessage>, MessageBuildError> {
    let tools =
        choose_tools(request.tools.as_deref(), request.tool_choice.as_ref()).map_err(MessageBuildError::ToolChoice)?;
    if let Some(message) = oai_messages.iter().find(|message| message.has_image() && message.role != "user") {
        if message.role == "tool" {
            return Err(MessageBuildError::Content(
                "image_url content parts are not supported for tool-role messages; send the image in a user message instead".to_string(),
            ));
        }
        return Err(MessageBuildError::Content(format!(
            "image_url content parts are only supported in user messages, got role: {}",
            message.role
        )));
    }

    let mut messages = into_chat_messages(oai_messages);
    let requested = match requested_reasoning_effort(request)? {
        Some(pair) => Some(pair),
        None if request.max_thinking_tokens.is_some_and(|budget| budget > 0) => {
            Some((ReasoningEffort::Default, ReasoningSource::ReasoningEffort))
        },
        None => route_default_effort.map(|effort| (effort, ReasoningSource::ReasoningEffort)),
    };
    if let Some((effort, source)) = requested {
        let fulfilled = thinking_support.fulfill_requested_effort(effort).map_err(|detail| source.error(detail))?;
        if let Some(effort) = fulfilled {
            // The engine reads the effort from a reasoning_effort block carried on a system
            // message. Merge into a leading system message when the client sent one:
            // templates reject two system messages in a row.
            match messages.first_mut() {
                Some(first) if first.role == (ChatRole::System {}) => {
                    *first = first.clone().with_reasoning_effort(effort);
                },
                _ => messages.insert(0, ChatMessage::system().with_reasoning_effort(effort)),
            }
        }
    }
    backfill_tool_result_names(&mut messages);
    insert_tools_message(&mut messages, &tools);
    Ok(messages)
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ResponseFormatError {
    InvalidResponseFormat(String),
    InvalidJsonSchema(String),
}

impl ResponseFormatError {
    fn message(&self) -> String {
        match self {
            ResponseFormatError::InvalidResponseFormat(detail) => {
                format!("response_format is not a recognized object: {detail}")
            },
            ResponseFormatError::InvalidJsonSchema(detail) => {
                format!("response_format.json_schema.schema is not a valid JSON Schema: {detail}")
            },
        }
    }

    fn code(&self) -> &'static str {
        match self {
            ResponseFormatError::InvalidResponseFormat(_) => "invalid_response_format",
            ResponseFormatError::InvalidJsonSchema(_) => "invalid_json_schema",
        }
    }
}

fn invalid_request_response(
    param: &str,
    code: &str,
    message: String,
) -> ChatCompletionResult {
    ChatCompletionResult::Error(status::Custom(
        Status::BadRequest,
        Json(OaiErrorResponse {
            error: OaiError {
                message,
                kind: "invalid_request_error".to_string(),
                param: Some(param.to_string()),
                code: Some(code.to_string()),
            },
        }),
    ))
}

fn json_schema_grammar(json_schema: &JsonSchemaFormat) -> Result<Grammar, ResponseFormatError> {
    jsonschema::meta::validate(&json_schema.schema)
        .map_err(|error| ResponseFormatError::InvalidJsonSchema(error.to_string()))?;
    let schema = serde_json::to_string(&json_schema.schema)
        .map_err(|error| ResponseFormatError::InvalidResponseFormat(error.to_string()))?;
    Ok(Grammar::JsonSchema {
        schema,
    })
}

/// Wrong-typed values already fail JSON extraction; out-of-range numbers would
/// otherwise reach the sampler unchecked (a huge temperature generates garbage
/// with HTTP 200).
fn validate_sampling(request: &ChatCompletionRequest) -> Result<(), (&'static str, String)> {
    if let Some(temperature) = request.temperature
        && !(0.0..=2.0).contains(&temperature)
    {
        return Err(("temperature", format!("temperature must be between 0 and 2, got {temperature}")));
    }
    if let Some(top_p) = request.top_p
        && !(top_p > 0.0 && top_p <= 1.0)
    {
        return Err(("top_p", format!("top_p must be greater than 0 and at most 1, got {top_p}")));
    }
    if let Some(top_k) = request.top_k
        && top_k < 1
    {
        return Err(("top_k", format!("top_k must be at least 1, got {top_k}")));
    }
    for (name, value) in
        [("presence_penalty", request.presence_penalty), ("frequency_penalty", request.frequency_penalty)]
    {
        if let Some(value) = value
            && (!value.is_finite() || !(-2.0..=2.0).contains(&value))
        {
            return Err((name, format!("{name} must be between -2 and 2, got {value}")));
        }
    }
    Ok(())
}

/// Zero output tokens cannot produce a reply: the backend stops on its first token check and
/// answers an empty `length` completion, which clients misread as a model failure.
fn validate_token_limits(request: &ChatCompletionRequest) -> Result<(), (&'static str, String)> {
    for (name, value) in [("max_tokens", request.max_tokens), ("max_completion_tokens", request.max_completion_tokens)]
    {
        if value == Some(0) {
            return Err((name, format!("{name} must be at least 1, got 0")));
        }
    }
    Ok(())
}

/// Caps the output-token limits at the model's context length (or a fixed ceiling when it is
/// unknown). Clamped rather than rejected so clients that send "unlimited" sentinels keep working.
fn clamp_output_tokens(
    request: &mut ChatCompletionRequest,
    context_length: Option<u32>,
) {
    let ceiling = context_length.filter(|length| *length > 0).unwrap_or(FALLBACK_MAX_OUTPUT_TOKENS);
    for (name, value) in [
        ("max_tokens", &mut request.max_tokens),
        ("max_completion_tokens", &mut request.max_completion_tokens),
        ("max_thinking_tokens", &mut request.max_thinking_tokens),
    ] {
        if let Some(requested) = value.filter(|requested| *requested > ceiling) {
            tracing::info!(param = name, requested, ceiling, "clamped output token limit");
            *value = Some(ceiling);
        }
    }
}

/// OpenAI allows at most this many stop sequences; `--strict-openai-params` enforces it.
const MAX_STOP_SEQUENCES: usize = 4;

/// Longest accepted stop string in bytes. Matching costs O(held x stops x len) per character on
/// the async worker, so strict mode rejects longer ones and lenient mode skips them.
const MAX_STOP_SEQUENCE_BYTES: usize = 256;

/// Reads the OpenAI `stop` parameter: null/absent, a string, or an array of strings. Empty
/// strings are dropped (they would match everywhere) and duplicates collapse. `Err` for any
/// other shape, more than `MAX_STOP_SEQUENCES` entries, or an entry over `MAX_STOP_SEQUENCE_BYTES`.
fn parse_stop_sequences(value: Option<&serde_json::Value>) -> Result<Vec<String>, String> {
    let entries: Vec<&str> = match value {
        None | Some(serde_json::Value::Null) => return Ok(Vec::new()),
        Some(serde_json::Value::String(stop)) => vec![stop.as_str()],
        Some(serde_json::Value::Array(stops)) => stops
            .iter()
            .map(|stop| stop.as_str().ok_or_else(|| "stop must be a string or an array of strings".to_string()))
            .collect::<Result<_, _>>()?,
        Some(_) => return Err("stop must be null, a string or an array of strings".to_string()),
    };
    if entries.len() > MAX_STOP_SEQUENCES {
        return Err(format!("stop accepts at most {MAX_STOP_SEQUENCES} sequences, got {}", entries.len()));
    }
    if let Some(entry) = entries.iter().find(|entry| entry.len() > MAX_STOP_SEQUENCE_BYTES) {
        return Err(format!("stop strings must be at most {MAX_STOP_SEQUENCE_BYTES} bytes, got {}", entry.len()));
    }
    let mut stops: Vec<String> = Vec::new();
    for entry in entries.into_iter().filter(|entry| !entry.is_empty()) {
        if !stops.iter().any(|stop| stop == entry) {
            stops.push(entry.to_string());
        }
    }
    Ok(stops)
}

/// Stop sequences to honour. Outside strict mode a malformed `stop` is ignored (as every
/// unknown value was before stop was implemented), only the first `MAX_STOP_SEQUENCES`
/// non-empty strings are kept and strings over `MAX_STOP_SEQUENCE_BYTES` are skipped; a one-time
/// warning says when anything was dropped.
fn requested_stop_sequences(request: &ChatCompletionRequest) -> Vec<String> {
    let lenient = match &request.stop {
        Some(serde_json::Value::String(stop)) => vec![stop.clone()],
        Some(serde_json::Value::Array(stops)) => {
            stops.iter().filter_map(|stop| stop.as_str().map(str::to_string)).collect()
        },
        _ => Vec::new(),
    };
    let mut stops: Vec<String> = Vec::new();
    let mut dropped = false;
    for stop in lenient.into_iter().filter(|stop| !stop.is_empty()) {
        if stop.len() > MAX_STOP_SEQUENCE_BYTES || (stops.len() >= MAX_STOP_SEQUENCES && !stops.contains(&stop)) {
            dropped = true;
        } else if !stops.contains(&stop) {
            stops.push(stop);
        }
    }
    if dropped {
        static WARNED: AtomicBool = AtomicBool::new(false);
        if !WARNED.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                max_sequences = MAX_STOP_SEQUENCES,
                max_bytes = MAX_STOP_SEQUENCE_BYTES,
                "ignoring excess or over-long stop strings (further occurrences are not logged)"
            );
        }
    }
    stops
}

/// Incremental stop-sequence matcher over the detokenized assistant text.
///
/// Feed it text deltas with `push`: it returns the text that is safe to emit, which is
/// everything except the longest tail that could still become the start of a stop string.
/// When a stop string completes, the text before it is returned, the stop string is dropped,
/// and `is_stopped` turns true. Text is examined one character at a time, so results do not
/// depend on how the input was split into chunks. Of several stops, the first to complete
/// wins (the longest when several end together, i.e. the earliest start). `finish` releases
/// the held tail when generation ends without a match.
pub(crate) struct StopMatcher {
    stops: Vec<String>,
    held: String,
    stopped: bool,
}

impl StopMatcher {
    /// `None` when there is nothing to match (empty strings are ignored).
    pub(crate) fn new(stops: Vec<String>) -> Option<Self> {
        let stops: Vec<String> = stops.into_iter().filter(|stop| !stop.is_empty()).collect();
        (!stops.is_empty()).then_some(Self {
            stops,
            held: String::new(),
            stopped: false,
        })
    }

    pub(crate) fn is_stopped(&self) -> bool {
        self.stopped
    }

    pub(crate) fn push(
        &mut self,
        delta: &str,
    ) -> String {
        let mut out = String::new();
        for character in delta.chars() {
            if self.stopped {
                break;
            }
            self.held.push(character);
            let completed = self.stops.iter().filter(|stop| self.held.ends_with(stop.as_str())).map(String::len).max();
            if let Some(length) = completed {
                out.push_str(&self.held[..self.held.len() - length]);
                self.held.clear();
                self.stopped = true;
                break;
            }
            let hold_from = self.held_tail_start();
            if hold_from > 0 {
                out.push_str(&self.held[..hold_from]);
                self.held.drain(..hold_from);
            }
        }
        out
    }

    /// Releases the held tail at the end of generation (nothing once stopped).
    pub(crate) fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }

    /// Start of the longest suffix of `held` that is a proper prefix of some stop string.
    fn held_tail_start(&self) -> usize {
        self.held
            .char_indices()
            .map(|(index, _)| index)
            .find(|&index| {
                let tail = &self.held[index..];
                self.stops.iter().any(|stop| stop.len() > tail.len() && stop.starts_with(tail))
            })
            .unwrap_or(self.held.len())
    }
}

/// Running stop-sequence state over a reply whose text arrives as a growing whole.
struct StopState {
    matcher: StopMatcher,
    /// Bytes of the reply text already fed to the matcher.
    fed: usize,
    /// Everything the matcher has released so far (the truncated text).
    released: String,
}

impl StopState {
    fn new(matcher: StopMatcher) -> Self {
        Self {
            matcher,
            fed: 0,
            released: String::new(),
        }
    }

    fn is_stopped(&self) -> bool {
        self.matcher.is_stopped()
    }

    /// Feeds the part of `text` not seen yet; returns the text released by this step.
    fn feed(
        &mut self,
        text: &str,
    ) -> String {
        let start = (self.fed..=text.len()).find(|&index| text.is_char_boundary(index)).unwrap_or(text.len());
        if text.len() <= start {
            return String::new();
        }
        self.fed = text.len();
        let released = self.matcher.push(&text[start..]);
        self.released.push_str(&released);
        released
    }
}

/// Warns once per process that `n > 1` is accepted but only one choice is generated.
fn warn_ignored_n_once(n: u64) {
    static WARNED: AtomicBool = AtomicBool::new(false);
    if !WARNED.swap(true, Ordering::Relaxed) {
        tracing::warn!(n, "ignoring n > 1: only a single choice is generated (further occurrences are not logged)");
    }
}

fn ignored_n(request: &ChatCompletionRequest) -> Option<u64> {
    request.n.as_ref().and_then(serde_json::Value::as_u64).filter(|n| *n > 1)
}

/// `--strict-openai-params`: parameters this server cannot honour become a 400 instead of
/// being silently ignored. `stop` is supported, so only its shape is validated.
fn validate_openai_params(request: &ChatCompletionRequest) -> Result<(), (&'static str, String)> {
    if let Some(n) = &request.n
        && n.as_i64() != Some(1)
    {
        return Err(("n", format!("n must be the integer 1; only a single choice is generated, got {n}")));
    }
    parse_stop_sequences(request.stop.as_ref()).map_err(|message| ("stop", message))?;
    Ok(())
}

/// Occupies one coder-request slot while alive; the slot is freed on every exit path.
struct QueueSlot(Arc<AtomicUsize>);

impl QueueSlot {
    /// One request generates while up to `max_queued` others wait for the session, so at most
    /// `max_queued + 1` coder requests are in flight.
    fn try_acquire(
        counter: &Arc<AtomicUsize>,
        max_queued: usize,
    ) -> Option<Self> {
        let mut in_flight = counter.load(Ordering::SeqCst);
        loop {
            if in_flight > max_queued {
                return None;
            }
            match counter.compare_exchange_weak(in_flight, in_flight + 1, Ordering::SeqCst, Ordering::SeqCst) {
                Ok(_) => return Some(Self(Arc::clone(counter))),
                Err(current) => in_flight = current,
            }
        }
    }
}

impl Drop for QueueSlot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

fn queue_full_response(max_queued: usize) -> ChatCompletionResult {
    ChatCompletionResult::Error(status::Custom(
        Status::TooManyRequests,
        Json(OaiErrorResponse {
            error: OaiError {
                message: format!("Too many requests are waiting for the model (limit {max_queued}); retry later"),
                kind: "rate_limit_error".to_string(),
                param: None,
                code: Some("rate_limit_exceeded".to_string()),
            },
        }),
    ))
}

fn build_reply_config_with_budget(
    request: &ChatCompletionRequest,
    thinking_support: ThinkingSupport,
    route_default_effort: Option<ReasoningEffort>,
    route_default_budget: Option<u32>,
) -> Result<ChatReplyConfig, ResponseFormatError> {
    let config = build_reply_config(request)?;
    let requested_effort = requested_reasoning_effort(request)
        .ok()
        .flatten()
        .map(|(e, _)| e)
        .or_else(|| request.max_thinking_tokens.filter(|budget| *budget > 0).map(|_| ReasoningEffort::Default))
        .or(route_default_effort);
    let thinking_budget = request.max_thinking_tokens.or_else(|| {
        if supports_thinking(thinking_support) {
            requested_effort.and_then(thinking_budget_for_effort).or(route_default_budget)
        } else {
            route_default_budget
        }
    });
    Ok(config.with_max_thinking_tokens(thinking_budget))
}

pub(crate) fn build_reply_config(request: &ChatCompletionRequest) -> Result<ChatReplyConfig, ResponseFormatError> {
    let token_limit = request.max_completion_tokens.or(request.max_tokens);
    let mut config = ChatReplyConfig::default().with_token_limit(token_limit);

    if request.temperature.is_some_and(|temperature| temperature <= 0.0) {
        config = config.with_sampling_method(SamplingMethod::Greedy {
            temperature: None,
            top_k: request.top_k,
            top_p: request.top_p,
            min_p: None,
            repetition_penalty: None,
            suffix_repetition_length: None,
            presence_penalty: request.presence_penalty.map(f64::from),
            frequency_penalty: request.frequency_penalty.map(f64::from),
        });
    } else {
        // The model configuration can leave every sampler field unset. In that
        // case stochastic sampling reaches the engine with no temperature or
        // filters, which some model paths handle as degenerate defaults. Give
        // OpenAI requests explicit, non-degenerate defaults, including when
        // only one of temperature/top_p was supplied.
        config = config.with_sampling_method(SamplingMethod::Stochastic {
            temperature: Some(request.temperature.unwrap_or(DEFAULT_TEMPERATURE)),
            top_k: request.top_k,
            top_p: Some(request.top_p.unwrap_or(DEFAULT_TOP_P)),
            min_p: None,
            repetition_penalty: None,
            suffix_repetition_length: None,
            presence_penalty: request.presence_penalty.map(f64::from),
            frequency_penalty: request.frequency_penalty.map(f64::from),
        });
    }
    if let Some(seed) = request.seed {
        config = config.with_sampling_seed(SamplingSeed::Custom {
            seed,
        });
    }

    let active_tools = choose_tools(request.tools.as_deref(), request.tool_choice.as_ref())
        .map_err(|error| ResponseFormatError::InvalidResponseFormat(error))?;
    // A schema grammar constrains the whole reply to bare parameter JSON, so it is only
    // right when the request forces exactly one function: by name, or `required` with a
    // single declared tool. With `auto` the model may answer in prose or a call envelope.
    let required = tool_choice_is_required(request.tool_choice.as_ref());
    let forced_tool = if tool_choice_forces_function(request.tool_choice.as_ref()) {
        active_tools.first().copied()
    } else if required && active_tools.len() == 1 {
        active_tools.first().copied()
    } else {
        None
    };
    if let Some(strict_tool) = forced_tool.filter(|tool| tool.function.strict == Some(true)) {
        let schema = strict_tool
            .function
            .parameters
            .as_ref()
            .map(|parameters| parameters.json.clone())
            .unwrap_or_else(|| r#"{"type":"object"}"#.to_string());
        serde_json::from_str::<serde_json::Value>(&schema)
            .map_err(|error| ResponseFormatError::InvalidJsonSchema(error.to_string()))?;
        jsonschema::meta::validate(
            &serde_json::from_str::<serde_json::Value>(&schema)
                .map_err(|error| ResponseFormatError::InvalidJsonSchema(error.to_string()))?,
        )
        .map_err(|error| ResponseFormatError::InvalidJsonSchema(error.to_string()))?;
        config = config.with_grammar(Some(Grammar::JsonSchema {
            schema,
        }));
    } else if required && !active_tools.is_empty() {
        config = config.with_grammar(Some(Grammar::Regex {
            pattern: r#"(?s)^(\s*<function=[^>]+>|\s*\{\s*"name"\s*:)"#.to_string(),
        }));
    }

    let response_format = match &request.response_format {
        Some(value) => Some(
            serde_json::from_value::<ResponseFormat>(value.clone())
                .map_err(|error| ResponseFormatError::InvalidResponseFormat(error.to_string()))?,
        ),
        None => None,
    };

    config = match response_format {
        Some(ResponseFormat::JsonObject) => config.with_grammar(Some(Grammar::JsonAny {})),
        Some(ResponseFormat::JsonSchema {
            json_schema,
        }) => config.with_grammar(Some(json_schema_grammar(&json_schema)?)),
        Some(ResponseFormat::Text) | None => config,
    };

    Ok(config)
}

fn map_finish_reason(finish_reason: &ChatReplyFinishReason) -> String {
    match finish_reason {
        ChatReplyFinishReason::Stop | ChatReplyFinishReason::Cancelled => "stop",
        ChatReplyFinishReason::Length | ChatReplyFinishReason::ContextLimitReached => "length",
        ChatReplyFinishReason::ToolCalls => "tool_calls",
        ChatReplyFinishReason::Rejected => "content_filter",
    }
    .to_string()
}

fn non_zero(count: u32) -> Option<u32> {
    (count > 0).then_some(count)
}

fn usage_from_stats(
    stats: &ChatReplyStats,
    prefix_cache: bool,
) -> ChatCompletionUsage {
    let cached_tokens = stats.tokens_count_input_cached.unwrap_or(0);
    let prefilled_tokens = stats.tokens_count_input.unwrap_or(0);
    let prompt_tokens = prefilled_tokens + cached_tokens;
    let completion_tokens = stats.tokens_count_output.unwrap_or(0);
    let speculator = stats.speculator_stats.as_ref();
    ChatCompletionUsage {
        prompt_tokens,
        completion_tokens,
        total_tokens: prompt_tokens + completion_tokens,
        prompt_tokens_details: prefix_cache.then_some(ChatCompletionPromptTokensDetails {
            cached_tokens,
        }),
        spec_verify_ct: speculator.map(|speculator| speculator.num_decode_forward_passes),
        spec_tokens_per_pass: speculator.map(|speculator| speculator.tokens_per_forward_pass),
        spec_lookup_passes: speculator.and_then(|speculator| non_zero(speculator.num_lookup_passes)),
        spec_lookup_accepted: speculator.and_then(|speculator| non_zero(speculator.num_lookup_tokens_accepted)),
        spec_lookup_proposed: speculator.and_then(|speculator| non_zero(speculator.num_lookup_tokens_proposed)),
    }
}

fn oai_error_body(
    status: Status,
    code: &str,
    message: &str,
) -> OaiErrorResponse {
    let kind = if status.code < 500 {
        "invalid_request_error"
    } else {
        "server_error"
    };
    OaiErrorResponse {
        error: OaiError {
            message: strip_backend_prefixes(message).to_string(),
            kind: kind.to_string(),
            param: None,
            code: Some(code.to_string()),
        },
    }
}

/// OpenAI clients compact the conversation on context_length_exceeded, so an
/// overflow must not reach them as a generic backend_error. Only genuine backend or
/// internal faults are 500 (SDKs retry those); request-caused and unclassified errors
/// stay 400.
fn stream_error_response(error: &ChatSessionError) -> (Status, OaiErrorResponse) {
    match error {
        ChatSessionError::Backend {
            error: BackendError::ContextOverflow {},
        } => {
            let mut body = oai_error_body(
                Status::BadRequest,
                "context_length_exceeded",
                "Input exceeds the context window of this model",
            );
            body.error.param = Some("messages".to_string());
            (Status::BadRequest, body)
        },
        ChatSessionError::Backend {
            error:
                BackendError::Backend {
                    ..
                }
                | BackendError::Capture {
                    ..
                }
                | BackendError::Decoder {
                    ..
                }
                | BackendError::TrieAccept {
                    ..
                }
                | BackendError::Speculator {
                    ..
                },
        }
        | ChatSessionError::Loading {
            ..
        }
        | ChatSessionError::NoResponse {} => (
            Status::InternalServerError,
            oai_error_body(Status::InternalServerError, "backend_error", &error.to_string()),
        ),
        // UnsupportedModel, ToolTurnLimitExceeded, wrong-state operations, grammar and
        // generic backend errors (e.g. image sent to a non-vision model) are caused by the request.
        _ => (Status::BadRequest, oai_error_body(Status::BadRequest, "backend_error", &error.to_string())),
    }
}

fn stream_error_body(error: &ChatSessionError) -> OaiErrorResponse {
    stream_error_response(error).1
}

/// How often a request queued behind another one proves the connection is alive: a newline
/// for blocking responses, an SSE comment for streams. Milliseconds so tests can shorten it.
static KEEPALIVE_PERIOD_MS: AtomicU64 = AtomicU64::new(3_000);

fn keepalive_period() -> std::time::Duration {
    std::time::Duration::from_millis(KEEPALIVE_PERIOD_MS.load(Ordering::Relaxed))
}

#[cfg(test)]
fn set_sse_keepalive_period_for_tests(period: std::time::Duration) {
    KEEPALIVE_PERIOD_MS.store(u64::try_from(period.as_millis()).unwrap_or(u64::MAX).max(1), Ordering::Relaxed);
}

/// Longest the blocking path waits for generation to start or fail before it
/// commits a 200 response (kept alive with whitespace) and reports any later
/// error in the body.
const BLOCKING_STATUS_WAIT: std::time::Duration = std::time::Duration::from_secs(10);

/// First observable outcome of a blocking request, reported by `run_blocking`
/// before the HTTP status is committed.
enum EarlyOutcome {
    Started,
    Failed(Status, OaiErrorResponse),
}

/// One-shot early-outcome reporter. After the first report, errors go to the
/// response body as before.
struct EarlyStatus(Option<oneshot::Sender<EarlyOutcome>>);

impl EarlyStatus {
    fn started(&mut self) {
        if let Some(tx) = self.0.take() {
            let _ = tx.send(EarlyOutcome::Started);
        }
    }

    fn fail(
        &mut self,
        sender: &mpsc::UnboundedSender<Vec<u8>>,
        status: Status,
        body: OaiErrorResponse,
    ) {
        match self.0.take() {
            Some(tx) => {
                // The handler stopped waiting (timeout): the 200 is committed, so use the body.
                if let Err(EarlyOutcome::Failed(_, body)) = tx.send(EarlyOutcome::Failed(status, body)) {
                    send_error_body(sender, &body);
                }
            },
            None => send_error_body(sender, &body),
        }
    }
}

/// Waits up to `wait` for the blocking task's early outcome. `Some((status, body))` means
/// the request failed before generation started and should be answered with that status.
async fn await_early_failure(
    receiver: oneshot::Receiver<EarlyOutcome>,
    wait: std::time::Duration,
) -> Option<(Status, OaiErrorResponse)> {
    match tokio::time::timeout(wait, receiver).await {
        Ok(Ok(EarlyOutcome::Failed(status, body))) => Some((status, body)),
        _ => None,
    }
}

fn send_error_body(
    sender: &mpsc::UnboundedSender<Vec<u8>>,
    body: &OaiErrorResponse,
) {
    let _ = sender.send(serde_json::to_vec(body).unwrap_or_default());
}

fn chunk_json(
    id: &str,
    model: &str,
    created: i64,
    delta: StreamDelta,
    finish_reason: Option<String>,
    usage: Option<ChatCompletionUsage>,
) -> String {
    let chunk = ChatCompletionChunk {
        id: id.to_string(),
        object: "chat.completion.chunk".to_string(),
        created,
        model: model.to_string(),
        choices: vec![StreamChoice {
            index: 0,
            delta,
            finish_reason,
        }],
        usage,
    };
    serde_json::to_string(&chunk).unwrap_or_default()
}

/// Schema coercion retypes arguments on the wire, so a client may echo `5` or
/// `[1,2]` where the session stored the text `"5"` or `"[1, 2]"` (or a JSON
/// string where the session stored the value it spells); such pairs must still
/// count as the same prefix.
fn tool_call_arguments_equivalent(
    stored: &str,
    echoed: &str,
) -> bool {
    if stored == echoed {
        return true;
    }
    match (serde_json::from_str::<serde_json::Value>(stored), serde_json::from_str::<serde_json::Value>(echoed)) {
        (Ok(stored), Ok(echoed)) => json_values_equivalent(&stored, &echoed),
        _ => false,
    }
}

fn json_values_equivalent(
    left: &serde_json::Value,
    right: &serde_json::Value,
) -> bool {
    use serde_json::Value;
    match (left, right) {
        (Value::Object(left), Value::Object(right)) => {
            left.len() == right.len()
                && left
                    .iter()
                    .all(|(key, value)| right.get(key).is_some_and(|other| json_values_equivalent(value, other)))
        },
        (Value::String(text), other) | (other, Value::String(text)) if !other.is_string() => {
            parse_parameter_text(text).is_some_and(|parsed| parsed == *other)
        },
        (left, right) => left == right,
    }
}

/// Clients may omit assistant reasoning when echoing a previous turn, keep the session's reasoning in that case.
/// Tool call identifiers are assigned per turn and never rendered into tokens, so they are excluded from the comparison.
/// All other content must match.
fn messages_have_prefix(
    messages: &[ChatMessage],
    prefix: &[ChatMessage],
) -> bool {
    prefix.len() <= messages.len()
        && prefix.iter().zip(messages).all(|(prefix_message, message)| {
            let omitted_reasoning = matches!(message.role, ChatRole::Assistant {})
                && !message.content.iter().any(|block| matches!(block, ChatContentBlock::Reasoning { .. }));
            let prefix_content = prefix_message
                .content
                .iter()
                .filter(|block| !omitted_reasoning || !matches!(block, ChatContentBlock::Reasoning { .. }));
            prefix_message.role == message.role
                && prefix_message.metadata == message.metadata
                && prefix_content.clone().count() == message.content.len()
                && prefix_content.zip(&message.content).all(|(prefix_block, block)| match (prefix_block, block) {
                    (
                        ChatContentBlock::ToolCall {
                            value: prefix_call,
                        },
                        ChatContentBlock::ToolCall {
                            value: call,
                        },
                    ) => {
                        prefix_call.name == call.name
                            && tool_call_arguments_equivalent(&prefix_call.arguments.json, &call.arguments.json)
                    },
                    _ => prefix_block == block,
                })
        })
}

/// Aligns `messages[0]`'s system-level `ReasoningEffort` with `cached[0]` when
/// extending an active `prefix_cache` session whose remaining history matches,
/// so switching effort routes (`qwen4-coder-fast` / `qwen4-coder` /
/// `qwen4-coder-deep`) enforces the new thinking budget without wiping KV cache.
pub(crate) fn align_messages_preserving_prefix_effort(
    messages: &mut Vec<ChatMessage>,
    cached: &[ChatMessage],
) {
    if cached.is_empty() || messages.is_empty() || messages_have_prefix(messages, cached) {
        return;
    }

    let first_cached = &cached[0];
    let first_msg = &messages[0];
    if first_cached.role == (ChatRole::System {}) && first_msg.role == (ChatRole::System {}) {
        let mut candidate = messages.clone();
        let mut aligned_content: Vec<ChatContentBlock> = candidate[0]
            .content
            .iter()
            .filter(|block| !matches!(block, ChatContentBlock::ReasoningEffort { .. }))
            .cloned()
            .collect();
        if let Some(cached_effort) = first_cached.reasoning_effort() {
            aligned_content.push(ChatContentBlock::ReasoningEffort {
                value: cached_effort,
            });
        }
        candidate[0].content = aligned_content;
        if messages_have_prefix(&candidate, cached) {
            *messages = candidate;
        }
    } else if first_cached.role != (ChatRole::System {})
        && first_msg.role == (ChatRole::System {})
        && first_msg.content.iter().all(|block| matches!(block, ChatContentBlock::ReasoningEffort { .. }))
        && messages.len() > cached.len()
        && messages_have_prefix(&messages[1..], cached)
    {
        messages.remove(0);
    }
}

/// Per-request prefix-cache decision for `X-M4-Cache: off`.
struct CacheGate {
    bypass: bool,
    tainted: Arc<AtomicBool>,
}

impl CacheGate {
    /// Call once the session lock is held. A bypassing request never uses the cache and marks the
    /// session tainted (its state is cold-written but unrelated to the history it replaces); the
    /// next normal request then also starts cold, so the bypass leaves no reusable entry behind.
    fn use_prefix_cache(
        &self,
        prefix_cache: bool,
    ) -> bool {
        if !prefix_cache {
            return false;
        }
        if self.bypass {
            self.tainted.store(true, Ordering::Release);
            return false;
        }
        !self.tainted.swap(false, Ordering::AcqRel)
    }
}

/// Returns only the messages the session has not seen yet when the request
/// extends the session's current history; otherwise resets the session and
/// returns the full list. Retaining the session history also retains assistant
/// reasoning omitted by the client. Token-level reuse itself is decided inside
/// the session, which falls back to a full prefill for incompatible boundaries
/// (including truncated replies) or divergent rendered tokens.
async fn prepare_input(
    session: &ChatSession,
    mut messages: Vec<ChatMessage>,
    prefix_cache: bool,
) -> Result<Vec<ChatMessage>, uzu::session::chat::ChatSessionError> {
    let checkpoint_rewound = session.take_checkpoint_rewound();
    if prefix_cache || checkpoint_rewound {
        let current = session.messages().await;
        if !current.is_empty() {
            align_messages_preserving_prefix_effort(&mut messages, &current);
            if prefix_cache && messages.len() > current.len() && messages_have_prefix(&messages, &current) {
                return Ok(messages.split_off(current.len()));
            }

            let shared_count = (1..=messages.len().min(current.len()))
                .take_while(|&count| messages_have_prefix(&messages[..count], &current[..count]))
                .last()
                .unwrap_or(0);
            if shared_count > 0
                && let Ok(Some(_)) = session.rewind_prefix(&messages, shared_count).await
            {
                return Ok(messages.split_off(shared_count));
            }
        }
    }
    session.reset().await?;
    Ok(messages)
}

fn send_response(
    sender: &mpsc::UnboundedSender<Vec<u8>>,
    response: &ChatCompletionResponse,
) {
    let _ = sender.send(serde_json::to_vec(response).unwrap_or_default());
}

/// Unified chunk stream backed either by a legacy `ChatSessionStream` (solo/sidecar/grammar/images)
/// or by the Phase 3C-2 `BatchScheduler`. Dropping `Scheduled` immediately closes the channel so
/// the scheduler reclaims the slot, `KvPagePool` refcounts, and `MemoryGovernor` reservation.
enum ChatStreamSource {
    Session(ChatSessionStream),
    Scheduled(Option<mpsc::UnboundedReceiver<ChatSessionStreamChunk>>),
}

impl ChatStreamSource {
    async fn next(&mut self) -> Option<ChatSessionStreamChunk> {
        match self {
            Self::Session(stream) => stream.next().await,
            Self::Scheduled(Some(rx)) => rx.recv().await,
            Self::Scheduled(None) => None,
        }
    }

    async fn cancel_and_drain(&mut self) {
        match self {
            Self::Session(stream) => {
                stream.cancel_token().cancel();
                while stream.next().await.is_some() {}
            },
            Self::Scheduled(rx) => {
                drop(rx.take());
            },
        }
    }
}

async fn run_blocking(
    session: Arc<Mutex<ChatSession>>,
    scheduled: Option<BatchScheduler>,
    messages: Vec<ChatMessage>,
    config: ChatReplyConfig,
    id: String,
    model: String,
    created: i64,
    prefix_cache: bool,
    cache_gate: CacheGate,
    parameter_types: ToolParameterTypes,
    recovery: Option<ToolRecovery>,
    stop: Option<StopMatcher>,
    is_sidecar: bool,
    arbiter: Option<GpuPriorityArbiter>,
    sender: mpsc::UnboundedSender<Vec<u8>>,
    early: oneshot::Sender<EarlyOutcome>,
    log: RequestLog,
    _queue_slot: Option<QueueSlot>,
) {
    let mut early = EarlyStatus(Some(early));
    // A blocking response writes nothing until generation finishes, and Rocket
    // only discovers a vanished client through a failed socket write, which is
    // what makes it drop the body receiver that `sender.closed()` observes. A
    // periodic newline — insignificant leading whitespace for the JSON body —
    // keeps forcing that write while the request queues and generates.
    let mut keepalive = tokio::time::interval(keepalive_period());

    // From the full list: on a prefix-cache hit `input` holds only the new messages, and the
    // tools message is not among them.
    let has_tools = messages.iter().any(|message| !message.tool_namespaces().is_empty());
    let mut stop = stop.map(StopState::new);
    let (_session_guard, mut stream) = if let Some(scheduler) = scheduled {
        if sender.is_closed() {
            log.fail("client disconnected");
            return;
        }
        match scheduler.submit(messages, config) {
            Ok(rx) => (None, ChatStreamSource::Scheduled(Some(rx))),
            Err(error) => {
                log.fail(&error);
                early.fail(
                    &sender,
                    Status::InternalServerError,
                    oai_error_body(Status::InternalServerError, "backend_error", &error),
                );
                return;
            },
        }
    } else {
        // Each model session has its own mutex. Let the independent sidecar lane run
        // alongside the primary model; Metal command buffers use separate per-stream
        // allocations and can be submitted concurrently to the shared context queue.
        let (_coder_guard, _sidecar_guard) = match arbiter.as_ref() {
            Some(arb) if is_sidecar => (None, Some(arb.acquire_sidecar_concurrent())),
            Some(arb) => (Some(arb.acquire_coder()), None),
            None => (None, None),
        };

        // Requests serialize on the single session, so a client can disconnect
        // while still queued; generating for it would block everyone behind it.
        let mut lock = std::pin::pin!(session.lock());
        let session = loop {
            tokio::select! {
                session = &mut lock => break session,
                () = sender.closed() => {
                    log.fail("client disconnected");
                    return;
                },
                _ = keepalive.tick() => {
                    let _ = sender.send(b"\n".to_vec());
                },
            }
        };
        let input = match prepare_input(&session, messages, cache_gate.use_prefix_cache(prefix_cache)).await {
            Ok(input) => input,
            Err(error) => {
                log.fail(&error.to_string());
                early.fail(
                    &sender,
                    Status::InternalServerError,
                    oai_error_body(Status::InternalServerError, "backend_error", &error.to_string()),
                );
                return;
            },
        };

        let s = session.reply_with_stream(input, config).await;
        (Some((session, _coder_guard, _sidecar_guard)), ChatStreamSource::Session(s))
    };

    // Drive the reply through its stream instead of ChatSession::reply, which
    // cannot be cancelled: racing each chunk against the channel closing
    // notices a disconnect mid-generation. Cancelling stops the backend at the
    // next token boundary and lets the session run its cancelled-turn cleanup.
    let mut final_replies = Vec::new();
    loop {
        let chunk = tokio::select! {
            chunk = stream.next() => chunk,
            () = sender.closed() => {
                stream.cancel_and_drain().await;
                log.fail("client disconnected");
                return;
            },
            _ = keepalive.tick() => {
                let _ = sender.send(b"\n".to_vec());
                continue;
            },
        };
        let Some(chunk) = chunk else {
            break;
        };
        match chunk {
            ChatSessionStreamChunk::Replies {
                replies,
            } => {
                // Prefill finished and the first output arrived: errors from here on
                // can only be reported inside the committed 200 body.
                early.started();
                final_replies = replies;
                // Stop sequences apply to the content text only. Text a bare-JSON tool call
                // may still turn into (see `withhold_stream_text`) is not matched until the end.
                if let (Some(stop), Some(reply)) = (stop.as_mut(), final_replies.last()) {
                    let text = reply.message.text().unwrap_or_default();
                    if !withhold_stream_text(has_tools, &text) {
                        stop.feed(&text);
                    }
                    if stop.is_stopped() {
                        // Generation is over as far as the client is concerned: stop the backend.
                        stream.cancel_and_drain().await;
                        break;
                    }
                }
            },
            ChatSessionStreamChunk::ToolResults {
                ..
            } => {},
            ChatSessionStreamChunk::Error {
                error,
            } => {
                log.fail(&error.to_string());
                let (status, body) = stream_error_response(&error);
                early.fail(&sender, status, body);
                return;
            },
        }
    }
    drop(_session_guard);

    let Some(reply) = final_replies.last() else {
        log.fail("no response generated");
        early.fail(
            &sender,
            Status::InternalServerError,
            oai_error_body(Status::InternalServerError, "no_response", "No response generated"),
        );
        return;
    };
    early.started();
    // Text withheld during generation (see above) and the final text are matched here, so a stop
    // string in a reply that was not cut short still truncates it.
    let stopped_text = stop.and_then(|mut stop| {
        if !stop.is_stopped() {
            stop.feed(&reply.message.text().unwrap_or_default());
        }
        stop.is_stopped().then_some(stop.released)
    });
    let stopped = stopped_text.is_some();
    // A stop match ends the reply there: anything the model went on to write (tool calls
    // included) is not part of the answer.
    let mut tool_calls = if stopped {
        None
    } else {
        reply_tool_calls(&reply.message, &parameter_types)
    };
    // OpenAI sets content to null (not "") on tool call replies.
    let mut content = match stopped_text {
        Some(truncated) => Some(truncated),
        None => reply.message.text().or_else(|| tool_calls.is_none().then(String::new)),
    };
    let mut finish_reason = if stopped {
        "stop".to_string()
    } else {
        reply.finish_reason.as_ref().map(map_finish_reason).unwrap_or_else(|| "stop".to_string())
    };
    // Calls the parser could not finalize must not execute as a partial batch.
    // OpenAI has no finish reason for this; providers signal terminal errors with
    // unrecognized reasons (pi maps them to a thrown provider error), so the turn
    // fails loudly instead of stalling on an absent or incomplete tool_calls array.
    let mut has_unfinished_candidates = !stopped
        && reply.message.content.iter().any(|block| matches!(block, ChatContentBlock::ToolCallCandidate { .. }));
    let mut notes = Vec::new();
    // A drifted trailing call (see `tool_recovery`) becomes a normal tool call. Only a reply that
    // ended with `stop`, or whose tool-call group could not be parsed, is looked at.
    if let Some(recovery) = recovery.as_ref().filter(|_| {
        !stopped
            && tool_calls.is_none()
            && (finish_reason == "stop" || (finish_reason == "tool_calls" && has_unfinished_candidates))
    }) && let Some(recovered) =
        recovery.recover(&reply.message.text().unwrap_or_default(), &candidate_texts(&reply.message))
    {
        notes.push(format!("recovered {} drifted tool call(s)", recovered.calls.len()));
        tool_calls = Some(recovered.calls.iter().map(|call| oai_tool_call(None, call)).collect());
        content = (!recovered.text.is_empty()).then_some(recovered.text);
        finish_reason = "tool_calls".to_string();
        has_unfinished_candidates = false;
    }
    if finish_reason == "tool_calls" && (tool_calls.is_none() || has_unfinished_candidates) {
        finish_reason = "malformed_tool_call".to_string();
    }
    if recovery.is_some()
        && finish_reason == "stop"
        && tool_calls.is_none()
        && content.as_deref().is_some_and(|text| text.contains("<tool_call>") || text.contains("<function="))
    {
        notes.push("kept quoted tool-call tags as text".to_string());
    }
    let wrapped_arguments = if stopped {
        0
    } else {
        reply.message.tool_calls().iter().filter(|call| call.arguments.json.contains(UNPARSED_ARGUMENTS_KEY)).count()
    };
    if has_unfinished_candidates {
        notes.push("model generated unfinished tool call(s)".to_string());
    }
    if wrapped_arguments > 0 {
        notes.push(format!("{wrapped_arguments} tool call(s) with unparseable arguments"));
    }
    log.finish(&finish_reason, Some(&reply.stats), notes);
    let response = ChatCompletionResponse {
        id,
        object: "chat.completion".to_string(),
        created,
        model,
        choices: vec![ChatCompletionChoice {
            index: 0,
            message: OaiReplyMessage {
                role: "assistant".to_string(),
                content,
                reasoning_content: reply.message.reasoning().filter(|reasoning| !reasoning.is_empty()),
                tool_calls,
            },
            finish_reason,
        }],
        usage: usage_from_stats(&reply.stats, prefix_cache),
    };
    send_response(&sender, &response);
}

async fn run_stream(
    session: Arc<Mutex<ChatSession>>,
    scheduled: Option<BatchScheduler>,
    messages: Vec<ChatMessage>,
    config: ChatReplyConfig,
    id: String,
    model: String,
    created: i64,
    prefix_cache: bool,
    cache_gate: CacheGate,
    parameter_types: ToolParameterTypes,
    recovery: Option<ToolRecovery>,
    stop: Option<StopMatcher>,
    is_sidecar: bool,
    arbiter: Option<GpuPriorityArbiter>,
    sender: mpsc::UnboundedSender<Event>,
    log: RequestLog,
    _queue_slot: Option<QueueSlot>,
) {
    let period = keepalive_period();
    let mut keepalive = tokio::time::interval_at(tokio::time::Instant::now() + period, period);
    let has_tools = messages.iter().any(|message| !message.tool_namespaces().is_empty());
    let (_session_guard, mut stream) = if let Some(scheduler) = scheduled {
        if sender.is_closed() {
            log.fail("client disconnected");
            return;
        }
        match scheduler.submit(messages, config) {
            Ok(rx) => (None, ChatStreamSource::Scheduled(Some(rx))),
            Err(error) => {
                log.fail(&error);
                let body = oai_error_body(Status::InternalServerError, "backend_error", &error);
                let _ = sender.send(Event::data(serde_json::to_string(&body).unwrap_or_default()));
                let _ = sender.send(Event::data("[DONE]"));
                return;
            },
        }
    } else {
        // Keep model lanes independent. Same-model calls serialize on `session`; the
        // shared Metal context synchronizes its own queue and sparse-cache operations.
        let (_coder_guard, _sidecar_guard) = match arbiter.as_ref() {
            Some(arb) if is_sidecar => (None, Some(arb.acquire_sidecar_concurrent())),
            Some(arb) => (Some(arb.acquire_coder()), None),
            None => (None, None),
        };

        // Same as the blocking path: don't start generating for a client that
        // disconnected while queued on the session.
        // While queued, a periodic SSE comment (ignored by clients) keeps proxies and client read
        // timeouts from dropping the idle connection, and makes Rocket notice a vanished client.
        let mut lock = std::pin::pin!(session.lock());
        let session = loop {
            tokio::select! {
                session = &mut lock => break session,
                () = sender.closed() => {
                    log.fail("client disconnected");
                    return;
                },
                _ = keepalive.tick() => {
                    let _ = sender.send(Event::comment(" keep-alive"));
                },
            }
        };
        let input = match prepare_input(&session, messages, cache_gate.use_prefix_cache(prefix_cache)).await {
            Ok(input) => input,
            Err(error) => {
                log.fail(&error.to_string());
                // The SSE response is already committed as 200, so the error travels
                // as an OpenAI-style error event, the way OpenAI reports mid-stream.
                let body = oai_error_body(Status::InternalServerError, "backend_error", &error.to_string());
                let _ = sender.send(Event::data(serde_json::to_string(&body).unwrap_or_default()));
                let _ = sender.send(Event::data("[DONE]"));
                return;
            },
        };
        let s = session.reply_with_stream(input, config).await;
        (Some((session, _coder_guard, _sidecar_guard)), ChatStreamSource::Session(s))
    };

    let _ = sender.send(Event::data(chunk_json(
        &id,
        &model,
        created,
        StreamDelta {
            role: Some("assistant".to_string()),
            ..StreamDelta::default()
        },
        None,
        None,
    )));

    let mut stop = stop.map(StopState::new);
    let mut stopped = false;
    let mut emitted = 0usize;
    let mut emitted_reasoning = 0usize;
    let mut emitted_tool_calls = 0usize;
    let mut tool_call_streamers: HashMap<usize, ToolCallStreamer> = HashMap::new();
    let mut final_text = String::new();
    let mut finish_reason = "stop".to_string();
    let mut final_stats: Option<ChatReplyStats> = None;
    let mut final_had_candidates = false;
    let mut final_candidates: Vec<String> = Vec::new();
    let mut wrapped_arguments = 0usize;
    let mut errored = false;

    loop {
        // Rocket drops the SSE receiver as soon as the connection dies, so racing each chunk
        // against the channel closing notices a disconnect even while generation is still in
        // prefill and no chunk is on its way. Cancelling stops the backend at the next token
        // boundary and lets the session run its cancelled-turn history cleanup.
        let chunk = tokio::select! {
            chunk = stream.next() => chunk,
            () = sender.closed() => {
                stream.cancel_and_drain().await;
                log.fail("client disconnected");
                return;
            },
            _ = keepalive.tick(), if matches!(stream, ChatStreamSource::Scheduled(_)) => {
                let _ = sender.send(Event::comment(" keep-alive"));
                continue;
            },
        };
        let Some(chunk) = chunk else {
            break;
        };
        match chunk {
            ChatSessionStreamChunk::Replies {
                replies,
            } => {
                let Some(reply) = replies.last() else {
                    continue;
                };
                let reasoning = reply.message.reasoning().unwrap_or_default();
                let reasoning_start = (emitted_reasoning..=reasoning.len())
                    .find(|&index| reasoning.is_char_boundary(index))
                    .unwrap_or(reasoning.len());
                if reasoning.len() > reasoning_start {
                    let delta = reasoning[reasoning_start..].to_string();
                    emitted_reasoning = reasoning.len();
                    let sent = sender.send(Event::data(chunk_json(
                        &id,
                        &model,
                        created,
                        StreamDelta {
                            reasoning_content: Some(delta),
                            ..StreamDelta::default()
                        },
                        None,
                        None,
                    )));
                    if sent.is_err() {
                        stream.cancel_and_drain().await;
                        log.fail("client disconnected");
                        return;
                    }
                }
                let full_text = reply.message.text().unwrap_or_default();
                // With recovery on, text that may be the start of a drifted trailing call is held
                // back until the reply ends: it is either recovered as a call or flushed as text.
                let text = if recovery.is_some() {
                    full_text[..hold_boundary(&full_text)].to_string()
                } else {
                    full_text.clone()
                };
                let start = (emitted..=text.len()).find(|&index| text.is_char_boundary(index)).unwrap_or(text.len());
                if !withhold_stream_text(has_tools, &text) && text.len() > start {
                    emitted = text.len();
                    // With stop sequences only the released part is sent; the held-back tail
                    // (a possible stop prefix) is released later or dropped on a match.
                    let delta = match stop.as_mut() {
                        Some(stop) => stop.feed(&text),
                        None => text[start..].to_string(),
                    };
                    if !delta.is_empty() {
                        let sent = sender.send(Event::data(chunk_json(
                            &id,
                            &model,
                            created,
                            StreamDelta {
                                content: Some(delta),
                                ..StreamDelta::default()
                            },
                            None,
                            None,
                        )));
                        if sent.is_err() {
                            stream.cancel_and_drain().await;
                            log.fail("client disconnected");
                            return;
                        }
                    }
                }
                if stop.as_ref().is_some_and(StopState::is_stopped) {
                    // A stop string completed: nothing after it (further text, tool calls) is
                    // part of the answer. Cancel the backend now instead of generating on.
                    stopped = true;
                    final_stats = Some(reply.stats.clone());
                    stream.cancel_and_drain().await;
                    break;
                }

                let finished_count = reply.message.tool_calls().len();
                let candidates = reply.message.content.iter().filter_map(|block| match block {
                    ChatContentBlock::ToolCallCandidate {
                        value,
                        ..
                    } => Some(value),
                    _ => None,
                });
                for (offset, value) in candidates.enumerate() {
                    let index = finished_count + offset;
                    // Candidates carry partial markup as a JSON string document or a JSON object.
                    let raw = serde_json::from_str::<String>(&value.json).unwrap_or_else(|_| value.json.clone());
                    let deltas = tool_call_streamers
                        .entry(index)
                        .or_insert_with(|| ToolCallStreamer::new().with_head_gate(recovery.is_some()))
                        .update(index, &raw, &parameter_types);
                    let deltas = match deltas {
                        Ok(deltas) => deltas,
                        Err(error) => {
                            let message = error.to_string();
                            let _ = sender.send(Event::data(
                                serde_json::to_string(&oai_error_body(Status::BadRequest, "backend_error", &message))
                                    .unwrap_or_default(),
                            ));
                            let _ = sender.send(Event::data("[DONE]"));
                            stream.cancel_and_drain().await;
                            log.fail(&message);
                            return;
                        },
                    };
                    for delta in deltas {
                        let sent = sender.send(Event::data(chunk_json(
                            &id,
                            &model,
                            created,
                            StreamDelta {
                                tool_calls: Some(vec![delta]),
                                ..StreamDelta::default()
                            },
                            None,
                            None,
                        )));
                        if sent.is_err() {
                            stream.cancel_and_drain().await;
                            log.fail("client disconnected");
                            return;
                        }
                    }
                }

                let tool_calls = reply.message.tool_calls();
                while emitted_tool_calls < tool_calls.len() {
                    let index = emitted_tool_calls;
                    emitted_tool_calls += 1;
                    if tool_calls[index].arguments.json.contains(UNPARSED_ARGUMENTS_KEY) {
                        wrapped_arguments += 1;
                    }
                    let call = coerce_tool_call(&tool_calls[index], &parameter_types);
                    let delta = match tool_call_streamers.remove(&index) {
                        Some(mut streamer) => match streamer.finish(index, &call) {
                            Ok(delta) => delta,
                            Err(error) => {
                                let message = error.to_string();
                                let _ = sender.send(Event::data(
                                    serde_json::to_string(&oai_error_body(
                                        Status::BadRequest,
                                        "backend_error",
                                        &message,
                                    ))
                                    .unwrap_or_default(),
                                ));
                                let _ = sender.send(Event::data("[DONE]"));
                                stream.cancel_and_drain().await;
                                log.fail(&message);
                                return;
                            },
                        },
                        None => oai_tool_call(Some(index), &call),
                    };
                    let sent = sender.send(Event::data(chunk_json(
                        &id,
                        &model,
                        created,
                        StreamDelta {
                            tool_calls: Some(vec![delta]),
                            ..StreamDelta::default()
                        },
                        None,
                        None,
                    )));
                    if sent.is_err() {
                        stream.cancel_and_drain().await;
                        log.fail("client disconnected");
                        return;
                    }
                }

                if let Some(reason) = &reply.finish_reason {
                    finish_reason = map_finish_reason(reason);
                }
                final_stats = Some(reply.stats.clone());
                final_text = full_text;
                final_had_candidates = reply
                    .message
                    .content
                    .iter()
                    .any(|block| matches!(block, ChatContentBlock::ToolCallCandidate { .. }));
                if recovery.is_some() {
                    final_candidates = candidate_texts(&reply.message);
                }
            },
            ChatSessionStreamChunk::ToolResults {
                ..
            } => {},
            ChatSessionStreamChunk::Error {
                error,
            } => {
                errored = true;
                log.fail(&error.to_string());
                // Committed 200 stream: report as an OpenAI-style error event.
                let body = stream_error_body(&error);
                let _ = sender.send(Event::data(serde_json::to_string(&body).unwrap_or_default()));
                break;
            },
        }
    }

    if !errored {
        let mut notes = Vec::new();
        // A drifted trailing call (see `tool_recovery`) becomes a normal tool call: its text is cut
        // from what is flushed below and the call is sent after it.
        let mut recovered_calls = Vec::new();
        if let Some(recovery) = recovery.as_ref().filter(|_| {
            !stopped
                && emitted_tool_calls == 0
                && (finish_reason == "stop" || (finish_reason == "tool_calls" && final_had_candidates))
        }) && let Some(recovered) = recovery.recover(&final_text, &final_candidates)
        {
            final_text = recovered.text;
            recovered_calls = recovered.calls;
        }
        // Flush withheld text that survived in the final message.
        // Text that was reclassified into tool calls is gone from it and stays suppressed.
        let start =
            (emitted..=final_text.len()).find(|&index| final_text.is_char_boundary(index)).unwrap_or(final_text.len());
        let mut tail = if final_text.len() > start {
            final_text[start..].to_string()
        } else {
            String::new()
        };
        if let Some(stop) = stop.as_mut().filter(|_| !stopped) {
            // The held-back possible stop prefix is part of the text only while the final
            // message still contains it (it may have been reclassified into a tool call).
            tail = if final_text.len() < emitted {
                String::new()
            } else {
                let mut released = stop.feed(&final_text);
                released.push_str(&stop.matcher.finish());
                released
            };
            stopped = stop.is_stopped();
        }
        if !tail.is_empty() {
            let sent = sender.send(Event::data(chunk_json(
                &id,
                &model,
                created,
                StreamDelta {
                    content: Some(tail),
                    ..StreamDelta::default()
                },
                None,
                None,
            )));
            if sent.is_err() {
                stream.cancel_and_drain().await;
                log.fail("client disconnected");
                return;
            }
        }
        if !recovered_calls.is_empty() {
            notes.push(format!("recovered {} drifted tool call(s)", recovered_calls.len()));
            for (index, call) in recovered_calls.iter().enumerate() {
                let sent = sender.send(Event::data(chunk_json(
                    &id,
                    &model,
                    created,
                    StreamDelta {
                        tool_calls: Some(vec![oai_tool_call(Some(index), call)]),
                        ..StreamDelta::default()
                    },
                    None,
                    None,
                )));
                if sent.is_err() {
                    stream.cancel_and_drain().await;
                    log.fail("client disconnected");
                    return;
                }
            }
            emitted_tool_calls = recovered_calls.len();
            finish_reason = "tool_calls".to_string();
            final_had_candidates = false;
        }
        if stopped {
            // A stop sequence ends the reply as a plain stop, whatever the backend reported.
            finish_reason = "stop".to_string();
            final_had_candidates = false;
            wrapped_arguments = 0;
        }
        // Same guard as the blocking path: calls the parser could not finalize must not
        // execute as a partial batch, so the turn reports a malformed tool call instead of
        // stalling on an absent or incomplete tool_calls array.
        if finish_reason == "tool_calls" && (emitted_tool_calls == 0 || final_had_candidates) {
            finish_reason = "malformed_tool_call".to_string();
        }
        if recovery.is_some()
            && finish_reason == "stop"
            && emitted_tool_calls == 0
            && (final_text.contains("<tool_call>") || final_text.contains("<function="))
        {
            notes.push("kept quoted tool-call tags as text".to_string());
        }
        if final_had_candidates {
            notes.push("model generated unfinished tool call(s)".to_string());
        }
        if wrapped_arguments > 0 {
            notes.push(format!("{wrapped_arguments} tool call(s) with unparseable arguments"));
        }
        log.finish(&finish_reason, final_stats.as_ref(), notes);
        let usage = final_stats
            .as_ref()
            .map_or_else(ChatCompletionUsage::default, |stats| usage_from_stats(stats, prefix_cache));
        let _ = sender.send(Event::data(chunk_json(
            &id,
            &model,
            created,
            StreamDelta::default(),
            Some(finish_reason),
            Some(usage),
        )));
    }
    let _ = sender.send(Event::data("[DONE]"));
}

/// Body text for the debug request log: JSON is normalised, anything else logged verbatim.
fn log_body_text(
    body: &str,
    is_json: bool,
) -> std::borrow::Cow<'_, str> {
    if is_json {
        serde_json::from_str::<serde_json::Value>(body)
            .map(|value| std::borrow::Cow::Owned(value.to_string()))
            .unwrap_or(std::borrow::Cow::Borrowed(body))
    } else {
        std::borrow::Cow::Borrowed(body)
    }
}

#[allow(private_interfaces)]
#[post("/chat/completions", format = "json", data = "<body>")]
#[tracing::instrument(skip_all, parent = &request_info.span)]
pub async fn handle_chat_completions(
    body: Data<'_>,
    _state: &State<ServerState>,
    chat: &State<ChatState>,
    request_info: &RequestInfo,
    content_type: &ContentType,
    cache_bypass: CacheBypass,
    tool_filter_bypass: ToolFilterBypass,
) -> ChatCompletionResult {
    let max_body_mb = chat.options.max_body_mb;
    let body = match body.open(ByteUnit::Mebibyte(max_body_mb)).into_string().await {
        Ok(body) if body.is_complete() => body.into_inner(),
        Ok(_) => {
            return invalid_request_response(
                "body",
                "request_too_large",
                format!("request body exceeds {max_body_mb} MiB"),
            );
        },
        Err(error) => {
            return invalid_request_response("body", "invalid_body", format!("failed to read request body: {error}"));
        },
    };
    if tracing::enabled!(tracing::Level::DEBUG) {
        tracing::debug!(
            "--> {} {} body={}",
            request_info.method,
            request_info.uri,
            log_body_text(&body, content_type.is_json())
        );
    }

    let mut request = match serde_json::from_str::<ChatCompletionRequest>(&body) {
        Ok(request) => request,
        Err(error) => {
            tracing::info!("rejected: {error}");
            return invalid_request_response(
                "body",
                "invalid_request",
                format!("failed to parse chat completion request: {error}"),
            );
        },
    };

    if chat.options.strict_openai_params
        && let Err((param, message)) = validate_openai_params(&request)
    {
        tracing::info!("rejected: {message}");
        return invalid_request_response(param, "unsupported_parameter", message);
    }
    if let Err((param, message)) = validate_token_limits(&request) {
        tracing::info!("rejected: {message}");
        return invalid_request_response(param, "out_of_range", message);
    }
    if let Some(n) = ignored_n(&request) {
        warn_ignored_n_once(n);
    }
    let stop = StopMatcher::new(requested_stop_sequences(&request));

    let route = match resolve_route(request.model.as_deref(), chat) {
        Ok(route) => route,
        Err((code, message)) => {
            return invalid_request_response("model", code, message);
        },
    };
    clamp_output_tokens(&mut request, route.target.context_length);
    // Reject everything that would be a 400 before taking a queue slot, so a bad request is
    // never answered 429. The real builds below run after compaction on the final messages.
    if chat.options.max_queued_requests.is_some() && !route.is_sidecar {
        let invalid = validate_sampling(&request)
            .map_err(|(param, message)| (param, "out_of_range".to_string(), message))
            .and_then(|()| {
                build_reply_config_with_budget(
                    &request,
                    route.target.thinking_support,
                    route.default_effort,
                    route.default_thinking_budget,
                )
                .map(drop)
                .map_err(|error| ("response_format", error.code().to_string(), error.message()))
            })
            .and_then(|()| {
                build_messages_with_default_effort(&request, route.target.thinking_support, route.default_effort)
                    .map(drop)
                    .map_err(|error| (error.param(), error.code().to_string(), error.into_detail()))
            });
        if let Err((param, code, message)) = invalid {
            tracing::info!("rejected: {message}");
            return invalid_request_response(param, &code, message);
        }
    }
    // Opt-in bound on coder requests waiting for the session. The slot is held by the spawned
    // task (or dropped with this handler on any early return), so it is freed on every path.
    let queue_slot = match chat.options.max_queued_requests {
        Some(max_queued) if !route.is_sidecar => match QueueSlot::try_acquire(&chat.queued_requests, max_queued) {
            Some(slot) => Some(slot),
            None => return queue_full_response(max_queued),
        },
        _ => None,
    };
    let target = route.target;
    let model = route.response_model;
    let created = request_info.created_at;
    let is_stream = request.stream.unwrap_or(false);
    let arbiter = chat.arbiter.clone();
    if !route.is_sidecar {
        if tool_filter_bypass.0 {
            tracing::info!("tool-output sidecar filter bypassed for this request (X-M4-Tool-Filter: off)");
        } else {
            let filtered = maybe_filter_tool_outputs(
                &mut request.messages,
                chat.sidecar.as_ref(),
                arbiter.as_ref(),
                &chat.tool_filter_cache,
                chat.compactor,
            )
            .await;
            if filtered > 0 {
                tracing::info!(filtered_tool_outputs = filtered, "compressed oversized tool outputs");
            }
        }
        match maybe_compact_episodes(
            &mut request.messages,
            Some(target),
            chat.sidecar.as_ref(),
            arbiter.as_ref(),
            chat.governor.as_deref(),
            Some(&chat.episode_summary_cache),
            chat.compactor,
        )
        .await
        {
            CompactionOutcome::Compacted(_) => {
                tracing::info!("compacted older episodes into SESSION_STATE.md anchored at C0");
            },
            CompactionOutcome::ReusedCachedSummary => {
                tracing::debug!("reused cached SESSION_STATE.md summary for previously compacted episodes");
            },
            CompactionOutcome::None => {},
        }
    }
    let log = RequestLog::start(
        is_stream,
        request.messages.len(),
        request.tools.as_ref().map_or(0, Vec::len),
        request.reasoning_effort.as_ref().and_then(serde_json::Value::as_str).or(Some("unspecified")),
    );
    if cache_bypass.0 && target.prefix_cache {
        log.note("prefix cache bypassed for this request (X-M4-Cache: off)");
    }

    if let Err((param, message)) = validate_sampling(&request) {
        log.fail(&message);
        return invalid_request_response(param, "out_of_range", message);
    }
    let config = match build_reply_config_with_budget(
        &request,
        target.thinking_support,
        route.default_effort,
        route.default_thinking_budget,
    ) {
        Ok(config) => config,
        Err(error) => {
            log.fail(&error.message());
            return invalid_request_response("response_format", error.code(), error.message());
        },
    };
    // Last reader of the request's messages: move them instead of cloning every text part and image.
    let oai_messages = std::mem::take(&mut request.messages);
    let messages = match build_messages_owned(&request, oai_messages, target.thinking_support, route.default_effort) {
        Ok(messages) => messages,
        Err(error) => {
            let param = error.param();
            let code = error.code();
            let detail = error.into_detail();
            log.fail(&detail);
            return invalid_request_response(param, code, detail);
        },
    };

    // The parser keeps every argument the text the model wrote; the declared
    // schemas restore the types when replies cross back into the OpenAI wire format.
    let parameter_types = tool_parameter_types(request.tools.as_deref());
    // Only for the tools the model was shown (`tool_choice` may hide them all).
    let recovery = chat.options.tool_call_recovery.then(|| {
        let active = choose_tools(request.tools.as_deref(), request.tool_choice.as_ref()).unwrap_or_default();
        ToolRecovery::new(&active, parameter_types.clone())
    });

    let scheduled = (!route.is_sidecar && !cache_bypass.0 && BatchScheduler::supports_request(&messages, &config))
        .then(|| chat.batch_scheduler.clone())
        .flatten();
    let id = request_info.id.as_str().to_owned();
    if is_stream {
        let session = Arc::clone(&target.session);
        let (sender, receiver) = mpsc::unbounded_channel::<Event>();
        tokio::spawn(
            run_stream(
                session,
                scheduled,
                messages,
                config,
                id,
                model,
                created,
                target.prefix_cache,
                CacheGate {
                    bypass: cache_bypass.0,
                    tainted: Arc::clone(&target.cache_tainted),
                },
                parameter_types,
                recovery,
                stop,
                route.is_sidecar,
                arbiter,
                sender,
                log,
                queue_slot,
            )
            .in_current_span(),
        );
        let body: Pin<Box<dyn Stream<Item = Event> + Send>> = Box::pin(UnboundedReceiverStream::new(receiver));
        ChatCompletionResult::Stream(EventStream::from(body))
    } else {
        let session = Arc::clone(&target.session);
        let (sender, receiver) = mpsc::unbounded_channel::<Vec<u8>>();
        let (early_sender, early_receiver) = oneshot::channel::<EarlyOutcome>();
        tokio::spawn(
            run_blocking(
                session,
                scheduled,
                messages,
                config,
                id,
                model,
                created,
                target.prefix_cache,
                CacheGate {
                    bypass: cache_bypass.0,
                    tainted: Arc::clone(&target.cache_tainted),
                },
                parameter_types,
                recovery,
                stop,
                route.is_sidecar,
                arbiter,
                sender,
                early_sender,
                log,
                queue_slot,
            )
            .in_current_span(),
        );
        // A failure before generation starts (context overflow, prefill error) still gets
        // its real HTTP status. A long queue or prefill falls through to the committed 200.
        if let Some((status, body)) = await_early_failure(early_receiver, BLOCKING_STATUS_WAIT).await {
            return ChatCompletionResult::Error(status::Custom(status, Json(body)));
        }
        let body: Pin<Box<dyn Stream<Item = Vec<u8>> + Send>> = Box::pin(UnboundedReceiverStream::new(receiver));
        // Hand the body to Rocket immediately so it can write keepalives and
        // drop the receiver when the client disconnects. A backend error after
        // generation started (or after the status wait) is sent in the 200 body.
        ChatCompletionResult::Json(Status::Ok, ByteStream::from(body))
    }
}

#[cfg(test)]
#[path = "../../unit/server/chat_completions_test.rs"]
mod tests;

#[cfg(test)]
#[path = "../../unit/server/hermes_e2e_test.rs"]
mod hermes_e2e_tests;
