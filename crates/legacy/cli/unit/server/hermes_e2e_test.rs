use std::{
    convert::Infallible,
    pin::Pin,
    sync::{
        Arc, Mutex as StdMutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use futures_util::StreamExt;
use rocket::{
    http::{ContentType, Status},
    local::asynchronous::Client,
};
use shoji::{
    traits::{
        Backend,
        backend::{
            Error, Instance as BackendInstance, InstanceStream, NoMetricsStream, SessionControl, SessionRewindReport,
            State,
            chat_message::{Backend as ChatMessageBackend, Output, ToolCallState},
        },
    },
    types::{
        basic::{Grammar, SamplingMethod, ToolCall, Value},
        model::{ModelAccessibility, ModelSource, ModelSpecialization},
        session::chat::{ChatConfig, ChatMessage, ChatReplyConfig, ChatReplyFinishReason},
    },
};
use uzu::session::chat::ChatSession;

use super::*;
use crate::server::handle_models;

struct ScriptedState {
    compact_calls: Arc<AtomicUsize>,
    rewind_calls: Arc<AtomicUsize>,
}

impl SessionControl for ScriptedState {
    fn current_token_count(&self) -> usize {
        10_000
    }

    fn compact_to_anchor_c0(&mut self) -> Result<shoji::traits::backend::SessionCompactionReport, String> {
        self.compact_calls.fetch_add(1, Ordering::SeqCst);
        Ok(shoji::traits::backend::SessionCompactionReport {
            pre_compaction_tokens: 10_000,
            anchor_c0_tokens: 512,
            reclaimed_sparse_bytes: 4096,
            rewind_elapsed_us: 73,
        })
    }

    fn rewind_or_match(
        &mut self,
        target_tokens: &[u64],
    ) -> Result<SessionRewindReport, String> {
        self.rewind_calls.fetch_add(1, Ordering::SeqCst);
        Ok(SessionRewindReport {
            matched_tokens: target_tokens.len(),
            restored_checkpoint_len: 512,
            replay_start: 512,
            ..Default::default()
        })
    }
}

impl State for ScriptedState {
    fn session_control(&mut self) -> Option<&mut dyn SessionControl> {
        Some(self)
    }
}

struct ScriptedMessageInstance {
    last_config: Arc<StdMutex<Option<ChatReplyConfig>>>,
    reset_calls: Arc<AtomicUsize>,
    compact_calls: Arc<AtomicUsize>,
    rewind_calls: Arc<AtomicUsize>,
}

impl Clone for ScriptedMessageInstance {
    fn clone(&self) -> Self {
        Self {
            last_config: self.last_config.clone(),
            reset_calls: self.reset_calls.clone(),
            compact_calls: self.compact_calls.clone(),
            rewind_calls: self.rewind_calls.clone(),
        }
    }
}

impl BackendInstance for ScriptedMessageInstance {
    type StreamConfig = ChatReplyConfig;
    type StreamInput = Vec<ChatMessage>;
    type StreamOutput = Output;
    type StreamMetrics = Option<Infallible>;

    fn state(&self) -> Pin<Box<dyn Future<Output = Result<Box<dyn State>, Error>> + Send + '_>> {
        self.reset_calls.fetch_add(1, Ordering::SeqCst);
        let compact_calls = self.compact_calls.clone();
        let rewind_calls = self.rewind_calls.clone();
        Box::pin(async move {
            Ok(Box::new(ScriptedState {
                compact_calls,
                rewind_calls,
            }) as Box<dyn State>)
        })
    }

    fn stream<'a>(
        &'a self,
        input: &'a Self::StreamInput,
        _state: &'a mut dyn State,
        config: Self::StreamConfig,
        cancel_token: tokio_util::sync::CancellationToken,
    ) -> Pin<Box<dyn InstanceStream<Item = Result<Self::StreamOutput, Error>, Metrics = Self::StreamMetrics> + Send + 'a>>
    {
        *self.last_config.lock().unwrap() = Some(config.clone());
        let forced_error: Option<Error> = input.iter().find_map(|message| {
            let text = message.text().unwrap_or_default();
            if text.contains("FORCE_OVERFLOW") {
                Some(Box::new(shoji::types::basic::BackendError::ContextOverflow {}) as Error)
            } else if text.contains("FORCE_BACKEND_FAILURE") {
                Some(Box::new(shoji::types::basic::BackendError::Backend {
                    message: "scripted backend failure".to_string(),
                }) as Error)
            } else {
                None
            }
        });
        if let Some(error) = forced_error {
            return Box::pin(NoMetricsStream::new(futures_util::stream::once(async move { Err(error) })));
        }
        if input.iter().any(|message| message.text().unwrap_or_default().contains("FORCE_STREAM_TOOL_ERROR")) {
            // A candidate whose name changes mid-stream makes ToolCallStreamer fail.
            let candidate = |name: &str| Output {
                tool_calls: vec![ToolCallState::Candidate(format!("<function={name}>\n"))],
                ..Default::default()
            };
            return Box::pin(NoMetricsStream::new(futures_util::stream::iter(vec![
                Ok(candidate("alpha")),
                Ok(candidate("beta")),
            ])));
        }
        // `FORCE_SCRIPT|[{"text": "...", "candidate": "...", "finish": "stop"|"tool_calls"}, ...]` replays
        // those outputs: `text` is the whole text so far, `candidate` an unfinished tool call.
        if let Some(script) = input
            .iter()
            .map(|message| message.text().unwrap_or_default())
            .find_map(|text| text.strip_prefix("FORCE_SCRIPT|").map(str::to_string))
        {
            let steps: Vec<serde_json::Value> = serde_json::from_str(&script).expect("script is a JSON array");
            let outputs: Vec<Result<Output, Error>> = steps
                .iter()
                .map(|step| {
                    Ok(Output {
                        text: step["text"].as_str().map(str::to_string),
                        tool_calls: step["candidate"]
                            .as_str()
                            .map(|candidate| ToolCallState::Candidate(candidate.to_string()))
                            .into_iter()
                            .collect(),
                        finish_reason: step["finish"].as_str().map(|finish| match finish {
                            "tool_calls" => ChatReplyFinishReason::ToolCalls,
                            _ => ChatReplyFinishReason::Stop,
                        }),
                        ..Default::default()
                    })
                })
                .collect();
            return Box::pin(NoMetricsStream::new(futures_util::stream::iter(outputs)));
        }
        // `FORCE_BARE_TOOL|a|b` streams the pieces as growing text (a bare-JSON tool call), then
        // finishes the turn with that text rewritten into a finished tool call, as the session does
        // for bare-JSON formats. Checked before `FORCE_PIECES` so an earlier turn of the same
        // conversation (the backend sees the whole history) cannot shadow it.
        if let Some(text) = input
            .iter()
            .map(|message| message.text().unwrap_or_default())
            .find(|text| text.starts_with("FORCE_BARE_TOOL|"))
        {
            let mut so_far = String::new();
            let mut outputs: Vec<Result<Output, Error>> = text
                .split('|')
                .skip(1)
                .map(|piece| {
                    so_far.push_str(piece);
                    Ok(Output {
                        text: Some(so_far.clone()),
                        ..Default::default()
                    })
                })
                .collect();
            outputs.push(Ok(Output {
                tool_calls: vec![ToolCallState::Finished(ToolCall {
                    identifier: Some("call-bare".to_string()),
                    name: "search".to_string(),
                    arguments: Value {
                        json: r#"{"q":"hermes"}"#.to_string(),
                    },
                })],
                finish_reason: Some(ChatReplyFinishReason::ToolCalls),
                ..Default::default()
            }));
            return Box::pin(NoMetricsStream::new(futures_util::stream::iter(outputs)));
        }
        // `FORCE_PIECES|a|b|c` streams the pieces as growing text outputs. `FORCE_HANG_PIECES|...` does
        // the same and then waits for cancellation instead of finishing, so a test that expects
        // generation to be stopped early hangs if the server never cancels.
        if let Some(script) = input.iter().find_map(|message| {
            let text = message.text().unwrap_or_default();
            text.starts_with("FORCE_PIECES|")
                .then(|| (false, text.clone()))
                .or_else(|| text.starts_with("FORCE_HANG_PIECES|").then(|| (true, text.clone())))
        }) {
            let (hang, text) = script;
            // Backend outputs carry the whole text so far, not a delta.
            let mut so_far = String::new();
            let pieces: Vec<Result<Output, Error>> = text
                .split('|')
                .skip(1)
                .map(|piece| {
                    so_far.push_str(piece);
                    Ok(Output {
                        text: Some(so_far.clone()),
                        ..Default::default()
                    })
                })
                .collect();
            let tail = futures_util::stream::once(async move {
                if hang {
                    cancel_token.cancelled().await;
                    Ok(Output {
                        text: Some(so_far),
                        finish_reason: Some(ChatReplyFinishReason::Cancelled),
                        ..Default::default()
                    })
                } else {
                    Ok(Output {
                        text: Some(so_far),
                        finish_reason: Some(ChatReplyFinishReason::Stop),
                        ..Default::default()
                    })
                }
            });
            return Box::pin(NoMetricsStream::new(futures_util::stream::iter(pieces).chain(tail)));
        }
        let has_tools = input.iter().any(|message| !message.tool_namespaces().is_empty());
        let output = if has_tools {
            Output {
                tool_calls: vec![ToolCallState::Finished(ToolCall {
                    identifier: Some("call-1".to_string()),
                    name: "search".to_string(),
                    arguments: Value {
                        json: r#"{"q":"hermes"}"#.to_string(),
                    },
                })],
                finish_reason: Some(ChatReplyFinishReason::ToolCalls),
                ..Default::default()
            }
        } else {
            Output {
                text: Some(if config.max_thinking_tokens == Some(0) {
                    "sidecar answer".to_string()
                } else {
                    "coder answer".to_string()
                }),
                finish_reason: Some(ChatReplyFinishReason::Stop),
                ..Default::default()
            }
        };
        Box::pin(NoMetricsStream::new(futures_util::stream::once(async move { Ok(output) })))
    }

    fn peak_memory_usage(&self) -> Option<usize> {
        None
    }
}

struct ScriptedBackend {
    instance: Arc<ScriptedMessageInstance>,
}

impl Backend for ScriptedBackend {
    fn identifier(&self) -> String {
        "scripted".to_string()
    }

    fn version(&self) -> String {
        "1".to_string()
    }

    fn as_chat_via_message_capable(&self) -> Option<&dyn ChatMessageBackend> {
        Some(self)
    }
}

impl ChatMessageBackend for ScriptedBackend {
    fn instance(
        &self,
        _reference: String,
        _config: ChatConfig,
    ) -> Pin<Box<dyn Future<Output = Result<Box<dyn shoji::traits::backend::chat_message::Instance>, Error>> + Send + '_>>
    {
        Box::pin(async move {
            Ok(Box::new(self.instance.as_ref().clone()) as Box<dyn shoji::traits::backend::chat_message::Instance>)
        })
    }
}

#[derive(Clone)]
struct ScriptedCounters {
    reset_calls: Arc<AtomicUsize>,
    compact_calls: Arc<AtomicUsize>,
    rewind_calls: Arc<AtomicUsize>,
    last_config: Arc<StdMutex<Option<ChatReplyConfig>>>,
}

async fn scripted_session() -> (ChatSession, ScriptedCounters) {
    let reset_calls = Arc::new(AtomicUsize::new(0));
    let compact_calls = Arc::new(AtomicUsize::new(0));
    let rewind_calls = Arc::new(AtomicUsize::new(0));
    let last_config = Arc::new(StdMutex::new(None));
    let instance = Arc::new(ScriptedMessageInstance {
        last_config: last_config.clone(),
        reset_calls: reset_calls.clone(),
        compact_calls: compact_calls.clone(),
        rewind_calls: rewind_calls.clone(),
    });
    let backend = Arc::new(ScriptedBackend {
        instance,
    });
    let model = shoji::types::model::Model::external(
        "scripted".into(),
        "scripted".into(),
        "Scripted".into(),
        "scripted".into(),
        "Scripted".into(),
        "1".into(),
        vec![ModelSpecialization::Chat {
            supports_vision: false,
        }],
        ModelAccessibility::OnDevice {
            source: ModelSource::Filesystem {
                path: String::new(),
            },
        },
        None,
    );
    let session = ChatSession::new(backend, ChatConfig::default(), model, None).await.unwrap();
    (
        session,
        ScriptedCounters {
            reset_calls,
            compact_calls,
            rewind_calls,
            last_config,
        },
    )
}

async fn test_chat_state() -> (ChatState, ScriptedCounters, ScriptedCounters) {
    let (coder, coder_counters) = scripted_session().await;
    let (sidecar, sidecar_counters) = scripted_session().await;
    (
        ChatState {
            coder: ChatModelSession {
                model_name: CODER_DEFAULT_MODEL.to_string(),
                session: Arc::new(tokio::sync::Mutex::new(coder)),
                thinking_support: crate::common::thinking::ThinkingSupport::Levels {
                    effort: ReasoningEffort::Default,
                    supported: crate::common::thinking::ReasoningEffortSet::ALL,
                },
                prefix_cache: true,
                cache_tainted: Arc::default(),
                context_length: None,
                ane_prefill: false,
            },
            sidecar: Some(ChatModelSession {
                model_name: "lfm3-test".to_string(),
                session: Arc::new(tokio::sync::Mutex::new(sidecar)),
                thinking_support: crate::common::thinking::ThinkingSupport::Unsupported,
                prefix_cache: true,
                cache_tainted: Arc::default(),
                context_length: None,
                ane_prefill: false,
            }),
            arbiter: None,
            batch_scheduler: None,
            governor: None,
            tool_filter_cache: Arc::new(std::sync::Mutex::new(ToolOutputFilterCache::default())),
            episode_summary_cache: Arc::new(std::sync::Mutex::new(EpisodeSummaryCache::default())),
            compactor: CompactorConfig::default(),
            options: ChatOptions::default(),
            queued_requests: Arc::new(AtomicUsize::new(0)),
        },
        coder_counters,
        sidecar_counters,
    )
}

async fn client() -> (Client, ScriptedCounters, ScriptedCounters) {
    let (state, coder_counters, sidecar_counters) = test_chat_state().await;
    (client_with_state(state).await, coder_counters, sidecar_counters)
}

async fn client_with_state(state: ChatState) -> Client {
    let rocket = rocket::build()
        .manage(ServerState {
            model_name: CODER_DEFAULT_MODEL.to_string(),
            advertised_models: vec![
                CODER_DEFAULT_MODEL.to_string(),
                CODER_FAST_MODEL.to_string(),
                CODER_DEEP_MODEL.to_string(),
                SIDECAR_MODEL_ALIAS.to_string(),
            ],
        })
        .manage(state)
        .mount("/v1", rocket::routes![handle_models, handle_chat_completions]);
    Client::tracked(rocket).await.unwrap()
}

async fn post_chat(
    client: &Client,
    body: serde_json::Value,
) -> serde_json::Value {
    let response =
        client.post("/v1/chat/completions").header(ContentType::JSON).body(body.to_string()).dispatch().await;
    assert_eq!(response.status(), Status::Ok);
    response.into_json().await.unwrap()
}

async fn post_chat_cache_header(
    client: &Client,
    body: serde_json::Value,
    cache_header: Option<&str>,
) -> serde_json::Value {
    let mut request = client.post("/v1/chat/completions").header(ContentType::JSON).body(body.to_string());
    if let Some(value) = cache_header {
        request = request.header(rocket::http::Header::new("X-M4-Cache", value.to_string()));
    }
    let response = request.dispatch().await;
    assert_eq!(response.status(), Status::Ok);
    response.into_json().await.unwrap()
}

fn conversation(turns: usize) -> serde_json::Value {
    let mut messages = vec![serde_json::json!({"role": "user", "content": "cache probe 0"})];
    for turn in 1..turns {
        messages.push(serde_json::json!({"role": "assistant", "content": "coder answer"}));
        messages.push(serde_json::json!({"role": "user", "content": format!("cache probe {turn}")}));
    }
    serde_json::json!({"model": CODER_DEFAULT_MODEL, "messages": messages})
}

// Without the header a follow-up turn extends the live session (no reset): the existing behaviour.
#[tokio::test]
async fn cache_header_absent_reuses_the_session_prefix() {
    let (client, counters, _) = client().await;
    let first = post_chat_cache_header(&client, conversation(1), None).await;
    let resets = counters.reset_calls.load(Ordering::SeqCst);
    let second = post_chat_cache_header(&client, conversation(2), None).await;
    assert_eq!(counters.reset_calls.load(Ordering::SeqCst), resets, "cached turn must not reset the session");
    assert_eq!(first["choices"][0]["message"]["content"], second["choices"][0]["message"]["content"]);
}

// `X-M4-Cache: off` forces a cold prefill for that request, leaves no reusable entry for the next
// one, and returns the same output; caching resumes afterwards.
#[tokio::test]
async fn cache_header_off_bypasses_reads_and_writes_for_one_request() {
    let (client, counters, _) = client().await;
    post_chat_cache_header(&client, conversation(1), None).await;
    let cached = post_chat_cache_header(&client, conversation(2), None).await;
    let resets = counters.reset_calls.load(Ordering::SeqCst);

    // Read bypass: the same extension that was a cache hit above now starts cold.
    let bypassed = post_chat_cache_header(&client, conversation(3), Some("OFF")).await;
    assert_eq!(counters.reset_calls.load(Ordering::SeqCst), resets + 1, "bypassed request must prefill cold");
    assert_eq!(cached["choices"][0]["message"]["content"], bypassed["choices"][0]["message"]["content"]);

    // Write bypass: what the bypassed request left behind is not reused by the next normal request.
    post_chat_cache_header(&client, conversation(4), None).await;
    assert_eq!(counters.reset_calls.load(Ordering::SeqCst), resets + 2, "bypassed state must not be read");

    // Caching is back to normal for the turn after that.
    post_chat_cache_header(&client, conversation(5), None).await;
    assert_eq!(counters.reset_calls.load(Ordering::SeqCst), resets + 2, "cache must resume after the bypass");

    // Any value other than `off` leaves the default behaviour.
    post_chat_cache_header(&client, conversation(6), Some("on")).await;
    assert_eq!(counters.reset_calls.load(Ordering::SeqCst), resets + 2);
}

#[tokio::test]
async fn models_route_lists_all_four_hermes_routes() {
    let (client, _, _) = client().await;
    let response = client.get("/v1/models").dispatch().await;
    assert_eq!(response.status(), Status::Ok);
    let body: serde_json::Value = response.into_json().await.unwrap();
    let ids = body["data"].as_array().unwrap().iter().map(|model| model["id"].as_str().unwrap()).collect::<Vec<_>>();
    assert_eq!(ids, [CODER_DEFAULT_MODEL, CODER_FAST_MODEL, CODER_DEEP_MODEL, SIDECAR_MODEL_ALIAS]);
}

#[tokio::test]
async fn lfm3_sidecar_defaults_to_disabled_thinking_and_returns_content() {
    let (client, _, sidecar_counters) = client().await;
    let body = post_chat(
        &client,
        serde_json::json!({
            "model": SIDECAR_MODEL_ALIAS,
            "messages": [{"role": "user", "content": "sidecar"}]
        }),
    )
    .await;
    assert_eq!(body["choices"][0]["message"]["content"], "sidecar answer");
    assert!(body["choices"][0]["message"]["reasoning_content"].is_null());
    let config = sidecar_counters.last_config.lock().unwrap().clone().unwrap();
    assert_eq!(config.max_thinking_tokens, Some(0));
}

#[tokio::test]
async fn sampling_penalties_parse_and_propagate() {
    let (client, coder_counters, _) = client().await;
    let body = post_chat(
        &client,
        serde_json::json!({
            "model": CODER_DEFAULT_MODEL,
            "messages": [{"role": "user", "content": "penalties"}],
            "presence_penalty": 1.5,
            "frequency_penalty": 0.75
        }),
    )
    .await;
    assert_eq!(body["choices"][0]["message"]["content"], "coder answer");
    let config = coder_counters.last_config.lock().unwrap().clone().unwrap();
    assert!(matches!(
        config.sampling_policy,
        uzu::types::basic::SamplingPolicy::Custom {
            method: SamplingMethod::Stochastic {
                presence_penalty: Some(1.5),
                frequency_penalty: Some(0.75),
                ..
            }
        }
    ));
}

#[tokio::test]
async fn required_strict_tools_execute_without_silent_drop() {
    let (client, coder_counters, _) = client().await;
    let body = post_chat(
        &client,
        serde_json::json!({
            "model": CODER_DEFAULT_MODEL,
            "messages": [{"role": "user", "content": "search"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "search",
                    "strict": true,
                    "parameters": {
                        "type": "object",
                        "properties": {"q": {"type": "string"}},
                        "required": ["q"],
                        "additionalProperties": false
                    }
                }
            }],
            "tool_choice": "required"
        }),
    )
    .await;
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(body["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "search");
    assert_eq!(body["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"], r#"{"q":"hermes"}"#);
    let config = coder_counters.last_config.lock().unwrap().clone().unwrap();
    assert!(matches!(config.grammar, Some(Grammar::JsonSchema { .. })));
}

#[tokio::test]
async fn compaction_uses_anchor_c0_rewind_without_reset() {
    let (mut state, coder_counters, _) = test_chat_state().await;
    state.compactor.compaction_token_threshold = 1;
    let rocket = rocket::build()
        .manage(ServerState {
            model_name: CODER_DEFAULT_MODEL.to_string(),
            advertised_models: vec![CODER_DEFAULT_MODEL.to_string()],
        })
        .manage(state)
        .mount("/v1", rocket::routes![handle_chat_completions]);
    let client = Client::tracked(rocket).await.unwrap();
    post_chat(
        &client,
        serde_json::json!({
            "model": CODER_DEFAULT_MODEL,
            "messages": [
                {"role": "system", "content": "anchor"},
                {"role": "user", "content": "prime"}
            ]
        }),
    )
    .await;
    let reset_before = coder_counters.reset_calls.load(Ordering::SeqCst);
    post_chat(
        &client,
        serde_json::json!({
            "model": CODER_DEFAULT_MODEL,
            "messages": [
                {"role": "system", "content": "anchor"},
                {"role": "user", "content": "episode 1"},
                {"role": "assistant", "content": "work 1"},
                {"role": "tool", "tool_call_id": "call-1", "content": "ok"},
                {"role": "user", "content": "episode 2"},
                {"role": "assistant", "content": "work 2"},
                {"role": "tool", "tool_call_id": "call-2", "content": "ok"},
                {"role": "user", "content": "current"}
            ]
        }),
    )
    .await;
    assert_eq!(coder_counters.compact_calls.load(Ordering::SeqCst), 1);
    assert_eq!(coder_counters.rewind_calls.load(Ordering::SeqCst), 1);
    assert_eq!(coder_counters.reset_calls.load(Ordering::SeqCst), reset_before);
}

async fn post_chat_raw(
    client: &Client,
    body: serde_json::Value,
) -> (Status, serde_json::Value) {
    let response =
        client.post("/v1/chat/completions").header(ContentType::JSON).body(body.to_string()).dispatch().await;
    let status = response.status();
    let text = response.into_string().await.unwrap();
    (status, serde_json::from_str(text.trim()).unwrap_or_else(|error| panic!("body is not JSON ({error}): {text}")))
}

#[tokio::test]
async fn blocking_context_overflow_returns_400_with_openai_error_json() {
    let (client, _, _) = client().await;
    let (status, body) = post_chat_raw(
        &client,
        serde_json::json!({
            "model": CODER_DEFAULT_MODEL,
            "stream": false,
            "messages": [{"role": "user", "content": "FORCE_OVERFLOW"}]
        }),
    )
    .await;
    assert_eq!(status, Status::BadRequest);
    assert_eq!(body["error"]["code"], "context_length_exceeded");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["param"], "messages");
}

#[tokio::test]
async fn blocking_backend_failure_returns_500_server_error() {
    let (client, _, _) = client().await;
    let (status, body) = post_chat_raw(
        &client,
        serde_json::json!({
            "model": CODER_DEFAULT_MODEL,
            "stream": false,
            "messages": [{"role": "user", "content": "FORCE_BACKEND_FAILURE"}]
        }),
    )
    .await;
    assert_eq!(status, Status::InternalServerError);
    assert_eq!(body["error"]["code"], "backend_error");
    assert_eq!(body["error"]["type"], "server_error");
}

#[tokio::test]
async fn blocking_success_still_returns_200() {
    let (client, _, _) = client().await;
    let (status, body) = post_chat_raw(
        &client,
        serde_json::json!({
            "model": CODER_DEFAULT_MODEL,
            "stream": false,
            "messages": [{"role": "user", "content": "hello"}]
        }),
    )
    .await;
    assert_eq!(status, Status::Ok);
    assert_eq!(body["choices"][0]["message"]["content"], "coder answer");
}

fn last_token_limit(counters: &ScriptedCounters) -> Option<u32> {
    counters.last_config.lock().unwrap().clone().unwrap().token_limit
}

fn last_thinking_limit(counters: &ScriptedCounters) -> Option<u32> {
    counters.last_config.lock().unwrap().clone().unwrap().max_thinking_tokens
}

#[tokio::test]
async fn output_token_limits_clamp_to_known_context_length() {
    let (mut state, counters, _) = test_chat_state().await;
    state.coder.context_length = Some(4096);
    let client = client_with_state(state).await;
    post_chat(
        &client,
        serde_json::json!({
            "model": CODER_DEFAULT_MODEL,
            "messages": [{"role": "user", "content": "clamp"}],
            "max_tokens": 4_000_000_000u64,
            "max_thinking_tokens": 4_000_000_000u64
        }),
    )
    .await;
    assert_eq!(last_token_limit(&counters), Some(4096));
    assert_eq!(last_thinking_limit(&counters), Some(4096));

    post_chat(
        &client,
        serde_json::json!({
            "model": CODER_DEFAULT_MODEL,
            "messages": [{"role": "user", "content": "clamp"}],
            "max_completion_tokens": 4_000_000_000u64
        }),
    )
    .await;
    assert_eq!(last_token_limit(&counters), Some(4096));

    // A limit within the context is untouched.
    post_chat(
        &client,
        serde_json::json!({
            "model": CODER_DEFAULT_MODEL,
            "messages": [{"role": "user", "content": "clamp"}],
            "max_tokens": 100
        }),
    )
    .await;
    assert_eq!(last_token_limit(&counters), Some(100));
}

#[tokio::test]
async fn output_token_limits_clamp_to_constant_without_context_length() {
    let (client, counters, _) = client().await;
    post_chat(
        &client,
        serde_json::json!({
            "model": CODER_DEFAULT_MODEL,
            "messages": [{"role": "user", "content": "clamp"}],
            "max_tokens": 4_000_000_000u64
        }),
    )
    .await;
    assert_eq!(last_token_limit(&counters), Some(FALLBACK_MAX_OUTPUT_TOKENS));
}

#[tokio::test]
async fn zero_max_tokens_is_rejected_with_400() {
    let (client, _, _) = client().await;
    for field in ["max_tokens", "max_completion_tokens"] {
        let (status, body) = post_chat_raw(
            &client,
            serde_json::json!({
                "model": CODER_DEFAULT_MODEL,
                "messages": [{"role": "user", "content": "zero"}],
                field: 0
            }),
        )
        .await;
        assert_eq!(status, Status::BadRequest, "{field}");
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert_eq!(body["error"]["param"], field);
    }
    // max_thinking_tokens = 0 legitimately disables thinking.
    let (status, _) = post_chat_raw(
        &client,
        serde_json::json!({
            "model": CODER_DEFAULT_MODEL,
            "messages": [{"role": "user", "content": "zero"}],
            "max_thinking_tokens": 0
        }),
    )
    .await;
    assert_eq!(status, Status::Ok);
}

#[tokio::test]
async fn body_larger_than_max_body_mb_is_rejected() {
    let (mut state, _, _) = test_chat_state().await;
    state.options.max_body_mb = 0;
    let client = client_with_state(state).await;
    let (status, body) = post_chat_raw(
        &client,
        serde_json::json!({"model": CODER_DEFAULT_MODEL, "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;
    assert_eq!(status, Status::BadRequest);
    assert_eq!(body["error"]["code"], "request_too_large");
}

#[tokio::test]
async fn strict_openai_params_rejects_n_and_malformed_stop_only_when_enabled() {
    let request = |extra: serde_json::Value| {
        let mut body =
            serde_json::json!({"model": CODER_DEFAULT_MODEL, "messages": [{"role": "user", "content": "hi"}]});
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        body
    };

    // Default (off): n is silently ignored, as before, and stop is honoured.
    let (client, _, _) = client().await;
    for extra in [serde_json::json!({"n": 2}), serde_json::json!({"stop": ["END"]})] {
        let (status, _) = post_chat_raw(&client, request(extra)).await;
        assert_eq!(status, Status::Ok);
    }

    let (mut state, _, _) = test_chat_state().await;
    state.options.strict_openai_params = true;
    let client = client_with_state(state).await;
    for (extra, param) in [(serde_json::json!({"n": 2}), "n")] {
        let (status, body) = post_chat_raw(&client, request(extra)).await;
        assert_eq!(status, Status::BadRequest, "{param}");
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert_eq!(body["error"]["param"], param);
    }
    for (extra, param) in [
        (serde_json::json!({"n": 0}), "n"),
        (serde_json::json!({"n": -1}), "n"),
        (serde_json::json!({"n": 1.5}), "n"),
        (serde_json::json!({"n": "2"}), "n"),
        (serde_json::json!({"n": "1"}), "n"),
        (serde_json::json!({"stop": 5}), "stop"),
        (serde_json::json!({"stop": {"a": 1}}), "stop"),
        (serde_json::json!({"stop": true}), "stop"),
        (serde_json::json!({"stop": [1]}), "stop"),
        (serde_json::json!({"stop": ["a", "b", "c", "d", "e"]}), "stop"),
        (serde_json::json!({"stop": "a".repeat(257)}), "stop"),
        (serde_json::json!({"stop": ["ok", "a".repeat(257)]}), "stop"),
    ] {
        let (status, body) = post_chat_raw(&client, request(extra.clone())).await;
        assert_eq!(status, Status::BadRequest, "{extra}");
        assert_eq!(body["error"]["param"], param, "{extra}");
    }
    for extra in [
        serde_json::json!({"n": 1}),
        serde_json::json!({"stop": []}),
        serde_json::json!({"stop": null}),
        serde_json::json!({"stop": ""}),
        serde_json::json!({"stop": "END"}),
        serde_json::json!({"stop": ["END", "STOP", "", "x"]}),
        serde_json::json!({}),
    ] {
        let (status, _) = post_chat_raw(&client, request(extra.clone())).await;
        assert_eq!(status, Status::Ok, "{extra}");
    }
}

#[tokio::test]
async fn stream_tool_call_error_still_terminates_with_done() {
    let (client, _, _) = client().await;
    let response = client
        .post("/v1/chat/completions")
        .header(ContentType::JSON)
        .body(
            serde_json::json!({
                "model": CODER_DEFAULT_MODEL,
                "stream": true,
                "messages": [{"role": "user", "content": "FORCE_STREAM_TOOL_ERROR"}],
                "tools": [{"type": "function", "function": {"name": "alpha", "parameters": {"type": "object"}}}]
            })
            .to_string(),
        )
        .dispatch()
        .await;
    let text = response.into_string().await.unwrap();
    assert!(text.contains("\"error\""), "expected an error event, got: {text}");
    assert_eq!(text.trim_end().lines().last(), Some("data:[DONE]"), "stream must end with [DONE], got: {text}");
}

async fn wait_for(
    counter: &AtomicUsize,
    expected: usize,
) {
    for _ in 0..200 {
        if counter.load(Ordering::SeqCst) == expected {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    panic!("counter stayed at {} instead of {expected}", counter.load(Ordering::SeqCst));
}

fn stream_body(content: &str) -> String {
    serde_json::json!({
        "model": CODER_DEFAULT_MODEL,
        "stream": true,
        "messages": [{"role": "user", "content": content}]
    })
    .to_string()
}

#[tokio::test]
async fn full_queue_answers_429_and_slot_is_released_on_completion() {
    let (mut state, _, _) = test_chat_state().await;
    state.options.max_queued_requests = Some(0);
    let session = Arc::clone(&state.coder.session);
    let queued = Arc::clone(&state.queued_requests);
    let client = client_with_state(state).await;

    let held = session.lock_owned().await;
    let waiting =
        client.post("/v1/chat/completions").header(ContentType::JSON).body(stream_body("first")).dispatch().await;
    wait_for(&queued, 1).await;

    let (status, body) = post_chat_raw(
        &client,
        serde_json::json!({"model": CODER_DEFAULT_MODEL, "messages": [{"role": "user", "content": "second"}]}),
    )
    .await;
    assert_eq!(status, Status::TooManyRequests);
    assert_eq!(body["error"]["code"], "rate_limit_exceeded");
    // The rejected request must not leave a slot behind.
    assert_eq!(queued.load(Ordering::SeqCst), 1);

    drop(held);
    let text = waiting.into_string().await.unwrap();
    assert!(text.contains("coder answer"), "{text}");
    wait_for(&queued, 0).await;

    let (status, _) = post_chat_raw(
        &client,
        serde_json::json!({"model": CODER_DEFAULT_MODEL, "messages": [{"role": "user", "content": "third"}]}),
    )
    .await;
    assert_eq!(status, Status::Ok);
    wait_for(&queued, 0).await;
}

#[tokio::test]
async fn queue_slot_is_released_when_client_disconnects_while_waiting() {
    let (mut state, _, _) = test_chat_state().await;
    state.options.max_queued_requests = Some(1);
    let session = Arc::clone(&state.coder.session);
    let queued = Arc::clone(&state.queued_requests);
    let client = client_with_state(state).await;

    let _held = session.lock_owned().await;
    let waiting =
        client.post("/v1/chat/completions").header(ContentType::JSON).body(stream_body("first")).dispatch().await;
    wait_for(&queued, 1).await;
    drop(waiting);
    wait_for(&queued, 0).await;
}

#[tokio::test]
async fn unlimited_queue_by_default() {
    let (state, _, _) = test_chat_state().await;
    let session = Arc::clone(&state.coder.session);
    let client = client_with_state(state).await;
    let held = session.lock_owned().await;
    let mut waiting = Vec::new();
    for index in 0..3 {
        waiting.push(
            client
                .post("/v1/chat/completions")
                .header(ContentType::JSON)
                .body(stream_body(&format!("queued {index}")))
                .dispatch()
                .await,
        );
        assert_eq!(waiting.last().unwrap().status(), Status::Ok);
    }
    drop(held);
    for response in waiting {
        assert!(response.into_string().await.unwrap().contains("[DONE]"));
    }
}

#[tokio::test]
async fn invalid_request_gets_400_not_429_when_queue_is_full() {
    let (mut state, _, _) = test_chat_state().await;
    state.options.max_queued_requests = Some(0);
    let session = Arc::clone(&state.coder.session);
    let queued = Arc::clone(&state.queued_requests);
    let client = client_with_state(state).await;

    let _held = session.lock_owned().await;
    let _waiting =
        client.post("/v1/chat/completions").header(ContentType::JSON).body(stream_body("first")).dispatch().await;
    wait_for(&queued, 1).await;

    for invalid in [
        serde_json::json!({"temperature": 99}),
        serde_json::json!({"max_tokens": 0}),
        serde_json::json!({"response_format": {"type": "bogus"}}),
        serde_json::json!({"tool_choice": "sometimes"}),
        serde_json::json!({"model": "no-such-model"}),
    ] {
        let mut body =
            serde_json::json!({"model": CODER_DEFAULT_MODEL, "messages": [{"role": "user", "content": "bad"}]});
        body.as_object_mut().unwrap().extend(invalid.as_object().unwrap().clone());
        let (status, _) = post_chat_raw(&client, body).await;
        assert_eq!(status, Status::BadRequest, "{invalid}");
    }
    assert_eq!(queued.load(Ordering::SeqCst), 1);
}

fn pieces_message(
    marker: &str,
    pieces: &[&str],
) -> String {
    format!("{marker}|{}", pieces.join("|"))
}

fn stop_request(
    marker: &str,
    pieces: &[&str],
    stop: serde_json::Value,
    stream: bool,
) -> serde_json::Value {
    serde_json::json!({
        "model": CODER_DEFAULT_MODEL,
        "stream": stream,
        "stop": stop,
        "messages": [{"role": "user", "content": pieces_message(marker, pieces)}]
    })
}

/// Collected view of an SSE chat completion stream.
struct SseResult {
    content: String,
    content_chunks: Vec<String>,
    finish_reason: Option<String>,
    tool_calls: Vec<serde_json::Value>,
    raw: String,
}

fn parse_sse(raw: String) -> SseResult {
    let mut content = String::new();
    let mut content_chunks = Vec::new();
    let mut finish_reason = None;
    let mut tool_calls = Vec::new();
    for line in raw.lines() {
        let Some(data) = line.strip_prefix("data:") else {
            continue;
        };
        if data.trim() == "[DONE]" {
            continue;
        }
        let chunk: serde_json::Value = serde_json::from_str(data.trim()).expect("sse data is json");
        if let Some(piece) = chunk["choices"][0]["delta"]["content"].as_str() {
            content.push_str(piece);
            content_chunks.push(piece.to_string());
        }
        if let Some(calls) = chunk["choices"][0]["delta"]["tool_calls"].as_array() {
            tool_calls.extend(calls.iter().cloned());
        }
        if let Some(reason) = chunk["choices"][0]["finish_reason"].as_str() {
            finish_reason = Some(reason.to_string());
        }
    }
    SseResult {
        content,
        content_chunks,
        finish_reason,
        tool_calls,
        raw,
    }
}

async fn stream_chat(
    client: &Client,
    body: serde_json::Value,
) -> SseResult {
    let response =
        client.post("/v1/chat/completions").header(ContentType::JSON).body(body.to_string()).dispatch().await;
    assert_eq!(response.status(), Status::Ok);
    let raw = tokio::time::timeout(std::time::Duration::from_secs(5), response.into_string())
        .await
        .expect("stream must end: the server did not cancel generation after a stop match")
        .unwrap();
    parse_sse(raw)
}

async fn blocking_chat(
    client: &Client,
    body: serde_json::Value,
) -> serde_json::Value {
    tokio::time::timeout(std::time::Duration::from_secs(5), post_chat(client, body))
        .await
        .expect("response must end: the server did not cancel generation after a stop match")
}

#[tokio::test]
async fn blocking_stop_truncates_before_stop_string_and_cancels_generation() {
    let (client, _, _) = client().await;
    let body = blocking_chat(
        &client,
        stop_request("FORCE_HANG_PIECES", &["Hello wo", "rld EN", "D tail"], serde_json::json!("END"), false),
    )
    .await;
    assert_eq!(body["choices"][0]["message"]["content"], "Hello world ");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
}

#[tokio::test]
async fn blocking_stop_array_uses_earliest_match_and_ignores_empty_strings() {
    let (client, _, _) = client().await;
    let body = blocking_chat(
        &client,
        stop_request(
            "FORCE_HANG_PIECES",
            &["one two ", "three four"],
            serde_json::json!(["", "four", "two", "zzz"]),
            false,
        ),
    )
    .await;
    assert_eq!(body["choices"][0]["message"]["content"], "one ");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
}

#[tokio::test]
async fn blocking_stop_not_found_leaves_reply_unchanged() {
    let (client, _, _) = client().await;
    let body =
        blocking_chat(&client, stop_request("FORCE_PIECES", &["abc EN", "x"], serde_json::json!(["END", ""]), false))
            .await;
    assert_eq!(body["choices"][0]["message"]["content"], "abc ENx");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
}

#[tokio::test]
async fn blocking_stop_at_start_yields_empty_content() {
    let (client, _, _) = client().await;
    let body =
        blocking_chat(&client, stop_request("FORCE_HANG_PIECES", &["END of it"], serde_json::json!(["END"]), false))
            .await;
    assert_eq!(body["choices"][0]["message"]["content"], "");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
}

#[tokio::test]
async fn streaming_stop_truncates_across_chunk_boundaries_and_cancels_generation() {
    let (client, _, _) = client().await;
    let result = stream_chat(
        &client,
        stop_request("FORCE_HANG_PIECES", &["Hello wo", "rld EN", "D tail"], serde_json::json!("END"), true),
    )
    .await;
    assert_eq!(result.content, "Hello world ");
    assert_eq!(result.finish_reason.as_deref(), Some("stop"), "{}", result.raw);
    assert!(!result.content.contains("tail"), "{}", result.raw);
    assert_eq!(result.raw.trim_end().lines().last(), Some("data:[DONE]"), "{}", result.raw);
}

#[tokio::test]
async fn streaming_stop_holds_back_only_the_possible_prefix() {
    let (client, _, _) = client().await;
    let result = stream_chat(
        &client,
        stop_request("FORCE_PIECES", &["alpha ", "beta E", "N", "x gamma"], serde_json::json!(["END"]), true),
    )
    .await;
    // "EN" looked like a stop prefix, turned out not to be: everything arrives, nothing is lost.
    assert_eq!(result.content, "alpha beta ENx gamma");
    assert_eq!(result.finish_reason.as_deref(), Some("stop"));
    // Text that cannot start a stop string streams immediately, ahead of the held-back "E".
    assert_eq!(result.content_chunks.first().map(String::as_str), Some("alpha "));
    assert!(result.content_chunks.iter().all(|chunk| !chunk.is_empty()));
}

#[tokio::test]
async fn streaming_flushes_held_back_prefix_when_generation_ends() {
    let (client, _, _) = client().await;
    let result =
        stream_chat(&client, stop_request("FORCE_PIECES", &["ends with EN"], serde_json::json!("END"), true)).await;
    assert_eq!(result.content, "ends with EN");
}

#[tokio::test]
async fn streaming_stop_array_matches_any_and_ignores_empty() {
    let (client, _, _) = client().await;
    let result = stream_chat(
        &client,
        stop_request("FORCE_HANG_PIECES", &["fn main() {", "}\n```", "\nmore"], serde_json::json!(["", "```"]), true),
    )
    .await;
    assert_eq!(result.content, "fn main() {}\n");
    assert_eq!(result.finish_reason.as_deref(), Some("stop"));
}

#[tokio::test]
async fn stop_is_honoured_in_strict_mode_and_n_greater_than_one_still_rejected() {
    let (mut state, _, _) = test_chat_state().await;
    state.options.strict_openai_params = true;
    let client = client_with_state(state).await;
    let body =
        blocking_chat(&client, stop_request("FORCE_HANG_PIECES", &["abc END def"], serde_json::json!(["END"]), false))
            .await;
    assert_eq!(body["choices"][0]["message"]["content"], "abc ");
    let (status, _) = post_chat_raw(
        &client,
        serde_json::json!({"model": CODER_DEFAULT_MODEL, "n": 2, "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;
    assert_eq!(status, Status::BadRequest);
}

fn search_tool() -> serde_json::Value {
    serde_json::json!([{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}])
}

#[tokio::test]
async fn blocking_follow_up_turn_with_tools_keeps_bare_json_tool_call_despite_stop() {
    let (client, _, _) = client().await;
    // Turn 1 establishes the session (with the tools message) and its prefix cache.
    let first = post_chat(
        &client,
        serde_json::json!({
            "model": CODER_DEFAULT_MODEL,
            "tools": search_tool(),
            "messages": [{"role": "user", "content": pieces_message("FORCE_PIECES", &["hello"])}]
        }),
    )
    .await;
    assert_eq!(first["choices"][0]["message"]["content"], "hello");

    // Turn 2 is a prefix-cache hit: the tools message is no longer among the new input.
    let script = pieces_message("FORCE_BARE_TOOL", &[r#"{"name":"search","#, r#""arguments":{"q":"hermes"}"#, "}"]);
    let body = blocking_chat(
        &client,
        serde_json::json!({
            "model": CODER_DEFAULT_MODEL,
            "tools": search_tool(),
            "stop": "}",
            "messages": [
                {"role": "user", "content": pieces_message("FORCE_PIECES", &["hello"])},
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": script}
            ]
        }),
    )
    .await;
    let choice = &body["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls", "{body}");
    assert_eq!(choice["message"]["tool_calls"][0]["function"]["name"], "search", "{body}");
    assert!(choice["message"]["content"].is_null(), "tool call JSON leaked as content: {body}");
}

/// Shortens the process-wide keep-alive period and restores the previous value on drop (also
/// when the test panics). Only the streaming queue tests wait on the session long enough to see
/// a keep-alive, and they only check for substrings, so tests running in parallel are not
/// affected by the shortened period while it is held; the mutex stops two guards from
/// interleaving their save/restore.
struct ShortKeepalive {
    previous: std::time::Duration,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl ShortKeepalive {
    fn new(period: std::time::Duration) -> Self {
        static LOCK: StdMutex<()> = StdMutex::new(());
        let lock = LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let previous = keepalive_period();
        set_sse_keepalive_period_for_tests(period);
        Self {
            previous,
            _lock: lock,
        }
    }
}

impl Drop for ShortKeepalive {
    fn drop(&mut self) {
        set_sse_keepalive_period_for_tests(self.previous);
    }
}

#[tokio::test]
async fn queued_stream_sends_sse_keepalive_comments_while_waiting_for_the_session() {
    // Shortened for the test; the wire format is the same as the 3 s production interval.
    let _keepalive = ShortKeepalive::new(std::time::Duration::from_millis(40));
    let (state, _, _) = test_chat_state().await;
    let session = Arc::clone(&state.coder.session);
    let client = client_with_state(state).await;

    let held = session.lock_owned().await;
    let waiting =
        client.post("/v1/chat/completions").header(ContentType::JSON).body(stream_body("queued")).dispatch().await;
    tokio::time::sleep(std::time::Duration::from_millis(400)).await;
    drop(held);

    let text = waiting.into_string().await.unwrap();
    let keepalives = text.lines().filter(|line| *line == ": keep-alive").count();
    assert!(keepalives >= 2, "expected keep-alive comments while queued, got {keepalives}: {text}");
    // Comments are not data events: the stream itself is unchanged.
    assert!(text.contains("coder answer"), "{text}");
    assert_eq!(text.trim_end().lines().last(), Some("data:[DONE]"), "{text}");
    let first_data = text.lines().find(|line| line.starts_with("data:")).unwrap();
    assert!(first_data.contains("\"role\":\"assistant\""), "{first_data}");
}

// Tool call recovery (`--tool-call-recovery`).

fn write_file_tools() -> serde_json::Value {
    serde_json::json!([{"type": "function", "function": {"name": "write_file", "parameters": {
        "type": "object",
        "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
        "required": ["path", "content"],
        "additionalProperties": false
    }}}])
}

const DRIFT: &str = "function_calls>\n<invoke name=\"write_file\">\n<parameter name=\"path\">a.txt</parameter>\n<parameter name=\"content\">hello</parameter>\n</invoke>\n</function_calls>";

async fn recovery_client(enabled: bool) -> Client {
    let (mut state, _, _) = test_chat_state().await;
    state.options.tool_call_recovery = enabled;
    client_with_state(state).await
}

/// What one scripted reply came back as, from either server path.
struct Reply {
    content: String,
    finish_reason: String,
    tool_calls: Vec<(String, serde_json::Value)>,
}

async fn script_reply(
    client: &Client,
    stream: bool,
    steps: serde_json::Value,
) -> Reply {
    let body = serde_json::json!({
        "model": CODER_DEFAULT_MODEL,
        "stream": stream,
        "tools": write_file_tools(),
        "messages": [{"role": "user", "content": format!("FORCE_SCRIPT|{steps}")}]
    });
    if stream {
        let result = stream_chat(client, body).await;
        // Argument fragments of one streamed call are concatenated by index.
        let mut calls: Vec<(String, String)> = Vec::new();
        for delta in &result.tool_calls {
            let index = delta["index"].as_u64().unwrap() as usize;
            if calls.len() <= index {
                calls.resize(index + 1, (String::new(), String::new()));
            }
            calls[index].0.push_str(delta["function"]["name"].as_str().unwrap_or_default());
            calls[index].1.push_str(delta["function"]["arguments"].as_str().unwrap_or_default());
        }
        Reply {
            content: result.content,
            finish_reason: result.finish_reason.unwrap(),
            tool_calls: calls
                .into_iter()
                .map(|(name, arguments)| (name, serde_json::from_str(&arguments).unwrap()))
                .collect(),
        }
    } else {
        let body = blocking_chat(client, body).await;
        let choice = &body["choices"][0];
        Reply {
            content: choice["message"]["content"].as_str().unwrap_or_default().to_string(),
            finish_reason: choice["finish_reason"].as_str().unwrap().to_string(),
            tool_calls: choice["message"]["tool_calls"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|call| {
                    (
                        call["function"]["name"].as_str().unwrap().to_string(),
                        serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap(),
                    )
                })
                .collect(),
        }
    }
}

fn candidate_json(
    raw: &str,
    trailing: bool,
) -> String {
    let mut object = serde_json::json!({"arguments": {}, "raw": raw});
    if trailing {
        object["trailing"] = serde_json::json!(true);
    }
    object.to_string()
}

fn write_file_call() -> (String, serde_json::Value) {
    ("write_file".to_string(), serde_json::json!({"path": "a.txt", "content": "hello"}))
}

#[tokio::test]
async fn drifted_tool_call_group_is_recovered_on_both_paths_only_with_the_flag() {
    let steps = serde_json::json!([
        {"text": "Saving."},
        {"text": "Saving.", "candidate": candidate_json(&format!("\n{DRIFT}\n"), false), "finish": "tool_calls"}
    ]);
    for stream in [false, true] {
        let on = script_reply(&recovery_client(true).await, stream, steps.clone()).await;
        assert_eq!(on.finish_reason, "tool_calls", "stream={stream}");
        assert_eq!(on.tool_calls, vec![write_file_call()], "stream={stream}");
        assert_eq!(on.content, "Saving.", "stream={stream}");

        let off = script_reply(&recovery_client(false).await, stream, steps.clone()).await;
        assert_eq!(off.finish_reason, "malformed_tool_call", "stream={stream}");
        assert!(off.tool_calls.is_empty(), "stream={stream}");
    }
}

#[tokio::test]
async fn drifted_call_in_the_text_is_recovered_and_never_streamed_as_content() {
    // The text grows in pieces that cut the marker in the middle.
    let full = format!("Saving it.\n\n{DRIFT}");
    let cuts = [12, 15, 20, 30, 60, full.len()];
    let steps: Vec<serde_json::Value> = cuts
        .iter()
        .map(|&cut| {
            let mut step = serde_json::json!({"text": &full[..cut]});
            if cut == full.len() {
                step["finish"] = serde_json::json!("stop");
            }
            step
        })
        .collect();
    for stream in [false, true] {
        let on = script_reply(&recovery_client(true).await, stream, serde_json::json!(steps)).await;
        assert_eq!(on.finish_reason, "tool_calls", "stream={stream}");
        assert_eq!(on.tool_calls, vec![write_file_call()], "stream={stream}");
        assert_eq!(on.content.trim_end(), "Saving it.", "stream={stream}: {:?}", on.content);

        // flag off: today's behaviour, the drifted call is plain text and the turn stops
        let off = script_reply(&recovery_client(false).await, stream, serde_json::json!(steps)).await;
        assert_eq!(off.finish_reason, "stop", "stream={stream}");
        assert!(off.tool_calls.is_empty(), "stream={stream}");
        assert_eq!(off.content, full, "stream={stream}");
    }
}

#[tokio::test]
async fn unrecoverable_drift_is_left_exactly_as_it_is_with_the_flag_on() {
    let fenced = format!("Example:\n```\n{DRIFT}\n```\n");
    let undeclared = DRIFT.replace("write_file", "delete_everything");
    let schema_invalid = DRIFT.replace("<parameter name=\"content\">hello</parameter>", "");
    let not_last = format!("{DRIFT}\n\nAll done.");
    for text in [fenced, undeclared, schema_invalid, not_last] {
        let steps = serde_json::json!([{"text": &text, "finish": "stop"}]);
        for stream in [false, true] {
            let on = script_reply(&recovery_client(true).await, stream, steps.clone()).await;
            assert_eq!(on.finish_reason, "stop", "stream={stream}: {text:?}");
            assert!(on.tool_calls.is_empty(), "stream={stream}: {text:?}");
            assert_eq!(on.content, text, "stream={stream}");
        }
    }
    // a drifted tool-call group that fails a check stays the malformed call it is today
    let bad_group = |raw: &str, trailing: bool| serde_json::json!([{"candidate": candidate_json(raw, trailing), "finish": "tool_calls"}]);
    for steps in [
        bad_group(&DRIFT.replace("write_file", "delete_everything"), false),
        bad_group(&DRIFT.replace("<parameter name=\"content\">hello</parameter>", ""), false),
        bad_group(DRIFT, true),
    ] {
        for stream in [false, true] {
            let on = script_reply(&recovery_client(true).await, stream, steps.clone()).await;
            assert_eq!(on.finish_reason, "malformed_tool_call", "stream={stream}: {steps}");
            assert!(on.tool_calls.is_empty(), "stream={stream}: {steps}");
        }
    }
}

#[tokio::test]
async fn function_header_followed_by_prose_is_never_announced_as_a_call_with_the_flag() {
    let quoted = "Wrap it as <tool_call>\n<function=NAME>\nthen the parameters</tool_call>.";
    // the parser first exposes the open group as markup, then (flag on) the whole text as content
    let steps = serde_json::json!([
        {"text": "Wrap it as ", "candidate": "\n<function=NAME>\n"},
        {"text": "Wrap it as ", "candidate": "\n<function=NAME>\nthen the parameters"},
        {"text": quoted, "finish": "stop"}
    ]);
    let on = script_reply(&recovery_client(true).await, true, steps.clone()).await;
    assert!(on.tool_calls.is_empty(), "a quoted header must not be announced");
    assert_eq!(on.content, quoted);
    assert_eq!(on.finish_reason, "stop");

    // flag off: the name is announced as soon as the header is complete, as it always was
    let off_client = recovery_client(false).await;
    let body = serde_json::json!({
        "model": CODER_DEFAULT_MODEL,
        "stream": true,
        "tools": write_file_tools(),
        "messages": [{"role": "user", "content": format!("FORCE_SCRIPT|{steps}")}]
    });
    let off = stream_chat(&off_client, body).await;
    assert_eq!(off.tool_calls[0]["function"]["name"], "NAME", "{}", off.raw);
}

#[tokio::test]
async fn real_header_is_announced_once_a_parameter_follows_with_the_flag() {
    let steps = serde_json::json!([
        {"candidate": "\n<function=write_file>\n"},
        {"candidate": "\n<function=write_file>\n<parameter=path>\na.txt\n</parameter>\n"},
    ]);
    let client = recovery_client(true).await;
    let body = serde_json::json!({
        "model": CODER_DEFAULT_MODEL,
        "stream": true,
        "tools": write_file_tools(),
        "messages": [{"role": "user", "content": format!("FORCE_SCRIPT|{steps}")}]
    });
    let result = stream_chat(&client, body).await;
    assert_eq!(result.tool_calls[0]["function"]["name"], "write_file", "{}", result.raw);
}
