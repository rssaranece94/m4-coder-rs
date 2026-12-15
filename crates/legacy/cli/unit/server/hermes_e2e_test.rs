use std::{
    convert::Infallible,
    pin::Pin,
    sync::{
        Arc, Mutex as StdMutex,
        atomic::{AtomicUsize, Ordering},
    },
};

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
        _cancel_token: tokio_util::sync::CancellationToken,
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
                context_length: None,
                ane_prefill: false,
            },
            sidecar: Some(ChatModelSession {
                model_name: "lfm3-test".to_string(),
                session: Arc::new(tokio::sync::Mutex::new(sidecar)),
                thinking_support: crate::common::thinking::ThinkingSupport::Unsupported,
                prefix_cache: true,
                context_length: None,
                ane_prefill: false,
            }),
            arbiter: None,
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
async fn strict_openai_params_rejects_n_and_stop_only_when_enabled() {
    let request = |extra: serde_json::Value| {
        let mut body = serde_json::json!({"model": CODER_DEFAULT_MODEL, "messages": [{"role": "user", "content": "hi"}]});
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        body
    };

    // Default (off): silently ignored, as before.
    let (client, _, _) = client().await;
    for extra in [serde_json::json!({"n": 2}), serde_json::json!({"stop": ["END"]})] {
        let (status, _) = post_chat_raw(&client, request(extra)).await;
        assert_eq!(status, Status::Ok);
    }

    let (mut state, _, _) = test_chat_state().await;
    state.options.strict_openai_params = true;
    let client = client_with_state(state).await;
    for (extra, param) in [
        (serde_json::json!({"n": 2}), "n"),
        (serde_json::json!({"stop": ["END"]}), "stop"),
        (serde_json::json!({"stop": "END"}), "stop"),
    ] {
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
        let mut body = serde_json::json!({"model": CODER_DEFAULT_MODEL, "messages": [{"role": "user", "content": "bad"}]});
        body.as_object_mut().unwrap().extend(invalid.as_object().unwrap().clone());
        let (status, _) = post_chat_raw(&client, body).await;
        assert_eq!(status, Status::BadRequest, "{invalid}");
    }
    assert_eq!(queued.load(Ordering::SeqCst), 1);
}
