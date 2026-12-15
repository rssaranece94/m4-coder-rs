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
            },
            sidecar: Some(ChatModelSession {
                model_name: "lfm3-test".to_string(),
                session: Arc::new(tokio::sync::Mutex::new(sidecar)),
                thinking_support: crate::common::thinking::ThinkingSupport::Unsupported,
                prefix_cache: true,
            }),
            arbiter: None,
            governor: None,
            tool_filter_cache: Arc::new(std::sync::Mutex::new(ToolOutputFilterCache::default())),
            episode_summary_cache: Arc::new(std::sync::Mutex::new(EpisodeSummaryCache::default())),
            compactor: CompactorConfig::default(),
        },
        coder_counters,
        sidecar_counters,
    )
}

async fn client() -> (Client, ScriptedCounters, ScriptedCounters) {
    let (state, coder_counters, sidecar_counters) = test_chat_state().await;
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
    (Client::tracked(rocket).await.unwrap(), coder_counters, sidecar_counters)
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
