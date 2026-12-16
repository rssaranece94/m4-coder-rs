//! Qwen4-style turn close: the backend only stops on `<|endoftext|>` (config.json `eos_token_id`),
//! while the chat format closes a turn with `<|im_end|>`. The session must stop on both, or the
//! trailing `\n<|endoftext|>` poisons the cache and every follow-up turn reprefills everything.
use std::{
    pin::Pin,
    sync::{
        Arc, Mutex as StdMutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use hanashi::chat::{EncodingConfig, hanashi::config::HanashiConfig};
use shoji::{
    traits::backend::{
        Error, Instance as BackendInstance, InstanceStream, NoMetricsStream, SessionControl, SessionRewindReport,
        State,
        chat_token::{Instance as TokenInstance, StreamConfig, StreamInput, StreamOutput, TokenStreamMetrics},
    },
    types::{
        basic::SamplingParameters,
        model::{ModelAccessibility, ModelSource},
    },
};
use tokenizers::{AddedToken, Tokenizer, models::bpe::BPE, pre_tokenizers::byte_level::ByteLevel};

use super::*;

/// Fake session control: restores `replay_start` tokens of the cache when set, nothing otherwise.
struct ControlState {
    cached_tokens: Arc<StdMutex<Vec<u32>>>,
    replay_start: Arc<StdMutex<Option<usize>>>,
    rewind_calls: Arc<AtomicUsize>,
}
impl SessionControl for ControlState {
    fn current_token_count(&self) -> usize {
        self.cached_tokens.lock().unwrap().len()
    }
    fn compact_to_anchor_c0(&mut self) -> Result<shoji::traits::backend::SessionCompactionReport, String> {
        Err("unused".to_string())
    }
    fn rewind_or_match(
        &mut self,
        _target_tokens: &[u64],
    ) -> Result<SessionRewindReport, String> {
        self.rewind_calls.fetch_add(1, Ordering::SeqCst);
        let Some(replay_start) = *self.replay_start.lock().unwrap() else {
            return Ok(SessionRewindReport::default());
        };
        self.cached_tokens.lock().unwrap().truncate(replay_start);
        Ok(SessionRewindReport {
            restored_checkpoint_len: replay_start,
            replay_start,
            ..Default::default()
        })
    }
}
impl State for ControlState {
    fn session_control(&mut self) -> Option<&mut dyn SessionControl> {
        Some(self)
    }
}

struct Qwen {
    tokenizer: Arc<Tokenizer>,
    cached_tokens: Arc<StdMutex<Vec<u32>>>,
    // (tokens already cached before this prefill, prefill input length)
    prefills: Arc<StdMutex<Vec<(usize, usize)>>>,
    state_calls: Arc<AtomicUsize>,
    output: StdMutex<String>,
    replay_start: Arc<StdMutex<Option<usize>>>,
    rewind_calls: Arc<AtomicUsize>,
}

impl BackendInstance for Qwen {
    type StreamConfig = StreamConfig;
    type StreamInput = StreamInput;
    type StreamOutput = StreamOutput;
    type StreamMetrics = Option<TokenStreamMetrics>;

    fn state(&self) -> Pin<Box<dyn Future<Output = Result<Box<dyn State>, Error>> + Send + '_>> {
        Box::pin(async {
            self.cached_tokens.lock().unwrap().clear();
            self.state_calls.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(ControlState {
                cached_tokens: self.cached_tokens.clone(),
                replay_start: self.replay_start.clone(),
                rewind_calls: self.rewind_calls.clone(),
            }) as Box<dyn State>)
        })
    }

    fn stream<'a>(
        &'a self,
        input: &'a StreamInput,
        _state: &'a mut dyn State,
        _config: StreamConfig,
        _cancel_token: CancellationToken,
    ) -> Pin<Box<dyn InstanceStream<Item = Result<StreamOutput, Error>, Metrics = Self::StreamMetrics> + Send + 'a>>
    {
        {
            let mut cached = self.cached_tokens.lock().unwrap();
            self.prefills.lock().unwrap().push((cached.len(), input.tokens.len()));
            cached.extend(input.tokens.iter().map(|id| *id as u32));
        }
        // The model writes `?<|im_end|>\n<|endoftext|>`; each token enters the KV cache only when sampled.
        let tokens = self.tokenizer.encode(self.output.lock().unwrap().as_str(), false).unwrap().get_ids().to_vec();
        let cached = self.cached_tokens.clone();
        Box::pin(NoMetricsStream::new(futures::stream::iter(tokens.into_iter().map(move |id| {
            cached.lock().unwrap().push(id);
            Ok(StreamOutput::Token(u64::from(id)))
        }))))
    }

    fn peak_memory_usage(&self) -> Option<usize> {
        None
    }
}

impl TokenInstance for Qwen {
    fn with_config(
        &self,
        _config: ChatConfig,
    ) -> Box<dyn TokenInstance> {
        unreachable!()
    }

    fn tokenizer(&self) -> Arc<Tokenizer> {
        self.tokenizer.clone()
    }

    fn max_context_length(&self) -> Option<usize> {
        None
    }

    fn stop_token_ids(&self) -> Option<Box<[u64]>> {
        Some([u64::from(self.tokenizer.token_to_id("<|endoftext|>").unwrap())].into())
    }

    fn sampling_defaults(&self) -> SamplingParameters {
        SamplingParameters::default()
    }
}

async fn session() -> (ChatSession, Arc<Qwen>) {
    let mut config = HanashiConfig::Qwen4.resolve().unwrap();
    let mut alphabet: Vec<_> = ByteLevel::alphabet().into_iter().collect();
    alphabet.sort_unstable();
    let vocabulary: [(String, u32); 256] = alphabet
        .into_iter()
        .enumerate()
        .map(|(index, value)| (value.to_string(), index as u32))
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    let mut tokenizer = Tokenizer::new(BPE::builder().vocab_and_merges(vocabulary, Vec::new()).build().unwrap());
    tokenizer.with_pre_tokenizer(Some(ByteLevel::new(false, false, false)));
    tokenizer.with_decoder(Some(ByteLevel::new(false, false, false)));
    tokenizer.add_tokens(&["system", "user", "assistant"].map(|value| AddedToken::from(value, false)));
    // The scripted backend has no vision support.
    config.tokens.image_pad_token = None;
    let mut markers = config.parsing.framing_config().tokens;
    markers.extend(["<|im_start|>", "<|im_end|>", "<|endoftext|>"].map(String::from));
    tokenizer.add_special_tokens(&markers.into_iter().map(|value| AddedToken::from(value, true)).collect::<Vec<_>>());
    // Mirror the real config's relation: the chat format's stop id is <|im_end|>.
    let im_end = tokenizer.token_to_id("<|im_end|>").unwrap();
    config.tokens.eos_token_id = Some(im_end);
    config.tokens.stop_token_ids = vec![im_end];
    let backend = Arc::new(Qwen {
        tokenizer: Arc::new(tokenizer),
        cached_tokens: Arc::default(),
        prefills: Arc::default(),
        state_calls: Arc::new(AtomicUsize::new(0)),
        output: StdMutex::new("Why?<|im_end|>\n<|endoftext|>".to_string()),
        replay_start: Arc::default(),
        rewind_calls: Arc::new(AtomicUsize::new(0)),
    });
    let mut encoding = serde_json::to_value(EncodingConfig::Hanashi {
        config: HanashiConfig::Custom {
            config,
        },
    })
    .unwrap();
    // JinjaConfig omits empty lists on serialization but requires this key when read.
    encoding["rendering"]["jinja"]["required_functions"] = serde_json::json!([]);
    let model = Model::external(
        "test".into(),
        "test".into(),
        "Test".into(),
        "test".into(),
        "Test".into(),
        "1".into(),
        vec![],
        ModelAccessibility::OnDevice {
            source: ModelSource::Filesystem {
                path: String::new(),
            },
        },
        Some(encoding.into()),
    );
    let instance = token::Session::with_instance(backend.clone(), String::new(), None, &model, false).await.unwrap();
    let session = ChatSession {
        instance: Arc::new(Mutex::new(Instance::Token(instance))),
        state: Arc::new(Mutex::new(ChatSessionState::Idle)),
        messages: Arc::new(Mutex::new(Vec::new())),
        tool_registry: Some(Arc::new(Mutex::new(ToolRegistry::new()))),
        checkpoint_rewound: Arc::new(AtomicBool::new(false)),
    };
    (session, backend)
}

#[tokio::test]
async fn turn_close_token_stops_generation_and_the_follow_up_reuses_the_whole_cache() {
    let (session, backend) = session().await;
    let first = tokio::time::timeout(
        Duration::from_secs(5),
        session.reply(vec![ChatMessage::user().with_text("Hi".into())], ChatReplyConfig::default()),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(first[0].finish_reason, Some(ChatReplyFinishReason::Stop));

    let im_end = backend.tokenizer.token_to_id("<|im_end|>").unwrap();
    let cached_after_first = backend.cached_tokens.lock().unwrap().clone();
    assert_eq!(
        cached_after_first.last(),
        Some(&im_end),
        "generation must stop at <|im_end|>, got {:?}",
        backend.tokenizer.decode(&cached_after_first, false).unwrap()
    );

    session.reply(vec![ChatMessage::user().with_text("More".into())], ChatReplyConfig::default()).await.unwrap();
    assert_eq!(backend.state_calls.load(Ordering::SeqCst), 1, "the follow-up must not reset the backend state");
    let prefills = backend.prefills.lock().unwrap();
    assert_eq!(prefills.len(), 2);
    assert_eq!(
        prefills[1].0,
        cached_after_first.len(),
        "the follow-up must reuse every cached token (cached={}, prompt tokens={})",
        prefills[1].0,
        prefills[1].1
    );
}

// Safety net: a model that ends a turn without the turn-close token leaves the cache diverged from the
// re-rendered prompt. The follow-up must reuse the backend's restorable prefix, not reprefill everything.
async fn diverged_follow_up(replay_start: Option<usize>) -> (Arc<Qwen>, usize) {
    let (session, backend) = session().await;
    *backend.output.lock().unwrap() = "Why?<|endoftext|>".to_string();
    session.reply(vec![ChatMessage::user().with_text("Hi".into())], ChatReplyConfig::default()).await.unwrap();
    *backend.replay_start.lock().unwrap() = replay_start;
    let cached_before = backend.cached_tokens.lock().unwrap().len();
    session.reply(vec![ChatMessage::user().with_text("More".into())], ChatReplyConfig::default()).await.unwrap();
    (backend, cached_before)
}

#[tokio::test]
async fn diverged_cache_reuses_the_restorable_checkpoint_prefix() {
    let (backend, _) = diverged_follow_up(Some(5)).await;
    assert_eq!(backend.rewind_calls.load(Ordering::SeqCst), 1);
    assert_eq!(backend.state_calls.load(Ordering::SeqCst), 1, "a restorable prefix must not reset the backend state");
    let prefills = backend.prefills.lock().unwrap();
    let (cached, prefilled) = prefills[1];
    assert_eq!(cached, 5, "only the restored prefix counts as cached");
    // The cache now holds the whole rendered prompt: prefix + the prefilled remainder.
    let rendered =
        backend.tokenizer.decode(&backend.cached_tokens.lock().unwrap()[..cached + prefilled], false).unwrap();
    assert!(rendered.contains("<|im_start|>user\nMore<|im_end|>"), "unexpected prompt: {rendered}");
    assert!(prefilled > 1);
}

#[tokio::test]
async fn diverged_cache_without_a_restorable_checkpoint_resets_everything() {
    let (backend, _) = diverged_follow_up(None).await;
    assert_eq!(backend.rewind_calls.load(Ordering::SeqCst), 1);
    assert_eq!(backend.state_calls.load(Ordering::SeqCst), 2, "no checkpoint: the backend state is reset");
    let prefills = backend.prefills.lock().unwrap();
    assert_eq!(prefills[1].0, 0);
    let prompt = backend.tokenizer.decode(&backend.cached_tokens.lock().unwrap(), false).unwrap();
    assert!(prompt.starts_with("<|im_start|>system"), "unexpected prompt: {prompt}");
    assert!(prompt.contains("Hi") && prompt.contains("More"));
}
