use std::{
    any::Any,
    path::PathBuf,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
};

use futures::{Stream, StreamExt, stream};
use shoji::{
    traits::{
        State,
        backend::{
            Error as ShojiBackendError, Instance as BackendInstance, InstanceStream, NoMetricsStream,
            chat_token::{
                Instance as ChatTokenBackendInstance, StreamConfig as ChatTokenStreamConfig,
                StreamInput as ChatTokenStreamInput, StreamMetrics as ChatTokenStreamMetrics,
                StreamOutput as ChatTokenStreamOutput, TokenStreamOutput,
            },
        },
    },
    types::{
        basic::{BackendError, SamplingParameters, SamplingSeed},
        session::chat::{ChatConfig, ChatReplyConfig},
    },
};
use tokenizers::Tokenizer;
use tokio_util::sync::CancellationToken;
use uzu_engine::{
    backends::Backend,
    engine::{
        Engine,
        language_model::{
            LanguageModel,
            grammar::{Grammar as UzuGrammar, TokenizerKey},
            state::LanguageModelState,
            stream::{LanguageModelInput, LanguageModelStream},
        },
        radix_cache::{CheckpointPolicy, HybridPrefixCoordinator, TieredCheckpointConfig},
    },
};

use crate::engine::bridge::{
    backend::shared_engine,
    chat_token_state::UzuChatTokenBackendInstanceState,
    helpers::{
        error_to_stream_output, get_grammar_with_key, get_max_context_length, get_sampling_method,
        grammar_trigger_token_sequence, grammar_trigger_token_sequence_for_prompt, scale_images,
        stream_error_to_backend_error,
    },
};

#[derive(Clone)]
pub struct UzuChatTokenBackendInstance<B: Backend> {
    engine: Arc<Engine<B>>,
    model: Arc<LanguageModel<B>>,
    model_id: String,
    config: ChatConfig,
    stop_token_ids: Vec<i32>,
    grammar_tokenizer_key: TokenizerKey,
    image_pad_token_id: Option<u64>,
    max_context_length: Option<u32>,
    sampling_defaults: SamplingParameters,
}

impl<B: Backend> UzuChatTokenBackendInstance<B> {
    /// Loads a chat-token model instance using the process-wide shared [`Engine<B>`].
    pub async fn new(
        model_path: String,
        config: ChatConfig,
    ) -> Result<Self, ShojiBackendError> {
        let engine = shared_engine::<B>().await?;
        Self::new_with_engine(engine, model_path, config).await
    }

    /// Loads a chat-token model instance backed by an explicit [`Engine<B>`].
    pub async fn new_with_engine(
        engine: Arc<Engine<B>>,
        model_path: String,
        config: ChatConfig,
    ) -> Result<Self, ShojiBackendError> {
        let model_path = PathBuf::from(model_path);
        let model_id = model_path.display().to_string();
        let drafter_path = crate::engine::bridge::backend::drafter_for_model(&model_path);
        let enable_ane_lfm3 = crate::engine::bridge::backend::ane_lfm3_for_model(&model_path);
        let model = engine
            .load_language_model_with_options(&model_path, drafter_path.as_deref(), enable_ane_lfm3)
            .await
            .map_err(|err| err.to_string())?;
        crate::engine::bridge::backend::record_ane_lfm3_binding(&model_path, model.has_ane_lfm3());

        let generation_config = model.generation_config();
        let stop_token_ids: Vec<i32> = generation_config.stop_token_ids.iter().map(|id| *id as i32).collect();
        let grammar_tokenizer_key = TokenizerKey::compute(model.tokenizer(), Some(&stop_token_ids));
        let sampling_defaults = SamplingParameters {
            temperature: generation_config.temperature.map(|value| value as f64),
            top_k: generation_config.top_k.map(|value| value as i64),
            top_p: generation_config.top_p.map(|value| value as f64),
            min_p: generation_config.min_p.map(|value| value as f64),
            repetition_penalty: generation_config.repetition_penalty.map(|value| value as f64),
            suffix_repetition_length: generation_config.suffix_repetition_length.map(|value| value as i64),
            presence_penalty: generation_config.presence_penalty.map(|value| value as f64),
            frequency_penalty: generation_config.frequency_penalty.map(|value| value as f64),
        };
        let max_context_length = get_max_context_length(&model, config.context_length.clone());

        let model = Arc::new(model);
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            let any_model: &dyn Any = &model;
            if let Some(metal_model) = any_model
                .downcast_ref::<Arc<uzu_engine::engine::language_model::LanguageModel<uzu_engine::backends::Metal>>>()
            {
                crate::engine::bridge::backend::record_loaded_metal_model(&model_path, metal_model);
            }
        }

        Ok(Self {
            engine,
            model,
            model_id,
            config,
            stop_token_ids,
            grammar_tokenizer_key,
            image_pad_token_id: None,
            max_context_length,
            sampling_defaults,
        })
    }

    /// Returns the underlying shared [`Engine<B>`] for this backend instance.
    #[allow(dead_code)]
    pub fn engine(&self) -> &Arc<Engine<B>> {
        &self.engine
    }
}

impl<B: Backend> BackendInstance for UzuChatTokenBackendInstance<B> {
    type StreamConfig = ChatTokenStreamConfig;
    type StreamInput = ChatTokenStreamInput;
    type StreamOutput = ChatTokenStreamOutput;
    type StreamMetrics = ChatTokenStreamMetrics;

    fn state(&self) -> Pin<Box<dyn Future<Output = Result<Box<dyn State>, ShojiBackendError>> + Send + '_>> {
        Box::pin(async move {
            let sampling_seed = match &self.config.sampling_seed {
                SamplingSeed::Default {} => rand::random(),
                SamplingSeed::Custom {
                    seed,
                } => *seed as u64,
            };
            let value = self
                .model
                .create_empty_state(self.max_context_length, sampling_seed)
                .map_err(|err| ShojiBackendError::from(err.to_string()))?;
            let mut checkpoint_policy = CheckpointPolicy::default();
            // The live serving path pins C0 only when Nagare supplies the renderer-derived
            // stable-prefix boundary. Do not guess an approximate 512-token anchor if it cannot.
            checkpoint_policy.auto_anchor_c0 = false;
            let mut coordinator = HybridPrefixCoordinator::from_transformer_state(
                value.transformer_state(),
                checkpoint_policy,
                TieredCheckpointConfig::default(),
                Arc::clone(self.engine.governor()),
                self.engine.context().as_ref(),
            )
            .map_err(|error| ShojiBackendError::from(error.to_string()))?;
            coordinator.set_disk_model_id(self.model_id.clone());
            Ok(Box::new(
                UzuChatTokenBackendInstanceState::new(
                    value,
                    coordinator,
                    Arc::clone(self.engine.context()),
                    sampling_seed,
                )
                .with_ane_lfm3(self.model.has_ane_lfm3()),
            ) as Box<dyn State>)
        })
    }

    fn stream<'a>(
        &'a self,
        input: &'a Self::StreamInput,
        state: &'a mut dyn State,
        config: Self::StreamConfig,
        cancel_token: CancellationToken,
    ) -> Pin<
        Box<
            dyn InstanceStream<Item = Result<Self::StreamOutput, ShojiBackendError>, Metrics = Self::StreamMetrics>
                + Send
                + 'a,
        >,
    > {
        let state = (state as &mut dyn Any).downcast_mut::<UzuChatTokenBackendInstanceState<B>>().unwrap();

        let ChatTokenStreamConfig {
            reply: mut config,
            grammar_trigger,
        } = config;
        let token_limit = config.token_limit.map(|count| count as usize);
        let UzuChatTokenBackendInstanceState {
            value,
            coordinator,
            sampling_seed,
            ..
        } = state;
        let model_state = value.get_mut();
        let default_seed = *sampling_seed;

        if let Some(grammar_config) = config.grammar.take() {
            // Compute the short trigger sequence up front so the blocking task never clones a long prompt vector.
            let trigger_token_sequence =
                grammar_trigger_token_sequence(grammar_trigger.as_deref(), self.model.tokenizer());
            let trigger_token_sequence = grammar_trigger_token_sequence_for_prompt(
                trigger_token_sequence.as_deref(),
                &input.tokens,
                self.model.tokenizer(),
            );
            let tokenizer = self.model.tokenizer().clone();
            let stop_token_ids = self.stop_token_ids.clone();
            let tokenizer_key = self.grammar_tokenizer_key.clone();
            let inner = stream::once(async move {
                let outcome = compile_grammar_on_blocking_pool(&cancel_token, move || {
                    get_grammar_with_key(
                        grammar_config,
                        &tokenizer,
                        &stop_token_ids,
                        trigger_token_sequence,
                        &tokenizer_key,
                    )
                })
                .await;
                let result = match outcome {
                    None => return None,
                    Some(Err(message)) => Err(BackendError::Grammar {
                        message,
                    }),
                    Some(Ok(_grammar)) if cancel_token.is_cancelled() => return None,
                    Some(Ok(grammar)) => {
                        start_model_stream(self, input, model_state, coordinator, default_seed, config, Some(grammar))
                    },
                };
                Some((result, cancel_token))
            })
            .flat_map(move |outcome| {
                let inner: Pin<
                    Box<dyn Stream<Item = (Result<TokenStreamOutput, ShojiBackendError>, ChatTokenStreamMetrics)> + Send + 'a>,
                > = match outcome {
                    None => Box::pin(stream::empty()),
                    Some((Err(err), _)) => Box::pin(stream::once(async move { (Err(err.into()), None) })),
                    Some((Ok(stream), cancel_token)) => {
                        Box::pin(drive_model_stream(&self.stop_token_ids, stream, token_limit, cancel_token))
                    },
                };
                inner
            });

            return Box::pin(UzuChatTokenStream {
                inner: Box::pin(inner),
                metrics: None,
            });
        }

        let stream = match start_model_stream(self, input, model_state, coordinator, default_seed, config, None) {
            Ok(stream) => stream,
            Err(err) => return Box::pin(NoMetricsStream::new(error_to_stream_output(err))),
        };
        let metrics = Some(stream.metrics().clone());
        let inner = drive_model_stream(&self.stop_token_ids, stream, token_limit, cancel_token);

        Box::pin(UzuChatTokenStream {
            inner: Box::pin(inner),
            metrics,
        })
    }

    fn peak_memory_usage(&self) -> Option<usize> {
        self.engine.peak_memory_usage()
    }
}

impl<B: Backend> ChatTokenBackendInstance for UzuChatTokenBackendInstance<B> {
    fn with_config(
        &self,
        config: ChatConfig,
    ) -> Box<dyn ChatTokenBackendInstance> {
        Box::new(Self {
            max_context_length: get_max_context_length(&self.model, config.context_length.clone()),
            config,
            ..self.clone()
        })
    }

    fn with_image_pad_token_id(
        &self,
        image_pad_token_id: u64,
    ) -> Result<Box<dyn ChatTokenBackendInstance>, ShojiBackendError> {
        Ok(Box::new(Self {
            image_pad_token_id: Some(image_pad_token_id),
            ..self.clone()
        }))
    }

    fn tokenizer(&self) -> Arc<Tokenizer> {
        self.model.tokenizer().clone()
    }

    fn max_context_length(&self) -> Option<usize> {
        self.max_context_length.map(|max_context_length| max_context_length as usize)
    }

    fn stop_token_ids(&self) -> Option<Box<[u64]>> {
        Some(self.stop_token_ids.iter().map(|id| *id as u64).collect())
    }

    fn sampling_defaults(&self) -> SamplingParameters {
        self.sampling_defaults
    }
}

async fn compile_grammar_on_blocking_pool<T, E>(
    cancel_token: &CancellationToken,
    compile: impl FnOnce() -> Result<T, E> + Send + 'static,
) -> Option<Result<T, String>>
where
    T: Send + 'static,
    E: std::fmt::Display + Send + 'static,
{
    if cancel_token.is_cancelled() {
        return None;
    }
    let mut handle = tokio::task::spawn_blocking(move || compile().map_err(|err| err.to_string()));
    tokio::select! {
        biased;
        _ = cancel_token.cancelled() => None,
        joined = &mut handle => Some(
            joined
                .map_err(|err| format!("grammar compilation task failed: {err}"))
                .and_then(|res| res),
        ),
    }
}

fn start_model_stream<'a, B: Backend>(
    instance: &'a UzuChatTokenBackendInstance<B>,
    input: &'a ChatTokenStreamInput,
    model_state: &'a mut LanguageModelState<B>,
    coordinator: &'a mut HybridPrefixCoordinator<B>,
    default_seed: u64,
    config: ChatReplyConfig,
    grammar: Option<UzuGrammar>,
) -> Result<LanguageModelStream<'a, B>, BackendError> {
    model_state.set_sampling_seed(match config.sampling_seed {
        SamplingSeed::Default {} => default_seed,
        SamplingSeed::Custom {
            seed,
        } => seed as u64,
    });

    let sampling_method = get_sampling_method::<B>(&instance.model, &config.sampling_policy)
        .map_err(BackendError::other)?;

    let mut options = instance.model.default_stream_options();
    options.sampling_method = sampling_method;
    options.grammar = grammar;
    options.max_thinking_tokens = config.max_thinking_tokens;
    options.anchor_c0_tokens = input.anchor_c0_tokens;

    let mut model_input = Vec::<LanguageModelInput>::new();
    let images = scale_images(&instance.model, &input.images)?;
    if images.is_empty() {
        model_input.push(LanguageModelInput::Tokens(&input.tokens));
    } else {
        let Some(pad_token_id) = instance.image_pad_token_id else {
            return Err(BackendError::other("input has images but the chat config has no image pad token"));
        };
        let mut chunks = input.tokens.split(|&token| token == pad_token_id);
        for image in &images {
            if let Some(tokens) = chunks.next().filter(|tokens| !tokens.is_empty()) {
                model_input.push(LanguageModelInput::Tokens(tokens));
            }
            model_input.push(LanguageModelInput::Image {
                image,
                pad_token_id,
            });
        }
        if let Some(tokens) = chunks.next().filter(|tokens| !tokens.is_empty()) {
            model_input.push(LanguageModelInput::Tokens(tokens));
        }
    }

    instance
        .model
        .stream_with_prefix_coordinator(&model_input, model_state, coordinator, options)
        .map_err(stream_error_to_backend_error)
}

fn drive_model_stream<'a, B: Backend>(
    stop_token_ids: &'a [i32],
    stream: LanguageModelStream<'a, B>,
    token_limit: Option<usize>,
    cancel_token: CancellationToken,
) -> impl Stream<Item = (Result<TokenStreamOutput, ShojiBackendError>, ChatTokenStreamMetrics)> + Send + 'a {
    stream::unfold(
        (Some(stream), 0usize, cancel_token.child_token()),
        move |(stream, mut tokens_generated, cancel_token)| async move {
            let mut stream = stream?;
            let (mut output, finished) = if cancel_token.is_cancelled() {
                (None, true)
            } else if token_limit.is_some_and(|token_limit| tokens_generated >= token_limit) {
                (Some(Ok(TokenStreamOutput::LimitReached)), true)
            } else {
                match stream
                    .generate()
                    .await
                    .map_err(|error| ShojiBackendError::from(stream_error_to_backend_error(error)))
                {
                    Ok(Some(token)) => {
                        tokens_generated += 1;
                        (Some(Ok(TokenStreamOutput::Token(token))), stop_token_ids.contains(&(token as i32)))
                    },
                    Ok(None) => (None, true),
                    Err(error) => (Some(Err(error)), true),
                }
            };
            if finished {
                cancel_token.cancel();
                if let Err(error) = stream.close().await
                    && !matches!(&output, Some(Err(_)))
                {
                    output = Some(Err(stream_error_to_backend_error(error).into()));
                }
            }
            let metrics = stream.metrics().clone();
            output
                .map(|output| ((output, Some(metrics)), ((!finished).then_some(stream), tokens_generated, cancel_token)))
        },
    )
}

struct UzuChatTokenStream<S> {
    inner: Pin<Box<S>>,
    metrics: ChatTokenStreamMetrics,
}

impl<S> Stream for UzuChatTokenStream<S>
where
    S: Stream<Item = (Result<TokenStreamOutput, ShojiBackendError>, ChatTokenStreamMetrics)>,
{
    type Item = Result<TokenStreamOutput, ShojiBackendError>;

    fn poll_next(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<TokenStreamOutput, ShojiBackendError>>> {
        let self_mut = self.get_mut();
        self_mut.inner.as_mut().poll_next(cx).map(|item| {
            item.map(|(output, metrics)| {
                self_mut.metrics = metrics;
                output
            })
        })
    }
}

impl<S> InstanceStream for UzuChatTokenStream<S>
where
    S: Stream<Item = (Result<TokenStreamOutput, ShojiBackendError>, ChatTokenStreamMetrics)>,
{
    type Metrics = ChatTokenStreamMetrics;

    fn metrics(&self) -> Self::Metrics {
        self.metrics.clone()
    }
}

#[cfg(test)]
mod tests {
    use std::{
        sync::{
            Arc,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        },
        time::Duration,
    };

    use shoji::types::basic::Grammar as ShojiGrammar;
    use tokenizers::{Tokenizer, models::wordlevel::WordLevel};
    use tokio_util::sync::CancellationToken;
    use uzu_engine::engine::language_model::grammar::TokenizerKey;

    use super::{compile_grammar_on_blocking_pool, get_grammar_with_key};

    fn test_tokenizer() -> Tokenizer {
        let vocab = ["{", "}", "<eos>", "<unk>"]
            .into_iter()
            .enumerate()
            .map(|(id, token)| (token.to_string(), id as u32))
            .collect();
        Tokenizer::new(WordLevel::builder().vocab(vocab).unk_token("<unk>".into()).build().unwrap())
    }

    #[tokio::test(flavor = "current_thread")]
    async fn blocking_grammar_compile_does_not_stall_tokio_worker() {
        let ticks = Arc::new(AtomicUsize::new(0));
        let done = Arc::new(AtomicBool::new(false));
        let ticks_task = ticks.clone();
        let done_task = done.clone();
        let ticker = tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_millis(20));
            interval.tick().await;
            while !done_task.load(Ordering::Relaxed) {
                interval.tick().await;
                ticks_task.fetch_add(1, Ordering::Relaxed);
            }
        });
        tokio::task::yield_now().await;

        let cancel_token = CancellationToken::new();
        let result = compile_grammar_on_blocking_pool(&cancel_token, || {
            std::thread::sleep(Duration::from_millis(160));
            Ok::<_, &'static str>(42usize)
        })
        .await;
        done.store(true, Ordering::Relaxed);
        ticker.await.unwrap();

        assert_eq!(result, Some(Ok(42)));
        assert!(
            ticks.load(Ordering::Relaxed) >= 3,
            "Tokio timer ticks stalled during grammar compilation (got {} ticks)",
            ticks.load(Ordering::Relaxed)
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn blocking_grammar_compile_handles_real_grammar_cache_error_and_cancel() {
        let tokenizer = Arc::new(test_tokenizer());
        let stop_ids = vec![2i32];
        let key = TokenizerKey::compute(&tokenizer, Some(&stop_ids));
        let cancel_token = CancellationToken::new();

        // Real xgrammar compilation and TokenizerKey cache reuse on blocking pool.
        let tok = tokenizer.clone();
        let stops = stop_ids.clone();
        let k = key.clone();
        let compiled = compile_grammar_on_blocking_pool(&cancel_token, move || {
            let mut g = get_grammar_with_key(ShojiGrammar::JsonAny {}, &tok, &stops, None, &k)?;
            let mut mask = [0u32; 1];
            Ok::<_, uzu_engine::engine::language_model::grammar::GrammarError>(g.next_bitmask(&mut mask))
        })
        .await;
        assert_eq!(compiled, Some(Ok(true)));

        // Compilation error propagates cleanly.
        let tok = tokenizer.clone();
        let stops = stop_ids.clone();
        let k = key.clone();
        let err = compile_grammar_on_blocking_pool(&cancel_token, move || {
            get_grammar_with_key(
                ShojiGrammar::JsonSchema {
                    schema: "{".to_string(),
                },
                &tok,
                &stops,
                None,
                &k,
            )
            .map(|_| ())
        })
        .await;
        assert!(matches!(err, Some(Err(_))));

        // Panic in blocking task surfaces as Err rather than unwinding the worker.
        let panicked = compile_grammar_on_blocking_pool(&cancel_token, || -> Result<(), &'static str> {
            panic!("synthetic compile panic");
        })
        .await;
        assert!(matches!(panicked, Some(Err(ref msg)) if msg.contains("grammar compilation task failed")));

        // Already-cancelled token skips starting compilation.
        let ran = Arc::new(AtomicBool::new(false));
        let ran_clone = ran.clone();
        let cancelled = CancellationToken::new();
        cancelled.cancel();
        let skipped = compile_grammar_on_blocking_pool(&cancelled, move || {
            ran_clone.store(true, Ordering::Relaxed);
            Ok::<_, &'static str>(())
        })
        .await;
        assert_eq!(skipped, None);
        assert!(!ran.load(Ordering::Relaxed));

        // Cancellation while blocked returns promptly without waiting for completion.
        let cancel_mid = CancellationToken::new();
        let cancel_trigger = cancel_mid.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(25)).await;
            cancel_trigger.cancel();
        });
        let started = std::time::Instant::now();
        let aborted = compile_grammar_on_blocking_pool(&cancel_mid, || {
            std::thread::sleep(Duration::from_millis(250));
            Ok::<_, &'static str>(())
        })
        .await;
        assert_eq!(aborted, None);
        assert!(started.elapsed() < Duration::from_millis(200));
    }
}
