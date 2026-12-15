use std::{
    any::Any,
    path::PathBuf,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
};

use futures::{Stream, stream};
use shoji::{
    traits::{
        State,
        backend::{
            Error as ShojiBackendError, Instance as BackendInstance, InstanceStream, NoMetricsStream,
            chat_token::{
                Instance as ChatTokenBackendInstance, StreamConfig as ChatTokenStreamConfig,
                StreamInput as ChatTokenStreamInput, StreamMetrics as ChatTokenStreamMetrics,
                StreamOutput as ChatTokenStreamOutput, TokenStreamMetrics, TokenStreamOutput,
            },
        },
    },
    types::{
        basic::{BackendError, SamplingParameters, SamplingSeed},
        session::chat::ChatConfig,
    },
};
use tokenizers::Tokenizer;
use tokio_util::sync::CancellationToken;
use uzu_engine::{
    backends::Backend,
    engine::{
        Engine,
        language_model::{LanguageModel, grammar::TokenizerKey, stream::LanguageModelInput},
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

        Ok(Self {
            engine,
            model: Arc::new(model),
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
            let coordinator = HybridPrefixCoordinator::from_transformer_state(
                value.transformer_state(),
                checkpoint_policy,
                TieredCheckpointConfig::default(),
                Arc::clone(self.engine.governor()),
                self.engine.context().as_ref(),
            )
            .map_err(|error| ShojiBackendError::from(error.to_string()))?;
            Ok(Box::new(UzuChatTokenBackendInstanceState::new(
                value,
                coordinator,
                Arc::clone(self.engine.context()),
                sampling_seed,
            )) as Box<dyn State>)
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
            reply: config,
            grammar_trigger,
        } = config;
        let token_limit = config.token_limit.map(|count| count as usize);

        let grammar = if let Some(grammar_config) = config.grammar {
            let trigger_token_sequence =
                grammar_trigger_token_sequence(grammar_trigger.as_deref(), self.model.tokenizer());
            let trigger_token_sequence = grammar_trigger_token_sequence_for_prompt(
                trigger_token_sequence.as_deref(),
                &input.tokens,
                self.model.tokenizer(),
            );
            match get_grammar_with_key(
                grammar_config,
                self.model.tokenizer(),
                &self.stop_token_ids,
                trigger_token_sequence,
                &self.grammar_tokenizer_key,
            ) {
                Ok(grammar) => Some(grammar),
                Err(err) => {
                    return Box::pin(NoMetricsStream::new(error_to_stream_output(BackendError::Grammar {
                        message: err.to_string(),
                    })));
                },
            }
        } else {
            None
        };

        let model_state = state.value.get_mut();
        model_state.set_sampling_seed(match config.sampling_seed {
            SamplingSeed::Default {} => state.sampling_seed,
            SamplingSeed::Custom {
                seed,
            } => seed as u64,
        });

        let sampling_method = match get_sampling_method::<B>(&self.model, &config.sampling_policy) {
            Ok(sampling_method) => sampling_method,
            Err(err) => {
                return Box::pin(NoMetricsStream::new(error_to_stream_output(BackendError::other(err))));
            },
        };

        let mut options = self.model.default_stream_options();
        options.sampling_method = sampling_method;
        options.grammar = grammar;
        options.max_thinking_tokens = config.max_thinking_tokens;
        options.anchor_c0_tokens = input.anchor_c0_tokens;

        let mut model_input = Vec::<LanguageModelInput>::new();
        let images = match scale_images(&self.model, &input.images) {
            Ok(images) => images,
            Err(err) => return Box::pin(NoMetricsStream::new(error_to_stream_output(err))),
        };
        if images.is_empty() {
            model_input.push(LanguageModelInput::Tokens(&input.tokens));
        } else {
            let Some(pad_token_id) = self.image_pad_token_id else {
                return Box::pin(NoMetricsStream::new(error_to_stream_output(BackendError::other(
                    "input has images but the chat config has no image pad token",
                ))));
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

        let coordinator = &mut state.coordinator;
        let stream = match self.model.stream_with_prefix_coordinator(&model_input, model_state, coordinator, options) {
            Ok(stream) => stream,
            Err(err) => {
                return Box::pin(NoMetricsStream::new(error_to_stream_output(stream_error_to_backend_error(err))));
            },
        };

        let metrics = stream.metrics().clone();
        let inner = stream::unfold(
            (Some(stream), 0, cancel_token.child_token()),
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
                            (Some(Ok(TokenStreamOutput::Token(token))), self.stop_token_ids.contains(&(token as i32)))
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
                    .map(|output| ((output, metrics), ((!finished).then_some(stream), tokens_generated, cancel_token)))
            },
        );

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

struct UzuChatTokenStream<S> {
    inner: Pin<Box<S>>,
    metrics: TokenStreamMetrics,
}

impl<S> Stream for UzuChatTokenStream<S>
where
    S: Stream<Item = (Result<TokenStreamOutput, ShojiBackendError>, TokenStreamMetrics)>,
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
    S: Stream<Item = (Result<TokenStreamOutput, ShojiBackendError>, TokenStreamMetrics)>,
{
    type Metrics = ChatTokenStreamMetrics;

    fn metrics(&self) -> Self::Metrics {
        Some(self.metrics.clone())
    }
}
