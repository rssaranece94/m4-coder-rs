use std::{pin::Pin, sync::Arc};

use futures::{Stream, StreamExt};
use shoji::{
    traits::{
        State,
        backend::chat_message::{Backend, Instance, Output},
    },
    types::session::chat::{ChatConfig, ChatMessage, ChatReplyConfig},
};
use tokio_util::sync::CancellationToken;

use crate::chat::ChatSessionError;

pub struct Session {
    instance: Arc<dyn Instance>,
    state: Box<dyn State>,
}

impl Session {
    pub async fn create_instance(
        backend: &dyn Backend,
        config: ChatConfig,
        reference: String,
    ) -> Result<Arc<dyn Instance>, ChatSessionError> {
        let instance = backend.instance(reference, config).await.map_err(ChatSessionError::from)?;
        Ok(Arc::from(instance))
    }

    pub async fn with_instance(instance: Arc<dyn Instance>) -> Result<Self, ChatSessionError> {
        let state = instance.state().await.map_err(ChatSessionError::from)?;
        Ok(Self {
            instance,
            state,
        })
    }

    pub async fn reset(&mut self) -> Result<(), ChatSessionError> {
        self.state = self.instance.state().await.map_err(ChatSessionError::from)?;
        Ok(())
    }

    pub(crate) fn take_backend_state(&mut self) -> Box<dyn State> {
        std::mem::replace(&mut self.state, Box::new(EmptyState))
    }

    pub(crate) fn put_backend_state(
        &mut self,
        state: Box<dyn State>,
    ) {
        self.state = state;
    }

    pub async fn rewind_prefix(
        &mut self,
        messages: &[ChatMessage],
    ) -> Result<Option<usize>, ChatSessionError> {
        let target_tokens = (0..messages.len()).map(|index| index as u64).collect::<Vec<_>>();
        let Some(control) = self.state.session_control() else {
            return Ok(None);
        };
        control
            .rewind_or_match(&target_tokens)
            .map(|report| Some(report.replay_start))
            .map_err(ChatSessionError::backend)
    }

    pub fn stream<'a>(
        &'a mut self,
        input: &'a Vec<ChatMessage>,
        config: ChatReplyConfig,
        cancel_token: CancellationToken,
    ) -> Pin<Box<dyn Stream<Item = Result<Output, ChatSessionError>> + Send + 'a>> {
        self.instance
            .stream(input, self.state.as_mut(), config, cancel_token)
            .map(|event| event.map_err(ChatSessionError::from))
            .boxed()
    }

    pub fn peak_memory_usage(&self) -> Option<usize> {
        self.instance.peak_memory_usage()
    }

    pub fn supports_tool_calls(&self) -> bool {
        true
    }

    pub fn supports_multiple_tool_calls(&self) -> bool {
        true
    }
}

struct EmptyState;

impl State for EmptyState {}
