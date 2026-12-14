use std::{
    any::{Any, TypeId},
    collections::HashMap,
    path::{Path, PathBuf},
    pin::Pin,
    sync::{Arc, OnceLock},
};

use parking_lot::Mutex;
use shoji::{
    traits::{
        Backend as LlmBackend,
        backend::{
            Error as BackendError,
            chat_token::{Backend as ChatTokenBackend, Instance as ChatTokenInstance},
            classification::{Backend as ClassificationBackend, Config, Instance as ClassificationInstance},
            decision::{Config as DecisionConfig, DecisionBackend, DecisionInstance},
        },
    },
    types::session::chat::ChatConfig,
};
use tokio::sync::OnceCell;
use uzu_engine::{
    TOOLCHAIN_VERSION,
    backends::{Backend, BackendSelection, select_backend},
    engine::Engine,
};

use crate::engine::bridge::{
    chat_token_backend::UzuChatTokenBackendInstance, classification_backend::UzuClassificationBackendInstance,
    decision_backend::UzuDecisionBackendInstance,
};

type EngineCellMap = Mutex<HashMap<TypeId, Arc<dyn Any + Send + Sync>>>;

static SHARED_ENGINES: OnceLock<EngineCellMap> = OnceLock::new();
static DRAFTER_OVERRIDES: OnceLock<Mutex<HashMap<PathBuf, PathBuf>>> = OnceLock::new();
static ANE_LFM3_OVERRIDES: OnceLock<Mutex<HashMap<PathBuf, bool>>> = OnceLock::new();

pub(crate) fn drafter_for_model(model_path: &Path) -> Option<PathBuf> {
    let map = DRAFTER_OVERRIDES.get()?.lock();
    map.get(model_path).cloned().or_else(|| {
        model_path.canonicalize().ok().and_then(|canon| map.get(&canon).cloned())
    })
}

pub(crate) fn ane_lfm3_for_model(model_path: &Path) -> bool {
    let Some(map) = ANE_LFM3_OVERRIDES.get() else {
        return false;
    };
    let guard = map.lock();
    guard
        .get(model_path)
        .copied()
        .or_else(|| model_path.canonicalize().ok().and_then(|canon| guard.get(&canon).copied()))
        .unwrap_or(false)
}

impl UzuLlmBackend {
    /// Registers `--enable-ane-lfm3` for `model_path` so LFM3 batched prefill (`B >= 32`) routes through ANE.
    pub fn set_enable_ane_lfm3(
        model_path: PathBuf,
        enabled: bool,
    ) {
        let map = ANE_LFM3_OVERRIDES.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = map.lock();
        if let Ok(canon) = model_path.canonicalize() {
            guard.insert(canon, enabled);
        }
        guard.insert(model_path, enabled);
    }
}

/// Returns the process-wide shared [`Engine<B>`] instance, initializing it lazily once per backend.
///
/// Sharing a single [`Engine<B>`] across all loaded models ensures they share the same
/// backend execution context and [`MemoryGovernor`](uzu_engine::engine::governor::MemoryGovernor).
pub async fn shared_engine<B: Backend>() -> Result<Arc<Engine<B>>, BackendError> {
    let cell = {
        let mut map = SHARED_ENGINES.get_or_init(|| Mutex::new(HashMap::new())).lock();
        let entry = map
            .entry(TypeId::of::<B>())
            .or_insert_with(|| Arc::new(OnceCell::<Arc<Engine<B>>>::new()));
        Arc::clone(entry)
            .downcast::<OnceCell<Arc<Engine<B>>>>()
            .expect("shared engine cell type must match Backend")
    };

    let engine = cell
        .get_or_try_init(|| async { Engine::<B>::new().await.map_err(|err| BackendError::from(err.to_string())) })
        .await?;
    Ok(Arc::clone(engine))
}

struct ChatTokenInstanceSelection {
    reference: String,
    config: ChatConfig,
}

impl BackendSelection for ChatTokenInstanceSelection {
    type Output = Box<dyn ChatTokenInstance>;
    type Error = BackendError;

    async fn select<B: Backend>(self) -> Result<Self::Output, Self::Error> {
        UzuChatTokenBackendInstance::<B>::new(self.reference, self.config)
            .await
            .map(|instance| Box::new(instance) as Box<dyn ChatTokenInstance>)
    }
}

struct ClassificationInstanceSelection {
    reference: String,
}

impl BackendSelection for ClassificationInstanceSelection {
    type Output = Box<dyn ClassificationInstance>;
    type Error = BackendError;

    async fn select<B: Backend>(self) -> Result<Self::Output, Self::Error> {
        UzuClassificationBackendInstance::<B>::new(self.reference)
            .await
            .map(|instance| Box::new(instance) as Box<dyn ClassificationInstance>)
    }
}

struct DecisionInstanceSelection {
    reference: String,
}

impl BackendSelection for DecisionInstanceSelection {
    type Output = Box<dyn DecisionInstance>;
    type Error = BackendError;

    async fn select<B: Backend>(self) -> Result<Self::Output, Self::Error> {
        UzuDecisionBackendInstance::<B>::new(self.reference)
            .await
            .map(|instance| Box::new(instance) as Box<dyn DecisionInstance>)
    }
}

struct SharedGovernorSelection;

impl BackendSelection for SharedGovernorSelection {
    type Output = Arc<uzu_engine::engine::governor::MemoryGovernor>;
    type Error = BackendError;

    async fn select<B: Backend>(self) -> Result<Self::Output, Self::Error> {
        Ok(Arc::clone(shared_engine::<B>().await?.governor()))
    }
}

pub struct UzuLlmBackend;

impl UzuLlmBackend {
    pub fn new() -> Self {
        Self {}
    }

    /// Returns the process-wide shared [`Engine<B>`] used by [`UzuLlmBackend`] instances.
    pub async fn shared_engine<B: Backend>() -> Result<Arc<Engine<B>>, BackendError> {
        shared_engine::<B>().await
    }

    /// Returns the active [`MemoryGovernor`] shared across co-resident backend instances.
    pub async fn shared_governor() -> Result<Arc<uzu_engine::engine::governor::MemoryGovernor>, BackendError> {
        select_backend(SharedGovernorSelection, BackendError::from("Unable to open any backend")).await
    }

    /// Associates a standalone speculative drafter path/manifest with `model_path`.
    pub fn set_drafter_model(
        model_path: impl AsRef<Path>,
        drafter_path: impl Into<PathBuf>,
    ) {
        let model_path = model_path.as_ref();
        let canonical = model_path.canonicalize().unwrap_or_else(|_| model_path.to_path_buf());
        let drafter_path = drafter_path.into();
        let mut map = DRAFTER_OVERRIDES.get_or_init(|| Mutex::new(HashMap::new())).lock();
        map.insert(model_path.to_path_buf(), drafter_path.clone());
        map.insert(canonical, drafter_path);
    }
}

impl LlmBackend for UzuLlmBackend {
    fn identifier(&self) -> String {
        "uzu".to_string()
    }

    fn version(&self) -> String {
        TOOLCHAIN_VERSION.to_string()
    }

    fn as_chat_via_token_capable(&self) -> Option<&dyn ChatTokenBackend> {
        Some(self)
    }

    fn as_classification_capable(&self) -> Option<&dyn ClassificationBackend> {
        Some(self)
    }

    fn as_decision_capable(&self) -> Option<&dyn DecisionBackend> {
        Some(self)
    }
}

impl ChatTokenBackend for UzuLlmBackend {
    fn instance<'a>(
        &'a self,
        reference: String,
        config: ChatConfig,
    ) -> Pin<Box<dyn Future<Output = Result<Box<dyn ChatTokenInstance>, BackendError>> + Send + 'a>> {
        Box::pin(async move {
            let instance = select_backend(
                ChatTokenInstanceSelection {
                    reference,
                    config,
                },
                BackendError::from("Unable to open any backend"),
            )
            .await?;
            Ok(instance)
        })
    }
}

impl ClassificationBackend for UzuLlmBackend {
    fn instance(
        &self,
        reference: String,
        _config: Config,
    ) -> Pin<Box<dyn Future<Output = Result<Box<dyn ClassificationInstance>, BackendError>> + Send + '_>> {
        Box::pin(async move {
            let instance = select_backend(
                ClassificationInstanceSelection {
                    reference,
                },
                BackendError::from("Unable to open any backend"),
            )
            .await?;
            Ok(instance)
        })
    }
}

impl DecisionBackend for UzuLlmBackend {
    fn instance(
        &self,
        reference: String,
        _config: DecisionConfig,
    ) -> Pin<Box<dyn Future<Output = Result<Box<dyn DecisionInstance>, BackendError>> + Send + '_>> {
        Box::pin(async move {
            let instance = select_backend(
                DecisionInstanceSelection {
                    reference,
                },
                BackendError::from("Unable to open any backend"),
            )
            .await?;
            Ok(instance)
        })
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    struct SharedEnginePtrsSelection;

    impl BackendSelection for SharedEnginePtrsSelection {
        type Output = ((usize, usize), (usize, usize));
        type Error = BackendError;

        async fn select<B: Backend>(self) -> Result<Self::Output, Self::Error> {
            let (first, second) = tokio::try_join!(shared_engine::<B>(), UzuLlmBackend::shared_engine::<B>())?;
            Ok((
                (Arc::as_ptr(&first) as usize, Arc::as_ptr(first.governor()) as usize),
                (Arc::as_ptr(&second) as usize, Arc::as_ptr(second.governor()) as usize),
            ))
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn shared_engine_reuses_same_engine_and_governor() {
        let ((e1, g1), (e2, g2)) =
            select_backend(SharedEnginePtrsSelection, BackendError::from("Unable to open any backend"))
                .await
                .expect("shared engine selection failed");
        assert_eq!(e1, e2, "expected shared_engine calls to return the same Arc<Engine<B>>");
        assert_eq!(g1, g2, "expected shared_engine calls to share the same MemoryGovernor");
    }
}
