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
/// Models whose load actually produced an ANE LFM3 prefill binding (requires the `ane` feature, macOS and a
/// successful ANE compile), keyed by model path.
static ANE_LFM3_BINDINGS: OnceLock<Mutex<HashMap<PathBuf, bool>>> = OnceLock::new();
#[cfg(all(feature = "metal", target_os = "macos"))]
static LOADED_METAL_MODELS: OnceLock<Mutex<HashMap<PathBuf, std::sync::Weak<uzu_engine::engine::language_model::LanguageModel<uzu_engine::backends::Metal>>>>> = OnceLock::new();

#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) fn record_loaded_metal_model(
    model_path: &Path,
    model: &Arc<uzu_engine::engine::language_model::LanguageModel<uzu_engine::backends::Metal>>,
) {
    let map = LOADED_METAL_MODELS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map.lock();
    if let Ok(canon) = model_path.canonicalize() {
        guard.insert(canon, Arc::downgrade(model));
    }
    guard.insert(model_path.to_path_buf(), Arc::downgrade(model));
}

/// Records whether the loaded model at `model_path` has an ANE LFM3 prefill binding.
pub(crate) fn record_ane_lfm3_binding(
    model_path: &Path,
    has_binding: bool,
) {
    let map = ANE_LFM3_BINDINGS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map.lock();
    if let Ok(canon) = model_path.canonicalize() {
        guard.insert(canon, has_binding);
    }
    guard.insert(model_path.to_path_buf(), has_binding);
}

pub(crate) fn drafter_for_model(model_path: &Path) -> Option<PathBuf> {
    let map = DRAFTER_OVERRIDES.get()?.lock();
    map.get(model_path).cloned().or_else(|| model_path.canonicalize().ok().and_then(|canon| map.get(&canon).cloned()))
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
    /// Returns whether the loaded model at `model_path` has an ANE LFM3 prefill binding. `false` for models
    /// that were never loaded through this backend, or when ANE is disabled/unavailable.
    pub fn has_ane_prefill(model_path: &Path) -> bool {
        let Some(map) = ANE_LFM3_BINDINGS.get() else {
            return false;
        };
        let guard = map.lock();
        guard
            .get(model_path)
            .copied()
            .or_else(|| model_path.canonicalize().ok().and_then(|canon| guard.get(&canon).copied()))
            .unwrap_or(false)
    }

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
        let entry = map.entry(TypeId::of::<B>()).or_insert_with(|| Arc::new(OnceCell::<Arc<Engine<B>>>::new()));
        Arc::clone(entry).downcast::<OnceCell<Arc<Engine<B>>>>().expect("shared engine cell type must match Backend")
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

    /// Releases the process-wide shared engines so their models (and any ANE bundles they own) drop
    /// deterministically. Statics are never dropped by Rust, so call `UzuLlmBackend::shutdown_shared_engines()` on shutdown,
    /// after dropping every session. Engines still referenced elsewhere are freed when the last `Arc` drops.
    /// Returns the number of engine slots cleared. Later `shared_engine` calls create fresh engines.
    pub fn shutdown_shared_engines() -> usize {
        // Take the entries out so engines drop after the lock is released (drop may be slow / re-enter).
        let drained = SHARED_ENGINES.get().map(|map| std::mem::take(&mut *map.lock())).unwrap_or_default();
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Some(map) = LOADED_METAL_MODELS.get() {
            map.lock().clear();
        }
        let cleared = drained.len();
        drop(drained);
        tracing::info!(engines = cleared, "shared engines released");
        cleared
    }

    /// Returns the active [`MemoryGovernor`] shared across co-resident backend instances.
    pub async fn shared_governor() -> Result<Arc<uzu_engine::engine::governor::MemoryGovernor>, BackendError> {
        select_backend(SharedGovernorSelection, BackendError::from("Unable to open any backend")).await
    }

    /// Returns a live `Arc<LanguageModel<Metal>>` for a previously loaded model path, if still alive.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub fn language_model_for_path(
        model_path: &Path,
    ) -> Option<Arc<uzu_engine::engine::language_model::LanguageModel<uzu_engine::backends::Metal>>> {
        let map = LOADED_METAL_MODELS.get()?;
        let guard = map.lock();
        guard
            .get(model_path)
            .and_then(std::sync::Weak::upgrade)
            .or_else(|| {
                model_path
                    .canonicalize()
                    .ok()
                    .and_then(|canon| guard.get(&canon).and_then(std::sync::Weak::upgrade))
            })
    }

    /// Resolves a live `Arc<LanguageModel<Metal>>` and its local directory path from a catalog
    /// identifier (e.g. `trymirai/Qwen4-35B-A3B-M` -> `.../trymirai--Qwen4-35B-A3B-M`).
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub fn language_model_for_identifier(
        identifier: &str,
    ) -> Option<(PathBuf, Arc<uzu_engine::engine::language_model::LanguageModel<uzu_engine::backends::Metal>>)> {
        let map = LOADED_METAL_MODELS.get()?;
        let guard = map.lock();
        let dir_name = identifier.replace('/', "--");
        guard.iter().find_map(|(path, weak)| {
            let matches = path.to_string_lossy() == identifier
                || path.file_name().is_some_and(|name| name == dir_name.as_str());
            matches.then(|| weak.upgrade().map(|m| (path.clone(), m))).flatten()
        })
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

    /// Serializes tests that touch the process-global `SHARED_ENGINES`.
    static SHARED_ENGINES_TEST_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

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
        let _serial = SHARED_ENGINES_TEST_LOCK.lock().await;
        let ((e1, g1), (e2, g2)) =
            select_backend(SharedEnginePtrsSelection, BackendError::from("Unable to open any backend"))
                .await
                .expect("shared engine selection failed");
        assert_eq!(e1, e2, "expected shared_engine calls to return the same Arc<Engine<B>>");
        assert_eq!(g1, g2, "expected shared_engine calls to share the same MemoryGovernor");
    }

    struct ShutdownProbe;

    impl BackendSelection for ShutdownProbe {
        type Output = (std::sync::Weak<dyn Any + Send + Sync>, usize, usize);
        type Error = BackendError;

        async fn select<B: Backend>(self) -> Result<Self::Output, Self::Error> {
            let first = shared_engine::<B>().await?;
            let weak_typed = Arc::downgrade(&first);
            let weak: std::sync::Weak<dyn Any + Send + Sync> = weak_typed;
            let first_ptr = Arc::as_ptr(&first) as usize;
            drop(first);
            UzuLlmBackend::shutdown_shared_engines();
            let upgraded = weak.upgrade().is_some();
            let second = shared_engine::<B>().await?;
            Ok((weak, usize::from(upgraded), (Arc::as_ptr(&second) as usize != first_ptr) as usize))
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn shutdown_shared_engines_drops_engine_and_allows_fresh_one() {
        let _serial = SHARED_ENGINES_TEST_LOCK.lock().await;
        let (_weak, upgraded, fresh) = select_backend(ShutdownProbe, BackendError::from("Unable to open any backend"))
            .await
            .expect("shutdown probe failed");
        assert_eq!(upgraded, 0, "engine must be dropped after shutdown_shared_engines");
        assert_eq!(fresh, 1, "a new shared_engine call must build a fresh engine");
    }
}

#[cfg(test)]
mod ane_prefill_registry_tests {
    use std::path::{Path, PathBuf};

    use super::UzuLlmBackend;

    #[test]
    fn unknown_model_has_no_ane_prefill() {
        assert!(!UzuLlmBackend::has_ane_prefill(Path::new("/nonexistent/never-loaded-model")));
    }

    #[test]
    fn recorded_binding_presence_is_reported_per_model() {
        let with = PathBuf::from("/nonexistent/registry-test-with-ane");
        let without = PathBuf::from("/nonexistent/registry-test-without-ane");
        super::record_ane_lfm3_binding(&with, true);
        super::record_ane_lfm3_binding(&without, false);
        assert!(UzuLlmBackend::has_ane_prefill(&with));
        assert!(!UzuLlmBackend::has_ane_prefill(&without));
    }
}
