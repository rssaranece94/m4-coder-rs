use std::{
    net::IpAddr,
    path::PathBuf,
    sync::{Arc, atomic::AtomicUsize},
    time::Duration,
};

use anyhow::{Context, Result, bail};
use indicatif::{ProgressBar, ProgressStyle};
use rocket::{Config, config::LogLevel, routes};
use tokio::sync::Mutex;
use uzu::{
    engine::{Engine, EngineConfig},
    storage::DownloadPhase,
    types::{basic::SamplingSeed, model::ModelSpecialization, session::chat::ChatConfig},
};
use uzu_engine::{
    engine::{
        prewarm_config::describe_prewarm_pipelines,
        prompt_lookup_config::{PromptLookupConfig, prompt_lookup_config, set_prompt_lookup_config},
        radix_cache::disk::describe_radix_cache_disk,
        restore_point_config::describe_prompt_restore_point,
        sidecar_routing::{SidecarRoutingMode, set_sidecar_routing_mode, sidecar_routing_mode},
        spec_depth_config::describe_spec_depth_control,
    },
    thread_qos::describe_decode_qos,
};

use crate::{
    common::thinking::ThinkingSupport,
    server::{
        ChatState, DecisionState, ServerState,
        auth::{self, ApiKeyFairing},
        batch_scheduler::BatchScheduler,
        chat_completions::{
            CODER_DEEP_MODEL, CODER_DEFAULT_MODEL, CODER_FAST_MODEL, ChatModelSession, ChatOptions,
            DEFAULT_MAX_BODY_MB, SIDECAR_MODEL_ALIAS,
        },
        compactor::{CompactorConfig, EpisodeSummaryCache, ToolOutputFilterCache},
        handle_chat_completions, handle_decisions, handle_models, handle_system_one,
        log::{self, FileLogger, RequestLoggingFairing},
    },
};

/// Warning for `auto` routing when it cannot take effect: ANE not enabled, no separate sidecar model, or the
/// sidecar loaded without an ANE prefill binding (e.g. built without the `ane` feature).
fn sidecar_routing_warning(
    mode: SidecarRoutingMode,
    enable_ane_lfm3: bool,
    has_sidecar: bool,
    sidecar_ane_prefill: bool,
) -> Option<&'static str> {
    if mode != SidecarRoutingMode::Auto {
        return None;
    }
    if !enable_ane_lfm3 {
        Some("sidecar routing is `auto` but --enable-ane-lfm3 is not set; auto routing has no effect")
    } else if !has_sidecar {
        Some("sidecar routing is `auto` but no --sidecar-model is set; auto routing needs a separate sidecar model")
    } else if !sidecar_ane_prefill {
        Some(
            "sidecar routing is `auto` but the sidecar has no ANE prefill binding (not built with the `ane` feature, or ANE unavailable); auto routing has no effect",
        )
    } else {
        None
    }
}

/// `--prompt-lookup[=BOOL]` overrides the enabled bit of the env-derived config; `None` keeps the env value.
fn apply_prompt_lookup_flag(
    flag: Option<bool>,
    from_env: PromptLookupConfig,
) -> PromptLookupConfig {
    PromptLookupConfig {
        enabled: flag.unwrap_or(from_env.enabled),
        ..from_env
    }
}

/// Prompt lookup replaces DFlash drafts, so it does nothing without a drafter model.
fn prompt_lookup_warning(
    config: &PromptLookupConfig,
    has_drafter: bool,
) -> Option<&'static str> {
    (config.enabled && !has_drafter).then_some(
        "prompt lookup is enabled but no --drafter-model is set; it only replaces DFlash drafts and has no effect",
    )
}

/// Opt-in hardening settings from the CLI; `Default` is the historical behaviour.
pub struct HardeningOptions {
    pub api_key: Option<String>,
    pub max_body_mb: u64,
    pub strict_openai_params: bool,
    /// Keep quoted tool-call tags as text and recover drifted trailing calls (see `--tool-call-recovery`).
    pub tool_call_recovery: bool,
    pub max_queued_requests: Option<usize>,
}

impl Default for HardeningOptions {
    fn default() -> Self {
        Self {
            api_key: None,
            max_body_mb: DEFAULT_MAX_BODY_MB,
            strict_openai_params: false,
            tool_call_recovery: false,
            max_queued_requests: None,
        }
    }
}

pub async fn run_server(
    model: String,
    sidecar_model: Option<String>,
    drafter_model: Option<String>,
    enable_ane_lfm3: bool,
    sidecar_routing: Option<SidecarRoutingMode>,
    prompt_lookup: Option<bool>,
    host: String,
    port: u16,
    prefix_cache: bool,
    verbose_file_logs: bool,
    seed: Option<i64>,
    measure_energy: bool,
    hardening: HardeningOptions,
) -> Result<()> {
    // Must run before any engine or model is created. An explicit flag overrides UZU_SIDECAR_ROUTING.
    if let Some(mode) = sidecar_routing {
        set_sidecar_routing_mode(mode);
    }
    let effective_routing = sidecar_routing_mode();
    // Also before any model is created. An explicit flag overrides UZU_PROMPT_LOOKUP (tuning stays env-driven).
    let lookup_config = apply_prompt_lookup_flag(prompt_lookup, prompt_lookup_config());
    set_prompt_lookup_config(lookup_config);
    let HardeningOptions {
        api_key,
        max_body_mb,
        strict_openai_params,
        tool_call_recovery,
        max_queued_requests,
    } = hardening;
    // Read by the tool-call parser while it builds messages; set before any request runs.
    hanashi::chat::hanashi::messages::streamed::set_tool_call_recovery(tool_call_recovery);
    let file_logger = if verbose_file_logs {
        let cache_dir = std::env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .filter(|path| path.is_absolute())
            .or_else(|| dirs::home_dir().map(|path| path.join(".cache")))
            .context("Failed to resolve cache directory")?;
        let logs_dir_path = cache_dir.join("mirai").join("server").join("logs");
        Some(FileLogger::new(logs_dir_path)?)
    } else {
        None
    };
    log::init(tracing::Level::INFO, file_logger.clone(), tracing::Level::DEBUG)?;
    // Logged only now: events emitted before log::init are dropped.
    tracing::info!(mode = effective_routing.as_str(), "sidecar prefill routing");
    tracing::info!("{}", lookup_config.describe());
    tracing::info!("{}", describe_spec_depth_control());
    tracing::info!("{}", describe_prewarm_pipelines());
    tracing::info!("{}", describe_radix_cache_disk());
    tracing::info!("{}", describe_decode_qos());
    tracing::info!("{}", describe_prompt_restore_point());
    if tool_call_recovery {
        tracing::info!("tool call recovery enabled");
    }

    // Releases shared engines on every exit path (early `?` returns included); idempotent.
    let _shutdown_guard = SharedEnginesShutdownGuard;
    // Prevents macOS App Nap from throttling the server during idle gaps between chat turns.
    #[cfg(target_os = "macos")]
    let _app_nap_guard = AppNapGuard::new("m4-coder inference server");

    let engine_config = EngineConfig::from_env().with_measure_energy(measure_energy);
    let engine = Engine::new(engine_config).await.context("Failed to create engine")?;

    let resolved = engine.resolve_model(model.clone()).await?.with_context(|| format!("Model not found: {model}"))?;

    let spinner = ProgressBar::new_spinner();
    spinner.enable_steady_tick(Duration::from_millis(100));
    spinner.set_style(ProgressStyle::default_spinner().template("{spinner:.green} {msg}").unwrap());
    spinner.set_message(format!("Preparing model: {}", resolved.identifier));
    let downloader = engine.download(&resolved).await.context("Failed to start model download")?;
    while let Some(update) = downloader.next().await {
        spinner.set_message(format!("Downloading {}: {:.0}%", resolved.identifier, update.progress() * 100.0));
        if let DownloadPhase::Error {
            message,
        } = update.phase
        {
            bail!("Failed to download {}: {message}", resolved.identifier);
        }
    }
    spinner.finish_with_message(format!("Loaded: {}", resolved.identifier));

    let resolved_drafter = if let Some(ref drafter_ref) = drafter_model {
        let drafter_path = PathBuf::from(drafter_ref);
        if drafter_path.exists() {
            Some(drafter_path)
        } else {
            let resolved_d = engine
                .resolve_model(drafter_ref.clone())
                .await?
                .with_context(|| format!("Drafter model not found: {drafter_ref}"))?;
            let downloader = engine.download(&resolved_d).await.context("Failed to start drafter model download")?;
            let spinner = ProgressBar::new_spinner();
            spinner.enable_steady_tick(Duration::from_millis(100));
            spinner.set_message(format!("Downloading drafter: {}", resolved_d.identifier));
            while let Some(update) = downloader.next().await {
                spinner.set_message(format!(
                    "Downloading drafter {}: {:.0}%",
                    resolved_d.identifier,
                    update.progress() * 100.0
                ));
                if let DownloadPhase::Error {
                    message,
                } = update.phase
                {
                    bail!("Failed to download drafter {}: {message}", resolved_d.identifier);
                }
            }
            spinner.finish_with_message(format!("Loaded drafter: {}", resolved_d.identifier));
            resolved_d.filesystem_path().map(PathBuf::from)
        }
    } else {
        None
    };

    let model_name = resolved.identifier.clone();
    if let (Some(model_fs), Some(drafter_path)) = (resolved.filesystem_path(), resolved_drafter.as_ref()) {
        uzu::engine::bridge::UzuLlmBackend::set_drafter_model(model_fs, drafter_path.clone());
    }
    let resolved_sidecar = if let Some(ref sidecar_ref) = sidecar_model {
        let sidecar = engine
            .resolve_model(sidecar_ref.clone())
            .await?
            .with_context(|| format!("Sidecar model not found: {sidecar_ref}"))?;
        let sidecar_dl = engine.download(&sidecar).await.context("Failed to start sidecar model download")?;
        while let Some(update) = sidecar_dl.next().await {
            if let DownloadPhase::Error {
                message,
            } = update.phase
            {
                bail!("Failed to download sidecar {}: {message}", sidecar.identifier);
            }
        }
        Some(sidecar)
    } else {
        None
    };

    if enable_ane_lfm3 {
        if let Some(sidecar_fs) = resolved_sidecar.as_ref().and_then(|sidecar| sidecar.filesystem_path()) {
            let sidecar_path = PathBuf::from(sidecar_fs);
            uzu::engine::bridge::UzuLlmBackend::set_enable_ane_lfm3(sidecar_path.clone(), true);
            tracing::info!(model = %sidecar_path.display(), "ANE LFM3 enabled for sidecar model");
        } else if let Some(model_fs) = resolved.filesystem_path() {
            let primary_path = PathBuf::from(model_fs);
            uzu::engine::bridge::UzuLlmBackend::set_enable_ane_lfm3(primary_path.clone(), true);
            tracing::info!(model = %primary_path.display(), "ANE LFM3 enabled for primary model");
        } else {
            tracing::warn!("ANE LFM3 requested but neither model has a resolved filesystem path");
        }
    }

    let sidecar_model_name = resolved_sidecar.as_ref().map(|m| m.identifier.clone());
    let mut advertised_models = vec![
        model_name.clone(),
        CODER_FAST_MODEL.to_string(),
        CODER_DEFAULT_MODEL.to_string(),
        CODER_DEEP_MODEL.to_string(),
    ];
    if let Some(ref sidecar_id) = sidecar_model_name {
        advertised_models.push(SIDECAR_MODEL_ALIAS.to_string());
        if !advertised_models.contains(sidecar_id) {
            advertised_models.push(sidecar_id.clone());
        }
    }

    let address: IpAddr = host.parse().with_context(|| format!("Invalid host: {host}"))?;
    if api_key.is_none() && !address.is_loopback() {
        tracing::warn!(
            "SECURITY WARNING: listening on non-loopback address {address} with NO API key; anyone who can reach \
             this port can use the model. Set --api-key (or M4_CODER_API_KEY) or bind to 127.0.0.1."
        );
    }
    let config = Config {
        port,
        address,
        log_level: LogLevel::Off,
        ..Config::default()
    };

    let rocket = rocket::custom(config)
        .manage(ServerState {
            model_name: model_name.clone(),
            advertised_models,
        })
        .attach(RequestLoggingFairing);
    let rocket = match api_key {
        Some(key) => rocket.attach(ApiKeyFairing::new(key)).mount("/", routes![auth::unauthorized]),
        None => rocket,
    };

    let (rocket, title, details) = if resolved.specializations.contains(&ModelSpecialization::Decision {}) {
        let session = engine.decision(resolved).await.context("Failed to create decision session")?;
        let state = DecisionState {
            session: Arc::new(Mutex::new(session)),
        };
        let rocket = rocket
            .manage(state)
            .mount("/", routes![handle_system_one, handle_decisions, handle_models])
            .mount("/v1", routes![handle_system_one, handle_decisions, handle_models]);
        let details = concat!(
            "📝 Endpoints:\n",
            "   POST /v1/systemone        (or /v1/decisions, /systemone, /decisions)\n",
            "        Docs: https://github.com/trymirai/uzu#decision-models\n",
        );
        (rocket, "System One server", details.to_string())
    } else {
        let thinking_support = ThinkingSupport::for_model(&resolved);
        let coder_context_length = model_context_length(&engine, &resolved).await;
        let requested_ctx = crate::server::batch_scheduler::max_context_length_from_env();
        let effective_coder_ctx = match (requested_ctx, coder_context_length) {
            (Some(req), Some(limit)) => Some(req.min(limit)),
            (Some(req), None) => Some(req),
            (None, limit) => limit,
        };
        let chat_config = seed.map_or_else(ChatConfig::default, |seed| {
            ChatConfig::default().with_sampling_seed(SamplingSeed::Custom {
                seed,
            })
        });
        let coder_chat_config = match requested_ctx {
            Some(length) => {
                tracing::info!(max_context_length = length, "UZU_MAX_CONTEXT_LENGTH applied to primary session");
                chat_config.clone().with_context_length(uzu::types::basic::ContextLength::Custom {
                    length: effective_coder_ctx.unwrap_or(length) as i64,
                })
            },
            None => chat_config.clone(),
        };
        let session =
            engine.chat(resolved.clone(), coder_chat_config).await.context("Failed to create chat session")?;
        let sidecar = if let Some(sidecar_resolved) = resolved_sidecar {
            let sidecar_thinking = ThinkingSupport::for_model(&sidecar_resolved);
            let sidecar_context_length = model_context_length(&engine, &sidecar_resolved).await;
            let sidecar_id = sidecar_resolved.identifier.clone();
            let sidecar_path = sidecar_resolved.filesystem_path().map(PathBuf::from);
            let sidecar_session =
                engine.chat(sidecar_resolved, chat_config).await.context("Failed to create sidecar chat session")?;
            let sidecar_ane_prefill =
                sidecar_path.as_deref().is_some_and(uzu::engine::bridge::UzuLlmBackend::has_ane_prefill);
            Some(ChatModelSession {
                model_name: sidecar_id,
                session: Arc::new(Mutex::new(sidecar_session)),
                thinking_support: sidecar_thinking,
                prefix_cache,
                cache_tainted: Arc::default(),
                context_length: sidecar_context_length,
                ane_prefill: sidecar_ane_prefill,
            })
        } else {
            None
        };
        if let Some(warning) = sidecar_routing_warning(
            effective_routing,
            enable_ane_lfm3,
            sidecar.is_some(),
            sidecar.as_ref().is_some_and(|s| s.ane_prefill),
        ) {
            tracing::warn!("{warning}");
            eprintln!("warning: {warning}");
        }
        let governor = engine.shared_governor().await;
        let arbiter = governor.as_ref().map(|gov| gov.arbiter().clone());
        let resolved_primary_path = resolved.filesystem_path().map(PathBuf::from).or_else(|| {
            uzu::engine::bridge::UzuLlmBackend::language_model_for_identifier(&resolved.identifier)
                .map(|(path, _)| path)
        });
        let has_embedded_speculator =
            resolved_primary_path.as_deref().is_some_and(|p| p.join("speculator").exists());
        if let Some(warning) =
            prompt_lookup_warning(&lookup_config, resolved_drafter.is_some() || has_embedded_speculator)
        {
            tracing::warn!("{warning}");
        }
        let batch_scheduler = match resolved_primary_path.as_deref() {
            Some(path) => match BatchScheduler::try_start(
                path,
                &resolved,
                governor.clone(),
                arbiter.clone(),
                seed.unwrap_or(0) as u64,
            ) {
                Ok(scheduler) => scheduler,
                Err(error) => {
                    tracing::warn!(error = %error, "batch_scheduler unavailable; falling back to single-session mutex");
                    None
                },
            },
            None => None,
        };
        let state = ChatState {
            coder: ChatModelSession {
                model_name: model_name.clone(),
                session: Arc::new(Mutex::new(session)),
                thinking_support,
                prefix_cache,
                cache_tainted: Arc::default(),
                context_length: effective_coder_ctx,
                ane_prefill: false,
            },
            sidecar,
            batch_scheduler,
            arbiter,
            governor,
            tool_filter_cache: Arc::new(std::sync::Mutex::new(ToolOutputFilterCache::default())),
            episode_summary_cache: Arc::new(std::sync::Mutex::new(EpisodeSummaryCache::default())),
            compactor: CompactorConfig {
                sidecar_routing: effective_routing,
                ..CompactorConfig::default()
            },
            options: ChatOptions {
                max_body_mb,
                strict_openai_params,
                tool_call_recovery,
                max_queued_requests,
            },
            queued_requests: Arc::new(AtomicUsize::new(0)),
        };
        let rocket = rocket
            .manage(state)
            .mount("/", routes![handle_chat_completions, handle_models])
            .mount("/v1", routes![handle_chat_completions, handle_models]);
        let prefix_cache_enabled = if prefix_cache {
            "enabled"
        } else {
            "disabled"
        };
        let sidecar_line = sidecar_model_name
            .as_ref()
            .map(|name| format!("🤖 Sidecar model: {name} (alias: {SIDECAR_MODEL_ALIAS})\n"))
            .unwrap_or_default();
        let drafter_line =
            resolved_drafter.as_ref().map(|p| format!("⚡ Speculative drafter: {}\n", p.display())).unwrap_or_default();
        let details = format!(
            concat!(
                "{sidecar_line}",
                "{drafter_line}",
                "🗄️  Prefix cache: {prefix_cache_enabled}\n",
                "📝 Endpoints:\n",
                "   POST /v1/chat/completions (or /chat/completions)\n",
            ),
            sidecar_line = sidecar_line,
            drafter_line = drafter_line,
            prefix_cache_enabled = prefix_cache_enabled,
        );
        (rocket, "OpenAI-compatible server", details)
    };

    if let Some(ref file_logger) = file_logger {
        tracing::info!("🗃️  Logs will be written to file: {}", file_logger.file_path().display())
    }
    tracing::info!(
        concat!(
            "🚀 {title} v{version} for model: {model_name}\n",
            "🌐 Available at: http://{host}:{port}\n",
            "{details}",
            "   GET  /v1/models           (or /models)\n",
        ),
        title = title,
        version = Engine::version(),
        model_name = model_name,
        host = host,
        port = port,
        details = details,
    );

    // Keep the launch result so the shutdown below runs on both the Ok and Err paths.
    let launch_result = rocket.launch().await;

    // Deterministic teardown: statics are never dropped by Rust, so release everything that holds
    // models explicitly. Order: Rocket (and its managed ChatState sessions), local engine, shared engines.
    let launch_result = launch_result.map(drop);
    drop(engine);
    let released = uzu::engine::bridge::UzuLlmBackend::shutdown_shared_engines();
    tracing::info!(
        shared_engines = released,
        ok = launch_result.is_ok(),
        "server shutdown complete: sessions and engines released"
    );

    if let Err(error) = launch_result {
        bail!("Server error: {error}");
    }

    Ok(())
}

struct SharedEnginesShutdownGuard;

#[cfg(target_os = "macos")]
struct AppNapGuard {
    token: objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_foundation::NSObjectProtocol>>,
}

#[cfg(target_os = "macos")]
impl AppNapGuard {
    fn new(reason: &str) -> Self {
        use objc2_foundation::{NSActivityOptions, NSProcessInfo, NSString};

        let info = NSProcessInfo::processInfo();
        let reason = NSString::from_str(reason);
        let token = info.beginActivityWithOptions_reason(
            NSActivityOptions::UserInitiatedAllowingIdleSystemSleep,
            &reason,
        );
        tracing::info!("macOS App Nap disabled (NSActivityUserInitiatedAllowingIdleSystemSleep)");
        Self {
            token,
        }
    }
}

#[cfg(target_os = "macos")]
impl Drop for AppNapGuard {
    fn drop(&mut self) {
        let info = objc2_foundation::NSProcessInfo::processInfo();
        unsafe {
            info.endActivity(&self.token);
        }
    }
}

impl Drop for SharedEnginesShutdownGuard {
    fn drop(&mut self) {
        uzu::engine::bridge::UzuLlmBackend::shutdown_shared_engines();
    }
}

/// The model's architectural context length, when its metadata is available locally.
async fn model_context_length(
    engine: &Engine,
    model: &uzu::types::model::Model,
) -> Option<u32> {
    engine.chat_model_info(model).await.ok().flatten().and_then(|info| info.context_length)
}

#[cfg(test)]
mod tests {
    use uzu_engine::engine::sidecar_routing::SidecarRoutingMode::{Auto, Static};

    use uzu_engine::engine::prompt_lookup_config::PromptLookupConfig;

    use super::{apply_prompt_lookup_flag, prompt_lookup_warning, sidecar_routing_warning};

    #[test]
    fn prompt_lookup_flag_overrides_env_and_warns_without_drafter() {
        let off = PromptLookupConfig::default();
        let on = PromptLookupConfig {
            enabled: true,
            ..off
        };
        assert_eq!(apply_prompt_lookup_flag(None, off), off);
        assert_eq!(apply_prompt_lookup_flag(None, on), on);
        assert_eq!(apply_prompt_lookup_flag(Some(true), off), on);
        assert_eq!(apply_prompt_lookup_flag(Some(false), on), off);
        // Tuning from env survives the flag.
        let tuned = PromptLookupConfig {
            min_ngram: 5,
            ..off
        };
        assert_eq!(apply_prompt_lookup_flag(Some(true), tuned).min_ngram, 5);
        assert!(prompt_lookup_warning(&on, false).is_some_and(|m| m.contains("--drafter-model")));
        assert_eq!(prompt_lookup_warning(&on, true), None);
        assert_eq!(prompt_lookup_warning(&off, false), None);
    }

    #[test]
    fn warns_when_auto_cannot_take_effect() {
        let w = |mode, ane, sidecar, binding| sidecar_routing_warning(mode, ane, sidecar, binding);
        assert!(w(Auto, false, true, true).is_some_and(|m| m.contains("--enable-ane-lfm3")));
        assert!(w(Auto, true, false, false).is_some_and(|m| m.contains("--sidecar-model")));
        assert!(w(Auto, true, true, false).is_some_and(|m| m.contains("no ANE prefill binding")));
        assert_eq!(w(Auto, true, true, true), None);
        for (ane, sidecar, binding) in [(false, false, false), (true, true, false), (true, true, true)] {
            assert_eq!(w(Static, ane, sidecar, binding), None, "static never warns");
        }
    }

    #[test]
    fn compactor_config_carries_injected_mode_and_defaults_to_static() {
        use crate::server::compactor::CompactorConfig;
        assert_eq!(CompactorConfig::default().sidecar_routing, Static);
        let config = CompactorConfig {
            sidecar_routing: Auto,
            ..CompactorConfig::default()
        };
        assert_eq!(config.sidecar_routing, Auto);
    }
}
