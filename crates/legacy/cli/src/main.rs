use anyhow::Result;
use clap::{Parser, Subcommand};
use shoji::types::basic::ReasoningEffort;

mod common;
mod interactive;
mod server;
mod storage;

#[derive(Parser)]
#[command(name = "cli", bin_name = "cli", version, args_conflicts_with_subcommands = true)]
struct Cli {
    /// Model repository ID, such as trymirai/Qwen3.5-0.8B-M, or local model directory.
    #[arg(long, value_name = "MODEL")]
    model: Option<String>,
    /// Send one chat message, stream the reply, and exit.
    #[arg(short, long, value_name = "TEXT", requires = "model")]
    message: Option<String>,
    /// Reasoning effort: disabled, default, low, medium or high.
    /// Overrides the saved preference for this run only; never persisted.
    #[arg(long, value_name = "EFFORT")]
    reasoning_effort: Option<ReasoningEffort>,
    /// Sampling seed for chat sessions. In server mode, the seed for requests that don't set `seed`.
    #[arg(long, value_name = "SEED", allow_negative_numbers = true, global = true)]
    seed: Option<i64>,
    /// Disable built-in tools in interactive chat sessions.
    #[arg(long)]
    no_tools: bool,
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// List the models that `--model` accepts.
    ListModels,
    Server {
        /// Model repository ID, such as trymirai/Qwen3.5-0.8B-M, or local model directory / Ollama manifest.
        #[arg(long, value_name = "MODEL")]
        model: String,
        /// Optional co-resident sidecar model (e.g. LFM3-1.7B for tool filtering & compaction).
        #[arg(long, value_name = "MODEL")]
        sidecar_model: Option<String>,
        /// Optional standalone speculative drafter (DFlash2 manifest/dir or blk.40 MTP safetensors).
        #[arg(long, value_name = "PATH_OR_MANIFEST")]
        drafter_model: Option<String>,
        /// Enable the optional dynamic Apple Neural Engine coprocessor for LFM3 batched prefill (`B >= 32`).
        #[arg(long = "enable-ane-lfm3", action = clap::ArgAction::SetTrue)]
        enable_ane_lfm3: bool,
        /// Sidecar prefill routing, `static` (default) or `auto`. Only matters with `--enable-ane-lfm3` and a
        /// separate `--sidecar-model` that gets an ANE binding. `auto`: sidecar prefill runs on ANE while a coder
        /// request is active and on Metal otherwise; tool-output filter jobs that fit the ANE window run
        /// immediately instead of waiting for the coder (episode summaries still wait). Overrides UZU_SIDECAR_ROUTING.
        #[arg(long = "sidecar-routing", value_name = "static|auto", value_parser = parse_sidecar_routing_arg)]
        sidecar_routing: Option<uzu_engine::engine::sidecar_routing::SidecarRoutingMode>,
        /// Copy-from-context drafting (default off): when the latest tokens repeat an earlier span of the context,
        /// propose that span's continuation instead of the DFlash draft for that pass. Only has an effect with
        /// `--drafter-model` (a DFlash speculator). `--prompt-lookup` enables, `--prompt-lookup=false` disables;
        /// overrides UZU_PROMPT_LOOKUP (tuning: UZU_PROMPT_LOOKUP_{MIN_NGRAM,MAX_NGRAM,MIN_DRAFT}).
        #[arg(long = "prompt-lookup", value_name = "BOOL", num_args = 0..=1, default_missing_value = "true")]
        prompt_lookup: Option<bool>,
        #[arg(long, default_value_t = 8000)]
        port: u16,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Optional directory for persistent disk radix checkpoints (`UZU_RADIX_CACHE_DIR`).
        #[arg(long = "radix-cache-dir", value_name = "DIR")]
        radix_cache_dir: Option<std::path::PathBuf>,
        /// Reuse the previous request's state when the new prompt extends it (enabled by default).
        #[arg(long = "prefix-cache", action = clap::ArgAction::SetTrue, conflicts_with = "no_prefix_cache")]
        prefix_cache: bool,
        /// Reset the session on every request, disabling prefix cache reuse.
        #[arg(long = "no-prefix-cache", action = clap::ArgAction::SetTrue)]
        no_prefix_cache: bool,
        /// Print verbose information into the file log
        #[arg(long)]
        verbose_file_log: bool,
        /// Collect energy readings during requests on macOS and iOS.
        #[arg(long)]
        measure_energy: bool,
        /// Require `Authorization: Bearer <KEY>` on every route. Prefer the M4_CODER_API_KEY
        /// environment variable (used when this flag is absent): command-line flags are visible
        /// in `ps`. Unset means no authentication; an empty value is an error.
        #[arg(long, value_name = "KEY")]
        api_key: Option<String>,
        /// Largest accepted request body in MiB.
        #[arg(long, value_name = "N", default_value_t = 64, value_parser = clap::value_parser!(u64).range(1..=4096))]
        max_body_mb: u64,
        /// Reject `n > 1` and malformed `stop` (not a string or array of at most 4 strings) with HTTP 400
        /// instead of silently ignoring them. Valid `stop` sequences are always honoured.
        #[arg(long)]
        strict_openai_params: bool,
        /// Keep quoted `<tool_call>` / `<function=NAME>` tags in prose as assistant text instead of a
        /// malformed tool call, and recover a drifted trailing call (`function_calls>` + `<invoke>`,
        /// `function=NAME>` without its `<`, a function header without its `>`) when it names a declared
        /// tool, follows no code block and its arguments pass the tool's schema (default off).
        #[arg(long)]
        tool_call_recovery: bool,
        /// Answer 429 when more than N coder requests are already waiting for the session
        /// (default: unlimited queue).
        #[arg(long, value_name = "N")]
        max_queued_requests: Option<usize>,
    },
    Storage {
        #[arg(long, value_enum, default_value_t = storage::DownloadManagerCliType::default())]
        download_manager: storage::DownloadManagerCliType,
    },
}

fn main() -> Result<()> {
    // Same runtime `#[tokio::main]` builds (multi-thread, all drivers, default worker count), built by hand so the
    // opt-in decode-thread QoS (UZU_DECODE_QOS, off by default) can be applied to every runtime thread.
    let mut builder = tokio::runtime::Builder::new_multi_thread();
    builder.enable_all();
    if uzu_engine::thread_qos::decode_qos() != uzu_engine::thread_qos::DecodeQos::Off {
        builder.on_thread_start(uzu_engine::thread_qos::apply_decode_qos_to_current_thread);
        uzu_engine::thread_qos::apply_decode_qos_to_current_thread();
    }
    builder.build().expect("Failed building the Runtime").block_on(async_main())
}

async fn async_main() -> Result<()> {
    let cli = Cli::parse();

    if !matches!(cli.command, Some(Commands::Server { .. }))
        && std::env::var("MIRAI_FILE_LOG").as_deref() != Ok("0")
        && let Some(path) = uzu::storage::default_base_path()
        && let Ok((dispatch, _guard)) = uzu::logs::file(&path)
    {
        use tracing::instrument::WithSubscriber;
        return run(cli).with_subscriber(dispatch).await;
    }
    run(cli).await
}

fn parse_sidecar_routing_arg(raw: &str) -> Result<uzu_engine::engine::sidecar_routing::SidecarRoutingMode, String> {
    match uzu_engine::engine::sidecar_routing::parse_sidecar_routing(Some(raw)) {
        (mode, None) if !raw.trim().is_empty() => Ok(mode),
        _ => Err(format!("invalid sidecar routing {raw:?}; expected `static` or `auto`")),
    }
}

async fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Some(Commands::ListModels) => interactive::run_list_models().await?,
        Some(Commands::Server {
            model,
            sidecar_model,
            drafter_model,
            enable_ane_lfm3,
            sidecar_routing,
            prompt_lookup,
            port,
            host,
            radix_cache_dir,
            prefix_cache,
            no_prefix_cache,
            verbose_file_log,
            measure_energy,
            api_key,
            max_body_mb,
            strict_openai_params,
            tool_call_recovery,
            max_queued_requests,
        }) => {
            let env_key = match std::env::var("M4_CODER_API_KEY") {
                Ok(key) => Some(key),
                Err(std::env::VarError::NotPresent) => None,
                Err(error) => anyhow::bail!("M4_CODER_API_KEY is not valid: {error}"),
            };
            if radix_cache_dir.is_some() {
                uzu_engine::engine::radix_cache::disk::set_radix_cache_dir(radix_cache_dir);
            }
            let api_key = server::auth::resolve_api_key(api_key, env_key).map_err(anyhow::Error::msg)?;
            server::run_server(
                model,
                sidecar_model,
                drafter_model,
                enable_ane_lfm3,
                sidecar_routing,
                prompt_lookup,
                host,
                port,
                prefix_cache || !no_prefix_cache,
                verbose_file_log,
                cli.seed,
                measure_energy,
                server::HardeningOptions {
                    api_key,
                    max_body_mb,
                    strict_openai_params,
                    tool_call_recovery,
                    max_queued_requests,
                },
            )
            .await?
        },
        Some(Commands::Storage {
            download_manager,
        }) => storage::run(download_manager).await?,
        None => match cli.message {
            Some(message) => {
                interactive::run_non_interactive(
                    cli.model.expect("--message requires --model"),
                    message,
                    cli.reasoning_effort,
                    cli.seed,
                )
                .await?;
            },
            None => interactive::run_interactive(cli.model, cli.reasoning_effort, cli.seed, cli.no_tools).await?,
        },
    }

    Ok(())
}

#[cfg(test)]
#[path = "../unit/main_test.rs"]
mod tests;
