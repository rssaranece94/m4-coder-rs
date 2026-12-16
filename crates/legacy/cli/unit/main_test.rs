use clap::Parser;

use super::*;

fn parse(args: &[&str]) -> Result<Cli, clap::Error> {
    Cli::try_parse_from(["cli", "server", "--model", "m"].into_iter().chain(args.iter().copied()))
}

fn max_body_mb(args: &[&str]) -> Result<u64, clap::Error> {
    match parse(args)?.command {
        Some(Commands::Server {
            max_body_mb,
            ..
        }) => Ok(max_body_mb),
        _ => unreachable!("server subcommand"),
    }
}

#[test]
fn max_body_mb_defaults_to_64_and_is_bounded() {
    assert_eq!(max_body_mb(&[]).unwrap(), 64);
    assert_eq!(max_body_mb(&["--max-body-mb", "1"]).unwrap(), 1);
    assert_eq!(max_body_mb(&["--max-body-mb", "4096"]).unwrap(), 4096);
    assert!(max_body_mb(&["--max-body-mb", "0"]).is_err());
    assert!(max_body_mb(&["--max-body-mb", "4097"]).is_err());
    assert!(max_body_mb(&["--max-body-mb", "-1"]).is_err());
}

fn sidecar_routing(
    args: &[&str]
) -> Result<Option<uzu_engine::engine::sidecar_routing::SidecarRoutingMode>, clap::Error> {
    match parse(args)?.command {
        Some(Commands::Server {
            sidecar_routing,
            ..
        }) => Ok(sidecar_routing),
        _ => unreachable!("server subcommand"),
    }
}

#[test]
fn sidecar_routing_flag_is_unset_by_default_and_parses_static_or_auto() {
    use uzu_engine::engine::sidecar_routing::SidecarRoutingMode::{Auto, Static};
    assert_eq!(sidecar_routing(&[]).unwrap(), None);
    assert_eq!(sidecar_routing(&["--sidecar-routing", "static"]).unwrap(), Some(Static));
    assert_eq!(sidecar_routing(&["--sidecar-routing", "auto"]).unwrap(), Some(Auto));
    assert_eq!(sidecar_routing(&["--sidecar-routing", "AUTO"]).unwrap(), Some(Auto));
    assert_eq!(sidecar_routing(&["--sidecar-routing=Static"]).unwrap(), Some(Static));
}

#[test]
fn sidecar_routing_flag_rejects_unknown_values() {
    assert!(sidecar_routing(&["--sidecar-routing", "fast"]).is_err());
    assert!(sidecar_routing(&["--sidecar-routing", ""]).is_err());
    assert!(sidecar_routing(&["--sidecar-routing"]).is_err());
}

fn prompt_lookup(args: &[&str]) -> Result<Option<bool>, clap::Error> {
    match parse(args)?.command {
        Some(Commands::Server {
            prompt_lookup,
            ..
        }) => Ok(prompt_lookup),
        _ => unreachable!("server subcommand"),
    }
}

#[test]
fn prompt_lookup_flag_is_unset_by_default_and_parses_bare_or_explicit() {
    assert_eq!(prompt_lookup(&[]).unwrap(), None);
    assert_eq!(prompt_lookup(&["--prompt-lookup"]).unwrap(), Some(true));
    assert_eq!(prompt_lookup(&["--prompt-lookup=true"]).unwrap(), Some(true));
    assert_eq!(prompt_lookup(&["--prompt-lookup=false"]).unwrap(), Some(false));
    // A bare flag followed by another flag does not swallow it.
    assert_eq!(prompt_lookup(&["--prompt-lookup", "--port", "9000"]).unwrap(), Some(true));
    assert!(prompt_lookup(&["--prompt-lookup=maybe"]).is_err());
}

fn tool_call_recovery(args: &[&str]) -> Result<bool, clap::Error> {
    match parse(args)?.command {
        Some(Commands::Server {
            tool_call_recovery,
            ..
        }) => Ok(tool_call_recovery),
        _ => unreachable!("server subcommand"),
    }
}

#[test]
fn tool_call_recovery_flag_is_off_by_default() {
    assert!(!tool_call_recovery(&[]).unwrap());
    assert!(tool_call_recovery(&["--tool-call-recovery"]).unwrap());
    assert!(tool_call_recovery(&["--tool-call-recovery", "--port", "9000"]).unwrap());
    assert!(tool_call_recovery(&["--tool-call-recovery=true"]).is_err());
}
