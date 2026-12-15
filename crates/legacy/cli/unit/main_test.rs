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
