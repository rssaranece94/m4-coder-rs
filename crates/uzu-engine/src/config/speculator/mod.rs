use uzu_engine_macros::uzu_config_abstract;

pub mod dflare;
pub mod dflash;
pub mod mtp;

#[uzu_config_abstract(dflash::DFlashSpeculatorConfig, dflare::DFlareSpeculatorConfig, mtp::MtpSpeculatorConfig)]
pub struct SpeculatorConfig;
