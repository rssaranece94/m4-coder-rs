#![cfg_attr(test, feature(custom_test_frameworks))]
#![cfg_attr(test, test_runner(crate::tests::harness::uzu_harness))]

mod config;
mod data_type;
mod encodable_block;
mod ollama_model;
mod safetensors;
pub mod safetensors_ollama;
mod speculators;
mod trie;
mod utils;

pub mod backends;

pub mod engine;

pub use utils::{
    thread_qos,
    version::{TOOLCHAIN_VERSION, VERSION},
};

#[cfg(test)]
#[path = "../unit/common/mod.rs"]
pub mod tests;
