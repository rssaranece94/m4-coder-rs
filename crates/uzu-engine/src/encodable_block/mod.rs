pub mod batch_topology;
pub mod cell_grid;
pub mod classifier;
pub mod confidence_head;
pub mod convolution;
pub mod decision;
pub mod decoder;
pub mod dflash;
pub mod embedding;
pub mod embedding_table;
pub mod embedding_table_disk;
pub mod linear;
pub mod mixer;
pub mod mlp;
pub mod normalization;
pub mod per_layer_embedding;
pub mod prediction_head;
pub mod residual;
pub mod sampling;
pub mod screened_head;
pub mod screened_head_check;
pub mod stream_op;
pub mod transformer;
pub mod transformer_layer;
pub mod vision;
pub mod weaver;
pub mod weaver_layer;
pub mod weight_matrix;

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "../../unit/encodable_block/lfm3_qwen4_parity_test.rs"]
mod lfm3_qwen4_parity_test;

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "../../unit/encodable_block/state_snapshot_test.rs"]
mod state_snapshot_test;
