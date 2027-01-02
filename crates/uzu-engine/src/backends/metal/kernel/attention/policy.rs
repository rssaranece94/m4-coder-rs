use std::cmp::Reverse;

use crate::{
    backends::metal::gpu_types::{attention::AttnParams, kv_layout},
    data_type::DataType,
};

const MXU_DECODE_MAX_SUFFIX: u32 = 64;
// Measured best: more rows cost occupancy.
const PREFILL_TILE_ROWS: u32 = 2 * kv_layout::TILE_QUERIES;
const DECODE_THREADGROUPS_PER_CORE: u32 = 4;
// Fill the GPU only if it at least doubles the splits.
const FILL_SPLITS_MIN_GAIN: u32 = 2;
const PREFILL_SPLIT_KEYS: u32 = 2048;
const PREFILL_SPLIT_MIN_KV: u32 = 16384;
const PREFILL_SPLIT_SCRATCH_BYTES: u64 = 256 << 20;
const PREFILL_WHOLE_TILE_THREADGROUPS_PER_CORE: u32 = 2;
pub const PREFILL_WHOLE_TILE_ENV: &str = "UZU_PREFILL_WHOLE_TILE";
const SPARSE_THREADGROUPS_PER_CORE: u32 = 4;

// Simd decode, measured on M2/M4.
const SIMD_SIMDGROUPS_PER_CORE: u32 = 8;
const SIMD_MIN_THREADGROUPS_PER_CORE: u32 = 2;
const SIMD_KEY_SPLIT_MAX_SIMDGROUPS: u32 = 4;
const SIMD_KEY_SPLIT_MAX_FILLS: u32 = 8;
const SIMD_KEYS_PER_SPLIT: u32 = 150;

/// Pure parser for `UZU_PREFILL_WHOLE_TILE`. Default on (`!use_mxu`) when unset/blank;
/// `0`/`false` restores legacy split-KV behavior.
pub fn parse_prefill_whole_tile(raw: Option<&str>) -> (bool, Option<String>) {
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return (true, None);
    };
    if raw == "1" || raw.eq_ignore_ascii_case("true") {
        (true, None)
    } else if raw == "0" || raw.eq_ignore_ascii_case("false") {
        (false, None)
    } else {
        (
            true,
            Some(format!(
                "[attention] ignoring invalid {PREFILL_WHOLE_TILE_ENV}={raw:?} (expected 1|true|0|false); using 1"
            )),
        )
    }
}

pub fn prefill_whole_tile_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        let (enabled, warning) = parse_prefill_whole_tile(std::env::var(PREFILL_WHOLE_TILE_ENV).ok().as_deref());
        if let Some(warning) = warning {
            eprintln!("{warning}");
        }
        enabled
    })
}

pub fn sparse_splits(
    gpu_cores: u32,
    rows: u32,
    blocks_per_query: u32,
    compression_ratio: u32,
) -> u32 {
    (SPARSE_THREADGROUPS_PER_CORE * gpu_cores)
        .div_ceil(rows)
        .min((blocks_per_query * compression_ratio).div_ceil(kv_layout::TILE_KEYS))
        .max(1)
}

pub fn tile_order(
    rows: u32,
    grouped_rows: u32,
    suffix_length: u32,
    use_mxu: bool,
) -> (u32, Reverse<u32>) {
    if use_mxu && suffix_length > MXU_DECODE_MAX_SUFFIX {
        (rows.abs_diff(PREFILL_TILE_ROWS), Reverse(0))
    } else if use_mxu {
        (grouped_rows.div_ceil(rows) * rows, Reverse(rows))
    } else {
        // Every threadgroup reads all of K and V, so fewer threadgroups read less.
        let threadgroups = grouped_rows.div_ceil(rows);
        (threadgroups, Reverse(0))
    }
}

pub fn splits(
    params: &AttnParams,
    head_dim: u32,
    split_rows: u32,
    gpu_cores: u32,
    threadgroups: u32,
    useful_simdgroups: Option<u32>,
    use_mxu: bool,
    sliding_window_size: Option<u32>,
) -> u32 {
    splits_with_whole_tile(
        params,
        head_dim,
        split_rows,
        gpu_cores,
        threadgroups,
        useful_simdgroups,
        use_mxu,
        sliding_window_size,
        prefill_whole_tile_enabled(),
    )
}

pub(crate) fn splits_with_whole_tile(
    params: &AttnParams,
    head_dim: u32,
    split_rows: u32,
    gpu_cores: u32,
    threadgroups: u32,
    useful_simdgroups: Option<u32>,
    use_mxu: bool,
    sliding_window_size: Option<u32>,
    prefill_whole_tile: bool,
) -> u32 {
    let threadgroups = threadgroups.max(1);
    // Simd kernels walk only the window and the suffix.
    let keys = if let Some(window) = sliding_window_size
        && !use_mxu
    {
        window.saturating_add(params.q_len).min(params.k_len)
    } else {
        params.k_len
    };
    let splits = if params.q_len > MXU_DECODE_MAX_SUFFIX {
        prefill_splits(params, keys, head_dim, split_rows, gpu_cores, threadgroups, use_mxu, prefill_whole_tile)
    } else if use_mxu {
        mxu_decode_splits(params, head_dim, gpu_cores, threadgroups)
    } else {
        simd_decode_splits(keys, head_dim, gpu_cores, threadgroups, useful_simdgroups)
    };
    // Two more blocks for window ends that are not block aligned.
    let max_splits = keys.div_ceil(kv_layout::TILE_KEYS) + 2;
    splits.clamp(1, max_splits.min(params.nk).max(1))
}

fn prefill_splits(
    params: &AttnParams,
    keys: u32,
    head_dim: u32,
    split_rows: u32,
    gpu_cores: u32,
    q_threadgroups: u32,
    use_mxu: bool,
    prefill_whole_tile: bool,
) -> u32 {
    if params.k_len < PREFILL_SPLIT_MIN_KV {
        return 1;
    }
    // On non-MXU GPUs (M1-M4), once the single-split query grid (`query_tiles * num_kv_heads`)
    // saturates the GPU at >= 2 threadgroups/core, skip KV splitting to avoid split scratch traffic
    // and the second-pass `matrix_combine` reduction.
    if !use_mxu
        && prefill_whole_tile
        && q_threadgroups >= PREFILL_WHOLE_TILE_THREADGROUPS_PER_CORE.saturating_mul(gpu_cores.max(1))
    {
        return 1;
    }
    let row_bytes = head_dim as u64 * DataType::BF16.size_in_bytes() as u64 + 2 * DataType::F32.size_in_bytes() as u64;
    let scratch_splits = (PREFILL_SPLIT_SCRATCH_BYTES / (split_rows as u64 * row_bytes)) as u32;
    let rounded_splits = (keys + PREFILL_SPLIT_KEYS / 2) / PREFILL_SPLIT_KEYS;
    rounded_splits.min(scratch_splits)
}

fn mxu_decode_splits(
    params: &AttnParams,
    head_dim: u32,
    gpu_cores: u32,
    threadgroups: u32,
) -> u32 {
    let query_tokens = params.q_len.max(kv_layout::TILE_QUERIES);
    let splits = (params.k_len as f32 / query_tokens as f32).sqrt().round() as u32;
    let fill_splits = (gpu_cores * DECODE_THREADGROUPS_PER_CORE)
        .div_ceil(threadgroups)
        .min(params.nk.div_ceil(head_dim / kv_layout::SLICE_DIMS));
    if fill_splits >= FILL_SPLITS_MIN_GAIN * splits {
        fill_splits
    } else {
        splits
    }
}

fn simd_decode_splits(
    keys: u32,
    head_dim: u32,
    gpu_cores: u32,
    threadgroups: u32,
    useful_simdgroups: Option<u32>,
) -> u32 {
    let (threadgroups_per_core, split_by_keys) = if let Some(simdgroups) = useful_simdgroups {
        (
            (SIMD_SIMDGROUPS_PER_CORE / simdgroups).max(SIMD_MIN_THREADGROUPS_PER_CORE),
            head_dim <= 128 && simdgroups <= SIMD_KEY_SPLIT_MAX_SIMDGROUPS,
        )
    } else {
        // Vector kernel.
        (DECODE_THREADGROUPS_PER_CORE, head_dim == 128)
    };
    let fill_splits = |fills: u32| (fills * gpu_cores * threadgroups_per_core).div_ceil(threadgroups);
    if !split_by_keys {
        return fill_splits(1);
    }
    let key_splits = keys.next_multiple_of(kv_layout::TILE_KEYS) / SIMD_KEYS_PER_SPLIT;
    fill_splits(1).max(key_splits.min(fill_splits(SIMD_KEY_SPLIT_MAX_FILLS)))
}

#[cfg(test)]
mod tests {
    use uzu_engine_macros::uzu_test;

    use super::*;

    fn make_params(
        q_len: u32,
        k_len: u32,
        gqa_factor: u32,
    ) -> AttnParams {
        AttnParams {
            q_strides: [0, 0, 0],
            k_strides: [0, 0, 0],
            v_strides: [0, 0, 0],
            o_strides: [0, 0, 0],
            gqa_factor,
            scale: 1.0,
            q_len,
            k_len,
            q_off: k_len - q_len,
            nk: k_len.div_ceil(kv_layout::TILE_KEYS),
        }
    }

    fn legacy_prefill_splits(
        params: &AttnParams,
        head_dim: u32,
        split_rows: u32,
    ) -> u32 {
        let row_bytes =
            head_dim as u64 * DataType::BF16.size_in_bytes() as u64 + 2 * DataType::F32.size_in_bytes() as u64;
        let scratch_splits = (PREFILL_SPLIT_SCRATCH_BYTES / (split_rows as u64 * row_bytes)) as u32;
        let rounded_splits = (params.k_len + PREFILL_SPLIT_KEYS / 2) / PREFILL_SPLIT_KEYS;
        let max_splits = params.k_len.div_ceil(kv_layout::TILE_KEYS) + 2;
        rounded_splits.min(scratch_splits).clamp(1, max_splits.min(params.nk).max(1))
    }

    #[uzu_test]
    fn parser_defaults_on_and_handles_overrides() {
        for unset in [None, Some(""), Some("  ")] {
            let (enabled, warning) = parse_prefill_whole_tile(unset);
            assert!(enabled && warning.is_none(), "{unset:?}");
        }
        for on in ["1", "true", "TRUE", " True "] {
            let (enabled, warning) = parse_prefill_whole_tile(Some(on));
            assert!(enabled && warning.is_none(), "{on:?}");
        }
        for off in ["0", "false", "FALSE", " false "] {
            let (enabled, warning) = parse_prefill_whole_tile(Some(off));
            assert!(!enabled && warning.is_none(), "{off:?}");
        }
        let (enabled, warning) = parse_prefill_whole_tile(Some("invalid"));
        assert!(enabled && warning.is_some());
    }

    #[uzu_test]
    fn cold_long_prefill_uses_whole_tile_on_non_mxu() {
        let (q_len, k_len, head_dim, num_groups, gqa_factor, tile_rows, gpu_cores) = (16384, 16384, 128, 2, 8, 64, 20);
        let params = make_params(q_len, k_len, gqa_factor);
        let grouped_rows = gqa_factor * q_len;
        let padded_rows = grouped_rows.next_multiple_of(tile_rows);
        let split_rows = num_groups * padded_rows;
        let threadgroups = num_groups * (padded_rows / tile_rows);

        assert_eq!(splits_with_whole_tile(&params, head_dim, split_rows, gpu_cores, threadgroups, Some(8), false, None, true), 1);
        // MXU GPUs ignore the non-MXU whole-tile gate.
        let mxu = splits_with_whole_tile(&params, head_dim, split_rows, gpu_cores, threadgroups, Some(8), true, None, true);
        assert_eq!(mxu, legacy_prefill_splits(&params, head_dim, split_rows));
    }

    #[uzu_test]
    fn short_suffix_against_long_prefix_still_splits() {
        // q_len = 64 routes through simd_decode_splits (<= MXU_DECODE_MAX_SUFFIX).
        let (q_len, k_len, head_dim, num_groups, gqa_factor, tile_rows, gpu_cores) = (64, 32768, 128, 2, 8, 64, 20);
        let params = make_params(q_len, k_len, gqa_factor);
        let padded_rows = (gqa_factor * q_len).next_multiple_of(tile_rows);
        let split_rows = num_groups * padded_rows;
        let threadgroups = num_groups * (padded_rows / tile_rows);
        assert!(threadgroups < 2 * gpu_cores, "expected under-occupied grid, got {threadgroups}");
        assert!(
            splits_with_whole_tile(&params, head_dim, split_rows, gpu_cores, threadgroups, Some(8), false, None, true) > 1
        );

        // q_len = 128 routes through prefill_splits with q_threadgroups = 16 < 40 (2 * gpu_cores).
        let params_128 = make_params(128, 32768, 4);
        let padded_128 = (4 * 128u32).next_multiple_of(64);
        let split_rows_128 = 2 * padded_128;
        let threadgroups_128 = 2 * (padded_128 / 64);
        assert_eq!(threadgroups_128, 16);
        assert_eq!(
            splits_with_whole_tile(&params_128, 128, split_rows_128, 20, threadgroups_128, Some(8), false, None, true),
            legacy_prefill_splits(&params_128, 128, split_rows_128)
        );
        assert!(
            splits_with_whole_tile(&params_128, 128, split_rows_128, 20, threadgroups_128, Some(8), false, None, true) > 1
        );
    }

    #[uzu_test]
    fn override_zero_matches_legacy_split_count() {
        let (q_len, k_len, head_dim, num_groups, gqa_factor, tile_rows, gpu_cores) = (1024, 32768, 128, 2, 8, 64, 20);
        let params = make_params(q_len, k_len, gqa_factor);
        let padded_rows = (gqa_factor * q_len).next_multiple_of(tile_rows);
        let split_rows = num_groups * padded_rows;
        let threadgroups = num_groups * (padded_rows / tile_rows);
        assert!(threadgroups >= 2 * gpu_cores);

        let gated = splits_with_whole_tile(&params, head_dim, split_rows, gpu_cores, threadgroups, Some(8), false, None, true);
        let legacy = splits_with_whole_tile(&params, head_dim, split_rows, gpu_cores, threadgroups, Some(8), false, None, false);
        assert_eq!(gated, 1);
        assert_eq!(legacy, legacy_prefill_splits(&params, head_dim, split_rows));
        assert!(legacy > 1);
    }

    #[uzu_test]
    fn occupancy_gate_boundary_is_two_threadgroups_per_core() {
        let params = make_params(1024, 32768, 4);
        let split_rows = 8192;
        assert_eq!(splits_with_whole_tile(&params, 128, split_rows, 20, 40, Some(8), false, None, true), 1);
        assert_eq!(
            splits_with_whole_tile(&params, 128, split_rows, 20, 39, Some(8), false, None, true),
            legacy_prefill_splits(&params, 128, split_rows)
        );
    }
}
