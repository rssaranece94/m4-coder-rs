use uzu_engine_macros::uzu_test;

use crate::backends::common::kernel::kv_page_layout::{
    KVQuantFormat, PAGE_REGION_ALIGN, PAGED_BF16_SINK_TOKENS, PageBlockedHeadMajorLayout, QSA_BLOCK_TOKENS,
    SPARSE_PAGE_BYTES,
};

#[uzu_test]
fn kv_page_layout_mode_coverage_and_footprints() {
    assert_eq!(KVQuantFormat::Nvfp4.metal_kv_mode(), Some(0));
    assert_eq!(KVQuantFormat::Nvfp4Wht.metal_kv_mode(), Some(4));
    assert_eq!(KVQuantFormat::Int8Wht.metal_kv_mode(), Some(3));
    assert!(KVQuantFormat::Nvfp4Wht.uses_wht());
    assert!(KVQuantFormat::Nvfp4Wht.uses_bf16_sinks());
    assert!(KVQuantFormat::Nvfp4Wht.uses_k_mean());
    assert!(!KVQuantFormat::Nvfp4.uses_wht());
    assert!(!KVQuantFormat::Nvfp4.uses_bf16_sinks());
    assert!(!KVQuantFormat::Nvfp4.uses_k_mean());
    assert!(!KVQuantFormat::Int8Wht.uses_bf16_sinks());
    assert!(!KVQuantFormat::Int8Wht.uses_k_mean());
    assert!(
        !KVQuantFormat::AsymmetricWht {
            k_bits: 8,
            v_bits: 4
        }
        .uses_bf16_sinks()
    );
    assert!(
        !KVQuantFormat::AsymmetricWht {
            k_bits: 8,
            v_bits: 4
        }
        .uses_k_mean()
    );
    assert_eq!(
        KVQuantFormat::AsymmetricWht {
            k_bits: 8,
            v_bits: 4
        }
        .metal_kv_mode(),
        Some(1)
    );
    assert_eq!(
        KVQuantFormat::AsymmetricWht {
            k_bits: 8,
            v_bits: 3
        }
        .metal_kv_mode(),
        Some(2)
    );
    assert_eq!(
        KVQuantFormat::AsymmetricWht {
            k_bits: 8,
            v_bits: 8
        }
        .metal_kv_mode(),
        None
    );
    assert_eq!(
        KVQuantFormat::AsymmetricWht {
            k_bits: 4,
            v_bits: 4
        }
        .metal_kv_mode(),
        None
    );

    let qwen = PageBlockedHeadMajorLayout::new(256, 20, 1, KVQuantFormat::Nvfp4, None);
    // 256-D NVFP4 is 128 code + 16 scale bytes for each of K and V:
    // 288 B per KV head/token × 20 heads = 5,760 B/token.
    assert_eq!(20 * (qwen.k_bytes_per_token() + qwen.v_bytes_per_token()), 5_760);
    assert_eq!(qwen.tokens_per_page(), 1_820);
    assert_eq!(qwen.blocks_per_page(), 455);

    let qwen_sink = PageBlockedHeadMajorLayout::new(256, 2, 1, KVQuantFormat::Nvfp4Wht, None);
    assert_eq!(PAGED_BF16_SINK_TOKENS, 4);
    assert_eq!(qwen_sink.bf16_sink_buffer_bytes(), 8_192);
    assert_eq!(qwen_sink.k_mean_buffer_bytes(), 2_048);

    let lfm = PageBlockedHeadMajorLayout::new(
        128,
        24,
        1,
        KVQuantFormat::AsymmetricWht {
            k_bits: 8,
            v_bits: 4,
        },
        None,
    );
    // The layout accounts 128 K code + 2 K scale bytes, and 64 V code +
    // 4 V scale/zero bytes = 198 B per KV head/token. The audit's 4,752
    // B/token figure is 198 × 24 KV heads; the previous 18-head assertion
    // produced 3,564 B/token and caused the apparent discrepancy.
    assert_eq!(24 * (lfm.k_bytes_per_token() + lfm.v_bytes_per_token()), 4_752);
    assert_eq!(lfm.tokens_per_page(), 2_016);
    assert_eq!(lfm.blocks_per_page(), 504);
}

#[uzu_test]
fn kv_page_layout_unified_256kb_offsets_and_utilization() {
    let cases = [
        (256, KVQuantFormat::Nvfp4, 908u32, 0usize, 116_224usize, 232_448usize, 246_976usize, 261_504usize),
        (256, KVQuantFormat::Nvfp4Wht, 908, 0, 116_224, 232_448, 246_976, 261_504),
        (
            256,
            KVQuantFormat::AsymmetricWht {
                k_bits: 8,
                v_bits: 4,
            },
            672,
            0,
            172_032,
            258_048,
            259_392,
            262_080,
        ),
        (
            256,
            KVQuantFormat::AsymmetricWht {
                k_bits: 8,
                v_bits: 3,
            },
            732,
            0,
            187_392,
            257_664,
            259_136,
            262_064,
        ),
        (256, KVQuantFormat::Int8Wht, 508, 0, 130_048, 260_096, 261_120, 262_136),
        (128, KVQuantFormat::Nvfp4, 1_820, 0, 116_480, 232_960, 247_520, 262_080),
        (128, KVQuantFormat::Nvfp4Wht, 1_820, 0, 116_480, 232_960, 247_520, 262_080),
        (
            128,
            KVQuantFormat::AsymmetricWht {
                k_bits: 8,
                v_bits: 4,
            },
            1_320,
            0,
            168_960,
            253_440,
            256_080,
            261_360,
        ),
        (
            128,
            KVQuantFormat::AsymmetricWht {
                k_bits: 8,
                v_bits: 3,
            },
            1_440,
            0,
            184_320,
            253_440,
            256_320,
            262_080,
        ),
        (128, KVQuantFormat::Int8Wht, 1_008, 0, 129_024, 258_048, 260_064, 262_080),
    ];

    for (head_dim, format, tpp, k_off, v_off, ks_off, vs_off, used) in cases {
        let layout = PageBlockedHeadMajorLayout::new(head_dim, 2, 1, format, None);
        let u = layout.unified_page_offsets();
        assert_eq!(u.tokens_per_page, tpp, "D={head_dim} {format:?} tpp");
        assert_eq!(u.tokens_per_page % QSA_BLOCK_TOKENS, 0, "D={head_dim} {format:?} multiple of 4");
        assert_eq!(u.k_code_off, k_off, "D={head_dim} {format:?} k_code_off");
        assert_eq!(u.v_code_off, v_off, "D={head_dim} {format:?} v_code_off");
        assert_eq!(u.k_scale_off, ks_off, "D={head_dim} {format:?} k_scale_off");
        assert_eq!(u.v_scale_off, vs_off, "D={head_dim} {format:?} v_scale_off");
        assert_eq!(u.used_bytes, used, "D={head_dim} {format:?} used_bytes");
        assert!(u.used_bytes <= SPARSE_PAGE_BYTES);
        assert_eq!(u.k_code_off % PAGE_REGION_ALIGN, 0);
        assert_eq!(u.v_code_off % PAGE_REGION_ALIGN, 0);
        assert_eq!(u.k_scale_off % PAGE_REGION_ALIGN, 0);
        assert_eq!(u.v_scale_off % PAGE_REGION_ALIGN, 0);
    }
}
