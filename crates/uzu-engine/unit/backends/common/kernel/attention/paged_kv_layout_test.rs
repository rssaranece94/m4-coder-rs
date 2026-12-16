use uzu_engine_macros::uzu_test;

use crate::backends::common::kernel::kv_page_layout::{KVQuantFormat, PageBlockedHeadMajorLayout};

#[uzu_test]
fn kv_page_layout_mode_coverage_and_footprints() {
    assert_eq!(KVQuantFormat::Nvfp4.metal_kv_mode(), Some(0));
    assert_eq!(KVQuantFormat::Int8Wht.metal_kv_mode(), Some(3));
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
