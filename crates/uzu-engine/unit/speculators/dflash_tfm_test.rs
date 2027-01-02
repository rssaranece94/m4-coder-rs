use uzu_engine_macros::uzu_test;

use super::{
    DFlashTfmTreeConstructionMethod, DFlashTfmTreeShape, SamplingMethod, draft_noise_scale,
    validate_candidate_selector_bounds, validate_candidate_selector_vocab, validate_shape_bounds,
    validate_shape_components, validate_tree_shape,
};

fn weaver_shape(construction_method: &str) -> DFlashTfmTreeShape {
    serde_json::from_str(&format!(
        r#"{{"tree_budget":16,"max_tree_depth":16,"dflash_depth_override":null,"construction_method":{construction_method}}}"#
    ))
    .unwrap()
}

/// A shape without `prune_sigma` prunes with noise scale 1.5, `null` turns the noise off, and a number is the scale
/// itself, 0 included: parsing does not reinterpret it, the shape check rejects it.
#[uzu_test]
fn weaver_shape_prune_sigma_is_optional() {
    let weaver = |prune_sigma| DFlashTfmTreeConstructionMethod::Weaver {
        rounds: 16,
        expand_per_round: 4,
        expand_width: 4,
        prune_sigma,
    };
    let method = |prune_sigma: &str| {
        format!(r#"{{"type":"Weaver","rounds":16,"expand_per_round":4,"expand_width":4{prune_sigma}}}"#)
    };
    for (field, expected) in [
        ("", Some(1.5)),
        (r#","prune_sigma":null"#, None),
        (r#","prune_sigma":1.5"#, Some(1.5)),
        (r#","prune_sigma":2"#, Some(2.0)),
        (r#","prune_sigma":0"#, Some(0.0)),
    ] {
        assert_eq!(weaver_shape(&method(field)).construction_method, weaver(expected), "{field:?}");
    }
}

/// A shape written back to JSON reads as the same shape, with the noise on or off.
#[uzu_test]
fn weaver_shape_prune_sigma_round_trips() {
    for prune_sigma in [Some(1.5), Some(2.0), None] {
        let shape = DFlashTfmTreeShape {
            tree_budget: 16,
            max_tree_depth: 16,
            dflash_depth_override: None,
            construction_method: DFlashTfmTreeConstructionMethod::Weaver {
                rounds: 16,
                expand_per_round: 4,
                expand_width: 4,
                prune_sigma,
            },
        };
        let json = serde_json::to_string(&shape).unwrap();
        assert_eq!(serde_json::from_str::<DFlashTfmTreeShape>(&json).unwrap(), shape, "{json}");
    }
}

#[uzu_test]
fn wp6_dflash_candidate_selector_bounds_reject_oversized_buffers() {
    assert!(validate_candidate_selector_bounds(513, 32).is_err());
    assert!(validate_candidate_selector_bounds(512, 33).is_err());
    assert!(validate_candidate_selector_bounds(512, 32).is_ok());
}

fn shape_with(
    tree_budget: u32,
    construction_method: DFlashTfmTreeConstructionMethod,
) -> DFlashTfmTreeShape {
    DFlashTfmTreeShape {
        tree_budget,
        max_tree_depth: 4,
        dflash_depth_override: None,
        construction_method,
    }
}

#[uzu_test]
fn tree_shape_validation_rejects_tiny_budgets_instead_of_panicking() {
    for budget in [0, 1] {
        assert!(validate_tree_shape(&shape_with(budget, DFlashTfmTreeConstructionMethod::Argmax)).is_err());
    }
    assert!(validate_tree_shape(&shape_with(2, DFlashTfmTreeConstructionMethod::Argmax)).is_ok());
}

#[uzu_test]
fn weaver_shape_requires_weaver_weights() {
    let weaver = DFlashTfmTreeConstructionMethod::Weaver {
        rounds: 4,
        expand_per_round: 2,
        expand_width: 2,
        prune_sigma: None,
    };
    assert!(validate_shape_components(&shape_with(8, weaver.clone()), false).is_err());
    assert!(validate_shape_components(&shape_with(8, weaver), true).is_ok());
    assert!(validate_shape_components(&shape_with(8, DFlashTfmTreeConstructionMethod::Argmax), false).is_ok());
}

#[uzu_test]
fn candidate_selector_requires_positive_rank_top_k_and_matching_vocab() {
    assert!(validate_candidate_selector_bounds(0, 4).is_err());
    assert!(validate_candidate_selector_bounds(8, 0).is_err());
    assert!(validate_candidate_selector_bounds(8, 4).is_ok());
    assert!(validate_candidate_selector_vocab(100, 101).is_err());
    assert!(validate_candidate_selector_vocab(100, 100).is_ok());
}

#[uzu_test]
fn shape_bounds_fail_at_load_not_first_decode() {
    let weaver = |max_tree_depth| DFlashTfmTreeShape {
        tree_budget: 8,
        max_tree_depth,
        dflash_depth_override: None,
        construction_method: DFlashTfmTreeConstructionMethod::Weaver {
            rounds: 4,
            expand_per_round: 2,
            expand_width: 2,
            prune_sigma: None,
        },
    };
    // block size 8, weaver of 5 edges: depth must be in 2..=6 and fit the 8 draft rows.
    assert_eq!(validate_shape_bounds(&weaver(4), 8, Some(5)), Ok(8));
    assert!(validate_shape_bounds(&weaver(1), 8, Some(5)).is_err());
    assert!(validate_shape_bounds(&weaver(7), 8, Some(5)).is_err());
    assert!(validate_shape_bounds(&weaver(9), 8, Some(8)).is_err());
    assert!(validate_shape_bounds(&weaver(4), 8, None).is_err());

    let mut argmax = shape_with(9, DFlashTfmTreeConstructionMethod::Argmax);
    assert!(validate_shape_bounds(&argmax, 8, None).is_err());
    argmax.tree_budget = 8;
    assert_eq!(validate_shape_bounds(&argmax, 8, None), Ok(8));
    argmax.dflash_depth_override = Some(9);
    assert!(validate_shape_bounds(&argmax, 8, None).is_err());
    argmax.dflash_depth_override = Some(1);
    assert!(validate_shape_bounds(&argmax, 8, None).is_err());
}

fn argmax_shape(tree_budget: u32) -> DFlashTfmTreeShape {
    DFlashTfmTreeShape {
        tree_budget,
        max_tree_depth: tree_budget,
        dflash_depth_override: None,
        construction_method: DFlashTfmTreeConstructionMethod::Argmax,
    }
}

#[uzu_test]
fn depth_budget_ladder_halves_down_from_full() {
    use super::depth_budget_ladder;
    // Ascending: [full/4, full/2, full].
    assert_eq!(depth_budget_ladder(&argmax_shape(16), 16, None), vec![4, 8, 16]);
    assert_eq!(depth_budget_ladder(&argmax_shape(8), 16, None), vec![2, 4, 8]);
}

#[uzu_test]
fn depth_budget_ladder_dedupes_and_clamps() {
    use super::depth_budget_ladder;
    // full/4 = 0 clamps to 2, full/2 = 1 clamps to 2: they dedupe into a single level below full.
    assert_eq!(depth_budget_ladder(&argmax_shape(4), 16, None), vec![2, 4]);
    assert_eq!(depth_budget_ladder(&argmax_shape(2), 16, None), vec![2]);
}

#[uzu_test]
fn depth_budget_ladder_drops_levels_the_shape_rejects() {
    use super::depth_budget_ladder;
    let weaver = DFlashTfmTreeShape {
        tree_budget: 32,
        max_tree_depth: 6,
        dflash_depth_override: None,
        construction_method: DFlashTfmTreeConstructionMethod::Weaver {
            rounds: 6,
            expand_per_round: 4,
            expand_width: 4,
            prune_sigma: None,
        },
    };
    // Levels 8 and 16 keep depth 6 valid; the full level is always kept.
    assert_eq!(depth_budget_ladder(&weaver, 16, Some(16)), vec![8, 16, 32]);
    // An invalid full shape yields no ladder levels beyond the full budget itself.
    let mut too_deep = weaver.clone();
    too_deep.max_tree_depth = 40;
    assert_eq!(depth_budget_ladder(&too_deep, 16, Some(16)), vec![32]);
}

#[uzu_test]
fn depth_budget_ladder_m4_cap_spaces_arms_evenly() {
    use super::depth_budget_ladder_capped;

    assert_eq!(depth_budget_ladder_capped(&argmax_shape(16), 16, None, Some(8)), vec![2, 4, 6, 8]);
    assert_eq!(depth_budget_ladder_capped(&argmax_shape(32), 16, None, Some(8)), vec![2, 4, 6, 8]);
    assert_eq!(depth_budget_ladder_capped(&argmax_shape(16), 16, None, Some(6)), vec![2, 4, 6]);
    assert_eq!(depth_budget_ladder_capped(&argmax_shape(16), 16, None, Some(0)), vec![4, 8, 16]);
    assert_eq!(depth_budget_ladder_capped(&argmax_shape(16), 16, None, None), vec![4, 8, 16]);
}

/// The draft sees the noise of the target's sampler: scaled by the temperature, 1 if there is none, and no noise for a
/// greedy target.
#[uzu_test]
fn draft_noise_follows_the_target_sampler() {
    let stochastic = |temperature| SamplingMethod::Stochastic {
        temperature,
        top_k: None,
        top_p: None,
        min_p: None,
        repetition_penalty: None,
        suffix_repetition_length: None,
        presence_penalty: None,
        frequency_penalty: None,
    };
    assert_eq!(draft_noise_scale(&SamplingMethod::GREEDY), 0.0);
    assert_eq!(draft_noise_scale(&stochastic(Some(0.6))), 0.6);
    assert_eq!(draft_noise_scale(&stochastic(None)), 1.0);
}
