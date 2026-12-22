use uzu_engine_macros::uzu_test;

use super::{
    BATTERY_MIN_TOKENS_DEFAULT, BatteryRouting, PrefillDevice, RouteReason, SIDECAR_ANE_ON_BATTERY_ENV,
    SIDECAR_BATTERY_MIN_TOKENS_ENV, SidecarRoutingMode, choose_sidecar_prefill_device,
    choose_sidecar_prefill_device_with_battery, parse_battery_routing, parse_sidecar_routing, set_sidecar_routing_mode,
    sidecar_routing_mode,
};

#[uzu_test]
fn parser_defaults_to_static_when_unset_or_blank() {
    assert_eq!(parse_sidecar_routing(None), (SidecarRoutingMode::Static, None));
    assert_eq!(parse_sidecar_routing(Some("")), (SidecarRoutingMode::Static, None));
    assert_eq!(parse_sidecar_routing(Some("   ")), (SidecarRoutingMode::Static, None));
}

#[uzu_test]
fn parser_accepts_static_and_auto_case_insensitively() {
    for raw in ["static", "STATIC", " Static "] {
        assert_eq!(parse_sidecar_routing(Some(raw)), (SidecarRoutingMode::Static, None), "{raw}");
    }
    for raw in ["auto", "AUTO", " Auto\n"] {
        assert_eq!(parse_sidecar_routing(Some(raw)), (SidecarRoutingMode::Auto, None), "{raw}");
    }
}

#[uzu_test]
fn parser_warns_and_uses_static_for_unknown_values() {
    for raw in ["fast", "1", "autos", "on"] {
        let (mode, warning) = parse_sidecar_routing(Some(raw));
        assert_eq!(mode, SidecarRoutingMode::Static, "{raw}");
        let warning = warning.expect("warning for unknown value");
        assert!(warning.contains("UZU_SIDECAR_ROUTING") && warning.contains(raw), "{warning}");
    }
}

#[uzu_test]
fn default_mode_is_static() {
    assert_eq!(SidecarRoutingMode::default(), SidecarRoutingMode::Static);
}

#[uzu_test]
fn static_mode_uses_ane_whenever_eligible() {
    use PrefillDevice::*;
    let m = SidecarRoutingMode::Static;
    assert_eq!(choose_sidecar_prefill_device(m, true, false), Ane);
    assert_eq!(choose_sidecar_prefill_device(m, true, true), Ane);
    assert_eq!(choose_sidecar_prefill_device(m, false, false), Metal);
    assert_eq!(choose_sidecar_prefill_device(m, false, true), Metal);
}

#[uzu_test]
fn auto_mode_uses_ane_only_when_eligible_and_coder_active() {
    use PrefillDevice::*;
    let m = SidecarRoutingMode::Auto;
    assert_eq!(choose_sidecar_prefill_device(m, true, true), Ane);
    assert_eq!(choose_sidecar_prefill_device(m, true, false), Metal);
    assert_eq!(choose_sidecar_prefill_device(m, false, true), Metal);
    assert_eq!(choose_sidecar_prefill_device(m, false, false), Metal);
}

// Single test touching the process-wide static, so it cannot race with itself.
#[uzu_test]
fn setter_overrides_and_getter_reflects() {
    set_sidecar_routing_mode(SidecarRoutingMode::Auto);
    assert_eq!(sidecar_routing_mode(), SidecarRoutingMode::Auto);
    set_sidecar_routing_mode(SidecarRoutingMode::Static);
    assert_eq!(sidecar_routing_mode(), SidecarRoutingMode::Static);
}

// ---- opt-in battery rule for `auto` routing ------------------------------------------------------------

const ON: BatteryRouting = BatteryRouting {
    enabled: true,
    min_tokens: 2048,
};
const OFF: BatteryRouting = BatteryRouting {
    enabled: false,
    min_tokens: 2048,
};

#[uzu_test]
fn battery_parser_is_off_by_default_with_measured_minimum() {
    assert_eq!(BATTERY_MIN_TOKENS_DEFAULT, 2048);
    let (cfg, warnings) = parse_battery_routing(None, None);
    assert_eq!(cfg, OFF);
    assert!(warnings.is_empty());
    for raw in ["", " ", "0", "false", "off", "no", "OFF"] {
        assert_eq!(parse_battery_routing(Some(raw), None), (OFF, vec![]), "{raw:?}");
    }
    for raw in ["1", "true", "on", "yes", " TRUE "] {
        assert_eq!(parse_battery_routing(Some(raw), None), (ON, vec![]), "{raw:?}");
    }
}

#[uzu_test]
fn battery_parser_reads_minimum_and_warns_on_bad_values() {
    let (cfg, w) = parse_battery_routing(Some("1"), Some(" 512 "));
    assert_eq!(
        cfg,
        BatteryRouting {
            enabled: true,
            min_tokens: 512
        }
    );
    assert!(w.is_empty());
    let (cfg, w) = parse_battery_routing(Some("1"), Some("0"));
    assert_eq!(cfg.min_tokens, 0, "0 means no minimum");
    assert!(w.is_empty());
    let (cfg, w) = parse_battery_routing(Some("maybe"), Some("lots"));
    assert_eq!(cfg, OFF);
    assert_eq!(w.len(), 2, "{w:?}");
    assert!(w[0].contains(SIDECAR_ANE_ON_BATTERY_ENV) && w[0].contains("maybe"), "{}", w[0]);
    assert!(w[1].contains(SIDECAR_BATTERY_MIN_TOKENS_ENV) && w[1].contains("lots"), "{}", w[1]);
}

#[uzu_test]
fn battery_rule_changes_only_auto_idle_on_battery_above_minimum() {
    use PrefillDevice::*;
    use RouteReason::*;
    let auto = SidecarRoutingMode::Auto;
    let choose = |mode, eligible, coder, cfg, battery, tokens| {
        choose_sidecar_prefill_device_with_battery(mode, eligible, coder, cfg, battery, tokens)
    };
    // The one new cell: auto, eligible, coder idle, on battery, long enough.
    assert_eq!(choose(auto, true, false, ON, true, 2048), (Ane, OnBattery));
    assert_eq!(choose(auto, true, false, ON, true, 4096), (Ane, OnBattery));
    // Everything else is today's behaviour.
    assert_eq!(choose(auto, true, false, ON, true, 2047), (Metal, BelowBatteryMinimum));
    assert_eq!(choose(auto, true, false, ON, false, 4096), (Metal, GpuIdle));
    assert_eq!(choose(auto, true, false, OFF, true, 4096), (Metal, GpuIdle));
    assert_eq!(choose(auto, true, true, ON, true, 64), (Ane, CoderActive));
    assert_eq!(choose(auto, true, true, OFF, false, 64), (Ane, CoderActive));
    assert_eq!(choose(auto, false, false, ON, true, 4096), (Metal, NotEligible));
    assert_eq!(choose(auto, false, true, ON, true, 4096), (Metal, NotEligible));
    let stat = SidecarRoutingMode::Static;
    assert_eq!(choose(stat, true, false, ON, true, 64), (Ane, Static));
    assert_eq!(choose(stat, true, false, OFF, false, 64), (Ane, Static));
    assert_eq!(choose(stat, false, false, ON, true, 4096), (Metal, NotEligible));
}

#[uzu_test]
fn battery_rule_off_matches_the_existing_decision_everywhere() {
    for mode in [SidecarRoutingMode::Static, SidecarRoutingMode::Auto] {
        for eligible in [false, true] {
            for coder in [false, true] {
                for on_battery in [false, true] {
                    let (device, _) =
                        choose_sidecar_prefill_device_with_battery(mode, eligible, coder, OFF, on_battery, 4096);
                    assert_eq!(
                        device,
                        choose_sidecar_prefill_device(mode, eligible, coder),
                        "{mode:?} {eligible} {coder}"
                    );
                }
            }
        }
    }
}

#[uzu_test]
fn route_reasons_render_log_text() {
    assert_eq!(RouteReason::GpuIdle.describe(), "GPU idle (auto routing)");
    assert_eq!(RouteReason::OnBattery.describe(), "on battery (auto routing)");
    assert!(RouteReason::BelowBatteryMinimum.describe().contains("below"));
}
