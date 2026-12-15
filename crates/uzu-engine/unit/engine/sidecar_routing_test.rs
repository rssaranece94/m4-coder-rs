use uzu_engine_macros::uzu_test;

use super::{
    PrefillDevice, SidecarRoutingMode, choose_sidecar_prefill_device, parse_sidecar_routing,
    set_sidecar_routing_mode, sidecar_routing_mode,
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
