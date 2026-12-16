use super::*;
use crate::server::chat_tool_calls::tool_parameter_types;

fn tools() -> Vec<OaiTool> {
    serde_json::from_value(serde_json::json!([
        {"type": "function", "function": {"name": "write_file", "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
                "mode": {"type": "integer"},
                "overwrite": {"type": "boolean"}
            },
            "required": ["path", "content"],
            "additionalProperties": false
        }}},
        {"type": "function", "function": {"name": "ping"}}
    ]))
    .unwrap()
}

fn recovery() -> ToolRecovery {
    let tools = tools();
    let refs: Vec<&OaiTool> = tools.iter().collect();
    ToolRecovery::new(&refs, tool_parameter_types(Some(&tools)))
}

fn candidate(
    raw: &str,
    trailing: bool,
) -> String {
    let mut object = serde_json::json!({"arguments": {}, "raw": raw});
    if trailing {
        object["trailing"] = serde_json::json!(true);
    }
    object.to_string()
}

const INVOKE: &str = "function_calls>\n<invoke name=\"write_file\">\n<parameter name=\"path\">a.txt</parameter>\n<parameter name=\"content\">hello\nworld</parameter>\n</invoke>\n</function_calls>";

fn args(call: &ToolCall) -> serde_json::Value {
    serde_json::from_str(&call.arguments.json).unwrap()
}

#[test]
fn drifted_invoke_in_a_tool_call_candidate_is_recovered() {
    let recovered = recovery().recover("Saving it.", &[candidate(&format!("\n{INVOKE}\n"), false)]).unwrap();
    assert_eq!(recovered.text, "Saving it.");
    assert_eq!(recovered.calls.len(), 1);
    assert_eq!(recovered.calls[0].name, "write_file");
    assert!(recovered.calls[0].identifier.is_some());
    assert_eq!(args(&recovered.calls[0]), serde_json::json!({"path": "a.txt", "content": "hello\nworld"}));
}

#[test]
fn drifted_invoke_ending_the_text_is_recovered_and_cut_from_it() {
    let text = format!("Saving it now.\n\n{INVOKE}\n");
    let recovered = recovery().recover(&text, &[]).unwrap();
    assert_eq!(recovered.text, "Saving it now.");
    assert_eq!(recovered.calls[0].name, "write_file");
}

#[test]
fn function_header_without_its_leading_angle_bracket_is_recovered() {
    let body = "function=write_file>\n<parameter=path>\na.txt\n</parameter>\n<parameter=content>\nbody\n</parameter>\n</function>";
    let recovered = recovery().recover("", &[candidate(&format!("\n{body}\n"), false)]).unwrap();
    assert_eq!(args(&recovered.calls[0]), serde_json::json!({"path": "a.txt", "content": "body"}));
    let recovered = recovery().recover(body, &[]).unwrap();
    assert_eq!(recovered.text, "");
}

#[test]
fn function_header_missing_its_closing_bracket_is_recovered() {
    let body = "<function=write_file\n<parameter=path>\na.txt\n</parameter>\n<parameter=content>\nbody\n</parameter>\n</function>";
    let recovered = recovery().recover("", &[candidate(body, false)]).unwrap();
    assert_eq!(recovered.calls[0].name, "write_file");
    assert_eq!(args(&recovered.calls[0])["content"], "body");
}

#[test]
fn non_string_parameters_are_typed_from_the_declared_schema() {
    let body = "function_calls>\n<invoke name=\"write_file\">\n<parameter name=\"path\">a</parameter>\n<parameter name=\"content\">c</parameter>\n<parameter name=\"mode\">420</parameter>\n<parameter name=\"overwrite\">true</parameter>\n</invoke>";
    let recovered = recovery().recover("", &[candidate(body, false)]).unwrap();
    assert_eq!(
        args(&recovered.calls[0]),
        serde_json::json!({"path": "a", "content": "c", "mode": 420, "overwrite": true})
    );
}

fn assert_not_recovered(
    text: &str,
    candidates: &[String],
) {
    assert!(recovery().recover(text, candidates).is_none(), "must stay as it is: {text:?} {candidates:?}");
}

#[test]
fn drifted_call_inside_a_code_fence_is_not_recovered() {
    for fence in ["```", "~~~"] {
        assert_not_recovered(&format!("Example:\n{fence}\n{INVOKE}\n{fence}\n"), &[]);
        assert_not_recovered(&format!("Example:\n{fence}xml\n<a/>\n{fence}\nNow:\n\n{INVOKE}"), &[]);
        assert_not_recovered(&format!("An earlier {fence} fence"), &[candidate(INVOKE, false)]);
    }
}

#[test]
fn drifted_call_after_an_indented_code_block_is_not_recovered() {
    assert_not_recovered(&format!("Example:\n\n    function_calls>\n    foo\n\n{INVOKE}"), &[]);
    assert_not_recovered(&format!("Run:\n\n    {INVOKE}"), &[]);
}

#[test]
fn undeclared_tool_is_not_recovered() {
    let body = INVOKE.replace("write_file", "delete_everything");
    assert_not_recovered(&body, &[]);
    assert_not_recovered("", &[candidate(&body, false)]);
}

#[test]
fn schema_invalid_arguments_are_not_recovered() {
    // required `content` missing
    assert_not_recovered(
        "",
        &[candidate(
            "function_calls>\n<invoke name=\"write_file\">\n<parameter name=\"path\">a</parameter>\n</invoke>",
            false,
        )],
    );
    // undeclared extra parameter with additionalProperties false
    assert_not_recovered(
        "",
        &[candidate(
            "function_calls>\n<invoke name=\"write_file\">\n<parameter name=\"path\">a</parameter>\n<parameter name=\"content\">c</parameter>\n<parameter name=\"extra\">x</parameter>\n</invoke>",
            false,
        )],
    );
    // wrong type: `mode` must be an integer
    for value in ["rw", "4.5", "42abc", "0o17", "NaN", ""] {
        let body = format!(
            "function_calls>\n<invoke name=\"write_file\">\n<parameter name=\"path\">a</parameter>\n<parameter name=\"content\">c</parameter>\n<parameter name=\"mode\">{value}</parameter>\n</invoke>"
        );
        assert_not_recovered("", &[candidate(&body, false)]);
    }
    // Python-style boolean is not complete JSON
    let body = "function_calls>\n<invoke name=\"write_file\">\n<parameter name=\"path\">a</parameter>\n<parameter name=\"content\">c</parameter>\n<parameter name=\"overwrite\">True</parameter>\n</invoke>";
    assert_not_recovered("", &[candidate(body, false)]);
}

#[test]
fn duplicate_parameters_are_not_recovered() {
    let body = "function_calls>\n<invoke name=\"write_file\">\n<parameter name=\"path\">a</parameter>\n<parameter name=\"path\">b</parameter>\n<parameter name=\"content\">c</parameter>\n</invoke>";
    assert_not_recovered("", &[candidate(body, false)]);
}

#[test]
fn drifted_call_that_is_not_the_last_thing_is_not_recovered() {
    assert_not_recovered("", &[candidate(INVOKE, true)]);
    assert_not_recovered(&format!("{INVOKE}\n\nAnd that is it."), &[]);
    assert_not_recovered(&format!("{INVOKE}\n{INVOKE}"), &[]);
    assert_not_recovered("", &[candidate(INVOKE, false), candidate(INVOKE, false)]);
    // trailing text inside the group body
    assert_not_recovered("", &[candidate(&format!("{INVOKE}\nthanks"), false)]);
}

#[test]
fn quoted_look_alikes_in_prose_are_not_recovered() {
    assert_not_recovered("Use function_calls> with an <invoke name=\"write_file\"> element.", &[]);
    assert_not_recovered("The word function=x> is not at a line start: say function=write_file>", &[]);
}

#[test]
fn wrapped_batches_recover_all_calls_or_none() {
    let two = "function_calls>\n<invoke name=\"ping\">\n</invoke>\n<invoke name=\"write_file\">\n<parameter name=\"path\">a</parameter>\n<parameter name=\"content\">c</parameter>\n</invoke>\n</function_calls>";
    let recovered = recovery().recover("", &[candidate(two, false)]).unwrap();
    assert_eq!(recovered.calls.iter().map(|call| call.name.as_str()).collect::<Vec<_>>(), ["ping", "write_file"]);
    let bad = two.replace("<parameter name=\"content\">c</parameter>", "");
    assert_not_recovered("", &[candidate(&bad, false)]);
}

#[test]
fn hold_boundary_withholds_only_a_possible_drifted_call() {
    assert_eq!(hold_boundary("plain words"), "plain words".len());
    assert_eq!(hold_boundary("see xfunction_calls> now"), "see xfunction_calls> now".len());
    assert_eq!(hold_boundary("see function_calls> now"), "see ".len());
    assert_eq!(hold_boundary("saving.\n\nfunction_calls>\n<invoke"), "saving.\n\n".len());
    assert_eq!(hold_boundary("saving.\n<invoke name=\"x\">"), "saving.\n".len());
    assert_eq!(hold_boundary("saving.\nfunc"), "saving.\n".len());
    assert_eq!(hold_boundary("saving.\nfunction_calls"), "saving.\n".len());
    assert_eq!(hold_boundary("saving it"), "saving it".len());
    assert_eq!(hold_boundary("a <inv"), "a ".len());
    assert_eq!(hold_boundary("f"), 0);
}

#[test]
fn recovery_without_declared_tools_recovers_nothing() {
    let none = ToolRecovery::new(&[], ToolParameterTypes::default());
    assert!(none.recover(INVOKE, &[]).is_none());
}
