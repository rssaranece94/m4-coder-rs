use super::*;
use crate::common::thinking::ReasoningEffortSet;

fn request(json: &str) -> ChatCompletionRequest {
    serde_json::from_str(json).expect("valid request json")
}

fn reply_config(json: &str) -> ChatReplyConfig {
    build_reply_config(&request(json)).expect("valid reply config")
}

#[test]
fn response_format_maps_to_grammar() {
    assert!(reply_config(r#"{"messages":[]}"#).grammar.is_none());
    assert!(reply_config(r#"{"messages":[],"response_format":{"type":"text"}}"#).grammar.is_none());

    assert_eq!(
        reply_config(r#"{"messages":[],"response_format":{"type":"json_object"}}"#).grammar,
        Some(Grammar::JsonAny {})
    );
}

#[test]
fn seed_maps_to_reply_sampling_seed() {
    assert_eq!(reply_config(r#"{"messages":[]}"#).sampling_seed, SamplingSeed::Default {});
    assert_eq!(
        reply_config(r#"{"messages":[],"seed":42}"#).sampling_seed,
        SamplingSeed::Custom {
            seed: 42
        }
    );
    assert_eq!(
        reply_config(r#"{"messages":[],"seed":-7}"#).sampling_seed,
        SamplingSeed::Custom {
            seed: -7
        }
    );
    // A seed alone gets the same explicit API sampling defaults as an unseeded request.
    assert_eq!(
        reply_config(r#"{"messages":[],"seed":42}"#).sampling_policy,
        uzu::types::basic::SamplingPolicy::Custom {
            method: SamplingMethod::Stochastic {
                temperature: Some(0.7),
                top_k: None,
                top_p: Some(0.95),
                min_p: None,
                repetition_penalty: None,
                suffix_repetition_length: None,
                presence_penalty: None,
                frequency_penalty: None,
            },
        }
    );
}

#[test]
fn seed_must_be_an_integer() {
    assert!(serde_json::from_str::<ChatCompletionRequest>(r#"{"messages":[],"seed":1.5}"#).is_err());
    assert!(serde_json::from_str::<ChatCompletionRequest>(r#"{"messages":[],"seed":"42"}"#).is_err());
}

#[test]
fn response_format_unrecognized_is_invalid() {
    let error = build_reply_config(&request(r#"{"messages":[],"response_format":{"type":"totally-bogus"}}"#))
        .expect_err("unrecognized response_format should be rejected");
    assert!(
        matches!(error, ResponseFormatError::InvalidResponseFormat(_)),
        "expected InvalidResponseFormat, got {error:?}"
    );
}

#[test]
fn response_format_json_schema_maps_to_grammar() {
    let config = reply_config(
        r#"{"messages":[],"response_format":{"type":"json_schema","json_schema":{"name":"person","schema":{"type":"object"}}}}"#,
    );
    assert_eq!(
        config.grammar,
        Some(Grammar::JsonSchema {
            schema: r#"{"type":"object"}"#.to_string(),
        })
    );
}

#[test]
fn response_format_json_schema_rejects_invalid_schema() {
    let error = build_reply_config(&request(
        r#"{"messages":[],"response_format":{"type":"json_schema","json_schema":{"schema":{"type":"not-a-json-schema-type"}}}}"#,
    ))
    .expect_err("an invalid JSON Schema should be rejected");
    assert!(matches!(error, ResponseFormatError::InvalidJsonSchema(_)), "expected InvalidJsonSchema, got {error:?}");
    assert_eq!(error.code(), "invalid_json_schema");
}

#[test]
fn response_format_validation_errors_are_request_errors() {
    let error = ResponseFormatError::InvalidResponseFormat("unknown type".to_string());
    match invalid_request_response("response_format", error.code(), error.message()) {
        ChatCompletionResult::Error(_) => {},
        ChatCompletionResult::Json(_, _) | ChatCompletionResult::Stream(_) => {
            panic!("response_format validation errors should be request errors")
        },
    }
}

#[test]
fn malformed_response_format_passes_json_extraction() {
    for body in [
        r#"{"messages":[],"response_format":{"type":"totally-bogus"}}"#,
        r#"{"messages":[],"response_format":"not-even-an-object"}"#,
    ] {
        serde_json::from_str::<ChatCompletionRequest>(body)
            .unwrap_or_else(|error| panic!("expected {body} to pass extraction, got {error}"));
    }
}

fn any_levels() -> ThinkingSupport {
    ThinkingSupport::Levels {
        effort: ReasoningEffort::Default,
        supported: ReasoningEffortSet::ALL,
    }
}

#[test]
fn sidecar_defaults_to_disabled_thinking_and_zero_budget() {
    let req = request(r#"{"messages":[]}"#);
    let messages = build_messages_with_default_effort(&req, any_levels(), Some(ReasoningEffort::Disabled))
        .expect("default sidecar request is valid");
    assert_eq!(messages[0].reasoning_effort(), Some(ReasoningEffort::Disabled));
    let config = build_reply_config_with_budget(&req, any_levels(), Some(ReasoningEffort::Disabled), Some(0))
        .expect("reply config is valid");
    assert_eq!(config.max_thinking_tokens, Some(0));
}

#[test]
fn sidecar_explicit_thinking_overrides_disabled_default() {
    for (body, support) in [
        (r#"{"messages":[{"role":"user","content":"hi"}],"enable_thinking":true}"#, ThinkingSupport::Toggle(false)),
        (r#"{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"low"}"#, any_levels()),
        (r#"{"messages":[{"role":"user","content":"hi"}],"max_thinking_tokens":12}"#, ThinkingSupport::Toggle(false)),
    ] {
        let req = request(body);
        let messages = build_messages_with_default_effort(&req, support, Some(ReasoningEffort::Disabled))
            .expect("explicit thinking override is valid");
        assert!(messages.iter().all(|message| message.reasoning_effort() != Some(ReasoningEffort::Disabled)), "{body}");
        let config = build_reply_config_with_budget(&req, support, Some(ReasoningEffort::Disabled), Some(0))
            .expect("reply config is valid");
        assert!(config.max_thinking_tokens.unwrap_or(0) > 0, "{body}");
    }
}

#[test]
fn qwen_route_default_efforts_remain_unchanged() {
    let req = request(r#"{"messages":[]}"#);
    for (effort, budget) in
        [(ReasoningEffort::Low, 1024), (ReasoningEffort::High, 6144), (ReasoningEffort::XHigh, 16384)]
    {
        let messages =
            build_messages_with_default_effort(&req, any_levels(), Some(effort)).expect("qwen route request is valid");
        assert_eq!(messages[0].reasoning_effort(), Some(effort));
        let config = build_reply_config_with_budget(&req, any_levels(), Some(effort), Some(budget))
            .expect("reply config is valid");
        assert_eq!(config.max_thinking_tokens, Some(budget));
    }
}

fn messages_with_support(
    json: &str,
    thinking_support: ThinkingSupport,
) -> Vec<ChatMessage> {
    build_messages(&request(json), thinking_support).expect("valid request")
}

#[test]
fn reasoning_effort_prepends_system_message_for_levels_model() {
    use uzu::types::session::chat::ChatMessageList;

    let messages = messages_with_support(
        r#"{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"high"}"#,
        any_levels(),
    );
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0].reasoning_effort(), Some(ReasoningEffort::High));
    assert_eq!(messages.reasoning_effort(), Some(ReasoningEffort::High));
}

#[test]
fn reasoning_effort_merges_into_leading_system_message() {
    let messages = messages_with_support(
        r#"{"messages":[{"role":"system","content":"be brief"},{"role":"user","content":"hi"}],"reasoning_effort":"high"}"#,
        any_levels(),
    );
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0].role, ChatRole::System {});
    assert_eq!(messages[0].reasoning_effort(), Some(ReasoningEffort::High));
    assert_eq!(messages[0].text().as_deref(), Some("be brief"));
}

#[test]
fn developer_message_becomes_system_message() {
    let request = request(r#"{"messages":[{"role":"developer","content":"be brief"},{"role":"user","content":"hi"}]}"#);
    assert_eq!(
        to_chat_messages(&request.messages),
        vec![ChatMessage::system().with_text("be brief".to_string()), ChatMessage::user().with_text("hi".to_string())]
    );
}

#[test]
fn consecutive_system_messages_merge_into_one_text_block() {
    let request = request(
        r#"{"messages":[
            {"role":"system","content":"be brief"},
            {"role":"developer","content":"answer in uppercase"},
            {"role":"system","content":""},
            {"role":"user","content":"hi"},
            {"role":"system","content":"late"}
        ]}"#,
    );
    assert_eq!(
        to_chat_messages(&request.messages),
        vec![
            ChatMessage::system().with_text("be brief\n\nanswer in uppercase".to_string()),
            ChatMessage::user().with_text("hi".to_string()),
            ChatMessage::system().with_text("late".to_string()),
        ]
    );
}

#[test]
fn developer_instructions_precede_tools_and_carry_reasoning_effort() {
    let messages = messages_with_support(
        r#"{
            "messages":[{"role":"developer","content":"be brief"},{"role":"user","content":"hi"}],
            "tools":[{"type":"function","function":{"name":"get_time","parameters":{"type":"object","properties":{}}}}],
            "reasoning_effort":"high"
        }"#,
        any_levels(),
    );
    let roles = messages.iter().map(|message| message.role.clone()).collect::<Vec<_>>();
    assert_eq!(roles, [ChatRole::System {}, ChatRole::Developer {}, ChatRole::User {}]);
    assert_eq!(messages[0].text().as_deref(), Some("be brief"));
    assert_eq!(messages[0].reasoning_effort(), Some(ReasoningEffort::High));
    assert_eq!(messages[1].text(), None);
    assert_eq!(messages[1].tool_namespaces().len(), 1);
}

#[test]
fn reasoning_effort_default_emits_no_system_message() {
    for body in [
        r#"{"messages":[{"role":"user","content":"hi"}]}"#,
        r#"{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"default"}"#,
    ] {
        let messages = messages_with_support(body, any_levels());
        assert_eq!(messages.len(), 1);
        assert!(messages.iter().all(|message| message.reasoning_effort().is_none()));
    }
}

#[test]
fn reasoning_effort_maps_levels_to_on_off_for_toggle_model() {
    let enabled = messages_with_support(r#"{"messages":[],"reasoning_effort":"low"}"#, ThinkingSupport::Toggle(true));
    assert_eq!(enabled[0].reasoning_effort(), Some(ReasoningEffort::Default));

    let disabled =
        messages_with_support(r#"{"messages":[],"reasoning_effort":"disabled"}"#, ThinkingSupport::Toggle(true));
    assert_eq!(disabled[0].reasoning_effort(), Some(ReasoningEffort::Disabled));
}

#[test]
fn reasoning_effort_satisfied_without_system_message_when_model_behavior_already_matches() {
    for (support, body) in [
        (ThinkingSupport::AlwaysOn, r#"{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"high"}"#),
        (
            ThinkingSupport::Unsupported,
            r#"{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"disabled"}"#,
        ),
    ] {
        let messages = messages_with_support(body, support);
        assert_eq!(messages.len(), 1);
        assert!(messages.iter().all(|message| message.reasoning_effort().is_none()));
    }
}

#[test]
fn reasoning_effort_rejected_when_model_cannot_produce_it() {
    for (support, body) in [
        (ThinkingSupport::AlwaysOn, r#"{"messages":[],"reasoning_effort":"disabled"}"#),
        (ThinkingSupport::Unsupported, r#"{"messages":[],"reasoning_effort":"high"}"#),
    ] {
        let error =
            build_messages(&request(body), support).expect_err("unfulfillable reasoning_effort should be rejected");
        assert!(
            matches!(error, MessageBuildError::ReasoningEffort(_)),
            "expected ReasoningEffort error, got {error:?}"
        );
    }
}

#[test]
fn enable_thinking_honored_for_toggle_model() {
    let enabled = messages_with_support(r#"{"messages":[],"enable_thinking":true}"#, ThinkingSupport::Toggle(false));
    assert_eq!(enabled[0].reasoning_effort(), Some(ReasoningEffort::Default));

    let disabled = messages_with_support(
        r#"{"messages":[],"chat_template_kwargs":{"enable_thinking":false}}"#,
        ThinkingSupport::Toggle(true),
    );
    assert_eq!(disabled[0].reasoning_effort(), Some(ReasoningEffort::Disabled));
}

#[test]
fn enable_thinking_honored_for_levels_model() {
    let disabled = messages_with_support(r#"{"messages":[],"enable_thinking":false}"#, any_levels());
    assert_eq!(disabled[0].reasoning_effort(), Some(ReasoningEffort::Disabled));
}

#[test]
fn enable_thinking_rejected_when_model_cannot_produce_it() {
    let error = build_messages(&request(r#"{"messages":[],"enable_thinking":false}"#), ThinkingSupport::AlwaysOn)
        .expect_err("disabling an always-on model should be rejected");
    assert!(matches!(error, MessageBuildError::EnableThinking(_)), "expected EnableThinking error, got {error:?}");

    let error = build_messages(&request(r#"{"messages":[],"enable_thinking":true}"#), ThinkingSupport::Unsupported)
        .expect_err("enabling reasoning on an unsupported model should be rejected");
    assert!(matches!(error, MessageBuildError::EnableThinking(_)), "expected EnableThinking error, got {error:?}");
}

#[test]
fn enable_thinking_rejects_contradictions() {
    for body in [
        r#"{"messages":[],"enable_thinking":true,"chat_template_kwargs":{"enable_thinking":false}}"#,
        r#"{"messages":[],"enable_thinking":false,"reasoning_effort":"high"}"#,
        r#"{"messages":[],"enable_thinking":true,"reasoning_effort":"disabled"}"#,
    ] {
        build_messages(&request(body), any_levels()).expect_err("contradictory thinking requests should be rejected");
    }
}

#[test]
fn enable_thinking_agrees_with_compatible_reasoning_effort() {
    let messages =
        messages_with_support(r#"{"messages":[],"enable_thinking":true,"reasoning_effort":"low"}"#, any_levels());
    assert_eq!(messages[0].reasoning_effort(), Some(ReasoningEffort::Low));
}

#[test]
fn enable_thinking_rejects_malformed_values() {
    for body in [
        r#"{"messages":[],"enable_thinking":"yes"}"#,
        r#"{"messages":[],"chat_template_kwargs":{"enable_thinking":1}}"#,
        r#"{"messages":[],"chat_template_kwargs":"nope"}"#,
    ] {
        build_messages(&request(body), ThinkingSupport::Toggle(true))
            .expect_err("malformed enable_thinking should be rejected");
    }
}

#[test]
fn chat_template_kwargs_ignores_unrelated_keys_and_null() {
    for body in [
        r#"{"messages":[],"chat_template_kwargs":{"some_other_kwarg":42}}"#,
        r#"{"messages":[],"chat_template_kwargs":{"enable_thinking":null}}"#,
        r#"{"messages":[],"enable_thinking":null}"#,
    ] {
        let messages = messages_with_support(body, ThinkingSupport::Toggle(true));
        assert!(messages.iter().all(|message| message.reasoning_effort().is_none()));
    }
}

#[test]
fn malformed_enable_thinking_passes_json_extraction() {
    for body in [r#"{"messages":[],"enable_thinking":"yes"}"#, r#"{"messages":[],"chat_template_kwargs":"nope"}"#] {
        serde_json::from_str::<ChatCompletionRequest>(body)
            .unwrap_or_else(|error| panic!("expected {body} to pass extraction, got {error}"));
    }
}

#[test]
fn reasoning_effort_rejects_unrecognized_values() {
    for body in [r#"{"messages":[],"reasoning_effort":"totally-bogus"}"#, r#"{"messages":[],"reasoning_effort":42}"#] {
        let error = build_messages(&request(body), ThinkingSupport::default())
            .expect_err("bad reasoning_effort should be rejected");
        assert!(
            matches!(error, MessageBuildError::ReasoningEffort(_)),
            "expected ReasoningEffort error, got {error:?}"
        );
        assert_eq!(error.param(), "reasoning_effort");
        assert_eq!(error.code(), "invalid_reasoning_effort");
    }
}

#[test]
fn malformed_reasoning_effort_passes_json_extraction() {
    for body in [r#"{"messages":[],"reasoning_effort":"totally-bogus"}"#, r#"{"messages":[],"reasoning_effort":42}"#] {
        serde_json::from_str::<ChatCompletionRequest>(body)
            .unwrap_or_else(|error| panic!("expected {body} to pass extraction, got {error}"));
    }
}

#[rocket::get("/err")]
fn err_route() -> ChatCompletionResult {
    let error = ResponseFormatError::InvalidResponseFormat("bad".to_string());
    invalid_request_response("response_format", error.code(), error.message())
}

#[test]
fn error_responder_yields_http_400_with_openai_body() {
    let client = rocket::local::blocking::Client::tracked(rocket::build().mount("/", rocket::routes![err_route]))
        .expect("rocket client");
    let response = client.get("/err").dispatch();

    assert_eq!(response.status(), Status::BadRequest);
    let body: serde_json::Value = response.into_json().expect("json error body");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["param"], "response_format");
    assert_eq!(body["error"]["code"], "invalid_response_format");
    assert!(
        body["error"]["message"].as_str().is_some_and(|message| !message.is_empty()),
        "expected a non-empty error message, got {body}"
    );
}

#[test]
fn response_format_composes_with_sampling_options() {
    let stochastic = reply_config(
        r#"{"messages":[],"temperature":0.7,"top_p":0.9,"top_k":40,"response_format":{"type":"json_object"}}"#,
    );
    assert_eq!(stochastic.grammar, Some(Grammar::JsonAny {}));
    assert_eq!(
        stochastic.sampling_policy,
        uzu::types::basic::SamplingPolicy::Custom {
            method: SamplingMethod::Stochastic {
                temperature: Some(0.7),
                top_k: Some(40),
                top_p: Some(0.9),
                min_p: None,
                repetition_penalty: None,
                suffix_repetition_length: None,
                presence_penalty: None,
                frequency_penalty: None,
            },
        }
    );

    let greedy = reply_config(r#"{"messages":[],"temperature":0,"response_format":{"type":"json_object"}}"#);
    assert_eq!(greedy.grammar, Some(Grammar::JsonAny {}));
    assert_eq!(
        greedy.sampling_policy,
        uzu::types::basic::SamplingPolicy::Custom {
            method: SamplingMethod::Greedy {
                temperature: None,
                top_k: None,
                top_p: None,
                min_p: None,
                repetition_penalty: None,
                suffix_repetition_length: None,
                presence_penalty: None,
                frequency_penalty: None
            },
        }
    );
}

#[test]
fn sampling_temperature_modes_cover_default_stochastic_and_greedy() {
    // Missing fields resolve to explicit, non-degenerate API defaults.
    assert_eq!(
        reply_config(r#"{"messages":[]}"#).sampling_policy,
        uzu::types::basic::SamplingPolicy::Custom {
            method: SamplingMethod::Stochastic {
                temperature: Some(0.7),
                top_k: None,
                top_p: Some(0.95),
                min_p: None,
                repetition_penalty: None,
                suffix_repetition_length: None,
                presence_penalty: None,
                frequency_penalty: None,
            },
        }
    );

    assert_eq!(
        reply_config(r#"{"messages":[],"temperature":0.7}"#).sampling_policy,
        uzu::types::basic::SamplingPolicy::Custom {
            method: SamplingMethod::Stochastic {
                temperature: Some(0.7),
                top_k: None,
                top_p: Some(0.95),
                min_p: None,
                repetition_penalty: None,
                suffix_repetition_length: None,
                presence_penalty: None,
                frequency_penalty: None,
            },
        }
    );

    assert_eq!(
        reply_config(r#"{"messages":[],"top_p":0.9}"#).sampling_policy,
        uzu::types::basic::SamplingPolicy::Custom {
            method: SamplingMethod::Stochastic {
                temperature: Some(0.7),
                top_k: None,
                top_p: Some(0.9),
                min_p: None,
                repetition_penalty: None,
                suffix_repetition_length: None,
                presence_penalty: None,
                frequency_penalty: None,
            },
        }
    );

    assert_eq!(
        reply_config(r#"{"messages":[],"temperature":0.0}"#).sampling_policy,
        uzu::types::basic::SamplingPolicy::Custom {
            method: SamplingMethod::Greedy {
                temperature: None,
                top_k: None,
                top_p: None,
                min_p: None,
                repetition_penalty: None,
                suffix_repetition_length: None,
                presence_penalty: None,
                frequency_penalty: None
            },
        }
    );
}

#[test]
fn message_content_accepts_string_null_and_text_parts() {
    let messages = request(
        r#"{"messages":[
            {"role":"user","content":"plain"},
            {"role":"assistant","content":null},
            {"role":"user","content":[{"type":"text","text":"Hello"},{"type":"text","text":" world"}]}
        ]}"#,
    )
    .messages;
    assert_eq!(messages[0].content, vec![OaiContentPart::Text("plain".to_string())]);
    assert!(messages[1].content.is_empty());
    assert_eq!(messages[2].content, vec![OaiContentPart::Text("Hello world".to_string())]);

    let missing = request(r#"{"messages":[{"role":"user"}]}"#);
    assert!(missing.messages[0].content.is_empty());

    let audio = serde_json::from_str::<ChatCompletionRequest>(
        r#"{"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"AA==","format":"wav"}}]}]}"#,
    );
    assert!(audio.is_err());
}

#[test]
fn image_url_parts_become_image_blocks_in_order() {
    let messages = messages_with_support(
        r#"{"messages":[{"role":"user","content":[
            {"type":"text","text":"Compare"},
            {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,aGVsbG8=","detail":"low"}},
            {"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}},
            {"type":"text","text":"these"}
        ]}]}"#,
        ThinkingSupport::Unsupported,
    );
    assert_eq!(
        messages,
        vec![
            ChatMessage::user()
                .with_text("Compare".to_string())
                .with_block(ChatContentBlock::Image {
                    bytes: b"hello".to_vec(),
                })
                .with_block(ChatContentBlock::Image {
                    bytes: vec![0],
                })
                .with_text("these".to_string())
        ]
    );
}

#[test]
fn image_url_parts_reject_non_base64_urls_and_non_user_roles() {
    for url in [
        "https://example.com/cat.jpeg",
        "http://example.com/cat.jpeg",
        "/etc/passwd",
        "file:///etc/passwd",
        "cat.jpeg",
        "data:image/png,hello",
        "data:image/png;base64,***",
        "image/png;base64,AA==",
    ] {
        let body = format!(
            r#"{{"messages":[{{"role":"user","content":[{{"type":"image_url","image_url":{{"url":"{url}"}}}}]}}]}}"#
        );
        assert!(serde_json::from_str::<ChatCompletionRequest>(&body).is_err(), "url: {url}");
    }
    let missing_url = r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{}}]}]}"#;
    assert!(serde_json::from_str::<ChatCompletionRequest>(missing_url).is_err());

    for role in ["system", "assistant", "tool"] {
        let body = format!(
            r#"{{"messages":[{{"role":"{role}","content":[{{"type":"image_url","image_url":{{"url":"data:image/png;base64,AA=="}}}}]}}]}}"#
        );
        let error = build_messages(&request(&body), ThinkingSupport::Unsupported).unwrap_err();
        assert!(matches!(error, MessageBuildError::Content(_)), "role: {role}, got {error:?}");
    }
}

#[test]
fn assistant_reasoning_content_round_trips_in_session_block_order() {
    let messages = messages_with_support(
        r#"{"messages":[
            {"role":"user","content":"hi"},
            {"role":"assistant","reasoning_content":"thoughts","content":"answer","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]},
            {"role":"assistant","reasoning_content":"","content":"no thinking"},
            {"role":"user","content":"again"}
        ]}"#,
        any_levels(),
    );
    let assistant = &messages[1];
    let kinds = assistant
        .content
        .iter()
        .map(|block| match block {
            ChatContentBlock::Reasoning {
                ..
            } => "reasoning",
            ChatContentBlock::Text {
                ..
            } => "text",
            ChatContentBlock::ToolCall {
                ..
            } => "tool_call",
            _ => "other",
        })
        .collect::<Vec<_>>();
    assert_eq!(kinds, ["reasoning", "text", "tool_call"]);
    assert_eq!(assistant.reasoning().as_deref(), Some("thoughts"));

    // empty reasoning_content must not create a block, matching how replies are stored
    assert_eq!(messages[2].reasoning(), None);
    assert_eq!(messages[2].text().as_deref(), Some("no thinking"));
}

#[test]
fn prefix_match_allows_omitted_assistant_reasoning_across_turns() {
    let current = vec![
        ChatMessage::system().with_text("instructions".to_string()),
        ChatMessage::user().with_text("hi".to_string()),
        ChatMessage::assistant().with_reasoning("first thoughts".to_string()).with_text("hello".to_string()),
        ChatMessage::user().with_text("again".to_string()),
        ChatMessage::assistant().with_reasoning("second thoughts".to_string()).with_text("hello again".to_string()),
    ];
    // OpenAI clients commonly omit the reasoning field or echo null/empty text.
    for reasoning in [None, Some(serde_json::Value::Null), Some(serde_json::json!(""))] {
        let mut body = serde_json::json!({"messages": [
            {"role": "system", "content": "instructions"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "again"},
            {"role": "assistant", "content": "hello again"},
            {"role": "user", "content": "once more"}
        ]});
        if let Some(reasoning) = reasoning {
            body["messages"][2]["reasoning_content"] = reasoning.clone();
            body["messages"][4]["reasoning_content"] = reasoning;
        }
        let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
        assert!(messages_have_prefix(&to_chat_messages(&request.messages), &current));
    }
}

#[test]
fn prefix_match_still_rejects_edits_when_assistant_reasoning_is_omitted() {
    let current = vec![ChatMessage::assistant().with_reasoning("thoughts".to_string()).with_text("hello".to_string())];
    for edited in [
        ChatMessage::assistant().with_text("changed".to_string()),
        ChatMessage::assistant(),
        ChatMessage::user().with_text("hello".to_string()),
        ChatMessage::assistant().with_text("hello".to_string()).with_reasoning_effort(ReasoningEffort::Disabled),
        ChatMessage::assistant().with_reasoning("different thoughts".to_string()).with_text("hello".to_string()),
    ] {
        assert!(!messages_have_prefix(&[edited, ChatMessage::user().with_text("more".to_string())], &current));
    }

    let without_reasoning = vec![ChatMessage::assistant().with_text("hello".to_string())];
    assert!(!messages_have_prefix(&current, &without_reasoning), "new reasoning must not be ignored");

    let system = vec![ChatMessage::system().with_reasoning("thoughts".to_string()).with_text("hello".to_string())];
    assert!(!messages_have_prefix(&[ChatMessage::system().with_text("hello".to_string())], &system));
}

#[test]
fn prefix_match_preserves_tool_calls_with_empty_assistant_content() {
    let tool_call = uzu::types::basic::ToolCall {
        identifier: Some("c1".to_string()),
        name: "f".to_string(),
        arguments: uzu::types::basic::Value {
            json: "{}".to_string(),
        },
    };
    for reasoning in ["", "thoughts"] {
        let mut assistant = ChatMessage::assistant();
        if !reasoning.is_empty() {
            assistant = assistant.with_reasoning(reasoning.to_string());
        }
        let current =
            vec![ChatMessage::user().with_text("hi".to_string()), assistant.with_tool_call(tool_call.clone())];
        for content in [None, Some("null"), Some("\"\""), Some("[]"), Some(r#"[{"type":"text","text":""}]"#)] {
            let mut body = serde_json::json!({"messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "reasoning_content": reasoning, "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
                ]},
                {"role": "tool", "tool_call_id": "c1", "content": "result"}
            ]});
            if let Some(content) = content {
                body["messages"][1]["content"] = serde_json::from_str(content).unwrap();
            }
            for echo_reasoning in [true, false] {
                if !echo_reasoning {
                    body["messages"][1].as_object_mut().unwrap().remove("reasoning_content");
                }
                let request: ChatCompletionRequest = serde_json::from_value(body.clone()).unwrap();
                let messages = to_chat_messages(&request.messages);
                assert!(messages.len() > current.len());
                assert!(messages_have_prefix(&messages, &current), "content: {content:?}, reasoning: {reasoning:?}");
            }
        }
    }
}

#[test]
fn empty_tool_result_content_is_preserved() {
    let request = request(r#"{"messages":[{"role":"tool","tool_call_id":"c1","content":""}]}"#);
    assert_eq!(
        to_chat_messages(&request.messages),
        vec![ChatMessage::tool().with_block(tool_call_result_block("c1", String::new()))]
    );
}

#[test]
fn prefix_match_ignores_tool_call_identifiers() {
    let assistant_call = |identifier: &str| {
        ChatMessage::assistant().with_tool_call(uzu::types::basic::ToolCall {
            identifier: Some(identifier.to_string()),
            name: "write".to_string(),
            arguments: uzu::types::basic::Value {
                json: r#"{"path":"/tmp/a"}"#.to_string(),
            },
        })
    };

    let current = vec![ChatMessage::user().with_text("hi".to_string()), assistant_call("nagare-uuid")];
    let extending = vec![
        ChatMessage::user().with_text("hi".to_string()),
        assistant_call("server-uuid"),
        ChatMessage::user().with_text("again".to_string()),
    ];
    assert!(messages_have_prefix(&extending, &current));

    let mut different = assistant_call("nagare-uuid");
    different.content.push(ChatContentBlock::Text {
        value: "extra".to_string(),
    });
    let not_matching = vec![ChatMessage::user().with_text("hi".to_string()), different];
    assert!(!messages_have_prefix(&not_matching, &current));
}

#[test]
fn prefix_match_treats_coerced_arguments_as_equal() {
    let assistant_call = |arguments: &str| {
        ChatMessage::assistant().with_tool_call(uzu::types::basic::ToolCall {
            identifier: Some("id".to_string()),
            name: "search".to_string(),
            arguments: uzu::types::basic::Value {
                json: arguments.to_string(),
            },
        })
    };

    // the session stores the parser's stringified scalar; the client echoes the
    // coerced typed value it received
    let current = vec![assistant_call(r#"{"query":"cats","limit":"5"}"#)];
    let extending =
        vec![assistant_call(r#"{"query":"cats","limit":5}"#), ChatMessage::user().with_text("more".to_string())];
    assert!(messages_have_prefix(&extending, &current));

    // a genuinely different value is still a mismatch
    let different =
        vec![assistant_call(r#"{"query":"cats","limit":6}"#), ChatMessage::user().with_text("more".to_string())];
    assert!(!messages_have_prefix(&different, &current));

    // string-declared values that the parser typed by their braces also match their echo
    let stored_object = vec![assistant_call(r#"{"content":{"a":1}}"#)];
    let echoed_string =
        vec![assistant_call(r#"{"content":"{\"a\":1}"}"#), ChatMessage::user().with_text("more".to_string())];
    assert!(messages_have_prefix(&echoed_string, &stored_object));

    // the session stores a Python-style boolean (qwen3.5 markup); the client
    // echoes the coerced JSON boolean it received
    let stored_python = vec![assistant_call(r#"{"metric":"True"}"#)];
    let echoed_boolean = vec![assistant_call(r#"{"metric":true}"#), ChatMessage::user().with_text("more".to_string())];
    assert!(messages_have_prefix(&echoed_boolean, &stored_python));

    // the session stores a declared array as the text the model wrote; the
    // client echoes the typed array it received
    let stored_text = vec![assistant_call(r#"{"edits":"[{\"a\": 1}, 2]"}"#)];
    let echoed_array =
        vec![assistant_call(r#"{"edits":[{"a":1},2]}"#), ChatMessage::user().with_text("more".to_string())];
    assert!(messages_have_prefix(&echoed_array, &stored_text));
}

#[test]
fn presence_and_frequency_penalties_validate_and_propagate() {
    for (body, param) in [
        (r#"{"messages":[],"presence_penalty":-2.1}"#, "presence_penalty"),
        (r#"{"messages":[],"presence_penalty":2.1}"#, "presence_penalty"),
        (r#"{"messages":[],"frequency_penalty":-2.1}"#, "frequency_penalty"),
        (r#"{"messages":[],"frequency_penalty":2.1}"#, "frequency_penalty"),
    ] {
        let error = validate_sampling(&request(body)).expect_err("out-of-range penalty should be rejected");
        assert_eq!(error.0, param);
    }

    let config = reply_config(r#"{"messages":[],"temperature":0.7,"presence_penalty":1.5,"frequency_penalty":-0.25}"#);
    let uzu::types::basic::SamplingPolicy::Custom {
        method,
    } = config.sampling_policy
    else {
        panic!("expected custom sampling policy");
    };
    let SamplingMethod::Stochastic {
        presence_penalty,
        frequency_penalty,
        ..
    } = method
    else {
        panic!("expected stochastic sampling");
    };
    assert_eq!(presence_penalty, Some(1.5));
    assert_eq!(frequency_penalty, Some(-0.25));
}

#[test]
fn sampling_values_out_of_range_are_rejected() {
    for body in [
        r#"{"messages":[],"temperature":0}"#,
        r#"{"messages":[],"temperature":2}"#,
        r#"{"messages":[],"top_p":1}"#,
        r#"{"messages":[],"top_p":0.01}"#,
        r#"{"messages":[],"top_k":1}"#,
    ] {
        validate_sampling(&request(body)).unwrap_or_else(|(_, message)| panic!("expected {body} to pass: {message}"));
    }

    for (body, param) in [
        (r#"{"messages":[],"temperature":-5}"#, "temperature"),
        (r#"{"messages":[],"temperature":100}"#, "temperature"),
        (r#"{"messages":[],"top_p":0}"#, "top_p"),
        (r#"{"messages":[],"top_p":7}"#, "top_p"),
        (r#"{"messages":[],"top_k":0}"#, "top_k"),
        (r#"{"messages":[],"top_k":-3}"#, "top_k"),
    ] {
        let error = validate_sampling(&request(body)).expect_err("out-of-range value should be rejected");
        assert_eq!(error.0, param, "for {body}");
    }
}

#[test]
fn backend_error_bodies_are_openai_errors_with_collapsed_prefixes() {
    let body = serde_json::to_value(oai_error_body(
        Status::BadRequest,
        "backend_error",
        "Backend error: Backend error: Role 'wizard' is not supported",
    ))
    .expect("serializable error body");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["code"], "backend_error");
    assert_eq!(body["error"]["message"], "Role 'wizard' is not supported");

    let body =
        serde_json::to_value(oai_error_body(Status::InternalServerError, "no_response", "No response generated"))
            .expect("serializable error body");
    assert_eq!(body["error"]["type"], "server_error");
    assert_eq!(body["error"]["message"], "No response generated");
}

#[test]
fn context_overflow_is_reported_as_context_length_exceeded() {
    let error = ChatSessionError::Backend {
        error: BackendError::ContextOverflow {},
    };
    let body = serde_json::to_value(stream_error_body(&error)).expect("serializable error body");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["code"], "context_length_exceeded");
    assert_eq!(body["error"]["param"], "messages");
    assert_eq!(body["error"]["message"], "Input exceeds the context window of this model");
}

#[test]
fn overflow_text_without_the_variant_stays_a_backend_error() {
    let body =
        serde_json::to_value(stream_error_body(&ChatSessionError::backend("Context overflow"))).expect("serializable");
    assert_eq!(body["error"]["code"], "backend_error");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["param"], serde_json::Value::Null);
    assert_eq!(body["error"]["message"], "Context overflow");
    assert_eq!(stream_error_response(&ChatSessionError::backend("Context overflow")).0, Status::BadRequest);
}

#[test]
fn request_caused_session_errors_are_400_and_genuine_backend_faults_are_500() {
    for error in [
        ChatSessionError::UnsupportedModel {},
        ChatSessionError::ToolTurnLimitExceeded {
            limit: 3,
        },
        ChatSessionError::UnableToPerformOperationInCurrentState {},
    ] {
        let (status, body) = stream_error_response(&error);
        assert_eq!(status, Status::BadRequest, "{error}");
        assert_eq!(body.error.kind, "invalid_request_error", "{error}");
    }
    let (status, body) = stream_error_response(&ChatSessionError::Backend {
        error: BackendError::Backend {
            message: "kernel failed".to_string(),
        },
    });
    assert_eq!(status, Status::InternalServerError);
    assert_eq!(body.error.kind, "server_error");
}

#[tokio::test]
async fn blocking_status_wait_times_out_without_an_early_failure() {
    let (_keep_open, receiver) = oneshot::channel::<EarlyOutcome>();
    let outcome = await_early_failure(receiver, std::time::Duration::from_millis(20)).await;
    assert!(outcome.is_none());

    let (started_tx, started_rx) = oneshot::channel::<EarlyOutcome>();
    started_tx.send(EarlyOutcome::Started).ok();
    assert!(await_early_failure(started_rx, std::time::Duration::from_secs(1)).await.is_none());

    let (failed_tx, failed_rx) = oneshot::channel::<EarlyOutcome>();
    let body = oai_error_body(Status::BadRequest, "context_length_exceeded", "too big");
    failed_tx.send(EarlyOutcome::Failed(Status::BadRequest, body)).ok();
    let (status, body) = await_early_failure(failed_rx, std::time::Duration::from_secs(1)).await.unwrap();
    assert_eq!(status, Status::BadRequest);
    assert_eq!(body.error.code.as_deref(), Some("context_length_exceeded"));
}

#[test]
fn effort_switch_preserves_cached_system_prefix_without_kv_wipe() {
    let support = any_levels();
    let cached = build_messages_with_default_effort(
        &request(r#"{"messages":[{"role":"system","content":"Repo map"},{"role":"user","content":"turn 1"}]}"#),
        support,
        Some(ReasoningEffort::High),
    )
    .expect("cached messages");
    let mut turn2 = build_messages_with_default_effort(
        &request(r#"{"model":"qwen4-coder-fast","messages":[{"role":"system","content":"Repo map"},{"role":"assistant","content":"ok"},{"role":"user","content":"turn 2"}]}"#),
        support,
        Some(ReasoningEffort::Low),
    )
    .expect("turn2 messages");
    // Align cached history to include turn 1's assistant reply before turn 2.
    let cached_prefix = vec![cached[0].clone(), turn2[1].clone()];
    assert!(!messages_have_prefix(&turn2, &cached_prefix), "raw turn2 diverges on system effort");
    align_messages_preserving_prefix_effort(&mut turn2, &cached_prefix);
    assert!(messages_have_prefix(&turn2, &cached_prefix), "aligned turn2 must preserve KV prefix");
    assert_eq!(turn2[0].reasoning_effort(), Some(ReasoningEffort::High));
}

#[test]
fn max_thinking_tokens_tracks_effort_route_and_explicit_override() {
    let support = any_levels();
    let low_cfg =
        build_reply_config_with_budget(&request(r#"{"messages":[]}"#), support, Some(ReasoningEffort::Low), Some(1024))
            .unwrap();
    assert_eq!(low_cfg.max_thinking_tokens, Some(1024));

    let high_cfg = build_reply_config_with_budget(
        &request(r#"{"messages":[],"reasoning_effort":"high"}"#),
        support,
        None,
        Some(6144),
    )
    .unwrap();
    assert_eq!(high_cfg.max_thinking_tokens, Some(6144));

    let override_cfg = build_reply_config_with_budget(
        &request(r#"{"messages":[],"max_thinking_tokens":2048}"#),
        support,
        Some(ReasoningEffort::XHigh),
        Some(16384),
    )
    .unwrap();
    assert_eq!(override_cfg.max_thinking_tokens, Some(2048));
}

#[test]
fn gpu_priority_arbiter_admits_coder_before_sidecar() {
    let arbiter = GpuPriorityArbiter::new();
    let coder_guard = arbiter.acquire_coder();
    assert!(arbiter.try_acquire_sidecar().is_none());
    drop(coder_guard);
    assert!(arbiter.try_acquire_sidecar().is_some());
}

#[test]
fn primary_and_sidecar_requests_start_on_independent_model_lanes() {
    let runtime = tokio::runtime::Runtime::new().expect("Tokio runtime");
    runtime.block_on(async {
        let arbiter = GpuPriorityArbiter::new();

        // Simulate a long-running primary request. Its guard remains held while
        // the sidecar request announces that it has started.
        let primary_guard = arbiter.acquire_coder();
        let sidecar_arbiter = arbiter.clone();
        let (sidecar_started_tx, sidecar_started_rx) = tokio::sync::oneshot::channel();
        let sidecar_task = tokio::spawn(async move {
            let _sidecar_guard = sidecar_arbiter.acquire_sidecar_concurrent();
            let _ = sidecar_started_tx.send(());
        });
        tokio::time::timeout(std::time::Duration::from_secs(1), sidecar_started_rx)
            .await
            .expect("sidecar should start while primary is active")
            .expect("sidecar start signal");
        sidecar_task.await.expect("sidecar task");
        drop(primary_guard);

        // Conversely, a primary request can start while sidecar work remains active.
        let sidecar_guard = arbiter.acquire_sidecar_concurrent();
        let primary_arbiter = arbiter.clone();
        let (primary_started_tx, primary_started_rx) = tokio::sync::oneshot::channel();
        let primary_task = tokio::spawn(async move {
            let _primary_guard = primary_arbiter.acquire_coder();
            let _ = primary_started_tx.send(());
        });
        tokio::time::timeout(std::time::Duration::from_secs(1), primary_started_rx)
            .await
            .expect("primary should start while sidecar is active")
            .expect("primary start signal");
        primary_task.await.expect("primary task");
        drop(sidecar_guard);
    });
}

#[test]
fn log_body_text_borrows_unless_json_needs_normalizing() {
    let plain = "not json at all";
    assert!(matches!(log_body_text(plain, false), std::borrow::Cow::Borrowed(_)));
    // Unparseable JSON is logged verbatim, without a copy.
    assert!(matches!(log_body_text("{broken", true), std::borrow::Cow::Borrowed(_)));
    assert_eq!(log_body_text(r#"{ "a" : 1 }"#, true), r#"{"a":1}"#);
}

fn stats_with_speculator(speculator: Option<uzu::types::session::chat::ChatReplySpeculatorStats>) -> ChatReplyStats {
    ChatReplyStats {
        tokens_count_input: Some(10),
        tokens_count_output: Some(5),
        speculator_stats: speculator,
        ..Default::default()
    }
}

#[test]
fn usage_without_speculator_has_no_spec_fields() {
    let usage = serde_json::to_value(usage_from_stats(&stats_with_speculator(None), false)).unwrap();
    let object = usage.as_object().unwrap();
    for key in
        ["spec_verify_ct", "spec_tokens_per_pass", "spec_lookup_passes", "spec_lookup_accepted", "spec_lookup_proposed"]
    {
        assert!(!object.contains_key(key), "{key} must be absent: {usage}");
    }
    assert_eq!(usage["total_tokens"], 15);
}

#[test]
fn usage_reports_speculation_stats_additively() {
    let speculator = uzu::types::session::chat::ChatReplySpeculatorStats {
        tokens_per_forward_pass: 2.5,
        num_decode_forward_passes: 40,
        num_lookup_passes: 7,
        num_lookup_tokens_proposed: 21,
        num_lookup_tokens_accepted: 14,
    };
    let usage = serde_json::to_value(usage_from_stats(&stats_with_speculator(Some(speculator)), false)).unwrap();
    assert_eq!(usage["spec_verify_ct"], 40);
    assert_eq!(usage["spec_tokens_per_pass"], 2.5);
    assert_eq!(usage["spec_lookup_passes"], 7);
    assert_eq!(usage["spec_lookup_proposed"], 21);
    assert_eq!(usage["spec_lookup_accepted"], 14);
    // Existing fields are unchanged.
    assert_eq!(usage["prompt_tokens"], 10);
    assert_eq!(usage["completion_tokens"], 5);
}

#[test]
fn usage_skips_lookup_counters_when_lookup_is_off() {
    let speculator = uzu::types::session::chat::ChatReplySpeculatorStats {
        tokens_per_forward_pass: 1.0,
        num_decode_forward_passes: 5,
        ..Default::default()
    };
    let usage = serde_json::to_value(usage_from_stats(&stats_with_speculator(Some(speculator)), false)).unwrap();
    assert_eq!(usage["spec_verify_ct"], 5);
    assert_eq!(usage["spec_tokens_per_pass"], 1.0);
    for key in ["spec_lookup_passes", "spec_lookup_accepted", "spec_lookup_proposed"] {
        assert!(usage.get(key).is_none(), "{key} must be skipped when zero: {usage}");
    }
}

fn matcher(stops: &[&str]) -> StopMatcher {
    StopMatcher::new(stops.iter().map(|stop| stop.to_string()).collect()).expect("non-empty stops")
}

/// Feeds `chunks` and returns (everything emitted, whether it stopped).
fn run_matcher(
    stops: &[&str],
    chunks: &[&str],
) -> (String, bool) {
    let mut matcher = matcher(stops);
    let mut out = String::new();
    for chunk in chunks {
        out.push_str(&matcher.push(chunk));
        if matcher.is_stopped() {
            break;
        }
    }
    out.push_str(&matcher.finish());
    (out, matcher.is_stopped())
}

#[test]
fn stop_matcher_needs_non_empty_stops() {
    assert!(StopMatcher::new(Vec::new()).is_none());
    assert!(StopMatcher::new(vec![String::new()]).is_none());
    assert!(StopMatcher::new(vec![String::new(), "x".to_string()]).is_some());
}

#[test]
fn stop_matcher_truncates_before_the_first_stop() {
    assert_eq!(run_matcher(&["END"], &["hello END world"]), ("hello ".to_string(), true));
    assert_eq!(run_matcher(&["END"], &["END"]), (String::new(), true));
    assert_eq!(run_matcher(&["END"], &["no stop here"]), ("no stop here".to_string(), false));
}

#[test]
fn stop_matcher_handles_every_chunk_split_of_the_same_text() {
    let text = "abc END def";
    for split in 0..=text.len() {
        let (head, tail) = text.split_at(split);
        assert_eq!(run_matcher(&["END"], &[head, tail]), ("abc ".to_string(), true), "split at {split}");
    }
    // One character at a time.
    let chars: Vec<String> = text.chars().map(String::from).collect();
    let chunks: Vec<&str> = chars.iter().map(String::as_str).collect();
    assert_eq!(run_matcher(&["END"], &chunks), ("abc ".to_string(), true));
}

#[test]
fn stop_matcher_flushes_a_prefix_that_never_completes() {
    assert_eq!(run_matcher(&["END"], &["ab", "EN"]), ("abEN".to_string(), false));
    assert_eq!(run_matcher(&["END"], &["abE", "Nx"]), ("abENx".to_string(), false));
}

#[test]
fn stop_matcher_holds_back_only_the_possible_prefix() {
    let mut matcher = matcher(&["END"]);
    assert_eq!(matcher.push("hello "), "hello ");
    assert_eq!(matcher.push("E"), "");
    assert_eq!(matcher.push("N"), "");
    // "EN" turns out not to be a stop: both are released together with the new text.
    assert_eq!(matcher.push("x"), "ENx");
    assert_eq!(matcher.push("EN"), "");
    assert_eq!(matcher.push("D!"), "");
    assert!(matcher.is_stopped());
    assert_eq!(matcher.finish(), "");
}

#[test]
fn stop_matcher_handles_multiple_stops_and_picks_the_first_to_complete() {
    assert_eq!(run_matcher(&["foo", "bar"], &["xx bar yy foo"]), ("xx ".to_string(), true));
    assert_eq!(run_matcher(&["foo", "bar"], &["xx fo", "o bar"]), ("xx ".to_string(), true));
    // Of two stops ending at the same place, the longer one (earlier start) wins.
    assert_eq!(run_matcher(&["END", "ND"], &["a END"]), ("a ".to_string(), true));
}

#[test]
fn stop_matcher_handles_overlapping_prefixes() {
    // "aab" is only recognised after the held "aa" is re-examined against the next "b".
    assert_eq!(run_matcher(&["aab"], &["aaaab"]), ("aa".to_string(), true));
    assert_eq!(run_matcher(&["aab"], &["a", "a", "a", "a", "b"]), ("aa".to_string(), true));
    assert_eq!(run_matcher(&["abab"], &["ababab"]), (String::new(), true));
    assert_eq!(run_matcher(&["abab"], &["xababab"]), ("x".to_string(), true));
    // A shorter stop completing inside a longer pending prefix stops at once.
    assert_eq!(run_matcher(&["abcd", "c"], &["ab", "c", "d"]), ("ab".to_string(), true));
    assert_eq!(run_matcher(&["```", "``"], &["x`", "`", "`"]), ("x".to_string(), true));
}

#[test]
fn stop_matcher_handles_unicode() {
    assert_eq!(run_matcher(&["终"], &["你好终止"]), ("你好".to_string(), true));
    assert_eq!(run_matcher(&["🛑stop"], &["go 🛑", "st", "op more"]), ("go ".to_string(), true));
    assert_eq!(run_matcher(&["ée"], &["caf", "é", "x"]), ("caféx".to_string(), false));
    assert_eq!(run_matcher(&["ée"], &["cafée"]), ("caf".to_string(), true));
    assert_eq!(run_matcher(&["\n\n"], &["para one\n", "\npara two"]), ("para one".to_string(), true));
}

#[test]
fn stop_matcher_ignores_input_after_stopping() {
    let mut matcher = matcher(&["x"]);
    assert_eq!(matcher.push("ax"), "a");
    assert_eq!(matcher.push("more"), "");
    assert_eq!(matcher.finish(), "");
}

#[test]
fn stop_value_parsing_follows_openai_semantics() {
    let parse = |json: serde_json::Value| parse_stop_sequences(Some(&json));
    assert_eq!(parse(serde_json::json!("END")), Ok(vec!["END".to_string()]));
    assert_eq!(parse(serde_json::json!(["a", "b"])), Ok(vec!["a".to_string(), "b".to_string()]));
    assert_eq!(parse(serde_json::json!("")), Ok(Vec::new()));
    assert_eq!(parse(serde_json::json!(["", "a", ""])), Ok(vec!["a".to_string()]));
    assert_eq!(parse(serde_json::json!(["a", "a"])), Ok(vec!["a".to_string()]));
    assert_eq!(parse(serde_json::Value::Null), Ok(Vec::new()));
    assert_eq!(parse_stop_sequences(None), Ok(Vec::new()));
    assert!(parse(serde_json::json!(5)).is_err());
    assert!(parse(serde_json::json!([1])).is_err());
    assert!(parse(serde_json::json!({"a": 1})).is_err());
    assert!(parse(serde_json::json!(["a", "b", "c", "d", "e"])).is_err());
    assert!(parse(serde_json::json!(["a", "b", "c", "d"])).is_ok());
}

#[test]
fn strict_stop_parsing_rejects_over_long_strings() {
    let parse = |json: serde_json::Value| parse_stop_sequences(Some(&json));
    let max = "a".repeat(256);
    assert_eq!(parse(serde_json::json!(max.clone())), Ok(vec![max]));
    assert!(parse(serde_json::json!("a".repeat(257))).is_err());
    assert!(parse(serde_json::json!(["ok", "é".repeat(129)])).is_err(), "limit is in bytes");
}

#[test]
fn lenient_stop_keeps_first_four_non_empty_and_skips_over_long_strings() {
    let lenient = |json: &str| requested_stop_sequences(&request(json));
    let strings = |stops: &[&str]| stops.iter().map(|stop| stop.to_string()).collect::<Vec<_>>();
    assert_eq!(lenient(r#"{"messages":[],"stop":["", "a", "b", "c", "d", "e", "f"]}"#), strings(&["a", "b", "c", "d"]));
    let long = "x".repeat(257);
    assert_eq!(lenient(&format!(r#"{{"messages":[],"stop":["a", "{long}", "b"]}}"#)), strings(&["a", "b"]));
    assert!(lenient(&format!(r#"{{"messages":[],"stop":"{long}"}}"#)).is_empty());
    let max = "y".repeat(256);
    assert_eq!(lenient(&format!(r#"{{"messages":[],"stop":"{max}"}}"#)), vec![max]);
    // Duplicates do not use up the budget; an over-long entry does not either.
    assert_eq!(
        lenient(&format!(r#"{{"messages":[],"stop":["a","a","{long}","b","c","d","e"]}}"#)),
        strings(&["a", "b", "c", "d"])
    );
}

#[test]
fn n_greater_than_one_is_detected_for_the_ignored_warning() {
    let ignored = |json: &str| ignored_n(&request(json));
    assert_eq!(ignored(r#"{"messages":[],"n":3}"#), Some(3));
    assert_eq!(ignored(r#"{"messages":[],"n":1}"#), None);
    assert_eq!(ignored(r#"{"messages":[]}"#), None);
    assert_eq!(ignored(r#"{"messages":[],"n":"2"}"#), None);
}

#[test]
fn message_conversion_moves_text_and_images() {
    let request = request(
        r#"{"messages":[
            {"role":"user","content":[{"type":"text","text":"look"},{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}}]},
            {"role":"tool","tool_call_id":"c1","content":"result"}
        ]}"#,
    );
    let expected = to_chat_messages(&request.messages);
    let moved = into_chat_messages(request.messages);
    assert_eq!(moved, expected);
    assert!(matches!(moved[0].content.last(), Some(ChatContentBlock::Image { bytes }) if !bytes.is_empty()));
}
