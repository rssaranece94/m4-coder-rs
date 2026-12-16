use super::*;

#[test]
fn qwen_tool_calls_preserve_hyphenated_function_names() {
    use token_stream_parser::{Parser, token_stream::TokenStreamParser, types::Token};

    use crate::chat::hanashi::{config::HanashiConfig, messages::streamed::Message};

    for config in [HanashiConfig::Qwen35, HanashiConfig::Qwen36, HanashiConfig::Qwen38] {
        for (name, parameters, arguments) in [
            ("ping-pong", "", serde_json::json!({})),
            ("get_weather-v2", "<parameter=city>\nLondon\n</parameter>\n", serde_json::json!({"city": "London"})),
        ] {
            let mut parser = TokenStreamParser::new(config.resolve().unwrap().parsing).unwrap();
            let body = format!("\n<function={name}>\n{parameters}</function>\n");
            let fragments = ["<|im_start|>", "assistant", "\n", "<tool_call>"]
                .into_iter()
                .map(str::to_string)
                .chain(body.chars().map(|value| value.to_string()))
                .chain(["</tool_call>", "<|im_end|>"].into_iter().map(str::to_string));
            for value in fragments {
                parser
                    .push(&Token {
                        id: 0,
                        value,
                        is_special: false,
                    })
                    .unwrap();
            }
            let messages: Vec<Message> = serde_json::from_value(parser.state().value.clone()).unwrap();
            let message: shoji::types::session::chat::ChatMessage = messages.into_iter().last().unwrap().into();
            let calls = message.tool_calls();
            assert_eq!(calls.len(), 1, "{config:?}: {:?}", message.content);
            assert_eq!(calls[0].name, name);
            assert_eq!(serde_json::from_str::<Value>(&calls[0].arguments.json).unwrap(), arguments);
        }
    }
}

#[test]
fn qwen38_exposes_tool_candidates_before_the_call_closes() {
    use token_stream_parser::{Parser, token_stream::TokenStreamParser, types::Token};

    use crate::chat::hanashi::{config::HanashiConfig, messages::streamed::Message};
    let mut parser = TokenStreamParser::new(HanashiConfig::Qwen38.resolve().unwrap().parsing).unwrap();
    for value in ["<|im_start|>", "assistant", "\n", "<tool_call>"] {
        parser
            .push(&Token {
                id: 0,
                value: value.into(),
                is_special: false,
            })
            .unwrap();
    }
    let text = "\n<function=write>\n<parameter=content>\nhello";
    for value in text.chars() {
        parser
            .push(&Token {
                id: 0,
                value: value.to_string(),
                is_special: false,
            })
            .unwrap();
    }
    let messages: Vec<Message> = serde_json::from_value(parser.state().value.clone()).unwrap();
    let blocks = messages.into_iter().last().unwrap().content.unwrap().blocks(&ChatRole::Assistant {}, false);
    let candidate = blocks
        .iter()
        .find_map(|block| match block {
            ChatContentBlock::ToolCallCandidate {
                value,
                ..
            } => Some(value),
            _ => None,
        })
        .expect("Qwen must expose the unfinished tool call");
    let raw: String = serde_json::from_str(&candidate.json).unwrap();
    assert!(raw.contains("<function=write>"));
    assert!(raw.ends_with("hello"));
    parser
        .push(&Token {
            id: 0,
            value: "\n</parameter>\n</function>\n".into(),
            is_special: false,
        })
        .unwrap();
    parser
        .push(&Token {
            id: 0,
            value: "</tool_call>".into(),
            is_special: false,
        })
        .unwrap();
    let messages: Vec<Message> = serde_json::from_value(parser.state().value.clone()).unwrap();
    let message: shoji::types::session::chat::ChatMessage = messages.into_iter().last().unwrap().into();
    let calls = message.tool_calls();
    assert_eq!(calls[0].name, "write");
    assert_eq!(
        serde_json::from_str::<Value>(&calls[0].arguments.json).unwrap(),
        serde_json::json!({"content": "hello"})
    );
}

#[test]
fn preserves_reasoning_whitespace_but_normalizes_text() {
    let blocks = Content::Sections(vec![
        Section::Reasoning {
            value: Some(" think\n\n".to_string()),
        },
        Section::Text {
            value: Some(" answer \n".to_string()),
        },
    ])
    .blocks(&ChatRole::Assistant {}, false);

    assert_eq!(
        blocks,
        vec![
            ChatContentBlock::Reasoning {
                value: " think\n\n".to_string(),
            },
            ChatContentBlock::Text {
                value: "answer".to_string(),
            },
        ]
    );
}

#[test]
fn removes_qwen_template_separators_from_visible_text() {
    let blocks = Content::Sections(vec![
        Section::Text {
            value: Some("\n".to_string()),
        },
        Section::Reasoning {
            value: Some("\nLet me think.\n".to_string()),
        },
        Section::Text {
            value: Some("\n\nHello!".to_string()),
        },
    ])
    .blocks(&ChatRole::Assistant {}, false);

    assert_eq!(
        blocks,
        vec![
            ChatContentBlock::Reasoning {
                value: "\nLet me think.\n".to_string(),
            },
            ChatContentBlock::Text {
                value: "Hello!".to_string(),
            },
        ]
    );
}

#[test]
fn drops_whitespace_only_text_sections() {
    let blocks = Content::Sections(vec![
        Section::Reasoning {
            value: Some(" \n".to_string()),
        },
        Section::Text {
            value: Some("\t".to_string()),
        },
    ])
    .blocks(&ChatRole::Assistant {}, false);

    assert!(blocks.is_empty());
}

/// Drives a Qwen4 completion through the real token-stream parser, one character per token
/// (the `<think>`/`<tool_call>` markers are single tokens, as in the Qwen tokenizer).
fn qwen4_message(
    completion: &str,
    recovery: bool,
) -> shoji::types::session::chat::ChatMessage {
    use token_stream_parser::{Parser, token_stream::TokenStreamParser, types::Token};

    use crate::chat::hanashi::{config::HanashiConfig, messages::streamed::Message};
    let mut parser = TokenStreamParser::new(HanashiConfig::Qwen4.resolve().unwrap().parsing).unwrap();
    let markers = ["<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_end|>"];
    let mut fragments = vec!["<|im_start|>".to_string(), "assistant".to_string(), "\n".to_string()];
    let mut rest = completion;
    'outer: while !rest.is_empty() {
        for marker in markers {
            if let Some(after) = rest.strip_prefix(marker) {
                fragments.push(marker.to_string());
                rest = after;
                continue 'outer;
            }
        }
        let character = rest.chars().next().unwrap();
        fragments.push(character.to_string());
        rest = &rest[character.len_utf8()..];
    }
    for value in fragments {
        parser
            .push(&Token {
                id: 0,
                value,
                is_special: false,
            })
            .unwrap();
    }
    let message = serde_json::from_value::<Vec<Message>>(parser.state().value.clone()).unwrap().pop().unwrap();
    shoji::types::session::chat::ChatMessage {
        content: message.content.unwrap().blocks_with_recovery(&message.role, message.preserve_whitespace, recovery),
        role: message.role,
        metadata: shoji::types::session::chat::ChatMessageMetadata {
            values: Default::default(),
        },
    }
}

fn candidates(message: &shoji::types::session::chat::ChatMessage) -> usize {
    message.content.iter().filter(|block| matches!(block, ChatContentBlock::ToolCallCandidate { .. })).count()
}

const QUOTED: &str = "<think>\nplan\n</think>\n\nThe format is <tool_call> then a body</tool_call> as shown";

#[test]
fn quoted_tool_call_group_without_a_head_is_text_when_recovery_is_on() {
    let message = qwen4_message(&format!("{QUOTED}<|im_end|>"), true);
    assert_eq!(candidates(&message), 0, "{:?}", message.content);
    assert!(message.tool_calls().is_empty());
    assert_eq!(message.text().unwrap(), "The format is <tool_call> then a body</tool_call> as shown");
    assert_eq!(message.reasoning().unwrap(), "\nplan\n");
}

#[test]
fn quoted_tool_call_group_stays_a_malformed_candidate_when_recovery_is_off() {
    let message = qwen4_message(&format!("{QUOTED}<|im_end|>"), false);
    assert_eq!(candidates(&message), 1, "{:?}", message.content);
    assert_eq!(message.text().unwrap(), "The format is  as shown");
}

#[test]
fn bare_function_header_followed_by_prose_is_text() {
    let completion = "Use it like <tool_call>\n<function=NAME>\nthen describe the arguments</tool_call>.<|im_end|>";
    let message = qwen4_message(completion, true);
    assert!(message.tool_calls().is_empty(), "{:?}", message.content);
    assert_eq!(candidates(&message), 0);
    assert_eq!(
        message.text().unwrap(),
        "Use it like <tool_call>\n<function=NAME>\nthen describe the arguments</tool_call>."
    );
    // today's behaviour: a call named NAME with no arguments
    let message = qwen4_message(completion, false);
    assert_eq!(message.tool_calls()[0].name, "NAME");
}

#[test]
fn real_call_after_a_quoted_explanation_is_kept() {
    let completion = "Tags look like <tool_call>this</tool_call>. Running it:\n\n<tool_call>\n<function=inspect>\n<parameter=options>\nx\n</parameter>\n</function>\n</tool_call><|im_end|>";
    let message = qwen4_message(completion, true);
    let calls = message.tool_calls();
    assert_eq!(calls.len(), 1, "{:?}", message.content);
    assert_eq!(calls[0].name, "inspect");
    assert_eq!(candidates(&message), 0);
    assert_eq!(message.text().unwrap(), "Tags look like <tool_call>this</tool_call>. Running it:");
}

#[test]
fn well_formed_and_drifted_call_shapes_are_not_demoted() {
    for body in [
        "\n<function=ping>\n</function>\n",
        "\n<function=ping>",
        "\nLet me do that.\n<function=inspect>\n<parameter=options>\nx\n</parameter>\n</function>\n",
        "\n{\"name\": \"inspect\", \"arguments\": {}}\n",
        "\nfunction_calls>\n<invoke name=\"inspect\">\n</invoke>\n",
        "\nfunction=inspect>\n<parameter=options>\nx\n</parameter>\n",
        "\n<function=inspect\n<parameter=options>\nx\n</parameter>\n</function>\n",
    ] {
        let message = qwen4_message(&format!("<tool_call>{body}</tool_call><|im_end|>"), true);
        assert_eq!(message.text(), None, "{body:?}: {:?}", message.content);
        assert_eq!(message.tool_calls().len() + candidates(&message), 1, "{body:?}: {:?}", message.content);
    }
}

#[test]
fn drifted_candidates_keep_their_raw_text_for_server_side_recovery() {
    let message =
        qwen4_message("<tool_call>\nfunction_calls>\n<invoke name=\"inspect\">\n</invoke></tool_call><|im_end|>", true);
    let ChatContentBlock::ToolCallCandidate {
        value,
        ..
    } = &message.content[0]
    else {
        panic!("expected a candidate: {:?}", message.content);
    };
    let value: serde_json::Value = serde_json::from_str(&value.json).unwrap();
    assert_eq!(value["raw"], "\nfunction_calls>\n<invoke name=\"inspect\">\n</invoke>");
}

#[test]
fn a_drifted_candidate_followed_by_more_text_is_marked_trailing() {
    let drift = "<tool_call>\nfunction_calls>\n<invoke name=\"inspect\">\n</invoke></tool_call>";
    let marked = |completion: &str, recovery: bool| {
        let message = qwen4_message(completion, recovery);
        let ChatContentBlock::ToolCallCandidate {
            value,
            ..
        } = message.content.iter().find(|block| matches!(block, ChatContentBlock::ToolCallCandidate { .. })).unwrap()
        else {
            unreachable!()
        };
        serde_json::from_str::<serde_json::Value>(&value.json).unwrap().get("trailing").cloned()
    };
    assert_eq!(marked(&format!("{drift}<|im_end|>"), true), None);
    assert_eq!(marked(&format!("{drift}\n\n<|im_end|>"), true), None);
    assert_eq!(marked(&format!("{drift} and then more words<|im_end|>"), true), Some(serde_json::json!(true)));
    // switched off, the candidate is exactly what it was before
    assert_eq!(marked(&format!("{drift} and then more words<|im_end|>"), false), None);
}
