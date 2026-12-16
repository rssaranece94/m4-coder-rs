use std::sync::atomic::{AtomicBool, Ordering};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use shoji::types::{
    basic::ToolCall,
    session::chat::{ChatContentBlock, ChatRole},
};

use crate::chat::hanashi::messages::streamed::Section;

const NAME_KEY: &str = "name";
const VALUE_KEY: &str = "value";
const RETURN_KEY: &str = "return";
const RAW_KEY: &str = "raw";
const CLOSE_KEY: &str = "close";
const TRAILING_KEY: &str = "trailing";
const TOOL_CALL_OPEN: &str = "<tool_call>";
const TOOL_CALL_CLOSE: &str = "</tool_call>";

static TOOL_CALL_RECOVERY: AtomicBool = AtomicBool::new(false);

/// Process-wide switch (set once at server start-up, default off) that keeps a finished tool-call
/// group with no call in it (a quoted `<tool_call>` or a bare `<function=NAME>` in prose) as
/// assistant text instead of a malformed call.
pub fn set_tool_call_recovery(enabled: bool) {
    TOOL_CALL_RECOVERY.store(enabled, Ordering::Relaxed);
}

pub fn tool_call_recovery_enabled() -> bool {
    TOOL_CALL_RECOVERY.load(Ordering::Relaxed)
}

/// True when a function header (the text right after `<function=`) starts a call: the first
/// character after `NAME>` is `<`, `{` or `[`. An undecided header (nothing after it yet) counts
/// as a call, matching what the parser produces for it.
pub fn function_header_opens_call(after_marker: &str) -> bool {
    let mut after_name = false;
    for character in after_marker.chars() {
        if after_name {
            if !character.is_whitespace() {
                return matches!(character, '<' | '{' | '[');
            }
        } else if character == '<' {
            return true;
        } else if character == '>' || character.is_whitespace() {
            after_name = true;
        }
    }
    true
}

/// True when the body of a finished `<tool_call>` group contains nothing a call could be read
/// from: no function header that opens a call, no JSON head and none of the drifted call forms
/// (`function_calls>`, `<invoke`, a `function=` with its `<` or its closing `>` lost) that the
/// server may still recover.
pub fn tool_call_body_is_prose(body: &str) -> bool {
    if body.trim_start().starts_with(['{', '[']) || body.contains("function_calls>") || body.contains("<invoke") {
        return false;
    }
    let mut rest = body;
    while let Some(index) = rest.find("function=") {
        let after = &rest[index + "function=".len()..];
        if !rest[..index].ends_with('<') || function_header_opens_call(after) {
            return false;
        }
        rest = after;
    }
    true
}

/// The verbatim text of a finished tool-call group that holds no call, when recovery demotes it.
fn demoted_tool_call_text(value: &Value) -> Option<String> {
    let object = value.as_object()?;
    let raw = object.get(RAW_KEY)?.as_str()?;
    // A group the reply ended inside (closed by the message end) has no `</tool_call>` of its own.
    let close = object.get(CLOSE_KEY).and_then(Value::as_str).filter(|close| *close == TOOL_CALL_CLOSE).unwrap_or("");
    tool_call_body_is_prose(raw).then(|| format!("{TOOL_CALL_OPEN}{raw}{close}"))
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Content {
    Text(String),
    Sections(Vec<Section>),
    Value(Value),
}

impl Content {
    pub fn blocks(
        self,
        role: &ChatRole,
        preserve_whitespace: bool,
    ) -> Vec<ChatContentBlock> {
        self.blocks_with_recovery(role, preserve_whitespace, tool_call_recovery_enabled())
    }

    pub fn blocks_with_recovery(
        self,
        role: &ChatRole,
        preserve_whitespace: bool,
        recovery: bool,
    ) -> Vec<ChatContentBlock> {
        match self {
            Content::Text(text) => vec![ChatContentBlock::Text {
                value: text,
            }],
            Content::Value(value) => match role {
                ChatRole::Tool {} => vec![ChatContentBlock::ToolCallResult {
                    identifier: None,
                    name: None,
                    value: value.into(),
                }],
                _ => vec![ChatContentBlock::Custom {
                    value: value.into(),
                }],
            },
            Content::Sections(sections) => {
                let mut reasoning_parts: Vec<String> = Vec::new();
                let mut text_parts: Vec<String> = Vec::new();
                let mut tool_calls: Vec<ChatContentBlock> = Vec::new();
                let mut tool_call_results: Vec<ChatContentBlock> = Vec::new();

                // Whether anything follows each section; a drifted call that is not the last thing
                // in the reply is never recovered, so its candidate says so.
                let mut followed = vec![false; sections.len()];
                let mut later = false;
                for (index, section) in sections.iter().enumerate().rev() {
                    followed[index] = later;
                    later |= match section {
                        Section::Text {
                            value: Some(text),
                        }
                        | Section::Reasoning {
                            value: Some(text),
                        } => !text.trim().is_empty(),
                        Section::ToolCall {
                            value: Some(_),
                        }
                        | Section::ToolCallResult {
                            value: Some(_),
                        } => true,
                        _ => false,
                    };
                }

                for (index, section) in sections.into_iter().enumerate() {
                    match section {
                        Section::Text {
                            value: Some(text),
                        } => text_parts.push(text),
                        Section::Reasoning {
                            value: Some(text),
                        } => reasoning_parts.push(text),
                        Section::ToolCall {
                            value: Some(value),
                        } => {
                            if recovery && let Some(text) = demoted_tool_call_text(&value) {
                                text_parts.push(text);
                                continue;
                            }
                            let mut value = value;
                            if recovery
                                && followed[index]
                                && let Some(object) = value.as_object_mut()
                                && object.contains_key(RAW_KEY)
                            {
                                object.insert(TRAILING_KEY.to_string(), Value::Bool(true));
                            }
                            match serde_json::from_value::<ToolCall>(value.clone()) {
                                Ok(value) => tool_calls.push(ChatContentBlock::ToolCall {
                                    value,
                                }),
                                // Llama 3.2 may echo a result as a pseudo call such as `{"time":"17:03","return":"time"}`.
                                // Only treat that positively identified shape as text;
                                // malformed calls must remain candidates so the turn retains its ToolCalls finish reason.
                                Err(_) => {
                                    if is_tool_call_result_echo(&value) {
                                        text_parts.push(value.to_string());
                                    } else {
                                        tool_calls.push(ChatContentBlock::ToolCallCandidate {
                                            value: value.into(),
                                            identifier: None,
                                        });
                                    }
                                },
                            }
                        },
                        Section::ToolCall {
                            value: None,
                        } => {
                            tool_calls.push(ChatContentBlock::ToolCallCandidate {
                                value: Value::Null.into(),
                                identifier: None,
                            });
                        },
                        Section::ToolCallResult {
                            value: Some(value),
                        } => {
                            let (name, value) = tool_call_result_parts(value);
                            tool_call_results.push(ChatContentBlock::ToolCallResult {
                                identifier: None,
                                name,
                                value: value.into(),
                            });
                        },
                        _ => {},
                    }
                }

                // Keep reasoning byte-for-byte: Muse-Glimmer emits significant trailing whitespace
                // that its template does not restore when the message is rendered again.
                let reasoning = reasoning_parts.concat();

                // Text sections may include separators owned by the template rather than the reply
                // (for example Qwen's newlines around <think>), so keep them out of visible content.
                let text = text_parts.concat();
                let text = if preserve_whitespace {
                    text
                } else {
                    text.trim().to_owned()
                };

                let mut blocks = Vec::new();
                if !reasoning.trim().is_empty() || (preserve_whitespace && !reasoning.is_empty()) {
                    blocks.push(ChatContentBlock::Reasoning {
                        value: reasoning,
                    });
                }
                if !text.is_empty() {
                    blocks.push(ChatContentBlock::Text {
                        value: text,
                    });
                }
                blocks.extend(tool_calls);
                blocks.extend(tool_call_results);
                blocks
            },
        }
    }
}

fn is_tool_call_result_echo(value: &Value) -> bool {
    let Some(object) = value.as_object() else {
        return false;
    };
    let Some(Value::String(returned_field)) = object.get(RETURN_KEY) else {
        return false;
    };
    returned_field != RETURN_KEY && object.contains_key(returned_field)
}

// Parsers may emit tool results as `{"name": ..., "value": ...}` (e.g. functiongemma, gemma-4);
// renderers need the function name to reproduce the `response:<name>{...}` form.
fn tool_call_result_parts(value: Value) -> (Option<String>, Value) {
    match value {
        Value::Object(mut map)
            if map.len() == 2 && map.get(NAME_KEY).is_some_and(Value::is_string) && map.contains_key(VALUE_KEY) =>
        {
            let name = match map.remove(NAME_KEY) {
                Some(Value::String(name)) => Some(name),
                _ => None,
            };
            let value = map.remove(VALUE_KEY).unwrap_or(Value::Null);
            (name, value)
        },
        other => (None, other),
    }
}

#[cfg(test)]
#[path = "../../../../../unit/chat/hanashi/messages/streamed/content.rs"]
mod tests;
