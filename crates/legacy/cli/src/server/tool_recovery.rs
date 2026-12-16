//! Fail-closed recovery of Qwen4 tool calls that drifted out of the trained format.
//!
//! Qwen4 follow-up calls sometimes come out as `function_calls>` with `<invoke name="X">` and
//! `<parameter name="k">v</parameter>`, as `function=X>` without its leading `<`, or with a
//! function header that lost its closing `>`. A drifted call is turned into a tool call only when
//! every check passes; otherwise the reply is left exactly as the parser produced it:
//!
//! - the call is the last thing in the reply (the caller only asks when the reply finished with
//!   `stop`, or when its tool-call group could not be parsed);
//! - no code fence or indented code block comes before it;
//! - the tool is one the request declared;
//! - string parameters are kept verbatim, other parameters are complete JSON of the declared type,
//!   no parameter repeats, and the arguments pass the declared JSON schema.

use std::collections::HashMap;

use serde_json::{Map, Value as Json};
use uuid::Uuid;
use uzu::types::{
    basic::{ToolCall, Value},
    session::chat::{ChatContentBlock, ChatMessage},
};

use super::chat_tool_calls::{OaiTool, ToolParameterTypes, coerce_tool_call};

const FUNCTION_CALLS: &str = "function_calls>";
const FUNCTION_CALLS_CLOSE: &str = "</function_calls>";
const INVOKE: &str = "<invoke name=\"";
const INVOKE_CLOSE: &str = "</invoke>";
const BARE_FUNCTION: &str = "function=";
const FUNCTION_CLOSE: &str = "</function>";
const PARAMETER_NAMED: &str = "<parameter name=\"";
const PARAMETER_EQ: &str = "<parameter=";
const PARAMETER_CLOSE: &str = "</parameter>";
/// What a drifted call can begin with in plain text.
const MARKERS: [&str; 3] = [FUNCTION_CALLS, INVOKE, BARE_FUNCTION];

type DriftedCall = (String, Vec<(String, String)>);

#[derive(Clone)]
pub struct ToolRecovery {
    schemas: HashMap<String, Json>,
    types: ToolParameterTypes,
}

pub struct Recovered {
    /// The reply text with the recovered call cut out.
    pub text: String,
    pub calls: Vec<ToolCall>,
}

impl ToolRecovery {
    /// With no declared tool nothing can be recovered into a call, but the switch is still on.
    pub fn new(
        tools: &[&OaiTool],
        types: ToolParameterTypes,
    ) -> Self {
        let schemas: HashMap<String, Json> = tools
            .iter()
            .map(|tool| {
                let schema = tool
                    .function
                    .parameters
                    .as_ref()
                    .and_then(|parameters| serde_json::from_str::<Json>(&parameters.json).ok())
                    .unwrap_or_else(|| serde_json::json!({"type": "object"}));
                (tool.function.name.clone(), schema)
            })
            .collect();
        Self {
            schemas,
            types,
        }
    }

    /// `candidates` are the unfinished tool-call blocks of the reply, as the session reports them.
    pub fn recover(
        &self,
        text: &str,
        candidates: &[String],
    ) -> Option<Recovered> {
        let (kept, before, drifted) = match candidates {
            [] => {
                let (start, drifted) = first_drifted_call(text)?;
                (text[..start].trim_end().to_string(), &text[..start], drifted)
            },
            [candidate] => {
                let value: Json = serde_json::from_str(candidate).ok()?;
                let object = value.as_object()?;
                // The parser marks a group that more text follows: not the last thing.
                if object.get("trailing") == Some(&Json::Bool(true)) {
                    return None;
                }
                let raw = object.get("raw")?.as_str()?;
                (text.to_string(), text, read_drifted_calls(raw.trim())?)
            },
            _ => return None,
        };
        if follows_code(before) {
            return None;
        }
        let calls = drifted
            .into_iter()
            .map(|(name, parameters)| self.strict_call(name, parameters))
            .collect::<Option<Vec<_>>>()?;
        (!calls.is_empty()).then_some(Recovered {
            text: kept,
            calls,
        })
    }

    fn strict_call(
        &self,
        name: String,
        parameters: Vec<(String, String)>,
    ) -> Option<ToolCall> {
        let schema = self.schemas.get(&name)?;
        let mut arguments = Map::new();
        for (key, value) in &parameters {
            if arguments.insert(key.clone(), Json::String(value.clone())).is_some() {
                return None;
            }
        }
        let call = ToolCall {
            identifier: Some(Uuid::new_v4().to_string()),
            name,
            arguments: Value {
                json: Json::Object(arguments).to_string(),
            },
        };
        let call = coerce_tool_call(&call, &self.types);
        let typed: Map<String, Json> = serde_json::from_str(&call.arguments.json).ok()?;
        for (key, raw) in &parameters {
            let value = typed.get(key)?;
            // A coerced value must be complete JSON as written: the coercion also repairs quotes
            // and Python-style booleans, which a drifted call has not earned.
            if *value != Json::String(raw.clone()) && serde_json::from_str::<Json>(raw.trim()).ok()? != *value {
                return None;
            }
        }
        jsonschema::validator_for(schema).ok()?.is_valid(&Json::Object(typed)).then_some(call)
    }
}

/// The unfinished tool-call blocks of a reply as the text the session reports for them.
pub fn candidate_texts(message: &ChatMessage) -> Vec<String> {
    message
        .content
        .iter()
        .filter_map(|block| match block {
            ChatContentBlock::ToolCallCandidate {
                value,
                ..
            } => Some(serde_json::from_str::<String>(&value.json).unwrap_or_else(|_| value.json.clone())),
            _ => None,
        })
        .collect()
}

/// Where a drifted call starts, with the calls read from there to the end of the text. Only the
/// first marker counts: when it does not read as a call running to the end (an earlier quoted
/// marker, an earlier call, text after it) the reply is left alone.
fn first_drifted_call(text: &str) -> Option<(usize, Vec<DriftedCall>)> {
    let start = MARKERS
        .iter()
        .flat_map(|marker| text.match_indices(marker).map(|(index, _)| index))
        .filter(|&index| at_boundary(text, index))
        .min()?;
    Some((start, read_drifted_calls(&text[start..])?))
}

fn at_boundary(
    text: &str,
    index: usize,
) -> bool {
    text[..index].chars().next_back().is_none_or(char::is_whitespace)
}

/// True when a code fence, or an indented code block, comes before the call.
fn follows_code(before: &str) -> bool {
    // The last line is the one the call starts on, so its indentation counts even when blank.
    let last_line = before.rsplit('\n').next().unwrap_or_default();
    before.contains("```")
        || before.contains("~~~")
        || last_line.expand_tabs_width() >= 4
        || before.split('\n').any(|line| !line.trim().is_empty() && line.expand_tabs_width() >= 4)
}

trait IndentWidth {
    fn expand_tabs_width(&self) -> usize;
}

impl IndentWidth for str {
    fn expand_tabs_width(&self) -> usize {
        let mut width = 0;
        for character in self.chars() {
            match character {
                ' ' => width += 1,
                '\t' => width += 4 - width % 4,
                _ => break,
            }
        }
        width
    }
}

fn skip_whitespace(
    text: &str,
    position: usize,
) -> usize {
    position + (text.len() - position - text[position..].trim_start().len())
}

fn is_name_char(character: char) -> bool {
    character.is_alphanumeric() || matches!(character, '_' | '-' | '.' | ':' | '/')
}

/// Reads `body` as drifted calls that run to its end, or `None`.
fn read_drifted_calls(body: &str) -> Option<Vec<DriftedCall>> {
    let wrapped = body.starts_with(FUNCTION_CALLS);
    let mut position = if wrapped {
        skip_whitespace(body, FUNCTION_CALLS.len())
    } else {
        0
    };
    let mut calls = Vec::new();
    loop {
        let rest = &body[position..];
        let (name, close, after_head) = if let Some(after) = rest.strip_prefix(INVOKE) {
            let end = after.find("\">")?;
            (&after[..end], INVOKE_CLOSE, position + INVOKE.len() + end + 2)
        } else if wrapped {
            break;
        } else {
            let after = rest.strip_prefix('<').unwrap_or(rest).strip_prefix(BARE_FUNCTION)?;
            let length = after.find(|character| !is_name_char(character))?;
            let (name, tail) = after.split_at(length);
            let header = rest.len() - after.len() + length;
            if tail.starts_with('>') {
                (name, FUNCTION_CLOSE, position + header + 1)
            } else if rest.starts_with('<') && tail.starts_with(char::is_whitespace) {
                // `<function=NAME` that lost its `>`: a parameter must follow straight away.
                let next = skip_whitespace(body, position + header);
                if !body[next..].starts_with(PARAMETER_EQ) {
                    return None;
                }
                (name, FUNCTION_CLOSE, next)
            } else {
                return None;
            }
        };
        if name.is_empty() || !name.chars().all(is_name_char) {
            return None;
        }
        position = skip_whitespace(body, after_head);
        let mut parameters = Vec::new();
        loop {
            let rest = &body[position..];
            let (key, value_start, named) = if let Some(after) = rest.strip_prefix(PARAMETER_NAMED) {
                let end = after.find("\">")?;
                (&after[..end], position + PARAMETER_NAMED.len() + end + 2, true)
            } else if let Some(after) = rest.strip_prefix(PARAMETER_EQ) {
                let end = after.find('>')?;
                (&after[..end], position + PARAMETER_EQ.len() + end + 1, false)
            } else {
                break;
            };
            let end = value_start + body[value_start..].find(PARAMETER_CLOSE)?;
            let mut value = &body[value_start..end];
            if value.contains("<parameter") || value.contains("<invoke") || key.is_empty() || key.contains(['<', '>']) {
                return None;
            }
            if !named {
                value = value.strip_prefix('\n').unwrap_or(value);
                value = value.strip_suffix('\n').unwrap_or(value);
            }
            parameters.push((key.to_string(), value.to_string()));
            position = skip_whitespace(body, end + PARAMETER_CLOSE.len());
        }
        if !body[position..].starts_with(close) {
            return None;
        }
        position = skip_whitespace(body, position + close.len());
        calls.push((name.to_string(), parameters));
        if !wrapped {
            break;
        }
    }
    let tail = body[position..].trim_end();
    let valid_end = if wrapped {
        tail.is_empty() || tail == FUNCTION_CALLS_CLOSE
    } else {
        tail.is_empty()
    };
    (valid_end && !calls.is_empty()).then_some(calls)
}

/// How much of `text` may be streamed to the client: everything before a point where a drifted call
/// could be starting (a marker at a word boundary, or the beginning of one at the very end).
pub fn hold_boundary(text: &str) -> usize {
    let mut limit = text.len();
    for marker in MARKERS {
        if let Some(index) = text.match_indices(marker).map(|(index, _)| index).find(|&index| at_boundary(text, index))
        {
            limit = limit.min(index);
        }
        for length in 1..marker.len() {
            let index = text.len().saturating_sub(length);
            if text.len() >= length && text.ends_with(&marker[..length]) && at_boundary(text, index) {
                limit = limit.min(index);
            }
        }
    }
    limit
}

#[cfg(test)]
#[path = "../../unit/server/tool_recovery_test.rs"]
mod tests;
