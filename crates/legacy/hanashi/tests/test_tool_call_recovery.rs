use std::sync::Arc;

use hanashi::{
    Encoding as _,
    chat::hanashi::{HanashiEncodingImpl, config::HanashiConfig, messages::streamed::set_tool_call_recovery},
};
use shoji::types::session::chat::{ChatContentBlock, ChatMessage};
use tokenizers::{AddedToken, Tokenizer, models::bpe::BPE, pre_tokenizers::byte_level::ByteLevel};

fn encoding(config: HanashiConfig) -> HanashiEncodingImpl {
    encoding_with_eos(config, "<eos>")
}

#[allow(dead_code)]
fn encoding_with_eos(
    config: HanashiConfig,
    eos: &str,
) -> HanashiEncodingImpl {
    let mut config = config.resolve().unwrap();
    let mut alphabet: Vec<_> = ByteLevel::alphabet().into_iter().collect();
    alphabet.sort_unstable();
    let vocabulary: [(String, u32); 256] = alphabet
        .into_iter()
        .enumerate()
        .map(|(index, value)| (value.to_string(), index as u32))
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    let model = BPE::builder().vocab_and_merges(vocabulary, Vec::new()).build().unwrap();
    let mut tokenizer = Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(ByteLevel::new(false, false, false)));
    tokenizer.with_decoder(Some(ByteLevel::new(false, false, false)));
    tokenizer.add_tokens(
        &["system", "user", "assistant", "tool", "model", "inspect"].map(|value| AddedToken::from(value, false)),
    );
    let mut markers = config.parsing.framing_config().tokens;
    markers.extend(["<bos>".to_string(), eos.to_string()]);
    if let Some(image_pad) = &config.tokens.image_pad_token {
        markers.push(image_pad.clone());
    }
    tokenizer.add_special_tokens(&markers.into_iter().map(|value| AddedToken::from(value, true)).collect::<Vec<_>>());
    config.tokens.bos_token_id = tokenizer.token_to_id("<bos>");
    config.tokens.eos_token_id = tokenizer.token_to_id(eos);
    HanashiEncodingImpl::new(
        HanashiConfig::Custom {
            config,
        },
        Arc::new(tokenizer),
    )
    .unwrap()
}

/// Serializes the tests: recovery is a process-wide switch.
static RECOVERY: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn token_ids(
    encoding: &HanashiEncodingImpl,
    text: &str,
) -> Vec<u32> {
    encoding.tokenize(text).unwrap().into_iter().map(|id| id as u32).collect()
}

/// A Qwen4 reply decoded in `chunks`, the way the backend hands tokens over.
fn decode_chunked(
    completion: &str,
    chunks: &[usize],
) -> Vec<ChatContentBlock> {
    let mut encoding = encoding(HanashiConfig::Qwen4);
    encoding.encode(vec![ChatMessage::user().with_text("hi".to_string())]).unwrap();
    let ids = token_ids(&encoding, completion);
    let mut start = 0;
    for &end in chunks.iter().chain(std::iter::once(&ids.len())) {
        let end = end.clamp(start, ids.len());
        if end > start {
            encoding.decode(ids[start..end].iter().map(|&id| id as _).collect()).unwrap();
            start = end;
        }
    }
    encoding.state().messages.last().unwrap().content.clone()
}

fn assert_identical_at_every_split(completion: &str) -> Vec<ChatContentBlock> {
    let encoding = encoding(HanashiConfig::Qwen4);
    let count = token_ids(&encoding, completion).len();
    let one_by_one: Vec<usize> = (1..count).collect();
    let expected = decode_chunked(completion, &one_by_one);
    assert_eq!(decode_chunked(completion, &[]), expected, "single chunk differs");
    for split in 1..count {
        assert_eq!(decode_chunked(completion, &[split]), expected, "two chunks split at token {split} differ");
    }
    for size in 2..=7 {
        let chunks: Vec<usize> = (size..count).step_by(size).collect();
        assert_eq!(decode_chunked(completion, &chunks), expected, "chunks of {size} tokens differ");
    }
    expected
}

#[test]
fn normal_tool_call_is_identical_at_every_token_boundary() {
    let _guard = RECOVERY.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    set_tool_call_recovery(true);
    let blocks = assert_identical_at_every_split(
        "plan the edit, caf\u{e9} first\n</think>\n\nChecking.\n\n<tool_call>\n<function=inspect>\n<parameter=options>\n{\"a\": 1}\n</parameter>\n</function>\n</tool_call><|im_end|>",
    );
    let message = ChatMessage {
        content: blocks,
        ..ChatMessage::assistant()
    };
    assert_eq!(message.reasoning().unwrap(), "plan the edit, caf\u{e9} first\n");
    assert_eq!(message.text().unwrap(), "Checking.");
    let calls = message.tool_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "inspect");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&calls[0].arguments.json).unwrap(),
        serde_json::json!({"options": "{\"a\": 1}"})
    );
}

#[test]
fn quoted_tag_explanation_is_identical_at_every_token_boundary() {
    let _guard = RECOVERY.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    set_tool_call_recovery(true);
    let blocks = assert_identical_at_every_split(
        "explain the format\n</think>\n\nA call opens with <tool_call> and names <function=NAME> before its <parameter=KEY> values.<|im_end|>",
    );
    let message = ChatMessage {
        content: blocks,
        ..ChatMessage::assistant()
    };
    assert!(message.tool_calls().is_empty(), "{:?}", message.content);
    assert!(!message.content.iter().any(|block| matches!(block, ChatContentBlock::ToolCallCandidate { .. })));
    assert_eq!(message.reasoning().unwrap(), "explain the format\n");
    assert_eq!(
        message.text().unwrap(),
        "A call opens with <tool_call> and names <function=NAME> before its <parameter=KEY> values."
    );
}

#[test]
fn quoted_group_explanation_is_identical_at_every_token_boundary() {
    let _guard = RECOVERY.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    set_tool_call_recovery(true);
    let blocks = assert_identical_at_every_split(
        "explain\n</think>\n\nWrap it: <tool_call>\n<function=NAME>\nthen the parameters</tool_call> and that is all.<|im_end|>",
    );
    let message = ChatMessage {
        content: blocks,
        ..ChatMessage::assistant()
    };
    assert!(message.tool_calls().is_empty(), "{:?}", message.content);
    assert_eq!(
        message.text().unwrap(),
        "Wrap it: <tool_call>\n<function=NAME>\nthen the parameters</tool_call> and that is all."
    );
}

#[test]
fn quoted_group_is_a_malformed_candidate_when_recovery_is_off() {
    let _guard = RECOVERY.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    set_tool_call_recovery(false);
    let blocks = decode_chunked("x\n</think>\n\nWrap it: <tool_call>just words</tool_call> done.<|im_end|>", &[]);
    assert!(blocks.iter().any(|block| matches!(block, ChatContentBlock::ToolCallCandidate { .. })), "{blocks:?}");
}
