use std::{
    convert::Infallible,
    time::{SystemTime, UNIX_EPOCH},
};

use rocket::{
    Request,
    http::Method,
    request::{FromRequest, Outcome},
};
use uuid::Uuid;

pub struct RequestInfo {
    pub method: Method,
    pub uri: String,
    pub id: String,
    pub created_at: i64,
    pub span: tracing::Span,
}

impl RequestInfo {
    pub fn new(
        method: Method,
        uri: String,
    ) -> Self {
        let id = Uuid::new_v4().simple().to_string();
        let span = tracing::info_span!(parent: None, "request", request_id = &id[..8]);
        Self {
            method,
            uri,
            id,
            span,
            created_at: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|duration| duration.as_secs() as i64)
                .unwrap_or(0),
        }
    }
}

#[rocket::async_trait]
impl<'a> FromRequest<'a> for &'a RequestInfo {
    type Error = Infallible;

    async fn from_request(request: &'a Request<'_>) -> Outcome<Self, Self::Error> {
        Outcome::Success(request.local_cache(|| RequestInfo::new(request.method(), request.uri().to_string())))
    }
}

/// Header that opts one request out of the prefix cache (debugging numerics/parity).
pub const CACHE_HEADER: &str = "X-M4-Cache";

/// Header that opts one request out of `lfm3-sidecar` tool-output summarization
/// (e.g. local subagents that already bound tool outputs with their own character budget).
pub const TOOL_FILTER_HEADER: &str = "X-M4-Tool-Filter";

/// True when the header value is `off` (case-insensitive, surrounding whitespace ignored).
fn header_is_off(value: Option<&str>) -> bool {
    value.is_some_and(|value| value.trim().eq_ignore_ascii_case("off"))
}

/// Request guard for `X-M4-Cache: off`: the request neither reads nor writes the prefix cache.
/// Absent (or any other value) leaves the default behaviour unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheBypass(pub bool);

#[rocket::async_trait]
impl<'a> FromRequest<'a> for CacheBypass {
    type Error = Infallible;

    async fn from_request(request: &'a Request<'_>) -> Outcome<Self, Self::Error> {
        Outcome::Success(CacheBypass(header_is_off(request.headers().get_one(CACHE_HEADER))))
    }
}

/// Request guard for `X-M4-Tool-Filter: off`: keeps raw `tool` messages intact for this request
/// instead of summarizing oversized outputs through `lfm3-sidecar`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ToolFilterBypass(pub bool);

#[rocket::async_trait]
impl<'a> FromRequest<'a> for ToolFilterBypass {
    type Error = Infallible;

    async fn from_request(request: &'a Request<'_>) -> Outcome<Self, Self::Error> {
        Outcome::Success(ToolFilterBypass(header_is_off(request.headers().get_one(TOOL_FILTER_HEADER))))
    }
}

#[cfg(test)]
mod tests {
    use super::header_is_off;

    #[test]
    fn opt_out_headers_are_case_insensitive_and_opt_in() {
        for off in ["off", "OFF", "Off", " off "] {
            assert!(header_is_off(Some(off)), "{off:?}");
        }
        for other in [None, Some(""), Some("on"), Some("offf"), Some("0")] {
            assert!(!header_is_off(other), "{other:?}");
        }
    }
}
