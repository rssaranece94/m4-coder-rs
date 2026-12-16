use std::{
    sync::atomic::{AtomicU64, Ordering},
    time::Instant,
};

use rocket::{
    Data, Request,
    fairing::{Fairing, Info, Kind},
    get,
    http::{Method, Status, uri::Origin},
    response::status,
    serde::json::Json,
};

use crate::server::error::{OaiError, OaiErrorResponse};

/// Internal route every unauthenticated request is rewritten to.
pub const UNAUTHORIZED_PATH: &str = "/__unauthorized";

/// At most one rejected-request warning per this long; the rest are only counted.
const REJECTION_LOG_INTERVAL_MS: u64 = 10_000;
/// `RejectionLimiter::last_logged_ms` before the first log.
const REJECTION_NEVER_LOGGED: u64 = u64::MAX;

/// Whether a rejection at `now_ms` may be logged given the last logged one. Pure so the
/// policy is testable without a clock.
fn rejection_log_due(
    last_logged_ms: u64,
    now_ms: u64,
    interval_ms: u64,
) -> bool {
    last_logged_ms == REJECTION_NEVER_LOGGED || (now_ms >= last_logged_ms && now_ms - last_logged_ms >= interval_ms)
}

/// Lock-free rate limiter for the rejected-request warning: a scanner or a misconfigured
/// client can send thousands of rejections a second, and each would otherwise be a log line.
struct RejectionLimiter {
    interval_ms: u64,
    last_logged_ms: AtomicU64,
    suppressed: AtomicU64,
}

impl RejectionLimiter {
    fn new(interval_ms: u64) -> Self {
        Self {
            interval_ms,
            last_logged_ms: AtomicU64::new(REJECTION_NEVER_LOGGED),
            suppressed: AtomicU64::new(0),
        }
    }

    /// `Some(n)`: log now; `n` rejections were suppressed since the previous log.
    /// `None`: stay quiet, this rejection was counted.
    fn record(
        &self,
        now_ms: u64,
    ) -> Option<u64> {
        let mut last = self.last_logged_ms.load(Ordering::Relaxed);
        loop {
            if !rejection_log_due(last, now_ms, self.interval_ms) {
                self.suppressed.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            match self.last_logged_ms.compare_exchange_weak(last, now_ms, Ordering::AcqRel, Ordering::Relaxed) {
                Ok(_) => return Some(self.suppressed.swap(0, Ordering::AcqRel)),
                Err(current) => last = current,
            }
        }
    }
}

/// Requires `Authorization: Bearer <key>` on every request when attached.
pub struct ApiKeyFairing {
    key: String,
    started: Instant,
    rejections: RejectionLimiter,
}

impl ApiKeyFairing {
    pub fn new(key: String) -> Self {
        Self {
            key,
            started: Instant::now(),
            rejections: RejectionLimiter::new(REJECTION_LOG_INTERVAL_MS),
        }
    }
}

#[rocket::async_trait]
impl Fairing for ApiKeyFairing {
    fn info(&self) -> Info {
        Info {
            name: "API key authentication",
            kind: Kind::Request,
        }
    }

    async fn on_request(
        &self,
        request: &mut Request<'_>,
        _data: &mut Data<'_>,
    ) {
        if request.uri().path() == UNAUTHORIZED_PATH {
            return;
        }
        let authorized = request
            .headers()
            .get_one("Authorization")
            .and_then(bearer_token)
            .is_some_and(|token| constant_time_eq(token.as_bytes(), self.key.as_bytes()));
        if !authorized {
            // Never log headers or the key: only what was asked for. Rate limited, see RejectionLimiter.
            let now_ms = u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX - 1);
            if let Some(suppressed) = self.rejections.record(now_ms) {
                tracing::warn!(
                    suppressed,
                    "rejected unauthenticated request: {} {} ({suppressed} more rejected since the last warning, at most one warning per {}s)",
                    request.method(),
                    request.uri().path(),
                    REJECTION_LOG_INTERVAL_MS / 1_000,
                );
            }
            // A fairing cannot answer a request itself; reroute it to the 401 responder.
            request.set_method(Method::Get);
            request.set_uri(Origin::parse(UNAUTHORIZED_PATH).expect("static path is a valid origin"));
        }
    }
}

#[get("/__unauthorized")]
pub fn unauthorized() -> status::Custom<Json<OaiErrorResponse>> {
    status::Custom(
        Status::Unauthorized,
        Json(OaiErrorResponse {
            error: OaiError {
                message: "Incorrect API key provided".to_string(),
                kind: "invalid_request_error".to_string(),
                param: None,
                code: Some("invalid_api_key".to_string()),
            },
        }),
    )
}

/// Decides the API key from the `--api-key` flag and the `M4_CODER_API_KEY` value. A flag
/// wins over the environment. A provided-but-blank key is an error: treating it as "unset"
/// would silently run the server without authentication.
pub fn resolve_api_key(
    flag: Option<String>,
    env: Option<String>,
) -> Result<Option<String>, String> {
    let (source, key) = match (flag, env) {
        (Some(key), _) => ("--api-key", key),
        (None, Some(key)) => ("M4_CODER_API_KEY", key),
        (None, None) => return Ok(None),
    };
    if key.trim().is_empty() {
        return Err(format!("{source} is set but empty; refusing to start without authentication"));
    }
    Ok(Some(key))
}

fn bearer_token(header: &str) -> Option<&str> {
    let (scheme, token) = header.split_once(' ')?;
    scheme.eq_ignore_ascii_case("bearer").then_some(token)
}

/// Compares every byte of both values regardless of where they first differ.
fn constant_time_eq(
    left: &[u8],
    right: &[u8],
) -> bool {
    let mut difference = left.len() ^ right.len();
    for index in 0..left.len().max(right.len()) {
        difference |= usize::from(left.get(index).copied().unwrap_or(0) ^ right.get(index).copied().unwrap_or(0));
    }
    difference == 0
}

#[cfg(test)]
#[path = "../../unit/server/auth_test.rs"]
mod tests;
