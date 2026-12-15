use rocket::{
    Data, Request, get,
    fairing::{Fairing, Info, Kind},
    http::{Method, Status, uri::Origin},
    response::status,
    serde::json::Json,
};

use crate::server::error::{OaiError, OaiErrorResponse};

/// Internal route every unauthenticated request is rewritten to.
pub const UNAUTHORIZED_PATH: &str = "/__unauthorized";

/// Requires `Authorization: Bearer <key>` on every request when attached.
pub struct ApiKeyFairing {
    key: String,
}

impl ApiKeyFairing {
    pub fn new(key: String) -> Self {
        Self {
            key,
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
            // Never log headers or the key: only what was asked for.
            tracing::warn!("rejected unauthenticated request: {} {}", request.method(), request.uri().path());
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
