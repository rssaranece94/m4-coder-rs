use rocket::{
    http::{Header, Status},
    local::asynchronous::Client,
    routes,
};

use super::*;
use crate::server::{ServerState, handle_models};

#[rocket::post("/chat/completions")]
fn post_probe() -> &'static str {
    "reached"
}

async fn client(key: Option<&str>) -> Client {
    // Same attach order as the real server: request logging first, then authentication.
    let rocket = rocket::build()
        .attach(crate::server::log::RequestLoggingFairing)
        .manage(ServerState {
            model_name: "m".to_string(),
            advertised_models: vec!["m".to_string()],
        })
        .mount("/", routes![handle_models, unauthorized])
        .mount("/v1", routes![handle_models, post_probe]);
    let rocket = match key {
        Some(key) => rocket.attach(ApiKeyFairing::new(key.to_string())),
        None => rocket,
    };
    Client::tracked(rocket).await.unwrap()
}

#[tokio::test]
async fn no_key_configured_means_no_authentication() {
    let client = client(None).await;
    assert_eq!(client.get("/v1/models").dispatch().await.status(), Status::Ok);
    assert_eq!(client.get("/models").dispatch().await.status(), Status::Ok);
}

#[tokio::test]
async fn missing_or_wrong_key_is_401_with_openai_error_json() {
    let client = client(Some("s3cret")).await;
    for path in ["/v1/models", "/models"] {
        let response = client.get(path).dispatch().await;
        assert_eq!(response.status(), Status::Unauthorized, "{path}");
        let body: serde_json::Value = response.into_json().await.unwrap();
        assert_eq!(body["error"]["code"], "invalid_api_key");
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert!(!body.to_string().contains("s3cret"));
    }
    for header in ["Bearer wrong", "Bearer s3cre", "Bearer s3cret2", "s3cret", "Basic s3cret", "Bearer "] {
        let response = client.get("/v1/models").header(Header::new("Authorization", header)).dispatch().await;
        assert_eq!(response.status(), Status::Unauthorized, "{header}");
    }
}

#[tokio::test]
async fn correct_key_is_accepted_on_v1_and_aliases() {
    let client = client(Some("s3cret")).await;
    for path in ["/v1/models", "/models"] {
        let response = client.get(path).header(Header::new("Authorization", "Bearer s3cret")).dispatch().await;
        assert_eq!(response.status(), Status::Ok, "{path}");
    }
}

#[test]
fn constant_time_eq_compares_whole_values() {
    assert!(constant_time_eq(b"abc", b"abc"));
    assert!(constant_time_eq(b"", b""));
    assert!(!constant_time_eq(b"abc", b"abd"));
    assert!(!constant_time_eq(b"abc", b"abcd"));
    assert!(!constant_time_eq(b"abcd", b"abc"));
}

#[tokio::test]
async fn every_method_and_unknown_path_is_guarded() {
    let client = client(Some("s3cret")).await;
    let authorized = || Header::new("Authorization", "Bearer s3cret");

    assert_eq!(client.post("/v1/chat/completions").dispatch().await.status(), Status::Unauthorized);
    assert_eq!(client.options("/v1/chat/completions").dispatch().await.status(), Status::Unauthorized);
    assert_eq!(client.head("/v1/models").dispatch().await.status(), Status::Unauthorized);
    assert_eq!(client.get("/v1/does-not-exist").dispatch().await.status(), Status::Unauthorized);

    assert_eq!(client.post("/v1/chat/completions").header(authorized()).dispatch().await.status(), Status::Ok);
    assert_eq!(client.get("/v1/does-not-exist").header(authorized()).dispatch().await.status(), Status::NotFound);
    // The internal rejection route never becomes a way in.
    assert_eq!(client.get("/__unauthorized").header(authorized()).dispatch().await.status(), Status::Unauthorized);
}

#[tokio::test]
async fn bearer_scheme_is_case_insensitive() {
    let client = client(Some("s3cret")).await;
    let response = client.get("/v1/models").header(Header::new("Authorization", "bearer s3cret")).dispatch().await;
    assert_eq!(response.status(), Status::Ok);
}

#[test]
fn api_key_resolution_never_silently_disables_auth() {
    let some = |key: &str| Some(key.to_string());
    assert_eq!(resolve_api_key(None, None), Ok(None));
    assert_eq!(resolve_api_key(some("flag"), None), Ok(some("flag")));
    assert_eq!(resolve_api_key(None, some("env")), Ok(some("env")));
    assert_eq!(resolve_api_key(some("flag"), some("env")), Ok(some("flag")));
    assert!(resolve_api_key(some(""), None).is_err());
    assert!(resolve_api_key(some("   "), some("env")).is_err());
    assert!(resolve_api_key(None, some("")).is_err());
    assert!(resolve_api_key(None, some(" \t")).is_err());
}

#[test]
fn rejection_log_decision_is_due_only_after_the_interval() {
    // Never logged before: always due.
    assert!(rejection_log_due(REJECTION_NEVER_LOGGED, 0, 10_000));
    assert!(rejection_log_due(REJECTION_NEVER_LOGGED, 5, 10_000));
    // Logged at t=1000: quiet until t=11_000.
    assert!(!rejection_log_due(1_000, 1_000, 10_000));
    assert!(!rejection_log_due(1_000, 10_999, 10_000));
    assert!(rejection_log_due(1_000, 11_000, 10_000));
    assert!(rejection_log_due(1_000, 50_000, 10_000));
    // A clock that appears to go backwards never panics and never logs.
    assert!(!rejection_log_due(5_000, 1_000, 10_000));
}

#[test]
fn rejection_limiter_logs_once_per_interval_and_counts_suppressed() {
    let limiter = RejectionLimiter::new(10_000);
    // First rejection logs, nothing suppressed yet (even at t=0).
    assert_eq!(limiter.record(0), Some(0));
    // A burst inside the window is suppressed and counted.
    for second in 1..=5 {
        assert_eq!(limiter.record(second * 1_000), None);
    }
    assert_eq!(limiter.record(9_999), None);
    // The next log reports the suppressed count and resets it.
    assert_eq!(limiter.record(10_000), Some(6));
    assert_eq!(limiter.record(10_001), None);
    assert_eq!(limiter.record(20_000), Some(1));
    assert_eq!(limiter.record(30_000), Some(0));
}

#[test]
fn rejection_limiter_is_safe_under_concurrency() {
    let limiter = std::sync::Arc::new(RejectionLimiter::new(10_000));
    let logged = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let suppressed_total = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let handles: Vec<_> = (0..8)
        .map(|_| {
            let (limiter, logged, suppressed_total) =
                (limiter.clone(), logged.clone(), suppressed_total.clone());
            std::thread::spawn(move || {
                for _ in 0..1_000 {
                    // Every call is inside one window, so exactly one may log.
                    if let Some(count) = limiter.record(500) {
                        logged.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        suppressed_total.fetch_add(count, std::sync::atomic::Ordering::SeqCst);
                    }
                }
            })
        })
        .collect();
    for handle in handles {
        handle.join().unwrap();
    }
    assert_eq!(logged.load(std::sync::atomic::Ordering::SeqCst), 1);
    // The rest are still waiting to be reported by the next log.
    assert_eq!(limiter.record(20_000), Some(8 * 1_000 - 1));
}
