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
