// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! `POST /v1/messages` and `/v1/messages/count_tokens`: converted to chat and
//! routed by [`chat_completions`]; the reply is converted on the outer body.
//! Every non-2xx body gets the Anthropic error envelope.

use std::sync::Arc;

use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, Response, StatusCode};
use axum::middleware::Next;
use axum::response::IntoResponse;
use bytes::Bytes;

use crate::off_worker;
use crate::protocol::anthropic::{
    self, response::chat_to_message, stream::MessagesStream, EchoContext,
};
use crate::protocol::sse::transduce_body;
use crate::server::app_context::AppContext;
use crate::server::error::ApiError;
use crate::server::routes::chat::{chat_completions, enforce_minimax_m31_thinking};
use crate::server::routes::reply::{
    is_sse, model_supports_inline_system, rebuild, MAX_REPLY_BYTES,
};
use crate::server::routes::tokenize::served_tokenizer;

pub(crate) async fn messages(
    State(ctx): State<Arc<AppContext>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response<Body> {
    let inline_system = model_supports_inline_system(&ctx);
    let prepared = off_worker::run_for_body(body.len(), || {
        let converted = parse(&ctx, &body, false, inline_system)?;
        let chat_body = Bytes::from(serde_json::to_vec(&converted.chat).expect("serialize chat"));
        Ok::<_, ApiError>((converted, chat_body))
    });
    let (converted, chat_body) = match prepared {
        Ok(c) => c,
        Err(e) => return adapt(e.into_response(), None).await,
    };
    let resp = match chat_completions(State(ctx), headers, chat_body).await {
        Ok(r) => r,
        Err(e) => e.into_response(),
    };
    adapt(resp, Some((converted.echo, converted.stream))).await
}

/// Counted with the model's chat encoder; image tokens are not included.
pub(crate) async fn count_tokens(
    State(ctx): State<Arc<AppContext>>,
    body: Bytes,
) -> Response<Body> {
    let inline_system = model_supports_inline_system(&ctx);
    let mut converted =
        match off_worker::run_for_body(body.len(), || parse(&ctx, &body, true, inline_system)) {
            Ok(c) => c,
            Err(e) => return adapt(e.into_response(), None).await,
        };
    let model = ctx.config.model.id.as_str();
    if let Err(e) = served_tokenizer(&ctx) {
        return adapt(e.into_response(), None).await;
    }
    if ctx.tokenizers.is_minimax_m31(model) {
        if let Err(e) = enforce_minimax_m31_thinking(&mut converted.chat) {
            return adapt(e.into_response(), None).await;
        }
    }
    // No raw-text fallback: a count without template and tool overhead is wrong.
    match ctx.tokenizers.encode_chat(model, &converted.chat) {
        Some(ids) => axum::Json(serde_json::json!({"input_tokens": ids.len()})).into_response(),
        None => (
            StatusCode::INTERNAL_SERVER_ERROR,
            [(header::CONTENT_TYPE, "application/json")],
            anthropic::error_body(
                500,
                "could not render the request with the model's chat template",
            ),
        )
            .into_response(),
    }
}

fn parse(
    ctx: &AppContext,
    body: &Bytes,
    count_only: bool,
    inline_system: bool,
) -> Result<anthropic::Converted, ApiError> {
    let req: serde_json::Value = serde_json::from_slice(body)
        .map_err(|e| ApiError::BadRequest(format!("request body is not valid JSON: {e}")))?;
    let mut converted =
        anthropic::to_chat(req, count_only, inline_system).map_err(ApiError::BadRequest)?;
    let requested = converted.chat["model"].as_str().expect("validated model");
    let model = ctx
        .config
        .model
        .canonical_alias(requested)
        .unwrap_or_else(|| requested.to_owned());
    ctx.tokenizers
        .normalize_chat_request(&model, &mut converted.chat)
        .map_err(ApiError::BadRequest)?;
    Ok(converted)
}

/// `echo` is `Some((echo, streaming))`, `None` on the error paths.
async fn adapt(resp: Response<Body>, echo: Option<(EchoContext, bool)>) -> Response<Body> {
    let (mut parts, body) = resp.into_parts();
    if let Some((echo, true)) = &echo {
        if parts.status.is_success() && is_sse(&parts) {
            parts.headers.remove(header::CONTENT_LENGTH);
            return Response::from_parts(
                parts,
                transduce_body(body, MessagesStream::new(echo.clone())),
            );
        }
    }

    let status = parts.status.as_u16();
    let bytes = match axum::body::to_bytes(body, MAX_REPLY_BYTES).await {
        Ok(b) => b,
        Err(e) => {
            tracing::warn!(error = %e, "messages: failed to read upstream reply");
            parts.status = StatusCode::BAD_GATEWAY;
            return rebuild(
                parts,
                anthropic::error_body(502, "failed to read the upstream reply"),
            );
        }
    };
    if !parts.status.is_success() {
        return rebuild(parts, anthropic::wrap_error_body(&bytes, status));
    }
    let Some((echo, _)) = echo else {
        return Response::from_parts(parts, Body::from(bytes));
    };
    // A non-streaming reply can be as large as a request body.
    off_worker::run_for_body(bytes.len(), || {
        match serde_json::from_slice::<serde_json::Value>(&bytes) {
            Ok(chat) => {
                let body = serde_json::to_vec(&chat_to_message(&chat, &echo)).expect("serialize");
                rebuild(parts, body)
            }
            Err(e) => {
                tracing::warn!(error = %e, "messages: upstream reply is not JSON");
                parts.status = StatusCode::BAD_GATEWAY;
                rebuild(
                    parts,
                    anthropic::error_body(502, "upstream reply is not a valid chat completion"),
                )
            }
        }
    })
}

/// The body limit rejects oversized requests before the handler runs; give
/// that plain-text 413 the Anthropic envelope too.
pub(crate) async fn envelope_413(req: Request, next: Next) -> Response<Body> {
    let resp = next.run(req).await;
    let is_json = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .is_some_and(|ct| ct.as_bytes().starts_with(b"application/json"));
    if resp.status() != StatusCode::PAYLOAD_TOO_LARGE || is_json {
        return resp;
    }
    let (parts, _) = resp.into_parts();
    rebuild(
        parts,
        anthropic::error_body(413, "request body is too large"),
    )
}

#[cfg(test)]
mod compatibility_tests {
    use super::*;
    use crate::tokenizer::chat_formatter::ChatFormatter;
    use serde_json::{json, Value};

    fn request(model: &str) -> Value {
        json!({"model": model, "max_tokens": 1,
        "tools": [{"name":"Read", "input_schema":{"type":"object"}, "defer_loading":true}],
        "messages": [
            {"role":"assistant", "content":[{"type":"tool_use", "id":"c1", "name":"ToolSearch", "input":{}}]},
            {"role":"user", "content":[{"type":"tool_result", "tool_use_id":"c1",
                "content":[{"type":"tool_reference", "tool_name":"Read"}, {"type":"text", "text":"keep"}]}]}
        ]})
    }

    fn deepseek_context(alias: &str) -> AppContext {
        let mut ctx = AppContext::stub();
        ctx.config.model.id = alias.into();
        ctx.tokenizers.attach_chat_formatter_for_test(
            alias,
            ChatFormatter::deepseek_native(Some("deepseek_v41"), alias).unwrap(),
        );
        ctx
    }

    #[test]
    fn loaded_model_handles_aliases_before_forwarding_and_counting() {
        let mut ctx = deepseek_context("loaded-v41");
        ctx.config.model.aliases = vec!["renamed-service".into()];
        let body = Bytes::from(request("renamed-service").to_string());
        let mut chat = parse(&ctx, &body, false, false).unwrap().chat;
        let count = parse(&ctx, &body, true, false).unwrap().chat;
        assert_eq!(chat["messages"], count["messages"]);
        assert_eq!(chat["tools"], count["tools"]);
        assert!(!chat.to_string().contains("tool_reference"));
        assert!(chat["tools"][0].get("defer_loading").is_none());
        let text = chat["messages"].to_string();
        assert!(text.contains("parameters") && text.contains("keep"));
        let before = chat.clone();
        ctx.tokenizers
            .normalize_chat_request("loaded-v41", &mut chat)
            .unwrap();
        assert_eq!(before, chat, "normalization must be idempotent");
    }

    #[test]
    fn a_served_name_alone_never_selects_deepseek_semantics() {
        let mut ctx = AppContext::stub();
        ctx.config.model.id = "deepseek-flash-1017".into();
        let body = Bytes::from(request("deepseek-flash-1017").to_string());
        let chat = parse(&ctx, &body, false, false).unwrap().chat;
        assert!(chat.to_string().contains("tool_reference"));
        assert_eq!(chat["tools"][0]["defer_loading"], true);
        let ctx = deepseek_context("actual-model");
        let chat = parse(&ctx, &body, false, false).unwrap().chat;
        assert!(
            chat.to_string().contains("tool_reference"),
            "an unrelated requested model must not inherit the loaded model's semantics"
        );
    }

    #[test]
    fn missing_definitions_keep_history_and_ambiguous_definitions_fail() {
        let ctx = deepseek_context("alias");
        let mut req = request("alias");
        req["tools"] = json!([]);
        let converted = parse(&ctx, &Bytes::from(req.to_string()), false, false).unwrap();
        assert!(converted.chat["messages"].to_string().contains("Read"));
        assert!(!converted.chat["messages"]
            .to_string()
            .contains("tool_reference"));
        req = request("alias");
        let duplicate = req["tools"][0].clone();
        req["tools"].as_array_mut().unwrap().push(duplicate);
        for count_only in [false, true] {
            assert!(parse(&ctx, &Bytes::from(req.to_string()), count_only, false).is_err());
        }
    }
}
