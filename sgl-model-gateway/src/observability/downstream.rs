// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Final-body observation ported from the deployed H200 Router (dd1fd7ec24).
//! Preserve response bytes and backpressure; authoritative usage is the only token count.
use axum::body::Body;
use futures::StreamExt;
use serde_json::Value;
use std::{task::Poll, time::Instant};

pub const BOUNDS: &[f64] = &[
    0.001, 0.002, 0.005, 0.01, 0.02, 0.04, 0.08, 0.1, 0.2, 0.4, 0.6, 0.8, 1., 2., 4., 6., 8., 10.,
    20., 40., 60., 100., 200., 400., 800., 1600., 3600.,
];

#[derive(Clone, Debug)]
pub(crate) struct StreamWorker(pub String);

#[derive(Clone, Debug)]
pub(crate) struct ResponseObservation {
    pub model: String,
    pub protocol: &'static str,
    pub stream: bool,
}

#[derive(Default)]
struct MetricsRegistry {
    downstream: Registry,
}
#[derive(Default)]
struct Registry;
impl Registry {
    fn observe(
        &self,
        model: &str,
        protocol: &'static str,
        stream: bool,
        name: &'static str,
        value: f64,
    ) {
        if !value.is_finite() || value < 0. {
            return;
        }
        let metric = match name {
            "ttft" => "sgl_router_downstream_ttft_seconds",
            "tpot" => "sgl_router_downstream_tpot_seconds",
            "content_gap" => "sgl_router_downstream_content_gap_seconds",
            "max_content_gap" => "sgl_router_downstream_max_content_gap_seconds",
            "duration" => "sgl_router_downstream_duration_seconds",
            _ => return,
        };
        metrics::histogram!(metric, "model_id" => model.to_owned(), "protocol" => protocol,
                           "is_streaming" => if stream { "true" } else { "false" })
        .record(value);
    }
    fn outcome(&self, model: &str, protocol: &'static str, outcome: &'static str) {
        metrics::counter!("sgl_router_downstream_observations_total", "model_id" => model.to_owned(),
                          "protocol" => protocol, "outcome" => outcome).increment(1);
    }
}
struct Observation {
    metrics: MetricsRegistry,
    model: String,
    protocol: &'static str,
    stream: bool,
    start: Instant,
    line: Vec<u8>,
    oversize: bool,
    first: Option<f64>,
    last: Option<f64>,
    tokens: Option<u64>,
    max_gap: f64,
    terminal: bool,
    invalid: bool,
    eof: bool,
    worker: Option<String>,
    saw_error_event: bool,
    body_error: bool,
}
impl Observation {
    fn event(&mut self, line: &[u8], now: f64) {
        let Some(data) = line.strip_prefix(b"data:") else {
            return;
        };
        let data = data.trim_ascii();
        if data == b"[DONE]" {
            self.terminal = true;
            return;
        }
        if data.is_empty() {
            return;
        }
        let Ok(v) = serde_json::from_slice::<Value>(data) else {
            self.invalid = true;
            return;
        };
        if v.get("error").is_some() || v.get("type").and_then(Value::as_str) == Some("error") {
            self.invalid = true;
            self.saw_error_event = true;
        }
        for usage in [v.get("usage"), v.pointer("response/usage")]
            .into_iter()
            .flatten()
        {
            if let Some(n) = usage
                .get("completion_tokens")
                .or_else(|| usage.get("output_tokens"))
                .and_then(Value::as_u64)
            {
                self.tokens = Some(n);
            }
        }
        let kind = v.get("type").and_then(Value::as_str).unwrap_or("");
        if ["message_stop", "response.completed"].contains(&kind) {
            self.terminal = true;
        }
        let mut content = false;
        if let Some(choices) = v.get("choices").and_then(Value::as_array) {
            if choices.len() > 1
                || choices.iter().any(|c| {
                    c.get("index")
                        .and_then(Value::as_u64)
                        .is_some_and(|i| i != 0)
                })
            {
                self.invalid = true;
            }
            for c in choices {
                let d = c.get("delta").unwrap_or(c);
                content |= ["content", "reasoning_content", "reasoning", "text"]
                    .iter()
                    .any(|k| {
                        d.get(k)
                            .and_then(Value::as_str)
                            .is_some_and(|s| !s.is_empty())
                    });
                content |= d
                    .get("tool_calls")
                    .and_then(Value::as_array)
                    .is_some_and(|ts| {
                        ts.iter().any(|t| {
                            ["/function/name", "/function/arguments"].iter().any(|k| {
                                t.pointer(k)
                                    .and_then(Value::as_str)
                                    .is_some_and(|s| !s.is_empty())
                            })
                        })
                    });
            }
        }
        if kind == "content_block_delta" {
            content |= ["/delta/text", "/delta/thinking", "/delta/partial_json"]
                .iter()
                .any(|k| {
                    v.pointer(k)
                        .and_then(Value::as_str)
                        .is_some_and(|s| !s.is_empty())
                });
        }
        if [
            "response.output_text.delta",
            "response.reasoning_text.delta",
            "response.reasoning_summary_text.delta",
            "response.function_call_arguments.delta",
        ]
        .contains(&kind)
        {
            content |= v
                .get("delta")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty());
        }
        if content {
            if self.first.is_none() {
                self.first = Some(now);
                self.metrics
                    .downstream
                    .observe(&self.model, self.protocol, true, "ttft", now);
            }
            if let Some(last) = self.last {
                let gap = (now - last).max(0.);
                self.max_gap = self.max_gap.max(gap);
                self.metrics.downstream.observe(
                    &self.model,
                    self.protocol,
                    true,
                    "content_gap",
                    gap,
                );
            }
            self.last = Some(now);
        }
    }
    fn feed(&mut self, bytes: &[u8], now: f64) {
        // Bounded per-stream state; discard the whole oversized line until its newline.
        for &b in bytes {
            if b == b'\n' {
                if !self.oversize {
                    let line = std::mem::take(&mut self.line);
                    self.event(&line, now);
                }
                self.line.clear();
                self.oversize = false;
            } else if !self.oversize {
                if self.line.len() < 65536 {
                    self.line.push(b);
                } else {
                    self.line.clear();
                    self.oversize = true;
                    self.invalid = true;
                }
            }
        }
    }
    fn stream_outcome(&self, outcome: &'static str) {
        if self.stream {
            if let Some(worker) = &self.worker {
                metrics::counter!("sgl_router_stream_outcome_total", "worker_url" => worker.clone(),
                    "model_id" => self.model.clone(), "outcome" => outcome).increment(1);
            }
        }
    }
    fn finish(&mut self, now: f64) {
        self.eof = true;
        self.metrics
            .downstream
            .observe(&self.model, self.protocol, self.stream, "duration", now);
        if !self.stream {
            return;
        }
        if !self.line.is_empty() && !self.oversize {
            let line = std::mem::take(&mut self.line);
            self.event(&line, now);
        }
        self.stream_outcome(if self.saw_error_event {
            "stream_error_event"
        } else {
            "ok"
        });
        let reason = if !self.terminal || self.invalid {
            "incomplete_or_invalid"
        } else if self.first.is_none() {
            "no_content"
        } else if self.tokens.is_none() {
            "missing_usage"
        } else if self.tokens.unwrap_or(0) <= 1 {
            "insufficient_tokens"
        } else {
            "measured"
        };
        if self.first.is_some() {
            self.metrics.downstream.observe(
                &self.model,
                self.protocol,
                true,
                "max_content_gap",
                self.max_gap,
            );
        }
        if reason == "measured" {
            self.metrics.downstream.observe(
                &self.model,
                self.protocol,
                true,
                "tpot",
                (self.last.unwrap() - self.first.unwrap()) / (self.tokens.unwrap() - 1) as f64,
            );
        }
        self.metrics
            .downstream
            .outcome(&self.model, self.protocol, reason);
    }
}
impl Drop for Observation {
    fn drop(&mut self) {
        if self.stream && !self.eof {
            self.stream_outcome(if self.body_error {
                "upstream_error"
            } else if self.saw_error_event {
                "stream_error_event"
            } else {
                "client_disconnect"
            });
            self.metrics
                .downstream
                .outcome(&self.model, self.protocol, "cancelled_or_body_error");
        }
    }
}
#[cfg(test)]
pub(crate) fn track(body: Body, context: ResponseObservation, start: Instant) -> Body {
    track_with_worker(body, context, start, None)
}
pub(crate) fn track_with_worker(
    body: Body,
    context: ResponseObservation,
    start: Instant,
    worker: Option<String>,
) -> Body {
    let mut state = Observation {
        metrics: MetricsRegistry::default(),
        model: context.model,
        protocol: context.protocol,
        stream: context.stream,
        start,
        line: Vec::new(),
        oversize: false,
        first: None,
        last: None,
        tokens: None,
        max_gap: 0.,
        terminal: false,
        invalid: false,
        eof: false,
        worker,
        saw_error_event: false,
        body_error: false,
    };
    let mut inner = body.into_data_stream();
    let mut done = false;
    Body::from_stream(futures::stream::poll_fn(move |cx| {
        if done {
            return Poll::Ready(None);
        }
        match inner.poll_next_unpin(cx) {
            Poll::Ready(Some(Ok(bytes))) => {
                if state.stream {
                    let now = state.start.elapsed().as_secs_f64();
                    state.feed(&bytes, now);
                }
                Poll::Ready(Some(Ok(bytes)))
            }
            Poll::Ready(Some(Err(e))) => {
                done = true;
                state.body_error = true;
                Poll::Ready(Some(Err(e)))
            }
            Poll::Ready(None) => {
                done = true;
                state.finish(state.start.elapsed().as_secs_f64());
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use metrics_exporter_prometheus::PrometheusBuilder;

    fn obs() -> Observation {
        Observation {
            metrics: MetricsRegistry::default(),
            model: "test-model".into(),
            protocol: "openai",
            stream: true,
            start: Instant::now(),
            line: Vec::new(),
            oversize: false,
            first: None,
            last: None,
            tokens: None,
            max_gap: 0.,
            terminal: false,
            invalid: false,
            eof: false,
            worker: Some("http://decode-test:8003".into()),
            saw_error_event: false,
            body_error: false,
        }
    }
    fn sample(text: &str, family: &str) -> Option<f64> {
        text.lines()
            .find(|line| line.starts_with(&format!("{family}{{")))
            .and_then(|line| line.split_whitespace().last()?.parse().ok())
    }
    fn event(s: &mut Observation, content: &str, at: f64) {
        let value = serde_json::json!({"choices":[{"index":0,"delta":{"content":content}}]});
        s.feed(format!("data: {value}\n\n").as_bytes(), at);
    }
    #[test]
    fn authoritative_usage_normalizes_tpot_not_chunk_count() {
        let recorder = PrometheusBuilder::new().build_recorder();
        metrics::with_local_recorder(&recorder, || {
            let mut s = obs();
            s.feed(
                b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n",
                1.,
            );
            assert_eq!(s.first, None);
            event(&mut s, "abc", 2.);
            event(&mut s, "def", 4.);
            s.feed(
                b"data: {\"usage\":{\"completion_tokens\":11}}\n\ndata: [DONE]\n\n",
                5.,
            );
            s.finish(6.);
            let output = recorder.handle().render();
            assert_eq!(
                sample(&output, "sgl_router_downstream_ttft_seconds_sum"),
                Some(2.)
            );
            assert_eq!(
                sample(&output, "sgl_router_downstream_tpot_seconds_sum"),
                Some(0.2)
            );
            assert_eq!(
                sample(&output, "sgl_router_downstream_tpot_seconds_count"),
                Some(1.)
            );
        });
    }
    #[test]
    fn incomplete_missing_usage_and_invalid_streams_have_no_tpot() {
        for case in [
            "missing_usage",
            "incomplete",
            "oversize",
            "multiple_choices",
        ] {
            let recorder = PrometheusBuilder::new().build_recorder();
            metrics::with_local_recorder(&recorder, || {
                let mut s = obs();
                event(&mut s, "x", 1.);
                if case != "missing_usage" {
                    s.feed(b"data: {\"usage\":{\"completion_tokens\":20}}\n", 2.);
                }
                if case == "oversize" {
                    s.feed(&vec![b'x'; 70000], 2.);
                    s.feed(b"\n", 2.);
                }
                if case == "multiple_choices" {
                    s.feed(
                        b"data: {\"choices\":[{\"index\":1,\"delta\":{\"content\":\"y\"}}]}\n",
                        2.,
                    );
                }
                if case != "incomplete" {
                    s.feed(b"data: [DONE]\n", 3.);
                }
                s.finish(4.);
                let output = recorder.handle().render();
                assert_eq!(
                    sample(&output, "sgl_router_downstream_tpot_seconds_count"),
                    None,
                    "{case}"
                );
                assert!(output.contains(if case == "missing_usage" {
                    "missing_usage"
                } else {
                    "incomplete_or_invalid"
                }));
            });
        }
    }
    #[test]
    fn stream_outcomes_are_once_only_with_h200_error_precedence() {
        for (case, expected) in [
            ("ok", "ok"),
            ("missing_usage", "ok"),
            ("sse_error", "stream_error_event"),
            ("body_error", "upstream_error"),
            ("cancel", "client_disconnect"),
        ] {
            let recorder = PrometheusBuilder::new().build_recorder();
            metrics::with_local_recorder(&recorder, || {
                let mut state = obs();
                if case == "sse_error" || case == "body_error" {
                    state.feed(b"data: {\"error\":{\"message\":\"failure\"}}\n", 1.);
                }
                if case == "body_error" {
                    state.body_error = true;
                }
                if case != "body_error" && case != "cancel" {
                    state.finish(2.);
                }
                drop(state);
                let output = recorder.handle().render();
                let samples: Vec<_> = output
                    .lines()
                    .filter(|line| line.starts_with("sgl_router_stream_outcome_total{"))
                    .collect();
                assert_eq!(samples.len(), 1, "{case}: {output}");
                assert!(
                    samples[0].contains(&format!("outcome=\"{expected}\"")),
                    "{case}: {output}"
                );
                assert!(samples[0].ends_with(" 1"), "{case}: {output}");
            });
        }
    }

    #[test]
    fn fragmented_utf8_reasoning_and_tool_arguments_are_content() {
        let mut s = obs();
        let event = "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"思考\"}}]}\r\n\n";
        for byte in event.as_bytes() {
            s.feed(&[*byte], 1.);
        }
        assert_eq!(s.first, Some(1.));
        s.feed(b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"function\":{\"arguments\":\"{}\"}}]}}]}\n",2.);
        assert_eq!(s.last, Some(2.));
        assert_eq!(s.max_gap, 1.);
    }
    #[tokio::test]
    async fn observation_preserves_body_bytes_and_cancelled_coverage() {
        let original =
            b"data: {\"choices\":[{\"delta\":{\"content\":\"abc\"}}]}\n\ndata: [DONE]\n\n";
        let context = ResponseObservation {
            model: "test-model".into(),
            protocol: "openai",
            stream: true,
        };
        let body = track(
            Body::from(original.as_slice()),
            context.clone(),
            Instant::now(),
        );
        let bytes = axum::body::to_bytes(body, 1024).await.unwrap();
        assert_eq!(&bytes[..], original);
        let recorder = PrometheusBuilder::new().build_recorder();
        metrics::with_local_recorder(&recorder, || {
            drop(track(Body::from("not polled"), context, Instant::now()));
            assert!(recorder
                .handle()
                .render()
                .contains("cancelled_or_body_error"));
        });
    }
}
