// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Observe the final client-protocol body, after all response conversions.
//! Token counts come from usage only; never tokenize or equate chunks to tokens.
use super::metrics::{escape_label, render_histogram, Histogram, MetricsRegistry};
use axum::body::Body;
use futures::StreamExt;
use parking_lot::Mutex;
use serde_json::Value;
use std::{collections::BTreeMap, sync::Arc, task::Poll, time::Instant};

const BOUNDS: &[f64] = &[
    0.001, 0.002, 0.005, 0.01, 0.02, 0.04, 0.08, 0.1, 0.2, 0.4, 0.6, 0.8, 1., 2., 4., 6., 8., 10.,
    20., 40., 60., 100., 200., 400., 800., 1600., 3600.,
];
const NAMES: &[(&str,&str)] = &[
 ("ttft", "Router ingress to first downstream content event; streaming only."),
 ("tpot", "First to last downstream content divided by authoritative completion tokens minus one; completed streams only."),
 ("content_gap", "Time between downstream content events, not individual tokens."),
 ("max_content_gap", "Maximum content event gap per stream."),
 ("duration", "Router ingress to downstream body completion, separately labeled by streaming mode."),
];
#[derive(Debug, Default)]
pub(crate) struct Registry {
    hist: Mutex<BTreeMap<(String, &'static str, bool, &'static str), Histogram>>,
    outcomes: Mutex<BTreeMap<(String, &'static str, &'static str), u64>>,
}
impl Registry {
    fn observe(
        &self,
        model: &str,
        protocol: &'static str,
        stream: bool,
        name: &'static str,
        value: f64,
    ) {
        if value.is_finite() && value >= 0. {
            self.hist
                .lock()
                .entry((model.into(), protocol, stream, name))
                .or_insert_with(|| Histogram::new(BOUNDS))
                .observe(value);
        }
    }
    fn outcome(&self, model: &str, protocol: &'static str, outcome: &'static str) {
        *self
            .outcomes
            .lock()
            .entry((model.into(), protocol, outcome))
            .or_default() += 1;
    }
    pub(crate) fn render(&self, out: &mut String) {
        for (name, help) in NAMES {
            out.push_str(&format!("# HELP sgl_router_downstream_{name}_seconds {help}\n# TYPE sgl_router_downstream_{name}_seconds histogram\n"));
        }
        for ((model, protocol, stream, name), hist) in self.hist.lock().iter() {
            render_histogram(
                out,
                &format!("sgl_router_downstream_{name}_seconds"),
                &format!(
                    "model_id=\"{}\",protocol=\"{protocol}\",is_streaming=\"{stream}\"",
                    escape_label(model)
                ),
                hist,
            );
        }
        out.push_str("# HELP sgl_router_downstream_observations_total Stream measurement coverage and missing TPOT reasons.\n# TYPE sgl_router_downstream_observations_total counter\n");
        for ((model, protocol, reason), n) in self.outcomes.lock().iter() {
            out.push_str(&format!("sgl_router_downstream_observations_total{{model_id=\"{}\",protocol=\"{protocol}\",outcome=\"{reason}\"}} {n}\n",escape_label(model)));
        }
    }
}
struct Observation {
    metrics: Arc<MetricsRegistry>,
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
            self.metrics
                .downstream
                .outcome(&self.model, self.protocol, "cancelled_or_body_error");
        }
    }
}
pub(crate) fn track(
    body: Body,
    metrics: Arc<MetricsRegistry>,
    model: String,
    protocol: &'static str,
    stream: bool,
    start: Instant,
) -> Body {
    let mut state = Observation {
        metrics,
        model,
        protocol,
        stream,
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
    fn obs() -> Observation {
        Observation {
            metrics: Arc::new(MetricsRegistry::default()),
            model: "test".into(),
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
        }
    }
    #[test]
    fn usage_not_chunks_and_role_is_not_first_token() {
        let mut s = obs();
        s.feed(
            b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n",
            1.,
        );
        assert_eq!(s.first, None);
        s.feed(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"abc\"}}]}\r",
            2.,
        );
        s.feed(b"\n\n", 2.);
        s.feed(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"def\"}}]}\n\n",
            4.,
        );
        s.feed(
            b"data: {\"usage\":{\"completion_tokens\":11}}\n\ndata: [DONE]\n\n",
            5.,
        );
        s.finish(6.);
        let mut out = String::new();
        s.metrics.downstream.render(&mut out);
        assert!(out.contains(
            "tpot_seconds_sum{model_id=\"test\",protocol=\"openai\",is_streaming=\"true\"} 0.2"
        ));
        assert_eq!(s.first, Some(2.));
    }
    #[test]
    fn missing_usage_never_fabricates_tpot() {
        let mut s = obs();
        s.feed(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\ndata: [DONE]\n",
            1.,
        );
        s.finish(2.);
        assert_eq!(
            *s.metrics
                .downstream
                .outcomes
                .lock()
                .get(&("test".into(), "openai", "missing_usage"))
                .unwrap(),
            1
        );
        assert!(!s
            .metrics
            .downstream
            .hist
            .lock()
            .keys()
            .any(|k| k.3 == "tpot"));
    }
    #[test]
    fn aborted_usage_is_not_valid_tpot() {
        let mut s = obs();
        s.feed(b"data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}],\"usage\":{\"completion_tokens\":10}}\n",1.);
        s.finish(2.);
        assert!(!s
            .metrics
            .downstream
            .hist
            .lock()
            .keys()
            .any(|k| k.3 == "tpot"));
    }
    #[test]
    fn anthropic_usage_and_reasoning() {
        let mut s = obs();
        s.protocol = "anthropic";
        s.feed(
            b"data: {\"type\":\"content_block_delta\",\"delta\":{\"thinking\":\"hmm\"}}\n",
            1.,
        );
        s.feed(
            b"data: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"yes\"}}\n",
            2.,
        );
        s.feed(b"data: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":5}}\ndata: {\"type\":\"message_stop\"}\n",3.);
        s.finish(4.);
        assert_eq!(s.tokens, Some(5));
        assert!(s
            .metrics
            .downstream
            .hist
            .lock()
            .keys()
            .any(|k| k.3 == "tpot"));
    }
    #[test]
    fn oversized_line_cannot_create_valid_sample() {
        let mut s = obs();
        s.feed(&vec![b'x'; 70000], 1.);
        assert!(s.line.is_empty());
        assert!(s.invalid);
        s.feed(b"\ndata: [DONE]\n", 2.);
        s.finish(3.);
        assert!(!s
            .metrics
            .downstream
            .hist
            .lock()
            .keys()
            .any(|k| k.3 == "tpot"));
    }
}
