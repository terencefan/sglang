// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Per-attempt local-clock measurements. None of these is a pure SSH timer.
use super::metrics::{escape_label, render_histogram, Histogram, WorkerModeLabel};
use parking_lot::Mutex;
use std::{collections::BTreeMap, time::Instant};

const SECONDS: &[f64] = &[
    0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1., 2., 4., 8., 16., 32., 64., 128., 512.,
    4096.,
];
const BYTES: &[f64] = &[
    1024., 4096., 16384., 65536., 131072., 262144., 524288., 1048576., 2097152., 4194304.,
    8388608., 16777216., 33554432.,
];

#[derive(Clone, Copy)]
pub(crate) enum Stage {
    Prepare,
    DispatchReady,
    UpstreamHeaders,
    UpstreamFirstChunk,
    PrefillComplete,
    FirstChunkToRelease,
    WaitForPrefill,
    BothReadyToRelease,
}
impl Stage {
    fn label(self) -> &'static str {
        match self {
            Self::Prepare => "prepare",
            Self::DispatchReady => "dispatch_ready",
            Self::UpstreamHeaders => "upstream_headers",
            Self::UpstreamFirstChunk => "upstream_first_chunk",
            Self::PrefillComplete => "prefill_complete",
            Self::FirstChunkToRelease => "first_chunk_to_release",
            Self::WaitForPrefill => "first_chunk_wait_prefill",
            Self::BothReadyToRelease => "both_ready_to_release",
        }
    }
}

type StageKey = (String, &'static str, &'static str, bool);
#[derive(Debug, Default)]
pub(crate) struct Registry {
    stages: Mutex<BTreeMap<StageKey, Histogram>>,
    bodies: Mutex<BTreeMap<(String, bool), Histogram>>,
}
impl Registry {
    pub(crate) fn observe(
        &self,
        model: &str,
        stage: Stage,
        mode: WorkerModeLabel,
        streaming: bool,
        seconds: f64,
    ) {
        if !seconds.is_finite() || seconds < 0. {
            return;
        }
        self.stages
            .lock()
            .entry((model.into(), stage.label(), mode.as_str(), streaming))
            .or_insert_with(|| Histogram::new(SECONDS))
            .observe(seconds);
    }
    pub(crate) fn prepare(&self, model: &str, streaming: bool, seconds: f64) {
        if !seconds.is_finite() || seconds < 0. {
            return;
        }
        self.stages
            .lock()
            .entry((model.into(), Stage::Prepare.label(), "request", streaming))
            .or_insert_with(|| Histogram::new(SECONDS))
            .observe(seconds);
    }
    pub(crate) fn pd_gate(&self, model: &str, values: (f64, f64)) {
        self.observe(
            model,
            Stage::WaitForPrefill,
            WorkerModeLabel::Decode,
            true,
            values.0,
        );
        self.observe(
            model,
            Stage::BothReadyToRelease,
            WorkerModeLabel::Decode,
            true,
            values.1,
        );
    }
    pub(crate) fn body(&self, model: &str, streaming: bool, bytes: usize) {
        self.bodies
            .lock()
            .entry((model.into(), streaming))
            .or_insert_with(|| Histogram::new(BYTES))
            .observe(bytes as f64);
    }
    pub(crate) fn render(&self, out: &mut String) {
        out.push_str("# HELP sgl_router_stage_seconds Local-clock successful request/attempt stages. Stages have different origins and are not additive. Not pure SSH latency.\n# TYPE sgl_router_stage_seconds histogram\n");
        for ((model, stage, mode, stream), hist) in self.stages.lock().iter() {
            render_histogram(
                out,
                "sgl_router_stage_seconds",
                &format!(
                    "model_id=\"{}\",stage=\"{stage}\",mode=\"{mode}\",is_streaming=\"{stream}\"",
                    escape_label(model)
                ),
                hist,
            );
        }
        out.push_str("# HELP sgl_router_request_body_bytes Incoming HTTP body size for successfully prepared requests; counted once per request.\n# TYPE sgl_router_request_body_bytes histogram\n");
        for ((model, stream), hist) in self.bodies.lock().iter() {
            render_histogram(
                out,
                "sgl_router_request_body_bytes",
                &format!(
                    "model_id=\"{}\",is_streaming=\"{stream}\"",
                    escape_label(model)
                ),
                hist,
            );
        }
    }
}

/// Match both events regardless of callback order; observe once only.
/// A first chunk arriving after dispatch release contributes zero gate wait.
#[derive(Default)]
pub(crate) struct GateClock(Mutex<GateState>);
#[derive(Default)]
struct GateState {
    first: Option<Instant>,
    released: Option<Instant>,
    emitted: bool,
}
impl GateClock {
    pub(crate) fn first(&self, now: Instant) -> Option<f64> {
        self.event(now, true)
    }
    pub(crate) fn release(&self, now: Instant) -> Option<f64> {
        self.event(now, false)
    }
    fn event(&self, now: Instant, first: bool) -> Option<f64> {
        let mut state = self.0.lock();
        if first {
            state.first.get_or_insert(now);
        } else {
            state.released.get_or_insert(now);
        }
        let (begin, end) = (state.first?, state.released?);
        if state.emitted {
            return None;
        }
        state.emitted = true;
        Some(end.saturating_duration_since(begin).as_secs_f64())
    }
}

/// PD gate phases use actual event times, not a difference of histograms.
#[derive(Default)]
pub(crate) struct PdGateClock(Mutex<PdGateState>);
#[derive(Default)]
struct PdGateState {
    first: Option<Instant>,
    prefill: Option<Instant>,
    released: Option<Instant>,
    emitted: bool,
}
impl PdGateClock {
    pub(crate) fn first(&self, now: Instant) -> Option<(f64, f64)> {
        self.event(now, 0)
    }
    pub(crate) fn prefill(&self, now: Instant) -> Option<(f64, f64)> {
        self.event(now, 1)
    }
    pub(crate) fn release(&self, now: Instant) -> Option<(f64, f64)> {
        self.event(now, 2)
    }
    fn event(&self, now: Instant, event: u8) -> Option<(f64, f64)> {
        let mut state = self.0.lock();
        match event {
            0 => {
                state.first.get_or_insert(now);
            }
            1 => {
                state.prefill.get_or_insert(now);
            }
            _ => {
                state.released.get_or_insert(now);
            }
        }
        let (first, prefill, released) = (state.first?, state.prefill?, state.released?);
        if state.emitted {
            return None;
        }
        state.emitted = true;
        Some((
            prefill.saturating_duration_since(first).as_secs_f64(),
            released
                .saturating_duration_since(first.max(prefill))
                .as_secs_f64(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    #[test]
    fn gate_matches_event_times_not_callback_order_and_counts_once() {
        let t = Instant::now();
        let gate = GateClock::default();
        assert_eq!(gate.first(t), None);
        assert_eq!(gate.release(t + Duration::from_secs(2)), Some(2.));
        assert_eq!(gate.release(t + Duration::from_secs(3)), None);
        let reverse = GateClock::default();
        assert_eq!(reverse.release(t + Duration::from_secs(2)), None);
        assert_eq!(reverse.first(t), Some(2.));
        assert_eq!(reverse.first(t), None);
    }
    #[test]
    fn no_gate_delay_when_upstream_arrives_after_release() {
        let t = Instant::now();
        let gate = GateClock::default();
        assert_eq!(gate.release(t), None);
        assert_eq!(gate.first(t + Duration::from_secs(1)), Some(0.));
    }
    #[test]
    fn pd_gate_separates_waiting_for_p_from_release_work() {
        let t = Instant::now();
        let gate = PdGateClock::default();
        assert_eq!(gate.first(t), None);
        assert_eq!(gate.prefill(t + Duration::from_secs(2)), None);
        assert_eq!(gate.release(t + Duration::from_secs(3)), Some((2., 1.)));
        let reorder = PdGateClock::default();
        assert_eq!(reorder.release(t + Duration::from_secs(3)), None);
        assert_eq!(reorder.prefill(t + Duration::from_secs(2)), None);
        assert_eq!(reorder.first(t), Some((2., 1.)));
        assert_eq!(reorder.first(t), None);
    }
    #[test]
    fn already_finished_prefill_does_not_create_a_false_wait() {
        let t = Instant::now();
        let gate = PdGateClock::default();
        assert_eq!(gate.prefill(t), None);
        assert_eq!(gate.release(t + Duration::from_secs(1)), None);
        assert_eq!(gate.first(t + Duration::from_secs(2)), Some((0., 0.)));
    }
    #[test]
    fn exposition_has_bounded_labels_and_drops_invalid_durations() {
        let registry = Registry::default();
        registry.observe(
            "model",
            Stage::FirstChunkToRelease,
            WorkerModeLabel::Decode,
            true,
            2.,
        );
        registry.observe(
            "model",
            Stage::FirstChunkToRelease,
            WorkerModeLabel::Decode,
            true,
            f64::NAN,
        );
        registry.body("model", true, 1024);
        let mut text = String::new();
        registry.render(&mut text);
        assert!(text.contains("sgl_router_stage_seconds_count{model_id=\"model\",stage=\"first_chunk_to_release\",mode=\"decode\",is_streaming=\"true\"} 1"));
        assert!(text.contains(
            "sgl_router_request_body_bytes_sum{model_id=\"model\",is_streaming=\"true\"} 1024"
        ));
    }
}
