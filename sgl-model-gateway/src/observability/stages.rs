//! Per-attempt local-clock measurements with H200 names, units and buckets.
pub(crate) const BOUNDS: &[f64] = &[
    0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1., 2., 4., 8., 16., 32., 64., 128., 512.,
    4096.,
];
pub(crate) fn observe(
    model: &str,
    stage: &'static str,
    mode: &'static str,
    streaming: bool,
    seconds: f64,
) {
    if seconds.is_finite() && seconds >= 0. {
        metrics::histogram!("sgl_router_stage_seconds", "model_id" => model.to_owned(), "stage" => stage,
            "mode" => mode, "is_streaming" => if streaming {"true"} else {"false"}).record(seconds);
    }
}
