//! Local HTTP PD Prefill progress. Health checks never count as progress.
use std::{
    sync::{
        atomic::{AtomicU32, AtomicU64, Ordering::Relaxed},
        Arc, LazyLock,
    },
    time::Instant,
};

use crate::config::PrefillConfig;

static EPOCH: LazyLock<Instant> = LazyLock::new(Instant::now);
fn now_ms() -> u64 {
    1 + EPOCH.elapsed().as_millis() as u64
}

// One atomic encodes normal (0), quarantine (deadline), or a reserved probe.
// This makes expiry and probe admission a single compare-and-swap.
const PROBING: u64 = u64::MAX;

#[derive(Debug, Default)]
pub struct StallTracker {
    active_since_ms: AtomicU64,
    last_progress_ms: AtomicU64,
    consecutive_timeouts: AtomicU32,
    quarantine_until_ms: AtomicU64,
}

impl StallTracker {
    pub fn started(&self) {
        self.active_since_ms.store(now_ms(), Relaxed);
    }

    pub fn idle(&self) {
        self.active_since_ms.store(0, Relaxed);
        self.progress();
    }

    pub fn progress(&self) {
        self.last_progress_ms.fetch_max(now_ms(), Relaxed);
    }

    pub fn success(&self) {
        self.progress();
        self.consecutive_timeouts.store(0, Relaxed);
    }

    pub fn timeout(&self, url: &str, cfg: &PrefillConfig) {
        metrics::counter!("smg_worker_prefill_timeouts_total", "worker" => url.to_owned(), "worker_type" => "prefill").increment(1);
        let count = self
            .consecutive_timeouts
            .fetch_add(1, Relaxed)
            .saturating_add(1);
        if cfg.worker_stall_max_timeouts > 0 && count >= cfg.worker_stall_max_timeouts {
            self.evict(url, cfg, "prefill_timeout");
        }
    }

    pub fn check(&self, url: &str, load: usize, cfg: &PrefillConfig) {
        if cfg.worker_stall_timeout_secs == 0 || load < cfg.worker_stall_min_load || load == 0 {
            return;
        }
        let active = self.active_since_ms.load(Relaxed);
        let last = active.max(self.last_progress_ms.load(Relaxed));
        if active != 0
            && now_ms().saturating_sub(last) >= cfg.worker_stall_timeout_secs.saturating_mul(1000)
        {
            self.evict(url, cfg, "no_progress");
        }
    }

    fn deadline(cfg: &PrefillConfig) -> u64 {
        now_ms()
            .saturating_add(cfg.worker_quarantine_secs.saturating_mul(1000))
            .min(PROBING - 1)
    }

    fn evict(&self, url: &str, cfg: &PrefillConfig, reason: &'static str) {
        if cfg.worker_quarantine_secs != 0
            && self
                .quarantine_until_ms
                .compare_exchange(0, Self::deadline(cfg), Relaxed, Relaxed)
                .is_ok()
        {
            metrics::counter!("smg_worker_stall_evictions_total", "worker" => url.to_owned(), "worker_type" => "prefill", "reason" => reason).increment(1);
            self.gauge(url);
        }
    }

    pub fn quarantined(&self) -> bool {
        self.quarantine_until_ms.load(Relaxed) != 0
    }

    pub fn gauge(&self, url: &str) {
        metrics::gauge!("smg_worker_quarantined", "worker" => url.to_owned(), "worker_type" => "prefill").set(if self.quarantined() { 1.0 } else { 0.0 });
    }

    pub fn probe(self: &Arc<Self>, cfg: &PrefillConfig) -> Option<Probe> {
        let until = self.quarantine_until_ms.load(Relaxed);
        if until == 0 || until > now_ms() {
            return None;
        }
        self.quarantine_until_ms
            .compare_exchange(until, PROBING, Relaxed, Relaxed)
            .ok()?;
        Some(Probe {
            tracker: self.clone(),
            config: *cfg,
            recovered: false,
        })
    }
}

/// Dropping a failed or cancelled probe automatically starts another cooldown.
#[derive(Debug)]
pub struct Probe {
    tracker: Arc<StallTracker>,
    config: PrefillConfig,
    recovered: bool,
}

impl Probe {
    pub fn recovered(mut self, url: &str) {
        self.recovered = true;
        self.tracker.success();
        self.tracker.quarantine_until_ms.store(0, Relaxed);
        self.tracker.gauge(url);
    }
}

impl Drop for Probe {
    fn drop(&mut self) {
        if !self.recovered {
            self.tracker
                .quarantine_until_ms
                .store(StallTracker::deadline(&self.config), Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timeout_threshold_resets_on_success_but_not_idle() {
        let t = StallTracker::default();
        let cfg = PrefillConfig::default();
        t.timeout("w", &cfg);
        t.success();
        t.timeout("w", &cfg);
        assert!(!t.quarantined());
        t.idle();
        t.timeout("w", &cfg);
        assert!(t.quarantined());
    }

    #[test]
    fn only_probe_can_recover_and_failed_probe_renews_cooldown() {
        let t = Arc::new(StallTracker::default());
        let cfg = PrefillConfig::default();
        t.evict("w", &cfg, "no_progress");
        assert!(t.probe(&cfg).is_none());
        t.quarantine_until_ms.store(now_ms(), Relaxed);
        let probe = t.probe(&cfg).unwrap();
        t.success(); // late completion from before eviction
        assert!(t.quarantined());
        assert!(t.probe(&cfg).is_none());
        drop(probe);
        assert!(t.quarantine_until_ms.load(Relaxed) > now_ms());
        assert!(t.probe(&cfg).is_none());
        t.quarantine_until_ms.store(now_ms(), Relaxed);
        t.probe(&cfg).unwrap().recovered("w");
        assert!(!t.quarantined());
        assert_eq!(t.consecutive_timeouts.load(Relaxed), 0);
    }

    #[test]
    fn concurrent_selectors_reserve_only_one_probe() {
        let t = Arc::new(StallTracker::default());
        t.quarantine_until_ms.store(now_ms(), Relaxed);
        let probes = std::thread::scope(|scope| {
            let selectors: Vec<_> = (0..16)
                .map(|_| scope.spawn(|| t.probe(&PrefillConfig::default())))
                .collect();
            selectors
                .into_iter()
                .filter_map(|thread| thread.join().unwrap())
                .collect::<Vec<_>>()
        });
        assert_eq!(probes.len(), 1);
    }

    #[tokio::test]
    async fn no_progress_requires_load_and_a_full_busy_interval() {
        let cfg = PrefillConfig {
            worker_stall_timeout_secs: 1,
            ..Default::default()
        };
        let t = StallTracker::default();
        t.started();
        t.check("w", 4, &cfg);
        assert!(!t.quarantined());
        tokio::time::sleep(std::time::Duration::from_millis(1010)).await;
        t.check("w", 3, &cfg);
        assert!(!t.quarantined());
        t.check("w", 4, &cfg);
        assert!(t.quarantined());
    }
}
