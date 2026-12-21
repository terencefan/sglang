use std::sync::Arc;

use rand::Rng;

use super::{load_candidates, LoadBalancingPolicy, SelectWorkerInfo};
use crate::core::Worker;

#[derive(Debug, Default)]
pub struct LeastLoadPolicy;

impl LoadBalancingPolicy for LeastLoadPolicy {
    fn select_worker(&self, workers: &[Arc<dyn Worker>], _: &SelectWorkerInfo) -> Option<usize> {
        // Random secondary key avoids synchronous tie breaking across replicas.
        let mut rng = rand::rng();
        let index = load_candidates(workers)
            .0
            .into_iter()
            .min_by_key(|&i| (workers[i].load(), rng.random::<u64>()))?;
        workers[index].increment_processed();
        Some(index)
    }

    fn name(&self) -> &'static str {
        "least_load"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}
