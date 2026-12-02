//! The grid's queue on cores and GPU threads at once, with devices that only count, for a thread sanitizer.
use super::{Devices, Engine, Queue, SPIN, drivers, nodes, spread};
use crate::engine::Result;
use crate::engine::milli_division::{Case, Device, Example};
use std::sync::{Arc, atomic::AtomicUsize};

/// A device whose updates have a loss of one and whose scores answer nothing correctly.
struct Counting(Option<String>);

impl Device for Counting {
    fn score(&mut self, _: &[Example]) -> Result<(usize, f64)> {
        Ok((0, 1.0))
    }

    fn updates(&mut self, _: u32, work: &[(Vec<Example>, f32)]) -> Result<Vec<(f64, bool)>> {
        Ok(vec![(1.0, true); work.len()])
    }

    fn gpu(&self) -> Option<String> {
        self.0.clone()
    }
}

#[test]
fn cores_and_streams_train_each_case_once() -> Result<()> {
    let out = std::env::temp_dir().join(format!("capri-grid-queue-{}", std::process::id()));
    std::fs::create_dir(&out)?;
    let cases: Vec<_> = (0..48)
        .map(|mask| Case {
            mask,
            depth: 32,
            seed: 11,
        })
        .collect();
    let queue = Arc::new(Queue {
        cases: cases.clone(),
        next: AtomicUsize::new(0),
        failures: AtomicUsize::new(0),
        out: out.clone(),
        run: (21, 0.01),
    });
    let mut nodes = nodes::<2>()?;
    for node in nodes.iter_mut() {
        node.cores.truncate(2);
    }
    let drivers = drivers(&mut nodes, 2)?;
    let devices = Devices {
        core: |_| Ok(Box::new(Counting(None))),
        stream: |queue| queue.serve(|_| Ok(Box::new(Counting(Some("counting".into()))))),
    };
    spread(&queue, drivers, Some(Engine::on(nodes, SPIN)?), devices)?;
    assert_eq!(queue.failures.load(std::sync::atomic::Ordering::Relaxed), 0);
    for case in cases {
        let result: serde_json::Value =
            serde_json::from_slice(&std::fs::read(out.join(case.name()).join("result.json"))?)?;
        assert_eq!(
            (result["status"].as_str(), result["step"].as_u64()),
            (Some("budget"), Some(21))
        );
        let curve = std::fs::read_to_string(out.join(case.name()).join("curve.csv"))?;
        assert_eq!(curve.lines().count(), 1 + 4, "{}", case.name());
    }
    std::fs::remove_dir_all(&out)?;
    Ok(())
}
