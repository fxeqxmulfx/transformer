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
        silu: false,
        places: 1,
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

/// A file of a case's directory without its seconds, which are wall-clock time.
fn without_seconds(path: &std::path::Path) -> Result<String> {
    let text = std::fs::read_to_string(path)?;
    if path.extension().is_some_and(|e| e == "json") {
        let mut record: serde_json::Value = serde_json::from_str(&text)?;
        record["seconds"] = serde_json::Value::Null;
        return Ok(record.to_string());
    }
    Ok(text
        .lines()
        .map(|line| line.rsplit_once(['(', ',']).map_or(line, |(kept, _)| kept))
        .collect::<Vec<_>>()
        .join("\n"))
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_stream_in_batches_writes_what_each_case_writes_alone() -> Result<()> {
    use crate::engine::milli_division::{replay::Gpu, train};
    let root = std::env::temp_dir().join(format!("capri-grid-batches-{}", std::process::id()));
    let (batched, alone) = (root.join("batched"), root.join("alone"));
    std::fs::create_dir_all(&batched)?;
    std::fs::create_dir_all(&alone)?;
    let masks = [0, 12290, 2534, 61927, 5664, 3737, 16384];
    let cases: Vec<_> = [4, 3]
        .into_iter()
        .flat_map(|depth| {
            masks.iter().enumerate().map(move |(i, &mask)| Case {
                mask,
                depth,
                seed: [11, 17, 23][i % 3],
            })
        })
        .collect();
    let run = (37, 0.01);
    let queue = Queue {
        cases: cases.clone(),
        next: AtomicUsize::new(0),
        failures: AtomicUsize::new(0),
        out: batched.clone(),
        run,
        silu: true,
        places: 3,
    };
    let stream = kernite_cuda::Cuda::new()?.stream_apart(false)?;
    queue.serve_batches(&stream)?;
    assert_eq!(queue.failures.load(std::sync::atomic::Ordering::Relaxed), 0);
    for case in cases {
        let name = case.name();
        let mut gpu = Gpu::with_activation(case, &stream, true)?;
        let mut log = std::fs::File::create(alone.join(format!("{name}.log")))?;
        train(case, run, &alone.join(&name), &mut gpu, &mut log)?;
        for file in [
            format!("{name}.log"),
            format!("{name}/curve.csv"),
            format!("{name}/result.json"),
        ] {
            assert_eq!(
                without_seconds(&batched.join(&file))?,
                without_seconds(&alone.join(&file))?,
                "{file}"
            );
        }
    }
    std::fs::remove_dir_all(&root)?;
    Ok(())
}
