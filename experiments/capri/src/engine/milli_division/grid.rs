//! The grid's cases on the streams of the GPU and, for ReLU, the cores of the CPU at once. Each stream has a thread on
//! the second CPU of a core, which sleeps while its stream works, and trains a batch of cases of one depth at once. The
//! cores are the places of a kernite graph engine, a thread on the first CPU of each core, whose case's memory is on the
//! core's node; their engine has no SiLU. All take the next case of one queue, the deepest first, so that the last to
//! start are the shortest.
use super::batch::Batch;
use super::cpu::Core;
use super::{
    Case, DEPTHS, Device, MILLI_ATTENTION_MASK_BITS, check, collect, grid_cases, legacy, train,
};
use crate::engine::Result;
use kernite_cpu::{Grid, SPIN, launch};
use kernite_cuda::Cuda;
use kernite_graph_engine::{Engine, Node, nodes};
use std::{
    fs::{self, File},
    io::{LineWriter, Write},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering::Relaxed},
    },
    thread,
};

/// The cases of a grid, and what training them needs.
struct Queue {
    cases: Vec<Case>,
    next: AtomicUsize,
    failures: AtomicUsize,
    out: PathBuf,
    run: (u32, f32),
    /// The FFN's activation, SiLU or ReLU, and the places of a stream's batch.
    silu: bool,
    places: usize,
}

impl Queue {
    /// Trains the queue's next case until none is left, each on the device that `device` makes for it. A case's
    /// curve and summary go to its directory, and its log beside it.
    fn serve<'a>(&self, mut device: impl FnMut(Case) -> Result<Box<dyn Device + 'a>>) {
        while let Some(&case) = self.cases.get(self.next.fetch_add(1, Relaxed)) {
            let name = case.name();
            println!("{name}");
            let log = self.out.join(format!("{name}.log"));
            let trained = File::create(&log).map_err(Into::into).and_then(|file| {
                let mut file = LineWriter::new(file);
                let trained = device(case).and_then(|mut d| {
                    train(case, self.run, &self.out.join(&name), &mut *d, &mut file)
                });
                if let Err(e) = &trained {
                    writeln!(file, "Error: {e}")?;
                }
                trained
            });
            if trained.is_err() {
                self.failures.fetch_add(1, Relaxed);
                eprintln!("Failed: {}", log.display());
            }
        }
    }

    /// Serves the queue on a stream of the GPU of its own, in batches. Without one, it leaves the cases to the others.
    fn serve_gpu(&self) {
        match Cuda::new().and_then(|cuda| cuda.stream_apart(false)) {
            Ok(stream) => {
                if let Err(e) = self.serve_batches(&stream) {
                    eprintln!("A GPU stream failed, so the other workers take its cases: {e}");
                }
            }
            Err(e) => eprintln!("No GPU stream, so the other workers take its cases: {e}"),
        }
    }
}

/// Takes `count` CPUs for the GPU's threads from `nodes`: second hyperthreads of their last cores first, from each
/// node in turn, and then whole cores.
fn drivers(nodes: &mut [Node], count: usize) -> Result<Vec<usize>> {
    let mut taken = Vec::with_capacity(count);
    'take: while taken.len() < count {
        let before = taken.len();
        for node in nodes.iter_mut() {
            if taken.len() == count {
                break 'take;
            }
            if let Some(core) = node.cores.iter_mut().rev().find(|core| core.len() > 1) {
                taken.extend(core.pop());
            }
        }
        if taken.len() == before {
            for node in nodes.iter_mut() {
                if taken.len() < count {
                    taken.extend(node.spare());
                }
            }
            if taken.len() == before {
                return Err("no CPU left for a thread of the GPU".into());
            }
        }
    }
    Ok(taken)
}

/// How many cases a stream trains at once. A batch of 32 cases keeps the Blackwell GPU busy at every depth, and 64 is
/// a little faster still; more is not (see the README).
const PLACES: usize = 64;

/// The places of a stream's batch: `PLACES`, or fewer if the batches of `streams` streams at the greatest depth would
/// not fit in nine tenths of the GPU's free memory.
fn places(streams: usize) -> Result<usize> {
    let (free, _) = Cuda::new()?.memory()?;
    let deepest = Batch::case_bytes(DEPTHS.into_iter().max().ok_or("a grid without depths")?)?;
    let places = PLACES.min(free / 10 * 9 / streams.max(1) / deepest);
    if places == 0 {
        return Err("no room on the GPU for a batch".into());
    }
    Ok(places)
}

/// Runs the grid in `out`, its FFNs with SiLU where `silu` says and otherwise ReLU, on `streams` streams of the GPU
/// and, for ReLU, on `cores` cores of the CPU, all where it is `None`. The cores come from both nodes in turn; their
/// number is 0 or at least 2. The CPU has no SiLU: a SiLU grid takes no cores.
pub(crate) fn run_grid(
    out: &Path,
    (budget, peak_rate): (u32, f32),
    streams: usize,
    cores: Option<usize>,
    reuse: Option<&Path>,
    silu: bool,
) -> Result<()> {
    check(budget, peak_rate)?;
    let cores = match (silu, cores) {
        (true, None | Some(0)) => Some(0),
        (true, Some(_)) => {
            return Err("the CPU engine has no SiLU: a SiLU grid runs on the GPU alone".into());
        }
        (false, cores) => cores,
    };
    if cores == Some(1) || (cores == Some(0) && streams == 0) {
        return Err("expected no cores and a stream, or at least two cores".into());
    }
    let places = if streams == 0 { 1 } else { places(streams)? };
    let source_bits = if let Some(source) = reuse {
        let bits = legacy::prepare(out, source, budget, peak_rate, silu)?;
        collect(out)?;
        bits
    } else {
        0
    };
    fs::write(
        out.join(legacy::MASK_BITS_FILE),
        format!("{MILLI_ATTENTION_MASK_BITS}\n"),
    )?;
    let cases: Vec<_> = grid_cases(u64::from(MILLI_ATTENTION_MASK_BITS), true)
        .filter(|case| !legacy::covers(case.mask, source_bits))
        .collect();
    let mut nodes = nodes::<2>()?;
    let drivers = drivers(&mut nodes, streams)?;
    if let Some(limit) = cores {
        for (n, node) in nodes.iter_mut().enumerate() {
            node.cores.truncate(limit / 2 + usize::from(n < limit % 2));
        }
    }
    let engine = if cores == Some(0) {
        None
    } else {
        Some(Engine::on(nodes, SPIN)?)
    };
    let queue = Arc::new(Queue {
        cases,
        next: AtomicUsize::new(0),
        failures: AtomicUsize::new(0),
        out: out.to_path_buf(),
        run: (budget, peak_rate),
        silu,
        places,
    });
    let devices = Devices {
        core: |case| Ok(Box::new(Core::new(case)?)),
        stream: Queue::serve_gpu,
    };
    spread(&queue, drivers, engine, devices)?;
    let pending = if reuse.is_some() { collect(out)? } else { 0 };
    let unstarted = queue.cases.len().saturating_sub(queue.next.load(Relaxed));
    match (queue.failures.load(Relaxed), unstarted, pending) {
        (0, 0, 0) => Ok(()),
        (0, 0, pending) => Err(format!(
            "{pending} legacy cases still pending. Run capri milli-division-collect {} to retry collection.",
            out.display()
        )
        .into()),
        (0, unstarted, _) => Err(format!("{unstarted} cases never started").into()),
        (failed, _, _) => Err(format!("{failed} runs failed").into()),
    }
}

/// What a grid trains its cases on: the device of a case on a core, and how a GPU thread serves the queue.
#[derive(Clone, Copy)]
struct Devices {
    core: fn(Case) -> Result<Box<dyn Device>>,
    stream: fn(&Queue),
}

/// Serves `queue` on a thread on each CPU of `drivers`, by `devices.stream`, and on each core of `engine`, by
/// `devices.core`, until no case is left.
fn spread(
    queue: &Arc<Queue>,
    drivers: Vec<usize>,
    engine: Option<Engine<2>>,
    devices: Devices,
) -> Result<()> {
    thread::scope(|scope| -> Result<()> {
        for cpu in drivers {
            scope.spawn(move || {
                if let Err(e) = launch(Grid::on(&[cpu]), |_| (devices.stream)(queue)) {
                    eprintln!("The thread of a GPU stream failed: {e}");
                }
            });
        }
        if let Some(mut e) = engine {
            for place in e.cpus {
                let queue = Arc::clone(queue);
                place.call(&mut e.graph, (), move |()| {
                    launch(place.grid(), |_| queue.serve(devices.core))
                });
            }
            e.run()?;
        }
        Ok(())
    })
}

mod stream;
#[cfg(test)]
mod tests;
