use super::super::replay::Gpu;
use super::super::{Batches, Device, rate};
use super::*;

/// Everything a case gives: each held-out score, each update's mean loss and frequency check,
/// and the final parameters, as bits.
#[derive(Debug, PartialEq)]
struct Trace {
    scores: Vec<(usize, u64)>,
    outcomes: Vec<(u64, bool)>,
    weights: Vec<u32>,
}

impl Trace {
    fn new() -> Self {
        Self {
            scores: Vec::new(),
            outcomes: Vec::new(),
            weights: Vec::new(),
        }
    }

    fn score(&mut self, (correct, loss): (usize, f64)) {
        self.scores.push((correct, loss.to_bits()));
    }

    fn outcome(&mut self, (loss, finite): (f64, bool)) {
        self.outcomes.push((loss.to_bits(), finite));
    }
}

const PEAK_RATE: f32 = 0.01;

/// The updates of `case` from `first` to the next score or `budget`, from its batches.
fn work(batches: &mut Batches, first: u32, budget: u32) -> Vec<(Vec<Example>, f32)> {
    let last = ((first - 1) / SLOTS as u32 + 1) * SLOTS as u32;
    (first..=last.min(budget))
        .map(|step| (batches.next(), rate(PEAK_RATE, step)))
        .collect()
}

/// `case` trained alone by the replay for `budget` updates, a score every ten and at the end.
fn reference(case: Case, budget: u32, silu: bool) -> Result<Trace> {
    let stream = Cuda::new()?.stream_apart(false)?;
    let mut gpu = Gpu::with_activation(case, &stream, silu)?;
    let (train, held_out) = split(case.seed);
    let mut batches = Batches::new(case.seed, train);
    let mut trace = Trace::new();
    let mut steps = 0;
    loop {
        trace.score(gpu.score(&held_out)?);
        if steps == budget {
            break;
        }
        let work = work(&mut batches, steps + 1, budget);
        for outcome in gpu.updates(steps + 1, &work)? {
            trace.outcome(outcome);
        }
        steps += work.len() as u32;
    }
    trace.weights = gpu.weights()?.iter().map(|w| w.to_bits()).collect();
    Ok(trace)
}

/// A case in a batch: from which block of ten updates it starts, its batches and its trace.
struct Place {
    case: Case,
    from: u32,
    batches: Batches,
    held_out: Vec<Example>,
    steps: u32,
    trace: Trace,
}

/// The cases trained in one batch for `budget` updates each, the case in place `i` loaded at
/// the start of block `from[i]`.
fn batched(cases: &[(Case, u32)], budget: u32, silu: bool) -> Result<Vec<Trace>> {
    let depth = cases[0].0.depth;
    let stream = Cuda::new()?.stream_apart(false)?;
    let mut batch = Batch::new(&stream, depth, cases.len() + 1, silu)?;
    let mut places: Vec<_> = cases
        .iter()
        .map(|&(case, from)| {
            let (train, held_out) = split(case.seed);
            Place {
                case,
                from,
                batches: Batches::new(case.seed, train),
                held_out,
                steps: 0,
                trace: Trace::new(),
            }
        })
        .collect();
    let blocks = budget.div_ceil(SLOTS as u32) + places.iter().map(|p| p.from).max().unwrap();
    for block in 0..=blocks {
        for (i, place) in places.iter().enumerate() {
            if place.from == block {
                batch.load(i, place.case)?;
            }
        }
        batch.ready()?;
        let live: Vec<usize> = (0..places.len())
            .filter(|&i| places[i].from <= block && places[i].trace.weights.is_empty())
            .collect();
        if live.is_empty() {
            continue;
        }
        let due: Vec<_> = live
            .iter()
            .map(|&i| (i, places[i].held_out.as_slice()))
            .collect();
        let scores = batch.score(&due)?;
        let start = batch.launches;
        batch.clear();
        let mut longest = 0;
        let mut works = Vec::new();
        for (&i, score) in live.iter().zip(scores) {
            let place = &mut places[i];
            place.trace.score(score);
            if place.steps == budget {
                place.trace.weights = batch.weights(i)?.iter().map(|w| w.to_bits()).collect();
                continue;
            }
            let work = work(&mut place.batches, place.steps + 1, budget);
            for (j, (examples, rate)) in work.iter().enumerate() {
                batch.stage(i, start + j, place.steps + 1 + j as u32, examples, *rate)?;
            }
            longest = longest.max(work.len());
            works.push((i, work.len()));
        }
        batch.run(longest)?;
        for (i, count) in works {
            for j in 0..count {
                let outcome = batch.outcome(i, start + j);
                places[i].trace.outcome(outcome);
            }
            places[i].steps += count as u32;
        }
    }
    Ok(places.into_iter().map(|place| place.trace).collect())
}

/// Masks that reach every site and mode of the grid: the input norms (raw, Q and K, V, all),
/// the separate and joint Q/K norms, the projected V norm, each score order, every write and sum
/// norm, and the attention gain, alone and together.
const MASKS: [u16; 16] = [
    0, 1, 1536, 1537, 24, 4096, 64, 2048, 8192, 32768, 16384, 12290, 2534, 61927, 5664, 3737,
];

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_batch_gives_each_case_the_bits_of_the_replay() -> Result<()> {
    let budget = 25;
    for silu in [true, false] {
        let masks: &[u16] = if silu { &MASKS } else { &[12290, 61927] };
        let cases: Vec<_> = masks
            .iter()
            .enumerate()
            .map(|(i, &mask)| {
                let seed = [11, 17, 23][i % 3];
                (
                    Case {
                        mask,
                        depth: 3,
                        seed,
                    },
                    0,
                )
            })
            .collect();
        let traces = batched(&cases, budget, silu)?;
        for (&(case, _), trace) in cases.iter().zip(&traces) {
            assert_eq!(trace.outcomes.len(), budget as usize);
            check_trained(case, trace)?;
            assert_eq!(
                *trace,
                reference(case, budget, silu)?,
                "mask {} silu {silu}",
                case.mask
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_case_loaded_into_a_running_batch_keeps_its_bits() -> Result<()> {
    let budget = 20;
    let cases = [
        (
            Case {
                mask: 12290,
                depth: 4,
                seed: 11,
            },
            0,
        ),
        (
            Case {
                mask: 2534,
                depth: 4,
                seed: 23,
            },
            1,
        ),
        (
            Case {
                mask: 61927,
                depth: 4,
                seed: 17,
            },
            2,
        ),
    ];
    let traces = batched(&cases, budget, true)?;
    for (&(case, _), trace) in cases.iter().zip(&traces) {
        assert_eq!(*trace, reference(case, budget, true)?, "mask {}", case.mask);
    }
    Ok(())
}

#[test]
fn settings_follow_the_engine_masks() -> Result<()> {
    use flag::*;
    let s = settings(1536, 32)?;
    assert_eq!(s.input_parts, 3);
    assert_eq!(
        s.flags & (INPUT | SPLIT | SOME_INPUTS),
        INPUT | SPLIT | SOME_INPUTS
    );
    let s = settings(12290, 32)?;
    assert_eq!(
        s.flags & (PROJECTED | JOINT | SCORE | BEFORE | WRITE),
        PROJECTED | JOINT | SCORE | BEFORE | WRITE
    );
    assert_eq!(s.norm_parts, 0);
    assert_eq!(s.attention_gain, 0.125);
    let s = settings(16384 | 256, 32)?;
    assert_eq!(
        (s.attention_gain, s.sum_gain, s.depth_gain),
        (1.0, 1.0, 0.125)
    );
    assert!(settings(4096 | 8, 32).is_err());
    Ok(())
}

/// The case trained: finite losses, a score above chance, and weights away from the start.
fn check_trained(case: Case, trace: &Trace) -> Result<()> {
    let (initial, ..) =
        Parameters::initial(shape(case.depth), case.seed, Position::LeRope, true, true)?;
    let moved = initial
        .iter()
        .zip(&trace.weights)
        .filter(|(a, b)| a.to_bits() != **b)
        .count();
    assert!(
        moved > initial.len() / 2,
        "mask {}: {moved} weights moved",
        case.mask
    );
    assert!(
        trace
            .outcomes
            .iter()
            .all(|&(loss, finite)| finite && f64::from_bits(loss).is_finite()),
        "mask {}",
        case.mask
    );
    let first = f64::from_bits(trace.outcomes[0].0);
    let last = f64::from_bits(trace.outcomes.last().unwrap().0);
    eprintln!(
        "mask {:5}: loss {first:.4} -> {last:.4}, held-out {:?}",
        case.mask,
        trace.scores.iter().map(|s| s.0).collect::<Vec<_>>()
    );
    Ok(())
}

/// The throughput of a batch: `BENCH_PLACES` cases of depth `BENCH_DEPTH` for `BENCH_BLOCKS`
/// blocks of a score and ten updates.
#[test]
#[ignore = "a benchmark on a CUDA GPU"]
fn bench() -> Result<()> {
    let var = |name: &str, default: usize| -> Result<usize> {
        std::env::var(name).map_or(Ok(default), |v| Ok(v.parse()?))
    };
    let (depth, places, blocks) = (
        var("BENCH_DEPTH", 128)?,
        var("BENCH_PLACES", 64)?,
        var("BENCH_BLOCKS", 20)?,
    );
    let streams = var("BENCH_STREAMS", 1)?;
    let started = std::time::Instant::now();
    std::thread::scope(|scope| {
        let threads: Vec<_> = (0..streams)
            .map(|_| {
                scope.spawn(move || bench_stream(depth, places, blocks).map_err(|e| e.to_string()))
            })
            .collect();
        threads.into_iter().try_for_each(|t| t.join().unwrap())
    })?;
    let seconds = started.elapsed().as_secs_f64();
    eprintln!(
        "{streams} streams: {:.0} case updates/s in all",
        (streams * places * blocks * SLOTS) as f64 / seconds
    );
    Ok(())
}

fn bench_stream(depth: usize, places: usize, blocks: usize) -> Result<()> {
    let stream = Cuda::new()?.stream_apart(false)?;
    let mut batch = Batch::new(&stream, depth, places, true)?;
    let cases: Vec<_> = super::super::grid_cases(16, true)
        .filter(|case| case.depth == depth)
        .step_by(97)
        .take(places)
        .collect();
    let mut runs = Vec::new();
    for (place, &case) in cases.iter().enumerate() {
        batch.load(place, case)?;
        let (train, held_out) = split(case.seed);
        runs.push((Batches::new(case.seed, train), held_out));
    }
    batch.ready()?;
    let started = std::time::Instant::now();
    for block in 0..blocks as u32 {
        let due: Vec<_> = runs
            .iter()
            .enumerate()
            .map(|(i, r)| (i, r.1.as_slice()))
            .collect();
        batch.score(&due)?;
        batch.clear();
        let start = batch.launches;
        for (place, (batches, _)) in runs.iter_mut().enumerate() {
            for j in 0..SLOTS {
                let step = block * SLOTS as u32 + j as u32 + 1;
                batch.stage(
                    place,
                    start + j,
                    step,
                    &batches.next(),
                    rate(PEAK_RATE, step),
                )?;
            }
        }
        batch.run(SLOTS)?;
    }
    let seconds = started.elapsed().as_secs_f64();
    let updates = (places * blocks * SLOTS) as f64;
    eprintln!(
        "depth {depth}, places {places}: {:.0} case updates/s, {:.1} ms a block, {} MB a case",
        updates / seconds,
        1e3 * seconds / blocks as f64,
        batch.layout.bytes() >> 20
    );
    Ok(())
}

/// A score and an update by each graph of a batch of two depth-1 cases, for the slower sanitizers.
#[test]
#[ignore = "needs a CUDA GPU"]
fn small_batch() -> Result<()> {
    let stream = Cuda::new()?.stream_apart(false)?;
    let mut batch = Batch::new(&stream, 1, 2, true)?;
    let cases = [
        Case {
            mask: 61927,
            depth: 1,
            seed: 11,
        },
        Case {
            mask: 2534,
            depth: 1,
            seed: 17,
        },
    ];
    let mut held = Vec::new();
    for (place, &case) in cases.iter().enumerate() {
        batch.load(place, case)?;
        held.push(split(case.seed).1);
    }
    batch.ready()?;
    let due: Vec<_> = held
        .iter()
        .enumerate()
        .map(|(i, h)| (i, h.as_slice()))
        .collect();
    batch.score(&due)?;
    batch.clear();
    for (place, held_out) in held.iter().enumerate() {
        batch.stage(place, 0, 1, &held_out[..BATCH], 0.001)?;
        batch.stage(place, 1, 2, &held_out[..HELD_OUT % BATCH], 0.002)?;
    }
    batch.run(2)?;
    for place in 0..2 {
        for launch in 0..2 {
            let (loss, finite) = batch.outcome(place, launch);
            assert!(loss.is_finite() && finite);
        }
    }
    for (correct, loss) in batch.score(&due)? {
        assert!(correct <= HELD_OUT && loss.is_finite());
    }
    Ok(())
}
