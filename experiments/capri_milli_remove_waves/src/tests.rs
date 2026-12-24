//! The network and the changes on drawn weights and drawn rows.

use crate::{
    basis::{Basis, Operator, every_frequency},
    model::{BANDS, HEADS, LAYERS, PARAMETERS, Program, SCALARS_AT, STATES, WIDTH},
    plan::{FACTORS, Function, STEPS, Sets, Settings, choose, plan, subsets},
    reference,
    run::{Action, Change, Job, Network, PAIRS, Place, Position},
    spectrum::Random,
    split::{DENOMINATORS, MODULUS, Split},
    tally::{Tally, parts_of_triples},
};

/// Weights of the size the programs draw, with offsets and gains away from their initial values.
fn drawn_parameters(program: Program) -> Vec<f32> {
    let mut random = Random(1);
    let mut parameters = Vec::from_iter((0..PARAMETERS).map(|_| (random.unit() as f32 - 0.5) * 0.4));
    for gain in &mut parameters[program.gains_at()..][..LAYERS * HEADS] {
        *gain = 1.0 + 5.0 * *gain;
    }
    assert!(parameters[program.offsets_at()..][..BANDS].iter().all(|offset| offset.abs() <= 0.2));
    assert_eq!(program.gains_at().min(program.offsets_at()), SCALARS_AT);
    parameters
}

/// The untouched network's rows at `b` and at `c` after every write, and the lead of the right answer, against the
/// FP64 model that is written index by index, for one summand and two quotients.
#[test]
fn the_stream_is_that_of_the_reference() {
    for program in [Program::Mixed, Program::Third] {
        let parameters = drawn_parameters(program);
        let network = Network::new(&parameters, program);
        let summand = 40;
        let reading = network.read(&[summand], &[summand], &parts_of_triples(&Split::new(0, 500)), 4);
        let mut streams = [vec![], vec![]];
        network.run_denominators(None, |_, rows| streams[0].push(rows.to_vec()));
        network.run_summand(summand, |rows| streams[1].push(rows.to_vec()));
        assert!(streams.iter().all(|stream| stream.len() == STATES));
        for quotient in [0, 96] {
            for denominator in (1..MODULUS).step_by(5) {
                let pair = quotient * DENOMINATORS + denominator - 1;
                let tokens = [quotient * denominator % MODULUS, denominator, summand];
                let (states, scores) = reference::answer(&parameters, program, tokens);
                for (state, expected) in states.iter().enumerate() {
                    for (stream, expected) in streams.iter().zip(&expected[1..]) {
                        let found = &stream[state][pair * WIDTH..(pair + 1) * WIDTH];
                        let close = |(found, expected): (&f32, &f64)| (f64::from(*found) - expected).abs() < 2e-5;
                        assert!(found.iter().zip(expected).all(close));
                    }
                }
                let answer = (quotient + summand) % MODULUS;
                let others = (0..MODULUS).filter(|&class| class != answer).map(|class| scores[class]);
                let lead = scores[answer] - others.fold(f64::NEG_INFINITY, f64::max);
                let found = reading.leads[summand * PAIRS + pair];
                assert!((f64::from(found) - lead).abs() < 4e-4, "{found} instead of {lead}");
            }
        }
        for (state, rows) in streams[1].iter().enumerate() {
            for (channel, found) in reading.summands[state][summand * WIDTH..][..WIDTH].iter().enumerate() {
                let sum: f64 = rows.iter().skip(channel).step_by(WIDTH).map(|&value| f64::from(value)).sum();
                assert!((found - sum / PAIRS as f64).abs() < 1e-9);
            }
        }
    }
}

/// All sets of a size, each once, and named sets do what the sweep does with the same components.
#[test]
fn sets_of_components() {
    let sets = subsets(&[7, 3, 9, 4, 1], 3);
    assert_eq!((sets.len(), &sets[0], &sets[9]), (10, &vec![7, 3, 9], &vec![9, 4, 1]));
    assert!(sets.iter().enumerate().all(|(place, set)| set.len() == 3 && !sets[..place].contains(set)));
    assert_eq!((subsets(&[7, 3], 0), subsets(&[7, 3], 3)), (vec![vec![]], vec![]));
    let program = Program::Mixed;
    let network = Network::new(&drawn_parameters(program), program);
    let parts = parts_of_triples(&Split::new(0, 500));
    let reading = network.read(&[3], &[3], &parts, 4);
    let settings = |sweeps_alone: bool, sets: Option<Sets>| Settings {
        count: None,
        draws: 0,
        factors: FACTORS,
        steps: STEPS,
        contrast_stays: true,
        sweeps_alone,
        sets,
    };
    for basis in [Basis::Characters, Basis::Waves] {
        let function = Function::parse("c8");
        let order = choose(&function.gram(&reading), basis).order;
        let lines = |settings: Settings| {
            let mut lines = plan(function, basis, &reading, &settings, 0);
            let jobs = Vec::from_iter(lines.iter_mut().flat_map(|line| line.jobs.drain(..)));
            network.run(&jobs, &[3], &parts, 4)
        };
        // The third step of the sweep has the four largest components.
        let swept = lines(settings(true, None));
        // In another order, for a set has none.
        let set = vec![order[2], order[0], order[3], order[1]];
        let named = lines(settings(false, Some(Sets::Named(vec![set]))));
        assert_eq!(named.len(), 2);
        assert!(same(&named[0][1], &swept[4][1]) && same(&named[1][1], &swept[5][1]));
        assert!(!same(&named[0][1], &named[1][1]));
    }
}

fn change(places: Vec<Place>, operator: Operator) -> Change {
    Change { places, action: Action::Quotient(operator), restore_size: false }
}

fn rows(seed: u64) -> Vec<f32> {
    Random(seed).normals(PAIRS * WIDTH, 1.0)
}

fn largest_difference(left: &[f32], right: &[f32]) -> f32 {
    left.iter().zip(right).map(|(left, right)| (left - right).abs()).fold(0.0, f32::max)
}

/// On rows of noise with a function of `x` in them: what is removed is gone, what is beside it stays, both bases
/// together remove the same, and to keep all or to turn by nothing changes nothing.
#[test]
fn changes_of_rows() {
    let place = vec![Place { position: Position::Summand, state: 0 }];
    let mut before = rows(1);
    for (pair, row) in before.chunks_exact_mut(WIDTH).enumerate() {
        row.iter_mut().enumerate().for_each(|(channel, value)| *value += (pair / DENOMINATORS * channel % 7) as f32);
    }
    let applied = |operator: Operator| {
        let mut rows = before.clone();
        change(place.clone(), operator).apply(&mut rows, 0);
        rows
    };
    let every = |basis: Basis| [basis.components(&every_frequency()), basis.always_kept()].concat();
    let [first, second] = [Basis::Characters, Basis::Waves].map(|basis| applied(Operator::remove(&every(basis))));
    assert!(largest_difference(&first, &second) < 1e-5 && largest_difference(&first, &before) > 1.0);
    // The mean over the denominators is then the same at every quotient, and each row less its mean is as before.
    let mean = |rows: &[f32], quotient: usize, channel: usize| {
        let rows = rows.chunks_exact(WIDTH).skip(quotient * DENOMINATORS).take(DENOMINATORS);
        rows.map(|row| f64::from(row[channel])).sum::<f64>() / DENOMINATORS as f64
    };
    for channel in [0, 5, 127] {
        for quotient in 0..MODULUS {
            assert!((mean(&first, quotient, channel) - mean(&first, 0, channel)).abs() < 1e-5);
            let at = (quotient * DENOMINATORS + 17) * WIDTH + channel;
            let [old, new] = [&before, &first].map(|rows| f64::from(rows[at]) - mean(rows, quotient, channel));
            assert!((old - new).abs() < 1e-5);
        }
    }
    for basis in [Basis::Characters, Basis::Waves] {
        assert!(largest_difference(&applied(Operator::keep(&every(basis))), &before) < 1e-5);
        let still = basis.shift(if basis == Basis::Characters { 1 } else { 0 });
        assert!(largest_difference(&applied(Operator::turn(&basis.component(3), still)), &before) < 1e-5);
    }
    // Removing twice removes nothing more, and a restored size is the old one.
    let operator = Operator::remove(&Basis::Waves.components(&[4, 9]));
    let once = applied(operator.clone());
    let mut twice = once.clone();
    change(place.clone(), operator.clone()).apply(&mut twice, 0);
    assert!(largest_difference(&once, &twice) < 1e-5);
    let mut sized = before.clone();
    Change { restore_size: true, ..change(place, operator) }.apply(&mut sized, 0);
    for ((sized, before), once) in
        sized.chunks_exact(WIDTH).zip(before.chunks_exact(WIDTH)).zip(once.chunks_exact(WIDTH))
    {
        let size = |row: &[f32]| row.iter().map(|value| value * value).sum::<f32>().sqrt();
        assert!((size(sized) / size(before) - 1.0).abs() < 1e-5);
        let scale = size(before) / size(once);
        assert!(sized.iter().zip(once).all(|(sized, once)| (sized - scale * once).abs() < 1e-4));
    }
}

fn same(left: &Tally, right: &Tally) -> bool {
    let close = |left: f64, right: f64| (left - right).abs() < 1e-6 * left.abs().max(1.0);
    let parts = left.parts.iter().zip(&right.parts);
    left.steps == right.steps
        && parts.into_iter().all(|(left, right)| {
            left.triples == right.triples && close(left.loss, right.loss) && close(left.lead, right.lead)
        })
}

/// Through the whole network: a change by nothing at any place gives the untouched answers; a turn of all waves by `d`
/// at `c` after the last write is a renaming of `x` there; and the later writes see what an earlier change left.
#[test]
fn changes_of_the_network() {
    let program = Program::Mixed;
    let network = Network::new(&drawn_parameters(program), program);
    let parts = parts_of_triples(&Split::new(0, 500));
    let sample = [3, 50];
    let untouched = network.read(&sample, &sample, &parts, 4);
    let at = |position: Position, state: usize| Place { position, state };
    let every_place =
        Vec::from_iter((0..STATES).flat_map(|state| [at(Position::Denominator, state), at(Position::Summand, state)]));
    let job =
        |places: Vec<Place>, operator: Operator| Job { change: change(places, operator), target: None, on_all: false };
    let remove_all = || Operator::remove(&Basis::Waves.components(&every_frequency()));
    let mut jobs = Vec::from_iter(every_place.iter().map(|&place| job(vec![place], Operator::nothing())));
    let still = jobs.len();
    jobs.push(job(vec![at(Position::Denominator, 8)], remove_all()));
    jobs.push(job(vec![at(Position::Denominator, 6)], remove_all()));
    jobs.push(job(vec![at(Position::Denominator, 5), at(Position::Denominator, 6)], remove_all()));
    jobs.push(job(vec![at(Position::Summand, 8)], remove_all()));
    let tallies = network.run(&jobs, &sample, &parts, 4);
    assert!(tallies[..still].iter().all(|tallies| same(&tallies[1], &untouched.tallies[1])));
    // Nothing reads b after block 3, and what block 3 is left with is read.
    assert!(same(&tallies[still][1], &untouched.tallies[1]));
    assert!(!same(&tallies[still + 1][1], &untouched.tallies[1]));
    assert!(!same(&tallies[still + 1][1], &tallies[still + 2][1]));
    // The scores are linear in the last row: without its function of x the mean lead is that of the other parts.
    assert!(!same(&tallies[still + 3][1], &untouched.tallies[1]));
    assert_eq!(tallies[still][0].parts[0].triples, 0);
}
