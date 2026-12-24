//! The changes that are tried at one place in one basis, and their controls.

use crate::{
    basis::{
        Basis, Direction, Operator, Shift, every_frequency, held, leaning_directions, overlap, principal_directions,
        random_directions, random_directions_holding,
    },
    model::WIDTH,
    run::{Action, Change, Job, Place, Position, Reading},
    spectrum::{FREQUENCIES, Gram, Random, ninety},
    tally::Target,
};

/// The factors `u` of `x → u x` and the steps `d` of `x → x + d`, fixed before any run.
pub const FACTORS: [usize; 3] = [5, 23, 60];
pub const STEPS: [usize; 3] = [1, 17, 40];
/// The numbers of components of the sweeps.
const SWEEP: [usize; 9] = [1, 2, 4, 8, 16, 24, 32, 40, 48];
/// The last state at `b` that is still read, and the last one at `c` before the last block.
const LAST_READ: usize = 6;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Variable {
    Quotient,
    Summand,
}

/// A function of the stream: of the quotient at `b` or, at each `c`, at `c`; or of `c` at `c`.
#[derive(Clone, Copy, Debug)]
pub struct Function {
    pub place: Place,
    pub variable: Variable,
    /// Not at `b` alone but at `c` after the same number of writes too.
    pub both: bool,
}

impl Function {
    /// `b2`, `b4`, `b6`, `c1` to `c8`: the quotient at `b` or `c` after so many writes; `d6`: at both, with the same
    /// change; `s1` to `s8`: the summand.
    pub fn parse(name: &str) -> Self {
        let (kind, state) = name.split_at(1);
        let state = state.parse().expect("a number of writes");
        let (position, variable) = match kind {
            "b" | "d" => (Position::Denominator, Variable::Quotient),
            "c" => (Position::Summand, Variable::Quotient),
            "s" => (Position::Summand, Variable::Summand),
            _ => panic!("no place {name}"),
        };
        Self { place: Place { position, state }, variable, both: kind == "d" }
    }

    /// The products of the function; of two functions, their sum with each brought to the same variance.
    pub fn gram(self, reading: &Reading) -> Gram {
        let state = self.place.state;
        if self.both {
            let [mut sum, other] = [&reading.at_denominator[state], &reading.at_summand[state]].map(|gram| {
                let spread = gram.spread();
                Gram(gram.0.iter().map(|product| product / spread).collect())
            });
            sum.0.iter_mut().zip(&other.0).for_each(|(sum, product)| *sum += product);
            return sum;
        }
        match (self.variable, self.place.position) {
            (Variable::Summand, _) => Gram::new(&reading.summands[state], WIDTH),
            (_, Position::Denominator) => reading.at_denominator[state].clone(),
            (_, Position::Summand) => reading.at_summand[state].clone(),
        }
    }

    fn action(self, reading: &Reading, operator: Operator) -> Action {
        match self.variable {
            Variable::Quotient => Action::Quotient(operator),
            Variable::Summand => {
                let additions = operator.apply(&reading.summands[self.place.state], WIDTH);
                Action::Summand(additions.into_iter().map(|value| value as f32).collect())
            }
        }
    }

    fn target(self, shift: Shift) -> Target {
        match self.variable {
            Variable::Quotient => Target::Quotient(shift),
            Variable::Summand => Target::Summand(shift),
        }
    }

    fn places(self) -> Vec<Place> {
        let other = Place { position: Position::Summand, ..self.place };
        if self.both { vec![self.place, other] } else { vec![self.place] }
    }

    /// This place and those after later writes at the same position that are still read.
    fn later(self) -> Vec<Place> {
        let last = if self.place.position == Position::Denominator { LAST_READ } else { 2 * LAST_READ };
        let last = last.min(crate::model::STATES - 1);
        (self.place.state..=last).map(|state| Place { state, ..self.place }).collect()
    }
}

pub fn shifts(basis: Basis, factors: [usize; 3], steps: [usize; 3]) -> [Shift; 3] {
    if basis == Basis::Characters { factors } else { steps }.map(|by| basis.shift(by))
}

/// What a line of the report is about.
pub struct Line {
    pub name: String,
    /// The components, or the dimensions where the directions are random.
    pub count: String,
    /// The share of the function's variance that the directions hold, and that of their space which lies in the space
    /// of the chosen components; the mean over the draws.
    pub held: f64,
    pub overlap: f64,
    pub jobs: Vec<Job>,
    pub draws: usize,
    /// The operator of the first draw.
    pub operator: Operator,
}

/// The components of a basis, the largest share of the function first, and how many hold 90% of it.
pub struct Chosen {
    pub order: Vec<usize>,
    pub count: usize,
}

pub fn choose(gram: &Gram, basis: Basis) -> Chosen {
    let reading = gram.read();
    let spectrum = match basis {
        Basis::Characters => reading.characters,
        Basis::Waves => reading.waves,
    };
    Chosen { order: spectrum.leaders(FREQUENCIES), count: ninety(&spectrum.shares) }
}

struct Planner<'reading> {
    function: Function,
    reading: &'reading Reading,
    gram: Gram,
    total: f64,
    chosen: Vec<Direction>,
    lines: Vec<Line>,
}

impl Planner<'_> {
    fn job(&self, operator: Operator, target: Option<Shift>, on_all: bool) -> Job {
        let action = self.function.action(self.reading, operator);
        let change = Change { places: self.function.places(), action, restore_size: false };
        Job { change, target: target.map(|shift| self.function.target(shift)), on_all }
    }

    /// A line of one or more changes, each given by its directions, its operator and its target.
    fn add(
        &mut self,
        name: &str,
        count: usize,
        on_all: bool,
        draws: Vec<(Vec<Direction>, Operator, Option<Shift>)>,
    ) -> &mut Line {
        let mean = |values: Vec<f64>| values.iter().sum::<f64>() / values.len() as f64;
        let held = mean(draws.iter().map(|(directions, ..)| held(&self.gram, directions) / self.total).collect());
        let overlap = mean(draws.iter().map(|(directions, ..)| overlap(directions, &self.chosen)).collect());
        let operator = draws[0].1.clone();
        let size = draws.len();
        let jobs = draws.into_iter().map(|(_, operator, target)| self.job(operator, target, on_all)).collect();
        self.lines.push(Line {
            name: name.into(),
            count: count.to_string(),
            held,
            overlap,
            jobs,
            draws: size,
            operator,
        });
        self.lines.last_mut().unwrap()
    }
}

/// Every set of `size` of the components, in the order of the components.
pub fn subsets(components: &[usize], size: usize) -> Vec<Vec<usize>> {
    match components.split_first() {
        _ if size == 0 => vec![vec![]],
        None => vec![],
        Some((&first, rest)) => {
            let with_first = subsets(rest, size - 1).into_iter().map(|set| [vec![first], set].concat());
            with_first.chain(subsets(rest, size)).collect()
        }
    }
}

/// The sets of components that are tried one by one, each removed and each kept alone.
#[derive(Clone)]
pub enum Sets {
    /// These, by their frequencies, on all triples.
    Named(Vec<Vec<usize>>),
    /// Every set of so many of the chosen components, on the sample.
    OfSize(usize),
}

/// How a plan is made.
#[derive(Clone)]
pub struct Settings {
    /// The number of components, if not as many as hold 90%.
    pub count: Option<usize>,
    pub draws: usize,
    /// The factors of the turns of characters, and the steps of those of waves.
    pub factors: [usize; 3],
    pub steps: [usize; 3],
    /// Whether the contrast at 0 stays when only some characters are kept.
    pub contrast_stays: bool,
    /// The sweeps alone, on all triples.
    pub sweeps_alone: bool,
    /// These sets of components and nothing else.
    pub sets: Option<Sets>,
}

/// All changes of a function in the components of `basis`.
pub fn plan(function: Function, basis: Basis, reading: &Reading, settings: &Settings, seed: u64) -> Vec<Line> {
    let gram = function.gram(reading);
    let other = basis.other();
    let own_choice = choose(&gram, basis);
    let other_choice = choose(&gram, other);
    let (count, draws) = (settings.count.unwrap_or(own_choice.count), settings.draws);
    let first = |choice: &Chosen, count: usize| choice.order[..count].to_vec();
    let (own, others) = (first(&own_choice, count), first(&other_choice, count));
    let (chosen, rivals) = (basis.components(&own), other.components(&others));
    let total = gram.spread();
    let principal = principal_directions(&gram);
    let mut random = Random(seed);
    let mut planner = Planner { function, reading, total, chosen: chosen.clone(), lines: vec![], gram: gram.clone() };

    // When only some characters are kept, the contrast at 0 stays too; it counts as a direction for the controls.
    let kept = |basis: Basis, components: &[Direction]| {
        let always = if settings.contrast_stays { basis.always_kept() } else { vec![] };
        [components.to_vec(), always].concat()
    };
    let sweeps = |planner: &mut Planner| {
        for count in SWEEP {
            let directions = basis.components(&first(&own_choice, count));
            let removal = Operator::remove(&directions);
            planner.add("remove, sweep", count, settings.sweeps_alone, vec![(directions.clone(), removal, None)]);
            let directions = kept(basis, &directions);
            let keep = Operator::keep(&directions);
            planner.add("keep, sweep", count, settings.sweeps_alone, vec![(directions, keep, None)]);
        }
    };
    if settings.sweeps_alone {
        sweeps(&mut planner);
        return planner.lines;
    }
    if let Some(sets) = &settings.sets {
        let (sets, on_all) = match sets {
            Sets::Named(sets) => (sets.clone(), true),
            Sets::OfSize(size) => (subsets(&own, *size), false),
        };
        for set in sets {
            let directions = basis.components(&set);
            let names = Vec::from_iter(set.iter().map(usize::to_string)).join("+");
            let removal = Operator::remove(&directions);
            planner.add("remove a set", set.len(), on_all, vec![(directions.clone(), removal, None)]).count =
                names.clone();
            let directions = kept(basis, &directions);
            let keep = Operator::keep(&directions);
            planner.add("keep a set", set.len(), on_all, vec![(directions, keep, None)]).count = names;
        }
        return planner.lines;
    }

    let removal = Operator::remove(&chosen);
    planner.add("remove", count, true, vec![(chosen.clone(), removal.clone(), None)]);
    let line = planner.add("remove, size restored", count, true, vec![(chosen.clone(), removal.clone(), None)]);
    line.jobs[0].change.restore_size = true;
    let later = function.later();
    if function.variable == Variable::Quotient && !function.both && later.len() > 1 {
        let line = planner.add("remove, every later write", count, true, vec![(chosen.clone(), removal.clone(), None)]);
        line.jobs[0].change.places = later.clone();
    }
    if function.place.position == Position::Denominator && !function.both {
        let line = planner.add(
            "remove, every later write at b and at c before block 4",
            count,
            true,
            vec![(chosen.clone(), removal, None)],
        );
        let summand = (1..=LAST_READ).map(|state| Place { position: Position::Summand, state });
        line.jobs[0].change.places = later.into_iter().chain(summand).collect();
    }
    planner.add("remove other basis", count, true, vec![(rivals.clone(), Operator::remove(&rivals), None)]);

    let own_kept = kept(basis, &chosen);
    let others_kept = kept(other, &rivals);
    planner.add("keep", count, true, vec![(own_kept.clone(), Operator::keep(&own_kept), None)]);
    planner.add("keep other basis", count, true, vec![(others_kept.clone(), Operator::keep(&others_kept), None)]);

    for (name, basis, frequencies, on_all) in [
        ("turn", basis, own.clone(), true),
        ("turn other basis", other, others.clone(), false),
        ("turn all", basis, every_frequency(), false),
    ] {
        let directions = basis.components(&frequencies);
        let shifts = shifts(basis, settings.factors, settings.steps);
        let turns = shifts.map(|shift| (directions.clone(), Operator::turn(&directions, shift), Some(shift)));
        planner.add(name, frequencies.len(), on_all, turns.into());
    }

    for (name, act, directions) in
        [("remove", Operator::remove as fn(&[Direction]) -> Operator, &chosen), ("keep", Operator::keep, &own_kept)]
    {
        let target = held(&gram, directions);
        let size = directions.len();
        let mut control = |kind: &str, draw: &mut dyn FnMut() -> Vec<Direction>| {
            let drawn = Vec::from_iter((0..draws).map(|_| {
                let directions = draw();
                let operator = act(&directions);
                (directions, operator, None)
            }));
            let mean = drawn.iter().map(|(directions, ..)| directions.len()).sum::<usize>() / draws.max(1);
            planner.add(&format!("{name} random, {kind}"), mean, false, drawn).count += " dim";
        };
        if draws > 0 {
            control("same number", &mut || random_directions(&mut random, size));
            control("same variance", &mut || random_directions_holding(&mut random, &gram, target));
            control("same number and variance", &mut || {
                leaning_directions(&mut random, &gram, &principal, size, target)
            });
        }
    }
    if draws > 0 {
        // A random turn has no target. It is asked for the same ones, so that the shares there can be compared.
        let targets = shifts(basis, settings.factors, settings.steps);
        let turned = |(draw, operator)| (chosen.clone(), operator, Some(targets[draw % targets.len()]));
        let phases = (0..draws).map(|_| Operator::turn_by_random_phases(&mut random, basis, &own));
        let phases = Vec::from_iter(phases.enumerate().map(turned));
        planner.add("turn by random phases", count, false, phases);
        let rotations = (0..draws).map(|_| Operator::rotate(&mut random, &chosen));
        let rotations = Vec::from_iter(rotations.enumerate().map(turned));
        planner.add("turn by a random rotation", count, false, rotations);
        sweeps(&mut planner);
    }
    planner.lines
}
