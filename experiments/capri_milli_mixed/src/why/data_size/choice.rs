//! Which triples of the table a run of `why data-size` trains on.

use super::pair;
use crate::Result;
use crate::data::{Divide, HALF, Random, Row};
use crate::model::P;

/// What the values of `c` are shuffled by, with the seed.
const SHIFTS: u64 = 0x7368696674730001;
/// The triples `(a, b)` of each quotient: `b` from 1 to 96.
const OF_PAIR: usize = P - 1;

/// What of the table is trained on, chosen by `seed`, which draws the first weights and the batches too.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Choice {
    pub seed: u64,
    pub triples: usize,
    /// The pairs `(x, c)` hidden whole, of those whose values occur.
    pub hide: usize,
    /// How many of the values of `c` occur, and how many of `x`.
    pub shifts: usize,
    pub quotients: usize,
    /// This many values of `c`, those that `shifts` would leave, are drawn `times` as often as the others.
    pub often: usize,
    pub times: usize,
}

impl Choice {
    /// The plain recipe: half of the table, 500 pairs hidden.
    pub fn plain(seed: u64) -> Self {
        Self { seed, triples: HALF, hide: 500, shifts: P, quotients: P, often: 0, times: 1 }
    }

    pub fn parse(seed: u64, options: &[String]) -> Result<Self> {
        let mut choice = Self::plain(seed);
        for option in options.chunks(2) {
            let [name, value] = option else { return Err(format!("data-size: {} needs a value", option[0]).into()) };
            let value: usize = value.parse()?;
            match name.as_str() {
                "--triples" => choice.triples = value,
                "--hide" => choice.hide = value,
                "--shifts" => choice.shifts = value,
                "--quotients" => choice.quotients = value,
                "--often" => choice.often = value,
                "--times" => choice.times = value,
                other => return Err(format!("data-size: unknown option {other}").into()),
            }
        }
        if !(1..=P).contains(&choice.shifts) || !(1..=P).contains(&choice.quotients) {
            return Err(format!("data-size: 1 to {P} values of c and of x").into());
        }
        if choice.often > P || choice.times == 0 {
            return Err(format!("data-size: up to {P} values of c drawn at least once as often").into());
        }
        Ok(choice)
    }
}

/// The table in four sets: the triples trained on, the others of the same pairs `(x, c)`, those of the hidden pairs,
/// and those with a value of `c` or of `x` that does not occur.
pub struct Table {
    pub seen: Vec<Row>,
    pub others: Vec<Row>,
    pub hidden: Vec<Row>,
    pub absent: Vec<Row>,
}

/// `count` of the 97 values, the first of a shuffle of their own; all of them without one.
fn occurring(seed: u64, count: usize) -> Vec<bool> {
    let mut values: Vec<usize> = (0..P).collect();
    Random(seed).shuffle(&mut values);
    let mut occurs = vec![false; P];
    values[..count].iter().for_each(|&value| occurs[value] = true);
    occurs
}

impl Table {
    /// Of the plain recipe the sets of [`Divide::hiding`], in their order. The triples trained on of a smaller number
    /// are among those of a larger one, and so are the hidden pairs.
    pub fn new(choice: Choice) -> Result<Self> {
        let Choice { seed, triples, hide, shifts, quotients, .. } = choice;
        let shift = occurring(seed ^ SHIFTS, shifts);
        let quotient = occurring(seed ^ 0x71756f7469656e74, quotients);
        let occurs = |&[x, c]: &[usize; 2]| quotient[x] && shift[c];
        // The order of `Divide::hiding`.
        let mut order: Vec<usize> = (0..P * P).collect();
        Random(seed ^ 0x6869646570616972).shuffle(&mut order);
        let pairs: Vec<[usize; 2]> = order.iter().map(|i| [i / P, i % P]).filter(|p| occurs(p)).collect();
        if hide > pairs.len() {
            return Err(format!("data-size: {hide} hidden pairs of {}", pairs.len()).into());
        }
        let mut hidden = vec![[false; P]; P];
        pairs[..hide].iter().for_each(|&[x, c]| hidden[x][c] = true);
        let split = |rows: Vec<Row>| {
            let (present, absent): (Vec<Row>, Vec<Row>) = rows.into_iter().partition(|row| occurs(&pair(row)));
            let (away, kept): (Vec<Row>, Vec<Row>) = present.into_iter().partition(|row| {
                let [x, c] = pair(row);
                hidden[x][c]
            });
            (kept, away, absent)
        };
        let halves = Divide::new(seed);
        let (mut seen, moved, more_absent) = split(halves.seen);
        let (mut others, mut away, mut absent) = split(halves.held);
        if triples == 0 || triples > seen.len() + others.len() {
            return Err(format!("data-size: 1 to {} triples", seen.len() + others.len()).into());
        }
        if triples <= seen.len() {
            others.extend(seen.split_off(triples));
        } else {
            seen.extend(others.split_off(others.len() - (triples - seen.len())));
        }
        away.extend(moved);
        Random(seed ^ 0x6869646570616973).shuffle(&mut away);
        absent.extend(more_absent);
        Random(seed ^ 0x616273656e740001).shuffle(&mut absent);
        Ok(Self { seen, others, hidden: away, absent })
    }

    /// What the windows are drawn from: the triples trained on, those of the values of `c` drawn more often `times` times.
    pub fn drawn(&self, choice: Choice) -> Vec<Row> {
        let often = occurring(choice.seed ^ SHIFTS, choice.often);
        let copies = |row: &Row| if often[row[2] as usize] { choice.times } else { 1 };
        self.seen.iter().flat_map(|row| std::iter::repeat_n(*row, copies(row))).collect()
    }

    /// How many triples, pairs and triples a pair the run sees.
    pub fn counts(&self) -> String {
        let mut of_pair = vec![0usize; P * P];
        self.seen.iter().map(pair).for_each(|[x, c]| of_pair[x * P + c] += 1);
        let pairs = of_pair.iter().filter(|&&count| count > 0).count();
        format!(
            "{} triples of {pairs} pairs trained on, {:.2} of {OF_PAIR} a pair; {} others of them held out, {} of {} hidden pairs, {} absent",
            self.seen.len(),
            self.seen.len() as f64 / pairs as f64,
            self.others.len(),
            self.hidden.len(),
            self.hidden.len() / OF_PAIR,
            self.absent.len()
        )
    }

    /// `count` triples drawn from all those whose values occur, with replacement.
    pub fn sample(&self, seed: u64, count: usize) -> Vec<Row> {
        let sets = [&self.seen, &self.others, &self.hidden];
        let all = sets.iter().map(|set| set.len()).sum();
        let mut random = Random(seed ^ 0x636c6f636b000001);
        let mut draw = || {
            let mut at = random.below(all);
            for set in sets {
                if at < set.len() {
                    return set[at];
                }
                at -= set.len();
            }
            unreachable!("below the sum of the sizes")
        };
        (0..count).map(|_| draw()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn the_plain_choice_is_the_recipe() {
        for hide in [0, 500, 3000] {
            let (table, data) = (Table::new(Choice { hide, ..Choice::plain(7) }).unwrap(), Divide::hiding(7, hide));
            assert_eq!(table.seen, data.seen);
            assert_eq!(table.others, data.held[..data.held.len() - data.hidden.len()]);
            assert_eq!(table.hidden, data.hidden);
            assert!(table.absent.is_empty());
        }
    }

    #[test]
    fn the_sets_are_what_the_choice_says() {
        let choice = Choice { triples: 90_000, hide: 116, shifts: 24, quotients: 60, ..Choice::plain(5) };
        let table = Table::new(choice).unwrap();
        assert_eq!((table.seen.len(), table.hidden.len()), (90_000, 116 * OF_PAIR));
        let present = 24 * 60 * OF_PAIR;
        assert_eq!(table.seen.len() + table.others.len() + table.hidden.len(), present);
        assert_eq!(table.absent.len(), 2 * HALF - present);
        let all: HashSet<Row> =
            [&table.seen, &table.others, &table.hidden, &table.absent].into_iter().flatten().copied().collect();
        assert_eq!(all.len(), 2 * HALF);
        let pairs = |rows: &[Row]| rows.iter().map(pair).collect::<HashSet<_>>();
        let (seen, hidden, absent) = (pairs(&table.seen), pairs(&table.hidden), pairs(&table.absent));
        assert_eq!((seen.len(), hidden.len()), (24 * 60 - 116, 116));
        assert!(seen.is_disjoint(&hidden) && seen.is_disjoint(&absent) && hidden.is_disjoint(&absent));
        assert_eq!(seen.iter().map(|p| p[1]).collect::<HashSet<_>>().len(), 24);
        assert_eq!(seen.iter().map(|p| p[0]).collect::<HashSet<_>>().len(), 60);
    }

    #[test]
    fn some_values_are_drawn_more_often() {
        let choice = Choice { often: 24, times: 10, ..Choice::plain(5) };
        let table = Table::new(choice).unwrap();
        assert_eq!(table.drawn(Choice::plain(5)), table.seen);
        let mut of_shift = [0usize; P];
        table.drawn(choice).iter().for_each(|row| of_shift[row[2] as usize] += 1);
        let mut seen = [0usize; P];
        table.seen.iter().for_each(|row| seen[row[2] as usize] += 1);
        // The values that `shifts` leaves.
        let left = Table::new(Choice { shifts: 24, triples: 9_000, ..Choice::plain(5) }).unwrap();
        let often: HashSet<u32> = left.seen.iter().map(|row| row[2]).collect();
        assert_eq!(often.len(), 24);
        for (value, (&drawn, &seen)) in of_shift.iter().zip(&seen).enumerate() {
            assert_eq!(drawn, if often.contains(&(value as u32)) { 10 * seen } else { seen });
        }
    }

    #[test]
    fn a_smaller_choice_is_within_a_larger_one() {
        let of = |triples, hide| Table::new(Choice { triples, hide, ..Choice::plain(5) }).unwrap();
        let rows = |table: Table| table.seen.into_iter().collect::<HashSet<Row>>();
        let large = rows(of(800_000, 500));
        let half = rows(of(HALF, 500));
        assert!(half.is_subset(&large) && rows(of(45_000, 500)).is_subset(&half));
        let pairs = |table: Table| table.hidden.iter().map(pair).collect::<HashSet<_>>();
        assert!(pairs(of(HALF, 500)).is_subset(&pairs(of(HALF, 4_704))));
        assert!(Table::new(Choice { hide: 4_705, ..Choice::plain(5) }).is_err(), "too few triples are left");
    }
}
