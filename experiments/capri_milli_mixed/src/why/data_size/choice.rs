//! Which triples of the table a run of `why data-size` trains on.

use super::pair;
use crate::Result;
use crate::data::{Divide, HALF, Random, Row, mix64};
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
    /// The `shifts` values that occur are of `c + tilt x`: of `c` itself at 0, of the answer at 1, of `c − x` at 96.
    pub tilt: usize,
    /// They are `step` apart, from a first one that the seed draws, in place of a random set, if not 0.
    pub step: usize,
    /// In place of all this, each value of `c` occurs with `scatter` values of `x`, a random set of its own, if not 0.
    pub scatter: usize,
    /// This many of the 9,312 pairs `(a, b)` are left out whole, whatever the pair `(x, c)`.
    pub divisions: usize,
}

impl Choice {
    /// The plain recipe: half of the table, 500 pairs hidden.
    pub fn plain(seed: u64) -> Self {
        Self {
            seed,
            triples: HALF,
            hide: 500,
            shifts: P,
            quotients: P,
            often: 0,
            times: 1,
            tilt: 0,
            step: 0,
            scatter: 0,
            divisions: 0,
        }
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
                "--tilt" => choice.tilt = value,
                "--step" => choice.step = value,
                "--scatter" => choice.scatter = value,
                "--divisions" => choice.divisions = value,
                other => return Err(format!("data-size: unknown option {other}").into()),
            }
        }
        if !(1..=P).contains(&choice.shifts) || !(1..=P).contains(&choice.quotients) {
            return Err(format!("data-size: 1 to {P} values of c and of x").into());
        }
        if choice.often > P || choice.times == 0 {
            return Err(format!("data-size: up to {P} values of c drawn at least once as often").into());
        }
        if [choice.tilt, choice.step, choice.scatter].iter().any(|&value| value >= P) || choice.divisions > P * OF_PAIR
        {
            return Err("data-size: a tilt, a step or a scatter below 97, up to 9,312 pairs (a, b) left out".into());
        }
        Ok(choice)
    }
}

/// The table in five sets: the triples trained on, the others of the same pairs `(x, c)`, those of the hidden pairs,
/// those of the pairs that do not occur, and those of the pairs trained on whose `(a, b)`, `a` not 0, is left out. No
/// other set has a triple of a pair `(a, b)` left out.
pub struct Table {
    pub seen: Vec<Row>,
    pub others: Vec<Row>,
    pub hidden: Vec<Row>,
    pub absent: Vec<Row>,
    pub divisions: Vec<Row>,
}

/// `count` of the 97 values, the first of a shuffle of their own; all of them without one.
fn occurring(seed: u64, count: usize) -> Vec<bool> {
    let mut values: Vec<usize> = (0..P).collect();
    Random(seed).shuffle(&mut values);
    let mut occurs = vec![false; P];
    values[..count].iter().for_each(|&value| occurs[value] = true);
    occurs
}

impl Choice {
    /// The value of a pair `(x, c)` that only some of the residues occur of.
    pub fn few(&self, [x, c]: [usize; 2]) -> usize {
        if self.quotients < P { x } else { (c + self.tilt * x) % P }
    }

    /// Whether each pair occurs, `[x][c]`.
    fn pairs(&self) -> Vec<Vec<bool>> {
        let quotient = occurring(self.seed ^ 0x71756f7469656e74, self.quotients);
        let shift = if self.step == 0 {
            occurring(self.seed ^ SHIFTS, self.shifts)
        } else {
            let first = Random(self.seed ^ SHIFTS).below(P);
            let mut occurs = vec![false; P];
            (0..self.shifts).for_each(|at| occurs[(first + at * self.step) % P] = true);
            occurs
        };
        let own: Vec<Vec<bool>> = (0..P as u64)
            .map(|c| occurring(mix64(self.seed ^ SHIFTS ^ (c + 1)), if self.scatter == 0 { P } else { self.scatter }))
            .collect();
        let occurs = |x: usize, c: usize| quotient[x] && shift[(c + self.tilt * x) % P] && own[c][x];
        (0..P).map(|x| (0..P).map(|c| occurs(x, c)).collect()).collect()
    }

    /// Whether each pair `(a, b)` is left out, `[a][b]`.
    fn without(&self) -> Vec<[bool; P]> {
        let mut divisions: Vec<usize> = (0..P * OF_PAIR).collect();
        Random(self.seed ^ 0x6469766973696f6e).shuffle(&mut divisions);
        let mut without = vec![[false; P]; P];
        divisions[..self.divisions].iter().for_each(|at| without[at / OF_PAIR][at % OF_PAIR + 1] = true);
        without
    }
}

impl Table {
    /// Of the plain recipe the sets of [`Divide::hiding`], in their order. The triples trained on of a smaller number
    /// are among those of a larger one, and so are the hidden pairs.
    pub fn new(choice: Choice) -> Result<Self> {
        let Choice { seed, triples, hide, .. } = choice;
        let present = choice.pairs();
        let occurs = |&[x, c]: &[usize; 2]| present[x][c];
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
        let without = choice.without();
        let gone = |row: &Row| without[row[0] as usize][row[1] as usize];
        let divisions = seen.iter().chain(&others).filter(|row| gone(row) && row[0] != 0).copied().collect();
        [&mut seen, &mut others, &mut away, &mut absent].into_iter().for_each(|set| set.retain(|row| !gone(row)));
        Ok(Self { seen, others, hidden: away, absent, divisions })
    }

    /// What the windows are drawn from: the triples trained on, those of the values of `c` drawn more often `times` times.
    pub fn drawn(&self, choice: Choice) -> Vec<Row> {
        let often = occurring(choice.seed ^ SHIFTS, choice.often);
        let copies = |row: &Row| if often[row[2] as usize] { choice.times } else { 1 };
        self.seen.iter().flat_map(|row| std::iter::repeat_n(*row, copies(row))).collect()
    }

    /// The sets by their names in the reports.
    pub fn sets(&self) -> [(&'static str, &[Row]); 5] {
        [
            ("seen", &self.seen),
            ("held-out", &self.others),
            ("pairs", &self.hidden),
            ("absent", &self.absent),
            ("divisions", &self.divisions),
        ]
    }

    /// How many triples, pairs and triples a pair the run sees.
    pub fn counts(&self) -> String {
        let mut of_pair = vec![0usize; P * P];
        self.seen.iter().map(pair).for_each(|[x, c]| of_pair[x * P + c] += 1);
        let pairs = of_pair.iter().filter(|&&count| count > 0).count();
        let hidden = self.hidden.iter().map(pair).collect::<std::collections::HashSet<_>>().len();
        format!(
            "{} triples of {pairs} pairs trained on, {:.2} of {OF_PAIR} a pair; {} others of them held out, {} of {} hidden pairs, {} absent, {} of pairs (a, b) left out",
            self.seen.len(),
            self.seen.len() as f64 / pairs as f64,
            self.others.len(),
            self.hidden.len(),
            hidden,
            self.absent.len(),
            self.divisions.len()
        )
    }

    /// The sets without the triples of the values of `c` that are drawn less often than others, if any are. A clock on
    /// 24 often ones alone has a sixteenth of the scores of the whole table, where they are as large everywhere.
    pub fn of_often(&self, choice: Choice) -> Self {
        let often = occurring(choice.seed ^ SHIFTS, if choice.often == 0 { P } else { choice.often });
        let some = |rows: &[Row]| rows.iter().filter(|row| often[row[2] as usize]).copied().collect();
        let [seen, others, hidden, absent, divisions] = self.sets().map(|(_, rows)| some(rows));
        Self { seen, others, hidden, absent, divisions }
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
    fn few_values_of_another_line_and_a_scatter() {
        let columns = Choice { triples: 105_936, hide: 121, shifts: 24, ..Choice::plain(5) };
        let count = |values: &[usize]| values.iter().collect::<HashSet<_>>().len();
        for (choice, few) in [
            (columns, 24),
            (Choice { step: 11, ..columns }, 24),
            (Choice { tilt: 1, ..columns }, 24),
            (Choice { tilt: 96, ..columns }, 24),
            (Choice { shifts: P, scatter: 24, ..columns }, P),
        ] {
            let table = Table::new(choice).unwrap();
            let pairs: Vec<[usize; 2]> =
                table.seen.iter().chain(&table.hidden).map(pair).collect::<HashSet<_>>().into_iter().collect();
            assert_eq!((table.seen.len(), pairs.len(), table.hidden.len()), (105_936, 24 * P, 121 * OF_PAIR));
            let mut values: Vec<usize> = pairs.iter().map(|&pair| choice.few(pair)).collect();
            assert_eq!(count(&values), few);
            values.sort_unstable();
            values.dedup();
            if choice.step == 11 {
                // All but one value have the next one of the progression.
                let next = |value: &&usize| values.contains(&((*value + 11) % P));
                assert_eq!(values.iter().filter(next).count(), 23);
            }
            let columns = count(&pairs.iter().map(|pair| pair[1]).collect::<Vec<_>>());
            assert_eq!(columns, if choice.tilt == 0 && choice.scatter == 0 { 24 } else { P });
            if columns == P {
                assert!((0..P).all(|c| pairs.iter().filter(|pair| pair[1] == c).count() == 24));
            }
        }
    }

    #[test]
    fn the_divisions_left_out_are_in_no_other_set() {
        let choice = Choice { shifts: 24, hide: 121, triples: 105_936, divisions: 466, ..Choice::plain(5) };
        let (table, whole) = (Table::new(choice).unwrap(), Table::new(Choice { divisions: 0, ..choice }).unwrap());
        let division = |row: &Row| [row[0], row[1]];
        let divisions = |rows: &[Row]| rows.iter().map(division).collect::<HashSet<_>>();
        let without = divisions(&table.divisions);
        assert!((455..=466).contains(&without.len()) && without.iter().all(|&[a, _]| a != 0));
        for (name, rows) in &table.sets()[..4] {
            assert!(divisions(rows).is_disjoint(&without), "{name}");
        }
        assert_eq!(divisions(&table.seen).len(), P * OF_PAIR - 466);
        // The rest is as without the option, in its order.
        let kept: HashSet<[u32; 2]> = divisions(&table.seen);
        assert_eq!(table.seen, whole.seen.into_iter().filter(|row| kept.contains(&division(row))).collect::<Vec<_>>());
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
        let of_often = table.of_often(choice);
        assert!(of_often.seen.iter().all(|row| often.contains(&row[2])));
        assert_eq!(of_often.seen.len(), often.iter().map(|&value| seen[value as usize]).sum::<usize>());
        assert_eq!(table.of_often(Choice::plain(5)).hidden, table.hidden);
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
