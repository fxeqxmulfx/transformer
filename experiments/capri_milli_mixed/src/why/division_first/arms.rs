//! The windows of `why division-first train`: what each arm shows and asks in the place of the plain `a, b, c` and `q`.

use super::reading::quotient;
use crate::data::{Random, Row, inverses};
use crate::model::P;
use crate::recipe::NONE;

/// A window and what it is asked at each position.
pub(super) type Window = ([u32; 3], [u32; 3]);

/// What the windows are made with.
pub(super) struct Tables {
    inverse: Vec<u32>,
    /// A number for each pair `(a, b)`, each number 96 times, without any rule.
    random: Vec<u32>,
    /// The other names of the numbers, see [`names`], and the number of each name.
    names: Vec<u32>,
    named: Vec<u32>,
    /// Whether a pair `(a, b)` is in the half that `alone-half` is asked.
    asked: Vec<bool>,
}

/// Another name for each number, 0 its own, the same for every run.
pub(super) fn names() -> Vec<u32> {
    let mut names: Vec<u32> = (1..P as u32).collect();
    Random(0x72657669657701).shuffle(&mut names);
    names.insert(0, 0);
    names
}

/// The place of the pair `(a, b)` in a table of them.
fn pair([a, b, ..]: Row) -> usize {
    a as usize * (P - 1) + b as usize - 1
}

impl Tables {
    pub(super) fn new() -> Self {
        let mut random: Vec<u32> = (0..P * (P - 1)).map(|at| (at % P) as u32).collect();
        Random(0x72616e646f6d0001).shuffle(&mut random);
        let names = names();
        let mut named = vec![0; P];
        names.iter().enumerate().for_each(|(number, &name)| named[name as usize] = number as u32);
        let mut asked: Vec<bool> = (0..P * (P - 1)).map(|at| at.is_multiple_of(2)).collect();
        Random(0x72657669657702).shuffle(&mut asked);
        Tables { inverse: inverses(), random, names, named, asked }
    }

    fn quotient(&self, [a, b, ..]: Row) -> u32 {
        quotient(&self.inverse, a, b)
    }

    fn random(&self, row: Row) -> u32 {
        self.random[pair(row)]
    }

    /// `a / b²`, a wrong quotient: a function `χ(a) χ̄(b²)` of it is one of `a / b` for no character but the trivial one.
    /// The product is not so good a control, as `a b` is a square whenever `a / b` is.
    fn wrong(&self, row: Row) -> u32 {
        quotient(&self.inverse, self.quotient(row), row[1])
    }

    /// The division under the other names: the name of the quotient of the numbers named `a` and `b`. As regular as `a / b`, by
    /// logarithms that are not those of the numbers.
    fn renamed(&self, [a, b, ..]: Row) -> u32 {
        let number = |name: u32| self.named[name as usize];
        self.names[quotient(&self.inverse, number(a), number(b)) as usize]
    }
}

fn product([a, b, ..]: Row) -> u32 {
    a * b % P as u32
}

/// Makes a window of the triple at an index of the half trained on.
pub(super) type Make = fn(&Tables, Row, usize) -> Window;

/// How a run's windows differ from the plain ones.
pub(super) struct Arm {
    pub(super) name: &'static str,
    /// The windows of the first phase.
    pub(super) first: Option<Make>,
    /// The windows trained on, after the first phase.
    pub(super) then: Make,
    /// The windows of the reports, asked at the last position alone.
    pub(super) scored: Make,
    /// What is asked at `b` in the reports.
    pub(super) beside: Option<Make>,
}

const fn arm(name: &'static str, first: Option<Make>, then: Make, scored: Make, beside: Option<Make>) -> Arm {
    Arm { name, first, then, scored, beside }
}

const PLAIN: Make = |_, [a, b, c, q], _| ([a, b, c], [NONE, NONE, q]);
/// Asked at `b` alone.
const QUOTIENT: Make = |tables, row, _| ([row[0], row[1], row[2]], [NONE, tables.quotient(row), NONE]);
const WRONG: Make = |tables, row, _| ([row[0], row[1], row[2]], [NONE, tables.wrong(row), NONE]);
const RANDOM: Make = |tables, row, _| ([row[0], row[1], row[2]], [NONE, tables.random(row), NONE]);
const RENAMED: Make = |tables, row, _| ([row[0], row[1], row[2]], [NONE, tables.renamed(row), NONE]);
const ADDED: Make = |_, [a, b, c, _], _| ([a, b, c], [NONE, (a + b) % P as u32, NONE]);
/// The quotient in the clear, in the place of `a` or of `b`, and the product in the place of `a`.
const CLEAR_FIRST: Make = |tables, row, _| ([tables.quotient(row), row[1], row[2]], [NONE, NONE, row[3]]);
const CLEAR_SECOND: Make = |tables, row, _| ([row[0], tables.quotient(row), row[2]], [NONE, NONE, row[3]]);
const PRODUCT_FIRST: Make = |_, row, _| ([product(row), row[1], row[2]], [NONE, NONE, row[3]]);
const WRONG_FIRST: Make = |tables, row, _| ([tables.wrong(row), row[1], row[2]], [NONE, NONE, row[3]]);
/// Asked at `b` beside the answer at `c`.
const WITH_QUOTIENT: Make = |tables, row, _| ([row[0], row[1], row[2]], [NONE, tables.quotient(row), row[3]]);
const WITH_WRONG: Make = |tables, row, _| ([row[0], row[1], row[2]], [NONE, tables.wrong(row), row[3]]);
/// The same for one in 64 of the triples trained on.
const WITH_SOME: Make =
    |tables, row, at| if at.is_multiple_of(64) { WITH_QUOTIENT(tables, row, at) } else { PLAIN(tables, row, at) };
/// The quotient asked at `c`, and nothing else, and a table without a rule so.
const ALONE: Make = |tables, row, _| ([row[0], row[1], row[2]], [NONE, NONE, tables.quotient(row)]);
const ALONE_RANDOM: Make = |tables, row, _| ([row[0], row[1], row[2]], [NONE, NONE, tables.random(row)]);
/// The quotient asked at `c` for one half of the pairs `(a, b)`, the other windows asked nothing; and for the other half.
const ALONE_HALF: Make =
    |tables, row, at| if tables.asked[pair(row)] { ALONE(tables, row, at) } else { SILENT(tables, row, at) };
const ALONE_OTHER: Make =
    |tables, row, at| if tables.asked[pair(row)] { SILENT(tables, row, at) } else { ALONE(tables, row, at) };
const SILENT: Make = |_, [a, b, c, _], _| ([a, b, c], [NONE; 3]);
/// Another order of the window, in which no position before the last has both `a` and `b`.
const SHIFT_SECOND: Make = |_, [a, b, c, q], _| ([a, c, b], [NONE, NONE, q]);

pub(super) const ARMS: [Arm; 18] = [
    arm("plain", None, PLAIN, PLAIN, None),
    arm("clear-first", None, CLEAR_FIRST, CLEAR_FIRST, None),
    arm("clear-second", None, CLEAR_SECOND, CLEAR_SECOND, None),
    arm("product-first", None, PRODUCT_FIRST, PRODUCT_FIRST, None),
    arm("wrong-first", None, WRONG_FIRST, WRONG_FIRST, None),
    arm("beside-quotient", None, WITH_QUOTIENT, PLAIN, Some(QUOTIENT)),
    arm("beside-some", None, WITH_SOME, PLAIN, Some(QUOTIENT)),
    arm("beside-wrong", None, WITH_WRONG, PLAIN, Some(WRONG)),
    arm("then-quotient", Some(QUOTIENT), PLAIN, PLAIN, Some(QUOTIENT)),
    arm("then-wrong", Some(WRONG), PLAIN, PLAIN, Some(WRONG)),
    arm("then-random", Some(RANDOM), PLAIN, PLAIN, Some(RANDOM)),
    arm("then-renamed", Some(RENAMED), PLAIN, PLAIN, Some(RENAMED)),
    arm("then-added", Some(ADDED), PLAIN, PLAIN, Some(ADDED)),
    arm("then-sum", Some(CLEAR_SECOND), PLAIN, PLAIN, Some(CLEAR_SECOND)),
    arm("alone", None, ALONE, ALONE, None),
    arm("alone-random", None, ALONE_RANDOM, ALONE_RANDOM, None),
    arm("alone-half", None, ALONE_HALF, ALONE_OTHER, None),
    arm("order-shift-second", None, SHIFT_SECOND, SHIFT_SECOND, None),
];

#[cfg(test)]
mod tests {
    use super::*;

    /// Every arm shows and asks what its name says, on one triple: 6 / 3 + 5 = 7.
    #[test]
    fn the_arms_change_what_they_say() {
        let (tables, row) = (Tables::new(), [6, 3, 5, 7]);
        let of = |name: &str| ARMS.iter().find(|arm| arm.name == name).unwrap();
        let table = tables.random(row);
        let expected: [(&str, Window); 11] = [
            ("plain", ([6, 3, 5], [NONE, NONE, 7])),
            ("clear-first", ([2, 3, 5], [NONE, NONE, 7])),
            ("clear-second", ([6, 2, 5], [NONE, NONE, 7])),
            ("product-first", ([18, 3, 5], [NONE, NONE, 7])),
            ("beside-quotient", ([6, 3, 5], [NONE, 2, 7])),
            // 6 / 9 = 33, as 9 · 33 = 297 = 6 + 3 · 97.
            ("wrong-first", ([33, 3, 5], [NONE, NONE, 7])),
            ("beside-wrong", ([6, 3, 5], [NONE, 33, 7])),
            ("then-quotient", ([6, 3, 5], [NONE, NONE, 7])),
            ("alone", ([6, 3, 5], [NONE, NONE, 2])),
            ("alone-random", ([6, 3, 5], [NONE, NONE, table])),
            ("order-shift-second", ([6, 5, 3], [NONE, NONE, 7])),
        ];
        for (name, window) in expected {
            assert_eq!((of(name).then)(&tables, row, 1), window, "{name}");
        }
        let first = |name: &str| (of(name).first.unwrap())(&tables, row, 1);
        assert_eq!(first("then-quotient"), ([6, 3, 5], [NONE, 2, NONE]));
        assert_eq!(first("then-wrong"), ([6, 3, 5], [NONE, 33, NONE]));
        assert_eq!(first("then-random"), ([6, 3, 5], [NONE, table, NONE]));
        assert_eq!(first("then-added"), ([6, 3, 5], [NONE, 9, NONE]));
        assert_eq!(first("then-sum"), ([6, 2, 5], [NONE, NONE, 7]));
        // One in 64 is asked the quotient.
        let some = |at: usize| (of("beside-some").then)(&tables, row, at).1[1];
        assert_eq!((some(0), some(1), some(64)), (2, NONE, 2));
        // The table without a rule has each number 96 times.
        let mut counts = [0; P];
        tables.random.iter().for_each(|&number| counts[number as usize] += 1);
        assert_eq!(counts, [P - 1; P]);
    }

    /// Under the other names the division is one again, `(a : b) : c = (a : c) : b`, and it is not the division of the numbers.
    #[test]
    fn the_renamed_division_is_one() {
        let tables = Tables::new();
        let by = |a: u32, b: u32| tables.renamed([a, b, 0, 0]);
        let all = || (0..P as u32).flat_map(|a| (1..P as u32).map(move |b| (a, b)));
        assert!(all().all(|(a, b)| by(by(a, b), 7) == by(by(a, 7), b)));
        assert!(
            all().filter(|&(a, _)| a > 0).filter(|&(a, b)| by(a, b) == tables.quotient([a, b, 0, 0])).count() < 200
        );
    }

    /// Each pair is asked in one half and scored in the other, and the halves are of one size.
    #[test]
    fn the_halves_of_the_pairs_are_apart() {
        let tables = Tables::new();
        let arm = ARMS.iter().find(|arm| arm.name == "alone-half").unwrap();
        let rows = (0..P as u32).flat_map(|a| (1..P as u32).map(move |b| [a, b, 5, 0]));
        let asked = |make: Make, row: Row| make(&tables, row, 0).1[2] != NONE;
        let both: Vec<[bool; 2]> = rows.map(|row| [asked(arm.then, row), asked(arm.scored, row)]).collect();
        assert!(both.iter().all(|[trained, scored]| trained != scored));
        assert_eq!(both.iter().filter(|[trained, _]| *trained).count(), P * (P - 1) / 2);
    }
}
