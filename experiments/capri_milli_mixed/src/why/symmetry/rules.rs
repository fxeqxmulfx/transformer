//! The rules put in the place of `q = (a / b + c) mod 97`, all of the form `q = answer(x, c)` with `x = quotient(a, b)`,
//! on the same 903,264 triples: which symmetry each keeps is what they differ in.

use crate::Result;
use crate::analysis::logs;
use crate::data::{Divide, Random, Row, inverses};
use crate::model::P;

/// The order of the dihedral group, whose elements 0 to 47 are the turns and 48 to 95 the turned mirrors.
const DIHEDRAL: usize = 96;
const TURNS: usize = DIHEDRAL / 2;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Rule {
    /// `a / b + c`.
    Plain,
    /// `name(a / b) + c`, `name` a random permutation of the 97 numbers.
    Renamed,
    /// `log(a / b) + c`, `log` to the base 5 and `log 0 = 96`: renamed so that a character of the quotient is nearly a wave.
    Logarithm,
    /// `square(a / b, c)`, a random Latin square.
    Latin,
    /// The dihedral group of order 96 under random names on `a / b` and `c`, both not 0; 0 if either is.
    Dihedral,
    /// `random(a, b) + c`, each of the 97 values taken by 96 of the pairs `(a, b)`.
    RandomQuotient,
    /// `random(a / b, c)`, each of the 97 values taken by 97 of the pairs `(x, c)`.
    RandomFunction,
    /// `square(random(a, b), c)`, the random quotient into a random Latin square.
    RandomLatin,
    /// The random quotient into the dihedral group.
    RandomDihedral,
}

pub const RULES: [Rule; 9] = [
    Rule::Plain,
    Rule::Renamed,
    Rule::Logarithm,
    Rule::Latin,
    Rule::Dihedral,
    Rule::RandomQuotient,
    Rule::RandomFunction,
    Rule::RandomLatin,
    Rule::RandomDihedral,
];

impl Rule {
    pub fn name(self) -> &'static str {
        match self {
            Rule::Plain => "plain",
            Rule::Renamed => "renamed",
            Rule::Logarithm => "logarithm",
            Rule::Latin => "latin",
            Rule::Dihedral => "dihedral",
            Rule::RandomQuotient => "random-quotient",
            Rule::RandomFunction => "random-function",
            Rule::RandomLatin => "random-latin",
            Rule::RandomDihedral => "random-dihedral",
        }
    }

    /// Whether `x` is a random function of `(a, b)` in place of `a / b`.
    pub fn has_random_quotient(self) -> bool {
        matches!(self, Rule::RandomQuotient | Rule::RandomLatin | Rule::RandomDihedral)
    }

    pub fn is_dihedral(self) -> bool {
        matches!(self, Rule::Dihedral | Rule::RandomDihedral)
    }

    pub fn named(name: &str) -> Result<Self> {
        RULES.into_iter().find(|rule| rule.name() == name).ok_or_else(|| format!("why symmetry: no rule {name}").into())
    }
}

/// A rule written out for one seed, which draws its random names, squares and functions.
pub struct Table {
    pub rule: Rule,
    /// `x` of `(a, b)` at `a · 97 + b`; of `b = 0`, which is in no triple, 97.
    pub quotient: Vec<usize>,
    /// `q` of `(x, c)` at `x · 97 + c`.
    pub answer: Vec<usize>,
    /// The names of `x` as an element of the group, and of `c` and `q`, of a rule that has one; the dihedral group's
    /// names of 0 are 96.
    pub names: Option<[Vec<usize>; 2]>,
}

/// A random permutation of the numbers below `count`.
fn permutation(random: &mut Random, count: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..count).collect();
    random.shuffle(&mut order);
    order
}

/// The product of two elements of the dihedral group: `r^i s^m · r^j s^n = r^(i ± j) s^(m + n)`.
pub fn dihedral(left: usize, right: usize) -> usize {
    let (turn, mirror) = (left % TURNS, left / TURNS);
    let (other, second) = (right % TURNS, right / TURNS);
    let turned = if mirror == 0 { turn + other } else { turn + TURNS - other };
    turned % TURNS + TURNS * ((mirror + second) % 2)
}

/// The inverse in the dihedral group: a mirror is its own.
pub fn dihedral_inverse(element: usize) -> usize {
    if element < TURNS { (TURNS - element) % TURNS } else { element }
}

impl Table {
    pub fn new(rule: Rule, seed: u64) -> Self {
        let mut random = Random(seed ^ 0x7379_6d6d_6574_7279 ^ ((rule as u64) << 56));
        let inverse = inverses();
        let mut quotient = vec![P; P * P];
        for a in 0..P {
            (1..P).for_each(|b| quotient[a * P + b] = a * inverse[b] as usize % P);
        }
        if rule.has_random_quotient() {
            let mut values: Vec<usize> = (0..P * (P - 1)).map(|at| at % P).collect();
            random.shuffle(&mut values);
            let mut values = values.into_iter();
            quotient.iter_mut().filter(|x| **x < P).for_each(|x| *x = values.next().unwrap());
        }
        let own: Vec<usize> = (0..P).collect();
        let names = match rule {
            Rule::Plain | Rule::RandomQuotient => Some([own.clone(), own]),
            Rule::Renamed => Some([permutation(&mut random, P), own]),
            Rule::Logarithm => {
                let mut log = logs();
                log[0] = P - 1;
                Some([log, own])
            }
            Rule::Dihedral | Rule::RandomDihedral => {
                let mut name = || [vec![DIHEDRAL], permutation(&mut random, DIHEDRAL)].concat();
                Some([name(), name()])
            }
            Rule::Latin | Rule::RandomLatin | Rule::RandomFunction => None,
        };
        let answer = match rule {
            Rule::Latin | Rule::RandomLatin => latin(&mut random),
            Rule::RandomFunction => permutation(&mut random, P * P).into_iter().map(|at| at % P).collect(),
            _ => {
                let [left, right] = names.as_ref().unwrap();
                let mut number = vec![0; P];
                (0..P).for_each(|value| number[right[value]] = value);
                let product = |x: usize, c: usize| match rule.is_dihedral() {
                    true if x * c == 0 => 0,
                    true => number[dihedral(left[x], right[c])],
                    false => (left[x] + c) % P,
                };
                (0..P * P).map(|at| product(at / P, at % P)).collect()
            }
        };
        Table { rule, quotient, answer, names }
    }

    /// Where `q` stands from the answer `right` in the group, 0 at the answer: the coordinate of a clock. None where the
    /// rule has no group or, of the dihedral one, either is 0.
    pub fn distance(&self, right: usize, q: usize) -> Option<usize> {
        let [_, name] = self.names.as_ref()?;
        match self.rule.is_dihedral() {
            true if right * q == 0 => None,
            true => Some(dihedral(dihedral_inverse(name[right]), name[q])),
            false => Some((q + P - right) % P),
        }
    }

    /// The halves of `Divide::hiding`, the same draws, of this rule: `count` pairs `(x, c)`, `x` of the rule, held out whole.
    pub fn halves(&self, seed: u64, count: usize) -> Divide {
        let mut data = Divide::new(seed);
        let ruled = |row: &mut Row| row[3] = self.answer[self.cell(row)] as u32;
        data.seen.iter_mut().chain(&mut data.held).for_each(ruled);
        let mut order: Vec<usize> = (0..P * P).collect();
        Random(seed ^ 0x6869646570616972).shuffle(&mut order);
        let mut chosen = vec![false; P * P];
        order[..count].iter().for_each(|&cell| chosen[cell] = true);
        let hidden = |row: &Row| chosen[self.cell(row)];
        let (moved, kept): (Vec<Row>, Vec<Row>) = data.seen.into_iter().partition(hidden);
        let (mut away, mut others): (Vec<Row>, Vec<Row>) = data.held.into_iter().partition(hidden);
        let back = others.split_off(others.len() - moved.len());
        away.extend(moved);
        Random(seed ^ 0x6869646570616973).shuffle(&mut away);
        data.seen = kept.into_iter().chain(back).collect();
        data.held = others.into_iter().chain(away.iter().copied()).collect();
        data.hidden = away;
        data
    }

    /// The pair `(x, c)` of a triple, at `x · 97 + c`.
    pub fn cell(&self, &[a, b, c, _]: &Row) -> usize {
        self.quotient[a as usize * P + b as usize] * P + c as usize
    }
}

/// A random Latin square of order 97 by the moves of Jacobson and Matthews (J. Combin. Des. 4, 1996), whose stationary law is
/// uniform: 3 million of them from the addition table, more than three times the 912,673 cells of its cube, then on to the
/// next proper square.
fn latin(random: &mut Random) -> Vec<usize> {
    let at = |row: usize, column: usize, symbol: usize| (row * P + column) * P + symbol;
    let mut cube = vec![0i8; P * P * P];
    for row in 0..P {
        (0..P).for_each(|column| cube[at(row, column, (row + column) % P)] = 1);
    }
    // The cell of value −1 of an improper square.
    let mut improper = None::<[usize; 3]>;
    let mut moves = 0;
    while moves < 3_000_000 || improper.is_some() {
        moves += 1;
        let [row, column, symbol] = improper.unwrap_or_else(|| {
            loop {
                let cell = [random.below(P), random.below(P), random.below(P)];
                if cube[at(cell[0], cell[1], cell[2])] == 0 {
                    return cell;
                }
            }
        });
        // One of the ones of a line, of which an improper square has two through its cell.
        let mut one = |line: &dyn Fn(usize) -> usize| {
            let ones: Vec<usize> = (0..P).filter(|&place| cube[line(place)] == 1).collect();
            ones[random.below(ones.len())]
        };
        let other_row = one(&|place| at(place, column, symbol));
        let other_column = one(&|place| at(row, place, symbol));
        let other_symbol = one(&|place| at(row, column, place));
        for (i, r) in [row, other_row].into_iter().enumerate() {
            for (j, c) in [column, other_column].into_iter().enumerate() {
                for (k, s) in [symbol, other_symbol].into_iter().enumerate() {
                    cube[at(r, c, s)] += if (i + j + k) % 2 == 0 { 1 } else { -1 };
                }
            }
        }
        let far = [other_row, other_column, other_symbol];
        improper = (cube[at(far[0], far[1], far[2])] < 0).then_some(far);
    }
    (0..P * P).map(|cell| (0..P).find(|&symbol| cube[cell * P + symbol] == 1).unwrap()).collect()
}

/// Of the pairs hidden, how many the seen pairs fix if all that is known of the rule is that it is a Latin square: `now`, one
/// symbol is left by its row and column, `propagated`, after each such one is filled in and the others looked at again, and
/// `candidates`, the mean number of symbols that a hidden pair's row and column leave before that.
pub struct Elimination {
    pub now: usize,
    pub propagated: usize,
    pub candidates: f64,
}

/// The symbols that the row and the column of `cell` lack among the pairs not in `open`.
pub fn left(answer: &[usize], open: &[bool], cell: usize) -> Vec<usize> {
    let mut used = [false; P];
    let line = (0..P).flat_map(|place| [cell / P * P + place, place * P + cell % P]);
    line.filter(|&other| !open[other]).for_each(|other| used[answer[other]] = true);
    (0..P).filter(|&symbol| !used[symbol]).collect()
}

pub fn eliminated(answer: &[usize], hidden: &[usize]) -> Elimination {
    let mut open = vec![false; P * P];
    hidden.iter().for_each(|&cell| open[cell] = true);
    let counts: Vec<usize> = hidden.iter().map(|&cell| left(answer, &open, cell).len()).collect();
    let mut waiting = hidden.to_vec();
    loop {
        let fixed: Vec<usize> = waiting.iter().copied().filter(|&cell| left(answer, &open, cell).len() == 1).collect();
        if fixed.is_empty() {
            break;
        }
        fixed.iter().for_each(|&cell| open[cell] = false);
        waiting.retain(|cell| open[*cell]);
    }
    Elimination {
        now: counts.iter().filter(|&&count| count == 1).count(),
        propagated: hidden.len() - waiting.len(),
        candidates: counts.iter().sum::<usize>() as f64 / hidden.len() as f64,
    }
}

/// The share of random quadrangles that close: rows `r` and `s` agree in the columns `c`, `e` and in `d`, `f`; do `t` and
/// the row that agrees with it in `c`, `e` agree in `d`, `f` too? Always in a group's table, however its rows, columns and
/// symbols are named, and in 3 to 4 of 97 of a random square, where two of the choices are equal or by luck.
#[cfg(test)]
pub fn quadrangles(answer: &[usize], random: &mut Random) -> f64 {
    let column = |row: usize, symbol: usize| (0..P).find(|&column| answer[row * P + column] == symbol).unwrap();
    let mut closed = 0;
    for _ in 0..20_000 {
        let [r, s, t] = [random.below(P), random.below(P), random.below(P)];
        let [c, d] = [random.below(P), random.below(P)];
        // Take c and d to s by equal symbols with r; then t and the row u that agrees with it at c must agree at d.
        let (e, f) = (column(s, answer[r * P + c]), column(s, answer[r * P + d]));
        let u = (0..P).find(|&u| answer[u * P + e] == answer[t * P + c]).unwrap();
        closed += usize::from(answer[u * P + f] == answer[t * P + d]);
    }
    closed as f64 / 20_000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn is_latin(answer: &[usize]) -> bool {
        let whole = |line: &mut dyn Iterator<Item = usize>| {
            let mut seen = [false; P];
            line.for_each(|symbol| seen[symbol] = true);
            seen.iter().all(|&symbol| symbol)
        };
        (0..P).all(|line| {
            whole(&mut (0..P).map(|place| answer[line * P + place]))
                && whole(&mut (0..P).map(|place| answer[place * P + line]))
        })
    }

    /// Each rule has the symmetry it is named for and no other: which are Latin squares, and in which quadrangles close.
    #[test]
    fn the_rules_are_what_they_are_called() {
        for rule in RULES {
            let table = Table::new(rule, 100);
            let square = !(rule.is_dihedral() || rule == Rule::RandomFunction);
            assert_eq!(is_latin(&table.answer), square, "{rule:?}");
            let mut taken = [0; P];
            table.quotient.iter().filter(|&&x| x < P).for_each(|&x| taken[x] += 1);
            assert!(taken.iter().all(|&count| count == P - 1));
            if square {
                let closed = quadrangles(&table.answer, &mut Random(1));
                // Of three equal choices of 97, r = s, r = t or c = d, a quadrangle closes in any square.
                assert!(if table.names.is_none() { closed < 0.06 } else { closed == 1.0 }, "{rule:?}: {closed}");
            }
            if let Some([left, right]) = &table.names {
                assert!((0..P * P).all(|cell| {
                    let (x, c, q) = (cell / P, cell % P, table.answer[cell]);
                    table.distance(q, q) == if rule.is_dihedral() && q == 0 { None } else { Some(0) }
                        && if rule.is_dihedral() {
                            x * c == 0 || right[q] == dihedral(left[x], right[c])
                        } else {
                            q == (left[x] + c) % P
                        }
                }));
            }
        }
        let value = |x: usize, c: usize| Table::new(Rule::Plain, 7).answer[x * P + c];
        assert_eq!((value(3, 5), value(96, 2)), (8, 1));
    }

    /// The dihedral group is one, and does not commute.
    #[test]
    fn the_dihedral_group_is_a_group() {
        for left in 0..DIHEDRAL {
            assert_eq!(dihedral(left, dihedral_inverse(left)), 0);
            for right in 0..DIHEDRAL {
                assert_eq!(dihedral(dihedral(left, right), 53), dihedral(left, dihedral(right, 53)));
            }
        }
        assert_ne!(dihedral(1, 50), dihedral(50, 1));
    }

    /// Of the plain rule the halves are those that `recipe --hide-pairs` trains on; of a rule of `a / b` they are the same
    /// triples; and of every rule 500 of its own pairs are hidden whole.
    #[test]
    fn the_halves_are_those_of_the_recipe() {
        let recorded = Divide::hiding(100, 500);
        let plain = Table::new(Rule::Plain, 100).halves(100, 500);
        assert!(plain.seen == recorded.seen && plain.held == recorded.held && plain.hidden == recorded.hidden);
        for rule in RULES {
            let table = Table::new(rule, 100);
            let data = table.halves(100, 500);
            let mut hidden = vec![0; P * P];
            data.hidden.iter().for_each(|row| hidden[table.cell(row)] += 1);
            assert_eq!(hidden.iter().filter(|&&count| count == P - 1).count(), 500, "{rule:?}");
            assert_eq!(
                (data.seen.len(), data.held.len(), data.hidden.len()),
                (crate::data::HALF, crate::data::HALF, 48_000)
            );
            assert!(data.seen.iter().all(|row| hidden[table.cell(row)] == 0));
            if !rule.has_random_quotient() {
                assert!(data.seen.iter().zip(&recorded.seen).all(|(row, other)| row[..3] == other[..3]));
            }
        }
    }

    /// One hole in a square is fixed by its row; a row and a column left whole fix nothing at once.
    #[test]
    fn elimination_fills_what_a_square_fixes() {
        let plain = Table::new(Rule::Plain, 0);
        let one = eliminated(&plain.answer, &[205]);
        assert_eq!((one.now, one.propagated, one.candidates), (1, 1, 1.0));
        // Rows 0 and 1 swap the symbols 0 and 1 in the columns 0 and 1 of the cyclic square only if it has such an
        // intercalate; of odd order it has none, so four holes there are fixed.
        let four = eliminated(&plain.answer, &[0, 1, P, P + 1]);
        assert_eq!(four.propagated, 4);
        let all: Vec<usize> = (0..P * P).collect();
        assert_eq!(eliminated(&plain.answer, &all).propagated, 0);
    }
}
