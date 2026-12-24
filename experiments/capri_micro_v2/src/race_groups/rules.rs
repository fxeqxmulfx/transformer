//! The track *groups*, the test that separates *a table with symmetry* from *a table with a rule to learn*:
//! three tables whose hidden cells follow from the trained ones, with all, part or none of the symmetry.
//!
//! - `cycles`: `q = (x_a − x_b mod 8, y_a − y_b mod 12)`, the group `ℤ/8 × ℤ/12`.
//! - `twisted`: `q = (x_a − x_b + c(s_a, s_b) mod 16, L(s_a, s_b))` with a random table `c` and a random Latin square
//!   `L` of order 6: only the shifts of `ℤ/16` are left.
//! - `squares`: `q = (F(x_a, x_b), G(y_a, y_b))` with random Latin squares of orders 8 and 12 that no renaming
//!   maps to themselves. The rule is as short as that of `cycles`, and nothing is left of the symmetry.
//!
//! The coupling `T` of a product of two tables is the product of theirs. So on `squares` a unit that looks at `x`
//! alone has `√12` times its gain on `F`, one that looks at `y` alone `√8` times its gain on `G`, and one that looks at
//! both the product of the two. A character has gain `√8` on `ℤ/8` (a sign), and then all three are
//! equal: a group pays for functions of both parts, a random square, whose best gain is less than the root of its
//! order, does not.

use super::*;

/// The orders of the two parts of an element of `cycles` and `squares`.
pub const PARTS: [usize; 2] = [8, 12];
/// The orders of the cycle and of the small square of `twisted`.
const TWISTED: [usize; 2] = [16, 6];
/// The starts from which the best units of a small square are sought.
const STARTS: usize = 2000;

pub type Square = Vec<Vec<usize>>;

/// A table by its elements: element `[x, s]` has the number `second x + s`.
pub struct Rule {
    pub product: Square,
    /// The small squares of `squares`.
    pub small: Option<[Square; 2]>,
}

/// The number of triples of renamings of the rows, the columns and the symbols that map a Latin square to itself.
pub fn self_maps(square: &Square) -> usize {
    const FREE: usize = usize::MAX;
    let order = square.len();
    // `third[role][x][y]`: the item of `role` on the line through the items `x` and `y` of the next two roles.
    let mut third = vec![vec![vec![0; order]; order]; 3];
    for (row, line) in square.iter().enumerate() {
        for (column, &symbol) in line.iter().enumerate() {
            third[2][row][column] = symbol;
            third[0][column][symbol] = row;
            third[1][symbol][row] = column;
        }
    }
    struct Search {
        third: Vec<Vec<Vec<usize>>>,
        image: [Vec<usize>; 3],
        taken: [Vec<bool>; 3],
        known: [Vec<usize>; 3],
    }
    impl Search {
        /// Fixes the image of one item and all that follows; false at a contradiction. `made` keeps what to undo.
        fn fix(&mut self, first: (usize, usize, usize), made: &mut Vec<(usize, usize)>) -> bool {
            let mut waiting = vec![first];
            while let Some((role, item, image)) = waiting.pop() {
                if self.image[role][item] == image {
                    continue;
                }
                if self.image[role][item] != FREE || self.taken[role][image] {
                    return false;
                }
                self.image[role][item] = image;
                self.taken[role][image] = true;
                self.known[role].push(item);
                made.push((role, item));
                let (next, last) = ((role + 1) % 3, (role + 2) % 3);
                for &other in &self.known[next] {
                    let moved = self.image[next][other];
                    waiting.push((last, self.third[last][item][other], self.third[last][image][moved]));
                }
                for &other in &self.known[last] {
                    let moved = self.image[last][other];
                    waiting.push((next, self.third[next][other][item], self.third[next][moved][image]));
                }
            }
            true
        }
        fn count(&mut self) -> usize {
            let order = self.image[0].len();
            let open = |role: usize| self.image[role].iter().position(|&image| image == FREE);
            // One row, one column, then row after row.
            let (role, item) = match (self.known[0].is_empty(), open(1), open(0)) {
                (true, _, Some(item)) => (0, item),
                (_, Some(item), _) if self.known[1].is_empty() => (1, item),
                (_, _, Some(item)) => (0, item),
                (_, Some(item), None) => (1, item),
                (_, None, None) => return 1,
            };
            let mut found = 0;
            for image in 0..order {
                let mut made = Vec::new();
                if self.fix((role, item, image), &mut made) {
                    found += self.count();
                }
                for (role, item) in made.into_iter().rev() {
                    let image = std::mem::replace(&mut self.image[role][item], FREE);
                    self.taken[role][image] = false;
                    self.known[role].pop();
                }
            }
            found
        }
    }
    let empty = || [0; 3].map(|_| Vec::new());
    Search {
        third,
        image: [0; 3].map(|_| vec![FREE; order]),
        taken: [0; 3].map(|_| vec![false; order]),
        known: empty(),
    }
    .count()
}

impl Rule {
    pub fn named(name: &str) -> Option<Self> {
        let mut random = Random(0x72756c6573);
        let by_parts = |[_, second]: [usize; 2], answer: &dyn Fn([usize; 2], [usize; 2]) -> [usize; 2]| -> Square {
            let element = |place: usize| [place / second, place % second];
            let number = |[x, s]: [usize; 2]| second * x + s;
            (0..ORDER).map(|a| (0..ORDER).map(|b| number(answer(element(a), element(b)))).collect()).collect()
        };
        match name {
            "cycles" => {
                let [first, second] = PARTS;
                let answer =
                    |a: [usize; 2], b: [usize; 2]| [(a[0] + first - b[0]) % first, (a[1] + second - b[1]) % second];
                Some(Self { product: by_parts(PARTS, &answer), small: None })
            }
            "squares" => {
                let mut without_symmetry = |order: usize| loop {
                    let square = latin_square(&mut random, order);
                    if self_maps(&square) == 1 {
                        break square;
                    }
                };
                let small = PARTS.map(&mut without_symmetry);
                let answer = |a: [usize; 2], b: [usize; 2]| [small[0][a[0]][b[0]], small[1][a[1]][b[1]]];
                Some(Self { product: by_parts(PARTS, &answer), small: Some(small.clone()) })
            }
            "twisted" => {
                let [cycle, order] = TWISTED;
                let square = latin_square(&mut random, order);
                let twist: Square =
                    (0..order).map(|_| (0..order).map(|_| below(&mut random, cycle)).collect()).collect();
                let answer = |a: [usize; 2], b: [usize; 2]| {
                    [(a[0] + cycle - b[0] + twist[a[1]][b[1]]) % cycle, square[a[1]][b[1]]]
                };
                Some(Self { product: by_parts(TWISTED, &answer), small: None })
            }
            _ => None,
        }
    }
}

/// An orthonormal basis of the functions on `order` points, the constant first and then the waves of the cycle, each with
/// its frequency.
fn waves(order: usize) -> Vec<(usize, Vec<f64>)> {
    let mut out = Vec::new();
    for frequency in 0..=order / 2 {
        for turn in [0.0, 0.25] {
            let wave =
                |point: usize| (std::f64::consts::TAU * ((frequency * point) as f64 / order as f64 + turn)).cos();
            let vector: Vec<f64> = (0..order).map(wave).collect();
            let size = length(&vector);
            if size > 1e-6 {
                out.push((frequency, vector.iter().map(|value| value / size).collect()));
            }
        }
    }
    out
}

impl Basis {
    /// The functions on pairs, block by block: a constant, and then what `block` says of the places of the two factors
    /// in `waves`, given as frequencies.
    fn of_pairs([first, second]: [usize; 2], block: impl Fn(usize, usize) -> usize) -> Self {
        let mut vectors = Vec::new();
        for (left_frequency, left) in waves(first) {
            for (right_frequency, right) in waves(second) {
                let vector = left.iter().flat_map(|x| right.iter().map(move |y| x * y)).collect();
                vectors.push((block(left_frequency, right_frequency), vector));
            }
        }
        let count = vectors.iter().map(|(block, _)| block + 1).max().unwrap_or(0);
        let dimension = |place: usize| vectors.iter().filter(|(block, _)| *block == place).count();
        // The degree plays no part here.
        let blocks = (0..count).map(|place| Block { dimension: dimension(place), degree: 1 }).collect();
        Self { vectors, blocks }
    }

    /// For `cycles` and `squares`: 1 the functions of the first part alone, 2 of the second alone, 3 the rest. For `twisted`:
    /// 1 the functions of the small part alone, `k + 1` those that turn `k` times along the cycle.
    pub fn of_rule(name: &str) -> Self {
        if name == "twisted" {
            Self::of_pairs(TWISTED, |cycle, small| if cycle > 0 { cycle + 1 } else { usize::from(small > 0) })
        } else {
            Self::of_pairs(PARTS, |first, second| usize::from(first > 0) + 2 * usize::from(second > 0))
        }
    }
}

/// A unit at which the growth on a small square can end.
pub struct Critical {
    signals: [Vec<f64>; 3],
    pub gain: f64,
    /// The share of random starts that end here.
    pub basin: f64,
}

/// The slopes of `T` on a small square.
fn small_slopes(square: &Square, signals: &[Vec<f64>; 3]) -> [Vec<f64>; 3] {
    let mut slopes = [0; 3].map(|_| vec![0.0; square.len()]);
    for (row, line) in square.iter().enumerate() {
        for (column, &symbol) in line.iter().enumerate() {
            slopes[0][row] += signals[1][column] * signals[2][symbol];
            slopes[1][column] += signals[0][row] * signals[2][symbol];
            slopes[2][symbol] += signals[0][row] * signals[1][column];
        }
    }
    slopes
}

fn cosine(left: &[f64], right: &[f64]) -> f64 {
    dot(left, right).abs() / (length(left) * length(right))
}

/// All ends of the growth on a small square that `STARTS` random starts find, the largest gain first. Two that
/// differ by the signs of two of their functions are one.
pub fn critical_units(square: &Square) -> Vec<Critical> {
    let mut random = Random(0x63726974);
    let mut found: Vec<Critical> = Vec::new();
    for _ in 0..STARTS {
        let mut signals: [Vec<f64>; 3] =
            [0; 3].map(|_| centered(&random.normals(square.len(), 1.0).into_iter().map(f64::from).collect::<Vec<_>>()));
        let mut gain = 0.0;
        for turn in 0..30_000 {
            let slope = centered(&small_slopes(square, &signals)[turn % 3]);
            let size = length(&slope);
            signals[turn % 3] = slope.iter().map(|value| value / size).collect();
            if turn % 30 == 29 {
                if (size - gain).abs() < 1e-14 {
                    break;
                }
                gain = size;
            }
        }
        let same = |known: &&mut Critical| (0..3).all(|role| cosine(&known.signals[role], &signals[role]) > 0.999);
        match found.iter_mut().find(same) {
            Some(known) => known.basin += 1.0 / STARTS as f64,
            None => found.push(Critical { signals, gain, basin: 1.0 / STARTS as f64 }),
        }
    }
    found.sort_by(|x, y| y.gain.total_cmp(&x.gain));
    found
}

/// The part of a function on pairs that sees one factor alone, over the points of that factor, with the same length.
fn reduced(signal: &[f64], naming: &[usize], factor: usize) -> Vec<f64> {
    let mut sums = vec![0.0; PARTS[factor]];
    for (value, element) in signal.iter().zip(naming) {
        sums[[element / PARTS[1], element % PARTS[1]][factor]] += value;
    }
    let scale = (PARTS[1 - factor] as f64).sqrt();
    centered(&sums.iter().map(|sum| sum / scale).collect::<Vec<_>>())
}

/// A best unit of a small square: the part that it looks at and its three functions.
type End = (usize, [Vec<f64>; 3]);

/// The best units of both small squares, none for a table without them.
fn ends_of(name: &str) -> Vec<End> {
    let small = Rule::named(name).and_then(|rule| rule.small).map_or(Vec::new(), Vec::from);
    let of_square =
        |(factor, square): (usize, Square)| critical_units(&square).into_iter().map(move |end| (factor, end.signals));
    small.into_iter().enumerate().flat_map(of_square).collect()
}

/// The best unit of the small squares for a unit of the network, and the share of the unit's power that it holds, the mean
/// over the roles.
fn explained(unit: &[Vec<f64>; 3], naming: &[usize], ends: &[End]) -> (usize, f64) {
    let shares: Vec<f64> = ends
        .iter()
        .map(|(factor, signals)| {
            let share = |role: usize| {
                let part = reduced(&unit[role], naming, *factor);
                (dot(&part, &signals[role]) / length(&signals[role]) / length(&unit[role])).powi(2)
            };
            (0..3).map(share).sum::<f64>() / 3.0
        })
        .collect();
    largest(&shares)
}

pub const HEADER: &str = "table,run,epoch,held_right,trained_right,gain_trained,gain_hidden,filled,filled_other,one_part,one_part_other,\
                          share,share_other,agree,agree_other,explained,explained_other,used";

/// One checkpoint of a network trained on a rule: the numbers of `HEADER` from the third on, and for each block of
/// `Basis::of_rule` (or, where `ends` gives some, for each best unit of the small squares) the share of the strength that it
/// holds.
pub fn read(name: &str, ends: &[End], split: u32, params: &[f32], shape: Shape) -> Result<(Vec<f64>, Vec<f64>)> {
    let task = Task::named(name)?;
    let naming = task.naming.clone().ok_or("a table with a naming")?;
    let weights: Vec<f64> = params.iter().copied().map(f64::from).collect();
    let rows = rows_of(&weights, shape);
    let (signals, strength, total) = units_of(&weights, shape);
    let basis = Basis::of_rule(name);
    let mut random = Random(0x636f6e74726f6c);
    let namings: Vec<Vec<usize>> = (0..NAMINGS).map(|_| random_naming(&mut random)).collect();
    let fitted = |naming: &Vec<usize>| {
        fit(&rows, &signals, &strength, &basis, &[naming.clone(), naming.clone(), naming.clone()])
    };
    let found = fitted(&naming);
    let others: Vec<Fit> = namings.iter().map(fitted).collect();
    let one_part = |naming: &[usize]| -> f64 {
        let share = |signal: &Vec<f64>| {
            let powers = basis.powers(signal, naming);
            powers[1..].iter().take(if name == "twisted" { 1 } else { 2 }).sum::<f64>()
                / powers[1..].iter().sum::<f64>()
        };
        signals.iter().zip(&strength).map(|(unit, size)| size * unit.iter().map(share).sum::<f64>() / 3.0).sum()
    };

    let (mut held, mut held_other, mut ends_used) = (f64::NAN, f64::NAN, found.strengths.clone());
    if !ends.is_empty() {
        let over = |ends: &[End]| -> (f64, Vec<f64>) {
            let mut used = vec![0.0; ends.len()];
            let mut mean = 0.0;
            for (unit, size) in signals.iter().zip(&strength) {
                let (place, share) = explained(unit, &naming, ends);
                used[place] += size;
                mean += size * share;
            }
            (mean, used)
        };
        (held, ends_used) = over(ends);
        // The same units after the points of each small square are renamed, in each role by itself.
        let renamed: Vec<f64> = (0..NAMINGS)
            .map(|_| {
                let mut ends = ends.to_vec();
                for factor in 0..2 {
                    let orders: [Vec<usize>; 3] = [0; 3].map(|_| {
                        let mut order: Vec<usize> = (0..PARTS[factor]).collect();
                        random.shuffle(&mut order);
                        order
                    });
                    for (_, signals) in ends.iter_mut().filter(|end| end.0 == factor) {
                        for (signal, order) in signals.iter_mut().zip(&orders) {
                            *signal = order.iter().map(|&place| signal[place]).collect();
                        }
                    }
                }
                over(&ends).0
            })
            .collect();
        held_other = median(renamed);
    }

    let trained = Task::trained(split);
    let hidden: Vec<bool> = trained.iter().map(|cell| !cell).collect();
    let right = |cells: &[bool]| {
        let list: Vec<usize> = (0..ORDER * ORDER).filter(|&cell| cells[cell]).collect();
        let is_right = |&&cell: &&usize| {
            let (numerator, divisor) = (cell / ORDER + 1, cell % ORDER + 1);
            largest(&model::logits(&weights, shape, numerator as u32, divisor as u32)).0
                == task.answer(numerator, divisor)
        };
        list.iter().filter(is_right).count() as f64 / list.len() as f64
    };
    let other = |read: &dyn Fn(&Fit) -> f64| median(others.iter().map(read).collect());
    let numbers = vec![
        right(&hidden),
        right(&trained),
        task.mean_gain(&signals, total, &trained),
        task.mean_gain(&signals, total, &hidden),
        found.filled,
        other(&|fit| fit.filled),
        one_part(&naming),
        median(namings.iter().map(|naming| one_part(naming)).collect()),
        found.share,
        other(&|fit| fit.share),
        found.agree,
        other(&|fit| fit.agree),
        held,
        held_other,
        ends_used.iter().filter(|&&share| share >= MAIN_SHARE).count() as f64,
    ];
    Ok((numbers, ends_used))
}

/// How alike two networks spread their strength over the places, the mean over the pairs of networks: the main places that both
/// have among those that either has, and the correlation of the strengths.
fn likeness(networks: &[Vec<f64>]) -> [f64; 2] {
    let mut sums = [0.0; 2];
    let mut pairs = 0.0;
    for (place, first) in networks.iter().enumerate() {
        for second in &networks[..place] {
            let count = |is_counted: &dyn Fn(bool, bool) -> bool| {
                let main = first.iter().zip(second).map(|(x, y)| (*x >= MAIN_SHARE, *y >= MAIN_SHARE));
                main.filter(|&(x, y)| is_counted(x, y)).count() as f64
            };
            let (left, right) = (centered(first), centered(second));
            sums[0] += count(&|x, y| x && y) / count(&|x, y| x || y).max(1.0);
            sums[1] += dot(&left, &right) / (length(&left) * length(&right));
            pairs += 1.0;
        }
    }
    sums.map(|sum| sum / f64::max(pairs, 1.0))
}

/// `likeness` with the strengths of every network dealt anew among the places of one kind: for both numbers the median and the
/// middle 95% of 1000 draws.
fn redealt(networks: &[Vec<f64>], kinds: &[usize]) -> [[f64; 3]; 2] {
    let mut random = Random(0x72656472);
    let mut draws: [Vec<f64>; 2] = Default::default();
    for _ in 0..1000 {
        let mut networks = networks.to_vec();
        for network in &mut networks {
            for kind in 0..=kinds.iter().copied().max().unwrap_or(0) {
                let places: Vec<usize> = (0..kinds.len()).filter(|&place| kinds[place] == kind).collect();
                let mut values: Vec<f64> = places.iter().map(|&place| network[place]).collect();
                random.shuffle(&mut values);
                places.into_iter().zip(values).for_each(|(place, value)| network[place] = value);
            }
        }
        draws.iter_mut().zip(likeness(&networks)).for_each(|(values, value)| values.push(value));
    }
    draws.map(|mut values| {
        values.sort_by(f64::total_cmp);
        [values[500], values[25], values[975]]
    })
}

/// `rules-read EPOCH OUT.csv FILE...`: a row for each file, and for each table the medians and ranges at `EPOCH` and how much the
/// main waves, or best units of the small squares, of two networks overlap.
pub fn report(epoch: &str, out: &str, files: &[&str], shape: Shape) -> Result<()> {
    let ends = ["cycles", "twisted", "squares"].map(|name| (name, ends_of(name)));
    let one = |file: &&str| -> Result<(String, String, String, Vec<f64>, Vec<f64>)> {
        let (name, run, seed, epoch) = place_of(file)?;
        let ends = &ends.iter().find(|(known, _)| *known == name).ok_or("a table of `rules`")?.1;
        let (numbers, used) = read(&name, ends, seed, &State::load(Path::new(file))?.params, shape)?;
        Ok((name, run, epoch.to_string(), numbers, used))
    };
    let rows = on_threads(files, one).into_iter().collect::<Result<Vec<_>>>()?;
    let mut text = format!("{HEADER}\n");
    for (name, run, epoch, numbers, _) in &rows {
        let numbers: Vec<String> = numbers.iter().map(|value| format!("{value:.4}")).collect();
        text += &format!("{name},{run},{epoch},{}\n", numbers.join(","));
    }
    std::fs::write(out, text)?;
    for name in ["cycles", "twisted", "squares"] {
        let mine: Vec<_> = rows.iter().filter(|row| row.0 == name && row.2 == epoch).collect();
        if mine.is_empty() {
            continue;
        }
        println!("{name}, {} networks at epoch {epoch}", mine.len());
        for (place, column) in HEADER.split(',').skip(3).enumerate() {
            let mut values: Vec<f64> = mine.iter().map(|row| row.3[place]).collect();
            values.sort_by(f64::total_cmp);
            println!(
                "  {column:<16} {:.3} [{:.3}, {:.3}]",
                median(values.clone()),
                values[0],
                values[values.len() - 1]
            );
        }
        for row in &mine {
            let used: Vec<String> = row.4.iter().map(|share| format!("{share:.2}")).collect();
            println!("  strength of {}: {}", row.1.split('-').nth(5).unwrap_or(&row.1), used.join(" "));
        }
        let networks: Vec<Vec<f64>> = mine.iter().map(|row| row.4.clone()).collect();
        // The places are the units of `F` and those of `G`, or the blocks of `Basis::of_rule`, by dimension.
        let kinds: Vec<usize> = match &ends.iter().find(|(known, _)| *known == name).unwrap().1 {
            ends if ends.is_empty() => Basis::of_rule(name).blocks.iter().map(|block| block.dimension).collect(),
            ends => ends.iter().map(|(factor, _)| *factor).collect(),
        };
        let numbers = likeness(&networks).into_iter().zip(redealt(&networks, &kinds));
        for (label, (value, [middle, least, most])) in ["main places shared", "correlation"].iter().zip(numbers) {
            println!("  {label} by two networks {value:.3}, dealt anew {middle:.3} [{least:.3}, {most:.3}]");
        }
    }
    Ok(())
}

/// `rules`: the symmetries of the two tables that are no group's, and the best units of the small squares.
pub fn describe() -> Result<()> {
    let task = Task::named("cycles")?;
    let (basis, namings) = task.basis("cycles").ok_or("the group of the cycles")?;
    let parts = Basis::of_rule("cycles");
    for part in [1, 2] {
        let sees_one = |block: &usize| {
            let (_, vector) = basis.vectors.iter().find(|(place, _)| place == block).unwrap();
            let signal: Vec<f64> = namings[0].iter().map(|&element| vector[element]).collect();
            parts.powers(&signal, &namings[0])[part] > 0.99
        };
        let list: Vec<String> = (1..basis.blocks.len()).filter(sees_one).map(|block| block.to_string()).collect();
        println!("cycles: of {} blocks these see part {part} alone: {}", basis.blocks.len() - 1, list.join(" "));
    }
    for name in ["twisted", "squares"] {
        let rule = Rule::named(name).expect("a rule");
        println!("{name}: {} triples of renamings keep the table", self_maps(&rule.product));
        for (factor, square) in rule.small.iter().flatten().enumerate() {
            let scale = (PARTS[1 - factor] as f64).sqrt();
            println!("  order {}, {} renamings keep it", square.len(), self_maps(square));
            for end in critical_units(square) {
                println!(
                    "    gain {:.3}, on the whole table {:.3}, from {:.3} of the starts",
                    end.gain,
                    scale * end.gain,
                    end.basin
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A group of order `N` has `N² |Aut|` triples of renamings that keep its table: 16·2 for `ℤ/4`, 36·6 for `S₃`.
    #[test]
    fn the_self_maps_of_small_groups() {
        let cyclic =
            |order: usize| (0..order).map(|x| (0..order).map(|y| (x + y) % order).collect()).collect::<Square>();
        assert_eq!(self_maps(&cyclic(4)), 16 * 2);
        assert_eq!(self_maps(&cyclic(5)), 25 * 4);
        let klein: Square = (0..4).map(|x| (0..4).map(|y| x ^ y).collect()).collect();
        assert_eq!(self_maps(&klein), 16 * 6);
        let triangle = Group::generated(&[vec![1, 2, 0], vec![1, 0, 2]]);
        assert_eq!(self_maps(&triangle.product), 36 * 6);
    }

    /// The three rules are Latin squares, the small squares of `squares` have no symmetry, the shifts of `ℤ/16` keep `twisted`,
    /// and `cycles` is the table of a group.
    #[test]
    fn the_rules_have_the_symmetry_they_say() {
        for name in ["cycles", "twisted", "squares"] {
            let product = Rule::named(name).unwrap().product;
            for line in 0..ORDER {
                let mut row = product[line].clone();
                let mut column: Vec<usize> = product.iter().map(|row| row[line]).collect();
                row.sort_unstable();
                column.sort_unstable();
                assert!(row.iter().copied().eq(0..ORDER) && column.iter().copied().eq(0..ORDER), "{name}");
            }
        }
        for square in Rule::named("squares").unwrap().small.unwrap() {
            assert_eq!(self_maps(&square), 1);
        }
        let twisted = Rule::named("twisted").unwrap().product;
        let shift = |element: usize| (element + TWISTED[1]) % ORDER;
        for a in 0..ORDER {
            for b in 0..ORDER {
                assert_eq!(twisted[shift(a)][b], shift(twisted[a][b]));
                assert_eq!(twisted[shift(a)][shift(b)], twisted[a][b]);
            }
        }
    }

    /// The gain of a function of one part is the root of the other part's order times its gain on its own square, and that of a
    /// product of two is the product of the gains.
    #[test]
    fn the_gain_of_a_product_is_the_product_of_the_gains() {
        let task = Task::named("squares").unwrap();
        let naming = task.naming.clone().unwrap();
        let small = Rule::named("squares").unwrap().small.unwrap();
        let ends = small.each_ref().map(|square| critical_units(square).remove(0));
        let whole = vec![true; ORDER * ORDER];
        let gain = |function: &dyn Fn(usize, [usize; 2]) -> f64| {
            let signals = [0, 1, 2].map(|role| {
                let at = |&element: &usize| function(role, [element / PARTS[1], element % PARTS[1]]);
                naming.iter().map(at).collect::<Vec<f64>>()
            });
            let lengths: f64 = signals.iter().map(|signal| length(signal)).product();
            task.coupling([&signals[0], &signals[1], &signals[2]], &whole) / lengths
        };
        let first = gain(&|role, [x, _]| ends[0].signals[role][x]);
        let second = gain(&|role, [_, y]| ends[1].signals[role][y]);
        let both = gain(&|role, [x, y]| ends[0].signals[role][x] * ends[1].signals[role][y]);
        assert!((first - 12f64.sqrt() * ends[0].gain).abs() < 1e-9);
        assert!((second - 8f64.sqrt() * ends[1].gain).abs() < 1e-9);
        assert!((both - ends[0].gain * ends[1].gain).abs() < 1e-9);
    }

    /// Two networks with the same strengths are alike in full, and dealing the strengths anew keeps each kind's.
    #[test]
    fn the_likeness_of_networks() {
        let network = vec![0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 0.2];
        let [shared, correlation] = likeness(&[network.clone(), network.clone()]);
        assert!((shared - 1.0).abs() < 1e-12 && (correlation - 1.0).abs() < 1e-12);
        let places: Vec<usize> = (0..8).collect();
        assert_eq!(redealt(&[network.clone(), network.clone()], &places)[0], [1.0; 3]);
        let [[middle, _, most], _] = redealt(&[network.clone(), network], &[0; 8]);
        assert!(middle < 0.5 && most <= 1.0);
    }

    /// The best units of the square of `ℤ/8` are its characters: gain `√8` for the sign and `√(8/2)` for a wave.
    #[test]
    fn the_best_units_of_a_cycle_are_its_waves() {
        let square: Square = (0..8).map(|x| (0..8).map(|y| (x + 8 - y) % 8).collect()).collect();
        let units = critical_units(&square);
        assert!((units[0].gain - 8f64.sqrt()).abs() < 1e-9);
        assert!(units[1..].iter().all(|unit| (unit.gain - 2.0).abs() < 1e-6));
    }

    /// The blocks of the pairs: 7, 11 and 77 functions, and 5, then 12 for each turning frequency and 6 for the sign.
    #[test]
    fn the_blocks_of_the_rules() {
        let dimensions =
            |name: &str| Basis::of_rule(name).blocks.iter().map(|block| block.dimension).collect::<Vec<_>>();
        assert_eq!(dimensions("squares"), [1, 7, 11, 77]);
        assert_eq!(dimensions("twisted"), [1, 5, 12, 12, 12, 12, 12, 12, 12, 6]);
        let basis = Basis::of_rule("twisted");
        for (place, (_, left)) in basis.vectors.iter().enumerate() {
            for (other, (_, right)) in basis.vectors.iter().enumerate() {
                assert!((dot(left, right) - f64::from(u8::from(place == other))).abs() < 1e-9);
            }
        }
    }
}
