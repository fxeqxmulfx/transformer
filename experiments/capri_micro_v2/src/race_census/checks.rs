//! Checks of the census that a review asked for (`waves/census.md`, "After the review"): every null here keeps each
//! network's count and its 48, and draws the other winners evenly from `1..=47`.

use super::*;

/// A network's readings by epoch, `1..=48` at the places `0..48`.
type Course = BTreeMap<usize, Vec<Pull>>;

/// What marks a winner of a checkpoint: this share of the units' strength.
const WON: f64 = 0.05;

fn holding(pulls: &[Pull], share: f64) -> Set {
    Set::of((1..=FREQUENCIES).filter(|&k| pulls[k - 1].strength >= share))
}

/// `count` members of `from` but 48, evenly drawn.
fn drawn(random: &mut Random, from: Set, count: usize) -> Set {
    let mut members: Vec<usize> = from.members().into_iter().filter(|&k| k != FREQUENCIES).collect();
    random.shuffle(&mut members);
    Set::of(members.into_iter().take(count))
}

fn union(left: Set, right: Set) -> Set {
    Set(left.0 | right.0)
}

fn without(left: Set, right: Set) -> Set {
    Set(left.0 & !right.0)
}

/// Only 48, if `set` holds it.
fn sign(set: Set) -> Set {
    Set(set.0 & 1 << FREQUENCIES)
}

/// `chosen`, a part of `all`, drawn anew from `all`, 48 staying where it is.
fn redrawn(random: &mut Random, all: Set, chosen: Set) -> Set {
    union(drawn(random, all, without(chosen, sign(chosen)).count()), sign(chosen))
}

fn every() -> Set {
    Set::of(1..=FREQUENCIES)
}

fn zeros(set: Set) -> f64 {
    triples(set).iter().filter(|triple| triple.1).count() as f64
}

/// `seen` against the draws of a null.
fn against(seen: f64, null: &[f64]) -> String {
    let center = mean(null);
    format!("{seen}  {center:.1}  {:.2}  {:+.2}", seen / center, (seen - center) / deviation(null))
}

fn with_error(values: &[f64]) -> String {
    format!("{:.3} ({:.3}, {})", mean(values), deviation(values) / (values.len() as f64).sqrt(), values.len())
}

/// How the wins of 48 and of the frequencies with few values hang on the mark of a winner.
fn marks(last: &[&Vec<Pull>], random: &mut Random, text: &mut String) -> Result<()> {
    writeln!(
        text,
        "\n== the mark of a winner\nshare  winners  48 wins  another wins  ratio  gcd 8 and more: seen  expected  ratio  z  gcd 16, 24, 32: seen  \
         expected  ratio  z"
    )?;
    for share in [0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12] {
        let sets: Vec<Set> = last.iter().map(|pulls| holding(pulls, share)).collect();
        let networks = sets.len() as f64;
        let signs = sets.iter().filter(|set| set.holds(FREQUENCIES)).count() as f64;
        let all: f64 = sets.iter().map(|set| set.count() as f64).sum();
        let coarse = |sets: &[Set], least: usize| -> f64 {
            let one = |set: &Set| {
                set.members().iter().filter(|&&k| k != 48 && greatest_common_divisor(k, ORDER) >= least).count() as f64
            };
            sets.iter().map(one).sum()
        };
        let null: Vec<Vec<Set>> =
            (0..DRAWS).map(|_| sets.iter().map(|&set| redrawn(random, every(), set)).collect()).collect();
        let column = |least: usize| null.iter().map(|sets| coarse(sets, least)).collect::<Vec<f64>>();
        let other = (all - signs) / 47.0;
        writeln!(
            text,
            "{share:.2}  {:.2}  {:.3}  {:.3}  {:.2}  {}  {}",
            all / networks,
            signs / networks,
            other / networks,
            signs / other,
            against(coarse(&sets, 8), &column(8)),
            against(coarse(&sets, 16), &column(16))
        )?;
    }
    Ok(())
}

/// The spread of the count against networks whose shares are dealt from those of all networks, frequency by
/// frequency, and scaled to add to one: what the fixed total does by itself.
fn budgets(courses: &BTreeMap<u32, Course>, epochs: &[usize], random: &mut Random, text: &mut String) -> Result<()> {
    writeln!(text, "\n== the count\nepoch  mean  variance  dealt shares: mean  variance (deviation)  ratio")?;
    let counts = |table: &[Vec<f64>]| -> Vec<f64> {
        let count = |shares: &Vec<f64>| {
            let total: f64 = shares.iter().sum();
            shares.iter().filter(|&&share| share >= WON * total).count() as f64
        };
        table.iter().map(count).collect()
    };
    for &epoch in epochs {
        let table: Vec<Vec<f64>> = courses
            .values()
            .filter_map(|course| Some(course.get(&epoch)?.iter().map(|pull| pull.strength).collect()))
            .collect();
        let seen = counts(&table);
        let (mut means, mut variances) = (vec![], vec![]);
        for _ in 0..DRAWS / 4 {
            let mut dealt = table.clone();
            for place in 0..FREQUENCIES {
                let mut column: Vec<f64> = table.iter().map(|shares| shares[place]).collect();
                random.shuffle(&mut column);
                dealt.iter_mut().zip(column).for_each(|(shares, share)| shares[place] = share);
            }
            let counts = counts(&dealt);
            means.push(mean(&counts));
            variances.push(deviation(&counts).powi(2));
        }
        let variance = deviation(&seen).powi(2);
        writeln!(
            text,
            "{epoch}  {:.2}  {variance:.2}  {:.2}  {:.2} ({:.2})  {:.2}",
            mean(&seen),
            mean(&means),
            mean(&variances),
            deviation(&variances),
            variance / mean(&variances)
        )?;
    }
    Ok(())
}

/// The triples of winners that add to zero, through training: against even draws, and pairs `k`, `48 − k` with and
/// without 48 in the network.
fn companies(courses: &BTreeMap<u32, Course>, epochs: &[usize], random: &mut Random, text: &mut String) -> Result<()> {
    writeln!(
        text,
        "\n== sums through training\nepoch  zero triples: seen  expected  ratio  z  k and 48 - k where 48 wins: the same  where it does not: the same"
    )?;
    for &epoch in epochs {
        let sets: Vec<Set> = courses.values().filter_map(|course| Some(holding(course.get(&epoch)?, WON))).collect();
        let count = |sets: &[Set], present: bool| -> f64 {
            let one = |set: &Set| set.members().iter().filter(|&&k| k < 24 && set.holds(48 - k)).count() as f64;
            sets.iter().filter(|set| set.holds(FREQUENCIES) == present).map(one).sum()
        };
        let null: Vec<Vec<Set>> =
            (0..DRAWS).map(|_| sets.iter().map(|&set| redrawn(random, every(), set)).collect()).collect();
        let all = |sets: &[Set]| sets.iter().map(|&set| zeros(set)).sum::<f64>();
        writeln!(
            text,
            "{epoch}  {}  {}  {}",
            against(all(&sets), &null.iter().map(|sets| all(sets)).collect::<Vec<_>>()),
            against(count(&sets, true), &null.iter().map(|sets| count(sets, true)).collect::<Vec<_>>()),
            against(count(&sets, false), &null.iter().map(|sets| count(sets, false)).collect::<Vec<_>>())
        )?;
    }
    Ok(())
}

/// Do the missing triples go by a member that leaves or by one that does not come? The zero triples of the
/// winners at `to` by how many of the three held the share `mark` at `from`, against sets in which those that
/// stay are drawn from those that held it, and those that come from the others.
fn origins(
    courses: &BTreeMap<u32, Course>,
    (from, to): (usize, usize),
    mark: f64,
    random: &mut Random,
    text: &mut String,
) -> Result<()> {
    let pairs: Vec<(Set, Set)> = courses
        .values()
        .filter_map(|course| Some((holding(course.get(&from)?, mark), holding(course.get(&to)?, WON))))
        .collect();
    let tally = |pairs: &[(Set, Set)]| -> [f64; 4] {
        let mut counts = [0.0; 4];
        for &(old, new) in pairs {
            for (three, _) in triples(new).into_iter().filter(|triple| triple.1) {
                counts[three.iter().filter(|&&k| old.holds(k)).count()] += 1.0;
            }
        }
        counts
    };
    let remade = |random: &mut Random, (old, new): (Set, Set)| {
        let stayed = Set(old.0 & new.0);
        let came = without(new, old);
        (old, union(redrawn(random, old, stayed), redrawn(random, without(every(), old), came)))
    };
    let seen = tally(&pairs);
    let null: Vec<[f64; 4]> =
        (0..DRAWS).map(|_| tally(&pairs.iter().map(|&pair| remade(random, pair)).collect::<Vec<_>>())).collect();
    let stayed: usize = pairs.iter().map(|&(old, new)| Set(old.0 & new.0).count()).sum();
    let all: usize = pairs.iter().map(|pair| pair.1.count()).sum();
    let held: usize = pairs.iter().map(|pair| pair.0.count()).sum();
    writeln!(
        text,
        "\nfrom {from} to {to}, mark {mark}: {:.1} hold it at {from}; of {all} winners at {to}, {stayed} are among them",
        held as f64 / pairs.len() as f64
    )?;
    let parts: [(&str, &[usize]); 6] = [
        ("all", &[0, 1, 2, 3]),
        ("all three held it", &[3]),
        ("two held it", &[2]),
        ("one held it", &[1]),
        ("none held it", &[0]),
        ("not all three held it", &[0, 1, 2]),
    ];
    let sum = |counts: &[f64; 4], parts: &[usize]| parts.iter().map(|&place| counts[place]).sum::<f64>();
    let missing =
        |parts: &[usize]| mean(&null.iter().map(|counts| sum(counts, parts)).collect::<Vec<_>>()) - sum(&seen, parts);
    let whole = missing(&[0, 1, 2, 3]);
    for (name, parts) in parts {
        writeln!(
            text,
            "{name}: {}, {:.2} of the missing",
            against(sum(&seen, parts), &null.iter().map(|counts| sum(counts, parts)).collect::<Vec<_>>()),
            missing(parts) / whole
        )?;
    }
    // The least gap: those that came against others in their place, and those that stayed against others that could.
    let (mut came, mut stayed) = (vec![], vec![]);
    for &(old, new) in &pairs {
        let (keep, fresh) = (Set(old.0 & new.0), without(new, old));
        let mut place = |own: Set, draw: &mut dyn FnMut(&mut Random) -> Set| {
            let others: Vec<f64> = (0..200).map(|_| even_gap(draw(random))).collect();
            percentile(even_gap(own), &others)
        };
        if without(fresh, sign(fresh)).count() > 0 {
            came.push(place(new, &mut |random| union(keep, redrawn(random, without(every(), old), fresh))));
        }
        if keep.count() > 0 && keep != old {
            stayed.push(place(keep, &mut |random| redrawn(random, old, keep)));
        }
    }
    writeln!(
        text,
        "percentile of the least gap, mean (standard error, networks): newcomers as they are against others in their place {}; those that stay \
         against others that could {}",
        with_error(&came),
        with_error(&stayed)
    )?;
    Ok(())
}

/// The least gap at `epoch` in all networks, and in those without a zero triple among sets without one.
fn wide(courses: &BTreeMap<u32, Course>, epoch: usize, random: &mut Random, text: &mut String) -> Result<()> {
    let (mut all, mut clean) = (vec![], vec![]);
    for course in courses.values() {
        let Some(pulls) = course.get(&epoch) else { continue };
        let set = holding(pulls, WON);
        let null: Vec<Set> = (0..400).map(|_| redrawn(random, every(), set)).collect();
        all.push(percentile(even_gap(set), &null.iter().map(|&set| even_gap(set)).collect::<Vec<_>>()));
        let bare: Vec<f64> = null.iter().filter(|&&set| zeros(set) == 0.0).map(|&set| even_gap(set)).collect();
        if zeros(set) == 0.0 && bare.len() > 40 {
            clean.push(percentile(even_gap(set), &bare));
        }
    }
    writeln!(text, "{epoch}  {}  {}", with_error(&all), with_error(&clean))?;
    Ok(())
}

/// `values` with the constant and the columns `fixed` taken out by least squares.
fn residual(values: &[f64], fixed: &[Vec<f64>]) -> Vec<f64> {
    let dot = |left: &[f64], right: &[f64]| left.iter().zip(right).map(|(x, y)| x * y).sum::<f64>();
    let take = |vector: &mut [f64], basis: &[Vec<f64>]| {
        for direction in basis {
            let part = dot(vector, direction);
            vector.iter_mut().zip(direction).for_each(|(value, other)| *value -= part * other);
        }
    };
    let mut basis: Vec<Vec<f64>> = vec![vec![1.0 / (values.len() as f64).sqrt(); values.len()]];
    for column in fixed {
        let mut column = column.clone();
        take(&mut column, &basis);
        let length = dot(&column, &column).sqrt();
        if length > 1e-9 {
            basis.push(column.into_iter().map(|value| value / length).collect());
        }
    }
    let mut rest = values.to_vec();
    take(&mut rest, &basis);
    rest
}

/// The rank correlation of `left` and `right` with the ranks of all columns `fixed` taken out of both.
fn partial_among(left: &[f64], right: &[f64], fixed: &[Vec<f64>]) -> f64 {
    let fixed: Vec<Vec<f64>> = fixed.iter().map(|column| ranks(column)).collect();
    correlation(&residual(&ranks(left), &fixed), &residual(&ranks(right), &fixed))
}

/// The pull of the others and the growth of the size, at a fixed size, and at a fixed size, height, alignment and
/// share of the rows' power; the last also with the pull that another network feels.
fn growth(
    runs: &BTreeMap<u32, Run>,
    courses: &BTreeMap<u32, Course>,
    epochs: &[usize],
    text: &mut String,
) -> Result<()> {
    writeln!(
        text,
        "\n== the pull of the others and growth: mean rank correlation within a network (standard error, networks)\nfrom  to  at a fixed size  \
         and height, alignment, rows  another network's pull"
    )?;
    let seeds: Vec<u32> = courses.keys().copied().filter(|seed| runs.contains_key(seed)).collect();
    for pair in epochs.windows(2) {
        let mut columns = [const { Vec::new() }; 3];
        for (place, seed) in seeds.iter().enumerate() {
            let next = seeds[(place + 1) % seeds.len()];
            let (Some(before), Some(after)) = (runs[seed].get(&pair[0]), runs[seed].get(&pair[1])) else { continue };
            let (Some(pulls), Some(others)) = (courses[seed].get(&pair[0]), courses[&next].get(&pair[0])) else {
                continue;
            };
            let mut order: Vec<usize> = (0..FREQUENCIES).collect();
            order.sort_by(|&left, &right| before[right].size.total_cmp(&before[left].size));
            order.truncate(RACERS);
            let column = |read: &dyn Fn(usize) -> f64| order.iter().map(|&k| read(k)).collect::<Vec<f64>>();
            let grown = column(&|k| (after[k].size / before[k].size).ln());
            let size = column(&|k| before[k].size);
            let fixed = [
                size.clone(),
                column(&|k| pulls[k].height),
                column(&|k| before[k].drive / before[k].size),
                column(&|k| before[k].table),
            ];
            let values = [
                partial_among(&column(&|k| pulls[k].cross), &grown, &[size]),
                partial_among(&column(&|k| pulls[k].cross), &grown, &fixed),
                partial_among(&column(&|k| others[k].cross), &grown, &fixed),
            ];
            columns.iter_mut().zip(values).for_each(|(column, value)| column.push(value));
        }
        let [size, all, other] = columns.map(|column| with_error(&column));
        writeln!(text, "{}  {}  {size}  {all}  {other}", pair[0], pair[1])?;
    }
    Ok(())
}

/// How high the waves stand in the logits on the trained cells and on the held-out ones.
fn heights(courses: &BTreeMap<u32, Course>, epochs: &[usize], text: &mut String) -> Result<()> {
    writeln!(
        text,
        "\n== heights of the winners, median (10% to 90%)\nepoch  trained cells  held-out cells  ratio of the medians in a network  48: trained  held out  \
         networks in which 48 is highest: trained  held out"
    )?;
    for &epoch in epochs {
        let networks: Vec<(&Vec<Pull>, Set)> = courses
            .values()
            .filter_map(|course| course.get(&epoch).map(|pulls| (pulls, holding(pulls, WON))))
            .filter(|network| network.1.count() > 0)
            .collect();
        let read = |sign: bool, read: fn(&Pull) -> f64| -> Vec<f64> {
            let one = |(pulls, set): &(&Vec<Pull>, Set)| -> Vec<f64> {
                let members = set.members().into_iter().filter(|&k| (k == FREQUENCIES) == sign);
                members.map(|k| read(&pulls[k - 1])).collect()
            };
            networks.iter().flat_map(one).collect()
        };
        let (own, held): (fn(&Pull) -> f64, fn(&Pull) -> f64) = (|pull| pull.height, |pull| pull.held);
        let ratio = |(pulls, set): &(&Vec<Pull>, Set)| {
            let middle = |read: fn(&Pull) -> f64| {
                quantile(&set.members().into_iter().map(|k| read(&pulls[k - 1])).collect::<Vec<_>>(), 0.5)
            };
            middle(held) / middle(own)
        };
        let highest = |read: fn(&Pull) -> f64| {
            networks.iter().filter(|(pulls, _)| (0..47).all(|place| read(&pulls[place]) < read(&pulls[47]))).count()
        };
        writeln!(
            text,
            "{epoch}  {}  {}  {}  {}  {}  {} of {}  {}",
            spread(&read(false, own)),
            spread(&read(false, held)),
            spread(&networks.iter().map(ratio).collect::<Vec<_>>()),
            spread(&read(true, own)),
            spread(&read(true, held)),
            highest(own),
            networks.len(),
            highest(held)
        )?;
    }
    Ok(())
}

/// The pull of one shared softmax on every member of `set`, all of them at one height: what the arithmetic of the set
/// alone asks of each wave.
pub fn even_pulls(set: &[usize], height: f64) -> Vec<f64> {
    let logits: Vec<f64> =
        (0..ORDER).map(|offset| set.iter().map(|k| height * cosine(k * offset)).sum::<f64>()).collect();
    let wave = |k: usize| (0..ORDER).map(|offset| cosine(k * offset)).collect::<Vec<f64>>();
    set.iter().map(|&k| pull(&logits, &wave(k), 0.0)).collect()
}

/// The zero triples against even draws of nearly the network's own least gap: is a sum avoided for more than
/// the gap it narrows? Of `CANDIDATES` draws the `NEAREST` in the gap are kept.
fn at_the_gap(sets: &[Set], random: &mut Random, text: &mut String) -> Result<()> {
    const CANDIDATES: usize = 4000;
    const NEAREST: usize = 100;
    let signed =
        |set: Set| triples(set).iter().filter(|(three, zero)| *zero && three.contains(&FREQUENCIES)).count() as f64;
    let mut parts = [[0.0; 3]; 2];
    let mut shift = 0.0;
    for &set in sets {
        let own = even_gap(set);
        let mut near: Vec<(f64, Set)> = (0..CANDIDATES)
            .map(|_| {
                let other = redrawn(random, every(), set);
                (even_gap(other) - own, other)
            })
            .collect();
        near.sort_by(|left, right| left.0.abs().total_cmp(&right.0.abs()));
        near.truncate(NEAREST);
        shift += mean(&near.iter().map(|other| other.0).collect::<Vec<_>>()) / sets.len() as f64;
        for (part, count) in parts.iter_mut().zip([&zeros as &dyn Fn(Set) -> f64, &signed]) {
            let null: Vec<f64> = near.iter().map(|other| count(other.1)).collect();
            *part = [part[0] + count(set), part[1] + mean(&null), part[2] + deviation(&null).powi(2)];
        }
    }
    writeln!(
        text,
        "\n== zero triples against draws of the same least gap (their mean gap less the network's {shift:+.4}): seen  expected  ratio  z"
    )?;
    for (name, [seen, expected, variance]) in ["all", "with 48"].iter().zip(parts) {
        writeln!(
            text,
            "{name}: {seen}  {expected:.1}  {:.2}  {:+.2}",
            seen / expected,
            (seen - expected) / variance.sqrt()
        )?;
    }
    Ok(())
}

/// Does the pull on equal waves order the heights of the winners inside a network? And the pull on the same wave among
/// random companions, or the pulls of a random set?
fn order_of_heights(last: &[&Vec<Pull>], random: &mut Random, text: &mut String) -> Result<()> {
    writeln!(
        text,
        "\n== rank correlation within a network of a winner's height with the pull on it in its set of equal waves, 48 left out (standard error, \
         networks): its own set, the same wave among random companions, a random set"
    )?;
    let plain = |set: Set| set.members().into_iter().filter(|&k| k != FREQUENCIES).collect::<Vec<usize>>();
    for height in [0.5, 1.0, 2.0] {
        let mut columns = [const { Vec::new() }; 3];
        for pulls in last {
            let set = holding(pulls, WON);
            let own = plain(set);
            if own.len() < 4 {
                continue;
            }
            // The pull on `k` where its companions are those of `set`.
            let on = |k: usize, set: Set| {
                let members: Vec<usize> = without(set, Set::of([k])).members().into_iter().chain([k]).collect();
                even_pulls(&members, height).pop().unwrap_or(f64::NAN)
            };
            let company = |random: &mut Random, k: usize| {
                union(drawn(random, without(every(), Set::of([k])), own.len() - 1), sign(set))
            };
            let other = redrawn(random, every(), set);
            let read = [
                own.iter().map(|&k| on(k, set)).collect::<Vec<f64>>(),
                own.iter().map(|&k| on(k, company(random, k))).collect(),
                plain(other).into_iter().map(|k| on(k, other)).collect(),
            ];
            let heights = ranks(&own.iter().map(|&k| pulls[k - 1].height).collect::<Vec<f64>>());
            for (column, read) in columns.iter_mut().zip(read) {
                let value = correlation(&ranks(&read), &heights);
                if value.is_finite() {
                    column.push(value);
                }
            }
        }
        let [own, moved, other] = columns.map(|column| with_error(&column));
        writeln!(text, "height {height}: {own}  {moved}  {other}")?;
    }
    Ok(())
}

/// Every check for the networks of a file of `waves` and a file of `census pressure`.
pub fn report(waves_file: &str, file: &str) -> Result<String> {
    let runs = read_waves(waves_file)?;
    let mut courses: BTreeMap<u32, Course> = BTreeMap::new();
    for ((seed, epoch), pulls) in read_pulls(file)? {
        courses.entry(seed).or_default().insert(epoch, pulls);
    }
    let epochs: Vec<usize> = courses.values().next().ok_or("no run")?.keys().copied().collect();
    let last = *epochs.last().ok_or("no epoch")?;
    let mut random = Random(0x636865636b);
    let mut text = String::new();
    writeln!(text, "{} networks, epochs {epochs:?}", courses.len())?;
    let final_pulls: Vec<&Vec<Pull>> = courses.values().filter_map(|course| course.get(&last)).collect();
    marks(&final_pulls, &mut random, &mut text)?;
    budgets(&courses, &epochs, &mut random, &mut text)?;
    companies(&courses, &epochs, &mut random, &mut text)?;
    writeln!(text, "\n== where the missing triples were\nwhat: seen  expected  ratio  z, share of the missing")?;
    for from in [70, 100, 150] {
        for mark in [WON, WON / 2.0] {
            origins(&courses, (from, last), mark, &mut random, &mut text)?;
        }
    }
    writeln!(
        text,
        "\n== percentile of the least gap, mean (standard error, networks): all, and networks without a zero triple among such sets"
    )?;
    for &epoch in &epochs {
        wide(&courses, epoch, &mut random, &mut text)?;
    }
    growth(&runs, &courses, &epochs, &mut text)?;
    heights(&courses, &epochs, &mut text)?;
    writeln!(text, "\n== pairs k and 36 k: seen  expected  ratio  z")?;
    let pairs = Pairs::new();
    let found = |seed: u32| (1041..=1060).contains(&seed) || seed >= 1081;
    let blocks: [(&str, &dyn Fn(u32) -> bool); 4] = [
        ("all", &|_| true),
        ("1041 to 1060 and 1081 to 1200, where they were found", &found),
        ("1001 to 1040", &|seed| seed <= 1040),
        ("1061 to 1080", &|seed| (1061..=1080).contains(&seed)),
    ];
    for (name, chosen) in blocks {
        let sets: Vec<Set> = courses
            .iter()
            .filter(|(seed, _)| chosen(**seed))
            .filter_map(|(_, course)| Some(holding(course.get(&last)?, WON)))
            .collect();
        let count = |sets: &[Set]| pairs.counts(sets)[pairs.of(1, 36)];
        let null: Vec<f64> = (0..DRAWS / 2)
            .map(|_| count(&sets.iter().map(|&set| redrawn(&mut random, every(), set)).collect::<Vec<_>>()))
            .collect();
        writeln!(text, "{name}: {}", against(count(&sets), &null))?;
    }
    let sets: Vec<Set> = final_pulls.iter().map(|pulls| holding(pulls, WON)).collect();
    at_the_gap(&sets, &mut random, &mut text)?;
    order_of_heights(&final_pulls, &mut random, &mut text)?;
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_draw_keeps_the_count_and_the_sign() {
        let mut random = Random(4);
        let (all, chosen) = (Set::of([3, 5, 9, 20, 31, 48]), Set::of([5, 31, 48]));
        for _ in 0..20 {
            let other = redrawn(&mut random, all, chosen);
            assert!(other.count() == 3 && other.holds(48) && without(other, all) == Set::default());
        }
        let plain = redrawn(&mut random, every(), Set::of([5, 31]));
        assert!(plain.count() == 2 && !plain.holds(48));
        assert_eq!(union(Set::of([1]), Set::of([2])), Set::of([1, 2]));
    }

    /// Of the six planted waves of `sums-narrow` the pull is weakest at 17, the wave that is nearly in step again at the
    /// nearest rival; a wave alone is pulled by `1 - I_1(D) / I_0(D)`, near `1 - D / 2` for a low one.
    #[test]
    fn equal_waves_are_not_pulled_alike() {
        let pulls = even_pulls(&[5, 17, 29, 22, 34, 46], 1.0);
        assert!([0, 2, 3, 4, 5].iter().all(|&place| pulls[place] > 1.5 * pulls[1]), "{pulls:?}");
        assert!((even_pulls(&[5], 0.01)[0] - 0.995).abs() < 1e-6);
    }

    /// With one column taken out it is the partial correlation of the census, and what is taken out no longer counts.
    #[test]
    fn partial_correlations_agree() {
        let draw = |seed: u64| -> Vec<f64> { Random(seed).normals(24, 1.0).into_iter().map(f64::from).collect() };
        let (left, right, fixed) = (draw(1), draw(2), draw(3));
        let other = partial_among(&left, &right, std::slice::from_ref(&fixed));
        assert!((other - partial(&left, &right, &fixed)).abs() < 1e-12);
        let rest = residual(&left, &[fixed.clone(), right.clone()]);
        assert!(correlation(&rest, &fixed).abs() < 1e-12 && correlation(&rest, &right).abs() < 1e-12);
    }

    /// The mixed terms of `ln mean exp z − z_0` in small heights: `D D D / 4` for a sum, twice that with 48, `D² D / 8`
    /// for a doubling, twice that for 24 with 48, nothing for a triple that adds to nothing.
    #[test]
    fn the_first_terms_that_couple_waves() {
        let loss = |heights: &[(usize, f64)]| {
            let logit = |offset: usize| heights.iter().map(|&(k, height)| height * cosine(k * offset)).sum::<f64>();
            let mean = (0..ORDER).map(|offset| logit(offset).exp()).sum::<f64>() / ORDER as f64;
            mean.ln() - logit(0)
        };
        let step = 0.02;
        let mixed = |waves: [usize; 3]| -> f64 {
            let corner = |place: usize| {
                let signs = [0, 1, 2].map(|bit| if place >> bit & 1 == 1 { 1.0 } else { -1.0 });
                let heights = [0, 1, 2].map(|bit| (waves[bit], signs[bit] * step));
                signs.iter().product::<f64>() * loss(&heights)
            };
            (0..8).map(corner).sum::<f64>() / (2.0 * step).powi(3)
        };
        // A wave named twice stands for its second derivative, so `c D² D'` is read as `2 c`.
        let cases =
            [([5, 13, 18], 0.25), ([5, 43, 48], 0.5), ([5, 13, 19], 0.0), ([5, 5, 10], 0.25), ([24, 24, 48], 0.5)];
        for (waves, expected) in cases {
            assert!((mixed(waves) - expected).abs() < 2e-3, "{waves:?}: {}", mixed(waves));
        }
    }
}
