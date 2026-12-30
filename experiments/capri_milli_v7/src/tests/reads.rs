//! A single block covers all four rows. Check both accumulation paths
//! against the direct softmax formula, including the two source spans.
use super::{Device, Random, WIDTH};
use crate::device::{Command, kernel};

const ROWS: usize = 4;
const ELEMENTS: usize = ROWS * WIDTH;

fn dot(left: &[f32], right: &[f32]) -> f64 {
    left.iter().zip(right).map(|(&first, &second)| f64::from(first) * f64::from(second)).sum()
}

fn close(actual: &[f32], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (&value, &target) in actual.iter().zip(expected) {
        assert!((f64::from(value) - target).abs() < 0.00001 * (1. + target.abs()), "{value} versus {target}");
    }
}

#[test]
#[ignore = "uses CUDA"]
fn specialized_reads_match_softmax_and_its_derivatives() {
    let mut random = Random(147);
    let sources = random.normals(9 * ELEMENTS, 0.7);
    let context = random.normals(WIDTH, 0.8);
    let incoming = random.normals(ELEMENTS, 0.5);
    let query = 9 * ELEMENTS;
    let output = query + WIDTH;
    let change = output + ELEMENTS;
    let gradient = change + ELEMENTS;
    let derivative = gradient + sources.len();
    let mut device = Device::with_capacity(false, derivative + ELEMENTS);
    device.upload(0, &sources);
    device.upload(query, &context);
    device.upload(change, &incoming);
    for count in 2..=9 {
        let prior = -0.625_f32;
        let mass = 1.75_f32;
        let arguments = [0, 3 * ELEMENTS, query, output, gradient, gradient + 3 * ELEMENTS, derivative, change];
        let read = |direction| {
            kernel("read", &[direction, count], 1, &arguments, &[prior.to_bits(), mass.to_bits(), ELEMENTS as u32])
        };
        device.execute(&[read(0)]);
        let mut weighted = vec![0.; ELEMENTS];
        let mut expected = vec![0.25; sources.len()];
        let mut partials = vec![0.; ELEMENTS];
        let mut total = vec![0.; WIDTH];
        let factor = 1. / (WIDTH as f64).sqrt();
        for row in 0..ROWS {
            let start = row * WIDTH;
            let source = |item: usize| {
                let offset = item * ELEMENTS + start;
                &sources[offset..offset + WIDTH]
            };
            let scores = (0..count)
                .map(|item| {
                    let bias = if item == 0 { 0. } else { f64::from(prior) };
                    (factor * dot(source(item), &context) + bias).exp()
                })
                .collect::<Vec<_>>();
            let denominator = scores.iter().sum::<f64>();
            let changes = &incoming[start..start + WIDTH];
            let mean = scores
                .iter()
                .enumerate()
                .map(|(item, score)| score / denominator * dot(source(item), changes))
                .sum::<f64>();
            for (item, score) in scores.iter().enumerate() {
                let weight = f64::from(mass) * score / denominator;
                let sensitivity = factor * weight * (dot(source(item), changes) - mean);
                for channel in 0..WIDTH {
                    let index = start + channel;
                    let value = f64::from(source(item)[channel]);
                    weighted[index] += weight * value;
                    expected[item * ELEMENTS + index] +=
                        weight * f64::from(changes[channel]) + sensitivity * f64::from(context[channel]);
                    partials[index] += sensitivity * value;
                    total[channel] += sensitivity * value;
                }
            }
        }
        close(&device.download(output, ELEMENTS), &weighted);
        for (direction, target) in [(1, &total), (2, &partials)] {
            device.upload(gradient, &vec![0.25; sources.len()]);
            device.execute(&[Command::Clear(derivative, ELEMENTS), read(direction)]);
            close(&device.download(gradient, sources.len()), &expected);
            close(&device.download(derivative, target.len()), target);
        }
    }
}
