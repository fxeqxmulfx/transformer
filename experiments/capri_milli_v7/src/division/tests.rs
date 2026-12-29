use super::*;
use device::GRADIENT;

#[test]
fn hidden_pairs_and_training_draws_match_the_division_protocol() {
    let data = Divide::hiding(100, 500);
    assert_eq!((data.seen.len(), data.held.len() - data.hidden.len(), data.hidden.len()), (451632, 403632, 48000));
    let mut hidden = [0; 97 * 97];
    let pair = |row: &Row| ((row[3] + 97 - row[2]) % 97 * 97 + row[2]) as usize;
    for row in &data.hidden {
        assert_eq!((row[1] * ((row[3] + 97 - row[2]) % 97)) % 97, row[0]);
        hidden[pair(row)] += 1;
    }
    assert_eq!(hidden.iter().filter(|&&count| count == 96).count(), 500);
    assert!(data.seen.iter().all(|row| hidden[pair(row)] == 0));
    let batch = training_batch(&data.seen, 100, 160000, DEFAULT_DECAY);
    for window in 0..WINDOWS {
        let row = data.seen[drawn(100, 159999, 2048, window, 451632)].map(|value| value as f32);
        assert_eq!(batch[3 * window..3 * window + 3], row[..3]);
        assert_eq!(batch[ROWS + SAMPLES + window], row[3]);
    }
    assert_eq!(batch[ROWS + 2 * SAMPLES..], scalars(160000, 1., 0.001, 0.1));
    let reduced = training_batch(&data.seen, 100, 160000, 0.01);
    let shrink = ROWS + 2 * SAMPLES;
    assert_eq!(batch[..shrink], reduced[..shrink]);
    assert_eq!(batch[shrink + 1..], reduced[shrink + 1..]);
    assert_eq!(reduced[shrink], 0.99999);
    assert!(reduced[shrink] > batch[shrink]);
}

#[test]
fn decay_preserves_positional_arguments_and_rejects_invalid_values() {
    let options = ["160000", "5", "--decay", "0.01"].map(String::from);
    assert_eq!(decay_option(&options).unwrap(), (&options[..2], 0.01));
    assert_eq!(decay_option(&options[..2]).unwrap(), (&options[..2], 0.1));
    for invalid in ["NaN", "inf", "-0.1", "bad"] {
        assert!(decay_option(&["--decay".into(), invalid.into()]).is_err());
    }
}

#[test]
#[ignore = "uses CUDA"]
fn three_tokens_match_the_independent_division_reference() {
    let data = Divide::hiding(101, 500);
    let mut device = Device::new(true);
    let weights = ORIGINAL.initial(101);
    let reference_weights: Vec<_> = weights[..Variant::Baseline.parameters()].iter().copied().map(f64::from).collect();
    device.upload(0, &weights);
    device.upload(INPUT, &pack(&data.hidden, |index| index));
    let commands = model::plan(ORIGINAL, 5, false);
    device.execute(&commands);
    let actual = device.download(scores_address(&commands), WINDOWS * VOCABULARY);
    let losses = device.download(LOGITS, WINDOWS);
    for index in [0, 1, 17, 100, 1024, 2047] {
        let [numerator, denominator, shift, answer] = data.hidden[index];
        let expected = reference::logits(model::shape(), &reference_weights, &[[numerator, denominator, shift]]);
        assert_eq!(expected.len(), VOCABULARY);
        for (left, right) in actual[index * VOCABULARY..].iter().zip(&expected) {
            assert!((f64::from(*left) - right).abs() < 0.003, "{left} vs {right}");
        }
        let loss = expected.iter().map(|score| score.exp()).sum::<f64>().ln() - expected[answer as usize];
        assert!((loss - f64::from(losses[index])).abs() < 0.003);
    }
}

#[test]
#[ignore = "uses CUDA"]
fn directional_derivatives_include_the_tied_table_and_loop() {
    let data = Divide::hiding(100, 500);
    let mut device = Device::new(true);
    let variant = Variant::NormalizedProjections;
    let mut weights = variant.initial(100);
    weights[model::matrices()..variant.controller_start()].fill(0.1);
    let batch = training_batch(&data.seen, 100, 15, DEFAULT_DECAY);
    device.upload(INPUT, &batch);
    device.upload(0, &weights);
    let mut commands = model::ordered_training(variant, 3);
    commands.truncate(commands.len() - 2);
    device.execute(&commands);
    let gradient = device.download(GRADIENT, weights.len());
    let forward = model::plan(variant, 3, false);
    let shape = model::shape();
    let boundaries = [
        0,
        shape.q(0),
        shape.k(0),
        shape.v(0),
        shape.out(0),
        shape.gains(),
        shape.parameters(),
        model::matrices(),
        variant.controller_start(),
        weights.len(),
    ];
    for pair in boundaries.windows(2) {
        let region = pair[0]..pair[1];
        let length = gradient[region.clone()].iter().map(|value| f64::from(*value).powi(2)).sum::<f64>().sqrt();
        assert!(length > 1e-8);
        let distance = 0.002 / length.max(1.0);
        let mut loss = |sign: f64| {
            let mut moved = weights.clone();
            for index in region.clone() {
                moved[index] += (sign * distance * f64::from(gradient[index]) / length) as f32;
            }
            device.upload(0, &moved);
            device.execute(&forward);
            device.download(LOGITS, WINDOWS).into_iter().map(f64::from).sum::<f64>() / WINDOWS as f64
        };
        let measured = (loss(1.) - loss(-1.)) / (2. * distance);
        println!("range {region:?} analytic {length} measured {measured}");
        assert!((measured - length).abs() < 0.02 * length + 0.0005);
    }
}
