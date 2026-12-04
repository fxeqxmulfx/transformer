use super::*;

#[test]
fn v1_initialization_uses_the_fan_in_of_each_matrix() {
    let (width, hidden, depth, vocab) = (4, 16, 3, 97);
    let seed = 17;
    let weights = initial_v1(vocab, seed, width, depth, hidden);
    let unit = Random(u64::from(seed) ^ 0x73696d706c650004).normals(weights.len(), 1.0);
    let table = vocab * width;
    let matrix = width * hidden;
    assert_eq!(weights.len(), table + 2 * depth * matrix);
    for (i, (&weight, normal)) in weights.iter().zip(unit).enumerate() {
        let is_down = i >= table && (i - table) / matrix % 2 == 1;
        let deviation = if is_down { 0.25 } else { 0.5 };
        assert_eq!(weight, normal * deviation, "coordinate {i}");
    }
}

#[test]
fn a_trial_is_the_start_of_its_row() -> Result<()> {
    let text = "anneal:20,30,0.02,0.1,0.01,0.9,0.98,1e-8";
    let trial = Trial::parse(text)?;
    assert_eq!(trial.fields(), text);
    let text = "wsd:3:60,30,0.01,0.1,0.1,0.9,0.98,1e-8";
    assert_eq!(Trial::parse(text)?.fields(), text);
    assert_eq!(
        HEADER.split(',').count(),
        text.split(',').count() + 1 + "a,b,c,d,e,f,g".split(',').count()
    );
    for broken in [
        "anneal:20,30,0.02,0.1,0.01,0.9,0.98",
        "anneal:20,0,0.02,0.1,0.01,0.9,0.98,1e-8",
        "anneal:20,30,-1,0.1,0.01,0.9,0.98,1e-8",
        "anneal:20,30,0.02,0.1,0.01,1,0.98,1e-8",
        "other:20,30,0.02,0.1,0.01,0.9,0.98,1e-8",
        "wsd:200,30,0.02,0.1,0.01,0.9,0.98,1e-8",
        "wsd:250:60,30,0.02,0.1,0.01,0.9,0.98,1e-8",
        "wsd:20,30,0.02,0.1,0.01,0.9,0.98,1e-8x",
    ] {
        assert!(Trial::parse(broken).is_err(), "{broken}");
    }
    Ok(())
}

#[test]
fn outcomes_name_the_first_perfect_epoch() {
    let outcome = Outcome {
        curve: vec![48, 4000, 4610, HALF - 1, HALF],
        heldout: HALF,
        seconds: 1.0,
        first_full: None,
        train_at_first100: None,
        initial_loss: 4.0,
        nonfinite_at: None,
    };
    assert_eq!(outcome.first100(), Some(4));
    assert_eq!(outcome.best(), (4, HALF));
    assert!(outcome.fields().starts_with("2,4,4,4656,4,1.00,48 4000"));
    let outcome = Outcome {
        curve: vec![48, 4600, 4600],
        heldout: HALF,
        seconds: 1.0,
        first_full: None,
        train_at_first100: None,
        initial_loss: 4.0,
        nonfinite_at: None,
    };
    assert_eq!(outcome.first100(), None);
    assert!(outcome.fields().starts_with(",,1,4600,2,"));
    let outcome = Outcome {
        curve: vec![0, 4657, 4658, 4705],
        heldout: 4705,
        seconds: 1.0,
        first_full: None,
        train_at_first100: None,
        initial_loss: 4.0,
        nonfinite_at: None,
    };
    // 99% of 4,705 rounds up to 4,658.
    assert!(outcome.fields().starts_with("2,3,3,4705,3,"));
}

#[test]
fn random_trials_stay_in_their_ranges_and_repeat() -> Result<()> {
    let trials = random_trials(5, 200, 40)?;
    for (trial, again) in trials.iter().zip(random_trials(5, 200, 40)?) {
        assert_eq!(trial.fields(), again.fields());
        assert_eq!(Trial::parse(&trial.fields())?.fields(), trial.fields());
        assert!((1e-3..=3e-1).contains(&trial.lr) && trial.wd == trial.embedding_wd);
        assert!((0.5..0.981).contains(&trial.beta1) && (0.8..0.9981).contains(&trial.beta2));
    }
    Ok(())
}

/// The whole search can be repeated: a trial has the same curve in a fresh engine and after others.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_trials_do_not_depend_on_those_before() -> Result<()> {
    let first = Trial::parse("hold:10,2,0.01,0.1,0.1,0.9,0.98,1e-8")?;
    let second = Trial::parse("anneal:5,2,0.03,1,0,0.8,0.95,1e-6")?;
    let depth = NonZeroU16::new(16).unwrap();
    let mut lab = Lab::new(128, depth, 512, 97)?;
    let alone = lab.train(&first, 11, false, None)?;
    lab.train(&second, 17, false, None)?;
    let after = lab.train(&first, 11, false, None)?;
    let fresh = Lab::new(128, depth, 512, 97)?.train(&first, 11, false, None)?;
    assert_eq!(alone.curve, after.curve);
    assert_eq!(alone.curve, fresh.curve);
    assert_eq!(alone.curve.len(), 3);
    Ok(())
}

#[test]
fn an_empty_table_has_no_rows_and_another_header_is_refused() -> Result<()> {
    let directory = std::env::temp_dir().join(format!("capri-micro-table-{}", std::process::id()));
    std::fs::create_dir_all(&directory)?;
    let table = directory.join("table.csv");
    std::fs::write(&table, "")?;
    assert!(finished(&table, HEADER)?.is_empty());
    std::fs::write(&table, format!("{HEADER}\n"))?;
    assert!(finished(&table, HEADER)?.is_empty());
    std::fs::write(&table, "schedule,epochs\n")?;
    assert!(finished(&table, HEADER).is_err());
    std::fs::remove_dir_all(&directory)?;
    Ok(())
}

#[test]
fn a_task_file_states_both_halves_and_is_checked() -> Result<()> {
    let task = Task::parse("vocabulary 97\ntrain 1 2 3\ntrain 0 0 96\nheldout 4 5 6\n")?;
    assert_eq!(task.train, [[1, 2, 3], [0, 0, 96]]);
    assert_eq!(task.heldout, [[4, 5, 6]]);
    for broken in [
        "vocabulary 96\ntrain 1 2 3\nheldout 4 5 6\n",
        "vocabulary 4\ntrain 1 2 3\nheldout 4 1 2\n",
        "vocabulary 97\ntrain 1 2 97\nheldout 4 5 6\n",
        "vocabulary 97\ntrain 1 2 3\nheldout 1 2 6\n",
        "vocabulary 97\ntrain 1 2 3\n",
        "vocabulary 97\ntrain 1 2 3\nvalid 4 5 6\n",
        "vocabulary 97\ntrain 1 2\nheldout 4 5 6\n",
    ] {
        assert!(Task::parse(broken).is_err(), "{broken}");
    }
    Ok(())
}

/// A task's epoch covers its own training half, and its held-out half sets the thresholds.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_a_task_keeps_its_split_and_its_epochs() -> Result<()> {
    let mut text = String::from("vocabulary 97\n");
    for (index, (a, b)) in (0..97u32)
        .flat_map(|a| (0..97u32).map(move |b| (a, b)))
        .enumerate()
    {
        let split = match index {
            ..600 => "train",
            600..900 => "heldout",
            _ => break,
        };
        text.push_str(&format!("{split} {a} {b} {}\n", (a + b) % 97));
    }
    let task = Task::parse(&text)?;
    let mut lab = Lab::new(32, NonZeroU16::new(2).unwrap(), 32, 97)?;
    let trial = Trial::parse("hold:2,3,0.01,0.01,0.01,0.9,0.98,1e-8")?;
    let outcome = lab.train(&trial, 11, true, Some(&task))?;
    assert_eq!((outcome.heldout, outcome.curve.len()), (300, 4));
    assert!(outcome.curve.iter().all(|&correct| correct <= 300));
    // Two updates an epoch: the cooldown of 10 would start before the warmup of 5 ends.
    let late = Trial::parse("wsd:5:10,2,0.01,0.01,0.01,0.9,0.98,1e-8")?;
    assert!(lab.train(&late, 11, true, Some(&task)).is_err());
    Ok(())
}
