use super::*;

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
        seconds: 1.0,
    };
    assert_eq!(outcome.first100(), Some(4));
    assert_eq!(outcome.best(), (4, HALF));
    assert!(outcome.fields().starts_with("2,4,4,4656,4,1.00,48 4000"));
    let outcome = Outcome {
        curve: vec![48, 4600, 4600],
        seconds: 1.0,
    };
    assert_eq!(outcome.first100(), None);
    assert!(outcome.fields().starts_with(",,1,4600,2,"));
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
    let mut lab = Lab::new(128, depth, 512)?;
    let alone = lab.train(&first, 11, false)?;
    lab.train(&second, 17, false)?;
    let after = lab.train(&first, 11, false)?;
    let fresh = Lab::new(128, depth, 512)?.train(&first, 11, false)?;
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
    assert!(finished(&table)?.is_empty());
    std::fs::write(&table, format!("{HEADER}\n"))?;
    assert!(finished(&table)?.is_empty());
    std::fs::write(&table, "schedule,epochs\n")?;
    assert!(finished(&table).is_err());
    std::fs::remove_dir_all(&directory)?;
    Ok(())
}
