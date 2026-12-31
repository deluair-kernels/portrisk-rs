//! Native end of benchmarks/study.py. Binary I/O and checks stay outside timers.
use portrisk::{
    attribution::{brinson, link, Brinson, Link, Segment},
    batch::{fachler, with_workers, Book},
    estimation::{ewma, ledoit_wolf, wls, Fit, Matrix},
    risk::{Model, Risk},
    rolling::{rolling_risk, rolling_tail, Forecast, Observation},
};
use std::{
    hint::black_box,
    io::{self, Read, Write},
    time::Instant,
};

const G: usize = 8;
const N: usize = 49;
const K: usize = 6;
const W: usize = 60;
const REPEATS: usize = 16;

fn read<const L: usize>(values: &mut impl Iterator<Item = f64>) -> [f64; L] {
    std::array::from_fn(|_| values.next().unwrap())
}

fn append_risk(out: &mut Vec<f64>, risk: Risk) {
    out.extend([
        risk.volatility,
        risk.factor_variance,
        risk.specific_variance,
    ]);
    out.extend(risk.mctr);
    out.extend(risk.ctr);
    out.extend(risk.factor_ctr);
}

fn main() {
    let mut bytes = Vec::new();
    io::stdin().read_to_end(&mut bytes).unwrap();
    let mut values = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&b| f64::from_ne_bytes(b));
    let [days, months] = read(&mut values).map(|x| x as usize);
    let mut periods = Vec::with_capacity(days);
    let mut books = Vec::with_capacity(days);
    for _ in 0..days {
        let [wp, wb, rp, rb]: [[f64; G]; 4] = std::array::from_fn(|_| read(&mut values));
        books.push(Book::new(wp, wb, rp, rb).unwrap());
        let rows: [Segment; G] = std::array::from_fn(|i| Segment {
            wp: wp[i],
            wb: wb[i],
            rp: rp[i],
            rb: rb[i],
        });
        periods.push(brinson(&rows, Brinson::Fachler).unwrap());
    }
    let data: Vec<Observation<K, N>> = (0..months)
        .map(|_| Observation {
            factors: read(&mut values),
            excess: read(&mut values),
            active: read(&mut values),
        })
        .collect();
    let mut risk = vec![Forecast::default(); months - W];
    let mut out = Vec::new();
    for _ in 0..10 {
        let start = Instant::now();
        for _ in 1..REPEATS {
            black_box(fachler(black_box(&books)).unwrap());
        }
        let linked = black_box(fachler(black_box(&books)).unwrap());
        let attribution_ms = start.elapsed().as_secs_f64() * 1e3 / REPEATS as f64;
        let start = Instant::now();
        for _ in 0..REPEATS {
            rolling_risk(black_box(&data), W, black_box(&mut risk)).unwrap();
            black_box(&risk);
        }
        let risk_ms = start.elapsed().as_secs_f64() * 1e3 / REPEATS as f64;
        out.extend([attribution_ms, risk_ms, linked.portfolio, linked.benchmark]);
        out.extend(linked.carino.into_iter().flatten());
        out.extend(linked.menchero.into_iter().flatten());
        for r in &risk {
            out.extend(r.covariance.iter().flatten());
            out.extend([r.te, r.factor_variance, r.specific_variance]);
            out.extend(r.mctr);
            out.extend(r.actr);
            out.extend(r.factor_ctr);
        }
    }

    let threads = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(6);
    out.push(threads as f64);
    with_workers(threads, |compute| {
        for _ in 0..10 {
            let start = Instant::now();
            for _ in 1..REPEATS {
                black_box(compute(black_box(&books)).unwrap());
            }
            let linked = black_box(compute(black_box(&books)).unwrap());
            out.extend([
                start.elapsed().as_secs_f64() * 1e3 / REPEATS as f64,
                linked.portfolio,
                linked.benchmark,
            ]);
            out.extend(linked.carino.into_iter().flatten());
            out.extend(linked.menchero.into_iter().flatten());
        }
    });

    for method in [Link::Carino, Link::Menchero, Link::Grap, Link::Frongello] {
        let linked = link(&periods, method).unwrap();
        out.extend([linked.portfolio, linked.benchmark]);
        out.extend(&linked.effects);
        out.extend(linked.geometric_effects().unwrap());
    }
    let p: Vec<_> = periods.iter().map(|r| r.portfolio).collect();
    let b: Vec<_> = periods.iter().map(|r| r.benchmark).collect();
    out.extend(
        rolling_tail(&p, &b, 252, 0.95, 252.)
            .unwrap()
            .into_iter()
            .flatten(),
    );

    // Independent QR fits also supply betas for alternative covariance estimates.
    let mut fits = Vec::<Fit>::new();
    for (t, row) in data.iter().enumerate() {
        let design: Matrix = (0..N)
            .map(|_| read::<{ G + 2 }>(&mut values).to_vec())
            .collect();
        if t >= W {
            let train = &data[t - W..t];
            let factors: Matrix = train.iter().map(|r| r.factors.to_vec()).collect();
            let x: Matrix = factors
                .iter()
                .map(|f| std::iter::once(1.).chain(f.iter().copied()).collect())
                .collect();
            let mut loadings = Vec::new();
            let mut specific = Vec::new();
            for i in 0..N {
                let y: Vec<_> = train.iter().map(|r| r.excess[i]).collect();
                let fit = wls(&x, &y, &[1.; W], &[]).unwrap();
                loadings.push(fit.factors[1..].to_vec());
                specific
                    .push(fit.residuals.iter().map(|e| e * e).sum::<f64>() / (W - K - 1) as f64);
            }
            let (lw, alpha) = ledoit_wolf(&factors).unwrap();
            out.push(alpha);
            for cov in [lw, ewma(&factors, 12.).unwrap()] {
                out.extend(cov.iter().flatten());
                let model = Model::new(loadings.clone(), cov, specific.clone()).unwrap();
                append_risk(&mut out, model.risk(&row.active).unwrap());
            }
            let history = &fits[t - W..t];
            let returns: Matrix = history.iter().map(|f| f.factors.clone()).collect();
            let residuals: Matrix = history.iter().map(|f| f.residuals.clone()).collect();
            let d = ewma(&residuals, 12.).unwrap();
            let diagonal = (0..N).map(|j| d[j][j]).collect();
            let model = Model::new(design.clone(), ewma(&returns, 12.).unwrap(), diagonal).unwrap();
            append_risk(&mut out, model.risk(&row.active).unwrap());
        }
        fits.push(wls(&design, &row.excess, &[1.; N], &[]).unwrap());
    }
    assert!(values.next().is_none());
    let mut stdout = io::BufWriter::new(io::stdout().lock());
    for x in out {
        stdout.write_all(&x.to_ne_bytes()).unwrap();
    }
}
