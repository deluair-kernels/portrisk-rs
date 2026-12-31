use portrisk::{attribution::*, estimation::*, risk::Model, Result};
use std::io::{self, Read};

type Matrix = Vec<Vec<f64>>;

fn vector(m: &Matrix) -> Result<&[f64]> {
    match m.as_slice() {
        [row] => Ok(row),
        _ => Err("expected one row".into()),
    }
}
fn indices(row: &[f64]) -> Result<Vec<usize>> {
    row.iter()
        .map(|&x| {
            if x >= 0. && x.fract() == 0. && x <= row.len() as f64 {
                Ok(x as usize)
            } else {
                Err("invalid group index".into())
            }
        })
        .collect()
}
fn print_row(row: &[f64]) {
    println!(
        "{}",
        row.iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join(" ")
    );
}
fn print_matrix(m: &Matrix) {
    for row in m {
        print_row(row);
    }
    println!();
}
fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    if args.is_empty() || args == ["--help"] {
        println!("portrisk bhb|bf|ks [carino|menchero|grap|frongello]\nportrisk exposures|eigen OBS SIMS STRENGTH SEED|wls|nw LAGS|estimate LAGS PRIOR_DF|risk|active|stress|optimize TE\nRead whitespace matrices from stdin, separated by blank lines. See README for schemas.");
        return Ok(());
    }
    let mut input = String::new();
    io::stdin()
        .read_to_string(&mut input)
        .map_err(|e| e.to_string())?;
    let mut blocks: Vec<Matrix> = vec![];
    let mut next = true;
    for line in input.lines() {
        if line.trim().is_empty() {
            next = true;
            continue;
        }
        if next {
            blocks.push(vec![]);
            next = false;
        }
        let row = line
            .split_whitespace()
            .map(|s| {
                s.parse::<f64>()
                    .ok()
                    .filter(|x| x.is_finite())
                    .ok_or("expected finite number")
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        blocks.last_mut().unwrap().push(row);
    }
    let bad = || "invalid command or matrix layout, see README".to_string();
    let usize_arg = |s: &str| s.parse::<usize>().map_err(|_| bad());
    let float_arg = |s: &str| s.parse::<f64>().map_err(|_| bad());
    match (args.as_slice(), blocks.as_slice()) {
        ([cmd @ ("bhb" | "bf" | "ks"), rest @ ..], periods) => {
            let periods = periods
                .iter()
                .map(|m| {
                    let mut segments = vec![];
                    let mut currencies = vec![];
                    for row in m {
                        let [wp, wb, rp, rb, extra @ ..] = row.as_slice() else {
                            return Err(bad());
                        };
                        let local = Segment {
                            wp: *wp,
                            wb: *wb,
                            rp: *rp,
                            rb: *rb,
                        };
                        match (*cmd, extra) {
                            ("ks", [cash, fx, p, b]) => currencies.push(Currency {
                                local,
                                cash: *cash,
                                fx: *fx,
                                currency_wp: *p,
                                currency_wb: *b,
                            }),
                            ("ks", _) => return Err(bad()),
                            (_, []) => segments.push(local),
                            _ => return Err(bad()),
                        }
                    }
                    match *cmd {
                        "ks" => karnosky_singer(&currencies),
                        "bhb" => brinson(&segments, Brinson::Bhb),
                        _ => brinson(&segments, Brinson::Fachler),
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            let out = match rest {
                [] if periods.len() == 1 => periods.into_iter().next().unwrap(),
                [method] => link(
                    &periods,
                    match *method {
                        "carino" => Link::Carino,
                        "menchero" => Link::Menchero,
                        "grap" => Link::Grap,
                        "frongello" => Link::Frongello,
                        _ => return Err(bad()),
                    },
                )?,
                _ => return Err(bad()),
            };
            print_row(&[out.portfolio, out.benchmark]);
            print_row(&out.effects);
        }
        (["exposures"], [countries, industries, caps, styles @ ..]) if styles.len() <= 1 => {
            let cap = vector(caps)?;
            let empty = vec![vec![]; cap.len()];
            let (x, c) = exposures(
                &indices(vector(countries)?)?,
                &indices(vector(industries)?)?,
                styles.first().unwrap_or(&empty),
                cap,
            )?;
            print_matrix(&x);
            print_matrix(&c);
        }
        (["eigen", obs, sims, strength, seed], [cov]) => {
            print_matrix(&eigen_adjust(
                cov,
                usize_arg(obs)?,
                usize_arg(sims)?,
                float_arg(strength)?,
                seed.parse().map_err(|_| bad())?,
            )?);
        }
        (["wls"], [x, y, w, extra @ ..]) if extra.len() <= 1 => {
            let fit = wls(
                x,
                vector(y)?,
                vector(w)?,
                extra.first().map_or(&[], Vec::as_slice),
            )?;
            print_row(&fit.factors);
            print_row(&fit.residuals);
        }
        (["nw", l], [history]) => print_matrix(&newey_west(history, usize_arg(l)?)?),
        (["estimate", l, df], [x, w, c, history, groups]) => {
            let mut factors = vec![];
            let mut residuals = vec![];
            for returns in history {
                let fit = wls(x, returns, vector(w)?, c)?;
                factors.push(fit.factors);
                residuals.push(fit.residuals);
            }
            let cov = newey_west(&factors, usize_arg(l)?)?;
            let d = specific_variances(&residuals, &indices(vector(groups)?)?, float_arg(df)?)?;
            Model::new(x.clone(), cov.clone(), d.clone())?;
            print_matrix(x);
            print_matrix(&cov);
            print_row(&d);
            println!();
        }
        (_, [x, c, d, tail @ ..]) => {
            let m = Model::new(x.clone(), c.clone(), vector(d)?.to_vec())?;
            match (args.as_slice(), tail) {
                (["risk"], [w]) | (["active"], [w, _]) => {
                    let r = if tail.len() == 2 {
                        m.active(vector(w)?, vector(&tail[1])?)?
                    } else {
                        m.risk(vector(w)?)?
                    };
                    print_row(&[
                        r.volatility,
                        r.variance,
                        r.factor_variance,
                        r.specific_variance,
                    ]);
                    for row in [
                        &r.exposures,
                        &r.mctr,
                        &r.ctr,
                        &r.factor_ctr,
                        &r.specific_ctr,
                    ] {
                        print_row(row);
                    }
                }
                (["stress"], [w, f, e]) => {
                    for s in m.historical(vector(w)?, f, e)? {
                        print_row(&[s.total]);
                        print_row(&s.assets);
                        print_row(&s.factors);
                        print_row(&s.specific);
                        println!();
                    }
                }
                (["optimize", te], [a, b, lo, hi]) => print_row(&m.optimize(
                    vector(a)?,
                    vector(b)?,
                    vector(lo)?,
                    vector(hi)?,
                    float_arg(te)?,
                )?),
                _ => return Err(bad()),
            }
        }
        _ => return Err(bad()),
    }
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("portrisk: {e}");
        std::process::exit(2)
    }
}
