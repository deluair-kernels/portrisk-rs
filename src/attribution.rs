//! Attribution in decimal simple returns. Align segments in identical order across dates.
//! Weights are beginning-of-period fractions, may be short, and must each net to one.

use crate::Result;

#[derive(Clone, Copy, Debug)]
pub struct Segment {
    pub wp: f64,
    pub wb: f64,
    pub rp: f64,
    pub rb: f64,
}

#[derive(Clone, Copy, Debug)]
pub enum Brinson {
    Bhb,
    Fachler,
}

#[derive(Clone, Debug)]
pub struct Period {
    pub portfolio: f64,
    pub benchmark: f64,
    /// Components summing to portfolio minus benchmark.
    pub effects: Vec<f64>,
}

impl Period {
    fn validate(&self) -> Result<()> {
        let active = self.portfolio - self.benchmark;
        let total = sum(self.effects.iter().copied());
        let scale = self.effects.iter().map(|x| x.abs()).sum::<f64>();
        if self.effects.is_empty()
            || !active.is_finite()
            || !total.is_finite()
            || !scale.is_finite()
            || (total - active).abs() > 1e-12 * (1.0 + scale)
        {
            return Err("empty, nonfinite or unreconciled attribution".into());
        }
        Ok(())
    }

    /// Components summing to (1 + portfolio)/(1 + benchmark) - 1.
    pub fn geometric_effects(&self) -> Result<Vec<f64>> {
        self.validate()?;
        if self.benchmark <= -1.0 || self.portfolio < -1.0 {
            return Err("invalid gross wealth for relative performance".into());
        }
        let effects: Vec<_> = self
            .effects
            .iter()
            .map(|x| x / (1.0 + self.benchmark))
            .collect();
        if effects.iter().any(|v| !v.is_finite()) {
            return Err("relative performance overflow".into());
        }
        Ok(effects)
    }
}

fn sum(terms: impl Iterator<Item = f64>) -> f64 {
    let (mut s, mut c) = (0.0_f64, 0.0);
    for x in terms {
        let t = s + x;
        c += if s.abs() >= x.abs() {
            (s - t) + x
        } else {
            (x - t) + s
        };
        s = t;
    }
    s + c
}

pub(crate) fn funded(weights: impl Iterator<Item = f64>) -> Result<()> {
    if (sum(weights) - 1.0).abs() <= 1e-12 {
        Ok(())
    } else {
        Err("weights must be finite and net to one".into())
    }
}

/// Effects per segment: allocation, selection, interaction.
/// Supply a representative segment return even when a weight is zero.
pub fn brinson(rows: &[Segment], model: Brinson) -> Result<Period> {
    funded(rows.iter().map(|s| s.wp))?;
    funded(rows.iter().map(|s| s.wb))?;
    let portfolio = sum(rows.iter().map(|s| s.wp * s.rp));
    let benchmark = sum(rows.iter().map(|s| s.wb * s.rb));
    let center = match model {
        Brinson::Bhb => 0.0,
        Brinson::Fachler => benchmark,
    };
    let mut effects = Vec::with_capacity(rows.len() * 3);
    for s in rows {
        let dw = s.wp - s.wb;
        let dr = s.rp - s.rb;
        effects.extend([dw * (s.rb - center), s.wb * dr, dw * dr]);
    }
    let period = Period {
        portfolio,
        benchmark,
        effects,
    };
    period.validate()?;
    Ok(period)
}

/// All inputs are simple returns. FX appreciation means more base per unit of local.
/// Currency weights include overlays, independently funded on each side.
#[derive(Clone, Copy, Debug)]
pub struct Currency {
    pub local: Segment,
    pub cash: f64,
    pub fx: f64,
    pub currency_wp: f64,
    pub currency_wb: f64,
}

/// Karnosky-Singer with continuously compounded returns. The modeled wealth
/// uses weighted log returns, not a buy-and-hold sum of simple asset returns.
/// Per row: local premium allocation, selection, interaction, and currency
/// allocation. A common log-mean multiplier maps all effects to simple units.
pub fn karnosky_singer(rows: &[Currency]) -> Result<Period> {
    funded(rows.iter().map(|s| s.currency_wp))?;
    funded(rows.iter().map(|s| s.currency_wb))?;
    let mut premiums = Vec::with_capacity(rows.len());
    let mut deposits = Vec::with_capacity(rows.len());
    for s in rows {
        let cash = s.cash.ln_1p();
        premiums.push(Segment {
            rp: s.local.rp.ln_1p() - cash,
            rb: s.local.rb.ln_1p() - cash,
            ..s.local
        });
        deposits.push(cash + s.fx.ln_1p());
    }
    let premium = brinson(&premiums, Brinson::Fachler)?;
    let bp = sum(rows.iter().zip(&deposits).map(|(s, r)| s.currency_wb * r));
    let pp = sum(rows.iter().zip(&deposits).map(|(s, r)| s.currency_wp * r));
    let lp = premium.portfolio + pp;
    let lb = premium.benchmark + bp;
    let scale = log_mean(lp, lb);
    let mut effects = Vec::with_capacity(rows.len() * 4);
    for ((s, r), components) in rows
        .iter()
        .zip(deposits)
        .zip(premium.effects.as_chunks::<3>().0)
    {
        effects.extend(components.iter().map(|x| x * scale));
        effects.push((s.currency_wp - s.currency_wb) * (r - bp) * scale);
    }
    let period = Period {
        portfolio: lp.exp_m1(),
        benchmark: lb.exp_m1(),
        effects,
    };
    period.validate()?;
    Ok(period)
}

#[derive(Clone, Copy, Debug)]
pub enum Link {
    Carino,
    Menchero,
    Grap,
    Frongello,
}

// (exp(a)-exp(b))/(a-b), without cancellation or unnecessary overflow.
pub(crate) fn log_mean(a: f64, b: f64) -> f64 {
    let d = (a - b).abs();
    if d == 0.0 {
        a.exp()
    } else {
        a.max(b).exp() * (-(-d).exp_m1() / d)
    }
}

/// Compound portfolio and benchmark separately. Dates must be chronological.
/// GRAP and Frongello compute the same attribution via products and recursion.
/// Call geometric_effects on the result to express it relative to benchmark wealth.
pub fn link(periods: &[Period], method: Link) -> Result<Period> {
    let width = periods.first().ok_or("no periods")?.effects.len();
    for p in periods {
        p.validate()?;
        if p.effects.len() != width || p.portfolio <= -1.0 || p.benchmark <= -1.0 {
            return Err("linking requires aligned effects and positive gross wealth".into());
        }
    }
    if periods.len() == 1 {
        return Ok(periods[0].clone());
    }
    let lp = sum(periods.iter().map(|p| p.portfolio.ln_1p()));
    let lb = sum(periods.iter().map(|p| p.benchmark.ln_1p()));
    let portfolio = lp.exp_m1();
    let benchmark = lb.exp_m1();
    if portfolio <= -1.0 || benchmark <= -1.0 {
        return Err("compound gross wealth underflow".into());
    }
    let mut effects = vec![0.0; width];
    if matches!(method, Link::Frongello) {
        let mut wealth = 1.0;
        for p in periods {
            for (total, e) in effects.iter_mut().zip(&p.effects) {
                *total = *total * (1.0 + p.benchmark) + wealth * e;
            }
            wealth *= 1.0 + p.portfolio;
        }
    } else {
        let n = periods.len() as f64;
        let scales: Vec<f64> = match method {
            Link::Carino => {
                let whole = log_mean(lp, lb);
                periods
                    .iter()
                    .map(|p| whole / log_mean(p.portfolio.ln_1p(), p.benchmark.ln_1p()))
                    .collect()
            }
            Link::Menchero => {
                let m = log_mean(lp, lb) / log_mean(lp / n, lb / n);
                let d = |p: &Period| p.portfolio - p.benchmark;
                let max = periods.iter().map(|p| d(p).abs()).fold(0.0_f64, f64::max);
                if max == 0.0 {
                    vec![m; periods.len()]
                } else {
                    let norm = sum(periods.iter().map(|p| (d(p) / max).powi(2)));
                    // Sum log relative wealth directly to preserve tiny active returns.
                    let delta = sum(periods.iter().map(|p| {
                        let ratio = d(p) / (1.0 + p.benchmark);
                        if ratio.abs() < 0.5 {
                            ratio.ln_1p()
                        } else {
                            p.portfolio.ln_1p() - p.benchmark.ln_1p()
                        }
                    }));
                    let correction =
                        (delta * log_mean(lp, lb) - m * sum(periods.iter().map(d))) / max / norm;
                    periods
                        .iter()
                        .map(|p| m + correction * (d(p) / max))
                        .collect()
                }
            }
            Link::Grap => {
                let mut factors = vec![1.0; periods.len()];
                let mut prior = 1.0;
                for (scale, p) in factors.iter_mut().zip(periods) {
                    *scale = prior;
                    prior *= 1.0 + p.portfolio;
                }
                let mut later = 1.0;
                for (scale, p) in factors.iter_mut().zip(periods).rev() {
                    *scale *= later;
                    later *= 1.0 + p.benchmark;
                }
                factors
            }
            Link::Frongello => unreachable!(),
        };
        for (i, total) in effects.iter_mut().enumerate() {
            *total = sum(periods.iter().zip(&scales).map(|(p, s)| p.effects[i] * s));
        }
    }
    let result = Period {
        portfolio,
        benchmark,
        effects,
    };
    result.validate()?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    const METHODS: [Link; 4] = [Link::Carino, Link::Menchero, Link::Grap, Link::Frongello];
    fn close(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-13, "{a} != {b}");
    }
    fn rows() -> [Segment; 2] {
        [
            Segment {
                wp: 0.75,
                wb: 0.50,
                rp: 0.12,
                rb: 0.08,
            },
            Segment {
                wp: 0.25,
                wb: 0.50,
                rp: -0.02,
                rb: 0.0,
            },
        ]
    }
    #[test]
    fn brinson_component_identities() {
        for (model, expected) in [
            (Brinson::Bhb, [0.02, 0.02, 0.01, 0.0, -0.01, 0.005]),
            (Brinson::Fachler, [0.01, 0.02, 0.01, 0.01, -0.01, 0.005]),
        ] {
            let p = brinson(&rows(), model).unwrap();
            close(p.portfolio, 0.085);
            close(p.benchmark, 0.04);
            assert_eq!(p.effects.len(), 6);
            for (x, y) in p.effects.into_iter().zip(expected) {
                close(x, y);
            }
        }
    }

    #[test]
    fn hedged_currency_is_independent_of_local_allocation() {
        let mut data = [
            Currency {
                local: rows()[0],
                cash: 0.03,
                fx: -0.07,
                currency_wp: 0.0,
                currency_wb: 0.5,
            },
            Currency {
                local: rows()[1],
                cash: 0.01,
                fx: 0.0,
                currency_wp: 1.0,
                currency_wb: 0.5,
            },
        ];
        let p = karnosky_singer(&data).unwrap();
        let gross_p = (1.12_f64 / 1.03).powf(0.75) * (0.98_f64 / 1.01).powf(0.25) * 1.01;
        let gross_b = (1.08_f64 * 0.93).sqrt();
        close(1.0 + p.portfolio, gross_p);
        close(1.0 + p.benchmark, gross_b);
        let scale = (gross_p - gross_b) / (gross_p / gross_b).ln();
        close(
            p.effects[3] + p.effects[7],
            0.5 * (1.01_f64 / (1.03 * 0.93)).ln() * scale,
        );
        for s in &mut data {
            s.currency_wp = s.currency_wb;
        }
        let hedged = karnosky_singer(&data).unwrap();
        close(hedged.effects[3], 0.0);
        close(hedged.effects[7], 0.0);
        data[0].fx = -1.0;
        assert!(karnosky_singer(&data).is_err());
    }

    #[test]
    fn unhedged_currency_wealth_includes_cross_product() {
        let s = Currency {
            local: Segment {
                wp: 1.0,
                wb: 1.0,
                rp: 0.15,
                rb: 0.08,
            },
            cash: 0.02,
            fx: 0.10,
            currency_wp: 1.0,
            currency_wb: 1.0,
        };
        let p = karnosky_singer(&[s]).unwrap();
        close(p.portfolio, 1.15 * 1.10 - 1.0);
        close(p.effects[1], 0.07 * 1.10);
    }

    #[test]
    fn isolated_date_effects_match_closed_forms() {
        let periods = [
            Period {
                portfolio: 0.10,
                benchmark: 0.02,
                effects: vec![0.08, 0.0],
            },
            Period {
                portfolio: -0.05,
                benchmark: 0.03,
                effects: vec![0.0, -0.08],
            },
        ];
        let p = 1.10_f64 * 0.95;
        let b = 1.02_f64 * 1.03;
        let m = (p - b) / (2.0 * (p.sqrt() - b.sqrt()));
        for method in METHODS {
            let result = link(&periods, method).unwrap();
            close(result.portfolio, p - 1.0);
            close(result.benchmark, b - 1.0);
            let first = match method {
                Link::Carino => (1.10_f64 / 1.02).ln() * (p - b) / (p / b).ln(),
                Link::Menchero => m * 0.08 + (p - b) / 2.0,
                Link::Frongello | Link::Grap => 0.08 * 1.03,
            };
            close(result.effects[0], first);
            close(result.effects[1], p - b - first);
        }
    }

    #[test]
    fn equal_returns_keep_offsetting_effects() {
        let p = Period {
            portfolio: 0.1,
            benchmark: 0.1,
            effects: vec![0.02, -0.02],
        };
        for method in METHODS {
            let result = link(&vec![p.clone(); 3], method).unwrap();
            close(result.effects[0], 0.02 * 3.0 * 1.21);
            close(result.effects[1], -result.effects[0]);
        }
    }

    #[test]
    fn paths_reconcile_in_simple_and_relative_units() {
        let mut periods = Vec::new();
        let (mut portfolio, mut benchmark) = (1.0, 1.0);
        for i in 1..=100 {
            let a = (i as f64).sin();
            let b = (i as f64).cos();
            let rows = [
                Segment {
                    wp: a,
                    wb: 0.5,
                    rp: b * 0.02,
                    rb: a * 0.03,
                },
                Segment {
                    wp: 1.0 - a,
                    wb: 0.5,
                    rp: a * 0.01,
                    rb: b * 0.02,
                },
            ];
            let p = brinson(&rows, Brinson::Fachler).unwrap();
            portfolio *= 1.0 + p.portfolio;
            benchmark *= 1.0 + p.benchmark;
            periods.push(p);
            for method in METHODS {
                let result = link(&periods, method).unwrap();
                close(result.effects.iter().sum(), portfolio - benchmark);
                close(
                    result.geometric_effects().unwrap().iter().sum(),
                    portfolio / benchmark - 1.0,
                );
            }
            let grap = link(&periods, Link::Grap).unwrap();
            let frongello = link(&periods, Link::Frongello).unwrap();
            for (x, y) in grap.effects.into_iter().zip(frongello.effects) {
                close(x, y);
            }
        }
    }

    #[test]
    fn rejects_invalid_inputs() {
        let mut data = rows();
        data[0].wp = 0.6;
        assert!(brinson(&data, Brinson::Bhb).is_err());
        data = rows();
        data[0].rb = f64::NAN;
        assert!(brinson(&data, Brinson::Fachler).is_err());
        let p = brinson(&rows(), Brinson::Fachler).unwrap();
        let mut q = p.clone();
        q.effects.push(0.0);
        assert!(link(&[p, q], Link::Grap).is_err());
        for method in METHODS {
            assert!(link(&[], method).is_err());
            assert!(link(
                &[Period {
                    portfolio: -1.0,
                    benchmark: 0.0,
                    effects: vec![-1.0]
                }],
                method
            )
            .is_err());
            assert!(link(
                &[Period {
                    portfolio: 0.1,
                    benchmark: 0.0,
                    effects: vec![0.0]
                }],
                method
            )
            .is_err());
        }
    }
}
