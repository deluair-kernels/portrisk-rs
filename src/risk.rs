//! Factor risk in decimal returns. Covariance and specific variances must
//! use the same horizon as the tracking error budget.
use crate::Result;

#[derive(Debug, Clone)]
pub struct Model {
    x: Vec<Vec<f64>>,
    covariance: Vec<Vec<f64>>,
    specific: Vec<f64>,
    root: Vec<Vec<f64>>,
}

#[derive(Debug, Clone)]
pub struct Risk {
    pub volatility: f64,
    pub variance: f64,
    pub factor_variance: f64,
    pub specific_variance: f64,
    pub exposures: Vec<f64>,
    /// Asset marginal volatility. At zero volatility use the zero subgradient.
    pub mctr: Vec<f64>,
    /// Asset Euler contributions, summing to volatility.
    pub ctr: Vec<f64>,
    /// Signed factor Euler contributions to volatility.
    pub factor_ctr: Vec<f64>,
    /// Asset-specific contributions to volatility.
    pub specific_ctr: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct Stress {
    pub total: f64,
    /// Weighted asset returns. These sum to total.
    pub assets: Vec<f64>,
    /// Weighted factor and specific returns. Together these sum to total.
    pub factors: Vec<f64>,
    pub specific: Vec<f64>,
}

fn check(v: &[f64], n: usize) -> Result<()> {
    if v.len() != n || !v.iter().all(|a| a.is_finite()) {
        return Err(format!("expected {n} finite entries"));
    }
    Ok(())
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

fn add_multiple(y: &mut [f64], x: &[f64], a: f64) {
    for (v, u) in y.iter_mut().zip(x) {
        *v += a * u;
    }
}

// Pivoted Cholesky also handles a rank-deficient factor covariance.
// Each row returned is a column of the lower factor in original order.
fn square_root(mut a: Vec<Vec<f64>>) -> Result<Vec<Vec<f64>>> {
    let n = a.len();
    let scale = (0..n).map(|i| a[i][i]).fold(0., f64::max);
    let tol = 32. * n as f64 * f64::EPSILON * scale;
    for (i, row) in a.iter().enumerate() {
        if row[i] < 0. {
            return Err("negative factor variance".into());
        }
        for (j, v) in row[..i].iter().enumerate() {
            if (v - a[j][i]).abs() > tol {
                return Err("asymmetric covariance".into());
            }
        }
    }
    let mut root = Vec::new();
    for _ in 0..n {
        let p = (0..n).max_by(|&i, &j| a[i][i].total_cmp(&a[j][j])).unwrap();
        if a[p][p] <= tol {
            if a.iter().flatten().any(|v| v.abs() > tol) {
                return Err("indefinite covariance".into());
            }
            break;
        }
        let d = a[p][p].sqrt();
        let col: Vec<_> = a[p].iter().map(|v| v / d).collect();
        check(&col, n)?;
        for (i, row) in a.iter_mut().enumerate() {
            add_multiple(row, &col, -col[i]);
            row[p] = 0.;
        }
        a[p].fill(0.);
        root.push(col);
    }
    Ok(root)
}

impl Model {
    /// Rows are assets, columns are factors. Specific variance is diagonal.
    pub fn new(
        exposures: Vec<Vec<f64>>,
        covariance: Vec<Vec<f64>>,
        specific_variance: Vec<f64>,
    ) -> Result<Self> {
        let n = exposures.len();
        let k = covariance.len();
        check(&specific_variance, n)?;
        if n == 0 || specific_variance.iter().any(|v| *v < 0.) {
            return Err("need assets with nonnegative specific variances".into());
        }
        for row in exposures.iter().chain(&covariance) {
            check(row, k)?;
        }
        let root = square_root(covariance.clone())?;
        Ok(Self {
            x: exposures,
            covariance,
            specific: specific_variance,
            root,
        })
    }

    fn exposures(&self, w: &[f64]) -> Result<Vec<f64>> {
        check(w, self.x.len())?;
        let mut b = vec![0.; self.covariance.len()];
        for (row, &weight) in self.x.iter().zip(w) {
            add_multiple(&mut b, row, weight);
        }
        check(&b, b.len())?;
        Ok(b)
    }

    /// Accepts any finite holdings, including signed active weights.
    pub fn risk(&self, weights: &[f64]) -> Result<Risk> {
        let b = self.exposures(weights)?;
        let fb: Vec<_> = self.covariance.iter().map(|r| dot(r, &b)).collect();
        let quadratic = dot(&b, &fb);
        check(&[quadratic], 1)?;
        let factor_variance = quadratic.max(0.);
        let dw: Vec<_> = self
            .specific
            .iter()
            .zip(weights)
            .map(|(d, w)| d * w)
            .collect();
        let specific_variance = dot(weights, &dw);
        let variance = factor_variance + specific_variance;
        let volatility = variance.sqrt();
        check(&[volatility], 1)?;
        let scale = |x: f64| if volatility == 0. { 0. } else { x / volatility };
        let mctr: Vec<_> = self
            .x
            .iter()
            .zip(&dw)
            .map(|(row, d)| scale(dot(row, &fb) + d))
            .collect();
        let ctr: Vec<_> = weights.iter().zip(&mctr).map(|(w, m)| w * m).collect();
        let factor_ctr: Vec<_> = b.iter().zip(&fb).map(|(e, f)| scale(e * f)).collect();
        let specific_ctr: Vec<_> = weights.iter().zip(&dw).map(|(w, s)| scale(w * s)).collect();
        for v in [&mctr, &ctr, &factor_ctr, &specific_ctr] {
            check(v, v.len())?;
        }
        Ok(Risk {
            volatility,
            variance,
            factor_variance,
            specific_variance,
            exposures: b,
            mctr,
            ctr,
            factor_ctr,
            specific_ctr,
        })
    }

    /// Tracking error and its attribution on portfolio minus benchmark.
    pub fn active(&self, weights: &[f64], benchmark: &[f64]) -> Result<Risk> {
        check(benchmark, self.x.len())?;
        check(weights, self.x.len())?;
        self.risk(
            &weights
                .iter()
                .zip(benchmark)
                .map(|(w, b)| w - b)
                .collect::<Vec<_>>(),
        )
    }

    /// Linear P&L as a return. Supply active weights for relative stress.
    pub fn stress(&self, weights: &[f64], shocks: &[f64], residuals: &[f64]) -> Result<Stress> {
        let b = self.exposures(weights)?;
        check(shocks, b.len())?;
        check(residuals, self.x.len())?;
        let factors: Vec<_> = b.iter().zip(shocks).map(|(x, s)| x * s).collect();
        let specific: Vec<_> = weights.iter().zip(residuals).map(|(w, r)| w * r).collect();
        let assets: Vec<_> = self
            .x
            .iter()
            .zip(weights)
            .zip(residuals)
            .map(|((row, w), r)| w * (dot(row, shocks) + r))
            .collect();
        let total = assets.iter().sum();
        check(&[total], 1)?;
        check(&specific, weights.len())?;
        check(&factors, b.len())?;
        Ok(Stress {
            total,
            assets,
            factors,
            specific,
        })
    }

    /// Replay one scenario per historical date with today's frozen exposures and holdings.
    pub fn historical(
        &self,
        weights: &[f64],
        shocks: &[Vec<f64>],
        residuals: &[Vec<f64>],
    ) -> Result<Vec<Stress>> {
        if shocks.is_empty() || shocks.len() != residuals.len() {
            return Err("need matching nonempty factor and residual histories".into());
        }
        shocks
            .iter()
            .zip(residuals)
            .map(|(s, r)| self.stress(weights, s, r))
            .collect()
    }

    /// Maximize expected return subject to full investment, asset bounds
    /// and an ex ante tracking error cap. Requires a feasible benchmark
    /// and strictly positive specific variances. Pass zero lower bounds
    /// for long-only portfolios.
    pub fn optimize(
        &self,
        alpha: &[f64],
        benchmark: &[f64],
        lower: &[f64],
        upper: &[f64],
        te: f64,
    ) -> Result<Vec<f64>> {
        let n = self.x.len();
        for v in [alpha, benchmark, lower, upper] {
            check(v, n)?;
        }
        if !te.is_finite()
            || te < 0.
            || (benchmark.iter().sum::<f64>() - 1.).abs() > 1e-10
            || (0..n).any(|i| {
                lower[i] > benchmark[i] || upper[i] < benchmark[i] || self.specific[i] <= 0.
            })
        {
            return Err("need nonnegative TE, positive specific variances and a fully invested in-bounds benchmark".into());
        }
        if te == 0. {
            return Ok(benchmark.to_vec());
        }
        let mut order: Vec<_> = (0..n).collect();
        order.sort_by(|&i, &j| alpha[j].total_cmp(&alpha[i]));
        let spread = alpha[order[0]] - alpha[order[n - 1]];
        if spread == 0. {
            return Ok(benchmark.to_vec());
        }
        let scores: Vec<_> = alpha
            .iter()
            .map(|a| (a - alpha[order[n - 1]]) / spread)
            .collect();
        check(&scores, n)?;
        let lo: Vec<_> = lower.iter().zip(benchmark).map(|(l, b)| l - b).collect();
        let hi: Vec<_> = upper.iter().zip(benchmark).map(|(u, b)| u - b).collect();
        let mut lp = lo.clone();
        let mut remaining = -lo.iter().sum::<f64>();
        for &i in &order {
            let delta = remaining.min(hi[i] - lo[i]);
            lp[i] += delta;
            remaining -= delta;
        }
        let portfolio = |x: &[f64]| {
            x.iter()
                .zip(benchmark)
                .map(|(a, b)| a + b)
                .collect::<Vec<_>>()
        };
        if self.risk(&lp)?.volatility <= te {
            return Ok(portfolio(&lp));
        }
        let best = dot(&scores, &lp);
        // U U' = X F X'. Append the budget column to each row of U.
        let u: Vec<Vec<_>> = self
            .x
            .iter()
            .map(|row| self.root.iter().map(|c| dot(c, row)).chain([1.]).collect())
            .collect();
        let mut low = 0.;
        let mut high = self.specific.iter().copied().fold(0., f64::max);
        let mut bracketed = false;
        let mut solution = benchmark.to_vec();
        for _ in 0..256 {
            let t = if bracketed {
                low + (high - low) * 0.5
            } else {
                high
            };
            let x = solve_box(&u, &self.specific, &scores, &lo, &hi, t)?;
            let candidate = portfolio(&x);
            let risk = self.active(&candidate, benchmark)?.volatility;
            if risk > te {
                high = t;
                bracketed = true;
            } else {
                solution = candidate;
                if risk >= te * (1. - 1e-10) || best - dot(&scores, &x) <= 1e-13 * best.abs() {
                    return Ok(solution);
                }
                low = t;
                if !bracketed {
                    high *= 2.;
                }
            }
            if bracketed && high - low <= high * 1e-13 {
                if self.active(&solution, benchmark)?.volatility >= te * (1. - 1e-7) {
                    return Ok(solution);
                }
                break;
            }
        }
        Err("tracking error search did not converge".into())
    }
}

// Active-set solution of min 0.5 x'Vx - t alpha'x. Move along each
// feasible direction only to the first bound, releasing any bound with
// a wrong-sign KKT multiplier once the free solution is feasible.
fn solve_box(
    u: &[Vec<f64>],
    d: &[f64],
    a: &[f64],
    lo: &[f64],
    hi: &[f64],
    t: f64,
) -> Result<Vec<f64>> {
    let n = a.len();
    let k = u[0].len();
    let mut x = vec![0.; n];
    let mut fixed: Vec<_> = (0..n).map(|i| lo[i] == hi[i]).collect();
    for _ in 0..(10 * n + 50) {
        // Schur complement in factor exposures and the budget multiplier.
        let mut h = vec![vec![0.; k]; k];
        let mut rhs = vec![0.; k];
        for (j, row) in h.iter_mut().enumerate().take(k - 1) {
            row[j] = 1.;
        }
        for i in 0..n {
            if fixed[i] {
                add_multiple(&mut rhs, &u[i], x[i]);
            } else {
                for (j, row) in h.iter_mut().enumerate() {
                    add_multiple(&mut row[..=j], &u[i][..=j], u[i][j] / d[i]);
                }
                add_multiple(&mut rhs, &u[i], t * a[i] / d[i]);
            }
        }
        let y = cholesky(h, rhs)?;
        let mut step = 1.;
        let mut hit = None;
        let mut direction = vec![0.; n];
        // The last free weight is already determined by full investment.
        let last = fixed.iter().filter(|&&v| !v).count() == 1;
        for i in 0..n {
            if fixed[i] || last {
                continue;
            }
            let target = (t * a[i] - dot(&u[i], &y)) / d[i];
            direction[i] = target - x[i];
            let bound = if target < lo[i] {
                lo[i]
            } else if target > hi[i] {
                hi[i]
            } else {
                continue;
            };
            let ratio = (bound - x[i]) / direction[i];
            if ratio < step {
                step = ratio.max(0.);
                hit = Some((i, bound));
            }
        }
        add_multiple(&mut x, &direction, step);
        if let Some((i, bound)) = hit {
            fixed[i] = true;
            x[i] = bound;
            continue;
        }
        let mut worst = 1e-12 * t;
        let mut release = None;
        for i in 0..n {
            if fixed[i] && lo[i] != hi[i] {
                let gradient = d[i] * x[i] + dot(&u[i], &y) - t * a[i];
                let violation = if x[i] == lo[i] { -gradient } else { gradient };
                if violation > worst {
                    worst = violation;
                    release = Some(i);
                }
            }
        }
        if let Some(i) = release {
            fixed[i] = false;
        } else {
            check(&x, n)?;
            if x.iter().sum::<f64>().abs() > 1e-10
                || (0..n).any(|i| x[i] < lo[i] - 1e-12 || x[i] > hi[i] + 1e-12)
            {
                return Err("inaccurate constrained solution".into());
            }
            return Ok(x);
        }
    }
    Err("active set did not converge".into())
}

fn cholesky(mut h: Vec<Vec<f64>>, mut b: Vec<f64>) -> Result<Vec<f64>> {
    for i in 0..b.len() {
        for j in 0..=i {
            let v = h[i][j] - dot(&h[i][..j], &h[j][..j]);
            if j == i {
                if v <= 0. {
                    return Err("singular constrained system".into());
                }
                h[i][j] = v.sqrt();
            } else {
                h[i][j] = v / h[j][j];
            }
        }
        b[i] = (b[i] - dot(&h[i][..i], &b[..i])) / h[i][i];
    }
    for i in (0..b.len()).rev() {
        b[i] /= h[i][i];
        let scale = -b[i];
        add_multiple(&mut b[..i], &h[i][..i], scale);
    }
    check(&b, b.len())?;
    Ok(b)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn model() -> Model {
        Model::new(
            vec![vec![1., -0.2], vec![1.5, 1.], vec![0., -1.]],
            vec![vec![0.04, -0.01], vec![-0.01, 0.09]],
            vec![0.01, 0.02, 0.03],
        )
        .unwrap()
    }
    fn close(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-9, "{a} vs {b}");
    }

    #[test]
    fn euler_and_finite_difference() {
        let m = model();
        for i in 1..=100 {
            let z = i as f64 / 100.;
            let w = [z, -0.8, 0.7 - z];
            let r = m.risk(&w).unwrap();
            close(r.ctr.iter().sum(), r.volatility);
            close(
                r.factor_ctr.iter().chain(&r.specific_ctr).sum(),
                r.volatility,
            );
            close(
                r.factor_ctr.iter().sum::<f64>() * r.volatility,
                r.factor_variance,
            );
            close(
                r.specific_ctr.iter().sum::<f64>() * r.volatility,
                r.specific_variance,
            );
            for j in 0..w.len() {
                let mut v = w;
                v[j] += 1e-6;
                let high = m.risk(&v).unwrap().volatility;
                v[j] -= 2e-6;
                let low = m.risk(&v).unwrap().volatility;
                close((high - low) / 2e-6, r.mctr[j]);
            }
        }
    }

    #[test]
    fn active_and_zero_risk() {
        let m = model();
        let b = [0.4, 0.2, 0.4];
        let r = m.active(&b, &b).unwrap();
        assert_eq!(r.volatility, 0.);
        assert_eq!(r.mctr, [0.; 3]);
        let r = m.active(&[0.5, 0.2, 0.3], &b).unwrap();
        close(r.exposures[0], 0.1);
        close(r.exposures[1], 0.08);
        close(
            r.factor_variance,
            0.1 * 0.1 * 0.04 - 2. * 0.1 * 0.08 * 0.01 + 0.08 * 0.08 * 0.09,
        );
        close(r.specific_variance, 0.1 * 0.1 * 0.04);
    }

    #[test]
    fn replay_and_hypothetical() {
        let m = model();
        let w = [0.6, 0.3, 0.1];
        let f = vec![-0.1, 0.05];
        let e = vec![0., 0.02, 0.];
        let h = m
            .historical(&w, &[f.clone(), vec![0.; 2]], &[e.clone(), vec![0.; 3]])
            .unwrap();
        let s = m.stress(&w, &f, &e).unwrap();
        close(h[0].total, s.total);
        close(h[1].total, 0.);
        close(s.total, -0.11 * 0.6 - 0.08 * 0.3 - 0.05 * 0.1);
        close(s.factors.iter().chain(&s.specific).sum(), s.total);
        close(s.assets[1], -0.08 * 0.3);
        assert!(m.historical(&w, &[f], &[]).is_err());
        assert!(m.stress(&w, &[0.], &e).is_err());
    }

    #[test]
    fn analytical_frontier_and_box_limit() {
        let m = Model::new(
            vec![vec![1.], vec![-1.]],
            vec![vec![0.04]],
            vec![0.05, 0.04],
        )
        .unwrap();
        let b = [0.4, 0.6];
        // TE of [x,-x] equals sqrt(4*0.04+0.05+0.04)*abs(x).
        for cap in [0., 1e-8, 0.005, 0.05, 0.075, 0.2] {
            let w = m
                .optimize(&[0.09, 0.03], &b, &[0., 0.45], &[1.; 2], cap)
                .unwrap();
            close(w[0], 0.4 + (2. * cap).min(0.15));
            close(w[0] + w[1], 1.);
            assert!(m.active(&w, &b).unwrap().volatility <= cap + 1e-15);
        }
    }

    #[test]
    fn grid_dominance_with_bounds_and_ties() {
        let m = model();
        let b = [0.3, 0.4, 0.3];
        for alpha in [
            [1., 0., 0.],
            [1., 0., 1.],
            [0.8, 0., 1.],
            [0.01, 0.06, 0.02],
            [-2., -3., -1.],
        ] {
            for cap in [0.01, 0.04, 0.08, 0.13, 0.22, 0.45] {
                let w = m
                    .optimize(&alpha, &b, &[0.1, 0., 0.], &[0.4, 0.7, 1.], cap)
                    .unwrap();
                close(w.iter().sum(), 1.);
                assert!(m.active(&w, &b).unwrap().volatility <= cap + 1e-12);
                assert!(
                    w[0] >= 0.1 - 1e-12
                        && w[0] <= 0.4 + 1e-12
                        && w[1] >= -1e-12
                        && w[1] <= 0.7 + 1e-12
                        && w[2] >= -1e-12
                );
                for i in 10..=40 {
                    for j in 0..=70.min(100 - i) {
                        let x = [
                            i as f64 / 100.,
                            j as f64 / 100.,
                            (100 - i - j) as f64 / 100.,
                        ];
                        if m.active(&x, &b).unwrap().volatility <= cap {
                            assert!(dot(&alpha, &w) + 1e-9 >= dot(&alpha, &x));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn fixed_assets_and_rank_deficiency() {
        let m = Model::new(
            vec![vec![1., 1.]; 3],
            vec![vec![1., 2.], vec![2., 4.]],
            vec![0.5; 3],
        )
        .unwrap();
        let w = m
            .optimize(
                &[1., 2., 3.],
                &[0.5, 0.5, 0.],
                &[0.5, 0., 0.],
                &[0.5, 1., 1.],
                0.1,
            )
            .unwrap();
        close(w[0], 0.5);
        close(w[1], 0.4);
        close(w[2], 0.1);
    }

    #[test]
    fn invalid_inputs() {
        for f in [
            vec![vec![1., 2.], vec![2., 1.]],
            vec![vec![1., 2.], vec![1., 4.]],
            vec![vec![0., 0.1], vec![0.1, 0.]],
            vec![vec![1., 1.], vec![1.]],
        ] {
            assert!(Model::new(vec![vec![0., 0.]], f, vec![1.]).is_err());
        }
        let m = model();
        assert!(m.risk(&[0., f64::NAN, 1.]).is_err());
        assert!(m.active(&[1.; 4], &[1.; 3]).is_err());
        assert!(m
            .optimize(&[1.; 3], &[0.; 3], &[0.; 3], &[1.; 3], 1.)
            .is_err());
        assert!(m
            .optimize(&[1.; 3], &[1., 0., 0.], &[0.; 3], &[1.; 3], -1.)
            .is_err());
    }
    #[test]
    fn recovers_kkt_portfolios() {
        // Construct a known optimizer: alpha = Vx + budget multiplier
        // plus a positive upper-bound and negative lower-bound multiplier.
        let b = [0.2; 5];
        let x = [0.05, -0.08, 0.04, -0.01, 0.];
        let d = [0.01, 0.02, 0.015, 0.04, 0.03];
        for i in 1..=20 {
            let z = i as f64 / 10.;
            let f = [z, -0.75, 1.25, -0.5, 0.2];
            let m = Model::new(
                f.iter().map(|&v| vec![v]).collect(),
                vec![vec![0.03]],
                d.to_vec(),
            )
            .unwrap();
            let e = dot(&f, &x);
            let mut alpha: Vec<_> = (0..5)
                .map(|j| 0.03 * e * f[j] + d[j] * x[j] + 0.05)
                .collect();
            alpha[0] += 0.1;
            alpha[1] -= 0.1;
            let cap = (0.03 * e * e + (0..5).map(|j| x[j] * x[j] * d[j]).sum::<f64>()).sqrt();
            let w = m
                .optimize(
                    &alpha,
                    &b,
                    &[0., 0.12, 0., 0., 0.],
                    &[0.25, 1., 1., 1., 1.],
                    cap,
                )
                .unwrap();
            for j in 0..5 {
                close(w[j], b[j] + x[j]);
            }
        }
    }
}
