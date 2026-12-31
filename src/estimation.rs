//! Cross-sectional factor estimation and single-period risk forecasts.
//! Histories are time-major. No implicit annualization or missing-value imputation.
use crate::Result;

pub type Matrix = Vec<Vec<f64>>;

fn finite(a: &[f64]) -> bool {
    a.iter().all(|v| v.is_finite())
}
fn width(a: &[Vec<f64>]) -> Result<usize> {
    let n = a.first().map_or(0, Vec::len);
    if n == 0 || a.iter().any(|r| r.len() != n || !finite(r)) {
        return Err("expected a finite nonempty rectangular matrix".into());
    }
    Ok(n)
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Market intercept, country indicators, industry indicators, then caller-scaled styles.
/// Categories must be contiguous and zero-based. Supply an empty style row per
/// asset if there are no styles. The two output constraints set each block's
/// capitalization-weighted factor return to zero.
pub fn exposures(
    countries: &[usize],
    industries: &[usize],
    styles: &[Vec<f64>],
    caps: &[f64],
) -> Result<(Matrix, Matrix)> {
    let n = caps.len();
    if n == 0
        || countries.len() != n
        || industries.len() != n
        || styles.len() != n
        || !finite(caps)
        || caps.iter().any(|c| *c <= 0.)
        || styles
            .iter()
            .any(|s| s.len() != styles[0].len() || !finite(s))
        || countries.iter().chain(industries).any(|&id| id >= n)
    {
        return Err("invalid cross-section dimensions, caps, categories or styles".into());
    }
    let nc = 1 + countries.iter().max().unwrap();
    let ni = 1 + industries.iter().max().unwrap();
    let p = 1 + nc + ni + styles[0].len();
    let total: f64 = caps.iter().sum();
    let mut c = vec![vec![0.; p]; 2];
    let mut x = vec![vec![0.; p]; n];
    for (i, row) in x.iter_mut().enumerate() {
        row[0] = 1.;
        let country = 1 + countries[i];
        let industry = 1 + nc + industries[i];
        row[country] = 1.;
        row[industry] = 1.;
        row[1 + nc + ni..].copy_from_slice(&styles[i]);
        c[0][country] += caps[i] / total;
        c[1][industry] += caps[i] / total;
    }
    if c[0][1..=nc].contains(&0.) || c[1][1 + nc..=nc + ni].contains(&0.) {
        return Err("missing category or unrepresentable capitalization share".into());
    }
    Ok((x, c))
}

#[derive(Clone, Debug)]
pub struct Fit {
    pub factors: Vec<f64>,
    pub residuals: Vec<f64>,
}

fn reflect(v: &[f64], target: &mut [f64]) {
    let m = 2. * dot(v, target);
    for (y, x) in target.iter_mut().zip(v) {
        *y -= m * x;
    }
}

// Pivoted Householder QR on column vectors. A separate list of reflectors
// lets the constraint QR rotate exposures without forming an asset-sized Q.
fn qr(
    cols: &mut [Vec<f64>],
    rhs: &mut [f64],
    design_scale: Option<f64>,
) -> Result<(Matrix, Vec<usize>)> {
    let n = rhs.len();
    let mut perm: Vec<_> = (0..cols.len()).collect();
    let mut vectors = Vec::new();
    let mut threshold = 0.;
    for j in 0..cols.len() {
        let (pivot, norm2) = (j..cols.len())
            .map(|k| {
                let a = &cols[k][j..];
                (k, dot(a, a))
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        let norm = norm2.sqrt();
        if j == 0 {
            threshold = norm.max(design_scale.unwrap_or(0.)) * f64::EPSILON * n as f64;
        }
        if !norm.is_finite() || norm <= threshold {
            return Err("rank deficient or ill-scaled regression or constraints".into());
        }
        cols.swap(j, pivot);
        perm.swap(j, pivot);
        let mut v = cols[j][j..].to_vec();
        v[0] += norm.copysign(v[0]);
        let scale = dot(&v, &v).sqrt();
        if !scale.is_finite() || scale == 0. {
            return Err("ill-scaled Householder vector".into());
        }
        for x in &mut v {
            *x /= scale;
        }
        for col in &mut cols[j..] {
            reflect(&v, &mut col[j..]);
        }
        reflect(&v, &mut rhs[j..]);
        if design_scale.is_none() {
            vectors.push(v);
        }
    }
    Ok((vectors, perm))
}

/// Minimize sum_i weights[i] * residual[i]^2 subject to C factors = 0.
/// Weights are objective coefficients (e.g. square roots of capitalizations).
/// Use an empty slice for an unconstrained regression.
pub fn wls(
    x: &[Vec<f64>],
    returns: &[f64],
    weights: &[f64],
    constraints: &[Vec<f64>],
) -> Result<Fit> {
    let p = width(x)?;
    let n = x.len();
    let m = constraints.len();
    if returns.len() != n
        || weights.len() != n
        || !finite(returns)
        || !finite(weights)
        || weights.iter().any(|w| *w <= 0.)
        || m >= p
        || p - m > n
        || constraints.iter().any(|row| row.len() != p || !finite(row))
    {
        return Err("invalid regression dimensions, observations, constraints or weights".into());
    }
    let (basis, _) = qr(&mut constraints.to_vec(), &mut vec![0.; p], None)?;
    let mut cols = vec![vec![0.; n]; p - m];
    let mut y = returns.to_vec();
    let mut design_scale = 0_f64;
    let mut r = vec![0.; p];
    for (i, row) in x.iter().enumerate() {
        r.copy_from_slice(row);
        for (j, v) in basis.iter().enumerate() {
            reflect(v, &mut r[j..]);
        }
        let scale = weights[i].sqrt();
        // Guard against a design lying wholly in the constraint row space.
        for value in &r[..m] {
            design_scale = design_scale.max(value.abs() * scale);
        }
        for (col, &value) in cols.iter_mut().zip(&r[m..]) {
            col[i] = value * scale;
        }
        y[i] *= scale;
    }
    let (_, perm) = qr(&mut cols, &mut y, Some(design_scale))?;
    let mut factors = vec![0.; p];
    for j in (0..cols.len()).rev() {
        let value = y[j] / cols[j][j];
        factors[m + perm[j]] = value;
        for (r, a) in y[..j].iter_mut().zip(&cols[j]) {
            *r -= a * value;
        }
    }
    for (j, v) in basis.iter().enumerate().rev() {
        reflect(v, &mut factors[j..]);
    }
    let residuals: Vec<_> = x
        .iter()
        .zip(returns)
        .map(|(r, y)| y - dot(r, &factors))
        .collect();
    if !finite(&factors) || !finite(&residuals) {
        return Err("regression overflow".into());
    }
    Ok(Fit { factors, residuals })
}

fn centered(a: &[Vec<f64>]) -> Result<Matrix> {
    let p = width(a)?;
    if a.len() < 2 {
        return Err("at least two dates required".into());
    }
    let mut means = vec![0.; p];
    for (t, row) in a.iter().enumerate() {
        for (m, x) in means.iter_mut().zip(row) {
            *m += (x - *m) / (t + 1) as f64;
        }
    }
    Ok(a.iter()
        .map(|r| r.iter().zip(&means).map(|(x, m)| x - m).collect())
        .collect())
}

fn add_outer(a: &mut [Vec<f64>], x: &[f64]) {
    for (i, row) in a.iter_mut().enumerate() {
        for (v, y) in row[..=i].iter_mut().zip(x) {
            *v += x[i] * y;
        }
    }
}
fn symmetric_mean(mut a: Matrix, den: f64) -> Result<Matrix> {
    for i in 0..a.len() {
        let (prev, rest) = a.split_at_mut(i);
        let row = &mut rest[0];
        row[i] /= den;
        for (other, cell) in prev.iter_mut().zip(row) {
            *cell /= den;
            other[i] = *cell;
        }
    }
    width(&a)?;
    Ok(a)
}

/// Demeaned Newey-West long-run covariance, denominator T at every lag.
/// Outer products of zero-padded rolling sums yield Bartlett weights
/// 1 - lag / (lags + 1), preserving positive semidefiniteness.
pub fn newey_west(history: &[Vec<f64>], lags: usize) -> Result<Matrix> {
    let a = centered(history)?;
    let n = a.len();
    if lags >= n {
        return Err("lags must be less than history length".into());
    }
    let p = a[0].len();
    let mut out = vec![vec![0.; p]; p];
    let mut sum = vec![0.; p];
    for t in 0..n + lags {
        if t > lags {
            for (v, x) in sum.iter_mut().zip(&a[t - lags - 1]) {
                *v -= x;
            }
        }
        if t < n {
            for (v, x) in sum.iter_mut().zip(&a[t]) {
                *v += x;
            }
        }
        add_outer(&mut out, &sum);
    }
    symmetric_mean(out, n as f64 * (lags + 1) as f64)
}

/// Empirical Bayes posterior means under an inverse-gamma prior with
/// shape 1 + prior_df/2 and mean equal to the group mean sample variance.
/// Zero prior weight returns the ordinary unbiased sample variances.
pub fn specific_variances(
    residuals: &[Vec<f64>],
    groups: &[usize],
    prior_df: f64,
) -> Result<Vec<f64>> {
    let a = centered(residuals)?;
    if groups.len() != a[0].len() || !prior_df.is_finite() || prior_df < 0. {
        return Err("invalid group count or prior weight".into());
    }
    let df = (a.len() - 1) as f64;
    let mut raw = vec![0.; groups.len()];
    for row in a {
        for (s, x) in raw.iter_mut().zip(row) {
            *s += x * x / df;
        }
    }
    let mut pools = std::collections::BTreeMap::new();
    for (&g, &v) in groups.iter().zip(&raw) {
        let (total, count) = pools.entry(g).or_insert((0., 0.));
        *total += v;
        *count += 1.;
    }
    for (&g, v) in groups.iter().zip(&mut raw) {
        let (total, count) = pools[&g];
        *v = (df / (df + prior_df)) * *v + (prior_df / (df + prior_df)) * (total / count);
    }
    if !finite(&raw) {
        return Err("specific risk overflow".into());
    }
    Ok(raw)
}

// Cyclic Jacobi for real symmetric matrices. Eigenvectors are stored as rows.
fn eigen(mut a: Matrix) -> Result<(Vec<f64>, Matrix)> {
    let n = width(&a)?;
    if n != a.len() {
        return Err("expected a square covariance matrix".into());
    }
    let scale = a.iter().flatten().map(|x| x.abs()).fold(0., f64::max);
    let mut v = vec![vec![0.; n]; n];
    for i in 0..n {
        v[i][i] = 1.;
        for (j, row) in a[..i].iter().enumerate() {
            if (a[i][j] - row[i]).abs() > scale * 64. * f64::EPSILON {
                return Err("asymmetric covariance".into());
            }
        }
    }
    for _ in 0..64 {
        let mut changed = false;
        for i in 0..n {
            for j in i + 1..n {
                let b = a[i][j];
                if b.abs() <= scale * f64::EPSILON {
                    continue;
                }
                changed = true;
                let delta = 0.5 * (a[j][j] - a[i][i]);
                let t = b / (delta + b.hypot(delta).copysign(delta));
                let c = 1. / (1. + t * t).sqrt();
                let s = c * t;
                a[i][i] -= t * b;
                a[j][j] += t * b;
                a[i][j] = 0.;
                a[j][i] = 0.;
                for k in 0..n {
                    let (x, y) = (v[i][k], v[j][k]);
                    v[i][k] = c * x - s * y;
                    v[j][k] = s * x + c * y;
                    if k != i && k != j {
                        let (x, y) = (a[i][k], a[j][k]);
                        a[i][k] = c * x - s * y;
                        a[j][k] = s * x + c * y;
                        a[k][i] = a[i][k];
                        a[k][j] = a[j][k];
                    }
                }
            }
        }
        if !changed {
            let mut order: Vec<_> = (0..n).collect();
            order.sort_by(|&i, &j| a[j][j].total_cmp(&a[i][i]));
            let d: Vec<_> = order.iter().map(|&i| a[i][i]).collect();
            if !finite(&d) || d[n - 1] < -scale * f64::EPSILON * 64. * n as f64 {
                return Err("covariance must be positive semidefinite".into());
            }
            return Ok((
                d,
                order.iter().map(|&i| std::mem::take(&mut v[i])).collect(),
            ));
        }
    }
    Err("Jacobi eigenproblem did not converge".into())
}

struct Draws(u64);
impl Draws {
    // SplitMix64, open unit interval, Box-Muller normals.
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        (((z ^ (z >> 31)) >> 12) as f64 + 0.5) / (1u64 << 52) as f64
    }
    fn normal(&mut self) -> f64 {
        (-2. * self.uniform().ln()).sqrt() * (std::f64::consts::TAU * self.uniform()).cos()
    }
    // Marsaglia-Tsang gamma draw, df >= 3.
    fn chi(&mut self, df: usize) -> f64 {
        let d = df as f64 * 0.5 - 1. / 3.;
        let c = 1. / (9. * d).sqrt();
        loop {
            let x = self.normal();
            let v = (1. + c * x).powi(3);
            if v > 0. && self.uniform().ln() < 0.5 * x * x + d * (1. - v + v.ln()) {
                return (2. * d * v).sqrt();
            }
        }
    }
    // Exact Gaussian sample covariance in the population eigenbasis via
    // Bartlett's triangular factorization of the Wishart distribution.
    fn sample_cov(&mut self, d: &[f64], df: usize) -> Result<Matrix> {
        let mut a = vec![vec![0.; d.len()]; d.len()];
        let mut col = vec![0.; d.len()];
        for i in 0..d.len() {
            col[i] = self.chi(df - i) * d[i].sqrt();
            for j in i + 1..d.len() {
                col[j] = self.normal() * d[j].sqrt();
            }
            for j in i..d.len() {
                for k in i..=j {
                    a[j][k] += col[j] * col[k];
                }
            }
        }
        symmetric_mean(a, df as f64)
    }
}

/// Menchero-style Monte Carlo eigenfactor risk adjustment. For each sorted
/// sample eigenvector, estimate the mean population/sample variance ratio.
/// Interpolate the square root of that ratio from unity by strength in [0,1].
/// Equal population eigenvalues share a correction. Numerical null modes
/// stay zero. Require observations > effective rank + 2 for finite inverse
/// Wishart moments. This Gaussian model does not infer a HAC effective sample size.
pub fn eigen_adjust(
    cov: &[Vec<f64>],
    observations: usize,
    simulations: usize,
    strength: f64,
    seed: u64,
) -> Result<Matrix> {
    let (mut d, v) = eigen(cov.to_vec())?;
    let n = d.len();
    let tol = d[0].abs() * 64. * f64::EPSILON * n as f64;
    d.retain(|&value| value > tol);
    let rank = d.len();
    if observations <= rank + 2 || simulations == 0 || !(0.0..=1.0).contains(&strength) {
        return Err("invalid simulation dimensions or adjustment strength".into());
    }
    if rank == 0 || strength == 0. {
        return Ok(cov.to_vec());
    }
    let mut ratios = vec![0.; rank];
    let mut rng = Draws(seed);
    for _ in 0..simulations {
        let (sample, axes) = eigen(rng.sample_cov(&d, observations - 1)?)?;
        for i in 0..rank {
            if sample[i] <= 0. {
                return Err("singular simulated covariance".into());
            }
            let truth: f64 = axes[i].iter().zip(&d).map(|(u, x)| u * u * x).sum();
            ratios[i] += truth / sample[i];
        }
    }
    let mut out = vec![vec![0.; n]; n];
    let mut first = 0;
    while first < rank {
        let mut end = first + 1;
        while end < rank && d[first] - d[end] <= tol {
            end += 1;
        }
        let mean =
            ratios[first..end].iter().sum::<f64>() / ((end - first) as f64 * simulations as f64);
        let scale = 1. + strength * (mean.sqrt() - 1.);
        for i in first..end {
            let axis: Vec<_> = v[i].iter().map(|u| u * d[i].sqrt() * scale).collect();
            add_outer(&mut out, &axis);
        }
        first = end;
    }
    symmetric_mean(out, 1.)
}

/// Ledoit-Wolf shrinkage to a scaled identity, centered ML covariance (1/T).
pub fn ledoit_wolf(history: &[Vec<f64>]) -> Result<(Matrix, f64)> {
    let p = width(history)?;
    if history.len() < 2 {
        return Err("need two observations".into());
    }
    let n = history.len() as f64;
    let mut cov = newey_west(history, 0)?;
    let mu = cov.iter().enumerate().map(|(j, r)| r[j]).sum::<f64>() / p as f64;
    let fourth = centered(history)?
        .iter()
        .map(|x| dot(x, x).powi(2))
        .sum::<f64>()
        / n;
    let norm = cov.iter().map(|x| dot(x, x)).sum::<f64>();
    let distance = norm - p as f64 * mu * mu;
    let alpha = if distance <= 0. {
        0.
    } else {
        ((fourth - norm) / n / distance).clamp(0., 1.)
    };
    for (j, row) in cov.iter_mut().enumerate() {
        for x in row.iter_mut() {
            *x *= 1. - alpha;
        }
        row[j] += mu * alpha;
    }
    width(&cov)?;
    Ok((cov, alpha))
}

/// Normalized exponential weights, weighted mean, population denominator.
pub fn ewma(history: &[Vec<f64>], half_life: f64) -> Result<Matrix> {
    let p = width(history)?;
    if history.len() < 2 || !half_life.is_finite() || half_life <= 0. {
        return Err("need two observations and positive finite half-life".into());
    }
    let mut cov = vec![vec![0.; p]; p];
    let mut mean = vec![0.; p];
    let mut delta = vec![0.; p];
    let mut mass = 0.0_f64;
    let decay = (-1. / half_life).exp2();
    let mut weight = 1.;
    for row in history.iter().rev() {
        let next = mass + weight;
        let scale = (weight * mass / next).sqrt();
        for j in 0..p {
            let diff = row[j] - mean[j];
            delta[j] = scale * diff;
            mean[j] += weight / next * diff;
        }
        add_outer(&mut cov, &delta);
        mass = next;
        weight *= decay;
    }
    symmetric_mean(cov, mass)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn close(a: f64, b: f64) {
        assert!((a - b).abs() <= 2e-11 * (1. + b.abs()), "{a} != {b}");
    }
    #[test]
    fn country_industry_neutrality_and_style_recovery() {
        let countries = [0, 0, 0, 0, 1, 1, 1, 1];
        let industries = [0, 0, 1, 1, 0, 0, 1, 1];
        let styles: Matrix = (0..8)
            .map(|i| vec![if i % 2 == 0 { -1. } else { 1. }])
            .collect();
        let caps = [1., 1., 2., 2., 3., 3., 4., 4.];
        let (x, c) = exposures(&countries, &industries, &styles, &caps).unwrap();
        let expected = [0.012, 0.007, -0.003, 0.006, -0.004, -0.031];
        let y: Vec<_> = x.iter().map(|row| dot(row, &expected)).collect();
        let fit = wls(&x, &y, &caps.map(f64::sqrt), &c).unwrap();
        for (b, t) in fit.factors.iter().zip(expected) {
            close(*b, t);
        }
        for row in c {
            close(dot(&row, &fit.factors), 0.);
        }
        for r in fit.residuals {
            close(r, 0.);
        }
        assert!(wls(&x, &y, &caps, &[]).is_err());
    }
    #[test]
    fn weighted_normal_equations_and_scale_invariance() {
        let mut rng = Draws(97);
        for p in 1..9 {
            let x: Matrix = (0..32)
                .map(|_| (0..p).map(|_| rng.normal()).collect())
                .collect();
            let y: Vec<_> = (0..32).map(|_| rng.normal()).collect();
            let w: Vec<_> = (0..32).map(|_| rng.uniform() + 0.01).collect();
            let fit = wls(&x, &y, &w, &[]).unwrap();
            let scaled: Vec<_> = w.iter().map(|k| 1e-8 * k).collect();
            let second = wls(&x, &y, &scaled, &[]).unwrap();
            for (j, &value) in fit.factors.iter().enumerate() {
                close(second.factors[j], value);
                close((0..32).map(|i| x[i][j] * fit.residuals[i] * w[i]).sum(), 0.);
            }
        }
    }
    #[test]
    fn hac_matches_full_double_sum() {
        let mut rng = Draws(4);
        let a: Matrix = (0..19)
            .map(|_| vec![rng.normal(), rng.normal(), rng.normal()])
            .collect();
        let n = a.len();
        let means: Vec<_> = (0..3)
            .map(|i| a.iter().map(|row| row[i]).sum::<f64>() / n as f64)
            .collect();
        for l in 0..n {
            let out = newey_west(&a, l).unwrap();
            for i in 0..3 {
                for j in 0..3 {
                    let mut expected = 0.;
                    for t in 0..n {
                        for u in 0..n {
                            let weight = (1. - t.abs_diff(u) as f64 / (l + 1) as f64).max(0.);
                            expected += weight * (a[t][i] - means[i]) * (a[u][j] - means[j]);
                        }
                    }
                    close(out[i][j], expected / n as f64);
                    assert_eq!(out[i][j], out[j][i]);
                }
            }
        }
    }
    #[test]
    fn specific_risk_preserves_each_group_mean() {
        let r = [vec![0., -2., 1.], vec![1., 0., 4.], vec![2., 2., 7.]];
        let groups = [2, 2, 9];
        assert_eq!(
            specific_variances(&r, &groups, 0.).unwrap(),
            vec![1., 4., 9.]
        );
        assert_eq!(
            specific_variances(&r, &groups, 2.).unwrap(),
            vec![1.75, 3.25, 9.]
        );
    }
    #[test]
    fn jacobi_reconstructs_covariance() {
        let mut rng = Draws(84);
        for p in 1..=10 {
            let d: Vec<_> = (1..=p).map(|x| x as f64).collect();
            let a = rng.sample_cov(&d, 32).unwrap();
            let (values, v) = eigen(a.clone()).unwrap();
            for (i, row) in a.iter().enumerate() {
                for (j, value) in row.iter().enumerate() {
                    close((0..p).map(|k| values[k] * v[k][i] * v[k][j]).sum(), *value);
                    close(dot(&v[i], &v[j]), if i == j { 1. } else { 0. });
                }
            }
        }
    }
    #[test]
    fn gaussian_bias_matches_inverse_chi_square_moment() {
        // For one mode the expected ratio is df/(df-2), with df=T-1.
        let cov = [vec![1.]];
        let adjusted = eigen_adjust(&cov, 13, 30000, 1., 71).unwrap();
        assert!((adjusted[0][0] - 12. / 10.).abs() < 0.02);
    }
    #[test]
    fn eigen_adjustment_preserves_nullspace_and_ties() {
        let cov = [vec![1., -1., 0.], vec![-1., 1., 0.], vec![0., 0., 2.]];
        let a = eigen_adjust(&cov, 29, 60, 1., 3).unwrap();
        assert_eq!(a, eigen_adjust(&cov, 29, 60, 1., 3).unwrap());
        assert_eq!(cov.to_vec(), eigen_adjust(&cov, 29, 60, 0., 3).unwrap());
        for row in &a {
            close(row[0] + row[1], 0.);
        }
        close(a[0][0] * 2., a[2][2]);
        assert!(a[2][2] > 0.);
    }
    #[test]
    fn malformed_inputs_fail() {
        assert!(wls(&[vec![1., 1.]], &[1.], &[1.], &[vec![1., 1.]]).is_err());
        assert!(exposures(&[1], &[0], &[vec![]], &[1.]).is_err());
        assert!(exposures(&[0, 2, 2], &[0, 0, 0], &vec![vec![]; 3], &[1.; 3]).is_err());
        assert!(wls(&[vec![1.]], &[1.], &[-1.], &[]).is_err());
        assert!(wls(&[vec![1., 1.]], &[1.], &[1.], &[vec![0., 0.]]).is_err());
        assert!(newey_west(&[vec![1.], vec![2.]], 2).is_err());
        assert!(newey_west(&[vec![], vec![0.]], 1).is_err());
        assert!(specific_variances(&[vec![f64::NAN], vec![2.]], &[0], 2.).is_err());
        assert!(eigen_adjust(&[vec![1., 2.], vec![2., 1.]], 10, 1, 1., 0).is_err());
        assert!(eigen_adjust(&[vec![1., 0.], vec![2., 1.]], 10, 1, 1., 0).is_err());
        assert!(eigen_adjust(&[vec![1.]], 3, 1, 1., 0).is_err());
    }
}
