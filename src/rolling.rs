//! Fixed-width, allocation-free rolling regression and active risk kernels.
use crate::Result;

/// Factor returns, asset excess returns and beginning-of-month active weights.
#[derive(Clone, Copy)]
pub struct Observation<const K: usize, const N: usize> {
    pub factors: [f64; K],
    pub excess: [f64; N],
    pub active: [f64; N],
}

#[derive(Clone, Copy)]
pub struct Forecast<const K: usize, const N: usize> {
    pub covariance: [[f64; K]; K],
    pub te: f64,
    pub factor_variance: f64,
    pub specific_variance: f64,
    pub mctr: [f64; N],
    pub actr: [f64; N],
    pub factor_ctr: [f64; K],
}

impl<const K: usize, const N: usize> Default for Forecast<K, N> {
    fn default() -> Self {
        Self {
            covariance: [[0.; K]; K],
            te: 0.,
            factor_variance: 0.,
            specific_variance: 0.,
            mctr: [0.; N],
            actr: [0.; N],
            factor_ctr: [0.; K],
        }
    }
}

struct Moments<const K: usize, const N: usize> {
    f: [f64; K],
    y: [f64; N],
    yy: [f64; N],
    ff: [[f64; K]; K],
    fy: [[f64; N]; K],
}

#[inline]
fn add<const N: usize>(out: &mut [f64; N], row: &[f64; N], scale: f64) {
    for i in 0..N {
        out[i] = row[i].mul_add(scale, out[i]);
    }
}

#[inline]
fn dot<const N: usize>(x: &[f64; N], y: &[f64; N]) -> f64 {
    let mut s = [0.; 4];
    for (a, b) in x.as_chunks::<4>().0.iter().zip(y.as_chunks::<4>().0) {
        for i in 0..4 {
            s[i] = a[i].mul_add(b[i], s[i]);
        }
    }
    let mut total = (s[0] + s[1]) + (s[2] + s[3]);
    for i in N / 4 * 4..N {
        total = x[i].mul_add(y[i], total);
    }
    total
}

impl<const K: usize, const N: usize> Moments<K, N> {
    fn update(&mut self, row: &Observation<K, N>, sign: f64) {
        add(&mut self.f, &row.factors, sign);
        add(&mut self.y, &row.excess, sign);
        for (i, y) in row.excess.iter().enumerate() {
            self.yy[i] += sign * y * y;
        }
        for (k, &x) in row.factors.iter().enumerate() {
            add(&mut self.ff[k], &row.factors, x * sign);
            add(&mut self.fy[k], &row.excess, x * sign);
        }
    }

    fn predict(&self, h: &[f64; N], n: f64, out: &mut Forecast<K, N>) -> Result<()> {
        let mut beta = self.fy;
        let mut l = self.ff;
        let mut residual = self.yy;
        for (v, y) in residual.iter_mut().zip(self.y) {
            *v -= y * y / n;
        }
        // Centering fits an intercept. Solve all asset columns in one L1-sized panel.
        for i in 0..K {
            add(&mut l[i], &self.f, -self.f[i] / n);
            for (c, x) in out.covariance[i].iter_mut().zip(l[i]) {
                *c = x / (n - 1.);
            }
            add(&mut beta[i], &self.y, -self.f[i] / n);
            let (prior, current) = beta.split_at_mut(i);
            for (j, b) in prior.iter().enumerate() {
                let mut v = l[i][j];
                for (a, b) in l[i][..j].iter().zip(l[j].iter()) {
                    v -= a * b;
                }
                l[i][j] = v * l[j][j];
                add(&mut current[0], b, -l[i][j]);
                l[i][i] -= l[i][j] * l[i][j];
            }
            if !l[i][i].is_finite()
                || l[i][i] <= (n + 2. * 63.) * f64::EPSILON * self.ff[i][i].abs()
            {
                return Err("singular or nonfinite factor window".into());
            }
            l[i][i] = 1. / l[i][i].sqrt();
            for (v, b) in residual.iter_mut().zip(&mut current[0]) {
                *b *= l[i][i];
                *v -= *b * *b;
            }
        }
        let mut exposure = [0.; K];
        for i in (0..K).rev() {
            let (head, tail) = beta.split_at_mut(i + 1);
            let row = &mut head[i];
            for (other, tri) in tail.iter().zip(&l[i + 1..]) {
                add(row, other, -tri[i]);
            }
            for b in row.iter_mut() {
                *b *= l[i][i];
            }
            exposure[i] = dot(row, h);
        }
        let df = n - K as f64 - 1.;
        for i in 0..N {
            if !residual[i].is_finite() || residual[i] < -1e-12 * self.yy[i].abs() {
                return Err("unstable regression residual".into());
            }
            out.mctr[i] = residual[i].max(0.) / df * h[i];
        }
        out.specific_variance = dot(&out.mctr, h);
        for k in 0..K {
            let fb = dot(&out.covariance[k], &exposure);
            out.factor_ctr[k] = exposure[k] * fb;
            add(&mut out.mctr, &beta[k], fb);
        }
        out.factor_variance = out.factor_ctr.iter().sum();
        out.te = (out.factor_variance + out.specific_variance).sqrt();
        if !out.te.is_finite() {
            return Err("nonfinite risk".into());
        }
        let scale = if out.te > 0. { 1. / out.te } else { 0. };
        for ((m, a), w) in out.mctr.iter_mut().zip(&mut out.actr).zip(h) {
            *m *= scale;
            *a = *m * w;
        }
        for c in &mut out.factor_ctr {
            *c *= scale;
        }
        Ok(())
    }
}

/// Predict at t using only [t-window, t). Sample covariance, diagonal OLS
/// residual variances, per-period risk. Supply well-conditioned factor returns.
/// Rebase every 64 forecasts to bound drift in the sliding cross-products.
pub fn rolling_risk<const K: usize, const N: usize>(
    rows: &[Observation<K, N>],
    window: usize,
    out: &mut [Forecast<K, N>],
) -> Result<()> {
    if K == 0
        || N == 0
        || window <= K + 1
        || rows.len() <= window
        || rows.len() - window != out.len()
    {
        return Err("invalid rolling dimensions or residual degrees of freedom".into());
    }
    for (block, forecasts) in out.chunks_mut(64).enumerate() {
        let data = &rows[block * 64..];
        let mut m = Moments {
            f: [0.; K],
            y: [0.; N],
            yy: [0.; N],
            ff: [[0.; K]; K],
            fy: [[0.; N]; K],
        };
        for obs in &data[..window] {
            m.update(obs, 1.);
        }
        for (i, r) in forecasts.iter_mut().enumerate() {
            if i > 0 {
                m.update(&data[i - 1], -1.);
                m.update(&data[i + window - 1], 1.);
            }
            m.predict(&data[i + window].active, window as f64, r)?;
        }
    }
    Ok(())
}

/// Historical daily loss VaR, fractional-tail expected shortfall and annualized
/// arithmetic information ratio. Each value includes the window's last date.
/// VaR is the last descending loss with positive mass in the empirical tail.
pub fn rolling_tail(
    p: &[f64],
    b: &[f64],
    window: usize,
    confidence: f64,
    annual: f64,
) -> Result<Vec<[f64; 3]>> {
    if p.len() != b.len()
        || window < 2
        || window > p.len()
        || !(0. < confidence && confidence < 1.)
        || annual <= 0.
        || !annual.is_finite()
        || p.iter().chain(b).any(|v| !v.is_finite())
    {
        return Err("invalid tail risk inputs".into());
    }
    let mut mass = (1. - confidence) * window as f64;
    let nearest = mass.round();
    if nearest >= 1. && (nearest - mass).abs() <= f64::EPSILON * window as f64 {
        mass = nearest;
    }
    let k = mass.ceil() as usize - 1;
    let mut out = vec![[0.; 3]; p.len() - window + 1];
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(out.len().div_ceil(512));
    let chunk = out.len().div_ceil(workers);
    std::thread::scope(|scope| {
        for (block, rows) in out.chunks_mut(chunk).enumerate() {
            scope.spawn(move || {
                let mut losses = vec![0.; window];
                for (i, row) in rows.iter_mut().enumerate() {
                    let start = block * chunk + i;
                    let mut mean = 0.;
                    let mut ss = 0.;
                    for (j, loss) in losses.iter_mut().enumerate() {
                        let t = start + j;
                        *loss = -p[t];
                        let x = p[t] - b[t];
                        let delta = x - mean;
                        mean += delta / (j + 1) as f64;
                        ss += delta * (x - mean);
                    }
                    let (worse, var, _) = losses.select_nth_unstable_by(k, |a, b| b.total_cmp(a));
                    *row = [
                        *var,
                        (worse.iter().sum::<f64>() + *var * (mass - k as f64)) / mass,
                        mean * (annual * (window - 1) as f64 / ss).sqrt(),
                    ];
                }
            });
        }
    });
    if out.iter().flatten().any(|v| !v.is_finite()) {
        return Err("undefined rolling statistic".into());
    }
    Ok(out)
}
