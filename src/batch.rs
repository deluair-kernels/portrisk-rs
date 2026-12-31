//! Fixed-width Brinson-Fachler books, prepared once and linked in a single pass.
use crate::attribution::{funded, log_mean};
use crate::Result;

/// One date with contiguous segment columns.
#[derive(Clone, Copy)]
pub struct Book<const N: usize> {
    wp: [f64; N],
    wb: [f64; N],
    rp: [f64; N],
    rb: [f64; N],
}

impl<const N: usize> Book<N> {
    pub fn new(wp: [f64; N], wb: [f64; N], rp: [f64; N], rb: [f64; N]) -> Result<Self> {
        funded(wp.iter().copied())?;
        funded(wb.iter().copied())?;
        if !rp.iter().chain(&rb).all(|x| x.is_finite()) {
            return Err("nonfinite segment return".into());
        }
        Ok(Self { wp, wb, rp, rb })
    }
}

pub struct Linked<const N: usize> {
    pub portfolio: f64,
    pub benchmark: f64,
    /// Allocation, selection and interaction, each in segment order.
    pub carino: [[f64; N]; 3],
    pub menchero: [[f64; N]; 3],
}

/// Accumulate E, active × E and log-slope × E, then apply the two global
/// normalizations. No matrix of per-period effects or scale factors is needed.
pub fn fachler<const N: usize>(books: &[Book<N>]) -> Result<Linked<N>> {
    totals(books)?.finish()
}

struct Totals<const N: usize> {
    count: usize,
    wealth: f64,
    relative: f64,
    sum: f64,
    squares: f64,
    raw: [[f64; N]; 3],
    weighted: [[f64; N]; 3],
    log: [[f64; N]; 3],
}

fn totals<const N: usize>(books: &[Book<N>]) -> Result<Totals<N>> {
    if books.is_empty() {
        return Err("empty history".into());
    }
    let (mut raw, mut weighted, mut log) = ([[0.; N]; 3], [[0.; N]; 3], [[0.; N]; 3]);
    let (mut wealth, mut relative, mut sum, mut squares) = (1., 0., 0., 0.);
    for day in books {
        let mut p = [0.; 4];
        let mut b = [0.; 4];
        for j in 0..N {
            p[j % 4] = day.wp[j].mul_add(day.rp[j], p[j % 4]);
            b[j % 4] = day.wb[j].mul_add(day.rb[j], b[j % 4]);
        }
        let p = (p[0] + p[1]) + (p[2] + p[3]);
        let b = (b[0] + b[1]) + (b[2] + b[3]);
        if p <= -1. || b <= -1. {
            return Err("nonpositive gross wealth".into());
        }
        let d = p - b;
        // log(P/B) = 2 atanh(q), q = (P-B)/(P+B). For |q| <= 1/64
        // the omitted slope series is bounded by q^10 / (11 (1-q^2)).
        let inverse_mid = 1. / (1. + b + 0.5 * d);
        let q = 0.5 * d * inverse_mid;
        let k = if q.abs() <= 1. / 64. {
            let u = q * q;
            inverse_mid * (1. + u * (1. / 3. + u * (1. / 5. + u * (1. / 7. + u / 9.))))
        } else {
            (p.ln_1p() - b.ln_1p()) / d
        };
        let delta = d * k;
        wealth *= 1. + b;
        relative += delta;
        sum += d;
        squares += d * d;
        for j in 0..N {
            let dw = day.wp[j] - day.wb[j];
            let dr = day.rp[j] - day.rb[j];
            let e = [dw * (day.rb[j] - b), day.wb[j] * dr, dw * dr];
            for i in 0..3 {
                raw[i][j] += e[i];
                weighted[i][j] = d.mul_add(e[i], weighted[i][j]);
                log[i][j] = k.mul_add(e[i], log[i][j]);
            }
        }
    }
    Ok(Totals {
        count: books.len(),
        wealth,
        relative,
        sum,
        squares,
        raw,
        weighted,
        log,
    })
}

impl<const N: usize> Totals<N> {
    fn merge(&mut self, other: Self) {
        self.count += other.count;
        self.wealth *= other.wealth;
        self.relative += other.relative;
        self.sum += other.sum;
        self.squares += other.squares;
        for i in 0..3 {
            for j in 0..N {
                self.raw[i][j] += other.raw[i][j];
                self.weighted[i][j] += other.weighted[i][j];
                self.log[i][j] += other.log[i][j];
            }
        }
    }

    fn finish(self) -> Result<Linked<N>> {
        let Self {
            count,
            wealth,
            relative,
            sum,
            squares,
            mut raw,
            weighted,
            mut log,
        } = self;
        let lb = wealth.ln();
        let lp = lb + relative;
        let whole = log_mean(lp, lb);
        let n = count as f64;
        let m = whole / log_mean(lp / n, lb / n);
        let correction = if squares == 0. {
            0.
        } else {
            (whole * relative - m * sum) / squares
        };
        for i in 0..3 {
            for j in 0..N {
                log[i][j] *= whole;
                raw[i][j] = m * raw[i][j] + correction * weighted[i][j];
            }
        }
        let portfolio = lp.exp_m1();
        let benchmark = wealth - 1.;
        for effects in [&raw, &log] {
            let gap = effects.iter().flatten().sum::<f64>() - (portfolio - benchmark);
            if !gap.is_finite() || gap.abs() > 1e-12 * (1. + portfolio.abs() + benchmark.abs()) {
                return Err("unreconciled linked effects".into());
            }
        }
        Ok(Linked {
            portfolio,
            benchmark,
            carino: log,
            menchero: raw,
        })
    }
}

// Avoid a kernel wakeup between adjacent jobs, then park if the pool is idle.
fn receive<T>(rx: &std::sync::mpsc::Receiver<T>) -> Option<T> {
    use std::sync::mpsc::TryRecvError;
    for _ in 0..4096 {
        match rx.try_recv() {
            Ok(value) => return Some(value),
            Err(TryRecvError::Disconnected) => return None,
            Err(TryRecvError::Empty) => std::hint::spin_loop(),
        }
    }
    rx.recv().ok()
}

/// Run repeated fixed-universe jobs on scoped workers. Input slices must
/// outlive the scope. Merge partial sums in date order, regardless of scheduling.
pub fn with_workers<'a, const N: usize, T>(
    threads: usize,
    run: impl FnOnce(&mut dyn FnMut(&'a [Book<N>]) -> Result<Linked<N>>) -> T,
) -> T {
    use std::sync::mpsc::sync_channel;
    std::thread::scope(|scope| {
        let workers: Vec<_> = (1..threads)
            .map(|_| {
                let (tx, rx) = sync_channel::<&'a [Book<N>]>(1);
                let (reply, results) = sync_channel(1);
                scope.spawn(move || {
                    while let Some(chunk) = receive(&rx) {
                        if reply.send(totals(chunk)).is_err() {
                            break;
                        }
                    }
                });
                (tx, results)
            })
            .collect();
        run(&mut |books| {
            if books.len() <= workers.len() {
                return fachler(books);
            }
            let mut rest = books;
            for (i, (tx, _)) in workers.iter().enumerate() {
                let (part, next) = rest.split_at(rest.len() / (threads - i));
                tx.send(part).unwrap();
                rest = next;
            }
            let mut result = totals(rest);
            for (_, rx) in workers.iter().rev() {
                let part = receive(rx).unwrap();
                result = part.and_then(|mut a| {
                    result.map(|b| {
                        a.merge(b);
                        a
                    })
                });
            }
            result?.finish()
        })
    })
}
