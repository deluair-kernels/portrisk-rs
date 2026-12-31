use portrisk::attribution::{brinson, Brinson, Segment};
use std::{hint::black_box, time::Instant};

fn main() {
    let n = 1usize << 17;
    let rows: Vec<_> = (0..n)
        .map(|i| Segment {
            wp: (1 + 2 * (i % 2)) as f64 / (2 * n) as f64,
            wb: 1.0 / n as f64,
            rp: ((i * 17 % 127) as f64 - 63.) / 1024.,
            rb: ((i * 11 % 97) as f64 - 48.) / 1024.,
        })
        .collect();
    for _ in 0..10 {
        let start = Instant::now();
        let out = black_box(brinson(black_box(&rows), Brinson::Fachler).unwrap());
        let elapsed = start.elapsed().as_secs_f64() * 1e3;
        let check = out
            .effects
            .iter()
            .enumerate()
            .map(|(i, x)| x * ((i % 13 + 1) as f64))
            .sum::<f64>();
        println!("{elapsed} {check} {} {}", out.portfolio, out.benchmark);
    }
}
