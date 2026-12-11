//! The suite's random source and seed list (no dependency: splitmix64).

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed)
    }

    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A value in `0..n` (`n` > 0).
    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    /// True `num` times out of `den`.
    pub fn chance(&mut self, num: u64, den: u64) -> bool {
        self.below(den) < num
    }

    pub fn pick<'a, T>(&mut self, v: &'a [T]) -> Option<&'a T> {
        if v.is_empty() {
            None
        } else {
            Some(&v[self.below(v.len() as u64) as usize])
        }
    }
}

fn parse(s: &str) -> Option<u64> {
    let s = s.trim();
    match s.strip_prefix("0x") {
        Some(h) => u64::from_str_radix(h, 16).ok(),
        None => s.parse().ok(),
    }
}

/// The seeds of a generative test: `fixed`, or those of `XUMA_CONFORMANCE_SEED`; plus
/// `XUMA_CONFORMANCE_RUNS` seeds drawn from the clock. Each is printed by the test that runs it
/// when it fails.
pub fn seeds(fixed: &[u64]) -> Vec<u64> {
    let mut out: Vec<u64> = match std::env::var("XUMA_CONFORMANCE_SEED") {
        Ok(v) => v.split(',').filter_map(parse).collect(),
        Err(_) => fixed.to_vec(),
    };
    if let Some(n) = std::env::var("XUMA_CONFORMANCE_RUNS").ok().and_then(|v| parse(&v)) {
        let clock = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64);
        let mut r = Rng::new(clock);
        out.extend((0..n).map(|_| r.next()));
    }
    out
}

/// Steps per seed: `default`, or `XUMA_CONFORMANCE_STEPS`.
pub fn steps(default: u64) -> u64 {
    std::env::var("XUMA_CONFORMANCE_STEPS").ok().and_then(|v| parse(&v)).unwrap_or(default)
}
