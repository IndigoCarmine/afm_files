//! `numpy.random.default_rng(seed).standard_normal(n)` for an integer seed: `SeedSequence` → `PCG64` (XSL-RR
//! 128/64) → numpy's 256-layer ziggurat. Used for the white-noise reference of the ridge threshold
//! (`b.py _ridge_noise_scale`), so that the threshold equals afmdb's.
//!
//! The ziggurat tables are rebuilt from Marsaglia & Tsang's recurrence (r = 3.6541528853610088,
//! v = 0.00492867323399) instead of copying numpy's constants; they agree to the last bits, so the samples agree
//! with numpy's to about 1e-15 (an accept/reject decision could differ only on an exact tie).

#![allow(clippy::needless_range_loop)]

/// numpy's `SeedSequence(entropy).generate_state(n_words, np.uint32)` for a non-negative integer entropy.
fn seed_sequence_state(entropy: u64, n_words: usize) -> Vec<u32> {
    const INIT_A: u32 = 0x43b0_d7e5;
    const MULT_A: u32 = 0x931e_8875;
    const INIT_B: u32 = 0x8b51_f9dd;
    const MULT_B: u32 = 0x58f3_8ded;
    const MIX_MULT_L: u32 = 0xca01_f9dd;
    const MIX_MULT_R: u32 = 0x4973_f715;
    const XSHIFT: u32 = 16;
    const POOL: usize = 4;
    // _coerce_to_uint32_array: little-endian 32-bit words of the integer
    let mut ent: Vec<u32> = vec![];
    let mut e = entropy;
    loop {
        ent.push(e as u32);
        e >>= 32;
        if e == 0 {
            break;
        }
    }
    let mut hc = INIT_A;
    let hashmix = |v: u32, hc: &mut u32| -> u32 {
        let mut v = v ^ *hc;
        *hc = hc.wrapping_mul(MULT_A);
        v = v.wrapping_mul(*hc);
        v ^ (v >> XSHIFT)
    };
    let mix = |x: u32, y: u32| -> u32 {
        let r = MIX_MULT_L
            .wrapping_mul(x)
            .wrapping_sub(MIX_MULT_R.wrapping_mul(y));
        r ^ (r >> XSHIFT)
    };
    let mut pool = [0u32; POOL];
    for (i, p) in pool.iter_mut().enumerate() {
        *p = hashmix(if i < ent.len() { ent[i] } else { 0 }, &mut hc);
    }
    for src in 0..POOL {
        for dst in 0..POOL {
            if src != dst {
                let h = hashmix(pool[src], &mut hc);
                pool[dst] = mix(pool[dst], h);
            }
        }
    }
    for &e in ent.iter().skip(POOL) {
        for dst in 0..POOL {
            let h = hashmix(e, &mut hc);
            pool[dst] = mix(pool[dst], h);
        }
    }
    let mut hb = INIT_B;
    (0..n_words)
        .map(|i| {
            let mut v = pool[i % POOL] ^ hb;
            hb = hb.wrapping_mul(MULT_B);
            v = v.wrapping_mul(hb);
            v ^ (v >> XSHIFT)
        })
        .collect()
}

/// numpy's `PCG64` bit generator.
pub struct Pcg64 {
    state: u128,
    inc: u128,
}

const PCG_MULT: u128 = (0x2360_ED05_1FC6_5DA4u128 << 64) | 0x4385_DF64_9FCC_F645u128;

impl Pcg64 {
    /// `np.random.PCG64(seed)`.
    pub fn new(seed: u64) -> Self {
        let w = seed_sequence_state(seed, 8);
        let u = |k: usize| (w[2 * k] as u64 | ((w[2 * k + 1] as u64) << 32)) as u128;
        let initstate = (u(0) << 64) | u(1);
        let initseq = (u(2) << 64) | u(3);
        let mut g = Pcg64 {
            state: 0,
            inc: (initseq << 1) | 1,
        };
        g.step();
        g.state = g.state.wrapping_add(initstate);
        g.step();
        g
    }

    #[inline]
    fn step(&mut self) {
        self.state = self.state.wrapping_mul(PCG_MULT).wrapping_add(self.inc);
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.step();
        let hi = (self.state >> 64) as u64;
        let lo = self.state as u64;
        (hi ^ lo).rotate_right((hi >> 58) as u32)
    }

    #[inline]
    pub fn next_double(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9007199254740992.0)
    }
}

struct Ziggurat {
    ki: [u64; 256],
    wi: [f64; 256],
    fi: [f64; 256],
}

const ZIG_R: f64 = 3.654_152_885_361_009;

fn ziggurat() -> Ziggurat {
    let m1 = 4503599627370496.0; // 2^52
    let mut dn = ZIG_R;
    let mut tn = dn;
    let vn = 0.00492867323399;
    let q = vn / (-0.5 * dn * dn).exp();
    let mut z = Ziggurat {
        ki: [0; 256],
        wi: [0.0; 256],
        fi: [0.0; 256],
    };
    z.ki[0] = ((dn / q) * m1) as u64;
    z.ki[1] = 0;
    z.wi[0] = q / m1;
    z.wi[255] = dn / m1;
    z.fi[0] = 1.0;
    z.fi[255] = (-0.5 * dn * dn).exp();
    for i in (1..=254).rev() {
        dn = (-2.0 * (vn / dn + (-0.5 * dn * dn).exp()).ln()).sqrt();
        z.ki[i + 1] = ((dn / tn) * m1) as u64;
        tn = dn;
        z.fi[i] = (-0.5 * dn * dn).exp();
        z.wi[i] = dn / m1;
    }
    z
}

/// `np.random.default_rng(seed).standard_normal(n)`.
pub fn standard_normal(seed: u64, n: usize) -> Vec<f64> {
    let z = ziggurat();
    let mut g = Pcg64::new(seed);
    let inv_r = 1.0 / ZIG_R;
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let v = loop {
            let mut r = g.next_u64();
            let idx = (r & 0xff) as usize;
            r >>= 8;
            let sign = r & 1;
            let rabs = (r >> 1) & 0x000f_ffff_ffff_ffff;
            let mut x = rabs as f64 * z.wi[idx];
            if sign == 1 {
                x = -x;
            }
            if rabs < z.ki[idx] {
                break x;
            }
            if idx == 0 {
                // tail beyond r
                let xx = loop {
                    let xx = -inv_r * (-g.next_double()).ln_1p();
                    let yy = -(-g.next_double()).ln_1p();
                    if yy + yy > xx * xx {
                        break xx;
                    }
                };
                break if (rabs >> 8) & 1 == 1 {
                    -(ZIG_R + xx)
                } else {
                    ZIG_R + xx
                };
            } else if (z.fi[idx - 1] - z.fi[idx]) * g.next_double() + z.fi[idx]
                < (-0.5 * x * x).exp()
            {
                break x;
            }
        };
        out.push(v);
    }
    out
}
