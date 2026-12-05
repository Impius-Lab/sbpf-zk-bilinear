//! Zero-allocation `#![no_std]` Alder-Strassen optimal rank-7 `QM31`
//! multiplication over Mersenne-31 (`p = 2^31 - 1 = 2_147_483_647`).
//!
//! Tower basis: `["1", "i", "u", "i*u"]` with `i^2 = -1` and `u^2 = 2 + i`
//! (matching `StarkWare` `stwo` and `Plonky3` Circle STARKs).
//!
//! Every quadratic multiplication and linear recombination uses the
//! Lean-4-certified two-step bitwise Mersenne-31 fold [`m31_reduce64`] (proven
//! exact and strictly canonical `< 2^31 - 1` for all `x < 2^64` in
//! `Impius-Lab/zk-bilinear-opt/lean4_certs/ZkBilinearCerts/M31Overflow.lean`),
//! executing with **zero integer division instructions** on the hot path.

/// Mersenne-31 prime modulus `p = 2^31 - 1 = 2_147_483_647`.
pub const M31_P: u32 = 2_147_483_647;

const M31_P_U64: u64 = M31_P as u64;
const M31_P_I64: i64 = M31_P as i64;

/// `120^{-1} mod (2^31 - 1) = 304_226_850` (certificate denominator `D = 120`).
const INV_120_MOD_M31: u64 = 304_226_850;

/// Exact two-step bitwise Mersenne-31 reduction for any `x < 2^64`.
///
/// Proven equal to `x % (2^31 - 1)` and strictly `< 2^31 - 1` for all `x < 2^64`
/// (`M31Overflow.lean`: `m31_reduce64_eq_mod`, `m31_reduce64_canonical`).
#[inline]
pub const fn m31_reduce64(x: u64) -> u32 {
    let t1 = (x & 0x7fff_ffff) + (x >> 31);
    let t2 = (t1 & 0x7fff_ffff) + (t1 >> 31);
    let reduced = if t2 >= M31_P_U64 { t2 - M31_P_U64 } else { t2 };
    reduced as u32
}

/// Reduces a signed `i64` accumulator modulo `M31_P` without integer division,
/// shifting by `bias_p_mult * M31_P` so the biased value is strictly non-negative.
#[inline]
const fn m31_reduce_signed(x: i64, bias_p_mult: i64) -> u64 {
    let shifted = x + bias_p_mult * M31_P_I64;
    debug_assert!(shifted >= 0);
    m31_reduce64(shifted as u64) as u64
}

/// A canonical `QM31` element `[a0, a1, a2, a3]` with every coordinate in `[0, M31_P)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[must_use]
#[repr(transparent)]
pub struct Qm31(pub [u32; 4]);

impl Qm31 {
    /// Constructs a canonical `QM31` element by reducing each limb modulo `M31_P`.
    #[inline]
    pub const fn new(limbs: [u32; 4]) -> Self {
        Self([
            m31_reduce64(limbs[0] as u64),
            m31_reduce64(limbs[1] as u64),
            m31_reduce64(limbs[2] as u64),
            m31_reduce64(limbs[3] as u64),
        ])
    }

    /// Constructs a `QM31` element if and only if every coordinate is strictly `< M31_P`.
    #[inline]
    pub const fn from_canonical(limbs: [u32; 4]) -> Option<Self> {
        if limbs[0] < M31_P && limbs[1] < M31_P && limbs[2] < M31_P && limbs[3] < M31_P {
            Some(Self(limbs))
        } else {
            None
        }
    }

    /// Multiplicative identity `1 + 0*i + 0*u + 0*i*u`.
    #[inline]
    pub const fn one() -> Self {
        Self([1, 0, 0, 0])
    }

    /// Additive identity `0`.
    #[inline]
    pub const fn zero() -> Self {
        Self([0, 0, 0, 0])
    }

    /// Returns the canonical coordinates `[a0, a1, a2, a3]`.
    #[inline]
    pub const fn to_array(self) -> [u32; 4] {
        self.0
    }

    /// Component-wise addition modulo `M31_P`.
    #[inline]
    pub const fn add(self, rhs: Self) -> Self {
        Self([
            m31_reduce64(self.0[0] as u64 + rhs.0[0] as u64),
            m31_reduce64(self.0[1] as u64 + rhs.0[1] as u64),
            m31_reduce64(self.0[2] as u64 + rhs.0[2] as u64),
            m31_reduce64(self.0[3] as u64 + rhs.0[3] as u64),
        ])
    }

    /// Certified Alder-Strassen optimal rank-7 `QM31` multiplication.
    ///
    /// Uses `7` base-field multiplications instead of `9` (`-22.22%` vs.
    /// double-Karatsuba, `-56.25%` vs. `16`-mul schoolbook), with peak
    /// intermediate `< 2^62` (`u64`-safe) and zero integer divisions.
    #[inline]
    #[allow(clippy::too_many_lines)]
    pub const fn mul_rank7(self, rhs: Self) -> Self {
        let a0 = self.0[0] as i64;
        let a1 = self.0[1] as i64;
        let a2 = self.0[2] as i64;
        let a3 = self.0[3] as i64;

        let b0 = rhs.0[0] as i64;
        let b1 = rhs.0[1] as i64;
        let b2 = rhs.0[2] as i64;
        let b3 = rhs.0[3] as i64;

        // 7 Vandermonde evaluations over {-2, -1, 0, 1, 2, 3, inf}.
        // Worst-case negative linear combination in U/V is `-6*(P - 1)`, so bias `8*P > 0`.
        let u0 = m31_reduce_signed(a0 + 2 * a1 - 2 * a2 - 4 * a3, 8);
        let v0 = m31_reduce_signed(b0 + 2 * b1 - 2 * b2 - 4 * b3, 8);
        let m0 = m31_reduce64(u0 * v0) as i64;

        let u1 = m31_reduce_signed(a0 - a1 - a2 + a3, 8);
        let v1 = m31_reduce_signed(b0 - b1 - b2 + b3, 8);
        let m1 = m31_reduce64(u1 * v1) as i64;

        let u2 = m31_reduce_signed(a0 - 2 * a1, 8);
        let v2 = m31_reduce_signed(b0 - 2 * b1, 8);
        let m2 = m31_reduce64(u2 * v2) as i64;

        let u3 = m31_reduce_signed(a0 - a1 + a2 - a3, 8);
        let v3 = m31_reduce_signed(b0 - b1 + b2 - b3, 8);
        let m3 = m31_reduce64(u3 * v3) as i64;

        // Non-negative combinations reduce directly via `m31_reduce64`.
        let u4 = m31_reduce64((a0 + 2 * a1 + 2 * a2 + 4 * a3) as u64) as u64;
        let v4 = m31_reduce64((b0 + 2 * b1 + 2 * b2 + 4 * b3) as u64) as u64;
        let m4 = m31_reduce64(u4 * v4) as i64;

        let u5 = m31_reduce64((a0 + 7 * a1 + 3 * a2 + 21 * a3) as u64) as u64;
        let v5 = m31_reduce64((b0 + 7 * b1 + 3 * b2 + 21 * b3) as u64) as u64;
        let m5 = m31_reduce64(u5 * v5) as i64;

        let m6 = m31_reduce64((self.0[3] as u64) * (rhs.0[3] as u64)) as i64;

        // Recombination matrix W with denominator D = 120.
        // Worst-case negative sum is `-690*(P - 1)`, so bias `1024*P > 0` and sum < 2^43.
        let w0 = m31_reduce_signed(
            5 * m0 + 100 * m1 - 90 * m2 + 100 * m3 + 5 * m4 - 600 * m6,
            1024,
        );
        let w1 = m31_reduce_signed(15 * m0 - 30 * m2 + 15 * m4 - 600 * m6, 1024);
        let w2 = m31_reduce_signed(
            -7 * m0 - 55 * m1 + 30 * m2 + 10 * m3 + 25 * m4 - 3 * m5 + 1080 * m6,
            1024,
        );
        let w3 = m31_reduce_signed(
            -9 * m0 + 15 * m1 + 10 * m2 - 30 * m3 + 15 * m4 - m5 + 360 * m6,
            1024,
        );

        Self([
            m31_reduce64(w0 * INV_120_MOD_M31),
            m31_reduce64(w1 * INV_120_MOD_M31),
            m31_reduce64(w2 * INV_120_MOD_M31),
            m31_reduce64(w3 * INV_120_MOD_M31),
        ])
    }

    /// Reference 9-mul double-Karatsuba `QM31` multiplication (baseline for
    /// differential testing against [`Self::mul_rank7`]).
    #[inline]
    pub const fn mul_karatsuba9(self, rhs: Self) -> Self {
        let a0 = self.0[0] as u64;
        let a1 = self.0[1] as u64;
        let a2 = self.0[2] as u64;
        let a3 = self.0[3] as u64;

        let b0 = rhs.0[0] as u64;
        let b1 = rhs.0[1] as u64;
        let b2 = rhs.0[2] as u64;
        let b3 = rhs.0[3] as u64;

        let m0 = m31_reduce64(a0 * b0) as i64;
        let m1 = m31_reduce64(a1 * b1) as i64;
        let m2 =
            m31_reduce64((m31_reduce64(a0 + a1) as u64) * (m31_reduce64(b0 + b1) as u64)) as i64;
        let m3 = m31_reduce64(a2 * b2) as i64;
        let m4 = m31_reduce64(a3 * b3) as i64;
        let m5 =
            m31_reduce64((m31_reduce64(a2 + a3) as u64) * (m31_reduce64(b2 + b3) as u64)) as i64;
        let m6 =
            m31_reduce64((m31_reduce64(a0 + a2) as u64) * (m31_reduce64(b0 + b2) as u64)) as i64;
        let m7 =
            m31_reduce64((m31_reduce64(a1 + a3) as u64) * (m31_reduce64(b1 + b3) as u64)) as i64;
        let m8 = m31_reduce64(
            (m31_reduce64(a0 + a1 + a2 + a3) as u64) * (m31_reduce64(b0 + b1 + b2 + b3) as u64),
        ) as i64;

        let c0 = m31_reduce_signed(m0 - m1 + 3 * m3 - m4 - m5, 8) as u32;
        let c1 = m31_reduce_signed(-m0 - m1 + m2 - m3 - 3 * m4 + 2 * m5, 8) as u32;
        let c2 = m31_reduce_signed(-m0 + m1 - m3 + m4 + m6 - m7, 8) as u32;
        let c3 = m31_reduce_signed(m0 + m1 - m2 + m3 + m4 - m5 - m6 - m7 + m8, 8) as u32;

        Self([c0, c1, c2, c3])
    }
}

#[cfg(test)]
mod tests {
    use super::{m31_reduce64, Qm31, M31_P, M31_P_U64};

    fn cm31_mul(x: (u64, u64), y: (u64, u64)) -> (u64, u64) {
        let re = ((x.0 * y.0) + M31_P_U64 * M31_P_U64 - (x.1 * y.1)) % M31_P_U64;
        let im = (x.0 * y.1 + x.1 * y.0) % M31_P_U64;
        (re, im)
    }

    /// Exact schoolbook multiplication in `M31[i]/(i^2+1)[u]/(u^2 - (2+i))`.
    fn qm31_schoolbook(a: Qm31, b: Qm31) -> Qm31 {
        let a_lo = (a.0[0] as u64, a.0[1] as u64);
        let a_hi = (a.0[2] as u64, a.0[3] as u64);
        let b_lo = (b.0[0] as u64, b.0[1] as u64);
        let b_hi = (b.0[2] as u64, b.0[3] as u64);

        let lo_lo = cm31_mul(a_lo, b_lo);
        let hi_hi = cm31_mul(a_hi, b_hi);
        let lo_hi = cm31_mul(a_lo, b_hi);
        let hi_lo = cm31_mul(a_hi, b_lo);

        // Multiply `hi_hi` by `u^2 = 2 + i`.
        let r_by_u2 = (
            (2 * hi_hi.0 + M31_P_U64 - hi_hi.1) % M31_P_U64,
            (hi_hi.0 + 2 * hi_hi.1) % M31_P_U64,
        );

        Qm31([
            ((lo_lo.0 + r_by_u2.0) % M31_P_U64) as u32,
            ((lo_lo.1 + r_by_u2.1) % M31_P_U64) as u32,
            ((lo_hi.0 + hi_lo.0) % M31_P_U64) as u32,
            ((lo_hi.1 + hi_lo.1) % M31_P_U64) as u32,
        ])
    }

    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_qm31(state: &mut u64) -> Qm31 {
        Qm31([
            (splitmix64(state) % M31_P_U64) as u32,
            (splitmix64(state) % M31_P_U64) as u32,
            (splitmix64(state) % M31_P_U64) as u32,
            (splitmix64(state) % M31_P_U64) as u32,
        ])
    }

    #[test]
    fn m31_reduce64_matches_exact_modulus_on_boundaries() {
        let edges = [
            0u64,
            1,
            M31_P_U64 - 1,
            M31_P_U64,
            M31_P_U64 + 1,
            2 * M31_P_U64 - 1,
            2 * M31_P_U64,
            (M31_P_U64 - 1) * (M31_P_U64 - 1),
            1u64 << 62,
            1u64 << 63,
            u64::MAX - 1,
            u64::MAX,
        ];
        for x in edges {
            let got = m31_reduce64(x);
            assert!(got < M31_P);
            assert_eq!(got as u64, x % M31_P_U64);
        }
    }

    #[test]
    fn qm31_rank7_matches_schoolbook_on_basis_and_extremes() {
        let max = M31_P - 1;
        let samples = [
            Qm31::zero(),
            Qm31::one(),
            Qm31([0, 1, 0, 0]),
            Qm31([0, 0, 1, 0]),
            Qm31([0, 0, 0, 1]),
            Qm31([max, max, max, max]),
            Qm31([0, 0, max, max]),
            Qm31([max, 0, max, 0]),
            Qm31([0, max, 0, max]),
            Qm31([1, max, 1, max]),
        ];
        for &a in &samples {
            for &b in &samples {
                let expected = qm31_schoolbook(a, b);
                assert_eq!(a.mul_rank7(b), expected);
                assert_eq!(a.mul_karatsuba9(b), expected);
            }
        }
    }

    #[test]
    fn qm31_rank7_differential_100k_vectors_and_ring_laws() {
        let mut seed = 0x501a_cafe_babe_0388u64;
        for _ in 0..100_000 {
            let a = next_qm31(&mut seed);
            let b = next_qm31(&mut seed);
            let got = a.mul_rank7(b);
            let expected = qm31_schoolbook(a, b);
            assert_eq!(got, expected);
            assert_eq!(a.mul_karatsuba9(b), expected);
            assert!(got.0.iter().all(|&limb| limb < M31_P));
        }

        // Check commutativity, associativity, and distributivity over 1,000 triples.
        for _ in 0..1_000 {
            let a = next_qm31(&mut seed);
            let b = next_qm31(&mut seed);
            let c = next_qm31(&mut seed);
            assert_eq!(a.mul_rank7(b), b.mul_rank7(a));
            assert_eq!(a.mul_rank7(b).mul_rank7(c), a.mul_rank7(b.mul_rank7(c)));
            assert_eq!(a.mul_rank7(b.add(c)), a.mul_rank7(b).add(a.mul_rank7(c)));
        }
    }

    #[test]
    fn qm31_from_canonical_rejects_modulus_and_above() {
        assert!(Qm31::from_canonical([M31_P - 1, 0, 0, 0]).is_some());
        assert!(Qm31::from_canonical([M31_P, 0, 0, 0]).is_none());
        assert!(Qm31::from_canonical([0, 0, 0, u32::MAX]).is_none());
        assert_eq!(Qm31::new([M31_P, M31_P + 1, 0, 0]), Qm31([0, 1, 0, 0]));
    }
}
