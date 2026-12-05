//! Zero-allocation `#![no_std]` Alder-Strassen optimal rank-7 `BabyBear^4`
//! multiplication over `F_p[X] / (X^4 - 11)` (`p = 15 * 2^27 + 1 = 2_013_265_921`),
//! matching `Plonky3` and `SP1`.
//!
//! Reduces quadratic base-field multiplications from `9` (Karatsuba-4) to `7`
//! (`-22.22%`, `-56.25%` vs. `16`-mul schoolbook) while keeping every
//! intermediate strictly `< 2^63` (`u64`-safe).

/// `BabyBear` prime modulus `p = 15 * 2^27 + 1 = 2_013_265_921`.
pub const BABYBEAR_P: u32 = 2_013_265_921;

const BB_P_S: i64 = BABYBEAR_P as i64;
const BB_P_U: u64 = BABYBEAR_P as u64;

/// `24^{-1} mod BABYBEAR_P = 1_929_379_841` (certificate denominator `D = 24`).
const INV_24_MOD_BB: u64 = 1_929_379_841;

/// Non-residue `W = 11` in `F_p[X] / (X^4 - 11)`.
pub const BABYBEAR4_NONRESIDUE: u64 = 11;

#[inline]
const fn bb_mul_mod(u: u64, v: u64) -> i64 {
    ((u * v) % BB_P_U).cast_signed()
}

/// A canonical `BabyBear^4` element `[a0, a1, a2, a3]` with each limb `< BABYBEAR_P`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[must_use]
#[repr(transparent)]
pub struct BabyBear4(pub [u32; 4]);

impl BabyBear4 {
    /// Constructs a canonical `BabyBear^4` element by reducing each limb mod `BABYBEAR_P`.
    #[inline]
    pub const fn new(limbs: [u32; 4]) -> Self {
        Self([
            limbs[0] % BABYBEAR_P,
            limbs[1] % BABYBEAR_P,
            limbs[2] % BABYBEAR_P,
            limbs[3] % BABYBEAR_P,
        ])
    }

    /// Constructs a `BabyBear^4` element if and only if every limb is `< BABYBEAR_P`.
    #[inline]
    pub const fn from_canonical(limbs: [u32; 4]) -> Option<Self> {
        if limbs[0] < BABYBEAR_P
            && limbs[1] < BABYBEAR_P
            && limbs[2] < BABYBEAR_P
            && limbs[3] < BABYBEAR_P
        {
            Some(Self(limbs))
        } else {
            None
        }
    }

    /// Multiplicative identity `1`.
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

    /// Component-wise addition modulo `BABYBEAR_P`.
    #[inline]
    pub const fn add(self, rhs: Self) -> Self {
        Self([
            ((self.0[0] as u64 + rhs.0[0] as u64) % BB_P_U) as u32,
            ((self.0[1] as u64 + rhs.0[1] as u64) % BB_P_U) as u32,
            ((self.0[2] as u64 + rhs.0[2] as u64) % BB_P_U) as u32,
            ((self.0[3] as u64 + rhs.0[3] as u64) % BB_P_U) as u32,
        ])
    }

    /// Certified Alder-Strassen optimal rank-7 Toom-4 `BabyBear^4` multiplication
    /// over `F_p[X] / (X^4 - 11)` on evaluation nodes `{-2, -1, 0, 1, 2, 3, inf}`.
    ///
    /// Peak intermediate is `< 2^62` (`u64`-safe), using `7` base-field
    /// multiplications (`-22.22%` vs. `9`-mul Karatsuba-4).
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

        let u0 = (a0 - 2 * a1 + 4 * a2 - 8 * a3).rem_euclid(BB_P_S) as u64;
        let v0 = (b0 - 2 * b1 + 4 * b2 - 8 * b3).rem_euclid(BB_P_S) as u64;
        let m0 = bb_mul_mod(u0, v0);

        let u1 = (a0 - a1 + a2 - a3).rem_euclid(BB_P_S) as u64;
        let v1 = (b0 - b1 + b2 - b3).rem_euclid(BB_P_S) as u64;
        let m1 = bb_mul_mod(u1, v1);

        let m2 = bb_mul_mod(self.0[0] as u64, rhs.0[0] as u64);

        let u3 = ((a0 + a1 + a2 + a3) as u64) % BB_P_U;
        let v3 = ((b0 + b1 + b2 + b3) as u64) % BB_P_U;
        let m3 = bb_mul_mod(u3, v3);

        let u4 = ((a0 + 2 * a1 + 4 * a2 + 8 * a3) as u64) % BB_P_U;
        let v4 = ((b0 + 2 * b1 + 4 * b2 + 8 * b3) as u64) % BB_P_U;
        let m4 = bb_mul_mod(u4, v4);

        let u5 = ((a0 + 3 * a1 + 9 * a2 + 27 * a3) as u64) % BB_P_U;
        let v5 = ((b0 + 3 * b1 + 9 * b2 + 27 * b3) as u64) % BB_P_U;
        let m5 = bb_mul_mod(u5, v5);

        let m6 = bb_mul_mod(self.0[3] as u64, rhs.0[3] as u64);

        let w0 =
            (11 * m0 - 44 * m1 + 90 * m2 - 44 * m3 + 11 * m4 - 1320 * m6).rem_euclid(BB_P_S) as u64;
        let w1 =
            (-m0 - m1 - 30 * m2 + 46 * m3 - 17 * m4 + 3 * m5 - 1080 * m6).rem_euclid(BB_P_S) as u64;
        let w2 = (-m0 + 16 * m1 - 30 * m2 + 16 * m3 - m4 + 360 * m6).rem_euclid(BB_P_S) as u64;
        let w3 = (-m0 - m1 + 10 * m2 - 14 * m3 + 7 * m4 - m5 + 360 * m6).rem_euclid(BB_P_S) as u64;

        Self([
            ((w0 * INV_24_MOD_BB) % BB_P_U) as u32,
            ((w1 * INV_24_MOD_BB) % BB_P_U) as u32,
            ((w2 * INV_24_MOD_BB) % BB_P_U) as u32,
            ((w3 * INV_24_MOD_BB) % BB_P_U) as u32,
        ])
    }

    /// Exact schoolbook multiplication in `F_p[X] / (X^4 - 11)` for differential testing.
    #[inline]
    pub const fn mul_schoolbook(self, rhs: Self) -> Self {
        let a0 = self.0[0] as u128;
        let a1 = self.0[1] as u128;
        let a2 = self.0[2] as u128;
        let a3 = self.0[3] as u128;

        let b0 = rhs.0[0] as u128;
        let b1 = rhs.0[1] as u128;
        let b2 = rhs.0[2] as u128;
        let b3 = rhs.0[3] as u128;

        let p = BABYBEAR_P as u128;
        let w = BABYBEAR4_NONRESIDUE as u128;

        let c0 = (a0 * b0 + w * (a1 * b3 + a2 * b2 + a3 * b1)) % p;
        let c1 = (a0 * b1 + a1 * b0 + w * (a2 * b3 + a3 * b2)) % p;
        let c2 = (a0 * b2 + a1 * b1 + a2 * b0 + w * (a3 * b3)) % p;
        let c3 = (a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0) % p;

        Self([c0 as u32, c1 as u32, c2 as u32, c3 as u32])
    }
}

#[cfg(test)]
mod tests {
    use super::{BabyBear4, BABYBEAR_P, BB_P_U};

    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_bb4(state: &mut u64) -> BabyBear4 {
        BabyBear4([
            (splitmix64(state) % BB_P_U) as u32,
            (splitmix64(state) % BB_P_U) as u32,
            (splitmix64(state) % BB_P_U) as u32,
            (splitmix64(state) % BB_P_U) as u32,
        ])
    }

    #[test]
    fn babybear4_rank7_matches_schoolbook_on_basis_and_extremes() {
        let max = BABYBEAR_P - 1;
        let samples = [
            BabyBear4::zero(),
            BabyBear4::one(),
            BabyBear4([0, 1, 0, 0]),
            BabyBear4([0, 0, 1, 0]),
            BabyBear4([0, 0, 0, 1]),
            BabyBear4([max, max, max, max]),
            BabyBear4([0, max, 0, max]),
            BabyBear4([max, 0, max, 0]),
            BabyBear4([1, max, 1, max]),
        ];
        for &a in &samples {
            for &b in &samples {
                assert_eq!(a.mul_rank7(b), a.mul_schoolbook(b));
            }
        }
    }

    #[test]
    fn babybear4_rank7_differential_100k_vectors_and_ring_laws() {
        let mut seed = 0xbab4_b3a4_501a_2026u64;
        for _ in 0..100_000 {
            let a = next_bb4(&mut seed);
            let b = next_bb4(&mut seed);
            let got = a.mul_rank7(b);
            let expected = a.mul_schoolbook(b);
            assert_eq!(got, expected);
            assert!(got.0.iter().all(|&limb| limb < BABYBEAR_P));
        }

        for _ in 0..1_000 {
            let a = next_bb4(&mut seed);
            let b = next_bb4(&mut seed);
            let c = next_bb4(&mut seed);
            assert_eq!(a.mul_rank7(b), b.mul_rank7(a));
            assert_eq!(a.mul_rank7(b).mul_rank7(c), a.mul_rank7(b.mul_rank7(c)));
            assert_eq!(a.mul_rank7(b.add(c)), a.mul_rank7(b).add(a.mul_rank7(c)));
        }
    }

    #[test]
    fn babybear4_from_canonical_rejects_modulus_and_above() {
        assert!(BabyBear4::from_canonical([BABYBEAR_P - 1, 0, 0, 0]).is_some());
        assert!(BabyBear4::from_canonical([BABYBEAR_P, 0, 0, 0]).is_none());
        assert_eq!(
            BabyBear4::new([BABYBEAR_P, BABYBEAR_P + 7, 0, 0]),
            BabyBear4([0, 7, 0, 0])
        );
    }
}
