//! Day-0 preview smoke crate for `sbpf-zk-bilinear`: zero-copy, zero-allocation,
//! `< 4 KiB` stack-safe `SIMD-0388` `solana-bls12-381` in-place G1 linear
//! combination and Groth16-equation `pairing_check` verification.
//!
//! # Scope (Strictly Disjoint From Grant Milestones)
//!
//! This Day-0 smoke crate demonstrates the core zero-copy `_into` memory and
//! validation discipline against `anza-xyz/solana-sdk`'s newly finalized
//! `solana-bls12-381 v0.1.0` crate:
//!
//! - [`g1_linear_combination_into`]: computes `base + sum_i (scalars[i] * points[i])`
//!   using ping-pong `MaybeUninit<G1Point>` buffers (`288` bytes scratch),
//!   validating `base` once at the trust boundary, relying on `G1Point::mul_into`'s
//!   built-in syscall validation for every `points[i]`/`scalars[i]`, and
//!   accumulating via `add_into_unchecked` with zero redundant subgroup checks
//!   and zero `MaybeUninit` by-value swaps.
//! - [`verify_groth16_pairing_smoke`]: verifies the 4-pair Groth16 equation
//!   `e(A, B) * e(alpha, -beta) * e(L, -gamma) * e(C, -delta) == 1_Gt` in one
//!   batched `pairing_check` syscall without materializing a 576-byte `GtElement`
//!   on the caller's stack.
//!
//! Full grant Milestone 1 (`bls12-381-groth16-solana`) separately delivers the
//! complete `pinocchio` program library, BSB22 Pedersen lookup commitment
//! verification (`RFC 9380` `hash_to_field` via `sol_sha256`), `Consensys/gnark`
//! and `arkworks 0.6` verifying-key codegen, `mul_bounded` public-scalar fast
//! paths, and `mollusk` `sBPFv3` CU benchmark reports.

#![no_std]
#![forbid(unsafe_code)]

use core::fmt;
use core::mem::MaybeUninit;
use solana_bls12_381::{pairing_check, Bls12381Error, Endianness, G1Point, G2Point, Scalar};

/// Errors returned by the Day-0 `SIMD-0388` `BLS12-381` smoke helpers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SmokeError {
    /// The `points` and `scalars` slices differed in length.
    LengthMismatch,
    /// The base `G1Point` failed field, curve, or subgroup validation.
    InvalidBasePoint,
    /// A point or scalar failed `SIMD-0388` multiplication validation
    /// (off-curve, wrong subgroup, or non-canonical scalar `>= r`).
    InvalidPointOrScalar,
    /// Unchecked group addition failed unexpectedly on validated inputs.
    GroupAdditionFailed,
    /// The `SIMD-0388` batched pairing check rejected the inputs or returned non-identity.
    Pairing(Bls12381Error),
}

impl fmt::Display for SmokeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch => {
                f.write_str("G1 points and scalars slices have different lengths")
            }
            Self::InvalidBasePoint => f.write_str("base G1 point failed subgroup validation"),
            Self::InvalidPointOrScalar => {
                f.write_str("G1 point or scalar rejected by SIMD-0388 multiplication")
            }
            Self::GroupAdditionFailed => f.write_str("G1 unchecked addition failed"),
            Self::Pairing(err) => write!(f, "BLS12-381 pairing check failed: {err}"),
        }
    }
}

impl core::error::Error for SmokeError {}

impl From<Bls12381Error> for SmokeError {
    #[inline]
    fn from(err: Bls12381Error) -> Self {
        Self::Pairing(err)
    }
}

/// Zero-copy borrowed Groth16 verifying-key view with pre-negated `G2` points
/// (`-beta`, `-gamma`, `-delta`) so on-chain verification performs zero point negations.
#[derive(Clone, Copy, Debug)]
pub struct Groth16PreviewVk<'a> {
    /// `alpha` in `G1`.
    pub alpha_g1: &'a G1Point,
    /// Pre-negated `-beta` in `G2`.
    pub neg_beta_g2: &'a G2Point,
    /// Pre-negated `-gamma` in `G2`.
    pub neg_gamma_g2: &'a G2Point,
    /// Pre-negated `-delta` in `G2`.
    pub neg_delta_g2: &'a G2Point,
    /// Constant public-input base `IC_0` in `G1`.
    pub ic_base: &'a G1Point,
    /// Public-input bases `[IC_1, ..., IC_k]` in `G1`.
    pub ic_tail: &'a [G1Point],
}

/// Zero-copy borrowed Groth16 proof `(A, B, C)`.
#[derive(Clone, Copy, Debug)]
pub struct Groth16PreviewProof<'a> {
    /// Proof element `A` in `G1`.
    pub a: &'a G1Point,
    /// Proof element `B` in `G2`.
    pub b: &'a G2Point,
    /// Proof element `C` in `G1`.
    pub c: &'a G1Point,
}

/// Computes `base + sum_i (scalars[i] * points[i])` into caller-supplied `out`
/// using strictly in-place `_into` syscalls and ping-pong scratch buffers.
///
/// Validation discipline:
/// - Validates `base` once at the trust boundary.
/// - Relies on [`G1Point::mul_into`]'s native syscall validation for each
///   `(points[i], scalars[i])` pair (rejecting off-subgroup points and
///   non-canonical scalars `>= r`).
/// - Accumulates with [`G1Point::add_into_unchecked`] (subgroup closure avoids
///   repeating the ~12x more expensive validation syscall inside the loop).
///
/// # Errors
///
/// Returns [`SmokeError::LengthMismatch`] if `points.len() != scalars.len()`,
/// [`SmokeError::InvalidBasePoint`] if `base` fails subgroup validation,
/// [`SmokeError::InvalidPointOrScalar`] if any `mul_into` fails, or
/// [`SmokeError::GroupAdditionFailed`] if unchecked accumulation fails.
pub fn g1_linear_combination_into<'o>(
    base: &G1Point,
    points: &[G1Point],
    scalars: &[Scalar],
    out: &'o mut MaybeUninit<G1Point>,
    endianness: Endianness,
) -> Result<&'o mut G1Point, SmokeError> {
    if points.len() != scalars.len() {
        return Err(SmokeError::LengthMismatch);
    }
    if !base.validate(endianness) {
        return Err(SmokeError::InvalidBasePoint);
    }

    let len = points.len();
    if len == 0 {
        return Ok(out.write(*base));
    }

    let mut term_buf = MaybeUninit::<G1Point>::uninit();
    if len == 1 {
        let term = points[0]
            .mul_into(&scalars[0], &mut term_buf, endianness)
            .ok_or(SmokeError::InvalidPointOrScalar)?;
        return base
            .add_into_unchecked(term, out, endianness)
            .ok_or(SmokeError::GroupAdditionFailed);
    }

    // Two 96-byte ping-pong buffers; unrolled by 2 so references never move or
    // copy 96-byte structs by value (`core::mem::swap` on `MaybeUninit<G1Point>`
    // would emit 3 `sol_memcpy_` syscalls per step on sBPF).
    let mut buf_a = MaybeUninit::<G1Point>::uninit();
    let mut buf_b = MaybeUninit::<G1Point>::uninit();

    let mut idx = 0usize;
    let last = len - 1;

    // Seed `buf_a` with `base + scalars[0] * points[0]`.
    let first_term = points[0]
        .mul_into(&scalars[0], &mut term_buf, endianness)
        .ok_or(SmokeError::InvalidPointOrScalar)?;
    let mut acc: &G1Point = base
        .add_into_unchecked(first_term, &mut buf_a, endianness)
        .ok_or(SmokeError::GroupAdditionFailed)?;
    idx += 1;

    while idx < last {
        // Odd step: write into `buf_b`.
        let term_odd = points[idx]
            .mul_into(&scalars[idx], &mut term_buf, endianness)
            .ok_or(SmokeError::InvalidPointOrScalar)?;
        let sum_b: &G1Point = acc
            .add_into_unchecked(term_odd, &mut buf_b, endianness)
            .ok_or(SmokeError::GroupAdditionFailed)?;
        idx += 1;

        if idx == last {
            // Final term writes directly into caller's `out`.
            let term_final = points[last]
                .mul_into(&scalars[last], &mut term_buf, endianness)
                .ok_or(SmokeError::InvalidPointOrScalar)?;
            return sum_b
                .add_into_unchecked(term_final, out, endianness)
                .ok_or(SmokeError::GroupAdditionFailed);
        }

        // Even step: write back into `buf_a`.
        let term_even = points[idx]
            .mul_into(&scalars[idx], &mut term_buf, endianness)
            .ok_or(SmokeError::InvalidPointOrScalar)?;
        acc = sum_b
            .add_into_unchecked(term_even, &mut buf_a, endianness)
            .ok_or(SmokeError::GroupAdditionFailed)?;
        idx += 1;
    }

    // Final term writes directly into caller's `out`.
    let term_final = points[last]
        .mul_into(&scalars[last], &mut term_buf, endianness)
        .ok_or(SmokeError::InvalidPointOrScalar)?;
    acc.add_into_unchecked(term_final, out, endianness)
        .ok_or(SmokeError::GroupAdditionFailed)
}

/// Verifies the standard 4-pair Groth16 pairing equation over `BLS12-381`:
///
/// `e(A, B) * e(alpha, -beta) * e(L, -gamma) * e(C, -delta) == 1_Gt`,
///
/// where `L = ic_base + sum_i (public_inputs[i] * ic_tail[i])`.
///
/// Keeps the 576-byte `GtElement` off the caller's stack by delegating directly
/// to [`solana_bls12_381::pairing_check`], which also validates every pairing
/// input inside the native `SIMD-0388` syscall.
///
/// # Errors
///
/// Returns [`SmokeError`] if `public_inputs.len() != vk.ic_tail.len()`, any
/// point/scalar is invalid or non-canonical, or the pairing product is not the
/// `Gt` identity.
pub fn verify_groth16_pairing_smoke(
    vk: &Groth16PreviewVk<'_>,
    proof: &Groth16PreviewProof<'_>,
    public_inputs: &[Scalar],
    endianness: Endianness,
) -> Result<(), SmokeError> {
    let mut prepared_buf = MaybeUninit::<G1Point>::uninit();
    let prepared = g1_linear_combination_into(
        vk.ic_base,
        vk.ic_tail,
        public_inputs,
        &mut prepared_buf,
        endianness,
    )?;

    let g1_batch = [*proof.a, *vk.alpha_g1, *prepared, *proof.c];
    let g2_batch = [
        *proof.b,
        *vk.neg_beta_g2,
        *vk.neg_gamma_g2,
        *vk.neg_delta_g2,
    ];
    pairing_check(&g1_batch, &g2_batch, endianness)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        g1_linear_combination_into, verify_groth16_pairing_smoke, Groth16PreviewProof,
        Groth16PreviewVk, SmokeError,
    };
    use core::mem::{size_of, MaybeUninit};
    use solana_bls12_381::{
        pairing_check, Bls12381Error, Endianness, G1Point, G2Point, GtElement, Scalar,
        G1_UNCOMPRESSED_POINT_SIZE, G2_UNCOMPRESSED_POINT_SIZE, SCALAR_SIZE,
    };

    fn g1_mul_u64(k: u64, end: Endianness) -> G1Point {
        let s = Scalar::from_u64(k, end);
        G1Point::generator(end).mul(&s, end).expect("valid G1 mul")
    }

    fn g2_mul_u64(k: u64, end: Endianness) -> G2Point {
        let s = Scalar::from_u64(k, end);
        G2Point::generator(end).mul(&s, end).expect("valid G2 mul")
    }

    struct SyntheticFixture {
        alpha_g1: G1Point,
        neg_beta_g2: G2Point,
        neg_gamma_g2: G2Point,
        neg_delta_g2: G2Point,
        ic_base: G1Point,
        ic_tail: [G1Point; 3],
        public_inputs: [Scalar; 3],
        proof_a: G1Point,
        proof_b: G2Point,
        proof_c: G1Point,
    }

    impl SyntheticFixture {
        fn vk(&self) -> Groth16PreviewVk<'_> {
            Groth16PreviewVk {
                alpha_g1: &self.alpha_g1,
                neg_beta_g2: &self.neg_beta_g2,
                neg_gamma_g2: &self.neg_gamma_g2,
                neg_delta_g2: &self.neg_delta_g2,
                ic_base: &self.ic_base,
                ic_tail: &self.ic_tail,
            }
        }

        fn proof(&self) -> Groth16PreviewProof<'_> {
            Groth16PreviewProof {
                a: &self.proof_a,
                b: &self.proof_b,
                c: &self.proof_c,
            }
        }
    }

    fn synthetic_groth16_fixture(end: Endianness) -> SyntheticFixture {
        // Choose exact trapdoor scalars satisfying:
        //   a * b == alpha * beta + (ic0 + x1*ic1 + x2*ic2 + x3*ic3) * gamma + c * delta
        //   alpha*beta = 7 * 11 = 77
        //   L = 5 + 4*13 + 2*6 + 3*9 = 5 + 52 + 12 + 27 = 96
        //   L * gamma = 96 * 17 = 1632
        //   c * delta = 229 * 3 = 687
        //   RHS = 77 + 1632 + 687 = 2396 = 4 * 599
        SyntheticFixture {
            alpha_g1: g1_mul_u64(7, end),
            neg_beta_g2: g2_mul_u64(11, end).neg(end).expect("neg beta"),
            neg_gamma_g2: g2_mul_u64(17, end).neg(end).expect("neg gamma"),
            neg_delta_g2: g2_mul_u64(3, end).neg(end).expect("neg delta"),
            ic_base: g1_mul_u64(5, end),
            ic_tail: [g1_mul_u64(13, end), g1_mul_u64(6, end), g1_mul_u64(9, end)],
            public_inputs: [
                Scalar::from_u64(4, end),
                Scalar::from_u64(2, end),
                Scalar::from_u64(3, end),
            ],
            proof_a: g1_mul_u64(4, end),
            proof_b: g2_mul_u64(599, end),
            proof_c: g1_mul_u64(229, end),
        }
    }

    #[test]
    fn stack_layout_stays_well_under_sbpf_4kib_frame() {
        assert_eq!(size_of::<G1Point>(), G1_UNCOMPRESSED_POINT_SIZE);
        assert_eq!(size_of::<G2Point>(), G2_UNCOMPRESSED_POINT_SIZE);
        assert_eq!(size_of::<Scalar>(), SCALAR_SIZE);
        assert_eq!(size_of::<GtElement>(), 576);
        // 4-pair batch + 3 ping-pong/term G1 scratch buffers = 1440 bytes (< 4096).
        let peak_bytes = size_of::<[G1Point; 4]>()
            + size_of::<[G2Point; 4]>()
            + 3 * size_of::<MaybeUninit<G1Point>>();
        assert_eq!(peak_bytes, 1_440);
        assert!(peak_bytes < 4_096);
    }

    #[test]
    fn linear_combination_matches_direct_scalar_sum_across_sizes() {
        for end in [Endianness::Little, Endianness::Big] {
            let base = g1_mul_u64(5, end);
            let pts = [
                g1_mul_u64(2, end),
                g1_mul_u64(3, end),
                g1_mul_u64(7, end),
                g1_mul_u64(11, end),
            ];
            let scalars = [
                Scalar::from_u64(10, end),
                Scalar::from_u64(20, end),
                Scalar::from_u64(30, end),
                Scalar::from_u64(40, end),
            ];
            // Partial sums:
            // len 0 -> 5
            // len 1 -> 5 + 20 = 25
            // len 2 -> 25 + 60 = 85
            // len 3 -> 85 + 210 = 295
            // len 4 -> 295 + 440 = 735
            let expected_scalars = [5u64, 25, 85, 295, 735];

            for (k, &exp) in expected_scalars.iter().enumerate() {
                let mut out = MaybeUninit::<G1Point>::uninit();
                let got =
                    g1_linear_combination_into(&base, &pts[..k], &scalars[..k], &mut out, end)
                        .expect("valid linear combination");
                assert_eq!(*got, g1_mul_u64(exp, end));
            }
        }
    }

    #[test]
    fn groth16_pairing_smoke_passes_both_endiannesses_and_zero_copy_views() {
        for end in [Endianness::Little, Endianness::Big] {
            let fx = synthetic_groth16_fixture(end);

            // Round-trip raw byte arrays via zero-copy `from_bytes_ref`.
            let a_bytes = fx.proof_a.to_bytes();
            let b_bytes = fx.proof_b.to_bytes();
            let c_bytes = fx.proof_c.to_bytes();

            let vk = fx.vk();
            let proof = Groth16PreviewProof {
                a: G1Point::from_bytes_ref(&a_bytes),
                b: G2Point::from_bytes_ref(&b_bytes),
                c: G1Point::from_bytes_ref(&c_bytes),
            };

            assert_eq!(
                verify_groth16_pairing_smoke(&vk, &proof, &fx.public_inputs, end),
                Ok(())
            );
        }
    }

    #[test]
    fn groth16_pairing_smoke_rejects_tampered_and_malformed_inputs() {
        let end = Endianness::Little;
        let fx = synthetic_groth16_fixture(end);
        let vk = fx.vk();
        let proof = fx.proof();

        // 1. Tampered public input must fail pairing verification.
        let mut bad_inputs = fx.public_inputs;
        bad_inputs[0] = Scalar::from_u64(5, end);
        assert_eq!(
            verify_groth16_pairing_smoke(&vk, &proof, &bad_inputs, end),
            Err(SmokeError::Pairing(Bls12381Error::VerificationFailed))
        );

        // 2. Tampered proof C must fail pairing verification.
        let bad_c = g1_mul_u64(230, end);
        let bad_proof = Groth16PreviewProof {
            a: &fx.proof_a,
            b: &fx.proof_b,
            c: &bad_c,
        };
        assert_eq!(
            verify_groth16_pairing_smoke(&vk, &bad_proof, &fx.public_inputs, end),
            Err(SmokeError::Pairing(Bls12381Error::VerificationFailed))
        );

        // 3. All-zero point (`bytemuck::Zeroable` footgun) is NOT infinity and must fail.
        let all_zero_g1 = G1Point([0u8; G1_UNCOMPRESSED_POINT_SIZE]);
        let bad_zero_proof = Groth16PreviewProof {
            a: &all_zero_g1,
            b: &fx.proof_b,
            c: &fx.proof_c,
        };
        assert_eq!(
            verify_groth16_pairing_smoke(&vk, &bad_zero_proof, &fx.public_inputs, end),
            Err(SmokeError::Pairing(Bls12381Error::InvalidInput))
        );

        // 4. All-zero base point fails trust-boundary validation.
        let bad_base_vk = Groth16PreviewVk {
            ic_base: &all_zero_g1,
            ..vk
        };
        assert_eq!(
            verify_groth16_pairing_smoke(&bad_base_vk, &proof, &fx.public_inputs, end),
            Err(SmokeError::InvalidBasePoint)
        );

        // 5. Non-canonical scalar (`>= r`) must be rejected by `mul_into`.
        let mut non_canonical_inputs = fx.public_inputs;
        non_canonical_inputs[1] = Scalar([0xffu8; SCALAR_SIZE]);
        assert_eq!(
            verify_groth16_pairing_smoke(&vk, &proof, &non_canonical_inputs, end),
            Err(SmokeError::InvalidPointOrScalar)
        );

        // 6. Length mismatch must fail cleanly.
        assert_eq!(
            verify_groth16_pairing_smoke(&vk, &proof, &fx.public_inputs[..2], end),
            Err(SmokeError::LengthMismatch)
        );

        // 7. Empty pairing batch must fail closed (`Bls12381Error::EmptyBatch`).
        assert_eq!(pairing_check(&[], &[], end), Err(Bls12381Error::EmptyBatch));
    }
}
