//! Day-0 preview crate for `sbpf-zk-bilinear`: zero-allocation, `#![no_std]`,
//! `#![forbid(unsafe_code)]` Alder-Strassen optimal rank-7 STARK extension-field
//! multiplication kernels targeting Solana's 64-bit `sBPFv3` execution environment.
//!
//! # Scope (Strictly Disjoint From Grant Milestones)
//!
//! This Day-0 preview implements only two minimal rank-7 multiplication schedules
//! already basis-certified in [`Impius-Lab/zk-bilinear-opt`](https://github.com/Impius-Lab/zk-bilinear-opt):
//!
//! - [`qm31::Qm31`]: Circle STARK quartic extension over Mersenne-31
//!   (`p = 2^31 - 1`, `7` muls vs. `9` double-Karatsuba, `-22.22%`), using our
//!   Lean-4-certified two-step bitwise Mersenne-31 fold with zero integer
//!   divisions on the hot multiplication path.
//! - [`babybear4::BabyBear4`]: Quartic extension `F_p[X]/(X^4 - 11)` over
//!   `BabyBear` (`p = 15 * 2^27 + 1`, `7` muls vs. `9` Karatsuba-4, `-22.22%`),
//!   strictly `< 2^63` (`u64`-safe).
//!
//! Full grant Milestone 2 (`sbpf-stark-fields`) separately delivers `BabyBear^5`,
//! `KoalaBear^4/8`, `Goldilocks^4/5`, dedicated squaring schedules, Montgomery /
//! delayed-reduction `sBPFv3` register tuning, `mollusk` FRI query-step CU
//! benchmarks, and `Plonky3`/`stwo` FFI differential fuzz harnesses.

#![no_std]
#![forbid(unsafe_code)]

pub mod babybear4;
pub mod qm31;

pub use babybear4::{BabyBear4, BABYBEAR_P};
pub use qm31::{m31_reduce64, Qm31, M31_P};

#[cfg(test)]
mod tests {
    use super::{BabyBear4, Qm31};
    use core::mem::size_of;

    #[test]
    fn stack_footprint_fits_comfortably_inside_sbpf_frame() {
        assert_eq!(size_of::<Qm31>(), 16);
        assert_eq!(size_of::<BabyBear4>(), 16);
        // Scratch space for 7 intermediate u32 products is 28 bytes (< 1% of 4 KiB).
        assert_eq!(size_of::<[u32; 7]>(), 28);
    }
}
