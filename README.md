# `sbpf-zk-bilinear` (Day-0 Preview)

[![CI](https://github.com/Impius-Lab/sbpf-zk-bilinear/actions/workflows/ci.yml/badge.svg)](https://github.com/Impius-Lab/sbpf-zk-bilinear/actions/workflows/ci.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)

Zero-allocation, `#![no_std]`, `#![forbid(unsafe_code)]` Day-0 preview workspace accompanying our **Solana Foundation Rolling Public Goods Grant** proposal for:

1. **Zero-copy `SIMD-0388` `BLS12-381` Groth16 / BSB22 on-chain verification** built directly on Anza's newly finalized `solana-bls12-381 v0.1.0` (`anza-xyz/solana-sdk`, PR `1070`).
2. **Lean-4-certified `sBPFv3` minimum-rank STARK extension-field arithmetic** (`QM31`, `BabyBear^4/5`, `KoalaBear^4/8`, `Goldilocks^4/5`) for on-chain `SP1` / `Plonky3` / `stwo` FRI verification.

> **Important Scope Boundary (0% Overlap With Paid Grant Milestones)**
> This repository is strictly a **Day-0 compiling preview skeleton** so Solana Foundation reviewers can run `cargo test --workspace --release` immediately and inspect code quality, memory layout, and verification discipline. All full grant deliverables (Milestones M1, M2, and M3 below) are strictly disjoint and scheduled for grant execution.

---

## Workspace Crates (Day-0 Preview)

| Crate | Attributes | Dependencies | What It Demonstrates Today |
| :--- | :--- | :--- | :--- |
| [`crates/sbpf-stark-preview`](crates/sbpf-stark-preview) | `#![no_std]`, `#![forbid(unsafe_code)]` | **Zero** (`0` crates) | Alder-Strassen optimal rank-7 multiplication for `QM31` (`7` vs. `9` muls, `-22.22%`, zero integer divisions via Lean-4-certified two-step bitwise Mersenne-31 fold `m31_reduce64`) and `BabyBear^4` over `F_p[X]/(X^4 - 11)` (`7` vs. `9` muls, `-22.22%`, strictly `< 2^63` `u64`-safe), verified over `200,000+` differential vectors and ring-law tests. |
| [`crates/sbpf-bls12-381-smoke`](crates/sbpf-bls12-381-smoke) | `#![no_std]`, `#![forbid(unsafe_code)]` | `solana-bls12-381` (`anza-xyz/solana-sdk` rev `916c242f`) | Zero-copy, `< 4 KiB` stack-safe (`1,440` B peak scratch) `SIMD-0388` `G1` linear-combination helper (`g1_linear_combination_into` with ping-pong `MaybeUninit<G1Point>` buffers, single trust-boundary validation, `add_into_unchecked` accumulation) and a 4-pair Groth16-equation `pairing_check` smoke verifier tested across both `Endianness::Little` and `Endianness::Big` plus adversarial rejection cases (tampered inputs, all-zero `bytemuck::Zeroable` points, non-canonical scalars `>= r`, length mismatches, empty batches). |

*(Note: `solana-bls12-381` on `crates.io` currently holds only the `0.0.0` placeholder; this preview pins the finalized `0.1.0` crate directly from `anza-xyz/solana-sdk` commit `916c242ffb0dd7318de6ff6b8996bf13aceb50ae`.)*

---

## Day-0 Preview vs. Grant Milestones (0% Deliverable Overlap)

| Layer | Included in Day-0 Preview (Free, Live Today) | Deferred to Paid Grant Milestones (M1–M3, 12 Weeks) |
| :--- | :--- | :--- |
| **`BLS12-381` (`SIMD-0388`)** | Ping-pong `MaybeUninit` `g1_linear_combination_into` + basic 4-pair Groth16 equation `pairing_check` smoke test | **M1 (`bls12-381-groth16-solana`):** Full `pinocchio`-compatible verifier, BSB22 Pedersen lookup commitments (`RFC 9380` `hash_to_field` via `sol_sha256`), `Consensys/gnark` & `arkworks 0.6` `const` VK codegen, `mul_bounded` short-chain public-scalar fast paths, reproducible `mollusk` `sBPFv3` CU benchmark suite |
| **STARK Extension Fields** | Minimal `QM31` and `BabyBear^4` rank-7 multiplication preview (`0` external deps) | **M2 (`sbpf-stark-fields`):** Full `BabyBear^5` (`9`-mul, `-40.00%`), `KoalaBear^4/8` (`7`/`15`-mul, `-44.44%`), `Goldilocks^4/5`, dedicated squaring schedules, Montgomery / delayed-reduction `sBPFv3` register tuning, `mollusk` FRI query-step CU benchmarks, `Plonky3`/`stwo` FFI fuzzing |
| **Formal Verification & Release** | Reuses existing `M31Overflow.lean` fold proof from [`Impius-Lab/zk-bilinear-opt`](https://github.com/Impius-Lab/zk-bilinear-opt) (`107` zero-`sorry` theorems) | **M3:** Machine-checked zero-`sorry` Lean 4 proofs for every new `sbpf-stark-fields` kernel and `hash_to_field` modular reduction bound, `A05` CRT / subgroup adversarial audit suite, `Anchor` + `pinocchio` integration examples, `crates.io` publication |

---

## Reproducing Locally & Verification Tier

```bash
# 1. Formatting & strict Clippy lints
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings

# 2. Full unit, algebraic, adversarial, and 200,000+ differential test suite
cargo test --workspace --release

# 3. Strict #![no_std] target compilation check (zero std / zero alloc)
cargo check -p sbpf-stark-preview --target wasm32-unknown-unknown --release
```

### Verification-Tier Disclosure
- **Executed today (host Rust + Agave host `solana-bls12-381-syscall` + `wasm32-unknown-unknown` `#![no_std]` check):** All `sbpf-stark-preview` differential/boundary/ring-law tests (`200,000+` vectors), all `sbpf-bls12-381-smoke` `SIMD-0388` `G1`/`G2`/`pairing_check` positive & adversarial tests against `anza-xyz/solana-sdk`'s official host syscall implementation, and strict `#![no_std]` compilation.
- **Deferred to M1/M2:** On-VM `sBPFv3` Compute Unit (`CU`) measurements under `mollusk` / Agave `cargo-build-sbf` (no fabricated or projected CU numbers are claimed in this preview).

---

## Author & Related Open-Source Track Record

- **Author:** Houssem Aguentil (`Impius-Lab`, Independent Researcher, `2aghous94@gmail.com`)
- **Formal Certificates & Bilinear Schedules:** [`Impius-Lab/zk-bilinear-opt`](https://github.com/Impius-Lab/zk-bilinear-opt) (`107` zero-`sorry` Lean 4 theorems, `3,706` basis-pair proofs across `64` schedules)
- **Upstream ZK Pull Requests (`3` merged + `1` approved + `9` open):** `zcash/halo2` (`1012` merged), `aleo-labs-protocol/snarkVM` (`3914`, `3933` merged; `3915` approved), `Consensys/gnark` (`1950`, `1951`), `Plonky3/Plonky3` (`2600`), `starkware-libs/proving` (`9`, `10`), `zkcrypto/bls12_381` (`173`), `arkworks-rs/algebra` (`1199`).

## License

Dual-licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT License](LICENSE-MIT) at your option.
