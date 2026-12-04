# Reproducibility Package for Paper 1

This folder holds the source code and pure-Python verification script for the paper:
**"Faster 7-Round Fixed-Plaintext Key Collisions on AES-256 and Exact $\mathbb{F}_{2^8}$ Barriers for 8 Rounds"**.

## Files

- `aes_core.py`: Pure-Python FIPS-197 implementation of AES-128 and AES-256 with round-by-round state tracing and S-box DDT helpers.
- `aes256_7r_fast.c`: C + OpenMP + x86 AES-NI implementation of our `(k2_03, z1_30)`-fixed direct 24-bit join solver for arbitrary 128-bit fixed plaintexts.
- `verify_all.py`: Single-command pure-Python script that checks all 18 verified 7-round AES-256 colliding key pairs, the exact Round-7 probability (`5056 / 2^40`), the four DDT-4 linear subspaces, the 6-round AES-192 `0xc5` fixed-point trail, and the 8-round Class C1 `RotWord`-avoiding tail.
- `Makefile`: Build and verification targets.

## Quick Verification (Python 3, no external packages)

```bash
python3 verify_all.py
```

This runs in less than one second and checks every test vector printed in `paper1.tex` directly against FIPS-197.

## Building and Running the 7-Round Solver (Linux x86-64 with AES-NI)

```bash
make
OMP_NUM_THREADS=4 ./aes256_7r_fast 4
```

Command-line arguments:

```bash
./aes256_7r_fast [target_hits] [plaintext_hex_or_16ascii] [seed]
```

Examples:

```bash
# Find 4 collisions for P = 0^128 on 4 threads
OMP_NUM_THREADS=4 ./aes256_7r_fast 4 00000000000000000000000000000000 0x2026120411223344

# Find 2 collisions for P = "AES256-7R-NOVEL!" on 4 threads
OMP_NUM_THREADS=4 ./aes256_7r_fast 2 "AES256-7R-NOVEL!" 0x20261204aabbccdd
```

Memory usage is about 204 MB total (~200 MB for the shared read-only Side-B 24-bit hash table with 2 MB hugepages, 2 MB for the L3-resident bitset, and ~5 MB for the four Superbox tables). On 4 x86-64 cores with AES-NI, finding one collision takes about 6 to 8 seconds on average (~23 to 30 core-seconds).
