# aes256-fixedp-key-collisions

Code and test vectors for *"Faster 7-Round Fixed-Plaintext Key Collisions on AES-256 and Exact F_{2^8} Barriers for 8 Rounds"*.

## Verify test vectors

```bash
cd code
python3 verify_all.py
```

Checks all 18 colliding key pairs (16 for `P = 0^128` and 2 for `P = "AES256-7R-NOVEL!"`), the Round-7 DDT probability, the 6-round AES-192 `0xc5` trail, and the 8-round Class C1 tail against a pure-Python FIPS-197 implementation.

## Build and run the 7-round solver

Requires an x86-64 CPU with AES-NI and OpenMP (`gcc`):

```bash
cd code
make
OMP_NUM_THREADS=4 ./aes256_7r_fast 2
# Custom 16-byte plaintext (hex):
OMP_NUM_THREADS=4 ./aes256_7r_fast 1 4145533235362d37522d4e4f56454c21
```
