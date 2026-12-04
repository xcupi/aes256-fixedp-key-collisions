# Faster 7-Round Fixed-Plaintext Key Collisions on AES-256 and Exact F_{2^8} Barriers for 8 Rounds

**Author:** Wildhani Ihyara Rahman (`wildhanicert@gmail.com`)

This repository contains the LaTeX source (`paper1.tex`, `refs.bib`) and the self-contained C/AES-NI and pure-Python verification code (`code/`) for our paper on fixed-plaintext key collisions on reduced-round AES.

## Quick Verification

```bash
cd code
python3 verify_all.py
```

This checks all 18 FIPS-197-verified 7-round AES-256 colliding key pairs (16 for $P = 0^{128}$ and 2 for `P = "AES256-7R-NOVEL!"`), the exact Round-7 truncated DDT probability ($5056/2^{40} = 2^{-27.6962}$), the four DDT-4 2D subspaces, the 6-round AES-192 `0xc5` trail, and the 8-round Class C1 `RotWord`-avoiding 1-byte tail.

## Building and Running the 7-Round Solver (x86-64 with AES-NI + OpenMP)

```bash
cd code
make
OMP_NUM_THREADS=4 ./aes256_7r_fast 2
# Arbitrary fixed plaintext (e.g. "AES256-7R-NOVEL!"):
OMP_NUM_THREADS=4 ./aes256_7r_fast 1 4145533235362d37522d4e4f56454c21
```

## Building the Paper

Upload `paper1.tex` and `refs.bib` to Overleaf or compile with standard TeXLive (`pdflatex paper1 && bibtex paper1 && pdflatex paper1 && pdflatex paper1`).
