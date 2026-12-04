CC      := gcc
CFLAGS  := -O3 -march=native -maes -msse4.1 -fopenmp -Wall -Wextra
LDFLAGS := -lm

.PHONY: all verify clean

all: aes256_7r_fast

aes256_7r_fast: aes256_7r_fast.c
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

verify:
	python3 verify_all.py

clean:
	rm -f aes256_7r_fast
